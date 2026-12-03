"""What ``rcc run`` (and ``rcc queue add``) will execute remotely.

Pure planning: the CLI flags become a :class:`RunOptions`, :func:`plan_run`
validates them against the profile and assembles a :class:`RunPlan`;
``commands/run.py`` then only *executes* the plan (tmux / tee / plain). Keeping
this module free of typer and SSH makes the whole option matrix testable
directly. Usage problems raise :class:`~rcc.errors.UsageError` (exit 2).
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from rcc import bg, gpu
from rcc.config import DockerMount, DockerSpec, Profile, validate_gpu_lock
from rcc.errors import UsageError
from rcc.ssh import build_docker_invocation

DETACH, TEE, PLAIN = "detach", "tee", "plain"


@dataclass(frozen=True)
class RunOptions:
    """``rcc run``'s flags, already separated from typer (lists are never None)."""

    argv: list[str]
    shell: str | None = None
    env: list[str] = field(default_factory=list)
    env_file: Path | None = None
    cwd: str | None = None
    tty: bool = False
    detach: bool = False
    name: str | None = None
    result_json: Path | None = None
    docker: bool = False
    docker_image: str | None = None
    docker_container: str | None = None
    docker_workdir: str | None = None
    docker_mount: list[str] = field(default_factory=list)
    docker_env: list[str] = field(default_factory=list)
    docker_gpus: str | None = None
    docker_shm_size: str | None = None
    docker_network: str | None = None
    gpus: str | None = None
    gpu_lock: str | None = None
    wait_idle_gpus: bool = False
    idle_checks: int = gpu.DEFAULT_IDLE_CHECKS
    idle_interval: float = gpu.DEFAULT_IDLE_INTERVAL
    idle_memory_mib: int = gpu.DEFAULT_IDLE_MEMORY_MIB


@dataclass(frozen=True)
class RunPlan:
    """Everything ``execute`` needs; ``argv``/``script`` are what runs remotely."""

    profile: Profile
    mode: str  # DETACH | TEE | PLAIN
    argv: list[str]
    script: str | None
    env: dict[str, str] | None
    cwd: str | None
    tty: bool
    docker: DockerSpec | None
    session: str | None  # detached runs only: the sanitized tmux session name
    options: RunOptions  # kept for reporting (result JSON's "command")
    # The image the run goes through, if any. Kept on the GPU path too, where
    # ``docker`` is None because the supervisor owns the container.
    image: str | None = None


def plan_run(profile: Profile, options: RunOptions) -> RunPlan:
    """Validate ``options`` against ``profile`` and decide exactly what to run.

    Environment: profile ``[env]`` < ``--env-file`` < ``--env`` (later wins per
    key). Docker: the profile's ``[docker]`` target, overridden per field by the
    ``--docker-*`` flags. GPUs: ``--gpus`` selects and locks host GPUs; with
    Docker the devices are handed to the container. ``--detach`` turns the whole
    thing into a tmux session (``bg``); ``--result-json`` into a tee'd run.
    """
    argv, shell = options.argv, options.shell
    if shell is None and not argv:
        raise UsageError("missing remote command (use -- to separate, or -s for a shell snippet)")
    if shell is not None and argv:
        raise UsageError("-s/--shell cannot be combined with extra positional arguments")
    if options.detach and options.tty:
        raise UsageError("--tty is meaningless with --detach (the session has its own pty)")

    cli_env = resolve_env({}, options.env, options.env_file)
    merged_env = dict(profile.env)
    merged_env.update(cli_env)
    docker_target = resolve_docker_target(
        profile.docker,
        enabled=options.docker,
        image=options.docker_image,
        container=options.docker_container,
        workdir=options.docker_workdir,
        mounts=options.docker_mount,
        inherited_env=profile.env,
        cli_env=cli_env,
        docker_env_flags=options.docker_env,
        gpus=options.docker_gpus,
        shm_size=options.docker_shm_size,
        network=options.docker_network,
    )
    image = docker_target.image if docker_target and docker_target.image else None

    session = None
    if options.detach:
        try:
            session = bg.sanitize(options.name or auto_name(shell, argv))
        except ValueError as exc:
            raise UsageError(str(exc)) from exc

    if options.gpus is not None:
        remote_argv, remote_script, docker_target = _plan_gpus(
            profile, options, argv, shell, docker_target, session
        )
    else:
        if options.wait_idle_gpus or options.gpu_lock is not None:
            raise UsageError("--wait-idle-gpus and --gpu-lock require --gpus")
        if profile.deny_gpus and (options.detach or docker_target is not None):
            raise UsageError("this profile reserves GPU indices; select GPUs with --gpus")
        remote_argv, remote_script = argv, shell
        if options.detach and docker_target is not None:
            # tmux wraps the same `docker run` the foreground path executes; the
            # container's output lands in the .rcc-runs log like any detached run.
            remote_argv = []
            remote_script = build_docker_invocation(
                profile.remote_dir,
                bg.resolve_cwd(profile.remote_dir, options.cwd),
                docker_target,
                argv,
                script=shell,
                tty=False,
            )

    mode = DETACH if options.detach else TEE if options.result_json is not None else PLAIN
    return RunPlan(
        profile=profile,
        mode=mode,
        argv=remote_argv,
        script=remote_script,
        env=merged_env or None,
        cwd=options.cwd,
        tty=options.tty,
        docker=docker_target,
        image=image,
        session=session,
        options=options,
    )


def _plan_gpus(
    profile: Profile,
    options: RunOptions,
    argv: list[str],
    shell: str | None,
    docker_target: DockerSpec | None,
    session: str | None,
) -> tuple[list[str], str | None, DockerSpec | None]:
    """The GPU-managed path: rcc's remote helper claims the GPUs, then runs the command."""
    if options.docker_gpus is not None:
        raise UsageError("--gpus and --docker-gpus are mutually exclusive")
    try:
        indices = gpu.parse_indices(options.gpus)
        lock = (
            options.gpu_lock
            if options.gpu_lock is not None
            else profile.gpu_lock or gpu.DEFAULT_LOCK
        )
        validate_gpu_lock(lock)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    if options.wait_idle_gpus and not math.isfinite(options.idle_interval):
        raise UsageError("--idle-interval must be finite")
    denied = sorted(set(indices).intersection(profile.deny_gpus))
    if denied:
        raise UsageError(f"profile denies GPU indices: {', '.join(map(str, denied))}")
    if docker_target is not None:
        if docker_target.container:
            raise UsageError("--gpus requires a Docker image when using Docker")
        validate_managed_docker_args(docker_target.args)
        docker_target = dataclasses.replace(docker_target, gpus=gpu.docker_devices(indices))
    remote_argv = gpu.run_argv(
        profile,
        argv,
        script=shell,
        work_dir=bg.resolve_cwd(profile.remote_dir, options.cwd)
        if options.detach
        else options.cwd or profile.remote_dir,
        docker=docker_target,
        tty=options.tty and options.result_json is None,
        session=session,
        indices=indices,
        lock=lock,
        idle_checks=options.idle_checks if options.wait_idle_gpus else 0,
        idle_interval=options.idle_interval,
        idle_memory_mib=options.idle_memory_mib,
    )
    return remote_argv, None, None


# ------------------------------- env layering ------------------------------- #


def resolve_env(
    profile_env: dict[str, str], env_flags: list[str], env_file: Path | None
) -> dict[str, str]:
    """Profile env < ``--env-file`` < ``--env``; later layers win per key."""
    merged: dict[str, str] = dict(profile_env)
    if env_file is not None:
        for key, value in parse_env_file(env_file):
            merged[key] = value
    for item in env_flags:
        key, value = split_env(item)
        merged[key] = value
    return merged


def split_env(item: str) -> tuple[str, str]:
    if "=" not in item:
        raise UsageError(f"--env expects KEY=VAL, got {item!r}")
    key, value = item.split("=", 1)
    if not key:
        raise UsageError(f"--env key is empty in {item!r}")
    return key, value


def parse_env_file(path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            raise UsageError(f"{path}:{lineno}: expected KEY=VAL")
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            raise UsageError(f"{path}:{lineno}: empty key")
        # Strip one layer of matching surrounding quotes, if present.
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        pairs.append((key, value))
    return pairs


# ------------------------------- docker target ------------------------------ #

# docker.args a GPU-managed run owns: it sets the device flags itself.
_MANAGED_DOCKER_ARGS = {
    "-d",
    "--detach",
    "--gpus",
    "--device",
    "--device-cgroup-rule",
    "--privileged",
    "--restart",
}


def validate_managed_docker_args(args: list[str]) -> None:
    for arg in args:
        if arg.split("=", 1)[0] in _MANAGED_DOCKER_ARGS:
            raise UsageError(f"docker.args cannot set {arg!r} on GPU-managed runs")


def parse_docker_mount_flag(raw: str) -> DockerMount:
    parts = raw.split(":")
    if len(parts) not in {2, 3}:
        raise UsageError(f"--docker-mount expects SRC:DST[:ro|rw], got {raw!r}")
    source, target = parts[0], parts[1]
    if not source or not target:
        raise UsageError(f"--docker-mount expects non-empty SRC and DST, got {raw!r}")
    mode = parts[2] if len(parts) == 3 else "rw"
    if mode not in {"ro", "rw"}:
        raise UsageError(f"--docker-mount mode must be 'ro' or 'rw', got {mode!r}")
    return DockerMount(source=source, target=target, mode=mode)


def resolve_docker_target(
    profile_docker: DockerSpec | None,
    *,
    enabled: bool,
    image: str | None,
    container: str | None,
    workdir: str | None,
    mounts: list[str],
    inherited_env: dict[str, str],
    cli_env: dict[str, str],
    docker_env_flags: list[str],
    gpus: str | None,
    shm_size: str | None,
    network: str | None,
) -> DockerSpec | None:
    """The ``[docker]`` target for this run: profile defaults, overridden per field.

    None when neither ``--docker`` nor any ``--docker-*`` flag was given. The
    container env is profile ``[env]`` < ``[docker].env]`` < ``--env`` <
    ``--docker-env``.
    """
    if image and container:
        raise UsageError("--docker-image and --docker-container are mutually exclusive")

    has_cli_override = any(
        [image, container, workdir, mounts, docker_env_flags, gpus, shm_size, network]
    )
    if not enabled and not has_cli_override:
        return None

    base = profile_docker or DockerSpec()
    parsed_mounts = [parse_docker_mount_flag(item) for item in mounts]
    container_env = dict(inherited_env)
    container_env.update(base.env)
    container_env.update(cli_env)
    for item in docker_env_flags:
        key, value = split_env(item)
        container_env[key] = value

    final_image = image if image is not None else base.image
    final_container = container if container is not None else base.container
    final_mounts = [*base.mounts, *parsed_mounts]
    final_gpus = gpus if gpus is not None else base.gpus
    final_shm_size = shm_size if shm_size is not None else base.shm_size
    final_network = network if network is not None else base.network

    if image is not None:
        final_container = None
    if container is not None:
        final_image = None
        if profile_docker is not None and profile_docker.image:
            # switching from an image target to an existing container: the
            # image's mounts/flags describe `docker run`, not `docker exec`
            final_mounts = parsed_mounts
            final_gpus = gpus
            final_shm_size = shm_size
            final_network = network

    if final_image and final_container:
        raise UsageError("docker image and container are mutually exclusive")
    if final_image is None and final_container is None:
        raise UsageError(
            "--docker requires [docker].image/[docker].container, --docker-image, or --docker-container"
        )

    return dataclasses.replace(
        base,
        image=final_image,
        container=final_container,
        workdir=workdir or base.workdir,
        mounts=final_mounts,
        env=container_env,
        gpus=final_gpus,
        shm_size=final_shm_size,
        network=final_network,
    )


# --------------------------------- reporting -------------------------------- #


def auto_name(shell: str | None, argv: list[str]) -> str:
    """A readable session name from the command (timestamp-suffixed)."""
    base = shell or (argv[0] if argv else "run")
    words = base.split()  # a whitespace-only shell snippet must not crash the naming
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", words[0] if words else "")[:24].strip("-") or "run"
    return f"{slug}-{int(time.time())}"


def write_result_json(path: Path, completed, *, shell: str | None, argv: list[str]) -> None:
    """The ``--result-json`` payload: exit status, captured text, the command as given."""
    payload = {
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "command": shell if shell is not None else argv,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
