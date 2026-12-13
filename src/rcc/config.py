from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rcc.errors import ConfigError


@dataclass(frozen=True)
class TunnelSpec:
    """A port-forward a profile can carry (backs ``rcc tunnel``)."""

    remote_port: int
    local_port: int | None = None
    remote_host: str = "localhost"


@dataclass(frozen=True)
class DockerMount:
    """A bind mount to apply when a profile runs commands through Docker."""

    source: str
    target: str
    mode: str = "rw"


@dataclass(frozen=True)
class DockerSpec:
    """Profile defaults for running a command in Docker on the remote host."""

    image: str | None = None
    container: str | None = None
    workdir: str = "/workspace"
    mounts: list[DockerMount] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    gpus: str | None = None
    shm_size: str | None = None
    network: str | None = None
    args: list[str] = field(default_factory=list)
    rm: bool = True


@dataclass(frozen=True)
class SlurmSpec:
    """Profile defaults for every sbatch rcc submits: ``rcc job submit`` and the
    Slurm backend of ``rcc queue`` (sbatch options).

    Every field is optional; ``None`` means "don't pass the flag, let the
    script's ``#SBATCH`` directive or the cluster default decide". CLI flags
    on ``job submit`` override these one field at a time.
    """

    partition: str | None = None
    qos: str | None = None
    requeue: bool | None = None  # True -> --requeue, False -> --no-requeue
    signal: str | None = None  # e.g. "B:USR1@120"


@dataclass(frozen=True)
class PilotLimits:
    """Per-partition job limits a pilot (and its auto-resubmit) must respect."""

    max_running: int | None = None  # jobs of this user running in the partition at once
    max_submitted: int | None = None  # jobs of this user queued in the partition (running+pending)
    max_node_minutes: int | None = None  # nodes x walltime cap per job
    max_time: str | None = None  # walltime cap per job


@dataclass(frozen=True)
class PilotSpec:
    """Defaults for ``rcc pilot start`` and the dispatcher inside the allocation.

    Every field can be overridden by a ``pilot start`` flag. ``spool`` must be on
    a filesystem the login node and the compute nodes share, with cross-node
    ``flock`` (Lustre ``-o flock``); it defaults to ``<remote_dir>/.rcc-pilot``.
    """

    spool: str | None = None
    partition: str | None = None
    account: str | None = None
    nodes: int = 1
    time: str = "1:00:00"
    requeue: bool | None = None
    gpus_per_node: int | None = None  # None: detected with nvidia-smi/rocm-smi in the allocation
    slots_per_node: int = 4  # concurrent non-exclusive tasks per node
    idle_timeout: int = 600  # seconds with nothing to run before the pilot exits
    margin: int = 300  # seconds a task's --time must leave before the walltime
    default_task_time: str = "1:00:00"  # assumed for tasks that declare no --time
    resubmit: bool = False  # queue the next pilot on exit while runnable tasks remain
    python: str = "python3"  # interpreter for the spool ops and the dispatcher
    image_flag: str | None = None  # srun flag for --image, e.g. "--environment={image}"
    visible_devices_env: str = "CUDA_VISIBLE_DEVICES"  # ROCR_VISIBLE_DEVICES on AMD
    srun_options: tuple[str, ...] = ()
    sbatch_options: tuple[str, ...] = ()
    limits: dict[str, PilotLimits] = field(default_factory=dict)  # keyed by partition


@dataclass(frozen=True)
class Profile:
    host: str
    remote_dir: str
    ssh_control_persist: str = "30m"
    ssh_control_dir: str = "~/.ssh/controlmasters"
    # Bastion hops are the norm on HPC; encapsulate them instead of relying on
    # an SSH-config dance the user has to remember (issue #2 P3).
    proxy_jump: str | None = None
    identity_file: str | None = None
    # Per-profile env defaults so serve scripts stop re-deriving constants
    # (TRITON_CACHE_DIR, redirected $HOME, ...). Honored by ``rcc run``.
    env: dict[str, str] = field(default_factory=dict)
    # Protect-list of remote-owned paths (logs/, cache/, *.safetensors, ...) that
    # survive even ``--mirror``. This is rccignore-with-teeth: the guard rail
    # lives in the tool, not the user's memory (issue #2 P1).
    keep_remote: list[str] = field(default_factory=list)
    # Default port-forward for ``rcc tunnel`` (issue #2 P3).
    tunnel: TunnelSpec | None = None
    # Optional Docker execution target for ``rcc run --docker``.
    docker: DockerSpec | None = None
    # Optional sbatch defaults for ``rcc job submit`` (partition, requeue, ...).
    slurm: SlurmSpec | None = None
    # Shared lock path template and GPU indices reserved on this host.
    gpu_lock: str | None = None
    deny_gpus: tuple[int, ...] = ()
    # Default concurrency for ``rcc queue`` (task-spooler's TS_SLOTS). Also
    # settable per host with ``rcc queue slots N``.
    queue_slots: int | None = None
    # Which scheduler backs ``rcc queue`` on this host: "auto" (Slurm when
    # sbatch is installed, else rcc's built-in dispatcher), "ssh", or "slurm".
    queue_backend: str | None = None
    # Extra sbatch options for the Slurm queue backend, appended after the
    # profile's [slurm] defaults and winning per option (partition, time, ...).
    queue_sbatch_options: tuple[str, ...] = ()
    # Pilot-job queue (``rcc pilot`` / ``rcc q add --pilot``) defaults.
    pilot: PilotSpec | None = None


@dataclass(frozen=True)
class Config:
    default: str | None
    profiles: dict[str, Profile] = field(default_factory=dict)


def load_config(path: Path) -> Config:
    return _parse_config(path, _read_config(path))


def _read_config(path: Path, *, optional: bool = False) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: malformed TOML: {exc}") from exc
    except FileNotFoundError as exc:
        if optional:
            return {}
        raise ConfigError(f"{path}: not found") from exc
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def _parse_config(path: Path, raw: dict[str, Any], *, layered: bool = False) -> Config:
    default = raw.get("default")
    if (default is not None or not layered) and (not isinstance(default, str) or not default):
        raise ConfigError(f"{path}: missing 'default' profile name")

    profiles_raw = raw.get("profiles", {})
    if not isinstance(profiles_raw, dict) or not profiles_raw:
        raise ConfigError(f"{path}: no profiles defined")

    profiles: dict[str, Profile] = {}
    for name, body in profiles_raw.items():
        if not isinstance(name, str) or not isinstance(body, dict):
            raise ConfigError(f"{path}: malformed profile entry")
        profiles[name] = _parse_profile(path, name, body, allow_missing_dir=layered)

    if default is None and len(profiles) == 1:
        default = next(iter(profiles))
    if default is not None and default not in profiles:
        raise ConfigError(f"{path}: default profile '{default}' not defined")

    return Config(default=default, profiles=profiles)


QUEUE_BACKENDS = ("auto", "ssh", "slurm")


def _parse_profile(
    path: Path, name: str, body: dict[str, Any], *, allow_missing_dir: bool
) -> Profile:
    for key in ("host", "remote_dir"):
        if key == "remote_dir" and allow_missing_dir and key not in body:
            continue
        if key not in body:
            raise ConfigError(f"{path}: profile '{name}' missing required field '{key}'")
        if not isinstance(body[key], str) or not body[key]:
            raise ConfigError(f"{path}: profile '{name}' field '{key}' must be a string")

    optional: dict[str, str] = {}
    for key in ("ssh_control_persist", "ssh_control_dir", "proxy_jump", "identity_file"):
        value = body.get(key)
        if value is not None:
            if not isinstance(value, str) or not value:
                raise ConfigError(f"{path}: profile '{name}' field '{key}' must be a string")
            optional[key] = value

    env = _parse_env(path, name, body.get("env"))
    keep_remote = _parse_keep_remote(path, name, body.get("keep_remote"))
    tunnel = _parse_tunnel(path, name, body.get("tunnel"))
    docker = _parse_docker(path, name, body.get("docker"))
    slurm = _parse_slurm(path, name, body.get("slurm"))
    pilot = _parse_pilot(path, name, body.get("pilot"))
    gpu_lock = body.get("gpu_lock")
    if gpu_lock is not None:
        try:
            validate_gpu_lock(gpu_lock)
        except ValueError as exc:
            raise ConfigError(f"{path}: profile '{name}' {exc}") from exc
    deny_gpus = body.get("deny_gpus", [])
    if not isinstance(deny_gpus, list) or any(
        type(index) is not int or index < 0 for index in deny_gpus
    ):
        raise ConfigError(f"{path}: profile '{name}' deny_gpus must be an array of GPU indices")
    queue_slots = body.get("queue_slots")
    if queue_slots is not None and (type(queue_slots) is not int or queue_slots < 1):
        raise ConfigError(f"{path}: profile '{name}' queue_slots must be a positive integer")
    queue_backend = body.get("queue_backend")
    if queue_backend is not None:
        if not isinstance(queue_backend, str) or queue_backend not in QUEUE_BACKENDS:
            raise ConfigError(
                f"{path}: profile '{name}' queue_backend must be one of {', '.join(QUEUE_BACKENDS)}"
            )
    sbatch_options = body.get("queue_sbatch_options", [])
    if not isinstance(sbatch_options, list) or any(
        not isinstance(option, str) or not option for option in sbatch_options
    ):
        raise ConfigError(
            f"{path}: profile '{name}' queue_sbatch_options must be an array of strings"
        )

    return Profile(
        host=body["host"],
        remote_dir=body.get("remote_dir", ""),
        env=env,
        keep_remote=keep_remote,
        tunnel=tunnel,
        docker=docker,
        slurm=slurm,
        gpu_lock=gpu_lock,
        deny_gpus=tuple(deny_gpus),
        queue_slots=queue_slots,
        queue_backend=queue_backend,
        queue_sbatch_options=tuple(sbatch_options),
        pilot=pilot,
        **optional,
    )


def validate_gpu_lock(template: str) -> None:
    # {N} is optional: a path without it is a host-wide lock, taken once for the
    # whole run whatever the selected indices, so it interoperates with the plain
    # `flock <path>` that hand-written launchers use.
    if not isinstance(template, str) or not template.startswith("/") or "\x00" in template:
        raise ValueError("GPU lock path must be absolute")
    if "{N}" in template and "{N}" not in template.rsplit("/", 1)[-1]:
        raise ValueError("GPU lock {N} placeholder must be in its filename")


def _parse_env(path: Path, name: str, raw: Any) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: profile '{name}' field 'env' must be a table")
    env: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ConfigError(f"{path}: profile '{name}' env entry {key!r} must be a string")
        # Env values are strings by definition; accept scalar numerics so
        # ``PORT = 8080`` reads naturally. Reject bools/arrays/tables to avoid
        # surprises (TOML ``true`` would otherwise become "True").
        if isinstance(value, bool) or isinstance(value, (list, dict)):
            raise ConfigError(f"{path}: profile '{name}' env entry {key!r} must be a string")
        env[key] = value if isinstance(value, str) else str(value)
    return env


def _parse_keep_remote(path: Path, name: str, raw: Any) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ConfigError(
            f"{path}: profile '{name}' field 'keep_remote' must be an array of glob strings"
        )
    return list(raw)


def _parse_tunnel(path: Path, name: str, raw: Any) -> TunnelSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: profile '{name}' field 'tunnel' must be a table")
    remote_port = raw.get("remote_port")
    if not isinstance(remote_port, int):
        raise ConfigError(f"{path}: profile '{name}' tunnel.remote_port must be an integer port")
    local_port = raw.get("local_port")
    if local_port is not None and not isinstance(local_port, int):
        raise ConfigError(f"{path}: profile '{name}' tunnel.local_port must be an integer port")
    remote_host = raw.get("remote_host")
    if remote_host is not None and (not isinstance(remote_host, str) or not remote_host):
        raise ConfigError(f"{path}: profile '{name}' tunnel.remote_host must be a string")
    return TunnelSpec(
        remote_port=remote_port,
        local_port=local_port,
        remote_host=remote_host if isinstance(remote_host, str) else "localhost",
    )


def _parse_docker(path: Path, name: str, raw: Any) -> DockerSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: profile '{name}' field 'docker' must be a table")

    image = _optional_string(path, name, raw, "docker.image")
    container = _optional_string(path, name, raw, "docker.container")
    if image and container:
        raise ConfigError(
            f"{path}: profile '{name}' docker.image and docker.container are mutually exclusive"
        )

    workdir = raw.get("workdir", "/workspace")
    if not isinstance(workdir, str) or not workdir:
        raise ConfigError(f"{path}: profile '{name}' docker.workdir must be a string")

    args = raw.get("args", [])
    if not isinstance(args, list) or not all(isinstance(item, str) for item in args):
        raise ConfigError(f"{path}: profile '{name}' docker.args must be an array of strings")

    rm = raw.get("rm", True)
    if not isinstance(rm, bool):
        raise ConfigError(f"{path}: profile '{name}' docker.rm must be a boolean")

    return DockerSpec(
        image=image,
        container=container,
        workdir=workdir,
        mounts=_parse_docker_mounts(path, name, raw.get("mounts")),
        env=_parse_docker_env(path, name, raw.get("env")),
        gpus=_optional_string(path, name, raw, "docker.gpus"),
        shm_size=_optional_string(path, name, raw, "docker.shm_size"),
        network=_optional_string(path, name, raw, "docker.network"),
        args=list(args),
        rm=rm,
    )


def _parse_slurm(path: Path, name: str, raw: Any) -> SlurmSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: profile '{name}' field 'slurm' must be a table")
    unknown = sorted(set(raw) - {"partition", "qos", "requeue", "signal"})
    if unknown:
        raise ConfigError(
            f"{path}: profile '{name}' slurm has unknown field(s) {', '.join(unknown)}; "
            "supported: partition, qos, requeue, signal"
        )
    requeue = raw.get("requeue")
    if requeue is not None and not isinstance(requeue, bool):
        raise ConfigError(f"{path}: profile '{name}' slurm.requeue must be a boolean")
    return SlurmSpec(
        partition=_optional_string(path, name, raw, "slurm.partition"),
        qos=_optional_string(path, name, raw, "slurm.qos"),
        requeue=requeue,
        signal=_optional_string(path, name, raw, "slurm.signal"),
    )


_PILOT_INT = {"nodes", "gpus_per_node", "slots_per_node", "idle_timeout", "margin"}
_PILOT_STR = {
    "spool",
    "partition",
    "account",
    "time",
    "default_task_time",
    "python",
    "image_flag",
    "visible_devices_env",
}
_PILOT_BOOL = {"requeue", "resubmit"}
_PILOT_LIST = {"srun_options", "sbatch_options"}
_LIMIT_FIELDS = {"max_running", "max_submitted", "max_node_minutes", "max_time"}


def _parse_pilot(path: Path, name: str, raw: Any) -> PilotSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: profile '{name}' field 'pilot' must be a table")
    known = _PILOT_INT | _PILOT_STR | _PILOT_BOOL | _PILOT_LIST | {"limits"}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ConfigError(
            f"{path}: profile '{name}' pilot has unknown field(s) {', '.join(unknown)}; "
            f"supported: {', '.join(sorted(known))}"
        )
    values: dict[str, Any] = {}
    for key, value in raw.items():
        where = f"{path}: profile '{name}' pilot.{key}"
        if key in _PILOT_INT:
            if (
                type(value) is not int
                or value < 0
                or (key in {"nodes", "slots_per_node"} and value < 1)
            ):
                raise ConfigError(f"{where} must be a positive integer")
            values[key] = value
        elif key in _PILOT_STR:
            if not isinstance(value, str) or not value:
                raise ConfigError(f"{where} must be a string")
            values[key] = value
        elif key in _PILOT_BOOL:
            if not isinstance(value, bool):
                raise ConfigError(f"{where} must be a boolean")
            values[key] = value
        elif key in _PILOT_LIST:
            if not isinstance(value, list) or any(not isinstance(v, str) or not v for v in value):
                raise ConfigError(f"{where} must be an array of strings")
            values[key] = tuple(value)
    limits_raw = raw.get("limits", {})
    if not isinstance(limits_raw, dict):
        raise ConfigError(f"{path}: profile '{name}' pilot.limits must be a table of partitions")
    limits: dict[str, PilotLimits] = {}
    for partition, body in limits_raw.items():
        where = f"{path}: profile '{name}' pilot.limits.{partition}"
        if not isinstance(body, dict) or set(body) - _LIMIT_FIELDS:
            raise ConfigError(f"{where} must be a table of {', '.join(sorted(_LIMIT_FIELDS))}")
        for key in ("max_running", "max_submitted", "max_node_minutes"):
            if key in body and (type(body[key]) is not int or body[key] < 1):
                raise ConfigError(f"{where}.{key} must be a positive integer")
        if "max_time" in body and (not isinstance(body["max_time"], str) or not body["max_time"]):
            raise ConfigError(f"{where}.max_time must be a string like '1:30:00'")
        limits[partition] = PilotLimits(**body)
    return PilotSpec(limits=limits, **values)


def _optional_string(path: Path, name: str, raw: dict[str, Any], key: str) -> str | None:
    field = key.split(".")[-1]
    value = raw.get(field)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{path}: profile '{name}' {key} must be a string")
    return value


def _parse_docker_mounts(path: Path, name: str, raw: Any) -> list[DockerMount]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ConfigError(f"{path}: profile '{name}' docker.mounts must be an array")
    mounts: list[DockerMount] = []
    for idx, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ConfigError(f"{path}: profile '{name}' docker.mounts[{idx}] must be a table")
        source = item.get("source")
        target = item.get("target")
        if not isinstance(source, str) or not source:
            raise ConfigError(
                f"{path}: profile '{name}' docker.mounts[{idx}].source must be a string"
            )
        if not isinstance(target, str) or not target:
            raise ConfigError(
                f"{path}: profile '{name}' docker.mounts[{idx}].target must be a string"
            )
        mode = item.get("mode", "rw")
        if mode not in {"ro", "rw"}:
            raise ConfigError(
                f"{path}: profile '{name}' docker.mounts[{idx}].mode must be 'ro' or 'rw'"
            )
        mounts.append(DockerMount(source=source, target=target, mode=mode))
    return mounts


def _parse_docker_env(path: Path, name: str, raw: Any) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: profile '{name}' docker.env must be a table")
    env: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ConfigError(f"{path}: profile '{name}' docker.env entry {key!r} must be a string")
        if isinstance(value, bool) or isinstance(value, (list, dict)):
            raise ConfigError(f"{path}: profile '{name}' docker.env entry {key!r} must be a string")
        env[key] = value if isinstance(value, str) else str(value)
    return env


def find_rcc_dir(start: Path) -> Path | None:
    """Walk up from start until a .rcc/ directory is found."""
    current = start.resolve()
    if current.is_file():
        current = current.parent
    while True:
        candidate = current / ".rcc"
        if candidate.is_dir():
            return candidate
        if current.parent == current:
            return None
        current = current.parent


def _merge_tables(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = base | overlay
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merged[key] = _merge_tables(base[key], value)
    return merged


def load_layered_config(start: Path) -> Config:
    """Read user profiles and overlay the nearest project's configuration."""
    xdg_value = os.environ.get("XDG_CONFIG_HOME")
    xdg_home = Path(xdg_value) if xdg_value else None
    user_path = (
        (xdg_home if xdg_home is not None and xdg_home.is_absolute() else Path.home() / ".config")
        / "rcc"
        / "config.toml"
    )
    user = _read_config(user_path, optional=True)
    rcc_dir = find_rcc_dir(start)
    if rcc_dir is None:
        if not user:
            raise ConfigError(f"no .rcc/ found and no user config at {user_path} (run 'rcc init')")
        return _parse_config(user_path, user, layered=True)
    project_path = rcc_dir / "config.toml"
    project = _read_config(project_path, optional=bool(user))
    merged = _parse_config(project_path, _merge_tables(user, project), layered=True)
    if not user.get("profiles"):
        return merged
    # The one key the user file wins: a shared project cannot know every user's
    # scratch, so its remote_dir is the default and a user-level one replaces it.
    user_cfg = _parse_config(user_path, user, layered=True)
    overrides = {
        name: dataclasses.replace(merged.profiles[name], remote_dir=profile.remote_dir)
        for name, profile in user_cfg.profiles.items()
        if profile.remote_dir and name in merged.profiles
    }
    return dataclasses.replace(merged, profiles=merged.profiles | overrides)


def project_profile_names(start: Path) -> set[str] | None:
    """Profile names the project's own ``.rcc/config.toml`` defines, or None.

    ``rcc ps`` scopes "this project's clusters" with this: a user-level profile
    the project never mentions is not one of its hosts. None means the project
    defines none (no ``.rcc/``, or no ``profiles`` table), so the whole layered
    set stands in — a bare user config is then the only thing to show.
    """
    rcc_dir = find_rcc_dir(start)
    if rcc_dir is None:
        return None
    profiles = _read_config(rcc_dir / "config.toml", optional=True).get("profiles")
    return set(profiles) if isinstance(profiles, dict) and profiles else None


def resolve_profile_name(start: Path, *, profile_name: str | None = None) -> str:
    """The profile ``--profile``/``default`` selects, by name (for the ledger)."""
    cfg = load_layered_config(start)
    name = profile_name or cfg.default
    if name is None:
        raise ConfigError("no default profile configured; select a profile with --profile")
    if name not in cfg.profiles:
        raise ConfigError(f"profile '{name}' not defined in the user or project config")
    return name


def resolve_profile(
    start: Path,
    *,
    profile_name: str | None = None,
    host_override: str | None = None,
    remote_dir_override: str | None = None,
    require_remote_dir: bool = True,
) -> Profile:
    cfg = load_layered_config(start)
    name = profile_name or cfg.default
    if name is None:
        raise ConfigError("no default profile configured; select a profile with --profile")
    if name not in cfg.profiles:
        raise ConfigError(f"profile '{name}' not defined in the user or project config")

    profile = cfg.profiles[name]
    remote_dir = remote_dir_override or profile.remote_dir
    if require_remote_dir and not remote_dir:
        raise ConfigError(
            f"profile '{name}' needs a remote_dir; set it in .rcc/config.toml or pass --remote-dir"
        )
    return dataclasses.replace(
        profile, host=host_override or profile.host, remote_dir=remote_dir or "."
    )


def profile_to_dict(profile: Profile) -> dict[str, Any]:
    """Stable, JSON-serializable view of a resolved profile (for ``--json``)."""
    return dataclasses.asdict(profile)


def render_profile(profile: Profile) -> str:
    """Human-readable ``key = value`` lines for ``rcc config`` (text mode).

    Data-driven over the dataclass fields, so a new profile field shows up
    without touching this function. Rules: ``None`` and empty collections are
    skipped; a nested dataclass prints as ``name = { field=<repr>, ... }`` (None
    fields omitted, scalar lists inline) with its dicts and lists of dataclasses
    on dotted lines (``docker.env``, ``docker.mounts``);
    a dict prints sorted as ``name = {`` / ``    key = <repr>`` / ``}``; a list
    of dataclasses as ``name = [`` / ``    { field=<repr>, ... }`` / ``]``; a list
    or tuple of scalars as ``name = [...]``.
    """
    lines: list[str] = []
    for fld in dataclasses.fields(profile):
        _render_value(lines, fld.name, getattr(profile, fld.name))
    return "\n".join(lines)


def _render_value(lines: list[str], name: str, value: Any) -> None:
    if value is None or value == () or value == [] or value == {}:
        return
    if _is_dataclass(value):
        inline = {
            f.name: getattr(value, f.name)
            for f in dataclasses.fields(value)
            if getattr(value, f.name) is not None and not _is_nested(getattr(value, f.name))
        }
        parts = ", ".join(f"{k}={_repr(v)}" for k, v in inline.items())
        lines.append(f"{name} = {{ {parts} }}" if parts else f"{name} = {{}}")
        for f in dataclasses.fields(value):
            inner = getattr(value, f.name)
            if _is_nested(inner):
                _render_value(lines, f"{name}.{f.name}", inner)
    elif isinstance(value, dict):
        lines.append(f"{name} = {{")
        for key in sorted(value):
            lines.append(f"    {key} = {value[key]!r}")
        lines.append("}")
    elif _is_list_of_dataclasses(value):
        lines.append(f"{name} = [")
        for item in value:
            parts = ", ".join(
                f"{f.name}={_repr(getattr(item, f.name))}" for f in dataclasses.fields(item)
            )
            lines.append(f"    {{ {parts} }}")
        lines.append("]")
    else:
        lines.append(f"{name} = {_repr(value)}")


def _repr(value: Any) -> str:
    # tuples read better as lists in TOML-ish output (deny_gpus = [2])
    return repr(list(value)) if isinstance(value, tuple) else repr(value)


def _is_dataclass(value: Any) -> bool:
    return dataclasses.is_dataclass(value) and not isinstance(value, type)


def _is_nested(value: Any) -> bool:
    """Collections that get their own (dotted) lines: dicts, dataclasses, lists of dataclasses."""
    if value is None:
        return False
    return isinstance(value, dict) or _is_dataclass(value) or _is_list_of_dataclasses(value)


def _is_list_of_dataclasses(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and bool(value) and _is_dataclass(value[0])


def get_field(profile: Profile, key: str) -> str:
    """Fetch a single profile field by dotted key for ``config --get``.

    Supports top-level fields (``host``, ``remote_dir``, ``proxy_jump",
    ``identity_file``, ``ssh_control_persist``, ``ssh_control_dir``) and the
    ``env.<NAME>`` / ``tunnel.<field>`` / ``docker.<field>`` / ``slurm.<field>``
    dotted forms so wrappers can read a single value without parsing free text.
    """
    if key.startswith("env."):
        env_key = key[len("env.") :]
        if env_key not in profile.env:
            raise ConfigError(f"env has no key {env_key!r}")
        return profile.env[env_key]
    if key.startswith("tunnel."):
        return _nested_field("tunnel", profile.tunnel, key[len("tunnel.") :])
    if key.startswith("docker."):
        sub = key[len("docker.") :]
        if sub.startswith("env."):
            if profile.docker is None:
                raise ConfigError("profile defines no docker")
            env_key = sub[len("env.") :]
            if env_key not in profile.docker.env:
                raise ConfigError(f"docker.env has no key {env_key!r}")
            return profile.docker.env[env_key]
        return _nested_field("docker", profile.docker, sub)
    if key.startswith("slurm."):
        return _nested_field("slurm", profile.slurm, key[len("slurm.") :])
    if key.startswith("pilot."):
        return _nested_field("pilot", profile.pilot, key[len("pilot.") :])
    try:
        value = getattr(profile, key)
    except AttributeError as exc:
        raise ConfigError(f"unknown profile field {key!r}") from exc
    return _render(value)


def _nested_field(name: str, spec: Any, sub: str) -> str:
    """One field of a nested spec (``tunnel``/``docker``/``slurm``) for ``--get``."""
    if spec is None:
        raise ConfigError(f"profile defines no {name}")
    try:
        value = getattr(spec, sub)
    except AttributeError as exc:
        raise ConfigError(f"{name} has no field {sub!r}") from exc
    if isinstance(value, (dict, list)):
        raise ConfigError(f"{name}.{sub} is structured; use --json")
    return _render(value)


def _render(value: Any) -> str:
    """Scalar as unquoted text for ``--get``: unset -> empty, bool -> ``true``/``false``
    (lower-case so ``[ "$(rcc config --get slurm.requeue)" = true ]"` works in sh),
    anything else via ``str()``."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)
