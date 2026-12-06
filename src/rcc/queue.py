"""``rcc queue`` (alias ``rcc q``): a task-spooler-style FIFO queue.

The remote half lives in :mod:`rcc._remote_queue`, which rcc ships to the host
with ``python3 -c`` (same trick as :mod:`rcc.gpu`) — so the remote needs only
``python3``. This module is the client half: it builds the job spec, launches or
pokes the dispatcher, and parses the JSON the remote prints.

Why a built-in queue instead of wrapping ``task-spooler``'s ``ts``: ``ts`` needs
a package install (often blocked on shared HPC hosts), has no machine-readable
output, and knows nothing about rcc's profile env, Docker targets, or per-host
GPU lock files. Here a queued job reuses the ``.rcc-runs/<name>.{log,status}``
artifacts of ``rcc run --detach``, so ``rcc bg logs`` and ``rcc pull`` keep
working, and GPU locks are shared with ``rcc run --gpus`` / ``rcc gpus``.

Layout on the remote (under ``<remote_dir>/.rcc-queue/``)::

    pending/<id>.json  running/<id>.json  done/<id>.json
    stop/<id>.stop  slots  next_id  submit.lock  daemon.lock  daemon.json
"""

from __future__ import annotations

import dataclasses
import json
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.text import Text

from rcc import bg, gpu, ssh, ui
from rcc.config import QUEUE_BACKENDS, Profile, validate_gpu_lock
from rcc.errors import RemoteError, UsageError
from rcc.runplan import auto_name, resolve_docker_target, resolve_env
from rcc.ssh import (
    build_docker_argv,
    check_ssh_connection,
    quote_remote_dir,
    raise_for_remote,
)


QUEUE_DIR = ".rcc-queue"
RUN_DIR = bg.RUN_DIR
DEFAULT_SLOTS = 1
# Placeholder the dispatcher substitutes with ``device=N[,M]`` once it has
# allocated GPUs at dispatch time (Docker resolves the IDs, not the client).
GPU_TOKEN = "@@RCC_GPUS@@"

DAEMON_START_TIMEOUT = 5.0
TERMINAL = frozenset({"done", "cancelled", "failed"})


# -------------------------------- backends --------------------------------- #


def detect_backend(profile: Profile) -> str:
    """Which queue a host actually has: Slurm if ``sbatch`` resolves, else rcc's."""
    result = ssh.run_remote_capture(profile, ["command", "-v", "sbatch"])
    check_ssh_connection(profile, result)
    return "slurm" if result.returncode == 0 else "ssh"


def resolve_backend(profile: Profile, requested: str | None = None) -> str:
    """Resolve ``auto``/``ssh``/``slurm`` to the backend module to drive."""
    choice = (requested or profile.queue_backend or "auto").strip().lower()
    if choice not in QUEUE_BACKENDS:
        raise UsageError(
            f"unknown queue backend {choice!r}; choose from {', '.join(QUEUE_BACKENDS)}",
        )
    return detect_backend(profile) if choice == "auto" else choice


# ------------------------------- transport --------------------------------- #


def source() -> str:
    return Path(__file__).with_name("_remote_queue.py").read_text(encoding="utf-8")


def argv(mode: str, options: dict[str, Any]) -> list[str]:
    return ["python3", "-c", source(), mode, json.dumps(options)]


def call(profile: Profile, mode: str, options: dict[str, Any]) -> dict[str, Any]:
    """Run one queue operation on the remote host and decode its JSON reply."""
    options = {"root": profile.remote_dir, **options}
    result = ssh.run_remote_capture(profile, argv(mode, options), cwd="/")
    raise_for_remote(
        profile,
        result,
        "python3 (the rcc queue dispatcher)",
        default=f"queue {mode} failed on {profile.host}",
    )
    payload = (result.stdout or "").strip()
    if not payload:
        return {}
    try:
        return json.loads(payload)
    except ValueError as exc:
        raise RemoteError(f"invalid queue response from {profile.host}") from exc


# --------------------------------- job spec -------------------------------- #


def parse_gpu_spec(raw: str) -> dict[str, Any]:
    """Parse ``--gpus``: ``any[:N]`` allocates at dispatch; ``0,1`` pins indices."""
    text = raw.strip()
    if text in {"any", "auto", "any:1", "auto:1"}:
        return {"mode": "any", "count": 1}
    if text.startswith(("any:", "auto:")):
        _, _, tail = text.partition(":")
        try:
            count = int(tail)
        except ValueError:
            raise ValueError(f"--gpus expects any:N, got {raw!r}") from None
        if count < 1:
            raise ValueError("--gpus any:N needs N >= 1")
        return {"mode": "any", "count": count}
    from rcc import gpu

    return {"mode": "indices", "indices": gpu.parse_indices(text)}


def describe_gpus(spec: Any) -> str:
    """Render a GPU request (dict) or an allocation (list) for tables/logs."""
    if not spec:
        return "-"
    if isinstance(spec, list):
        return ",".join(str(index) for index in spec)
    if isinstance(spec, dict):
        if spec.get("mode") == "indices":
            return ",".join(str(index) for index in spec.get("indices") or [])
        return "any:%s" % spec.get("count", 1)
    return str(spec)


def job_spec(
    *,
    name: str,
    command: list[str],
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    gpus: dict[str, Any] | None = None,
    gpu_lock: str | None = None,
    image: str | None = None,
) -> dict[str, Any]:
    """Build a remote job record. ``command`` is an argv list (never a string)."""
    if not command:
        raise ValueError("queue job needs a command")
    spec: dict[str, Any] = {
        "name": bg.sanitize(name),
        "command": [str(token) for token in command],
        "env": dict(env or {}),
    }
    if cwd:
        spec["cwd"] = cwd
    if gpus:
        spec["gpus"] = gpus
    if gpu_lock:
        spec["gpu_lock"] = gpu_lock
    if image:
        spec["image"] = image
    return spec


def add(
    profile: Profile, spec: dict[str, Any], *, after: list[str] | None = None
) -> dict[str, Any]:
    """Submit ``spec`` to the queue; returns ``{id, name, after}``."""
    return call(profile, "submit", {"job": spec, "after": list(after or [])})


# --------------------------------- daemon ---------------------------------- #


def daemon_start_script(profile: Profile, *, slots: int | None, idle_timeout: float | None) -> str:
    """Shell snippet that starts the dispatcher detached from the SSH session."""
    options: dict[str, Any] = {
        "root": profile.remote_dir,
        "default_slots": slots or DEFAULT_SLOTS,
        "deny_gpus": list(profile.deny_gpus),
    }
    if idle_timeout is not None:
        options["idle_timeout"] = idle_timeout
    launch = "python3 -c %s daemon %s </dev/null >/dev/null 2>&1 &" % (
        shlex.quote(source()),
        shlex.quote(json.dumps(options)),
    )
    return (
        "command -v python3 >/dev/null 2>&1 || "
        "{ echo 'python3 is required for rcc queue on the remote host' >&2; exit 127; }; "
        # setsid detaches from the SSH session's process group so the dispatcher
        # survives a disconnect; nohup covers hosts without util-linux.
        f"if command -v setsid >/dev/null 2>&1; then setsid {launch} else nohup {launch} fi; "
        "sleep 0.3; echo started"
    )


def daemon_alive(profile: Profile) -> dict[str, Any] | None:
    """Return the dispatcher record when one is alive, else None."""
    info = ps(profile).get("daemon")
    if info and info.get("alive"):
        return info
    return None


def ensure_daemon(
    profile: Profile,
    *,
    slots: int | None = None,
    idle_timeout: float | None = None,
    timeout: float = DAEMON_START_TIMEOUT,
) -> bool:
    """Make sure a dispatcher is running. Idempotent and safe under a race.

    Multiple clients may launch one at the same time; the dispatcher's flock
    makes all but the first exit immediately, so the loser just sees the winner
    on its next poll.
    """
    if daemon_alive(profile) is not None:
        return True
    result = ssh.run_remote_capture(
        profile,
        [],
        script=daemon_start_script(profile, slots=slots, idle_timeout=idle_timeout),
    )
    raise_for_remote(
        profile,
        result,
        "python3 (the rcc queue dispatcher)",
        default=f"could not start the queue dispatcher on {profile.host}",
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if daemon_alive(profile) is not None:
            return True
        time.sleep(0.25)
    raise RemoteError(
        f"the queue dispatcher did not come up on {profile.host}; "
        f"run 'rcc queue daemon' by hand to see why"
    )


def kill_daemon(profile: Profile) -> bool:
    """Ask the dispatcher to exit (it takes its running jobs down with it)."""
    info = ps(profile).get("daemon")
    if not info or not info.get("alive"):
        return False
    pid = info.get("pid")
    if not isinstance(pid, int):
        return False
    result = ssh.run_remote_capture(profile, ["kill", "-TERM", str(pid)])
    check_ssh_connection(profile, result)
    return result.returncode == 0


# ------------------------------- query verbs ------------------------------- #


def ps(profile: Profile, *, all: bool = False, limit: int | None = None) -> dict[str, Any]:
    # ``limit`` caps Slurm's week-wide sacct window; rcc's own queue keeps only
    # its own jobs, so it has nothing to trim.
    return call(
        profile,
        "ps",
        {"all": all, "default_slots": profile.queue_slots or DEFAULT_SLOTS},
    )


def status(profile: Profile, ref: str | int) -> dict[str, Any]:
    return call(profile, "status", {"ref": str(ref)})


def resolve_name(profile: Profile, ref: str | int | None) -> str:
    """Resolve a job reference (id, name, ``last``, or None) to a sanitized name."""
    return str(status(profile, resolve_ref(profile, ref))["job"]["name"])


# ------------------------------- planning ---------------------------------- #


@dataclass(frozen=True)
class QueueAddOptions:
    """``rcc queue add``'s flags, separated from typer (lists are never None)."""

    argv: list[str]
    shell: str | None = None
    name: str | None = None
    env: list[str] = field(default_factory=list)
    env_file: Path | None = None
    cwd: str | None = None
    gpus: str | None = None
    gpu_lock: str | None = None
    docker: bool = False
    docker_image: str | None = None
    docker_container: str | None = None
    docker_workdir: str | None = None
    docker_mount: list[str] = field(default_factory=list)
    docker_env: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class JobPlan:
    backend: str  # "ssh" | "slurm"
    spec: dict[str, Any]  # what either backend submits (see job_spec)


def plan_job(profile: Profile, backend: str, options: QueueAddOptions) -> JobPlan:
    """Validate ``options`` against ``profile`` and the chosen backend; build the job.

    ``backend`` is an already resolved name (``resolve_backend``; ``auto`` may
    probe the host, so that happens before planning). Shared with ``rcc run``: env layering (profile ``[env]`` < ``--env-file`` <
    ``--env``) and the ``[docker]`` target resolution. Queue-specific: GPU
    requests are ``any:N`` (either backend) or explicit indices (rcc dispatcher
    only -- Slurm allocates devices itself), and with Docker the GPU request is
    a token the dispatcher/Slurm fills in at dispatch time.
    """
    argv, shell = options.argv, options.shell
    if shell is None and not argv:
        raise UsageError("missing remote command (use -- to separate, or -s for a shell snippet)")
    if shell is not None and argv:
        raise UsageError("-s/--shell cannot be combined with extra positional arguments")
    if backend not in QUEUE_BACKENDS:
        raise UsageError(
            f"unknown queue backend {backend!r}; choose from {', '.join(QUEUE_BACKENDS)}"
        )
    backend_name = backend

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
        gpus=None,
        shm_size=None,
        network=None,
    )

    gpu_spec: dict[str, Any] | None = None
    lock: str | None = None
    if options.gpus is not None:
        try:
            gpu_spec = parse_gpu_spec(options.gpus)
            if backend_name == "ssh":
                lock = options.gpu_lock or profile.gpu_lock or gpu.DEFAULT_LOCK
                validate_gpu_lock(lock)
        except ValueError as exc:
            raise UsageError(str(exc)) from exc
        if gpu_spec["mode"] == "indices":
            if backend_name == "slurm":
                raise UsageError("the Slurm backend allocates GPU devices itself; use --gpus any:N")
            denied = sorted(set(gpu_spec["indices"]).intersection(profile.deny_gpus))
            if denied:
                raise UsageError(f"profile denies GPU indices: {', '.join(map(str, denied))}")
        if docker_target is not None:
            if docker_target.container:
                raise UsageError("--gpus requires a Docker image when using Docker")
            # Filled in at dispatch (rcc) or by Slurm's allocation (slurm).
            docker_target = dataclasses.replace(docker_target, gpus=GPU_TOKEN)
    elif options.gpu_lock is not None:
        raise UsageError("--gpu-lock requires --gpus")
    elif backend_name == "ssh" and profile.deny_gpus and docker_target is not None:
        raise UsageError("this profile reserves GPU indices; select GPUs with --gpus")

    work_dir = bg.resolve_cwd(profile.remote_dir, options.cwd)
    if docker_target is not None:
        command = build_docker_argv(profile.remote_dir, work_dir, docker_target, argv, script=shell)
    elif shell is not None:
        command = ["bash", "-lc", shell]
    else:
        command = list(argv)
    spec = job_spec(
        name=options.name or auto_name(shell, argv),
        command=command,
        env=merged_env,
        cwd=work_dir,
        gpus=gpu_spec,
        gpu_lock=lock,
        image=docker_target.image if docker_target is not None else None,
    )
    return JobPlan(backend=backend_name, spec=spec)


def resolve_ref(profile: Profile, ref: str | int | None) -> str | int:
    if ref is not None and str(ref) != "":
        return ref
    rows = ps(profile, all=True)["jobs"]
    if not rows:
        raise RemoteError("the queue is empty; submit a job with 'rcc queue add'")
    return max(row["id"] for row in rows)


def slots(profile: Profile, value: int | None = None) -> int:
    options: dict[str, Any] = {"default_slots": profile.queue_slots or DEFAULT_SLOTS}
    if value is not None:
        options["set"] = value
    return int(call(profile, "slots", options)["slots"])


def stop(profile: Profile, refs: list[str], *, all: bool = False) -> list[int]:
    ensure_daemon(profile, slots=profile.queue_slots)
    return [
        int(jid) for jid in call(profile, "stop", {"refs": refs, "all": all}).get("requested", [])
    ]


def clear(profile: Profile) -> list[int]:
    return [int(jid) for jid in call(profile, "clear", {}).get("removed", [])]


def wait(
    profile: Profile,
    ref: str | int | None,
    *,
    timeout: float | None = None,
    poll: float = 2.0,
) -> int | None:
    """Block until the job is terminal. Returns its exit code, or None on timeout."""
    target = resolve_ref(profile, ref)
    deadline = time.monotonic() + timeout if timeout is not None else None
    ensured = False
    while True:
        info = status(profile, target)
        state = info.get("state")
        if state in TERMINAL:
            code = info["job"].get("exit_code")
            # A job cancelled before it ever ran has no exit code; report the
            # shell convention for "terminated" instead of pretending success.
            return code if isinstance(code, int) else 143
        if not ensured and state == "pending":
            # A dispatcher may have idled out between submit and wait.
            ensure_daemon(profile, slots=profile.queue_slots)
            ensured = True
        if deadline is not None and time.monotonic() >= deadline:
            return None
        time.sleep(poll)


FOLLOW_POLL = 1.0


def follow_script(profile: Profile, name: str, *, poll: float = FOLLOW_POLL) -> str:
    """``tail -F`` the run log, stopping when the job records its exit code.

    ``rcc bg logs -f`` follows a detached session, which may run forever; a
    queued job has a definite end, so watching one should end with it. The
    status file is written by the wrapper last, so its appearance means the
    log is complete.
    """
    log = quote_remote_dir(bg.log_path(profile, name))
    status = quote_remote_dir(bg.status_path(profile, name))
    return "\n".join(
        [
            f"tail -n 200 -F -- {log} &",
            "reader=$!",
            "trap 'kill \"$reader\" 2>/dev/null; true' EXIT",
            f"while [[ ! -f {status} ]]; do sleep {poll}; done",
            "sleep 0.5",
        ]
    )


def logs(profile: Profile, ref: str | int | None, *, follow: bool) -> int:
    name = resolve_name(profile, ref)
    if not follow:
        return bg.logs(profile, name, follow=False)
    return ssh.run_remote(profile, [], script=follow_script(profile, name), tty=True)


def log_path(profile: Profile, ref: str | int | None) -> str:
    return bg.log_path(profile, resolve_name(profile, ref))


# -------------------------------- rendering -------------------------------- #


def job_table(
    rows: list[dict[str, Any]], *, backend: bool = False, tokens: list[str | None] | None = None
) -> list[Text]:
    """Render ``ps`` rows (either backend) as an aligned table with a header.

    Columns follow the data: EXIT appears once a row carries an exit code,
    AFTER once a row depends on another, and every width grows to fit its
    cells, so a long job name no longer pushes its own row's GPUS/EXIT out of
    line. ``tokens`` (one per row, from the ledger) adds a JOB column for the
    rows rcc launched. A job's ``error`` (if any) is printed under its row.

    Each line is :class:`rich.text.Text`: bold titles, STATE in the job-state
    color, ``-`` dimmed, an error in red — all of which ``.plain`` drops.
    """
    if not rows:
        return []
    ids = [str(row["id"]) for row in rows]
    after = [",".join(str(dep) for dep in row.get("after") or []) or "-" for row in rows]
    columns: list[tuple[str, list[str]]] = [("ID", ids)]
    if tokens is not None and any(token for token in tokens):
        columns.append(("JOB", [str(token or "-") for token in tokens]))
    columns += [
        ("STATE", [str(row.get("state") or "-") for row in rows]),
        ("NAME", [str(row.get("name") or "-") for row in rows]),
    ]
    if backend:
        columns.append(("BACKEND", [str(row.get("backend") or "-") for row in rows]))
    columns.append(("GPUS", [describe_gpus(row.get("gpus")) for row in rows]))
    if any(row.get("exit_code") is not None for row in rows):
        columns.append(
            (
                "EXIT",
                ["-" if row.get("exit_code") is None else str(row["exit_code"]) for row in rows],
            )
        )
    if any(after_cell != "-" for after_cell in after):
        columns.append(("AFTER", after))
    widths = [max(len(title), *(len(cell) for cell in cells)) for title, cells in columns]

    def line(cells: list[str], *, header: bool = False) -> Text:
        text = Text()
        for index, (title, cell, width) in enumerate(zip((t for t, _ in columns), cells, widths)):
            if index == 0:
                text.append(" " * (width - len(cell)))  # IDs are numbers: right-aligned
            elif index:
                text.append("  ")
            if header:
                style = "bold"
            elif title == "STATE":
                style = ui.STATE_STYLES.get(cell)
            else:
                style = "dim" if cell == "-" else None
            text.append(cell, style=style)
            if index:
                text.append(" " * (width - len(cell)))
        text.rstrip()  # the last column's padding would otherwise trail
        return text

    lines = [line([title for title, _ in columns], header=True)]
    for index, row in enumerate(rows):
        lines.append(line([cells[index] for _, cells in columns]))
        if row.get("error"):
            lines.append(Text(f"{'':>{widths[0]}}  ! {row['error']}", style="red"))
    return lines
