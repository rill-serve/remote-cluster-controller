"""``rcc pilot`` and ``rcc q ... --pilot``: a queue that runs inside one Slurm allocation.

Many agents sharing one cluster account each holding their own Slurm job is
slow (every job waits in the scheduler queue) and, on sites with per-user job
caps, blocking (one long job holds the only slot). A *pilot* is one allocation
whose batch step runs rcc's dispatcher (:mod:`rcc._remote_pilot`); agents
enqueue tasks into the pilot's spool on the shared filesystem and the
dispatcher runs them back to back with ``srun --overlap`` on the allocation's
nodes.

This module is the client half: it resolves the profile's ``[pilot]`` table,
writes the batch script, submits it, and drives the spool through the same
``python3 -c <source> MODE JSON`` trick the built-in queue uses (no rcc install
on the cluster, no daemon outside the allocation).
"""

from __future__ import annotations

import dataclasses
import json
import shlex
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rcc import _remote_pilot as remote
from rcc import bg, ssh
from rcc.config import PilotLimits, PilotSpec, Profile
from rcc.errors import RemoteError, UsageError
from rcc.runplan import auto_name, resolve_env
from rcc.ssh import check_ssh_connection, quote_remote_dir, raise_for_remote

DEFAULT_NAME = "main"
JOB_PREFIX = "rcc-pilot-"
SPOOL_TOKEN = "@@RCC_PILOT_SPOOL@@"  # the pilot's own directory, <root>/<name>
ROOT_TOKEN = "@@RCC_PILOT_ROOT@@"  # the spool root; both are expanded on the cluster
TERMINAL = frozenset(remote.TERMINAL)
INTERRUPTED = 125  # the `job wait` code for "preempted and not requeued"


# --------------------------------- settings --------------------------------- #


def spec_for(profile: Profile, **overrides: Any) -> PilotSpec:
    """The profile's ``[pilot]`` table with the non-None CLI ``overrides`` applied."""
    base = profile.pilot or PilotSpec()
    changes = {key: value for key, value in overrides.items() if value is not None}
    return dataclasses.replace(base, **changes)


def spool_root(profile: Profile) -> str:
    spec = profile.pilot or PilotSpec()
    return spec.spool or f"{profile.remote_dir.rstrip('/')}/.rcc-pilot"


def seconds(text: str, what: str = "duration") -> int:
    try:
        return remote.parse_duration(text)
    except ValueError as exc:
        raise UsageError(f"{what}: cannot parse {text!r} (use HH:MM:SS, MM, 90s, 2h)") from exc


def limits_for(spec: PilotSpec) -> PilotLimits:
    return spec.limits.get(spec.partition or "", PilotLimits())


def check_static_limits(spec: PilotSpec) -> None:
    """Refuse a pilot shape the partition's limits would leave pending forever."""
    limits = limits_for(spec)
    walltime = seconds(spec.time, "--time")
    if limits.max_time and walltime > seconds(limits.max_time, "max_time"):
        raise UsageError(
            f"--time {spec.time} exceeds partition {spec.partition}'s max_time {limits.max_time}"
        )
    if limits.max_node_minutes and spec.nodes * walltime / 60 > limits.max_node_minutes:
        raise UsageError(
            f"{spec.nodes} node(s) x {spec.time} exceeds partition {spec.partition}'s "
            f"max_node_minutes {limits.max_node_minutes} (the job would pend forever)"
        )


# --------------------------------- transport -------------------------------- #


def source() -> str:
    return Path(remote.__file__).read_text(encoding="utf-8")


def call(profile: Profile, mode: str, options: dict[str, Any]) -> dict[str, Any]:
    """Run one spool operation on the login node and decode its JSON reply."""
    spec = profile.pilot or PilotSpec()
    options = {"spool": spool_root(profile), **options}
    argv = [spec.python, "-c", source(), mode, json.dumps(options)]
    result = ssh.run_remote_capture(profile, argv, cwd="/")
    raise_for_remote(
        profile, result, f"{spec.python} (the rcc pilot spool)", default=f"pilot {mode} failed"
    )
    text = (result.stdout or "").strip()
    try:
        return json.loads(text) if text else {}
    except ValueError as exc:
        raise RemoteError(f"invalid pilot response from {profile.host}") from exc


def _squeue(profile: Profile, args: str) -> list[list[str]]:
    """``squeue -h -u $USER <args>`` rows, ``|``-split."""
    result = ssh.run_remote_capture(profile, [], script=f'squeue -h -u "$USER" {args}')
    raise_for_remote(profile, result, "squeue", default="squeue failed")
    return [line.split("|") for line in (result.stdout or "").splitlines() if line.strip()]


# ------------------------------- pilot lifecycle ---------------------------- #


def dispatcher_options(spec: PilotSpec, name: str) -> dict[str, Any]:
    """What the dispatcher inside the allocation needs (it never reads config.toml)."""
    limits = limits_for(spec)
    return {
        "spool": ROOT_TOKEN,
        "name": name,
        "time": spec.time,
        "partition": spec.partition,
        "gpus_per_node": spec.gpus_per_node,
        "slots_per_node": spec.slots_per_node,
        "idle_timeout": spec.idle_timeout,
        "margin": spec.margin,
        "default_task_time": seconds(spec.default_task_time, "default_task_time"),
        "resubmit": spec.resubmit,
        "image_flag": spec.image_flag,
        "visible_devices_env": spec.visible_devices_env,
        "srun_options": list(spec.srun_options),
        "limits": {
            "max_running": limits.max_running,
            "max_submitted": limits.max_submitted,
        },
    }


def sbatch_script(spec: PilotSpec, name: str) -> str:
    """The pilot's batch script; ``@@RCC_PILOT_SPOOL@@`` is filled in on the cluster."""
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={JOB_PREFIX}{name}",
        f"#SBATCH --nodes={spec.nodes}",
        f"#SBATCH --time={spec.time}",
        f"#SBATCH --output={SPOOL_TOKEN}/pilot-%j.log",
        "#SBATCH --open-mode=append",
        # A failed node must not end the allocation: the dispatcher marks it bad
        # and keeps running tasks on the others.
        "#SBATCH --no-kill",
    ]
    if spec.partition:
        lines.append(f"#SBATCH --partition={spec.partition}")
    if spec.account:
        lines.append(f"#SBATCH --account={spec.account}")
    if spec.requeue is not None:
        lines.append("#SBATCH --requeue" if spec.requeue else "#SBATCH --no-requeue")
    lines += [f"#SBATCH {option}" for option in spec.sbatch_options]
    options = json.dumps(dispatcher_options(spec, name), sort_keys=True)
    lines.append(
        f"exec {shlex.quote(spec.python)} {SPOOL_TOKEN}/pilot.py pilot {shlex.quote(options)}"
    )
    return "\n".join(lines) + "\n"


@dataclass
class StartResult:
    job: str
    spool: str
    name: str
    warnings: list[str] = field(default_factory=list)


def start(profile: Profile, spec: PilotSpec, name: str, *, force: bool = False) -> StartResult:
    """Submit the pilot after checking one-pilot-per-name and the partition limits."""
    if not name or "/" in name or name.startswith("."):
        raise UsageError(f"bad pilot name {name!r}")
    check_static_limits(spec)
    rows = _squeue(profile, "-o '%i|%j|%T|%P'")
    mine = [row for row in rows if len(row) >= 2 and row[1] == JOB_PREFIX + name]
    if mine:
        raise UsageError(
            f"pilot {name!r} is already in the queue as job {mine[0][0]} ({mine[0][2]}); "
            "enqueue with `rcc q add --pilot` or stop it first"
        )
    limits = limits_for(spec)
    in_partition = [row for row in rows if len(row) >= 4 and row[3] == (spec.partition or row[3])]
    warnings: list[str] = []
    for label, cap in (
        ("max_running", limits.max_running),
        ("max_submitted", limits.max_submitted),
    ):
        if cap and len(in_partition) + 1 > cap:
            message = (
                f"{label}={cap} for partition {spec.partition}: {len(in_partition)} job(s) of this "
                f"user already there ({', '.join(row[0] for row in in_partition)})"
            )
            if not force:
                raise UsageError(message + "; pass --force to submit anyway")
            warnings.append(message)
    script = sbatch_script(spec, name)
    installed = call(profile, "install", {"name": name, "source": source(), "sbatch": script})
    spool = str(installed["spool"])
    result = ssh.run_remote_capture(profile, ["sbatch", "--parsable", str(installed["sbatch"])])
    raise_for_remote(profile, result, "sbatch", default="sbatch rejected the pilot")
    job = (result.stdout or "").strip().splitlines()[-1].split(";")[0]
    call(
        profile, "event", {"name": name, "event": {"action": "submitted", "job": job, "by": "rcc"}}
    )
    return StartResult(job=job, spool=spool, name=name, warnings=warnings)


def info(profile: Profile, name: str) -> dict[str, Any]:
    payload = call(profile, "info", {"name": name})
    jobs = [str(job) for job in payload.get("jobs") or [] if job]
    states: dict[str, dict[str, str]] = {}
    if jobs:
        for row in _squeue(profile, f"-j {','.join(jobs)} -o '%i|%T|%M|%L|%R|%N'"):
            if len(row) >= 6:
                states[row[0]] = {
                    "state": row[1],
                    "elapsed": row[2],
                    "left": row[3],
                    "reason": row[4],
                    "nodes": row[5],
                }
    payload["slurm"] = states
    payload["name"] = name
    return payload


def wait_running(
    profile: Profile, name: str, job: str, *, timeout: float | None = None, poll: float = 10.0
) -> dict[str, str] | None:
    """Block until pilot ``job`` is RUNNING; its squeue row, or None on timeout."""
    deadline = time.monotonic() + timeout if timeout is not None else None
    while True:
        row = info(profile, name)["slurm"].get(job)
        if row is None:
            raise RemoteError(
                f"pilot job {job} left the queue before it started (rcc job status {job})"
            )
        if row["state"] == "RUNNING":
            return row
        if deadline is not None and time.monotonic() >= deadline:
            return None
        time.sleep(poll)


def drain(profile: Profile, name: str) -> None:
    call(profile, "event", {"name": name, "event": {"action": "drain", "by": "rcc"}})


def cancel_jobs(profile: Profile, name: str) -> list[str]:
    """``scancel`` this pilot's jobs: only ids its own spool recorded *and* that
    squeue lists under this user with the pilot's job name — never anyone else's."""
    recorded = {str(job) for job in call(profile, "info", {"name": name}).get("jobs") or [] if job}
    live = {row[0] for row in _squeue(profile, f"-n {JOB_PREFIX}{name} -o '%i'") if row}
    targets = sorted(recorded & live)
    if targets:
        result = ssh.run_remote_capture(profile, ["scancel", *targets])
        check_ssh_connection(profile, result)
        if result.returncode != 0:
            raise RemoteError(f"scancel failed: {(result.stderr or '').strip()}")
    return targets


def list_pilots(profile: Profile) -> dict[str, Any]:
    payload = call(profile, "list", {"name": ""})
    rows = _squeue(profile, "-o '%i|%j|%T|%M|%L|%P'")
    payload["slurm"] = [
        {
            "job": row[0],
            "name": row[1],
            "state": row[2],
            "elapsed": row[3],
            "left": row[4],
            "partition": row[5],
        }
        for row in rows
        if len(row) >= 6 and row[1].startswith(JOB_PREFIX)
    ]
    return payload


# ---------------------------------- tasks ----------------------------------- #


@dataclass(frozen=True)
class TaskOptions:
    argv: list[str]
    shell: str | None = None
    name: str | None = None
    env: list[str] = field(default_factory=list)
    env_file: Path | None = None
    cwd: str | None = None
    owner: str | None = None
    nodes: int = 1
    gpus: str | None = None
    time: str | None = None
    exclusive: bool = False
    head: bool = False
    preflight: str | None = None
    image: str | None = None
    after: list[str] = field(default_factory=list)


def parse_gpus(raw: str | None) -> int | None:
    if raw is None:
        return None
    text = raw.strip()
    for prefix in ("any:", "auto:"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    if text in ("any", "auto"):
        text = "1"
    if not text.isdigit():
        raise UsageError(f"--gpus with --pilot is a per-node count (N or any:N), got {raw!r}")
    return int(text)


def task_spec(profile: Profile, options: TaskOptions) -> dict[str, Any]:
    """The task record the spool stores: argv command, env, placement, hooks."""
    if options.shell is None and not options.argv:
        raise UsageError("missing remote command (use -- to separate, or -s for a shell snippet)")
    if options.shell is not None and options.argv:
        raise UsageError("-s/--shell cannot be combined with extra positional arguments")
    if options.nodes < 1:
        raise UsageError("--nodes must be >= 1")
    command = ["bash", "-lc", options.shell] if options.shell is not None else list(options.argv)
    spec: dict[str, Any] = {
        "name": bg.sanitize(options.name or auto_name(options.shell, options.argv)),
        "command": command,
        "env": resolve_env(dict(profile.env), options.env, options.env_file),
        "cwd": bg.resolve_cwd(profile.remote_dir, options.cwd),
        "owner": options.owner or "default",
        "nodes": options.nodes,
        "gpus": parse_gpus(options.gpus),
        "exclusive": options.exclusive,
        "head": options.head,
        "after": list(options.after),
    }
    if options.time is not None:
        spec["time"] = seconds(options.time, "--time")
    if options.preflight:
        spec["preflight"] = options.preflight
    if options.image:
        spec["image"] = options.image
    return spec


def add(profile: Profile, name: str, spec: dict[str, Any]) -> dict[str, Any]:
    return call(profile, "submit", {"name": name, "task": spec})


def ps(profile: Profile, name: str, *, all: bool = False) -> dict[str, Any]:
    return call(profile, "ps", {"name": name, "all": all})


def status(profile: Profile, name: str, ref: str | int | None) -> dict[str, Any]:
    return call(profile, "status", {"name": name, "ref": str(ref) if ref is not None else "last"})


def stop(profile: Profile, name: str, refs: list[str], *, all: bool = False) -> list[int]:
    return [
        int(t)
        for t in call(profile, "cancel", {"name": name, "refs": refs, "all": all})["requested"]
    ]


def attempts(profile: Profile, name: str) -> list[dict[str, Any]]:
    return list(call(profile, "attempts", {"name": name}).get("attempts") or [])


def exit_code(row: dict[str, Any]) -> int:
    """A finished task's code: its own, 124 for a timeout, 143 if cancelled before exiting."""
    code = row.get("exit_code")
    if isinstance(code, int):
        return code
    return 124 if row.get("state") == "timeout" else 143


def wait(
    profile: Profile,
    name: str,
    ref: str | int | None,
    *,
    timeout: float | None = None,
    poll: float = 5.0,
) -> int | None:
    """The task's exit code once it finishes; None on timeout.

    An interrupted task goes back to the queue and waits for the pilot to come
    back (requeue, resubmit). If no dispatcher is alive and Slurm has no pilot
    job of this name either, nothing will ever run it: :data:`INTERRUPTED`.
    """
    target = status(profile, name, ref)["id"]
    deadline = time.monotonic() + timeout if timeout is not None else None
    while True:
        info = status(profile, name, target)
        if info["state"] in TERMINAL:
            return exit_code(info["job"])
        beat = (info.get("pilot") or {}).get("heartbeat") or {}
        if info["state"] == "pending" and info["job"].get("requeued") and not beat.get("alive"):
            if not _squeue(profile, f"-n {JOB_PREFIX}{name} -o '%i'"):
                attempt = (info["job"].get("attempts") or [{}])[-1]
                print(
                    f"task {target} was interrupted ({attempt.get('reason') or 'pilot ended'}) "
                    f"and no pilot {name!r} is running or queued to re-run it",
                    file=sys.stderr,
                )
                return INTERRUPTED
        if deadline is not None and time.monotonic() >= deadline:
            return None
        time.sleep(poll)


def logs_script(row: dict[str, Any], *, follow: bool, poll: float = 1.0) -> str:
    """Print (or follow) an attempt's preflight log, stdout and stderr."""
    out = row.get("out")
    if not out:
        return "echo 'the task has not started yet' >&2"
    stem = str(out)[: -len(".out")]
    files = " ".join(quote_remote_dir(f"{stem}.{ext}") for ext in ("preflight.log", "out", "err"))
    if not follow:
        # A failed preflight leaves no .out/.err: show what exists, never fail on what does not.
        return f'for f in {files}; do [ -f "$f" ] && tail -v -n 200 -- "$f"; done; true'
    status = quote_remote_dir(f"{stem}.status")
    return "\n".join(
        [
            f"tail -n 200 -F -- {files} 2>/dev/null &",
            "reader=$!",
            "trap 'kill \"$reader\" 2>/dev/null; true' EXIT",
            f"while [[ ! -f {status} ]]; do sleep {poll}; done",
            "sleep 1",
        ]
    )


def logs(profile: Profile, name: str, ref: str | int | None, *, follow: bool) -> int:
    row = status(profile, name, ref)["job"]
    while follow and not row.get("out"):
        time.sleep(5)  # -f on a queued task starts printing once it is dispatched
        row = status(profile, name, row["id"])["job"]
    return ssh.run_remote(profile, [], script=logs_script(row, follow=follow), tty=follow)


# --------------------------------- rendering -------------------------------- #


def _cell(value: Any) -> str:
    if value is None or value == [] or value == "":
        return "-"
    if isinstance(value, list):
        return ",".join(str(v) for v in value)
    return str(value)


def _duration(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "-"
    minutes, secs = divmod(int(value), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def occupancy_lines(beat: dict[str, Any]) -> list[str]:
    """One line per allocated node: the tasks on it, free GPUs, or why it is skipped."""
    view = beat.get("occupancy") or {}
    if not view:
        return []
    gpn = int(beat.get("gpus_per_node") or 0)
    width = max(len(node) for node in view)
    lines = []
    for node in beat.get("nodes") or sorted(view):
        slot = view.get(node) or {}
        if slot.get("bad"):
            lines.append(f"{node:<{width}}  bad   {slot['bad']}")
            continue
        tasks = slot.get("tasks") or []
        what = "excl" if slot.get("exclusive") else ("busy" if tasks else "free")
        ids = ("task " + ",".join(str(t) for t in tasks)) if tasks else "-"
        gpus = f"gpus free {len(slot.get('free_gpus') or [])}/{gpn}" if gpn else ""
        lines.append(f"{node:<{width}}  {what:<4}  {ids:<12}  {gpus}".rstrip())
    return lines


def task_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    columns = [
        "ID",
        "STATE",
        "NAME",
        "OWNER",
        "NODES",
        "GPUS",
        "TIME",
        "EXCL",
        "TRY",
        "EXIT",
        "WHERE",
    ]
    table = [columns]
    for row in rows:
        table.append(
            [
                str(row.get("id")),
                _cell(row.get("state")),
                _cell(row.get("name")),
                _cell(row.get("owner")),
                _cell(row.get("nodes")),
                _cell(row.get("gpus")),
                _duration(row.get("time")),
                "x" if row.get("exclusive") else "-",
                str(row.get("attempt") or 0),
                _cell(row.get("exit_code")),
                _cell(row.get("placed")),
            ]
        )
    widths = [max(len(line[i]) for line in table) for i in range(len(columns))]
    return [
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in table
    ]


def attempt_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    table = [["ID", "TRY", "NAME", "OWNER", "STATE", "EXIT", "JOB", "NODES", "START", "END"]]
    for row in rows:
        table.append(
            [
                str(row.get("id")),
                str(row.get("attempt")),
                _cell(row.get("name")),
                _cell(row.get("owner")),
                _cell(row.get("state")),
                _cell(row.get("exit_code")),
                _cell(row.get("job")),
                _cell(row.get("nodes")),
                _cell(remote._iso(row.get("start"))),
                _cell(remote._iso(row.get("end"))),
            ]
        )
    widths = [max(len(line[i]) for line in table) for i in range(len(table[0]))]
    return [
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in table
    ]
