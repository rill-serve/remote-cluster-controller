"""Slurm as an alternate backend for ``rcc queue``.

Same verbs, cluster semantics: ``add`` becomes ``sbatch --wrap``, ``ps`` merges
``squeue`` (live) with ``sacct`` (recent history), and ``wait``/``stop``/``logs``
map onto ``squeue``+``sacct``/``scancel``/``tail``.

Two properties make this a backend swap rather than a second tool:

- **The job name is the artifact name.** ``--output``/``--error`` point at
  ``.rcc-runs/<name>.log`` in ``remote_dir``, so ``rcc q logs``, ``rcc bg logs``
  and ``rcc pull`` find a Slurm job's output the same way they find a dispatcher
  job's.
- **Exit codes are the job's.** ``sbatch --wrap`` bodies end in ``exec``, so the
  batch script's exit status is the command's, which is what ``sacct``'s
  ``ExitCode`` reports and ``q wait`` propagates.

What Slurm owns, rcc does not emulate: concurrency (``q slots`` refuses),
GPU pinning (``--gpus`` must be ``any:N``, Slurm picks the devices), and job
history (``q clear`` has nothing to delete).
"""

from __future__ import annotations

import re
import shlex

from rcc import slurm
from rcc.config import Profile
from rcc.errors import RemoteError
from rcc.queue import GPU_TOKEN, RUN_DIR
from rcc.ssh import (
    check_ssh_connection,
    quote_remote_dir,
    run_remote,
    run_remote_capture,
)

# squeue/sacct field lists are fixed here (never user input) so parsing stays a
# pure function of the output; both are queried with -h/-P (no header).
SQUEUE_FIELDS = ("JobID", "Name", "State", "Elapsed", "StartTime", "NodeList", "TRES")
_SQUEUE_FORMAT = "|".join(("%i", "%j", "%T", "%M", "%S", "%N", "%b"))
SACCT_FIELDS = ("JobID", "JobName", "State", "ExitCode", "Start", "End", "AllocTRES")
# sacct takes field *names* (squeue takes %-specs); with -P they arrive pipe-joined.
_SACCT_FORMAT = ",".join(SACCT_FIELDS)
DEFAULT_LOOKBACK = "now-7days"

# Slurm state -> rcc queue state. Anything unmapped is classified by where it
# came from: a squeue row is still live, a sacct row is over.
_STATE_MAP = {
    "PENDING": "pending",
    "REQUEUED": "pending",
    "RUNNING": "running",
    "COMPLETING": "running",
    "CONFIGURING": "running",
    "RESIZING": "running",
    "SUSPENDED": "running",
    "COMPLETED": "done",
    "CANCELLED": "cancelled",
    "REVOKED": "cancelled",
    "FAILED": "failed",
    "BOOT_FAIL": "failed",
    "DEADLINE": "failed",
    "NODE_FAIL": "failed",
    "OUT_OF_MEMORY": "failed",
    "PREEMPTED": "failed",
    "TIMEOUT": "failed",
    "SPECIAL_EXIT": "failed",
}


# --------------------------------- transport -------------------------------- #


def squeue_script() -> str:
    return f'squeue -h -u "$(id -un)" --format={shlex.quote(_SQUEUE_FORMAT)}'


def sacct_script(since: str = DEFAULT_LOOKBACK) -> str:
    return (
        # sacct's -h means --help (squeue's means --noheader); noheader is -n.
        f'sacct -n -P -X -u "$(id -un)" -S {shlex.quote(since)} --format={shlex.quote(_SACCT_FORMAT)}'
    )


def _query(profile: Profile, script: str, command: str) -> str:
    result = run_remote_capture(profile, [], script=script)
    check_ssh_connection(profile, result)
    if result.returncode:
        raise RemoteError(
            result.stderr.strip() or f"{command} exited non-zero on {profile.host}",
            exit_code=result.returncode,
        )
    return result.stdout


def _table(output: str, fields: tuple[str, ...]) -> list[dict[str, str]]:
    """Parse headerless pipe output, dropping header/multi-cluster noise."""
    data = "\n".join(line for line in output.splitlines() if line.count("|") == len(fields) - 1)
    return slurm.parse_rows(data, list(fields))


def live_rows(profile: Profile) -> list[dict[str, str]]:
    return _table(_query(profile, squeue_script(), "squeue"), SQUEUE_FIELDS)


def history_rows(profile: Profile, since: str = DEFAULT_LOOKBACK) -> list[dict[str, str]]:
    rows = _table(_query(profile, sacct_script(since), "sacct"), SACCT_FIELDS)
    # Job steps ("1234.batch", "1234.0") are separate rows; the queue tracks jobs.
    return [row for row in rows if row.get("JobID", "").isdigit()]


# ---------------------------------- shaping --------------------------------- #


def map_state(state: str, *, live: bool) -> str:
    # squeue/sacct append detail ("CANCELLED by 1000", "TIMEOUT+"), so match the
    # leading token only.
    key = state.strip().upper().split(" ", 1)[0].rstrip("+")
    return _STATE_MAP.get(key, "running" if live else "done")


def parse_exit_code(value: str) -> int | None:
    """Slurm reports ``RETURN:SIGNAL``; the return code is the interesting half."""
    text = (value or "").strip().split(":", 1)[0]
    try:
        return int(text)
    except ValueError:
        return None


# squeue's %b says "gpu:2"/"gpu:a100:2"; sacct's AllocTRES says
# "gres/gpu=2"/"gres/gpu:a100=2,cpu=16". One regex reads both.
_GPU_TRES_RE = re.compile(r"(?:^|,)(?:gres/)?gpu(?::[\w.-]+)?[=:](\d+)")


def parse_gpu_request(tres: str) -> dict[str, object] | None:
    """Read the GPU request back out of a Slurm TRES field."""
    match = _GPU_TRES_RE.search(tres or "")
    return {"mode": "any", "count": int(match.group(1))} if match else None


def _base_row(profile: Profile, jid: str, name: str) -> dict[str, object]:
    return {
        "id": int(jid),
        "name": name or "-",
        "created": None,
        "started": None,
        "ended": None,
        "exit_code": None,
        "ok": None,
        "after": None,
        "gpus": None,
        "error": None,
        "state": "pending",
        "backend": "slurm",
        "log": f"{profile.remote_dir.rstrip('/')}/{RUN_DIR}/{name}.log" if name else None,
    }


def row_from_live(profile: Profile, raw: dict[str, str]) -> dict[str, object]:
    row = _base_row(profile, raw["JobID"], raw.get("Name", ""))
    state = map_state(raw.get("State", ""), live=True)
    row.update(
        {
            "state": state,
            "started": None if state == "pending" else (raw.get("StartTime") or None),
            "gpus": parse_gpu_request(raw.get("TRES", "")),
        }
    )
    return row


def row_from_history(profile: Profile, raw: dict[str, str]) -> dict[str, object]:
    # sacct spells the name field JobName; squeue (positionally mapped) spells it
    # Name. Accept either so the two readers stay interchangeable.
    row = _base_row(profile, raw["JobID"], raw.get("JobName") or raw.get("Name", ""))
    state = map_state(raw.get("State", ""), live=False)
    code = parse_exit_code(raw.get("ExitCode", ""))
    row.update(
        {
            "state": state,
            "started": raw.get("Start") or None,
            "ended": raw.get("End") or None,
            "exit_code": code,
            "gpus": parse_gpu_request(raw.get("AllocTRES", "")),
            "ok": bool(state == "done" and code in (0, None)),
        }
    )
    return row


# How many finished jobs `ps -l` shows by default; 0 means the whole window.
HISTORY_LIMIT = 20


def _collect(
    profile: Profile, *, all: bool, limit: int | None = HISTORY_LIMIT
) -> list[dict[str, object]]:
    rows: dict[int, dict[str, object]] = {}
    for raw in live_rows(profile):
        row = row_from_live(profile, raw)
        rows[row["id"]] = row
    if all:
        history = [row_from_history(profile, raw) for raw in history_rows(profile)]
        # The account's sacct window holds a whole week of *everyone's* rcc-and-
        # not-rcc jobs; only the most recent finished ones are worth listing.
        history.sort(key=lambda row: int(row["id"]), reverse=True)
        if limit:
            history = history[:limit]
        for row in history:
            rows.setdefault(row["id"], row)  # a still-live job keeps its live row
    return list(rows.values())


# running first, then what is still waiting, then what is over.
_STATE_RANK = {"running": 0, "pending": 1}


def _sort_key(row: dict[str, object]) -> tuple[int, int]:
    return (_STATE_RANK.get(str(row["state"]), 2), int(row["id"]))


# ------------------------------- submission --------------------------------- #


def command_shell(command: list[str], *, docker_gpus: bool) -> str:
    """Join an argv into a POSIX shell line for ``sbatch --wrap``.

    The Docker GPU placeholder becomes ``device=${CUDA_VISIBLE_DEVICES}`` —
    unquoted on purpose, so Slurm's allocation expands inside the job.
    """
    tokens = []
    for token in command:
        text = str(token)
        if text == GPU_TOKEN:
            if not docker_gpus:
                raise ValueError("command carries a GPU placeholder but requests no GPU")
            tokens.append("device=${CUDA_VISIBLE_DEVICES}")
        else:
            tokens.append(shlex.quote(text))
    return " ".join(tokens)


def wrap_script(spec: dict[str, object]) -> str:
    """The batch script body: env, working directory, then the command."""
    lines = ["set -e"]
    for key, value in (spec.get("env") or {}).items():
        lines.append(f"export {key}={shlex.quote(str(value))}")
    if spec.get("cwd"):
        lines.append(f"cd -- {quote_remote_dir(str(spec['cwd']))}")
    lines.append(
        "exec " + command_shell(list(spec.get("command") or []), docker_gpus=bool(spec.get("gpus")))
    )
    return "\n".join(lines)


def gres_option(gpus: dict[str, object]) -> str:
    if gpus.get("mode") != "any":
        raise RemoteError(
            "the Slurm backend allocates GPU devices itself; request them with "
            "'--gpus any:N' instead of explicit indices",
            exit_code=2,
        )
    count = int(gpus.get("count") or 1)
    return f"--gres=gpu:{count}"


def add_argv(profile: Profile, spec: dict[str, object], deps: list[str]) -> list[str]:
    """Build the sbatch invocation that replaces a queue submission."""
    log = f"{RUN_DIR}/{spec['name']}.log"
    argv = [
        "sbatch",
        f"--job-name={spec['name']}",
        f"--output={log}",
        f"--error={log}",
        "--open-mode=append",
    ]
    if deps:
        argv.append("--dependency=afterany:" + ":".join(deps))
    if spec.get("gpu_lock"):
        raise RemoteError(
            "the Slurm backend does not use GPU lock files; drop --gpu-lock "
            "(Slurm's --gres does the arbitration)",
            exit_code=2,
        )
    if spec.get("gpus"):
        argv.append(gres_option(spec["gpus"]))  # type: ignore[arg-type]
    # The profile's [slurm] defaults apply to queue tasks too; queue_sbatch_options
    # come after and win per option (see slurm.spec_options).
    extra = [str(option) for option in profile.queue_sbatch_options or ()]
    argv.extend(slurm.spec_options(profile.slurm, overrides=extra))
    argv.extend(extra)
    argv.append("--wrap=" + wrap_script(spec))
    return argv


def add(
    profile: Profile, spec: dict[str, object], *, after: list[str] | None = None
) -> dict[str, object]:
    """Submit ``spec`` through sbatch; returns ``{id, name, after, backend}``."""
    slurm.ensure_slurm(profile)
    deps = [resolve_id(profile, ref) for ref in (after or [])]
    argv = add_argv(profile, spec, deps)
    result = run_remote_capture(profile, argv)
    if result.returncode:
        raise RemoteError(
            (result.stderr or result.stdout or "").strip()
            or f"sbatch exited non-zero on {profile.host}",
            exit_code=result.returncode,
        )
    job_id = slurm.parse_job_id(result.stdout)
    if job_id is None:
        raise RemoteError(f"could not read the Slurm job id from sbatch: {result.stdout.strip()!r}")
    return {"id": int(job_id), "name": spec["name"], "after": deps, "backend": "slurm"}


# --------------------------------- queries ---------------------------------- #


def ps(
    profile: Profile, *, all: bool = False, limit: int | None = HISTORY_LIMIT
) -> dict[str, object]:
    """Queue view: live Slurm jobs, plus recent sacct history with ``all``."""
    slurm.ensure_slurm(profile)
    rows = sorted(_collect(profile, all=all, limit=limit), key=_sort_key)
    return {"slots": None, "daemon": None, "backend": "slurm", "jobs": rows}


def resolve_id(profile: Profile, ref: str | int | None, *, live_only: bool = False) -> str:
    """Resolve ``id`` / ``name`` / ``last`` to a Slurm job id.

    Names resolve against the live queue first and then recent accounting, so
    ``q wait <name>`` still works when the job finished before you asked. With
    ``live_only`` (used by ``stop``) only queued/running jobs match.
    """
    text = "" if ref is None else str(ref).strip()
    if text.isdigit():
        return text
    rows = live_rows(profile)
    if text in ("last", "-1", ""):
        if not rows:
            raise RemoteError(
                "no Slurm jobs are queued or running"
                if live_only
                else "no Slurm jobs are queued, running, or recent"
            )
        return str(max(int(row["JobID"]) for row in rows))
    matches = [row for row in rows if row.get("Name") == text]
    if not matches and not live_only:
        matches = [
            row for row in history_rows(profile) if (row.get("JobName") or row.get("Name")) == text
        ]
    if not matches:
        suffix = "queued or running " if live_only else ""
        raise RemoteError(f"no {suffix}Slurm job named {text!r}")
    return str(max(int(row["JobID"]) for row in matches))


def resolve_ref(profile: Profile, ref: str | int | None) -> str | int:
    return resolve_id(profile, ref)


def resolve_name(profile: Profile, ref: str | int | None) -> str:
    return str(status(profile, resolve_id(profile, ref))["job"]["name"])


def _find(profile: Profile, job_id: str) -> dict[str, object] | None:
    for raw in live_rows(profile):
        if raw["JobID"] == job_id:
            return row_from_live(profile, raw)
    for raw in history_rows(profile):
        if raw["JobID"] == job_id:
            return row_from_history(profile, raw)
    return None


def status(profile: Profile, ref: str | int) -> dict[str, object]:
    slurm.ensure_slurm(profile)
    job_id = resolve_id(profile, ref)
    row = _find(profile, job_id)
    if row is None:
        raise RemoteError(f"no Slurm job matching {str(ref)!r}")
    return {"id": int(job_id), "state": row["state"], "job": row}


FOLLOW_POLL = 2.0
# How long the log may take to *appear* on the login node after the batch node
# wrote it. Shared filesystems cache directory entries for tens of seconds, so
# exiting the moment sacct says COMPLETED would print nothing at all.
FOLLOW_GRACE = 60.0
# sacct's own spellings; the queue is over once one of these shows up.
_TERMINAL_STATES = (
    "COMPLETED",
    "FAILED",
    "CANCELLED*",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "NODE_FAIL",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
    "REVOKED",
    "SPECIAL_EXIT",
)


def follow_script(
    job_id: str, filename: str, *, poll: float = FOLLOW_POLL, grace: float = FOLLOW_GRACE
) -> str:
    """``tail -F`` the run log until the job is over *and* the log has settled.

    Nothing tells ``tail`` when to stop: the file is written by the batch script,
    not by Slurm, so poll sacct for the job's state. Because the batch node's
    writes can take many seconds to show up on a login node (shared-filesystem
    attribute caching), keep following after the terminal state until the log
    has appeared and stopped growing — otherwise a short job's whole output is
    lost. A purged job (no sacct row for a while) also ends the follow.
    """
    states = "|".join(_TERMINAL_STATES)
    log = shlex.quote(filename)
    return "\n".join(
        [
            # 2>/dev/null: "cannot open" is expected while the job is still queued.
            f"tail -n 200 -F -- {log} 2>/dev/null &",
            "reader=$!",
            f'[[ -f {log} ]] || printf "%s\\n" "waiting for {filename} to appear '
            f'(a shared filesystem can lag well behind the compute node)" >&2',
            "trap 'kill \"$reader\" 2>/dev/null; true' EXIT",
            "blank=0",
            "while :; do",
            f"  state=$(sacct -j {job_id} -X -n -P --format=State 2>/dev/null | head -1)",
            '  if [[ -z "$state" ]]; then',
            "    blank=$((blank + 1))",
            "    [[ $blank -ge 15 ]] && break",
            "  else",
            "    blank=0",
            f'    case "$state" in {states}) break;; esac',
            "  fi",
            f"  sleep {poll}",
            "done",
            "# Wait for the log to show up here, then for it to stop growing.",
            f"deadline=$(( $(date +%s) + {int(grace)} ))",
            "size=-1",
            "settled=0",
            "while (( $(date +%s) < deadline )); do",
            f"  now=$(stat -c %s -- {log} 2>/dev/null || echo -1)",
            "  if (( now >= 0 )); then",
            "    if (( now == size )); then settled=$((settled + 1)); else settled=0; fi",
            "    size=$now",
            "    (( settled >= 3 )) && break",
            "  fi",
            "  sleep 1",
            "done",
            "if (( size < 0 )); then",
            f'  printf "%s\\n" "no log at {filename} yet; the filesystem may still be catching up" >&2',
            "fi",
            "sleep 0.5",
        ]
    )


def logs(profile: Profile, ref: str | int | None, *, follow: bool) -> int:
    job_id = resolve_id(profile, ref)
    row = _find(profile, job_id)
    if row is None:
        raise RemoteError(f"no Slurm job matching {str(ref)!r}")
    filename = f"{RUN_DIR}/{row['name']}.log"
    if not follow:
        return slurm.tail(profile, job_id, follow=False, filename=filename)
    return run_remote(profile, [], script=follow_script(job_id, filename), tty=True)


def wait(profile: Profile, ref: str | int | None, *, timeout: float | None = None) -> int | None:
    """Block until Slurm reports the job finished; None means we timed out."""
    job_id = resolve_id(profile, ref)
    if _find(profile, job_id) is None:
        raise RemoteError(f"no Slurm job matching {str(ref)!r}")
    code = slurm.wait(profile, job_id, timeout=timeout)
    if timeout is not None and code == 124:
        return None
    return code


def stop(profile: Profile, refs: list[str], *, all: bool = False) -> list[int]:
    if all:
        raise RemoteError(
            "cancelling every job is not something rcc will guess at on a Slurm "
            "cluster (it would take down jobs rcc never submitted); list them with "
            "'rcc q ps' and cancel the ids you mean",
            exit_code=2,
        )
    if not refs:
        raise RemoteError("pass a Slurm job id or name")
    ids = [resolve_id(profile, ref, live_only=True) for ref in refs]
    slurm.ensure_slurm(profile)
    for job_id in ids:
        code = slurm.cancel(profile, job_id)
        if code != 0:
            raise RemoteError(f"scancel {job_id} exited non-zero", exit_code=code)
    return [int(job_id) for job_id in ids]


def clear(profile: Profile) -> list[int]:
    """Nothing to delete: Slurm owns the accounting history, not rcc."""
    return []


def slots(profile: Profile, value: int | None = None) -> int:
    raise RemoteError(
        "the Slurm backend does not have rcc slots: concurrency comes from the "
        "partition/QOS. Set them in the profile's [slurm] table or with "
        'queue_sbatch_options (e.g. ["--partition=gpu", "--qos=normal"]), or by your '
        "cluster policy",
        exit_code=2,
    )
