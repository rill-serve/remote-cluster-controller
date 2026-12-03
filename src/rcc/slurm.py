"""Slurm job management for ``rcc job``.

This module holds the (testable) business logic; :mod:`rcc.commands.job` is a
thin typer wrapper. The whole point (see issue #1) is that the user never has
to type or shell-quote a Slurm ``--format=`` value, a ``$USER`` expansion, or a
pipeline: rcc composes the remote command and streams the result back.
"""

from __future__ import annotations

import csv
import dataclasses
import re
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass

from rcc import slurm_states as states, ssh
from rcc.config import Profile, SlurmSpec
from rcc.errors import RemoteError
from rcc.ssh import (
    check_ssh_connection,
    not_installed_error,
    raise_for_remote,
)


SACCT_FORMAT = "JobID,JobName,Partition,State,Elapsed,ExitCode,Reason,Start,End"

_SQUEUE_TABLE_COLUMNS = {
    "JobID": "%i",
    "Name": "%j",
    "Partition": "%P",
    "State": "%T",
    "Time": "%M",
    "NodeList": "%N",
}
_SQUEUE_COLUMNS = {
    **_SQUEUE_TABLE_COLUMNS,
    "Reason": "%r",
    "TimeLimit": "%l",
    "StartTime": "%S",
    "Dependency": "%E",
    "Account": "%a",
    "SubmitTime": "%V",
    "NumNodes": "%D",
}
_SQUEUE_START_COLUMNS = {"JobID": "%i", "StartTime": "%S"}
# Job names may contain pipes, commas, and spaces.
_SQUEUE_SEPARATOR = "\x1f"

# Slurm's default stdout/stderr file is slurm-%j.out, written in the job's
# submit directory (== remote_dir under rcc). %j -> JOBID.
DEFAULT_LOG_PATTERN = "slurm-{job_id}.out"

_SBATCH_ID_RE = re.compile(r"Submitted batch job (\d+)")


def parse_job_id(sbatch_output: str) -> str | None:
    """Extract the allocated JOBID from sbatch stdout, or None if unrecognized."""
    match = _SBATCH_ID_RE.search(sbatch_output)
    return match.group(1) if match else None


def submit_argv(
    script: str,
    extra_env: list[tuple[str, str]] | None = None,
    *,
    wait: bool = False,
    dependency: str | None = None,
    partition: str | None = None,
    qos: str | None = None,
    requeue: bool | None = None,
    signal: str | None = None,
) -> list[str]:
    """Build the sbatch argv for ``job submit``.

    ``partition``/``qos``/``requeue``/``signal`` are passed through verbatim.
    sbatch command-line options override the script's ``#SBATCH`` directives, so
    a profile or CLI flag can target a preemptible partition (``-p preempt``),
    ask Slurm to requeue the job after preemption (``--requeue``) and request a
    warning signal before the kill (``--signal=B:USR1@120``) without editing the
    script. ``requeue=None`` omits the flag and leaves the cluster default alone.
    """
    argv: list[str] = ["sbatch"]
    argv.extend(_slurm_field_options(partition, qos, requeue, signal))
    if extra_env:
        exports = ",".join(f"{key}={value}" for key, value in extra_env)
        argv.append(f"--export=ALL,{exports}")
    if dependency:
        argv.append(f"--dependency={dependency}")
    if wait:
        argv.append("--wait")
    argv.append(script)
    return argv


def cancel_argv(job_id: str) -> list[str]:
    return ["scancel", job_id]


def stream_failure_message(code: int, tool: str, host: str) -> str:
    """Message for a streamed remote command that failed (its stderr was shown live).

    Streaming verbs cannot use ``raise_for_remote`` (nothing was captured), so
    the exit code alone carries the classification; 127 still gets the hint.
    """
    if code == 127:
        return f"{tool} does not appear to be installed on {host} (exit 127)"
    return f"{tool} exited non-zero"


# --------------------------------------------------------------------------- #
# The [slurm] profile fields as sbatch options — shared by `job submit` and
# the Slurm backend of `rcc queue`, so one profile drives every submission.
# --------------------------------------------------------------------------- #

# sbatch option names (long and short) that carry each [slurm] field; used to
# let free-form options (queue_sbatch_options) override the spec per option
# instead of relying on sbatch's last-occurrence behaviour.
_SPEC_OPTION_NAMES: dict[str, tuple[str, ...]] = {
    "partition": ("--partition", "-p"),
    "qos": ("--qos", "-q"),
    "requeue": ("--requeue", "--no-requeue"),
    "signal": ("--signal",),
}


def _slurm_field_options(
    partition: str | None, qos: str | None, requeue: bool | None, signal: str | None
) -> list[str]:
    """The four [slurm] fields as sbatch options, in a fixed order; None omits."""
    out: list[str] = []
    if partition:
        out.append(f"--partition={partition}")
    if qos:
        out.append(f"--qos={qos}")
    if requeue is True:
        out.append("--requeue")
    elif requeue is False:
        out.append("--no-requeue")
    if signal:
        out.append(f"--signal={signal}")
    return out


def spec_options(spec: SlurmSpec | None, *, overrides: Sequence[str] = ()) -> list[str]:
    """sbatch options for a profile's ``[slurm]`` defaults.

    ``overrides`` are free-form sbatch options (``queue_sbatch_options``) that
    win per option: a ``--partition=``/``-p`` among them drops the spec's
    partition, ``--no-requeue`` drops its ``requeue``, and so on. Everything the
    overrides don't name is kept. Empty for a missing or empty spec.
    """
    spec = spec or SlurmSpec()
    taken = overridden_fields(overrides)
    return _slurm_field_options(
        spec.partition if "partition" not in taken else None,
        spec.qos if "qos" not in taken else None,
        spec.requeue if "requeue" not in taken else None,
        spec.signal if "signal" not in taken else None,
    )


def overridden_fields(options: Sequence[str]) -> set[str]:
    """Which ``[slurm]`` fields the free-form sbatch ``options`` already set.

    Recognizes ``--name=value``, ``--name value`` and the short forms ``-p``/
    ``-q`` (with the value attached or separate); only the option *name*
    matters. Unknown options are ignored.
    """
    by_name = {name: field for field, names in _SPEC_OPTION_NAMES.items() for name in names}
    taken: set[str] = set()
    for raw in options:
        token = str(raw).strip()
        if not token.startswith("-"):
            continue
        name = token.split("=", 1)[0] if token.startswith("--") else token[:2]
        field = by_name.get(name)
        if field:
            taken.add(field)
    return taken


def sacct_argv(job_id: str) -> list[str]:
    return ["sacct", "-j", job_id, f"--format={SACCT_FORMAT}"]


def squeue_script(*, start: bool = False) -> str:
    """Query the remote user's jobs with an explicit headerless Slurm format."""
    columns = _SQUEUE_START_COLUMNS if start else _SQUEUE_COLUMNS
    format_arg = shlex.quote(_SQUEUE_SEPARATOR.join(columns.values()))
    start_args = " --start --states=PENDING" if start else ""
    return f'squeue -h -u "$(id -un)"{start_args} --format={format_arg}'


def tail_argv(job_id: str, *, follow: bool, filename: str | None) -> list[str]:
    name = filename or DEFAULT_LOG_PATTERN.format(job_id=job_id)
    if follow:
        return ["tail", "-f", name]
    return ["tail", "-n", "100", name]


def ensure_slurm(profile: Profile) -> None:
    """Explicit check that ``sbatch`` is on the remote PATH (one round trip).

    The verbs no longer call this before every command; they classify the
    command's own exit instead (``rcc.ssh.raise_for_remote``). Kept for an
    explicit "is this a Slurm host?" and for callers that want the hint up front.
    """
    result = ssh.run_remote_capture(profile, ["command", "-v", "sbatch"])
    if result.returncode == 0:
        return
    check_ssh_connection(profile, result)
    stderr = (result.stderr or "").strip()
    if result.returncode == 1 and not stderr:
        raise RemoteError(
            f"Slurm does not appear to be installed on {profile.host} "
            f"(sbatch not found). Is this an HPC login node?",
            exit_code=127,
        )
    detail = f": {stderr}" if stderr else ""
    raise RemoteError(
        f"could not check Slurm on {profile.host}{detail}", exit_code=result.returncode
    )


@dataclass(frozen=True)
class SubmitResult:
    exit_code: int
    job_id: str | None = None  # parsed JOBID; None for --wait (streamed) or unrecognized output


def submit_result(
    profile: Profile,
    script: str,
    extra_env: list[tuple[str, str]] | None = None,
    *,
    wait: bool = False,
    dependency: str | None = None,
    partition: str | None = None,
    qos: str | None = None,
    requeue: bool | None = None,
    signal: str | None = None,
) -> SubmitResult:
    """Submit and report both the exit code and the parsed JOBID.

    Prints the ``Submitted batch job <id>`` line (or sbatch's raw output if
    unrecognized) exactly as before, so :func:`submit_with_retry` can learn the
    id without re-parsing what it printed.
    """
    argv = submit_argv(
        script,
        extra_env,
        wait=wait,
        dependency=dependency,
        partition=partition,
        qos=qos,
        requeue=requeue,
        signal=signal,
    )
    if wait:
        # sbatch --wait blocks until the job completes and exits with the job's
        # exit code. Stream (don't capture) so the user sees the JOBID at once
        # and can interrupt the wait; propagate the exit code to close the
        # submit -> monitor loop.
        return SubmitResult(exit_code=ssh.run_remote(profile, argv))
    result = ssh.run_remote_capture(profile, argv)
    if result.returncode != 0:
        check_ssh_connection(profile, result)
        missing = not_installed_error(profile, result, "Slurm (sbatch)")
        if missing is not None:
            raise missing
        sys.stderr.write(result.stderr)
        return SubmitResult(exit_code=result.returncode)
    job_id = parse_job_id(result.stdout)
    if job_id is not None:
        print(f"Submitted batch job {job_id}")
    else:
        # Unrecognized sbatch output — surface it verbatim rather than swallow it.
        sys.stdout.write(result.stdout)
    return SubmitResult(exit_code=0, job_id=job_id)


def submit(
    profile: Profile,
    script: str,
    extra_env: list[tuple[str, str]] | None = None,
    *,
    wait: bool = False,
    dependency: str | None = None,
    partition: str | None = None,
    qos: str | None = None,
    requeue: bool | None = None,
    signal: str | None = None,
) -> int:
    """Exit-code view of :func:`submit_result`."""
    return submit_result(
        profile,
        script,
        extra_env,
        wait=wait,
        dependency=dependency,
        partition=partition,
        qos=qos,
        requeue=requeue,
        signal=signal,
    ).exit_code


def list_jobs(profile: Profile, *, start: bool = False) -> int:
    rows = list_jobs_json(profile, start=start)
    columns = list(_SQUEUE_TABLE_COLUMNS)
    if start:
        columns.append("StartTime")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows([row[column] for column in columns] for row in rows)
    return 0


def status(profile: Profile, job_id: str) -> int:
    return ssh.run_remote(profile, sacct_argv(job_id))


def tail(profile: Profile, job_id: str, *, follow: bool, filename: str | None) -> int:
    # No Slurm detection: `tail` is universal, and a missing log file is
    # already reported clearly by tail itself.
    return ssh.run_remote(profile, tail_argv(job_id, follow=follow, filename=filename), tty=follow)


def cancel(profile: Profile, job_id: str) -> int:
    return ssh.run_remote(profile, cancel_argv(job_id))


def update(profile: Profile, job_id: str, dependency: str) -> int:
    return ssh.run_remote(
        profile, ["scontrol", "update", f"JobId={job_id}", f"Dependency={dependency}"]
    )


# --------------------------------------------------------------------------- #
# job wait: poll squeue, then classify the final state via sacct (issue #2 P2)
# --------------------------------------------------------------------------- #

# State semantics (what is COMPLETED, what is PREEMPTED, decorated spellings
# like "CANCELLED by 1000") live in rcc.slurm_states; this module only decides
# what they mean for rcc's exit codes.

# rcc exit code for "the job was preempted and *not* requeued" — the job is gone
# and needs a resubmit. Kept distinct from 0 (ok), 124 (wait timeout), 127 (Slurm
# missing) and the job's own exit code so a wrapper can resubmit on exactly this
# condition. GNU timeout(1) reserves 125 only for its own internal failure, so a
# collision is practically nil.
PREEMPTED_EXIT_CODE = 125


@dataclass(frozen=True)
class JobOutcome:
    state: str | None
    exit_code: int | None  # raw numeric portion of sacct ExitCode (before ':'N)
    raw: str
    signal: int | None = None  # the ':N' portion — the signal that ended the job, if any
    reason: str | None = None  # sacct Reason (Priority, Preempted, None, ...)
    preempted_count: int = 0  # PREEMPTED attempts before this (final) one
    attempts: int = 1  # allocation rows sacct returned (requeues + 1)

    @property
    def ok(self) -> bool:
        return states.is_ok(self.state)

    @property
    def preempted(self) -> bool:
        """The *final* attempt was preempted, i.e. the job was not requeued."""
        return states.is_preempted(self.state)


def squeue_state_argv(job_id: str) -> list[str]:
    """One state per line for a job (-h suppresses the header). Empty if the job
    has left the queue (finished/cancelled)."""
    return ["squeue", "-j", job_id, "-h", "-o", "%T"]


def sacct_outcome_argv(job_id: str) -> list[str]:
    """One row per *allocation attempt* of ``job_id``, no header, ``|``-separated.

    ``-X`` (``--allocations``) drops the ``.batch``/``.extern`` step rows so
    every line is an attempt of the job itself. A requeued job gets one row per
    attempt in chronological order, so the *last* row is the final outcome and
    the PREEMPTED rows before it count the preemptions. ``Reason`` is carried
    for diagnostics (``Priority``/``Preempted`` on a preempted row).
    """
    return ["sacct", "-X", "-j", job_id, "-n", "-P", "--format=State,ExitCode,Reason"]


def _parse_exit_code_field(value: str) -> tuple[int | None, int | None]:
    """Split a Slurm ``ExitCode`` of the form ``RETURN:SIGNAL`` into ints.

    Tolerates a bare ``RETURN`` (no signal portion). Anything else is (None, None).
    """
    value = value.strip()
    if not value:
        return None, None
    ret_part, _, sig_part = value.partition(":")
    try:
        return int(ret_part), int(sig_part) if sig_part else None
    except ValueError:
        return None, None


def parse_outcome(output: str) -> JobOutcome:
    """Parse ``sacct -X -n -P --format=State,ExitCode,Reason`` into a JobOutcome.

    Takes the **last** allocation row — the final attempt — so a job that was
    preempted, requeued and then COMPLETED is a success (with ``preempted_count``
    telling how many times it was preempted on the way). The older two-column
    ``State|ExitCode`` output still parses (``reason`` is optional).
    """
    rows: list[tuple[str, int | None, int | None, str | None, str]] = []
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [c.strip() for c in line.split("|")]
        state = parts[0] if parts else ""
        exit_code, signal = _parse_exit_code_field(parts[1]) if len(parts) > 1 else (None, None)
        reason = parts[2] if len(parts) > 2 and parts[2] and parts[2] != "None" else None
        rows.append((state, exit_code, signal, reason, line))
    if not rows:
        return JobOutcome(state=None, exit_code=None, raw="")
    state, exit_code, signal, reason, line = rows[-1]
    preempted_count = sum(1 for r in rows[:-1] if states.is_preempted(r[0]))
    return JobOutcome(
        state=state or None,
        exit_code=exit_code,
        raw=line,
        signal=signal,
        reason=reason,
        preempted_count=preempted_count,
        attempts=len(rows),
    )


def outcome_to_exit_code(outcome: JobOutcome) -> int:
    """Map a finished job's outcome to an rcc exit code.

    0 for COMPLETED — even if it was preempted and requeued on the way (see
    ``preempted_count``). :data:`PREEMPTED_EXIT_CODE` if the *final* attempt was
    preempted: the job is gone and needs a resubmit. Otherwise the job's recorded
    exit code. A job killed by a signal shows ``0:SIG`` in sacct (``ExitCode`` is
    ``RETURN:SIGNAL``), so a bare 0 is *not* success when a signal is present —
    it maps to the shell's ``128+SIG`` convention.
    """
    if outcome.ok:
        return 0
    if outcome.preempted:
        return PREEMPTED_EXIT_CODE
    if outcome.exit_code:
        return outcome.exit_code
    if outcome.signal:
        return 128 + outcome.signal
    return 1


@dataclass(frozen=True)
class WaitResult:
    """What ``job wait`` concluded: an exit code plus the outcome behind it."""

    exit_code: int
    outcome: JobOutcome | None  # None while the job is still in the queue (--on / timeout)
    timed_out: bool = False


def wait_outcome(
    profile: Profile,
    job_id: str,
    *,
    on: str | None = None,
    timeout: float | None = None,
    poll: float = 5.0,
) -> WaitResult:
    """Block until ``job_id`` leaves the queue (or reaches state ``on``).

    A requeued job reappears as PENDING in squeue, so the poll naturally keeps
    waiting across preemptions; only the final sacct classification matters.
    ``exit_code`` follows :func:`outcome_to_exit_code` once the job is gone, 0 if
    ``on`` was reached, 124 (``timed_out``) if ``timeout`` elapses first — the
    ``timeout(1)`` convention.
    """
    deadline = time.monotonic() + timeout if timeout is not None else None
    while True:
        result = ssh.run_remote_capture(profile, squeue_state_argv(job_id))
        states = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if on is not None and any(s == on for s in states):
            return WaitResult(exit_code=0, outcome=None)
        if not states:
            break
        if deadline is not None and time.monotonic() >= deadline:
            return WaitResult(exit_code=124, outcome=None, timed_out=True)
        time.sleep(poll)
    # Job has left the queue: classify the final state via sacct.
    sacct = ssh.run_remote_capture(profile, sacct_outcome_argv(job_id))
    outcome = parse_outcome(sacct.stdout)
    return WaitResult(exit_code=outcome_to_exit_code(outcome), outcome=outcome)


def wait(
    profile: Profile,
    job_id: str,
    *,
    on: str | None = None,
    timeout: float | None = None,
    poll: float = 5.0,
) -> int:
    """Exit-code view of :func:`wait_outcome`: 0 if the job COMPLETED, the job's
    recorded exit code (or 1) on failure, :data:`PREEMPTED_EXIT_CODE` if it was
    preempted without a requeue, 124 on timeout. Exits the wait early if ``on``
    is reached."""
    return wait_outcome(profile, job_id, on=on, timeout=timeout, poll=poll).exit_code


# ---- what to say about an outcome (pure; shared by `job wait` and retries) ----


def requeue_note(job_id: str, outcome: JobOutcome) -> str | None:
    """The stderr note for a job that was preempted and requeued on its way to
    its final state — None if it never was preempted."""
    if not outcome.preempted_count:
        return None
    return (
        f"job {job_id} was preempted {outcome.preempted_count}x and requeued "
        f"before finishing (State={outcome.state})"
    )


def describe_failure(job_id: str, outcome: JobOutcome | None) -> str:
    """Human-readable reason for a non-zero :func:`wait_outcome` exit code."""
    if outcome is None:
        return f"job {job_id} did not complete successfully"
    if outcome.state is None:
        return f"job {job_id} left the queue but sacct has no record of it"
    if outcome.preempted:
        detail = f" (Reason={outcome.reason})" if outcome.reason else ""
        return (
            f"job {job_id} was preempted{detail} and not requeued; "
            "resubmit it, or pass --requeue so Slurm requeues it automatically"
        )
    detail = f"State={outcome.state}"
    if outcome.signal:
        detail += f", killed by signal {outcome.signal}"
    elif outcome.exit_code:
        detail += f", exit code {outcome.exit_code}"
    return f"job {job_id} did not complete successfully ({detail})"


def outcome_to_dict(outcome: JobOutcome) -> dict[str, object]:
    """JSON view of a JobOutcome: its fields plus the ``ok``/``preempted`` flags.
    Field names match the ``status --json`` rows (``exit_code`` is the job's
    recorded return code, ``signal`` the signal that ended it)."""
    out: dict[str, object] = dataclasses.asdict(outcome)
    out["ok"] = outcome.ok
    out["preempted"] = outcome.preempted
    return out


def wait_result_to_dict(
    job_id: str, result: WaitResult, *, on: str | None = None
) -> dict[str, object]:
    """The ``job wait --json`` payload. ``exit_code`` is what rcc exits with (0 /
    :data:`PREEMPTED_EXIT_CODE` / 124 / the job's code); ``outcome`` is None while
    the job is still in the queue (``on`` reached, or ``timed_out``)."""
    return {
        "job_id": job_id,
        "exit_code": result.exit_code,
        "timed_out": result.timed_out,
        "on": on,
        "outcome": outcome_to_dict(result.outcome) if result.outcome is not None else None,
    }


# --------------------------------------------------------------------------- #
# Client-side resubmit loop for clusters that don't requeue (--retry-on-preempt)
# --------------------------------------------------------------------------- #


def submit_with_retry(
    profile: Profile,
    script: str,
    extra_env: list[tuple[str, str]] | None = None,
    *,
    retry_preempted: int = 0,
    backoff: float = 30.0,
    poll: float = 5.0,
    dependency: str | None = None,
    partition: str | None = None,
    qos: str | None = None,
    requeue: bool | None = None,
    signal: str | None = None,
) -> int:
    """Submit, wait, and resubmit while the job is preempted *without* a requeue.

    Bounded by ``retry_preempted`` extra attempts (0 = one submit + wait). Every
    attempt prints its own ``Submitted batch job <id>`` line on stdout; progress
    notes go to stderr. Returns the final :func:`wait_outcome` exit code: 0 once
    a job COMPLETED, :data:`PREEMPTED_EXIT_CODE` when the retries were exhausted,
    or the job's exit code on a real failure (which stops the loop at once).

    This is the fallback for clusters whose partitions use ``PreemptMode=cancel``
    or cap requeues: prefer Slurm's own ``--requeue`` where it is allowed, since
    that survives the client disconnecting and keeps the JOBID. The loop is
    idempotent per attempt, so re-running the same command resumes it.
    """
    retries_done = 0
    while True:
        submitted = submit_result(
            profile,
            script,
            extra_env,
            dependency=dependency,
            partition=partition,
            qos=qos,
            requeue=requeue,
            signal=signal,
        )
        if submitted.exit_code != 0 or submitted.job_id is None:
            return submitted.exit_code
        result = wait_outcome(profile, submitted.job_id, poll=poll)
        outcome = result.outcome
        if result.exit_code != PREEMPTED_EXIT_CODE or retries_done >= retry_preempted:
            note = requeue_note(submitted.job_id, outcome) if outcome else None
            if note:
                print(note, file=sys.stderr)
            return result.exit_code
        retries_done += 1
        detail = f" (Reason={outcome.reason})" if outcome and outcome.reason else ""
        print(
            f"job {submitted.job_id} was preempted{detail} and not requeued; "
            f"resubmitting (attempt {retries_done + 1} of {retry_preempted + 1}) "
            f"in {backoff:g}s",
            file=sys.stderr,
        )
        time.sleep(backoff)


# --------------------------------------------------------------------------- #
# Structured job listing/status
# --------------------------------------------------------------------------- #


def sacct_json_argv(job_id: str) -> list[str]:
    """sacct with ``--parsable`` (the well-established ``-P``) keeping its header.

    The header line carries the actual field names, so parsing survives sacct
    renaming or reordering fields across versions.
    """
    return ["sacct", "-j", job_id, "--parsable", f"--format={SACCT_FORMAT}"]


def parse_rows(
    output: str, fields: list[str] | None = None, *, separator: str = "|"
) -> list[dict[str, str]]:
    """Parse delimited Slurm output into a list of ``{field: value}`` dicts.

    Pure / testable. If ``fields`` is given, every non-empty line is a data row
    in that fixed column order (use with ``-h``/``--noheader`` output, e.g.
    squeue). If ``fields`` is None, the first line is a header carrying field
    names (use with ``--parsable`` header output, e.g. sacct). Ragged rows are
    padded with empty strings so a dropped field never misaligns later columns.
    """
    lines = [ln for ln in output.splitlines() if ln.strip()]
    if not lines:
        return []
    if fields is None:
        header = [c.strip() for c in lines[0].split(separator)]
        lines = lines[1:]
        if not lines:
            return []
    else:
        header = fields
    rows: list[dict[str, str]] = []
    for line in lines:
        values = [c.strip() for c in line.split(separator)]
        if len(values) < len(header):
            values += [""] * (len(header) - len(values))
        rows.append(dict(zip(header, values)))
    return rows


def _enrich(row: dict[str, str]) -> dict[str, object]:
    """Augment a raw parsed row with derived, wrapper-friendly fields.

    Adds ``exit_code``/``signal`` (parsed from ``ExitCode``), ``ok`` (bool, from
    ``State``) and ``preempted`` (bool: the row's State is PREEMPTED) when the
    source fields are present. Leaves all original fields intact so consumers
    keep the raw text too.
    """
    out: dict[str, object] = dict(row)
    ec = row.get("ExitCode")
    if ec:
        rc, sig = _parse_exit_code_field(ec)
        out["exit_code"] = rc
        out["signal"] = sig
    state = row.get("State")
    if state:
        out["ok"] = states.is_ok(state)
        out["preempted"] = states.is_preempted(state)
    return out


def _squeue_rows(profile: Profile, *, start: bool = False) -> list[dict[str, str]]:
    result = ssh.run_remote_capture(profile, [], script=squeue_script(start=start))
    if result.stderr:
        sys.stderr.write(result.stderr)  # squeue warnings are not fatal by themselves
    command = "squeue --start" if start else "squeue"
    raise_for_remote(  # stderr was passed through above; don't repeat it in the error
        profile,
        result,
        "Slurm (squeue)",
        default=f"{command} exited non-zero",
        stderr_in_message=False,
    )
    columns = _SQUEUE_START_COLUMNS if start else _SQUEUE_COLUMNS
    # Multi-cluster Slurm output may include standalone cluster headings.
    data = "\n".join(
        line
        for line in result.stdout.splitlines()
        if line.count(_SQUEUE_SEPARATOR) == len(columns) - 1
    )
    return parse_rows(data, list(columns), separator=_SQUEUE_SEPARATOR)


def list_jobs_json(profile: Profile, *, start: bool = False) -> list[dict[str, object]]:
    """Return the current user's queued/running jobs as structured records."""
    rows = _squeue_rows(profile)
    estimates = {}
    if start:
        estimates = {row["JobID"]: row["StartTime"] for row in _squeue_rows(profile, start=True)}
    jobs = []
    for row in rows:
        start_time = row["StartTime"]
        if row["State"] == "PENDING":
            start_time = estimates.get(row["JobID"], start_time)
        job: dict[str, object] = dict(row)
        job["ok"] = states.ok_tri(row["State"])
        job["StartTime"] = (
            None if start_time.casefold() in {"", "n/a", "none", "unknown"} else start_time
        )
        jobs.append(job)
    return jobs


def status_json(profile: Profile, job_id: str) -> list[dict[str, object]]:
    """Return sacct records for ``job_id`` as structured records.

    sacct emits one row for the main job and one per step (``<id>.batch``,
    ``<id>.extern``, ``<id>.0`` ...); all are returned — the ``JobID`` field
    distinguishes them. Each row with a ``State`` gets an ``ok`` flag and each
    row with an ``ExitCode`` gets parsed ``exit_code``/``signal`` ints.
    """
    result = ssh.run_remote_capture(profile, sacct_json_argv(job_id))
    # A failing sacct used to be swallowed as "no rows".
    raise_for_remote(profile, result, "Slurm (sacct)", default="sacct exited non-zero")
    return [_enrich(r) for r in parse_rows(result.stdout)]


# --------------------------------------------------------------------------- #
# Partition discovery: which partitions are preemptible (`job partitions`)
# --------------------------------------------------------------------------- #

# ``scontrol show partition -o`` prints one partition per line as space-separated
# Key=Value pairs. Only Slurm versions/configs with partition-level preemption
# expose PreemptMode there; when absent we report preemptible as unknown (None)
# rather than guess.
_NOT_PREEMPTIBLE_MODES = {"OFF", "NO", ""}


@dataclass(frozen=True)
class PartitionInfo:
    name: str
    default: bool
    state: str
    max_time: str
    preempt_mode: str | None  # None when scontrol does not report it
    priority_tier: int | None
    preemptible: bool | None  # from preempt_mode; None = unknown


PARTITION_COLUMNS = ("PARTITION", "DEFAULT", "STATE", "MAXTIME", "PREEMPTMODE", "TIER")


def partitions_argv(name: str | None = None) -> list[str]:
    """``scontrol show partition -o [NAME]`` — one partition per line."""
    argv = ["scontrol", "show", "partition", "-o"]
    if name:
        argv.append(name)
    return argv


def parse_partitions(output: str) -> list[PartitionInfo]:
    """Parse ``scontrol show partition -o`` into PartitionInfo rows, in order.

    Preemptible is decided from ``PreemptMode`` only (anything but OFF/NO means
    this partition's jobs may be preempted); absent -> None. ``PriorityTier``
    is kept as a hint: under ``preempt/partition_prio`` the lower tiers are the
    ones that get preempted.
    """
    rows: list[PartitionInfo] = []
    for raw in output.splitlines():
        line = raw.strip()
        if not line or "=" not in line:
            continue
        pairs: dict[str, str] = {}
        for token in line.split():
            key, sep, value = token.partition("=")
            if sep:
                pairs[key] = value
        name = pairs.get("PartitionName")
        if not name:
            continue
        mode = pairs.get("PreemptMode")
        if mode is not None:
            mode = mode.upper()
        tier_raw = pairs.get("PriorityTier")
        try:
            tier = int(tier_raw) if tier_raw is not None else None
        except ValueError:
            tier = None
        rows.append(
            PartitionInfo(
                name=name,
                default=pairs.get("Default", "").upper() == "YES",
                state=pairs.get("State", ""),
                max_time=pairs.get("MaxTime", ""),
                preempt_mode=mode,
                priority_tier=tier,
                preemptible=(mode not in _NOT_PREEMPTIBLE_MODES) if mode is not None else None,
            )
        )
    return rows


def format_partitions(rows: list[PartitionInfo]) -> str:
    """Fixed-width table; ``-`` marks a value scontrol did not report."""
    cells = [
        [
            r.name,
            "yes" if r.default else "no",
            r.state or "-",
            r.max_time or "-",
            (r.preempt_mode or "").upper() or "-",
            str(r.priority_tier) if r.priority_tier is not None else "-",
        ]
        for r in rows
    ]
    widths = [
        max([len(col)] + [len(row[i]) for row in cells]) for i, col in enumerate(PARTITION_COLUMNS)
    ]
    lines = [
        "  ".join(col.ljust(widths[i]) for i, col in enumerate(PARTITION_COLUMNS)).rstrip(),
        *("  ".join(c.ljust(widths[i]) for i, c in enumerate(row)).rstrip() for row in cells),
    ]
    return "\n".join(lines)


def partitions(profile: Profile, name: str | None = None) -> list[PartitionInfo]:
    """List partitions (optionally just ``name``) via ``scontrol show partition -o``."""
    result = ssh.run_remote_capture(profile, partitions_argv(name))
    raise_for_remote(
        profile, result, "Slurm (scontrol)", default="scontrol show partition exited non-zero"
    )
    return parse_partitions(result.stdout)
