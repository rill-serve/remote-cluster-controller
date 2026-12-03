"""job wait: polling, the final-outcome classification and its exit-code contract.

Part of the ``rcc.slurm`` package (see its ``__init__`` for the public API).
"""

from __future__ import annotations

import time
import dataclasses

from dataclasses import dataclass

from rcc import slurm_states as states
from rcc import ssh
from rcc.config import Profile

from rcc.slurm.formats import _parse_exit_code_field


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
        live_states = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if on is not None and any(s == on for s in live_states):
            return WaitResult(exit_code=0, outcome=None)
        if not live_states:  # left the queue (finished/cancelled) -- or a requeue is pending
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
