"""sbatch: the argv builders, submission, and the preemption retry loop.

Part of the ``rcc.slurm`` package (see its ``__init__`` for the public API).
"""

from __future__ import annotations

import sys
import time

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rcc import ssh
from rcc.ssh import check_ssh_connection, not_installed_error
from rcc.config import Profile, SlurmSpec
from rcc.errors import RemoteError

from rcc.slurm.formats import parse_job_id
from rcc.slurm.wait import PREEMPTED_EXIT_CODE, requeue_note, wait_outcome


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
    on_submit: Callable[[str], None] | None = None,
) -> int:
    """Submit, wait, and resubmit while the job is preempted *without* a requeue.

    Bounded by ``retry_preempted`` extra attempts (0 = one submit + wait). Every
    attempt prints its own ``Submitted batch job <id>`` line on stdout; progress
    notes go to stderr. Returns the final :func:`wait_outcome` exit code: 0 once
    a job COMPLETED, :data:`PREEMPTED_EXIT_CODE` when the retries were exhausted,
    or the job's exit code on a real failure (which stops the loop at once).
    ``on_submit(job_id)`` runs for every JOBID sbatch hands out, so a caller can
    record each attempt as its own launch.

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
        if on_submit is not None:
            on_submit(submitted.job_id)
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
