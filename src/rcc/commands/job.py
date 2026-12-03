from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import typer

from rcc import slurm
from rcc.config import Profile, SlurmSpec, resolve_profile
from rcc.context import merge_cli_overrides
from rcc.errors import RemoteError


def _resolve(
    profile: str | None,
    host: str | None,
    remote_dir: str | None,
    *,
    require_remote_dir: bool = False,
) -> Profile:
    overrides = merge_cli_overrides(profile=profile, host=host, remote_dir=remote_dir)
    return resolve_profile(
        Path.cwd(),
        profile_name=overrides.profile,
        host_override=overrides.host,
        remote_dir_override=overrides.remote_dir,
        require_remote_dir=require_remote_dir,
    )


def submit(
    script: str = typer.Argument(
        ..., help="sbatch script path on the remote (relative to remote_dir)."
    ),
    extra_env: list[str] | None = typer.Option(
        None,
        "--extra-env",
        metavar="K=V",
        help="Export K=V to the job (repeatable).",
    ),
    wait: bool = typer.Option(
        False,
        "--wait",
        "-W",
        help="Block until the job completes; rcc's exit code becomes the job's exit code.",
    ),
    dependency: str | None = typer.Option(
        None,
        "--dependency",
        metavar="TYPE:JOBID",
        help="Pass --dependency=<...> through to sbatch, e.g. afterok:524614.",
    ),
    partition: str | None = typer.Option(
        None,
        "--partition",
        "-p",
        help="Submit to this partition (overrides the script's #SBATCH -p), "
        "e.g. a preemptible one.",
    ),
    qos: str | None = typer.Option(None, "--qos", help="Request this QOS (sbatch --qos)."),
    requeue: bool = typer.Option(
        False,
        "--requeue",
        help="Make the job eligible for requeue after preemption/node failure "
        "(sbatch --requeue). Only for scripts that resume from a checkpoint.",
    ),
    no_requeue: bool = typer.Option(
        False, "--no-requeue", help="Never requeue (sbatch --no-requeue)."
    ),
    signal: str | None = typer.Option(
        None,
        "--signal",
        metavar="[B:]SIG@SECONDS",
        help="Have Slurm signal the job before it is killed/time-limited, "
        "e.g. B:USR1@120 to checkpoint. Passed to sbatch --signal.",
    ),
    retry_on_preempt: int = typer.Option(
        0,
        "--retry-on-preempt",
        metavar="N",
        min=0,
        help="Resubmit up to N more times while the job is preempted and NOT "
        "requeued (exit 125). Waits with rcc, so this implies no -W. "
        "Prefer --requeue where the cluster allows it.",
    ),
    backoff: float = typer.Option(
        30.0, "--backoff", metavar="SECONDS", min=0, help="Sleep between resubmits."
    ),
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Submit a Slurm batch script (sbatch) and print the allocated JOBID.

    Defaults come from the profile's ``[slurm]`` table (``partition``, ``qos",
    ``requeue``, ``signal``) and ``[env]``; the flags above override them one
    field at a time, and ``--extra-env`` overrides ``[env]`` per key.

    ``--retry-on-preempt N`` submits, waits, and resubmits (up to N times) while
    the job ends PREEMPTED without a requeue; rcc's exit code is then the final
    job's (0, 125 if the retries ran out, or the job's own failure code).
    """
    if requeue and no_requeue:
        raise typer.BadParameter("--requeue and --no-requeue are mutually exclusive")
    if retry_on_preempt and wait:
        raise typer.BadParameter(
            "--retry-on-preempt waits with rcc job wait; it cannot be combined with -W/--wait"
        )
    resolved = _resolve(profile, host, remote_dir, require_remote_dir=True)
    spec = resolved.slurm or SlurmSpec()
    env = _layer_env(resolved.env, extra_env or [])
    submit_kw = {
        "dependency": dependency,
        "partition": partition if partition is not None else spec.partition,
        "qos": qos if qos is not None else spec.qos,
        "requeue": True if requeue else False if no_requeue else spec.requeue,
        "signal": signal if signal is not None else spec.signal,
    }
    if retry_on_preempt:
        code = slurm.submit_with_retry(
            resolved, script, env, retry_preempted=retry_on_preempt, backoff=backoff, **submit_kw
        )
    else:
        code = slurm.submit(resolved, script, env, wait=wait, **submit_kw)
    # 125 from the retry loop means the retries ran out. Without --retry-on-preempt
    # a 125 is just the job's own exit code (sbatch --wait propagates it) and
    # must not be misreported as a preemption.
    if retry_on_preempt and code == slurm.PREEMPTED_EXIT_CODE:
        raise RemoteError(
            f"job was preempted and not requeued after {retry_on_preempt} "
            f"retr{'y' if retry_on_preempt == 1 else 'ies'}; raise --retry-on-preempt, "
            "enable --requeue, or submit to a non-preemptible partition",
            exit_code=code,
        )
    if code != 0:
        raise RemoteError("sbatch exited non-zero", exit_code=code)


def _layer_env(profile_env: dict[str, str], extra_env: list[str]) -> list[tuple[str, str]]:
    """Profile ``[env]`` defaults overridden by ``--extra-env`` (CLI wins per key)."""
    merged = dict(profile_env)
    for item in extra_env:
        key, value = _split_env(item)
        merged[key] = value
    return list(merged.items())


def list_jobs(
    json_output: bool = typer.Option(
        False, "--json", help="Emit a JSON array of {JobID, Name, Partition, State, ...}."
    ),
    start: bool = typer.Option(
        False, "--start", help="Include Slurm's pending job start estimates."
    ),
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """List your Slurm jobs (squeue)."""
    resolved = _resolve(profile, host, remote_dir)
    if json_output:
        rows = slurm.list_jobs_json(resolved, start=start)
        typer.echo(json.dumps(rows, indent=2))
        return
    code = slurm.list_jobs(resolved, start=start)
    if code != 0:
        raise RemoteError("squeue exited non-zero", exit_code=code)


def update(
    job_id: str = typer.Argument(..., help="Slurm JOBID."),
    dependency: str = typer.Option(
        ...,
        "--dependency",
        metavar="TYPE:JOBID",
        help="Replace the job dependency. Pass an empty string to clear it.",
    ),
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Update an existing job's dependency (scontrol update)."""
    resolved = _resolve(profile, host, remote_dir)
    code = slurm.update(resolved, job_id, dependency)
    if code != 0:
        raise RemoteError(
            slurm.stream_failure_message(code, "scontrol", resolved.host), exit_code=code
        )


def status(
    job_id: str = typer.Argument(..., help="Slurm JOBID."),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit a JSON array of sacct records (main job + steps); each row "
        "gains parsed exit_code/signal and an ok flag.",
    ),
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Show accounting info for a job (sacct)."""
    resolved = _resolve(profile, host, remote_dir)
    if json_output:
        rows = slurm.status_json(resolved, job_id)
        typer.echo(json.dumps(rows, indent=2))
        return
    code = slurm.status(resolved, job_id)
    if code != 0:
        raise RemoteError(
            slurm.stream_failure_message(code, "sacct", resolved.host), exit_code=code
        )


def tail(
    job_id: str = typer.Argument(..., help="Slurm JOBID."),
    follow: bool = typer.Option(False, "--follow", "-f", help="Follow the log (tail -f)."),
    filename: str | None = typer.Option(
        None,
        "--file",
        help="Override the log filename (default: slurm-<JOBID>.out in remote_dir).",
    ),
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Tail a job's Slurm log file inside remote_dir."""
    # The default log name (and any relative --file) is resolved inside
    # remote_dir; without one we would silently look in the login node's home.
    # An absolute --file does not need it.
    needs_dir = filename is None or not filename.startswith("/")
    resolved = _resolve(profile, host, remote_dir, require_remote_dir=needs_dir)
    code = slurm.tail(resolved, job_id, follow=follow, filename=filename)
    if code != 0:
        raise RemoteError("tail exited non-zero", exit_code=code)


def cancel(
    job_id: str = typer.Argument(..., help="Slurm JOBID."),
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Cancel a Slurm job (scancel)."""
    resolved = _resolve(profile, host, remote_dir)
    code = slurm.cancel(resolved, job_id)
    if code != 0:
        raise RemoteError(
            slurm.stream_failure_message(code, "scancel", resolved.host), exit_code=code
        )


def wait(
    job_id: str = typer.Argument(..., help="Slurm JOBID."),
    on: str | None = typer.Option(
        None,
        "--on",
        metavar="STATE",
        help="Return as soon as the job reaches STATE (e.g. RUNNING) instead of waiting for completion.",
    ),
    timeout: float | None = typer.Option(
        None, "--timeout", metavar="SECONDS", help="Give up after SECONDS (exit 124)."
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Print a JSON summary {job_id, exit_code, timed_out, on, outcome{state, ok, "
        "preempted, preempted_count, attempts, exit_code, signal, reason}} on stdout; "
        "the exit code is the same as in text mode.",
    ),
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Block until a Slurm job finishes (or reaches --on STATE).

    Exits 0 on COMPLETED (or when ``--on`` is reached), the job's exit code on
    failure, 125 if the job was preempted and not requeued, 124 on timeout
    (issue #2 P2). A job that was preempted and *did* get requeued keeps the
    same JOBID and is waited on across attempts; a note on stderr records how
    many times it was preempted. ``--json`` puts the same facts on stdout for
    wrappers, without changing the exit code. Pairs with ``job submit`` to close
    the submit->monitor loop without ``sbatch --wait``'s minutes-long silence.
    """
    resolved = _resolve(profile, host, remote_dir)
    result = slurm.wait_outcome(resolved, job_id, on=on, timeout=timeout)
    outcome = result.outcome
    if json_output:
        payload = slurm.wait_result_to_dict(job_id, result, on=on)
        typer.echo(json.dumps(payload, indent=2))
    elif outcome is not None:
        note = slurm.requeue_note(job_id, outcome)
        if note:
            typer.echo(note, err=True)
    if result.timed_out:
        raise RemoteError(f"timed out after {timeout:g}s waiting for job {job_id}", exit_code=124)
    if result.exit_code != 0:
        raise RemoteError(slurm.describe_failure(job_id, outcome), exit_code=result.exit_code)


def partitions(
    name: str | None = typer.Argument(None, help="Only this partition (default: all)."),
    json_output: bool = typer.Option(
        False, "--json", help="Emit a JSON array of partition records."
    ),
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """List Slurm partitions and whether they are preemptible (scontrol show partition).

    ``PREEMPTMODE`` comes straight from scontrol; ``-`` means this Slurm version
    does not report it, in which case ``preemptible`` is null in ``--json``.
    Under ``preempt/partition_prio`` the partitions with a lower ``TIER`` are the
    ones that get preempted.
    """
    resolved = _resolve(profile, host, remote_dir)
    rows = slurm.partitions(resolved, name)
    if json_output:
        typer.echo(json.dumps([dataclasses.asdict(r) for r in rows], indent=2))
        return
    if not rows:
        typer.echo("no partitions reported", err=True)
        return
    typer.echo(slurm.format_partitions(rows))


def _split_env(item: str) -> tuple[str, str]:
    if "=" not in item:
        raise typer.BadParameter(f"--extra-env expects K=V, got {item!r}")
    key, value = item.split("=", 1)
    if not key:
        raise typer.BadParameter(f"--extra-env key is empty in {item!r}")
    return key, value
