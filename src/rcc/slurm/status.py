"""Listing and status verbs (squeue/sacct/tail/scancel/scontrol) and the --json records.

Part of the ``rcc.slurm`` package (see its ``__init__`` for the public API).
"""

from __future__ import annotations

import sys
import csv

from rcc import slurm_states as states
from rcc import ssh
from rcc.ssh import raise_for_remote
from rcc.config import Profile

from rcc.slurm.formats import (
    _SQUEUE_COLUMNS,
    _SQUEUE_SEPARATOR,
    _SQUEUE_START_COLUMNS,
    _SQUEUE_TABLE_COLUMNS,
    _parse_exit_code_field,
    cancel_argv,
    parse_rows,
    sacct_argv,
    sacct_json_argv,
    squeue_script,
    tail_argv,
)


def stream_failure_message(code: int, tool: str, host: str) -> str:
    """Message for a streamed remote command that failed (its stderr was shown live).

    Streaming verbs cannot use ``raise_for_remote`` (nothing was captured), so
    the exit code alone carries the classification; 127 still gets the hint.
    """
    if code == 127:
        return f"{tool} does not appear to be installed on {host} (exit 127)"
    return f"{tool} exited non-zero"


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
