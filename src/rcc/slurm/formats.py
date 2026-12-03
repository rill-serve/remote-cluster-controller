"""Query formats and the parsers that read their output (pure).

Part of the ``rcc.slurm`` package (see its ``__init__`` for the public API).
"""

from __future__ import annotations

import re
import shlex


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


def cancel_argv(job_id: str) -> list[str]:
    return ["scancel", job_id]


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
