"""Slurm job management for ``rcc job``.

This package holds the (testable) business logic; :mod:`rcc.commands.job` is a
thin typer wrapper. The whole point (see issue #1) is that the user never has
to type or shell-quote a Slurm ``--format=`` value, a ``$USER`` expansion, or a
pipeline: rcc composes the remote command and streams the result back.

Submodules: :mod:`.formats` (queries and parsers), :mod:`.wait` (the outcome
contract), :mod:`.submit` (sbatch and the retry loop), :mod:`.status` (listing
and status verbs), :mod:`.partitions`. Every name that was public in the old
single module is re-exported here, so ``from rcc import slurm; slurm.wait()``
keeps working.
"""

from rcc.slurm.formats import (
    _parse_exit_code_field as _parse_exit_code_field,
    cancel_argv,
    DEFAULT_LOG_PATTERN,
    parse_job_id,
    parse_rows,
    sacct_argv,
    SACCT_FORMAT,
    sacct_json_argv,
    squeue_script,
    tail_argv,
)
from rcc.slurm.wait import (
    describe_failure,
    JobOutcome,
    outcome_to_dict,
    outcome_to_exit_code,
    parse_outcome,
    PREEMPTED_EXIT_CODE,
    requeue_note,
    sacct_outcome_argv,
    squeue_state_argv,
    wait,
    wait_outcome,
    wait_result_to_dict,
    WaitResult,
)
from rcc.slurm.submit import (
    ensure_slurm,
    overridden_fields,
    spec_options,
    submit,
    submit_argv,
    submit_result,
    submit_with_retry,
    SubmitResult,
)
from rcc.slurm.status import (
    _enrich as _enrich,
    cancel,
    list_jobs,
    list_jobs_json,
    status,
    status_json,
    stream_failure_message,
    tail,
    update,
)
from rcc.slurm.partitions import (
    format_partitions,
    parse_partitions,
    PARTITION_COLUMNS,
    PartitionInfo,
    partitions,
    partitions_argv,
)

__all__ = [
    "DEFAULT_LOG_PATTERN",
    "JobOutcome",
    "PARTITION_COLUMNS",
    "PREEMPTED_EXIT_CODE",
    "PartitionInfo",
    "SACCT_FORMAT",
    "SubmitResult",
    "WaitResult",
    "cancel",
    "cancel_argv",
    "describe_failure",
    "ensure_slurm",
    "format_partitions",
    "list_jobs",
    "list_jobs_json",
    "outcome_to_dict",
    "outcome_to_exit_code",
    "overridden_fields",
    "parse_job_id",
    "parse_outcome",
    "parse_partitions",
    "parse_rows",
    "partitions",
    "partitions_argv",
    "requeue_note",
    "sacct_argv",
    "sacct_json_argv",
    "sacct_outcome_argv",
    "spec_options",
    "squeue_script",
    "squeue_state_argv",
    "status",
    "status_json",
    "stream_failure_message",
    "submit",
    "submit_argv",
    "submit_result",
    "submit_with_retry",
    "tail",
    "tail_argv",
    "update",
    "wait",
    "wait_outcome",
    "wait_result_to_dict",
]
