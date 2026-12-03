from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from unittest.mock import patch


from typer.testing import CliRunner

from rcc import slurm
from rcc.cli import app
from rcc.config import Profile

runner = CliRunner()


def _flat(output: str) -> str:
    """Collapse click's rich usage-error box (and all whitespace) into one line."""
    return re.sub(r"[\s│╭╮╰╯─]+", " ", output)


# ------------------------------- job wait ----------------------------------- #


def test_slurm_parse_outcome_completed():
    o = slurm.parse_outcome("COMPLETED|0:0\n")
    assert o.ok
    assert o.exit_code == 0


def test_slurm_parse_outcome_failed_with_code():
    o = slurm.parse_outcome("FAILED|2:0\n")
    assert not o.ok
    assert o.exit_code == 2


def test_slurm_parse_outcome_empty():
    o = slurm.parse_outcome("")
    assert o.state is None
    assert slurm.outcome_to_exit_code(o) == 1


def test_slurm_sacct_outcome_argv_allocations_only():
    # -X drops .batch/.extern step rows, so every line is one attempt of the job.
    argv = slurm.sacct_outcome_argv("123")
    assert argv[:2] == ["sacct", "-X"]
    assert "-n" in argv and "-P" in argv
    assert "--format=State,ExitCode,Reason" in argv


def test_slurm_parse_outcome_preempted_is_not_success():
    # sacct records ExitCode as RETURN:SIGNAL; a preempted job is 0:15, not 0.
    o = slurm.parse_outcome("PREEMPTED|0:15|Priority\n")
    assert not o.ok and o.preempted
    assert (o.exit_code, o.signal, o.reason) == (0, 15, "Priority")
    assert slurm.outcome_to_exit_code(o) == slurm.PREEMPTED_EXIT_CODE


def test_slurm_parse_outcome_killed_by_signal_is_not_zero():
    # 0 + signal -> the shell's 128+SIG convention; a real return code still wins.
    assert slurm.outcome_to_exit_code(slurm.parse_outcome("CANCELLED by 1000|0:9\n")) == 137
    assert slurm.outcome_to_exit_code(slurm.parse_outcome("FAILED|0:15\n")) == 143
    assert slurm.outcome_to_exit_code(slurm.parse_outcome("FAILED|2:9\n")) == 2


def test_slurm_parse_outcome_requeued_then_completed():
    # Same JobID, one row per attempt; the LAST row is the final outcome.
    sacct = "PREEMPTED|0:15|Priority\nCOMPLETED|0:0|None\n"
    o = slurm.parse_outcome(sacct)
    assert o.ok and not o.preempted
    assert o.preempted_count == 1 and o.attempts == 2
    assert o.reason is None
    assert slurm.outcome_to_exit_code(o) == 0


def test_slurm_parse_outcome_preempted_repeatedly_then_gone():
    sacct = "PREEMPTED|0:9|Priority\nPREEMPTED|0:9|Preempted\nPREEMPTED|0:9|Priority\n"
    o = slurm.parse_outcome(sacct)
    assert o.preempted and o.preempted_count == 2 and o.attempts == 3
    assert slurm.outcome_to_exit_code(o) == slurm.PREEMPTED_EXIT_CODE


def test_slurm_parse_outcome_ignores_blank_lines_and_old_two_column():
    o = slurm.parse_outcome("\nCOMPLETED|0:0\n\n")
    assert o.ok and o.reason is None and o.attempts == 1


def test_slurm_outcome_exit_code_completed_is_zero():
    assert slurm.outcome_to_exit_code(slurm.JobOutcome("COMPLETED", 0, "")) == 0


def test_slurm_wait_polls_then_classifies():
    p = Profile(host="h", remote_dir="/r")
    # squeue responses: in queue (RUNNING), then gone (empty). sacct -> FAILED|3:0.
    squeue_results = [
        subprocess.CompletedProcess([], 0, "RUNNING\n", ""),
        subprocess.CompletedProcess([], 0, "", ""),
    ]
    sacct_result = subprocess.CompletedProcess([], 0, "FAILED|3:0\n", "")
    with (
        patch("rcc.slurm.run_remote_capture", side_effect=squeue_results + [sacct_result]),
        patch("rcc.slurm.time.sleep"),
    ):
        assert slurm.wait(p, "123") == 3


def test_slurm_wait_returns_on_target_state():
    p = Profile(host="h", remote_dir="/r")
    running = subprocess.CompletedProcess([], 0, "RUNNING\n", "")
    with (
        patch("rcc.slurm.run_remote_capture", return_value=running),
        patch("rcc.slurm.time.sleep"),
    ):
        assert slurm.wait(p, "123", on="RUNNING") == 0


def test_slurm_wait_timeout_returns_124():
    p = Profile(host="h", remote_dir="/r")
    running = subprocess.CompletedProcess([], 0, "RUNNING\n", "")
    with (
        patch("rcc.slurm.run_remote_capture", return_value=running),
        patch("rcc.slurm.time.sleep"),
        patch("rcc.slurm.time.monotonic", side_effect=[0.0, 100.0]),
    ):
        assert slurm.wait(p, "123", timeout=5, poll=0) == 124


def test_slurm_wait_preempted_without_requeue():
    p = Profile(host="h", remote_dir="/r")
    squeue_results = [
        subprocess.CompletedProcess([], 0, "RUNNING\n", ""),
        subprocess.CompletedProcess([], 0, "", ""),
    ]
    sacct_result = subprocess.CompletedProcess([], 0, "PREEMPTED|0:15|Priority\n", "")
    with (
        patch("rcc.slurm.run_remote_capture", side_effect=squeue_results + [sacct_result]),
        patch("rcc.slurm.time.sleep"),
    ):
        assert slurm.wait(p, "123") == slurm.PREEMPTED_EXIT_CODE


def test_slurm_wait_requeued_job_keeps_waiting_then_succeeds():
    # RUNNING -> PENDING (requeued after preemption, still in squeue) -> gone.
    p = Profile(host="h", remote_dir="/r")
    squeue_results = [
        subprocess.CompletedProcess([], 0, "RUNNING\n", ""),
        subprocess.CompletedProcess([], 0, "PENDING\n", ""),
        subprocess.CompletedProcess([], 0, "", ""),
    ]
    sacct_result = subprocess.CompletedProcess(
        [], 0, "PREEMPTED|0:15|Priority\nCOMPLETED|0:0|None\n", ""
    )
    with (
        patch("rcc.slurm.run_remote_capture", side_effect=squeue_results + [sacct_result]) as cap,
        patch("rcc.slurm.time.sleep"),
    ):
        result = slurm.wait_outcome(p, "123")
    assert result.exit_code == 0 and not result.timed_out
    assert result.outcome.preempted_count == 1
    assert "-X" in cap.call_args.args[1]


def test_slurm_wait_outcome_on_state_has_no_outcome():
    p = Profile(host="h", remote_dir="/r")
    running = subprocess.CompletedProcess([], 0, "RUNNING\n", "")
    with patch("rcc.slurm.run_remote_capture", return_value=running):
        result = slurm.wait_outcome(p, "123", on="RUNNING")
    assert result == slurm.WaitResult(0, None)


def test_cli_job_wait_propagates_nonzero(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    failed = slurm.WaitResult(2, slurm.JobOutcome("FAILED", 2, ""))
    with patch("rcc.slurm.wait_outcome", return_value=failed):
        result = runner.invoke(app, ["job", "wait", "9"])
        assert result.exit_code == 2
        assert "State=FAILED" in result.output and "exit code 2" in result.output


def test_cli_job_wait_success(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.wait_outcome", return_value=slurm.WaitResult(0, None)) as fn:
        result = runner.invoke(app, ["job", "wait", "9", "--on", "RUNNING"])
        assert result.exit_code == 0, result.output
        assert fn.call_args.kwargs["on"] == "RUNNING"


def test_cli_job_wait_preempted_exit_code_and_hint(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    preempted = slurm.JobOutcome("PREEMPTED", 0, "", signal=15, reason="Priority")
    result = slurm.WaitResult(slurm.PREEMPTED_EXIT_CODE, preempted)
    with patch("rcc.slurm.wait_outcome", return_value=result):
        invoked = runner.invoke(app, ["job", "wait", "9"])
    assert invoked.exit_code == slurm.PREEMPTED_EXIT_CODE == 125
    assert "preempted" in invoked.output and "Reason=Priority" in invoked.output
    assert "--requeue" in invoked.output  # the hint


def test_cli_job_wait_requeued_note_goes_to_stderr(rcc_project: Path, monkeypatch):
    # Preempted twice, then COMPLETED: exit 0, stdout stays clean for wrappers.
    monkeypatch.chdir(rcc_project)
    outcome = slurm.JobOutcome("COMPLETED", 0, "", preempted_count=2, attempts=3)
    with patch("rcc.slurm.wait_outcome", return_value=slurm.WaitResult(0, outcome)):
        invoked = runner.invoke(app, ["job", "wait", "9"])
    assert invoked.exit_code == 0, invoked.output
    assert invoked.stdout == ""
    assert "preempted 2x" in invoked.stderr


def test_cli_job_wait_timeout_message(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.wait_outcome", return_value=slurm.WaitResult(124, None, timed_out=True)):
        invoked = runner.invoke(app, ["job", "wait", "9", "--timeout", "30"])
    assert invoked.exit_code == 124
    assert "timed out after 30s" in invoked.output


def test_cli_job_wait_json_keeps_exit_code_and_puts_payload_on_stdout(
    rcc_project: Path, monkeypatch
):
    # --json: structured summary on stdout, same exit code as text mode (125),
    # and no prose note duplicated into stdout.
    monkeypatch.chdir(rcc_project)
    preempted = slurm.parse_outcome("PREEMPTED|0:9|Priority\n")
    result = slurm.WaitResult(slurm.PREEMPTED_EXIT_CODE, preempted)
    with patch("rcc.slurm.wait_outcome", return_value=result):
        invoked = runner.invoke(app, ["job", "wait", "9", "--json"])
    assert invoked.exit_code == 125
    payload = json.loads(invoked.stdout)  # stdout is pure JSON
    assert payload["job_id"] == "9" and payload["exit_code"] == 125
    assert payload["outcome"]["preempted"] is True and payload["outcome"]["signal"] == 9
    assert "preempted" in invoked.stderr  # the human hint still goes to stderr


def test_cli_job_wait_json_requeued_success(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    outcome = slurm.JobOutcome("COMPLETED", 0, "", preempted_count=1, attempts=2)
    with patch("rcc.slurm.wait_outcome", return_value=slurm.WaitResult(0, outcome)):
        invoked = runner.invoke(app, ["job", "wait", "9", "--json", "--on", "RUNNING"])
    assert invoked.exit_code == 0, invoked.output
    payload = json.loads(invoked.stdout)
    assert payload["on"] == "RUNNING"
    assert payload["outcome"]["preempted_count"] == 1 and payload["outcome"]["ok"] is True
    assert invoked.stderr == ""


def test_cli_job_submit_retry_on_preempt_calls_loop(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    argv = [
        "job",
        "submit",
        "job.sh",
        "--retry-on-preempt",
        "2",
        "--backoff",
        "5",
        "-p",
        "preempt",
        "--signal",
        "B:USR1@60",
    ]
    with (
        patch("rcc.slurm.submit_with_retry", return_value=0) as loop,
        patch("rcc.slurm.submit") as plain,
    ):
        invoked = runner.invoke(app, argv)
        assert invoked.exit_code == 0, invoked.output
    kw = loop.call_args.kwargs
    assert kw["retry_preempted"] == 2 and kw["backoff"] == 5.0
    assert kw["partition"] == "preempt" and kw["signal"] == "B:USR1@60"
    assert "wait" not in kw
    plain.assert_not_called()


def test_cli_job_submit_retry_exhausted_reports_125_with_hint(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.submit_with_retry", return_value=slurm.PREEMPTED_EXIT_CODE) as loop:
        invoked = runner.invoke(app, ["job", "submit", "job.sh", "--retry-on-preempt", "1"])
    assert invoked.exit_code == 125
    assert "after 1 retry" in invoked.output and "--requeue" in invoked.output
    assert loop.call_args.kwargs["backoff"] == 30.0  # default


def test_cli_job_submit_wait_exit_125_is_not_called_preemption(rcc_project: Path, monkeypatch):
    # sbatch --wait propagates the job's own exit code; a script that exits 125
    # is a plain failure, not a preemption report.
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.submit", return_value=125):
        invoked = runner.invoke(app, ["job", "submit", "job.sh", "-W"])
    assert invoked.exit_code == 125
    assert "sbatch exited non-zero" in invoked.output
    assert "preempted" not in invoked.output


def test_cli_job_submit_without_retry_uses_plain_submit(rcc_project: Path, monkeypatch):
    # The default path is untouched: no --retry-on-preempt -> slurm.submit, not the loop.
    monkeypatch.chdir(rcc_project)
    with (
        patch("rcc.slurm.submit", return_value=0) as plain,
        patch("rcc.slurm.submit_with_retry") as loop,
    ):
        invoked = runner.invoke(app, ["job", "submit", "job.sh", "-W"])
        assert invoked.exit_code == 0, invoked.output
    assert plain.call_args.kwargs["wait"] is True
    loop.assert_not_called()


def test_cli_job_submit_retry_rejects_sbatch_wait(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.submit_with_retry") as loop:
        invoked = runner.invoke(app, ["job", "submit", "job.sh", "--retry-on-preempt", "2", "-W"])
    assert invoked.exit_code == 2  # usage error, like ConfigError and typer's own
    assert "cannot be combined with -W" in _flat(invoked.output)
    loop.assert_not_called()


def test_cli_job_submit_retry_rejects_negative(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.submit_with_retry") as loop:
        invoked = runner.invoke(app, ["job", "submit", "job.sh", "--retry-on-preempt", "-1"])
    assert invoked.exit_code != 0
    loop.assert_not_called()
