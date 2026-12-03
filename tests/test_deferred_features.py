from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from typer.testing import CliRunner

from rcc import bg, slurm
from rcc.cli import app
from rcc.config import Profile

runner = CliRunner()


def _flat(output: str) -> str:
    """Collapse click's rich usage-error box (and all whitespace) into one line."""
    return re.sub(r"[\s│╭╮╰╯─]+", " ", output)


# ------------------------------- run --result-json -------------------------- #


def test_run_result_json_writes_tee_result(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    completed = subprocess.CompletedProcess(
        args=["x"], returncode=0, stdout="hello\n", stderr="warn\n"
    )
    with patch("rcc.commands.run.run_remote_tee", return_value=completed) as tee_fn:
        out = rcc_project / "r.json"
        result = runner.invoke(app, ["run", "--result-json", str(out), "--", "echo", "hi"])
        assert result.exit_code == 0, result.output
        # tee path used (not plain run_remote)
        assert tee_fn.call_args.kwargs["script"] is None
        payload = json.loads(out.read_text())
        assert payload["returncode"] == 0
        assert payload["stdout"] == "hello\n"
        assert payload["stderr"] == "warn\n"
        assert payload["command"] == ["echo", "hi"]


def test_run_result_json_propagates_nonzero_and_still_writes(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    completed = subprocess.CompletedProcess(args=["x"], returncode=3, stdout="", stderr="boom")
    with patch("rcc.commands.run.run_remote_tee", return_value=completed):
        out = rcc_project / "r.json"
        result = runner.invoke(app, ["run", "--result-json", str(out), "--", "false"])
        assert result.exit_code == 3
        payload = json.loads(out.read_text())
        assert payload["returncode"] == 3


# ------------------------------- run --detach ------------------------------- #


def test_run_detach_launches_bg_and_does_not_run_foreground(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with (
        patch("rcc.commands.run.bg.start", return_value="sweep-3") as start_fn,
        patch("rcc.commands.run.run_remote") as run_fn,
    ):
        result = runner.invoke(
            app, ["run", "--detach", "--name", "sweep.3", "--", "python", "t.py"]
        )
        assert result.exit_code == 0, result.output
        assert "Launched detached run 'sweep-3'" in result.output
        start_fn.assert_called_once()
        assert start_fn.call_args.args[2] == ["python", "t.py"]
        assert start_fn.call_args.kwargs["script"] is None
        run_fn.assert_not_called()


def test_run_detach_layers_env_and_passes_script(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.run.bg.start", return_value="r") as start_fn:
        result = runner.invoke(
            app,
            ["run", "--detach", "--name", "r", "--env", "E=1", "-s", "a && b"],
        )
        assert result.exit_code == 0, result.output
        assert start_fn.call_args.kwargs["script"] == "a && b"
        assert start_fn.call_args.kwargs["env"] == {"E": "1"}


def test_run_detach_auto_name_when_unnamed(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.run.bg.start", return_value="auto") as start_fn:
        result = runner.invoke(app, ["run", "--detach", "--", "python", "t.py"])
        assert result.exit_code == 0, result.output
        # the auto-generated name is derived from the first argv token
        assert start_fn.call_args.args[1].startswith("python-")


def test_run_detach_rejects_tty(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["run", "--detach", "-t", "--", "ls"])
    assert result.exit_code != 0


# ------------------------------- bg subgroup -------------------------------- #


def test_bg_ps_lists_sessions(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.bg.bg.list_sessions") as fn:
        fn.return_value = [
            bg.SessionInfo("run1", "Tue Jun 28 10:00:00 2026", "0"),
            bg.SessionInfo("sweep-3", "Tue Jun 28 11:00:00 2026", "1"),
        ]
        result = runner.invoke(app, ["bg", "ps"])
        assert result.exit_code == 0, result.output
        assert "run1" in result.output and "sweep-3" in result.output


def test_bg_ps_empty_message(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.bg.bg.list_sessions", return_value=[]):
        result = runner.invoke(app, ["bg", "ps"])
        assert result.exit_code == 0
        assert "No running" in result.output


def test_bg_logs_uses_resolved_name_and_follow(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.bg.bg.logs", return_value=0) as fn:
        result = runner.invoke(app, ["bg", "logs", "r", "-f"])
        assert result.exit_code == 0, result.output
        assert fn.call_args.args[1] == "r"
        assert fn.call_args.kwargs["follow"] is True


def test_bg_wait_propagates_exit_code(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.bg.bg.wait", return_value=5):
        result = runner.invoke(app, ["bg", "wait", "r"])
        assert result.exit_code == 5


def test_bg_wait_timeout_exits_124(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.bg.bg.wait", return_value=None):
        result = runner.invoke(app, ["bg", "wait", "r", "--timeout", "5"])
        assert result.exit_code == 124


def test_bg_stop_prints_confirmation(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.bg.bg.stop", return_value=0):
        result = runner.invoke(app, ["bg", "stop", "r"])
        assert result.exit_code == 0, result.output
        assert "Stopped r" in result.output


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


# ------------------------------- job partitions ---------------------------- #


def _user_profile_without_remote_dir(tmp_path: Path, monkeypatch) -> None:
    """A user-level profile (``~/.config/rcc/config.toml``, no project ``.rcc/``)
    that sets only ``host`` — the case that used to yield ``remote_dir="."`."""
    monkeypatch.delenv("XDG_CONFIG_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / ".config" / "rcc" / "config.toml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text('default = "alpha"\n[profiles.alpha]\nhost = "a"\n')


@pytest.mark.parametrize(
    "argv, needs_remote_dir",
    [
        (["tail", "9"], True),  # reads remote_dir/slurm-9.out
        (["tail", "9", "--file", "rel/out.log"], True),
        (["tail", "9", "--file", "/scratch/out.log"], False),  # absolute: no dir needed
        (["submit", "job.sh"], True),  # script path is relative to remote_dir
        (["list"], False),
        (["status", "9"], False),
        (["cancel", "9"], False),
        (["wait", "9"], False),
        (["partitions"], False),
        (["list", "--json"], False),
    ],
)
def test_cli_job_verbs_that_read_remote_dir_require_it(
    tmp_path: Path, monkeypatch, argv: list[str], needs_remote_dir: bool
):
    # Every job verb resolves the profile the same way; the ones that *use*
    # remote_dir must refuse to run with the "." fallback a user-level profile
    # without remote_dir would otherwise get.
    _user_profile_without_remote_dir(tmp_path, monkeypatch)
    stubs = {
        "rcc.slurm.tail": 0,
        "rcc.slurm.submit": 0,
        "rcc.slurm.list_jobs": 0,
        "rcc.slurm.status": 0,
        "rcc.slurm.cancel": 0,
        "rcc.slurm.wait_outcome": slurm.WaitResult(0, None),
        "rcc.slurm.partitions": [],
        "rcc.slurm.list_jobs_json": [],
    }
    import contextlib

    with contextlib.ExitStack() as stack:
        for target, value in stubs.items():
            stack.enter_context(patch(target, return_value=value))
        invoked = runner.invoke(app, ["job", *argv])
    if needs_remote_dir:
        assert invoked.exit_code == 2, invoked.output
        assert "needs a remote_dir" in invoked.output
    else:
        assert "needs a remote_dir" not in invoked.output, invoked.output


def _partitions() -> list[slurm.PartitionInfo]:
    return [
        slurm.PartitionInfo("general", True, "UP", "1-00:00:00", "OFF", 1, False),
        slurm.PartitionInfo("preempt", False, "UP", "4:00:00", "REQUEUE", 10, True),
    ]


def test_cli_job_partitions_text(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.partitions", return_value=_partitions()) as fn:
        invoked = runner.invoke(app, ["job", "partitions"])
    assert invoked.exit_code == 0, invoked.output
    assert fn.call_args.args[1] is None
    lines = invoked.output.splitlines()
    assert lines[0].split() == ["PARTITION", "DEFAULT", "STATE", "MAXTIME", "PREEMPTMODE", "TIER"]
    assert lines[1].startswith("general") and lines[2].startswith("preempt")
    assert "REQUEUE" in lines[2]


def test_cli_job_partitions_json_and_filter(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.partitions", return_value=_partitions()[1:]) as fn:
        invoked = runner.invoke(app, ["job", "partitions", "preempt", "--json"])
    assert invoked.exit_code == 0, invoked.output
    assert fn.call_args.args[1] == "preempt"
    rows = json.loads(invoked.stdout)
    assert rows == [
        {
            "name": "preempt",
            "default": False,
            "state": "UP",
            "max_time": "4:00:00",
            "preempt_mode": "REQUEUE",
            "priority_tier": 10,
            "preemptible": True,
        }
    ]


def test_cli_job_partitions_empty(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.partitions", return_value=[]):
        invoked = runner.invoke(app, ["job", "partitions"])
    assert invoked.exit_code == 0, invoked.output
    assert "no partitions" in invoked.stderr


# ------------------------------- job list/status --json --------------------- #


def test_cli_job_list_json(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    rows = [
        {"JobID": "12345", "Name": "train", "State": "RUNNING", "ok": None},
    ]
    with patch("rcc.slurm.list_jobs_json", return_value=rows) as list_fn:
        result = runner.invoke(app, ["job", "list", "--json", "--start"])
        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload == rows
        assert list_fn.call_args.kwargs["start"] is True


def test_cli_job_list_json_empty(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.list_jobs_json", return_value=[]):
        result = runner.invoke(app, ["job", "list", "--json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.output) == []


def test_cli_job_list_start_text_mode_includes_estimate(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    queue = "12|train|gpu|PENDING|0:00||Priority|1:30|Unknown||a|16:00|1"
    estimate = "12|18:00"
    results = [
        subprocess.CompletedProcess([], 0, row.replace("|", "\x1f"), "")
        for row in (queue, estimate)
    ]
    with (
        patch("rcc.slurm.ensure_slurm"),
        patch("rcc.slurm.run_remote_capture", side_effect=results),
    ):
        result = runner.invoke(app, ["job", "list", "--start"])
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        "JobID,Name,Partition,State,Time,NodeList,StartTime",
        "12,train,gpu,PENDING,0:00,,18:00",
    ]


def test_cli_job_update_passes_dependency_and_propagates_exit_code(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.update", return_value=4) as update_fn:
        result = runner.invoke(app, ["job", "update", "12", "--dependency", "afterok:42"])
    assert result.exit_code == 4
    assert update_fn.call_args.args[1:] == ("12", "afterok:42")


def test_cli_job_status_json(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    rows = [{"JobID": "9", "State": "FAILED", "exit_code": 3, "ok": False}]
    with patch("rcc.slurm.status_json", return_value=rows) as fn:
        result = runner.invoke(app, ["job", "status", "9", "--json"])
        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload == rows
        assert fn.call_args.args[1] == "9"


# ------------------------------- status --json ------------------------------ #


def test_status_json_open(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.status.mux_check", return_value=True):
        result = runner.invoke(app, ["status", "--json"])
        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload == {"controlmaster_open": True, "host": "alpha.example.com"}


def test_status_json_closed_does_not_exit_1(rcc_project: Path, monkeypatch):
    # text mode exits 1 when closed; --json stays 0 so wrappers can parse it.
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.status.mux_check", return_value=False):
        result = runner.invoke(app, ["status", "--json"])
        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload["controlmaster_open"] is False
