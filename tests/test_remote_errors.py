"""Remote-failure classification: one function instead of per-verb ``command -v`` pre-flights."""

from __future__ import annotations

import subprocess

import pytest

from rcc import bg, slurm, slurm_queue
from rcc.config import Profile
from rcc.errors import RemoteError
from rcc.ssh import not_installed_error, raise_for_remote

PROFILE = Profile(host="cluster.example.com", remote_dir="/srv/app")


def cp(code: int, stderr: str = "", stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, stdout, stderr)


# ------------------------------ classification ------------------------------ #


def test_success_is_silent():
    raise_for_remote(
        PROFILE, cp(0, stderr="warning: something mild"), "squeue", default="x"
    )  # no raise


def test_exit_127_is_the_not_installed_hint():
    with pytest.raises(RemoteError) as ei:
        raise_for_remote(
            PROFILE,
            cp(127, "bash: line 1: sbatch: command not found\n"),
            "Slurm (sbatch)",
            default="x",
        )
    assert ei.value.exit_code == 127
    assert str(ei.value) == (
        "Slurm (sbatch) does not appear to be installed on cluster.example.com "
        "(bash: line 1: sbatch: command not found)"
    )
    assert not_installed_error(PROFILE, cp(1), "squeue") is None
    assert not_installed_error(PROFILE, cp(127), "tmux") is not None


def test_ssh_failures_keep_their_diagnostics():
    with pytest.raises(RemoteError, match="SSH authentication or connection failed") as ei:
        raise_for_remote(PROFILE, cp(255), "squeue", default="x")
    assert ei.value.exit_code == 255
    with pytest.raises(RemoteError, match="Permission denied"):
        raise_for_remote(PROFILE, cp(1, "Permission denied (publickey)."), "squeue", default="x")


def test_other_failures_carry_stderr_then_the_remote_code():
    with pytest.raises(RemoteError, match="^sbatch: error: Queue full$") as ei:
        raise_for_remote(PROFILE, cp(3, "sbatch: error: Queue full\n"), "sbatch", default="unused")
    assert ei.value.exit_code == 3
    with pytest.raises(RemoteError, match="^squeue exited non-zero$"):
        raise_for_remote(PROFILE, cp(2), "squeue", default="squeue exited non-zero")


def test_stderr_can_be_left_out_of_the_message_when_already_shown():
    with pytest.raises(RemoteError, match="^squeue exited non-zero$"):
        raise_for_remote(
            PROFILE,
            cp(1, "squeue: error: Communication connection failure\n"),
            "squeue",
            default="squeue exited non-zero",
            stderr_in_message=False,
        )


# ------------------- no pre-flight round trip before the real command ------------------- #


def test_submit_result_makes_exactly_one_remote_call(fake_remote):
    fake_remote.reply(stdout="Submitted batch job 7\n")
    assert slurm.submit_result(PROFILE, "job.sh", []).job_id == "7"
    assert len(fake_remote) == 1
    assert fake_remote.argv()[0] == "sbatch"  # not "command -v sbatch"


def test_submit_result_turns_127_into_the_hint(fake_remote):
    fake_remote.reply(stderr="bash: sbatch: command not found\n", code=127)
    with pytest.raises(RemoteError, match="does not appear to be installed") as ei:
        slurm.submit_result(PROFILE, "job.sh", [])
    assert ei.value.exit_code == 127


def test_queue_add_makes_exactly_one_remote_call(fake_remote):
    fake_remote.reply(stdout="Submitted batch job 9\n")
    assert slurm_queue.add(PROFILE, {"name": "x", "command": ["true"]})["id"] == 9
    assert len(fake_remote) == 1 and fake_remote.argv()[0] == "sbatch"


def test_bg_start_makes_exactly_one_remote_call(fake_remote):
    assert bg.start(PROFILE, "sweep", ["python", "train.py"]) == "sweep"
    assert len(fake_remote) == 1 and fake_remote.argv()[0] == "tmux"
    assert "tmux new-session" in fake_remote.last.text


def test_bg_start_turns_127_into_the_hint(fake_remote):
    fake_remote.reply(stderr="tmux: command not found\n", code=127)
    with pytest.raises(RemoteError, match="tmux .* does not appear to be installed") as ei:
        bg.start(PROFILE, "sweep", ["true"])
    assert ei.value.exit_code == 127


# --------------------------- previously swallowed --------------------------- #


def test_status_json_no_longer_returns_empty_on_sacct_failure(fake_remote):
    fake_remote.reply(stderr="sacct: error: Invalid job id\n", code=1)
    with pytest.raises(RemoteError, match="Invalid job id") as ei:
        slurm.status_json(PROFILE, "999")
    assert ei.value.exit_code == 1
    assert fake_remote.argv()[0] == "sacct"


def test_streamed_failure_message_keeps_the_127_hint():
    assert slurm.stream_failure_message(127, "scancel", "h") == (
        "scancel does not appear to be installed on h (exit 127)"
    )
    assert slurm.stream_failure_message(3, "sacct", "h") == "sacct exited non-zero"
