from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from typer.testing import CliRunner

from rcc import slurm
from rcc.cli import app

runner = CliRunner()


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
        "rcc.slurm.submit_result": slurm.SubmitResult(0, None),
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
