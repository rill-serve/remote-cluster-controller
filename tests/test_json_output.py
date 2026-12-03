from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch


from typer.testing import CliRunner

from rcc.cli import app

runner = CliRunner()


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
