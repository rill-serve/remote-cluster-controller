from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch


from typer.testing import CliRunner

from rcc import bg
from rcc.cli import app

runner = CliRunner()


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
