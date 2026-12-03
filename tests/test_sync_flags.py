from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from rcc.cli import app

runner = CliRunner()


# ------------------------------- push/pull flags ---------------------------- #


def test_push_mirror_and_keep_remote_plumb_through(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.push._push") as push_fn:
        result = runner.invoke(
            app,
            ["push", "--mirror", "--keep-remote", "logs/", "--include", "*.bin"],
        )
        assert result.exit_code == 0, result.output
        kw = push_fn.call_args.kwargs
        assert kw["mirror"] is True
        assert kw["delete"] is False
        assert kw["keep_remote"] == ["logs/"]
        assert kw["includes"] == ["*.bin"]


def test_push_paths_and_no_ignore_plumb_through(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.push._push") as push_fn:
        result = runner.invoke(app, ["push", "--no-ignore", "jobs/sweep"])
        assert result.exit_code == 0, result.output
        kw = push_fn.call_args.kwargs
        assert kw["paths"] == ["jobs/sweep"]
        assert kw["no_ignore"] is True


def test_push_rejects_delete_and_mirror(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["push", "--delete", "--mirror"])
    assert result.exit_code != 0


def test_pull_paths_and_local_dest(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.pull._pull") as pull_fn:
        result = runner.invoke(app, ["pull", "jobs/sweep", "out/"])
        assert result.exit_code == 0, result.output
        kw = pull_fn.call_args.kwargs
        assert kw["paths"] == ["jobs/sweep"]
        assert kw["local_dest"] == Path("out/")
