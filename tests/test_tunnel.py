from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from rcc.cli import app

runner = CliRunner()


# ------------------------------- tunnel ------------------------------------- #


def test_tunnel_builds_forward_argv_from_profile(tmp_path: Path, monkeypatch):
    project = tmp_path / "p"
    rcc = project / ".rcc"
    rcc.mkdir(parents=True)
    (rcc / "config.toml").write_text(
        'default = "a"\n[profiles.a]\nhost="h"\nremote_dir="/r"\n'
        '[profiles.a.tunnel]\nremote_port=8000\nlocal_port=9000\nremote_host="head"\n'
    )
    (rcc / "rccignore").write_text("")
    monkeypatch.chdir(project)
    captured = {}

    def fake_run(argv):
        captured["argv"] = argv
        raise KeyboardInterrupt

    with (
        patch("rcc.ssh._user_mux_options", return_value=None),
        patch("rcc.commands.tunnel.subprocess.run", side_effect=fake_run),
    ):
        result = runner.invoke(app, ["tunnel"])
    assert result.exit_code == 0, result.output
    assert "9000:head:8000" in captured["argv"]
    assert captured["argv"][-1] == "h"


def test_tunnel_explicit_flags_override_profile(tmp_path: Path, monkeypatch):
    project = tmp_path / "p"
    rcc = project / ".rcc"
    rcc.mkdir(parents=True)
    (rcc / "config.toml").write_text('default = "a"\n[profiles.a]\nhost="h"\nremote_dir="/r"\n')
    (rcc / "rccignore").write_text("")
    monkeypatch.chdir(project)
    captured = {}

    def fake_run(argv):
        captured["argv"] = argv
        raise KeyboardInterrupt

    with (
        patch("rcc.ssh._user_mux_options", return_value=None),
        patch("rcc.commands.tunnel.subprocess.run", side_effect=fake_run),
    ):
        result = runner.invoke(app, ["tunnel", "--remote-port", "80", "--local-port", "8080"])
    assert result.exit_code == 0, result.output
    assert "8080:localhost:80" in captured["argv"]


def test_tunnel_without_port_errors(tmp_path: Path, monkeypatch):
    project = tmp_path / "p"
    rcc = project / ".rcc"
    rcc.mkdir(parents=True)
    (rcc / "config.toml").write_text('default = "a"\n[profiles.a]\nhost="h"\nremote_dir="/r"\n')
    (rcc / "rccignore").write_text("")
    monkeypatch.chdir(project)
    result = runner.invoke(app, ["tunnel"])
    assert result.exit_code != 0
    assert "remote port" in result.output.lower()
