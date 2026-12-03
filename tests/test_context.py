"""The shared --profile/--host/--remote-dir machinery in rcc.context."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rcc.cli import app
from rcc.config import Profile, resolve_profile
from rcc.context import resolve_profile_cli, set_cli_overrides, CliOverrides
from rcc.errors import ConfigError

runner = CliRunner()


@pytest.fixture
def project(tmp_path: Path, monkeypatch) -> Path:
    project = tmp_path / "p"
    rcc = project / ".rcc"
    rcc.mkdir(parents=True)
    (rcc / "config.toml").write_text(
        'default = "alpha"\n[profiles.alpha]\nhost = "a"\nremote_dir = "/srv/a"\n'
        '[profiles.beta]\nhost = "b"\nremote_dir = "/srv/b"\n'
    )
    monkeypatch.chdir(project)
    monkeypatch.delenv("XDG_CONFIG_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # no user-level config
    return project


def test_resolve_profile_cli_defaults_to_the_config_default(project: Path):
    assert resolve_profile_cli(None, None, None) == resolve_profile(project)


def test_resolve_profile_cli_applies_command_flags(project: Path):
    p = resolve_profile_cli("beta", "other", "/x")
    assert (p.host, p.remote_dir) == ("other", "/x")


def test_resolve_profile_cli_merges_root_level_flags(project: Path):
    # `rcc --profile beta job list` sets the context; the verb's own flags win.
    set_cli_overrides(CliOverrides(profile="beta"))
    try:
        assert resolve_profile_cli(None, None, None).host == "b"
        assert resolve_profile_cli("alpha", None, None).host == "a"
    finally:
        set_cli_overrides(CliOverrides())


def test_resolve_profile_cli_require_remote_dir(project: Path):
    (project / ".rcc" / "config.toml").write_text('[profiles.alpha]\nhost = "a"\n')  # no remote_dir
    with pytest.raises(ConfigError):
        resolve_profile_cli("alpha", None, None)
    assert resolve_profile_cli("alpha", None, None, require_remote_dir=False).remote_dir == "."
    assert resolve_profile_cli("alpha", None, "/given").remote_dir == "/given"


def test_resolve_profile_cli_start_override(tmp_path: Path, project: Path, monkeypatch):
    # push/pull resolve from the project dir they found, not from the cwd
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    with pytest.raises(ConfigError):
        resolve_profile_cli(None, None, None)  # no .rcc/ above the cwd, no user config
    assert resolve_profile_cli(None, None, None, start=project).host == "a"


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--help"],
        ["job", "list", "--help"],
        ["q", "ps", "--help"],
        ["bg", "ps", "--help"],
        ["push", "--help"],
    ],
)
def test_every_verb_documents_the_profile_flags(argv: list[str]):
    # The three options are declared once (ProfileOpt/HostOpt/RemoteDirOpt), so
    # none of them can go undocumented again.
    result = runner.invoke(app, argv, terminal_width=160)
    assert result.exit_code == 0, result.output
    flat = re.sub(r"[\s│╭╮╰╯─]+", " ", result.output)  # rich box + wrapping
    assert "Profile to use" in flat
    assert "Override the profile's host" in flat
    assert "Override the profile's remote_dir" in flat


def test_profile_defaults_untouched():
    # the dataclass the resolver returns is the config's, not a copy with new fields
    assert Profile(host="h", remote_dir="/r").slurm is None
