from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from rcc import bg, overview
from rcc.cli import app
from rcc.config import Profile, project_profile_names
from rcc.errors import ConfigError, RemoteError

runner = CliRunner()

TWO_PROFILES = (
    'default = "alpha"\n'
    "\n"
    "[profiles.alpha]\n"
    'host = "alpha.example.com"\n'
    'remote_dir = "/srv/alpha"\n'
    "\n"
    "[profiles.beta]\n"
    'host = "beta.example.com"\n'
    'remote_dir = "/srv/beta"\n'
)


def make_profile(**kw) -> Profile:
    base = {"host": "h", "remote_dir": "/srv/app"}
    base.update(kw)
    return Profile(**base)


# ------------------------------- scope ------------------------------------- #


def test_project_profile_names_reads_the_project_file(rcc_project: Path):
    assert project_profile_names(rcc_project) == {"alpha"}


def test_project_profile_names_none_without_project(tmp_path: Path):
    assert project_profile_names(tmp_path) is None


def test_targets_default_to_the_projects_own_profiles(
    rcc_project: Path, isolated_user_config: Path, monkeypatch
):
    # A user-level profile the project never mentions is not one of its hosts.
    isolated_user_config.parent.mkdir(parents=True)
    isolated_user_config.write_text(
        '[profiles.alpha]\nhost = "alpha.example.com"\n'
        '[profiles.other]\nhost = "other.example.com"\n'
    )
    monkeypatch.chdir(rcc_project)
    default, selected = overview.targets(Path.cwd())
    assert default == "alpha"
    assert set(selected) == {"alpha"}
    assert selected["alpha"].remote_dir == "/srv/alpha"


def test_targets_fall_back_to_every_profile_without_a_project(
    tmp_path: Path, isolated_user_config: Path, monkeypatch
):
    # No .rcc/: the user config is all there is, so every profile is in scope.
    isolated_user_config.parent.mkdir(parents=True)
    isolated_user_config.write_text(
        '[profiles.a]\nhost = "a"\n[profiles.b]\nhost = "b"\nremote_dir = "/x"\n'
    )
    monkeypatch.chdir(tmp_path)
    default, selected = overview.targets(Path.cwd())
    assert default is None  # two profiles, no `default` -> not chosen implicitly
    assert set(selected) == {"a", "b"}
    assert selected["a"].remote_dir == "."  # a bare user profile has no remote_dir
    assert selected["b"].remote_dir == "/x"


def test_targets_with_an_override_narrow_to_one_profile(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    (rcc_project / ".rcc" / "config.toml").write_text(TWO_PROFILES)
    default, selected = overview.targets(Path.cwd(), profile="beta")
    assert default == "alpha"
    assert set(selected) == {"beta"}
    assert selected["beta"].host == "beta.example.com"


def test_targets_host_override_resolves_the_default(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    (rcc_project / ".rcc" / "config.toml").write_text(TWO_PROFILES)
    _, selected = overview.targets(Path.cwd(), host="elsewhere")
    assert set(selected) == {"alpha"}
    assert selected["alpha"].host == "elsewhere"


# ------------------------------- probe ------------------------------------- #


def test_probe_collects_tmux_and_queue_rows():
    with (
        patch("rcc.overview.mux_check", return_value=True),
        patch("rcc.overview.queue.resolve_backend", return_value="ssh"),
        patch(
            "rcc.overview.queue.ps",
            return_value={"jobs": [{"id": 1, "name": "a", "state": "running", "backend": "ssh"}]},
        ) as q_ps,
        patch("rcc.overview.bg.list_sessions", return_value=[bg.SessionInfo("s", "Tue", "0")]),
    ):
        status = overview.probe("p", make_profile(), all_jobs=True)
    assert (status.ssh_open, status.backend) == (True, "ssh")
    assert [s.name for s in status.sessions] == ["s"]
    assert [job["id"] for job in status.jobs] == [1]
    assert status.errors == []
    assert q_ps.call_args.kwargs["all"] is True


def test_probe_reads_slurm_when_that_is_the_backend():
    with (
        patch("rcc.overview.mux_check", return_value=True),
        patch("rcc.overview.queue.resolve_backend", return_value="slurm"),
        patch(
            "rcc.overview.slurm_queue.ps",
            return_value={"jobs": [{"id": 524614, "state": "running", "backend": "slurm"}]},
        ),
        patch("rcc.overview.queue.ps") as q_ps,
        patch("rcc.overview.bg.list_sessions", return_value=[]),
    ):
        status = overview.probe("p", make_profile())
    assert status.backend == "slurm"
    assert [job["id"] for job in status.jobs] == [524614]
    q_ps.assert_not_called()


def test_probe_reports_an_unreachable_host_without_waiting_on_tmux():
    with (
        patch("rcc.overview.mux_check", return_value=False),
        patch(
            "rcc.overview.queue.resolve_backend",
            side_effect=RemoteError("SSH authentication or connection failed for h", exit_code=255),
        ),
        patch("rcc.overview.bg.list_sessions") as tmux,
    ):
        status = overview.probe("p", make_profile())
    assert status.ssh_open is False
    assert status.backend is None
    assert len(status.errors) == 1 and "connection failed" in status.errors[0]
    tmux.assert_not_called()


def test_probe_keeps_going_when_only_the_queue_is_broken():
    # No python3 on the host: the dispatcher cannot answer, tmux still can.
    with (
        patch("rcc.overview.mux_check", return_value=True),
        patch("rcc.overview.queue.resolve_backend", return_value="ssh"),
        patch(
            "rcc.overview.queue.ps", side_effect=RemoteError("python3 is required", exit_code=127)
        ),
        patch("rcc.overview.bg.list_sessions", return_value=[bg.SessionInfo("s", "Tue", "0")]),
    ):
        status = overview.probe("p", make_profile())
    assert [s.name for s in status.sessions] == ["s"]
    assert "python3" in status.errors[0]


def test_probe_records_unexpected_exceptions_instead_of_raising():
    with (
        patch("rcc.overview.mux_check", return_value=True),
        patch("rcc.overview.queue.resolve_backend", return_value="ssh"),
        patch("rcc.overview.queue.ps", side_effect=RuntimeError("boom")),
        patch("rcc.overview.bg.list_sessions", return_value=[]),
    ):
        status = overview.probe("p", make_profile())
    assert status.errors == ["RuntimeError: boom"]


def test_collect_probes_concurrently_and_keeps_config_order(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    (rcc_project / ".rcc" / "config.toml").write_text(TWO_PROFILES)
    seen: list[str] = []

    def fake_probe(name, profile, *, all_jobs=False):
        seen.append(name)
        return overview.ProfileStatus(name, profile.host, profile.remote_dir)

    monkeypatch.setattr("rcc.overview.probe", fake_probe)
    result = overview.collect(Path.cwd())
    assert [s.profile for s in result.profiles] == ["alpha", "beta"]
    assert result.default == "alpha"
    assert result.project == rcc_project
    assert seen == ["alpha", "beta"]


def test_collect_with_no_profiles_is_empty(tmp_path: Path, isolated_user_config: Path, monkeypatch):
    # A user config with profiles but none named by the project (and no project)
    # still yields the whole set; an explicitly unknown profile is a config error.
    isolated_user_config.parent.mkdir(parents=True)
    isolated_user_config.write_text('[profiles.a]\nhost = "a"\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "rcc.overview.probe",
        lambda n, p, *, all_jobs=False: overview.ProfileStatus(n, p.host, p.remote_dir),
    )
    assert [s.profile for s in overview.collect(Path.cwd()).profiles] == ["a"]
    with pytest.raises(ConfigError, match="not defined"):
        overview.collect(Path.cwd(), profile="zzz")


# ------------------------------- render ------------------------------------ #


def _sample() -> overview.Overview:
    return overview.Overview(
        project=Path("/p"),
        default="a",
        profiles=[
            overview.ProfileStatus(
                "a",
                "h1",
                "/srv/a",
                ssh_open=True,
                backend="ssh",
                sessions=[bg.SessionInfo("sweep", "Tue Dec  3 10:00:00 2026", "0")],
                jobs=[
                    {
                        "id": 7,
                        "name": "prep",
                        "state": "running",
                        "backend": "ssh",
                        "gpus": None,
                        "exit_code": None,
                        "after": [],
                    },
                    {
                        "id": 8,
                        "name": "train",
                        "state": "pending",
                        "backend": "ssh",
                        "gpus": {"mode": "any", "count": 2},
                        "exit_code": None,
                        "after": [7],
                    },
                ],
            ),
            overview.ProfileStatus(
                "b",
                "h2",
                "/srv/b",
                ssh_open=False,
                errors=["SSH authentication or connection failed"],
            ),
        ],
    )


def test_render_sections_per_profile_with_a_default_marker():
    text = overview.render(_sample())
    lines = text.splitlines()
    assert lines[0] == "/p"
    assert "a (default) · h1:/srv/a · ssh open · queue ssh" in lines
    assert (
        "  tmux   sweep                      created Tue Dec  3 10:00:00 2026  attached 0" in lines
    )
    by_id = {line.split()[1]: line for line in lines if line.startswith("  queue")}
    assert by_id["7"].split() == ["queue", "7", "running", "prep", "-"]
    assert by_id["8"].split() == ["queue", "8", "pending", "train", "any:2", "7"]
    assert "b · h2:/srv/b · ssh closed" in lines
    assert "  ! SSH authentication or connection failed" in lines


def test_render_marks_idle_profiles():
    result = overview.Overview(
        project=Path("/p"), default=None, profiles=[overview.ProfileStatus("a", "h", "/x")]
    )
    text = overview.render(result)
    assert "a · h:/x · ssh closed" in text
    assert text.rstrip().endswith("nothing running")


def test_render_says_so_when_nothing_is_configured():
    text = overview.render(overview.Overview(project=Path("/p"), default=None, profiles=[]))
    assert text == "/p\nno profiles configured"


def test_to_json_is_serializable_and_keeps_the_shapes():
    data = overview.to_json(_sample())
    json.dumps(data)  # must not raise
    assert data["project"] == "/p" and data["default"] == "a"
    first = data["profiles"][0]
    assert first["sessions"] == [
        {"name": "sweep", "created": "Tue Dec  3 10:00:00 2026", "attached": "0"}
    ]
    assert [job["id"] for job in first["jobs"]] == [7, 8]


# --------------------------------- cli ------------------------------------- #


def _fake_probe(name, profile, *, all_jobs=False):
    return overview.ProfileStatus(
        name,
        profile.host,
        profile.remote_dir,
        ssh_open=True,
        backend="ssh",
        jobs=[{"id": 1, "name": name, "state": "running", "backend": "ssh"}]
        if name == "beta"
        else [],
    )


def test_cli_ps_shows_every_project_profile(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    (rcc_project / ".rcc" / "config.toml").write_text(TWO_PROFILES)
    monkeypatch.setattr("rcc.overview.probe", _fake_probe)
    result = runner.invoke(app, ["ps"])
    assert result.exit_code == 0, result.output
    assert "alpha (default) · alpha.example.com:/srv/alpha · ssh open · queue ssh" in result.output
    assert "beta · beta.example.com:/srv/beta · ssh open · queue ssh" in result.output
    assert "nothing running" in result.output  # alpha
    queue_rows = [line for line in result.output.splitlines() if line.startswith("  queue")]
    assert len(queue_rows) == 1 and queue_rows[0].split() == ["queue", "1", "running", "beta", "-"]


def test_cli_ps_profile_flag_narrows(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    (rcc_project / ".rcc" / "config.toml").write_text(TWO_PROFILES)
    monkeypatch.setattr("rcc.overview.probe", _fake_probe)
    result = runner.invoke(app, ["--profile", "beta", "ps"])
    assert result.exit_code == 0, result.output
    assert "beta" in result.output and "alpha" not in result.output


def test_cli_ps_json(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    (rcc_project / ".rcc" / "config.toml").write_text(TWO_PROFILES)
    monkeypatch.setattr("rcc.overview.probe", _fake_probe)
    result = runner.invoke(app, ["ps", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["default"] == "alpha"
    assert [p["profile"] for p in data["profiles"]] == ["alpha", "beta"]


def test_cli_ps_all_passes_through_to_the_probe(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    flags: list[bool] = []

    def probe(name, profile, *, all_jobs=False):
        flags.append(all_jobs)
        return overview.ProfileStatus(name, profile.host, profile.remote_dir)

    monkeypatch.setattr("rcc.overview.probe", probe)
    assert runner.invoke(app, ["ps"]).exit_code == 0
    assert runner.invoke(app, ["ps", "-l"]).exit_code == 0
    assert flags == [False, True]


def test_cli_ps_unknown_profile_is_a_config_error(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["ps", "--profile", "nope"])
    assert result.exit_code == 2
    assert "not defined" in result.output
