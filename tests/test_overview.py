from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from rcc import bg, ledger, overview, ui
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
        patch("rcc.overview.pilot.call", return_value={"pilots": []}) as p_call,
        patch("rcc.overview.bg.list_sessions", return_value=[]),
    ):
        status = overview.probe("p", make_profile())
    assert status.backend == "slurm"
    assert [job["id"] for job in status.jobs] == [524614]
    q_ps.assert_not_called()
    assert p_call.call_args.args[1] == "list"


PILOT_BEAT = {
    "alive": True,
    "job": "8800",
    "deadline_iso": "2026-12-13T12:00:00",
    "nodes": ["nid001", "nid002", "nid003"],
    "gpus_per_node": 4,
    "occupancy": {
        "nid001": {"tasks": [3], "exclusive": True, "free_gpus": []},
        "nid002": {"tasks": [], "exclusive": False, "free_gpus": [0, 1, 2, 3]},
        "nid003": {
            "tasks": [],
            "exclusive": False,
            "free_gpus": [0, 1, 2, 3],
            "bad": "node failure on nid003 (task 2 attempt 1, exit 1)",
        },
    },
}


def test_probe_lists_live_pilots_and_hides_idle_ones_without_l():
    pilots = [
        {"name": "main", "heartbeat": PILOT_BEAT, "counts": {"running": 1, "pending": 1}},
        {"name": "old", "heartbeat": {"alive": False}, "counts": {"done": 4}},
    ]
    with (
        patch("rcc.overview.mux_check", return_value=True),
        patch("rcc.overview.queue.resolve_backend", return_value="slurm"),
        patch("rcc.overview.slurm_queue.ps", return_value={"jobs": []}),
        patch("rcc.overview.pilot.call", return_value={"pilots": pilots}),
        patch("rcc.overview.bg.list_sessions", return_value=[]),
    ):
        live = overview.probe("p", make_profile())
        every = overview.probe("p", make_profile(), all_jobs=True)
    assert [item["name"] for item in live.pilots] == ["main"]
    assert [item["name"] for item in every.pilots] == ["main", "old"]


def test_render_shows_each_pilot_node_occupancy():
    status = overview.ProfileStatus("c", "clariden", "/scratch", ssh_open=True, backend="slurm")
    status.pilots = [{"name": "main", "heartbeat": PILOT_BEAT, "counts": {"running": 1}}]
    text = overview.render(overview.Overview(project=Path("/p"), default=None, profiles=[status]))
    lines = text.splitlines()
    assert "  pilot  main  job 8800 alive  until 2026-12-13T12:00:00  running 1" in lines
    by_node = {line.split()[0]: line.split() for line in lines if line.strip().startswith("nid")}
    assert by_node["nid001"][:3] == ["nid001", "excl", "task"] and "0/4" in by_node["nid001"]
    assert by_node["nid002"][:2] == ["nid002", "free"] and "4/4" in by_node["nid002"]
    assert by_node["nid003"][:4] == ["nid003", "bad", "node", "failure"]
    assert "nothing running" not in text


def test_probe_records_how_many_finished_jobs_were_left_out():
    with (
        patch("rcc.overview.mux_check", return_value=True),
        patch("rcc.overview.queue.resolve_backend", return_value="ssh"),
        patch("rcc.overview.queue.ps", return_value={"jobs": [], "finished": 3}),
        patch("rcc.overview.bg.list_sessions", return_value=[]),
    ):
        status = overview.probe("p", make_profile())
    assert status.jobs == [] and status.finished == 3 and status.empty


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
    assert result.all_jobs is False
    assert seen == ["alpha", "beta"]
    assert overview.collect(Path.cwd(), all_jobs=True).all_jobs is True


def test_collect_indexes_the_project_ledger_for_the_job_ids(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    (rcc_project / ".rcc" / "config.toml").write_text(TWO_PROFILES)
    ledger.record(
        rcc_project, {"kind": "detach", "profile": "beta", "name": "x", "job": "aaaa0001"}
    )
    monkeypatch.setattr(
        "rcc.overview.probe",
        lambda n, p, *, all_jobs=False: overview.ProfileStatus(n, p.host, p.remote_dir),
    )
    result = overview.collect(Path.cwd())
    assert result.tokens is not None
    assert result.tokens.for_session("beta", "x") == "aaaa0001"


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
    # A chip for the cluster, then fixed-width cells so the columns line up
    # across sections; (default) goes last so it does not push them out of line.
    assert lines[2] == "[ a ]  ssh open    queue ssh    h1:/srv/a  (default)"
    assert lines[-2] == "[ b ]  ssh closed               h2:/srv/b"
    assert (
        "  tmux   sweep                      created Tue Dec  3 10:00:00 2026  attached 0" in lines
    )
    by_id = {
        parts[0]: parts for line in lines if (parts := line.split()) and parts[0] in {"7", "8"}
    }
    assert by_id["7"] == ["7", "running", "prep", "-", "-"]  # AFTER is "-" without a dependency
    assert by_id["8"] == ["8", "pending", "train", "any:2", "7"]
    # No row has an exit code, so EXIT is not printed; AFTER is, because one depends.
    header = next(line for line in lines if line.split()[:1] == ["ID"])
    assert header.split() == ["ID", "STATE", "NAME", "GPUS", "AFTER"]
    for jid, parts in by_id.items():  # every cell starts under its column title
        row = next(line for line in lines if line.split()[:1] == [jid])
        assert row[header.index("NAME") :].startswith(parts[2])
        assert row[header.index("AFTER") :].strip() == parts[-1]
    assert "  ! SSH authentication or connection failed" in lines


def test_render_text_styles_the_chip_the_ssh_state_and_the_errors():
    text = overview.render_text(_sample())
    spans = {(text.plain[s.start : s.end], s.style) for s in text.spans}
    # the chip's name carries its host's color; the brackets around it do not
    assert (" a ", ui.chip_style("h1")) in spans
    assert (" b ", ui.chip_style("h2")) in spans
    assert ("ssh open", "green") in spans and ("ssh closed", "red") in spans
    assert ("  ! SSH authentication or connection failed", "red") in spans
    assert ("  (default)", "dim") in spans
    assert ("running", "green") in spans and ("pending", "yellow") in spans  # job states
    assert ui.chip_style("h1") in ui.CHIP_STYLES  # one of the known-good combos


def test_render_text_is_what_render_strips():
    assert overview.render_text(_sample()).plain == overview.render(_sample())


def test_render_lists_finished_rows_with_l_and_otherwise_hints_at_them():
    idle = overview.Overview(
        project=Path("/p"),
        default=None,
        profiles=[overview.ProfileStatus("a", "h", "/x", finished=12)],
    )
    assert overview.render(idle).splitlines()[-2:] == [
        "  nothing running",
        "  12 finished (rcc ps -l)",
    ]

    cancelled = {
        "id": 2,
        "name": "x",
        "state": "cancelled",
        "gpus": [2, 3],
        "exit_code": 1,
        "after": [],
    }
    everything = overview.Overview(
        project=Path("/p"),
        default=None,
        all_jobs=True,
        profiles=[overview.ProfileStatus("a", "h", "/x", finished=1, jobs=[cancelled])],
    )
    text = overview.render(everything)
    assert "finished (rcc ps -l)" not in text
    assert [line.split() for line in text.splitlines() if line.split()[:1] == ["2"]] == [
        ["2", "cancelled", "x", "2,3", "1"]
    ]
    assert any(
        line.split() == ["ID", "STATE", "NAME", "GPUS", "EXIT"] for line in text.splitlines()
    )


def test_render_keeps_the_hint_next_to_live_rows():
    status = overview.ProfileStatus(
        "a", "h", "/x", finished=3, jobs=[{"id": 4, "name": "n", "state": "running"}]
    )
    text = overview.render(overview.Overview(project=Path("/p"), default=None, profiles=[status]))
    lines = text.splitlines()
    assert lines[-1] == "  3 finished (rcc ps -l)"
    assert lines[-2].split() == ["4", "running", "n", "-"]


def test_render_joins_the_ledgers_job_ids_onto_sessions_and_rows():
    tokens = ledger.Tokens(by_id={("a", "7"): "aaaa0001"}, by_name={("a", "sweep"): "bbbb0002"})
    status = overview.ProfileStatus(
        "a",
        "h1",
        "/srv/a",
        backend="ssh",
        sessions=[bg.SessionInfo("sweep", "Tue", "0")],
        jobs=[
            {"id": 7, "name": "prep", "state": "running"},
            {"id": 8, "name": "train", "state": "pending"},  # not launched by rcc
        ],
    )
    lines = overview.render(
        overview.Overview(project=Path("/p"), default="a", profiles=[status], tokens=tokens)
    ).splitlines()
    assert lines[3].endswith("attached 0  job bbbb0002")
    header = next(line for line in lines if line.split()[:1] == ["ID"])
    assert header.split() == ["ID", "JOB", "STATE", "NAME", "GPUS"]
    rows = {line.split()[0]: line.split() for line in lines if line.split()[:1] in (["7"], ["8"])}
    assert rows["7"] == ["7", "aaaa0001", "running", "prep", "-"]
    assert rows["8"] == ["8", "-", "pending", "train", "-"]


def test_render_marks_idle_profiles():
    result = overview.Overview(
        project=Path("/p"), default=None, profiles=[overview.ProfileStatus("a", "h", "/x")]
    )
    text = overview.render(result)
    assert "[ a ]  ssh closed               h:/x" in text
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
    assert (
        "[ alpha ]  ssh open    queue ssh    alpha.example.com:/srv/alpha  (default)"
        in result.output
    )
    assert "[ beta  ]  ssh open    queue ssh    beta.example.com:/srv/beta" in result.output
    assert "nothing running" in result.output  # alpha
    assert any(
        line.split() == ["ID", "STATE", "NAME", "GPUS"] for line in result.output.splitlines()
    )
    queue_rows = [line for line in result.output.splitlines() if line.split()[:1] == ["1"]]
    assert len(queue_rows) == 1 and queue_rows[0].split() == ["1", "running", "beta", "-"]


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
