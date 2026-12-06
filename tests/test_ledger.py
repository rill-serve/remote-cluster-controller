from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from rcc import ledger
from rcc.cli import app
from rcc.errors import ConfigError, RemoteError, UsageError
from rcc.slurm import SubmitResult

runner = CliRunner()


@pytest.fixture(autouse=True)
def _builtin_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """``q add`` resolves the backend with an ssh probe; tests have no host."""
    monkeypatch.setattr("rcc.queue.resolve_backend", lambda _profile, requested=None: "ssh")


def entries_of(project: Path) -> list[dict]:
    return ledger.read(project / ".rcc" / "ledger.jsonl")


# --------------------------------- file ------------------------------------ #


def test_path_is_under_the_project_rcc_dir(rcc_project: Path, tmp_path: Path):
    assert ledger.path(rcc_project) == rcc_project / ".rcc" / "ledger.jsonl"
    assert ledger.path(tmp_path) is None


def test_record_appends_one_json_line_per_launch(rcc_project: Path):
    target = ledger.record(rcc_project, {"kind": "detach", "profile": "alpha", "name": "sweep"})
    assert target == rcc_project / ".rcc" / "ledger.jsonl"
    ledger.record(rcc_project, {"kind": "queue", "profile": "alpha", "id": 7})
    rows = entries_of(rcc_project)
    assert [row["kind"] for row in rows] == ["detach", "queue"]  # append, never overwrite
    row = rows[0]
    assert row["name"] == "sweep"
    assert row["project"] == str(rcc_project)  # filled in: the remote never knows this
    assert "T" in row["time"] and "+" in row["time"]  # local time, with offset


def test_record_outside_a_project_is_a_no_op(tmp_path: Path):
    assert ledger.record(tmp_path, {"kind": "detach"}) is None


def test_record_never_raises_on_io_error(rcc_project: Path, caplog):
    # A directory where the file should be: open() fails, the launch still succeeded.
    (rcc_project / ".rcc" / "ledger.jsonl").mkdir()
    assert ledger.record(rcc_project, {"kind": "detach"}) == rcc_project / ".rcc" / "ledger.jsonl"
    assert "could not append" in caplog.text


def test_read_skips_blank_and_damaged_lines(rcc_project: Path):
    target = rcc_project / ".rcc" / "ledger.jsonl"
    target.write_text('{"kind": "detach"}\n\nnot json\n[1, 2]\n{"kind": "queue"}\n')
    assert [row["kind"] for row in ledger.read(target)] == ["detach", "queue"]


def test_read_missing_file_is_empty(tmp_path: Path):
    assert ledger.read(tmp_path / "nope.jsonl") == []


# -------------------------------- render ----------------------------------- #


def test_command_text_joins_argv_and_passes_snippets_through():
    assert ledger.command_text({"command": ["python", "train.py", "--x", "a b"]}) == (
        "python train.py --x 'a b'"
    )
    assert ledger.command_text({"command": "a | b"}) == "a | b"
    assert ledger.command_text({}) == ""


def test_render_is_a_table_with_one_row_per_launch(tmp_path: Path):
    target = tmp_path / "ledger.jsonl"
    entries = [
        {
            "time": "2026-12-03T10:00:00+08:00",
            "profile": "alpha",
            "kind": "detach",
            "name": "sweep",
            "command": ["python", "t.py"],
        },
        {
            "time": "2026-12-03T10:05:00+08:00",
            "profile": "alpha",
            "kind": "queue",
            "id": 7,
            "name": "prep",
            "command": ["python", "p.py"],
        },
        {
            "time": "2026-12-03T11:00:00+08:00",
            "profile": "beta",
            "kind": "slurm",
            "id": "524614",
            "command": ["job.sh"],
        },
    ]
    text = ledger.render(entries, path=target)
    lines = text.splitlines()
    assert lines[0] == f"{target} — 3 entries"
    assert lines[2].split() == ["TIME", "PROFILE", "KIND", "JOB", "REF", "COMMAND"]
    assert lines[3].split() == [
        "2026-12-03",
        "10:00:00",
        "alpha",
        "detach",
        "-",  # no job id on a hand-written line
        "sweep",
        "python",
        "t.py",
    ]
    assert lines[4].split() == [
        "2026-12-03",
        "10:05:00",
        "alpha",
        "queue",
        "-",
        "7",
        "prep",
        "python",
        "p.py",
    ]
    assert lines[5].split() == ["2026-12-03", "11:00:00", "beta", "slurm", "-", "524614", "job.sh"]


def test_render_shows_the_job_id(rcc_project: Path):
    ledger.record(
        rcc_project, {"kind": "detach", "profile": "alpha", "name": "sweep", "job": "k7v3q9f2"}
    )
    target = rcc_project / ".rcc" / ledger.LEDGER
    (row,) = ledger.read(target)
    lines = ledger.render([row], path=target).splitlines()
    assert lines[2].split() == ["TIME", "PROFILE", "KIND", "JOB", "REF", "COMMAND"]
    assert lines[3].split()[4] == "k7v3q9f2"


def test_render_singles_out_one_entry_and_mentions_an_empty_ledger(tmp_path: Path):
    target = tmp_path / "ledger.jsonl"
    assert "1 entry" in ledger.render([{"kind": "detach"}], path=target)
    assert "no launches" in ledger.render([], path=target)


# --------------------------------- hooks ----------------------------------- #


def test_run_detach_records_a_ledger_line(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.run.bg.start", return_value="sweep-1") as start:
        result = runner.invoke(
            app,
            ["run", "--detach", "--name", "sweep.1", "--env", "E=1", "--", "python", "t.py"],
        )
    assert result.exit_code == 0, result.output
    (row,) = entries_of(rcc_project)
    assert row["kind"] == "detach"
    assert row["profile"] == "alpha"
    assert (row["host"], row["remote_dir"]) == ("alpha.example.com", "/srv/alpha")
    assert row["name"] == "sweep-1"  # the sanitized name tmux actually got
    assert f"logs: rcc logs {row['job']} -f" in result.output  # the id, printed once
    assert row["command"] == ["python", "t.py"]
    assert row["cwd"] == "/srv/alpha"
    assert row["env"] == {"E": "1"}  # CLI env only; profile env lives in config.toml
    assert row["gpus"] is None and row["docker"] is None
    start.assert_called_once()


def test_run_detach_through_docker_and_gpus_notes_both(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    config = rcc_project / ".rcc" / "config.toml"
    config.write_text(
        config.read_text()
        + '\n[profiles.alpha.docker]\nimage = "img:cuda"\nworkdir = "/workspace"\n'
    )
    with (
        patch("rcc.commands.run.bg.start", return_value="gpu-run"),
        patch("rcc.gpu.run_argv", return_value=["true"]),
        patch("rcc.gpu.parse_indices", return_value=[0]),
    ):
        result = runner.invoke(
            app,
            [
                "run",
                "--detach",
                "--name",
                "gpu-run",
                "--docker",
                "--gpus",
                "0",
                "--",
                "python",
                "t.py",
            ],
        )
    assert result.exit_code == 0, result.output
    (row,) = entries_of(rcc_project)
    assert row["docker"] == "img:cuda"
    assert row["gpus"] == "0"


def test_run_detach_records_env_flags_but_not_env_file_contents(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    (rcc_project / ".env").write_text("TOKEN=s3cret\nE=1\n")
    with patch("rcc.commands.run.bg.start", return_value="r"):
        result = runner.invoke(
            app, ["run", "--detach", "--env-file", ".env", "--env", "E=2", "--", "true"]
        )
    assert result.exit_code == 0, result.output
    (row,) = entries_of(rcc_project)
    assert row["env"] == {"E": "2"}  # the flag, not the file's contents
    assert row["env_file"] == ".env"  # the file is named, not copied
    assert "s3cret" not in (rcc_project / ".rcc" / "ledger.jsonl").read_text()


def test_run_in_the_foreground_leaves_no_ledger_line(rcc_project: Path, monkeypatch, fake_remote):
    monkeypatch.chdir(rcc_project)
    assert runner.invoke(app, ["run", "--", "true"]).exit_code == 0
    assert len(fake_remote) == 1
    assert not (rcc_project / ".rcc" / "ledger.jsonl").exists()


def test_run_detach_that_fails_to_launch_records_nothing(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.run.bg.start", side_effect=RemoteError("tmux error", exit_code=1)):
        result = runner.invoke(app, ["run", "--detach", "--", "true"])
    assert result.exit_code == 1
    assert not (rcc_project / ".rcc" / "ledger.jsonl").exists()


def test_q_add_records_a_ledger_line(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    captured = {}

    def fake_add(_profile, spec, *, after=None):
        captured["spec"] = spec
        return {"id": 3, "name": spec["name"], "after": [1]}

    monkeypatch.setattr("rcc.commands.queue.queue.add", fake_add)
    monkeypatch.setattr("rcc.commands.queue.queue.ensure_daemon", lambda *a, **k: True)
    result = runner.invoke(
        app,
        [
            "q",
            "add",
            "--name",
            "sweep.1",
            "--after",
            "prep",
            "--env",
            "E=1",
            "--",
            "python",
            "t.py",
        ],
    )
    assert result.exit_code == 0, result.output
    (row,) = entries_of(rcc_project)
    assert row["kind"] == "queue" and row["backend"] == "ssh"
    assert row["profile"] == "alpha"
    assert row["id"] == 3 and row["name"] == "sweep-1"
    assert f"logs: rcc logs {row['job']} -f   wait: rcc q wait 3" in result.output
    assert row["command"] == ["python", "t.py"]
    assert row["after"] == ["prep"]
    assert row["env"] == {"E": "1"}


def test_q_add_shell_mode_records_the_snippet(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    monkeypatch.setattr(
        "rcc.commands.queue.queue.add",
        lambda _p, spec, *, after=None: {"id": 1, "name": spec["name"], "after": []},
    )
    monkeypatch.setattr("rcc.commands.queue.queue.ensure_daemon", lambda *a, **k: True)
    assert runner.invoke(app, ["q", "add", "-s", "a | b"]).exit_code == 0
    (row,) = entries_of(rcc_project)
    assert row["command"] == "a | b"


def test_job_submit_records_the_job_id(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.submit_result", return_value=SubmitResult(0, "524614")):
        result = runner.invoke(
            app,
            [
                "job",
                "submit",
                "train.sh",
                "--extra-env",
                "EPOCHS=10",
                "--dependency",
                "afterok:1",
                "--partition",
                "preempt",
            ],
        )
    assert result.exit_code == 0, result.output
    (row,) = entries_of(rcc_project)
    assert row["kind"] == "slurm" and row["id"] == "524614"
    assert f"logs: rcc logs {row['job']} -f" in result.output
    assert row["command"] == ["train.sh"]
    assert row["env"] == {"EPOCHS": "10"}
    assert row["dependency"] == "afterok:1"
    assert row["partition"] == "preempt"
    assert row["retry_on_preempt"] is None


def test_job_submit_with_wait_records_even_a_failing_job(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.submit_result", return_value=SubmitResult(7, None)):
        result = runner.invoke(app, ["job", "submit", "train.sh", "--wait"])
    assert result.exit_code == 7
    (row,) = entries_of(rcc_project)
    assert row["id"] is None  # streamed, so never parsed — but the job did run


def test_job_submit_rejected_by_sbatch_records_nothing(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.submit_result", return_value=SubmitResult(1, None)):
        result = runner.invoke(app, ["job", "submit", "train.sh"])
    assert result.exit_code == 1
    assert not (rcc_project / ".rcc" / "ledger.jsonl").exists()


def test_job_submit_retry_on_preempt_records_every_attempt(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    seen: list[str] = []

    def fake_retry(_profile, _script, _env, *, on_submit=None, **kw):
        for job_id in ("900", "901"):
            seen.append(job_id)
            on_submit(job_id)
        return 125

    monkeypatch.setattr("rcc.slurm.submit_with_retry", fake_retry)
    result = runner.invoke(app, ["job", "submit", "train.sh", "--retry-on-preempt", "1"])
    assert result.exit_code == 125
    rows = entries_of(rcc_project)
    assert [row["id"] for row in rows] == ["900", "901"]  # one line per JOBID
    assert all(row["retry_on_preempt"] == 1 for row in rows)
    assert len({row["job"] for row in rows}) == 1  # ...but one id to follow
    assert f"logs: rcc logs {rows[0]['job']} -f" in result.output
    assert seen == ["900", "901"]


def test_launch_honors_the_root_profile_flag_in_the_ledger(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    (rcc_project / ".rcc" / "config.toml").write_text(
        'default = "alpha"\n[profiles.alpha]\nhost = "a"\nremote_dir = "/a"\n'
        '[profiles.beta]\nhost = "b"\nremote_dir = "/b"\n'
    )
    with patch("rcc.commands.run.bg.start", return_value="x"):
        assert (
            runner.invoke(app, ["--profile", "beta", "run", "--detach", "--", "true"]).exit_code
            == 0
        )
    (row,) = entries_of(rcc_project)
    assert (row["profile"], row["host"], row["remote_dir"]) == ("beta", "b", "/b")


# ---------------------------------- cli ------------------------------------ #


def test_cli_ledger_prints_the_table(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    ledger.record(
        rcc_project,
        {"kind": "detach", "profile": "alpha", "name": "sweep", "command": ["python", "t.py"]},
    )
    result = runner.invoke(app, ["ledger"])
    assert result.exit_code == 0, result.output
    assert "1 entry" in result.output
    assert "alpha" in result.output and "sweep" in result.output and "python t.py" in result.output


def test_cli_ledger_json_tail_and_profile(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    for kind, profile in (("detach", "alpha"), ("queue", "beta"), ("slurm", "alpha")):
        ledger.record(rcc_project, {"kind": kind, "profile": profile})
    result = runner.invoke(app, ["ledger", "--json"])
    assert [row["kind"] for row in json.loads(result.output)] == ["detach", "queue", "slurm"]
    result = runner.invoke(app, ["ledger", "--tail", "1", "--json"])
    assert [row["kind"] for row in json.loads(result.output)] == ["slurm"]
    result = runner.invoke(app, ["ledger", "--profile", "beta", "--json"])
    assert [row["kind"] for row in json.loads(result.output)] == ["queue"]


def test_cli_ledger_before_any_launch(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["ledger"])
    assert result.exit_code == 0, result.output
    assert "no launches" in result.output


def test_cli_ledger_outside_a_project_is_a_config_error(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["ledger"])
    assert result.exit_code == 2
    assert "no .rcc/" in result.output


# ------------------------------- job ids ----------------------------------- #


def test_new_id_is_short_lowercase_and_free_of_lookalikes():
    seen = {ledger.new_id() for _ in range(200)}
    assert all(len(job) == ledger.ID_LENGTH for job in seen)
    assert all(job == job.lower() and job.isalnum() for job in seen)
    assert not any(set("ilou") & set(job) for job in seen)
    assert len(seen) == 200  # 40 random bits: no collision in a sample this size


def test_record_mints_a_job_id_unless_the_caller_brings_one(rcc_project: Path):
    ledger.record(rcc_project, {"kind": "detach", "profile": "alpha", "name": "a"})
    ledger.record(
        rcc_project, {"kind": "detach", "profile": "alpha", "name": "b", "job": "given00ab"}
    )
    first, second = entries_of(rcc_project)
    assert len(first["job"]) == ledger.ID_LENGTH
    assert second["job"] == "given00ab"


def test_resolve_by_id_prefix_last_and_profile(rcc_project: Path):
    for kind, name, profile, job in (
        ("detach", "a", "alpha", "abcd0001"),
        ("queue", "b", "alpha", "abcd0002"),
        ("slurm", None, "beta", "zzzz0003"),
    ):
        entry = {"kind": kind, "profile": profile, "job": job}
        if name:
            entry["name"] = name
        ledger.record(rcc_project, entry)
    assert ledger.resolve(rcc_project, "zzzz0003")["kind"] == "slurm"
    assert ledger.resolve(rcc_project, "ZZZZ0003")["kind"] == "slurm"  # typed in caps
    assert ledger.resolve(rcc_project, "zz")["job"] == "zzzz0003"  # a unique prefix
    assert ledger.resolve(rcc_project, "last")["job"] == "zzzz0003"
    assert ledger.resolve(rcc_project, "last", profile="alpha")["job"] == "abcd0002"
    with pytest.raises(UsageError, match="ambiguous: abcd0001, abcd0002"):
        ledger.resolve(rcc_project, "ab")
    with pytest.raises(UsageError, match="no launch with job id 'nope'"):
        ledger.resolve(rcc_project, "nope")
    with pytest.raises(UsageError, match="no launches recorded yet for profile 'gamma'"):
        ledger.resolve(rcc_project, "last", profile="gamma")


def test_resolve_prefers_the_newest_attempt_under_one_id(rcc_project: Path):
    for job_id in ("900", "901"):
        ledger.record(
            rcc_project, {"kind": "slurm", "profile": "alpha", "id": job_id, "job": "retry0001"}
        )
    assert ledger.resolve(rcc_project, "retry0001")["id"] == "901"


def test_resolve_outside_a_project_is_a_config_error(tmp_path: Path):
    with pytest.raises(ConfigError, match="no .rcc/"):
        ledger.resolve(tmp_path, "last")


def test_index_joins_what_ps_rows_know_to_the_job_id(rcc_project: Path):
    ledger.record(
        rcc_project, {"kind": "detach", "profile": "alpha", "name": "sweep", "job": "aaaa0001"}
    )
    ledger.record(
        rcc_project,
        {"kind": "queue", "profile": "alpha", "id": 7, "name": "prep", "job": "aaaa0002"},
    )
    ledger.record(
        rcc_project, {"kind": "slurm", "profile": "beta", "id": "524614", "job": "aaaa0003"}
    )
    # the same name launched again later: the newer id wins
    ledger.record(
        rcc_project, {"kind": "detach", "profile": "alpha", "name": "sweep", "job": "bbbb0004"}
    )
    tokens = ledger.index(ledger.read(rcc_project / ".rcc" / ledger.LEDGER))
    assert tokens.for_session("alpha", "sweep") == "bbbb0004"
    assert tokens.for_job("alpha", 7) == "aaaa0002"
    assert tokens.for_job("beta", "524614") == "aaaa0003"  # a Slurm JOBID is a str in the ledger
    assert tokens.for_job("alpha", 8) is None
    assert tokens.for_session("beta", "sweep") is None  # per profile, not global
    assert tokens.for_job("alpha", "7") == tokens.for_job("alpha", 7)  # id type agnostic
