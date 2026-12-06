"""``rcc logs <job id>``: the ledger resolves the id; the launch path's follow does the rest."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from rcc import ledger
from rcc.cli import app

runner = CliRunner()

ALPHA = {"profile": "alpha", "host": "alpha.example.com", "remote_dir": "/srv/alpha"}


def launch(project: Path, **entry) -> str:
    """Record one launch under a known id and return it."""
    ledger.record(project, entry)
    return str(ledger.read(project / ".rcc" / ledger.LEDGER)[-1]["job"])


# ------------------------------- resolution -------------------------------- #


def test_detached_run_follows_until_its_status_file_appears(
    rcc_project: Path, monkeypatch: pytest.MonkeyPatch, fake_remote
):
    monkeypatch.chdir(rcc_project)
    job = launch(rcc_project, kind="detach", name="sweep.1", **ALPHA)
    result = runner.invoke(app, ["logs", job, "-f"])
    assert result.exit_code == 0, result.output
    (call,) = fake_remote.calls
    assert call.tty is True  # streamed, not captured
    assert call.script is not None
    # the sanitized artifact names, as bg itself computes them
    assert "tail -n 200 -F -- /srv/alpha/.rcc-runs/sweep-1.log" in call.script
    assert "/srv/alpha/.rcc-runs/sweep-1.status" in call.script
    assert not fake_remote.argv()  # a script, not an argv


def test_detached_run_without_follow_tails_the_log(rcc_project, monkeypatch, fake_remote):
    monkeypatch.chdir(rcc_project)
    job = launch(rcc_project, kind="detach", name="sweep.1", **ALPHA)
    assert runner.invoke(app, ["logs", job]).exit_code == 0
    assert fake_remote.argv() == ["tail", "-n", "200", "--", "/srv/alpha/.rcc-runs/sweep-1.log"]
    assert fake_remote.last.tty is False


def test_queue_job_on_the_dispatcher_reads_the_artifact_log(rcc_project, monkeypatch, fake_remote):
    monkeypatch.chdir(rcc_project)
    job = launch(rcc_project, kind="queue", backend="ssh", id=7, name="prep", **ALPHA)
    assert runner.invoke(app, ["logs", job, "-f"]).exit_code == 0
    assert "tail -n 200 -F -- /srv/alpha/.rcc-runs/prep.log" in fake_remote.last.script
    assert len(fake_remote) == 1  # no id -> name lookup first: the ledger has the name


def test_queue_job_on_slurm_follows_until_sacct_says_it_is_over(
    rcc_project, monkeypatch, fake_remote
):
    monkeypatch.chdir(rcc_project)
    job = launch(rcc_project, kind="queue", backend="slurm", id=4121802, name="fm-build", **ALPHA)
    assert runner.invoke(app, ["logs", job, "-f"]).exit_code == 0
    script = fake_remote.last.script
    assert "sacct -j 4121802" in script  # ends when Slurm reports a terminal state
    assert "tail -n 200 -F -- .rcc-runs/fm-build.log" in script  # relative to remote_dir


def test_queue_line_without_a_backend_field_resolves_it_like_q_ps(
    rcc_project, monkeypatch, fake_remote
):
    monkeypatch.chdir(rcc_project)
    job = launch(rcc_project, kind="queue", id=7, name="prep", **ALPHA)  # an older ledger line
    monkeypatch.setattr("rcc.commands.logs.queue.resolve_backend", lambda _p, _r=None: "slurm")
    assert runner.invoke(app, ["logs", job, "-f"]).exit_code == 0
    assert "sacct -j 7" in fake_remote.last.script


def test_job_submit_reads_slurms_default_log(rcc_project, monkeypatch, fake_remote):
    monkeypatch.chdir(rcc_project)
    job = launch(rcc_project, kind="slurm", id="524614", **ALPHA)
    assert runner.invoke(app, ["logs", job]).exit_code == 0
    assert fake_remote.argv() == ["tail", "-n", "100", "slurm-524614.out"]
    assert runner.invoke(app, ["logs", job, "-f"]).exit_code == 0
    assert "sacct -j 524614" in fake_remote.last.script
    assert "slurm-524614.out" in fake_remote.last.script


def test_job_submit_under_wait_has_nothing_to_follow(rcc_project, monkeypatch, fake_remote):
    monkeypatch.chdir(rcc_project)
    job = launch(rcc_project, kind="slurm", id=None, **ALPHA)
    result = runner.invoke(app, ["logs", job])
    assert result.exit_code == 1
    assert "--wait" in result.output
    assert not fake_remote.calls


def test_a_slurm_line_without_a_job_id_or_kind_is_a_clear_error(rcc_project, monkeypatch):
    monkeypatch.chdir(rcc_project)
    job = launch(rcc_project, kind="queue", backend="slurm", name="x", **ALPHA)
    result = runner.invoke(app, ["logs", job])
    assert result.exit_code == 1 and "no Slurm JOBID" in result.output
    job = launch(rcc_project, kind="mystery", name="x", **ALPHA)
    result = runner.invoke(app, ["logs", job])
    assert result.exit_code == 1 and "unknown kind 'mystery'" in result.output


def test_uses_the_directory_the_launch_had_not_the_configured_one(
    rcc_project, monkeypatch, fake_remote
):
    monkeypatch.chdir(rcc_project)
    job = launch(rcc_project, kind="detach", name="s", **{**ALPHA, "remote_dir": "/srv/alpha/runs"})
    assert runner.invoke(app, ["logs", job]).exit_code == 0
    assert fake_remote.argv()[-1] == "/srv/alpha/runs/.rcc-runs/s.log"


def test_a_profile_the_config_no_longer_defines_is_a_config_error(rcc_project, monkeypatch):
    monkeypatch.chdir(rcc_project)
    job = launch(rcc_project, kind="detach", name="s", profile="omega", host="o", remote_dir="/o")
    result = runner.invoke(app, ["logs", job])
    assert result.exit_code == 2
    assert "omega" in result.output


def test_prefix_last_and_profile_filter(rcc_project, monkeypatch, fake_remote):
    monkeypatch.chdir(rcc_project)
    first = launch(rcc_project, kind="detach", name="first", **ALPHA)
    second = launch(rcc_project, kind="detach", name="second", **ALPHA)
    for _ in range(3):
        fake_remote.reply()
    assert runner.invoke(app, ["logs", "last"]).exit_code == 0
    assert fake_remote.argv()[-1].endswith("/second.log")
    prefix = next(second[:n] for n in range(1, len(second) + 1) if not first.startswith(second[:n]))
    assert runner.invoke(app, ["logs", prefix]).exit_code == 0, prefix
    assert fake_remote.argv()[-1].endswith("/second.log")
    narrowed = runner.invoke(app, ["logs", "last", "--profile", "beta"])
    assert narrowed.exit_code == 2
    assert "no launches recorded yet for profile 'beta'" in narrowed.output


def test_unknown_id_is_a_usage_error(rcc_project, monkeypatch, fake_remote):
    monkeypatch.chdir(rcc_project)
    launch(rcc_project, kind="detach", name="first", **ALPHA)
    result = runner.invoke(app, ["logs", "nope"])
    assert result.exit_code == 2
    assert "no launch with job id 'nope'" in result.output
    assert not fake_remote.calls


def test_outside_a_project_is_a_config_error(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["logs", "last"])
    assert result.exit_code == 2
    assert "no .rcc/" in result.output


def test_a_failing_tail_is_a_remote_error(rcc_project, monkeypatch, fake_remote):
    monkeypatch.chdir(rcc_project)
    job = launch(rcc_project, kind="detach", name="s", **ALPHA)
    fake_remote.reply(code=1)
    result = runner.invoke(app, ["logs", job])
    assert result.exit_code == 1
    assert "tail exited non-zero" in result.output
