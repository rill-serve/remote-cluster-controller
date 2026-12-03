from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from rcc.cli import app
from rcc.slurm import SubmitResult

runner = CliRunner()


def test_init_creates_rcc_dir(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / ".rcc" / "config.toml").exists()
    assert (tmp_path / ".rcc" / "rccignore").exists()


def test_init_refuses_when_exists(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".rcc").mkdir()
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 2
    assert ".rcc" in result.output


def test_init_force_overwrites(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".rcc").mkdir()
    result = runner.invoke(app, ["init", "--force"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / ".rcc" / "config.toml").exists()


def test_cli_push_propagates_flags_and_excludes(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.push._push") as push_fn:
        result = runner.invoke(
            app, ["push", "--dry-run", "--delete", "--exclude", "*.log", "--exclude", "tmp/"]
        )
        assert result.exit_code == 0, result.output
        kwargs = push_fn.call_args.kwargs
        assert kwargs["dry_run"] is True
        assert kwargs["delete"] is True
        assert kwargs["extra_excludes"] == ["*.log", "tmp/"]
        assert kwargs["profile"].host == "alpha.example.com"


def test_cli_push_host_override(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.push._push") as push_fn:
        result = runner.invoke(app, ["push", "--host", "other"])
        assert result.exit_code == 0, result.output
        assert push_fn.call_args.kwargs["profile"].host == "other"


def test_cli_run_passes_argv_through(fake_remote, rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["run", "--", "nvidia-smi", "-L"])
    assert result.exit_code == 0, result.output
    assert fake_remote.argv() == ["nvidia-smi", "-L"]


def test_cli_run_propagates_nonzero(fake_remote, rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    fake_remote.reply(code=42)
    result = runner.invoke(app, ["run", "--", "false"])
    assert result.exit_code == 42


def test_cli_run_shell_mode_passes_script(fake_remote, rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["run", "-s", "squeue -u $USER | head"])
    assert result.exit_code == 0, result.output
    assert fake_remote.last.script == "squeue -u $USER | head"
    assert fake_remote.argv() == []


def test_cli_run_shell_mode_rejects_extra_args(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["run", "-s", "echo hi", "extra"])
    assert result.exit_code != 0


def test_cli_job_submit_calls_slurm(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.submit_result", return_value=SubmitResult(0, "123")) as submit_fn:
        result = runner.invoke(app, ["job", "submit", "job.sh", "--extra-env", "FOO=bar"])
        assert result.exit_code == 0, result.output
        assert submit_fn.call_args.args[1] == "job.sh"
        assert submit_fn.call_args.args[2] == [("FOO", "bar")]


def test_cli_job_submit_bad_env(rcc_project: Path, monkeypatch):
    # typer's own option errors are usage errors: exit 2, same as ConfigError.
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["job", "submit", "job.sh", "--extra-env", "NOEQUALS"])
    assert result.exit_code == 2
    assert "K=V" in result.output


def test_cli_job_submit_propagates_nonzero(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.submit_result", return_value=SubmitResult(1, None)):
        result = runner.invoke(app, ["job", "submit", "job.sh"])
        assert result.exit_code == 1


def test_cli_job_submit_wait_and_dependency(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.submit_result", return_value=SubmitResult(0, None)) as submit_fn:
        result = runner.invoke(app, ["job", "submit", "job.sh", "-W", "--dependency", "afterok:1"])
        assert result.exit_code == 0, result.output
        assert submit_fn.call_args.kwargs["wait"] is True
        assert submit_fn.call_args.kwargs["dependency"] == "afterok:1"


def test_cli_job_submit_wait_propagates_job_exit_code(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.submit_result", return_value=SubmitResult(7, None)):
        result = runner.invoke(app, ["job", "submit", "job.sh", "--wait"])
        assert result.exit_code == 7


def test_cli_job_submit_preemptible_options(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    argv = [
        "job",
        "submit",
        "job.sh",
        "-p",
        "preempt",
        "--qos",
        "low",
        "--requeue",
        "--signal",
        "B:USR1@120",
    ]
    with patch("rcc.slurm.submit_result", return_value=SubmitResult(0, "123")) as submit_fn:
        result = runner.invoke(app, argv)
        assert result.exit_code == 0, result.output
        kw = submit_fn.call_args.kwargs
        assert kw["partition"] == "preempt"
        assert kw["qos"] == "low"
        assert kw["requeue"] is True
        assert kw["signal"] == "B:USR1@120"


def test_cli_job_submit_no_requeue(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.submit_result", return_value=SubmitResult(0, "123")) as submit_fn:
        result = runner.invoke(app, ["job", "submit", "job.sh", "--no-requeue"])
        assert result.exit_code == 0, result.output
        assert submit_fn.call_args.kwargs["requeue"] is False


def test_cli_job_submit_default_leaves_requeue_to_cluster(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.submit_result", return_value=SubmitResult(0, "123")) as submit_fn:
        runner.invoke(app, ["job", "submit", "job.sh"])
        assert submit_fn.call_args.kwargs["requeue"] is None


def test_cli_job_submit_requeue_conflict(rcc_project: Path, monkeypatch):
    # Same convention as a bad --extra-env (typer's own option errors): exit 2.
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.submit_result") as submit_fn:
        result = runner.invoke(app, ["job", "submit", "job.sh", "--requeue", "--no-requeue"])
    assert result.exit_code == 2
    assert "mutually exclusive" in result.output
    submit_fn.assert_not_called()


def _slurm_project(tmp_path: Path) -> Path:
    """A project whose profile carries [slurm] defaults and an [env] table."""
    project = tmp_path / "p"
    rcc = project / ".rcc"
    rcc.mkdir(parents=True)
    (rcc / "config.toml").write_text(
        'default = "a"\n[profiles.a]\nhost="h"\nremote_dir="/r"\n'
        '[profiles.a.env]\nEPOCHS=10\nTRITON_CACHE_DIR="/scratch/cache"\n'
        '[profiles.a.slurm]\npartition="preempt"\nqos="low"\nrequeue=true\nsignal="B:USR1@120"\n'
    )
    return project


def test_cli_job_submit_uses_profile_slurm_and_env_defaults(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(_slurm_project(tmp_path))
    with patch("rcc.slurm.submit_result", return_value=SubmitResult(0, "123")) as submit_fn:
        result = runner.invoke(app, ["job", "submit", "job.sh"])
        assert result.exit_code == 0, result.output
    kw = submit_fn.call_args.kwargs
    assert kw["partition"] == "preempt"
    assert kw["qos"] == "low"
    assert kw["requeue"] is True
    assert kw["signal"] == "B:USR1@120"
    # profile [env] is honored by job submit (README promise), as sorted K=V pairs
    assert submit_fn.call_args.args[2] == [("EPOCHS", "10"), ("TRITON_CACHE_DIR", "/scratch/cache")]


def test_cli_job_submit_cli_overrides_profile_slurm(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(_slurm_project(tmp_path))
    argv = [
        "job",
        "submit",
        "job.sh",
        "--partition",
        "other",
        "--no-requeue",
        "--signal",
        "B:TERM@30",
        "--extra-env",
        "EPOCHS=3",
    ]
    with patch("rcc.slurm.submit_result", return_value=SubmitResult(0, "123")) as submit_fn:
        result = runner.invoke(app, argv)
        assert result.exit_code == 0, result.output
    kw = submit_fn.call_args.kwargs
    assert kw["partition"] == "other"  # flag wins
    assert kw["qos"] == "low"  # untouched -> still the profile default
    assert kw["requeue"] is False  # --no-requeue overrides profile requeue=true
    assert kw["signal"] == "B:TERM@30"
    # --extra-env overrides the profile env per key, keeps the rest
    assert submit_fn.call_args.args[2] == [("EPOCHS", "3"), ("TRITON_CACHE_DIR", "/scratch/cache")]


def test_cli_job_list_calls_slurm(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.list_jobs", return_value=0) as fn:
        result = runner.invoke(app, ["job", "list"])
        assert result.exit_code == 0, result.output
        assert fn.call_args.args[0].host == "alpha.example.com"


def test_cli_job_status_calls_slurm(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.status", return_value=0) as fn:
        result = runner.invoke(app, ["job", "status", "524614"])
        assert result.exit_code == 0, result.output
        assert fn.call_args.args[1] == "524614"


def test_cli_job_tail_follow_and_file(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.tail", return_value=0) as fn:
        result = runner.invoke(app, ["job", "tail", "7", "-f", "--file", "x.log"])
        assert result.exit_code == 0, result.output
        assert fn.call_args.kwargs["follow"] is True
        assert fn.call_args.kwargs["filename"] == "x.log"


def test_cli_job_cancel_calls_slurm(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.slurm.cancel", return_value=0) as fn:
        result = runner.invoke(app, ["job", "cancel", "9"])
        assert result.exit_code == 0, result.output
        assert fn.call_args.args[1] == "9"


def test_cli_job_no_rcc_dir_exits_2(tmp_path: Path):
    result = _rcc(["job", "list"], cwd=tmp_path)
    assert result.returncode == 2
    assert "no .rcc/" in result.stderr


def test_cli_jobs_accept_user_profiles_outside_projects(
    tmp_path: Path, isolated_user_config: Path, monkeypatch
):
    isolated_user_config.parent.mkdir(parents=True)
    isolated_user_config.write_text('[profiles.alpha]\nhost = "a"\n[profiles.beta]\nhost = "b"\n')
    monkeypatch.chdir(tmp_path)
    with (
        patch("rcc.slurm.list_jobs_json", return_value=[]) as list_fn,
        patch("rcc.slurm.status", return_value=0) as status_fn,
        patch("rcc.slurm.tail", return_value=0) as tail_fn,
        patch("rcc.slurm.submit_result") as submit_fn,
    ):
        for args in (
            ["list", "--json"],
            ["status", "42"],
            ["tail", "42", "--file", "/scratch/output.log"],
        ):
            result = runner.invoke(app, ["--profile", "beta", "job", *args])
            assert result.exit_code == 0, result.output
        for command in (list_fn, status_fn, tail_fn):
            resolved = command.call_args.args[0]
            assert (resolved.host, resolved.remote_dir) == ("b", ".")
        result = runner.invoke(app, ["--profile", "beta", "job", "submit", "job.sh"])
        assert result.exit_code == 2
        assert "needs a remote_dir" in result.output
        submit_fn.assert_not_called()


def test_cli_status_no_ssh_exits_1(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.status.shutil.which", return_value=None):
        result = runner.invoke(app, ["status"])
        assert result.exit_code == 1
        assert "not available" in result.output


def _rcc(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["uv", "run", "rcc", *args], cwd=cwd, capture_output=True, text=True)


def test_push_exit_2_when_no_rcc_dir(tmp_path: Path):
    result = _rcc(["push"], cwd=tmp_path)
    assert result.returncode == 2
    assert "no .rcc/" in result.stderr


def test_config_prints_resolved(rcc_project: Path):
    result = _rcc(["config"], cwd=rcc_project)
    assert result.returncode == 0
    assert "alpha.example.com" in result.stdout
    assert "/srv/alpha" in result.stdout


def test_config_host_override(rcc_project: Path):
    result = _rcc(["config", "--host", "other"], cwd=rcc_project)
    assert result.returncode == 0
    assert "other" in result.stdout


def test_config_root_level_host_override(rcc_project: Path):
    result = _rcc(["--host", "other", "config"], cwd=rcc_project)
    assert result.returncode == 0
    assert "other" in result.stdout


def test_run_without_argv_errors(rcc_project: Path):
    result = _rcc(["run"], cwd=rcc_project)
    assert result.returncode != 0
