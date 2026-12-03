from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from rcc.cli import app

runner = CliRunner()


# ------------------------------- run --env ---------------------------------- #


def test_run_env_flag_threads_to_remote(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.run.run_remote", return_value=0) as run_fn:
        result = runner.invoke(
            app, ["run", "--env", "EPOCHS=10", "--env", "X=a b", "--", "python", "t.py"]
        )
        assert result.exit_code == 0, result.output
        assert run_fn.call_args.kwargs["env"] == {"EPOCHS": "10", "X": "a b"}
        assert run_fn.call_args.args[1] == ["python", "t.py"]


def test_run_env_layers_over_profile_defaults(tmp_path: Path, monkeypatch):
    project = tmp_path / "p"
    rcc = project / ".rcc"
    rcc.mkdir(parents=True)
    (rcc / "config.toml").write_text(
        'default = "a"\n[profiles.a]\nhost="h"\nremote_dir="/r"\n[profiles.a.env]\nA=1\nB=2\n'
    )
    (rcc / "rccignore").write_text("")
    monkeypatch.chdir(project)
    with patch("rcc.commands.run.run_remote", return_value=0) as run_fn:
        result = runner.invoke(app, ["run", "--env", "B=20", "--env", "C=3", "--", "true"])
        assert result.exit_code == 0, result.output
        # CLI --env wins over profile env; profile defaults preserved otherwise
        assert run_fn.call_args.kwargs["env"] == {"A": "1", "B": "20", "C": "3"}


def test_run_env_file_is_loaded(tmp_path: Path, monkeypatch):
    project = tmp_path / "p"
    rcc = project / ".rcc"
    rcc.mkdir(parents=True)
    (rcc / "config.toml").write_text('default = "a"\n[profiles.a]\nhost="h"\nremote_dir="/r"\n')
    (rcc / "rccignore").write_text("")
    env_file = tmp_path / "g.env"
    env_file.write_text('# comment\nFOO=bar\nexport BAZ="qu ux"\n')
    monkeypatch.chdir(project)
    with patch("rcc.commands.run.run_remote", return_value=0) as run_fn:
        result = runner.invoke(app, ["run", "--env-file", str(env_file), "--", "true"])
        assert result.exit_code == 0, result.output
        assert run_fn.call_args.kwargs["env"] == {"FOO": "bar", "BAZ": "qu ux"}


def test_run_cwd_threads_through(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.run.run_remote", return_value=0) as run_fn:
        result = runner.invoke(app, ["run", "--cwd", "/srv/app/sub", "--", "ls"])
        assert result.exit_code == 0, result.output
        assert run_fn.call_args.kwargs["cwd"] == "/srv/app/sub"


def test_run_bad_env_value(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["run", "--env", "NOEQUALS", "--", "ls"])
    assert result.exit_code != 0
    assert "KEY=VAL" in result.output


# ------------------------------- run --docker ------------------------------- #


def test_run_docker_profile_threads_target_and_env(tmp_path: Path, monkeypatch):
    project = tmp_path / "p"
    rcc = project / ".rcc"
    rcc.mkdir(parents=True)
    (rcc / "config.toml").write_text(
        'default = "a"\n'
        "[profiles.a]\n"
        'host = "h"\n'
        'remote_dir = "/r"\n'
        "[profiles.a.env]\n"
        'WANDB_PROJECT = "base"\n'
        "[profiles.a.docker]\n"
        'image = "img:cuda"\n'
        'workdir = "/workspace"\n'
        'gpus = "all"\n'
        "[[profiles.a.docker.mounts]]\n"
        'source = "{remote_dir}"\n'
        'target = "/workspace"\n'
        "[profiles.a.docker.env]\n"
        'HF_HOME = "/workspace/.cache/hf"\n'
    )
    (rcc / "rccignore").write_text("")
    monkeypatch.chdir(project)
    with patch("rcc.commands.run.run_remote", return_value=0) as run_fn:
        result = runner.invoke(
            app,
            [
                "run",
                "--docker",
                "--env",
                "CLI=1",
                "--docker-env",
                "HF_HOME=/tmp/hf",
                "--",
                "python",
                "train.py",
            ],
        )
        assert result.exit_code == 0, result.output
        assert run_fn.call_args.kwargs["env"] == {"WANDB_PROJECT": "base", "CLI": "1"}
        target = run_fn.call_args.kwargs["docker"]
        assert target.image == "img:cuda"
        assert target.workdir == "/workspace"
        assert target.gpus == "all"
        assert target.mounts[0].source == "{remote_dir}"
        assert target.env == {
            "WANDB_PROJECT": "base",
            "HF_HOME": "/tmp/hf",
            "CLI": "1",
        }


def test_run_docker_image_override_implies_docker(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.run.run_remote", return_value=0) as run_fn:
        result = runner.invoke(
            app,
            [
                "run",
                "--docker-image",
                "img",
                "--docker-workdir",
                "/app",
                "--docker-mount",
                "{remote_dir}:/app:ro",
                "--docker-gpus",
                "all",
                "--docker-shm-size",
                "8g",
                "--docker-network",
                "host",
                "--",
                "pytest",
            ],
        )
        assert result.exit_code == 0, result.output
        target = run_fn.call_args.kwargs["docker"]
        assert target.image == "img"
        assert target.workdir == "/app"
        assert target.mounts[0].source == "{remote_dir}"
        assert target.mounts[0].target == "/app"
        assert target.mounts[0].mode == "ro"
        assert target.gpus == "all"
        assert target.shm_size == "8g"
        assert target.network == "host"


def test_run_docker_container_override(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.run.run_remote", return_value=0) as run_fn:
        result = runner.invoke(
            app,
            ["run", "--docker-container", "devbox", "--docker-workdir", "/w", "--", "python", "-V"],
        )
        assert result.exit_code == 0, result.output
        target = run_fn.call_args.kwargs["docker"]
        assert target.container == "devbox"
        assert target.image is None
        assert target.workdir == "/w"


def test_run_docker_requires_target(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["run", "--docker", "--", "true"])
    assert result.exit_code != 0
    assert "requires" in result.output


def test_run_docker_rejects_image_and_container(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(
        app,
        ["run", "--docker-image", "img", "--docker-container", "devbox", "--", "true"],
    )
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output


def test_run_docker_detach_wraps_docker_run_in_tmux(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    with patch("rcc.commands.run.bg.start", return_value="sweep-1") as start:
        result = runner.invoke(
            app,
            ["run", "--docker-image", "img", "--detach", "--name", "sweep", "--", "echo", "a b"],
        )
    assert result.exit_code == 0, result.output
    assert "Launched detached run 'sweep-1'" in result.output
    assert start.call_args.args[2] == []
    script = start.call_args.kwargs["script"]
    assert script.startswith("docker run --rm ")
    assert "--workdir /workspace " in script
    assert script.endswith(" img echo 'a b'")
