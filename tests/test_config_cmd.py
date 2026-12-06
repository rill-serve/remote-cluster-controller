from __future__ import annotations

import re
from pathlib import Path

from typer.testing import CliRunner

from rcc.cli import app

runner = CliRunner()


# ------------------------------- config ------------------------------------- #


def test_config_json_is_valid_json(rcc_project: Path, monkeypatch):
    import json

    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["config", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["host"] == "alpha.example.com"
    assert payload["remote_dir"] == "/srv/alpha"


def test_config_get_single_field(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["config", "--get", "host"])
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "alpha.example.com"


def test_config_get_slurm_field(tmp_path: Path, monkeypatch):
    project = tmp_path / "p"
    rcc = project / ".rcc"
    rcc.mkdir(parents=True)
    (rcc / "config.toml").write_text(
        'default = "a"\n[profiles.a]\nhost="h"\nremote_dir="/r"\n'
        '[profiles.a.slurm]\npartition="preempt"\nrequeue=true\n'
    )
    monkeypatch.chdir(project)
    result = runner.invoke(app, ["config", "--get", "slurm.partition"])
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "preempt"
    result = runner.invoke(app, ["config", "--get", "slurm.requeue"])
    assert result.stdout.strip() == "true"


def test_config_prints_slurm_details(tmp_path: Path, monkeypatch):
    project = tmp_path / "p"
    rcc = project / ".rcc"
    rcc.mkdir(parents=True)
    (rcc / "config.toml").write_text(
        'default = "a"\n[profiles.a]\nhost="h"\nremote_dir="/r"\n'
        '[profiles.a.slurm]\npartition="preempt"\nrequeue=true\n'
    )
    (rcc / "rccignore").write_text("")
    monkeypatch.chdir(project)
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0, result.output
    assert "slurm = {" in result.output
    assert "partition='preempt'" in result.output
    assert "requeue=True" in result.output
    assert "qos=" not in result.output  # unset fields are omitted


def test_config_prints_docker_details(tmp_path: Path, monkeypatch):
    project = tmp_path / "p"
    rcc = project / ".rcc"
    rcc.mkdir(parents=True)
    (rcc / "config.toml").write_text(
        'default = "a"\n'
        "[profiles.a]\n"
        'host = "h"\n'
        'remote_dir = "/r"\n'
        "[profiles.a.docker]\n"
        'image = "img:cuda"\n'
        'workdir = "/workspace"\n'
        'gpus = "all"\n'
        'shm_size = "16g"\n'
        'network = "host"\n'
        'args = ["--ipc=host"]\n'
        "[[profiles.a.docker.mounts]]\n"
        'source = "{remote_dir}"\n'
        'target = "/workspace"\n'
        'mode = "rw"\n'
        "[profiles.a.docker.env]\n"
        'HF_HOME = "/workspace/.cache/hf"\n'
    )
    (rcc / "rccignore").write_text("")
    monkeypatch.chdir(project)
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0, result.output
    assert "docker = {" in result.output
    assert "image='img:cuda'" in result.output
    assert "gpus='all'" in result.output
    assert "shm_size='16g'" in result.output
    assert "network='host'" in result.output
    assert "args=['--ipc=host']" in result.output
    assert "docker.mounts" in result.output
    assert "source='{remote_dir}'" in result.output
    assert "docker.env" in result.output
    assert "HF_HOME" in result.output


def test_run_help_mentions_remote_docker_semantics():
    result = runner.invoke(app, ["run", "--help"])
    assert result.exit_code == 0, result.output
    # Newer typer wraps the rich help at the CliRunner's narrow width; compare it flat.
    flat = re.sub(r"[\s│╭╮╰╯─]+", " ", result.output)
    assert "SSH remote host" in flat
    assert "remote-host path" in flat
