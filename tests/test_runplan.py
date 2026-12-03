"""rcc.runplan.plan_run: `rcc run`'s option matrix, tested without typer or SSH."""

from __future__ import annotations

from pathlib import Path

import pytest

from rcc import runplan
from rcc.config import DockerSpec, Profile
from rcc.errors import UsageError
from rcc.runplan import DETACH, PLAIN, TEE, RunOptions, plan_run

PLAIN_PROFILE = Profile(host="h", remote_dir="/srv/app")
DOCKER_PROFILE = Profile(
    host="h",
    remote_dir="/srv/app",
    env={"A": "profile", "B": "profile"},
    docker=DockerSpec(
        image="img:cuda",
        workdir="/workspace",
        gpus="all",
        shm_size="16g",
        env={"B": "docker", "C": "docker"},
    ),
)
GPU_PROFILE = Profile(
    host="h", remote_dir="/srv/app", deny_gpus=(2, 3), gpu_lock="/tmp/rcc-gpu{N}.lock"
)


def opt(**kw) -> RunOptions:
    kw.setdefault("argv", ["python", "train.py"])
    return RunOptions(**kw)


# -------------------------------- validation -------------------------------- #


@pytest.mark.parametrize(
    "options, message",
    [
        (RunOptions(argv=[], shell=None), "missing remote command"),
        (RunOptions(argv=["x"], shell="echo hi"), "cannot be combined with extra positional"),
        (opt(detach=True, tty=True), "--tty is meaningless with --detach"),
        (opt(wait_idle_gpus=True), "--wait-idle-gpus and --gpu-lock require --gpus"),
        (opt(gpu_lock="/x"), "--wait-idle-gpus and --gpu-lock require --gpus"),
        (
            opt(gpus="0", wait_idle_gpus=True, idle_interval=float("inf")),
            "--idle-interval must be finite",
        ),
        (opt(docker_image="a", docker_container="b"), "mutually exclusive"),
        (opt(docker=True), r"--docker requires \[docker\]\.image"),
        (opt(docker_mount=["/only-one"]), "--docker-mount expects SRC:DST"),
        (opt(docker_mount=["/a:/b:rx"]), "must be 'ro' or 'rw'"),
        (opt(env=["NOEQUALS"]), "--env expects KEY=VAL"),
        (opt(env=["=1"]), "--env key is empty"),
        (opt(detach=True, name="///"), "empty bg name"),
    ],
)
def test_plan_run_rejects_bad_options(options, message):
    with pytest.raises(UsageError, match=message):
        plan_run(PLAIN_PROFILE, options)


def test_plan_run_rejects_gpus_with_docker_gpus():
    # the docker target resolves before the GPU checks, as `rcc run` always did
    with pytest.raises(UsageError, match="--gpus and --docker-gpus are mutually exclusive"):
        plan_run(DOCKER_PROFILE, opt(docker=True, gpus="0", docker_gpus="all"))


def test_plan_run_refuses_denied_gpu_indices():
    with pytest.raises(UsageError, match="profile denies GPU indices: 2, 3"):
        plan_run(GPU_PROFILE, opt(gpus="1,2,3"))


def test_plan_run_refuses_detach_or_docker_on_a_profile_that_reserves_gpus():
    with pytest.raises(UsageError, match="reserves GPU indices"):
        plan_run(GPU_PROFILE, opt(detach=True))
    with pytest.raises(UsageError, match="reserves GPU indices"):
        plan_run(GPU_PROFILE, opt(docker=True, docker_image="img"))  # fine once --gpus is given
    # with --gpus the Docker target is folded into the GPU helper's argv, not run by rcc
    plan = plan_run(GPU_PROFILE, opt(gpus="1", docker=True, docker_image="img"))
    assert plan.docker is None and plan.argv[0] == "python3" and "img" in " ".join(plan.argv)


def test_plan_run_refuses_managed_docker_args_on_gpu_runs():
    profile = Profile(
        host="h", remote_dir="/r", docker=DockerSpec(image="img", args=["--privileged"])
    )
    with pytest.raises(UsageError, match="docker.args cannot set '--privileged'"):
        plan_run(profile, opt(gpus="0", docker=True))
    with pytest.raises(UsageError, match="requires a Docker image"):
        plan_run(
            Profile(host="h", remote_dir="/r", docker=DockerSpec(container="box")),
            opt(gpus="0", docker=True),
        )


# ------------------------------- plan shapes -------------------------------- #


def test_plain_plan_streams_argv_with_layered_env():
    plan = plan_run(DOCKER_PROFILE, opt(env=["B=cli", "D=cli"], cwd="/scratch"))
    assert plan.mode == PLAIN and plan.session is None
    assert plan.argv == ["python", "train.py"] and plan.script is None
    # [docker].env is container-only: the remote shell env is profile [env] + --env
    assert plan.env == {"A": "profile", "B": "cli", "D": "cli"}
    assert plan.cwd == "/scratch" and plan.docker is None and plan.tty is False


def test_env_file_sits_between_profile_and_flags(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nexport A=file\nQ='quoted'\nBAD\n")
    with pytest.raises(UsageError, match=r"\.env:4: expected KEY=VAL"):
        plan_run(PLAIN_PROFILE, opt(env_file=env_file))
    env_file.write_text("A=file\nQ='quoted'\n")
    plan = plan_run(DOCKER_PROFILE, opt(env_file=env_file, env=["A=flag"]))
    assert plan.env["A"] == "flag" and plan.env["Q"] == "quoted" and plan.env["B"] == "profile"


def test_shell_snippet_plan():
    plan = plan_run(PLAIN_PROFILE, RunOptions(argv=[], shell="a && b | c", tty=True))
    assert plan.script == "a && b | c" and plan.argv == [] and plan.tty is True


def test_detach_plan_names_and_sanitizes_the_session():
    plan = plan_run(PLAIN_PROFILE, opt(detach=True, name="sweep.3"))
    assert plan.mode == DETACH and plan.session == "sweep-3"
    auto = plan_run(PLAIN_PROFILE, opt(argv=[], detach=True, shell="python -m x")).session
    assert auto.startswith("python-") and auto.rsplit("-", 1)[1].isdigit()


def test_tee_plan():
    plan = plan_run(PLAIN_PROFILE, opt(result_json=Path("/tmp/r.json"), tty=True))
    assert plan.mode == TEE and plan.tty is True  # tty flag is not used by the tee path


def test_docker_target_profile_defaults_and_cli_overrides():
    plan = plan_run(DOCKER_PROFILE, opt(docker=True))
    assert plan.docker.image == "img:cuda" and plan.docker.gpus == "all"
    assert plan.docker.env == {"A": "profile", "B": "docker", "C": "docker"}
    plan = plan_run(
        DOCKER_PROFILE,
        opt(
            docker=True,
            docker_image="other",
            docker_workdir="/w",
            docker_mount=["/x:/y:ro"],
            docker_env=["Z=1"],
            docker_gpus="0",
            docker_shm_size="8g",
            docker_network="host",
        ),
    )
    d = plan.docker
    assert d.image == "other" and d.workdir == "/w" and d.mounts[-1].mode == "ro"
    assert d.env["Z"] == "1" and d.gpus == "0" and d.shm_size == "8g" and d.network == "host"


def test_docker_container_mode_drops_the_profile_image_mounts():
    profile = Profile(
        host="h", remote_dir="/r", docker=DockerSpec(image="img", mounts=[], gpus="all")
    )
    plan = plan_run(profile, opt(docker_container="devbox", docker_mount=["/x:/y"]))
    assert plan.docker.container == "devbox" and plan.docker.image is None
    assert [m.source for m in plan.docker.mounts] == ["/x"] and plan.docker.gpus is None


def test_detach_with_docker_wraps_the_docker_invocation_as_the_script():
    plan = plan_run(DOCKER_PROFILE, opt(detach=True, docker=True, name="d"))
    assert plan.mode == DETACH and plan.argv == [] and plan.session == "d"
    assert plan.script.startswith("docker run") and "python train.py" in plan.script


def test_gpu_plan_delegates_to_the_gpu_helper():
    plan = plan_run(
        GPU_PROFILE, opt(gpus="0,1", wait_idle_gpus=True, idle_checks=3, idle_interval=0.5)
    )
    assert plan.argv[:2] == ["python3", "-c"]  # the shipped GPU helper supervises the command
    assert "train.py" in plan.argv[-1]  # the command rides in the helper JSON options
    assert plan.docker is None and plan.script is None


def test_auto_name_and_result_json_payload(tmp_path: Path):
    assert runplan.auto_name(None, ["python", "x.py"]).startswith("python-")
    assert runplan.auto_name("  ", []).startswith("run-")

    class Done:
        returncode = 3
        stdout = "out"
        stderr = "err"

    out = tmp_path / "r.json"
    runplan.write_result_json(out, Done(), shell="a | b", argv=[])
    assert '"command": "a | b"' in out.read_text() and '"returncode": 3' in out.read_text()
