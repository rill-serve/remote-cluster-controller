"""rcc.queue.plan_job: `rcc queue add`'s option matrix, tested without typer or SSH."""

from __future__ import annotations

import pytest

from rcc.config import DockerSpec, Profile
from rcc.errors import UsageError
from rcc.queue import QueueAddOptions, plan_job

PLAIN = Profile(host="h", remote_dir="/srv/app", env={"A": "profile"})
DOCKER = Profile(
    host="h", remote_dir="/srv/app", docker=DockerSpec(image="img:cuda", workdir="/workspace")
)
GPU_HOST = Profile(
    host="h", remote_dir="/srv/app", deny_gpus=(2, 3), gpu_lock="/tmp/rcc-gpu{N}.lock"
)


def opt(**kw) -> QueueAddOptions:
    kw.setdefault("argv", ["python", "train.py"])
    return QueueAddOptions(**kw)


def test_unknown_backend_is_a_usage_error():
    with pytest.raises(UsageError, match="unknown queue backend"):
        plan_job(PLAIN, "ts", opt())


def test_command_shape_per_mode():
    assert plan_job(PLAIN, "ssh", opt()).spec["command"] == ["python", "train.py"]
    assert plan_job(PLAIN, "slurm", opt(argv=[], shell="a && b")).spec["command"] == [
        "bash",
        "-lc",
        "a && b",
    ]
    docker = plan_job(DOCKER, "ssh", opt(docker=True)).spec
    assert docker["command"][0] == "docker" and docker["image"] == "img:cuda"
    assert docker["command"][-2:] == ["python", "train.py"]


def test_env_cwd_and_name():
    spec = plan_job(PLAIN, "ssh", opt(env=["A=cli", "B=1"], cwd="sub/dir", name="job.1")).spec
    assert spec["env"] == {"A": "cli", "B": "1"}
    assert spec["cwd"] == "/srv/app/sub/dir"  # relative to remote_dir
    assert spec["name"] == "job-1"  # sanitized like a bg session
    auto = plan_job(PLAIN, "ssh", opt()).spec["name"]
    assert auto.startswith("python-")


@pytest.mark.parametrize(
    "profile, backend, options, message",
    [
        (PLAIN, "slurm", opt(gpus="0,1"), "allocates GPU devices itself; use --gpus any:N"),
        (GPU_HOST, "ssh", opt(gpus="1,2"), "profile denies GPU indices: 2"),
        (PLAIN, "ssh", opt(gpu_lock="/x"), "--gpu-lock requires --gpus"),
        (GPU_HOST, "ssh", opt(docker=True, docker_image="img"), "reserves GPU indices"),
        (
            Profile(host="h", remote_dir="/r", docker=DockerSpec(container="box")),
            "ssh",
            opt(gpus="any:1", docker=True),
            "requires a Docker image",
        ),
        (PLAIN, "ssh", opt(gpus="nope"), "gpu"),  # parse_gpu_spec's own ValueError wording
    ],
)
def test_plan_job_rejections(profile, backend, options, message):
    with pytest.raises(UsageError, match=message):
        plan_job(profile, backend, options)


def test_gpu_request_shapes():
    # explicit indices: rcc dispatcher only, lock resolved from the profile
    spec = plan_job(GPU_HOST, "ssh", opt(gpus="1,4")).spec
    assert spec["gpus"]["mode"] == "indices" and spec["gpus"]["indices"] == [1, 4]
    assert spec["gpu_lock"] == "/tmp/rcc-gpu{N}.lock"
    # any:N: either backend; Slurm gets no lock
    spec = plan_job(GPU_HOST, "slurm", opt(gpus="any:2")).spec
    assert spec["gpus"]["mode"] == "any" and spec["gpus"]["count"] == 2 and "gpu_lock" not in spec
    # with Docker the GPU request becomes the token filled in at dispatch
    spec = plan_job(DOCKER, "ssh", opt(gpus="0", docker=True, gpu_lock="/tmp/x{N}.lock")).spec
    assert "@@RCC_GPUS@@" in " ".join(spec["command"]) and spec["image"] == "img:cuda"
    assert spec["gpu_lock"] == "/tmp/x{N}.lock"


def test_reserved_gpu_profile_is_fine_with_gpus_or_without_docker():
    plan_job(GPU_HOST, "ssh", opt(gpus="0", docker=True, docker_image="img"))
    plan_job(GPU_HOST, "ssh", opt())  # no docker, no gpus: nothing to arbitrate
    with pytest.raises(UsageError, match="reserves GPU indices"):
        plan_job(GPU_HOST, "ssh", opt(docker=True, docker_image="img"))
