from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rcc import _remote_queue as rq
from rcc import queue
from rcc.cli import app
from rcc.config import Profile
from rcc.errors import RemoteError

runner = CliRunner()


@pytest.fixture(autouse=True)
def _builtin_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin CLI tests to the built-in dispatcher.

    ``--backend auto`` is the production default and probes the host
    (``command -v sbatch``); tests have no host, so they resolve to ssh.
    """

    def fake_resolve(_profile, requested=None):
        choice = (requested or "ssh").strip().lower()
        return "ssh" if choice == "auto" else choice

    monkeypatch.setattr("rcc.commands.queue.queue.resolve_backend", fake_resolve)


def make_profile(**kw) -> Profile:
    base = {"host": "myhost", "remote_dir": "/srv/app"}
    base.update(kw)
    return Profile(**base)


@pytest.fixture
def root(tmp_path: Path) -> str:
    remote = tmp_path / "remote"
    remote.mkdir()
    return str(remote)


def submit(root: str, name: str, command=None, **kw) -> dict:
    job = {"name": name, "command": command or ["bash", "-lc", f"echo {name}"], "env": {}}
    job.update(kw)
    after = job.pop("after", [])
    return rq._op_submit({"root": root, "job": job, "after": after})


def drain(root: str, children: dict, *, slots: int = 1, timeout: float = 20.0, deny=()) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rq._tick(root, children, default_slots=slots, deny=deny)
        if not rq._ids(root, rq.PENDING) and not rq._ids(root, rq.RUNNING):
            return rq._op_ps({"root": root, "all": True})
        time.sleep(0.05)
    raise AssertionError(f"queue did not drain: {rq._op_ps({'root': root, 'all': True})}")


def jobs_by_name(payload: dict) -> dict[str, dict]:
    return {row["name"]: row for row in payload["jobs"]}


# ------------------------------- GPU spec parsing --------------------------- #


def test_parse_gpu_spec_any_variants():
    assert queue.parse_gpu_spec("any") == {"mode": "any", "count": 1}
    assert queue.parse_gpu_spec("any:2") == {"mode": "any", "count": 2}


def test_parse_gpu_spec_explicit_indices():
    assert queue.parse_gpu_spec("0,1") == {"mode": "indices", "indices": [0, 1]}


def test_parse_gpu_spec_rejects_garbage():
    with pytest.raises(ValueError):
        queue.parse_gpu_spec("any:0")
    with pytest.raises(ValueError):
        queue.parse_gpu_spec("gpu-a")


def test_describe_gpus_renders_request_and_allocation():
    assert queue.describe_gpus(None) == "-"
    assert queue.describe_gpus([0, 1]) == "0,1"
    assert queue.describe_gpus({"mode": "indices", "indices": [3]}) == "3"
    assert queue.describe_gpus({"mode": "any", "count": 2}) == "any:2"


# --------------------------------- job specs -------------------------------- #


def test_job_spec_sanitizes_name_and_keeps_argv():
    spec = queue.job_spec(name="sweep.3", command=["python", "a b"], env={"E": "1"})
    assert spec["name"] == "sweep-3"
    assert spec["command"] == ["python", "a b"]
    assert spec["env"] == {"E": "1"}


def test_job_spec_requires_a_command():
    with pytest.raises(ValueError):
        queue.job_spec(name="x", command=[])


def test_job_spec_omits_optional_fields():
    spec = queue.job_spec(name="x", command=["true"])
    assert "cwd" not in spec and "gpus" not in spec and "gpu_lock" not in spec


def test_remote_argv_carries_mode_and_json():
    argv = queue.argv("ps", {"root": "/srv/app", "all": True})
    assert argv[:2] == ["python3", "-c"]
    assert "def main" in argv[2]
    assert json.loads(argv[4]) == {"root": "/srv/app", "all": True}


# ------------------------------- submit / ids ------------------------------- #


def test_submit_assigns_fifo_ids(root: str):
    assert submit(root, "a")["id"] == 1
    assert submit(root, "b")["id"] == 2
    assert rq._ids(root, rq.PENDING) == [1, 2]


def test_next_id_keeps_growing_after_clear(root: str):
    submit(root, "a")
    drain(root, {})
    rq._op_clear({"root": root})
    jobs = rq._op_ps({"root": root, "all": True})["jobs"]
    assert jobs == []
    assert submit(root, "b")["id"] == 2


def test_after_resolves_names_ids_and_last(root: str):
    submit(root, "first")
    submit(root, "second")
    assert submit(root, "third", after=["first"])["after"] == [1]
    assert submit(root, "fourth", after=["2"])["after"] == [2]
    assert submit(root, "fifth", after=["last"])["after"] == [4]


def test_after_rejects_unknown_refs(root: str):
    with pytest.raises(ValueError, match="named 'nope'"):
        submit(root, "a", after=["nope"])
    with pytest.raises(ValueError, match="id 9"):
        submit(root, "b", after=["9"])


# ------------------------------- dispatching -------------------------------- #


def test_slots_serialize_jobs_in_id_order(root: str):
    submit(root, "one", ["bash", "-lc", "sleep 0.3; echo one"])
    submit(root, "two", ["bash", "-lc", "sleep 0.3; echo two"])
    payload = drain(root, {}, slots=1)
    started = [row["started"] for row in sorted(payload["jobs"], key=lambda row: row["id"])]
    assert started == sorted(started)  # one finished before two started
    assert [row["exit_code"] for row in payload["jobs"]] == [0, 0]


def _waits_for_other(root: str, name: str, other: str) -> list[str]:
    """A job that succeeds only if ``other`` started while it was running.

    It plants its own marker, then polls for the other job's for up to ~2 s and
    exits 3 if that never appears. Run concurrently the two succeed; run one
    after the other, the first cannot see the second's marker in time.
    """
    markers = shlex.quote(f"{root}/markers")
    return [
        "bash",
        "-c",
        f"mkdir -p {markers}; touch {markers}/{name}.started; "
        f"for i in $(seq 40); do [ -f {markers}/{other}.started ] && exit 0; sleep 0.05; done; "
        "exit 3",
    ]


def test_two_slots_run_jobs_concurrently(root: str):
    # The jobs prove the overlap themselves; the harness asserts no wall-clock
    # (a loaded machine made a 1.4 s budget fail).
    submit(root, "one", _waits_for_other(root, "one", "two"))
    submit(root, "two", _waits_for_other(root, "two", "one"))
    payload = drain(root, {}, slots=2)
    codes = {row["name"]: row["exit_code"] for row in payload["jobs"]}
    assert codes == {"one": 0, "two": 0}


def test_one_slot_serializes_the_same_jobs(root: str):
    # The control for the test above: behind a single slot the first job never
    # sees the second's marker and fails; the second, started later, passes.
    submit(root, "one", _waits_for_other(root, "one", "two"))
    submit(root, "two", _waits_for_other(root, "two", "one"))
    payload = drain(root, {}, slots=1)
    codes = {row["name"]: row["exit_code"] for row in payload["jobs"]}
    assert codes == {"one": 3, "two": 0}


def test_job_records_its_exit_code_and_status_file(root: str):
    submit(root, "boom", ["bash", "-lc", "echo noise; exit 7"])
    payload = drain(root, {})
    row = payload["jobs"][0]
    assert row["state"] == "done"
    assert row["exit_code"] == 7
    assert row["ok"] is False
    assert Path(root, ".rcc-runs", "boom.status").read_text() == "7"
    assert "noise" in Path(root, ".rcc-runs", "boom.log").read_text()


def test_job_env_and_cwd_are_applied(root: str):
    sub = Path(root) / "work"
    sub.mkdir()
    submit(
        root,
        "env",
        ["bash", "-lc", "pwd; echo $MARK"],
        env={"MARK": "hello world"},
        cwd=str(sub),
    )
    drain(root, {})
    log = Path(root, ".rcc-runs", "env.log").read_text()
    assert "hello world" in log
    assert "# rcc queue 1 env started" in log
    assert str(sub) in log


def test_dependency_holds_job_until_parent_leaves_the_queue(root: str):
    submit(root, "parent", ["bash", "-lc", "sleep 0.4; echo parent"])
    submit(root, "child", ["bash", "-lc", "echo child"], after=["parent"])
    children: dict = {}
    rq._tick(root, children, default_slots=2)
    assert rq._ids(root, rq.RUNNING) == [1]
    payload = drain(root, children, slots=2)
    rows = jobs_by_name(payload)
    assert rows["child"]["started"] >= rows["parent"]["started"]
    assert rows["child"]["after"] == [1]


def test_dependency_is_satisfied_when_the_parent_is_cancelled(root: str):
    submit(root, "parent", ["bash", "-lc", "sleep 30"])
    submit(root, "child", ["bash", "-lc", "echo child"], after=["parent"])
    children: dict = {}
    rq._tick(root, children, default_slots=1)
    assert rq._ids(root, rq.RUNNING) == [1]
    assert rq._ids(root, rq.PENDING) == [2]
    rq._op_stop({"root": root, "refs": ["parent"]})
    payload = drain(root, children, slots=1)
    rows = jobs_by_name(payload)
    assert rows["parent"]["state"] == "cancelled"
    assert rows["child"]["state"] == "done"


# ---------------------------------- stop ----------------------------------- #


def test_stop_cancels_a_pending_job(root: str):
    submit(root, "a", ["bash", "-lc", "echo a"])
    submit(root, "b", ["bash", "-lc", "echo b"])
    rq._op_stop({"root": root, "refs": ["b"]})
    payload = drain(root, {})
    rows = jobs_by_name(payload)
    assert rows["b"]["state"] == "cancelled"
    assert rows["b"]["exit_code"] is None
    assert rows["a"]["state"] == "done"


def test_stop_kills_a_running_job(root: str):
    submit(root, "long", ["bash", "-lc", "sleep 30; echo never"])
    children: dict = {}
    rq._tick(root, children, default_slots=1)
    assert rq._ids(root, rq.RUNNING) == [1]
    rq._op_stop({"root": root, "refs": ["last"]})
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        rq._tick(root, children, default_slots=1)
        if rq._ids(root, rq.DONE):
            break
        time.sleep(0.05)
    row = rq._op_ps({"root": root, "all": True})["jobs"][0]
    assert row["state"] == "cancelled"
    assert row["exit_code"] == 143


def test_stop_all_covers_pending_and_running(root: str):
    submit(root, "run", ["bash", "-lc", "sleep 30"])
    submit(root, "wait", ["bash", "-lc", "echo hi"])
    children: dict = {}
    rq._tick(root, children, default_slots=1)
    assert rq._op_stop({"root": root, "refs": [], "all": True})["requested"] == [1, 2]
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        rq._tick(root, children, default_slots=1)
        if len(rq._ids(root, rq.DONE)) == 2:
            break
        time.sleep(0.05)
    states = {row["name"]: row["state"] for row in rq._op_ps({"root": root, "all": True})["jobs"]}
    assert states == {"run": "cancelled", "wait": "cancelled"}


def test_ps_leaves_out_every_finished_state_unless_all(root: str):
    # done/ holds done, cancelled and failed alike; none belongs in the live view.
    submit(root, "a")  # runs and finishes: done
    submit(root, "b")  # cancelled while pending: finished, but not "done"
    rq._op_stop({"root": root, "refs": ["b"]})
    drain(root, {})
    assert rq._ids(root, rq.DONE) == [1, 2]
    live = rq._op_ps({"root": root})
    assert live["jobs"] == []
    assert live["finished"] == 2
    every = rq._op_ps({"root": root, "all": True})
    assert {row["state"] for row in every["jobs"]} == {"done", "cancelled"}
    assert every["finished"] == 2


# --------------------------------- GPUs ------------------------------------ #


def _gpu_lock(tmp_path: Path) -> str:
    return str(tmp_path / "gpu-{N}.lock")


def test_gpu_allocation_is_held_for_the_run_and_freed_after(root: str, tmp_path: Path):
    lock = _gpu_lock(tmp_path)
    submit(
        root,
        "gpu",
        ["bash", "-lc", "echo $CUDA_VISIBLE_DEVICES; ls gpu-3.lock*"],
        gpus={"mode": "indices", "indices": [3]},
        gpu_lock=lock,
        cwd="/tmp",
    )
    payload = drain(root, {})
    row = payload["jobs"][0]
    assert row["gpus"] == [3]
    assert Path(root, ".rcc-runs", "gpu.log").read_text().count("3") >= 1
    # The flock and its ownership record are gone once the job finished.
    assert sorted(path.name for path in tmp_path.glob("gpu-3.lock.owner.*")) == []


def test_gpu_contention_keeps_the_second_job_pending(root: str, tmp_path: Path):
    lock = _gpu_lock(tmp_path)
    spec = {"mode": "indices", "indices": [0]}
    submit(root, "first", ["bash", "-lc", "sleep 0.5"], gpus=spec, gpu_lock=lock)
    submit(root, "second", ["bash", "-lc", "true"], gpus=spec, gpu_lock=lock)
    children: dict = {}
    rq._tick(root, children, default_slots=2)
    assert rq._ids(root, rq.RUNNING) == [1]
    assert rq._ids(root, rq.PENDING) == [2]
    payload = drain(root, children, slots=2)
    assert [row["exit_code"] for row in payload["jobs"]] == [0, 0]


@pytest.mark.parametrize(
    "spec",
    [
        {"mode": "indices", "indices": [0, 1]},  # --gpus 0,1, the report in #16
        {"mode": "any", "count": 2},  # --gpus any:2: every candidate window is 2 GPUs
    ],
)
def test_host_wide_lock_is_taken_once_for_every_gpu(
    root: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spec: dict
):
    # A lock path without {N} is one file for the whole host. The dispatcher used to open
    # it once per GPU index, and the second flock contested the first, so the job waited
    # in _GpuWait forever (issue #16).
    monkeypatch.setattr(rq, "_gpu_indices", lambda: [0, 1, 2])
    lock = str(tmp_path / "host.lock")
    submit(
        root,
        "host",
        ["bash", "-lc", "echo $CUDA_VISIBLE_DEVICES"],
        gpus=spec,
        gpu_lock=lock,
    )
    children: dict = {}
    rq._tick(root, children, default_slots=1)
    assert rq._ids(root, rq.RUNNING) == [1]
    assert rq._ids(root, rq.PENDING) == []
    # One lock file, one ownership record for it -- not one per GPU.
    assert [path.name for path in tmp_path.glob("*.lock")] == ["host.lock"]
    assert len(list(tmp_path.glob("host.lock.owner.*"))) == 1
    payload = drain(root, children, slots=1)
    row = payload["jobs"][0]
    assert row["exit_code"] == 0
    assert row["gpus"] == [0, 1]
    assert "0,1" in Path(root, ".rcc-runs", "host.log").read_text()
    assert list(tmp_path.glob("host.lock.owner.*")) == []


def test_host_wide_lock_serializes_jobs_on_different_gpus(root: str, tmp_path: Path):
    # The whole-host lock is held by the first job even though the second asks for
    # another GPU: it waits, exactly like a per-GPU lock would make it wait.
    lock = str(tmp_path / "host.lock")
    submit(
        root,
        "first",
        ["bash", "-lc", "sleep 0.4"],
        gpus={"mode": "indices", "indices": [0, 1]},
        gpu_lock=lock,
    )
    submit(
        root,
        "second",
        ["bash", "-lc", "true"],
        gpus={"mode": "indices", "indices": [2]},
        gpu_lock=lock,
    )
    children: dict = {}
    rq._tick(root, children, default_slots=2)
    assert rq._ids(root, rq.RUNNING) == [1]
    assert rq._ids(root, rq.PENDING) == [2]
    payload = drain(root, children, slots=2)
    rows = jobs_by_name(payload)
    assert rows["second"]["started"] >= rows["first"]["ended"]
    assert [row["exit_code"] for row in payload["jobs"]] == [0, 0]


def test_gpu_request_rejects_denied_indices(root: str, tmp_path: Path):
    submit(
        root,
        "denied",
        ["bash", "-lc", "true"],
        gpus={"mode": "indices", "indices": [2]},
        gpu_lock=_gpu_lock(tmp_path),
    )
    payload = drain(root, {}, deny=(2,))
    row = payload["jobs"][0]
    assert row["state"] == "failed"
    assert "denies GPU indices: 2" in row["error"]


def test_any_gpu_request_without_nvidia_smi_fails_clearly(root: str, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))

    def _boom(*_args, **_kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(rq.subprocess, "run", _boom)
    submit(
        root,
        "auto",
        ["bash", "-lc", "true"],
        gpus={"mode": "any", "count": 1},
        gpu_lock=_gpu_lock(tmp_path),
    )
    row = drain(root, {})["jobs"][0]
    assert row["state"] == "failed"
    assert "nvidia-smi is unavailable" in row["error"]


# ------------------------------ adoption/state ------------------------------ #


def test_adopt_reattaches_a_job_that_outlived_the_dispatcher(root: str):
    runs = Path(root, ".rcc-runs")
    runs.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        ["bash", "-lc", f"sleep 0.6; printf 0 > {runs / 'orphan.status'}"],
        start_new_session=True,
    )
    Path(root, ".rcc-queue", "running").mkdir(parents=True, exist_ok=True)
    rq._write_json(
        Path(root, ".rcc-queue", "running", "000001.json"),
        {"id": 1, "name": "orphan", "command": ["true"], "state": "running", "pid": proc.pid},
    )
    children: dict = {}
    rq._tick(root, children, default_slots=1)
    assert 1 in children  # occupies the slot instead of being forgotten
    payload = drain(root, children, slots=1)
    assert payload["jobs"][0]["state"] == "done"


def test_slots_get_and_set_roundtrip(root: str):
    assert rq._op_slots({"root": root})["slots"] == 1
    assert rq._op_slots({"root": root, "set": 3})["slots"] == 3
    with pytest.raises(ValueError):
        rq._op_slots({"root": root, "set": 0})


def test_clear_only_removes_finished_jobs(root: str):
    submit(root, "a", ["bash", "-lc", "true"])
    drain(root, {})
    submit(root, "b", ["bash", "-lc", "sleep 30"])
    assert rq._op_clear({"root": root})["removed"] == [1]
    assert rq._ids(root, rq.PENDING) == [2]


def test_status_reports_terminal_state_and_exit_code(root: str):
    submit(root, "a", ["bash", "-lc", "exit 4"])
    drain(root, {})
    info = rq._op_status({"root": root, "ref": "a"})
    assert info["state"] == "done"
    assert info["job"]["exit_code"] == 4


def test_status_is_case_insensitive_free_but_exact_on_names(root: str):
    submit(root, "alpha")
    with pytest.raises(ValueError, match="no queued job"):
        rq._op_status({"root": root, "ref": "alp"})


# ---------------------------- daemon end-to-end ----------------------------- #


def test_daemon_process_runs_the_queue_and_exits_when_idle(root: str):
    source = Path(__file__).parents[1] / "src" / "rcc" / "_remote_queue.py"
    options = {"root": root, "default_slots": 1, "poll": 0.2, "idle_timeout": 1}
    daemon = subprocess.Popen(
        [sys.executable, str(source), "daemon", json.dumps(options)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if (rq._op_ps({"root": root})["daemon"] or {}).get("alive"):
                break
            time.sleep(0.05)
        submit(root, "job", ["bash", "-lc", "echo from-daemon"])
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            row = rq._op_ps({"root": root, "all": True})["jobs"][0]
            if row["state"] == "done":
                break
            time.sleep(0.05)
        assert row["exit_code"] == 0
        assert "from-daemon" in Path(root, ".rcc-runs", "job.log").read_text()
        daemon.wait(timeout=15)  # idles out with an empty queue
        assert daemon.returncode == 0
    finally:
        if daemon.poll() is None:
            daemon.kill()


def test_second_daemon_refuses_to_double_dispatch(root: str):
    options = {"root": root, "default_slots": 1, "poll": 0.2, "idle_timeout": 1}
    source = Path(__file__).parents[1] / "src" / "rcc" / "_remote_queue.py"
    first = subprocess.Popen(
        [sys.executable, str(source), "daemon", json.dumps(options)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if (rq._op_ps({"root": root})["daemon"] or {}).get("alive"):
                break
            time.sleep(0.05)
        second = subprocess.run(
            [sys.executable, str(source), "daemon", json.dumps(options)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert second.returncode == 0
        assert "already-running" in second.stdout
    finally:
        if first.poll() is None:
            first.terminate()
            first.wait(timeout=10)


# ---------------------------------- CLI ------------------------------------ #


def _payload(**kw):
    base = {
        "slots": 2,
        "daemon": {"pid": 42, "started_at": "2026-01-01T00:00:00+00:00", "alive": True},
        "jobs": [
            {
                "id": 7,
                "name": "sweep",
                "state": "running",
                "exit_code": None,
                "after": [],
                "gpus": [0],
                "created": "2026-01-01T00:00:00+00:00",
                "error": None,
            }
        ],
    }
    base.update(kw)
    return base


def test_queue_and_q_alias_both_dispatch(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    seen = []

    def fake_ps(_profile, *, all=False, limit=None):
        seen.append(("ps", all))
        return _payload()

    monkeypatch.setattr("rcc.commands.queue.queue.ps", fake_ps)
    for verb in ("queue", "q"):
        result = runner.invoke(app, [verb, "ps", "-l"])
        assert result.exit_code == 0, result.output
        assert "sweep" in result.output
    assert seen == [("ps", True), ("ps", True)]


def test_q_add_builds_a_spec_and_starts_the_dispatcher(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    captured = {}

    def fake_add(_profile, spec, *, after=None):
        captured["spec"] = spec
        captured["after"] = after
        return {"id": 3, "name": spec["name"], "after": []}

    monkeypatch.setattr("rcc.commands.queue.queue.add", fake_add)
    monkeypatch.setattr("rcc.commands.queue.queue.ensure_daemon", lambda *a, **k: True)
    result = runner.invoke(
        app, ["q", "add", "--name", "sweep.1", "--env", "E=1", "--", "python", "t.py"]
    )
    assert result.exit_code == 0, result.output
    assert captured["spec"]["name"] == "sweep-1"
    assert captured["spec"]["command"] == ["python", "t.py"]
    assert captured["spec"]["env"] == {"E": "1"}
    assert "Queued 3 (sweep-1)" in result.output


def test_q_add_shell_mode_wraps_in_bash(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    captured = {}

    def fake_add(_profile, spec, *, after=None):
        captured["spec"] = spec
        return {"id": 1, "name": spec["name"], "after": []}

    monkeypatch.setattr("rcc.commands.queue.queue.add", fake_add)
    monkeypatch.setattr("rcc.commands.queue.queue.ensure_daemon", lambda *a, **k: True)
    result = runner.invoke(app, ["q", "add", "-s", "a | b"])
    assert result.exit_code == 0, result.output
    assert captured["spec"]["command"] == ["bash", "-lc", "a | b"]


def test_q_add_gpus_any_leaves_a_placeholder_for_docker(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    config = rcc_project / ".rcc" / "config.toml"
    config.write_text(
        config.read_text()
        + '\n[profiles.alpha.docker]\nimage = "img:cuda"\nworkdir = "/workspace"\n'
    )
    captured = {}

    def fake_add(_profile, spec, *, after=None):
        captured["spec"] = spec
        return {"id": 1, "name": spec["name"], "after": []}

    monkeypatch.setattr("rcc.commands.queue.queue.add", fake_add)
    monkeypatch.setattr("rcc.commands.queue.queue.ensure_daemon", lambda *a, **k: True)
    result = runner.invoke(app, ["q", "add", "--docker", "--gpus", "any:2", "--", "python", "t.py"])
    assert result.exit_code == 0, result.output
    spec = captured["spec"]
    assert spec["gpus"] == {"mode": "any", "count": 2}
    assert "--gpus" in spec["command"]
    assert spec["command"][spec["command"].index("--gpus") + 1] == queue.GPU_TOKEN
    assert spec["gpu_lock"] == "/tmp/rcc-gpu{N}.lock"


def test_q_add_rejects_denied_gpu_indices(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    config = rcc_project / ".rcc" / "config.toml"
    config.write_text(config.read_text() + "deny_gpus = [2]\n")
    result = runner.invoke(app, ["q", "add", "--gpus", "0,2", "--", "true"])
    assert result.exit_code != 0
    assert "denies GPU indices: 2" in result.output


def test_q_add_requires_a_command(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["q", "add"])
    assert result.exit_code != 0
    assert "missing remote command" in result.output


def test_q_wait_propagates_the_job_exit_code(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    monkeypatch.setattr("rcc.commands.queue.queue.wait", lambda *a, **k: 9)
    result = runner.invoke(app, ["q", "wait", "3"])
    assert result.exit_code == 9


def test_q_wait_timeout_exits_124(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    monkeypatch.setattr("rcc.commands.queue.queue.wait", lambda *a, **k: None)
    result = runner.invoke(app, ["q", "wait", "3"])
    assert result.exit_code == 124


def test_q_logs_reports_a_pending_job(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    monkeypatch.setattr(
        "rcc.commands.queue.queue.status",
        lambda _p, ref: {"id": 3, "state": "pending", "job": {"name": "x"}},
    )
    result = runner.invoke(app, ["q", "logs", "3"])
    assert result.exit_code == 0
    assert "still queued" in result.output


def test_q_slots_sets_the_limit(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    seen = {}

    def fake_slots(_profile, value=None):
        seen["value"] = value
        return value or 2

    monkeypatch.setattr("rcc.commands.queue.queue.slots", fake_slots)
    result = runner.invoke(app, ["q", "slots", "4"])
    assert result.exit_code == 0
    assert seen["value"] == 4
    assert "slots 4" in result.output


def test_q_stop_requires_a_target(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["q", "stop"])
    assert result.exit_code != 0
    assert "--all" in result.output


def test_queue_ps_json_passes_the_payload_through(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    monkeypatch.setattr(
        "rcc.commands.queue.queue.ps", lambda _p, *, all=False, limit=None: _payload()
    )
    result = runner.invoke(app, ["queue", "ps", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.output)["slots"] == 2


def test_q_ps_hints_at_finished_jobs_unless_l_lists_them(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    monkeypatch.setattr(
        "rcc.commands.queue.queue.ps",
        lambda _p, *, all=False, limit=None: _payload(finished=12, jobs=[]),
    )
    result = runner.invoke(app, ["q", "ps"])
    assert result.exit_code == 0, result.output
    assert "Queue is empty." in result.output
    assert "12 finished (rcc q ps -l)" in result.output
    result = runner.invoke(app, ["q", "ps", "-l"])
    assert result.exit_code == 0, result.output
    assert "finished" not in result.output


def test_queue_ps_prints_the_table(rcc_project: Path, monkeypatch):
    monkeypatch.chdir(rcc_project)
    monkeypatch.setattr(
        "rcc.commands.queue.queue.ps", lambda _p, *, all=False, limit=None: _payload()
    )
    result = runner.invoke(app, ["queue", "ps"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert (
        lines[0]
        == "[ alpha.example.com ]  slots 2  dispatcher pid 42 since 2026-01-01T00:00:00+00:00"
    )
    assert lines[1].split() == ["ID", "STATE", "NAME", "GPUS"]
    assert lines[2].split() == ["7", "running", "sweep", "0"]


def test_client_wraps_remote_failures(rcc_project: Path, monkeypatch):
    import subprocess as sp

    monkeypatch.chdir(rcc_project)
    monkeypatch.setattr(
        "rcc.ssh.run_remote_capture",
        lambda *a, **k: sp.CompletedProcess(args=["x"], returncode=1, stdout="", stderr="boom\n"),
    )
    with pytest.raises(RemoteError, match="boom"):
        queue.ps(make_profile())


def test_status_reports_how_a_job_ended(root: str):
    submit(root, "a", ["bash", "-lc", "true"])
    submit(root, "b", ["bash", "-lc", "echo b"])
    rq._op_stop({"root": root, "refs": ["b"]})
    drain(root, {})
    assert rq._op_status({"root": root, "ref": "a"})["state"] == "done"
    assert rq._op_status({"root": root, "ref": "b"})["state"] == "cancelled"


# -------------------------------- rendering -------------------------------- #


def test_job_table_aligns_columns_and_adapts_them_to_the_rows():
    rows = [
        {
            "id": 1,
            "name": "a-much-longer-job-name",
            "state": "running",
            "gpus": {"mode": "any", "count": 4},
            "after": [],
        },
        {"id": 4000001, "name": "b", "state": "pending", "gpus": [2, 3], "after": [1]},
    ]
    lines = [line.plain for line in queue.job_table(rows)]
    # No exit code anywhere -> no EXIT column; one dependency -> AFTER. A name
    # longer than the old fixed 26 widens NAME for every row, not just its own.
    assert lines == [
        "     ID  STATE    NAME                    GPUS   AFTER",
        "      1  running  a-much-longer-job-name  any:4  -",
        "4000001  pending  b                       2,3    1",
    ]


def test_job_table_adds_exit_and_backend_columns_and_error_lines_when_present():
    rows = [
        {
            "id": 1,
            "name": "a",
            "state": "failed",
            "gpus": None,
            "exit_code": 2,
            "after": [],
            "backend": "ssh",
            "error": "python3: not found",
        },
        {"id": 2, "name": "b", "state": "done", "gpus": None, "exit_code": 0, "backend": "slurm"},
    ]
    lines = queue.job_table(rows, backend=True)
    assert [line.plain.split() for line in lines] == [
        ["ID", "STATE", "NAME", "BACKEND", "GPUS", "EXIT"],
        ["1", "failed", "a", "ssh", "-", "2"],
        ["!", "python3:", "not", "found"],
        ["2", "done", "b", "slurm", "-", "0"],
    ]
    assert lines[2].plain.index("!") == lines[0].plain.index("STATE")  # indented past the ID column
    styled = {(line.plain[s.start : s.end], s.style) for line in lines for s in line.spans}
    assert ("ID", "bold") in styled  # titles
    assert ("failed", "red") in styled  # STATE colors as in `rcc ps`
    assert ("-", "dim") in styled  # n/a cells recede
    assert lines[2].style == "red"  # the error line is red as a whole


def test_job_table_is_empty_for_no_rows():
    assert queue.job_table([]) == []


def test_job_table_adds_a_job_column_for_rows_rcc_launched():
    rows = [
        {"id": 1, "name": "a", "state": "running"},
        {"id": 2, "name": "b", "state": "pending"},  # someone else's, or predating the ledger
    ]
    lines = queue.job_table(rows, tokens=["aaaa0001", None])
    assert lines[0].plain.split() == ["ID", "JOB", "STATE", "NAME", "GPUS"]
    assert lines[1].plain.split() == ["1", "aaaa0001", "running", "a", "-"]
    assert lines[2].plain.split() == ["2", "-", "pending", "b", "-"]
    # nothing launched by rcc: no column at all, same as without tokens
    assert [line.plain for line in queue.job_table(rows, tokens=[None, None])] == [
        line.plain for line in queue.job_table(rows)
    ]


def test_dispatcher_wrapper_defaults_python_unbuffered_under_the_jobs_env(root: str):
    wrapper = rq._wrapper(root, {"name": "a"}, "true", {"PYTHONUNBUFFERED": "0"})
    assert wrapper.index('"${PYTHONUNBUFFERED-1}"') < wrapper.index("export PYTHONUNBUFFERED=0;")


def test_client_wait_returns_the_exit_code(monkeypatch):
    monkeypatch.setattr(
        queue, "status", lambda _p, _ref: {"id": 1, "state": "done", "job": {"exit_code": 5}}
    )
    assert queue.wait(make_profile(), 1) == 5


def test_client_wait_reports_cancelled_before_start_as_143(monkeypatch):
    monkeypatch.setattr(
        queue,
        "status",
        lambda _p, _ref: {"id": 1, "state": "cancelled", "job": {"exit_code": None}},
    )
    assert queue.wait(make_profile(), 1) == 143


def test_client_wait_times_out(monkeypatch):
    monkeypatch.setattr(queue, "status", lambda _p, _ref: {"id": 1, "state": "running", "job": {}})
    assert queue.wait(make_profile(), 1, timeout=0.05, poll=0.01) is None


def test_reusing_a_name_does_not_clobber_an_earlier_job(root: str):
    assert submit(root, "sweep")["name"] == "sweep"
    assert submit(root, "sweep")["name"] == "sweep-2"
    drain(root, {})
    assert submit(root, "sweep")["name"] == "sweep-3"
    drain(root, {})
    logs = sorted(path.name for path in Path(root, ".rcc-runs").glob("sweep*"))
    assert logs == [
        "sweep-2.log",
        "sweep-2.status",
        "sweep-3.log",
        "sweep-3.status",
        "sweep.log",
        "sweep.status",
    ]


def test_client_round_trips_through_the_shipped_script(rcc_project: Path, monkeypatch):
    """No ssh here: run the argv the client builds on this host instead."""
    monkeypatch.chdir(rcc_project)

    def fake_capture(_profile, argv, *, cwd=None, script=None, **kw):
        assert script is None
        return subprocess.run(argv, capture_output=True, text=True, cwd=cwd)

    monkeypatch.setattr("rcc.ssh.run_remote_capture", fake_capture)
    profile = make_profile(remote_dir=str(rcc_project))
    added = queue.add(profile, queue.job_spec(name="rt", command=["bash", "-lc", "echo rt"]))
    assert added == {"id": 1, "name": "rt", "after": []}
    assert queue.status(profile, "rt")["state"] == "pending"
    assert queue.slots(profile, 2) == 2
    assert [row["id"] for row in queue.ps(profile)["jobs"]] == [1]
    assert queue.clear(profile) == []


def test_the_shipped_script_expands_home_in_root(tmp_path: Path, monkeypatch):
    """`remote_dir = "~/x"` arrives at the remote literally; expand it there."""
    monkeypatch.chdir(tmp_path)
    home = tmp_path / "home"
    home.mkdir()

    def fake_capture(_profile, argv, *, cwd=None, script=None, **kw):
        assert script is None
        return subprocess.run(
            argv, capture_output=True, text=True, cwd=cwd, env={**os.environ, "HOME": str(home)}
        )

    monkeypatch.setattr("rcc.ssh.run_remote_capture", fake_capture)
    assert queue.slots(make_profile(remote_dir="~/scratch"), 3) == 3
    assert (home / "scratch" / ".rcc-queue").is_dir()


def test_following_an_ssh_queue_log_stops_when_the_job_finishes(rcc_project: Path, monkeypatch):
    seen = {}

    def fake_remote(_profile, argv, *, script=None, tty=False, **_kw):
        seen.update({"argv": list(argv), "script": script, "tty": tty})
        return 0

    monkeypatch.setattr("rcc.ssh.run_remote", fake_remote)
    monkeypatch.setattr("rcc.queue.resolve_name", lambda _profile, ref: str(ref))
    profile = make_profile(remote_dir=str(rcc_project))
    assert queue.logs(profile, "watch", follow=True) == 0
    assert seen["tty"] is True
    script = seen["script"]
    assert "tail -n 200 -F --" in script
    assert f"{rcc_project}/.rcc-runs/watch.status" in script
    assert "while [[ ! -f" in script
