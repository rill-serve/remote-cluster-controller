"""Pilot-job queue: the spool fold, the scheduler, the dispatcher with a fake Slurm,
and the client verbs with the SSH transport faked.

The dispatcher half (:mod:`rcc._remote_pilot`) is plain Python that runs inside the
allocation, so these tests run it locally against a tmp spool. ``srun`` is a bash
stub that runs the command once per node of ``--nodelist`` (with
``SLURMD_NODENAME`` set) and logs its argv; ``sbatch``/``squeue`` stubs answer
from files. Nothing here needs a cluster.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rcc import _remote_pilot as rp
from rcc import pilot
from rcc.cli import app
from rcc.config import PilotLimits, PilotSpec, Profile, load_config

runner = CliRunner()

FAKE_SRUN = r"""#!/bin/bash
echo "$*" >> "$(dirname "$0")/srun.log"
nodes=""; ntasks=1
while [ $# -gt 0 ]; do
  case "$1" in
    --) shift; break ;;
    --nodelist=*) nodes="${1#--nodelist=}" ;;
    --ntasks=*) ntasks="${1#--ntasks=}" ;;
  esac
  shift
done
IFS=, read -ra list <<< "$nodes"
if [ "$ntasks" -gt 1 ]; then
  pids=()
  for n in "${list[@]}"; do SLURMD_NODENAME=$n "$@" & pids+=($!); done
  rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=$?; done
  exit $rc
fi
SLURMD_NODENAME=${list[0]} exec "$@"
"""

FAKE_SBATCH = r"""#!/bin/bash
echo "$*" >> "$(dirname "$0")/sbatch.log"
echo "777;cluster"
"""

FAKE_SQUEUE = r"""#!/bin/bash
echo "$*" >> "$(dirname "$0")/squeue.log"
cat "$(dirname "$0")/squeue.out" 2>/dev/null
"""


@pytest.fixture
def slurm(tmp_path: Path) -> Path:
    """A directory with srun/sbatch/squeue stubs; their argv logs land beside them."""
    bin_dir = tmp_path / "fake-slurm"
    bin_dir.mkdir()
    for name, body in (("srun", FAKE_SRUN), ("sbatch", FAKE_SBATCH), ("squeue", FAKE_SQUEUE)):
        path = bin_dir / name
        path.write_text(body)
        path.chmod(0o755)
    return bin_dir


@pytest.fixture
def spool(tmp_path: Path) -> dict:
    root = tmp_path / "spool"
    root.mkdir()
    return {"spool": str(root), "name": "main"}


def cfg(slurm: Path, spool: dict, **kw) -> dict:
    base = {
        **spool,
        "nodes": ["n1"],
        "gpus_per_node": 4,
        "slots_per_node": 4,
        "deadline": time.time() + 3600,
        "time": "1:00:00",
        "margin": 0,
        "idle_timeout": 1,
        "poll": 0.05,
        "default_task_time": 600,
        "srun": str(slurm / "srun"),
        "sbatch": str(slurm / "sbatch"),
        "squeue": str(slurm / "squeue"),
        "job": "4242",
    }
    base.update(kw)
    return base


def submit(spool: dict, name: str, command=None, **task) -> int:
    body = {"name": name, "command": command or ["bash", "-c", f"echo {name}"], "env": {}}
    body.update(task)
    return rp._op_submit({**spool, "task": body})["id"]


def tasks(spool: dict) -> dict:
    return rp._load(rp._dir(spool))["tasks"]


def drain(disp: rp.Dispatcher, *, timeout: float = 20.0) -> dict:
    """Tick until nothing is pending or running; returns the folded tasks."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        disp.tick()
        state = rp._load(disp.spool)["tasks"]
        if not disp.children and not any(
            t["state"] in ("pending", "running") for t in state.values()
        ):
            return state
        time.sleep(0.05)
    raise AssertionError(f"pilot did not drain: {rp._load(disp.spool)['tasks']}")


def starts(spool: dict) -> list[dict]:
    return [row for row in rp._read_events(rp._dir(spool)) if row.get("ev") == "start"]


# ------------------------------- durations --------------------------------- #


@pytest.mark.parametrize(
    "text, expected",
    [
        ("90s", 90),
        ("2h", 7200),
        ("30", 1800),
        ("1:30:00", 5400),
        ("45:00", 2700),
        ("1-00:00:00", 86400),
    ],
)
def test_parse_duration(text, expected):
    assert rp.parse_duration(text) == expected


# ------------------------------- the fold ---------------------------------- #


def test_fold_states_and_never_rerun_finished(spool):
    a = submit(spool, "a")
    b = submit(spool, "b")
    d = rp._dir(spool)
    rp.append(d, {"ev": "start", "id": a, "attempt": 1, "nodes": ["n1"]})
    rp.append(d, {"ev": "end", "id": a, "attempt": 1, "state": "done", "exit_code": 0})
    # A stale start for a finished task is ignored: done is final.
    rp.append(d, {"ev": "start", "id": a, "attempt": 2, "nodes": ["n1"]})
    rp.append(d, {"ev": "cancel", "id": b})
    state = tasks(spool)
    assert state[a]["state"] == "done" and len(state[a]["attempts"]) == 1
    assert state[b]["state"] == "cancelled"


def test_fold_interrupt_requeues_and_cancel_wins(spool):
    a = submit(spool, "a")
    b = submit(spool, "b")
    d = rp._dir(spool)
    for tid in (a, b):
        rp.append(d, {"ev": "start", "id": tid, "attempt": 1, "nodes": ["n1"]})
    rp.append(d, {"ev": "cancel", "id": b})
    rp.append(d, {"ev": "interrupt", "id": a, "attempt": 1, "reason": "preempted"})
    rp.append(d, {"ev": "interrupt", "id": b, "attempt": 1, "reason": "preempted"})
    state = tasks(spool)
    assert state[a]["state"] == "pending" and state[a]["requeued"] is True
    assert state[a]["attempts"][0]["state"] == "interrupted"
    assert state[b]["state"] == "cancelled"


def test_submit_names_are_unique_and_after_resolves(spool):
    first = rp._op_submit({**spool, "task": {"name": "x", "command": ["true"]}})
    second = rp._op_submit({**spool, "task": {"name": "x", "command": ["true"], "after": ["x"]}})
    assert second["name"] == "x-2" and second["after"] == [first["id"]]
    with pytest.raises(ValueError):
        rp._op_submit({**spool, "task": {"name": "y", "command": ["true"], "after": ["nope"]}})


# ------------------------------- the planner ------------------------------- #


def plan_cfg(**kw) -> dict:
    base = {
        "nodes": ["n1", "n2"],
        "gpus_per_node": 4,
        "slots_per_node": 4,
        "margin": 0,
        "default_task_time": 600,
    }
    base.update(kw)
    return base


def state_of(*task_list) -> dict:
    out = {}
    for tid, task in enumerate(task_list, start=1):
        row = {"id": tid, "state": "pending", "attempts": [], "requeued": False, "after": []}
        row.update(task)
        out[tid] = row
    return {"tasks": out, "pilot": []}


def test_plan_owner_round_robin():
    state = state_of({"owner": "a"}, {"owner": "a"}, {"owner": "a"}, {"owner": "b"}, {"owner": "c"})
    picked, _ = rp.plan(
        state, plan_cfg(nodes=["n1"], gpus_per_node=0, slots_per_node=8), [], 0.0, 1e9
    )
    assert [task["id"] for task, _, _ in picked] == [1, 4, 5, 2, 3]


def test_plan_owner_served_longest_ago_goes_first():
    state = state_of({"owner": "a"}, {"owner": "b"})
    # b already ran something recently; a has not.
    state["tasks"][3] = {
        "id": 3,
        "owner": "b",
        "state": "done",
        "attempts": [{"start": 50.0}],
        "after": [],
    }
    picked, _ = rp.plan(
        state, plan_cfg(nodes=["n1"], gpus_per_node=0, slots_per_node=1), [], 100.0, 1e9
    )
    assert [task["id"] for task, _, _ in picked] == [1]


def test_plan_requeued_task_goes_to_the_head():
    state = state_of({"owner": "a"}, {"owner": "b", "requeued": True})
    picked, _ = rp.plan(
        state, plan_cfg(nodes=["n1"], gpus_per_node=0, slots_per_node=1), [], 0.0, 1e9
    )
    assert [task["id"] for task, _, _ in picked] == [2]


def test_plan_multi_node_placement():
    state = state_of({"nodes": 2, "exclusive": True}, {"nodes": 1, "gpus": 1})
    picked, _ = rp.plan(state, plan_cfg(), [], 0.0, 1e9)
    task, nodes, gpus = picked[0]
    assert (
        task["id"] == 1
        and nodes == ["n1", "n2"]
        and gpus == {"n1": [0, 1, 2, 3], "n2": [0, 1, 2, 3]}
    )
    assert len(picked) == 1  # the shared task has no node left


def test_plan_exclusive_never_shares_a_node():
    running = [{"id": 9, "nodes": ["n1"], "gpus": {"n1": [0]}, "exclusive": False, "ends": 500.0}]
    state = state_of({"exclusive": True}, {"gpus": 1})
    picked, _ = rp.plan(state, plan_cfg(), running, 0.0, 1e9)
    placement = {task["id"]: (nodes, gpus) for task, nodes, gpus in picked}
    assert placement[1] == (["n2"], {"n2": [0, 1, 2, 3]})  # the idle node
    assert placement[2] == (["n1"], {"n1": [1]})  # shared work packs onto the busy node

    running = [
        {"id": 9, "nodes": ["n1"], "gpus": {"n1": [0, 1, 2, 3]}, "exclusive": True, "ends": 500.0}
    ]
    picked, _ = rp.plan(state_of({"gpus": 0}), plan_cfg(nodes=["n1"]), running, 0.0, 1e9)
    assert picked == []


def test_plan_shared_tasks_split_gpus():
    state = state_of({"gpus": 2}, {"gpus": 2}, {"gpus": 1})
    picked, _ = rp.plan(state, plan_cfg(nodes=["n1"]), [], 0.0, 1e9)
    assert [(t["id"], g) for t, _, g in picked] == [(1, {"n1": [0, 1]}), (2, {"n1": [2, 3]})]


def test_plan_walltime_fit_leaves_tasks_queued():
    state = state_of({"time": 3600}, {"time": 60})
    picked, stuck = rp.plan(state, plan_cfg(margin=30), [], 0.0, 600.0)
    assert [task["id"] for task, _, _ in picked] == [2]
    assert stuck == 1


def test_plan_backfill_cannot_delay_a_blocked_task():
    running = [
        {"id": 9, "nodes": ["n1"], "gpus": {"n1": [0, 1, 2]}, "exclusive": False, "ends": 1000.0}
    ]
    # Task 1 wants 2 GPUs (blocked until t=1000); 2 would end at 2000 (would delay it);
    # 3 ends at 500, before any GPU frees up, so it may backfill.
    state = state_of(
        {"gpus": 2, "owner": "a"},
        {"gpus": 1, "time": 2000, "owner": "b"},
        {"gpus": 1, "time": 500, "owner": "c"},
    )
    picked, _ = rp.plan(state, plan_cfg(nodes=["n1"]), running, 0.0, 1e9)
    assert [task["id"] for task, _, _ in picked] == [3]


def test_plan_respects_dependencies():
    state = state_of({}, {"after": [1]})
    picked, _ = rp.plan(
        state, plan_cfg(nodes=["n1"], slots_per_node=8, gpus_per_node=0), [], 0.0, 1e9
    )
    assert [task["id"] for task, _, _ in picked] == [1]


# ------------------------------- the runner -------------------------------- #


def test_runner_script_multi_node_and_visible_devices(spool):
    task = {"id": 3, "name": "t", "command": ["python", "x.py"], "env": {"A": "1"}, "owner": "bob"}
    conf = {"gpus_per_node": 4, "job": "99", "srun_options": ["--cpu-bind=none"]}
    script = rp.runner_script(
        rp._dir(spool), conf, task, 2, ["n1", "n2"], {"n1": [1, 2], "n2": [1, 2]}
    )
    assert (
        "--overlap --nodes=2 --ntasks=2 --nodelist=n1,n2 --cpu-bind=none -- /usr/bin/env CUDA_VISIBLE_DEVICES=1,2 python x.py"
        in script
    )
    assert "export RCC_TASK_ATTEMPT=2" in script and "export RCC_TASK_OWNER=bob" in script
    assert "export RCC_TASK_NODES=n1,n2" in script

    exclusive = dict(task, exclusive=True, head=True, image="img.toml")
    conf["image_flag"] = "--environment={image}"
    conf["visible_devices_env"] = "ROCR_VISIBLE_DEVICES"
    script = rp.runner_script(rp._dir(spool), conf, exclusive, 1, ["n1", "n2"], {})
    assert (
        "--nodes=1 --ntasks=1 --nodelist=n1 --cpu-bind=none --environment=img.toml -- python x.py"
        in script
    )
    assert "VISIBLE_DEVICES" not in script.split("--environment")[1]


# ----------------------------- the dispatcher ------------------------------ #


def test_dispatch_runs_tasks_and_records_attempts(slurm, spool):
    ok = submit(
        spool,
        "ok",
        [
            "bash",
            "-c",
            'echo "attempt=$RCC_TASK_ATTEMPT gpus=$CUDA_VISIBLE_DEVICES on $SLURMD_NODENAME"',
        ],
        gpus=1,
    )
    bad = submit(spool, "bad", ["bash", "-c", "echo oops >&2; exit 3"])
    state = drain(rp.Dispatcher(rp._dir(spool), cfg(slurm, spool)))
    assert state[ok]["state"] == "done" and state[ok]["exit_code"] == 0
    assert state[bad]["state"] == "failed" and state[bad]["exit_code"] == 3
    d = rp._dir(spool)
    out = Path(rp._attempt_path(d, ok, 1, "out")).read_text()
    assert out.strip() == "attempt=1 gpus=0 on n1"
    assert Path(rp._attempt_path(d, bad, 1, "err")).read_text().strip() == "oops"
    attempts = rp._op_attempts(spool)["attempts"]
    assert {(row["id"], row["state"], row["job"]) for row in attempts} == {
        (ok, "done", "4242"),
        (bad, "failed", "4242"),
    }


def test_dispatch_multi_node_runs_once_per_node(slurm, spool):
    both = submit(spool, "both", ["bash", "-c", "echo $SLURMD_NODENAME"], nodes=2, exclusive=True)
    head = submit(
        spool,
        "head",
        ["bash", "-c", "echo $SLURMD_NODENAME $RCC_TASK_NODES"],
        nodes=2,
        exclusive=True,
        head=True,
    )
    drain(rp.Dispatcher(rp._dir(spool), cfg(slurm, spool, nodes=["n1", "n2"])))
    d = rp._dir(spool)
    assert sorted(Path(rp._attempt_path(d, both, 1, "out")).read_text().split()) == ["n1", "n2"]
    assert Path(rp._attempt_path(d, head, 1, "out")).read_text().split() == ["n1", "n1,n2"]
    log = (slurm / "srun.log").read_text()
    assert "--overlap --nodes=2 --ntasks=2 --nodelist=n1,n2" in log


def test_dispatch_exclusive_tasks_never_overlap(slurm, spool):
    stamp = 'bash -c "date +%s.%N > $RCC_TASK_OUT.t0; sleep 0.6; date +%s.%N > $RCC_TASK_OUT.t1"'
    a = submit(spool, "arm-a", ["bash", "-c", stamp], exclusive=True, owner="x")
    b = submit(spool, "arm-b", ["bash", "-c", stamp], exclusive=True, owner="y")
    s1 = submit(spool, "fn-1", ["bash", "-c", stamp], owner="x")
    s2 = submit(spool, "fn-2", ["bash", "-c", stamp], owner="y")
    drain(rp.Dispatcher(rp._dir(spool), cfg(slurm, spool, gpus_per_node=0)))
    d = rp._dir(spool)

    def window(tid):
        out = rp._attempt_path(d, tid, 1, "out")
        return float(Path(out + ".t0").read_text()), float(Path(out + ".t1").read_text())

    spans = {tid: window(tid) for tid in (a, b, s1, s2)}

    def overlap(x, y):
        return spans[x][0] < spans[y][1] and spans[y][0] < spans[x][1]

    for excl in (a, b):
        for other in (a, b, s1, s2):
            if other != excl:
                assert not overlap(excl, other), (excl, other, spans)
    assert overlap(s1, s2)  # functional tasks share the node


def test_dispatch_owner_round_robin_end_to_end(slurm, spool):
    for i in range(3):
        submit(spool, f"a{i}", ["true"], owner="alice")
    submit(spool, "b0", ["true"], owner="bob")
    drain(rp.Dispatcher(rp._dir(spool), cfg(slurm, spool, gpus_per_node=0, slots_per_node=1)))
    order = [tasks(spool)[row["id"]]["owner"] for row in starts(spool)]
    assert order == ["alice", "bob", "alice", "alice"]


def test_dispatch_preflight_failure_skips_the_measured_run(slurm, spool):
    tid = submit(spool, "pf", ["bash", "-c", "echo measured"], preflight="echo checking; exit 5")
    good = submit(spool, "pf-ok", ["bash", "-c", "echo measured"], preflight="true")
    state = drain(rp.Dispatcher(rp._dir(spool), cfg(slurm, spool)))
    d = rp._dir(spool)
    assert state[tid]["state"] == "failed-preflight" and state[tid]["exit_code"] == 5
    assert not Path(rp._attempt_path(d, tid, 1, "out")).exists()
    assert Path(rp._attempt_path(d, tid, 1, "preflight.log")).read_text().strip() == "checking"
    assert state[good]["state"] == "done"


def test_dispatch_cancel_running_task(slurm, spool):
    tid = submit(spool, "long", ["sleep", "30"])
    disp = rp.Dispatcher(rp._dir(spool), cfg(slurm, spool))
    disp.tick()
    assert tasks(spool)[tid]["state"] == "running"
    rp._op_cancel({**spool, "refs": [str(tid)]})
    state = drain(disp)
    assert state[tid]["state"] == "cancelled"


def test_dispatch_kills_a_task_past_its_time(slurm, spool, monkeypatch):
    monkeypatch.setattr(rp, "OVERTIME_GRACE", 0.2)
    tid = submit(spool, "slow", ["sleep", "30"], time=1)
    state = drain(rp.Dispatcher(rp._dir(spool), cfg(slurm, spool)))
    assert state[tid]["state"] == "timeout"
    assert pilot.exit_code(rp._row(rp._dir(spool), state[tid])) in (124, 143)


def test_recover_closes_orphans_without_rerunning_finished(slurm, spool):
    done = submit(spool, "finished-before-crash", ["true"])
    lost = submit(spool, "lost", ["true"])
    d = rp._dir(spool)
    for tid in (done, lost):
        rp.append(d, {"ev": "start", "id": tid, "attempt": 1, "nodes": ["n1"], "job": "1"})
    os.makedirs(rp._task_dir(d, done), exist_ok=True)
    Path(rp._attempt_path(d, done, 1, "status")).write_text("exit 0")
    rp.Dispatcher(d, cfg(slurm, spool)).recover()
    state = tasks(spool)
    assert state[done]["state"] == "done"
    assert state[lost]["state"] == "pending" and state[lost]["requeued"]


def test_walltime_exit_and_resubmit(slurm, spool):
    submit(spool, "too-long", ["true"], time=7200)
    conf = cfg(slurm, spool, deadline=time.time() + 600, time="4:00:00", resubmit=True)
    disp = rp.Dispatcher(rp._dir(spool), conf)
    state, draining = disp.tick()
    assert "cannot run in this pilot" in disp.should_exit(state, draining)
    assert disp.resubmit(state) == "777"
    assert "--dependency=afterany:4242" in (slurm / "sbatch.log").read_text()
    actions = [r.get("action") for r in rp._read_events(rp._dir(spool)) if r.get("ev") == "pilot"]
    assert actions[-1] == "submitted"


def test_resubmit_respects_limits(slurm, spool, monkeypatch):
    monkeypatch.setenv("USER", "me")
    submit(spool, "t", ["true"], time=60)
    (slurm / "squeue.out").write_text("4242\n5555\n")  # self + another agent's job
    conf = cfg(slurm, spool, resubmit=True, partition="mi300", limits={"max_running": 1})
    disp = rp.Dispatcher(rp._dir(spool), conf)
    assert disp.resubmit(rp._load(disp.spool)) is None
    assert not (slurm / "sbatch.log").exists()
    assert "-p mi300" in (slurm / "squeue.log").read_text()
    skipped = [r for r in rp._read_events(rp._dir(spool)) if r.get("action") == "resubmit-skipped"]
    assert "max_running=1" in skipped[0]["reason"]

    (slurm / "squeue.out").write_text("4242\n")  # only self: the successor replaces it
    assert disp.resubmit(rp._load(disp.spool)) == "777"


def test_resubmit_skips_tasks_no_pilot_could_run(slurm, spool):
    submit(spool, "huge", ["true"], nodes=8)
    disp = rp.Dispatcher(rp._dir(spool), cfg(slurm, spool, resubmit=True))
    assert disp.resubmit(rp._load(disp.spool)) is None


def run_pilot(conf: dict) -> subprocess.Popen:
    src = Path(rp.__file__)
    return subprocess.Popen(
        [sys.executable, str(src), "pilot", json.dumps(conf)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def wait_for(predicate, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("condition never became true")


def test_idle_exit(slurm, spool):
    proc = run_pilot(cfg(slurm, spool, idle_timeout=0.5))
    out, _ = proc.communicate(timeout=20)
    assert proc.returncode == 0, out
    assert "exit (idle)" in out
    beat = json.loads(Path(rp._dir(spool), "heartbeat.json").read_text())
    assert beat["exited"] is True and beat["reason"] == "idle"


def test_preemption_requeues_at_head_and_finished_tasks_stay_done(slurm, spool):
    first = submit(spool, "quick", ["true"], owner="a")
    record = 'echo "attempt $RCC_TASK_ATTEMPT" >> "$RCC_PILOT_SPOOL/attempts.txt"; sleep 30'
    victim = submit(spool, "victim", ["bash", "-c", record], owner="b")
    proc = run_pilot(cfg(slurm, spool, idle_timeout=30))
    wait_for(
        lambda: (
            tasks(spool)[first]["state"] == "done" and tasks(spool)[victim]["state"] == "running"
        )
    )
    wait_for(lambda: Path(rp._dir(spool), "attempts.txt").exists())
    proc.send_signal(signal.SIGTERM)  # what Slurm sends on preemption / requeue / scancel
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 0, out
    state = tasks(spool)
    assert state[victim]["state"] == "pending" and state[victim]["requeued"]
    assert state[victim]["attempts"][0]["state"] == "interrupted"
    late = submit(spool, "late", ["true"], owner="c")

    # The next pilot (or the requeued one) runs the interrupted task first, as attempt 2.
    # It sleeps again, so cancel it once it has recorded its attempt number.
    Path(rp._dir(spool), "attempts.txt").unlink()
    d = rp._dir(spool)
    proc = run_pilot(cfg(slurm, spool, idle_timeout=0.5, slots_per_node=1, job="4343"))
    wait_for(lambda: Path(d, "attempts.txt").exists())
    rp._op_cancel({**spool, "refs": [str(victim)]})
    out, _ = proc.communicate(timeout=30)
    assert Path(d, "attempts.txt").read_text().split() == ["attempt", "2"]
    order = [row["id"] for row in starts(spool)]
    assert order == [first, victim, victim, late]
    state = tasks(spool)
    assert len(state[first]["attempts"]) == 1  # never re-run
    assert state[late]["state"] == "done"


def test_second_dispatcher_on_the_same_spool_exits(slurm, spool):
    first = run_pilot(cfg(slurm, spool, idle_timeout=5))
    wait_for(lambda: Path(rp._dir(spool), "heartbeat.json").exists())
    second = run_pilot(cfg(slurm, spool, idle_timeout=5))
    out, _ = second.communicate(timeout=20)
    assert "another dispatcher holds" in out
    first.send_signal(signal.SIGTERM)
    first.communicate(timeout=20)


# ------------------------------- client side ------------------------------- #


def make_profile(**kw) -> Profile:
    base = {"host": "login.example.com", "remote_dir": "/scratch/proj"}
    base.update(kw)
    return Profile(**base)


def test_config_parses_pilot_table(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        'default = "c"\n[profiles.c]\nhost = "h"\nremote_dir = "/r"\n'
        "[profiles.c.pilot]\n"
        'spool = "/scratch/pilots"\npartition = "debug"\naccount = "a1"\nnodes = 2\ntime = "1:00:00"\n'
        'gpus_per_node = 4\nresubmit = true\nimage_flag = "--environment={image}"\n'
        'sbatch_options = ["--exclusive", "--gres=gpu:4"]\n'
        "[profiles.c.pilot.limits.debug]\n"
        'max_running = 1\nmax_submitted = 2\nmax_node_minutes = 90\nmax_time = "1:30:00"\n'
    )
    spec = load_config(path).profiles["c"].pilot
    assert spec is not None and spec.nodes == 2 and spec.resubmit is True
    assert spec.sbatch_options == ("--exclusive", "--gres=gpu:4")
    assert spec.limits["debug"] == PilotLimits(1, 2, 90, "1:30:00")

    path.write_text(
        'default = "c"\n[profiles.c]\nhost = "h"\nremote_dir = "/r"\n[profiles.c.pilot]\nbogus = 1\n'
    )
    with pytest.raises(Exception, match="unknown field"):
        load_config(path)


def test_static_limits_refuse_a_pilot_that_would_pend_forever():
    spec = PilotSpec(
        partition="debug",
        nodes=2,
        time="1:00:00",
        limits={"debug": PilotLimits(max_node_minutes=90)},
    )
    with pytest.raises(Exception, match="max_node_minutes"):
        pilot.check_static_limits(spec)
    pilot.check_static_limits(
        PilotSpec(partition="debug", nodes=2, time="45:00", limits=spec.limits)
    )
    with pytest.raises(Exception, match="max_time"):
        pilot.check_static_limits(
            PilotSpec(
                partition="debug", time="2:00:00", limits={"debug": PilotLimits(max_time="1:30:00")}
            )
        )


def test_sbatch_script_shape():
    spec = PilotSpec(
        partition="normal",
        account="infra02",
        nodes=1,
        time="0:50:00",
        requeue=True,
        sbatch_options=("--exclusive",),
    )
    script = pilot.sbatch_script(spec, "smoke")
    assert "#SBATCH --job-name=rcc-pilot-smoke" in script
    assert "#SBATCH --account=infra02" in script and "#SBATCH --requeue" in script
    assert "#SBATCH --output=@@RCC_PILOT_SPOOL@@/pilot-%j.log" in script
    assert "#SBATCH --exclusive" in script
    assert (
        script.rstrip()
        .splitlines()[-1]
        .startswith("exec python3 @@RCC_PILOT_SPOOL@@/pilot.py pilot ")
    )


def test_install_expands_spool_tokens(spool):
    script = pilot.sbatch_script(PilotSpec(), "main")
    rp._op_install({**spool, "source": "print(1)", "sbatch": script})
    text = Path(rp._dir(spool), "pilot.sbatch").read_text()
    assert "@@" not in text and f"{rp._dir(spool)}/pilot.py" in text
    assert f'"spool": "{spool["spool"]}"' in text


def test_pilot_start_refuses_a_second_pilot(fake_remote):
    fake_remote.reply(stdout="123|rcc-pilot-main|RUNNING|normal\n")
    with pytest.raises(Exception, match="already in the queue as job 123"):
        pilot.start(make_profile(), PilotSpec(), "main")


def test_pilot_start_enforces_max_running(fake_remote):
    spec = PilotSpec(partition="mi300", limits={"mi300": PilotLimits(max_running=1)})
    fake_remote.reply(stdout="555|someone-else|RUNNING|mi300\n")
    with pytest.raises(Exception, match="max_running=1"):
        pilot.start(make_profile(), spec, "main")


def test_pilot_start_installs_and_submits(fake_remote):
    fake_remote.replies(
        subprocess.CompletedProcess([], 0, "", ""),  # squeue: nothing queued
        subprocess.CompletedProcess(
            [], 0, '{"spool": "/s/main", "sbatch": "/s/main/pilot.sbatch"}', ""
        ),
        subprocess.CompletedProcess([], 0, "8800\n", ""),  # sbatch --parsable
        subprocess.CompletedProcess([], 0, '{"ok": true}', ""),  # submitted event
    )
    result = pilot.start(make_profile(), PilotSpec(partition="normal"), "main")
    assert result.job == "8800"
    assert fake_remote.argv(2) == ["sbatch", "--parsable", "/s/main/pilot.sbatch"]
    install = json.loads(fake_remote.argv(1)[-1])
    assert install["spool"] == "/scratch/proj/.rcc-pilot" and "rcc-pilot-main" in install["sbatch"]
    event = json.loads(fake_remote.argv(3)[-1])
    assert event["event"] == {"action": "submitted", "job": "8800", "by": "rcc"}


def test_cancel_jobs_only_touches_recorded_pilot_jobs(fake_remote):
    fake_remote.replies(
        subprocess.CompletedProcess([], 0, '{"jobs": ["8800", "8801"]}', ""),
        subprocess.CompletedProcess([], 0, "8801\n9999\n", ""),  # squeue -n rcc-pilot-main
        subprocess.CompletedProcess([], 0, "", ""),
    )
    assert pilot.cancel_jobs(make_profile(), "main") == ["8801"]
    assert fake_remote.argv(2) == ["scancel", "8801"]


def test_cli_q_add_pilot_builds_the_task(fake_remote, rcc_project, monkeypatch):
    monkeypatch.chdir(rcc_project)
    fake_remote.reply(
        stdout='{"id": 1, "name": "smoke", "after": [], "pilot": {"heartbeat": {"alive": true}}}'
    )
    result = runner.invoke(
        app,
        [
            "q",
            "add",
            "--pilot",
            "main",
            "--owner",
            "agent-a",
            "--nodes",
            "2",
            "--gpus",
            "any:2",
            "--time",
            "30m",
            "--exclusive",
            "--preflight",
            "nvidia-smi -L",
            "--image",
            "img",
            "--name",
            "smoke",
            "--env",
            "X=1",
            "--",
            "python",
            "bench.py",
        ],
    )
    assert result.exit_code == 0, result.output
    options = json.loads(fake_remote.last.argv[-1])
    task = options["task"]
    assert options["name"] == "main" and options["spool"] == "/srv/alpha/.rcc-pilot"
    assert task["command"] == ["python", "bench.py"] and task["owner"] == "agent-a"
    assert (task["nodes"], task["gpus"], task["time"], task["exclusive"]) == (2, 2, 1800, True)
    assert (
        task["preflight"] == "nvidia-smi -L"
        and task["image"] == "img"
        and task["env"] == {"X": "1"}
    )
    assert "Queued 1 (smoke) on pilot main" in result.output
    entry = json.loads((rcc_project / ".rcc" / "ledger.jsonl").read_text().splitlines()[-1])
    assert (
        entry["kind"] == "pilot-task" and entry["pilot"] == "main" and entry["owner"] == "agent-a"
    )


def test_cli_pilot_only_flags_need_pilot(rcc_project, monkeypatch):
    monkeypatch.chdir(rcc_project)
    result = runner.invoke(app, ["q", "add", "--exclusive", "-b", "ssh", "--", "true"])
    assert result.exit_code == 2
    assert "need --pilot" in result.output


def test_cli_q_ps_pilot(fake_remote, rcc_project, monkeypatch):
    monkeypatch.chdir(rcc_project)
    row = {
        "id": 4,
        "name": "arm",
        "state": "running",
        "owner": "a",
        "nodes": 1,
        "gpus": None,
        "time": 600,
        "exclusive": True,
        "attempt": 2,
        "exit_code": None,
        "placed": ["nid1"],
    }
    fake_remote.reply(
        stdout=json.dumps(
            {
                "jobs": [row],
                "finished": 3,
                "pilot": {
                    "heartbeat": {
                        "alive": True,
                        "job": "8800",
                        "deadline_iso": "2026-12-13T12:00:00",
                    }
                },
            }
        )
    )
    result = runner.invoke(app, ["q", "ps", "--pilot", "main"])
    assert result.exit_code == 0, result.output
    assert "dispatcher job 8800 alive" in result.output
    assert "arm" in result.output and "nid1" in result.output and "0:10:00" in result.output
    assert "3 finished" in result.output


def test_cli_ledger_pilot_reads_attempts(fake_remote, rcc_project, monkeypatch):
    monkeypatch.chdir(rcc_project)
    rows = [
        {
            "id": 1,
            "attempt": 1,
            "name": "t",
            "owner": "a",
            "state": "interrupted",
            "exit_code": None,
            "job": "1",
            "nodes": ["n1"],
            "start": 1.0,
            "end": 2.0,
        },
        {
            "id": 1,
            "attempt": 2,
            "name": "t",
            "owner": "a",
            "state": "done",
            "exit_code": 0,
            "job": "2",
            "nodes": ["n1"],
            "start": 3.0,
            "end": 4.0,
        },
    ]
    fake_remote.reply(stdout=json.dumps({"attempts": rows}))
    result = runner.invoke(app, ["ledger", "--pilot", "main"])
    assert result.exit_code == 0, result.output
    assert "2 attempt(s)" in result.output and "interrupted" in result.output


def test_wait_maps_terminal_states(monkeypatch):
    replies = iter(
        [
            {"id": 1, "state": "running", "job": {}},
            {"id": 1, "state": "running", "job": {}},
            {
                "id": 1,
                "state": "failed-preflight",
                "job": {"state": "failed-preflight", "exit_code": 5},
            },
        ]
    )
    monkeypatch.setattr(pilot, "status", lambda *a, **k: next(replies))
    assert pilot.wait(make_profile(), "main", 1, poll=0) == 5
    assert pilot.exit_code({"state": "cancelled", "exit_code": None}) == 143


def test_logs_script_shows_what_exists(tmp_path):
    stem = tmp_path / "a1"
    (tmp_path / "a1.preflight.log").write_text("no model here\n")
    row = {"out": f"{stem}.out", "err": f"{stem}.err"}
    done = subprocess.run(
        ["bash", "-c", pilot.logs_script(row, follow=False)], capture_output=True, text=True
    )
    assert done.returncode == 0 and "no model here" in done.stdout
    assert "not started" in pilot.logs_script({}, follow=False)


# ------------------------------ bad nodes ---------------------------------- #


def test_failed_nodes_reads_srun_and_slurmstepd_lines(tmp_path):
    err = tmp_path / "a1.err"
    err.write_text(
        "real output\n"
        "srun: error: Node failure on nid002\n"
        "srun: error: Task launch for StepId=5.3 failed on node nid003: Socket timed out\n"
        "slurmstepd: error: *** STEP 5.4 ON nid004.cscs.ch CANCELLED AT 2026-12-13T10:00:00 "
        "DUE TO NODE FAILURE ***\n"
        "srun: error: Node failure on nid999\n"  # not one of the task's nodes
    )
    placed = ["nid001", "nid002", "nid003", "nid004"]
    assert rp.failed_nodes([str(err), str(tmp_path / "missing")], placed) == [
        "nid002",
        "nid003",
        "nid004",
    ]
    (tmp_path / "plain.err").write_text("Traceback: boom\nsrun: error: nid001: task 0: Exited\n")
    assert rp.failed_nodes([str(tmp_path / "plain.err")], placed) == []


def test_node_failure_marks_the_node_bad_and_reruns_the_task_elsewhere(slurm, spool):
    flaky = (
        'if [ "$SLURMD_NODENAME" = n1 ]; then echo "srun: error: Node failure on n1" >&2; '
        'exit 1; fi; echo "ran on $SLURMD_NODENAME"'
    )
    tid = submit(spool, "arm", ["bash", "-c", flaky], exclusive=True)
    broken = submit(spool, "own-bug", ["bash", "-c", "echo boom >&2; exit 3"], exclusive=True)
    disp = rp.Dispatcher(rp._dir(spool), cfg(slurm, spool, nodes=["n1", "n2"]))
    state = drain(disp)
    first, second = state[tid]["attempts"]
    assert first["state"] == "interrupted" and first["reason"] == "node failure on n1"
    assert (second["state"], second["nodes"]) == ("done", ["n2"])
    out = Path(rp._attempt_path(rp._dir(spool), tid, 2, "out")).read_text()
    assert out.strip() == "ran on n2"
    # A command's own failure is a failure, and does not taint its node.
    assert state[broken]["state"] == "failed" and state[broken]["exit_code"] == 3
    assert list(disp.bad) == ["n1"]
    nodes = [row for row in rp._read_events(rp._dir(spool)) if row.get("ev") == "node"]
    assert [(row["node"], row["task"], row["job"]) for row in nodes] == [("n1", tid, "4242")]
    beat = json.loads(Path(rp._dir(spool), "heartbeat.json").read_text())
    assert "node failure on n1" in beat["bad_nodes"]["n1"]
    assert "bad" in beat["occupancy"]["n1"] and "bad" not in beat["occupancy"]["n2"]


def test_a_pilot_with_no_good_node_left_exits(slurm, spool):
    submit(spool, "needs-two", ["true"], nodes=2)
    disp = rp.Dispatcher(rp._dir(spool), cfg(slurm, spool, nodes=["n1", "n2"]))
    disp.bad["n2"] = "node failure on n2"
    state, draining = disp.tick()
    assert not disp.children
    assert "cannot run in this pilot" in disp.should_exit(state, draining)


def test_heartbeat_occupancy_lists_tasks_and_free_gpus(slurm, spool):
    tid = submit(spool, "share", ["sleep", "5"], gpus=1)
    disp = rp.Dispatcher(rp._dir(spool), cfg(slurm, spool, nodes=["n1", "n2"]))
    disp.tick()
    try:
        beat = json.loads(Path(rp._dir(spool), "heartbeat.json").read_text())
        assert beat["occupancy"]["n1"] == {
            "tasks": [tid],
            "exclusive": False,
            "free_gpus": [1, 2, 3],
        }
        assert beat["occupancy"]["n2"] == {
            "tasks": [],
            "exclusive": False,
            "free_gpus": [0, 1, 2, 3],
        }
        lines = pilot.occupancy_lines(beat)
        assert lines[0].split()[:4] == ["n1", "busy", "task", str(tid)] and "3/4" in lines[0]
        assert lines[1].split()[:2] == ["n2", "free"]
    finally:
        disp.interrupt_all("test over")


def test_sbatch_script_keeps_the_allocation_when_a_node_fails():
    assert "#SBATCH --no-kill" in pilot.sbatch_script(PilotSpec(), "main").splitlines()


# --------------------------- wait / start --wait --------------------------- #


def _interrupted(alive: bool) -> dict:
    return {
        "id": 1,
        "state": "pending",
        "job": {"requeued": True, "attempts": [{"state": "interrupted", "reason": "signal 15"}]},
        "pilot": {"heartbeat": {"alive": alive}},
    }


def test_wait_reports_an_interrupted_task_no_pilot_will_rerun(monkeypatch, fake_remote, capsys):
    monkeypatch.setattr(pilot, "status", lambda *a, **k: _interrupted(False))
    fake_remote.reply(stdout="")  # squeue -n rcc-pilot-main: nothing
    assert pilot.wait(make_profile(), "main", 1, poll=0) == pilot.INTERRUPTED == 125
    assert "rcc-pilot-main" in fake_remote.last.text
    assert "interrupted (signal 15)" in capsys.readouterr().err


def test_wait_keeps_waiting_while_a_requeued_pilot_is_queued(monkeypatch, fake_remote):
    replies = iter(
        [
            _interrupted(False),
            _interrupted(False),
            _interrupted(True),
            {"id": 1, "state": "done", "job": {"state": "done", "exit_code": 0}},
        ]
    )
    monkeypatch.setattr(pilot, "status", lambda *a, **k: next(replies))
    fake_remote.reply(stdout="8800\n")  # the requeued pilot is PENDING again
    assert pilot.wait(make_profile(), "main", 1, poll=0) == 0
    assert len(fake_remote) == 1  # squeue only while no dispatcher is alive


def test_wait_running_returns_the_row_or_raises_when_the_job_vanishes(monkeypatch):
    rows = iter(
        [
            {"slurm": {"8800": {"state": "PENDING", "nodes": "", "left": "20:00"}}},
            {"slurm": {"8800": {"state": "RUNNING", "nodes": "nid[001-002]", "left": "19:58"}}},
        ]
    )
    monkeypatch.setattr(pilot, "info", lambda *a, **k: next(rows))
    assert pilot.wait_running(make_profile(), "main", "8800", poll=0)["nodes"] == "nid[001-002]"
    monkeypatch.setattr(pilot, "info", lambda *a, **k: {"slurm": {}})
    with pytest.raises(Exception, match="left the queue"):
        pilot.wait_running(make_profile(), "main", "8800", poll=0)


def test_cli_pilot_start_wait_prints_the_nodes(rcc_project, monkeypatch):
    monkeypatch.chdir(rcc_project)
    monkeypatch.setattr(
        pilot, "start", lambda *a, **k: pilot.StartResult(job="8800", spool="/s/main", name="main")
    )
    monkeypatch.setattr(
        pilot,
        "wait_running",
        lambda *a, **k: {"state": "RUNNING", "nodes": "nid[001-002]", "left": "19:58"},
    )
    result = runner.invoke(app, ["pilot", "start", "--nodes", "2", "--time", "20:00", "--wait"])
    assert result.exit_code == 0, result.output
    assert "Pilot job 8800 RUNNING on nid[001-002]" in result.output
