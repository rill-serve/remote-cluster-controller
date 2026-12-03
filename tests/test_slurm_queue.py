"""Tests for the Slurm backend of ``rcc queue`` (``rcc.slurm_queue``).

Two layers are covered: the pure builders/parsers (sbatch argv, the ``--wrap``
script body, state mapping, TRES/exit-code parsing) and the verbs themselves
with the SSH transport faked — so nothing here needs a cluster.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from rcc import queue, slurm_queue
from rcc.cli import app
from rcc.config import Profile, SlurmSpec
from rcc.errors import RemoteError, UsageError

runner = CliRunner()

SQUEUE_OUT = "\n".join(
    [
        "4321|sweep|PENDING|0:00||(Priority)|",
        "4320|train|RUNNING|1:02|2026-01-01T00:00:00|node1|gpu:2",
        "",  # the trailing newline a real squeue leaves behind
    ]
)
SACCT_OUT = "\n".join(
    [
        "4319|old|COMPLETED|0:0|2026-01-01T00:00:00|2026-01-01T01:00:00|gres/gpu=2,cpu=8",
        "4319.batch|batch|COMPLETED|0:0|2026-01-01T00:00:00|2026-01-01T01:00:00|",
        "4318|bad|FAILED|7:0|2026-01-01T00:00:00|2026-01-01T00:10:00|",
    ]
)


def make_profile(**kw) -> Profile:
    base = {"host": "login.example.com", "remote_dir": "/srv/app"}
    base.update(kw)
    return Profile(**base)


def completed(stdout: str = "", stderr: str = "", code: int = 0):
    return subprocess.CompletedProcess(args=[], returncode=code, stdout=stdout, stderr=stderr)


@pytest.fixture
def fake_cluster(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Stub the remote transport: squeue/sacct/sbatch/scancel all answer locally."""
    calls: dict[str, list] = {"scripts": [], "argv": []}
    state = {
        "squeue": SQUEUE_OUT,
        "sacct": SACCT_OUT,
        "sbatch": "Submitted batch job 4322\n",
        "scancel": "",
        "command": subprocess.CompletedProcess(
            args=[], returncode=0, stdout="/usr/bin/sbatch\n", stderr=""
        ),
    }

    def fake_capture(_profile, argv, *, script=None, **_kw):
        calls["argv"].append(list(argv))
        if script is not None:
            calls["scripts"].append(script)
            if "squeue" in script:
                return completed(state["squeue"])
            if "sacct" in script:
                return completed(state["sacct"])
            return completed()
        if argv[:1] == ["command"]:
            return state["command"]
        if argv[:1] == ["sbatch"]:
            return completed(state["sbatch"])
        if argv[:1] == ["scancel"]:
            return completed(state["scancel"])
        return completed()

    monkeypatch.setattr("rcc.slurm_queue.run_remote_capture", fake_capture)
    # ensure_slurm() lives in rcc.slurm and probes sbatch with its own transport;
    # scancel goes through run_remote (streamed, not captured).
    monkeypatch.setattr("rcc.slurm.run_remote_capture", fake_capture)
    monkeypatch.setattr(
        "rcc.slurm.run_remote", lambda _profile, argv, **_kw: calls["argv"].append(list(argv)) or 0
    )
    return {"calls": calls, "state": state}


def spec(**kw) -> dict:
    base = {
        "name": "sweep",
        "command": ["python", "train.py"],
        "env": {"A": "1"},
        "cwd": "/srv/app/work",
        "gpus": None,
        "gpu_lock": None,
        "image": None,
    }
    base.update(kw)
    return base


# -------------------------------- builders --------------------------------- #


def test_add_argv_points_logs_at_the_shared_artifact_dir():
    argv = slurm_queue.add_argv(make_profile(), spec(), [])
    assert argv[0] == "sbatch"
    assert "--job-name=sweep" in argv
    assert "--output=.rcc-runs/sweep.log" in argv
    assert "--error=.rcc-runs/sweep.log" in argv
    assert "--open-mode=append" in argv
    assert argv[-1].startswith("--wrap=")


def test_wrap_script_exports_env_cds_and_execs():
    body = slurm_queue.wrap_script(spec())
    assert body.splitlines() == [
        "set -e",
        "export A=1",
        "cd -- /srv/app/work",
        "exec python train.py",
    ]


def test_wrap_script_quotes_arguments_with_spaces():
    body = slurm_queue.wrap_script(spec(command=["python", "-c", "print('a b')"]))
    assert body.endswith("exec python -c 'print('\"'\"'a b'\"'\"')'")


def test_wrap_script_expands_slurms_gpu_allocation_at_runtime():
    body = slurm_queue.wrap_script(
        spec(
            command=["docker", "run", "--gpus", queue.GPU_TOKEN, "img"],
            gpus={"mode": "any", "count": 2},
        )
    )
    # Unquoted, so Slurm's CUDA_VISIBLE_DEVICES expands inside the job.
    assert body.endswith("exec docker run --gpus device=${CUDA_VISIBLE_DEVICES} img")


def test_gres_option_accepts_counts_and_rejects_pinned_indices():
    assert slurm_queue.gres_option({"mode": "any", "count": 2}) == "--gres=gpu:2"
    assert slurm_queue.gres_option({"mode": "any"}) == "--gres=gpu:1"
    with pytest.raises(UsageError, match="allocates GPU devices itself"):
        slurm_queue.gres_option({"mode": "indices", "indices": [0, 1]})


def test_add_argv_wires_dependencies_gpus_and_profile_options():
    profile = make_profile(queue_sbatch_options=("--partition=gpu", "--time=4:00:00"))
    argv = slurm_queue.add_argv(profile, spec(gpus={"mode": "any", "count": 2}), ["4319", "4320"])
    assert "--dependency=afterany:4319:4320" in argv
    assert "--gres=gpu:2" in argv
    assert "--partition=gpu" in argv
    assert "--time=4:00:00" in argv
    # Profile options must land before --wrap so sbatch still sees them as flags.
    assert argv.index("--partition=gpu") < argv.index(argv[-1])


def test_add_argv_refuses_a_gpu_lock():
    with pytest.raises(UsageError, match="does not use GPU lock files"):
        slurm_queue.add_argv(make_profile(), spec(gpu_lock="/tmp/rcc-gpu{N}.lock"), [])


def test_add_argv_applies_profile_slurm_defaults_under_queue_options():
    # [slurm] drives queue tasks like job submit; queue_sbatch_options follow and
    # win per option name, so no duplicate --partition reaches sbatch.
    profile = make_profile(
        slurm=SlurmSpec(partition="preempt", qos="low", requeue=True, signal="B:USR1@60"),
        queue_sbatch_options=("--partition=gpu", "--time=1:00:00"),
    )
    argv = slurm_queue.add_argv(profile, spec(), [])
    assert argv.count("--partition=gpu") == 1 and "--partition=preempt" not in argv
    assert "--qos=low" in argv and "--requeue" in argv and "--signal=B:USR1@60" in argv
    assert "--time=1:00:00" in argv
    # [slurm] options, then the free-form extras, then --wrap
    assert argv.index("--qos=low") < argv.index("--time=1:00:00") < argv.index(argv[-1])


def test_add_argv_without_slurm_spec_is_unchanged():
    argv = slurm_queue.add_argv(make_profile(), spec(), [])
    assert not any(
        a.startswith(("--partition", "--qos", "--requeue", "--no-requeue", "--signal"))
        for a in argv
    )


# -------------------------------- parsing ---------------------------------- #


@pytest.mark.parametrize(
    ("state", "live", "expected"),
    [
        ("PENDING", True, "pending"),
        ("RUNNING", True, "running"),
        ("COMPLETING", True, "running"),
        ("COMPLETED", False, "done"),
        ("CANCELLED by 1000", False, "cancelled"),
        ("TIMEOUT", False, "failed"),
        ("OUT_OF_MEMORY", False, "failed"),
    ],
)
def test_map_state(state: str, live: bool, expected: str):
    assert slurm_queue.map_state(state, live=live) == expected


def test_unknown_states_fall_back_to_where_they_came_from():
    assert slurm_queue.map_state("WEIRD_NEW_STATE", live=True) == "running"
    assert slurm_queue.map_state("WEIRD_NEW_STATE", live=False) == "done"


def test_parse_exit_code_and_gpu_request():
    assert slurm_queue.parse_exit_code("7:0") == 7
    assert slurm_queue.parse_exit_code("0:9") == 0
    assert slurm_queue.parse_exit_code("") is None
    assert slurm_queue.parse_gpu_request("gpu:2") == {"mode": "any", "count": 2}
    assert slurm_queue.parse_gpu_request("gpu:a100:4") == {"mode": "any", "count": 4}
    assert slurm_queue.parse_gpu_request("") is None
    assert slurm_queue.parse_gpu_request("cpu=8") is None


def test_live_rows_parse_squeue_and_drop_noise(fake_cluster):
    rows = slurm_queue.live_rows(make_profile())
    assert [row["JobID"] for row in rows] == ["4321", "4320"]
    assert rows[1]["TRES"] == "gpu:2"


def test_history_rows_ignore_job_steps(fake_cluster):
    rows = slurm_queue.history_rows(make_profile())
    assert [row["JobID"] for row in rows] == ["4319", "4318"]


# --------------------------------- shaping --------------------------------- #


def test_row_from_live_reports_pending_and_gpu_request(fake_cluster):
    live, running = [
        slurm_queue.row_from_live(make_profile(), raw)
        for raw in slurm_queue.live_rows(make_profile())
    ]
    assert live["state"] == "pending"
    assert live["id"] == 4321
    assert live["started"] is None
    assert running["state"] == "running"
    assert running["gpus"] == {"mode": "any", "count": 2}
    assert running["backend"] == "slurm"
    # The log path is the shared artifact, so `rcc pull` finds it too.
    assert running["log"] == "/srv/app/.rcc-runs/train.log"


def test_row_from_history_carries_the_exit_code_and_allocation(fake_cluster):
    profile = make_profile()
    rows = [slurm_queue.row_from_history(profile, raw) for raw in slurm_queue.history_rows(profile)]
    assert rows[0]["state"] == "done"
    assert rows[0]["exit_code"] == 0
    assert rows[0]["ok"] is True
    assert rows[0]["gpus"] == {"mode": "any", "count": 2}
    assert rows[1]["state"] == "failed"
    assert rows[1]["exit_code"] == 7
    assert rows[1]["ok"] is False
    assert rows[1]["gpus"] is None


def test_ps_hides_history_by_default_and_merges_with_all(fake_cluster):
    live = slurm_queue.ps(make_profile())
    assert [row["id"] for row in live["jobs"]] == [4320, 4321]  # running first
    assert live["slots"] is None and live["daemon"] is None
    assert live["backend"] == "slurm"
    everything = slurm_queue.ps(make_profile(), all=True)
    assert [row["id"] for row in everything["jobs"]] == [4320, 4321, 4318, 4319]


def test_ps_caps_the_history_window_but_keeps_every_live_row(fake_cluster):
    # A week of the account's sacct history is hundreds of rows; `ps -l` shows
    # the newest few unless you ask for the whole window.
    many = "\n".join(f"{4400 - index}|old{index}|COMPLETED|0:0|x|y|" for index in range(30))
    fake_cluster["state"]["sacct"] = many
    listing = slurm_queue.ps(make_profile(), all=True)
    ids = [row["id"] for row in listing["jobs"]]
    assert ids[:2] == [4320, 4321]  # live rows never get trimmed
    finished = ids[2:]
    assert len(finished) == slurm_queue.HISTORY_LIMIT
    assert max(finished) == 4400 and min(finished) == 4400 - slurm_queue.HISTORY_LIMIT + 1
    # -n 0 asks for the whole window; -n 2 for just the two newest.
    assert len(slurm_queue.ps(make_profile(), all=True, limit=0)["jobs"]) == 32
    two_newest = [row["id"] for row in slurm_queue.ps(make_profile(), all=True, limit=2)["jobs"]][
        2:
    ]
    assert two_newest == [4399, 4400]  # ascending, like the rest of the table
    # Old rows still resolve by name and id, they are only hidden from ps.
    assert slurm_queue.resolve_id(make_profile(), 4400 - 29) == str(4400 - 29)


def test_ps_lets_a_live_row_win_over_a_recent_sacct_row(fake_cluster):
    fake_cluster["state"]["sacct"] = SACCT_OUT + "\n4320|train|COMPLETED|0:0|x|y|"
    rows = {row["id"]: row for row in slurm_queue.ps(make_profile(), all=True)["jobs"]}
    assert rows[4320]["state"] == "running"


# -------------------------------- resolving -------------------------------- #


def test_resolve_id_accepts_ids_names_and_last(fake_cluster):
    profile = make_profile()
    assert slurm_queue.resolve_id(profile, 4321) == "4321"
    assert slurm_queue.resolve_id(profile, "train") == "4320"
    assert slurm_queue.resolve_id(profile, "last") == "4321"
    assert slurm_queue.resolve_id(profile, None) == "4321"


def test_resolve_id_reports_unknown_names_and_empty_queues(fake_cluster):
    profile = make_profile()
    with pytest.raises(RemoteError, match="no Slurm job named 'ghost'"):
        slurm_queue.resolve_id(profile, "ghost")
    fake_cluster["state"]["squeue"] = ""
    with pytest.raises(RemoteError, match="no Slurm jobs are queued, running, or recent"):
        slurm_queue.resolve_id(profile, "last")


def test_a_finished_job_still_resolves_by_name(fake_cluster):
    """`q wait <name>` must work when the job finished before you asked."""
    profile = make_profile()
    assert slurm_queue.resolve_id(profile, "old") == "4319"
    with pytest.raises(RemoteError, match="no queued or running Slurm job named 'old'"):
        slurm_queue.resolve_id(profile, "old", live_only=True)


# ---------------------------------- verbs ---------------------------------- #


def test_add_submits_through_sbatch_and_reads_the_job_id(fake_cluster):
    result = slurm_queue.add(make_profile(), spec(), after=[])
    assert result == {"id": 4322, "name": "sweep", "after": [], "backend": "slurm"}
    assert fake_cluster["calls"]["argv"][-1][0] == "sbatch"


def test_add_resolves_named_dependencies_to_ids(fake_cluster):
    result = slurm_queue.add(make_profile(), spec(), after=["train"])
    assert result["after"] == ["4320"]
    assert "--dependency=afterany:4320" in fake_cluster["calls"]["argv"][-1]


def test_add_surfaces_sbatch_failures(fake_cluster):
    fake_cluster["state"]["sbatch"] = ""
    with pytest.raises(RemoteError, match="could not read the Slurm job id"):
        slurm_queue.add(make_profile(), spec())


def test_status_reads_live_and_finished_jobs(fake_cluster):
    profile = make_profile()
    assert slurm_queue.status(profile, "4321")["state"] == "pending"
    assert slurm_queue.status(profile, "4318")["job"]["exit_code"] == 7
    with pytest.raises(RemoteError, match="no Slurm job matching '9999'"):
        slurm_queue.status(profile, "9999")


def test_logs_tails_the_shared_artifact(monkeypatch: pytest.MonkeyPatch, fake_cluster):
    seen = {}

    def fake_tail(_profile, job_id, *, follow, filename):
        seen.update({"id": job_id, "follow": follow, "filename": filename})
        return 0

    monkeypatch.setattr("rcc.slurm_queue.slurm.tail", fake_tail)
    assert slurm_queue.logs(make_profile(), "4320", follow=False) == 0
    assert seen == {"id": "4320", "follow": False, "filename": ".rcc-runs/train.log"}


def test_following_a_slurm_log_stops_when_sacct_says_done(
    monkeypatch: pytest.MonkeyPatch, fake_cluster
):
    seen = {}

    def fake_remote(_profile, argv, *, script=None, tty=False, **_kw):
        seen.update({"argv": list(argv), "script": script, "tty": tty})
        return 0

    monkeypatch.setattr("rcc.slurm_queue.run_remote", fake_remote)
    assert slurm_queue.logs(make_profile(), "4320", follow=True) == 0
    assert seen["tty"] is True
    script = seen["script"]
    assert "tail -n 200 -F -- .rcc-runs/train.log 2>/dev/null &" in script
    assert "sacct -j 4320 -X -n -P --format=State" in script
    assert (
        "COMPLETED*|CANCELLED*|REVOKED*|FAILED*|BOOT_FAIL*|DEADLINE*|NODE_FAIL*|OUT_OF_MEMORY*|PREEMPTED*|TIMEOUT*|SPECIAL_EXIT*"
        in script
    )
    # The glob list is the one table's terminal set; CANCELLED* catches "CANCELLED by N".
    assert "CANCELLED by" not in script
    # A requeued job lists its attempts oldest first: judge the LAST row, never the first.
    assert "--format=State 2>/dev/null | tail -1)" in script
    assert "head -1" not in script
    # A login node can take ~30s to see a batch node's write; don't exit early.
    assert "stat -c %s -- .rcc-runs/train.log" in script
    assert "waiting for .rcc-runs/train.log to appear" in script


def test_wait_maps_slurm_timeouts_to_none(monkeypatch: pytest.MonkeyPatch, fake_cluster):
    codes = {"value": 124}

    def fake_wait(_profile, job_id, *, timeout=None):
        assert job_id == "4320"
        return codes["value"]

    monkeypatch.setattr("rcc.slurm_queue.slurm.wait", fake_wait)
    assert slurm_queue.wait(make_profile(), "4320", timeout=5) is None
    codes["value"] = 3
    assert slurm_queue.wait(make_profile(), "4320", timeout=5) == 3


def test_stop_cancels_each_id_and_refuses_all(fake_cluster):
    profile = make_profile()
    assert slurm_queue.stop(profile, ["4320", "train"]) == [4320, 4320]
    cancels = [argv for argv in fake_cluster["calls"]["argv"] if argv[:1] == ["scancel"]]
    assert cancels == [["scancel", "4320"], ["scancel", "4320"]]
    with pytest.raises(UsageError, match="cancelling every job"):
        slurm_queue.stop(profile, [], all=True)


def test_clear_and_slots_explain_what_slurm_owns(fake_cluster):
    assert slurm_queue.clear(make_profile()) == []
    with pytest.raises(UsageError, match="does not have rcc slots"):
        slurm_queue.slots(make_profile(), 4)


# ------------------------------ backend choice ------------------------------ #


def test_resolve_backend_probes_for_sbatch(monkeypatch: pytest.MonkeyPatch):
    def with_sbatch(_profile, argv, **_kw):
        return completed("/usr/bin/sbatch\n")

    def without(_profile, argv, **_kw):
        return completed("", code=1)

    monkeypatch.setattr("rcc.queue.run_remote_capture", with_sbatch)
    assert queue.resolve_backend(make_profile()) == "slurm"
    monkeypatch.setattr("rcc.queue.run_remote_capture", without)
    assert queue.resolve_backend(make_profile()) == "ssh"


def test_resolve_backend_honors_explicit_choices_and_rejects_typos(
    monkeypatch: pytest.MonkeyPatch,
):
    def boom(*_a, **_k):
        raise AssertionError("explicit backends must not probe the host")

    monkeypatch.setattr("rcc.queue.run_remote_capture", boom)
    assert queue.resolve_backend(make_profile(queue_backend="ssh")) == "ssh"
    assert queue.resolve_backend(make_profile(queue_backend="slurm")) == "slurm"
    assert queue.resolve_backend(make_profile(queue_backend="ssh"), "slurm") == "slurm"
    with pytest.raises(UsageError, match="unknown queue backend 'ts'"):
        queue.resolve_backend(make_profile(), "ts")


# ----------------------------------- CLI ----------------------------------- #


@pytest.fixture(autouse=True)
def _project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    project = tmp_path / "project"
    (project / ".rcc").mkdir(parents=True)
    (project / ".rcc" / "config.toml").write_text(
        'default = "alpha"\n\n[profiles.alpha]\nhost = "alpha.example.com"\nremote_dir = "/srv/alpha"\n'
    )
    monkeypatch.chdir(project)
    return project


def test_q_add_explicit_slurm_backend_reports_it(fake_cluster):
    result = runner.invoke(app, ["q", "add", "-b", "slurm", "--name", "sweep", "--", "true"])
    assert result.exit_code == 0, result.output
    assert "Queued 4322 (sweep) on alpha.example.com via slurm." in result.output


def test_q_ps_merged_view_tags_rows_with_their_backend(monkeypatch: pytest.MonkeyPatch):
    ssh_rows = {
        "slots": 2,
        "daemon": {"pid": 1, "started_at": "t", "alive": True},
        "backend": "ssh",
        "jobs": [{"id": 1, "name": "local", "state": "running", "backend": "ssh", "after": []}],
    }

    monkeypatch.setattr(
        "rcc.commands.queue.queue.ps", lambda _p, *, all=False, limit=None: ssh_rows
    )
    monkeypatch.setattr(
        "rcc.commands.queue.slurm_queue.ps",
        lambda _p, *, all=False, limit=None: {
            "jobs": [
                {
                    "id": 4320,
                    "name": "train",
                    "state": "running",
                    "backend": "slurm",
                    "after": [],
                    "gpus": {"mode": "any", "count": 2},
                }
            ]
        },
    )
    result = runner.invoke(app, ["q", "ps", "-b", "all"])
    assert result.exit_code == 0, result.output
    assert "BACKEND" in result.output
    assert "local" in result.output and "train" in result.output


def test_remote_failures_keep_their_exit_code():
    # squeue/sbatch failures are *remote* errors: their code must propagate, never
    # be flattened to the usage-error code 2 (regression guard for the UsageError split).
    profile = make_profile()
    failed = completed(stderr="boom\n", code=7)
    with (
        patch("rcc.slurm_queue.run_remote_capture", return_value=failed),
        patch("rcc.slurm_queue.check_ssh_connection"),
        patch("rcc.slurm.ensure_slurm"),
        pytest.raises(RemoteError) as query_error,
    ):
        slurm_queue._query(profile, "true", "squeue")
    with (
        patch("rcc.slurm_queue.run_remote_capture", return_value=failed),
        patch("rcc.slurm.ensure_slurm"),
        pytest.raises(RemoteError) as add_error,
    ):
        slurm_queue.add(profile, spec())
    assert query_error.value.exit_code == 7
    assert add_error.value.exit_code == 7


def test_q_slots_refuses_on_the_slurm_backend():
    result = runner.invoke(app, ["q", "slots", "4", "-b", "slurm"])
    assert result.exit_code == 2
    assert "does not have rcc slots" in result.output


def test_q_stop_all_refuses_on_the_slurm_backend():
    result = runner.invoke(app, ["q", "stop", "--all", "-b", "slurm"])
    assert result.exit_code == 2
    assert "cancelling every job" in result.output


def test_q_ps_renders_the_slurm_view(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "rcc.commands.queue.slurm_queue.ps",
        lambda _p, *, all=False, limit=None: {
            "slots": None,
            "daemon": None,
            "backend": "slurm",
            "jobs": [
                {
                    "id": 4320,
                    "name": "train",
                    "state": "running",
                    "gpus": {"mode": "any", "count": 2},
                    "after": [],
                }
            ],
        },
    )
    result = runner.invoke(app, ["q", "ps", "-b", "slurm"])
    assert result.exit_code == 0, result.output
    assert "alpha.example.com · slurm" in result.output
    assert "BACKEND" not in result.output
    assert "any:2" in result.output


def test_q_logs_and_wait_route_through_the_slurm_backend(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("rcc.commands.queue.slurm_queue.resolve_ref", lambda _p, ref: "4320")
    monkeypatch.setattr(
        "rcc.commands.queue.slurm_queue.status",
        lambda _p, ref: {"id": 4320, "state": "running", "job": {"name": "train"}},
    )
    seen = {}
    monkeypatch.setattr(
        "rcc.commands.queue.slurm_queue.logs",
        lambda _p, ref, *, follow: seen.update({"ref": ref, "follow": follow}) or 0,
    )
    result = runner.invoke(app, ["q", "logs", "-b", "slurm", "-f"])
    assert result.exit_code == 0, result.output
    assert seen == {"ref": "4320", "follow": True}


def test_wrap_script_expands_a_home_relative_cwd():
    body = slurm_queue.wrap_script({"cwd": "~/scratch", "command": ["ls"]})
    assert 'cd -- "$HOME"/scratch' in body.splitlines()
    assert "exec ls" in body.splitlines()
