from __future__ import annotations

import subprocess
from unittest.mock import patch

import pytest

from rcc import slurm
from rcc.config import Profile, SlurmSpec
from rcc.errors import RemoteError


def make_profile(**kw) -> Profile:
    base = {"host": "myhost", "remote_dir": "/srv/app"}
    base.update(kw)
    return Profile(**base)


def test_parse_job_id_extracts_digits():
    assert slurm.parse_job_id("Submitted batch job 524614\n") == "524614"


def test_parse_job_id_returns_none_when_unrecognized():
    assert slurm.parse_job_id("some other output") is None


def test_submit_argv_no_env():
    assert slurm.submit_argv("job.sh", []) == ["sbatch", "job.sh"]


def test_submit_argv_with_env():
    argv = slurm.submit_argv("job.sh", [("FOO", "bar"), ("X", "1")])
    assert argv[0] == "sbatch"
    assert "--export=ALL,FOO=bar,X=1" in argv
    assert argv[-1] == "job.sh"


def test_submit_argv_wait():
    assert slurm.submit_argv("job.sh", [], wait=True) == ["sbatch", "--wait", "job.sh"]


def test_submit_argv_dependency():
    argv = slurm.submit_argv("job.sh", [], dependency="afterok:12345")
    assert "--dependency=afterok:12345" in argv
    assert "--wait" not in argv


def test_submit_argv_combined_order():
    # flags precede the script; dependency before wait — locked so future edits stay sane.
    argv = slurm.submit_argv("job.sh", [("E", "2")], wait=True, dependency="afterok:1")
    assert argv == [
        "sbatch",
        "--export=ALL,E=2",
        "--dependency=afterok:1",
        "--wait",
        "job.sh",
    ]


# ------------------------- preemptible pass-through ------------------------ #


def test_submit_argv_partition_qos_signal():
    argv = slurm.submit_argv("job.sh", [], partition="preempt", qos="preempt", signal="B:USR1@120")
    assert argv == [
        "sbatch",
        "--partition=preempt",
        "--qos=preempt",
        "--signal=B:USR1@120",
        "job.sh",
    ]


def test_submit_argv_requeue_tri_state():
    assert "--requeue" in slurm.submit_argv("job.sh", [], requeue=True)
    assert "--no-requeue" in slurm.submit_argv("job.sh", [], requeue=False)
    argv = slurm.submit_argv("job.sh", [])
    assert "--requeue" not in argv and "--no-requeue" not in argv  # cluster default wins


def test_submit_argv_preemptible_full_order():
    # resource/requeue/signal options first, then the pre-existing order.
    argv = slurm.submit_argv(
        "job.sh",
        [("E", "2")],
        wait=True,
        dependency="afterok:1",
        partition="preempt",
        requeue=True,
        signal="B:USR1@60",
    )
    assert argv == [
        "sbatch",
        "--partition=preempt",
        "--requeue",
        "--signal=B:USR1@60",
        "--export=ALL,E=2",
        "--dependency=afterok:1",
        "--wait",
        "job.sh",
    ]


def test_submit_passes_preemptible_options(capsys):
    with patch("rcc.slurm.run_remote_capture") as cap, patch("rcc.slurm.ensure_slurm"):
        cap.return_value.returncode = 0
        cap.return_value.stdout = "Submitted batch job 1\n"
        cap.return_value.stderr = ""
        assert slurm.submit(make_profile(), "job.sh", partition="preempt", requeue=True) == 0
        sent = cap.call_args.args[1]
        assert "--partition=preempt" in sent and "--requeue" in sent


def test_submit_result_exposes_job_id(capsys):
    with patch("rcc.slurm.run_remote_capture") as cap, patch("rcc.slurm.ensure_slurm"):
        cap.return_value.returncode = 0
        cap.return_value.stdout = "Submitted batch job 524614\n"
        cap.return_value.stderr = ""
        result = slurm.submit_result(make_profile(), "job.sh", [])
    assert result == slurm.SubmitResult(exit_code=0, job_id="524614")
    assert "Submitted batch job 524614" in capsys.readouterr().out


def test_submit_result_failure_has_no_job_id(capsys):
    with patch("rcc.slurm.run_remote_capture") as cap, patch("rcc.slurm.ensure_slurm"):
        cap.return_value.returncode = 1
        cap.return_value.stdout = ""
        cap.return_value.stderr = "sbatch: error: bad partition\n"
        result = slurm.submit_result(make_profile(), "job.sh", [])
    assert result == slurm.SubmitResult(exit_code=1, job_id=None)
    assert "bad partition" in capsys.readouterr().err


# ------------------------- [slurm] spec -> sbatch options ------------------ #


def test_spec_options_empty_or_missing_spec():
    assert slurm.spec_options(None) == []
    assert slurm.spec_options(SlurmSpec()) == []


def test_spec_options_full_spec_in_fixed_order():
    spec = SlurmSpec(partition="preempt", qos="low", requeue=True, signal="B:USR1@60")
    assert slurm.spec_options(spec) == [
        "--partition=preempt",
        "--qos=low",
        "--requeue",
        "--signal=B:USR1@60",
    ]
    assert slurm.spec_options(SlurmSpec(requeue=False)) == ["--no-requeue"]


def test_spec_options_overrides_win_per_option():
    spec = SlurmSpec(partition="preempt", qos="low", requeue=True, signal="B:USR1@60")
    # --partition= given free-form: the spec's partition is dropped, the rest kept.
    out = slurm.spec_options(spec, overrides=("--partition=gpu", "--time=4:00:00"))
    assert out == ["--qos=low", "--requeue", "--signal=B:USR1@60"]
    # every field can be overridden, in any spelling
    assert slurm.spec_options(spec, overrides=("-p", "gpu")) == [
        "--qos=low",
        "--requeue",
        "--signal=B:USR1@60",
    ]
    assert slurm.spec_options(spec, overrides=("-pgpu",))[0] == "--qos=low"
    assert slurm.spec_options(spec, overrides=("--qos", "high")) == [
        "--partition=preempt",
        "--requeue",
        "--signal=B:USR1@60",
    ]
    assert slurm.spec_options(spec, overrides=("--no-requeue",)) == [
        "--partition=preempt",
        "--qos=low",
        "--signal=B:USR1@60",
    ]
    assert slurm.spec_options(spec, overrides=("--signal=B:TERM@30",)) == [
        "--partition=preempt",
        "--qos=low",
        "--requeue",
    ]
    # options that name none of the four fields drop nothing
    assert slurm.spec_options(
        spec, overrides=("--time=1:00:00", "--account=proj")
    ) == slurm.spec_options(spec)


def test_overridden_fields_names_only():
    assert slurm.overridden_fields([]) == set()
    assert slurm.overridden_fields(
        ("--partition=a", "-q", "x", "--no-requeue", "--signal=U@1")
    ) == {
        "partition",
        "qos",
        "requeue",
        "signal",
    }
    # non-option tokens (e.g. a separate value) and unknown options are ignored
    assert slurm.overridden_fields(("gpu", "--mem=4G", "--wrap=...")) == set()


def test_submit_argv_and_spec_options_agree():
    spec = SlurmSpec(partition="preempt", requeue=True)
    via_argv = slurm.submit_argv("job.sh", [], partition=spec.partition, requeue=spec.requeue)
    assert via_argv[1:3] == slurm.spec_options(spec)


# ------------------------- --retry-on-preempt loop ------------------------- #


def _cp(out: str) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], 0, out, "")


def _sbatch_calls(capture_mock) -> int:
    return sum(1 for c in capture_mock.call_args_list if c.args[1][:1] == ["sbatch"])


def test_submit_with_retry_resubmits_after_preemption(capsys):
    # attempt 1: RUNNING -> gone -> PREEMPTED; attempt 2: gone -> COMPLETED
    seq = [
        _cp("Submitted batch job 1\n"),
        _cp("RUNNING\n"),
        _cp(""),
        _cp("PREEMPTED|0:15|Priority\n"),
        _cp("Submitted batch job 2\n"),
        _cp(""),
        _cp("COMPLETED|0:0|None\n"),
    ]
    with (
        patch("rcc.slurm.ensure_slurm"),
        patch("rcc.slurm.run_remote_capture", side_effect=seq) as cap,
        patch("rcc.slurm.time.sleep") as sleep,
    ):
        code = slurm.submit_with_retry(
            make_profile(), "job.sh", [], retry_preempted=2, backoff=7, partition="preempt"
        )
    assert code == 0
    assert _sbatch_calls(cap) == 2
    assert sleep.call_args.args[0] == 7
    out, err = capsys.readouterr()
    assert out.count("Submitted batch job") == 2  # one JOBID line per attempt
    assert (
        "job 1 was preempted (Reason=Priority) and not requeued; resubmitting (attempt 2 of 3) in 7s"
        in err
    )
    # the sbatch options are forwarded on every attempt
    assert all(
        "--partition=preempt" in c.args[1]
        for c in cap.call_args_list
        if c.args[1][:1] == ["sbatch"]
    )


def test_submit_with_retry_exhausted_returns_preempted_code(capsys):
    seq = [
        _cp("Submitted batch job 1\n"),
        _cp(""),
        _cp("PREEMPTED|0:9|Priority\n"),
        _cp("Submitted batch job 2\n"),
        _cp(""),
        _cp("PREEMPTED|0:9|Priority\n"),
    ]
    with (
        patch("rcc.slurm.ensure_slurm"),
        patch("rcc.slurm.run_remote_capture", side_effect=seq) as cap,
        patch("rcc.slurm.time.sleep"),
    ):
        code = slurm.submit_with_retry(make_profile(), "job.sh", [], retry_preempted=1, backoff=0)
    assert code == slurm.PREEMPTED_EXIT_CODE
    assert _sbatch_calls(cap) == 2  # 1 + 1 retry, not more
    err = capsys.readouterr().err
    # exactly one resubmit was promised (after job 1); job 2's preemption is
    # left to the CLI's "after N retries" message, not a retry we don't make
    assert (
        err.count("resubmitting") == 1
        and "job 1 was preempted" in err
        and "(attempt 2 of 2)" in err
    )


def test_submit_with_retry_stops_on_real_failure():
    seq = [
        _cp("Submitted batch job 1\n"),
        _cp(""),
        _cp("FAILED|3:0|None\n"),
    ]
    with (
        patch("rcc.slurm.ensure_slurm"),
        patch("rcc.slurm.run_remote_capture", side_effect=seq) as cap,
        patch("rcc.slurm.time.sleep") as sleep,
    ):
        code = slurm.submit_with_retry(make_profile(), "job.sh", [], retry_preempted=3)
    assert code == 3
    assert _sbatch_calls(cap) == 1
    sleep.assert_not_called()


def test_submit_with_retry_sbatch_failure_is_returned_verbatim():
    with (
        patch("rcc.slurm.ensure_slurm"),
        patch("rcc.slurm.run_remote_capture") as cap,
        patch("rcc.slurm.time.sleep") as sleep,
    ):
        cap.return_value = subprocess.CompletedProcess([], 1, "", "sbatch: error\n")
        code = slurm.submit_with_retry(make_profile(), "job.sh", [], retry_preempted=3)
    assert code == 1
    sleep.assert_not_called()


def test_submit_with_retry_zero_is_plain_submit_and_wait():
    seq = [_cp("Submitted batch job 1\n"), _cp(""), _cp("PREEMPTED|0:15|Priority\n")]
    with (
        patch("rcc.slurm.ensure_slurm"),
        patch("rcc.slurm.run_remote_capture", side_effect=seq) as cap,
        patch("rcc.slurm.time.sleep") as sleep,
    ):
        assert slurm.submit_with_retry(make_profile(), "job.sh", []) == slurm.PREEMPTED_EXIT_CODE
    assert _sbatch_calls(cap) == 1
    sleep.assert_not_called()


# ---------------------------- outcome messages ----------------------------- #


def test_requeue_note_only_when_preempted_before():
    assert slurm.requeue_note("9", slurm.JobOutcome("COMPLETED", 0, "")) is None
    note = slurm.requeue_note("9", slurm.JobOutcome("COMPLETED", 0, "", preempted_count=2))
    assert note == "job 9 was preempted 2x and requeued before finishing (State=COMPLETED)"


def test_describe_failure_variants():
    assert slurm.describe_failure("9", None) == "job 9 did not complete successfully"
    assert "no record" in slurm.describe_failure("9", slurm.JobOutcome(None, None, ""))
    msg = slurm.describe_failure("9", slurm.parse_outcome("PREEMPTED|0:15|Priority\n"))
    assert msg.startswith("job 9 was preempted (Reason=Priority) and not requeued;")
    assert "killed by signal 9" in slurm.describe_failure(
        "9", slurm.parse_outcome("CANCELLED by 1|0:9\n")
    )
    assert "exit code 2" in slurm.describe_failure("9", slurm.parse_outcome("FAILED|2:0\n"))
    assert "(State=FAILED)" in slurm.describe_failure("9", slurm.parse_outcome("FAILED|0:0\n"))


def test_wait_result_to_dict_shape():
    outcome = slurm.parse_outcome("PREEMPTED|0:15|Priority\nCOMPLETED|0:0|None\n")
    payload = slurm.wait_result_to_dict("524614", slurm.WaitResult(0, outcome))
    assert payload["job_id"] == "524614" and payload["exit_code"] == 0
    assert payload["timed_out"] is False and payload["on"] is None
    assert payload["outcome"]["ok"] is True and payload["outcome"]["preempted"] is False
    assert payload["outcome"]["preempted_count"] == 1
    assert payload["outcome"]["attempts"] == 2
    assert payload["outcome"]["state"] == "COMPLETED"
    timed_out = slurm.wait_result_to_dict(
        "1", slurm.WaitResult(124, None, timed_out=True), on="RUNNING"
    )
    assert timed_out == {
        "job_id": "1",
        "exit_code": 124,
        "timed_out": True,
        "on": "RUNNING",
        "outcome": None,
    }
    import json

    json.dumps(payload)  # serializable


# ---------------------------- job partitions ------------------------------- #

SCONTROL_PARTITIONS = (
    "PartitionName=general AllocNodes=ALL Default=YES GraceTime=0 MaxTime=1-00:00:00 "
    "MinNodes=0 NodeSets=ALL Nodes=node[001-010] PreemptMode=OFF PriorityJobFactor=1 "
    "PriorityTier=1 State=UP TotalCPUs=400 TotalNodes=10\n"
    "PartitionName=preempt AllocNodes=ALL Default=NO GraceTime=60 MaxTime=4:00:00 "
    "MinNodes=0 NodeSets=ALL Nodes=node[001-010] PreemptMode=REQUEUE PriorityJobFactor=1 "
    "PriorityTier=10 State=UP TotalCPUs=400 TotalNodes=10\n"
    "PartitionName=legacy AllocNodes=ALL Default=NO MaxTime=7-00:00:00 Nodes=node[011-020] "
    "State=DOWN PriorityTier=three\n"
)


def test_partitions_argv():
    assert slurm.partitions_argv() == ["scontrol", "show", "partition", "-o"]
    assert slurm.partitions_argv("preempt") == ["scontrol", "show", "partition", "-o", "preempt"]


def test_parse_partitions_realistic_output():
    rows = slurm.parse_partitions("\n" + SCONTROL_PARTITIONS)
    assert [r.name for r in rows] == ["general", "preempt", "legacy"]
    general, preempt, legacy = rows
    assert general.default is True and general.preemptible is False
    assert general.preempt_mode == "OFF" and general.priority_tier == 1
    assert preempt.default is False and preempt.preemptible is True
    assert preempt.preempt_mode == "REQUEUE" and preempt.priority_tier == 10
    assert preempt.max_time == "4:00:00"
    # no PreemptMode reported -> unknown, never a guess; unparsable tier -> None
    assert legacy.preemptible is None and legacy.preempt_mode is None
    assert legacy.priority_tier is None and legacy.state == "DOWN"


def test_parse_partitions_ignores_noise():
    assert slurm.parse_partitions("") == []
    assert slurm.parse_partitions("slurm_load_partitions error\n") == []
    # a continuation/indented line without PartitionName is skipped
    out = "PartitionName=a State=UP\n   MinNodes=0\n"
    assert [r.name for r in slurm.parse_partitions(out)] == ["a"]


def test_format_partitions_table():
    rows = slurm.parse_partitions(SCONTROL_PARTITIONS)
    lines = slurm.format_partitions(rows).splitlines()
    assert lines[0].split() == list(slurm.PARTITION_COLUMNS)
    assert lines[1].startswith("general") and "yes" in lines[1] and "OFF" in lines[1]
    assert lines[2].startswith("preempt") and "REQUEUE" in lines[2] and "10" in lines[2]
    assert lines[3].split() == ["legacy", "no", "DOWN", "7-00:00:00", "-", "-"]


def test_partitions_lists_or_filters():
    # scontrol filters server-side; rcc just appends the name and parses what comes back.
    preempt_line = SCONTROL_PARTITIONS.splitlines()[1] + "\n"
    with (
        patch("rcc.slurm.ensure_slurm"),
        patch("rcc.slurm.run_remote_capture", return_value=_cp(preempt_line)) as cap,
    ):
        rows = slurm.partitions(make_profile(), "preempt")
    assert [r.name for r in rows] == ["preempt"]
    assert cap.call_args.args[1] == ["scontrol", "show", "partition", "-o", "preempt"]


def test_partitions_scontrol_error_raises():
    with (
        patch("rcc.slurm.ensure_slurm"),
        patch("rcc.slurm.run_remote_capture") as cap,
    ):
        cap.return_value = subprocess.CompletedProcess(
            [], 1, "", "Invalid partition name specified\n"
        )
        with pytest.raises(RemoteError, match="Invalid partition") as ei:
            slurm.partitions(make_profile(), "nope")
    assert ei.value.exit_code == 1


def test_squeue_script_uses_user_and_fixed_format():
    s = slurm.squeue_script()
    assert "id -un" in s
    assert "squeue -h " in s
    assert "--format=" in s


def test_sacct_argv_uses_jobid_and_format():
    assert slurm.sacct_argv("524614") == [
        "sacct",
        "-j",
        "524614",
        f"--format={slurm.SACCT_FORMAT}",
    ]


def test_cancel_argv():
    assert slurm.cancel_argv("42") == ["scancel", "42"]


def test_tail_argv_default_no_follow():
    assert slurm.tail_argv("7", follow=False, filename=None) == [
        "tail",
        "-n",
        "100",
        "slurm-7.out",
    ]


def test_tail_argv_follow():
    assert slurm.tail_argv("7", follow=True, filename=None) == ["tail", "-f", "slurm-7.out"]


def test_tail_argv_filename_override():
    assert slurm.tail_argv("7", follow=True, filename="custom.log") == [
        "tail",
        "-f",
        "custom.log",
    ]


def test_ensure_slurm_ok():
    with patch("rcc.slurm.run_remote_capture") as cap:
        cap.return_value.returncode = 0
        slurm.ensure_slurm(make_profile())  # no raise


def test_ensure_slurm_raises_when_missing():
    with patch("rcc.slurm.run_remote_capture") as cap:
        cap.return_value.returncode = 1
        cap.return_value.stderr = ""
        with pytest.raises(RemoteError) as ei:
            slurm.ensure_slurm(make_profile(host="gpu-cluster"))
        assert ei.value.exit_code == 127
        assert "gpu-cluster" in str(ei.value)


def test_submit_prints_jobid(capsys):
    with patch("rcc.slurm.run_remote_capture") as cap, patch("rcc.slurm.ensure_slurm"):
        cap.return_value.returncode = 0
        cap.return_value.stdout = "Submitted batch job 12345\n"
        cap.return_value.stderr = ""
        assert slurm.submit(make_profile(), "job.sh", []) == 0
        assert "Submitted batch job 12345" in capsys.readouterr().out


def test_submit_surfaces_raw_output_when_unrecognized(capsys):
    with patch("rcc.slurm.run_remote_capture") as cap, patch("rcc.slurm.ensure_slurm"):
        cap.return_value.returncode = 0
        cap.return_value.stdout = "weird output"
        cap.return_value.stderr = ""
        assert slurm.submit(make_profile(), "job.sh", []) == 0
        assert "weird output" in capsys.readouterr().out


def test_submit_passes_extra_env_and_propagates_failure(capsys):
    with patch("rcc.slurm.run_remote_capture") as cap, patch("rcc.slurm.ensure_slurm"):
        cap.return_value.returncode = 1
        cap.return_value.stdout = ""
        cap.return_value.stderr = "boom"
        assert slurm.submit(make_profile(), "job.sh", [("E", "2")]) == 1
        sent = cap.call_args.args[1]  # argv passed to run_remote_capture
        assert "--export=ALL,E=2" in sent
        assert "job.sh" in sent
        assert "boom" in capsys.readouterr().err


def test_submit_dependency_passed_through(capsys):
    with patch("rcc.slurm.run_remote_capture") as cap, patch("rcc.slurm.ensure_slurm"):
        cap.return_value.returncode = 0
        cap.return_value.stdout = "Submitted batch job 12345\n"
        cap.return_value.stderr = ""
        slurm.submit(make_profile(), "job.sh", dependency="afterok:1")
        sent = cap.call_args.args[1]  # argv passed to run_remote_capture
        assert "--dependency=afterok:1" in sent
        assert "--wait" not in sent
        assert "Submitted batch job 12345" in capsys.readouterr().out


def test_submit_wait_streams_and_propagates_exit_code():
    # --wait must stream (run_remote), not capture/parse, and return sbatch's
    # exit code verbatim (== the job's exit code).
    with (
        patch("rcc.slurm.run_remote") as run,
        patch("rcc.slurm.run_remote_capture") as cap,
        patch("rcc.slurm.ensure_slurm"),
    ):
        run.return_value = 7
        assert slurm.submit(make_profile(), "job.sh", wait=True) == 7
        sent = run.call_args.args[1]
        assert "--wait" in sent
        cap.assert_not_called()


def test_list_prints_running_job_once(capsys):
    output = "\n".join(
        [
            "cluster:",
            "\x1f".join(
                [
                    "73024",
                    "build|test",
                    "normal",
                    "RUNNING",
                    "7:59",
                    "nid[001,003]",
                    "None",
                    "1:30:00",
                    "2026-07-03T17:13:40",
                    "",
                    "a-infra",
                    "2026-07-03T17:00:00",
                    "2",
                ]
            ),
        ]
    )
    result = subprocess.CompletedProcess([], 0, output, "")
    with (
        patch("rcc.slurm.run_remote_capture", return_value=result) as cap,
        patch("rcc.slurm.ensure_slurm"),
    ):
        assert slurm.list_jobs(make_profile()) == 0
        assert cap.call_args.kwargs["script"] == slurm.squeue_script()
    assert capsys.readouterr().out.splitlines() == [
        "JobID,Name,Partition,State,Time,NodeList",
        '73024,build|test,normal,RUNNING,7:59,"nid[001,003]"',
    ]


def test_status_runs_sacct():
    with patch("rcc.slurm.run_remote") as run, patch("rcc.slurm.ensure_slurm"):
        run.return_value = 0
        slurm.status(make_profile(), "9")
        assert run.call_args.args[1] == ["sacct", "-j", "9", f"--format={slurm.SACCT_FORMAT}"]


def test_cancel_runs_scancel():
    with patch("rcc.slurm.run_remote") as run, patch("rcc.slurm.ensure_slurm"):
        run.return_value = 0
        slurm.cancel(make_profile(), "9")
        assert run.call_args.args[1] == ["scancel", "9"]


@pytest.mark.parametrize("dependency", ["afterok:42?afterany:43", ""])
def test_update_passes_dependency_to_scontrol(dependency):
    with patch("rcc.slurm.run_remote", return_value=3) as run, patch("rcc.slurm.ensure_slurm"):
        assert slurm.update(make_profile(), "9_2", dependency) == 3
        assert run.call_args.args[1] == [
            "scontrol",
            "update",
            "JobId=9_2",
            f"Dependency={dependency}",
        ]


def test_tail_does_not_detect_slurm():
    # `tail` is universal — job tail must not pay for a Slurm detection round-trip.
    with patch("rcc.slurm.run_remote") as run, patch("rcc.slurm.ensure_slurm") as det:
        run.return_value = 0
        slurm.tail(make_profile(), "9", follow=False, filename=None)
        det.assert_not_called()


def test_tail_follow_sets_tty():
    with patch("rcc.slurm.run_remote") as run:
        run.return_value = 0
        slurm.tail(make_profile(), "9", follow=True, filename=None)
        assert run.call_args.kwargs["tty"] is True
        assert run.call_args.args[1] == ["tail", "-f", "slurm-9.out"]
