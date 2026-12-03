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


def test_submit_passes_preemptible_options(fake_remote):
    fake_remote.reply(stdout="Submitted batch job 1\n")
    assert slurm.submit(make_profile(), "job.sh", partition="preempt", requeue=True) == 0
    assert "--partition=preempt" in fake_remote.argv() and "--requeue" in fake_remote.argv()


def test_submit_result_exposes_job_id(fake_remote, capsys):
    fake_remote.reply(stdout="Submitted batch job 524614\n")
    result = slurm.submit_result(make_profile(), "job.sh", [])
    assert result == slurm.SubmitResult(exit_code=0, job_id="524614")
    assert "Submitted batch job 524614" in capsys.readouterr().out


def test_submit_result_failure_has_no_job_id(fake_remote, capsys):
    fake_remote.reply(stderr="sbatch: error: bad partition\n", code=1)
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


def _cp_each(*outs: str) -> list[subprocess.CompletedProcess]:
    return [subprocess.CompletedProcess([], 0, out, "") for out in outs]


def sbatch_calls(fake) -> int:
    return sum(1 for c in fake.calls if c.argv[:1] == ["sbatch"])


SQUEUE_OUTPUT = "\n".join(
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


def test_submit_with_retry_resubmits_after_preemption(fake_remote, capsys):
    # attempt 1: RUNNING -> gone -> PREEMPTED; attempt 2: gone -> COMPLETED
    fake_remote.replies(
        *_cp_each(
            "Submitted batch job 1\n",
            "RUNNING\n",
            "",
            "PREEMPTED|0:15|Priority\n",
            "Submitted batch job 2\n",
            "",
            "COMPLETED|0:0|None\n",
        )
    )
    with patch("time.sleep") as sleep:
        code = slurm.submit_with_retry(
            make_profile(), "job.sh", [], retry_preempted=2, backoff=7, partition="preempt"
        )
    assert code == 0
    assert sbatch_calls(fake_remote) == 2
    assert sleep.call_args.args[0] == 7
    out, err = capsys.readouterr()
    assert out.count("Submitted batch job") == 2  # one JOBID line per attempt
    assert (
        "job 1 was preempted (Reason=Priority) and not requeued; resubmitting (attempt 2 of 3) in 7s"
        in err
    )
    # the sbatch options are forwarded on every attempt
    assert all(
        "--partition=preempt" in c.argv for c in fake_remote.calls if c.argv[:1] == ["sbatch"]
    )


def test_submit_with_retry_exhausted_returns_preempted_code(fake_remote, capsys):
    fake_remote.replies(
        *_cp_each(
            "Submitted batch job 1\n",
            "",
            "PREEMPTED|0:9|Priority\n",
            "Submitted batch job 2\n",
            "",
            "PREEMPTED|0:9|Priority\n",
        )
    )
    with patch("time.sleep"):
        code = slurm.submit_with_retry(make_profile(), "job.sh", [], retry_preempted=1, backoff=0)
    assert code == slurm.PREEMPTED_EXIT_CODE
    assert sbatch_calls(fake_remote) == 2  # 1 + 1 retry, not more
    err = capsys.readouterr().err
    # exactly one resubmit was promised (after job 1); job 2's preemption is
    # left to the CLI's "after N retries" message, not a retry we don't make
    assert (
        err.count("resubmitting") == 1
        and "job 1 was preempted" in err
        and "(attempt 2 of 2)" in err
    )


def test_submit_with_retry_stops_on_real_failure(fake_remote):
    fake_remote.replies(*_cp_each("Submitted batch job 1\n", "", "FAILED|3:0|None\n"))
    with patch("time.sleep") as sleep:
        code = slurm.submit_with_retry(make_profile(), "job.sh", [], retry_preempted=3)
    assert code == 3
    assert sbatch_calls(fake_remote) == 1
    sleep.assert_not_called()


def test_submit_with_retry_sbatch_failure_is_returned_verbatim(fake_remote):
    fake_remote.reply(stderr="sbatch: error\n", code=1)
    with patch("time.sleep") as sleep:
        code = slurm.submit_with_retry(make_profile(), "job.sh", [], retry_preempted=3)
    assert code == 1
    sleep.assert_not_called()


def test_submit_with_retry_zero_is_plain_submit_and_wait(fake_remote):
    fake_remote.replies(*_cp_each("Submitted batch job 1\n", "", "PREEMPTED|0:15|Priority\n"))
    with patch("time.sleep") as sleep:
        assert slurm.submit_with_retry(make_profile(), "job.sh", []) == slurm.PREEMPTED_EXIT_CODE
    assert sbatch_calls(fake_remote) == 1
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


def test_partitions_lists_or_filters(fake_remote):
    # scontrol filters server-side; rcc just appends the name and parses what comes back.
    fake_remote.reply(stdout=SCONTROL_PARTITIONS.splitlines()[1] + "\n")
    rows = slurm.partitions(make_profile(), "preempt")
    assert [r.name for r in rows] == ["preempt"]
    assert fake_remote.argv() == ["scontrol", "show", "partition", "-o", "preempt"]


def test_partitions_scontrol_error_raises(fake_remote):
    fake_remote.reply(stderr="Invalid partition name specified\n", code=1)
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


def test_ensure_slurm_ok(fake_remote):
    slurm.ensure_slurm(make_profile())  # default reply is exit 0: no raise
    assert fake_remote.argv() == ["command", "-v", "sbatch"]


def test_ensure_slurm_raises_when_missing(fake_remote):
    fake_remote.reply(code=1)  # `command -v` exits 1 silently when sbatch is absent
    with pytest.raises(RemoteError) as ei:
        slurm.ensure_slurm(make_profile(host="gpu-cluster"))
    assert ei.value.exit_code == 127
    assert "gpu-cluster" in str(ei.value)


def test_submit_prints_jobid(fake_remote, capsys):
    fake_remote.reply(stdout="Submitted batch job 12345\n")
    assert slurm.submit(make_profile(), "job.sh", []) == 0
    assert "Submitted batch job 12345" in capsys.readouterr().out


def test_submit_surfaces_raw_output_when_unrecognized(fake_remote, capsys):
    fake_remote.reply(stdout="weird output")
    assert slurm.submit(make_profile(), "job.sh", []) == 0
    assert "weird output" in capsys.readouterr().out


def test_submit_passes_extra_env_and_propagates_failure(fake_remote, capsys):
    fake_remote.reply(stderr="boom", code=1)
    assert slurm.submit(make_profile(), "job.sh", [("E", "2")]) == 1
    assert "--export=ALL,E=2" in fake_remote.argv() and "job.sh" in fake_remote.argv()
    assert "boom" in capsys.readouterr().err


def test_submit_dependency_passed_through(fake_remote, capsys):
    fake_remote.reply(stdout="Submitted batch job 12345\n")
    slurm.submit(make_profile(), "job.sh", dependency="afterok:1")
    assert "--dependency=afterok:1" in fake_remote.argv() and "--wait" not in fake_remote.argv()
    assert "Submitted batch job 12345" in capsys.readouterr().out


def test_submit_wait_streams_and_propagates_exit_code(fake_remote):
    # --wait must stream (run_remote), not capture/parse, and return sbatch's
    # exit code verbatim (== the job's exit code).
    fake_remote.reply(code=7)
    assert slurm.submit(make_profile(), "job.sh", wait=True) == 7
    assert "--wait" in fake_remote.argv()


def test_list_prints_running_job_once(fake_remote, capsys):
    fake_remote.reply(stdout=SQUEUE_OUTPUT)
    assert slurm.list_jobs(make_profile()) == 0
    assert fake_remote.last.script == slurm.squeue_script()
    assert capsys.readouterr().out.splitlines() == [
        "JobID,Name,Partition,State,Time,NodeList",
        '73024,build|test,normal,RUNNING,7:59,"nid[001,003]"',
    ]


def test_status_runs_sacct(fake_remote):
    assert slurm.status(make_profile(), "9") == 0
    assert fake_remote.argv() == ["sacct", "-j", "9", f"--format={slurm.SACCT_FORMAT}"]


def test_cancel_runs_scancel(fake_remote):
    assert slurm.cancel(make_profile(), "9") == 0
    assert fake_remote.argv() == ["scancel", "9"]


@pytest.mark.parametrize("dependency", ["afterok:42?afterany:43", ""])
def test_update_passes_dependency_to_scontrol(fake_remote, dependency):
    fake_remote.reply(code=3)
    assert slurm.update(make_profile(), "9_2", dependency) == 3
    assert fake_remote.argv() == ["scontrol", "update", "JobId=9_2", f"Dependency={dependency}"]


def test_tail_does_not_detect_slurm(fake_remote):
    # `tail` is universal: exactly one remote call, the tail itself -- no probe.
    assert slurm.tail(make_profile(), "9", follow=False, filename=None) == 0
    assert len(fake_remote) == 1 and fake_remote.argv()[0] == "tail"


def test_tail_follow_sets_tty(fake_remote):
    assert slurm.tail(make_profile(), "9", follow=True, filename=None) == 0
    assert fake_remote.last.tty is True
    assert fake_remote.argv() == ["tail", "-f", "slurm-9.out"]
