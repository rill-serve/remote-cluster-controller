"""The one Slurm state table (rcc.slurm_states) — normalization, derivation, invariants."""

from __future__ import annotations

import pytest

from rcc import slurm_states as states


@pytest.mark.parametrize(
    "raw, canonical",
    [
        ("COMPLETED", "COMPLETED"),
        ("completed", "COMPLETED"),
        ("CANCELLED by 1000", "CANCELLED"),
        ("RUNNING+", "RUNNING"),
        ("TIMEOUT +", "TIMEOUT"),
        ("  PREEMPTED  ", "PREEMPTED"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_state_strips_decoration(raw, canonical):
    assert states.normalize_state(raw) == canonical


def test_is_ok_only_for_completed_after_normalization():
    assert states.is_ok("COMPLETED")
    assert states.is_ok("completed")
    assert not states.is_ok("RUNNING")
    assert not states.is_ok("PREEMPTED")
    assert not states.is_ok("SOMETHING_NEW")


def test_is_preempted_is_exact_after_normalization():
    assert states.is_preempted("PREEMPTED")
    assert not states.is_preempted("PREEMPTED_SOMETHING")  # not a prefix match
    assert not states.is_preempted("COMPLETED")


def test_ok_tri_decides_only_terminal_states():
    assert states.ok_tri("COMPLETED") is True
    assert states.ok_tri("RUNNING") is None
    assert states.ok_tri("PENDING") is None
    assert states.ok_tri("UNKNOWN") is None
    # the regression this module exists for: decorated failures used to slip
    # through an exact-match set and read as "still in progress"
    assert states.ok_tri("CANCELLED by 1000") is False
    assert states.ok_tri("TIMEOUT+") is False


def test_queue_state_maps_and_falls_back_by_provenance():
    assert states.queue_state("PENDING", live=True) == "pending"
    assert states.queue_state("REQUEUED", live=True) == "pending"
    assert states.queue_state("SUSPENDED", live=True) == "running"
    assert states.queue_state("COMPLETED", live=False) == "done"
    assert states.queue_state("CANCELLED by 7", live=False) == "cancelled"
    assert states.queue_state("REVOKED", live=False) == "cancelled"
    assert states.queue_state("PREEMPTED", live=False) == "failed"
    assert states.queue_state("OUT_OF_MEMORY", live=False) == "failed"
    assert states.queue_state("BRAND_NEW", live=True) == "running"
    assert states.queue_state("BRAND_NEW", live=False) == "done"


def test_terminal_patterns_are_bash_globs_for_every_terminal_state():
    patterns = states.terminal_patterns()
    assert patterns and all(p.endswith("*") for p in patterns)
    assert "CANCELLED*" in patterns and "COMPLETED*" in patterns and "PREEMPTED*" in patterns
    assert set(patterns) == {f"{name}*" for name, info in states.TABLE.items() if info.terminal}


def test_table_invariants():
    vocab = {"pending", "running", "done", "failed", "cancelled"}
    assert all(info.queue in vocab for info in states.TABLE.values())
    # success is only ever reported for a finished job
    assert all(info.terminal for info in states.TABLE.values() if info.ok)
    # exactly one success state; it is the one job wait exits 0 for
    assert [n for n, i in states.TABLE.items() if i.ok] == ["COMPLETED"]
    # the five-way vocabulary partitions the table: queued/alive are not terminal
    for name, info in states.TABLE.items():
        assert info.terminal == (info.queue in {"done", "failed", "cancelled"}), name
    # every state in the table is already canonical (normalization is a no-op on it)
    for name in states.TABLE:
        assert states.normalize_state(name) == name
