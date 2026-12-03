"""Slurm job states — the one table every module asks.

squeue and sacct decorate their states: ``CANCELLED by 1000``, ``TIMEOUT+``,
``RUNNING+``. So nothing compares states as raw text. :func:`normalize_state`
reduces them to the canonical token (leading word, upper-case, ``+`` dropped)
and the table below says, for each canonical state, whether the job is over and
whether that counts as success. rcc's ``ok``/``preempted`` flags, ``job wait``'s
exit-code contract, the queue's five-way ``pending/running/done/failed/
cancelled`` vocabulary and the bash ``case`` pattern shipped to the remote follow
script all derive from this one table — a new Slurm state is added once, here.
"""

from __future__ import annotations

from dataclasses import dataclass

COMPLETED = "COMPLETED"
PREEMPTED = "PREEMPTED"


@dataclass(frozen=True)
class StateInfo:
    terminal: bool  # the allocation is over; nothing more will run for this attempt
    ok: bool  # counts as success (rcc exit code 0, JSON ``ok: true``)
    queue: str  # rcc queue vocabulary: pending | running | done | failed | cancelled


def _queued() -> StateInfo:
    return StateInfo(False, False, "pending")


def _alive() -> StateInfo:
    return StateInfo(False, False, "running")


def _over(queue: str, *, ok: bool = False) -> StateInfo:
    return StateInfo(True, ok, queue)


# One row per canonical state (what normalize_state() yields). Spelled out
# rather than generated so a grep for a state lands here.
TABLE: dict[str, StateInfo] = {
    # still queued or alive: neither ok nor over
    "PENDING": _queued(),
    "REQUEUED": _queued(),
    "REQUEUE_HOLD": _queued(),
    "RUNNING": _alive(),
    "COMPLETING": _alive(),
    "CONFIGURING": _alive(),
    "RESIZING": _alive(),
    "SUSPENDED": _alive(),
    # over
    "COMPLETED": _over("done", ok=True),
    "CANCELLED": _over("cancelled"),
    "REVOKED": _over("cancelled"),
    "FAILED": _over("failed"),
    "BOOT_FAIL": _over("failed"),
    "DEADLINE": _over("failed"),
    "NODE_FAIL": _over("failed"),
    "OUT_OF_MEMORY": _over("failed"),
    "PREEMPTED": _over("failed"),
    "TIMEOUT": _over("failed"),
    "SPECIAL_EXIT": _over("failed"),
}


def normalize_state(state: str | None) -> str:
    """``"CANCELLED by 1000"`` -> ``"CANCELLED"``, ``"RUNNING+"`` -> ``"RUNNING"``; ``""`` if empty."""
    if not state:
        return ""
    return state.strip().upper().split(" ", 1)[0].rstrip("+")


def lookup(state: str | None) -> StateInfo | None:
    """The table row for a (possibly decorated) state, or None if unknown."""
    return TABLE.get(normalize_state(state))


def is_ok(state: str | None) -> bool:
    """True only for COMPLETED (after normalization). Unknown/in-progress -> False."""
    info = lookup(state)
    return info is not None and info.ok


def is_preempted(state: str | None) -> bool:
    return normalize_state(state) == PREEMPTED


def is_terminal(state: str | None) -> bool:
    info = lookup(state)
    return info is not None and info.terminal


def ok_tri(state: str | None) -> bool | None:
    """``job list --json``'s ``ok``: True/False once the outcome is decided, None while
    the job is in progress or the state is unknown."""
    info = lookup(state)
    if info is None or not info.terminal:
        return None
    return info.ok


def queue_state(state: str | None, *, live: bool) -> str:
    """The queue's five-way state; unknown states fall back by where the row came
    from (a squeue row is live, a sacct row is history)."""
    info = lookup(state)
    if info is not None:
        return info.queue
    return "running" if live else "done"


def terminal_patterns() -> tuple[str, ...]:
    """Terminal states as bash ``case`` globs for the remote follow script.

    Every pattern carries a ``*`` so ``CANCELLED by 1000`` matches ``CANCELLED*``
    just like a bare ``CANCELLED`` does.
    """
    return tuple(f"{name}*" for name, info in TABLE.items() if info.terminal)
