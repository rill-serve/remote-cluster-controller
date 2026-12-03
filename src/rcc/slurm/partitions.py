"""Partition discovery: which partitions are preemptible (job partitions).

Part of the ``rcc.slurm`` package (see its ``__init__`` for the public API).
"""

from __future__ import annotations

from dataclasses import dataclass

from rcc import ssh
from rcc.ssh import raise_for_remote
from rcc.config import Profile


# ``scontrol show partition -o`` prints one partition per line as space-separated
# Key=Value pairs. Only Slurm versions/configs with partition-level preemption
# expose PreemptMode there; when absent we report preemptible as unknown (None)
# rather than guess.
_NOT_PREEMPTIBLE_MODES = {"OFF", "NO", ""}


@dataclass(frozen=True)
class PartitionInfo:
    name: str
    default: bool
    state: str
    max_time: str
    preempt_mode: str | None  # None when scontrol does not report it
    priority_tier: int | None
    preemptible: bool | None  # from preempt_mode; None = unknown


PARTITION_COLUMNS = ("PARTITION", "DEFAULT", "STATE", "MAXTIME", "PREEMPTMODE", "TIER")


def partitions_argv(name: str | None = None) -> list[str]:
    """``scontrol show partition -o [NAME]`` — one partition per line."""
    argv = ["scontrol", "show", "partition", "-o"]
    if name:
        argv.append(name)
    return argv


def parse_partitions(output: str) -> list[PartitionInfo]:
    """Parse ``scontrol show partition -o`` into PartitionInfo rows, in order.

    Preemptible is decided from ``PreemptMode`` only (anything but OFF/NO means
    this partition's jobs may be preempted); absent -> None. ``PriorityTier``
    is kept as a hint: under ``preempt/partition_prio`` the lower tiers are the
    ones that get preempted.
    """
    rows: list[PartitionInfo] = []
    for raw in output.splitlines():
        line = raw.strip()
        if not line or "=" not in line:
            continue
        pairs: dict[str, str] = {}
        for token in line.split():
            key, sep, value = token.partition("=")
            if sep:
                pairs[key] = value
        name = pairs.get("PartitionName")
        if not name:
            continue
        mode = pairs.get("PreemptMode")
        if mode is not None:
            mode = mode.upper()
        tier_raw = pairs.get("PriorityTier")
        try:
            tier = int(tier_raw) if tier_raw is not None else None
        except ValueError:
            tier = None
        rows.append(
            PartitionInfo(
                name=name,
                default=pairs.get("Default", "").upper() == "YES",
                state=pairs.get("State", ""),
                max_time=pairs.get("MaxTime", ""),
                preempt_mode=mode,
                priority_tier=tier,
                preemptible=(mode not in _NOT_PREEMPTIBLE_MODES) if mode is not None else None,
            )
        )
    return rows


def format_partitions(rows: list[PartitionInfo]) -> str:
    """Fixed-width table; ``-`` marks a value scontrol did not report."""
    cells = [
        [
            r.name,
            "yes" if r.default else "no",
            r.state or "-",
            r.max_time or "-",
            (r.preempt_mode or "").upper() or "-",
            str(r.priority_tier) if r.priority_tier is not None else "-",
        ]
        for r in rows
    ]
    widths = [
        max([len(col)] + [len(row[i]) for row in cells]) for i, col in enumerate(PARTITION_COLUMNS)
    ]
    lines = [
        "  ".join(col.ljust(widths[i]) for i, col in enumerate(PARTITION_COLUMNS)).rstrip(),
        *("  ".join(c.ljust(widths[i]) for i, c in enumerate(row)).rstrip() for row in cells),
    ]
    return "\n".join(lines)


def partitions(profile: Profile, name: str | None = None) -> list[PartitionInfo]:
    """List partitions (optionally just ``name``) via ``scontrol show partition -o``."""
    result = ssh.run_remote_capture(profile, partitions_argv(name))
    raise_for_remote(
        profile, result, "Slurm (scontrol)", default="scontrol show partition exited non-zero"
    )
    return parse_partitions(result.stdout)
