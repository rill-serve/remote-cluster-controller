"""``rcc ps``: what every cluster a project configures is running, in one view.

A project's ``.rcc/config.toml`` may name several hosts — a Slurm login node, a
GPU box driven through the built-in queue, another one with tmux runs. Checking
each meant one ``rcc bg ps`` / ``rcc q ps --profile X`` / ``rcc job list
--profile X`` per host, and remembering which profile was which. This module
gathers it: for every profile the project defines, the tmux sessions (``rcc run
--detach``) plus the queue (``rcc q``, whichever backend the host resolves to).

Profiles are probed concurrently; an unreachable host is reported in place
instead of failing the whole view. :mod:`rcc.ledger` is the local counterpart
(what was launched from here, and when).
"""

from __future__ import annotations

import dataclasses
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.text import Text

from rcc import bg, ledger, pilot, queue, slurm_queue, ui
from rcc.config import (
    Profile,
    find_rcc_dir,
    load_layered_config,
    project_profile_names,
    resolve_profile,
)
from rcc.context import merge_cli_overrides
from rcc.errors import RemoteError
from rcc.ssh import mux_check

MAX_WORKERS = 8


@dataclass
class ProfileStatus:
    """One profile's live state — or why it could not be read (``errors``)."""

    profile: str
    host: str
    remote_dir: str
    ssh_open: bool = False
    backend: str | None = None
    sessions: list[bg.SessionInfo] = field(default_factory=list)
    jobs: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    # Finished jobs ``-l`` would add (dispatcher hosts only; Slurm's history is
    # sacct's and is not counted), so the view can say what it left out.
    finished: int = 0
    # Pilot spools on a Slurm host (``rcc pilot list``): live ones, or all with -l.
    pilots: list[dict[str, Any]] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.sessions or self.jobs or self.errors or self.pilots)


@dataclass
class Overview:
    project: Path
    default: str | None
    profiles: list[ProfileStatus]
    all_jobs: bool = False
    # Job ids from the project's ledger, joined onto the rows at render time
    # so `rcc ps` shows the id `rcc logs` takes. None when there is no ledger.
    tokens: ledger.Tokens | None = None


# --------------------------------- scope ----------------------------------- #


def targets(
    start: Path,
    *,
    profile: str | None = None,
    host: str | None = None,
    remote_dir: str | None = None,
) -> tuple[str | None, dict[str, Profile]]:
    """Which profiles to show, with the project's default.

    Any ``--profile``/``--host``/``--remote-dir`` narrows to that one profile,
    resolved with the overrides like every other verb. Otherwise it is every
    profile the project's own config names (user-level profiles it never
    mentions are not its hosts) — or, with just a user config, all of them.
    """
    overrides = merge_cli_overrides(profile=profile, host=host, remote_dir=remote_dir)
    cfg = load_layered_config(start)
    if overrides.profile or overrides.host or overrides.remote_dir:
        resolved = resolve_profile(
            start,
            profile_name=overrides.profile,
            host_override=overrides.host,
            remote_dir_override=overrides.remote_dir,
            require_remote_dir=False,
        )
        return cfg.default, {overrides.profile or cfg.default or "(resolved)": resolved}
    names = project_profile_names(start)
    selected = {
        name: dataclasses.replace(p, remote_dir=p.remote_dir or ".")
        for name, p in cfg.profiles.items()
        if names is None or name in names
    }
    return cfg.default, selected


# --------------------------------- probe ----------------------------------- #


def probe(name: str, profile: Profile, *, all_jobs: bool = False) -> ProfileStatus:
    """Read one profile's live state. Never raises; failures land in ``errors``.

    The queue is read first because its transport checks the SSH result: an
    unreachable host (255) is reported at once instead of waiting on a second
    timeout for tmux. Any other queue failure (no python3, no sbatch) keeps
    going — the tmux rows are still worth showing.
    """
    status = ProfileStatus(profile=name, host=profile.host, remote_dir=profile.remote_dir)
    try:
        status.ssh_open = mux_check(profile, include_user=True)
        status.backend = queue.resolve_backend(profile, profile.queue_backend)
        target = queue if status.backend == "ssh" else slurm_queue
        payload = target.ps(profile, all=all_jobs)
        status.jobs = list(payload.get("jobs") or [])
        status.finished = int(payload.get("finished") or 0)
        if status.backend == "slurm":
            status.pilots = _pilots(profile, all_jobs=all_jobs, errors=status.errors)
    except RemoteError as exc:
        status.errors.append(str(exc))
        if exc.exit_code == 255:
            return status
    except Exception as exc:  # one odd profile must not sink the whole overview
        status.errors.append(f"{type(exc).__name__}: {exc}")
    try:
        status.sessions = bg.list_sessions(profile)
    except Exception as exc:
        status.errors.append(f"tmux: {exc}")
    return status


def _pilots(profile: Profile, *, all_jobs: bool, errors: list[str]) -> list[dict[str, Any]]:
    """The host's pilot spools: those with a live dispatcher or unfinished tasks."""
    try:
        found = pilot.call(profile, "list", {"name": ""}).get("pilots") or []
    except RemoteError as exc:
        errors.append(f"pilot: {exc}")
        return []
    live = [
        item
        for item in found
        if ((item.get("heartbeat") or {}).get("alive"))
        or any(state in ("pending", "running") for state in item.get("counts") or {})
    ]
    return found if all_jobs else live


def _pilot_lines(item: dict[str, Any]) -> list[Text]:
    beat = item.get("heartbeat") or {}
    counts = item.get("counts") or {}
    if beat.get("alive"):
        where = f"job {beat.get('job')} alive  until {beat.get('deadline_iso')}"
    else:
        where = "no live dispatcher"
    head = Text("  pilot", style="dim") + Text(f"  {item.get('name')}  {where}  ")
    head.append(", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "no tasks", style="dim")
    lines = [head]
    if beat.get("alive"):
        for row in pilot.occupancy_lines(beat):
            lines.append(Text(f"    {row}", style="red" if "  bad  " in row else ""))
    return lines


def collect(
    start: Path,
    *,
    profile: str | None = None,
    host: str | None = None,
    remote_dir: str | None = None,
    all_jobs: bool = False,
) -> Overview:
    """Probe every selected profile concurrently; results keep config order."""
    default, selected = targets(start, profile=profile, host=host, remote_dir=remote_dir)
    rcc_dir = find_rcc_dir(start)
    project = rcc_dir.parent if rcc_dir is not None else start
    if not selected:
        return Overview(project=project, default=default, profiles=[])
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(selected))) as pool:
        futures = [pool.submit(probe, n, p, all_jobs=all_jobs) for n, p in selected.items()]
        profiles = [future.result() for future in futures]
    ledger_path = ledger.path(start)
    tokens = ledger.index(ledger.read(ledger_path)) if ledger_path is not None else None
    return Overview(
        project=project, default=default, profiles=profiles, all_jobs=all_jobs, tokens=tokens
    )


# -------------------------------- render ----------------------------------- #


SSH_COL, QUEUE_COL = 10, 11  # "ssh closed", "queue slurm": the widest each cell gets


def _header(status: ProfileStatus, default: str | None, *, chip_width: int) -> Text:
    """One line per cluster: its chip, whether it answers, which queue, where.

    Fixed-width cells keep the columns lined up across sections; ``(default)``
    goes last so it does not push them out of line for one cluster only.
    """
    text = ui.chip(status.host, status.profile, width=chip_width)
    text.append("  ")
    ssh = "ssh open" if status.ssh_open else "ssh closed"
    text.append(ssh, style="green" if status.ssh_open else "red")
    text.append(" " * (SSH_COL - len(ssh)))  # the padding stays outside the colored span
    text.append("  ")
    text.append((f"queue {status.backend}" if status.backend else "").ljust(QUEUE_COL))
    text.append(f"  {status.host}:{status.remote_dir}")
    if status.profile == default:
        text.append("  (default)", style="dim")
    return text


def render_text(overview: Overview) -> Text:
    """The view as styled text for a terminal (see :mod:`rcc.ui`)."""
    out = Text()

    def line(part: Text | str = "") -> None:
        if out.plain:
            out.append("\n")
        if isinstance(part, Text):
            out.append_text(part)
        else:
            out.append(part)

    line(str(overview.project))
    if not overview.profiles:
        line("no profiles configured")
    tokens = overview.tokens
    chip_width = max((len(status.profile) for status in overview.profiles), default=0)
    for status in overview.profiles:
        line()
        line(_header(status, overview.default, chip_width=chip_width))
        for error in status.errors:
            line(Text(f"  ! {error}", style="red"))
        for s in status.sessions:
            job = f"  job {tokens.for_session(status.profile, s.name)}" if tokens else ""
            line(
                Text("  tmux", style="dim")
                + Text(f"   {s.name:<26} created {s.created}  attached {s.attached}{job}")
            )
        job_ids = (
            [tokens.for_job(status.profile, row.get("id")) for row in status.jobs]
            if tokens
            else None
        )
        for row_line in queue.job_table(status.jobs, tokens=job_ids):
            line(Text("  ") + row_line)
        for item in status.pilots:
            for pilot_line in _pilot_lines(item):
                line(pilot_line)
        if status.empty:
            line(Text("  nothing running", style="dim"))
        # Finished rows are in the table with -l; otherwise say how many went
        # unlisted, so "idle" and "idle but with history" look different.
        if status.finished and not overview.all_jobs:
            line(Text(f"  {status.finished} finished (rcc ps -l)", style="dim"))
    out.rstrip()  # Text.rstrip is in place
    return out


def render(overview: Overview) -> str:
    """The view as plain text: what a terminal shows without the styling."""
    return render_text(overview).plain


def to_json(overview: Overview) -> dict[str, Any]:
    return {
        "project": str(overview.project),
        "default": overview.default,
        "profiles": [dataclasses.asdict(status) for status in overview.profiles],
    }


__all__ = [
    "Overview",
    "ProfileStatus",
    "collect",
    "probe",
    "render",
    "render_text",
    "targets",
    "to_json",
]
