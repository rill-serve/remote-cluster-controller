"""Local record of what a project launched where (``.rcc/ledger.jsonl``).

The remote side of a launch knows a host, a directory and a name; only the
laptop knows *which project* ``rcc run --detach`` / ``q add`` / ``job submit``
ran from. Each of those appends one JSON line here — profile, host, name or
job id, the command, the time — so ``rcc ledger`` can answer "what did I start
from this project, and where" days later, when the tmux session is gone and the
queue has been cleared. ``rcc ps`` is the live counterpart.

Best-effort by design: by the time the line is written the task is already
running remotely, so a failed write is logged, never raised.
"""

from __future__ import annotations

import json
import logging
import secrets
import shlex
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from rcc.config import find_rcc_dir
from rcc.errors import ConfigError, UsageError

log = logging.getLogger(__name__)

LEDGER = "ledger.jsonl"

# Crockford base32, lowercase: no i/l/o/u, so an id read off `rcc ps` can be
# typed back without guessing between look-alikes.
_ID_ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"
ID_LENGTH = 8


def new_id() -> str:
    """A job id that is unique across every cluster the project uses.

    Eight random base32 characters (40 bits), minted on the laptop at launch
    time — the one place that sees every launch, whatever host or scheduler
    it goes to. Random rather than per-host, so the same scheme covers a
    dispatcher's counter and Slurm's JOBIDs alike; at this length a collision
    needs on the order of a million launches to become likely.
    """
    return "".join(secrets.choice(_ID_ALPHABET) for _ in range(ID_LENGTH))


def path(start: Path) -> Path | None:
    """The ledger for the project above ``start``, or None without a ``.rcc/``."""
    rcc_dir = find_rcc_dir(start)
    return None if rcc_dir is None else rcc_dir / LEDGER


def record(start: Path, entry: dict[str, Any]) -> Path | None:
    """Append one launch; ``time``, ``project`` and the job ``id`` are filled in.

    A caller that mints the id itself (:func:`new_id`) passes it as ``job`` so
    it can print it; ``--retry-on-preempt`` reuses one for all its attempts.
    Never raises.
    """
    target = path(start)
    if target is None:
        return None
    row = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "project": str(target.parent.parent),
        **entry,
    }
    if not row.get("job"):
        row["job"] = new_id()
    try:
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    except OSError as exc:
        log.warning("could not append to %s: %s", target, exc)
    return target


def read(path: Path) -> list[dict[str, Any]]:
    """Parse the ledger, skipping blank or damaged lines."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    entries: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            entries.append(row)
    return entries


def resolve(start: Path, ref: str, *, profile: str | None = None) -> dict[str, Any]:
    """The entry a job id refers to: the id, a unique prefix of it, or ``last``.

    With ``profile`` only that profile's launches qualify. ``--retry-on-preempt"
    records one line per attempt under one id; the newest attempt is the one
    to follow, so the last line wins.
    """
    target = path(start)
    if target is None:
        raise ConfigError(f"no .rcc/ found in {start} or above (run 'rcc init')")
    entries = read(target)
    if profile is not None:
        entries = [entry for entry in entries if entry.get("profile") == profile]
    if not entries:
        scope = " for profile " + repr(profile) if profile is not None else ""
        raise UsageError(f"no launches recorded yet{scope} (rcc ledger)")
    text = ref.strip().lower()
    if text == "last":
        return entries[-1]
    exact = [entry for entry in entries if entry.get("job") == text]
    if exact:
        return exact[-1]
    prefixed = sorted(
        {entry["job"] for entry in entries if str(entry.get("job") or "").startswith(text)}
    )
    if len(prefixed) == 1:
        return [entry for entry in entries if entry.get("job") == prefixed[0]][-1]
    if prefixed:
        raise UsageError(f"job id {ref!r} is ambiguous: {', '.join(prefixed)}")
    raise UsageError(f"no launch with job id {ref!r} in {target} (rcc ledger lists them)")


@dataclass
class Tokens:
    """Job ids indexed by what a ``rcc ps`` row knows about a launch.

    Queue and Slurm launches match on ``(profile, id)`` — a dispatcher's ids
    and Slurm's JOBIDs are unique per host — detached runs on ``(profile,
    name)``. Later lines win, so a name that was re-run shows its newest id.
    """

    by_id: dict[tuple[str, str], str] = field(default_factory=dict)
    by_name: dict[tuple[str, str], str] = field(default_factory=dict)

    def for_job(self, profile: str, job_id: Any) -> str | None:
        return self.by_id.get((profile, str(job_id)))

    def for_session(self, profile: str, name: str) -> str | None:
        return self.by_name.get((profile, name))


def index(entries: list[dict[str, Any]]) -> Tokens:
    """Build the lookup ``rcc ps`` joins its rows against."""
    tokens = Tokens()
    for entry in entries:
        token, profile = entry.get("job"), str(entry.get("profile"))
        if not token:
            continue
        if entry.get("id") is not None:
            tokens.by_id[(profile, str(entry["id"]))] = str(token)
        if entry.get("name"):
            tokens.by_name[(profile, str(entry["name"]))] = str(token)
    return tokens


# -------------------------------- render ----------------------------------- #


def command_text(entry: dict[str, Any]) -> str:
    """The launched command on one line: argv shell-joined, snippets verbatim."""
    command = entry.get("command")
    if isinstance(command, list):
        return " ".join(shlex.quote(str(token)) for token in command)
    return "" if command is None else str(command)


def _time(entry: dict[str, Any]) -> str:
    return str(entry.get("time") or "")[:19].replace("T", " ")


def _ref(entry: dict[str, Any]) -> str:
    parts = [str(entry[key]) for key in ("id", "name") if entry.get(key) is not None]
    return " ".join(parts) or "-"


def render(entries: list[dict[str, Any]], *, path: Path) -> str:
    if not entries:
        return f"{path}: no launches recorded yet"
    noun = "entry" if len(entries) == 1 else "entries"
    lines = [f"{path} — {len(entries)} {noun}", ""]
    lines.append(f"{'TIME':<19} {'PROFILE':<12} {'KIND':<7} {'JOB':<10} {'REF':<22} COMMAND")
    for entry in entries:
        lines.append(
            f"{_time(entry):<19} {str(entry.get('profile') or '-'):<12} "
            f"{str(entry.get('kind') or '-'):<7} {str(entry.get('job') or '-'):<10} "
            f"{_ref(entry):<22} {command_text(entry)}"
        )
    return "\n".join(lines)


__all__ = [
    "LEDGER",
    "ID_LENGTH",
    "Tokens",
    "command_text",
    "index",
    "new_id",
    "path",
    "read",
    "record",
    "render",
    "resolve",
]
