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
import shlex
from datetime import datetime
from pathlib import Path
from typing import Any

from rcc.config import find_rcc_dir

log = logging.getLogger(__name__)

LEDGER = "ledger.jsonl"


def path(start: Path) -> Path | None:
    """The ledger for the project above ``start``, or None without a ``.rcc/``."""
    rcc_dir = find_rcc_dir(start)
    return None if rcc_dir is None else rcc_dir / LEDGER


def record(start: Path, entry: dict[str, Any]) -> Path | None:
    """Append one launch; ``time`` and ``project`` are filled in. Never raises."""
    target = path(start)
    if target is None:
        return None
    row = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "project": str(target.parent.parent),
        **entry,
    }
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
    lines.append(f"{'TIME':<19} {'PROFILE':<12} {'KIND':<7} {'REF':<22} COMMAND")
    for entry in entries:
        lines.append(
            f"{_time(entry):<19} {str(entry.get('profile') or '-'):<12} "
            f"{str(entry.get('kind') or '-'):<7} {_ref(entry):<22} {command_text(entry)}"
        )
    return "\n".join(lines)


__all__ = ["LEDGER", "command_text", "path", "read", "record", "render"]
