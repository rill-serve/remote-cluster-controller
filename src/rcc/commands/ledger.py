from __future__ import annotations

import json
from pathlib import Path

import typer

from rcc import ledger, pilot
from rcc.context import resolve_profile_cli
from rcc.errors import ConfigError


def show(
    tail: int = typer.Option(0, "--tail", "-n", min=0, help="Only the last N entries (0 = all)."),
    json_output: bool = typer.Option(False, "--json", help="Emit the entries as a JSON array."),
    profile: str | None = typer.Option(None, "--profile", help="Only this profile's entries."),
    pilot_name: str | None = typer.Option(
        None,
        "--pilot",
        metavar="NAME",
        help="Instead: every attempt pilot NAME ran (read from its spool on the cluster).",
    ),
) -> None:
    """Show what this project launched where (the local record in .rcc/ledger.jsonl).

    Every ``run --detach``, ``q add`` and ``job submit`` appends one line:
    time, profile, host, name or job id, command. ``rcc ps`` is the live view
    of the hosts; this is the history of what went out from this directory.
    """
    if pilot_name is not None:
        rows = pilot.attempts(resolve_profile_cli(profile, None, None), pilot_name)
        if tail:
            rows = rows[-tail:]
        if json_output:
            typer.echo(json.dumps(rows, indent=2))
            return
        typer.echo(f"pilot {pilot_name}: {len(rows)} attempt(s)")
        for line in pilot.attempt_table(rows):
            typer.echo(line)
        return
    path = ledger.path(Path.cwd())
    if path is None:
        raise ConfigError(f"no .rcc/ found in {Path.cwd()} or above (run 'rcc init')")
    entries = ledger.read(path)
    if profile is not None:
        entries = [entry for entry in entries if entry.get("profile") == profile]
    if tail:
        entries = entries[-tail:]
    if json_output:
        typer.echo(json.dumps(entries, indent=2))
        return
    typer.echo(ledger.render(entries, path=path))
