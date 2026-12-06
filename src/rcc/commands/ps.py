from __future__ import annotations

import json
from pathlib import Path

import typer

from rcc import overview, ui
from rcc.context import merge_cli_overrides


def ps(
    all_jobs: bool = typer.Option(
        False, "-l", "--all", help="Include finished queue/Slurm jobs (tmux ends with the session)."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit the overview as JSON."),
    profile: str | None = typer.Option(None, "--profile", help="Show only this profile."),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """What each cluster this project configures is running right now.

    One section per profile: tmux sessions from ``rcc run --detach`` plus the
    queue (``rcc q``) or Slurm jobs for that host, so a project spread over
    several hosts is checked with one command. Finished jobs (done, cancelled,
    failed) are left out unless ``-l``; a line notes how many there are. Hosts
    are probed in parallel; an unreachable one is reported in place rather than
    failing the view. ``rcc ledger`` is the history of what was launched from here.
    """
    overrides = merge_cli_overrides(profile=profile, host=host, remote_dir=remote_dir)
    result = overview.collect(
        Path.cwd(),
        profile=overrides.profile,
        host=overrides.host,
        remote_dir=overrides.remote_dir,
        all_jobs=all_jobs,
    )
    if json_output:
        typer.echo(json.dumps(overview.to_json(result), indent=2, sort_keys=True))
        return
    ui.print(overview.render_text(result))
