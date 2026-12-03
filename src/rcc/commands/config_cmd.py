from __future__ import annotations

import json

import typer

from rcc.config import get_field, profile_to_dict, render_profile
from rcc.context import HostOpt, ProfileOpt, RemoteDirOpt, resolve_profile_cli


def config(
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit the resolved profile as JSON (stable, machine-readable).",
    ),
    get: str | None = typer.Option(
        None,
        "--get",
        metavar="KEY",
        help="Print a single field (e.g. host, remote_dir, env.NAME, tunnel.remote_port, "
        "docker.image, slurm.partition).",
    ),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Print the resolved profile after CLI overrides.

    By default prints ``key = value`` lines. ``--json`` emits a stable JSON
    object; ``--get KEY`` prints a single value (no quoting), so wrappers can
    stop parsing free text (issue #2 P2 / issue #3 #5).
    """
    resolved = resolve_profile_cli(profile, host, remote_dir, require_remote_dir=False)
    if get is not None:
        typer.echo(get_field(resolved, get))
        return
    if json_output:
        typer.echo(json.dumps(profile_to_dict(resolved), indent=2, sort_keys=True))
        return
    typer.echo(render_profile(resolved))
