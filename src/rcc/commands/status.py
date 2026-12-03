from __future__ import annotations

import json
import shutil

import typer

from rcc.context import HostOpt, ProfileOpt, RemoteDirOpt, resolve_profile_cli
from rcc.ssh import mux_check


def status(
    json_output: bool = typer.Option(
        False, "--json", help="Emit {controlmaster_open, host} as JSON."
    ),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Report whether the SSH ControlMaster connection is open."""
    if shutil.which("ssh") is None:
        typer.echo("ControlMaster not available without system ssh.", err=True)
        raise typer.Exit(code=1)
    resolved = resolve_profile_cli(profile, host, remote_dir, require_remote_dir=False)
    open_ = mux_check(resolved, include_user=True)
    if json_output:
        typer.echo(json.dumps({"controlmaster_open": open_, "host": resolved.host}))
        return
    if open_:
        typer.echo(f"ControlMaster open for {resolved.host}.")
    else:
        typer.echo(f"ControlMaster not open for {resolved.host}.")
        raise typer.Exit(code=1)
