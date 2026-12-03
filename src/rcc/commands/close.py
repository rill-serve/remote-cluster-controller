from __future__ import annotations

import shutil

import typer

from rcc.context import HostOpt, ProfileOpt, RemoteDirOpt, resolve_profile_cli
from rcc.ssh import mux_check, mux_exit


def close(
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Close the RCC-managed SSH ControlMaster for the profile's host."""
    if shutil.which("ssh") is None:
        typer.echo("ControlMaster not available without system ssh.", err=True)
        raise typer.Exit(code=1)
    resolved = resolve_profile_cli(profile, host, remote_dir, require_remote_dir=False)
    if mux_check(resolved):
        mux_exit(resolved)
        typer.echo(f"Closed ControlMaster for {resolved.host}.")
    else:
        typer.echo(f"No RCC-managed ControlMaster is open for {resolved.host}.")
