from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer

from rcc.config import Profile, resolve_profile


@dataclass(frozen=True)
class CliOverrides:
    profile: str | None = None
    host: str | None = None
    remote_dir: str | None = None


_overrides: ContextVar[CliOverrides] = ContextVar("rcc_cli_overrides", default=CliOverrides())

# Verbose flag (issue #6): the root -v/--verbose toggle. Default transfers are
# quiet (one summary line); verbose streams everything rsync prints.
_verbose: ContextVar[bool] = ContextVar("rcc_verbose", default=False)


def set_cli_overrides(overrides: CliOverrides) -> None:
    _overrides.set(overrides)


def set_verbose(value: bool) -> None:
    _verbose.set(value)


def is_verbose() -> bool:
    return _verbose.get()


def merge_cli_overrides(
    *,
    profile: str | None,
    host: str | None,
    remote_dir: str | None,
) -> CliOverrides:
    global_overrides = _overrides.get()
    return CliOverrides(
        profile=profile or global_overrides.profile,
        host=host or global_overrides.host,
        remote_dir=remote_dir or global_overrides.remote_dir,
    )


# The three profile-selection flags every remote-touching command takes, declared
# once. Root-level ``rcc --profile x <verb>`` flags (see cli._root) and the
# per-verb flags mean the same thing; merge_cli_overrides() lets either win.
ProfileOpt = Annotated[
    str | None,
    typer.Option("--profile", help="Profile to use (default: the config's `default`)."),
]
HostOpt = Annotated[
    str | None, typer.Option("--host", help="Override the profile's host (ssh alias or user@host).")
]
RemoteDirOpt = Annotated[
    str | None, typer.Option("--remote-dir", help="Override the profile's remote_dir.")
]


def resolve_profile_cli(
    profile: str | None,
    host: str | None,
    remote_dir: str | None,
    *,
    require_remote_dir: bool = True,
    start: Path | None = None,
) -> Profile:
    """The one way a command turns its --profile/--host/--remote-dir into a Profile.

    ``require_remote_dir``: False for verbs that never touch remote_dir (status,
    tunnel, gpus, config, job list/status/...); True for everything that does.
    ``start``: where to look for a project .rcc/ (default: the cwd).
    """
    overrides = merge_cli_overrides(profile=profile, host=host, remote_dir=remote_dir)
    return resolve_profile(
        start or Path.cwd(),
        profile_name=overrides.profile,
        host_override=overrides.host,
        remote_dir_override=overrides.remote_dir,
        require_remote_dir=require_remote_dir,
    )
