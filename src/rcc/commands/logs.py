"""``rcc logs``: a launch's output by its job id, whichever host it went to.

Every launch — ``run --detach``, ``q add``, ``job submit`` — is recorded in the
ledger under an id minted on this machine (:func:`rcc.ledger.new_id`). This verb
resolves the id back to the profile, directory and remote reference, then hands
off to the follow that launch path already has: ``rcc logs -f k7v3q9f2`` reaches
a tmux run on one host and a Slurm job on another without remembering which verb
launched which, and ``-f`` ends when the job does.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import typer

from rcc import bg, ledger, pilot, queue, slurm_queue, ssh
from rcc.config import Profile, load_layered_config
from rcc.context import ProfileOpt, merge_cli_overrides
from rcc.errors import ConfigError, RemoteError
from rcc.slurm import DEFAULT_LOG_PATTERN, tail


def logs(
    ref: str = typer.Argument(
        ..., help="Job id (rcc ps and rcc ledger show them), a unique prefix, or 'last'."
    ),
    follow: bool = typer.Option(False, "--follow", "-f", help="Follow until the job ends."),
    profile: ProfileOpt = None,
) -> None:
    """Print (or follow) a launch's stdout+stderr by its job id."""
    overrides = merge_cli_overrides(profile=profile, host=None, remote_dir=None)
    entry = ledger.resolve(Path.cwd(), ref, profile=overrides.profile)
    target = _profile_for(entry)
    code = _tail(entry, target, follow=follow)
    if code != 0:
        raise RemoteError("tail exited non-zero", exit_code=code)


def _profile_for(entry: dict[str, Any]) -> Profile:
    """The launch's profile as configured now, pointed at the directory it used."""
    name = entry.get("profile")
    profiles = load_layered_config(Path.cwd()).profiles
    if name not in profiles:
        raise ConfigError(f"the ledger names profile {name!r}, which the config no longer defines")
    remote_dir = entry.get("remote_dir")
    if not remote_dir:
        return profiles[name]
    return dataclasses.replace(profiles[name], remote_dir=str(remote_dir))


def _tail(entry: dict[str, Any], profile: Profile, *, follow: bool) -> int:
    kind, name = entry.get("kind"), entry.get("name")
    if kind == "pilot-task":
        return pilot.logs(profile, str(entry.get("pilot")), entry.get("id"), follow=follow)
    if kind == "detach" or (kind == "queue" and _backend(entry, profile) == "ssh"):
        # The tmux and dispatcher wrappers both tee stdout+stderr into
        # .rcc-runs/<name>.log and write <name>.status when the command exits,
        # so the queue's follow ends with the run (plain `tail -f` never would).
        if not name:
            raise RemoteError("the ledger line carries no session or job name to tail")
        if not follow:
            return bg.logs(profile, name, follow=False)
        return ssh.run_remote(profile, [], script=queue.follow_script(profile, name), tty=True)
    # Slurm: the q add backend names the log after the job; job submit leaves it
    # to Slurm's default. Both need the JOBID, which a --wait job never got.
    if kind not in ("queue", "slurm"):
        raise RemoteError(f"the ledger entry has unknown kind {kind!r}")
    job_id = entry.get("id")
    if job_id is None:
        raise RemoteError(
            "this launch has no Slurm JOBID in the ledger (a --wait job streamed its output "
            "here; nothing was kept to follow)"
        )
    if kind == "queue":
        filename = (
            f"{slurm_queue.RUN_DIR}/{name}.log"
            if name
            else DEFAULT_LOG_PATTERN.format(job_id=job_id)
        )
    else:
        filename = DEFAULT_LOG_PATTERN.format(job_id=job_id)
    return _slurm_tail(profile, job_id, filename, follow=follow)


def _backend(entry: dict[str, Any], profile: Profile) -> str:
    """Lines older than the ``backend`` field resolve it as `q ps` would."""
    return str(entry.get("backend") or queue.resolve_backend(profile))


def _slurm_tail(profile: Profile, job_id: Any, filename: str, *, follow: bool) -> int:
    if not follow:
        return tail(profile, str(job_id), follow=False, filename=filename)
    # Polls sacct for the end and then waits for the log to settle: a shared
    # filesystem can lag the compute node by tens of seconds.
    return ssh.run_remote(
        profile, [], script=slurm_queue.follow_script(str(job_id), filename), tty=True
    )
