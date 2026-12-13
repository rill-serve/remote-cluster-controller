"""``rcc pilot``: start, inspect and stop pilot jobs (see :mod:`rcc.pilot`)."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from rcc import ledger, pilot
from rcc.config import resolve_profile_name
from rcc.context import HostOpt, ProfileOpt, RemoteDirOpt, merge_cli_overrides, resolve_profile_cli

NameOpt = typer.Option(
    pilot.DEFAULT_NAME, "--name", "-n", help="Pilot name (one pilot per profile+name)."
)


def start(
    name: str = NameOpt,
    nodes: int | None = typer.Option(None, "--nodes", "-N", min=1, help="Nodes in the allocation."),
    time_limit: str | None = typer.Option(None, "--time", "-t", help="Walltime, e.g. 4:00:00."),
    partition: str | None = typer.Option(None, "--partition", "-p"),
    account: str | None = typer.Option(None, "--account", "-A"),
    requeue: bool | None = typer.Option(
        None, "--requeue/--no-requeue", help="Let Slurm requeue the pilot after preemption."
    ),
    gpus_per_node: int | None = typer.Option(
        None, "--gpus-per-node", min=0, help="GPUs per node to schedule (default: detected)."
    ),
    idle_timeout: int | None = typer.Option(
        None, "--idle-timeout", min=0, help="Seconds with nothing to run before the pilot exits."
    ),
    resubmit: bool | None = typer.Option(
        None, "--resubmit/--no-resubmit", help="Queue the next pilot on exit while tasks remain."
    ),
    force: bool = typer.Option(False, "--force", help="Submit even past the profile's job limits."),
    wait: bool = typer.Option(
        False, "--wait", "-W", help="Block until the pilot is RUNNING; print its nodes."
    ),
    timeout: float | None = typer.Option(
        None, "--timeout", metavar="SECONDS", help="With --wait: give up after SECONDS (exit 124)."
    ),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Submit a pilot: one allocation whose dispatcher runs queued tasks back to back."""
    resolved = resolve_profile_cli(profile, host, remote_dir)
    spec = pilot.spec_for(
        resolved,
        nodes=nodes,
        time=time_limit,
        partition=partition,
        account=account,
        requeue=requeue,
        gpus_per_node=gpus_per_node,
        idle_timeout=idle_timeout,
        resubmit=resubmit,
    )
    result = pilot.start(resolved, spec, name, force=force)
    for warning in result.warnings:
        typer.echo(f"warning: {warning}", err=True)
    ledger.record(
        Path.cwd(),
        {
            "kind": "pilot",
            "profile": resolve_profile_name(
                Path.cwd(),
                profile_name=merge_cli_overrides(
                    profile=profile, host=host, remote_dir=remote_dir
                ).profile,
            ),
            "host": resolved.host,
            "remote_dir": resolved.remote_dir,
            "id": result.job,
            "name": f"pilot:{name}",
            "command": ["rcc", "pilot", "start", "--name", name],
            "pilot": name,
            "partition": spec.partition,
            "nodes": spec.nodes,
            "walltime": spec.time,
        },
    )
    typer.echo(f"Submitted pilot {name!r} as job {result.job} (spool {result.spool}).")
    typer.echo(f"  enqueue: rcc q add --pilot {name} --owner <you> --time 30m -- <cmd>")
    if wait:
        row = pilot.wait_running(resolved, name, result.job, timeout=timeout)
        if row is None:
            typer.echo(f"pilot job {result.job} is not running yet", err=True)
            raise typer.Exit(code=124)
        typer.echo(f"Pilot job {result.job} RUNNING on {row['nodes']} (time left {row['left']}).")


def status(
    name: str = NameOpt,
    json_output: bool = typer.Option(False, "--json"),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """The pilot's Slurm state, live dispatcher heartbeat and task counts."""
    resolved = resolve_profile_cli(profile, host, remote_dir)
    payload = pilot.info(resolved, name)
    if json_output:
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
        return
    typer.echo(f"pilot {name}  spool {payload.get('spool')}")
    for job, row in sorted(payload.get("slurm", {}).items()):
        typer.echo(
            f"  job {job}: {row['state']}  elapsed {row['elapsed']}  left {row['left']}  "
            f"{row['nodes'] or row['reason']}"
        )
    if not payload.get("slurm"):
        typer.echo("  no pilot job in the Slurm queue")
    beat = payload.get("heartbeat") or {}
    if beat:
        live = "alive" if beat.get("alive") else ("exited" if beat.get("exited") else "stale")
        typer.echo(
            f"  dispatcher {live}: job {beat.get('job')} on {beat.get('host')}  nodes "
            f"{','.join(beat.get('nodes') or [])}  gpus/node {beat.get('gpus_per_node')}  "
            f"deadline {beat.get('deadline_iso')}  last tick {beat.get('age')}s ago"
            + (f"  ({beat.get('reason')})" if beat.get("reason") else "")
        )
    if beat.get("alive"):
        for line in pilot.occupancy_lines(beat):
            typer.echo(f"    {line}")
    if payload.get("draining") and beat.get("alive"):
        typer.echo("  draining: no new tasks start; exits when the running ones finish")
    counts = payload.get("counts") or {}
    typer.echo("  tasks: " + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none"))


def stop(
    name: str = NameOpt,
    now: bool = typer.Option(
        False, "--now", help="scancel the pilot: running tasks are interrupted and re-queued."
    ),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Drain the pilot (finish running tasks, start no new ones), or cancel it with --now."""
    resolved = resolve_profile_cli(profile, host, remote_dir)
    pilot.drain(resolved, name)
    if not now:
        typer.echo(f"Draining pilot {name!r}: it exits once its running tasks finish.")
        return
    cancelled = pilot.cancel_jobs(resolved, name)
    typer.echo(
        f"Cancelled pilot job(s) {', '.join(cancelled)}."
        if cancelled
        else "No pilot job in the queue."
    )


def list_pilots(
    json_output: bool = typer.Option(False, "--json"),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Every pilot spool on this profile and the pilot jobs Slurm has for this user."""
    resolved = resolve_profile_cli(profile, host, remote_dir)
    payload = pilot.list_pilots(resolved)
    if json_output:
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
        return
    typer.echo(f"spool root {payload.get('spool')}")
    jobs = {row["name"][len(pilot.JOB_PREFIX) :]: row for row in payload.get("slurm") or []}
    for item in payload.get("pilots") or []:
        counts = item.get("counts") or {}
        job = jobs.pop(item["name"], None)
        where = f"job {job['job']} {job['state']} left {job['left']}" if job else "not in the queue"
        typer.echo(
            f"  {item['name']:<16} {where:<36} "
            + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "no tasks")
        )
    for leftover, job in jobs.items():
        typer.echo(f"  {leftover:<16} job {job['job']} {job['state']} (spool elsewhere)")
    if not payload.get("pilots") and not jobs:
        typer.echo("  no pilots")
