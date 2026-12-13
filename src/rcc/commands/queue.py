"""``rcc queue`` (alias ``rcc q``): the task-spooler-style queue verbs.

Thin typer layer over two backends with identical shapes:

- :mod:`rcc.queue` — rcc's own dispatcher on the remote host (FIFO, slots, GPU
  lock files). Works on any SSH host.
- :mod:`rcc.slurm_queue` — Slurm, when the host has it (``sbatch``), so the same
  verbs drive the cluster scheduler instead.

The one non-obvious piece is ``add``: it borrows the option handling of ``rcc
run`` (env layering, Docker target resolution, auto-generated names) so a queued
job means exactly what the same ``rcc run`` would have meant — only deferred and
scheduled by someone else.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.text import Text

from rcc import ledger, pilot, queue, slurm_queue, ssh, ui
from rcc.config import Profile, resolve_profile_name
from rcc.context import (
    HostOpt,
    ProfileOpt,
    RemoteDirOpt,
    merge_cli_overrides,
    resolve_profile_cli,
)
from rcc.errors import RemoteError, UsageError
from rcc.runplan import split_env


def _backend_option(help_text: str | None = None) -> typer.Option:
    return typer.Option(
        None,
        "--backend",
        "-b",
        metavar="auto|ssh|slurm",
        help=help_text
        or "Which queue to drive: auto (Slurm when the host has sbatch, else rcc's "
        "dispatcher), ssh (rcc's own FIFO dispatcher), or slurm.",
    )


def _pilot_option() -> typer.Option:
    return typer.Option(
        None,
        "--pilot",
        metavar="NAME",
        help="Drive the spool of pilot NAME (rcc pilot start) instead of the host queue.",
    )


def _backend(resolved: Profile, backend: str | None):
    """Return ``(name, module)`` for the backend this invocation should drive."""
    name = queue.resolve_backend(resolved, backend)
    return name, (queue if name == "ssh" else slurm_queue)


def add(
    ctx: typer.Context,
    name: str | None = typer.Option(
        None, "--name", "-n", help="Job name (default: derived from the command)."
    ),
    shell: str | None = typer.Option(
        None, "-s", "--shell", help="Queue a shell snippet instead of an argv."
    ),
    env: list[str] | None = typer.Option(
        None, "--env", metavar="KEY=VAL", help="Export KEY=VAL when the job runs (repeatable)."
    ),
    env_file: Path | None = typer.Option(
        None, "--env-file", exists=True, readable=True, help="Load KEY=VAL lines from a file."
    ),
    cwd: str | None = typer.Option(
        None, "--cwd", help="Working directory (absolute, or relative to remote_dir)."
    ),
    after: list[str] | None = typer.Option(
        None,
        "--after",
        metavar="REF",
        help="Start only after this job has left the queue (id, name, or 'last'). Repeatable.",
    ),
    gpus: str | None = typer.Option(
        None,
        "--gpus",
        metavar="any[:N]|IDX[,IDX]",
        help="Allocate GPUs when the job starts: 'any:2' picks free ones, "
        "'0,1' pins indices (rcc dispatcher only).",
    ),
    gpu_lock: str | None = typer.Option(
        None,
        "--gpu-lock",
        metavar="PATH",
        help="Shared lock path; {N} expands to each GPU index, a path without {N} locks "
        "the whole host.",
    ),
    docker: bool = typer.Option(
        False, "--docker", help="Queue the command through the profile's Docker target."
    ),
    docker_image: str | None = typer.Option(None, "--docker-image"),
    docker_container: str | None = typer.Option(None, "--docker-container"),
    docker_workdir: str | None = typer.Option(None, "--docker-workdir"),
    docker_mount: list[str] | None = typer.Option(
        None, "--docker-mount", metavar="SRC:DST[:ro|rw]"
    ),
    docker_env: list[str] | None = typer.Option(None, "--docker-env", metavar="KEY=VAL"),
    backend: str | None = _backend_option(),
    pilot_name: str | None = _pilot_option(),
    owner: str | None = typer.Option(
        None, "--owner", envvar="RCC_OWNER", help="Pilot: who submits (round-robin fairness key)."
    ),
    nodes: int = typer.Option(1, "--nodes", "-N", min=1, help="Pilot: nodes the task needs."),
    time_limit: str | None = typer.Option(
        None,
        "--time",
        "-t",
        help="Pilot: the task's walltime (it starts only if it fits; killed past it).",
    ),
    exclusive: bool = typer.Option(
        False, "--exclusive", help="Pilot: no other task shares the task's nodes (measured runs)."
    ),
    head: bool = typer.Option(
        False,
        "--head",
        help="Pilot: run once on the first node (RCC_TASK_NODES lists all) instead of once per node.",
    ),
    preflight: str | None = typer.Option(
        None,
        "--preflight",
        metavar="CMD",
        help="Pilot: run CMD first; non-zero -> failed-preflight, no measured run.",
    ),
    image: str | None = typer.Option(
        None,
        "--image",
        help="Pilot: container image, passed to srun via the profile's pilot.image_flag.",
    ),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Submit a command to the queue (``ts cmd ...``), or to Slurm with --backend slurm.

    With the rcc dispatcher the job runs once a concurrency slot (and, with
    ``--gpus``, a GPU) is free, in submission order. With Slurm it becomes an
    ``sbatch --wrap`` job and Slurm owns the scheduling. Either way output and
    exit code land in ``.rcc-runs/<name>.{log,status}``, so ``rcc queue logs``,
    ``rcc queue wait`` and ``rcc pull`` all reach it.
    """
    resolved = resolve_profile_cli(profile, host, remote_dir)
    if pilot_name is not None:
        if docker or docker_image or docker_container or docker_mount or docker_env or gpu_lock:
            raise UsageError("--pilot tasks take --image, not the Docker/--gpu-lock flags")
        _pilot_add(
            resolved,
            pilot_name,
            pilot.TaskOptions(
                argv=list(ctx.args),
                shell=shell,
                name=name,
                env=env or [],
                env_file=env_file,
                cwd=cwd,
                owner=owner,
                nodes=nodes,
                gpus=gpus,
                time=time_limit,
                exclusive=exclusive,
                head=head,
                preflight=preflight,
                image=image,
                after=list(after or []),
            ),
            profile_name=merge_cli_overrides(
                profile=profile, host=host, remote_dir=remote_dir
            ).profile,
        )
        return
    if nodes != 1 or time_limit or exclusive or head or preflight or image:
        raise UsageError("--nodes/--time/--exclusive/--head/--preflight/--image need --pilot NAME")
    plan = queue.plan_job(
        resolved,
        queue.resolve_backend(resolved, backend),  # `auto` probes the host for sbatch
        queue.QueueAddOptions(
            argv=list(ctx.args),
            shell=shell,
            name=name,
            env=env or [],
            env_file=env_file,
            cwd=cwd,
            gpus=gpus,
            gpu_lock=gpu_lock,
            docker=docker,
            docker_image=docker_image,
            docker_container=docker_container,
            docker_workdir=docker_workdir,
            docker_mount=docker_mount or [],
            docker_env=docker_env or [],
        ),
    )
    target = queue if plan.backend == "ssh" else slurm_queue
    result = target.add(resolved, plan.spec, after=list(after or []))
    if plan.backend == "ssh":
        queue.ensure_daemon(resolved, slots=resolved.queue_slots)
    job = ledger.new_id()
    ledger.record(
        Path.cwd(),
        {
            "kind": "queue",
            "job": job,
            "backend": plan.backend,
            "profile": resolve_profile_name(
                Path.cwd(),
                profile_name=merge_cli_overrides(
                    profile=profile, host=host, remote_dir=remote_dir
                ).profile,
            ),
            "host": resolved.host,
            "remote_dir": resolved.remote_dir,
            "id": result.get("id"),
            "name": result.get("name") or plan.spec["name"],
            # What the user asked for, not the docker/bash wrapper the spec carries.
            "command": shell if shell is not None else list(ctx.args),
            "cwd": plan.spec.get("cwd"),
            "gpus": gpus,
            "docker": plan.spec.get("image"),
            "after": list(after or []),
            "env": dict(split_env(item) for item in env or []),
            "env_file": str(env_file) if env_file is not None else None,
        },
    )
    dep = ""
    if result.get("after"):
        dep = " after " + ", ".join(str(jid) for jid in result["after"])
    name = result.get("name") or plan.spec["name"]
    typer.echo(f"Queued {result['id']} ({name}) on {resolved.host} via {plan.backend}{dep}.")
    typer.echo(f"  logs: rcc logs {job} -f   wait: rcc q wait {result['id']}")


def _pilot_add(
    resolved: Profile, name: str, options: pilot.TaskOptions, *, profile_name: str | None
) -> None:
    spec = pilot.task_spec(resolved, options)
    result = pilot.add(resolved, name, spec)
    job = ledger.new_id()
    ledger.record(
        Path.cwd(),
        {
            "kind": "pilot-task",
            "job": job,
            "backend": "pilot",
            "pilot": name,
            "profile": resolve_profile_name(Path.cwd(), profile_name=profile_name),
            "host": resolved.host,
            "remote_dir": resolved.remote_dir,
            "id": result.get("id"),
            "name": result.get("name"),
            "command": options.shell if options.shell is not None else list(options.argv),
            "owner": spec["owner"],
            "nodes": spec["nodes"],
            "gpus": spec["gpus"],
            "time": spec.get("time"),
            "exclusive": spec["exclusive"],
            "preflight": spec.get("preflight"),
            "image": spec.get("image"),
            "after": list(options.after),
            "env": dict(split_env(item) for item in options.env),
            "env_file": str(options.env_file) if options.env_file is not None else None,
        },
    )
    typer.echo(f"Queued {result['id']} ({result['name']}) on pilot {name} at {resolved.host}.")
    typer.echo(
        f"  logs: rcc q logs --pilot {name} {result['id']} -f   wait: rcc q wait --pilot {name} {result['id']}"
    )
    view = result.get("pilot") or {}
    beat = view.get("heartbeat") or {}
    if not beat.get("alive") and not view.get("jobs"):
        typer.echo(
            f"note: pilot {name!r} has never been started; run `rcc pilot start --name {name}`",
            err=True,
        )
    elif not beat.get("alive"):
        typer.echo(
            f"note: no live dispatcher for pilot {name!r} right now (check `rcc pilot status --name {name}`)",
            err=True,
        )


def ps(
    all_jobs: bool = typer.Option(
        False, "-l", "--all", help="Include finished jobs (task-spooler's `ts -l`)."
    ),
    limit: int = typer.Option(
        slurm_queue.HISTORY_LIMIT,
        "-n",
        "--limit",
        help="How many finished jobs to list with -l; 0 shows the whole window.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit the raw queue state as JSON."),
    backend: str | None = _backend_option(
        "Which queue to read; 'all' merges both (adds a BACKEND column)."
    ),
    pilot_name: str | None = _pilot_option(),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Show queued, running, and (with -l) finished jobs."""
    resolved = resolve_profile_cli(profile, host, remote_dir)
    if pilot_name is not None:
        payload = pilot.ps(resolved, pilot_name, all=all_jobs)
        if json_output:
            typer.echo(json.dumps(payload, indent=2, sort_keys=True))
            return
        beat = (payload.get("pilot") or {}).get("heartbeat") or {}
        live = (
            f"dispatcher job {beat.get('job')} alive, deadline {beat.get('deadline_iso')}"
            if beat.get("alive")
            else "no live dispatcher"
        )
        typer.echo(f"pilot {pilot_name} on {resolved.host}  {live}")
        for line in pilot.task_table(payload.get("jobs") or []):
            typer.echo(line)
        if not payload.get("jobs"):
            typer.echo("Queue is empty.")
        if payload.get("finished") and not all_jobs:
            typer.echo(f"{payload['finished']} finished (rcc q ps --pilot {pilot_name} -l)")
        return
    requested = (backend or resolved.queue_backend or "auto").strip().lower()
    merged = requested in {"all", "both"}
    if merged:
        payload = _merged_ps(resolved, all_jobs, limit)
    else:
        _, target = _backend(resolved, requested)
        payload = target.ps(resolved, all=all_jobs, limit=limit)
    if json_output:
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
        return
    daemon = payload.get("daemon")
    if daemon and daemon.get("alive"):
        where = f"dispatcher pid {daemon.get('pid')} since {daemon.get('started_at')}"
    elif payload.get("backend") == "slurm":
        where = "slurm"
    else:
        where = "dispatcher: not running"
    slots = payload.get("slots")
    # Same chip and spacing as `rcc ps`, so the two views read alike.
    head = ui.chip(resolved.host, resolved.host)
    head.append("  ")
    if slots:
        head.append(f"slots {slots}" + ("  " if where else ""))
    head.append(where)
    ui.print(head)
    rows = payload.get("jobs") or []
    for line in queue.job_table(rows, backend=merged):
        ui.print(line)
    if not rows:
        ui.print(Text("Queue is empty.", style="dim"))
    finished = int(payload.get("finished") or 0)
    if finished and not all_jobs:
        ui.print(Text(f"{finished} finished (rcc q ps -l)", style="dim"))


def _merged_ps(resolved: Profile, all_jobs: bool, limit: int | None = None) -> dict:
    """Both backends in one table; a host without Slurm simply contributes none."""
    payload = queue.ps(resolved, all=all_jobs)
    try:
        slurm_payload = slurm_queue.ps(resolved, all=all_jobs, limit=limit)
    except RemoteError as exc:
        if exc.exit_code != 127:
            raise
        slurm_payload = {"jobs": []}
    payload["jobs"] = list(payload.get("jobs") or []) + list(slurm_payload.get("jobs") or [])
    payload["backend"] = "all"
    return payload


def logs(
    ref: str | None = typer.Argument(None, help="Job id or name (default: the newest job)."),
    follow: bool = typer.Option(False, "--follow", "-f", help="Follow the log (tail -f)."),
    backend: str | None = _backend_option(),
    pilot_name: str | None = _pilot_option(),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Print (or follow) a queued job's output (task-spooler's `ts -c`/`-t`)."""
    resolved = resolve_profile_cli(profile, host, remote_dir)
    if pilot_name is not None:
        code = pilot.logs(resolved, pilot_name, ref, follow=follow)
        if code != 0:
            raise RemoteError("tail exited non-zero", exit_code=code)
        return
    _, target = _backend(resolved, backend)
    job_id = target.resolve_ref(resolved, ref)
    info = target.status(resolved, job_id)
    if info.get("state") == "pending":
        typer.echo(
            f"job {info['id']} is still queued; nothing has run yet "
            f"(rcc q wait {info['id']} to block)",
            err=True,
        )
        if not follow:
            return
        # -f on a queued job is a legitimate request: it starts printing the
        # moment the dispatcher (or Slurm) starts it.
    code = target.logs(resolved, job_id, follow=follow)
    if code != 0:
        raise RemoteError("tail exited non-zero", exit_code=code)


def wait(
    ref: str | None = typer.Argument(None, help="Job id or name (default: the newest job)."),
    timeout: float | None = typer.Option(
        None, "--timeout", metavar="SECONDS", help="Give up after SECONDS (exit 124)."
    ),
    backend: str | None = _backend_option(),
    pilot_name: str | None = _pilot_option(),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Block until a queued job finishes; exit with its exit code (``ts -w``)."""
    resolved = resolve_profile_cli(profile, host, remote_dir)
    if pilot_name is not None:
        code = pilot.wait(resolved, pilot_name, ref, timeout=timeout)
    else:
        _, target = _backend(resolved, backend)
        code = target.wait(resolved, ref, timeout=timeout)
    if code is None:
        typer.echo("timed out waiting for the job", err=True)
        raise typer.Exit(code=124)
    if code != 0:
        raise RemoteError(f"queued job exited with code {code}", exit_code=code)


def stop(
    refs: list[str] | None = typer.Argument(None, help="Job id(s) or name(s)."),
    all_jobs: bool = typer.Option(False, "--all", "-a", help="Stop every queued and running job."),
    backend: str | None = _backend_option(),
    pilot_name: str | None = _pilot_option(),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Cancel queued or running jobs (task-spooler's `ts -k`)."""
    if not refs and not all_jobs:
        raise typer.BadParameter("pass a job id/name or --all")
    resolved = resolve_profile_cli(profile, host, remote_dir)
    if pilot_name is not None:
        stopped = pilot.stop(resolved, pilot_name, [str(ref) for ref in refs or []], all=all_jobs)
        typer.echo(
            "Stopping " + ", ".join(map(str, stopped)) + "." if stopped else "Nothing to stop."
        )
        return
    _, target = _backend(resolved, backend)
    if target is slurm_queue and all_jobs:
        slurm_queue.stop(resolved, [], all=True)  # raises the helpful refusal
    requested = target.stop(resolved, [str(ref) for ref in refs or []], all=all_jobs)
    if not requested:
        typer.echo("Nothing to stop.")
        return
    typer.echo("Stopping " + ", ".join(str(jid) for jid in requested) + ".")


def clear(
    backend: str | None = _backend_option(),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Drop finished jobs from the list (task-spooler's `ts -C`)."""
    resolved = resolve_profile_cli(profile, host, remote_dir)
    _, target = _backend(resolved, backend)
    removed = target.clear(resolved)
    typer.echo(f"Cleared {len(removed)} finished job(s)." if removed else "Nothing to clear.")


def slots(
    value: int | None = typer.Argument(
        None, min=1, max=256, help="New concurrency limit (omit to read it)."
    ),
    backend: str | None = _backend_option(),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Get or set how many jobs may run at once (task-spooler's `ts -S`)."""
    resolved = resolve_profile_cli(profile, host, remote_dir)
    _, target = _backend(resolved, backend)
    count = target.slots(resolved, value)
    typer.echo(f"slots {count}")


def kill_server(
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Stop the dispatcher (it exits after taking its running jobs down)."""
    resolved = resolve_profile_cli(profile, host, remote_dir)
    if queue.resolve_backend(resolved) != "ssh":
        typer.echo("nothing to stop: this host's queue is Slurm, not rcc's dispatcher.")
        return
    if queue.kill_daemon(resolved):
        typer.echo(f"Stopped the queue dispatcher on {resolved.host}.")
    else:
        typer.echo("No dispatcher is running.")


def daemon(
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Run the dispatcher in the foreground (debugging: Ctrl-C to stop)."""
    resolved = resolve_profile_cli(profile, host, remote_dir)
    options = {
        "root": resolved.remote_dir,
        "default_slots": resolved.queue_slots or queue.DEFAULT_SLOTS,
        "deny_gpus": list(resolved.deny_gpus),
    }
    code = ssh.run_remote(resolved, queue.argv("daemon", options), cwd="/", tty=True)
    if code != 0:
        raise RemoteError("queue dispatcher exited non-zero", exit_code=code)
