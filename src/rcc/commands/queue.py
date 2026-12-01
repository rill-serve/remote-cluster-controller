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

import dataclasses
import json
from pathlib import Path

import typer

from rcc import bg, gpu, queue, slurm_queue
from rcc.commands.run import _auto_name, _resolve_docker_target, _resolve_env
from rcc.config import Profile, resolve_profile, validate_gpu_lock
from rcc.context import merge_cli_overrides
from rcc.errors import RemoteError
from rcc.ssh import build_docker_argv, run_remote


def _resolve(
    profile: str | None,
    host: str | None,
    remote_dir: str | None,
) -> Profile:
    overrides = merge_cli_overrides(profile=profile, host=host, remote_dir=remote_dir)
    return resolve_profile(
        Path.cwd(),
        profile_name=overrides.profile,
        host_override=overrides.host,
        remote_dir_override=overrides.remote_dir,
        require_remote_dir=True,
    )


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
        None, "--gpu-lock", metavar="PATH",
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
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Submit a command to the queue (``ts cmd ...``), or to Slurm with --backend slurm.

    With the rcc dispatcher the job runs once a concurrency slot (and, with
    ``--gpus``, a GPU) is free, in submission order. With Slurm it becomes an
    ``sbatch --wrap`` job and Slurm owns the scheduling. Either way output and
    exit code land in ``.rcc-runs/<name>.{log,status}``, so ``rcc queue logs``,
    ``rcc queue wait`` and ``rcc pull`` all reach it.
    """
    argv = list(ctx.args)
    if shell is None and not argv:
        raise typer.BadParameter(
            "missing command (use -- to separate, or -s for a shell snippet)"
        )
    if shell is not None and argv:
        raise typer.BadParameter("-s/--shell cannot be combined with extra positional arguments")
    resolved = _resolve(profile, host, remote_dir)
    backend_name, target = _backend(resolved, backend)
    cli_env = _resolve_env({}, env or [], env_file)
    merged_env = dict(resolved.env)
    merged_env.update(cli_env)
    docker_target = _resolve_docker_target(
        resolved.docker,
        enabled=docker,
        image=docker_image,
        container=docker_container,
        workdir=docker_workdir,
        mounts=docker_mount or [],
        inherited_env=resolved.env,
        cli_env=cli_env,
        docker_env_flags=docker_env or [],
        gpus=None,
        shm_size=None,
        network=None,
    )
    gpu_spec = None
    lock = None
    if gpus is not None:
        try:
            gpu_spec = queue.parse_gpu_spec(gpus)
            if backend_name == "ssh":
                lock = gpu_lock or resolved.gpu_lock or gpu.DEFAULT_LOCK
                validate_gpu_lock(lock)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        if gpu_spec["mode"] == "indices":
            if backend_name == "slurm":
                raise typer.BadParameter(
                    "the Slurm backend allocates GPU devices itself; use --gpus any:N"
                )
            denied = sorted(set(gpu_spec["indices"]).intersection(resolved.deny_gpus))
            if denied:
                raise typer.BadParameter(
                    f"profile denies GPU indices: {', '.join(map(str, denied))}"
                )
        if docker_target is not None:
            if docker_target.container:
                raise typer.BadParameter("--gpus requires a Docker image when using Docker")
            # Filled in at dispatch (rcc) or by Slurm's allocation (slurm).
            docker_target = dataclasses.replace(docker_target, gpus=queue.GPU_TOKEN)
    elif gpu_lock is not None:
        raise typer.BadParameter("--gpu-lock requires --gpus")
    elif backend_name == "ssh" and resolved.deny_gpus and docker_target is not None:
        raise typer.BadParameter("this profile reserves GPU indices; select GPUs with --gpus")

    work_dir = bg.resolve_cwd(resolved.remote_dir, cwd)
    if docker_target is not None:
        command = build_docker_argv(
            resolved.remote_dir, work_dir, docker_target, argv, script=shell
        )
    elif shell is not None:
        command = ["bash", "-lc", shell]
    else:
        command = list(argv)

    spec = queue.job_spec(
        name=name or _auto_name(shell, argv),
        command=command,
        env=merged_env,
        cwd=work_dir,
        gpus=gpu_spec,
        gpu_lock=lock,
        image=docker_target.image if docker_target is not None else None,
    )
    result = target.add(resolved, spec, after=list(after or []))
    if backend_name == "ssh":
        queue.ensure_daemon(resolved, slots=resolved.queue_slots)
    dep = ""
    if result.get("after"):
        dep = " after " + ", ".join(str(jid) for jid in result["after"])
    name = result.get("name") or spec["name"]
    typer.echo(
        f"Queued {result['id']} ({name}) on {resolved.host} via {backend_name}{dep}."
    )
    typer.echo(f"  logs: rcc q logs {result['id']} -f   wait: rcc q wait {result['id']}")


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
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Show queued, running, and (with -l) finished jobs."""
    resolved = _resolve(profile, host, remote_dir)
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
    head = f"{resolved.host} · slots {slots} · {where}" if slots else f"{resolved.host} · {where}"
    typer.echo(head)
    rows = payload.get("jobs") or []
    if not rows:
        typer.echo("Queue is empty.")
        return
    extra = f"{'BACKEND':<8} " if merged else ""
    typer.echo(f"{'ID':>7}  {'STATE':<9} {extra}{'NAME':<26} {'GPUS':<8} {'EXIT':<5} AFTER")
    for row in rows:
        exit_code = "" if row.get("exit_code") is None else str(row["exit_code"])
        after = ",".join(str(dep) for dep in row.get("after") or [])
        backend_cell = f"{row.get('backend', '-'):<8} " if merged else ""
        typer.echo(
            f"{row['id']:>7}  {row['state']:<9} {backend_cell}{row.get('name') or '-':<26} "
            f"{queue.describe_gpus(row.get('gpus')):<8} {exit_code:<5} {after}"
        )
        if row.get("error"):
            typer.echo(f"{'':>7}  ! {row['error']}")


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
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Print (or follow) a queued job's output (task-spooler's `ts -c`/`-t`)."""
    resolved = _resolve(profile, host, remote_dir)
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
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Block until a queued job finishes; exit with its exit code (``ts -w``)."""
    resolved = _resolve(profile, host, remote_dir)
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
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Cancel queued or running jobs (task-spooler's `ts -k`)."""
    if not refs and not all_jobs:
        raise typer.BadParameter("pass a job id/name or --all")
    resolved = _resolve(profile, host, remote_dir)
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
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Drop finished jobs from the list (task-spooler's `ts -C`)."""
    resolved = _resolve(profile, host, remote_dir)
    _, target = _backend(resolved, backend)
    removed = target.clear(resolved)
    typer.echo(
        f"Cleared {len(removed)} finished job(s)." if removed else "Nothing to clear."
    )


def slots(
    value: int | None = typer.Argument(
        None, min=1, max=256, help="New concurrency limit (omit to read it)."
    ),
    backend: str | None = _backend_option(),
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Get or set how many jobs may run at once (task-spooler's `ts -S`)."""
    resolved = _resolve(profile, host, remote_dir)
    _, target = _backend(resolved, backend)
    count = target.slots(resolved, value)
    typer.echo(f"slots {count}")


def kill_server(
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Stop the dispatcher (it exits after taking its running jobs down)."""
    resolved = _resolve(profile, host, remote_dir)
    if queue.resolve_backend(resolved) != "ssh":
        typer.echo("nothing to stop: this host's queue is Slurm, not rcc's dispatcher.")
        return
    if queue.kill_daemon(resolved):
        typer.echo(f"Stopped the queue dispatcher on {resolved.host}.")
    else:
        typer.echo("No dispatcher is running.")


def daemon(
    profile: str | None = typer.Option(None, "--profile"),
    host: str | None = typer.Option(None, "--host"),
    remote_dir: str | None = typer.Option(None, "--remote-dir"),
) -> None:
    """Run the dispatcher in the foreground (debugging: Ctrl-C to stop)."""
    resolved = _resolve(profile, host, remote_dir)
    options = {
        "root": resolved.remote_dir,
        "default_slots": resolved.queue_slots or queue.DEFAULT_SLOTS,
        "deny_gpus": list(resolved.deny_gpus),
    }
    code = run_remote(resolved, queue.argv("daemon", options), cwd="/", tty=True)
    if code != 0:
        raise RemoteError("queue dispatcher exited non-zero", exit_code=code)
