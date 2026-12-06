from __future__ import annotations

from pathlib import Path

import typer

from rcc import bg, gpu, ledger, ssh
from rcc.config import resolve_profile_name
from rcc.context import (
    HostOpt,
    ProfileOpt,
    RemoteDirOpt,
    merge_cli_overrides,
    resolve_profile_cli,
)
from rcc.errors import RemoteError
from rcc.runplan import (
    DETACH,
    TEE,
    RunOptions,
    RunPlan,
    plan_run,
    split_env,
    write_result_json,
)


def run(
    ctx: typer.Context,
    tty: bool = typer.Option(False, "-t", "--tty", help="Allocate a PTY on the remote"),
    shell: str | None = typer.Option(
        None,
        "-s",
        "--shell",
        help="Interpret the value as a shell snippet, e.g. -s 'squeue -u $USER | head'",
    ),
    env: list[str] | None = typer.Option(
        None,
        "--env",
        metavar="KEY=VAL",
        help="Export KEY=VAL on the remote before the command (repeatable). "
        "Merged on top of the profile env defaults.",
    ),
    env_file: Path | None = typer.Option(
        None,
        "--env-file",
        exists=True,
        readable=True,
        help="Load KEY=VAL lines from a file (like a .env; # comments allowed).",
    ),
    cwd: str | None = typer.Option(
        None,
        "--cwd",
        help="Working directory on the remote (default: profile remote_dir). "
        "Absolute path, or relative to remote_dir.",
    ),
    detach: bool = typer.Option(
        False,
        "--detach",
        help="Launch detached in a tmux session instead of running in the foreground "
        "(non-SLURM hosts). Manage with `rcc bg ps/logs/attach/wait/stop`. "
        "The run survives disconnects.",
    ),
    name: str | None = typer.Option(
        None,
        "--name",
        help="Name for a detached run (default: auto-generated). Sanitized for tmux.",
    ),
    result_json: Path | None = typer.Option(
        None,
        "--result-json",
        metavar="PATH",
        help="Stream output live AND write {returncode, stdout, stderr, command} to PATH "
        "on exit — so wrappers get both live output and the captured text (tee).",
    ),
    docker: bool = typer.Option(
        False,
        "--docker",
        help="Run through the profile docker target, or through Docker CLI overrides.",
    ),
    docker_image: str | None = typer.Option(
        None,
        "--docker-image",
        help="Run in this image using Docker on the SSH remote host.",
    ),
    docker_container: str | None = typer.Option(
        None,
        "--docker-container",
        help="Execute in this existing Docker container on the SSH remote host.",
    ),
    docker_workdir: str | None = typer.Option(
        None,
        "--docker-workdir",
        help="Working directory inside the container (default: profile docker.workdir).",
    ),
    docker_mount: list[str] | None = typer.Option(
        None,
        "--docker-mount",
        metavar="SRC:DST[:ro|rw]",
        help="Add a docker run bind mount. SRC is a remote-host path; "
        "{remote_dir} and {cwd} are expanded remotely.",
    ),
    docker_env: list[str] | None = typer.Option(
        None,
        "--docker-env",
        metavar="KEY=VAL",
        help="Set container-only KEY=VAL (repeatable). Overrides docker env and --env.",
    ),
    docker_gpus: str | None = typer.Option(
        None,
        "--docker-gpus",
        help="Pass --gpus to docker run, e.g. all.",
    ),
    gpus: str | None = typer.Option(
        None, "--gpus", metavar="INDEX[,INDEX...]", help="Select and lock host GPUs by index."
    ),
    wait_idle_gpus: bool = typer.Option(
        False, "--wait-idle-gpus", help="Wait until the selected GPUs are idle and unlocked."
    ),
    idle_checks: int = typer.Option(
        gpu.DEFAULT_IDLE_CHECKS, "--idle-checks", min=1, help="Consecutive idle checks required."
    ),
    idle_interval: float = typer.Option(
        gpu.DEFAULT_IDLE_INTERVAL, "--idle-interval", min=0.01, help="Seconds between idle checks."
    ),
    idle_memory_mib: int = typer.Option(
        gpu.DEFAULT_IDLE_MEMORY_MIB,
        "--idle-memory-mib",
        min=0,
        help="Maximum memory in use per GPU for an idle check.",
    ),
    gpu_lock: str | None = typer.Option(
        None,
        "--gpu-lock",
        metavar="PATH",
        help="Shared remote lock path; {N} expands to each GPU index, a path without "
        "{N} locks the whole host (one file for every selected GPU).",
    ),
    docker_shm_size: str | None = typer.Option(
        None,
        "--docker-shm-size",
        help="Pass --shm-size to docker run, e.g. 16g.",
    ),
    docker_network: str | None = typer.Option(
        None,
        "--docker-network",
        help="Pass --network to docker run, e.g. host.",
    ),
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Run a command on the remote, inside remote_dir.

    By default the arguments after `--` are passed as separate tokens. Use
    -s/--shell to pass a shell snippet that may contain pipelines, variable
    expansion, or quotes. ``--env KEY=VAL`` / ``--env-file`` inject environment
    on the remote (layered over the profile env defaults).
    ``--docker`` runs the same command through the resolved profile's
    Docker target; Docker CLI flags override the profile for one-off runs.

    ``--detach`` launches the command in a tmux session so it survives
    disconnects; manage it with ``rcc bg`` (issue #3 #2). ``--result-json PATH``
    tees output to the TTY while writing a structured result, so a wrapper gets
    live output *and* the captured text (issue #2 P1).
    """
    plan = plan_run(
        resolve_profile_cli(profile, host, remote_dir),
        RunOptions(
            argv=list(ctx.args),
            shell=shell,
            env=env or [],
            env_file=env_file,
            cwd=cwd,
            tty=tty,
            detach=detach,
            name=name,
            result_json=result_json,
            docker=docker,
            docker_image=docker_image,
            docker_container=docker_container,
            docker_workdir=docker_workdir,
            docker_mount=docker_mount or [],
            docker_env=docker_env or [],
            docker_gpus=docker_gpus,
            docker_shm_size=docker_shm_size,
            docker_network=docker_network,
            gpus=gpus,
            gpu_lock=gpu_lock,
            wait_idle_gpus=wait_idle_gpus,
            idle_checks=idle_checks,
            idle_interval=idle_interval,
            idle_memory_mib=idle_memory_mib,
        ),
    )
    session = execute(plan)
    if session is not None:
        job = ledger.new_id()
        _record_detached(
            plan,
            session,
            job=job,
            profile_name=resolve_profile_name(
                Path.cwd(),
                profile_name=merge_cli_overrides(
                    profile=profile, host=host, remote_dir=remote_dir
                ).profile,
            ),
        )
        typer.echo(f"  logs: rcc logs {job} -f")


def _record_detached(plan: RunPlan, session: str, *, job: str, profile_name: str) -> None:
    """One ledger line per launch: what went out, to which profile and host.

    Only the ``--env`` flags are recorded (not ``--env-file``'s contents, which
    may hold tokens); the file's path is. The command is the user's, as typed.
    """
    profile, options = plan.profile, plan.options
    ledger.record(
        Path.cwd(),
        {
            "kind": "detach",
            "job": job,
            "profile": profile_name,
            "host": profile.host,
            "remote_dir": profile.remote_dir,
            "name": session,
            "command": options.shell if options.shell is not None else options.argv,
            "cwd": bg.resolve_cwd(profile.remote_dir, options.cwd),
            "gpus": options.gpus,
            "docker": plan.image,
            "env": dict(split_env(item) for item in options.env),
            "env_file": str(options.env_file) if options.env_file is not None else None,
        },
    )


def execute(plan: RunPlan) -> str | None:
    """Run a validated plan: tmux session, tee'd capture, or plain streaming.

    Returns the tmux session name for a detached run, else None.
    """
    profile = plan.profile
    if plan.mode == DETACH:
        final = bg.start(
            profile,
            plan.session,
            plan.argv,
            script=plan.script,
            env=plan.env,
            cwd=plan.cwd,
        )
        typer.echo(
            f"Launched detached run {final!r} on {profile.host}. "
            f"Logs: {bg.log_path(profile, final)}."
        )
        return final
    if plan.mode == TEE:
        completed = ssh.run_remote_tee(
            profile,
            plan.argv,
            script=plan.script,
            env=plan.env,
            cwd=plan.cwd,
            docker=plan.docker,
        )
        write_result_json(
            plan.options.result_json, completed, shell=plan.options.shell, argv=plan.options.argv
        )
        if completed.returncode != 0:
            raise RemoteError("remote command exited non-zero", exit_code=completed.returncode)
        return
    code = ssh.run_remote(
        profile,
        plan.argv,
        script=plan.script,
        tty=plan.tty,
        env=plan.env,
        cwd=plan.cwd,
        docker=plan.docker,
    )
    if code != 0:
        raise RemoteError("remote command exited non-zero", exit_code=code)
