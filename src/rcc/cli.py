from __future__ import annotations

import functools
import logging
import sys
from collections.abc import Callable
from typing import ParamSpec, TypeVar

import typer

from rcc import __version__
from rcc.commands import close as close_cmd
from rcc.commands import config_cmd
from rcc.commands import gpus as gpus_cmd
from rcc.commands import init as init_cmd
from rcc.commands import job as job_cmd
from rcc.commands import ledger as ledger_cmd
from rcc.commands import logs as logs_cmd
from rcc.commands import pilot as pilot_cmd
from rcc.commands import pull as pull_cmd
from rcc.commands import push as push_cmd
from rcc.commands import ps as ps_cmd
from rcc.commands import queue as queue_cmd
from rcc.commands import run as run_cmd
from rcc.commands import shell as shell_cmd
from rcc.commands import status as status_cmd
from rcc.commands import tunnel as tunnel_cmd
from rcc.commands import bg as bg_cmd
from rcc import ui
from rcc.context import CliOverrides, is_verbose, set_cli_overrides, set_verbose
from rcc.errors import ConfigError, MissingDependencyError, RccError, RemoteError, UsageError

P = ParamSpec("P")
R = TypeVar("R")

# The base of every usage error typer raises: click's UsageError up to typer 0.25, its
# vendored twin from 0.26 on, when typer stopped depending on the `click` package and rcc
# could no longer import it (issue #15). typer.BadParameter is public in both and derives
# from it, so follow its MRO instead; BadParameter itself is the fallback.
_USAGE_ERROR = next(
    (cls for cls in typer.BadParameter.__mro__ if cls.__name__ == "UsageError"), typer.BadParameter
)

app = typer.Typer(
    help="rcc - remote cluster controller: push, pull, run, shell over SSH + rsync.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


@app.callback()
def _root(
    verbose: bool = typer.Option(False, "-v", "--verbose", help="Verbose logging"),
    profile: str | None = typer.Option(None, "--profile", help="Default profile override"),
    host: str | None = typer.Option(None, "--host", help="Default host override"),
    remote_dir: str | None = typer.Option(None, "--remote-dir", help="Default remote dir override"),
    no_color: bool = typer.Option(
        False,
        "--no-color",
        help="No escape codes at all in ps / q ps (NO_COLOR in the environment drops only the color).",
    ),
) -> None:
    # Mirror verbose into the context (issue #6) so deep calls (rsync) can stay
    # quiet by default and only open up under --verbose, without threading a
    # flag through every signature.
    set_verbose(verbose)
    set_cli_overrides(CliOverrides(profile=profile, host=host, remote_dir=remote_dir))
    if no_color:
        ui.set_no_color(True)
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format="%(message)s")


def _handle_rcc_error(exc: Exception) -> None:
    if isinstance(exc, (ConfigError, UsageError)):
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if isinstance(exc, MissingDependencyError):
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=127) from exc
    if isinstance(exc, RemoteError):
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=exc.exit_code) from exc
    if isinstance(exc, RccError):
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if is_verbose():
        raise exc
    typer.echo(f"error: {exc}", err=True)
    raise typer.Exit(code=1) from exc


def _wrap(fn: Callable[P, R]) -> Callable[P, R | None]:
    @functools.wraps(fn)
    def inner(*args: P.args, **kwargs: P.kwargs) -> R | None:
        try:
            return fn(*args, **kwargs)
        except (typer.Exit, _USAGE_ERROR):
            # typer handles its own: Exit carries the code, and a usage error (every
            # `raise typer.BadParameter` in rcc/commands) is printed with the usage and
            # exits 2, the same code rcc uses for every usage/config problem.
            raise
        except Exception as exc:
            _handle_rcc_error(exc)
            return None

    return inner


app.command(name="init")(_wrap(init_cmd.init))
app.command(name="push")(_wrap(push_cmd.push))
app.command(name="pull")(_wrap(pull_cmd.pull))
app.command(
    name="run",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)(_wrap(run_cmd.run))
app.command(name="shell")(_wrap(shell_cmd.shell))
app.command(name="status")(_wrap(status_cmd.status))
app.command(name="ps")(_wrap(ps_cmd.ps))
app.command(name="logs")(_wrap(logs_cmd.logs))
app.command(name="ledger")(_wrap(ledger_cmd.show))
app.command(name="close")(_wrap(close_cmd.close))
app.command(name="config")(_wrap(config_cmd.config))
app.command(name="tunnel")(_wrap(tunnel_cmd.tunnel))
app.command(name="gpus")(_wrap(gpus_cmd.gpus))

bg_app = typer.Typer(
    help="Detached (background) runs for non-SLURM hosts, backed by tmux: "
    "ps, logs, attach, wait, stop. Launch with `rcc run --detach`.",
    no_args_is_help=True,
    add_completion=False,
)
bg_app.command(name="ps")(_wrap(bg_cmd.ps))
bg_app.command(name="logs")(_wrap(bg_cmd.logs))
bg_app.command(name="attach")(_wrap(bg_cmd.attach))
bg_app.command(name="wait")(_wrap(bg_cmd.wait))
bg_app.command(name="stop")(_wrap(bg_cmd.stop))
app.add_typer(bg_app, name="bg")

job_app = typer.Typer(
    help="Slurm job management: submit, list, status, tail, wait, cancel, partitions.",
    no_args_is_help=True,
    add_completion=False,
)
job_app.command(name="submit")(_wrap(job_cmd.submit))
job_app.command(name="list")(_wrap(job_cmd.list_jobs))
job_app.command(name="update")(_wrap(job_cmd.update))
job_app.command(name="status")(_wrap(job_cmd.status))
job_app.command(name="tail")(_wrap(job_cmd.tail))
job_app.command(name="cancel")(_wrap(job_cmd.cancel))
job_app.command(name="wait")(_wrap(job_cmd.wait))
job_app.command(name="partitions")(_wrap(job_cmd.partitions))
app.add_typer(job_app, name="job")


def _queue_group() -> typer.Typer:
    """A fresh queue group so `rcc queue` and the `rcc q` alias stay independent."""
    group = typer.Typer(
        help="Task-spooler-style queue on the remote host: FIFO with concurrency slots, "
        "dependencies, and GPU allocation at dispatch time — run by rcc's own dispatcher "
        "or, with --backend slurm, by the cluster scheduler (also `rcc q`).",
        no_args_is_help=True,
        add_completion=False,
    )
    add_settings = {"allow_extra_args": True, "ignore_unknown_options": True}
    group.command(name="add", context_settings=add_settings)(_wrap(queue_cmd.add))
    group.command(name="submit", context_settings=add_settings, hidden=True)(_wrap(queue_cmd.add))
    group.command(name="ps")(_wrap(queue_cmd.ps))
    group.command(name="list", hidden=True)(_wrap(queue_cmd.ps))
    group.command(name="logs")(_wrap(queue_cmd.logs))
    group.command(name="wait")(_wrap(queue_cmd.wait))
    group.command(name="stop")(_wrap(queue_cmd.stop))
    group.command(name="clear")(_wrap(queue_cmd.clear))
    group.command(name="slots")(_wrap(queue_cmd.slots))
    group.command(name="kill-server")(_wrap(queue_cmd.kill_server))
    group.command(name="daemon")(_wrap(queue_cmd.daemon))
    return group


pilot_app = typer.Typer(
    help="Pilot jobs: one Slurm allocation whose dispatcher runs `rcc q add --pilot` tasks "
    "back to back (start, status, stop, list).",
    no_args_is_help=True,
    add_completion=False,
)
pilot_app.command(name="start")(_wrap(pilot_cmd.start))
pilot_app.command(name="status")(_wrap(pilot_cmd.status))
pilot_app.command(name="stop")(_wrap(pilot_cmd.stop))
pilot_app.command(name="list")(_wrap(pilot_cmd.list_pilots))
app.add_typer(pilot_app, name="pilot")

# Two independent groups: same verbs under the long name and the `ts`-style alias.
app.add_typer(_queue_group(), name="queue")
app.add_typer(_queue_group(), name="q")


@app.command(name="version")
def version() -> None:
    """Print rcc version."""
    typer.echo(__version__)


def main() -> None:
    try:
        app()
    except typer.Exit:
        raise
    except Exception as exc:
        _handle_rcc_error(exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
