from __future__ import annotations

import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import pytest

from rcc._rsync import DryRunSummary


@pytest.fixture(autouse=True)
def isolated_user_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    config_home = tmp_path / "user-config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    return config_home / "rcc" / "config.toml"


@pytest.fixture
def rcc_project(tmp_path: Path) -> Path:
    """A tmp project with a minimal .rcc/config.toml and rccignore."""
    project = tmp_path / "project"
    project.mkdir()
    rcc = project / ".rcc"
    rcc.mkdir()
    (rcc / "config.toml").write_text(
        'default = "alpha"\n'
        "\n"
        "[profiles.alpha]\n"
        'host = "alpha.example.com"\n'
        'remote_dir = "/srv/alpha"\n'
    )
    (rcc / "rccignore").write_text(".git/\n__pycache__/\n")
    return project


# ------------------------------- transport fakes ------------------------------ #
# Every module in rcc reaches the SSH transport through rcc.ssh.run_remote* and
# the rsync binary through rcc._rsync.run_rsync*, so ONE patch site per seam is
# enough, whichever module makes the call. Tests script replies FIFO and assert
# on the recorded calls instead of on mock call_args.


@dataclass
class RemoteCall:
    argv: list[str]
    script: str | None = None
    cwd: str | None = None
    tty: bool = False
    env: dict[str, str] | None = None
    docker: object | None = None

    @property
    def text(self) -> str:
        """What the remote was asked to run, as one string."""
        return " ".join(self.argv) + (f" {self.script}" if self.script else "")


def reply(stdout: str = "", stderr: str = "", code: int = 0) -> subprocess.CompletedProcess[str]:
    """A captured remote reply in the shape run_remote_capture returns."""
    return subprocess.CompletedProcess([], code, stdout, stderr)


class FakeRemote:
    """The SSH transport, scripted: replies are served FIFO, then ``default``.

    ``run`` (streaming) returns the reply's exit code; ``capture``/``tee`` return
    the whole reply. Every call is recorded in ``calls``.
    """

    def __init__(self) -> None:
        self.queue: deque[subprocess.CompletedProcess[str]] = deque()
        self.default = reply()
        self.calls: list[RemoteCall] = []

    def reply(self, stdout: str = "", stderr: str = "", code: int = 0) -> FakeRemote:
        self.queue.append(reply(stdout, stderr, code))
        return self

    def replies(self, *replies: subprocess.CompletedProcess[str]) -> FakeRemote:
        self.queue.extend(replies)
        return self

    def _next(self) -> subprocess.CompletedProcess[str]:
        return self.queue.popleft() if self.queue else self.default

    def _record(self, argv, script, cwd, tty, env, docker) -> RemoteCall:
        call = RemoteCall(list(argv), script, cwd, bool(tty), env, docker)
        self.calls.append(call)
        return call

    # the three rcc.ssh entry points
    def capture(self, profile, argv, *, script=None, tty=False, env=None, cwd=None, docker=None):
        self._record(argv, script, cwd, tty, env, docker)
        return self._next()

    def run(self, profile, argv, *, script=None, tty=False, env=None, cwd=None, docker=None) -> int:
        self._record(argv, script, cwd, tty, env, docker)
        return self._next().returncode

    def tee(self, profile, argv, *, script=None, tty=False, env=None, cwd=None, docker=None):
        return self.capture(profile, argv, script=script, tty=tty, env=env, cwd=cwd, docker=docker)

    # assertion helpers
    @property
    def last(self) -> RemoteCall:
        assert self.calls, "the remote was never called"
        return self.calls[-1]

    def argv(self, n: int = -1) -> list[str]:
        return self.calls[n].argv

    def texts(self) -> list[str]:
        return [call.text for call in self.calls]

    def __len__(self) -> int:
        return len(self.calls)


@pytest.fixture
def fake_remote(monkeypatch: pytest.MonkeyPatch) -> FakeRemote:
    """The SSH transport, scripted. Use this in new tests:

        fake_remote.reply(stdout="Submitted batch job 7\\n")      # one FIFO reply
        fake_remote.replies(cp1, cp2)                               # several
        ...                                                         # call the code
        fake_remote.argv() / .last.tty / len(fake_remote)           # assert on calls

    Older tests still use ``patch("rcc.ssh.run_remote_capture", ...)``; that is the
    same single seam (every module calls through ``rcc.ssh``), so both styles
    intercept everything -- migrate them to this fixture when you touch them.
    """
    fake = FakeRemote()
    monkeypatch.setattr("rcc.ssh.run_remote", fake.run)
    monkeypatch.setattr("rcc.ssh.run_remote_capture", fake.capture)
    monkeypatch.setattr("rcc.ssh.run_remote_tee", fake.tee)
    return fake


class FakeRsync:
    """The rsync binary, scripted: records argv, returns canned dry-run summaries."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.summary = DryRunSummary()  # type: ignore[name-defined]

    def dry_run(self, argv: list[str]):
        self.calls.append(list(argv))
        return self.summary

    def run(self, argv: list[str], *, label: str, direction: str) -> None:
        self.calls.append(list(argv))


@pytest.fixture
def fake_rsync(monkeypatch: pytest.MonkeyPatch) -> FakeRsync:
    """Opt-in: replaces the rsync binary for the tests that do not run a real one."""
    fake = FakeRsync()
    monkeypatch.setattr("rcc._rsync.run_rsync_dry_run", fake.dry_run)
    monkeypatch.setattr("rcc._rsync.run_rsync", fake.run)
    return fake
