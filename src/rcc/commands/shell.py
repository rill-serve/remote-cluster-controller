from __future__ import annotations


from rcc import ssh
from rcc.context import HostOpt, ProfileOpt, RemoteDirOpt, resolve_profile_cli
from rcc.errors import RemoteError


def shell(
    profile: ProfileOpt = None,
    host: HostOpt = None,
    remote_dir: RemoteDirOpt = None,
) -> None:
    """Open an interactive remote shell in remote_dir."""
    resolved = resolve_profile_cli(profile, host, remote_dir)
    code = ssh.run_remote(resolved, [], tty=True)
    if code != 0:
        raise RemoteError("remote shell exited non-zero", exit_code=code)
