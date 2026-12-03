from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rcc.errors import ConfigError


@dataclass(frozen=True)
class TunnelSpec:
    """A port-forward a profile can carry (backs ``rcc tunnel``)."""

    remote_port: int
    local_port: int | None = None
    remote_host: str = "localhost"


@dataclass(frozen=True)
class DockerMount:
    """A bind mount to apply when a profile runs commands through Docker."""

    source: str
    target: str
    mode: str = "rw"


@dataclass(frozen=True)
class DockerSpec:
    """Profile defaults for running a command in Docker on the remote host."""

    image: str | None = None
    container: str | None = None
    workdir: str = "/workspace"
    mounts: list[DockerMount] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    gpus: str | None = None
    shm_size: str | None = None
    network: str | None = None
    args: list[str] = field(default_factory=list)
    rm: bool = True


@dataclass(frozen=True)
class SlurmSpec:
    """Profile defaults for ``rcc job submit`` (sbatch options).

    Every field is optional; ``None`` means "don't pass the flag, let the
    script's ``#SBATCH`` directive or the cluster default decide". CLI flags
    on ``job submit`` override these one field at a time.
    """

    partition: str | None = None
    qos: str | None = None
    requeue: bool | None = None  # True -> --requeue, False -> --no-requeue
    signal: str | None = None  # e.g. "B:USR1@120"


@dataclass(frozen=True)
class Profile:
    host: str
    remote_dir: str
    ssh_control_persist: str = "30m"
    ssh_control_dir: str = "~/.ssh/controlmasters"
    # Bastion hops are the norm on HPC; encapsulate them instead of relying on
    # an SSH-config dance the user has to remember (issue #2 P3).
    proxy_jump: str | None = None
    identity_file: str | None = None
    # Per-profile env defaults so serve scripts stop re-deriving constants
    # (TRITON_CACHE_DIR, redirected $HOME, ...). Honored by ``rcc run``.
    env: dict[str, str] = field(default_factory=dict)
    # Protect-list of remote-owned paths (logs/, cache/, *.safetensors, ...) that
    # survive even ``--mirror``. This is rccignore-with-teeth: the guard rail
    # lives in the tool, not the user's memory (issue #2 P1).
    keep_remote: list[str] = field(default_factory=list)
    # Default port-forward for ``rcc tunnel`` (issue #2 P3).
    tunnel: TunnelSpec | None = None
    # Optional Docker execution target for ``rcc run --docker``.
    docker: DockerSpec | None = None
    # Optional sbatch defaults for ``rcc job submit`` (partition, requeue, ...).
    slurm: SlurmSpec | None = None


@dataclass(frozen=True)
class Config:
    default: str
    profiles: dict[str, Profile] = field(default_factory=dict)


_REQUIRED = ("host", "remote_dir")


def load_config(path: Path) -> Config:
    try:
        raw = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: malformed TOML: {exc}") from exc
    except FileNotFoundError as exc:
        raise ConfigError(f"{path}: not found") from exc

    default = raw.get("default")
    if not isinstance(default, str) or not default:
        raise ConfigError(f"{path}: missing 'default' profile name")

    profiles_raw = raw.get("profiles", {})
    if not isinstance(profiles_raw, dict) or not profiles_raw:
        raise ConfigError(f"{path}: no profiles defined")

    profiles: dict[str, Profile] = {}
    for name, body in profiles_raw.items():
        if not isinstance(name, str) or not isinstance(body, dict):
            raise ConfigError(f"{path}: malformed profile entry")
        profiles[name] = _parse_profile(path, name, body)

    if default not in profiles:
        raise ConfigError(f"{path}: default profile '{default}' not defined")

    return Config(default=default, profiles=profiles)


def _parse_profile(path: Path, name: str, body: dict[str, Any]) -> Profile:
    for required in _REQUIRED:
        if required not in body:
            raise ConfigError(f"{path}: profile '{name}' missing required field '{required}'")
        if not isinstance(body[required], str) or not body[required]:
            raise ConfigError(f"{path}: profile '{name}' field '{required}' must be a string")

    optional: dict[str, str] = {}
    for key in ("ssh_control_persist", "ssh_control_dir", "proxy_jump", "identity_file"):
        value = body.get(key)
        if value is not None:
            if not isinstance(value, str) or not value:
                raise ConfigError(f"{path}: profile '{name}' field '{key}' must be a string")
            optional[key] = value

    env = _parse_env(path, name, body.get("env"))
    keep_remote = _parse_keep_remote(path, name, body.get("keep_remote"))
    tunnel = _parse_tunnel(path, name, body.get("tunnel"))
    docker = _parse_docker(path, name, body.get("docker"))
    slurm = _parse_slurm(path, name, body.get("slurm"))

    return Profile(
        host=body["host"],
        remote_dir=body["remote_dir"],
        env=env,
        keep_remote=keep_remote,
        tunnel=tunnel,
        docker=docker,
        slurm=slurm,
        **optional,
    )


def _parse_env(path: Path, name: str, raw: Any) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: profile '{name}' field 'env' must be a table")
    env: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ConfigError(f"{path}: profile '{name}' env entry {key!r} must be a string")
        # Env values are strings by definition; accept scalar numerics so
        # ``PORT = 8080`` reads naturally. Reject bools/arrays/tables to avoid
        # surprises (TOML ``true`` would otherwise become "True").
        if isinstance(value, bool) or isinstance(value, (list, dict)):
            raise ConfigError(f"{path}: profile '{name}' env entry {key!r} must be a string")
        env[key] = value if isinstance(value, str) else str(value)
    return env


def _parse_keep_remote(path: Path, name: str, raw: Any) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ConfigError(
            f"{path}: profile '{name}' field 'keep_remote' must be an array of glob strings"
        )
    return list(raw)


def _parse_tunnel(path: Path, name: str, raw: Any) -> TunnelSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: profile '{name}' field 'tunnel' must be a table")
    remote_port = raw.get("remote_port")
    if not isinstance(remote_port, int):
        raise ConfigError(f"{path}: profile '{name}' tunnel.remote_port must be an integer port")
    local_port = raw.get("local_port")
    if local_port is not None and not isinstance(local_port, int):
        raise ConfigError(f"{path}: profile '{name}' tunnel.local_port must be an integer port")
    remote_host = raw.get("remote_host")
    if remote_host is not None and (not isinstance(remote_host, str) or not remote_host):
        raise ConfigError(f"{path}: profile '{name}' tunnel.remote_host must be a string")
    return TunnelSpec(
        remote_port=remote_port,
        local_port=local_port,
        remote_host=remote_host if isinstance(remote_host, str) else "localhost",
    )


def _parse_docker(path: Path, name: str, raw: Any) -> DockerSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: profile '{name}' field 'docker' must be a table")

    image = _optional_string(path, name, raw, "docker.image")
    container = _optional_string(path, name, raw, "docker.container")
    if image and container:
        raise ConfigError(
            f"{path}: profile '{name}' docker.image and docker.container are mutually exclusive"
        )

    workdir = raw.get("workdir", "/workspace")
    if not isinstance(workdir, str) or not workdir:
        raise ConfigError(f"{path}: profile '{name}' docker.workdir must be a string")

    args = raw.get("args", [])
    if not isinstance(args, list) or not all(isinstance(item, str) for item in args):
        raise ConfigError(f"{path}: profile '{name}' docker.args must be an array of strings")

    rm = raw.get("rm", True)
    if not isinstance(rm, bool):
        raise ConfigError(f"{path}: profile '{name}' docker.rm must be a boolean")

    return DockerSpec(
        image=image,
        container=container,
        workdir=workdir,
        mounts=_parse_docker_mounts(path, name, raw.get("mounts")),
        env=_parse_docker_env(path, name, raw.get("env")),
        gpus=_optional_string(path, name, raw, "docker.gpus"),
        shm_size=_optional_string(path, name, raw, "docker.shm_size"),
        network=_optional_string(path, name, raw, "docker.network"),
        args=list(args),
        rm=rm,
    )


def _parse_slurm(path: Path, name: str, raw: Any) -> SlurmSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: profile '{name}' field 'slurm' must be a table")
    unknown = sorted(set(raw) - {"partition", "qos", "requeue", "signal"})
    if unknown:
        raise ConfigError(
            f"{path}: profile '{name}' slurm has unknown field(s) {', '.join(unknown)}; "
            "supported: partition, qos, requeue, signal"
        )
    requeue = raw.get("requeue")
    if requeue is not None and not isinstance(requeue, bool):
        raise ConfigError(f"{path}: profile '{name}' slurm.requeue must be a boolean")
    return SlurmSpec(
        partition=_optional_string(path, name, raw, "slurm.partition"),
        qos=_optional_string(path, name, raw, "slurm.qos"),
        requeue=requeue,
        signal=_optional_string(path, name, raw, "slurm.signal"),
    )


def _optional_string(path: Path, name: str, raw: dict[str, Any], key: str) -> str | None:
    field = key.split(".")[-1]
    value = raw.get(field)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{path}: profile '{name}' {key} must be a string")
    return value


def _parse_docker_mounts(path: Path, name: str, raw: Any) -> list[DockerMount]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ConfigError(f"{path}: profile '{name}' docker.mounts must be an array")
    mounts: list[DockerMount] = []
    for idx, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ConfigError(f"{path}: profile '{name}' docker.mounts[{idx}] must be a table")
        source = item.get("source")
        target = item.get("target")
        if not isinstance(source, str) or not source:
            raise ConfigError(
                f"{path}: profile '{name}' docker.mounts[{idx}].source must be a string"
            )
        if not isinstance(target, str) or not target:
            raise ConfigError(
                f"{path}: profile '{name}' docker.mounts[{idx}].target must be a string"
            )
        mode = item.get("mode", "rw")
        if mode not in {"ro", "rw"}:
            raise ConfigError(
                f"{path}: profile '{name}' docker.mounts[{idx}].mode must be 'ro' or 'rw'"
            )
        mounts.append(DockerMount(source=source, target=target, mode=mode))
    return mounts


def _parse_docker_env(path: Path, name: str, raw: Any) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: profile '{name}' docker.env must be a table")
    env: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ConfigError(f"{path}: profile '{name}' docker.env entry {key!r} must be a string")
        if isinstance(value, bool) or isinstance(value, (list, dict)):
            raise ConfigError(f"{path}: profile '{name}' docker.env entry {key!r} must be a string")
        env[key] = value if isinstance(value, str) else str(value)
    return env


def find_rcc_dir(start: Path) -> Path | None:
    """Walk up from start until a .rcc/ directory is found."""
    current = start.resolve()
    if current.is_file():
        current = current.parent
    while True:
        candidate = current / ".rcc"
        if candidate.is_dir():
            return candidate
        if current.parent == current:
            return None
        current = current.parent


def resolve_profile(
    start: Path,
    *,
    profile_name: str | None = None,
    host_override: str | None = None,
    remote_dir_override: str | None = None,
) -> Profile:
    rcc_dir = find_rcc_dir(start)
    if rcc_dir is None:
        raise ConfigError("no .rcc/ found (run 'rcc init')")

    cfg = load_config(rcc_dir / "config.toml")
    name = profile_name or cfg.default
    if name not in cfg.profiles:
        raise ConfigError(f"profile '{name}' not defined in {rcc_dir}/config.toml")

    profile = cfg.profiles[name]
    overrides: dict[str, str] = {}
    if host_override:
        overrides["host"] = host_override
    if remote_dir_override:
        overrides["remote_dir"] = remote_dir_override
    return dataclasses.replace(profile, **overrides) if overrides else profile


def profile_to_dict(profile: Profile) -> dict[str, Any]:
    """Stable, JSON-serializable view of a resolved profile (for ``--json``)."""
    return dataclasses.asdict(profile)


def get_field(profile: Profile, key: str) -> str:
    """Fetch a single profile field by dotted key for ``config --get``.

    Supports top-level fields (``host``, ``remote_dir``, ``proxy_jump",
    ``identity_file``, ``ssh_control_persist``, ``ssh_control_dir``) and the
    ``env.<NAME>`` / ``tunnel.<field>`` / ``docker.<field>`` / ``slurm.<field>``
    dotted forms so wrappers can read a single value without parsing free text.
    """
    if key.startswith("env."):
        env_key = key[len("env.") :]
        if env_key not in profile.env:
            raise ConfigError(f"env has no key {env_key!r}")
        return profile.env[env_key]
    if key.startswith("tunnel."):
        return _nested_field("tunnel", profile.tunnel, key[len("tunnel.") :])
    if key.startswith("docker."):
        sub = key[len("docker.") :]
        if sub.startswith("env."):
            if profile.docker is None:
                raise ConfigError("profile defines no docker")
            env_key = sub[len("env.") :]
            if env_key not in profile.docker.env:
                raise ConfigError(f"docker.env has no key {env_key!r}")
            return profile.docker.env[env_key]
        return _nested_field("docker", profile.docker, sub)
    if key.startswith("slurm."):
        return _nested_field("slurm", profile.slurm, key[len("slurm.") :])
    try:
        value = getattr(profile, key)
    except AttributeError as exc:
        raise ConfigError(f"unknown profile field {key!r}") from exc
    return _render(value)


def _nested_field(name: str, spec: Any, sub: str) -> str:
    """One field of a nested spec (``tunnel``/``docker``/``slurm``) for ``--get``."""
    if spec is None:
        raise ConfigError(f"profile defines no {name}")
    try:
        value = getattr(spec, sub)
    except AttributeError as exc:
        raise ConfigError(f"{name} has no field {sub!r}") from exc
    if isinstance(value, (dict, list)):
        raise ConfigError(f"{name}.{sub} is structured; use --json")
    return _render(value)


def _render(value: Any) -> str:
    """Scalar as unquoted text for ``--get``: unset -> empty, bool -> ``true``/``false``
    (lower-case so ``[ "$(rcc config --get slurm.requeue)" = true ]"` works in sh),
    anything else via ``str()``."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)
