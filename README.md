# rcc

Remote cluster controller. Generalizes the classic `ssh host "cd dir && cmd"` +
`rsync project/ host:dir/` workflow into a small CLI with per-project config.

## Install

```bash
uv tool install remote-cluster-controller
# or
pipx install remote-cluster-controller
```

Both install the `rcc` command.

## Quickstart

```bash
cd my-project
rcc init
# edit .rcc/config.toml to set host and remote_dir
rcc push --dry-run
rcc push
rcc run -- nvidia-smi
rcc run -t -- htop
rcc run -s 'squeue -u $USER | head'   # shell snippet: pipelines, $vars survive
rcc run --env EPOCHS=10 -- python train.py
rcc run --docker -- python train.py   # run through the profile's remote Docker target
rcc shell
rcc pull jobs/results/                 # fetch just that subtree (bypasses rccignore)
rcc ps                                  # what each configured cluster is running, one view
rcc ledger                              # what this project launched where, so far
rcc status
rcc close
```

## Configuration

`.rcc/config.toml` (per project, gitignored):

```toml
default = "myhost"

[profiles.myhost]
host = "myhost"
remote_dir = "/abs/path/on/remote"
# Bastion hop / explicit key (encapsulate instead of an SSH-config dance):
# proxy_jump = "bastion.example.com"
# identity_file = "~/.ssh/id_ed25519"

# Remote-owned paths to protect from --delete/--mirror (rccignore-with-teeth):
# keep_remote = ["logs/", "cache/", "*.safetensors", "last_service.env"]

# Optional coordination settings for a shared GPU host.
# gpu_lock = "/tmp/rcc-gpu{N}.lock"       # {N} = GPU index; omit {N} for one host-wide lock
# deny_gpus = [2]

# Default concurrency for `rcc queue` on this host (task-spooler's TS_SLOTS);
# `rcc q slots N` overrides it live.
# queue_slots = 2

# Which scheduler backs `rcc queue` here: "auto" (default; Slurm when the host
# has sbatch, else rcc's built-in dispatcher), "ssh", or "slurm".
# queue_backend = "slurm"
# Extra sbatch flags for the Slurm queue backend, appended after the [slurm]
# defaults below and winning per option (time, account, ...).
# queue_sbatch_options = ["--time=4:00:00"]

# Per-profile env defaults, honored by `rcc run` and `rcc job submit`:
[profiles.myhost.env]
TRITON_CACHE_DIR = "/scratch/cache"

# Default sbatch options for `rcc job submit` and the Slurm backend of `rcc queue`;
# CLI flags and queue_sbatch_options override per field.
# requeue is only safe for scripts that resume from a checkpoint:
[profiles.myhost.slurm]
partition = "preempt"
qos = "preempt"
requeue = true
signal = "B:USR1@120"   # SIGUSR1 N seconds before the kill: checkpoint then exit

# Default port-forward for `rcc tunnel`:
# [profiles.myhost.tunnel]
# remote_port = 8080
# local_port = 18080        # optional; defaults to remote_port
# remote_host = "localhost" # optional; set to a compute node to reach a service there

# Optional Docker target for `rcc run --docker`.
# Docker runs on the SSH remote host, so images and mount sources are resolved
# there, not on your laptop.
[profiles.myhost.docker]
image = "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"
workdir = "/workspace"
gpus = "all"
shm_size = "16g"
network = "host"

[[profiles.myhost.docker.mounts]]
source = "{remote_dir}"
target = "/workspace"
mode = "rw"

[[profiles.myhost.docker.mounts]]
source = "/scratch/datasets"
target = "/data"
mode = "ro"

[profiles.myhost.docker.env]
HF_HOME = "/workspace/.cache/huggingface"
```

Per-command overrides: `--profile`, `--host`, `--remote-dir`.
Excludes: edit `.rcc/rccignore` (gitignore syntax).

### User-level profiles

Put shared SSH settings in `~/.config/rcc/config.toml` (or
`$XDG_CONFIG_HOME/rcc/config.toml` when `XDG_CONFIG_HOME` is an absolute path).
For example:

```toml
default = "beverin"

[profiles.beverin]
host = "beverin"
identity_file = "~/.ssh/id_ed25519"
```

In each project, set its own working directory in `.rcc/config.toml`:

```toml
[profiles.beverin]
remote_dir = "/scratch/my-project"
```

The project file overrides individual keys, including keys inside tables such
as `env`. Lists are replaced as a whole. CLI overrides take precedence over
both files. Set `default` in either file, or use `--profile` to choose among
multiple profiles.

One key goes the other way: a `remote_dir` set in the user file replaces the
project's. A committed config cannot know every user's scratch directory, so
its `remote_dir` is the shared default and a personal one wins; `--remote-dir`
still wins over both.

`rcc --profile beverin job list`, `job status`, and `job tail` also work
outside a project. If `remote_dir` is omitted, they run from the remote login
directory. Use `job tail --file /absolute/path/to/slurm.log` for logs stored
elsewhere. Submitting jobs and running project commands requires a configured
`remote_dir` or `--remote-dir`. File sync also requires a local `.rcc/`.

### SSH connections

RCC reuses an active OpenSSH ControlMaster from your SSH configuration when the
profile's host or alias resolves to its socket. On a host that requires 2FA,
open the configured master with `ssh <alias>` and use that alias as the
profile's `host`. RCC uses its own control socket when the configured master
is unavailable. `rcc status` checks both sockets, and `rcc close` closes the
RCC-managed master.

### Machine-readable config

`rcc config` prints the resolved profile. For automation:

```bash
rcc config --json                    # stable JSON object of the resolved profile
rcc config --get host                # single value, unquoted
rcc config --get remote_dir
rcc config --get env.TRITON_CACHE_DIR
rcc config --get tunnel.remote_port
rcc config --get docker.image
rcc config --get docker.workdir
rcc config --get docker.env.HF_HOME
rcc config --get slurm.partition
rcc config --get slurm.requeue         # true / false / empty (unset); bools are lower-case
```

This lets wrappers drop fragile `sed`/regex parsing of free text.

## Sync: push / pull

```bash
rcc push --dry-run            # whole project; quiet by default, -v for everything
rcc push --delete             # bounded sync; --mirror is the dangerous one
rcc pull jobs/results/        # one subtree, bypassing rccignore
```

Deletion safety (`--keep-remote`, profile `keep_remote`), scoped transfers and
the dry-run output: [`docs/sync.md`](docs/sync.md).

## Running commands: run

```bash
rcc run -- nvidia-smi                 # exec-style: tokens passed verbatim
rcc run -s 'squeue -u $USER | head'   # shell snippet: pipelines, $vars, quotes survive
rcc run --env EPOCHS=10 -- python train.py
rcc run --docker -- python train.py   # through the profile's Docker target
rcc run --detach --name sweep -- python train.py   # tmux session; rcc bg logs/wait/stop
rcc run --gpus 0,1 --wait-idle-gpus -- python train.py   # on a shared GPU host
```

The full reference — Docker execution, `--result-json` (streaming + capture),
detached runs (`rcc bg`), shared GPU hosts and `rcc gpus` — is in
[`docs/run.md`](docs/run.md).

## Queueing runs: queue (`q`)

```bash
rcc q add --name sweep -- python train.py   # FIFO with concurrency slots
rcc q ps && rcc q wait sweep && rcc q logs sweep -f
rcc q add -b slurm -- python train.py       # same verbs; Slurm owns the scheduling
```

Slots, dependencies, GPU allocation at dispatch time, the Slurm backend and the
profile knobs (`queue_slots`, `queue_backend`, `queue_sbatch_options`) are in
[`docs/queue.md`](docs/queue.md).

## Port-forwarding: tunnel

```bash
rcc tunnel                            # uses the profile [tunnel] defaults
rcc tunnel --remote-port 8080         # ...or specify explicitly
rcc tunnel --remote-port 8080 --remote-host head01 --local-port 18080
```

`rcc tunnel` opens a local port-forward using the SSH ControlMaster for the
profile. Ctrl-C closes the tunnel.

## Slurm jobs (`rcc job`)

```bash
rcc job submit train.sh -p preempt --requeue --signal B:USR1@120
rcc job list --start && rcc job status 524614 --json
rcc job wait 524614          # 0 = done, 125 = preempted and not requeued, 124 = timeout
rcc job partitions           # which partitions are preemptible
```

All verbs, the `--json` records, `--retry-on-preempt`, and the
preemptible-partition workflow (checkpoint contract, `[slurm]` defaults):
[`docs/slurm.md`](docs/slurm.md).

## What's running where: ps (`rcc ps`)

```bash
rcc ps                      # every profile this project configures: tmux runs + queue/Slurm jobs
rcc ps --profile beverin    # one host; -l adds finished jobs, --json for wrappers
rcc ledger                  # what this project launched where (the local .rcc/ledger.jsonl)
```

Hosts are probed in parallel and an unreachable one is reported in place. The
per-profile view, the ledger's fields and the retry-on-preempt record:
[`docs/ps.md`](docs/ps.md).

## Exit codes

One contract across every verb, so wrappers branch on the code instead of
parsing stderr:

| Code | Meaning |
|---|---|
| `0` | success (`job wait`: the job `COMPLETED`, even after requeues) |
| `1` | unexpected error, or a failed job with no usable exit code |
| `2` | usage or configuration error — a bad flag combination/value (typer's own option errors included), missing or malformed `.rcc/config.toml`, a profile without a `remote_dir` the verb needs, or an operation the backend refuses (`q slots` on Slurm) |
| `124` | `--timeout` elapsed (`job wait`, `bg wait`, `q wait`): the `timeout(1)` convention |
| `125` | `job wait` / `job submit --retry-on-preempt`: the job was preempted and not requeued |
| `127` | a required tool is missing — `sbatch`/`tmux` on the remote host, or `ssh`/`rsync` locally without paramiko |
| `N` | the remote command's own exit code (ssh, rsync, sbatch; `job wait` returns the job's) |
| `128+S` | a process ended by signal `S` (sacct's `ExitCode` `0:S`), the shell convention |

## Roadmap / not yet implemented

Tracked in the issue tracker; the four originally-deferred asks from issues #2/#3
are now implemented (run tee, detached tmux runs, `job wait`, `status --json`),
and `rcc queue` covers the task-spooler feature set (FIFO, slots, dependency
chains, dispatch-time GPU slots, logs/wait/stop/clear) on top of rcc's own
dispatcher or, with `--backend slurm`, the cluster scheduler (validated against a
live Slurm on Alps; see the queue design doc).
What remains is one piece of Slurm-specific parsing:
- **Rank-aware Slurm logs** (`job tail --rank N`, distributing across the job's
  node list) — issue #2 P2. Needs a multi-node job to validate the node/rank
  mapping; deferred until testable against one.

`rcc config --json`, `rcc status --json`, **and** `rcc job list/status --json`
*are* available.

## Releasing (maintainers)

Releases are published to PyPI via [**trusted publishing**](https://docs.pypi.org/trusted-publishers/) (OIDC): no API tokens are stored anywhere. A GitHub Actions workflow (`.github/workflows/release.yml`) builds the sdist + wheel and publishes under the `pypi` environment, where PyPI trusts it by repository + workflow filename + environment.

### One-time setup (PyPI web UI)

Only the PyPI project owner can do this. Go to
<https://pypi.org/manage/project/remote-cluster-controller/settings/publishing/>,
under **Add a publisher → GitHub**, and register:

| Field | Value |
|---|---|
| Owner | `ResearchComputer` |
| Repository | `remote-cluster-controller` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

(The `Environment name` must match the `environment: pypi` line in the workflow.)

Until this is done, the first publish run will fail at the `Publish to PyPI` step
with a clear PyPI error about an unknown publisher.

Optional hardening: under the repo's **Settings → Environments → `pypi`**, add a
required reviewer so every publish needs a manual approval.

### Cutting a release

The git tag drives the release and **must match** the `version` in
`pyproject.toml` (a workflow step enforces this, so a mismatch fails fast
instead of publishing the wrong version):

```bash
# 1. bump version in pyproject.toml and src/rcc/__init__.py
# 2. commit, then:
git tag v0.3.2
git push origin v0.3.2
```

Pushing the tag triggers the workflow. Watch it:

```bash
gh run watch
```

There is also a `workflow_dispatch` trigger (Actions tab → Run workflow) for
re-runs; it publishes whatever `version` is in `pyproject.toml` on the selected
branch.

## Design

See the design docs for the full picture:

- [`docs/superpowers/specs/2026-04-23-rcc-design.md`](docs/superpowers/specs/2026-04-23-rcc-design.md) — original v1 design.
- [`docs/superpowers/specs/2026-06-28-rcc-issues-2-3.md`](docs/superpowers/specs/2026-06-28-rcc-issues-2-3.md) — issues #2 & #3: automation ergonomics, sync safety, lifecycle verbs, and a condensed usage tour.
- [`docs/superpowers/specs/2026-11-30-rcc-queue.md`](docs/superpowers/specs/2026-11-30-rcc-queue.md) — `rcc queue`: task-spooler semantics, the built-in dispatcher, and Slurm as a switchable backend.
- [`docs/superpowers/specs/2026-12-03-rcc-preemptible-partitions.md`](docs/superpowers/specs/2026-12-03-rcc-preemptible-partitions.md) — preemptible partitions: the `job wait` exit-code contract, `[slurm]` defaults, retries, `job partitions`.
- [`CHANGELOG.md`](CHANGELOG.md) — what changed in each release.

Reference pages: [`docs/sync.md`](docs/sync.md), [`docs/run.md`](docs/run.md), [`docs/queue.md`](docs/queue.md), [`docs/slurm.md`](docs/slurm.md).
