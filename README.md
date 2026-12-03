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
rcc push                             # whole project → remote
rcc push jobs/sweep                  # just a subpath (bypasses rccignore)
rcc pull                             # whole remote → project
rcc pull jobs/sweep/                 # fetch a subtree even if it's in rccignore
rcc pull jobs/sweep/ ./out/          # ...reconstructed under ./out/
rcc push --no-ignore                 # bypass rccignore for a whole-project transfer
rcc push --include '*.bin'           # extra include globs
rcc push --no-ignore --filter-file ctx.rules   # rsync merge rules: an allowlist
```

`--filter-file` (repeatable) reads rsync filter rules in merge syntax —
`+ pattern` include, `- pattern` exclude, `P pattern` protect — and applies them
before `rccignore`, so a build-context allowlist such as
`+ /src/***/`, `- /src/*/tests/`, `+ /meta/docker/***`, `+ /pyproject.toml`,
`- *` works when paired with `--no-ignore`. The rules need rsync on PATH.

### Output: quiet by default (issue #6)

`push`/`pull` no longer dump rsync's progress bar and stats block at you. A
real transfer prints a single summary line:

```
$ rcc push
Pushed 42 files (12.34MB sent) → alpha:/srv/app/
$ rcc pull
Pulled 1 file (35B received) → alpha:/srv/app/
```

Pass `-v`/`--verbose` (a root flag, before the subcommand) to see everything
rsync prints — the live progress bar, per-file list, and full stats:

```
$ rcc -v push
sending incremental file list
...
```

`--dry-run` output is unaffected (it was already concise). On failure the rsync
stderr tail is surfaced so you don't need `--verbose` just to see *why*.

### Deletion safety

The default is **non-destructive**. There are two distinct deletion modes:

- `--delete` — bounded sync: deletes remote/local files *inside the non-ignored
  transfer scope* that have vanished from the source. Excluded files are spared.
- `--mirror` — **dangerous** full mirror: also removes rccignore-excluded files
  (`--delete-excluded`). Use this only when you truly want local→remote mirroring.

`--keep-remote GLOB` (repeatable) and the profile-level `keep_remote = [...]`
list protect job-owned paths — `logs/`, `cache/`, `*.safetensors`,
`last_service.env` — from **both** modes. The guard rail lives in the tool, not
your memory.

```bash
rcc push --delete                     # safe bounded sync
rcc push --mirror --keep-remote 'logs/'   # full mirror, but never touch logs/
```

### Clear dry-runs

`--dry-run` no longer buries deletions in a wall of `f.f.....` lines. Deletions
get their own section so a destructive transfer can't hide:

```
$ rcc pull --delete --dry-run
Dry run for /srv/app/
Would DELETE:
  - jobs/old.txt
  - cache/v3/
Would RECEIVE (download):
  + jobs/new.txt
```

## Running commands: run

```bash
rcc run -- nvidia-smi                 # exec-style: tokens passed verbatim
rcc run -s 'a && b | c'              # shell snippet: pipelines, $vars, quotes survive
rcc run --env EPOCHS=10 --env GPU=0 -- python train.py   # remote env (repeatable)
rcc run --env-file .env -- python serve.py               # load KEY=VAL lines
rcc run --cwd /scratch/run -- bash job.sh                # override working dir
rcc run -t -- htop                    # allocate a PTY
```

`--env` layers on top of the profile's `[env]` defaults, removing the
injection-fragile `KEY=VAL cmd` hand-quoting wrappers used to need.

### Docker execution on the remote host

`rcc run --docker` wraps the same remote command in `docker run` or
`docker exec` on the SSH remote host. This keeps the daily command terse while
the stable image, mounts, container workdir, GPU flags, and container env live in
`.rcc/config.toml`.

```bash
rcc run --docker -- python train.py --epochs 10
rcc run --docker -s 'python train.py 2>&1 | tee train.log'
rcc run --docker-image my-debug-image -- bash
rcc run --docker-container devbox --docker-workdir /workspace -- python -V
```

With the profile above, `rcc run --docker -- python train.py` executes roughly:

```bash
ssh myhost 'cd /abs/path/on/remote && docker run --rm \
  --gpus all \
  --shm-size 16g \
  --network host \
  --mount type=bind,src=/abs/path/on/remote,dst=/workspace \
  --mount type=bind,src=/scratch/datasets,dst=/data,readonly \
  --workdir /workspace \
  --env TRITON_CACHE_DIR=/scratch/cache \
  --env HF_HOME=/workspace/.cache/huggingface \
  pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime \
  python train.py'
```

Important semantics:

- The Docker image is resolved by Docker on the remote machine. If the image
  only exists locally, push it to a registry or load it on the remote first.
- Docker mount sources are remote-host paths. `{remote_dir}` expands to the
  resolved profile `remote_dir`; `{cwd}` expands to the effective remote working
  directory.
- Profile `[env]` values are still exported in the remote shell and are also
  passed into the container. `[docker.env]` is container-only and wins over
  profile env. CLI `--env` wins over profile env, and `--docker-env` wins last
  inside the container.
- `--docker-image` and `--docker-container` are mutually exclusive. Image mode
  uses `docker run --rm`; container mode uses `docker exec`.
- `--detach --docker` wraps the same `docker run` in the tmux session, with or
  without `--gpus`: without, the container's output lands in `.rcc-runs/<name>.log`
  like any detached run; with `--gpus`, the GPU supervisor creates and starts the
  container.

For one-off overrides:

```bash
rcc run --docker-image img \
  --docker-workdir /app \
  --docker-mount '{remote_dir}:/app:ro' \
  --docker-gpus all \
  -- pytest
```

### Streaming + captured output together (tee)

A long-standing snag for wrappers: plain streaming shows output live but
discards the text; plain capture buffers everything so the call looks hung.
`--result-json PATH` tees — output streams to your terminal *and* rcc writes a
structured result to `PATH` on exit:

```bash
rcc run --result-json /tmp/r.json -- srun python train.py   # live output now
# then: {"returncode": 0, "stdout": "...", "stderr": "...", "command": [...]}
```

A wrapper using `subprocess.run(argv)` (streaming) gets the live output, then
reads `/tmp/r.json` for the authoritative exit code + full captured text.

### Detached runs for non-SLURM hosts (`--detach` + `rcc bg`)

`rcc job` is Slurm-only; on a plain SSH host there used to be no built-in way
to launch a long command detached and reattach. Now there is — backed by tmux,
so it survives disconnects:

```bash
rcc run --detach --name sweep -- python train.py   # launch in a tmux session
rcc bg ps                                          # list rcc-launched sessions
rcc bg logs sweep -f                               # tail the captured log
rcc bg attach sweep                                # attach to the live session
rcc bg wait sweep                                  # block until it exits (exit code)
rcc bg stop sweep                                  # kill it
```

State lives under `remote_dir/.rcc-runs/<name>.{log,status}`, so it survives
disconnects and can be pulled back. Requires `tmux` on the remote (auto-detected;
exit `127` with a hint if missing). The `--name` is optional (auto-generated);
`logs`/`attach`/`wait`/`stop` default to the sole running session if you omit it.
This removes the hand-rolled tmux orchestration every non-SLURM consumer needed.

### Shared GPU hosts

```bash
rcc run --docker --gpus 0,1 --wait-idle-gpus -- python train.py
rcc run --detach --name sweep --gpus 0,1 --wait-idle-gpus \
  --idle-checks 3 --idle-interval 120 --idle-memory-mib 256 -- python train.py
rcc gpus
rcc gpus --json
```

`--gpus` selects host GPU indices from `nvidia-smi` and locks each selected
GPU for the run. `--wait-idle-gpus` polls until all selected GPUs are unlocked,
have no compute processes, and are at or below the memory threshold for the
configured number of consecutive checks. The defaults are three checks,
120 seconds between checks, and 256 MiB per GPU. A run using `--gpus` alone
fails if a selected GPU is already locked.

Users coordinating on the same host need a common lock path. The default is
`/tmp/rcc-gpu{N}.lock`, where `{N}` is the GPU index. Set `gpu_lock` in the
profile or pass `--gpu-lock` to both `run` and `gpus` for a custom path. A
path **without** `{N}` is a host-wide lock: every run takes that one file
whatever indices it selected, so `rcc run --gpus 0,1` waits behind a plain
`flock <path>` held by a hand-written launcher, and that launcher's `flock`
waits behind rcc. `rcc gpus` then reports every GPU as claimed by that run
(the JSON `claim.gpus` lists the indices it actually uses).
`rcc gpus` reports device usage and active claims, including owner, session,
image, and start time when available. Locks coordinate launches that use the
same lock path. The idle checks also detect compute processes from other
launchers.

GPU coordination requires `python3` and `nvidia-smi` on the remote host.
Managed Docker runs create an image-based container for the selected GPUs.
The profile's `deny_gpus` list reserves indices from GPU-managed runs.

## Queueing runs: queue (`q`)

[task-spooler](https://github.com/justanhduc/task-spooler)-style FIFO queue that
runs either on rcc's own built-in dispatcher (hosts without a scheduler) or on
the cluster's Slurm — same verbs either way (`rcc queue` and its `rcc q` alias
are the same commands):

```bash
rcc q add --name prep -- python preprocess.py     # enqueue; returns an id
rcc q add --after prep -- python train.py         # dependency on a job
rcc q add --gpus any:2 -- python train.py         # GPUs allocated at dispatch
rcc q ps                                          # queued / running overview
rcc q ps -l --json                                # include finished, machine-readable
rcc q logs 3 -f                                   # follow a job's output
rcc q wait 3                                      # block; exit code is the job's
rcc q slots 2                                     # allow two concurrent jobs
rcc q stop 3                                      # cancel a queued or running job
rcc q clear                                       # drop finished jobs from the list
```

How it differs from task-spooler:

- **Concurrency slots** (`ts -S`): `rcc q slots N` on the remote, or a per-profile
  default with `queue_slots = N` in `.rcc/config.toml`.
- **Dependencies** (`ts -D`/`-d`): `--after ID|name|last`, repeatable. A job
  starts once every dependency has left the queue, so a cancelled parent still
  unblocks its children.
- **GPU slots** (`ts -g`): `--gpus any:N` claims N idle GPUs from `nvidia-smi` at
  *dispatch* time (not submit time), `--gpus 0,1` pins indices. GPU-holding jobs
  keep their slot blocked while waiting, exactly like the FIFO, and `deny_gpus`
  from the profile is enforced. Composes with `--docker` via a placeholder that
  the dispatcher rewrites into `--gpus device=...`.
- **Output**: each job writes `remote_dir/.rcc-runs/<name>.{log,status}`, the
  same files `rcc bg` and `rcc pull` use, so captured output and exit codes come
  back with the usual `pull`/`logs`/`wait` verbs.

Jobs run under a small dispatcher on the remote host (debug it in the
foreground with `rcc q daemon`). It is started automatically by `rcc q add`, one
per `remote_dir`, and idles out after a few minutes with an empty queue. It never
dispatches the same job twice (an exclusive lock guards it), and jobs that
outlive a dispatcher restart are re-adopted instead of being reported as failed.
`rcc q kill-server` stops it, taking running jobs down with it.

A queued job means exactly what the same `rcc run` would have meant: it accepts
`--env`, `--env-file`, `--cwd`, `-s`, and the Docker flags, and its command line
is stored as an argv (no shell rewriting), with `rcc pull`/`rcc bg` still
usable afterwards.

### The same verbs, on Slurm

If the host has `sbatch`, the queue drives the cluster scheduler instead of the
built-in dispatcher — same commands, no second vocabulary:

```bash
rcc q add --name sweep -- python train.py   # becomes `sbatch --wrap ...`
rcc q add --after 524614 -- python eval.py  # --dependency=afterany:524614
rcc q add --gpus any:2 -- python train.py   # --gres=gpu:2
rcc q ps -l --json                          # squeue + recent sacct, one schema
rcc q ps -l -n 0                            # ...or the whole sacct window
rcc q logs sweep -f                         # tails .rcc-runs/sweep.log
rcc q wait sweep                            # sacct's exit code, 124 on --timeout
rcc q stop 524615                           # scancel
```

Selection is `--backend auto|ssh|slurm` on every verb (`-b`), defaulting to the
profile's `queue_backend`, then to `auto`: Slurm when `command -v sbatch`
resolves on the host, otherwise rcc's dispatcher. `rcc q ps -b all` merges both
views with a `BACKEND` column, which is what you want mid-migration.

What changes, and why:

- `add` builds an `sbatch --wrap` job: env exports, `cd`, then `exec <argv>`, so
  the batch exit status is your command's, which is what `sacct`'s `ExitCode`
  reports back through `q wait`. `--output`/`--error` point at
  `.rcc-runs/<name>.log`, so `q logs`, `rcc bg logs` and `rcc pull` keep working.
- The profile's `[slurm]` table (partition, qos, requeue, signal) applies to queue
  tasks exactly as to `job submit`; `queue_sbatch_options` (time, account,
  constraint, ...) is appended after it and wins per option — rcc does not grow a
  flag for every `sbatch` option. Leave `requeue` off unless queued commands are
  safe to restart from scratch.
- `--gpus` must be `any:N` (`--gres=gpu:N`); Slurm picks the devices, so pinned
  indices are rejected instead of silently ignored. Inside Docker the GPU token
  becomes `device=${CUDA_VISIBLE_DEVICES}`, expanded by Slurm's allocation at
  run time.
- Slurm owns three things rcc will not fake: **slots** (`q slots` explains why),
  **`--all` cancellation** (refused — it would `scancel` jobs rcc never
  submitted; use `q ps` and name the ids), and **history** (`q clear` is a no-op
  because accounting lives in `sacct`).
- Dependencies use `afterany`, matching the dispatcher's semantics: a failed or
  cancelled parent still unblocks its children.
- `q ps -l` lists the newest 20 finished jobs (`-n` changes that, `0` shows the
  whole window). The window is the account's, not rcc's, so on a shared cluster
  an uncapped `-l` is hundreds of rows of work rcc never submitted.
- `q logs -f` ends when Slurm reports a terminal state *and* the log has stopped
  growing. On clusters whose login nodes cache directory entries for tens of
  seconds (`/users` on Alps, for instance) a batch node's writes show up late;
  exiting the moment `sacct` says `COMPLETED` would drop a short job's whole
  output. Expect the follow to linger a few seconds past the exit.

## Port-forwarding: tunnel

```bash
rcc tunnel                            # uses the profile [tunnel] defaults
rcc tunnel --remote-port 8080         # ...or specify explicitly
rcc tunnel --remote-port 8080 --remote-host head01 --local-port 18080
```

`rcc tunnel` opens a local port-forward using the SSH ControlMaster for the
profile. Ctrl-C closes the tunnel.

## Slurm jobs (`rcc job`)

For HPC login nodes running Slurm, `rcc job` wraps the common verbs so you
never have to shell-quote a `--format=` value, a `$USER`, or a pipeline (the
friction that motivated this command — see issue #1).

```bash
rcc job submit train.sh --extra-env EPOCHS=10   # sbatch, prints the JOBID
rcc job submit train.sh -W --dependency afterok:524614   # block until done + chain after a prior job
rcc job submit train.sh -p preempt --requeue --signal B:USR1@120   # preemptible partition, see below
rcc job list                                     # squeue for your user
rcc job list --json                              # ...as structured records for wrappers
rcc job list --start --json                      # include pending-job start estimates
rcc job update 524615 --dependency afterok:524614  # update an existing job's dependency
rcc job status 524614                            # sacct -j <id> (fixed format)
rcc job status 524614 --json                     # ...as structured records (main + steps)
rcc job tail 524614 -f                           # tail -f slurm-524614.out
rcc job wait 524614                              # poll until done, exit with job's code
rcc job wait 524614 --on RUNNING                 # ...or until it reaches a state
rcc job wait 524614 --json                       # ...same facts as JSON, same exit code
rcc job cancel 524614                            # scancel
rcc job partitions                               # which partitions are preemptible
rcc job partitions --json                        # ...as structured records
```

Notes:

- A missing `sbatch`/`tmux`/`python3` on the host is reported as exit `127`
  with a hint, judged from the command's own exit — no extra `command -v`
  round trip before each verb. SSH connection failures show the SSH
  diagnostic. `job tail` reads the log directly.
- The `job list` table and JSON output contain the same jobs. JSON includes
  `Reason`, `TimeLimit`, `StartTime`, `Dependency`, `Account`, `SubmitTime`,
  and `NumNodes`. `--start` adds start estimates for pending jobs and shows
  `StartTime` in the table. Unavailable start times are `null` in JSON.
- In `job list --json`, `ok` is `true` for completed jobs, `false` for
  terminal failures, and `null` for jobs still in progress. `job status --json`
  includes each accounting row, including job steps such as `524614.batch`;
  each row with a `State` gains an `ok` and a `preempted` flag. Accounting rows
  include integer `exit_code` and `signal` fields when Slurm reports a return
  code and signal.
- `job submit` passes `-p/--partition`, `--qos`, `--requeue`/`--no-requeue` and
  `--signal` straight to sbatch. sbatch command-line options override the
  script's `#SBATCH` directives, so you can retarget a script at a preemptible
  partition without editing it. The profile's `[slurm]` table supplies the
  defaults for these (and `[env]` for `--extra-env`); flags win per field.
- `job submit --retry-on-preempt N [--backoff SECONDS]` submits, waits with
  rcc, and resubmits up to `N` more times while the job ends `PREEMPTED` without
  a requeue. Each attempt prints its own JOBID; progress notes go to stderr. The
  exit code is the final job's: `0`, `125` if the retries ran out, or the job's
  own failure code (which stops the loop at once). Not combinable with `-W`.
- `job submit -W/--wait` blocks until the job finishes and `rcc` exits with the
  job's exit code — closing the submit→monitor loop in one command. `--dependency`
  passes `--dependency=<TYPE:JOBID>` straight to sbatch for chaining (e.g.
  `afterok:524614`).
- `job tail` reads `slurm-<JOBID>.out` inside `remote_dir` by default. Pass
  `--file NAME` for jobs that set a custom `--output`.
- `job wait` polls `squeue` until the job leaves the queue, then classifies the
  final state via `sacct`: exits `0` on `COMPLETED`, the job's exit code on
  failure, `125` if the job was **preempted and not requeued**, `124` on timeout.
  `--on STATE` returns early (e.g. once `RUNNING`). A job killed by a signal
  (`ExitCode` `0:SIG`) maps to the shell's `128+SIG`, never to `0`. Unlike
  `sbatch --wait`, it surfaces the job's outcome without minutes-long silence.
  `--json` prints `{job_id, exit_code, timed_out, on, outcome{state, ok, preempted,
  preempted_count, attempts, exit_code, signal, reason}}` on stdout and keeps the
  same exit code, so a wrapper gets both control flow and detail.
- `job partitions [NAME] [--json]` parses `scontrol show partition -o` into
  rows with `name`, `default`, `state`, `max_time`, `preempt_mode`, `priority_tier`
  and a derived `preemptible` (true for anything but `PreemptMode=OFF`; `null`
  when your Slurm doesn't report `PreemptMode` on partitions — then compare
  `priority_tier` instead: under `preempt/partition_prio` the lower tiers lose).

For one-off Slurm commands that aren't wrapped, use the shell-string mode of
`rcc run`, which also sidesteps the quoting problem:

```bash
rcc run -s 'sacct -j 524614 --format=JobID,State,Elapsed,ExitCode,Reason'
```

### Preemptible partitions

Preemptible (low-priority, spot-like) Slurm partitions trade queue wait for the
risk of being killed when a higher-priority job wants the nodes. Whether a
partition is preemptible, and what happens on preemption (`PreemptMode=`
`requeue`/`suspend`/`cancel`), is cluster policy configured by the admin — rcc
does not change that; it makes the partition usable from your side:

```bash
# 1. Target the partition and let Slurm requeue the job after each preemption.
rcc job submit train.sh -p preempt --requeue --signal B:USR1@120

# ...or make that the project default once, in .rcc/config.toml:
# [profiles.myhost.slurm]
# partition = "preempt"
# requeue = true
# signal = "B:USR1@120"
rcc job submit train.sh

# 2. Wait. A requeued job keeps its JOBID, so one `wait` covers all attempts.
rcc job wait 524614
echo $?    # 0 = COMPLETED (maybe after preemptions), 125 = preempted and NOT requeued
```

The contract with your script (only you can make it true — hence `--requeue`
is opt-in, never implied):

- The script **resumes from a checkpoint** when it restarts. With `--requeue`,
  Slurm re-runs it from the top after every preemption; a script that cannot
  resume just burns the allocation again.
- `--signal B:USR1@N` asks Slurm to send `SIGUSR1` to the batch shell `N`
  seconds before the job is killed (time limit, and preemption on clusters with
  `PreemptSendUserSignal`). Trap it and save a checkpoint:

  ```bash
  #!/bin/bash
  #SBATCH -p preempt
  trap 'python train.py --checkpoint-now; exit 100' USR1
  python train.py --resume-from-latest
  ```

- Don't rely on `--requeue` being the default: it varies by Slurm version and
  cluster. Pass it explicitly, or `--no-requeue` if a restart would be harmful.

`job wait` reads `sacct -X` (one row per attempt) and takes the **last** one, so
a job preempted twice and then `COMPLETED` is a success — with a stderr note
`job N was preempted 2x and requeued before finishing` so the preemptions are
never silent. On clusters that don't let you `--requeue` (or cap the number of
requeues), let rcc do the resubmitting — it needs only the exit code:

```bash
rcc job submit train.sh -p preempt --retry-on-preempt 5 --backoff 30
# Submitted batch job 524614
# job 524614 was preempted (Reason=Priority) and not requeued; resubmitting (attempt 2 of 6) in 30s   (stderr)
# Submitted batch job 524690
# ... exits 0 once a job COMPLETED, 125 if all 5 retries were preempted too, or the job's own failure code
```

The loop is idempotent per attempt, so if your laptop sleeps you just re-run the
same command. If the cluster allows `--requeue`, still prefer it over a
client-side loop: the retry then survives the disconnect and keeps the JOBID.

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
