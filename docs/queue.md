# Queueing runs: queue (`q`)

> Reference page moved out of the README; the README keeps the
> quickstart and the everyday commands.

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

