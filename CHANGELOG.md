# Changelog

Notable changes to `rcc`. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
a version appears here when its git tag is cut (see README → Releasing). Design notes for the
larger pieces are in the README (→ Design).

## [0.5.0] — unreleased

### Added

- **Pilot node bookkeeping.** The pilot sbatch carries `--no-kill`; an attempt whose stderr has an
  `srun`/`slurmstepd` line blaming one of its nodes (node failure, failed task launch, step
  cancelled due to node failure, node not ready) marks that node bad for the rest of the pilot run
  and is recorded *interrupted*, so the task re-runs on a good node. A command's own non-zero exit
  never marks a node. New `node` event; the heartbeat carries `occupancy` (tasks, exclusivity, free
  GPUs per node) and `bad_nodes`.
- **`rcc ps` lists pilots** on Slurm hosts with per-node occupancy (`excl`/`busy`/`free`/`bad`,
  task ids, free GPUs); `-l` adds idle spools; `--json` gains `pilots`. `rcc pilot status` prints
  the same node lines.
- `rcc pilot start --wait [--timeout S]` blocks until the pilot is RUNNING and prints its node list.

### Changed

- `rcc q wait --pilot` exits `125` when the task was interrupted and neither a live dispatcher nor a
  queued `rcc-pilot-<name>` job is left to re-run it (it used to wait forever). While the pilot is
  requeued or a successor is queued, it keeps waiting.
- A pilot also exits when its queued tasks need more good nodes or GPUs per node than it has, not
  only when they no longer fit the walltime.

## [0.4.0] — unreleased

### Added

- **Pilot jobs** (`rcc pilot start|status|stop|list`, `rcc q add|ps|logs|wait|stop --pilot NAME`,
  `rcc ledger --pilot NAME`): one Slurm allocation whose dispatcher runs queued tasks back to back
  with `srun --overlap`. Tasks declare `--nodes`, `--gpus` (per node), `--time`, `--exclusive`,
  `--head`, `--owner`, `--preflight`, `--image`; dispatch is FIFO per owner and round-robin across
  owners, with conservative backfill; tasks that do not fit the remaining walltime wait for the next
  pilot. SIGTERM (preemption, requeue, scancel) re-queues running tasks at the head as the next
  attempt (`RCC_TASK_ATTEMPT`); finished tasks never re-run. State is an append-only `events.jsonl`
  plus per-attempt stdout/stderr/status files on the shared filesystem. Optional auto-resubmit
  respects per-partition limits from `[profiles.X.pilot.limits.<partition>]`.
- **`rcc queue` / `rcc q`** — a task-spooler-style FIFO on the remote host: concurrency slots,
  dependencies, GPU allocation at dispatch time, host-wide GPU locks, a dispatcher shipped as
  Python source (the host needs only `python3`). `--backend slurm` turns `add` into
  `sbatch --wrap` and maps `ps`/`wait`/`stop`/`logs` onto squeue/sacct/scancel/tail.
  `queue_slots`, `queue_backend`, `queue_sbatch_options` configure it per profile.
- **User-level profiles** (`~/.config/rcc/config.toml`): a profile can live outside a project and
  may omit `remote_dir`; verbs that need one refuse instead of falling back to `.`.
- **Shared GPU hosts**: `rcc run --gpus 0,1` selects and locks host GPUs, `--wait-idle-gpus`
  waits for them, profile `gpu_lock` / `deny_gpus` set policy, `rcc gpus` lists claims.
- `rcc run --detach --docker`; `rcc push --filter-file`.
- **Preemptible partitions**, end to end:
  - `job submit -p/--partition`, `--qos`, `--requeue`/`--no-requeue`, `--signal`; per-project
    defaults in `[profiles.X.slurm]` (also honored by the queue's Slurm backend, with
    `queue_sbatch_options` winning per option).
  - `job wait` exits `125` for "preempted and not requeued", notes requeued jobs on stderr, and
    `--json` prints a summary with the same exit code.
  - `job submit --retry-on-preempt N [--backoff S]` resubmits while the job keeps getting
    preempted without a requeue (for clusters that do not allow `--requeue`).
  - `job partitions [NAME] [--json]` lists partitions and whether they are preemptible.
- `job list --start` (pending start estimates); `job update --dependency`.
- **`rcc ps`**: every profile the project configures, one view — tmux sessions from `run --detach`
  plus the queue (`q`, whichever backend the host resolves to) as an aligned table; finished jobs are
  left out unless `-l` (a line says how many). Hosts probed in parallel; an unreachable one is
  reported in place instead of failing the view. `-l`, `--json`. On a terminal each cluster is a
  colored chip (stable per host), `ssh closed`/errors red, job states green/yellow/red, n/a cells
  dim; a pipe drops every escape code, `NO_COLOR` the color, `rcc --no-color` everything. Same
  styling in `q ps`.
- **`rcc logs <job id> [-f]`**: every `run --detach`, `q add` and `job submit` gets an eight-character
  id unique across clusters, printed at launch, kept in the ledger and shown by `rcc ps`; `rcc logs`
  resolves it to the host and file and follows stdout+stderr until the job ends (id, unique prefix or
  `last`). The detach/queue wrappers default `PYTHONUNBUFFERED=1` so teed Python output is not
  lumped.
- **`rcc ledger`**: every `run --detach`, `q add` and `job submit` appends a line to
  `.rcc/ledger.jsonl` (time, profile, host, name/JOBID, command as typed, the flags that explain
  its fate; `--retry-on-preempt` records each attempt). `--tail`, `--profile`, `--json`. Writing is
  best-effort; a launch that never started leaves no line.
- README: an exit-code table; a Design section with the decisions behind the queue/GPU work and
  preemptible partitions.

### Fixed

- `job wait` reported a **preempted** (or `CANCELLED by <uid>`) job as success: sacct's
  `ExitCode` `0:SIG` was read as `0`. Signal kills now map to `128+SIG`.
- A job that was preempted, requeued and then completed was classified by its *first* attempt;
  the final attempt is what counts (`sacct -X`, last row). The queue's remote follow script had
  the same first-row bug and stopped following a requeued job too early.
- `job status --json` returned `[]` when sacct failed.
- `job list --json` read `CANCELLED by 1000` as "still in progress".
- `job tail` on a profile without `remote_dir` silently looked in the home directory.
- `rcc config` text output never showed `queue_slots` / `queue_backend` / `queue_sbatch_options`.
- A whitespace-only `-s` snippet crashed detached-run naming.
- `rcc q add --gpus 0,1 --gpu-lock <path>` with a path **without `{N}`** never dispatched: the
  dispatcher expanded the host-wide lock once per GPU index and its second `flock` on that same
  file contested the first, so the job sat pending forever. The lock is now taken once, as
  `rcc run` already did (issue #16).
- rcc failed on every command when installed with **typer >= 0.26** (`No module named 'click'`):
  `rcc.cli` imported `click`, which typer used to pull in and now vendors. rcc no longer imports
  it, usage errors still exit `2` on either typer, and a test keeps every rcc import within the
  declared dependencies (issue #15).

### Changed

- **README is the single reference again.** The `docs/` reference pages (sync, run, queue, slurm,
  ps/ledger) are folded back into it as full sections and the design specs are condensed into its
  Design section; `docs/` is removed. The specs' full text stays in the git history.
- Usage errors exit `2` everywhere (typer's own option errors included). A missing tool on the
  host (`sbatch`, `tmux`, `python3`) is reported as `127` with a hint, judged from the command's
  own exit instead of a `command -v` round trip before every verb.
- `rcc config --get` prints booleans as `true` / `false`.
- `job submit` honors the profile's `[env]`, as the README had always claimed.
- The "missing command" error of `rcc queue add` now matches `rcc run`'s wording.
- Internals: one Slurm state table (`rcc.slurm_states`), and `rcc.slurm` is a package
  (`formats` → `wait` → `submit`, plus `status` and `partitions`) with the old module's names
  re-exported; `rcc.runplan.plan_run` and `rcc.queue.plan_job` hold the option matrices of
  `run` / `queue add` as pure functions; `push` and `pull` share one transfer procedure; the
  `--profile/--host/--remote-dir` options and the profile resolver are declared once.
- Tests reach the SSH transport through one seam (`rcc.ssh.run_remote*`), scripted by the
  `fake_remote` / `fake_rsync` fixtures; `ensure_remote_path` goes through that seam too
  instead of building its own ssh invocation.

## [0.3.2]

- PyPI trusted publishing (OIDC).

## [0.3.1]

- Quiet rsync output by default; `-v` restores the live progress and stats.

## [0.3.0]

- Automation ergonomics: `--delete` (bounded) vs `--mirror`, `--keep-remote`, `run --result-json`,
  `run -s`, `run --env`/`--env-file`/`--cwd`, `rcc job submit/list/status/tail/cancel/wait`,
  `--json` on `config`/`status`/`job list`/`job status`, `rcc tunnel`, richer profiles
  (`env`, `proxy_jump`, `identity_file`, `keep_remote`, `tunnel`).
- Non-SLURM long runs: `rcc run --detach` + `rcc bg ps/logs/attach/wait/stop`; selective
  `push`/`pull` by path.

## [0.1.1]

- `rcc job` and `rcc run -s` (issue #1).

## [0.1.0]

- First release: `init`, `push`/`pull`, `run`, `shell`, `status`/`close`, `config`, per-project
  profiles with CLI overrides.
