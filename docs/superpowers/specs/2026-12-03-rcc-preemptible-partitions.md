# rcc — Preemptible partitions: target them, survive them, retry them

**Status:** implemented (unreleased, on top of 0.3.2)
**Date:** 2026-12-03
**Owner:** xyao
**Predecessor:** [`2026-06-28-rcc-issues-2-3.md`](./2026-06-28-rcc-issues-2-3.md) — the `rcc job` lifecycle this builds on

## Summary

Preemptible (low-priority, spot-like) Slurm partitions trade queue wait for the
risk of being killed when a higher-priority job wants the nodes. Whether a
partition is preemptible, and what happens on preemption
(`PreemptMode=requeue|suspend|cancel`, QOS `GraceTime`), is cluster policy set by
the admin in `slurm.conf` — rcc does not and cannot change that. What rcc *can*
do is make such a partition a first-class target from the client side:

- **select it** — `-p/--partition`, `--qos`, `--requeue`/`--no-requeue`,
  `--signal` on `job submit`, with per-project defaults in `[profiles.X.slurm]`;
- **tell a preemption apart from a failure** — `job wait` classifies the job's
  *final* attempt, exits `125` for "preempted and not requeued", and never
  mistakes a signal kill (`ExitCode=0:SIG`) for success;
- **survive requeues while waiting** — one `wait` covers a job that Slurm
  requeued, and reports how many times it was preempted;
- **resubmit when the cluster doesn't requeue** — `job submit --retry-on-preempt N`;
- **find the partitions** — `job partitions [--json]`.

Looking into this also surfaced two real bugs in `job wait` (below) that bit
regardless of preemption.

## Gap analysis (before this work)

| Gap | What the code did | Effect |
|---|---|---|
| Preempted == success | `parse_outcome` read the `RETURN` half of sacct's `0:15` and `outcome_to_exit_code` returned it | `job wait` **exited 0** for a preempted job; same for `CANCELLED by <uid>` |
| Requeued jobs misread | `parse_outcome` took the **first** sacct row | preempt → requeue → `COMPLETED` was reported as `PREEMPTED` |
| No partition choice from the CLI | `job submit` had no `-p`/`--qos`/`--requeue`/`--signal` | edit `#SBATCH` headers or fall back to `rcc run -s 'sbatch ...'` |
| No project-level default | no profile field for sbatch options | flags on every invocation |
| `[env]` not honored by `job submit` | README promised it; the code only used it in `rcc run` | doc/impl mismatch (fixed here) |
| No retry | — | hand-rolled `squeue`/`sacct` polling loops |
| No discovery | — | no way to see which partitions are preemptible |

## Design decisions

### `job wait` exit-code contract (L1)

```
0     COMPLETED — even if preempted and requeued on the way (preempted_count tells)
125   PREEMPTED on the final attempt: the job is gone and needs a resubmit
124   --timeout elapsed (the timeout(1) convention)
N     the job's recorded exit code
128+S killed by signal S (sacct ExitCode 0:S) — the shell convention
1     finished, not COMPLETED, no usable code
```

`125` was picked to stay clear of `0`, `124` (timeout), `127` (Slurm missing) and
the job's own code. GNU `timeout(1)` reserves 125 only for its own internal
failure, so a collision is practically nil. The point is that a wrapper can
resubmit on *exactly* this condition without parsing stderr.

Slurm's `ExitCode` is `RETURN:SIGNAL`; a bare `0` therefore means "ended
normally" only when the signal half is also `0`. `outcome_to_exit_code` now maps
`0:S` to `128+S` and lets a non-zero return code win over the signal half.

### `sacct -X`, and the *last* row is the outcome

`sacct_outcome_argv` runs `sacct -X -j ID -n -P --format=State,ExitCode,Reason`.
`-X` (`--allocations`) drops the `.batch`/`.extern` step rows so every line is an
attempt of the job itself. A requeued job (Slurm `--requeue`, or the partition's
`PreemptMode=requeue`) gets **one row per attempt under the same JobID, in
chronological order**, so:

- the **last** row is the final outcome (`COMPLETED` after a preemption is a success);
- `PREEMPTED` rows before it are counted into `preempted_count`;
- `attempts` is the number of allocation rows.

`job wait`'s poll loop needed no change for requeue: a requeued job reappears as
`PENDING` in `squeue`, so "wait until it leaves the queue" already spans attempts.

`JobOutcome` gained `signal`, `reason`, `preempted_count`, `attempts` and a
`preempted` property (final state starts with `PREEMPTED`; prefix match because
sacct appends detail to some states). `status --json` rows gained a `preempted`
flag next to `ok`.

### Pass-through flags (L0)

`submit_argv` prepends `--partition=`, `--qos=`, `--requeue`/`--no-requeue` and
`--signal=` before the pre-existing options. sbatch command-line options override
the script's `#SBATCH` directives, so a script can be retargeted at a preemptible
partition without editing it. `requeue` is tri-state — `None` omits the flag and
leaves the cluster default alone; the default varies by Slurm version and site,
so rcc never assumes it.

### `[profiles.X.slurm]` (L2)

```toml
[profiles.myhost.slurm]
partition = "preempt"
qos = "preempt"
requeue = true          # only for scripts that resume from a checkpoint
signal = "B:USR1@120"   # SIGUSR1 N s before the kill: checkpoint, then exit
```

`SlurmSpec` mirrors `TunnelSpec`/`DockerSpec`: all fields optional, parsed with
type checks, CLI flags override one field at a time (`--no-requeue` beats
`requeue = true`). Two deliberate choices:

- **Unknown fields are rejected** (`reque = true` is a hard error). tunnel/docker
  silently ignore unknown keys; for `slurm` a silently dropped `requeue` would be
  dangerous, so the table is closed.
- **`[env]` is now layered under `--extra-env`** in `job submit`, as the README
  had promised all along.

`rcc config --get slurm.partition` / `slurm.requeue` work through the same
`get_field` path, whose three copies of nested-spec lookup were folded into one
`_nested_field` helper. Booleans render as lower-case `true`/`false` (for
`slurm.requeue` and the pre-existing `docker.rm`) so
`[ "$(rcc config --get slurm.requeue)" = true ]` works in `sh`.

### `job wait --json` (L3)

`--json` prints `{job_id, exit_code, timed_out, on, outcome{...}}` on stdout and
**keeps the exit code of text mode**; the human hint still goes to stderr. Unlike
`rcc status --json` (which exits 0 so wrappers can parse it), `job wait` is a
control-flow primitive — the exit code *is* the product — so the JSON is additive,
not a replacement. `outcome` is `null` while the job is still in the queue
(`--on` reached, or timed out). Field names inside `outcome` match the
`status --json` rows (`exit_code` is the job's return code, `signal` the signal).

### `--retry-on-preempt N`: Slurm's requeue first, a client loop as fallback

The loop (`submit_with_retry`) is submit → `wait_outcome` → if `125` and budget
remains, sleep `--backoff` and resubmit; a real failure stops at once. Each
attempt prints its own `Submitted batch job <id>` on stdout, progress notes go to
stderr, and the final exit code follows the table above (`125` = retries
exhausted). It is idempotent per attempt, so a laptop that slept just re-runs the
same command.

It is explicitly the *fallback*: where the cluster allows `--requeue`, Slurm's
own requeue is preferred — it survives the client disconnecting and keeps the
JobID. `-W/--wait` is rejected with `--retry-on-preempt` because `sbatch --wait`
cannot tell a preemption from a success. `submit()` was split into
`submit_result() -> SubmitResult(exit_code, job_id)` so the loop learns the
JobID without re-parsing its own output.

### `job partitions [NAME] [--json]`

Parses `scontrol show partition -o` (one `Key=Value` line per partition) into
`PartitionInfo{name, default, state, max_time, preempt_mode, priority_tier,
preemptible}`. `preemptible` is derived **only** from `PreemptMode` (anything
but `OFF`/`NO`): when this Slurm version doesn't report it on partitions, the
value is `null` rather than a guess, and `priority_tier` is left as the hint
(under `preempt/partition_prio` the lower tiers are the ones that lose).

## How to use it

```bash
rcc job partitions                                   # which partitions are preemptible?
rcc job submit train.sh -p preempt --requeue --signal B:USR1@120
rcc job wait 524614                                  # 0 = done, 125 = preempted, not requeued
rcc job wait 524614 --json | jq .outcome.preempted_count

# or make it the project default:
# [profiles.myhost.slurm]
# partition = "preempt"
# requeue = true
rcc job submit train.sh

# clusters that don't allow --requeue / cap requeues:
rcc job submit train.sh -p preempt --retry-on-preempt 5 --backoff 30
```

The contract with the script (which only the user can make true — hence
`--requeue` is opt-in): it resumes from a checkpoint on restart, and it traps the
`--signal` (`USR1`) to write one before Slurm kills it.

## Testing strategy

Business logic stays in pure functions in `slurm.py`/`config.py`; the SSH boundary
is mocked. Fixtures mirror real sacct/scontrol output:

- `parse_outcome` against `PREEMPTED|0:15|Priority`, `CANCELLED by 1000|0:9`,
  multi-row requeue output, the older two-column form, blank lines;
- `outcome_to_exit_code` for every branch of the exit-code table;
- `wait_outcome` across a `RUNNING → PENDING → gone` requeue and the `-X` argv;
- `submit_with_retry` with scripted `run_remote_capture` sequences for
  preempted-then-completed, retries exhausted, real failure, sbatch failure, N=0;
- `parse_partitions` against a realistic three-partition `scontrol -o` block,
  including a partition without `PreemptMode` and an unparsable tier;
- CLI: flag pass-through and profile layering via patched `slurm.submit`,
  `--json` payload + preserved exit code, `--retry-on-preempt` routing and the
  `-W` rejection, `job partitions` text/JSON;
- config: `[slurm]` parsing, type errors, unknown-field rejection, `get_field`,
  lower-case booleans, `rcc init` template.

## Assumptions to verify on a live scheduler

1. `sacct -X` lists a requeued job's attempts **chronologically** (first attempt
   first). The last-row rule depends on it; `preempted_count`/`attempts` do not.
2. `scontrol show partition -o` reports `PreemptMode=` on this cluster's Slurm.
   If not, `preemptible` is `null` by design; the feature still works as a
   partition lister and the tier hint remains.

Both are the first things to check the day this meets a real preemptible queue.

## Not done / follow-ups

- Done after the merge of `origin/main`: the Slurm backend of `rcc queue`
  (`slurm_queue.add_argv`) now applies the profile's `[slurm]` table through
  `slurm.spec_options()`, with `queue_sbatch_options` winning per option name
  rather than relying on sbatch's last-occurrence behaviour. `job list` also
  gained `Reason` etc. from that side.
- `job list`/`job list --json` still carry no `Reason` column (a requeued job
  shows up as `PENDING` with `Reason=Priority`); cheap to add to the paired
  `SQUEUE_JSON_FORMAT`/`SQUEUE_JSON_FIELDS` if wanted.
- `typer.BadParameter` raised inside a command is reported by `_wrap` as a generic
  error (exit 1), not as a usage error (exit 2). Pre-existing; the new
  `--requeue --no-requeue` conflict follows the same convention.
- `--retry-on-preempt` does not (yet) fold its per-attempt outcomes into a
  `--json` summary; the exit code and the stderr notes are the interface.
- Rank-aware `job tail --rank N` remains deferred as before (needs a multi-node job).

## Module layout (changes since 0.3.2)

```
src/rcc/
├── config.py               # SlurmSpec, _parse_slurm, _nested_field/_render (lower-case bools)
├── slurm.py                # PREEMPTED_EXIT_CODE, JobOutcome(+signal/reason/counts), sacct -X,
│                           # WaitResult/wait_outcome, requeue_note/describe_failure,
│                           # outcome_to_dict/wait_result_to_dict, SubmitResult/submit_result,
│                           # submit_with_retry, PartitionInfo/parse_partitions/format_partitions
├── commands/job.py         # submit (+partition/qos/requeue/signal/retry flags, profile layering),
│                           # wait (+--json), partitions
├── commands/config_cmd.py  # slurm in text output, --get slurm.*
└── commands/init.py        # commented [profiles.default.slurm] example
```
