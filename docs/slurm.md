# Slurm jobs (`rcc job`)

> Reference page moved out of the README; the README keeps the
> quickstart and the everyday commands.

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

