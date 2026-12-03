# What's running where: ps, and the launch ledger

> Reference page for `rcc ps` and `rcc ledger`; the README keeps the
> quickstart and the everyday commands.

A project's `config.toml` often names several hosts — a Slurm login node, a GPU
box on the built-in queue, another one with tmux runs. Checking what each was
running meant one `rcc bg ps` / `rcc q ps --profile X` / `rcc job list
--profile X` per host, and remembering which profile was which; nothing on the
laptop recorded what a project had launched where once the tmux session was
gone and the queue had been cleared. Two commands close that gap: `rcc ps`
reads the hosts, `rcc ledger` reads the local record.

## `rcc ps`: every configured cluster, one view

```bash
rcc ps                      # every profile this project configures
rcc ps --profile beverin    # just one
rcc ps -l                   # include finished queue/Slurm jobs
rcc ps --json               # machine-readable, for wrappers
```

```
$ rcc ps
/home/me/rill

beverin (default) · beverin.example.com:/scratch/rill · ssh open · queue ssh
  tmux   sweep-1733000000             created Tue Dec  3 10:00:00 2026  attached 0
  queue        7  running   prep                     -
  queue        8  pending   train                    any:2       7

alps · alps.example.com:/users/me/rill · ssh open · queue slurm
  queue   524614  running   eval                     -
  queue   524620  pending   ablation                -

sgs · sgs.example.com:/data/rill · ssh closed
  ! SSH authentication or connection failed for sgs.example.com: ... timed out
```

One section per profile. The header names the host and directory, whether the
ControlMaster is open, and which queue backend the host resolved to. The rows
are the host's tmux sessions (`rcc run --detach`) and its queue (`rcc q` — the
built-in dispatcher, or Slurm when the host has `sbatch`), in the same columns
`rcc q ps` uses.

How it behaves when things go wrong:

- Hosts are probed **in parallel**; one that is unreachable is reported in
  place (the `!` line) instead of failing the whole view, and rcc does not wait
  on a second SSH timeout to ask it about tmux.
- A host whose queue cannot answer (no `python3` for the dispatcher) still
  shows its tmux rows; the queue error is listed beside them.
- A profile with nothing to show says `nothing running`, so you can tell
  "idle" from "could not ask".

Scope is *this project's* clusters: the profiles its own `.rcc/config.toml`
names, resolved through the user-level file as usual. A user-level profile the
project never mentions is not one of its hosts (`rcc bg ps` still lists every
configured profile). With no project at all, the user config's profiles stand
in. `--profile`/`--host`/`--remote-dir` narrow to one profile like everywhere
else.

`--json` is `{project, default, profiles: [{profile, host, remote_dir,
ssh_open, backend, sessions: [{name, created, attached}], jobs: [...the q ps
rows...], errors: [...]}]}`.

## `rcc ledger`: what this project launched where

Every `rcc run --detach`, `rcc q add` and `rcc job submit` appends one JSON
line to `.rcc/ledger.jsonl` — time, profile, host, name or job id, the command
as typed, the flags that explain its fate. Days later that still answers "what
did I start from this project, and where" after the tmux session is gone and
the queue has been cleared.

```bash
rcc ledger                  # the whole record, newest last
rcc ledger --tail 10        # just the last ten launches
rcc ledger --profile beverin
rcc ledger --json
```

```
$ rcc ledger
/home/me/rill/.rcc/ledger.jsonl — 3 entries

TIME                PROFILE      KIND    REF          COMMAND
2026-12-03 10:00:00 beverin      detach  train-1733   python train.py --epochs 10
2026-12-03 10:05:00 beverin      queue   7 eval       python eval.py
2026-12-03 11:00:00 alps         slurm   524614       ablate.sh
```

What a line holds, per kind:

| Field | `detach` | `queue` | `slurm` |
|---|---|---|---|
| `profile`, `host`, `remote_dir` | the resolved profile | same | same |
| `name` | the sanitized tmux name | the job name | — |
| `id` | — | queue id | JOBID (`null` under `--wait`, which streams) |
| `command` | argv, or the `-s` snippet verbatim | same, as typed (not the docker/bash wrapper) | the script |
| `cwd`, `gpus` | as given | as given | — |
| `docker` | image, when the run went through one | image | — |
| `env` | the `--env` flags only | same | `--extra-env` only |
| `env_file` | the file's *path* (its contents may hold tokens) | same | — |
| `after` | — | `--after` refs | — |
| `dependency`, `partition`, `qos`, `requeue`, `signal`, `retry_on_preempt` | — | — | the sbatch choices in effect |

Profile `[env]` is not copied — it lives in `config.toml`. With
`job submit --retry-on-preempt`, every attempt is its own job with its own
JOBID, and each gets a line.

Writing is best-effort: by the time the line is written the task is already
running remotely, so a failed write is logged, never raised. A launch rcc could
not start (tmux refused, sbatch rejected the script) leaves no line. The file
is under `.rcc/`, hence local and gitignored; delete it to start over.
