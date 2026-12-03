# Running commands: run

> Reference page moved out of the README; the README keeps the
> quickstart and the everyday commands.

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

