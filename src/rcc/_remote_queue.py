"""Standalone queue dispatcher sent to the remote host as Python source.

Backs ``rcc queue`` (alias ``rcc q``): a task-spooler-style FIFO queue with
concurrency slots, dependencies, and dispatch-time GPU allocation. It is shipped
to the remote host with ``python3 -c <source> MODE <json>`` — the same trick
:mod:`rcc._remote_gpu` uses — so the remote only needs ``python3`` (no rcc, no
daemon install, no root).

State lives under ``<remote_dir>/.rcc-queue/`` (inside the project dir, so it is
covered by ``keep_remote`` guard rails and visible to ``rcc pull``)::

    pending/<id>.json    # waiting; FIFO by numeric id
    running/<id>.json    # dispatched; carries pid/started/gpus
    done/<id>.json       # terminal; carries exit_code/state/ended
    stop/<id>.stop       # cancellation request, applied by the dispatcher
    slots                # integer concurrency limit
    next_id              # monotonically increasing submit counter
    submit.lock          # flock serializing id allocation
    daemon.lock          # flock held by the single live dispatcher
    daemon.json          # pid + start time of the live dispatcher

Job stdout/stderr and exit codes land in ``<remote_dir>/.rcc-runs/<name>.{log,
status}`` — the same artifacts ``rcc run --detach`` produces — so ``rcc bg
logs``, ``rcc pull`` and the GPU claims reported by ``rcc gpus`` all keep
working for queued runs.

Two properties worth knowing:

* Each dispatched job is launched as ``bash -lc`` with the tee/``PIPESTATUS``
  wrapper from :mod:`rcc.bg`, which writes ``<name>.status`` itself. A job's
  outcome therefore survives a dispatcher restart, and the dispatcher only has
  to reap for slot accounting.
* GPU locks are acquired **at dispatch time** (not at submit time) and the
  holding file descriptors are inherited by the job process, so the claim
  survives a dispatcher crash while the job runs, and ``rcc gpus`` still shows
  the owner.
"""

import contextlib
import datetime
import fcntl
import json
import os
import shlex
import signal
import stat
import subprocess
import sys
import tempfile
import time

QUEUE_DIR = ".rcc-queue"
RUN_DIR = ".rcc-runs"
DEFAULT_SLOTS = 1
DEFAULT_GPU_LOCK = "/tmp/rcc-gpu{N}.lock"
GPU_TOKEN = "@@RCC_GPUS@@"
POLL_SECONDS = 2.0
IDLE_TIMEOUT = 300.0
KILL_GRACE = 10.0

PENDING, RUNNING, DONE, STOP = "pending", "running", "done", "stop"


# ------------------------------- small helpers ------------------------------ #


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _qdir(root):
    return os.path.join(root, QUEUE_DIR)


def _sub(root, *parts):
    return os.path.join(_qdir(root), *parts)


def _job_file(root, state, jid):
    return _sub(root, state, "%06d.json" % jid)


def _stop_file(root, jid):
    return _sub(root, STOP, "%06d.stop" % jid)


def _log_path(root, name):
    return os.path.join(root, RUN_DIR, name + ".log")


def _status_path(root, name):
    return os.path.join(root, RUN_DIR, name + ".status")


def _ensure_dirs(root):
    for child in (PENDING, RUNNING, DONE, STOP):
        os.makedirs(_sub(root, child), exist_ok=True)


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return None


def _write_json(path, data):
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _read_int(path, default=None):
    try:
        with open(path, encoding="utf-8") as stream:
            return int(stream.read().strip())
    except (OSError, ValueError):
        return default


def _write_text(path, text):
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(text)


@contextlib.contextmanager
def _flock(path):
    """Exclusive flock on ``path``; yields True when acquired, False otherwise."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError:
            yield False
            return
        yield True
    finally:
        os.close(fd)


def _ids(root, state):
    """Numeric job ids in ``state``, ascending (FIFO order)."""
    found = []
    with contextlib.suppress(FileNotFoundError):
        for entry in os.listdir(_sub(root, state)):
            stem, ext = os.path.splitext(entry)
            if ext == ".json" and stem.isdigit():
                found.append(int(stem))
    return sorted(found)


def _all_ids(root):
    return sorted(set(_ids(root, DONE)) | set(_ids(root, RUNNING)) | set(_ids(root, PENDING)))


def _load_jobs(root, state):
    for jid in _ids(root, state):
        job = _read_json(_job_file(root, state, jid))
        if job is not None:
            job.setdefault("id", jid)
            yield jid, job


def _locate(root, ref):
    """Resolve ``ref`` (numeric id or job name) to ``(id, job, state)``.

    Names resolve to the most recent job carrying that name, so a re-used name
    keeps pointing at the newest submission.
    """
    text = str(ref).strip()
    if text.isdigit():
        jid = int(text)
        for state in (RUNNING, PENDING, DONE):
            job = _read_json(_job_file(root, state, jid))
            if job is not None:
                job.setdefault("id", jid)
                return jid, job, state
        return None, None, None
    best = None
    for state in (DONE, RUNNING, PENDING):
        for jid, job in _load_jobs(root, state):
            if job.get("name") == text and (best is None or jid > best[0]):
                best = (jid, job, state)
    return best if best is not None else (None, None, None)


def _last_id(root):
    ids = _all_ids(root)
    return ids[-1] if ids else None


def _pid_alive(pid):
    """Liveness check that also treats a zombie as gone.

    Adopted jobs are not our children, so a dead one is normally reaped by init;
    when it is still attached to a live parent it lingers as a zombie, which
    ``kill(pid, 0)`` happily reports as alive.
    """
    if not isinstance(pid, int):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            stat = handle.read()
    except OSError:
        return True
    fields = stat.rsplit(b")", 1)[-1].split()
    return not (fields and fields[0] == b"Z")


def _kill_group(pid, signum):
    if not isinstance(pid, int):
        return
    with contextlib.suppress(OSError):
        os.killpg(os.getpgid(pid), signum)
        return
    with contextlib.suppress(OSError):
        os.kill(pid, signum)


# --------------------------------- submit ---------------------------------- #


def _next_id(root):
    path = _sub(root, "next_id")
    current = _read_int(path, 1) or 1
    existing = _all_ids(root)
    jid = max(current, (existing[-1] + 1) if existing else 1)
    _write_text(path, str(jid + 1))
    return jid


def _resolve_refs(root, refs):
    resolved = []
    for ref in refs:
        text = str(ref).strip()
        if text in ("last", "-1"):
            jid = _last_id(root)
            if jid is None:
                raise ValueError("--after last: the queue is empty")
        elif text.isdigit():
            jid = int(text)
            if _locate(root, jid)[0] is None:
                raise ValueError("no queued job with id %s" % jid)
        else:
            jid = _locate(root, text)[0]
            if jid is None:
                raise ValueError("no queued job named %r" % text)
        if jid not in resolved:
            resolved.append(jid)
    return resolved


def _unique_name(root, name):
    base, suffix = name, 1
    while True:
        live = any(
            (_read_json(_job_file(root, state, jid)) or {}).get("name") == name
            for state in (PENDING, RUNNING)
            for jid in _ids(root, state)
        )
        if not live and not os.path.exists(_status_path(root, name)):
            return name
        suffix += 1
        name = "%s-%d" % (base, suffix)


def _op_submit(options):
    root = options["root"]
    _ensure_dirs(root)
    job = dict(options["job"])
    if not job.get("name"):
        raise ValueError("queue job needs a name")
    with _flock(_sub(root, "submit.lock")) as acquired:
        if not acquired:
            raise ValueError("could not lock the queue's submit lock")
        # Two jobs sharing a name would share .rcc-runs/<name>.log; keep the
        # queue's artifacts one-per-job by suffixing instead of clobbering.
        job["name"] = _unique_name(root, job["name"])
        jid = _next_id(root)
        job["id"] = jid
        job["created"] = _now()
        job["after"] = _resolve_refs(root, options.get("after") or [])
        _write_json(_job_file(root, PENDING, jid), job)
    return {"id": jid, "name": job["name"], "after": job["after"]}


# ------------------------------- dispatcher -------------------------------- #


def _read_slots(root, default):
    slots = _read_int(_sub(root, "slots"), None)
    if slots is None or slots < 1:
        return max(1, int(default or DEFAULT_SLOTS))
    return min(slots, 256)


def _read_status(root, name, fallback=None):
    value = _read_int(_status_path(root, name), None)
    return fallback if value is None else value


def _write_status(root, name, code):
    os.makedirs(os.path.dirname(_status_path(root, name)), exist_ok=True)
    _write_text(_status_path(root, name), str(code))


def _wrapper(root, job, command, env):
    log = _log_path(root, job["name"])
    status = _status_path(root, job["name"])
    exports = "".join(f"export {key}={shlex.quote(str(value))}; " for key, value in env.items())
    work = shlex.quote(job.get("cwd") or root)
    # Same shape as rcc.bg: tee the run and record PIPESTATUS[0], so the exit
    # code reaches .rcc-runs/<name>.status even if the dispatcher dies.
    # PYTHONUNBUFFERED defaults on before the job's env, so the job can override.
    return (
        "set -o pipefail; "
        f"mkdir -p -- {shlex.quote(os.path.dirname(log))}; "
        'export PYTHONUNBUFFERED="${PYTHONUNBUFFERED-1}"; '
        f"{exports}"
        f"cd -- {work}; "
        f"( set -euo pipefail; {command} ) 2>&1 | tee -a -- {shlex.quote(log)}; "
        f"printf '%s' \"${{PIPESTATUS[0]}}\" > {shlex.quote(status)}"
    )


def _materialize(command, claim):
    tokens = []
    for token in command:
        if str(token) == GPU_TOKEN:
            if claim is None:
                raise ValueError("command carries a GPU placeholder but the job requested no GPU")
            tokens.append("device=" + ",".join(str(index) for index in claim["indices"]))
        else:
            tokens.append(str(token))
    return " ".join(shlex.quote(token) for token in tokens)


def _finalize(root, job, code, *, state="done", claim=None, error=None):
    jid = job["id"]
    if isinstance(code, int) and code < 0:
        code = 128 - code  # normalize a signal death to the shell's 128+N
    record = dict(job)
    record.update({"state": state, "ended": _now(), "exit_code": code})
    record["ok"] = bool(state == "done" and code == 0)
    if error:
        record["error"] = error
    if code is not None:
        with contextlib.suppress(OSError):
            _write_status(root, job["name"], code)
    _release_gpus(claim)
    _write_json(_job_file(root, DONE, jid), record)
    for stale in (
        _job_file(root, PENDING, jid),
        _job_file(root, RUNNING, jid),
        _stop_file(root, jid),
    ):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(stale)
    return record


def _deps_ready(job, jid, pending, running):
    for dep in job.get("after") or []:
        if dep >= jid:
            return False  # cannot depend on a later job
        if dep in pending or dep in running:
            return False
    return True


def _launch(root, children, job, *, deny=()):
    """Dispatch one job. Returns True when a slot was consumed."""
    jid = job["id"]
    claim = None
    if job.get("gpus"):
        try:
            claim = _gpu_claim(root, job, deny=deny)
        except _GpuWait:
            return False  # no slot for it yet; leave it pending
        except ValueError as exc:
            _finalize(root, job, None, state="failed", error=str(exc))
            return True
    env = dict(job.get("env") or {})
    command = _materialize(job.get("command") or ["bash", "-l"], claim)
    if claim is not None:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(index) for index in claim["indices"])
    wrapper = _wrapper(root, job, command, env)
    log = _log_path(root, job["name"])
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "a", encoding="utf-8") as stream:
        stream.write("# rcc queue %d %s started %s\n" % (jid, job["name"], _now()))
    record = dict(job)
    record.update(
        {"state": RUNNING, "started": _now(), "gpus": claim["indices"] if claim else None}
    )
    try:
        proc = subprocess.Popen(
            ["bash", "-lc", wrapper],
            cwd=job.get("cwd") or root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            pass_fds=tuple(claim["fds"]) if claim else (),
        )
    except OSError as exc:
        _finalize(root, job, None, state="failed", claim=claim, error=str(exc))
        return True
    record["pid"] = proc.pid
    _write_json(_job_file(root, RUNNING, jid), record)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(_job_file(root, PENDING, jid))
    children[jid] = {"proc": proc, "pid": proc.pid, "job": record, "claim": claim}
    return True


def _adopt(root, children):
    """Re-attach running jobs left behind by a previous dispatcher."""
    busy = False
    for jid in _ids(root, RUNNING):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(_job_file(root, PENDING, jid))
        if jid in children:
            continue
        job = _read_json(_job_file(root, RUNNING, jid))
        if job is None:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(_job_file(root, RUNNING, jid))
            continue
        job.setdefault("id", jid)
        pid = job.get("pid")
        if _pid_alive(pid):
            children[jid] = {"proc": None, "job": job, "claim": None, "pid": pid}
        else:
            _finalize(root, job, _read_status(root, job["name"]), state="done")
        busy = True
    return busy


def _reap(root, children):
    busy = False
    for jid in list(children):
        entry = children[jid]
        proc = entry["proc"]
        alive = proc.poll() is None if proc is not None else _pid_alive(entry.get("pid"))
        if alive:
            continue
        job = entry["job"]
        stopped = os.path.exists(_stop_file(root, jid))
        state = "cancelled" if stopped else "done"
        code = _read_status(root, job["name"])
        if code is None:
            code = proc.returncode if proc is not None else None
        if state == "cancelled" and code in (None, 0):
            code = code if code else 143
        _finalize(root, job, code, state=state, claim=entry.get("claim"))
        del children[jid]
        busy = True
    return busy


def _apply_stops(root, children):
    busy = False
    requests = []
    with contextlib.suppress(FileNotFoundError):
        for entry in os.listdir(_sub(root, STOP)):
            stem = os.path.splitext(entry)[0]
            if stem.isdigit():
                requests.append(int(stem))
    for jid in sorted(requests):
        entry = children.get(jid)
        if entry is not None:
            now = time.monotonic()
            if "signalled" not in entry:
                entry["signalled"] = now
                _kill_group(entry.get("pid") or entry["proc"].pid, signal.SIGTERM)
            elif now - entry["signalled"] > KILL_GRACE:
                _kill_group(entry.get("pid") or entry["proc"].pid, signal.SIGKILL)
            busy = True
            continue
        job, state = None, None
        for candidate in (PENDING, RUNNING):
            job = _read_json(_job_file(root, candidate, jid))
            if job is not None:
                state = candidate
                job.setdefault("id", jid)
                break
        if job is not None and state == PENDING:
            _finalize(root, job, None, state="cancelled")
            busy = True
            continue
        if job is not None and state == RUNNING:
            _kill_group(job.get("pid"), signal.SIGTERM)
            _finalize(root, job, 143, state="cancelled")
            busy = True
            continue
        with contextlib.suppress(FileNotFoundError):
            os.unlink(_stop_file(root, jid))
    return busy


def _tick(root, children, *, default_slots=DEFAULT_SLOTS, deny=()):
    """One scheduler pass. Returns True when it changed something."""
    busy = _adopt(root, children)
    busy = _reap(root, children) or busy
    busy = _apply_stops(root, children) or busy
    slots = _read_slots(root, default_slots)
    pending = _ids(root, PENDING)
    if not pending:
        return busy
    running = set(_ids(root, RUNNING)) | set(children)
    for jid in pending:
        if len(children) >= slots:
            break
        job = _read_json(_job_file(root, PENDING, jid))
        if job is None:
            continue
        job.setdefault("id", jid)
        if not _deps_ready(job, jid, set(pending), running):
            continue
        if _launch(root, children, job, deny=deny):
            busy = True
            running = set(_ids(root, RUNNING)) | set(children)
    return busy


def _shutdown(root, children, *, kill=False):
    for entry in children.values():
        if kill:
            _kill_group(entry.get("pid") or entry["proc"].pid, signal.SIGTERM)
    if kill:
        deadline = time.monotonic() + 5
        while children and time.monotonic() < deadline:
            _reap(root, children)
            time.sleep(0.2)
        for jid in list(children):
            entry = children[jid]
            _kill_group(entry.get("pid") or entry["proc"].pid, signal.SIGKILL)
            _finalize(
                root,
                entry["job"],
                137,
                state="cancelled",
                claim=entry.get("claim"),
            )
            del children[jid]
    with contextlib.suppress(FileNotFoundError):
        os.unlink(_sub(root, "daemon.json"))


def _op_daemon(options):
    root = options["root"]
    _ensure_dirs(root)
    lock = os.open(_sub(root, "daemon.lock"), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return {"daemon": "already-running"}
        poll = float(options.get("poll") or POLL_SECONDS)
        idle_timeout = float(options.get("idle_timeout", IDLE_TIMEOUT))
        default_slots = int(options.get("default_slots") or DEFAULT_SLOTS)
        deny = tuple(options.get("deny_gpus") or ())
        _write_json(_sub(root, "daemon.json"), {"pid": os.getpid(), "started_at": _now()})
        state = {"stop": False, "kill": False}

        def _on_signal(signum, _frame):
            state["stop"] = True
            state["kill"] = True

        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(signum, _on_signal)
        children = {}
        last_work = time.monotonic()
        try:
            while not state["stop"]:
                busy = _tick(root, children, default_slots=default_slots, deny=deny)
                if busy:
                    last_work = time.monotonic()
                elif not children and not _ids(root, PENDING):
                    if time.monotonic() - last_work >= idle_timeout:
                        break
                deadline = time.monotonic() + poll
                while not state["stop"] and time.monotonic() < deadline:
                    time.sleep(0.1)
        finally:
            _shutdown(root, children, kill=state["kill"])
        return {"daemon": "exited"}
    finally:
        os.close(lock)


# ---------------------------------- GPUs ----------------------------------- #


class _GpuWait(Exception):
    """No GPU slot is free yet; keep the job pending."""


def _path(template, index):
    return template.replace("{N}", str(index))


def _open_lock(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("GPU lock must be a regular file: %s" % path)
    return fd


def _open_or_create_lock(path):
    try:
        return _open_lock(path)
    except FileNotFoundError:
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            pass
        else:
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o644)
            os.close(fd)
        return _open_lock(path)


def _try_lock(fd):
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _gpu_indices():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        raise ValueError(
            "nvidia-smi is unavailable on this host; request explicit indices "
            "with --gpus 0,1 or drop the GPU request"
        )
    if result.returncode:
        raise ValueError((result.stderr or "").strip() or "nvidia-smi failed")
    indices = [int(line) for line in result.stdout.split() if line.strip().isdigit()]
    if not indices:
        raise ValueError("nvidia-smi reported no GPUs")
    return indices


def _gpu_publish(paths, record):
    """Write ``<lock>.owner.*`` records so ``rcc gpus`` reports the claim."""
    published = []
    for path in paths:
        fd, metadata = tempfile.mkstemp(
            dir=os.path.dirname(path) or ".", prefix=os.path.basename(path) + ".owner."
        )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            os.write(fd, (json.dumps(record) + "\n").encode("utf-8"))
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o644)
        except OSError:
            os.close(fd)
            with contextlib.suppress(OSError):
                os.unlink(metadata)
            continue
        published.append((fd, metadata))
    return published


def _gpu_claim(root, job, *, deny=()):
    spec = job.get("gpus") or {}
    template = job.get("gpu_lock") or DEFAULT_GPU_LOCK
    if spec.get("mode") == "indices":
        wanted = [int(index) for index in spec.get("indices") or []]
        if not wanted:
            raise ValueError("GPU request is empty")
        blocked = sorted(set(wanted).intersection(deny))
        if blocked:
            raise ValueError("profile denies GPU indices: %s" % ", ".join(map(str, blocked)))
        candidates = [wanted]
    else:
        count = int(spec.get("count") or 1)
        available = [index for index in _gpu_indices() if index not in deny]
        candidates = [
            available[start : start + count] for start in range(len(available) - count + 1)
        ]
        if not candidates:
            raise ValueError("requested %d GPUs but only %d are usable" % (count, len(available)))
    for window in candidates:
        # A lock template without {N} yields one path for every index: the whole
        # host, as in _remote_gpu. Take that file once, not once per GPU -- a second
        # open+flock on the same file would contest the first and never dispatch (#16).
        paths = list(dict.fromkeys(_path(template, index) for index in window))
        fds = _gpu_acquire(paths)
        if fds is None:
            continue
        record = {
            "session": job["name"],
            "image": job.get("image"),
            "started_at": _now(),
            "pid": os.getpid(),
            "queue_id": job["id"],
        }
        return {"indices": list(window), "fds": fds, "meta": _gpu_publish(paths, record)}
    raise _GpuWait()


def _gpu_acquire(paths):
    fds = []
    for path in paths:
        try:
            fd = _open_or_create_lock(path)
        except (OSError, ValueError):
            for held in fds:
                os.close(held)
            return None
        if not _try_lock(fd):
            os.close(fd)
            for held in fds:
                os.close(held)
            return None
        fds.append(fd)
    return fds


def _release_gpus(claim):
    if not claim:
        return
    for fd, metadata in claim.get("meta") or []:
        with contextlib.suppress(OSError):
            os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(metadata)
    for fd in claim.get("fds") or []:
        with contextlib.suppress(OSError):
            os.close(fd)


# ------------------------------ read-only ops ------------------------------ #


def _daemon_info(root):
    record = _read_json(_sub(root, "daemon.json"))
    if record is None:
        return None
    record["alive"] = _pid_alive(record.get("pid"))
    return record


def _op_ps(options):
    root = options["root"]
    _ensure_dirs(root)
    all_jobs = bool(options.get("all"))
    rows = []
    # Finished jobs sit in done/ whatever state they recorded (done, cancelled,
    # failed); they are only read when asked for, so the live view stays live.
    for state in (RUNNING, PENDING, DONE) if all_jobs else (RUNNING, PENDING):
        for jid, job in _load_jobs(root, state):
            row = {
                key: job.get(key)
                for key in (
                    "created",
                    "started",
                    "ended",
                    "exit_code",
                    "ok",
                    "after",
                    "gpus",
                    "error",
                )
            }
            row["id"] = jid
            row["name"] = job.get("name") or "-"
            # A finished job carries its own terminal state (done/cancelled/failed);
            # the directory only says "terminal".
            row["state"] = job.get("state") or state
            row["backend"] = "ssh"
            row["log"] = _log_path(root, row["name"])
            rows.append(row)
    return {
        "slots": _read_slots(root, options.get("default_slots") or DEFAULT_SLOTS),
        "daemon": _daemon_info(root),
        "backend": "ssh",
        # How many finished jobs -l would add: a listdir, not N file reads.
        "finished": len(_ids(root, DONE)),
        "jobs": sorted(rows, key=lambda row: (row["state"] != RUNNING, row["id"])),
    }


def _op_status(options):
    root = options["root"]
    jid, job, state = _locate(root, options["ref"])
    if jid is None:
        raise ValueError("no queued job matching %r" % options["ref"])
    # Terminal jobs report how they ended (done/cancelled/failed); the others
    # report where they sit in the queue.
    return {"id": jid, "state": job.get("state") or state, "job": job}


def _op_slots(options):
    root = options["root"]
    _ensure_dirs(root)
    value = options.get("set")
    if value is not None:
        count = int(value)
        if count < 1 or count > 256:
            raise ValueError("slots must be between 1 and 256")
        _write_text(_sub(root, "slots"), str(count))
    return {"slots": _read_slots(root, options.get("default_slots") or DEFAULT_SLOTS)}


def _op_stop(options):
    root = options["root"]
    _ensure_dirs(root)
    refs = list(options.get("refs") or [])
    if options.get("all"):
        refs = [str(jid) for jid in _ids(root, RUNNING)] + [str(jid) for jid in _ids(root, PENDING)]
    requested = []
    for ref in refs:
        if str(ref) in ("last", "-1"):
            ref = _last_id(root)
            if ref is None:
                raise ValueError("the queue is empty")
        jid, _job, state = _locate(root, ref)
        if jid is None:
            raise ValueError("no queued job matching %r" % ref)
        _write_text(_stop_file(root, jid), state or "unknown")
        requested.append(jid)
    return {"requested": requested}


def _op_clear(options):
    root = options["root"]
    _ensure_dirs(root)
    removed = []
    for jid in _ids(root, DONE):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(_job_file(root, DONE, jid))
        removed.append(jid)
    return {"removed": removed}


# ----------------------------------- main ---------------------------------- #


OPS = {
    "submit": _op_submit,
    "daemon": _op_daemon,
    "ps": _op_ps,
    "status": _op_status,
    "slots": _op_slots,
    "stop": _op_stop,
    "clear": _op_clear,
}


def main(argv=None):
    argv = sys.argv if argv is None else argv
    if len(argv) < 3:
        print("usage: _remote_queue.py MODE JSON", file=sys.stderr)
        return 2
    mode, raw = argv[1], argv[2]
    operation = OPS.get(mode)
    if operation is None:
        print("unknown queue mode: %s" % mode, file=sys.stderr)
        return 2
    try:
        options = json.loads(raw)
        # The remote is a shell, not Python: "~/scratch" arrives literal, so
        # expand it here (rcc never sees the remote $HOME).
        options["root"] = os.path.expanduser(options.get("root") or ".")
        job = options.get("job")
        if isinstance(job, dict):
            if job.get("cwd"):
                job["cwd"] = os.path.expanduser(job["cwd"])
            if job.get("gpu_lock"):
                job["gpu_lock"] = os.path.expanduser(job["gpu_lock"])
        result = operation(options)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if result is not None:
        print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
