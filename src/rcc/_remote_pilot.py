"""Pilot-job spool and dispatcher, shipped to the cluster as Python source.

Backs ``rcc pilot`` and ``rcc q ... --pilot NAME``. One long Slurm allocation
(the *pilot*) runs this file's ``pilot`` mode in its batch step and executes
queued tasks back to back with ``srun --overlap`` inside the allocation, so
agents sharing one cluster account enqueue tasks instead of each holding a job
in the Slurm queue.

Everything a pilot knows lives in one directory on the shared filesystem
(``<spool>/<name>/``)::

    events.jsonl      append-only event log; the queue state is a fold over it
    lock              flock serializing appends (the filesystem must honor flock
                      across nodes: Lustre mounted with -o flock, NFSv4, GPFS)
    dispatcher.lock   flock held by the one live dispatcher of this spool
    heartbeat.json    the live dispatcher's job id, host, deadline, last tick
    pilot.py          this file, as installed by ``rcc pilot start``
    pilot.sbatch      the batch script (resubmitted as-is by auto-resubmit)
    pilot-<job>.log   the batch step's own output
    tasks/<id>/a<N>.{sh,out,err,status,preflight.log}   one set per attempt

Events (one JSON object per line, ``ev`` names the kind)::

    submit     {id, task}                       a task entered the queue
    start      {id, attempt, job, nodes, gpus}  an attempt began
    end        {id, attempt, state, exit_code}  an attempt reached a final state
    interrupt  {id, attempt, reason}            preempted/requeued: back to the head
    cancel     {id}                             ``rcc q stop`` asked for it
    node       {node, job, reason, task}        a node failed a task's step: skipped
                                                for the rest of this pilot run
    pilot      {action, job, ...}               submitted/start/exit/drain

A task's state is derived, never stored: ``pending`` until a ``start``,
``running`` until that attempt's ``end`` or ``interrupt``; an ``end`` is final
(done, failed, failed-preflight, timeout, cancelled), so a finished task is
never dispatched again. An interrupted task is pending again, with priority.

Compatible with Python 3.6: CSCS login nodes still ship it as ``python3``.
"""

import contextlib
import fcntl
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time

EVENTS = "events.jsonl"
TERMINAL = ("done", "failed", "failed-preflight", "timeout", "cancelled")
POLL_SECONDS = 2.0
KILL_GRACE = 10.0
OVERTIME_GRACE = 60.0
HEARTBEAT_STALE = 120.0
# srun/slurmstepd lines that blame a node rather than the command. The attempt
# is interrupted (re-run elsewhere) instead of failed, and the node is skipped.
NODE_FAILURE = (
    re.compile(r"srun: error: Node failure on (\S+)"),
    re.compile(r"Task launch for \S+ failed on node (\S+?):"),
    re.compile(r"\*\*\* STEP \S+ ON (\S+) CANCELLED AT \S+ DUE TO NODE FAILURE"),
    re.compile(r"srun: error: Nodes? (\S+) (?:are|is) still not ready"),
)


# ------------------------------- small helpers ------------------------------ #


def _now():
    return time.time()


def _iso(epoch):
    if epoch is None:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch))


def _dir(options):
    return os.path.join(os.path.expanduser(options["spool"]), options["name"])


def _task_dir(spool, tid):
    return os.path.join(spool, "tasks", "%06d" % tid)


def _attempt_path(spool, tid, attempt, ext):
    return os.path.join(_task_dir(spool, tid), "a%d.%s" % (attempt, ext))


@contextlib.contextmanager
def _flock(path, blocking=True):
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        try:
            fcntl.flock(fd, flags)
        except OSError:
            yield None
            return
        yield fd
    finally:
        os.close(fd)


def _read_events(spool):
    events = []
    try:
        with open(os.path.join(spool, EVENTS), encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # a torn last line from a crashed writer
                if isinstance(row, dict):
                    events.append(row)
    except (IOError, OSError):
        pass
    return events


def _append_locked(spool, rows):
    with open(os.path.join(spool, EVENTS), "a", encoding="utf-8") as stream:
        for row in rows:
            row.setdefault("t", round(_now(), 3))
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def append(spool, *rows):
    os.makedirs(spool, exist_ok=True)
    with _flock(os.path.join(spool, "lock")):
        _append_locked(spool, list(rows))


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except (IOError, OSError, ValueError):
        return None


def _write_json(path, data):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True)
    os.replace(tmp, path)


def _read_status(spool, tid, attempt):
    """``(kind, code)`` the attempt's runner recorded, or None while it runs."""
    try:
        with open(_attempt_path(spool, tid, attempt, "status"), encoding="utf-8") as stream:
            kind, _, code = stream.read().strip().partition(" ")
        return kind, int(code)
    except (IOError, OSError, ValueError):
        return None


def _run(argv, timeout=30):
    """``(code, stdout)`` of a short command; 127 when it is missing."""
    try:
        proc = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True
        )
    except OSError:
        return 127, ""
    try:
        out, _err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return 124, ""
    return proc.returncode, out


def parse_duration(text):
    """Slurm-style ``[D-]HH:MM:SS`` / ``MM:SS`` / ``M`` (minutes) or ``90s``/``2h`` -> seconds."""
    text = str(text).strip()
    if not text:
        raise ValueError("empty duration")
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    if text[-1] in units and text[:-1].replace(".", "", 1).isdigit():
        return int(float(text[:-1]) * units[text[-1]])
    days = 0
    if "-" in text:
        head, text = text.split("-", 1)
        days = int(head)
    parts = [int(part) for part in text.split(":")]
    if len(parts) == 1:
        seconds = parts[0] * 60 if not days else parts[0] * 3600
    elif len(parts) == 2:
        seconds = parts[0] * 60 + parts[1] if not days else parts[0] * 3600 + parts[1] * 60
    elif len(parts) == 3:
        seconds = parts[0] * 3600 + parts[1] * 60 + parts[2]
    else:
        raise ValueError("bad duration %r" % text)
    return days * 86400 + seconds


# ----------------------------------- fold ----------------------------------- #


def fold(events):
    """The queue as of ``events``: ``{"tasks": {id: task}, "pilot": [...]}``."""
    tasks = {}
    pilots = []
    nodes = []
    for row in events:
        kind = row.get("ev")
        if kind == "pilot":
            pilots.append(row)
            continue
        if kind == "node":
            nodes.append(row)
            continue
        tid = row.get("id")
        if kind == "submit":
            task = dict(row.get("task") or {})
            task.update(
                {
                    "id": tid,
                    "state": "pending",
                    "submitted": row.get("t"),
                    "attempts": [],
                    "requeued": False,
                    "cancel": False,
                }
            )
            tasks[tid] = task
            continue
        task = tasks.get(tid)
        if task is None:
            continue
        if kind == "cancel":
            if task["state"] == "pending":
                task["state"] = "cancelled"
                task["ended"] = row.get("t")
            elif task["state"] == "running":
                task["cancel"] = True
        elif kind == "start" and task["state"] == "pending":
            task["state"] = "running"
            task["attempts"].append(
                {
                    "attempt": row.get("attempt"),
                    "job": row.get("job"),
                    "nodes": row.get("nodes") or [],
                    "gpus": row.get("gpus"),
                    "start": row.get("t"),
                    "end": None,
                    "state": "running",
                    "exit_code": None,
                }
            )
        elif kind in ("end", "interrupt") and task["state"] == "running":
            current = task["attempts"][-1]
            if current.get("attempt") != row.get("attempt"):
                continue
            current["end"] = row.get("t")
            if kind == "end":
                current["state"] = row.get("state") or "done"
                current["exit_code"] = row.get("exit_code")
                task["state"] = current["state"]
                task["exit_code"] = current["exit_code"]
                task["ended"] = row.get("t")
            else:
                current["state"] = "interrupted"
                current["reason"] = row.get("reason")
                task["requeued"] = True
                # A cancel that raced the interrupt still wins: never re-run it.
                task["state"] = "cancelled" if task["cancel"] else "pending"
                if task["cancel"]:
                    task["ended"] = row.get("t")
    return {"tasks": tasks, "pilot": pilots, "nodes": nodes}


def _load(spool):
    return fold(_read_events(spool))


# --------------------------------- client ops ------------------------------- #


def _op_submit(options):
    spool = _dir(options)
    os.makedirs(spool, exist_ok=True)
    task = dict(options["task"])
    with _flock(os.path.join(spool, "lock")):
        events = _read_events(spool)
        state = fold(events)
        tid = max([t for t in state["tasks"]] or [0]) + 1
        after = []
        for ref in task.get("after") or []:
            dep = _resolve(state, ref)
            if dep is None:
                raise ValueError("no pilot task matching %r" % ref)
            after.append(dep)
        task["after"] = after
        names = set(t.get("name") for t in state["tasks"].values())
        base, suffix = task.get("name") or "task", 1
        name = base
        while name in names:
            suffix += 1
            name = "%s-%d" % (base, suffix)
        task["name"] = name
        _append_locked(spool, [{"ev": "submit", "id": tid, "task": task}])
    return {"id": tid, "name": name, "after": after, "pilot": _pilot_view(spool, state)}


def _resolve(state, ref):
    tasks = state["tasks"]
    text = str(ref).strip()
    if text in ("last", "-1"):
        return max(tasks) if tasks else None
    if text.isdigit():
        return int(text) if int(text) in tasks else None
    matches = [tid for tid, task in tasks.items() if task.get("name") == text]
    return max(matches) if matches else None


def _row(spool, task):
    row = {
        key: task.get(key)
        for key in (
            "id",
            "name",
            "state",
            "owner",
            "nodes",
            "gpus",
            "time",
            "exclusive",
            "after",
            "exit_code",
            "submitted",
            "ended",
            "requeued",
            "image",
        )
    }
    row["attempts"] = task.get("attempts") or []
    current = row["attempts"][-1] if row["attempts"] else None
    row["attempt"] = current["attempt"] if current else 0
    row["placed"] = current["nodes"] if current and task["state"] == "running" else None
    if current:
        row["out"] = _attempt_path(spool, task["id"], current["attempt"], "out")
        row["err"] = _attempt_path(spool, task["id"], current["attempt"], "err")
    row["backend"] = "pilot"
    return row


def _pilot_view(spool, state):
    beat = _read_json(os.path.join(spool, "heartbeat.json"))
    if beat is not None:
        beat["age"] = round(_now() - float(beat.get("t") or 0), 1)
        beat["alive"] = beat["age"] < HEARTBEAT_STALE and not beat.get("exited")
    submitted = [row for row in state["pilot"] if row.get("action") == "submitted"]
    last_exit = [row for row in state["pilot"] if row.get("action") == "exit"]
    return {
        "heartbeat": beat,
        "jobs": [row.get("job") for row in submitted],
        "last_exit": last_exit[-1] if last_exit else None,
        "draining": _draining(state),
    }


def _draining(state):
    drain = [r.get("t") for r in state["pilot"] if r.get("action") == "drain"]
    starts = [r.get("t") for r in state["pilot"] if r.get("action") == "submitted"]
    return bool(drain) and (not starts or max(drain) > max(starts))


def _op_ps(options):
    spool = _dir(options)
    state = _load(spool)
    rows = [_row(spool, task) for task in state["tasks"].values()]
    finished = [row for row in rows if row["state"] in TERMINAL]
    if not options.get("all"):
        rows = [row for row in rows if row["state"] not in TERMINAL]
    rows.sort(key=lambda row: (row["state"] != "running", row["id"]))
    return {
        "backend": "pilot",
        "spool": spool,
        "pilot": _pilot_view(spool, state),
        "finished": len(finished),
        "jobs": rows,
    }


def _op_status(options):
    spool = _dir(options)
    state = _load(spool)
    tid = _resolve(state, options.get("ref") or "last")
    if tid is None:
        raise ValueError("no pilot task matching %r" % options.get("ref"))
    return {
        "id": tid,
        "state": state["tasks"][tid]["state"],
        "job": _row(spool, state["tasks"][tid]),
        "pilot": _pilot_view(spool, state),
    }


def _op_cancel(options):
    spool = _dir(options)
    with _flock(os.path.join(spool, "lock")):
        state = fold(_read_events(spool))
        wanted = []
        if options.get("all"):
            wanted = [t for t, task in state["tasks"].items() if task["state"] not in TERMINAL]
        for ref in options.get("refs") or []:
            tid = _resolve(state, ref)
            if tid is None:
                raise ValueError("no pilot task matching %r" % ref)
            wanted.append(tid)
        live = [t for t in wanted if state["tasks"][t]["state"] not in TERMINAL]
        _append_locked(spool, [{"ev": "cancel", "id": t} for t in live])
    return {"requested": live}


def _op_attempts(options):
    spool = _dir(options)
    state = _load(spool)
    rows = []
    for task in state["tasks"].values():
        for attempt in task.get("attempts") or []:
            row = dict(attempt)
            row.update({"id": task["id"], "name": task.get("name"), "owner": task.get("owner")})
            row["out"] = _attempt_path(spool, task["id"], attempt["attempt"], "out")
            rows.append(row)
    rows.sort(key=lambda row: row.get("start") or 0)
    return {"spool": spool, "attempts": rows}


def _op_install(options):
    spool = os.path.abspath(_dir(options))
    root = os.path.dirname(spool)
    os.makedirs(os.path.join(spool, "tasks"), exist_ok=True)
    with open(os.path.join(spool, "pilot.py"), "w", encoding="utf-8") as stream:
        stream.write(options["source"])
    sbatch = (
        options["sbatch"].replace("@@RCC_PILOT_SPOOL@@", spool).replace("@@RCC_PILOT_ROOT@@", root)
    )
    with open(os.path.join(spool, "pilot.sbatch"), "w", encoding="utf-8") as stream:
        stream.write(sbatch)
    os.chmod(os.path.join(spool, "pilot.sbatch"), 0o755)
    return {"spool": spool, "sbatch": os.path.join(spool, "pilot.sbatch")}


def _op_event(options):
    """Append one ``pilot`` event (submitted/drain) written by the client."""
    spool = _dir(options)
    row = dict(options["event"])
    row["ev"] = "pilot"
    append(spool, row)
    return {"ok": True}


def _op_info(options):
    spool = _dir(options)
    state = _load(spool)
    counts = {}
    for task in state["tasks"].values():
        counts[task["state"]] = counts.get(task["state"], 0) + 1
    view = _pilot_view(spool, state)
    view.update({"spool": spool, "counts": counts, "events": state["pilot"][-10:]})
    return view


def _op_list(options):
    root = os.path.expanduser(options["spool"])
    names = []
    try:
        for entry in sorted(os.listdir(root)):
            if os.path.exists(os.path.join(root, entry, EVENTS)):
                names.append(entry)
    except (IOError, OSError):
        pass
    pilots = []
    for name in names:
        info = _op_info({"spool": root, "name": name})
        info["name"] = name
        pilots.append(info)
    return {"spool": root, "pilots": pilots}


# -------------------------------- scheduling -------------------------------- #


def task_gpus(task, gpus_per_node):
    """GPUs per node a task gets: its request, or the whole node when exclusive."""
    if task.get("gpus") is not None:
        return int(task["gpus"])
    return gpus_per_node if task.get("exclusive") else 0


def node_usage(nodes, gpus_per_node, running):
    """Per-node ``{excl, tasks, free}`` given the running placements."""
    usage = {
        node: {"excl": False, "tasks": 0, "free": list(range(gpus_per_node))} for node in nodes
    }
    for entry in running:
        for node in entry["nodes"]:
            slot = usage.get(node)
            if slot is None:
                continue
            slot["tasks"] += 1
            slot["excl"] = slot["excl"] or bool(entry.get("exclusive"))
            for index in (entry.get("gpus") or {}).get(node, []):
                if index in slot["free"]:
                    slot["free"].remove(index)
    return usage


def place(task, nodes, gpus_per_node, slots_per_node, running):
    """``(nodes, {node: [gpu indices]})`` for ``task`` now, or None if it must wait."""
    want_nodes = int(task.get("nodes") or 1)
    want_gpus = task_gpus(task, gpus_per_node)
    usage = node_usage(nodes, gpus_per_node, running)
    if task.get("exclusive"):
        fits = [node for node in nodes if usage[node]["tasks"] == 0]
    else:
        fits = [
            node
            for node in nodes
            if not usage[node]["excl"]
            and usage[node]["tasks"] < slots_per_node
            and len(usage[node]["free"]) >= want_gpus
        ]
        # Pack shared work onto busy nodes so whole nodes stay free for exclusive tasks.
        fits.sort(key=lambda node: (-usage[node]["tasks"], nodes.index(node)))
    if len(fits) < want_nodes:
        return None
    chosen = sorted(fits[:want_nodes], key=nodes.index)
    if task.get("exclusive"):
        gpus = {node: list(range(gpus_per_node)) for node in chosen}
    else:
        gpus = {node: sorted(usage[node]["free"])[:want_gpus] for node in chosen}
    return chosen, gpus


def can_ever_fit(task, n_nodes, gpus_per_node, time_limit, margin, default_time):
    if int(task.get("nodes") or 1) > n_nodes:
        return False
    if task.get("gpus") is not None and int(task["gpus"]) > gpus_per_node:
        return False
    return task_seconds(task, default_time) + margin <= time_limit


def task_seconds(task, default_time):
    return int(task.get("time") or default_time)


def order(pending, last_start_by_owner):
    """Interrupted tasks first, then round-robin across owners, FIFO within one."""

    def key(task):
        owner = task.get("owner") or "default"
        return (0 if task.get("requeued") else 1, last_start_by_owner.get(owner, -1.0), task["id"])

    return sorted(pending, key=key)


def plan(state, cfg, running, now, deadline):
    """Which pending tasks start now, and where. Pure: no I/O, no clock.

    ``running`` is ``[{id, nodes, gpus, exclusive, ends}]``. Returns ``(starts,
    stuck)``: ``starts`` is ``[(task, nodes, gpus)]`` in dispatch order;
    ``stuck`` counts pending tasks this pilot can never run: they do not fit its
    remaining time, or need more (good) nodes or GPUs per node than it has.

    Backfill rule: once a task that fits the remaining walltime is blocked on
    resources, a later task may still start only if it ends (by its declared
    time) before the earliest running task does -- so it cannot delay the
    blocked one, whose resources free up only when a running task ends.
    """
    tasks = state["tasks"]
    pending = []
    for task in tasks.values():
        if task["state"] != "pending":
            continue
        deps = [tasks.get(dep) for dep in task.get("after") or []]
        if any(dep is not None and dep["state"] not in TERMINAL for dep in deps):
            continue
        pending.append(task)
    last_start = {}
    for task in tasks.values():
        owner = task.get("owner") or "default"
        for attempt in task.get("attempts") or []:
            last_start[owner] = max(last_start.get(owner, -1.0), float(attempt.get("start") or 0))
    nodes, gpn = cfg["nodes"], int(cfg.get("gpus_per_node") or 0)
    slots = int(cfg.get("slots_per_node") or 4)
    margin = float(cfg.get("margin") or 0)
    default_time = int(cfg.get("default_task_time") or 3600)
    running = list(running)
    starts, stuck = [], 0
    remaining = list(pending)
    blocked = False
    while remaining:
        progressed = False
        shadow = min([entry["ends"] for entry in running] or [float("inf")])
        for task in order(remaining, last_start):
            seconds = task_seconds(task, default_time)
            if now + seconds + margin > deadline:
                continue
            if int(task.get("nodes") or 1) > len(nodes) or task_gpus(task, gpn) > gpn:
                continue
            spot = place(task, nodes, gpn, slots, running)
            if spot is None:
                blocked = True
                continue
            if blocked and now + seconds > shadow:
                continue
            chosen, gpus = spot
            starts.append((task, chosen, gpus))
            running.append(
                {
                    "id": task["id"],
                    "nodes": chosen,
                    "gpus": gpus,
                    "exclusive": bool(task.get("exclusive")),
                    "ends": now + seconds,
                }
            )
            last_start[task.get("owner") or "default"] = now
            remaining.remove(task)
            progressed = True
            break  # re-sort: the next pick goes to the owner served longest ago
        if not progressed:
            break
    for task in remaining:
        if (
            now + task_seconds(task, default_time) + margin > deadline
            or int(task.get("nodes") or 1) > len(nodes)
            or task_gpus(task, gpn) > gpn
        ):
            stuck += 1
    return starts, stuck


# -------------------------------- dispatcher -------------------------------- #


def runner_script(spool, cfg, task, attempt, nodes, gpus):
    """Bash that runs one attempt: optional preflight, then the measured command.

    It records ``<kind> <code>`` in ``a<N>.status`` itself, so an attempt that
    finished survives a dispatcher crash and is never re-run.
    """
    tid = task["id"]
    out = _attempt_path(spool, tid, attempt, "out")
    err = _attempt_path(spool, tid, attempt, "err")
    status = _attempt_path(spool, tid, attempt, "status")
    pre_log = _attempt_path(spool, tid, attempt, "preflight.log")
    q = shlex.quote
    env = dict(task.get("env") or {})
    env.update(
        {
            "RCC_TASK_ID": str(tid),
            "RCC_TASK_NAME": str(task.get("name")),
            "RCC_TASK_ATTEMPT": str(attempt),
            "RCC_TASK_OWNER": str(task.get("owner") or "default"),
            "RCC_TASK_NODES": ",".join(nodes),
            "RCC_TASK_OUT": out,
            "RCC_PILOT_JOB_ID": str(cfg.get("job") or ""),
            "RCC_PILOT_SPOOL": spool,
        }
    )
    head = [nodes[0]]
    gpu_list = gpus.get(nodes[0]) or []
    env["RCC_TASK_GPUS"] = ",".join(str(i) for i in gpu_list)
    # Pin visible devices only for a sub-node share; an exclusive task owns the node.
    visible = []
    if not task.get("exclusive") and cfg.get("gpus_per_node"):
        var = cfg.get("visible_devices_env") or "CUDA_VISIBLE_DEVICES"
        visible = ["/usr/bin/env", "%s=%s" % (var, ",".join(str(i) for i in gpu_list))]

    def srun(where, per_node):
        argv = [cfg.get("srun") or "srun", "--overlap", "--nodes=%d" % len(where)]
        argv += ["--ntasks=%d" % (len(where) if per_node else 1), "--nodelist=" + ",".join(where)]
        argv += list(cfg.get("srun_options") or [])
        if task.get("image"):
            flag = cfg.get("image_flag") or "--container-image={image}"
            argv.append(flag.replace("{image}", task["image"]))
        return argv

    command = [str(token) for token in task.get("command") or []]
    per_node = not task.get("head")
    main = srun(nodes if per_node else head, per_node) + ["--"] + visible + command
    lines = [
        "#!/bin/bash",
        "cd -- %s || { printf 'exit 126' > %s; exit 126; }"
        % (q(task.get("cwd") or spool), q(status)),
        'export PYTHONUNBUFFERED="${PYTHONUNBUFFERED-1}"',
    ]
    lines += ["export %s=%s" % (key, q(str(value))) for key, value in sorted(env.items())]
    if task.get("preflight"):
        pre = srun(head, False) + ["--"] + visible + ["bash", "-lc", task["preflight"]]
        lines += [
            "%s > %s 2>&1 < /dev/null" % (" ".join(q(t) for t in pre), q(pre_log)),
            "rc=$?",
            'if [ "$rc" -ne 0 ]; then printf "preflight %%d" "$rc" > %s.tmp && mv -f %s.tmp %s; '
            'exit "$rc"; fi' % (q(status), q(status), q(status)),
        ]
    lines += [
        "%s > %s 2> %s < /dev/null" % (" ".join(q(t) for t in main), q(out), q(err)),
        "rc=$?",
        'printf "exit %%d" "$rc" > %s.tmp && mv -f %s.tmp %s' % (q(status), q(status), q(status)),
        'exit "$rc"',
    ]
    return "\n".join(lines) + "\n"


def failed_nodes(paths, placed):
    """Nodes of ``placed`` that srun/slurmstepd blame in the tails of ``paths``."""
    short = dict((node.split(".")[0], node) for node in placed)
    found = set()
    for path in paths:
        try:
            with open(path, "rb") as stream:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell() - 65536))
                text = stream.read().decode("utf-8", "replace")
        except (IOError, OSError):
            continue
        for pattern in NODE_FAILURE:
            for match in pattern.finditer(text):
                node = short.get(match.group(1).split(".")[0])
                if node is not None:
                    found.add(node)
    return sorted(found, key=placed.index)


def _kill_group(pid, signum):
    try:
        os.killpg(pid, signum)
    except OSError:
        with contextlib.suppress(OSError):
            os.kill(pid, signum)


class Dispatcher(object):
    """The loop inside the allocation. ``tick()`` is one scheduling pass."""

    def __init__(self, spool, cfg, clock=_now):
        self.spool = spool
        self.cfg = cfg
        self.clock = clock
        self.children = {}  # task id -> {proc, attempt, nodes, gpus, exclusive, ends, kill}
        self.started = clock()
        self.deadline = float(cfg["deadline"])
        self.last_work = self.started
        self.signalled = None
        self.reason = None
        self.stuck = 0
        self.bad = {}  # node -> why; only for this run of the pilot (a requeue starts clean)

    # -- bookkeeping --

    def recover(self):
        """Close attempts a dead dispatcher left open (we hold the dispatcher lock)."""
        state = _load(self.spool)
        rows = []
        for task in state["tasks"].values():
            if task["state"] != "running":
                continue
            attempt = task["attempts"][-1]["attempt"]
            rows.append(self._closing_event(task["id"], attempt, "orphaned by a dead pilot"))
        if rows:
            append(self.spool, *rows)

    def _closing_event(self, tid, attempt, reason, killed_state=None):
        status = _read_status(self.spool, tid, attempt)
        if status is not None:
            kind, code = status
            if killed_state:
                return {
                    "ev": "end",
                    "id": tid,
                    "attempt": attempt,
                    "state": killed_state,
                    "exit_code": code,
                }
            return self._end_row(tid, attempt, kind, code)
        if killed_state:
            return {
                "ev": "end",
                "id": tid,
                "attempt": attempt,
                "state": killed_state,
                "exit_code": None,
            }
        return {"ev": "interrupt", "id": tid, "attempt": attempt, "reason": reason}

    @staticmethod
    def _end_row(tid, attempt, kind, code):
        if kind == "preflight":
            state = "failed-preflight"
        else:
            state = "done" if code == 0 else "failed"
        return {"ev": "end", "id": tid, "attempt": attempt, "state": state, "exit_code": code}

    def heartbeat(self, exited=False):
        _write_json(
            os.path.join(self.spool, "heartbeat.json"),
            {
                "t": self.clock(),
                "job": self.cfg.get("job"),
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "nodes": self.cfg["nodes"],
                "gpus_per_node": self.cfg.get("gpus_per_node"),
                "deadline": self.deadline,
                "deadline_iso": _iso(self.deadline),
                "running": sorted(self.children),
                "occupancy": self.occupancy(),
                "bad_nodes": dict(self.bad),
                "exited": exited,
                "reason": self.reason,
            },
        )

    def occupancy(self):
        """Per node: the task ids on it, whether one owns it, free GPU indices, bad."""
        gpn = int(self.cfg.get("gpus_per_node") or 0)
        view = {}
        for node in self.cfg["nodes"]:
            view[node] = {"tasks": [], "exclusive": False, "free_gpus": list(range(gpn))}
            if node in self.bad:
                view[node]["bad"] = self.bad[node]
        for tid, child in sorted(self.children.items()):
            for node in child["nodes"]:
                slot = view.get(node)
                if slot is None:
                    continue
                slot["tasks"].append(tid)
                slot["exclusive"] = slot["exclusive"] or child["exclusive"]
                for index in (child.get("gpus") or {}).get(node, []):
                    if index in slot["free_gpus"]:
                        slot["free_gpus"].remove(index)
        return view

    def good_nodes(self):
        return [node for node in self.cfg["nodes"] if node not in self.bad]

    # -- one pass --

    def reap(self):
        rows = []
        for tid in list(self.children):
            child = self.children[tid]
            if child["proc"].poll() is None:
                continue
            attempt = child["attempt"]
            if child.get("kill"):
                rows.append(
                    self._closing_event(tid, attempt, child["kill"], killed_state=child["kill"])
                )
            else:
                status = _read_status(self.spool, tid, attempt)
                kind, code = status if status else ("exit", child["proc"].returncode)
                broken = []
                if code != 0:
                    logs = [
                        _attempt_path(self.spool, tid, attempt, e) for e in ("err", "preflight.log")
                    ]
                    broken = failed_nodes(logs, child["nodes"])
                if broken:
                    # Not the command's failure: skip the node, re-run the task elsewhere.
                    reason = "node failure on %s" % ",".join(broken)
                    for node in broken:
                        self.bad[node] = "%s (task %d attempt %d, exit %d)" % (
                            reason,
                            tid,
                            attempt,
                            code,
                        )
                        rows.append(
                            {
                                "ev": "node",
                                "node": node,
                                "job": self.cfg.get("job"),
                                "task": tid,
                                "attempt": attempt,
                                "reason": self.bad[node],
                            }
                        )
                    rows.append(
                        {"ev": "interrupt", "id": tid, "attempt": attempt, "reason": reason}
                    )
                else:
                    rows.append(self._end_row(tid, attempt, kind, code))
            del self.children[tid]
        if rows:
            append(self.spool, *rows)
        return bool(rows)

    def enforce(self, state):
        """Cancels and overtime: kill, then let ``reap`` record the outcome."""
        now = self.clock()
        for tid, child in self.children.items():
            task = state["tasks"].get(tid) or {}
            if task.get("cancel") and not child.get("kill"):
                child["kill"] = "cancelled"
            elif now > child["ends"] + OVERTIME_GRACE and not child.get("kill"):
                child["kill"] = "timeout"
            if child.get("kill"):
                first = child.setdefault("killed_at", now)
                sig = signal.SIGKILL if now - first > KILL_GRACE else signal.SIGTERM
                _kill_group(child["proc"].pid, sig)

    def launch(self, task, nodes, gpus):
        tid = task["id"]
        attempt = len(task.get("attempts") or []) + 1
        os.makedirs(_task_dir(self.spool, tid), exist_ok=True)
        script = _attempt_path(self.spool, tid, attempt, "sh")
        with open(script, "w", encoding="utf-8") as stream:
            stream.write(runner_script(self.spool, self.cfg, task, attempt, nodes, gpus))
        with contextlib.suppress(OSError):
            os.unlink(_attempt_path(self.spool, tid, attempt, "status"))
        append(
            self.spool,
            {
                "ev": "start",
                "id": tid,
                "attempt": attempt,
                "job": self.cfg.get("job"),
                "nodes": nodes,
                "gpus": gpus,
            },
        )
        proc = subprocess.Popen(
            ["bash", script],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.children[tid] = {
            "proc": proc,
            "attempt": attempt,
            "nodes": nodes,
            "gpus": gpus,
            "exclusive": bool(task.get("exclusive")),
            "ends": self.clock() + task_seconds(task, self.cfg.get("default_task_time") or 3600),
        }

    def tick(self):
        busy = self.reap()
        state = _load(self.spool)
        self.enforce(state)
        draining = _draining(state)
        if not draining:
            running = [
                {
                    "id": tid,
                    "nodes": c["nodes"],
                    "gpus": c["gpus"],
                    "exclusive": c["exclusive"],
                    "ends": c["ends"],
                }
                for tid, c in self.children.items()
            ]
            cfg = dict(self.cfg, nodes=self.good_nodes())
            starts, self.stuck = plan(state, cfg, running, self.clock(), self.deadline)
            for task, nodes, gpus in starts:
                self.launch(task, nodes, gpus)
                busy = True
        if busy or self.children:
            self.last_work = self.clock()
        self.heartbeat()
        return state, draining

    def should_exit(self, state, draining):
        """The reason to end the pilot now, or None."""
        if self.children:
            return None
        if draining:
            return "drained"
        pending = [t for t in state["tasks"].values() if t["state"] == "pending"]
        if pending and self.stuck == len(pending):
            return "the queued tasks cannot run in this pilot (walltime left, nodes or GPUs)"
        if self.clock() - self.last_work >= float(self.cfg.get("idle_timeout") or 600):
            return "idle"
        return None

    def interrupt_all(self, reason):
        for child in self.children.values():
            _kill_group(child["proc"].pid, signal.SIGTERM)
        deadline = time.time() + KILL_GRACE
        while time.time() < deadline and any(
            c["proc"].poll() is None for c in self.children.values()
        ):
            time.sleep(0.1)
        rows = []
        for tid, child in self.children.items():
            if child["proc"].poll() is None:
                _kill_group(child["proc"].pid, signal.SIGKILL)
            rows.append(self._closing_event(tid, child["attempt"], reason))
        self.children.clear()
        if rows:
            append(self.spool, *rows)

    def resubmit(self, state):
        """Queue the next pilot when work remains that a fresh one could run."""
        if not self.cfg.get("resubmit"):
            return None
        limit = parse_duration(self.cfg.get("time") or "1:00:00")
        default_time = self.cfg.get("default_task_time") or 3600
        margin = float(self.cfg.get("margin") or 0)
        gpn = int(self.cfg.get("gpus_per_node") or 0)
        runnable = [
            t
            for t in state["tasks"].values()
            if t["state"] == "pending"
            and can_ever_fit(t, len(self.cfg["nodes"]), gpn, limit, margin, default_time)
        ]
        if not runnable:
            return None
        verdict = limits_allow(self.cfg, self.cfg.get("job"))
        if verdict is not None:
            append(
                self.spool,
                {
                    "ev": "pilot",
                    "action": "resubmit-skipped",
                    "job": self.cfg.get("job"),
                    "reason": verdict,
                },
            )
            return None
        argv = [self.cfg.get("sbatch") or "sbatch", "--parsable"]
        if self.cfg.get("job"):
            argv.append("--dependency=afterany:%s" % self.cfg["job"])
        argv.append(os.path.join(self.spool, "pilot.sbatch"))
        code, out = _run(argv)
        job = out.strip().split(";")[0] if code == 0 else None
        append(
            self.spool,
            {
                "ev": "pilot",
                "action": "submitted" if job else "resubmit-failed",
                "job": job,
                "by": self.cfg.get("job"),
            },
        )
        return job


def limits_allow(cfg, self_job):
    """None when a successor pilot respects the site limits, else why not.

    ``max_running``: the successor runs only after this pilot (afterany), so it
    counts as one running job; ``max_submitted``: this pilot still counts while
    it is in the queue. Other jobs of the same user in the partition count too.
    """
    limits = cfg.get("limits") or {}
    if not limits.get("max_running") and not limits.get("max_submitted"):
        return None
    argv = [cfg.get("squeue") or "squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"]
    if cfg.get("partition"):
        argv += ["-p", cfg["partition"]]
    code, out = _run(argv)
    if code != 0:
        return "squeue failed (%d)" % code
    others = [
        line.strip() for line in out.splitlines() if line.strip() and line.strip() != str(self_job)
    ]
    if limits.get("max_running") and len(others) + 1 > int(limits["max_running"]):
        return "max_running=%s: %d other job(s) in the partition" % (
            limits["max_running"],
            len(others),
        )
    if limits.get("max_submitted") and len(others) + 2 > int(limits["max_submitted"]):
        return "max_submitted=%s: %d other job(s) in the partition" % (
            limits["max_submitted"],
            len(others),
        )
    return None


def _expand_nodes():
    nodelist = os.environ.get("SLURM_JOB_NODELIST") or os.environ.get("SLURM_NODELIST")
    if not nodelist:
        return [socket.gethostname().split(".")[0]]
    code, out = _run(["scontrol", "show", "hostnames", nodelist])
    nodes = [line.strip() for line in out.splitlines() if line.strip()] if code == 0 else []
    return nodes or [nodelist]


def _detect_gpus():
    code, out = _run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"])
    if code == 0:
        return len([line for line in out.split() if line.strip().isdigit()])
    code, out = _run(["rocm-smi", "--showid"])
    if code == 0:
        return len(set(line.split(":")[0] for line in out.splitlines() if line.startswith("GPU[")))
    return 0


def _time_left(job):
    """Seconds Slurm says this job has left (``squeue %L``), or None."""
    if not job:
        return None
    code, out = _run(["squeue", "-h", "-j", str(job), "-o", "%L"])
    text = out.strip()
    if code != 0 or not text or text in ("INVALID", "UNLIMITED", "NOT_SET"):
        return None
    try:
        return parse_duration(text)
    except ValueError:
        return None


def _op_pilot(options):
    """Run the dispatcher until idle, drained, out of walltime, or signalled."""
    spool = _dir(options)
    os.makedirs(os.path.join(spool, "tasks"), exist_ok=True)
    cfg = dict(options)
    cfg["job"] = cfg.get("job") or os.environ.get("SLURM_JOB_ID")
    cfg["nodes"] = cfg.get("nodes") or _expand_nodes()
    if cfg.get("gpus_per_node") is None:
        cfg["gpus_per_node"] = _detect_gpus()
    if not cfg.get("deadline"):
        left = _time_left(cfg["job"])
        if left is None:
            left = parse_duration(cfg.get("time") or "1:00:00")
        cfg["deadline"] = _now() + left
    with _flock(os.path.join(spool, "dispatcher.lock"), blocking=False) as held:
        if held is None:
            print("rcc pilot: another dispatcher holds %s; exiting" % spool, flush=True)
            return {"pilot": "already-running"}
        disp = Dispatcher(spool, cfg)
        flags = {"signal": None}

        def on_signal(signum, _frame):
            flags["signal"] = signum

        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1):
            signal.signal(signum, on_signal)
        restarts = os.environ.get("SLURM_RESTART_COUNT")
        append(
            spool,
            {
                "ev": "pilot",
                "action": "start",
                "job": cfg["job"],
                "nodes": cfg["nodes"],
                "gpus_per_node": cfg["gpus_per_node"],
                "deadline": cfg["deadline"],
                "restart": int(restarts) if restarts and restarts.isdigit() else 0,
            },
        )
        disp.recover()
        print(
            "rcc pilot %s: job %s nodes %s gpus/node %s deadline %s"
            % (
                cfg["name"],
                cfg["job"],
                ",".join(cfg["nodes"]),
                cfg["gpus_per_node"],
                _iso(cfg["deadline"]),
            ),
            flush=True,
        )
        poll = float(cfg.get("poll") or POLL_SECONDS)
        kill_margin = float(cfg.get("kill_margin") or 60)
        state = None
        while True:
            if flags["signal"] is not None:
                disp.reason = "signal %d" % flags["signal"]
                disp.interrupt_all(
                    "pilot got signal %d (preempted, requeued or cancelled)" % flags["signal"]
                )
                break
            if disp.clock() >= disp.deadline - kill_margin:
                disp.reason = "walltime"
                disp.interrupt_all("pilot reached its walltime")
                break
            state, draining = disp.tick()
            disp.reason = disp.should_exit(state, draining)
            if disp.reason:
                break
            end = time.time() + poll
            while time.time() < end and flags["signal"] is None:
                time.sleep(0.05)
        state = _load(spool)
        successor = None
        if flags["signal"] is None and not _draining(state):
            successor = disp.resubmit(state)
        disp.heartbeat(exited=True)
        append(
            spool,
            {
                "ev": "pilot",
                "action": "exit",
                "job": cfg["job"],
                "reason": disp.reason,
                "successor": successor,
            },
        )
        print("rcc pilot %s: exit (%s)" % (cfg["name"], disp.reason), flush=True)
        return {"pilot": "exited", "reason": disp.reason, "successor": successor}


# ----------------------------------- main ----------------------------------- #

OPS = {
    "submit": _op_submit,
    "ps": _op_ps,
    "status": _op_status,
    "cancel": _op_cancel,
    "attempts": _op_attempts,
    "install": _op_install,
    "event": _op_event,
    "info": _op_info,
    "list": _op_list,
    "pilot": _op_pilot,
}


def main(argv=None):
    argv = sys.argv if argv is None else argv
    if len(argv) < 3:
        print("usage: _remote_pilot.py MODE JSON", file=sys.stderr)
        return 2
    operation = OPS.get(argv[1])
    if operation is None:
        print("unknown pilot mode: %s" % argv[1], file=sys.stderr)
        return 2
    try:
        result = operation(json.loads(argv[2]))
    except (OSError, ValueError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if result is not None and argv[1] != "pilot":
        print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
