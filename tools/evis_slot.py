#!/usr/bin/env python3
"""One gate for the processors that all agents on this machine share, version 2: a fair queue.

    evis_slot.py [--slots N] [--] CMD ...          wait for N slots (default 1), run CMD, give them back
    evis_slot.py --fast [--slots 1|2] -- CMD ...   short normal job (45 s at most), may backfill while an exclusive waiter drains long jobs
    evis_slot.py --fast-lane -- CMD ...            a short job (45 s at most) in one of two extra slots, past the queue
    evis_slot.py --exclusive [--pin-cpu C] -- CMD  wait until nothing else runs, then keep everybody out (timing)
    evis_slot.py --status [--json]                 who runs, who waits

Options: --slots N, --fast, --fast-lane, --exclusive, --pin-cpu C, --timeout SECONDS, --tag TEXT. The old command line of pare_slot.py works unchanged.

From Python, one lease per phase:

    with evis_slot.acquire(slots=2, tag="proofs") as lease:
        subprocess.run(cmd, env=lease.env())

Rules:
  * First come, first served: a job for 1 or 2 slots may use slots that lie idle because the head of the queue needs more of them.
    That ends as soon as anybody ahead of it has waited 45 s ($EVIS_SLOT_BACKFILL_S), so big jobs cannot starve. Only --fast can pass an exclusive head,
    and only while a non-fast normal holder still runs. No new backfill can prolong the drain once that holder leaves.
  * A request for more slots than there are gets all of them.
  * Whoever died without giving its slots back is thrown out at the next look at the state, and what is left of its command is killed.
  * A command that is stopped, by a signal to the gate or by its timeout, is stopped with everything it started, also in other sessions and process groups.
  * A command that runs under the gate and calls the gate again gets its slots out of those its caller holds, so it cannot wait for itself.
  * $EVIS_SLOT_DEPTH says how many gates there are around a command. Above 8 the gate refuses with exit code 2 before starting anything.
    $EVIS_SLOT_MAX_DEPTH can lower this limit. The outermost command receives depth 1.
  * The cap is read again at every look: /tmp/pare_cpu_slots/max_slots, then max_slots in the state directory, then $PARE_MAX_CPU_SLOTS, then 6.

The state is in $EVIS_SLOT_DIR (default /tmp/evis-slots): state.json, only touched under state.lock. Every slot in use there also holds one of the lock files of
version 1 in /tmp/pare_cpu_slots, so processes that still run version 1 and this version never use more than the cap together.
"""
import atexit
import contextlib
import ctypes
import fcntl
import json
import math
import os
import resource
import select
import signal
import subprocess
import sys
import time

STATE_DIR, V1_DIR = "/tmp/evis-slots", "/tmp/pare_cpu_slots"
DEFAULT_CAP, MOST_CAP = 6, 16  # version 1 has the same two numbers
FAST_CAP, FAST_TIMEOUT = 2, 45.0
BACKFILL_SLOTS, BACKFILL_GRACE_S = 2, 45.0  # how big a job that passes others may be, and how long the others put up with it
GRACE = 10.0  # seconds between passing on a signal and SIGKILL
TIMEOUT_GRACE = 2.0  # the same after a timeout. SIGTERM comes first because make and ninja then delete half-written files
NAP, MOST_NAP = 0.05, 0.25  # seconds between two looks at the state, for the head of the queue and for those far behind
WORKER_VARS = ("EVIS_WORKERS", "PARE_WORKERS", "PARE_JOBS", "CARGO_BUILD_JOBS", "PARE_BUILD_JOBS", "RAYON_NUM_THREADS", "OMP_NUM_THREADS",
               "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
TICKET_VAR = "EVIS_SLOT_TICKET"  # tells a command which lease it runs under
DEPTH_VAR, MOST_DEPTH_VAR, MOST_DEPTH = "EVIS_SLOT_DEPTH", "EVIS_SLOT_MAX_DEPTH", 8  # how many gates are around this one, and how many there may be
KILL_WAIT = 5.0  # seconds to wait for processes to be gone after SIGKILL
PR_SET_PDEATHSIG, PR_SET_DUMPABLE, PR_SET_CHILD_SUBREAPER = 1, 4, 36
_libc = ctypes.CDLL(None)


class SlotError(Exception):
    """A request that could never be served."""


class Stopped(Exception):
    """A signal came while the request was waiting."""


# Where things are, and how many slots there are now


def state_dir() -> str:
    return os.environ.get("EVIS_SLOT_DIR") or STATE_DIR


def v1_dir() -> str | None:
    """Version 1's directory. A private state directory has none, unless $EVIS_SLOT_V1_DIR names one."""
    return os.environ.get("EVIS_SLOT_V1_DIR") or (V1_DIR if state_dir() == STATE_DIR else None)


def max_slots() -> int:
    def words():
        for d in (v1_dir(), state_dir()):
            if d:
                with contextlib.suppress(OSError), open(f"{d}/max_slots") as f:
                    yield f.read()
        yield os.environ.get("PARE_MAX_CPU_SLOTS", "")

    for word in words():
        with contextlib.suppress(ValueError):
            if 1 <= int(word) <= MOST_CAP:
                return int(word)
    return DEFAULT_CAP


def _depth() -> int:
    try:
        depth = int(os.environ.get(DEPTH_VAR) or "0")
        if depth >= 0:
            return depth
    except ValueError:
        pass
    raise SlotError(f"invalid {DEPTH_VAR}: expected a non-negative integer")


def backfill_grace() -> float:
    with contextlib.suppress(ValueError):
        return float(os.environ.get("EVIS_SLOT_BACKFILL_S", ""))
    return BACKFILL_GRACE_S


# Processes


def _process(pid: int) -> tuple[str, int, int] | None:
    """State, parent and start time. The command name need not be UTF-8."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            fields = f.read().rpartition(b")")[2].split()
        return fields[0].decode(), int(fields[1]), int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def _stat(pid: int) -> tuple[str, int] | None:
    if info := _process(pid):
        return info[0], info[2]


def _alive(pid: int, born: int | None = None) -> bool:
    """False too for a zombie, which os.kill still finds, and for another process that got the same number later."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # it is there and belongs to someone else
    stat = _stat(pid)
    return stat is None or (stat[0] not in "ZX" and born in (None, stat[1]))


def _signal_group(pgid: int, sig: int) -> bool:
    """False if nobody is left in the group."""
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def _processes() -> dict[int, tuple[str, int, int]]:
    """{pid: (state letter, parent, start time)} of all processes that can be seen."""
    return {int(name): info for name in os.listdir("/proc") if name.isdigit() and (info := _process(int(name)))}


def _offspring(pid: int, but=()) -> dict[int, int]:
    """{pid: start time} of everything below a process that still runs. `but`: children to leave out, with all that is below them."""
    seen, below, out, todo = _processes(), {}, {}, [pid]
    for p, (_, parent, _) in seen.items():
        below.setdefault(parent, []).append(p)
    while todo:
        for p in below.get(todo.pop(), ()):
            if p not in but and p not in out:
                todo.append(p)
                out[p] = seen[p][2]
    return {p: born for p, born in out.items() if seen[p][0] not in "ZX"}


def _marked(tickets) -> dict[int, int]:
    """{pid: start time} of all processes that were started under one of these leases, wherever they are by now. What turned its core dumps off cannot be read."""
    marks = {f"{TICKET_VAR}={t}".encode() for t in tickets}
    out = {}
    for name in os.listdir("/proc"):
        if name.isdigit():
            with contextlib.suppress(OSError), open(f"/proc/{name}/environ", "rb") as f:
                stat = _stat(int(name))
                if stat and stat[0] not in "ZX" and not marks.isdisjoint(f.read().split(b"\0")):
                    out[int(name)] = stat[1]
    return out


def _group_of(pid: int) -> int | None:
    with contextlib.suppress(ProcessLookupError):
        return os.getpgid(pid)


def _signal_one(pid: int, born: int, sig: int) -> None:
    """Never to another process that got the number in the meantime: the file descriptor stands for the process that is looked at after it was opened."""
    with contextlib.suppress(OSError):
        fd = os.pidfd_open(pid)
        try:
            if (stat := _stat(pid)) and stat[1] == born:
                signal.pidfd_send_signal(fd, sig)
        finally:
            os.close(fd)


def _kill_all(find, seconds: float) -> None:
    """SIGKILL for all that find() names, again and again until it names nobody: a process may have started another one in between."""
    until = time.monotonic() + seconds
    while left := find():
        for pid, born in left.items():
            _signal_one(pid, born, signal.SIGKILL)
        if time.monotonic() > until:
            sys.stderr.write(f"[evis_slot] these do not end after SIGKILL: {' '.join(map(str, left))}\n")
            return
        time.sleep(0.01)


def _bury(mine: int) -> None:
    """Take note of the end of adopted children, so that they do not stay zombies. Not of `mine`, for which Popen waits."""
    with contextlib.suppress(ChildProcessError):
        while (gone := os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)) and gone.si_pid != mine:
            os.waitpid(gone.si_pid, os.WNOHANG)


def no_core_dumps() -> None:
    _libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


# The state


def _is_job(job, active=False) -> bool:
    """Check fields before using them for arithmetic, process lookup or signals."""
    def timestamp(x):
        return type(x) in (int, float) and 0 <= x < 2**63

    def process(p):
        return (isinstance(p, dict) and type(p.get("pid")) is int and 0 < p["pid"] < 2**31
                and "born" in p and (p["born"] is None or type(p["born"]) is int and p["born"] >= 0))

    return (process(job) and isinstance(job.get("ticket_id"), str) and bool(job["ticket_id"])
            and type(job.get("slots")) is int and job["slots"] > 0 and timestamp(job.get("enqueued_ts"))
            and isinstance(job.get("tag"), str) and isinstance(job.get("fast_lane"), bool) and isinstance(job.get("exclusive"), bool)
            and isinstance(job.get("fast", False), bool)
            and "parent" in job and isinstance(job["parent"], str | None)
            and (job.get("child") is None or process(job["child"]))
            and (not active or timestamp(job.get("start_ts"))))


def _load(path: str) -> dict:
    try:
        with open(path) as f:
            state = json.load(f)
        if isinstance(state["active"], dict) and isinstance(state["queue"], list):
            whole = {"active": {t: job for t, job in state["active"].items() if t and t.isascii() and _is_job(job, active=True)},
                     "queue": [job for job in state["queue"] if _is_job(job)]}
            if lost := len(state["active"]) + len(state["queue"]) - len(whole["active"]) - len(whole["queue"]):
                sys.stderr.write(f"[evis_slot] {path}: {lost} entries are damaged and left out\n")
            return whole
    except FileNotFoundError:
        pass
    except (ValueError, KeyError, TypeError, RecursionError):
        sys.stderr.write(f"[evis_slot] {path} is damaged, starting with an empty one\n")
    return {"active": {}, "queue": []}


def _around(state: dict, ticket: str | None) -> list[str]:
    """The leases that run now and are around a command with this ticket, the closest one first."""
    out = []
    while ticket in state["active"] and ticket not in out:
        out.append(ticket)
        ticket = state["active"][ticket]["parent"]
    return out


def _parent_ticket(state: dict) -> str | None:
    """Recover a lost ticket only for a descendant of a recorded command, checking PID reuse."""
    children = {(child["pid"], child["born"]): t for t, job in state["active"].items() if (child := job.get("child"))}
    pid, seen = os.getpid(), set()
    while children and pid > 1 and pid not in seen and (info := _process(pid)):
        seen.add(pid)
        if ticket := children.get((pid, info[2])):
            return ticket
        pid = info[1]


def _reap(state: dict) -> None:
    active = state["active"]
    dead = {t for t, job in active.items() if not _alive(job["pid"], job["born"])}
    if dead:
        inside = {t for t in active if not dead.isdisjoint(_around(state, t))}
        for ticket in inside:
            if child := active[ticket].get("child"):
                stat = _stat(child["pid"])
                if stat is None or stat[1] == child["born"]:  # otherwise this number has a new owner
                    _signal_group(child["pid"], signal.SIGKILL)
        # One scan per pass, even when a lot of holders died together.
        _kill_all(lambda: _marked(inside), 1.0)
        for ticket in dead:
            del active[ticket]
    state["queue"] = [job for job in state["queue"] if _alive(job["pid"], job["born"])]


def _lock_file(where: str) -> int:
    """The lock, held. If somebody deleted the file while this process waited for it, the lock on it keeps nobody out any more, so it starts over with the new one."""
    while True:
        os.makedirs(where, exist_ok=True)
        lock = os.open(f"{where}/state.lock", os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with contextlib.suppress(FileNotFoundError):
                if os.path.samestat(os.fstat(lock), os.stat(f"{where}/state.lock")):
                    return lock
        except BaseException:
            os.close(lock)
            raise
        os.close(lock)


@contextlib.contextmanager
def _locked():
    """The state without the dead. Changes are written at the end, unless the block raises."""
    where = state_dir()
    lock = _lock_file(where)
    try:
        state = _load(f"{where}/state.json")
        before = json.dumps(state)
        _reap(state)
        yield state
        after = json.dumps(state)
        if after != before:
            with open(f"{where}/state.json.new", "w") as f:
                f.write(after)
            os.replace(f"{where}/state.json.new", f"{where}/state.json")
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)  # closing is not enough if another thread forked in between: the copy would keep the lock
        os.close(lock)


# Who may start


def _lane(state: dict, job: dict) -> str:
    """Each lane is a queue of its own: the normal one, the fast one, and one inside every lease whose command calls the gate again."""
    if job["parent"] in state["active"]:
        return job["parent"]
    return "fast" if job["fast_lane"] else "normal"


def _in_use(state: dict, lane: str) -> int:
    return sum(job["slots"] for job in state["active"].values() if _lane(state, job) == lane)


def _exclusive_runs(state: dict) -> bool:
    return any(job["exclusive"] for job in state["active"].values())


def _ahead(state: dict, job: dict) -> int:
    lane = [other["ticket_id"] for other in state["queue"] if _lane(state, other) == _lane(state, job)]
    return lane.index(job["ticket_id"])


def _lets_pass(job: dict) -> bool:
    """Whether small jobs may still pass this waiting one. Not if the clock was set back, because then nobody knows how long it has waited."""
    return not job["exclusive"] and 0 <= time.time() - job["enqueued_ts"] < backfill_grace()


def _draining(state: dict) -> bool:
    """Only existing ordinary holders can keep the backfill window open."""
    return any(_lane(state, j) == "normal" and not j.get("fast") and not j["exclusive"] for j in state["active"].values())


def _may_pass(state: dict, job: dict, cap: int) -> bool:
    """Whether a job that is not the head of the normal queue may take idle slots."""
    if _lane(state, job) != "normal" or job["exclusive"] or min(job["slots"], cap) > BACKFILL_SLOTS:
        return False
    ahead = [other for other in state["queue"] if _lane(state, other) == "normal"][:_ahead(state, job)]
    idle = cap - _in_use(state, "normal")
    if ahead and ahead[0]["exclusive"] and job.get("fast"):
        # An exclusive ticket's slots field is its worker budget, not its demand.
        # Ordinary waiters behind it cannot start, even if they would fit.
        return (job["slots"] <= idle and _draining(state)
                and not any(other.get("fast") and other["slots"] <= idle for other in ahead))
    # Somebody ahead who could start right now has only not looked yet. Those slots are not left over.
    could_start = any(min(other["slots"], cap) <= (min(idle, BACKFILL_SLOTS) if i else idle) for i, other in enumerate(ahead))
    return all(map(_lets_pass, ahead)) and not could_start


def _grant(state: dict, job: dict, cap: int, grab) -> int:
    """How many slots the queued job gets now, 0 if it has to wait. grab(n, among) takes version 1's lock files and says whether there are n by now."""
    if _ahead(state, job) and not _may_pass(state, job, cap):
        return 0
    lane = _lane(state, job)
    if lane in state["active"]:
        cap = state["active"][lane]["slots"]
        want = cap if job["exclusive"] else min(job["slots"], cap)
        return want if _in_use(state, lane) + want <= cap else 0
    if _exclusive_runs(state):
        return 0
    if lane == "fast":
        # An exclusive job that only waits for the fast lane goes first. Otherwise one short job after the other could keep it out for ever.
        return 0 if _in_use(state, "fast") >= FAST_CAP or any(other.get("reserved") for other in state["queue"]) else 1
    used = _in_use(state, "normal")
    if job["exclusive"]:
        job["reserved"] = grab(MOST_CAP, MOST_CAP) and used == 0
        return cap if job["reserved"] and _in_use(state, "fast") == 0 else 0
    want = min(job["slots"], cap)
    return want if grab(want, cap) and used + want <= cap else 0


class Lease:
    """Slots that are held, made by acquire(). slots is how many, workers is how many processes the holder should start."""

    def __init__(self, slots, fast_lane, exclusive, tag, timeout, fast=False):
        if fast and (fast_lane or exclusive or (slots or 1) > BACKFILL_SLOTS):
            raise SlotError("--fast needs 1 or 2 normal slots, without --exclusive or --fast-lane")
        if fast and timeout is not None and not 0 < timeout <= FAST_TIMEOUT:
            raise SlotError(f"--fast allows at most {FAST_TIMEOUT:g} seconds")
        if fast_lane and exclusive:
            raise SlotError("fast lane and exclusive exclude each other")
        self.depth = _depth()
        self._check_depth(tag)
        self.ticket_id = f"{os.getpid()}-{os.urandom(4).hex()}"
        self.slots = self.workers = 0
        self.timeout = FAST_TIMEOUT if (fast_lane or fast) and timeout is None else timeout
        self._budget = slots
        self._v1_locks: dict[int, int] = {}
        self._held = True
        self._job = {"ticket_id": self.ticket_id, "pid": os.getpid(), "born": (_stat(os.getpid()) or (0, None))[1],
                     "slots": 1 if fast_lane else max(1, slots or 1), "enqueued_ts": time.time(), "tag": tag, "fast_lane": fast_lane,
                     "exclusive": exclusive, "parent": os.environ.get(TICKET_VAR)}
        if fast:
            self._job["fast"] = True

    def _check_depth(self, tag: str) -> None:
        most = MOST_DEPTH
        with contextlib.suppress(ValueError):
            most = min(most, max(0, int(os.environ.get(MOST_DEPTH_VAR, ""))))
        if self.depth > most:
            raise SlotError(f"refused, nothing was started: there are {self.depth} gates around this one already, and {most} is the limit (${MOST_DEPTH_VAR}). "
                            f"Most likely the command calls itself through the gate, for example because an argument got lost: {tag or '?'}")

    def env(self, base=None) -> dict:
        """The environment for commands that run under this lease."""
        env = dict(os.environ if base is None else base)
        env.update(dict.fromkeys(WORKER_VARS, str(self.workers)))
        env["MAKEFLAGS"] = f"-j{self.workers}"
        env[TICKET_VAR] = self.ticket_id
        env[DEPTH_VAR] = str(self.depth + 1)
        return env

    def _grab_v1(self, n: int, among: int) -> bool:
        """Take free lock files until there are n. What is there already stays. _try() sees to it that only one job at a time collects."""
        where = v1_dir()
        if not where:
            return True
        os.makedirs(where, exist_ok=True)
        for i in range(among):
            if len(self._v1_locks) >= n:
                break
            if i not in self._v1_locks:
                fd = os.open(f"{where}/slot_{i}.lock", os.O_CREAT | os.O_RDWR, 0o666)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    os.close(fd)
                    continue
                os.ftruncate(fd, 0)
                os.write(fd, f"{os.getpid()}\n".encode())
                self._v1_locks[i] = fd
        return len(self._v1_locks) >= n

    def _drop_v1(self, keep: int = 0) -> None:
        while len(self._v1_locks) > keep:
            _, fd = self._v1_locks.popitem()
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _try(self) -> tuple[int, int, float]:
        """(slots, 0, 0) or (0, jobs ahead of this one, seconds until the next look)."""
        with _locked() as state:
            cap = max_slots()
            job = next((job for job in state["queue"] if job["ticket_id"] == self.ticket_id), None)
            if job is None:  # the first look, or somebody deleted the state
                job = dict(self._job)
                if job["parent"] not in state["active"]:
                    job["parent"] = _parent_ticket(state)
                self.depth = max(self.depth, len(_around(state, job["parent"])))  # if somebody took the variable away, or a gate without it is in between
                self._check_depth(job["tag"])
                if job["exclusive"] and job["parent"] in state["active"] and not _exclusive_runs(state):
                    raise SlotError("an exclusive job inside a job that is not exclusive would wait for its own caller")
                state["queue"].append(job)
            got = _grant(state, job, cap, self._grab_v1)
            if not got:
                ahead = _ahead(state, job)
                # Keep the legacy lock reservation unless a fast request can
                # actually use the idle slots. Only the head may collect.
                backfill = job["exclusive"] and _draining(state) and any(
                    other.get("fast") and _lane(state, other) == "normal" and _may_pass(state, other, cap)
                    for other in state["queue"])
                if ahead or _lets_pass(job) or backfill:
                    self._drop_v1()
                return 0, ahead, MOST_NAP if _exclusive_runs(state) else min(NAP * (ahead + 1), MOST_NAP)  # a timing run wants quiet
            state["queue"].remove(job)
            job.pop("reserved", None)
            state["active"][self.ticket_id] = {**job, "slots": got, "start_ts": time.time()}
        if not job["exclusive"]:
            self._drop_v1(keep=got)  # more than that only if the cap went down while this job was collecting
        return got, 0, 0.0

    def _wait(self, stop) -> None:
        atexit.register(self.release)
        began, told = time.monotonic(), False
        try:
            while True:
                self.slots, ahead, nap = self._try()
                if self.slots:
                    break
                if stop and stop():
                    raise Stopped
                if not told and time.monotonic() - began > 5:
                    told = True
                    sys.stderr.write(f"[evis_slot] waiting for {'all' if self._job['exclusive'] else self._job['slots']} of {max_slots()} CPU slot(s), "
                                     f"{ahead} ahead in the queue...\n")
                    sys.stderr.flush()
                time.sleep(nap)
        except BaseException:
            self.release()
            raise
        self.workers = min(self._budget or self.slots, self.slots)

    def _set_child(self, pid: int) -> None:
        """From now on the command's process group is killed if this process dies without release()."""
        with _locked() as state:
            if self.ticket_id in state["active"]:
                state["active"][self.ticket_id]["child"] = {"pid": pid, "born": (_stat(pid) or (0, None))[1]}

    def release(self) -> None:
        """Give the slots back. A second call does nothing, nor does a call in a forked copy of the holder."""
        if not self._held or os.getpid() != self._job["pid"]:
            return
        try:
            with _locked() as state:
                state["active"].pop(self.ticket_id, None)
                state["queue"] = [job for job in state["queue"] if job["ticket_id"] != self.ticket_id]
        finally:
            self._drop_v1()
        self._held = False
        atexit.unregister(self.release)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()


def acquire(slots: int | None = None, fast_lane: bool = False, exclusive: bool = False, tag: str = "", timeout: float | None = None, _stop=None, *, fast: bool = False) -> Lease:
    """Wait for the slots and return the lease, for a with statement or for release().

    slots: default 1. With exclusive, the number of workers and not of slots, default all.
    fast: a short normal job eligible for backfill during an exclusive drain.
    timeout: how long the job may run. Only the command line enforces it. From Python, pass lease.timeout to subprocess.run().
    Do not call this again while the same process holds a lease: it would wait for itself as soon as the slots run out.
    """
    lease = Lease(slots, fast_lane, exclusive, tag, timeout, fast)
    lease._wait(_stop)
    return lease


def status() -> dict:
    with _locked() as state:
        ours = {str(job["pid"]) for job in [*state["active"].values(), *state["queue"]]}
        others, where = [], v1_dir()
        for i in range(MOST_CAP if where else 0):
            with contextlib.suppress(OSError), open(f"{where}/slot_{i}.lock") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    pid = f.read().strip()
                    if pid not in ours:
                        others.append(pid)
        return {"max_slots": max_slots(), "active_normal_slots": _in_use(state, "normal"), "version_1_slots": len(others), "queue_depth": len(state["queue"]),
                "fast_lane": {"cap": FAST_CAP, "active": _in_use(state, "fast"), "waiting": sum(_lane(state, job) == "fast" for job in state["queue"])},
                "exclusive_active": _exclusive_runs(state), "active": state["active"], "queue": state["queue"], "version_1_pids": others}


def status_text(s: dict) -> str:
    def line(word, job, since):
        kind = "exclusive" if job["exclusive"] else "fast lane" if job["fast_lane"] else f"{job['slots']} slot(s)"
        if job.get("fast"):
            kind = f"fast {job['slots']}"
        return f"  {word:<8}{kind:<11}{max(0, time.time() - since):>7.0f} s  pid {job['pid']:<9}{job['tag']}"

    fast = s["fast_lane"]
    return "\n".join([f"slots: {s['active_normal_slots'] + s['version_1_slots']} of {s['max_slots']} in use ({s['version_1_slots']} by version 1), "
                      f"queue: {s['queue_depth']}, fast lane: {fast['active']} of {fast['cap']}, exclusive: {'yes' if s['exclusive_active'] else 'no'}",
                      *(line("runs", job, job["start_ts"]) for job in s["active"].values()), *(line("waits", job, job["enqueued_ts"]) for job in s["queue"])])


# The command line


def _end_all(proc, kill_at: float, others, sig: int) -> None:
    """Until `kill_at` the command and what it started may clean up. What left its process group hears of it once the group is gone: by then whoever would have
    told it is dead. evis_test.py for example gives every suite a session of its own, so the workers of a suite are in none that the gate knows."""
    def left():
        _bury(proc.pid)
        return _offspring(os.getpid(), others)

    told = set()
    while time.monotonic() < kill_at and (some := left()):
        proc.poll()
        if proc.pid not in map(_group_of, some):
            for pid, born in some.items():
                if (pid, born) not in told:
                    told.add((pid, born))
                    _signal_one(pid, born, sig)
        time.sleep(0.02)
    if proc.poll() is None:
        _signal_group(proc.pid, signal.SIGKILL)
        proc.wait()
    _kill_all(left, KILL_WAIT)
    _bury(proc.pid)


def _run(lease: Lease, cmd: list[str], got: list[int], wake: int, pin_cpu: int | None) -> int:
    """Run the command in a process group of its own. got: signals that came, filled by the handler, which also makes wake readable."""
    me = os.getpid()
    others = [p for p, (_, parent, _) in _processes().items() if parent == me]  # of whoever became this process by exec

    def in_child():
        _libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)  # even SIGKILL for this process ends the command
        if os.getppid() != me:
            os._exit(1)
        if pin_cpu is not None:
            os.sched_setaffinity(0, {pin_cpu})

    # What a command leaves behind when it ends goes to this process and not to init, and so it can be found and killed if the command is stopped.
    _libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    try:
        proc = subprocess.Popen(cmd, env=lease.env(), start_new_session=True, preexec_fn=in_child)
    except OSError as e:
        sys.stderr.write(f"[evis_slot] cannot run {cmd[0]}: {e.strerror}\n")
        return 127 if isinstance(e, FileNotFoundError) else 126
    kill_at = ended = None
    try:
        lease._set_child(proc.pid)
        end_at = None if lease.timeout is None else time.monotonic() + lease.timeout
        timed_out, passed_on = False, 0
        poller = select.poll()
        ended = os.pidfd_open(proc.pid)
        poller.register(ended, select.POLLIN)
        poller.register(wake, select.POLLIN)
        while proc.poll() is None:
            now = time.monotonic()
            while passed_on < len(got):
                _signal_group(proc.pid, got[passed_on])
                passed_on += 1
                kill_at = kill_at or now + GRACE
            if end_at and now >= end_at:
                sys.stderr.write(f"[evis_slot] stopped after {lease.timeout:g} s: {lease._job['tag']}\n")
                _signal_group(proc.pid, signal.SIGTERM)
                timed_out, end_at, kill_at = True, None, now + TIMEOUT_GRACE
            if kill_at and now >= kill_at:
                _signal_group(proc.pid, signal.SIGKILL)
            next_at = min((t for t in (end_at, kill_at) if t and t > now), default=None)
            for fd, _ in poller.poll(None if next_at is None else max(1.0, (next_at - time.monotonic()) * 1000 + 1)):
                if fd == wake:
                    os.read(wake, 512)
            _bury(proc.pid)
    finally:
        if ended is not None:
            os.close(ended)
        if got and not kill_at:  # signal and exit arrived at the same time
            _signal_group(proc.pid, got[0])
            kill_at = time.monotonic() + GRACE
        if kill_at or proc.poll() is None:
            _end_all(proc, kill_at or 0.0, others, got[0] if got else signal.SIGTERM)
    return 124 if timed_out else proc.returncode


def main(argv: list[str]) -> int:
    usage = __doc__.split("\n\n")[1]
    opts = {"--slots": None, "--pin-cpu": None, "--timeout": None, "--tag": None}
    flags = dict.fromkeys(("--fast", "--fast-lane", "--exclusive", "--status", "--json"), False)
    args = list(argv)
    try:
        while args and args[0].startswith("--"):
            word = args.pop(0)
            name, eq, value = word.partition("=")
            if word == "--":
                break
            if word == "--help":
                print(__doc__)
                return 0
            if word in flags:
                flags[word] = True
            elif name in opts:
                opts[name] = value if eq else args.pop(0)
            else:
                raise ValueError(f"unknown option {word}")
        slots = None if opts["--slots"] is None else max(1, int(opts["--slots"]))
        pin_cpu = None if opts["--pin-cpu"] is None else int(opts["--pin-cpu"])
        timeout = None if opts["--timeout"] is None else float(opts["--timeout"])
        if pin_cpu is not None and pin_cpu not in os.sched_getaffinity(0):
            raise ValueError(f"there is no CPU {pin_cpu} here")
        if timeout is not None and not (math.isfinite(timeout) and timeout > 0):
            raise ValueError("--timeout must be more than 0")
        if not args and not flags["--status"]:
            raise ValueError("no command")
    except (ValueError, IndexError) as e:
        sys.stderr.write(f"[evis_slot] {e}\n{usage}\n")
        return 2
    if flags["--status"]:
        now = status()
        print(json.dumps(now, indent=1) if flags["--json"] else status_text(now))
        return 0

    no_core_dumps()
    # The handler only takes a note, so a signal can never leave the state half changed. The pipe wakes up the wait for the command.
    got: list[int] = []
    wake, wake_in = os.pipe()
    os.set_blocking(wake_in, False)
    signal.set_wakeup_fd(wake_in, warn_on_full_buffer=False)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT):
        if signal.getsignal(sig) != signal.SIG_IGN:  # nohup, or a background job of a shell script
            signal.signal(sig, lambda n, _: got.append(n))
    signal.signal(signal.SIGCHLD, lambda *_: None)  # only to wake up: an adopted child has to be buried
    rc = 1
    try:
        command = " ".join(args)
        tag = opts["--tag"] or (command if len(command) <= 100 else command[:47] + " ... " + command[-48:])
        with acquire(slots, flags["--fast-lane"], flags["--exclusive"], tag, timeout, _stop=lambda: got, fast=flags["--fast"]) as lease:
            if pin_cpu is not None:
                lease.workers = 1
            if not got:
                rc = _run(lease, args, got, wake, pin_cpu)
    except Stopped:
        pass
    except SlotError as e:
        sys.stderr.write(f"[evis_slot] {e}\n")
        return 2
    if got:  # end the way the caller expects after this signal
        signal.signal(got[0], signal.SIG_DFL)
        os.kill(os.getpid(), got[0])
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
