#!/usr/bin/env python3
"""What the shared tools do when something goes wrong: a command that calls itself through the gate, killed processes, damaged files, twelve processes at once.

    python3 -B tools/test_evis_slot_and_cache_hardening.py [-v] [Class ...]        about a minute

    Depth    a gate inside a gate inside a gate: it has to stop, whatever happens to the environment on the way
    Stop     whoever is stopped goes with everything he started
    State    dead processes, damaged entries and a lock file that somebody deleted
    Runner   evis_test.py: its tables, its history, and Ctrl-C
    Caches   half files, empty files, a damaged database, writers that are killed
    Audit    pare_x86_audit must not call something right that it has not looked at

Every test has directories of its own, so the real gate and the real caches never notice. What recurses here ends by itself after LEVELS levels even if the gate does not stop
it, so this file is no danger on any version of the gate. $EVIS_HARDENING_TOOLS: test the tools in another folder, to see what an old version does.
"""
import collections
import concurrent.futures
import contextlib
import ctypes
import fcntl
import json
import multiprocessing
import os
import random
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE: a crash is not dumped, which can stall WSL
TOOLS = Path(os.environ.get("EVIS_HARDENING_TOOLS") or Path(__file__).resolve().parent)
sys.path.insert(0, str(TOOLS))
import evis_slot  # noqa: E402
import evis_test  # noqa: E402
from evis_cache import artifact_cache, config, smt_cache  # noqa: E402

GATE, PYTHON, LEVELS = str(TOOLS / "evis_slot.py"), sys.executable, 14
FORK = multiprocessing.get_context("fork")
UNSAT, SAT = ("unsat", "unsat"), ("sat", "sat")


def setUpModule():
    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGQUIT):  # ignored if a script started this with &, and the gate would inherit that
        signal.signal(sig, signal.default_int_handler if sig == signal.SIGINT else signal.SIG_DFL)


def runs(pid):
    stat = evis_slot._stat(pid)
    return stat is not None and stat[0] not in "ZX"


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="evis-hardening-")
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_SLOT_", "EVIS_PROOF_CACHE", "EVIS_NO_PROOF", "PARE_CONTRACT_CACHE")) and k != "PARE_MAX_CPU_SLOTS"}
        mine = {"EVIS_SLOT_DIR": str(self.dir / "state"), "EVIS_PROOF_CACHE": str(self.dir / "cache"), "EVIS_CACHE_KEY": str(self.dir / "key/cache.key"), "EVIS_TEST_HISTORY": str(self.dir / "history.json")}
        patch = mock.patch.dict(os.environ, clean | mine, clear=True)
        patch.start()
        self.addCleanup(patch.stop)
        (self.dir / "state").mkdir()
        (self.dir / "state/max_slots").write_text("4\n")

    def until(self, what, seconds=8.0):
        began = time.monotonic()
        while not (got := what()):
            self.assertLess(time.monotonic() - began, seconds, "waited too long")
            time.sleep(0.005)
        return got

    def gate(self, *args, seconds=40, **more):
        return subprocess.run([PYTHON, "-B", GATE, *map(str, args)], capture_output=True, text=True, timeout=seconds, **more)

    def start(self, *args, **more):
        p = subprocess.Popen([PYTHON, "-B", GATE, *map(str, args)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **more)
        self.addCleanup(lambda: (p.kill(), p.wait(), evis_slot.status()))
        return p

    def python(self, text, name="command.py"):
        """A program that finds its folder in `here`. Everything it starts is killed at the end of the test, if it wrote the number down with note()."""
        head = f"""import ctypes, os, signal, subprocess, sys, time
here = {str(self.dir)!r}
def note(name, pid=None):
    with open(f"{{here}}/{{name}}.part", "w") as f: f.write(str(pid or os.getpid()))
    os.rename(f"{{here}}/{{name}}.part", f"{{here}}/{{name}}.pid")
"""
        path = self.dir / name
        path.write_text(head + text)
        self.addCleanup(self.sweep)
        return [PYTHON, "-B", str(path)]

    def noted(self, name):
        path = self.dir / f"{name}.pid"
        return int(path.read_text()) if path.exists() else None

    def sweep(self):
        for f in self.dir.glob("*.pid"):
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(f.read_text()), signal.SIGKILL)

    def assertEmpty(self):
        s = evis_slot.status()
        self.assertEqual((s["active"], s["queue"]), ({}, []))


class Depth(Case):
    def itself(self, change=""):
        """A script that calls the gate with itself, as in the accident: 4181 processes in 34 seconds. `change`: what it does to the environment first."""
        script = self.dir / "again.sh"
        script.write_text(f"echo $EVIS_SLOT_DEPTH >> {self.dir}/log\n[ $(wc -l < {self.dir}/log) -ge {LEVELS} ] && exit 0\n{change}\n{PYTHON} -B {GATE} -- sh {script} $1\n")
        r = self.gate("--", "sh", script)
        return r, (self.dir / "log").read_text().split("\n")[:-1]

    def test_a_command_that_calls_itself(self):
        r, levels = self.itself()
        self.assertEqual((r.returncode, levels), (2, [str(i) for i in range(1, 10)]))  # one gate, and eight inside it
        self.assertEqual(r.stderr.count("refused, nothing was started"), 1, r.stderr)
        self.assertIn("again.sh", r.stderr)
        self.assertEmpty()

    def test_a_command_that_calls_itself_and_loses_the_counter(self):
        r, levels = self.itself("unset EVIS_SLOT_DEPTH")
        self.assertEqual((r.returncode, len(levels)), (2, 9), r.stderr)
        self.assertEmpty()

    def test_a_command_that_calls_itself_and_loses_the_ticket(self):
        """The active caller's ticket can be recovered even with no spare slots."""
        (self.dir / "state/max_slots").write_text("1\n")
        r, levels = self.itself("unset EVIS_SLOT_TICKET")
        self.assertEqual((r.returncode, len(levels)), (2, 9), r.stderr)
        self.assertEmpty()

    def test_no_counter_or_ticket(self):
        r, levels = self.itself("unset EVIS_SLOT_DEPTH EVIS_SLOT_TICKET")
        self.assertEqual((r.returncode, levels), (2, [str(i) for i in range(1, 10)]), r.stderr)
        self.assertEmpty()

    def test_the_limit(self):
        for depth, most, want in ((8, None, 0), (9, None, 2), (4181, None, 2), (2, "1", 2), (1, "1", 0), (0, "0", 0), (1, "0", 2), (12, "12", 2),
                                  (9, "999", 2), (9, "many", 2), (9, "", 2), ("x", None, 2), ("", None, 0), (-3, None, 2), ("9" * 5000, None, 2)):
            with self.subTest(depth=depth, most=most):
                env = {**os.environ, "EVIS_SLOT_DEPTH": str(depth), **({} if most is None else {"EVIS_SLOT_MAX_DEPTH": most})}
                began = time.monotonic()
                r = self.gate("--", "sh", "-c", "echo $EVIS_SLOT_DEPTH", env=env)
                self.assertEqual(r.returncode, want, r.stderr)
                self.assertEqual(r.stdout, f"{max(0, depth) + 1 if isinstance(depth, int) else 1}\n" if want == 0 else "")
                self.assertLess(time.monotonic() - began, 5)
                if want == 2:
                    self.assertIn("EVIS_SLOT_", r.stderr)
                    self.assertNotIn("Traceback", r.stderr)
        self.assertEmpty()

    def test_refusal_does_not_wait_for_the_state_lock(self):
        with open(self.dir / "state/state.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = self.gate("--slots", 2, "--", "touch", self.dir / "ran", seconds=3,
                               env={**os.environ, "EVIS_SLOT_DEPTH": "9", "EVIS_SLOT_MAX_DEPTH": "1000"})
            self.assertEqual(result.returncode, 2)
            self.assertFalse((self.dir / "ran").exists())
            self.assertFalse((self.dir / "state/state.json").exists())

    def test_other_ways_in(self):
        for args in (["--fast-lane"], ["--exclusive"], ["--slots", 4]):
            self.assertEqual(self.gate(*args, "--", "true", env={**os.environ, "EVIS_SLOT_DEPTH": "9"}).returncode, 2, args)
        self.assertEqual(self.gate("--status", env={**os.environ, "EVIS_SLOT_DEPTH": "9"}).returncode, 0)  # looking is always allowed
        with evis_slot.acquire() as lease:
            self.assertEqual(lease.env()["EVIS_SLOT_DEPTH"], "1")
        with mock.patch.dict(os.environ, {"EVIS_SLOT_DEPTH": "9"}), self.assertRaises(evis_slot.SlotError):
            evis_slot.acquire()
        self.assertEmpty()


# In a session of its own and with core dumps off, so that nobody can read its environment: like the workers of a suite under evis_test.py
WORKER = """
def worker():
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
    note("worker")
    {todo}
    while True: time.sleep(0.05)
if not os.fork():
    os.setsid()
    if not os.fork(): worker()
    note("middle")
    while True: time.sleep(1)
note("command")
while True: time.sleep(1)
"""


class Stop(Case):
    def stopped(self, todo="", **more):
        p = self.start("--", *self.python(WORKER.format(todo=todo)), **more)
        pids = [self.until(lambda n=n: self.noted(n)) for n in ("worker", "middle", "command")]
        return p, pids

    def test_a_signal_reaches_every_session(self):
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with self.subTest(sig=sig.name):
                for f in self.dir.glob("*.pid"):
                    f.unlink()
                p, pids = self.stopped()
                began = time.monotonic()
                p.send_signal(sig)
                self.assertEqual(p.wait(15), -sig)
                self.assertEqual([runs(x) for x in pids], [False] * 3)  # when the gate has ended, and not some time later
                self.assertLess(time.monotonic() - began, 5)
                self.assertEmpty()

    def test_a_timeout_does_too(self):
        r = self.gate("--timeout", 1.0, "--", *self.python(WORKER.format(todo="")))
        self.assertEqual(r.returncode, 124)
        self.assertEqual([runs(self.noted(n)) for n in ("worker", "middle", "command")], [False] * 3)

    def test_it_may_clean_up_first(self):
        p, _ = self.stopped('signal.signal(signal.SIGTERM, lambda *_: (note("clean"), os._exit(0))); note("ready")')
        self.until(lambda: self.noted("ready"))
        p.terminate()
        p.wait(15)
        self.assertIsNotNone(self.noted("clean"))

    def test_the_original_signal_reaches_a_detached_worker(self):
        p, _ = self.stopped('signal.signal(signal.SIGHUP, lambda *_: (note("hup"), os._exit(0))); note("ready")')
        self.until(lambda: self.noted("ready"))
        p.send_signal(signal.SIGHUP)
        self.assertEqual(p.wait(15), -signal.SIGHUP)
        self.assertIsNotNone(self.noted("hup"))
        self.assertEmpty()

    def test_a_waiter_can_stop_without_starting(self):
        with evis_slot.acquire(slots=4):
            p = self.start("--", "touch", self.dir / "ran")
            self.until(lambda: evis_slot.status()["queue_depth"] == 1)
            p.terminate()
            self.assertEqual(p.wait(5), -signal.SIGTERM)
            self.assertEqual(evis_slot.status()["queue_depth"], 0)
        self.assertFalse((self.dir / "ran").exists())
        self.assertEmpty()

    def test_one_that_does_not_want_to_end(self):
        code = f"import sys; sys.path.insert(0, {str(TOOLS)!r}); import evis_slot; evis_slot.GRACE = 0.5; evis_slot.main(sys.argv[1:])"
        p = subprocess.Popen([PYTHON, "-B", "-c", code, "--", *self.python(WORKER.format(todo="signal.signal(signal.SIGTERM, signal.SIG_IGN)"))])
        worker = self.until(lambda: self.noted("worker"))
        time.sleep(0.1)
        p.terminate()
        self.assertEqual((p.wait(10), runs(worker)), (-signal.SIGTERM, False))

    def test_one_that_starts_others_all_the_time(self):
        p, _ = self.stopped("for i in range(60): note('sleep' + str(i), subprocess.Popen(['sleep', '7'], start_new_session=True).pid); time.sleep(0.01)")
        self.until(lambda: self.noted("sleep11"))
        p.terminate()
        p.wait(15)
        self.assertFalse(any(runs(int(f.read_text())) for f in self.dir.glob("sleep*.pid")))

    def test_a_killed_gate_leaves_nothing_behind(self):
        """SIGKILL gives the gate no time for anything, so the next one that looks has to do it. It finds what left the group by the ticket in its environment."""
        p = self.start("--", *self.python("""
if not os.fork():
    os.setsid()
    os.execvp("sh", ["sh", "-c", f"echo $$ > {here}/other.part; mv {here}/other.part {here}/other.pid; sleep 60; true"])
time.sleep(60)"""))
        other = self.until(lambda: self.noted("other"))
        p.kill()
        p.wait()
        evis_slot.status()
        self.assertFalse(runs(other))
        self.assertEmpty()

    def test_a_killed_gate_with_another_one_inside(self):
        """The inner one is in another session, and what it runs has the inner ticket and not the outer one."""
        p = self.start("--", *self.python(f"""
subprocess.Popen([sys.executable, "-B", {GATE!r}, "--", "setsid", "-w", "sh", "-c", f"echo $$ > {{here}}/inner.part; mv {{here}}/inner.part {{here}}/inner.pid; sleep 60; true"], start_new_session=True)
time.sleep(60)"""))
        inner = self.until(lambda: self.noted("inner"))
        self.assertEqual(len(evis_slot.status()["active"]), 2)
        p.kill()
        p.wait()
        evis_slot.status()
        self.assertFalse(runs(inner))
        self.until(lambda: not evis_slot.status()["active"])

    def test_what_is_not_its_own(self):
        """A shell that becomes the gate by exec has children already. And a command that ends by itself may leave something running, as before."""
        script = f"sleep 60 & echo $! > {self.dir}/mine.part; mv {self.dir}/mine.part {self.dir}/mine.pid; exec {PYTHON} -B {GATE} -- sleep 60"
        self.addCleanup(self.sweep)
        p = subprocess.Popen(["sh", "-c", script])
        self.until(lambda: any("child" in job for job in evis_slot.status()["active"].values()))
        p.terminate()
        p.wait(15)
        self.assertTrue(runs(self.noted("mine")))
        self.assertEqual(self.gate("--", "sh", "-c", f"setsid sleep 60 > /dev/null 2>&1 & echo $! > {self.dir}/later.pid").returncode, 0)
        self.assertTrue(runs(self.noted("later")))

    def test_no_zombies_while_it_runs(self):
        """What a command leaves behind now belongs to the gate, which has to bury it."""
        p = self.start("--", *self.python("""
for _ in range(40):
    subprocess.run(["sh", "-c", "sleep 0.05 &"])
time.sleep(0.4)
note("command")
time.sleep(60)"""))
        self.until(lambda: self.noted("command"))
        self.until(lambda: [s for s, parent, _ in evis_slot._processes().values() if parent == p.pid] == ["S"], 3)

    def test_the_exit_code_stays_right(self):
        """Adopted children end at the same time as the command. Nothing may take its exit code away."""
        for i in range(12):
            self.assertEqual(self.gate("--", "sh", "-c", f"for i in 1 2 3 4 5 6; do (sleep 0.0{i % 4} &) ; done; exit {i + 3}").returncode, i + 3)


class State(Case):
    def job(self, pid, born, i, **more):
        return {"ticket_id": f"{pid}-{i}", "pid": pid, "born": born, "slots": 1, "enqueued_ts": time.time(), "tag": "made up", "fast_lane": False, "exclusive": False, "parent": None, **more}

    def write(self, state):
        (self.dir / "state/state.json").write_text(state if isinstance(state, str) else json.dumps(state))

    def test_damaged_entries(self):
        """One bad entry must not stop every gate on this machine until somebody finds the file."""
        good = self.job(os.getpid(), evis_slot._stat(os.getpid())[1], "good", start_ts=time.time())
        bad = [None, 7, "x", [], {}, {"pid": 1}, {**good, "pid": "1"}, {**good, "pid": -1}, {**good, "slots": None}, {**good, "slots": True}, {**good, "enqueued_ts": "now"}, {**good, "child": 7}, {**good, "child": {"pid": 0, "born": 1}},
               {**good, "parent": []}, {k: v for k, v in good.items() if k != "born"}, {k: v for k, v in good.items() if k != "exclusive"}]
        bad += [{**good, "pid": 2**80}, {**good, "born": []}, {**good, "slots": -1}, {**good, "enqueued_ts": float("nan")},
                {**good, "child": {"pid": 2**80, "born": 1}}]
        for job in bad:
            with self.subTest(job=job):
                self.write({"active": {"good": good, "bad": job}, "queue": [job]})
                r = self.gate("--", "echo", "a")
                self.assertEqual((r.returncode, r.stdout), (0, "a\n"), r.stderr[-400:])
                self.assertEqual(list(evis_slot.status()["active"]), ["good"])  # and the good ones still count
        self.write({"active": {"x": {k: v for k, v in good.items() if k != "start_ts"}}, "queue": []})
        self.assertEqual(self.gate("--status").returncode, 0)
        self.write({"active": {"good": good, "bad": {**good, "start_ts": "now"}}, "queue": [], "version": 3})
        self.assertEqual(list(evis_slot.status()["active"]), ["good"])
        self.assertEqual(self.gate("--status").returncode, 0)

    def test_damaged_files(self):
        for text in ("", "{", "null", "7", "[]", '{"active": [], "queue": {}}', '{"active": {}}', "\0" * 300):
            with self.subTest(text=text[:20]):
                self.write(text)
                self.assertEqual(self.gate("--", "echo", "a").stdout, "a\n")
                self.assertEmpty()

    def test_a_number_that_somebody_else_has_now(self):
        """The holder died and its number, or that of its command, went to a process that has nothing to do with it. That one must not be hurt."""
        other = subprocess.Popen(["sleep", "60"], start_new_session=True)
        self.addCleanup(lambda: (other.kill(), other.wait()))
        dead = subprocess.Popen(["true"])
        dead.wait()
        for i, (pid, child) in enumerate(((dead.pid, {"pid": other.pid, "born": 1}), (other.pid, {"pid": other.pid, "born": 1}), (other.pid, {"pid": dead.pid, "born": None}))):
            self.write({"active": {"x": self.job(pid, 1, i, child=child, start_ts=time.time(), slots=4)}, "queue": [self.job(other.pid, 1, i), self.job(dead.pid, 1, i)]})
            self.assertEqual(self.gate("--slots", 4, "--", "echo", "a", seconds=10).stdout, "a\n")
            self.assertTrue(runs(other.pid))
            self.assertEmpty()

    def test_many_at_once_among_the_dead(self):
        """150 dead holders and waiters, and 14 gates that all find them at the same moment."""
        dead = [subprocess.Popen(["true"]) for _ in range(5)]
        for d in dead:
            d.wait()
        jobs = [self.job(dead[i % 5].pid, 1 + i, i) for i in range(150)]
        self.write({"active": {j["ticket_id"]: {**j, "start_ts": 1.0, "child": {"pid": j["pid"], "born": 1}} for j in jobs[:50]}, "queue": jobs[50:]})
        gates = [subprocess.Popen([PYTHON, "-B", GATE, "--slots", str(1 + i % 3), "--", "sh", "-c", f"echo {i} >> {self.dir}/log"], stderr=subprocess.PIPE, text=True) for i in range(14)]
        self.assertEqual([(g.communicate(timeout=40)[1], g.returncode) for g in gates], [("", 0)] * 14)
        self.assertEqual(sorted(map(int, (self.dir / "log").read_text().split())), list(range(14)))
        self.assertEmpty()

    def test_holders_that_are_killed_all_the_time(self):
        """12 gates, half of them killed with SIGKILL somewhere on the way. There are never more commands than slots, and in the end all slots are free."""
        rng, gates, most = random.Random(3), [], 0
        for i in range(12):
            gates.append(subprocess.Popen([PYTHON, "-B", GATE, "--slots", "2", "--", "sleep", "0.15"], stderr=subprocess.PIPE))
        victims = rng.sample(gates, 6)
        while any(g.poll() is None for g in gates):
            most = max(most, evis_slot.status()["active_normal_slots"])
            if victims and rng.random() < 0.3:
                victims.pop().kill()
            time.sleep(0.01)
        for g in gates:
            g.communicate()
        self.assertLessEqual(most, 4)
        self.assertLessEqual({g.returncode for g in gates}, {0, -9})
        self.assertGreaterEqual(sum(g.returncode == 0 for g in gates), 6)
        self.assertEmpty()

    def test_a_lock_that_somebody_deleted(self):
        """Whoever waited for the old file must not come in next to one that has the new file."""
        inside, most, log = [], [], threading.Lock()

        def work(name, seconds):
            with evis_slot._locked():
                with log:
                    inside.append(name)
                    most.append(len(inside))
                time.sleep(seconds)
                with log:
                    inside.remove(name)
        old = os.open(self.dir / "state/state.lock", os.O_CREAT | os.O_RDWR)
        fcntl.flock(old, fcntl.LOCK_EX)
        waiting = [threading.Thread(target=work, args=(f"old {i}", 0.1)) for i in range(3)]
        for t in waiting:
            t.start()
        time.sleep(0.2)
        shutil.rmtree(self.dir / "state")  # as a cleaner of /tmp does
        fresh = threading.Thread(target=work, args=("new", 0.5))
        fresh.start()
        self.until(lambda: inside)
        os.close(old)
        for t in (*waiting, fresh):
            t.join(20)
        self.assertEqual((most, inside), ([1] * 4, []))


class Runner(Case):
    def test_the_tables_fit_the_suites(self):
        """A suite or a class that was deleted or renamed has to leave the tables too."""
        self.assertEqual(evis_test.stale(evis_test.suites()), [])

    def test_what_does_not_fit_is_named(self):
        with mock.patch.dict(evis_test.FAST, {"test_pare_gone": None, "test_pare_clang": ("Guards", "Gone"), "test_pare_contract": None}), mock.patch.dict(evis_test.FOLDERS, {"test_evis_lost": ({}, "")}):
            said = evis_test.stale(evis_test.suites())
        self.assertEqual([next(w for w in ("test_pare_gone", "clang.Gone", "test_pare_contract", "test_evis_lost") if w in x) for x in said], ["test_pare_gone", "test_evis_lost", "clang.Gone", "test_pare_contract"])

    def test_a_class_that_is_gone_is_not_the_whole_suite(self):
        with mock.patch.dict(evis_test.FAST, {"test_pare_clang": ("Gone",)}):
            args, note = evis_test.selection("test_pare_clang", evis_test.suites()["test_pare_clang"], "fast")
        self.assertIsNone(args)
        self.assertIn("Gone", note)

    def test_a_damaged_history(self):
        row = {"suite": "a", "note": "", "seconds": 1.0, "status": "ok"}
        for text in ("", "{", "[]", "null", "7", '{"fast": null}', '{"fast": []}', '{"fast": {"a": "x", "b": 2}}', '{"fast": {"a": NaN, "b": 2}}', '{"fast": {"a": -1, "b": 2}}', '{"fast": {"c": true}}', "[" * 1100):
            with self.subTest(text=text):
                Path(os.environ["EVIS_TEST_HISTORY"]).write_text(text)
                evis_test.compare([dict(row)], "fast")
                self.assertEqual(json.loads(Path(os.environ["EVIS_TEST_HISTORY"]).read_text()), {"fast": {"a": 1.0, **({"b": 2} if '"b"' in text else {})}})

    def test_a_signal_ends_the_suites(self):
        """With their workers, at once, and without starting those that still wait."""
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with self.subTest(sig=sig.name):
                root = self.dir / sig.name
                (root / "tools").mkdir(parents=True)
                shutil.copy(TOOLS / "evis_test.py", root / "tools")
                for name in "ab":
                    (root / f"tools/test_evis_{name}.py").write_text(f"""import os, time, unittest
class A(unittest.TestCase):
    def test_a(self):
        with open({str(root)!r} + "/pids", "a") as f:
            child = os.fork()
            if not child: time.sleep(12); os._exit(0)
            f.write(f"{{os.getpid()}} {{child}}\\n")
        time.sleep(12)
unittest.main()""")
                p = subprocess.Popen([PYTHON, "-B", root / "tools/evis_test.py", "--full"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                pids = [int(x) for x in self.until(lambda: (root / "pids").exists() and (root / "pids").read_text()).split()]
                began = time.monotonic()
                p.send_signal(sig)
                self.assertEqual(p.wait(30), 128 + sig)
                self.assertLess(time.monotonic() - began, 4)
                self.until(lambda pids=pids: not any(map(runs, pids)), 2)
                time.sleep(0.2)
                self.assertEqual(len((root / "pids").read_text().splitlines()), 1)


def question(i, size=0):
    more = "".join(f"(define-fun f{j} () (_ BitVec 32) (bvadd x (_ bv{j} 32)))\n" for j in range(size // 50))
    return f"(set-logic QF_BV)\n(declare-const x (_ BitVec 32))\n{more}(assert (= x (_ bv{i} 32)))\n(check-sat)\n"


def in_process(fn, *args):
    """fn(*args) in a process of its own, and what it printed on stderr."""
    def work(to):
        err = tempfile.TemporaryFile("w+")
        os.dup2(err.fileno(), 2)
        sys.stderr = open(2, "w", buffering=1, closefd=False)
        try:
            got = True, fn(*args)
        except BaseException as e:  # noqa: BLE001  (raised by the parent)
            got = False, repr(e)
        err.seek(0)
        to.send((*got, err.read()))
    mine, theirs = FORK.Pipe(False)
    p = FORK.Process(target=work, args=(theirs,))
    p.start()
    theirs.close()
    fine, got, said = mine.recv()
    p.join()
    if not fine:
        raise AssertionError(got)
    return got, said


def everything(root, me, at, n=24):
    """One of many processes that all ask and answer the same questions. What it saw that was wrong."""
    wrong, c, a = [], smt_cache.SmtCache(root), artifact_cache.ArtifactCache(root)
    time.sleep(max(0, at - time.time()))
    for i in random.Random(me).sample(range(n), n):
        text, want = question(i, 20000 if i % 6 == 0 else 0), UNSAT if i % 2 else SAT
        if (got := c.get_many([text], "dual", "fp")) not in ({}, {0: want}):
            wrong.append((i, got))
        c.put_many([(text, *want, 1, 1)], "dual", "fp")
        if c.get_many([text], "dual", "fp") != {0: want}:
            wrong.append((i, "is not there"))
        if a.get("k", i) not in (None, ["x" * 9000, i]):
            wrong.append((i, "artifact"))
        a.put("k", i, ["x" * 9000, i])
    return wrong, c.stats(), a.stats()


def endless(root, i):
    a, c = artifact_cache.ArtifactCache(root), smt_cache.SmtCache(root)
    while True:
        a.put("k", 0, [i, "x" * 200000])
        c.put_many([(question(i * 1000 + int(time.time() * 1e6) % 1000, 20000), *SAT, 1, 1)], "dual", "fp")


class Caches(Case):
    def setUp(self):
        super().setUp()
        self.root, self.db = self.dir / "cache", self.dir / "cache" / smt_cache.FILE
        self.root.mkdir()
        config.hmac_key()

    def use(self, i=1, size=0):
        """Asks and answers one question. (was it known?, is it now?, errors)"""
        with contextlib.closing(smt_cache.SmtCache()) as c:
            before = c.get_many([question(i, size)], "dual", "fp")
            c.put_many([(question(i, size), *SAT, 1, 1)], "dual", "fp")
            return bool(before), bool(c.get_many([question(i, size)], "dual", "fp")), c.stats().errors

    def test_twelve_processes_and_a_new_cache(self):
        """All of them open a database that is not there yet at the same moment."""
        at = time.time() + 0.4
        with FORK.Pool(12) as pool:
            got = pool.starmap(everything, [(self.root, me, at) for me in range(12)], chunksize=1)
        self.assertEqual([w for wrong, *_ in got for w in wrong], [])
        for _, smt, artifacts in got:
            self.assertEqual((smt.rejected, smt.errors, smt.conflicts, artifacts.rejected, artifacts.errors), (0,) * 5)
        self.assertEqual(sum(s.stored for _, s, _ in got), 24)
        self.assertEqual(list(self.root.rglob(".tmp-*")), [])

    def test_a_writer_that_holds_the_database(self):
        """Longer than a moment, as a process on a busy machine may. Everybody waits, nobody gives up."""
        self.use(0)
        code = "import sqlite3, sys; db = sqlite3.connect(sys.argv[1], isolation_level=None); db.execute('BEGIN IMMEDIATE'); print('mine', flush=True); sys.stdin.readline(); db.execute('COMMIT')"
        holder = subprocess.Popen([PYTHON, "-B", "-c", code, self.db], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)  # no fork of this process may have the connection
        self.assertEqual(holder.stdout.readline(), "mine" + chr(10))
        with FORK.Pool(6) as pool:
            waiting = pool.starmap_async(everything, [(self.root, me, 0, 6) for me in range(6)], chunksize=1)
            time.sleep(1.5)
            self.assertFalse(waiting.ready())
            holder.communicate("go on" + chr(10))
            got = waiting.get(30)
        self.assertEqual([(wrong, s.errors) for wrong, s, _ in got], [([], 0)] * 6)

    def test_writers_that_are_killed(self):
        """SIGKILL in the middle of a write, forty times. A reader sees the last whole entry, and never a part of one."""
        a, c, rng, n = artifact_cache.ArtifactCache(), smt_cache.SmtCache(), random.Random(1), 0
        a.put("k", 0, [0, "x" * 200000])
        with mock.patch("sys.stderr"):
            for i in range(40):
                p = FORK.Process(target=endless, args=(self.root, i))
                p.start()
                until = time.monotonic() + 0.03 + rng.random() * 0.05
                while time.monotonic() < until:
                    got = a.get("k", 0)
                    self.assertEqual(got and (type(got[0]), len(got[1])), (int, 200000))
                    n += 1
                p.kill()
                p.join()
        self.assertGreater(n, 100)
        self.assertEqual((a.stats().rejected, a.stats().errors), (0, 0))
        with contextlib.closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("PRAGMA quick_check").fetchall(), [("ok",)])
            rows = db.execute("SELECT count(*) FROM smt").fetchone()[0]
            shas = [x for x, in db.execute("SELECT smt_sha FROM smt")]
        self.assertGreater(rows, 0)
        self.assertTrue(all(c._blob(x).stat().st_size for x in shas))  # a row is only there if its file is

    def test_empty_and_half_files(self):
        a = artifact_cache.ArtifactCache()
        path = a.path("k", a.put("k", 1, {"proved": True}))
        good = path.read_bytes()
        for bad in (b"", good[:1], good[:-1], b"\0" * len(good), good[:40] + b"\0" * 20 + good[60:]):
            path.write_bytes(bad)
            fresh = artifact_cache.ArtifactCache()
            with mock.patch("sys.stderr"):
                self.assertIsNone(fresh.get("k", 1))
            self.assertEqual(fresh.stats().rejected, 1)
            fresh.put("k", 1, {"proved": True})
            self.assertEqual(artifact_cache.ArtifactCache().get("k", 1), {"proved": True})
        self.assertEqual(self.use(1, 40000), (False, True, 0))
        blob, = (self.root / "blobs").rglob("*.z")
        for bad in (b"", blob.read_bytes()[:-9], blob.read_bytes() + b"junk"):
            blob.write_bytes(bad)
            self.assertEqual(self.use(1, 40000), (False, True, 0))

    def test_a_busy_timeout_leaves_the_database_in_place(self):
        with mock.patch.object(smt_cache, "WAIT_MS", 100), contextlib.closing(smt_cache.SmtCache()) as c:
            db = c._link()
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone(), ("wal",))
            self.assertEqual(db.execute("PRAGMA busy_timeout").fetchone(), (100,))
            with contextlib.closing(sqlite3.connect(self.db)) as holder, mock.patch("sys.stderr"):
                holder.execute("BEGIN IMMEDIATE")
                start = time.monotonic()
                c.put_many([(question(1), *SAT, 1, 1)], "dual", "fp")
                self.assertGreaterEqual(time.monotonic() - start, 0.08)
                self.assertEqual((c.stats().errors, c.stats().stored), (1, 0))
            self.assertFalse((self.root / f"{smt_cache.FILE}.note").exists())
            c.put_many([(question(1), *SAT, 1, 1)], "dual", "fp")
            self.assertEqual(c.get_many([question(1)], "dual", "fp"), {0: SAT})

    def test_a_thread_releases_its_repair_lock(self):
        cache = smt_cache.SmtCache()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            self.assertEqual(pool.submit(cache.get_many, [question(1)], "dual", "fp").result(), {})
        with open(self.root / f"{smt_cache.FILE}.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_a_solver_deadline_is_not_a_cache_miss(self):
        with mock.patch.object(smt_cache.SmtCache, "_link", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                smt_cache.get_many([question(1)], "dual", "fp")
            with self.assertRaises(TimeoutError):
                smt_cache.put_many([(question(1), *SAT, 1, 1)], "dual", "fp")

    def test_repair_defers_to_a_live_connection(self):
        with contextlib.closing(smt_cache.SmtCache()) as keeper:
            db = keeper._link()
            note = self.root / f"{smt_cache.FILE}.note"
            note.write_text(f"{self.db.stat().st_ino} 999999")
            other = smt_cache.SmtCache()
            error = sqlite3.DatabaseError("damaged")
            error.sqlite_errorcode = sqlite3.SQLITE_CORRUPT
            with mock.patch.object(other, "_is_sound", return_value=False) as check, mock.patch("sys.stderr"):
                other._failed(error)
                check.assert_not_called()
            self.assertEqual(db.execute("PRAGMA quick_check").fetchone(), ("ok",))
            self.assertTrue(self.db.exists())

    def test_a_broken_repair_note(self):
        self.db.write_bytes(b"not a database" * 100)
        note = self.root / f"{smt_cache.FILE}.note"
        note.write_bytes(b"\\xff")
        self.assertEqual(in_process(self.use)[0], (False, False, 3))
        self.assertEqual(in_process(self.use)[0], (False, True, 1))

    def test_repair_cannot_overwrite_a_new_opposite_answer(self):
        self.use()
        with contextlib.closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE smt SET mac = 'bad'")
        with contextlib.closing(smt_cache.SmtCache()) as first, contextlib.closing(smt_cache.SmtCache()) as second:
            self.assertEqual(first.get_many([question(1)], "dual", "fp"), {})
            second.put_many([(question(1), *UNSAT, 1, 1)], "dual", "fp")
            with mock.patch("sys.stderr"):
                first.put_many([(question(1), *SAT, 1, 1)], "dual", "fp")
            self.assertEqual(first.stats().conflicts, 1)
            self.assertEqual(second.get_many([question(1)], "dual", "fp"), {})

    def test_an_empty_database(self):
        """That is how SQLite starts one, so it is no damage."""
        self.db.write_bytes(b"")
        self.assertEqual(self.use(), (False, True, 0))
        self.assertEqual(self.use(), (True, True, 0))

    def test_a_damaged_database(self):
        """The first process that finds it goes on without, the second one moves it out of the way, and from then on there is a cache again."""
        self.use(5, 0)
        whole = self.db.read_bytes()
        for what, text in (("no database", b"this is no database" * 1000), ("a wrong page", whole[:100] + os.urandom(4096 - 100) + whole[4096:])):
            with self.subTest(what):
                for f in self.root.glob(f"{smt_cache.FILE}*"):
                    f.unlink()
                self.db.write_bytes(text)
                (known, now, errors), said = in_process(self.use)
                self.assertEqual((known, now, errors), (False, False, 3), said)
                self.assertEqual(self.db.read_bytes(), text)  # one process alone changes nothing
                self.assertIn("not used for now", said)
                (known, now, errors), said = in_process(self.use)
                self.assertEqual((known, now, errors), (False, True, 1), said)
                self.assertIn("a new one is started", said)
                self.assertEqual((self.root / f"{smt_cache.FILE}.damaged").read_bytes(), text)
                self.assertEqual(in_process(self.use), ((True, True, 0), ""))

    def test_twelve_processes_and_a_damaged_database(self):
        self.db.write_bytes(b"this is no database" * 1000)
        at = time.time() + 0.4
        with FORK.Pool(12, initializer=lambda: os.dup2(os.open(os.devnull, os.O_WRONLY), 2)) as pool:
            got = pool.starmap(everything, [(self.root, me, at) for me in range(12)], chunksize=1)
        self.assertEqual([w for wrong, *_ in got for w in wrong if w[1] != "is not there"], [])  # no wrong answer, and nobody was stopped
        self.assertEqual(in_process(self.use, 100)[0], (False, True, 0))
        self.assertEqual(in_process(self.use, 100)[0], (True, True, 0))

    def test_one_process_that_is_wrong_about_it(self):
        """It says that the database is damaged, and it is not. Then nobody throws away what all others know."""
        self.use(1)
        error = sqlite3.DatabaseError("database disk image is malformed")
        error.sqlite_errorcode = sqlite3.SQLITE_CORRUPT
        for _ in range(3):
            in_process(lambda: smt_cache.SmtCache()._failed(error))
            self.assertEqual(self.use(1), (True, True, 0))
        self.assertFalse((self.root / f"{smt_cache.FILE}.damaged").exists())

    def test_one_damaged_row(self):
        """The others still count, and it is replaced, also by somebody who did not look before."""
        texts = [question(i) for i in range(5)]
        smt_cache.SmtCache().put_many([(t, *SAT, 1, 1) for t in texts], "dual", "fp")
        for change in ("note = CAST(x'22ff22' AS TEXT)", "mac = CAST(x'ff' AS TEXT)", "mac = 'x'", "words = x''"):
            for look in (True, False):
                with self.subTest(change=change, look=look):
                    with contextlib.closing(sqlite3.connect(self.db)) as db, db:
                        db.execute(f"UPDATE smt SET {change} WHERE key = ?", (smt_cache._Question(texts[2], "dual", "fp").key,))
                    c = smt_cache.SmtCache()
                    if look:
                        self.assertEqual((sorted(c.get_many(texts, "dual", "fp")), c.stats().rejected, c.stats().errors), ([0, 1, 3, 4], 1, 0))
                    c.put_many([(texts[2], *SAT, 1, 1)], "dual", "fp")
                    c = smt_cache.SmtCache()
                    self.assertEqual((len(c.get_many(texts, "dual", "fp")), c.stats().rejected), (5, 0))

    def test_two_answers_and_a_damaged_database(self):
        """Both at once ended the proof with an exception."""
        self.db.write_bytes(b"this is no database" * 1000)
        with mock.patch("sys.stderr"):
            smt_cache.put_many([(question(1), *SAT, 1, 1), (question(1), *UNSAT, 1, 1)], "dual", "fp")
        self.assertEqual(smt_cache.stats().conflicts, 1)

    def test_an_empty_key(self):
        """No cache then, and a sentence that says what to do. Nobody makes another key by himself: all entries hang on it."""
        config.key_file().write_bytes(b"")
        with self.assertRaisesRegex(config.CacheKeyError, "0 bytes.*Without the file a new key is made"):
            config.hmac_key()
        config.key_file().unlink()
        self.assertEqual(self.use(), (False, True, 0))


class Audit(Case):
    @classmethod
    def setUpClass(cls):
        from pare_x86_audit import binary_check, isa_x86model_check, precondition_audit
        cls.B, cls.I, cls.P = binary_check, isa_x86model_check, precondition_audit

    def test_a_scan_that_finds_the_wrong_place(self):
        """The answer was only looked at in the child, and the parent took every end without a signal for a good one."""
        match = collections.namedtuple("Match", "detail")({"stops_at": ["0x0a"]})
        for run, want in ((lambda *_: 9, 0), (lambda *_: 8, -1), (lambda *_: 100, -1), (lambda *_: 1 / 0, -1), (lambda *_: os.kill(os.getpid(), signal.SIGSEGV), signal.SIGSEGV)):
            with mock.patch.object(self.P, "_machine", lambda a, m, run=run: run), mock.patch("sys.stderr"):
                self.assertEqual(self.P.faults_past_the_end(None, match), want)

    def test_a_worker_that_dies_in_the_middle_of_its_answer(self):
        """The length has been sent, the rest has not. That is OSError and not EOFError, and it ended the whole audit."""
        tries = self.dir / "tries"

        def half(job):
            with open(tries, "a") as f:
                f.write("x")
            if job == "half" or len(tries.read_text()) == 1:
                import gc
                to = next(o for o in gc.get_objects() if isinstance(o, multiprocessing.connection.Connection) and o.writable and not o.closed)
                os.write(to.fileno(), (1000).to_bytes(4, "big") + b"only this")
                os._exit(1)
            return job
        self.assertEqual(list(self.B.in_children(half, ["once"], 1)), [("once", "once")])
        self.assertEqual(list(self.B.in_children(half, ["half"], 1)), [("half", self.B.CRASHED)])

    def test_the_others_are_ended_after_an_exception(self):
        def work(job):
            if job:
                (self.dir / "worker.part").write_text(str(os.getpid()))
                os.rename(self.dir / "worker.part", self.dir / "worker.pid")
                time.sleep(20)
            self.until(lambda: self.noted("worker"))
            raise ValueError("no")
        self.addCleanup(self.sweep)
        began = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "ValueError: no"):
            list(self.B.in_children(work, [0, 1]))
        self.assertFalse(runs(self.noted("worker")))
        self.assertLess(time.monotonic() - began, 10)

    def test_nothing_looked_at_is_not_a_success(self):
        with mock.patch.object(self.B, "OUT", self.dir / "audit"), mock.patch("sys.stderr"), mock.patch("sys.stdout"), mock.patch.object(self.P.census, "isolate"):
            (self.dir / "audit").mkdir()
            for main, argv in ((self.B.main, ["build", "htpparse"]), (self.B.main, ["run", "htpparse"]), (self.B.main, ["mutate", "semver"]), (self.P.main, ["htpparse"]), (self.P.main, ["semver"]), (self.I.main, ["popcn"]),
                               (self.I.main, ["--typo"]), (self.I.main, ["popcnt", "popcn"])):
                self.assertEqual(main(argv), 2, argv)

    def test_a_build_with_no_targets(self):
        with mock.patch.object(self.B, "ready", return_value=True), mock.patch.object(self.B, "native_library"), \
                mock.patch.object(self.B, "distinct", return_value=([], {})), mock.patch.object(self.P, "regions", return_value=[]), \
                mock.patch.object(self.P.census, "isolate"), mock.patch("sys.stderr"):
            self.assertEqual(self.B.main(["run", "semver"]), 2)
            self.assertEqual(self.P.main(["semver"]), 2)

    def test_a_revision_that_git_does_not_tell(self):
        """Without it a build of another revision would count as this one."""
        repo = self.dir / "repo"
        (repo / ".git").mkdir(parents=True)
        with mock.patch.object(self.B.census, "checkout", lambda _: repo), self.assertRaises(subprocess.CalledProcessError):
            self.B._stamp("semver")

    def test_a_build_changes_nothing_else(self):
        """LTO stays off for the audit alone, also if cargo fails. And a build without machine code is no build."""
        failed = collections.namedtuple("R", "returncode stderr")(1, "no")
        with mock.patch.dict(os.environ), mock.patch.object(self.B, "OUT", self.dir / "audit"), mock.patch.object(self.B.census, "export", lambda c, w: w), \
                mock.patch.object(self.B.census, "dirty", lambda _: ""), mock.patch.object(self.B.census, "checkout", lambda c: c), \
                mock.patch.object(self.B.census, "cargo", return_value=(failed, 0, 0)):
            os.environ.pop("CARGO_PROFILE_RELEASE_LTO", None)
            for before in (None, "thin"):
                if before:
                    os.environ["CARGO_PROFILE_RELEASE_LTO"] = before
                with self.assertRaisesRegex(RuntimeError, "cargo failed"):
                    self.B.build("semver")
                self.assertEqual(os.environ.get("CARGO_PROFILE_RELEASE_LTO"), before)
        with self.assertRaisesRegex(RuntimeError, "no .rlib"):
            (self.dir / "empty").mkdir()
            self.B.link(self.dir / "empty")

    def test_a_file_is_whole_or_old(self):
        path = self.dir / "checked_x.json"
        self.B.save(path, "old")
        with mock.patch("os.replace", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.B.save(path, "new")
        self.assertEqual(path.read_text(), "old")
        self.assertEqual(list(self.dir.glob(".tmp-*")), [])


if __name__ == "__main__":
    unittest.main(verbosity=2 if "-v" in sys.argv else 1)
