#!/usr/bin/env python3
"""Tests for evis_slot.py. Each one has a state directory of its own, so the real gate never notices them.

    python3 -B tools/test_evis_slot.py [-v] [Class ...]

The commands only sleep or print, so this needs no slot itself.
"""
import contextlib
import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evis_slot  # noqa: E402

GATE = str(Path(evis_slot.__file__).resolve())


def setUpModule():
    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGQUIT):  # ignored if a script started this with &, and the gate would inherit that
        signal.signal(sig, signal.SIG_DFL)


class Gate(unittest.TestCase):
    CAP = 4

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="evis-slot-test-")
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.log = self.dir / "log"
        self.log.touch()
        self.cap(self.CAP)
        before = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(before)))
        for name in (evis_slot.TICKET_VAR, "EVIS_SLOT_V1_DIR", "EVIS_SLOT_BACKFILL_S", "PARE_MAX_CPU_SLOTS"):
            os.environ.pop(name, None)
        os.environ["EVIS_SLOT_DIR"] = str(self.dir / "state")

    def cap(self, n):
        (self.dir / "state").mkdir(exist_ok=True)
        (self.dir / "state/max_slots").write_text(f"{n}\n")

    def start(self, *args, **more):
        """The gate in the background. What still runs at the end of the test is killed."""
        proc = subprocess.Popen([sys.executable, "-B", GATE, *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **more)

        def stop():
            proc.kill()
            proc.wait()
            evis_slot.status()  # throws out the dead and kills their commands, which still have the pipes open
            proc.communicate()

        self.addCleanup(stop)
        return proc

    def run_gate(self, *args, **more):
        return subprocess.run([sys.executable, "-B", GATE, *map(str, args)], capture_output=True, text=True, timeout=10, **more)

    def until(self, what, seconds=5.0):
        """Seconds it took until what() was true."""
        began = time.monotonic()
        while not what():
            self.assertLess(time.monotonic() - began, seconds, "waited too long")
            time.sleep(0.005)
        return time.monotonic() - began

    def hold(self, *args):
        """A gate process whose command runs until it is killed."""
        before = len(evis_slot.status()["active"])
        proc = self.start(*args, "--", "sleep", 60)
        self.until(lambda: len(evis_slot.status()["active"]) == before + 1)
        return proc

    def queue(self, *args):
        """A gate process that waits."""
        before = evis_slot.status()["queue_depth"]
        proc = self.start(*args)
        self.until(lambda: evis_slot.status()["queue_depth"] == before + 1)
        return proc

    def age(self, tag, seconds):
        """Make a waiting job look as if it had waited longer."""
        with evis_slot._locked() as state:
            next(job for job in state["queue"] if job["tag"] == tag)["enqueued_ts"] -= seconds

    @contextlib.contextmanager
    def hammer(self):
        """8 workers that ask for one slot again and again."""
        stop = threading.Event()

        def work():
            while not stop.is_set():
                self.run_gate("--", "sh", "-c", f"echo $EVIS_SLOT_TICKET >> {self.log}; sleep 0.05")

        workers = [threading.Thread(target=work) for _ in range(8)]
        for w in workers:
            w.start()
        try:
            self.until(lambda: len(self.logged()) >= 12)
            yield
        finally:
            stop.set()
            for w in workers:
                w.join()

    def note(self, word, seconds=0.0):
        return ["--", "sh", "-c", f"echo {word} >> {self.log}; sleep {seconds}"]

    def logged(self):
        return self.log.read_text().split()


class CommandLine(Gate):
    def test_old_forms(self):
        for args in (["--", "echo", "a", "--slots", "9"], ["echo", "a", "--slots", "9"], ["--slots", "2", "--", "echo", "a", "--slots", "9"],
                     ["--slots=2", "echo", "a", "--slots", "9"]):
            with self.subTest(args=args):
                r = self.run_gate(*args)
                self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "a --slots 9\n", ""))

    def test_exit_codes(self):
        self.assertEqual(self.run_gate("--", "sh", "-c", "exit 37").returncode, 37)
        self.assertEqual(self.run_gate("--", "sh", "-c", "kill -9 $$").returncode, 256 - 9)  # as version 1 did
        self.assertEqual(self.run_gate("--", "/no/such/command").returncode, 127)
        for wrong in ([], ["--slots"], ["--slots", "x", "--", "true"], ["--what", "--", "true"], ["--fast-lane", "--exclusive", "--", "true"],
                      ["--pin-cpu", "9999", "--", "true"], ["--timeout", "0", "--", "true"]):
            with self.subTest(args=wrong):
                self.assertEqual(self.run_gate(*wrong).returncode, 2)
        self.assertEqual(evis_slot.status()["active"], {})

    def test_stdin_and_directory(self):
        self.assertEqual(self.run_gate("--", "sh", "-c", "cat; pwd", input="in\n", cwd=self.dir).stdout, f"in\n{self.dir}\n")

    def test_worker_budget(self):
        names = ("EVIS_WORKERS", "PARE_WORKERS", "PARE_JOBS", "CARGO_BUILD_JOBS", "PARE_BUILD_JOBS", "RAYON_NUM_THREADS", "OMP_NUM_THREADS",
                 "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        cases = [([], 1), (["--slots", 3], 3), (["--slots", 99], 4), (["--slots", 0], 1), (["--fast-lane", "--slots", 3], 1), (["--exclusive"], 4),
                 (["--exclusive", "--slots", 2], 2), (["--exclusive", "--pin-cpu", min(os.sched_getaffinity(0))], 1)]
        for args, n in cases:
            with self.subTest(args=args):
                got = dict(line.split("=", 1) for line in self.run_gate(*args, "--", "env", env={**os.environ, "PARE_WORKERS": "24"}).stdout.splitlines())
                self.assertEqual({name: got.get(name) for name in names}, dict.fromkeys(names, str(n)))
                self.assertEqual(got["MAKEFLAGS"], f"-j{n}")

    def test_pin_and_core_limit(self):
        cpu = max(os.sched_getaffinity(0))
        code = "import os, resource; print(os.sched_getaffinity(0), resource.getrlimit(resource.RLIMIT_CORE), os.getpgid(0) == os.getsid(0) == os.getpid())"
        self.assertEqual(self.run_gate("--exclusive", "--pin-cpu", cpu, "--", sys.executable, "-c", code).stdout, f"{{{cpu}}} (0, 0) True\n")
        code = f"import sys; sys.path.insert(0, {str(Path(GATE).parent)!r}); import evis_slot; evis_slot.no_core_dumps(); print(evis_slot._libc.prctl(3))"
        self.assertEqual(subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True).stdout, "0\n")  # 3: PR_GET_DUMPABLE


class Fifo(Gate):
    def test_order(self):
        """Without backfill no later job overtakes, even if it would fit and the head does not."""
        os.environ["EVIS_SLOT_BACKFILL_S"] = "0"
        holder = self.hold("--slots", 1)
        waiting = [self.queue("--slots", n, *self.note(word, 0.05)) for word, n in (("a", 4), ("b", 1), ("c", 4), ("d", 3), ("e", 2))]
        time.sleep(0.3)
        self.assertEqual(self.logged(), [])  # 3 slots are free, but "a" needs 4 and is first
        holder.terminate()
        for proc in waiting:
            self.assertEqual(proc.wait(5), 0)
        self.assertEqual(self.logged(), list("abcde"))

    def test_big_job_is_not_starved(self):
        """Without backfill a job for all 4 slots gets its turn after exactly those that were there before it."""
        os.environ["EVIS_SLOT_BACKFILL_S"] = "0"
        with self.hammer():
            big = self.start("--slots", 4, "--tag", "big", "--", "sh", "-c", f"echo big $EVIS_WORKERS >> {self.log}")
            before = None
            while before is None:  # under the lock nothing starts or ends, so this is exactly who came first
                self.assertIsNone(big.poll())
                with evis_slot._locked() as state:
                    tags = [job["tag"] for job in state["queue"]]
                    if "big" in tags:
                        before = {*self.logged(), *state["active"], *(job["ticket_id"] for job in state["queue"][:tags.index("big")])}
            waited = self.until(lambda: "big" in self.logged())
            self.until(lambda: len(self.logged()) >= self.logged().index("big") + 10)  # and the small ones go on afterwards
        log = self.logged()
        self.assertEqual(log[log.index("big") + 1], "4")
        self.assertLessEqual(set(log[:log.index("big")]), before)
        self.assertLess(waited, 2.0)

    def test_never_more_than_the_cap(self):
        """30 jobs of 1 to 3 slots, and the state is looked at all the time."""
        jobs = [self.start("--slots", 1 + i % 3, "--", "sleep", 0.03) for i in range(30)]
        most = 0
        while any(job.poll() is None for job in jobs):
            most = max(most, evis_slot.status()["active_normal_slots"])
        self.assertEqual({job.returncode for job in jobs}, {0})
        self.assertIn(most, (3, 4))

    def test_cap_changes_while_waiting(self):
        self.cap(1)
        self.hold()
        waiting = self.queue("--slots", 2, "--", "printenv", "EVIS_WORKERS")
        self.cap(3)
        self.assertEqual(waiting.communicate(timeout=5)[0], "2\n")


class Backfill(Gate):
    def test_small_jobs_use_idle_slots(self):
        holder = self.hold("--slots", 1)
        big, three = self.queue("--slots", 4, *self.note("big")), self.queue("--slots", 3, *self.note("three"))
        for n in (1, 2):
            self.assertEqual(self.run_gate("--slots", n, *self.note(n)).returncode, 0)
        self.assertEqual(self.logged(), ["1", "2"])  # 3 slots are free, but a job for 3 is not small
        holder.terminate()
        self.assertEqual((big.wait(5), three.wait(5), self.logged()), (0, 0, ["1", "2", "big", "three"]))

    def test_stops_when_the_head_has_waited_long(self):
        holder = self.hold("--slots", 1)
        big = self.queue("--slots", 4, "--tag", "big", *self.note("big"))
        self.assertEqual(self.run_gate(*self.note("early")).returncode, 0)
        self.age("big", 45)
        late = self.queue(*self.note("late"))
        time.sleep(0.4)
        self.assertEqual(self.logged(), ["early"])
        holder.terminate()
        self.assertEqual((big.wait(5), late.wait(5), self.logged()), (0, 0, ["early", "big", "late"]))

    def test_big_job_is_not_starved(self):
        os.environ["EVIS_SLOT_BACKFILL_S"] = "1"
        with self.hammer():
            began = time.monotonic()
            self.assertEqual(self.run_gate("--slots", 4, "--", "true").returncode, 0)
            self.assertLess(time.monotonic() - began, 3.0)

    def test_never_past_an_exclusive_job(self):
        holder = self.hold("--slots", 1)
        alone, small = self.queue("--exclusive", "--slots", 4, *self.note("alone")), self.queue(*self.note("small"))
        time.sleep(0.4)
        self.assertEqual(self.logged(), [])
        holder.terminate()
        self.assertEqual((alone.wait(5), small.wait(5), self.logged()), (0, 0, ["alone", "small"]))

    def test_who_may_pass(self):
        """The last job of each queue asks. A job is (slots, seconds it has waited), "x" stands for an exclusive one for 4."""
        def job(i, slots, waited, exclusive=False):
            return {"ticket_id": str(i), "slots": slots, "enqueued_ts": time.time() - waited, "exclusive": exclusive, "fast_lane": False, "parent": None}

        def ask(used, *jobs):
            queue = [job(i, 4, 0, True) if j == "x" else job(i, *j) for i, j in enumerate(jobs)]
            return evis_slot._grant({"active": {"r": job("r", used, 0)}, "queue": queue}, queue[-1], 12, lambda n, among: True)

        big, one, two = (4, 9), (1, 0), (2, 0)
        for want, used, jobs in ((1, 9, [big, one]), (2, 9, [big, two]), (0, 9, [big, (3, 0)]), (0, 11, [big, two]), (1, 11, [big, two, one]),
                                 (0, 12, [big, one]), (1, 9, [(4, 44), one]), (0, 9, [(4, 46), one]), (0, 9, [big, (4, 46), one]),
                                 (0, 9, [(4, -60), one]),  # the clock was set back
                                 (0, 9, ["x", one]), (0, 9, [big, "x", one]), (0, 9, [big, "x"]),
                                 (0, 9, [(3, 0), one]), (0, 9, [big, two, one]),  # somebody ahead can start right now
                                 (3, 9, [(3, 0)]), (0, 9, [big])):
            with self.subTest(used=used, jobs=jobs):
                self.assertEqual(ask(used, *jobs), want)
        os.environ["EVIS_SLOT_BACKFILL_S"] = "0"
        self.assertEqual(ask(9, big, one), 0)


class Dead(Gate):
    def test_killed_holder(self):
        """The holder stays a zombie here, because nobody waits for it, and its command has a child that ignores SIGTERM."""
        holder = self.start("--slots", 4, "--", "sh", "-c", f"(trap '' TERM; echo here >> {self.log}; exec sleep 60) & wait")
        self.until(self.logged)
        child = next(iter(evis_slot.status()["active"].values()))["child"]["pid"]
        waiting = self.queue("--slots", 4, *self.note("next"))
        holder.send_signal(signal.SIGKILL)
        self.assertLess(self.until(lambda: "next" in self.logged()), 0.5)
        self.assertEqual(waiting.wait(5), 0)
        self.until(lambda: not evis_slot._signal_group(child, 0))  # nothing of the killed job goes on without a slot

    def test_killed_waiter(self):
        holder = self.hold("--slots", 4)
        head, second = self.queue("--slots", 4, *self.note("head")), self.queue(*self.note("second"))
        head.kill()
        holder.kill()
        self.assertLess(self.until(self.logged), 0.5)
        self.assertEqual((second.wait(5), self.logged()), (0, ["second"]))

    def test_who_is_alive(self):
        me = os.getpid()
        self.assertTrue(evis_slot._alive(me, evis_slot._stat(me)[1]))
        self.assertFalse(evis_slot._alive(me, 1))  # the same number, but another process
        self.assertTrue(evis_slot._alive(1))  # EPERM, unless root runs this
        with unittest.mock.patch("os.kill", side_effect=PermissionError):
            self.assertTrue(evis_slot._alive(me))
        with unittest.mock.patch("os.kill", side_effect=ProcessLookupError):
            self.assertFalse(evis_slot._alive(me))

    def test_damaged_state(self):
        (self.dir / "state/state.json").write_text("{")
        r = self.run_gate("--", "echo", "a")
        self.assertEqual((r.returncode, r.stdout), (0, "a\n"))


class Signals(Gate):
    def test_passed_on_and_released(self):
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with self.subTest(sig=sig):
                self.log.write_text("")
                proc = self.start("--", sys.executable, "-c", f"""if 1:
                    import signal, sys, time
                    def end(n, _):
                        print(n, flush=True)
                        sys.exit()
                    signal.signal({int(sig)}, end)
                    open({str(self.log)!r}, "a").write("ready")
                    time.sleep(60)""")
                self.until(self.logged)
                proc.send_signal(sig)
                self.assertEqual((proc.communicate(timeout=5)[0], proc.returncode), (f"{int(sig)}\n", -sig))
                self.assertEqual(evis_slot.status()["active"], {})

    def test_ignored_ones_stay_ignored(self):
        """As under nohup."""
        proc = self.start(*self.note("ready", 0.3), preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN))
        self.until(self.logged)
        proc.send_signal(signal.SIGHUP)
        self.assertEqual(proc.wait(5), 0)

    def test_while_waiting(self):
        self.hold("--slots", 4)
        waiting = self.queue(*self.note("never"))
        waiting.terminate()
        self.assertEqual(waiting.wait(5), -signal.SIGTERM)
        self.assertEqual((evis_slot.status()["queue_depth"], self.logged()), (0, []))

    def test_command_that_ignores_sigterm(self):
        code = f"import sys; sys.path.insert(0, {str(Path(GATE).parent)!r}); import evis_slot; evis_slot.GRACE = 0.3; evis_slot.main(sys.argv[1:])"
        proc = subprocess.Popen([sys.executable, "-B", "-c", code, "--", "sh", "-c", f"trap '' TERM; echo ready >> {self.log}; while :; do sleep 0.05; done"])
        self.until(self.logged)
        proc.terminate()
        self.assertEqual(proc.wait(3), -signal.SIGTERM)
        self.assertEqual(evis_slot.status()["active"], {})


class FastLane(Gate):
    def test_past_a_full_queue(self):
        self.hold("--slots", 4)
        self.queue(*self.note("normal"))
        began = time.monotonic()
        r = self.run_gate("--fast-lane", *self.note("fast"))
        self.assertLess(time.monotonic() - began, 1.0)
        self.assertEqual((r.returncode, self.logged()), (0, ["fast"]))
        self.assertEqual((evis_slot.status()["active_normal_slots"], evis_slot.status()["queue_depth"]), (4, 1))

    def test_two_at_a_time_in_order(self):
        holder, _ = self.hold("--fast-lane"), self.hold("--fast-lane")
        waiting = [self.queue("--fast-lane", *self.note(word, 0.05)) for word in "ab"]
        self.assertEqual(evis_slot.status()["fast_lane"], {"cap": 2, "active": 2, "waiting": 2})
        self.assertEqual(self.run_gate(*self.note("normal")).returncode, 0)  # the normal lane does not care
        holder.terminate()
        self.assertEqual([proc.wait(5) for proc in waiting], [0, 0])
        self.assertEqual(self.logged(), ["normal", "a", "b"])

    def test_timeout(self):
        self.assertEqual(evis_slot.Lease(None, True, False, "", None).timeout, 45)
        began = time.monotonic()
        r = self.run_gate("--fast-lane", "--timeout", 0.3, "--", "sh", "-c", f"sleep 60 & echo $! >> {self.log}; wait")
        self.assertEqual(r.returncode, 124)
        self.assertLess(time.monotonic() - began, 1.5)
        self.assertFalse(evis_slot._alive(int(self.logged()[0])))
        self.assertEqual(evis_slot.status()["active"], {})


class Exclusive(Gate):
    def test_keeps_everybody_out(self):
        holder = self.hold("--exclusive")
        normal, fast = self.queue(*self.note("normal")), self.queue("--fast-lane", *self.note("fast"))
        time.sleep(0.4)
        self.assertEqual(self.logged(), [])
        holder.terminate()
        self.assertEqual((normal.wait(5), fast.wait(5), sorted(self.logged())), (0, 0, ["fast", "normal"]))

    def test_waits_for_both_lanes(self):
        normal, fast = self.hold(), self.hold("--fast-lane")
        waiting = self.queue("--exclusive", *self.note("alone"))
        later = self.queue(*self.note("later"))
        normal.terminate()
        time.sleep(0.4)
        self.assertEqual(self.logged(), [])
        fast.terminate()
        self.assertEqual((waiting.wait(5), later.wait(5), self.logged()), (0, 0, ["alone", "later"]))

    def test_fast_jobs_cannot_starve_it(self):
        """Once it only waits for the fast lane, the next fast job has to stand back."""
        fast = self.hold("--fast-lane")
        waiting = self.queue("--exclusive", *self.note("alone"))
        self.until(lambda: evis_slot.status()["queue"][0].get("reserved"))
        with evis_slot._locked():  # so that it does not have the lock itself when it freezes
            waiting.send_signal(signal.SIGSTOP)
            self.until(lambda: evis_slot._stat(waiting.pid)[0] == "T")
        later = self.queue("--fast-lane", *self.note("fast"))
        fast.terminate()
        fast.wait(5)
        time.sleep(0.3)
        self.assertEqual(self.logged(), [])  # the fast lane is free, and the fast job still leaves it alone
        waiting.send_signal(signal.SIGCONT)
        self.assertEqual((waiting.wait(5), later.wait(5), self.logged()), (0, 0, ["alone", "fast"]))


class Nested(Gate):
    CAP = 1

    def test_uses_the_callers_slots(self):
        """With one slot in all, a gate inside a gate would wait for itself."""
        inner = [sys.executable, "-B", GATE]
        for outer, args in ((["--slots", 1], ["--slots", 4]), (["--exclusive"], ["--slots", 1]), (["--exclusive"], ["--exclusive"]),
                            (["--exclusive"], ["--fast-lane"]), (["--fast-lane"], ["--fast-lane"])):
            with self.subTest(outer=outer, inner=args):
                self.assertEqual(self.run_gate(*outer, "--", *inner, *args, "--", *inner, "--", "printenv", "EVIS_WORKERS").stdout, "1\n")

    def test_not_more_than_the_caller_has(self):
        self.cap(4)
        gate = f"{sys.executable} -B {GATE} --slots 2 -- sh -c 'echo + >> {self.log}; sleep 0.1; echo - >> {self.log}'"
        self.assertEqual(self.run_gate("--slots", 2, "--", "sh", "-c", f"{gate} & {gate} & {gate} & wait").returncode, 0)
        self.assertEqual(self.logged(), ["+", "-"] * 3)

    def test_exclusive_inside_normal_is_refused(self):
        r = self.run_gate("--", sys.executable, "-B", GATE, "--exclusive", "--", "true")
        self.assertEqual(r.returncode, 2)
        self.assertIn("its own caller", r.stderr)


class FromPython(Gate):
    def test_with_statement(self):
        with evis_slot.acquire(slots=2, fast_lane=False, exclusive=False, tag="phase 1") as lease:
            self.assertEqual((lease.slots, lease.env({"A": "b"})["PARE_WORKERS"], lease.env({"A": "b"})["A"]), (2, "2", "b"))
            s = evis_slot.status()
            self.assertEqual((s["active_normal_slots"], s["active"][lease.ticket_id]["tag"]), (2, "phase 1"))
            if not os.fork():
                lease.release()  # a forked worker must not give back what its parent holds
                os._exit(0)
            os.wait()
            self.assertEqual(evis_slot.status()["active_normal_slots"], 2)
        self.assertEqual(evis_slot.status()["active"], {})
        with self.assertRaises(ZeroDivisionError), evis_slot.acquire(exclusive=True) as lease:
            self.assertEqual(lease.slots, 4)
            1 / 0
        lease.release()
        with evis_slot.acquire(fast_lane=True, slots=3) as lease:
            self.assertEqual((lease.slots, lease.timeout), (1, 45))
        self.assertEqual(evis_slot.status()["active"], {})

    def test_released_at_exit(self):
        code = f"import sys; sys.path.insert(0, {str(Path(GATE).parent)!r}); import evis_slot; evis_slot.acquire(slots=4)"
        subprocess.run([sys.executable, "-B", "-c", code], check=True)
        self.assertEqual(json.loads((self.dir / "state/state.json").read_text()), {"active": {}, "queue": []})  # read directly: status() would clean up

    def test_threads(self):
        most, now, lock = 0, 0, threading.Lock()

        def work():
            nonlocal most, now
            with evis_slot.acquire(slots=2) as lease:
                with lock:
                    now += lease.slots
                    most = max(most, now)
                time.sleep(0.05)
                with lock:
                    now -= lease.slots

        threads = [threading.Thread(target=work) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual((most, now), (4, 0))


class Status(Gate):
    def test_status(self):
        self.hold("--slots", 3, "--tag", "builder")
        self.hold("--fast-lane", "--tag", "smoke")
        self.queue("--slots", 2, "--tag", "next in line", "--", "true")
        s = json.loads(self.run_gate("--status", "--json").stdout)
        self.assertEqual({k: s[k] for k in ("max_slots", "active_normal_slots", "queue_depth", "exclusive_active")},
                         {"max_slots": 4, "active_normal_slots": 3, "queue_depth": 1, "exclusive_active": False})
        self.assertEqual(s["fast_lane"], {"cap": 2, "active": 1, "waiting": 0})
        self.assertLessEqual({"pid", "slots", "start_ts", "tag", "fast_lane", "exclusive"}, set(next(iter(s["active"].values()))))
        self.assertLessEqual({"ticket_id", "pid", "slots", "enqueued_ts", "tag", "exclusive"}, set(s["queue"][0]))
        text = self.run_gate("--status").stdout
        self.assertRegex(text, r"slots: 3 of 4 in use .*queue: 1, fast lane: 1 of 2, exclusive: no\n")
        for line in (r"runs +3 slot\(s\) .*builder\n", r"runs +fast lane .*smoke\n", r"waits +2 slot\(s\) .*next in line\n"):
            self.assertRegex(text, line)

    def test_where_the_cap_comes_from(self):
        v1 = self.dir / "v1"
        v1.mkdir()
        os.environ["EVIS_SLOT_V1_DIR"] = str(v1)
        self.assertEqual(evis_slot.max_slots(), 4)
        (v1 / "max_slots").write_text("3\n")
        self.assertEqual(evis_slot.max_slots(), 3)
        (v1 / "max_slots").write_text("99\n")  # version 1 ignores this too
        self.assertEqual(evis_slot.max_slots(), 4)
        (self.dir / "state/max_slots").unlink()
        self.assertEqual(evis_slot.max_slots(), 6)
        os.environ["PARE_MAX_CPU_SLOTS"] = "2"
        self.assertEqual(evis_slot.max_slots(), 2)
        del os.environ["EVIS_SLOT_DIR"], os.environ["EVIS_SLOT_V1_DIR"]
        self.assertEqual((evis_slot.state_dir(), evis_slot.v1_dir()), ("/tmp/evis-slots", "/tmp/pare_cpu_slots"))


class NextToVersion1(Gate):
    """After the swap, processes that loaded version 1 before go on for a while. They only know the lock files."""

    def setUp(self):
        super().setUp()
        self.v1 = self.dir / "v1"
        self.v1.mkdir()
        os.environ["EVIS_SLOT_V1_DIR"] = str(self.v1)

    def lock(self, i):
        """What version 1 does to take slot i, None if somebody has it."""
        f = open(self.v1 / f"slot_{i}.lock", "a")
        self.addCleanup(f.close)
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except BlockingIOError:
            f.close()
            return None

    def taken(self, i):
        f = self.lock(i)
        if f:
            f.close()
        return f is None

    def test_both_count(self):
        os.environ["EVIS_SLOT_BACKFILL_S"] = "0"
        old = [self.lock(0), self.lock(2)]
        self.hold("--slots", 2)
        self.assertTrue(all(self.taken(i) for i in range(4)))  # version 1 sees that all are taken
        s = evis_slot.status()
        self.assertEqual((s["active_normal_slots"], s["version_1_slots"]), (2, 2))
        waiting = self.queue("--slots", 2, *self.note("new"))
        old.pop().close()
        self.until(lambda: self.taken(2))  # the head of the queue keeps what it gets, so version 1 cannot starve it
        self.assertEqual(self.logged(), [])
        old.pop().close()
        self.assertEqual((waiting.wait(5), self.logged()), (0, ["new"]))

    def test_backfill(self):
        """The real gate has the lock files too. The head must not sit on those of the idle slots while others may pass it."""
        holder = self.hold("--slots", 2)
        big = self.queue("--slots", 4, "--tag", "big", *self.note("big"))
        self.assertEqual(self.run_gate("--slots", 2, *self.note("small")).returncode, 0)
        self.age("big", 45)
        self.until(lambda: all(self.taken(i) for i in range(4)))  # now it collects
        holder.terminate()
        self.assertEqual((big.wait(5), self.logged()), (0, ["small", "big"]))

    def test_exclusive(self):
        old = self.lock(3)
        waiting = self.queue("--exclusive", "--", "sleep", 60)
        self.assertEqual(self.run_gate("--fast-lane", *self.note("fast")).returncode, 0)  # not held up while version 1 is still busy
        old.close()
        self.until(lambda: evis_slot.status()["exclusive_active"])
        self.assertTrue(all(self.taken(i) for i in range(16)))
        waiting.terminate()
        waiting.wait(5)
        self.assertFalse(self.taken(0))


if __name__ == "__main__":
    unittest.main()
