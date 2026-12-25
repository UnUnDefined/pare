#!/usr/bin/env python3
"""Wave P11a: a proof of a planner has a limit, a no is remembered like a yes, and nobody waits for somebody else's slow proof.

    pare_slot.py --fast-lane -- python3 -B tools/test_evis_p11a_planner.py

Before this one block that nobody could prove took 723 seconds, twice, in each build, and the other processes had nothing to do meanwhile."""
import collections
import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import z3 as z  # noqa: E402
from pare_opt_x86_ext import machine, planner, proofs  # noqa: E402
from pare_x86_core import solver  # noqa: E402

SPEND = {"EVIS_FRESH": None, "EVIS_FRESH_PROOFS": None, "EVIS_NO_PROOF_CACHE": None, "EVIS_WORKER_MAX_RSS_MB": None}


class Case(unittest.TestCase):
    """Files of its own, no shared cache, a limit of two seconds"""

    def setUp(self):
        for some in (tempfile.TemporaryDirectory(), mock.patch.dict(os.environ)):
            self.addCleanup(some.__exit__, None, None, None)
            self.d = some.__enter__() if isinstance(some, tempfile.TemporaryDirectory) else (some.__enter__(), self.d)[1]
        for k in SPEND:
            os.environ.pop(k, None)
        for where, name, value in ((machine, "OUT", Path(self.d) / "out"), (proofs, "artifact_cache", None), (proofs, "PROOF_SECONDS", 2), (proofs, "JOBS", 2)):
            p = mock.patch.object(where, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.ran = []

    def kind(self, prove, subject="s", files=proofs.HERE):
        """What `planner.one_proof` says about a proof that does `prove`, and how long that took"""
        def run():
            self.ran.append(1)
            return prove()
        began = time.monotonic()
        with mock.patch.object(proofs, "made_up", mock.Mock(side_effect=lambda: proofs.remembered("made up", subject, run, files)), create=True):  # not a function, so no part of `doubt`
            r = planner.one_proof(("made_up", ()))
        return r, time.monotonic() - began


def result(ok, **details):
    return mock.Mock(verified=ok, details=details, elapsed_ms=1)


def asked():
    raise AssertionError("asked again")


class Limit(Case):
    def test_from_the_environment(self):
        for env, want in (({}, "45"), ({"EVIS_PROOF_SECONDS": "2"}, "2"), ({"EVIS_PROOF_SECONDS": "0"}, "0")):
            here = {k: v for k, v in os.environ.items() if k != "EVIS_PROOF_SECONDS"}
            r = subprocess.run([sys.executable, "-B", "-c", "import sys; sys.path.insert(0, sys.argv[1]); from pare_opt_x86_ext import proofs; print(proofs.PROOF_SECONDS)", str(ROOT / "tools")],
                               env={**here, **env}, capture_output=True, text=True, check=True)
            self.assertEqual(r.stdout.strip(), want)

    def test_a_slow_proof(self):
        """Two seconds and not sixty. The second time nobody tries, and EVIS_FRESH_PROOFS=1 or EVIS_FRESH=1 try again"""
        r, took = self.kind(lambda: time.sleep(60))
        self.assertEqual((r["proved"], r["timeout"], r["why"]), (False, True, "proof exceeded 2s"))
        self.assertLess(took, 3)
        self.assertGreaterEqual(took, 2)
        again, took = self.kind(lambda: time.sleep(60))
        self.assertEqual((again, len(self.ran)), (r, 1))
        self.assertLess(took, 0.1)
        for name in ("EVIS_FRESH_PROOFS", "EVIS_FRESH"):
            with mock.patch.dict(os.environ, {name: "1"}):
                before = len(self.ran)
                r, took = self.kind(lambda: time.sleep(60))
                self.assertTrue(r["timeout"] and took >= 2 and len(self.ran) == before + 1, name)
        with mock.patch.dict(os.environ, {"EVIS_FRESH": "1"}):  # and if it works now, that counts from now on
            self.assertTrue(self.kind(lambda: result(True))[0]["proved"])
        self.assertTrue(self.kind(asked)[0]["proved"])

    def test_solvers_end_with_it(self):
        """A question that keeps both solvers busy for longer: factors of a product of two large primes"""
        def hard():
            x, y = z.BitVecs("x y", 96)
            n = 1000000000000000003 * 1000000000000000009
            return [("factors", z.And(x * y == n, z.UGT(x, 1), z.UGT(y, 1), z.ULT(x, 1 << 47), z.ULT(y, 1 << 48), x & 1 == 1))]
        pids = []

        def prove():
            real = solver._Worker.ask

            def ask(worker, *a):
                pids.append(worker.process.pid)
                return real(worker, *a)
            with mock.patch.object(solver._Worker, "ask", ask):
                return solver.conclude("hard", hard, {}, budget_ms=60000)
        with mock.patch.dict(os.environ, {"EVIS_PROOF_CACHE": "off"}):
            r, took = self.kind(prove)
        self.assertTrue(r.get("timeout"), r)
        self.assertLess(took, 4)
        self.assertEqual((solver._WORKERS, solver._IDLE), ([], []))
        self.assertTrue(pids)
        for pid in pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_an_exception_that_nobody_hears(self):
        """Python drops what is raised in a `__del__`, and code on the way may catch too much. The signal comes again"""
        def deaf():
            for _ in range(2):
                try:
                    time.sleep(30)
                except BaseException:  # noqa: B036
                    pass
            time.sleep(30)
        r, took = self.kind(deaf)
        self.assertTrue(r["timeout"])
        self.assertLess(took, 6)

    def test_nothing_is_left_of_it(self):
        before = signal.getsignal(signal.SIGALRM)
        for prove in (lambda: time.sleep(9), lambda: result(True), lambda: 1 // 0):
            try:
                self.kind(prove, subject=repr(prove))
            except ZeroDivisionError:
                pass
            self.assertEqual((signal.getitimer(signal.ITIMER_REAL), proofs._limit, proofs._depth, signal.getsignal(signal.SIGALRM)), ((0.0, 0.0), 0, 0, before))

    def test_a_theorem_inside_of_a_proof(self):
        """The time belongs to the proof that waits. Nobody may keep `not proved` for a theorem that had only the rest of it"""
        inner = lambda: proofs.remembered("theorem", 1, lambda: time.sleep(60))  # noqa: E731

        def outer():
            time.sleep(1.5)
            self.assertTrue(inner()["proved"])
            return result(True)
        r, _ = self.kind(outer)
        self.assertEqual((r["name"], r["timeout"]), ("made up", True))
        self.assertEqual(len(list((machine.OUT / "proofs").iterdir())), 1)

    def test_no_limit(self):
        with mock.patch.object(proofs, "PROOF_SECONDS", 0):
            self.assertTrue(self.kind(lambda: (time.sleep(2.5), result(True))[1])[0]["proved"])
        with mock.patch.object(proofs, "PROOF_SECONDS", 1), mock.patch.object(proofs, "copy", lambda: (time.sleep(1.5), "whole")[1]):  # 34 proofs in one, with processes of its own
            self.assertEqual(planner.one_proof(("copy", ())), "whole")


class Remembered(Case):
    def test_a_no_of_the_solvers(self):
        for i, details in enumerate(({"failed": ["claim 3"]}, {"error": "unsupported shape"})):
            r, _ = self.kind(lambda d=details: result(False, **d), i)
            self.assertEqual(r["proved"], False)
            self.assertEqual(self.kind(asked, i)[0], r)

    def test_no_accident(self):
        """What went wrong is no answer. The next one asks again"""
        for i, error in enumerate((ValueError("x"), MemoryError("x"), OSError("Broken pipe"), KeyError("x"), solver.Reject("odd"))):
            for _ in range(2):
                before = len(self.ran)

                def prove(e=error):
                    raise e
                try:
                    r, _ = self.kind(prove, i)
                    self.assertFalse(r["proved"])
                except (MemoryError, OSError) as e:
                    self.assertIs(e, error)
                self.assertEqual(len(self.ran), before + 1, repr(error))
        broken = ("solver worker died from signal 9", "solver worker exited 1: std::bad_alloc", "solver worker no answer within 180 s", "a proof construction process died twice", "both exited 137: Killed", "MemoryError()", "[Errno 32] Broken pipe")
        for text in broken:
            for _ in range(2):
                before = len(self.ran)
                self.assertFalse(self.kind(lambda t=text: result(False, error=t), text)[0]["proved"])
                self.assertEqual(len(self.ran), before + 1, text)
        self.assertFalse((machine.OUT / "proofs").exists())

    def test_a_real_solver_that_dies(self):
        def prove():
            real = solver._Worker.ask

            def ask(worker, *a):
                worker.process.kill()
                return real(worker, *a)
            with mock.patch.object(solver._Worker, "ask", ask):
                return solver.conclude("x", lambda: [("x", z.BitVec("x", 8) == 1)], {}, budget_ms=1000)
        with mock.patch.dict(os.environ, {"EVIS_PROOF_CACHE": "off"}), mock.patch.object(solver.fast_reject, "refute_batch", lambda *a: {}):
            r, _ = self.kind(prove)
            self.assertRegex(r["why"], "died from signal 9")
            self.kind(prove)
        self.assertEqual(len(self.ran), 2)

    def test_one_way_that_broke(self):
        """`conclude_block` tries several ways. If a solver died at the first and the last one says no, the first might have been right"""
        text = json.dumps({**dict.fromkeys(("streams", "tables", "blocks", "slots", "kept", "scratch", "once", "count", "stop", "late", "outs"), []), "nodes": [{"op": "sym", "w": 32, "a": [], "c": []}, {"op": "fsqrt", "w": 32, "a": [0], "c": []}]})
        for first, keeps in (({"error": "solver worker died from signal 11"}, False), ({"failed": ["x"]}, True)):
            said = iter([result(False, **first), result(False, failed=["y"])])
            with mock.patch.object(proofs.cuts, "conclude", lambda *a, **k: next(said)), mock.patch.object(proofs.turns, "turn_observes_nan_payload", lambda t: False):
                r = proofs.conclude_block(text, {"name": "b"}, b"", {}, None)
            self.assertEqual((r.verified, proofs.lasting(r.details)), (False, keeps))

    def test_what_it_depends_on(self):
        """Another budget, limit, solver, file or rule, or a changed function of the core: a new question each time"""
        no = lambda: result(False, failed=["x"])  # noqa: E731
        self.kind(no)

        def asks(want):
            before = len(self.ran)
            self.kind(no)
            self.assertEqual(len(self.ran) - before, want)
        asks(0)
        M = machine.M.VPADDD
        config = mock.Mock(enabled=lambda: True, solver_fingerprint=lambda: "others")
        for change in (mock.patch.object(proofs, "BUDGET_MS", 1), mock.patch.object(proofs, "PROOF_SECONDS", 3), mock.patch.object(proofs, "evis_cache_config", config), mock.patch.dict(machine.X._EXEC, {M: machine.X._EXEC[machine.M.VPSUBD]}),
                       mock.patch.object(proofs, "key", lambda files: "other files"), mock.patch.object(proofs, "_code", lambda: "other code"), mock.patch.object(solver, "decide", lambda *a: None)):
            with change:
                asks(1)
                asks(0)
        asks(0)

    def test_another_worktree(self):
        kept = {}
        cache = mock.Mock(get=lambda kind, k: kept.get((kind, json.dumps(k))), put=lambda kind, k, v: kept.__setitem__((kind, json.dumps(k)), v))
        with mock.patch.object(proofs, "artifact_cache", cache):
            first, _ = self.kind(lambda: time.sleep(60))
            self.assertEqual({k for k, _ in kept}, {"x86-ext-not"})  # never where a yes is looked for
            with mock.patch.object(machine, "OUT", Path(self.d) / "two"):
                self.assertEqual(self.kind(asked)[0], first)
            for k in kept:
                kept[k] = {**kept[k], "proved": True}
            with mock.patch.object(machine, "OUT", Path(self.d) / "three"):
                self.assertFalse(self.kind(lambda: result(False, failed=["x"]))[0]["proved"])
            self.assertEqual(len(self.ran), 2)
        self.assertIsNone(proofs.known("made up", "s"))

    def test_turns(self):
        """The same for `planner.one_turn`: a reason and the time are remembered, an error is not"""
        asked_ = []

        def said(why):
            def check(*job):
                asked_.append(job)
                return None, why
            with mock.patch.object(planner, "check", check):
                before = len(asked_)
                self.assertEqual(planner.one_turn(({"c": why}, {}, "{}")), (None, why))
                return len(asked_) - before
        for why, second in (("a turn leaves other state behind", 0), ("not decided in 60 s", 0), ("error KeyError('x')", 1), ("the contract does not hold: solver worker died from signal 6", 1)):
            with mock.patch.object(planner.machine, "functions_of", lambda m: []):  # `check` is another function each time here
                self.assertEqual((said(why), said(why)), (1, second), why)
                with mock.patch.dict(os.environ, {"EVIS_FRESH": "1"}):
                    self.assertEqual(said(why), 1)


# -- the pool. These run in other processes ----------------------------------------------------------------------------------------------

def nap(seconds):
    time.sleep(seconds)
    return time.monotonic(), os.getpid()


def dies(flag):
    """Once if `flag` can be made, or always if it cannot"""
    f = Path(flag)
    if f.parent.exists() and f.exists():
        return "alive"
    if f.parent.exists():
        f.touch()
    os.kill(os.getpid(), signal.SIGKILL)


def grows(mib):
    grows.kept = b"x" * (mib << 20)
    return os.getpid()


def slow_turn(_):
    if proofs._looking:
        raise proofs.Unseen
    time.sleep(5)
    return {"ok": True}, None
slow_turn.asks = "turn"


def environment(_):
    return os.environ.get("EVIS_FRESH_PROOFS"), proofs.PROOF_SECONDS


def in_its_folder(job):
    """A proof as the planners have them, which keeps what it says in the folder that it is given"""
    what, d, seconds = job
    ran = Path(d) / f"ran-{what}"

    def prove():
        ran.write_text(ran.read_text() + "x" if ran.exists() else "x")
        if seconds < 0:  # hears no signal
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
        time.sleep(abs(seconds))
        return solver.DualSmtResult(what, "unsat", "unsat", True, 1.0, {})
    with mock.patch.object(machine, "OUT", Path(d) / "out"), mock.patch.object(proofs, "artifact_cache", None):
        return proofs.remembered(what, "s", prove)


in_its_folder.asks = "proof"


class Pool(Case):
    def test_one_slow_and_eight_fast(self):
        planner.each(nap, [0, 0], 2)  # the first processes take a while to import everything
        began = time.monotonic()
        slow, *fast = planner.each(nap, [5] + [0.05] * 8, 2, [str(i) for i in range(9)])
        self.assertLess(max(t for t, _ in fast) - began, 3.5)
        self.assertGreater(slow[0] - began, 5)
        self.assertLess(time.monotonic() - began, 9)
        self.assertEqual(len({p for _, p in fast}), 1)  # all in the other process, and without a new one for each

    def test_no_barrier(self):
        """More jobs than a wave had: eight for each process. In the old way the slow one held up everything from the seventeenth on"""
        slow, *fast = planner.each(nap, [4] + [0.01] * 30, 2)
        self.assertLess(max(t for t, _ in fast), slow[0])

    def test_what_is_known_needs_no_process(self):
        jobs = [(f"p{i}", self.d, 0) for i in range(5)]
        first = planner.each(in_its_folder, jobs[:4], 2)
        self.assertTrue(all(r["proved"] for r in first))
        with mock.patch.object(planner, "_Process", side_effect=AssertionError("a process")):
            began = time.monotonic()
            self.assertEqual(planner.each(in_its_folder, jobs[:4], 2), first)
            self.assertLess(time.monotonic() - began, 0.5)
            with self.assertRaisesRegex(AssertionError, "a process"):
                planner.each(in_its_folder, jobs, 2)
        self.assertEqual([r["name"] for r in planner.each(in_its_folder, jobs[::-1], 2)], [j[0] for j in jobs[::-1]])
        self.assertEqual({(Path(self.d) / f"ran-p{i}").read_text() for i in range(5)}, {"x"})

    def test_only_what_is_known_to_look_runs_here(self):
        self.assertEqual([planner.asks(t) for t in (planner.one_turn, planner.one_proof, in_its_folder, nap, mock.Mock(), lambda j: j)], ["turn", "proof", "proof", None, None, None])
        from evis_opt import vec
        from pare_opt_x86_ext import coldexit_planner, dynout_planner, reduce_planner, strided_planner
        self.assertEqual({planner.asks(p.one_proof) for p in (coldexit_planner, dynout_planner, reduce_planner, strided_planner)}, {"proof"})
        self.assertEqual({planner.asks(t) for t in (vec.follower([], {}), coldexit_planner.one_turn, dynout_planner.one_turn, reduce_planner.one_turn)}, {"turn"})

    def test_a_turn_of_another_planner(self):
        """`coldexit_proofs.turn` has a cache of its own. It is found by where that keeps its files"""
        from pare_opt_x86_ext import coldexit_planner, coldexit_proofs
        job = {"c": 1}, {}, "{}"
        said, why = planner.look(coldexit_planner.one_turn, job, "turn")
        self.assertEqual((said, why), (None, ()))
        proofs.publish(proofs._place("coldexit turn", [*job, *planner.settings()], [*coldexit_proofs.HERE, *planner.files()]), json.dumps({"goals": 1}))
        self.assertEqual(planner.look(coldexit_planner.one_turn, job, "turn"), (({"goals": 1}, None), None))

    def test_the_limit_in_other_processes(self):
        """Also for the planners whose `one_proof` has none"""
        began = time.monotonic()
        rows = planner.each(in_its_folder, [("slow", self.d, 60), ("fast", self.d, 0)], 2)
        self.assertLess(time.monotonic() - began, 9)
        self.assertEqual([(r["proved"], r.get("timeout")) for r in rows], [(False, True), (True, None)])
        with mock.patch.object(planner, "_Process", side_effect=AssertionError("a process")):
            self.assertEqual(planner.each(in_its_folder, [("slow", self.d, 60), ("fast", self.d, 0)], 2), rows)

    def test_one_that_hears_no_signal(self):
        """Ended from outside, and that is remembered too"""
        with mock.patch.object(planner, "GRACE", 3):
            began = time.monotonic()
            rows = planner.each(in_its_folder, [("deaf", self.d, -60), ("fast", self.d, 0)], 2)
            self.assertLess(time.monotonic() - began, 9)
        self.assertEqual([(r["name"], r["proved"], r.get("timeout")) for r in rows], [("deaf", False, True), ("fast", True, None)])
        with mock.patch.object(planner, "_Process", side_effect=AssertionError("a process")):
            self.assertEqual(planner.each(in_its_folder, [("deaf", self.d, -60)], 2), rows[:1])

    def test_memory_goes_back(self):
        with mock.patch.dict(os.environ, {"EVIS_WORKER_MAX_RSS_MB": "300"}):
            same = planner.each(grows, [0] * 4, 1)
            some = planner.each(grows, [400, 0, 400, 0], 1)
        self.assertEqual((len(set(same)), len(set(some))), (1, 3))
        self.assertGreater(planner.held(), 10)

    def test_a_process_that_dies(self):
        self.assertEqual(planner.each(dies, [f"{self.d}/once"], 1), ["alive"])
        with self.assertRaises(concurrent.futures.process.BrokenProcessPool):
            planner.each(dies, ["/nowhere/always"], 1)

    def test_an_exception_comes_through(self):
        with self.assertRaises(TypeError):
            planner.each(nap, [0, "x", 0], 2)

    def test_the_environment_of_today(self):
        """The processes come from a server that began with the environment of the first pool"""
        self.assertEqual(planner.each(environment, [0], 1), [(None, 2)])
        with mock.patch.dict(os.environ, {"EVIS_FRESH_PROOFS": "1"}), mock.patch.object(proofs, "PROOF_SECONDS", 7):
            self.assertEqual(planner.each(environment, [0], 1), [("1", 7)])
        self.assertEqual(planner.each(environment, [0], 1), [(None, 2)])

    def test_order_and_counts(self):
        self.assertEqual(planner.each(nap, [], 2), [])
        out = planner.each(str, list(range(25)), 2)
        self.assertEqual(out, [str(i) for i in range(25)])
        self.assertEqual(collections.Counter(map(len, out)), {1: 10, 2: 15})


    def test_doubt_stable_across_variables_and_default_jobs(self):
        """P13b: calling variables() or swapping solver.default_jobs must never split negative-cache keys."""
        import z3 as z
        q0 = proofs.doubt("block", "stub", [])
        self.assertEqual(proofs.variables(z.BitVec("p13b_a", 64) + z.BitVec("p13b_b", 64)), {"p13b_a", "p13b_b"})
        q1 = proofs.doubt("block", "stub", [])
        self.assertEqual(q0, q1)
        old_jobs = proofs.solver.default_jobs
        try:
            proofs.solver.default_jobs = lambda: 7
            q2 = proofs.doubt("block", "stub", [])
            self.assertEqual(q0, q2)
        finally:
            proofs.solver.default_jobs = old_jobs


    def test_p14_turn_respects_proof_seconds_limit(self):
        """P14: kind == 'turn' (e.g. walker_planner.one_turn) must respect PROOF_SECONDS and never stall unbounded."""
        t0 = time.monotonic()
        with mock.patch.object(proofs, "PROOF_SECONDS", 1):
            res = planner.each(slow_turn, [("stub",)], 1)
        dt = time.monotonic() - t0
        self.assertEqual(res, [(None, "not decided in 1 s")])
        self.assertLess(dt, 4.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
