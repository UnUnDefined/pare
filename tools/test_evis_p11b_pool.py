#!/usr/bin/env python3
"""The workers that planners pass on to each other in dev84.py, and what solver.py keeps and gives up when its time is over.

    pare_slot.py --slots 2 -- python3 -B tools/test_evis_p11b_pool.py [-v] [Class ...]

    Shares      who starts with how many workers
    Crew        what becomes free goes to the next planner, nobody waits for ever, and there are never more workers than allowed
    Plans       the same with dev84.Run.plan and planners that are processes
    WallOnly    `--wall-only`: nothing is planned or built for Callgrind, and without it all is as before
    Flushing    definite answers are in the real `smt_cache` (in a folder of its own) although a later question ended everything. Nothing else ever is
    Reading     a text that takes longer to read than its budget is `unknown`, with the real solvers
"""
import contextlib
import ctypes
import functools
import io
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import test_evis_fast_solver as fast  # noqa: E402
import test_evis_wg0b_dev84_speed as speed  # noqa: E402
from evis_bench import dev84, dev84_cache as dc  # noqa: E402
from evis_cache import smt_cache  # noqa: E402
from pare_x86_core import solver  # noqa: E402

YES, NO, UNKNOWN = ("unsat", "unsat"), ("sat", "sat"), ("unknown", "unknown")


def setUpModule():
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # a crash is not dumped, which can stall WSL
    os.environ["EVIS_NO_PROOF_CACHE"] = "1"  # `Flushing` has a cache of its own


# -- dev84.py ---------------------------------------------------------------------------------------------------------------


class Shares(unittest.TestCase):
    def test_without_weights_as_before(self):
        def before(jobs, workers):
            side = min(jobs, max(1, workers // 2))
            return [workers // side + (i < workers % side) for i in range(side)]
        for jobs in range(1, 9):
            for workers in range(1, 25):
                self.assertEqual(dev84.shares(jobs, workers), before(jobs, workers), (jobs, workers))
                self.assertEqual(dev84.shares(jobs, workers, [7] * jobs), before(jobs, workers), "equal weights are none")

    def test_with_weights(self):
        """Two for everybody, and the rest where the most work is left for each worker. If that is nothing, the shortest gives one to the longest."""
        heavy = (800, 400, 400)
        for workers, wanted in ((6, [3, 2, 1]), (7, [3, 2, 2]), (8, [4, 2, 2]), (12, [6, 3, 3]), (4, [2, 2]), (3, [3]), (1, [1])):
            self.assertEqual(dev84.shares(3, workers, heavy), wanted, workers)
        self.assertEqual(dev84.shares(3, 12, (400, 390, 130)), [5, 5, 2])
        self.assertEqual(dev84.shares(2, 6, (300, 100)), [4, 2])

    def test_the_three_splits(self):
        """What a run with nothing in the cache begins with. It was 2, 2, 2, whatever the weights said."""
        weights = sorted(dev84.PLANNING.values(), reverse=True)
        self.assertEqual(max(dev84.PLANNING, key=dev84.PLANNING.get), "val2")
        self.assertEqual((dev84.shares(3, 6, weights), dev84.shares(2, 6, weights[:2])), ([3, 2, 1], [4, 2]))
        self.assertEqual(dev84.shares(2, 6, weights[1:]), [3, 3], "train and val take the same time")
        self.assertEqual((dev84.shares(3, 4, weights), dev84.shares(2, 4, weights[:2])), ([2, 2], [2, 2]), "two and two stay: a planner with one worker would be the last")
        self.assertEqual(dev84.shares(6, 6, sorted(weights * 2, reverse=True)), [2, 2, 2], "others wait for these places")

    def test_any_weights(self):
        rng = random.Random(11)
        for _ in range(500):
            jobs, workers = rng.randint(1, 8), rng.randint(1, 24)
            weights = sorted((rng.randint(1, 900) for _ in range(jobs)), reverse=True)
            got = dev84.shares(jobs, workers, weights)
            self.assertEqual(got, dev84.shares(jobs, workers, weights), "the same again")
            self.assertEqual((sum(got), got), (workers, sorted(got, reverse=True)), "all of them, and never more for less work")
            self.assertGreaterEqual(min(got), 1)
            self.assertLessEqual(sum(n == 1 for n in got), 1)
            if min(got) == 1 < workers:
                self.assertEqual((len(got), got[0] > got[-1], weights[0] > weights[-1]), (jobs, True, True))


class Crew(unittest.TestCase):
    def test_the_last_one_gets_all(self):
        crew = dev84.Crew(6, [400, 390, 130])
        self.assertEqual([crew.take(i) for i in range(3)], [3, 2, 1])
        self.assertEqual(crew.take(0, 3), 3, "the others are at work")
        crew.give(3), crew.give(2)
        self.assertEqual(crew.take(2, 1), 6)
        self.assertEqual(crew.free, 0)
        crew.give(6)
        self.assertEqual(crew.free, 6)

    def test_whoever_comes_first(self):
        """The first round does not depend on which thread is faster."""
        for order in ((0, 1, 2), (2, 1, 0), (1, 2, 0)):
            crew = dev84.Crew(12, [800, 400, 400])
            self.assertEqual({i: crew.take(i) for i in order}, {0: 6, 1: 3, 2: 3})

    def test_a_chain_that_has_not_started_is_not_forgotten(self):
        """Four workers, three chains. The first is done, and the second starts its next planner before the third has come: it must not take everything."""
        crew = dev84.Crew(4, [3, 2, 1])
        self.assertEqual((crew.side, crew.take(0), crew.take(1)), (2, 2, 2))
        crew.give(2)
        self.assertEqual(crew.take(1, 2), 2)
        self.assertEqual(crew.take(2), 2)
        crew.give(2)
        self.assertEqual(crew.take(2, 2), 4, "now nobody else comes")

    def test_waiting(self):
        """Whoever comes too early gets its share as soon as there is one."""
        crew, got = dev84.Crew(4, [3, 2, 1]), []
        crew.take(0), crew.take(1)
        t = threading.Thread(target=lambda: got.append(crew.take(2)), daemon=True)
        t.start()
        t.join(0.1)
        self.assertEqual((got, t.is_alive()), ([], True))
        crew.give(2)
        t.join(20)
        self.assertEqual(got, [2])

    def test_any_order_of_events(self):
        """All that can happen, in random order: never too many, never less than the base, and nothing is left lying about when a planner starts."""
        rng = random.Random(5)
        for _ in range(3000):
            workers, chains = rng.randint(1, 14), [rng.randint(1, 3) for _ in range(rng.randint(1, 7))]
            crew = dev84.Crew(workers, sorted((rng.randint(1, 900) for _ in chains), reverse=True))
            held, todo, ahead = {}, list(chains), list(range(len(chains)))
            while ahead or held:
                may = [("next", i) for i in held] + ([("first", ahead[0])] if ahead and len(held) < crew.side else [])
                what, i = rng.choice(may)
                if what == "first":
                    ahead.pop(0)
                    self.assertGreaterEqual(crew.free, crew.base[i], "it would have to wait")
                    held[i] = crew.take(i)
                elif todo[i]:
                    held[i] = crew.take(i, held[i])
                else:
                    crew.give(held.pop(i))
                    continue
                todo[i] -= 1
                self.assertGreaterEqual(held[i], crew.base[i])
                self.assertEqual(sum(held.values()) + crew.free, workers)
                self.assertGreaterEqual(crew.free, 0)
                if not ahead:
                    self.assertEqual(crew.free, 0, "nobody is left who could need them")
            self.assertEqual(crew.free, workers)

    def test_threads(self):
        rng, lock, now, most = random.Random(3), threading.Lock(), [0], [0]
        naps = [[rng.random() / 200 for _ in range(6)] for _ in range(9)]
        crew = dev84.Crew(6, range(9, 0, -1))

        def chain(i):
            n = 0
            for nap in naps[i]:
                with lock:
                    now[0] -= n
                n = crew.take(i, n)
                with lock:
                    now[0] += n
                    most[0] = max(most[0], now[0])
                time.sleep(nap)
            with lock:
                now[0] -= n
            crew.give(n)
        with ThreadPoolExecutor(crew.side) as pool:
            list(pool.map(chain, range(9)))
        self.assertEqual((now[0], crew.free), (0, 6))
        self.assertLessEqual(most[0], 6)


class Plans(unittest.TestCase):
    """The fixture of the tests about planning. The planner writes down when it worked and with how many workers."""
    FUNCTIONS, MODULES, MINE = (getattr(speed.Planning, n) for n in ("FUNCTIONS", "MODULES", "MINE"))
    # The first plan of Val-2 takes until the chains of the two others are done, whatever this machine does meanwhile.
    PLANNER = speed.Planning.PLANNER.replace("time.sleep(0.25)", """
if split == "val2" and flavour == "wall64":
    until = time.time() + 60
    while not os.path.exists(log + ".two") and time.time() < until and "WAIT" in os.environ:
        time.sleep(0.01)
time.sleep(0.05)
if os.environ.get("FAILS") == split:
    sys.exit("no plan for " + split)""")
    setUp, write, go = speed.Planning.setUp, speed.Planning.write, speed.Planning.go

    def watched(self):
        """dev84.Crew, but it leaves a file when two chains are done, and it can be looked at."""
        test, self.crews = self, []

        class Watched(dev84.Crew):
            def __init__(self, *a):
                super().__init__(*a)
                self.done = 0
                test.crews.append(self)

            def give(self, held):
                super().give(held)
                with self.turn:
                    self.done += 1
                    if self.done == 2:
                        (test.root / "log.two").touch()
        return mock.patch.object(dev84, "Crew", Watched)

    def in_flight(self, rows):
        return max(sum(n for a, b, _, _, n, *_ in rows if a <= at < b) for at, *_ in rows)

    def test_the_last_split_gets_all_workers(self):
        os.environ["WAIT"] = "1"
        with self.watched():
            run, rows = self.go("--workers", "6")
        got = {(s, f): (n, int(a), int(b)) for _, _, s, f, n, a, b, _ in rows}
        self.assertEqual(len(got), 6)
        self.assertEqual({s: got[s, "wall64"] for s in dc.SPLITS}, {"val2": (3, 3, 3), "train": (2, 2, 2), "val": (1, 1, 1)}, "three side by side, and most of them for the longest")
        self.assertEqual(got["val2", "count"], (6, 6, 6), "all that there are, and also in the environment of the planner")
        self.assertLessEqual(self.in_flight(rows), 6)
        self.assertEqual((self.crews[0].free, len(run.notes)), (6, 6))

    def test_never_more_than_allowed(self):
        for workers in (1, 3, 4, 5, 6):
            with self.subTest(workers):
                with mock.patch.dict(os.environ, {"EVIS_FRESH": "1"} if workers % 2 else {}), self.watched():
                    rows = self.go("--workers", str(workers))[1]
                    if not rows:  # an earlier round has left them in the cache
                        self.fail("nothing was planned")
                self.assertEqual({(s, f) for _, _, s, f, *_ in rows}, {(s, f) for s in dc.SPLITS for f in ("count", "wall64")})
                self.assertLessEqual(self.in_flight(rows), workers)
                self.assertEqual(self.crews[0].free, workers)
            subprocess.run(["find", str(self.root / "cache"), "-mindepth", "1", "-delete"], check=True)

    def test_a_planner_that_fails(self):
        """It ends the run, and its workers are not lost for the others."""
        for bad in dc.SPLITS:
            with self.subTest(bad), mock.patch.dict(os.environ, {"FAILS": bad, "EVIS_FRESH": "1"}), self.watched():
                with self.assertRaisesRegex(SystemExit, f"(?s)planner for {bad} .*no plan for {bad}"):
                    self.go("--workers", "4")
                self.assertEqual(self.crews[0].free, 4)


class WallOnly(unittest.TestCase):
    """The same fixture. Only the build for the clock is there."""
    PLANNER, FUNCTIONS, MODULES, MINE = (getattr(speed.Planning, n) for n in ("PLANNER", "FUNCTIONS", "MODULES", "MINE"))
    setUp, write, go = speed.Planning.setUp, speed.Planning.write, speed.Planning.go

    def test_one_build_is_planned(self):
        run, rows = self.go("--workers", "2", "--wall-only")
        self.assertEqual((run.flavours, run.a.steps), (["wall64"], ["plan", "build", "time"]))
        self.assertEqual({(s, f) for _, _, s, f, *_ in rows}, {(s, "wall64") for s in dc.SPLITS})
        self.assertEqual(len(run.notes), 3)
        run, rows = self.go("--workers", "2")
        self.assertEqual(run.flavours, ["count", "wall64"])
        self.assertEqual({(s, f) for _, _, s, f, *_ in rows}, {(s, "count") for s in dc.SPLITS}, "the plans of the run before are known now")
        self.assertEqual(self.go("--workers", "2", "--wall-only")[1], [])

    def test_steps(self):
        steps = lambda *x: dev84.arguments([*x]).steps  # noqa: E731
        self.assertEqual((steps(), dev84.arguments([]).wall_only), (["build", "count", "time", "report"], False))
        self.assertEqual(steps("--wall-only"), ["build", "time", "report"])
        self.assertEqual(steps("--wall-only", "--steps", "survey,plan,build,count,time,report"), ["survey", "plan", "build", "time", "report"])
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            steps("--wall-only", "--steps", "count")

    def test_flavours(self):
        for more, both in (((), ["count", "wall64"]), (("--mode", "final"), ["count", "wall"]), (("--lto", "fat"), ["count_fat", "wall64_fat"]), (("--steps", "survey"), ["count", "wall64"])):
            for flag in ((), ("--wall-only",)):
                with self.subTest(more=more, flag=flag), dc.Cache(self.root / "cache") as c:
                    a = dev84.arguments([*more, *flag])
                    self.assertEqual(dev84.Run(c, a, dev84.choose(["train"])).flavours, both[1:] if flag else both)

    def test_what_the_plain_program_computes(self):
        """`ahash` computes something else on this processor than the manifest says, and without the step `count` only the plain program knows what."""
        w = next(w for n, w in dc.catalog().items() if n in dev84.OTHER_CODE)
        for old, new, wrong in (("1", "1", False), ("1", "2", True)):
            with self.subTest(new=new), dc.Cache(self.root / "cache") as c, mock.patch.object(c, "sources", lambda split: self.root):
                run = dev84.Run(c, dev84.arguments(["--wall-only", "--cpu", "0"]), [w])
                programs = {}
                for side, says in (("old", old), ("new", new)):
                    programs[side] = self.root / f"{side}-{new}"
                    programs[side].write_text(f"#!/bin/bash\necho $1 {says}\necho 1000 1000 >&2\n")
                    programs[side].chmod(0o755)
                with mock.patch.multiple(run, known_time=lambda w: (None, "measured"), linker=lambda split, side, folder: lambda seed: programs[side], code=lambda *a, **k: (None, None), settle=lambda *a: None), \
                        mock.patch.object(dev84.builds, "calm", lambda patience: 1.0), mock.patch.object(dev84.builds, "pace", lambda: 1.0), mock.patch("builtins.print"):
                    run.time()
                self.assertEqual([x for x in run.wrong if "expected 1" in x] != [], wrong, run.wrong)
                self.assertEqual(run.wrong == [], not wrong)

    def test_the_report(self):
        with dc.Cache(self.root / "cache") as c:
            for flag in ((), ("--wall-only",)):
                run = dev84.Run(c, dev84.arguments([*flag]), dev84.choose(["train"], ["base32"]))
                run.rows["base32"]["time"] = {"prev_ns": 1e6, "new_ns": 5e5, "ratio": 0.5, "half_width": 0.01}
                r = run.results()
                text = dev84.markdown(r)
                self.assertEqual((r["about"].get("wall_only"), "Instructions were not counted" in text), (True, True) if flag else (None, False))
                self.assertEqual((r["means"]["all"]["instructions"], r["means"]["all"]["time"]), (None, 2.0))
                self.assertIn("| base32 | train | - | 1.000 -> 0.500 (x2.000) |", text)


# -- solver.py --------------------------------------------------------------------------------------------------------------


class Flushing(unittest.TestCase):
    QUERIES = [(f"q{i}", f"(set-logic QF_BV)\n(declare-fun x () (_ BitVec 8))\n(assert (= x (_ bv{i} 9)))\n(check-sat)\n") for i in range(1, 26)]
    TEXT = dict(QUERIES)

    def setUp(self):
        temporary = speed.folder()
        self.addCleanup(temporary.cleanup)
        self.puts, self.asked, self.lock = [], [], threading.Lock()
        real = smt_cache.put_many

        def put(entries, **about):
            self.puts.append(([e[0] for e in entries], threading.get_ident()))
            return real(entries, **about)
        for x in (fast.allowed(), mock.patch.dict(os.environ, {"EVIS_PROOF_CACHE": temporary.name}), mock.patch.object(smt_cache, "put_many", put)):
            x.start()
            self.addCleanup(x.stop)
        self.addCleanup(lambda: smt_cache.default_smt_cache().close())

    def kept(self):
        """{name: what the cache on the disk says}"""
        shared = solver.shared_cache("smt_cache")
        got = shared.get_many(list(self.TEXT.values()), "dual_unsat", solver._fingerprint(shared.config))
        return {list(self.TEXT)[i]: tuple(x) for i, x in got.items()}

    def ask(self, says, jobs=1, stop=False, texts=None):
        """`solver._ask` with somebody who answers `says(name)`, or raises it."""
        name_of = {text: name for name, text in self.QUERIES}

        def judge(text, budget_ms):
            name = name_of[text]
            with self.lock:
                self.asked.append(name)
            got = says(name)
            if isinstance(got, BaseException):
                raise got
            return {"answers": list(got), "ms": [1.0, 2.0]}
        with mock.patch.object(solver, "_judge", judge):
            return solver._ask(texts or self.QUERIES, jobs, 1000, stop)

    def test_the_twentieth_ends_it(self):
        first = [f"q{i}" for i in range(1, 20)]
        for k, why in enumerate((TimeoutError("too long"), KeyboardInterrupt(), solver.Reject("solver worker no answer within 90 s"), SystemExit(3))):
            with self.subTest(type(why).__name__), tempfile.TemporaryDirectory(dir=speed.WORK) as d, mock.patch.dict(os.environ, {"EVIS_PROOF_CACHE": d}):
                self.puts.clear(), self.asked.clear()
                with self.assertRaises(type(why)) as raised:
                    self.ask(lambda name: why if name == "q20" else YES)
                self.assertIs(raised.exception, why)
                self.assertEqual(self.kept(), dict.fromkeys(first, YES), "19 are there, the twentieth is not")
                self.assertEqual([len(texts) for texts, _ in self.puts], [16, 3])
                self.assertEqual([t for texts, _ in self.puts for t in texts], [self.TEXT[n] for n in first], "each of them once")
                self.asked.clear()
                rows = self.ask(lambda name: YES)
                self.assertEqual(self.asked, [f"q{i}" for i in range(20, 26)], "the next run goes on where this one ended")
                self.assertEqual(dict((n, x) for n, *x in rows), {n: list(YES) for n in self.TEXT})
                self.assertEqual(len(self.kept()), 25)
                smt_cache.default_smt_cache().close()

    def test_sixteen_are_there_while_the_next_is_asked(self):
        """So they are also there if somebody kills the process, which no `finally` notices."""
        seen = {}
        self.ask(lambda name: seen.__setitem__(name, len(self.kept())) or YES)
        self.assertEqual([seen[f"q{i}"] for i in (1, 16, 17, 25)], [0, 0, 16, 16])
        self.assertEqual([len(texts) for texts, _ in self.puts], [16, 9])

    def test_only_what_is_definite(self):
        says = {**dict.fromkeys(self.TEXT, YES), "q2": NO, "q3": UNKNOWN, "q4": ("unsat", "unknown"), "q5": ("unknown", "sat"), "q6": ("unsat", "sat"), "q7": (None, None)}
        rows = self.ask(says.get)
        self.assertEqual({n: tuple(x) for n, *x in rows}, says)
        self.assertEqual(self.kept(), {n: x for n, x in says.items() if x in (YES, NO)})
        self.assertFalse({self.TEXT[f"q{i}"] for i in range(3, 8)} & {t for texts, _ in self.puts for t in texts}, "nobody even tried")
        self.assertEqual(smt_cache.stats().refused, 0)

    def test_nothing_to_keep(self):
        self.ask(lambda name: UNKNOWN)
        self.assertEqual((self.puts, self.kept()), ([], {}))

    def test_a_search_that_stops_early(self):
        rows = self.ask(lambda name: NO if name == "q18" else YES, stop=True)
        self.assertEqual((len(rows), self.asked[-1], self.kept()["q18"], len(self.kept())), (18, "q18", NO, 18))

    def test_without_a_cache(self):
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1"}):
            self.assertEqual(len(self.ask(lambda name: YES)), 25)
            with self.assertRaises(KeyboardInterrupt):
                self.ask(lambda name: KeyboardInterrupt() if name == "q20" else YES)
        self.assertEqual((self.puts, self.kept()), ([], {}))

    def test_side_by_side(self):
        rows = self.ask(lambda name: NO if name == "q9" else YES, jobs=4)
        self.assertEqual({n: tuple(x) for n, *x in rows}, {**dict.fromkeys(self.TEXT, YES), "q9": NO})
        self.assertEqual((len(self.kept()), {who for _, who in self.puts}), (25, {threading.get_ident()}), "one connection, that of the caller")

    def test_side_by_side_and_one_fails(self):
        """The others end soon, and what they found is kept."""
        failed = threading.Event()

        def says(name):
            if name == "q9":
                failed.set()
                return solver.Reject("boom")
            if failed.wait(0.02):
                time.sleep(0.02)
            return YES
        with self.assertRaisesRegex(solver.Reject, "boom"):
            self.ask(says, jobs=4)
        answered = set(self.asked) - {"q9"}
        self.assertEqual(self.kept(), dict.fromkeys(answered, YES), "all that was answered, and nothing else")
        self.assertLess(len(answered), 24, "the others did not go on to their end")
        self.assertEqual({who for _, who in self.puts}, {threading.get_ident()})
        self.asked.clear()
        self.ask(lambda name: YES, jobs=4)
        self.assertEqual(set(self.asked), set(self.TEXT) - answered)

    def test_a_real_signal(self):
        """Ctrl-C while the real solvers are at work: a query that takes for ever comes after three that are easy."""
        hard = [("easy%d" % i, fast.simple(i)) for i in range(3)] + [("hard", HARD)]
        texts = solver.as_text(hard)
        shared = solver.shared_cache("smt_cache")
        began = time.monotonic()
        timer = threading.Timer(3, os.kill, (os.getpid(), signal.SIGINT))
        timer.start()
        self.addCleanup(solver.close_workers)
        with self.assertRaises(KeyboardInterrupt):
            try:
                solver._ask(texts, 1, 60000, False)
                time.sleep(30)
            finally:
                timer.cancel()
        self.assertLess(time.monotonic() - began, 30)
        self.assertEqual(shared.get_many([t for _, t in texts], "dual_unsat", solver._fingerprint(shared.config)), dict.fromkeys(range(3), YES))


# The product of two primes of 64 bits that are not close to a power of two (those of xxHash): neither solver finds them within a minute.
HARD = f"""(set-logic QF_BV)
(declare-fun p () (_ BitVec 64))
(declare-fun q () (_ BitVec 64))
(assert (= (bvmul ((_ zero_extend 64) p) ((_ zero_extend 64) q)) (_ bv{0x9E3779B185EBCA87 * 0xC2B2AE3D27D4EB4F} 128)))
(assert (bvugt p (_ bv1 64)))
(assert (bvugt q (_ bv1 64)))
(assert (bvult p q))
(check-sat)
"""


@functools.lru_cache(None)
def large(n):
    """A contradiction after `n` definitions. Without its last lines it has a model."""
    lines = ["(set-logic QF_BV)", "(declare-fun x () (_ BitVec 64))", "(define-fun t0 () (_ BitVec 64) x)"]
    lines += [f"(define-fun t{i} () (_ BitVec 64) (bvadd (bvmul t{i - 1} t{i - 1}) (_ bv{i} 64)))" for i in range(1, n)]
    return "\n".join([*lines, "(assert (distinct x x))", "(check-sat)", ""])


class Reading(unittest.TestCase):
    AT_ONCE = ("end, late = time.monotonic() + budget / 1000, []", "end, late = time.monotonic() - 1, []")
    HANGS = ("        solver.from_string(query)\n", "        time.sleep(3600 if '|boom|' in query else 0)\n        solver.from_string(query)\n")
    BOOM = "(set-logic QF_BV)\n(declare-fun |boom| () (_ BitVec 8))\n(assert (distinct |boom| |boom|))\n(check-sat)\n"

    def setUp(self):
        solver.close_workers()
        self.addCleanup(solver.close_workers)

    def ask(self, text, budget_ms=20000):
        return tuple(solver._judge(text, budget_ms)["answers"])

    def test_the_limits_are_there_before_anything_is_read(self):
        text = solver._WORKER
        for first, then in (("solver.set(timeout=budget)", "solver.from_string(query)"), ("bz.Option.TIME_LIMIT_PER, budget", "parser.parse(query"), ("parser.configure_terminator(over)", "parser.parse(query")):
            self.assertEqual((text.count(first), text.count(then)), (1, 1))
            self.assertLess(text.index(first), text.index(then))

    def test_bitwuzla_stops_and_says_nothing(self):
        """Its time is over at once. The text is a contradiction, but the part that was read is none: without the last look the answer would be `sat`."""
        with fast.worker_with(self.AT_ONCE):
            self.assertEqual(self.ask(large(2000)), ("unknown", "unsat"))
            self.assertEqual(self.ask(fast.simple(1, True)), ("unknown", "sat"))
            (worker,) = solver._WORKERS
            self.assertEqual(worker.asked, 2, "it is as good as before")
        with fast.worker_with(self.AT_ONCE, ('    if late:\n        return "unknown"\n', "")):
            self.assertEqual(self.ask(large(2000)), ("sat", "unsat"), "so this test would notice it")
        self.assertEqual(self.ask(large(2000)), YES)

    def test_z3_hangs(self):
        """For an hour. The answer is there when the budget is over, that child is gone, and the next question gets a new one."""
        for serial in "01":
            with self.subTest(serial=serial), mock.patch.dict(os.environ, {"EVIS_SOLVER_SERIAL": serial}), fast.worker_with(self.HANGS) as said:
                self.assertEqual(self.ask(fast.simple(1)), YES)
                (worker,) = solver._WORKERS
                began = time.monotonic()
                self.assertEqual(self.ask(self.BOOM, 300), UNKNOWN)
                self.assertLess(time.monotonic() - began, 15, "and not 60 s and three times the budget")
                self.assertEqual((solver._WORKERS, fast.alive(worker.process.pid)), ([], False))
                self.assertEqual([self.ask(fast.simple(2)), self.ask(fast.simple(3, True))], [YES, NO])
                self.assertEqual(said.getvalue(), "", "nothing to be warned about")

    def test_a_text_that_is_too_long_for_its_budget(self):
        """Without any change of the worker: Z3 needs about half a second for this one, and neither its timeout nor an interrupt ends that."""
        text = large(100000)
        self.assertEqual(self.ask(text, 30), UNKNOWN)
        self.assertEqual(solver._WORKERS, [])
        self.assertEqual(self.ask(text, 60000), YES, "with time enough it is read")

    def test_z3_says_that_it_was_interrupted(self):
        for word in ("canceled", "timeout"):
            with fast.worker_with(("        solver.from_string(query)\n", f"        raise z.Z3Exception({word!r})\n")):
                self.assertEqual(self.ask(fast.simple(1)), ("unsat", "unknown"))
        for text in ("(set-logic QF_BV)\n(assert (= canceled #x00))\n(check-sat)\n", "(set-logic QF_BV)\n(assert (timeout))\n(check-sat)\n"):
            with self.assertRaises(solver.Reject):  # no answer at all, as before
                self.ask(text)

    def test_the_search_still_has_its_limit(self):
        """With the callback in place, and it says no for as long as the search takes."""
        for serial in "01":
            with mock.patch.dict(os.environ, {"EVIS_SOLVER_SERIAL": serial}):
                solver.close_workers()
                began = time.monotonic()
                self.assertEqual(self.ask(HARD, 500), UNKNOWN)
                self.assertLess(time.monotonic() - began, 30)
                (worker,) = solver._WORKERS
                self.assertEqual(worker._said(), "", "a callback that is None would write an error for every look")

    def test_none_of_it_is_kept(self):
        """The whole way, with the real cache: one hangs, one is easy, one is refuted."""
        with speed.folder() as d, fast.allowed(), mock.patch.dict(os.environ, {"EVIS_PROOF_CACHE": d}):
            queries = [("easy", fast.simple(1)), ("boom", self.BOOM), ("no", fast.simple(2, True))]
            shared = solver.shared_cache("smt_cache")
            look = lambda: shared.get_many([t for _, t in queries], "dual_unsat", solver._fingerprint(shared.config))  # noqa: E731
            with fast.worker_with(self.HANGS):
                out = solver.decide(queries, jobs=1, budget_ms=300, stop_early=False)
            self.assertEqual((out["proved"], out["failed"], out["missing"]), (False, {"boom": UNKNOWN, "no": NO}, []))
            self.assertEqual(look(), {0: YES, 2: NO})
            with fast.worker_with(self.AT_ONCE):
                out = solver.decide([("boom", self.BOOM)], jobs=1, stop_early=False)
            self.assertEqual(out["failed"], {"boom": ("unknown", "unsat")})
            self.assertEqual(look(), {0: YES, 2: NO})
            self.assertEqual(solver.decide([("boom", self.BOOM)], jobs=1)["failed"], {}, "and with time enough it is proved")
            self.assertEqual(look(), {0: YES, 1: YES, 2: NO})
            smt_cache.default_smt_cache().close()


if __name__ == "__main__":
    unittest.main()
