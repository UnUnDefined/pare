#!/usr/bin/env python3
"""Tests of three repairs in evis. Run: python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_c5b_fixes.py [-v] [names]

    Narrow    a search that skips only few of the 256 bytes gets no loop that data can end, under neither of its two names, unless a profile has seen long runs
    Crowds    all searches of one function share a budget of bytes in line, and those that save the most get it
    Loud      a planner that breaks down is never taken for one that found nothing: what is raised, what is kept, and what is written down
    Byte128   the plugin follows a turn in which a byte adds nothing, whatever the counter next to it is. Compiles with rustc and the real libevis.so

The first three need no compiler and take seconds, but for one test in Loud that lets real worker processes die.
"""
import contextlib
import ctypes
import dataclasses
import functools
import io
import json
import mmap
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import test_evis_arbiter_cli as base  # noqa: E402
from evis_cli import cc, driver  # noqa: E402
from evis_opt import adapters, arbiter, plan, plan_schema  # noqa: E402
from evis_opt.types import ACCEPTED, LOST, REJECTED, ArbiterDecision, ArbiterResult  # noqa: E402

cand, once = base.cand, functools.lru_cache(None)
WORK = ROOT / f"target/c5b-test/work-{os.getpid()}"


def tearDownModule():
    shutil.rmtree(WORK, ignore_errors=True)


# -- searches as they come from `adapters.from_x86` ----------------------------------------------------------------------------------

# 8 copies of a turn of 4 uops and the way to a helper of 205 bytes: 216 bytes stay in the function
COST = dict(scalar_uops_per_turn=4, kernel_uops_per_turn=0.47, entry_overhead_uops=23, peel_turns=8, min_turns=32, code_size_bytes=216, outlined=True, short_exit_uops=2, inline_bytes=216, helper_bytes=205)


def scan(function="f", header=7, idle=255, cost=None, params=None, hook="OptimizerEarly", **loop):
    return cand("scan", function, header, cost={**COST, **(cost or {})}, params=params, hook=hook, loop={"data_dependent_exit": True, "function_loops": 3, "idle_bytes": idle, **loop})


def subset(function="f", header=7, idle=10, name="range", **loop):
    return cand("subset_scan", function, header, cost={**COST, "has_runtime_backoff": True}, loop={"data_dependent_exit": True, "function_loops": 3, "idle_bytes": idle, **loop},
                params={"class": name, "tables": "", "set": "f" * 64, "copy": "none"})


def decided(*cs):
    return arbiter.arbitrate(cs).decisions


def said(c):
    return {g.name: g.says for g in arbiter.gates(c) if not g.passed}


class Narrow(unittest.TestCase):
    def test_how_many_bytes_it_takes(self):
        for what, n, ok in (("zeros", 1, False), ("blanks", 4, False), ("octal digits", 8, False), ("digits", 10, False), ("hex digits", 22, False), ("white space of cJSON", 33, False), ("letters", 52, False),
                            ("one less than needed", 63, False), ("as many as a parser needs", 64, True), ("a URL", 77, True), ("ASCII", 128, True), ("all but a quote", 255, True)):
            with self.subTest(what):
                self.assertEqual(said(scan(idle=n)), {} if ok else {"short_runs": f"{n} bytes are skipped, 64 needed"})
                self.assertEqual(decided(scan(idle=n))[0].verdict, ACCEPTED if ok else REJECTED)
        self.assertEqual(said(scan(idle=None)), {"short_runs": "an unknown number of bytes are skipped, 64 needed"})
        self.assertEqual(arbiter.IDLE_MIN, 64)

    def test_no_name_is_asked_for(self):
        """Neither the function nor the kind of test, nor the place in the pipeline, has a say"""
        for more in (dict(function="parse_ipv4number"), dict(function="x"), dict(hook="VectorizerStart"), dict(params={"class": "range"}), dict(params={"class": "high"}), dict(function_loops=1), dict(depth=2)):
            self.assertIn("short_runs", said(scan(idle=10, **more)), more)

    def test_a_loop_that_no_byte_ends(self):
        """There the search runs over all of its input, and how long that is has nothing to do with the set"""
        self.assertEqual(said(scan(idle=10, data_dependent_exit=False)), {})
        self.assertEqual(said(scan(idle=None, data_dependent_exit=False)), {})

    def test_a_profile_can_speak_for_it(self):
        runs = lambda turns, **more: scan(idle=10, header_freq_milli=1000 * turns, backedge_ppm=round(1e6 - 1e6 / turns), **{"has_pgo": True, **more})  # noqa: E731
        need = 8 + arbiter.needed_turns(scan().cost)
        self.assertEqual(need, 40)
        self.assertEqual(said(runs(400)), {})
        self.assertEqual(said(runs(need)), {})
        self.assertEqual(said(runs(5)), {"short_runs": "10 bytes are skipped, 64 needed, or runs of 40 turns, and a profile has seen 5"})
        self.assertIn("short_runs", said(runs(400, has_pgo=False)))  # a guess of LLVM is no reason for anything
        self.assertIsNone(arbiter.turns_measured(scan(has_pgo=True).loop))

    def test_not_under_another_name_either(self):
        """`seq_subset_scan` takes ten bytes, since its loops go on behind another one. If there is a `seq_scan` as well, this one does not"""
        self.assertEqual([d.verdict for d in decided(subset())], [ACCEPTED])
        for cs in ((scan(idle=10), subset()), (subset(), scan(idle=10))):
            out = {d.candidate.kind: d for d in decided(*cs)}
            self.assertEqual({k: d.verdict for k, d in out.items()}, {"scan": REJECTED, "subset_scan": REJECTED})
            self.assertIn("any other byte ends this loop", out["subset_scan"].reason)
        self.assertEqual([d.verdict for d in decided(scan(idle=10), subset(header=9))], [REJECTED, ACCEPTED])   # another loop
        self.assertEqual([d.verdict for d in decided(scan(idle=10), subset(idle=128))], [REJECTED, ACCEPTED])   # it skips more than that one
        self.assertEqual([d.verdict for d in decided(scan(idle=128), subset())], [ACCEPTED, LOST])

    def test_a_loop_in_a_corner_of_its_function(self):
        """All but one byte are skipped, but the kernel is in line, and one call in a hundred gets to the loop. The numbers are those of `encode_basic_field` in nanopb"""
        inline = dict(scalar_uops_per_turn=4.5, kernel_uops_per_turn=0.3125, entry_overhead_uops=17, outlined=False, inline_bytes=348, helper_bytes=0, code_size_bytes=348)
        string = lambda header, **more: scan(idle=255, cost={**inline, **more.pop("cost", {})}, function_loops=1, header_freq_milli=header, backedge_ppm=938477, **more)  # noqa: E731
        self.assertEqual(said(string(169)), {"breakeven": "1000 calls of the function get to this loop 10 times, and its vector code in line costs every call 1 uop"})
        self.assertEqual(said(string(2540)), {})  # one in six, as in `get_raw` of elf
        self.assertEqual(said(string(20000)), {})
        self.assertEqual(said(string(169, cost=dict(outlined=True, inline_bytes=240, helper_bytes=132))), {})  # a function of its own does not trouble the others
        nobody = scan(idle=255, cost=inline, function_loops=1)
        self.assertIsNone(nobody.loop.header_freq_milli)
        self.assertEqual(said(nobody), {})  # and what nobody knows is no reason
        for turns in (2, 11, 16, 32, 1000):  # nor is LLVM's guess of how long a run is
            often = lambda entries: scan(idle=255, cost=inline, function_loops=1, header_freq_milli=entries * turns, backedge_ppm=round(1e6 - 1e6 / turns))  # noqa: E731, B023
            self.assertEqual([bool(said(often(n))) for n in (10, 50, 70, 156, 1000)], [True, True, False, False, False], turns)

    def plan_of(self, d, *entries):
        from pare_opt_x86 import kernels
        kernels.write_plan(d / "x86.json", entries)
        return d / "x86.json"

    def test_adapters_count_the_bytes(self):
        """What the tables of a kernel let through is counted, whatever the class. The same number as in the evidence, which only people read"""
        from pare_opt_x86 import byte_class
        entry = lambda name, tables, header, peel=8: dict(base.Adapters.SCAN, **{"class": name}, tables=tables, header=header, peel=peel)  # noqa: E731
        low = [r.hex() for r in byte_class.rows("low", set(range(256)) - set(b"\n\r"))]  # stops at \n and \r (4 tables per byte_class.TABLES["low"])
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            got = adapters.from_x86(self.plan_of(d, entry("eq1", "22" * 16, 1), entry("eq2", "22" * 16 + "," + "5c" * 16, 2), entry("range", "30" * 16 + "," + "09" * 16, 3), entry("sign", "", 4, 0), entry("low", ",".join(low), 5)))
            self.assertEqual({c.header_block: c.loop.idle_bytes for c in got}, {1: 255, 2: 254, 3: 10, 4: 128, 5: 254})
            self.assertEqual({c.header_block: d.verdict for c, d in zip(got, decided(*got))}, {1: ACCEPTED, 2: ACCEPTED, 3: REJECTED, 4: ACCEPTED, 5: ACCEPTED})
            for cls, bad in (("range", ""), ("range", "2"), ("range", "zz" * 16), ("eq1", ""), ("eq1", "22"), ("low", ",".join(low[:2]))):
                (c,) = adapters.from_x86(self.plan_of(d, entry(cls, bad, 3)))
                self.assertIsNone(c.loop.idle_bytes)
                self.assertEqual(said(c), {"short_runs": "an unknown number of bytes are skipped, 64 needed"})


class Crowds(unittest.TestCase):
    def machine(self, n=24, function="run", **more):
        """A state machine: `n` small loops, each fine by itself, and one twice as hot as the one before"""
        return [scan(function, 10 + i, function_loops=n + 5, header_freq_milli=2 << i, backedge_ppm=938477, **more) for i in range(n)]

    def kept(self, *cs):
        return sorted(d.candidate.header_block for d in decided(*cs) if d.verdict == ACCEPTED)

    def test_two_dozen_scans(self):
        cs = self.machine()
        for c in cs:
            self.assertEqual(said(c), {})  # nothing is wrong with any of them alone
        out = decided(*cs)
        won = [d.candidate for d in out if d.verdict == ACCEPTED]
        self.assertEqual(sorted(c.header_block for c in won), list(range(27, 34)))  # the seven hottest
        self.assertLessEqual(sum(c.cost.inline_bytes for c in won), arbiter.SCANS_MAX)
        self.assertGreater(sum(c.cost.inline_bytes for c in won) + 216, arbiter.SCANS_MAX)
        self.assertEqual({d.verdict for d in out}, {ACCEPTED, REJECTED})
        self.assertIn("function_size: 24 scans of this function would leave 5184 bytes in line, 1620 at most", next(d.reason for d in out if d.verdict == REJECTED))
        self.assertEqual(arbiter.SCANS_MAX, arbiter.COPIES_MAX)

    def test_order_does_not_matter(self):
        tied = [scan("tied", 10 + i, function_loops=15) for i in range(12)]
        cs, rng = [*self.machine(), *self.machine(9, "g"), *tied, cand("edge", "h", 3)], random.Random(5)
        want = {d.candidate.label: d.verdict for d in decided(*cs)}
        for _ in range(20):
            rng.shuffle(cs)
            self.assertEqual({d.candidate.label: d.verdict for d in decided(*cs)}, want)

    def test_each_function_has_its_own(self):
        self.assertEqual(len(self.kept(*self.machine(7, "a"), *self.machine(7, "b"), *self.machine(7, "a", hook="VectorizerStart"))), 21)

    def test_what_real_functions_have_stays(self):
        """Four scans of 312 bytes, as in a JSON writer, are the most that open code has behind the gates"""
        cs = [scan("write_json", i, cost=dict(scalar_uops_per_turn=6, inline_bytes=312, code_size_bytes=312), function_loops=10) for i in range(4)]
        self.assertEqual(self.kept(*cs), [0, 1, 2, 3])

    def test_nobody_knows_how_often(self):
        """Then the score decides, also if it is only unknown for one of them"""
        cs = [dataclasses.replace(c, cost=dataclasses.replace(c.cost, kernel_uops_per_turn=2.0 - i / 20)) for i, c in enumerate(self.machine(12))]
        for some in ([dataclasses.replace(c, loop=dataclasses.replace(c.loop, header_freq_milli=None)) for c in cs], [dataclasses.replace(cs[0], loop=dataclasses.replace(cs[0].loop, header_freq_milli=None)), *cs[1:]]):
            self.assertEqual(self.kept(*some), list(range(15, 22)))

    def test_a_large_one_does_not_block_the_small_ones(self):
        big = scan("run", 99, cost=dict(scalar_uops_per_turn=30, inline_bytes=1500, code_size_bytes=1500), header_freq_milli=10, backedge_ppm=938477, function_loops=9)
        self.assertEqual(self.kept(big), [99])
        alone = scan("run", 99, cost=dict(inline_bytes=1700, code_size_bytes=1700, outlined=False, helper_bytes=0), function_loops=1, header_freq_milli=10**6, backedge_ppm=938477)
        self.assertEqual(self.kept(alone), [99])  # the only loop of its function is no crowd
        self.assertEqual(self.kept(big, *self.machine(8)), list(range(11, 18)))  # it saves less than the hottest, and what is left after those is too little for it
        hot = dataclasses.replace(big, loop=dataclasses.replace(big.loop, header_freq_milli=10**6))
        self.assertEqual(self.kept(hot, *self.machine(8)), [99])  # 120 bytes are left, and none is as small as that

    def test_the_loop_is_free_again(self):
        """Whoever lost to a scan that has to go gets the loop, and so does what stands inside of it"""
        cs = self.machine(9)  # 10 and 11 have to go
        block = lambda header, **loop: cand("lanes", "run", header, cost=dict(kernel_uops_per_turn=3.0, outlined=True, inline_bytes=24, helper_bytes=300), loop={"function_loops": 9, **loop})  # noqa: E731
        out = {(d.candidate.kind, d.candidate.header_block): d.verdict for d in decided(*cs, block(10), block(18), block(50, parents=(10,)), block(51, parents=(18,)))}
        self.assertEqual((out["scan", 10], out["scan", 11], out["scan", 12]), (REJECTED, REJECTED, ACCEPTED))
        self.assertEqual((out["lanes", 10], out["lanes", 18]), (ACCEPTED, LOST))
        self.assertEqual(out["lanes", 51], "superseded_by_outer")
        self.assertEqual(self.kept(*self.machine(9), block(50, parents=(11,)))[-1], 50)

    def test_what_is_not_a_scan_has_other_rules(self):
        runs = [cand("state_skip", "run", 10 + i, cost=dict(COST, has_runtime_backoff=True), loop=dict(data_dependent_exit=True, function_loops=30, idle_bytes=250)) for i in range(12)]
        self.assertEqual(len(self.kept(*runs)), 12)
        self.assertEqual(len(self.kept(*runs, *[scan("run", 40 + i) for i in range(12)])), 12 + 7)


# -- planners that break down ------------------------------------------------------------------------------------------------------------

MISTAKES = [TypeError("reach() takes 2 positional arguments but 3 were given"), AttributeError("x"), NameError("x"), SyntaxError("x"), ImportError("x"), UnboundLocalError("x"), KeyError("x"), AssertionError("x")]


def wrong_call(job):
    """The original accident: a proof is called with the wrong number of arguments, in a worker process"""
    return (lambda a: a)(job, job)


def raises(e):
    def work(*_, **__):
        raise e
    return work


class Loud(unittest.TestCase):
    def setUp(self):
        self.d = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        (self.d / "contracts").mkdir(), (self.d / "survey").mkdir()
        self.enterContext(mock.patch.dict(os.environ, {"EVIS_ENGINES": "", "EVIS_STRICT": ""}))
        self.good = {"lanes": cand("lanes", "a"), "kernels": cand("scan", "b"), "parsers": cand("state_skip", "c"), "stage1": cand("edge", "d"), "walked": cand("lanes", "e")}

    @contextlib.contextmanager
    def planners(self, **parts):
        """The real engines with other planners in them. Those that are not named find nothing"""
        from evis_opt import hints, seq, vec
        with contextlib.ExitStack() as patches:
            for engine, name in ((vec, "evis_opt.vec"), (seq, "evis_opt.seq"), (hints, "evis_opt.hints")):
                for part, left in driver.PARTS[name].items():
                    if part in ("later",) and part not in parts:
                        continue  # the real one, which asks `surveyed_by` and `walked`
                    quiet = (lambda *a, left=left, **k: a[left]) if left is not None else (lambda *a, **k: [])
                    patches.enter_context(mock.patch.object(engine, part, parts.get(part, quiet)))
            patches.enter_context(mock.patch.object(hints, "candidates", lambda c, s, w=1: [*hints.stage1(None, s, {}, w), *hints.anti_slp(None, {})]))
            yield

    def ask(self, broken, **parts):
        with self.planners(**parts):
            return driver.candidates(self.d / "contracts", self.d / "survey", 1, broken)

    def found(self, *names):
        return {k: (lambda *a, c=self.good[k], **_: [c]) for k in names}

    def test_every_planner_has_a_name_here(self):
        """What an engine calls to get candidates is in PARTS. A planner that is not would take its engine with it"""
        import ast
        import importlib
        for name, parts in driver.PARTS.items():
            tree = ast.parse(Path(importlib.import_module(name).__file__).read_text())
            body = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "candidates")
            local = {f.name for f in tree.body if isinstance(f, ast.FunctionDef)}
            called = {c.func.id for c in ast.walk(body) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)} & local
            self.assertLessEqual(called, set(parts), name)
            self.assertLessEqual(set(parts), local, name)

    def test_the_others_keep_what_they_have(self):
        for e in MISTAKES:
            with self.subTest(type(e).__name__):
                broken = []
                out = self.ask(broken, parsers=raises(e), **self.found("lanes", "kernels", "stage1"))
                self.assertEqual([c.function for c in out], ["a", "b", "d"])
                (x,) = broken
                self.assertEqual((x["diagnostic"], x["planner"], x["mistake"], x["error"]), ("planner_error", "evis_opt.seq.parsers", True, type(e).__name__))
                self.assertRegex(x["where"], r"^tools/test_evis_c5b_fixes.py:\d+ in work$")
                self.assertIn("Traceback", x["traceback"])

    def test_wave_g_planners_one_by_one(self):
        """coldexit, dynout and walker come through one function, behind the planner of the engine. What was found before them stays"""
        from evis_opt import vec
        self.enterContext(mock.patch.object(vec, "moving", lambda: {"copy"}))  # whatever is switched on by default
        for family in ("coldexit", "dynout"):
            def surveyed_by(ctx, survey, name, *_, **__):
                if name == family:  # noqa: B023
                    raise TypeError("the accident")
                return []
            broken = []
            out = self.ask(broken, surveyed_by=surveyed_by, **self.found("lanes", "kernels"))
            self.assertEqual(([c.function for c in out], [x["planner"] for x in broken]), (["a", "b"], [f"evis_opt.vec.surveyed_by({family})"]))
        for part in ("walked", "later"):
            broken = []
            out = self.ask(broken, **{part: raises(NameError("x"))}, **self.found("lanes", "kernels"))
            self.assertEqual(([c.function for c in out], [x["planner"] for x in broken]), (["a", "b"], [f"evis_opt.vec.{part}"]))

    def test_a_whole_engine(self):
        """It is gone, or cannot even be loaded. It used to be left out without a word"""
        for name, left in (("evis_opt.hints", ["a", "b"]), ("evis_opt.seq", ["a", "d"])):
            broken = []
            with self.planners(**self.found("lanes", "kernels", "stage1")):
                real = driver.importlib.import_module
                with mock.patch.object(driver.importlib, "import_module", lambda x: raises(ModuleNotFoundError(f"No module named {x!r}"))() if x == name else real(x)):  # noqa: B023
                    out = driver.candidates(self.d / "contracts", self.d / "survey", 1, broken)
                    self.assertEqual(([c.function for c in out], [(x["planner"], x["error"]) for x in broken]), (left, [(name, "ModuleNotFoundError")]))
                    self.assertRaises(ModuleNotFoundError, driver.candidates, self.d / "contracts", self.d / "survey")
                    with mock.patch.dict(os.environ, {"EVIS_ENGINES": "vec"}):  # and nobody misses one that was not asked for
                        self.assertEqual([c.function for c in driver.candidates(self.d / "contracts", self.d / "survey")], ["a"])

    def test_strict(self):
        """The very exception, with the name of the planner"""
        for e in MISTAKES:
            with self.assertRaises(type(e)) as got:
                self.ask(None, parsers=raises(e), **self.found("lanes"))
            self.assertIs(got.exception, e)
            self.assertEqual(e.planner, "evis_opt.seq.parsers")
            self.assertEqual(len([n for n in e.__notes__ if "the planner evis_opt.seq.parsers broke down" in n]), 1)  # once, not for each frame that it goes through

    def test_the_engine_is_as_before(self):
        from evis_opt import seq, vec
        with self.planners(parsers=raises(TypeError("x"))):
            before = seq.parsers, vec.lanes, vec.walked
            driver.candidates(self.d / "contracts", self.d / "survey", 1, [])
            self.assertRaises(TypeError, driver.candidates, self.d / "contracts", self.d / "survey")
            self.assertEqual((seq.parsers, vec.lanes, vec.walked), before)

    def test_an_answer_is_no_mistake(self):
        """A planner that says no with a reason is heard as before: the file stays as it is, and nothing is called a mistake"""
        for e in (SystemExit("a survey of another plugin"), plan_schema.PlanError("x"), adapters.AdapterError("x"), driver.Failed("x"), driver.Unavailable("x")):
            broken = []
            with self.assertRaises(type(e)):
                self.ask(broken, parsers=raises(e), **self.found("lanes"))
            self.assertEqual(broken, [])
            self.assertFalse(driver.broke_down(e))

    def test_a_mistake_in_a_worker_process(self):
        """What the accident looked like: the worker dies three times, and only a SystemExit is left of the TypeError"""
        from pare_contract import census
        text = io.StringIO()

        def surveyed_by(ctx, survey, family, *_, **__):
            return list(census.in_processes(wrong_call, ["job"], 1)) if family == "coldexit" else []
        broken = []
        with contextlib.redirect_stdout(text):
            out = self.ask(broken, surveyed_by=surveyed_by, **self.found("lanes", "kernels"))
        self.assertEqual([c.function for c in out], ["a", "b"])
        (x,) = broken
        self.assertEqual((x["planner"], x["mistake"], x["error"]), ("evis_opt.vec.surveyed_by(coldexit)", True, "worker"))
        self.assertIn("crashed 3 times", x["says"])
        with contextlib.redirect_stdout(text), self.assertRaisesRegex(driver.Broken, "crashed 3 times") as got:
            self.ask(None, surveyed_by=surveyed_by)
        self.assertEqual(got.exception.planner, "evis_opt.vec.surveyed_by(coldexit)")
        # An old death is not the reason for whatever is said later, and the same words without a death are none either
        self.assertIsNone(driver.worker_died(SystemExit("no kernel"), 0))
        self.assertIsNone(driver.worker_died(SystemExit(str(got.exception.__context__)), len(census.CRASHES)))
        self.assertIsNotNone(driver.worker_died(SystemExit(f"{census.HARD}: no answer for 1 of 2 jobs")))

    def backend(self):
        (self.d / "e/gen").mkdir(parents=True, exist_ok=True)
        (self.d / "e/libevis.so").write_bytes(b"")
        (self.d / "e/gen/evis_digests.cpp").write_text(f'const char *evisVecSourceKey() {{\n  return "{base.VEC}";\n}}\nconst char *evisSeqKernelDigest() {{ return "{base.SEQ}"; }}\n')
        self.enterContext(mock.patch.dict(os.environ, {"EVIS_PLUGIN": str(self.d / "e/libevis.so")}))
        back = driver.Libevis()
        back.crate = "pco"
        return back

    def test_what_is_written_down(self):
        back, err = self.backend(), io.StringIO()
        with contextlib.redirect_stderr(err), self.planners(prefixes=raises(TypeError("two\nlines")), **self.found("lanes")):
            for _ in range(2):  # evis-cc asks twice for one file
                self.assertEqual([c.function for c in back.candidates(self.d)], ["a"])
        text = err.getvalue()
        self.assertEqual({x[:12] for x in text.splitlines()}, {"[evis ERROR]"})
        self.assertEqual(text.count("planner_error: evis_opt.seq.prefixes broke down in pco"), 1)
        self.assertIn("EVIS_STRICT=1 makes this an error", text)
        (line,) = [x.removeprefix("[evis ERROR] ") for x in text.splitlines() if x.startswith("[evis ERROR] {")]
        (kept,) = json.loads((self.d / "planner_errors.json").read_text())
        self.assertIn("Traceback", kept.pop("traceback"))
        self.assertEqual(json.loads(line), kept)
        self.assertEqual((kept["diagnostic"], kept["crate"], kept["planner"], kept["error"], kept["says"]), ("planner_error", "pco", "evis_opt.seq.prefixes", "TypeError", "two\nlines"))
        (self.d / "a.rlib").write_bytes(base.elf())
        self.assertEqual(driver.write_lock(self.d / "a.rlib", back, None, [])["planner_errors"], [kept])  # also in what is shipped
        with mock.patch.dict(os.environ, {"EVIS_STRICT": "1"}), self.planners(prefixes=raises(TypeError("x")), **self.found("lanes")):
            self.assertRaises(TypeError, back.candidates, self.d)

    def test_a_file_without_mistakes_says_nothing(self):
        back, err = self.backend(), io.StringIO()
        with contextlib.redirect_stderr(err), self.planners(**self.found("lanes")):
            self.assertEqual([c.function for c in back.candidates(self.d)], ["a"])
        self.assertEqual((err.getvalue(), (self.d / "planner_errors.json").exists()), ("", False))
        (self.d / "a.rlib").write_bytes(base.elf())
        self.assertNotIn("planner_errors", driver.write_lock(self.d / "a.rlib", back, None, []))

    def test_plan_py(self):
        """It always fails, whatever EVIS_STRICT says: a plan that lacks what one planner would have found looks like any other"""
        self.backend()
        args = [str(self.d / "contracts"), str(self.d / "survey"), str(self.d / "plan.json")]
        for strict in ("", "0", "1"):
            err = io.StringIO()
            with mock.patch.dict(os.environ, {"EVIS_STRICT": strict}), contextlib.redirect_stderr(err), self.planners(subsets=raises(TypeError("x")), **self.found("lanes")), self.assertRaises(TypeError):
                plan.main(args)
            self.assertIn("[evis ERROR] planner_error: evis_opt.seq.subsets broke down", err.getvalue())
            self.assertIn("There is no plan.", err.getvalue())
            self.assertFalse((self.d / "plan.json").exists())
        with contextlib.redirect_stdout(io.StringIO()), self.planners(**self.found("lanes")):
            self.assertEqual(plan.main(args), 0)
        self.assertTrue((self.d / "plan.json").exists())

    def test_evis_cc_cannot_hide_it(self):
        """cc.py catches everything in one place and says one line. `say` puts the banner in front of it"""
        self.assertIn("say(", Path(cc.__file__).read_text())
        for e, loud in ((TypeError("x"), True), (SystemExit("no kernel"), False), (driver.Failed("x"), False)):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                try:
                    raise e
                except (Exception, SystemExit) as x:  # noqa: BLE001
                    driver.say(f"a.c: unchanged. {type(x).__name__}: {x}")
            self.assertEqual("[evis ERROR]" in err.getvalue(), loud)
            self.assertTrue(err.getvalue().endswith(f"evis: a.c: unchanged. {type(e).__name__}: {e}\n"))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            driver.say("nothing is wrong")
        self.assertEqual(err.getvalue(), "evis: nothing is wrong\n")


# -- the byte that adds nothing ------------------------------------------------------------------------------------------------------------

# Loops in which one byte, 0x80, leaves everything but the counters as it is, for a reason that only shows once the byte is put in: seven zero bits, moved by an unknown distance.
LOOPS = r"""
use std::slice::from_raw_parts as of;
#[no_mangle] #[inline(never)] pub unsafe extern "C" fn by_shl(p: *const u8, n: usize, k: u64, at: &mut usize) -> u64 {
    let (x, mut v, mut s, mut i) = (of(p, n), k, 0u32, 0usize);
    while i < x.len() { let b = x[i]; i += 1; v |= ((b & 127) as u64).wrapping_shl(s); if b < 128 { break } s = s.wrapping_add(7); }
    *at = i; v
}
#[no_mangle] #[inline(never)] pub unsafe extern "C" fn by_lshr(p: *const u8, n: usize, k: u64, at: &mut usize) -> u64 {
    let (x, mut v, mut s, mut i) = (of(p, n), k, 0u32, 0usize);
    while i < x.len() { let b = x[i]; i += 1; v ^= (((b & 127) as u64) << 57).wrapping_shr(s); if b < 128 { break } s = s.wrapping_add(7); }
    *at = i; v
}
#[no_mangle] #[inline(never)] pub unsafe extern "C" fn by_mul(p: *const u8, n: usize, k: u64, at: &mut usize) -> u64 {
    let (x, mut v, mut s, mut i) = (of(p, n), k, 0u64, 0usize);
    while i < x.len() { let b = x[i]; i += 1; v = v.wrapping_add(((b & 127) as u64).wrapping_mul(s ^ k)); if b < 128 { break } s = s.wrapping_add(7); }
    *at = i; v
}
#[no_mangle] #[inline(never)] pub unsafe extern "C" fn by_and(p: *const u8, n: usize, k: u64, at: &mut usize) -> u64 {
    let (x, mut v, mut s, mut i) = (of(p, n), k, 0u64, 0usize);
    while i < x.len() { let b = x[i]; i += 1; v = v.wrapping_add((b & 127) as u64 & (s ^ k)); if b < 128 { break } s = s.wrapping_add(7); }
    *at = i; v
}
"""
NAMES = ("by_shl", "by_lshr", "by_mul", "by_and")
FLAGS = ["--edition=2021", "--crate-type=cdylib", "--crate-name=c5b", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ccodegen-units=1", "--cap-lints=allow"]


def run(cmd, env=None):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_")) and k != "RUSTFLAGS"}
    r = subprocess.run([str(x) for x in cmd], env={**clean, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=900)
    if r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:400]}\n{r.stderr[-3000:]}")
    return r


@once
def library():
    from evis_test_plugin import evis  # raises if the build has a warning
    return evis()


@once
def looked():
    """(folder, the candidates of the sequential engine for these loops)"""
    from evis_opt import seq
    so = library()
    WORK.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(dir=WORK))
    (d / "in.rs").write_text(LOOPS)
    run(["rustc", *FLAGS, d / "in.rs", "-o", d / "plain.so"])
    (d / "contracts").mkdir(), (d / "survey").mkdir()
    back = driver.Libevis()
    run(["rustc", *FLAGS, *back.flags, d / "in.rs", "-o", d / "looked.so"], {k: v for k, v in back.survey_env(d).items()})
    assert back.so == so
    return d, [c for c in seq.candidates(d / "contracts", d / "survey") if c.plan_kind == "seq_scan"]


def lowered(name, cs):
    """The library with these candidates in it, whatever the arbiter thinks of them, and what the plugin says about each. `min`: from 16 turns on"""
    d, back = looked()[0], driver.Libevis()
    result = ArbiterResult(tuple(ArbiterDecision(c, ACCEPTED, "for a test", score=1.0, min_turns=c.cost.min_turns) for c in cs))
    arbiter.write(d / f"{name}.json", result, *back.digests())
    run(["rustc", *FLAGS, *back.flags, d / "in.rs", "-o", d / f"{name}.so"], {"EVIS_PLAN": d / f"{name}.json", "EVIS_LOG": d / f"{name}.log"})
    return d / f"{name}.so", {x["function"]: x for x in map(json.loads, (d / f"{name}.log").read_text().splitlines()) if x.get("kind") == "seq_scan"}


@once
def forced():
    return lowered("forced", looked()[1])


class Byte128(unittest.TestCase):
    def test_the_planner_has_them(self):
        """One candidate for each loop, that skips 0x80 and nothing else. It is right: the plugin was the one that did not see it"""
        got = {c.function: c for c in looked()[1]}
        self.assertEqual(sorted(got), sorted(NAMES))
        for name, c in got.items():
            self.assertEqual((c.loop.idle_bytes, c.evidence["idle"]), (1, "80"), name)

    def test_the_plugin_follows(self):
        """It used to say: byte 128 changes a value that is not a counter"""
        self.assertEqual({n: (x["action"], x.get("why", "")) for n, x in forced()[1].items()}, {n: ("lowered", "") for n in NAMES})

    def test_same_results(self):
        d = looked()[0]
        libs = [ctypes.CDLL(str(x)) for x in (d / "plain.so", forced()[0])]
        page = mmap.PAGESIZE
        room = mmap.mmap(-1, 3 * page)
        start = ctypes.addressof(ctypes.c_char.from_buffer(room))
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.assertEqual(libc.mprotect(start + 2 * page, page, 0), 0)  # who reads behind the last byte dies
        rng, long = random.Random(7), 0
        for name in NAMES:
            fs = [getattr(x, name) for x in libs]
            for f in fs:
                f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_void_p]
            for n in [*range(100), 127, 128, 129, 500, 4000]:
                for kind in range(5):
                    x = bytearray(b"\x80" * n)
                    if n and kind:  # one byte that ends it or changes the value, or many of them
                        for _ in range((0, 1, 1, 3, n)[kind]):
                            x[rng.randrange(n)] = rng.choice((0, 1, 0x7F, 0x81, 0xFF, 0x80, rng.randrange(256)))
                    at, k, got = start + 2 * page - n, rng.getrandbits(64), []
                    ctypes.memmove(at, bytes(x), n)
                    for f in fs:
                        end = ctypes.c_size_t(77)
                        got.append((f(at, n, k, ctypes.byref(end)), end.value))
                    self.assertEqual(got[0], got[1], (name, n, kind))
                    long += got[0][1] >= 48  # these went through the kernel
        self.assertGreater(long, 200)

    def test_a_byte_that_changes_something_is_still_refused(self):
        """The same loops with a kernel that skips 0x81 or 0 as well. A plan that says so is wrong, and the plugin has to see it by itself"""
        for more, first in ((("80", "01"), "129"), (("7f", "01"), "127")):
            cs = [dataclasses.replace(c, params={**c.params, "class": "range", "tables": ",".join(x * 16 for x in more)}) for c in looked()[1]]
            out = lowered(f"wrong{first}", cs)[1]
            for name in NAMES:
                self.assertEqual((name, out[name]["action"]), (name, "skipped"))
                self.assertRegex(out[name]["why"], rf"byte {first}\b")

    def test_nobody_gets_them(self):
        """They are right, and not worth it: a run of 0x80 is as long as a number, ten bytes at most"""
        out = decided(*looked()[1])
        self.assertEqual({d.verdict for d in out}, {REJECTED})
        for d in out:
            self.assertIn("1 bytes are skipped, 64 needed", d.reason)

    def test_one_symbol(self):
        out = run(["nm", "-D", "--defined-only", library()]).stdout
        self.assertEqual([x.split()[-1].split("@")[0] for x in out.splitlines()], ["llvmGetPassPluginInfo"])


if __name__ == "__main__":
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE: a crash must not write a core file, that blocks WSL
    unittest.main()
