#!/usr/bin/env python3
"""One function that runs out of time does not cost the answers about all others: tools/evis_opt/hints.py, `remembered` and pare_opt_hints/planner.py.

    python3 -B tools/test_evis_p10a_hints_cache.py [Class.test ...]

`Planner` lets the real planner run out of time, in this process and in workers. `Kept` goes through hints.candidates with the real planner and the real
cache; only what a worker finds out about one region is made up, since the proofs have tests of their own. No compiler runs.
"""
import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import test_evis_e2_adapters as e2  # noqa: E402
from evis_bench import dev84_cache as dc  # noqa: E402
from evis_opt import _context, hints  # noqa: E402
from pare_contract import census, schema  # noqa: E402
from pare_opt_hints import planner  # noqa: E402

BLOCKS = [dict(ops=["br"], loop=-1, to=[1], bits=[])] + [dict(ops=["icmp", "br"], loop=1, tests=f"test {i}", to=[1, 2], bits=[]) for i in range(1, 9)]


def record(function, fingerprint, module="m"):
    return dict(schema=planner.RECORD, module=module, function=function, fingerprint=fingerprint, hook=e2.EARLY, blocks=BLOCKS, loops=[])


def loop(function, header, module, step=1):
    """A whole contract that the real planner takes: `do i += step while i < n`"""
    nodes = [e2.leaf("phi", 64, 0), e2.const(64, 0), e2.const(64, step), e2.leaf("livein", 64, 0), e2.node("add", 64, 0, 2), e2.node("ult", 1, 4, 3), e2.node("uge", 1, 4, 3)]
    c = e2.region(function, header, nodes, [{"node": 0, "init": 1, "next": 4, "noundef": True, "affine": {"start": 1, "step": 2}}], module=module,
                  accounting={"instructions": 4, "roles": [["phi", "phi", 0], ["add", "term", 4], ["icmp", "term", 5], ["br", "exit"]]},
                  exits=[{"cond": 6, "ord": 0, "target_kind": "normal", "from_block": header, "to_block": 2, "live_outs": []}],
                  live_ins=[{"w": 64, "ptr": False, "nonnull": False, "noundef": True, "dominates_header": True, "node": None, "def": None}],
                  trip={"trip_kind": "transition_only", "trip_bounded": False, "exact": None, "symbolic_max": None, "constant_max": None, "counted_exits": []})
    c["body"]["backedge"] = 5
    c["metadata"].update(instructions=4, blocks=1)
    return schema.validate(c)


def hint(function, header):
    return dict(kind="edge", block=header, to=2, tests=f"test {header}", loop=dict(header=header, depth=1), requires=[], panic=True, region=f"{function}#L{header}", contract="x", claims=[], solver_goals=1, rewritten=0)


class Case(e2.Case):
    """`found`: a hint. `clean`: nothing to find. `slow`: loop 1 has a hint and loop 5 needs too long."""
    LOOPS = (("found", 1), ("clean", 1), ("slow", 1), ("slow", 5))

    def setUp(self):
        super().setUp()
        self.asked, self.late = self.d / "asked", {("slow", 5)}
        self.addCleanup(_context.LATE.clear)
        self.build("a")

    def build(self, name, loops=LOOPS, modules=("m",), **changed):
        """Contracts and records of one build. Another name gives other fingerprints for the same loops. `changed`: {function: step}"""
        self.contracts, self.survey = self.d / name / "contracts", self.d / name / "survey"
        self.write(*[loop(f, h, m, changed.get(f, 1)) for m in modules for f, h in loops])
        e2.write_lines(self.survey / "hints/record-1-a.jsonl", [record(f, dc.digest(name, f), m) for m in modules for f in sorted({f for f, _ in loops})])
        return self

    def region(self, job):
        """In place of planner.one_region. Workers are forks, so a file says who was asked."""
        m = job[0]["metadata"]
        with self.asked.open("a") as f:
            f.write(f"{m['module']} {m['function']} {m['header_block']}\n")
        late = (m["function"], m["header_block"]) in self.late or (m["module"], m["function"], m["header_block"]) in self.late
        return m["module"], m["function"], [hint(m["function"], m["header_block"])] if not late and m["function"] != "clean" else [], {"out of time": late}, 0.1

    def ask(self, **env):
        """({function: blocks with a hint}, the loops that were looked at)"""
        self.asked.unlink(missing_ok=True)
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "", **env}), mock.patch.object(planner, "one_region", self.region), \
                mock.patch.object(_context.PlanContext, "functions", lambda ctx, family: {c["metadata"]["function"] for c in ctx.regions}):
            got = {}
            for c in hints.candidates(self.contracts, self.survey, 2):
                got.setdefault(c.function, set()).add(c.header_block)
                self.assertEqual(c.ir_fingerprint, dc.digest(self.contracts.parent.name, c.function), "the fingerprint of this build")
            return got, sorted((f, int(h)) for _, f, h in map(str.split, self.asked.read_text().splitlines() if self.asked.exists() else []))

    def kept(self, root=None):
        """What lies in the cache for good, or in `root`: the names of the functions"""
        out = []
        for f in (root or self.d / "cache").glob("artifacts/evis-opt-hints/*/*.json"):
            out.append(json.loads(json.loads(json.loads(f.read_text())["body"])["question"])[1][1])
        return sorted(out)


class Kept(Case):
    def test_two_that_finish_and_one_that_does_not(self):
        everything = {"found": {1}, "slow": {1}}
        self.assertEqual(self.ask(), (everything, sorted(self.LOOPS)))
        self.assertEqual(self.kept(), ["clean", "found"], "with hints and without, and not the one that lacks something")
        for _ in range(2):
            self.assertEqual(self.ask(), (everything, [("slow", 1), ("slow", 5)]), "only that one again, and with all of its loops")
        self.late.clear()  # a quiet machine
        self.assertEqual(self.ask(), ({"found": {1}, "slow": {1, 5}}, [("slow", 1), ("slow", 5)]), "nothing is left of the half answer")
        self.assertEqual(self.kept(), ["clean", "found", "slow"])
        start = time.monotonic()
        self.assertEqual(self.ask(), ({"found": {1}, "slow": {1, 5}}, []))
        self.assertLess(time.monotonic() - start, 0.1)

    def test_whichever_loop_it_is(self):
        """The other one may be done before or after it."""
        for at in (1, 5):
            with self.subTest(at):
                self.build(f"loop {at}", slow=100 + at)
                self.late = {("slow", at)}
                self.assertEqual(self.ask()[0]["slow"], {6 - at})
                self.assertNotIn("slow", self.kept())

    def test_nothing_found_in_time_is_no_answer(self):
        """No hint from a function that was cut off is not the same as no hint."""
        self.late = {("slow", 1), ("slow", 5), ("clean", 1)}
        self.assertEqual(self.ask()[0], {"found": {1}})
        self.assertEqual(self.kept(), ["found"])
        self.late.clear()
        self.assertEqual(self.ask(), ({"found": {1}, "slow": {1, 5}}, [("clean", 1), ("slow", 1), ("slow", 5)]))

    def test_the_same_function_in_two_modules(self):
        """The key has the module in it, and the planner is asked by function."""
        self.build("two", modules=("m", "n"))
        self.late = {("m", "slow", 5)}
        self.ask()
        self.assertEqual(self.kept(), ["clean"] * 2 + ["found"] * 2 + ["slow"])
        self.late = {("n", "slow", 5)}  # it is asked again on the way, and its old answer was whole
        self.ask()
        self.assertEqual(self.kept(), ["clean"] * 2 + ["found"] * 2 + ["slow"] * 2)
        self.assertEqual(self.ask()[1], [])

    def test_a_planner_that_does_not_say_which(self):
        """Then it may have been any of them."""
        real = planner.plan

        def silent(*a, **k):
            m = real(*a, **k)
            m["summary"].pop("timed_out", None)
            return m
        with mock.patch.object(planner, "plan", silent):
            self.ask()
            self.assertEqual(self.kept(), [])
            self.late.clear()
            self.ask()
        self.assertEqual(self.kept(), ["clean", "found", "slow"])

    def test_without_a_cache(self):
        for _ in range(2):
            self.assertEqual(self.ask(EVIS_NO_PROOF_CACHE="1"), ({"found": {1}, "slow": {1}}, sorted(self.LOOPS)))
        self.assertFalse((self.d / "cache").exists())


class Chain(Case):
    """dev84.py plans `wall64` and then `count`. Nobody waits twice for the same loop in one run, and the next run asks again."""

    def test_the_other_build_of_the_same_run(self):
        chain = self.d / "chain"
        chain.mkdir()
        half = {"found": {1}, "slow": {1}}
        self.assertEqual(self.ask(EVIS_DEV84_CHAIN=str(chain))[0], half)
        self.assertEqual((self.kept(), self.kept(chain)), (["clean", "found"], ["slow"]), "each answer in one place")
        self.assertFalse(_context.LATE, "`whole` says it")
        self.build("b")
        self.assertEqual(self.ask(EVIS_DEV84_CHAIN=str(chain)), (half, []))
        self.assertEqual(_context.LATE, {"evis-opt-hints"}, "the second plan lacks the same and has to say so")
        self.assertEqual(self.kept(), ["clean", "found"], "and it does not get in through the other build")
        _context.LATE.clear()
        self.assertEqual(self.ask(), (half, [("slow", 1), ("slow", 5)]), "the next run")
        self.assertFalse(_context.LATE)

    def test_an_edit_of_one_function(self):
        """What the arbiter and Dev-84 do all day: one function is another one, and all others are known."""
        self.late.clear()
        self.ask()
        self.build("b", found=77)
        self.assertEqual(self.ask()[1], [("found", 1)])

    def test_the_plan_says_that_somebody_was_late(self):
        """Through the program that dev84.py starts: <plan>.late is there after the first build, after the second one out of the chain, and in the next run,
        and it is not there once everybody has finished."""
        folder, chain = self.d / "tools/evis_opt", self.d / "chain"
        folder.mkdir(parents=True), chain.mkdir()
        (folder / "__init__.py").write_text(f"__path__.append({str(TOOLS / 'evis_opt')!r})\nimport sys\nsys.path.insert(1, {str(TOOLS)!r})\n")
        (folder / "plan.py").write_text("""
import json, os, sys
from unittest import mock
from evis_opt import _context, hints
from pare_opt_hints import planner
import test_evis_p10a_hints_cache as t

def main(argv):
    contracts, survey, out = argv[:3]
    case = t.Case()
    case.asked, case.late = t.Path(out + ".asked"), {("slow", 5)} if os.environ["SLOW"] == "1" else set()
    with mock.patch.object(planner, "one_region", case.region), mock.patch.object(_context.PlanContext, "functions", lambda ctx, family: {c["metadata"]["function"] for c in ctx.regions}):
        got = hints.candidates(contracts, survey, 1)
    t.Path(out).write_text(json.dumps(sorted([c.function, c.header_block] for c in got)))
    return 0
""")

        def plan(name, slow, chain_=""):
            self.build(name)
            out = self.d / f"{name}-{slow}-{bool(chain_)}.json"
            r = subprocess.run([sys.executable, "-B", "-c", dc.WATCHED, self.contracts, self.survey, out], cwd=self.d, capture_output=True, text=True,
                               env={**os.environ, "EVIS_NO_PROOF_CACHE": "", "EVIS_DEV84_CHAIN": str(chain_), "SLOW": str(slow)})
            self.assertEqual(r.returncode, 0, r.stderr)
            asked = Path(f"{out}.asked")
            return Path(f"{out}.late").exists(), len(json.loads(out.read_text())), len(asked.read_text().splitlines()) if asked.exists() else 0
        self.assertEqual(plan("wall64", 1, chain), (True, 2, 4))
        self.assertEqual(plan("count", 1, chain), (True, 2, 0))
        self.assertEqual(plan("wall64", 1), (True, 2, 2))
        self.assertEqual(plan("count", 0), (False, 3, 2))
        self.assertEqual(plan("wall64", 0), (False, 3, 0))


class Remembered(e2.Case):
    """The rule itself, for whoever else has a planner that knows who was late"""
    A, B, C = ("a",), ("b",), ("c",)

    def ask(self, found, **more):
        asked = []

        def work(missing):
            asked.extend(missing)
            return {n: x for n, x in found.items() if n in missing}
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": ""}):
            _context.remembered("test", lambda: "x", [self.A, self.B, self.C], work, **more)
        return asked

    def again(self):
        return self.ask({}, whole=lambda: False)

    def test_only_those_that_were_late(self):
        self.ask({self.A: 1}, whole=lambda: False, late=lambda: {self.C}, cache_missing=True)
        self.assertEqual(self.again(), [self.C])

    def test_what_was_not_found_is_kept_only_if_asked_for(self):
        self.ask({self.A: 1}, whole=lambda: False, late=lambda: {self.C})
        self.assertEqual(self.again(), [self.B, self.C])

    def test_nobody_known(self):
        for late in (None, set, lambda: {("z",)}):  # not told, nobody, and somebody that nobody has asked about
            self.ask({self.A: 1}, whole=lambda: False, late=late, cache_missing=True)
            self.assertEqual(self.again(), [self.A, self.B, self.C])

    def test_late_counts_whatever_whole_says(self):
        self.ask({self.A: 1}, late=lambda: [["a"]], cache_missing=True)
        self.assertEqual(self.again(), [self.A])


class Planner(Case):
    """The clock is real here, and so is all that the planner does with it."""
    BUDGET = 0.3

    class Slow(planner.Proposer):
        def propose_all(self, region):
            m = region.contract["metadata"]
            if (m["function"], m["header_block"]) == ("slow", 5):
                time.sleep(60)
            return []

    def plan(self, workers, **more):
        with mock.patch.object(planner, "Proposer", self.Slow):
            return planner.plan(self.contracts, self.survey / "hints", workers, budget=self.BUDGET, **more)

    def test_it_says_who(self):
        for workers in (0, 2):
            for everywhere in (False, True):  # `looped` writes the summary anew
                with self.subTest(workers=workers, everywhere=everywhere):
                    s = self.plan(workers, everywhere=everywhere)["summary"]
                    self.assertEqual((s["not_used"]["out of time"], s["timed_out"]), (1, [["m", "slow"]]))

    def test_and_nothing_if_nobody_was_late(self):
        m = self.plan(0, only={"found", "clean"})
        self.assertNotIn("timed_out", m["summary"])
        self.assertNotIn("out of time", m["summary"]["not_used"])

    def test_the_manifest_can_be_written(self):
        """All who call `plan` seal what they get, and a set is no JSON."""
        for m in (self.plan(0), self.plan(0, only={"clean"})):
            self.assertEqual(planner.opened(planner.seal(m)), json.loads(planner.seal(m)))

    def test_a_worker_that_was_killed(self):
        """The answer in its place says the same."""
        lost = census.LOST["pare_opt_hints", "planner", "one_region"][1]
        jobs = []

        def killed(fn, some, workers):
            jobs.extend(some)
            return [lost(j, 1.0) if j[0]["metadata"]["header_block"] == 5 else (*lost(j, 1.0)[:3], {}, 1.0) for j in some]
        with mock.patch.object(census, "in_processes", killed):
            s = planner.plan(self.contracts, self.survey / "hints", 2)["summary"]
        self.assertEqual((len(jobs), s["timed_out"]), (4, [["m", "slow"]]))


if __name__ == "__main__":
    unittest.main()
