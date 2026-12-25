#!/usr/bin/env python3
"""Nobody is asked about a function without a loop unless its hints are wanted, and a worker of a large parent may keep its solvers for a while.

    python3 -B tools/test_evis_p12_hints_speed.py [Class.test ...]

`Loopless` runs the real planner with the real proofs over a small module, once for everything and once for loops only: what is left of the first by
`looped`, which is how it was done before, has to be the second, byte for byte. `Tired` is about census.Worker, with made-up sizes and with real processes.
No compiler runs. One test needs target/release/pare-scan and is skipped without it.
"""
import collections
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import test_evis_e2_adapters as e2  # noqa: E402
from evis_opt import _context, hints  # noqa: E402
from pare_alive2 import noundef_gate  # noqa: E402
from pare_contract import census, region as regions, scan, schema  # noqa: E402
from pare_opt_hints import planner  # noqa: E402

MB = 1 << 20


# -- a small module ----------------------------------------------------------------------------------------------------------

def never(nodes, x, k):
    """Adds `x * x % 4 == 2`, which no x does, or with k = 1 the same for 1, which every odd x does. Returns its node: the ones for the product, the rest and the
    comparison are the three before it, without the constants."""
    at = len(nodes)
    nodes += [e2.node("mul", 64, x, x), e2.const(64, 3), e2.node("and", 64, at, at + 1), e2.const(64, k), e2.node("eq", 1, at + 2, at + 3), e2.node("not", 1, at + 4)]
    return at + 4


def test_of(nodes, c):
    """The instructions that compute this condition, with what they are in the contract"""
    return [["mul", "term", c - 4], ["and", "term", c - 2], ["icmp", "term", c], ["br", "exit"]]


def way(cond, ord_, from_, to, panic, **more):
    return {"cond": cond, "ord": ord_, "from_block": from_, "to_block": to, "effects_before": [], **({"target_kind": "noreturn_panic", "noreturn_callee": "panic"} if panic else {}), **more}


def loop(function, k):
    """Blocks 1 and 2: `do { if i * i % 4 == k { panic } i += 1 } while i < n`"""
    nodes = [e2.leaf("phi", 64, 0), e2.const(64, 0), e2.const(64, 1), e2.leaf("livein", 64, 0), e2.node("add", 64, 0, 2), e2.node("ult", 1, 4, 3), e2.node("uge", 1, 4, 3)]
    c = never(nodes, 0, k)
    nodes += [e2.node("and", 1, c + 1, 6), e2.node("and", 1, c + 1, 5)]
    out = e2.region(function, 1, nodes, [{"node": 0, "init": 1, "next": 4, "noundef": True, "affine": {"start": 1, "step": 2}}],
                    accounting={"instructions": 8, "roles": [["phi", "phi", 0], *test_of(nodes, c), ["add", "term", 4], ["icmp", "term", 5], ["br", "exit"]]},
                    exits=[way(c, 0, 1, 5, True, live_outs=[]), way(c + 2, 1, 2, 3, False, target_kind="normal", live_outs=[])],
                    live_ins=[{"w": 64, "ptr": False, "nonnull": False, "noundef": True, "dominates_header": True, "node": 3, "def": None, "kind": "value"}],
                    trip={"trip_kind": "transition_only", "trip_bounded": False, "exact": None, "symbolic_max": None, "constant_max": None, "counted_exits": []})
    out["body"]["backedge"] = c + 3
    out["metadata"].update(instructions=8, blocks=2)
    return schema.validate(out)


def straight(function, k, at=0, kind="acyclic_function"):
    """`if x * x % 4 == k { panic } return`, as a whole function or as the piece of one that begins with block `at`"""
    nodes = [e2.leaf("arg", 64, 0)]
    c = never(nodes, 0, k)
    out = e2.region(function, at, nodes, accounting={"instructions": 7, "roles": [*test_of(nodes, c), ["ret", "return"], ["call", "panic_path"], ["unreachable", "panic_path"]]},
                    exits=[way(c + 1, 1, at + 1, None, False, target_kind="return", values=[]), way(c, 0, at, at + 2, True, values=[])], returns=[0])
    out["kind"] = kind
    out["metadata"].update(region_id=f"{function}#{'fn' if kind == 'acyclic_function' else f'S{at}'}", instructions=7, blocks=3)
    return schema.validate(out)


def block(loop_, *ops, to=(), tests=None):
    return {"ops": list(ops), "loop": loop_, "to": list(to), "bits": [], **({"tests": tests} if tests else {})}


CHECK = ("mul", "and", "icmp", "br")
PLAIN = [block(-1, *CHECK, to=[1, 2], tests="eq x"), block(-1, "ret"), block(-1, "call", "unreachable")]
LOOPED = [block(-1, "br", to=[1]), block(1, "phi", *CHECK, to=[2, 5], tests="eq i"), block(1, "add", "icmp", "br", to=[1, 3], tests="ult i"),
          block(-1, *CHECK, to=[4, 5], tests="eq x"), block(-1, "ret"), block(-1, "call", "unreachable")]


def record(function):
    r = {"schema": planner.RECORD, "module": "m", "function": function, "fingerprint": e2.hashlib.sha256(function.encode()).hexdigest(), "hook": e2.EARLY, "args": 1}
    with_loop = kind_of(function) in KINDS[:4]
    return {**r, "blocks": LOOPED if with_loop else PLAIN, "loops": [{"header": 1, "depth": 1, "blocks": [1, 2]}] if with_loop else []}


# The panic that never happens is ...
KINDS = ("inside",   # in the loop
         "both",     # there, and in the code behind it
         "behind",   # only in the code behind it. The function has a loop, and no loop of it changes
         "nowhere",  # both can happen
         "single",   # no loop at all, and it never happens
         "plain")    # no loop at all, and it can
LOOPFREE = {"single", "plain"}


def kind_of(function):
    return function.rstrip("0123456789")


def module(copies):
    """(contracts, records) of `copies` functions of each kind"""
    names = [f"{k}{i}" for i in range(copies) for k in KINDS]
    contracts = []
    for f in names:
        kind = kind_of(f)
        if kind in LOOPFREE:
            contracts.append(straight(f, 2 if kind == "single" else 1))
        else:
            contracts += [loop(f, 2 if kind in ("inside", "both") else 1), straight(f, 2 if kind in ("both", "behind") else 1, 3, "straight_block")]
    return contracts, [record(f) for f in names]


class Loopless(e2.Case):
    def setUp(self):
        super().setUp()
        self.asked, self.gated, self.scanned = collections.Counter(), collections.Counter(), []

    def build(self, copies=1, records=None):
        contracts, mine = module(copies)
        self.write(*contracts)
        self.records = records or mine
        e2.write_lines(self.survey / "hints/record-1-a.jsonl", self.records)

    def plan(self, workers=0, scanner=None, **more):
        """The real planner. Counts in `asked` and `gated` who gets as far as a region and as the gate, and in `scanned` which functions the scanner is given."""
        family, gate, look = census.family, noundef_gate.gate, scan.scan

        def see(c, *a, **k):
            self.asked[c["metadata"]["function"]] += 1
            return family(c, *a, **k)

        def ask(region, *a, **k):
            self.gated[region.function] += 1
            return gate(region, *a, **k)

        def read(paths, *a, **k):
            files = [f for p in map(Path, paths) for f in (sorted(p.glob("*.jsonl")) if p.is_dir() else [p])]
            self.scanned.append([c["metadata"]["function"] for f in files for c in map(json.loads, f.read_text().splitlines()) if "kind" in c])
            return look(paths, *a, **k) if scanner is None else scanner
        for c in (self.asked, self.gated, self.scanned):
            c.clear()
        with mock.patch.object(census, "family", see), mock.patch.object(noundef_gate, "gate", ask), mock.patch.object(scan, "scan", read), \
                mock.patch.object(scan, "available", lambda: scanner is not None or scan.BINARY.exists()):
            return planner.plan(self.contracts, self.survey / "hints", workers, **more)

    def test_the_same_entries_and_nobody_without_a_loop_is_asked(self):
        self.build()
        whole = self.plan(everywhere=True)
        everyone, gated = set(self.asked), set(self.gated)
        self.assertEqual({kind_of(f) for f in everyone}, set(KINDS), "with `everywhere` all functions are looked at")
        self.assertIn("single0", gated)
        found = {f["function"]: len(f["hints"]) for f in whole["functions"]}
        self.assertEqual(found, {"inside0": 1, "both0": 2, "behind0": 1, "single0": 1})
        before = planner.looped(whole, planner.read_records(self.survey / "hints"))  # what `plan` did up to now
        m = self.plan()
        self.assertEqual(json.dumps(m["functions"]), json.dumps(before["functions"]))
        self.assertEqual([f["function"] for f in m["functions"]], ["both0", "inside0"])
        self.assertEqual({f for f in everyone if kind_of(f) in LOOPFREE}, everyone - set(self.asked))
        self.assertFalse(LOOPFREE & {kind_of(f) for f in (*self.asked, *self.gated)})
        s = m["summary"]
        self.assertEqual({k: s[k] for k in ("hints", "functions", "panic edge")}, {k: before["summary"][k] for k in ("hints", "functions", "panic edge")})
        self.assertEqual((s["asked"], before["summary"]["asked"], s["not_used"][planner.NO_LOOP], s["not_used"]["regions"]), (8, 10, 2, 10))
        self.assertEqual(s["not_used"]["hint dropped: no loop of the function changes"], 1, "of `behind`. Nobody knows about `single` now")
        self.assertNotIn(planner.NO_LOOP, whole["summary"]["not_used"])
        self.assertEqual(planner.opened(planner.seal(m)), json.loads(planner.seal(m)))

    def test_in_workers(self):
        self.build(2)
        whole = planner.plan(self.contracts, self.survey / "hints", 2, everywhere=True)
        m = planner.plan(self.contracts, self.survey / "hints", 2)
        self.assertEqual(json.dumps(m["functions"]), json.dumps(planner.looped(whole, planner.read_records(self.survey / "hints"))["functions"]))
        self.assertEqual({f["function"] for f in whole["functions"]} - {f["function"] for f in m["functions"]}, {"behind0", "behind1", "single0", "single1"})

    def test_no_process_and_no_scan_if_nothing_is_left(self):
        contracts, records = module(60)
        self.write(*[c for c in contracts if kind_of(c["metadata"]["function"]) in LOOPFREE])
        e2.write_lines(self.survey / "hints/record-1-a.jsonl", records)
        no = mock.Mock(side_effect=AssertionError("asked"))
        with mock.patch.object(scan, "scan", no), mock.patch.object(scan, "available", lambda: True), mock.patch.object(census, "Worker", no), mock.patch.object(planner, "one_region", no):
            for workers in (0, 2):
                m = planner.plan(self.contracts, self.survey / "hints", workers)
                self.assertEqual((m["functions"], m["summary"]["asked"], m["summary"]["hints"], m["summary"]["not_used"][planner.NO_LOOP]), ([], 0, 0, 120))

    def test_what_the_scanner_gets(self):
        """Only regions that somebody asks about. Whether it runs depends on all of them, as before: guesses made with it are other ones than without."""
        self.build(11)  # 110 regions, 88 of them in functions with a loop
        with mock.patch.object(planner, "one_region", lambda job: ("m", job[0]["metadata"]["function"], [], {}, 0)):
            for everywhere, some in ((False, 88), (True, 110)):
                with self.subTest(everywhere=everywhere):
                    self.plan(scanner={}, everywhere=everywhere)
                    (given,) = self.scanned
                    self.assertEqual(len(given), some)
                    self.assertEqual(bool(LOOPFREE & {kind_of(f) for f in given}), everywhere)
            self.build(10)  # exactly 100
            for everywhere in (False, True):
                self.plan(scanner={}, everywhere=everywhere)
                self.assertEqual(self.scanned, [])

    def test_the_real_scanner(self):
        """It says the same about a region whatever else is in the file, and so the entries are the same."""
        if not scan.available():
            self.skipTest(f"no {scan.BINARY.name}, build it with `{scan.BUILD}`")
        self.build(11)
        seen, real = {}, planner.one_region

        def job_(job):
            seen[job[0]["metadata"]["region_id"]] = job[4] and (job[4].never, job[4].pieces)
            return real(job)
        with mock.patch.object(planner, "one_region", job_):
            whole = self.plan(everywhere=True, only={f"{k}{i}" for k in KINDS for i in range(11)})
            all_ = dict(seen)
            seen.clear()
            m = self.plan()
        self.assertEqual(json.dumps(m["functions"]), json.dumps(planner.looped(whole, planner.read_records(self.survey / "hints"))["functions"]))
        self.assertEqual(len(m["functions"]), 22)
        self.assertEqual(len(seen), 88)
        self.assertTrue(all(seen.values()), "it has looked at every one of them")
        self.assertEqual(seen, {k: all_[k] for k in seen})
        direct = scan.scan([self.contracts], self.d / "all.jsonl", 2)  # what it was given before: the whole folder
        for c, _ in planner.read_contracts(self.contracts):
            if (k := c["metadata"]["region_id"]) in seen:
                x = direct[regions.RegionContract(c).digest]
                self.assertEqual(seen[k], (x.never, x.pieces))

    def test_the_rule_is_the_one_of_looped(self):
        """For every place of a hint: a function that is skipped has none that `looped` would keep."""
        for blocks, loops in ((PLAIN, []), (LOOPED, [{"header": 1, "depth": 1, "blocks": [1, 2]}]), (LOOPED, []), (PLAIN, [{"header": 1, "depth": 1, "blocks": [1]}])):
            r = {"blocks": blocks, "loops": loops}
            kept = any(planner.in_a_loop({"kind": "edge", "block": b}, r) for b in range(len(blocks)))
            self.assertEqual(planner.loopless(r), not kept and not loops)
        # A second version of a loop counts wherever it is, and without a loop in the record there is none.
        c = loop("inside0", 1)
        r = census.family(c, {})
        with self.assertRaisesRegex(planner.Refused, "no panic left"):
            planner.version(r, {**record("plain0"), "function": "inside0"})
        with self.assertRaisesRegex(planner.Refused, "the loop is not in the record"):
            planner.edge(c, {**record("inside0"), "loops": []}, 0)

    def test_the_adapter_keeps_the_answer(self):
        """evis_opt/hints.py asks once. That a function without a loop has nothing is a whole answer, also if a region of it would never have finished."""
        self.build()
        slow, real = {"single0"}, planner.one_region

        def job_(job):
            f = job[0]["metadata"]["function"]
            self.asked[f] += 1
            return ("m", f, [], {"out of time": True}, 0.1) if f in slow else real(job)
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": ""}), mock.patch.object(planner, "one_region", job_), mock.patch.object(census, "in_processes", lambda fn, jobs, n: map(fn, jobs)), \
                mock.patch.object(_context.PlanContext, "functions", lambda ctx, family: {c["metadata"]["function"] for c in ctx.regions}):
            self.addCleanup(_context.LATE.clear)
            first = hints.candidates(self.contracts, self.survey, 2)
            self.assertEqual({c.function for c in first}, {"inside0", "both0"})
            self.assertEqual({kind_of(f) for f in self.asked}, set(KINDS) - LOOPFREE)
            self.asked.clear()
            self.assertEqual(hints.candidates(self.contracts, self.survey, 2), first)
            self.assertFalse(self.asked)
            self.assertFalse(_context.LATE)


# -- workers -----------------------------------------------------------------------------------------------------------------

HELD = []


def holds(job):
    """Keeps so many bytes more, all of them written to."""
    HELD.append(bytearray(b"x") * job)
    return job, os.getpid()


class Tired(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ))
        for name in ("EVIS_WORKER_HARD_TIMEOUT_S", "EVIS_WORKER_MAX_RSS_MB", "PARE_WORKERS"):
            os.environ.pop(name, None)

    def tired(self, born, now, done=0):
        """In MB"""
        w = object.__new__(census.Worker)
        w.process, w.born, w.done = mock.Mock(pid=1), born * MB, done
        with mock.patch.object(census, "resident", lambda pid: int(now * MB)):
            return w.tired()

    def test_a_small_parent(self):
        self.assertEqual([self.tired(200, now) for now in (200, 1300, 2048, 2049, 5000)], [False, False, False, True, True])

    def test_a_large_parent(self):
        self.assertEqual([self.tired(1800, now) for now in (1800, 2060, 2500, 2824, 2825, 5000)], [False, False, False, False, True, True])

    def test_a_parent_beyond_the_limit(self):
        self.assertEqual([self.tired(9000, now) for now in (9000, 10024, 10025)], [False, False, True])

    def test_where_it_ends(self):
        """At the limit, or half of it above the start, whichever is more. That is never beyond twice the limit or the limit above the start."""
        for most in (1, 100, 2048):
            os.environ["EVIS_WORKER_MAX_RSS_MB"] = str(most)
            for born in (0, 1, most // 4, most // 2, most // 2 + 1, most, 2 * most, 7 * most):
                soft, hard = max(most, born + most / 2), max(2 * most, born + most)
                with self.subTest(most=most, born=born):
                    self.assertLessEqual(soft, hard)
                    self.assertEqual([self.tired(born, x) for x in (soft, soft + 0.5, hard + 0.5)], [False, True, True])

    def test_the_number_of_jobs_still_counts(self):
        self.assertEqual([self.tired(1800, 1800, done) for done in (census.ROUNDS - 1, census.ROUNDS)], [False, True])

    def test_real_processes(self):
        """The parent is just below the limit. Up to now a worker was replaced after an eighth of the limit."""
        list(census.in_processes(holds, [1], 1))  # everything is loaded
        ballast = bytearray(b"x") * (200 * MB)
        most = census.resident(os.getpid()) // MB + 10
        os.environ["EVIS_WORKER_MAX_RSS_MB"] = str(most)
        step = most // 5 * MB  # the third job is the first one after which it has more than half of the limit
        got = [pid for _, pid in census.in_processes(holds, [step] * 6, 1)]
        self.assertEqual([got.count(p) for p in dict.fromkeys(got)], [3, 3])
        del ballast


if __name__ == "__main__":
    unittest.main()
