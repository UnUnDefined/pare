#!/usr/bin/env python3
"""Tests of how the blackboard, the router and the lemmas about floating point are used: by discovery, by the gate for undef and by the planner of
AVX2 blocks. That these three are right in themselves is tested in test_evis_blackboard_router.py.

    python3 -B tools/test_evis_blackboard_wiring.py [-v] [name ...]

Without a name everything runs. The parts do not depend on each other, so names can go to several processes:
Boards, Strides, Routes, Recognize, Modes, Promises, Flags, Signs, Spelling, Watched, Blocks.
"""
import collections
import contextlib
import copy
import ctypes
import dataclasses
import functools
import json
import math
import os
import random
import re
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import test_evis_blackboard_router as T  # noqa: E402
from evis_contract import blackboard as B  # noqa: E402
from evis_contract import fp_lemmas as L  # noqa: E402
from evis_contract import router  # noqa: E402
from pare_alive2 import noundef_gate as G  # noqa: E402
from pare_contract import hacks, laws, proof_cache, recognize, region as regions, schema, verify  # noqa: E402
from test_evis_blackboard_router import arg, const, contract, leaf, node, real, runnable  # noqa: E402

WORK = ROOT / "target/evis-blackboard-wiring"
SAMPLE = int(os.environ.get("EVIS_WIRING_SAMPLE", "5"))  # of the regions that are asked about, every so many are searched in both modes


@functools.lru_cache(None)
def whole():
    """[(contract, blackboard, plan, where from)] without repetitions and without contracts that say nothing."""
    out = {}
    for x in real():
        if "body" in x[0]:
            out.setdefault(x[1].digest, x)
    return list(out.values())


@functools.lru_cache(None)
def families():
    """The regions by where they are from, module and name. Each knows the regions that it runs, without which nothing can be proved about it, and what
    LLVM made of its function in the end, which the router looks at."""
    return {(name, r.metadata["module"], r.id): r for name, d in T.contracts() for r in regions.load(d)}


def region_of(x):
    """The region of an entry of `real` or `whole`, with no blackboard yet."""
    return copy.copy(families()[x[3], x[0]["metadata"]["module"], x[0]["metadata"]["region_id"]])


@contextlib.contextmanager
def no_solver():
    """Nobody may ask anything in here, not even whether a contract is true."""
    import bitwuzla
    import z3

    def asked(*_, **__):
        raise AssertionError("a solver was asked")
    with mock.patch.object(verify, "_check", asked), mock.patch.object(verify, "prove", asked), mock.patch.object(verify, "falsified", asked), \
            mock.patch.object(laws, "check", asked), mock.patch.object(bitwuzla, "Bitwuzla", asked), mock.patch.object(bitwuzla, "Parser", asked), \
            mock.patch.object(z3.Solver, "check", asked):
        yield


# -- the blackboard of a region --------------------------------------------------------------------------------------------

class Boards(unittest.TestCase):
    def test_it_is_kept(self):
        c, _, _, _ = next(x for x in whole() if x[0]["kind"] == "loop")
        r = regions.RegionContract(copy.deepcopy(c))
        self.assertIsNone(B.attached(r))
        bb = B.attach_blackboard(r)
        self.assertIs(B.attach_blackboard(r), bb)
        self.assertIs(B.attached(r), bb)
        self.assertEqual(bb, dataclasses.replace(B.build_blackboard(c), elapsed_ms=bb.elapsed_ms))
        r.contract = {**r.contract, "metadata": {**r.contract["metadata"], "region_id": "another one"}}  # a stale one is never handed out
        self.assertEqual(B.attached(r) is None, r.digest != bb.digest)
        self.assertEqual(B.attach_blackboard(r).digest, r.digest)

    def test_what_is_said_about_children_counts(self):
        from evis_contract import summaries
        for c, bb, s in summaries.bottom_up([x[0] for x in whole() if x[3] == "corpus-3"]):
            if not bb.cfg.inner_loop_ids:
                continue
            r, first = regions.RegionContract(c), None
            first = B.attach_blackboard(r)
            other = B.attach_blackboard(r, {s.region_id: s})
            self.assertIsNot(first, other)
            self.assertIs(B.attach_blackboard(r, [s]), other)
            self.assertIsNot(B.attach_blackboard(r), other)
            return
        self.fail("no loop around another one")

    def test_the_caches_know_the_new_files(self):
        """An answer that was kept must not outlive a change of the lemmas, of the blackboard or of the rules about undef."""
        for f in ("evis_contract/fp_lemmas.py", "evis_contract/blackboard.py", "evis_contract/router.py", "pare_alive2/noundef_gate.py"):
            self.assertIn((ROOT / "tools" / f).resolve(), proof_cache.OUTSIDE)
        f = (ROOT / "tools/evis_contract/fp_lemmas.py").resolve()
        before = proof_cache.code(("check_self",)), proof_cache.checker()
        clear = lambda: [x.cache_clear() for x in (proof_cache.outside, proof_cache._everything, proof_cache._code)]  # noqa: E731
        try:
            with mock.patch.dict(proof_cache.OUTSIDE, {f: (proof_cache.OUTSIDE[f][0], b"something else")}):
                clear()
                after = proof_cache.code(("check_self",)), proof_cache.checker()
        finally:
            clear()
        self.assertFalse(set(map(str, before)) & set(map(str, after)))


class Strides(unittest.TestCase):
    """Writes whose stride nobody names, or whose claim nobody could prove."""
    COUNTER = {"node": 1, "init": 2, "next": 4, "noundef": True, "affine": {"start": 2, "step": 3}}

    def stride(self, nodes, addr, phis=None):
        """What `_Addresses.moves` makes of an address in a loop with the pointer 0 and the counter 1 = 7, 8, 9 ..."""
        base = [leaf("arg", 64, 0), leaf("phi", 64, 0), const(64, 7), const(64, 1), node("add", 64, 1, 3), *nodes]
        c = contract(base, [arg(64, noalias=False)], phis or [self.COUNTER])
        r = B._Region(c, (), None)
        moving = r.bits_of(i for i, n in enumerate(r.nodes) if n["op"] in ("phi", "iter", "load"))
        return B._Addresses(r).moves(addr, moving)

    def test_by_hand(self):
        by = lambda k: [const(64, k), node("mul", 64, 1, 5), node("add", 64, 0, 6)]  # noqa: E731
        for k, want in ((5, 5), (12, 12), ((1 << 64) - 3, -3), (1 << 63, -(1 << 63))):
            got = self.stride(by(k), 7)
            self.assertEqual(got[2], want)
            self.assertEqual(got[1] % (1 << 64), 7 * k % (1 << 64))
        for name, nodes, addr in (("index times index", [node("mul", 64, 1, 1), node("add", 64, 0, 5)], 6),
                                  ("times an argument", [node("mul", 64, 1, 0), node("add", 64, 0, 5)], 6),
                                  ("masked", [const(64, 15), node("and", 64, 1, 5), node("add", 64, 0, 6)], 7),
                                  ("a narrow counter", [node("trunc", 32, 1), node("zext", 64, 5), node("add", 64, 0, 6)], 7)):
            with self.subTest(name):
                self.assertIsNone(self.stride(nodes, addr))
        self.assertIsNone(self.stride(by(5), 7, [{**self.COUNTER, "affine": None}]))  # nobody says that it counts
        self.assertIsNone(self.stride(by(5), 7, [{**self.COUNTER, "affine": {"start": 2, "step": 0}}]))  # by a step that nobody knows

    def test_when_the_claim_is_dropped(self):
        """`settled` takes away a footprint that nobody could prove. The blackboard finds the same stride in the address itself."""
        n = collections.Counter()
        for c, bb, _, _ in whole():
            if c["kind"] != "loop":
                continue
            for s in bb.streams:
                r = c["footprint"]["ranges"][s.effect_idx]
                if s.rw != "w" or r["kind"] != "affine" or not r.get("stride_bytes"):
                    continue
                less = json.loads(json.dumps(c))
                less["footprint"]["ranges"][s.effect_idx] = {"kind": "opaque_addr", "extent_proved": False, "object": r.get("object", s.object_id)}
                found = [x.stride_bytes for x in B.build_blackboard(less).streams if x.effect_idx == s.effect_idx]
                n["same" if found == [r["stride_bytes"]] else "not found" if found == [None] else "wrong"] += 1
                n["not a power of two"] += found == [r["stride_bytes"]] and abs(r["stride_bytes"]).bit_count() != 1
        print("\nstrides without a claim:", dict(n))
        self.assertEqual(n["wrong"], 0)
        self.assertGreater(n["same"], 9 * n["not found"])
        self.assertGreater(n["not a power of two"], 0)


# -- the router ------------------------------------------------------------------------------------------------------------

class Routes(unittest.TestCase):
    def test_every_pass_is_listed(self):
        """A pass that is not in NEEDS would be asked everything, and a name that is no plug-in nothing."""
        used = {p for _, _, plan, _ in real() for p in plan.sub_passes}
        self.assertLessEqual(used, set(router.NEEDS))
        names = {h.name for h in hacks.everything()}
        self.assertEqual(names, set(router.ALL_LAYER1_PLUGINS))
        for p, needs in router.NEEDS.items():
            self.assertLessEqual(set(needs), names, p)

    def test_wanted(self):
        plan = lambda *passes: router.RouteDecision("compile", ("x",), passes)  # noqa: E731
        self.assertEqual(router.wanted_hacks(plan("hints.edge", "hints.version")), {"dead_guard"})
        self.assertEqual(router.wanted_hacks(plan("seq.scan", "hints.edge")), {"loop_family", "branches", "dead_guard"})
        self.assertEqual(router.wanted_hacks(plan()), frozenset())
        self.assertIsNone(router.wanted_hacks(plan("seq.scan", "one that is new")))
        c, bb, _, _ = whole()[0]
        census = router.route(bb, mode="census")
        self.assertIsNone(router.wanted_hacks(census))
        self.assertTrue(census.run_smt)

    def test_decision(self):
        for c, bb, plan, _ in real():
            self.assertIs(type(plan), router.RouteDecision)
            self.assertEqual(plan.run_smt, not plan.smt_skipped)
            self.assertEqual(plan.run_smt, bool(plan.engines))
            if plan.run_smt:
                self.assertTrue(router.wanted_hacks(plan), plan.sub_passes)


# -- recognize ---------------------------------------------------------------------------------------------------------------

class Recognize(unittest.TestCase):
    def test_the_same_guesses(self):
        """On every contract there is: what a family is guessed to be, and in which order, does not depend on the blackboard."""
        n = collections.Counter()
        say = lambda c, bb=None: [(f.__name__, m) for _, f, m in recognize.guess(c, bb)]  # noqa: E731
        for c, bb, _, _ in whole():
            plain = say(c)
            self.assertEqual(plain, say(c, bb), bb.region_id)
            n["contracts"] += 1
            if recognize.plausible(c):
                some = recognize.possible(bb)
                n["plausible"] += 1
                n["finders"] += len(recognize.FINDERS)
                n["finders left"] += len(some)
                n["not looked at"] += not some
                n["with a guess"] += bool(plain)
        print("\nguesses:", dict(n))
        self.assertGreater(n["with a guess"], 60)
        self.assertLess(n["finders left"], n["finders"] / 2)

    def test_the_same_answers(self):
        """And neither does what is proved."""
        n = collections.Counter()
        for c, bb, plan, _ in whole():
            if not recognize.plausible(c):
                continue
            say = lambda m: m and (m.family, m.detail, m.requires)  # noqa: E731
            with verify.one_builder():
                plain, quick = say(recognize.recognize(c)), say(recognize.recognize(c, bb))
            self.assertEqual(plain, quick, bb.region_id)
            n[plain and plain[0]] += 1
            if plain and plan.run_smt and router.wanted_hacks(plan):
                n["routed", "loop_family" in router.wanted_hacks(plan)] += 1
        print("\nrecognized:", dict(n))
        self.assertGreater(sum(k for f, k in n.items() if isinstance(f, str)), 60)

    def test_a_blackboard_of_another_contract(self):
        """It is not used: this one would rule out everything."""
        scan = next((c, bb) for c, bb, _, _ in whole() if any(m.family == "scan" for _, _, m in recognize.guess(c)))
        other = next(bb for c, bb, _, _ in whole() if not recognize.possible(bb))
        self.assertEqual([m for _, _, m in recognize.guess(scan[0], other)], [m for _, _, m in recognize.guess(scan[0])])


# -- discovery in two modes ------------------------------------------------------------------------------------------------

def searched(r, mode):
    from pare_contract import branches
    s = hacks.Search(r, mode)
    with hacks.here(r):
        with branches.searching(r):
            if s.begin():
                s.ask(hacks.about_all())
        if s.sound:
            s.ask(hacks.about_parts())
    return s


def both_modes(k):
    """What the two modes prove about the k-th region, and what they cost."""
    say = lambda s: [(p.candidate.hack, json.dumps(hacks.in_words(p.candidate.claim), sort_keys=True)) for p in s.proofs]  # noqa: E731
    out = []
    for mode in ("census", "compile"):
        start = time.process_time()
        with proof_cache_off(), verify.one_builder():
            s = searched(region_of(whole()[k]), mode)
        out.append((s.sound, say(s), s.over, s.errors, time.process_time() - start))
    return k, out


class Modes(unittest.TestCase):
    def test_the_switch(self):
        r = regions.RegionContract(whole()[0][0])
        with mock.patch.dict(os.environ):
            os.environ.pop("EVIS_DISCOVERY_MODE", None)
            self.assertEqual(hacks.Search(r).mode, "census")
            os.environ["EVIS_DISCOVERY_MODE"] = "compile"
            self.assertEqual(hacks.Search(r).mode, "compile")
            self.assertEqual(hacks.Search(r, "census").mode, "census")  # who says it in the code is right
            os.environ["EVIS_DISCOVERY_MODE"] = "fast"
            self.assertRaises(ValueError, hacks.Search, r)

    def test_nothing_is_asked_about_what_is_skipped(self):
        """About half of the regions. No solver, no check of the contract, no sample input: every one of these raises here."""
        n = collections.Counter()
        with no_solver():
            for x in real():
                n["regions"] += 1
                if x[2].run_smt:
                    continue
                n["skipped"] += 1
                r = region_of(x)
                s = hacks.Search(r, "compile")
                self.assertFalse(s.begin())
                self.assertTrue(s.skipped_by_router and not s.sound and s.region is r and not s.proofs and s.route.skip_reasons)
                self.assertEqual(hacks.discover(r, mode="compile"), (r, []))
        print(f"\n{n['skipped']} of {n['regions']} regions skipped without a question: {n['skipped'] / n['regions']:.1%}")
        self.assertTrue(0.45 < n["skipped"] / n["regions"] < 0.55, n)

    def test_the_census_does_not_look(self):
        """It is asked for by default, and no blackboard is even made for it."""
        few = (region_of(x) for x in whole() if not x[2].run_smt and schema.full(x[0]) and len(x[0]["body"]["nodes"]) < 12)
        r = next(r for r in few if r.check().ok)

        def never(*_, **__):
            raise AssertionError("the census looked at the router")
        with mock.patch.object(router, "route", never), mock.patch.object(B, "build_blackboard", never), mock.patch.dict(os.environ):
            os.environ.pop("EVIS_DISCOVERY_MODE", None)
            with verify.one_builder():
                s = hacks.Search(r)
                with hacks.here(s.asked):
                    self.assertTrue(s.begin())
            self.assertIsNone(s.route)

    def test_a_new_plugin_is_asked(self):
        """One that the router does not know is not left out in silence."""
        class Mine(hacks.RegionHack):
            name, asked = "mine", 0

            def accepts(self, region):
                Mine.asked += 1
                return False

            def propose(self, region):
                return None
        few = (region_of(x) for x in whole() if x[2].run_smt and router.wanted_hacks(x[2]) == {"dead_guard"} and len(x[0]["body"]["nodes"]) < 30)
        r = next(r for r in few if r.check().ok)
        with mock.patch.object(hacks, "everything", lambda: (Mine(),)):
            hacks.discover(r, mode="compile")
        self.assertEqual(Mine.asked, 1)

    def test_no_kernel_and_no_dead_edge_is_lost(self):
        """All that a planner takes from Layer 1: a proved family, and a condition that always comes out the same. Where the router lets the plug-in
        for it go, the planner of kernels is asked about the loop, and has none for it, but for small code, few turns, or where LLVM has vectors."""
        from pare_contract import acyclic_hacks
        from pare_opt_x86 import planner
        n, hack, ask = collections.Counter(), acyclic_hacks.DeadGuardElim(), T.Planners("answer").answer
        for x in whole():
            c, bb, plan, _ = x
            if not schema.full(c) or c["kind"] == "straight_block":
                continue
            wanted = router.wanted_hacks(plan)
            if "loop_family" not in wanted and recognize.plausible(c):
                with verify.one_builder():
                    m = recognize.recognize(c, bb)
                if m is None:
                    continue
                refused = "small code" if bb.cfg.optsize else "few turns" if (bb.cfg.constant_trip_max or 99) < 8 else "LLVM has vectors" if bb.cfg.llvm_vectorized else ""
                n[m.family, refused or "no kernel"] += 1
                for k in () if refused else planner.shapes(c):
                    self.assertIsNone(ask(functools.partial(planner.KINDS[k], region_of(x), *([{}] if k == "scan" else []))), (bb.region_id, m, k, plan.skip_reasons))
            if "dead_guard" not in wanted:
                r = region_of(x)
                for x in hack.propose_all(r):
                    n["dead edges tried"] += 1
                    self.assertFalse(hacks.gate(r, x).proved, (bb.region_id, x.claim))
        print("\nlet go:", dict(n))

    def test_the_same_proofs(self):
        """What both modes prove, on every SAMPLE-th region that is asked about and not large: compile mode has all proofs of the plug-ins that it
        asks, word for word, and no others."""
        from pare_contract import census
        asked = [k for k, (c, _, plan, _) in enumerate(whole()) if plan.run_smt and schema.full(c) and len(c["body"]["nodes"]) <= 40]
        jobs, n = asked[::SAMPLE], collections.Counter()
        seconds = [0, 0]
        for k, (old, new) in census.in_processes(both_modes, jobs, 2):
            c, bb, plan, _ = whole()[k]
            wanted = router.wanted_hacks(plan)
            self.assertEqual((old[0], old[3], new[3]), (new[0], [], []), bb.region_id)
            if old[2] or new[2]:  # out of time in one of them
                n["late"] += 1
                continue
            self.assertEqual([p for p in old[1] if p[0] in wanted], new[1], (bb.region_id, plan.sub_passes))
            n["regions"] += 1
            n["proofs of the census"] += len(old[1])
            n["proofs"] += len(new[1])
            seconds = [a + b[4] for a, b in zip(seconds, (old, new))]
        print(f"\nboth modes: {dict(n)}, {seconds[0]:.1f} s and {seconds[1]:.1f} s")
        self.assertGreater(n["proofs"], 0)
        self.assertLessEqual(n["late"], len(jobs) // 10)


# -- what a live-in was computed from ---------------------------------------------------------------------------------------

class Promises(unittest.TestCase):
    def carried(self, nodes, nxt, **more):
        """A loop that carries node 0, which begins as node 1 and becomes `nxt`."""
        phi = {"node": 0, "init": 1, "next": nxt, "noundef": False, "affine": None}
        return contract([leaf("phi", 32, 0), const(32, 5), *nodes], [arg(32)], [phi], **more)

    def from_outside(self, *nodes):
        """A loop that begins with a live-in, which the last of `nodes` computes from the argument 2 (and from 1, the number 5)."""
        nodes = [leaf("arg", 32, 0), *nodes]
        at = 2 + len(nodes)
        c = self.carried([*nodes, leaf("livein", 32, 0)], 0, live_ins=[{"node": at, "def": at - 1, "noundef": False, "ptr": False}])
        c["body"]["phis"][0]["init"] = at
        return c, at

    BAD = {"add nuw": node("add", 32, 2, 1, f=["nuw"]), "or disjoint": node("or", 32, 2, 1, f=["disjoint"]), "udiv exact": node("udiv", 32, 2, 1, f=["exact"]),
           "sqrt nnan": node("sqrt", 32, 2, fmf=["nnan"]), "fadd": node("fadd", 32, 2, 2), "cttz": node("cttz", 32, 2), "ctlz": node("ctlz", 32, 2), "abs": node("abs", 32, 2),
           "shift by an argument": node("shl", 32, 1, 2), "shift by itself": node("lshr", 32, 2, 2), "sdiv": node("sdiv", 32, 2, 1), "freeze": node("freeze", 32, 2)}
    GOOD = {"add": node("add", 32, 2, 1), "xor": node("xor", 32, 2, 2), "shift by 5": node("shl", 32, 2, 1), "umin": node("umin", 32, 2, 1)}

    def test_flags_inside(self):
        """Every way in which a value from outside can be poison though its operands are not: neither reading calls it promised."""
        for bad, cases in ((True, self.BAD), (False, self.GOOD)):
            for name, n in cases.items():
                for deeper in (False, True):  # and with something harmless on top
                    c, at = self.from_outside(n, *([node("xor", 32, 3, 1)] if deeper else []))
                    with self.subTest(name, deeper=deeper):
                        self.assertEqual(G._promised_leaf(c, at), not bad)
                        self.assertEqual(G.promised(c, at) is not False, not bad)
                        self.assertEqual(G._safe_phis(c), set() if bad else {0})
                        bb = B.build_blackboard(c)
                        self.assertEqual(at in bb.noundef.noundef_nodes, not bad)
                        self.assertEqual(bb.noundef.safe_phis, frozenset() if bad else {0})

    def test_shifts_out_of_range(self):
        c, at = self.from_outside(const(32, 32), node("shl", 32, 2, 3))
        self.assertFalse(G._promised_leaf(c, at))
        c, at = self.from_outside(const(32, 31), node("shl", 32, 2, 3))
        self.assertTrue(G._promised_leaf(c, at))

    def test_an_argument_without_a_promise(self):
        c, at = self.from_outside(self.GOOD["add"])
        c["args"][0]["noundef"] = False
        self.assertFalse(G._promised_leaf(c, at))

    def test_the_four_cases_of_wave_e(self):
        """docs/wave_e1_t08_blackboard_router_report.md found four carried values that the gate called safe and that can be poison."""
        late, _ = self.from_outside(self.BAD["add nuw"])
        cases = {"cttz": self.carried([node("cttz", 32, 0)], 2), "abs": self.carried([node("abs", 32, 0)], 2), "nnan": self.carried([node("sqrt", 32, 0, fmf=["nnan"])], 2), "live-in": late}
        self.assertEqual({k: G._safe_phis(c) for k, c in cases.items()}, dict.fromkeys(cases, set()))

    def test_never_more_than_the_blackboard(self):
        """On all contracts: what a live-in was computed from is judged alike by the gate and by the blackboard."""
        n = collections.Counter()
        for c, bb, _, _ in whole():
            for v in c.get("live_ins", ()):
                if v.get("def") is not None and not v.get("noundef"):
                    said = G._promised_leaf(c, v["node"])
                    n["promised" if said else "not promised"] += 1
                    self.assertFalse(v["node"] in bb.noundef.noundef_nodes and not said, bb.region_id)
        print("\nlive-ins:", dict(n))
        self.assertGreater(min(n.values()), 40)  # most live-ins come from an `opaque` value in front of the loop, which nobody promises anything about


# -- flags that need no solver ----------------------------------------------------------------------------------------------

@contextlib.contextmanager
def strict(on=True):
    with mock.patch.object(verify, "STRICT_SMT", on):
        yield


def true_node(c):
    """The contract with one more node that is 1, and the claim that says so: true with and without any flag."""
    c = {**c, "body": {**c["body"], "nodes": [*c["body"]["nodes"], node("eq", 1, 0, 0)]}}
    return c, laws.DeadGuard("node", len(c["body"]["nodes"]) - 1, 1)


def flagged(k):
    """[(what, how often)] for the flags of the k-th region that the blackboard discharges: what leans_on asks with it and under STRICT_SMT."""
    c, claim = true_node(whole()[k][0])
    inside = region_of(whole()[k]).regions
    r, n = regions.RegionContract(c, None, inside), collections.Counter()
    bb = B.attach_blackboard(r)
    candidate = hacks.Candidate("bounds", claim)
    asked = []

    def ask(region, x):
        asked.append(x)
        return hacks.gate(region, x)
    with verify.one_builder():
        known = G.discharged(r, bb)
        mine = {i for i, *_ in G.overlaps(c) + G.indexes(c)}
        n["contract ok" if known else "contract not ok"] += len(known or bb.noundef.disjoint_or_discharged | bb.noundef.vec_index_discharged)
        n["not a flag"] += len(set(known) - mine)
        if not known:  # nothing can be proved about it, so there is no claim that could lean on a flag
            return n
        plain = G.leans_on(r, candidate, ask)
        n["asked without"] += len(asked)
        asked.clear()
        n["another answer"] += plain != G.leans_on(r, candidate, ask, bb)
        n["asked with"] += len(asked) if set(known) == mine else 0
    asked.clear()
    G.AUDIT.clear()
    with strict(), verify.one_builder():  # a builder of its own, since every step of the rewriter is proved as well
        n["another answer"] += plain != G.leans_on(regions.RegionContract(c, None, inside), candidate, ask, bb)
    n["asked under strict"] += len(asked)
    for (what, why), many in G.AUDIT.items():
        n[what] += many
        n[why] += many
    return n


def checked(k):
    """Is the answer of the check the same without the facts that the blackboard discharges?"""
    c, bb, _, _ = whole()[k]
    flags = bb.noundef.disjoint_or_discharged
    with proof_cache_off():
        plain, less = verify.check_self(c), verify.check_here(c, flags)
    say = lambda r: (r.ok, [(x.name, x.ok) if hasattr(x, "name") else str(x) for x in getattr(r, "rows", ())])  # noqa: E731
    return k, plain.ok, less.ok, say(plain) == say(less)


@contextlib.contextmanager
def proof_cache_off():
    with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1"}):
        yield


class Flags(unittest.TestCase):
    """`or disjoint` and indexes of vectors that hold whatever anybody promised."""

    def pair(self, mask, other, **more):
        """x & mask | y & other, with the flag"""
        nodes = [leaf("arg", 32, 0), leaf("arg", 32, 1), const(32, mask), const(32, other), node("and", 32, 0, 2), node("and", 32, 1, 3), node("or", 32, 4, 5, f=["disjoint"]), *more.get("nodes", ())]
        return runnable(contract(nodes, [arg(32), arg(32)]))

    def test_by_hand(self):
        """Known bits settle the first and leave the second open, which is then a Need of a claim that rests on the sum."""
        for mask, other, apart in ((0xFF00, 0xFF, True), (0xFF0, 0xFF, False)):
            c = self.pair(mask, other, nodes=(node("add", 32, 4, 5), node("eq", 1, 6, 7)))
            r = regions.RegionContract(c)
            bb = B.attach_blackboard(r)
            self.assertEqual(bb.noundef.disjoint_or_discharged, {6} if apart else set())
            self.assertEqual(G.discharged(r, bb), {6: G.DISJOINT} if apart else {})
            candidate = hacks.Candidate("sum", laws.DeadGuard("node", 8, 1))
            for asked in (None, bb):
                with mock.patch.object(B, "attached", lambda region: None):
                    p = G.gate(r, candidate, bb=asked)
                if apart:
                    self.assertTrue(p.proved, p.reason)
                    self.assertFalse([x for x in p.requires if "disjoint" in x], p.requires)
                elif p.proved:
                    self.assertTrue([x for x in p.requires if "disjoint" in x], p.requires)

    def test_no_question_at_all(self):
        c, claim = true_node(self.pair(0xF0, 0xF))
        r = regions.RegionContract(c)
        bb, asked = B.attach_blackboard(r), []

        def ask(region, x):
            asked.append(x)
            return hacks.gate(region, x)
        self.assertTrue(r.check().ok)
        self.assertEqual((G.leans_on(r, hacks.Candidate("x", claim), ask, bb), len(asked)), ((), 0))
        self.assertEqual((G.leans_on(r, hacks.Candidate("x", claim), ask), len(asked)), ((), 1))
        G.AUDIT.clear()
        with strict():
            self.assertEqual(G.leans_on(r, hacks.Candidate("x", claim), ask, bb), ())
        self.assertEqual(dict(G.AUDIT), {("agreed", G.DISJOINT): 1})

    def test_a_wrong_blackboard_is_caught(self):
        """If the blackboard says of a flag that can be broken that it holds, the audit has an input that breaks it."""
        c, claim = true_node(self.pair(0xFF0, 0xFF))
        r = regions.RegionContract(c)
        bb = B.attach_blackboard(r)
        wrong = dataclasses.replace(bb, noundef=dataclasses.replace(bb.noundef, disjoint_or_discharged=frozenset({6})))
        with strict(), self.assertRaises(G.Disagreement):
            G.leans_on(r, hacks.Candidate("x", claim), hacks.gate, wrong)

    def test_when_it_is_not_used(self):
        """A blackboard of another contract, one that gave up, and one of a contract that is not true of itself."""
        c, _ = true_node(self.pair(0xF0, 0xF))
        r = regions.RegionContract(c)
        bb = B.attach_blackboard(r)
        self.assertTrue(G.discharged(r, bb))
        for other in (None, dataclasses.replace(bb, digest="0" * 64), dataclasses.replace(bb, usable=False)):
            self.assertEqual(G.discharged(r, other), {})
        with mock.patch.object(regions.RegionContract, "check", lambda self: mock.Mock(ok=False)):
            self.assertEqual(G.discharged(r, bb), {})

    def test_a_carried_bound_is_no_alarm(self):
        """s & 7 | x << 3 where s is carried and stays below 8: true, but not of one turn that begins with any s. That is open and no disagreement."""
        nodes = [leaf("phi", 32, 0), const(32, 0), leaf("arg", 32, 0), const(32, 3), node("shl", 32, 2, 3), node("or", 32, 0, 4, f=["disjoint"]), const(32, 7), node("and", 32, 5, 6)]
        c = contract(nodes, [arg(32)], [{"node": 0, "init": 1, "next": 7, "noundef": False, "affine": None}])
        self.assertEqual(B.build_blackboard(c).noundef.disjoint_or_discharged, {5})
        self.assertTrue(G._told(c, 5))
        G.AUDIT.clear()
        def refuted(contract, claim, sure=True):
            self.assertTrue(sure, "a sample decides nothing here")
            return mock.Mock(ok=False, reason="the condition can go the other way")
        with mock.patch.object(verify, "check_self", lambda c: mock.Mock(ok=True)), mock.patch.object(laws, "check", refuted):
            G.audit(G.overlaps(c), {5: G.DISJOINT}, G.without(c, [(5, "disjoint")]))
        self.assertEqual(dict(G.AUDIT), {("open", G.DISJOINT): 1})

    def test_an_error_is_no_answer(self):
        c = self.pair(0xF0, 0xF)
        broken = mock.Mock(ok=False, reason="malformed claim: AttributeError()")
        with mock.patch.object(laws, "check", lambda *_, **__: broken), self.assertRaises(RuntimeError):
            G.audit(G.overlaps(c), {6: G.DISJOINT}, G.without(c, [(6, "disjoint")]))

    def test_both_solvers_agree_on_all(self):
        """Every flag that is discharged in all contracts there are, asked both ways."""
        from pare_contract import census
        jobs = [k for k, (c, bb, _, _) in enumerate(whole()) if bb.usable and (bb.noundef.disjoint_or_discharged or bb.noundef.vec_index_discharged)]
        n = collections.Counter()
        for x in census.in_processes(flagged, jobs, 2):
            n.update(x)
        print(f"\nflags in {len(jobs)} regions: {dict(n)}")
        self.assertEqual((n["not a flag"], n["another answer"], n["open"], n["asked with"]), (0, 0, 0, 0))
        self.assertEqual(n["agreed"], n["contract ok"])
        self.assertGreater(n["agreed"], 200)

    def test_the_check_without_these_facts(self):
        """The check of a contract gives the same answer if facts that follow anyway are left out of its questions."""
        from pare_contract import census
        jobs = [k for k, (c, bb, _, _) in enumerate(whole()) if bb.usable and bb.noundef.disjoint_or_discharged and len(c["body"]["nodes"]) < 80]
        rows = list(census.in_processes(checked, jobs, 2))
        self.assertEqual([k for k, *_, same in rows if not same], [])
        self.assertGreater(len(rows), 10)
        c, bb, _, _ = whole()[jobs[0]]
        b = verify.builder()
        self.assertTrue(verify.Region(c, b, discharged_disjoint=bb.noundef.disjoint_or_discharged).apart)
        with strict():
            self.assertFalse(verify.Region(c, b, discharged_disjoint=bb.noundef.disjoint_or_discharged).apart)


# -- the sign of a factor ------------------------------------------------------------------------------------------------------

def products(facts):
    """The products of two unknown numbers in these terms of Z3."""
    import z3
    seen, out, stack = set(), [], list(facts)
    while stack:
        t = stack.pop()
        if t.get_id() not in seen:
            seen.add(t.get_id())
            stack += t.children()
            if t.decl().kind() == z3.Z3_OP_BMUL and not any(z3.is_bv_value(c) for c in t.children()):
                out.append(t)
    return out


def on_bits(facts, ms=90000):
    import z3
    s = z3.SolverFor("QF_BV")
    s.set("timeout", ms)
    s.add(facts)
    return str(s.check())


def sign_on_z3(w, true=True):
    """fma(-x, y, z) and fma(x, -y, z), or fma(x, y, z) if not `true`, with Z3's own rounding. After it has turned them into bits, both sides
    multiply the same significands, which takes a proof of its own where they are not the same terms. That product is then replaced by any number
    of its size: what holds for all numbers holds for this one."""
    import z3
    e, p = L.FORMAT[w]
    sort, near = z3.FPSort(e, p), z3.RNE()
    sign = {n: z3.BitVec(f"s{n}", 1) for n in "xy"}
    number = lambda n, s: z3.fpBVToFP(z3.simplify(z3.Concat(s, z3.BitVec(n, w - 1))), sort)  # noqa: E731
    x, y, z = number("x", sign["x"]), number("y", sign["y"]), z3.fpBVToFP(z3.BitVec("z", w), sort)
    goal = z3.Goal()
    goal.add(z3.Not(z3.fpFMA(near, number("x", ~sign["x"]), y, z) == z3.fpFMA(near, x, number("y", ~sign["y"]) if true else y, z)))
    facts = list(z3.Then("fpa2bv", "simplify")(goal)[0])
    same, first, names = lambda a, b: a.eq(b) or on_bits([a != b]) == "unsat", [], []  # noqa: E731
    for m in products(facts):
        i = next((i for i, k in enumerate(first) if k.size() == m.size() and any(all(map(same, m.children(), o)) for o in (k.children(), k.children()[::-1]))), len(first))
        first += [m] if i == len(first) else []
        names.append((m, z3.BitVec(f"product{i}", m.size())))
    return on_bits([z3.substitute(f, *names) for f in facts])


def on_bitwuzla(w, build, seconds=100):
    """The answer about build(term manager, the operations by name, x, y, z), which says what is wrong."""
    import bitwuzla as bz
    e, p = L.FORMAT[w]
    tm, options = bz.TermManager(), bz.Options()
    options.set(bz.Option.TIME_LIMIT_PER, seconds * 1000)
    k, near = bz.Kind, tm.mk_rm_value(bz.RoundingMode.RNE)
    f = {"fma": lambda *a: tm.mk_term(k.FP_FMA, [near, *a]), "neg": lambda a: tm.mk_term(k.FP_NEG, [a]), "add": lambda a, b: tm.mk_term(k.FP_ADD, [near, a, b]),
         "mul": lambda a, b: tm.mk_term(k.FP_MUL, [near, a, b]), "is": lambda a, b: tm.mk_term(k.EQUAL, [a, b]), "zero": lambda: tm.mk_fp_pos_zero(tm.mk_fp_sort(e, p))}
    s = bz.Bitwuzla(tm, options)
    s.assert_formula(tm.mk_term(k.NOT, [build(f, *(tm.mk_const(tm.mk_fp_sort(e, p), n) for n in "xyz"))]))
    return {bz.Result.SAT: "sat", bz.Result.UNSAT: "unsat"}.get(s.check_sat(), "unknown")


def on_z3(w, build, ms=60000):
    import z3
    e, p = L.FORMAT[w]
    near = z3.RNE()
    f = {"neg": z3.fpNeg, "add": lambda a, b: z3.fpAdd(near, a, b), "mul": lambda a, b: z3.fpMul(near, a, b), "is": lambda a, b: a == b, "zero": lambda: z3.fpPlusZero(z3.FPSort(e, p))}
    s = z3.Solver()
    s.set("timeout", ms)
    s.add(z3.Not(build(f, *(z3.FP(n, z3.FPSort(e, p)) for n in "xyz"))))
    return str(s.check())


class Signs(unittest.TestCase):
    """What test_evis_blackboard_router.py does not ask: the lemma that was added for vfnmadd, and what must never become one. `==` of two terms is
    equality of numbers in SMT-LIB: +0 and -0 differ, and all NaNs are one."""

    def test_fma_sign_z3(self):
        self.assertEqual([sign_on_z3(w) for w in (16, 32, 64)], ["unsat"] * 3)

    def test_fma_sign_bitwuzla(self):
        self.assertEqual([on_bitwuzla(w, lambda f, x, y, z: f["is"](f["fma"](f["neg"](x), y, z), f["fma"](x, f["neg"](y), z))) for w in (16, 32, 64)], ["unsat"] * 3)

    def test_the_question_can_be_answered_with_no(self):
        for w in (16, 32, 64):
            self.assertEqual(sign_on_z3(w, False), "sat")
            self.assertEqual(on_bitwuzla(w, lambda f, x, y, z: f["is"](f["fma"](f["neg"](x), y, z), f["fma"](x, y, z))), "sat")

    def test_what_is_no_lemma(self):
        """x + 0.0 is not x, for -0.0. x * 0.0 is not 0.0. Sums cannot be regrouped. Both solvers have an input for each."""
        for name, build in {"x + 0.0": lambda f, x, y, z: f["is"](f["add"](x, f["zero"]()), x), "x * 0.0": lambda f, x, y, z: f["is"](f["mul"](x, f["zero"]()), f["zero"]()),
                            "(x + y) + z": lambda f, x, y, z: f["is"](f["add"](f["add"](x, y), z), f["add"](x, f["add"](y, z)))}.items():
            for w in (16, 32):
                with self.subTest(name, w=w):
                    self.assertEqual((on_bitwuzla(w, build), on_z3(w, build)), ("sat", "sat"))
        self.assertEqual(math.copysign(1, -0.0 + 0.0), 1)
        self.assertNotEqual((0.1 + 0.2) + 0.3, 0.1 + (0.2 + 0.3))


# -- one spelling -------------------------------------------------------------------------------------------------------------

FMA = {}


def fma(w, x, y, z):
    """The C library's, on bit patterns."""
    if not FMA:
        libm = ctypes.CDLL("libm.so.6")
        for bits, name, t in ((32, "fmaf", ctypes.c_float), (64, "fma", ctypes.c_double)):
            FMA[bits] = getattr(libm, name)
            FMA[bits].restype, FMA[bits].argtypes = t, [t] * 3
    return FMA[w](x, y, z)


def unpack(w, bits):
    return struct.unpack("<f" if w == 32 else "<d", bits.to_bytes(w // 8, "little"))[0]


def pack(w, x):
    if w == 32 and math.isfinite(x) and abs(x) > 3.4028235677973366e38:  # rounds to infinity, and struct refuses
        x = math.copysign(math.inf, x)
    return int.from_bytes(struct.pack("<f" if w == 32 else "<d", x), "little")


def compute(op, w, a):
    """op on bit patterns, rounded once."""
    if op == "copy":
        return a[0]
    if op in ("fneg", "fabs"):
        return a[0] ^ 1 << w - 1 if op == "fneg" else a[0] & (1 << w - 1) - 1
    x = [unpack(w, v) for v in a]
    if op == "fma":
        return pack(w, fma(w, *x))
    if op == "fdiv" and x[1] == 0:
        return pack(w, math.nan if x[0] == 0 or math.isnan(x[0]) else math.copysign(math.inf, math.copysign(1, x[0]) * math.copysign(1, x[1])))
    two = {"fadd": lambda p, q: p + q, "fsub": lambda p, q: p - q, "fmul": lambda p, q: p * q, "fdiv": lambda p, q: p / q}[op]
    return pack(w, two(*x))  # for 32 bits: once to 64 and once to 32 gives the same as once to 32, for these four operations


def is_nan(w, bits):
    e, p = L.FORMAT[w]
    return bits & (1 << w - 1) - 1 > (1 << e) - 1 << p - 1


SPECIAL = {w: [0, 1 << w - 1, *(pack(w, x) for x in (1.0, -1.0, 2.0, 0.5, 8.0, 0.1, math.inf, -math.inf, math.nan, 3.0)), 1, (1 << w - 1) + 5, pack(w, math.inf) - 1, pack(w, math.inf) + 1] for w in (32, 64)}


class Spelling(unittest.TestCase):
    """canonical_fp_node on numbers: whatever it makes of an operation has the same value."""

    def value(self, w, x, env):
        """A handle, ("fneg", w, x), or a number that the lemmas bring along."""
        if isinstance(x, tuple):
            return x[2] & (1 << w) - 1 if x[0] == "const" else compute(x[0], w, [self.value(w, y, env) for y in x[2:]])
        return env[x]

    def test_on_numbers(self):
        rng, n = random.Random(T.SEED), collections.Counter()
        for w in (32, 64):
            for op, many in (("fneg", 1), ("fabs", 1), ("fadd", 2), ("fsub", 2), ("fmul", 2), ("fdiv", 2), ("fma", 3)):
                for _ in range(1500):
                    env = {name: rng.choice(SPECIAL[w]) if rng.random() < 0.6 else rng.getrandbits(w) for name in "abc"[:many]}
                    fixed = {name for name in env if rng.random() < 0.4}
                    args = [("fneg", w, name) if rng.random() < 0.4 else name for name in env]
                    nan = rng.random() < 0.7
                    got, x, used = L.canonical_fp_node(op, w, args, lambda i: env[i] if i in fixed else None, allow_arith_nan=nan, allow_alone=rng.random() < 0.3)
                    want, have = (compute(o, w, [self.value(w, v, env) for v in a]) for o, a in ((op, args), (got, x)))
                    said = [("const", w, env[a]) if a in fixed else a for a in args]
                    same = want == have or nan and is_nan(w, want) and is_nan(w, have)
                    self.assertTrue(same, (op, w, args, {k: hex(v) for k, v in env.items()}, got, x, used, hex(want), hex(have)))
                    n["rewritten" if (got, list(x)) != (op, said) else "as it was"] += 1
                    if not nan:
                        self.assertLessEqual(set(used), set(L.BITS), (op, args, used))
        print("\nspelled:", dict(n))
        self.assertGreater(n["rewritten"], 1500)

    def test_what_is_never_done(self):
        known = {"zero": 0}.get
        for op, args in (("fadd", ["x", "zero"]), ("fmul", ["x", "zero"]), ("fadd", ["x", "y"]), ("fma", ["x", "y", "z"])):
            got, x, used = L.canonical_fp_node(op, 32, args, known, allow_arith_nan=True)
            self.assertEqual((got, [("zero" if a == ("const", 32, 0) else a) for a in x], list(used)), (op, args, []))

    def test_bits_only(self):
        """Without leave for another NaN, only the two that are true bit by bit."""
        lookup = lambda i: {"two": pack(32, 2.0), "eight": pack(32, 8.0)}.get(i)  # noqa: E731
        for op, args in (("fsub", ["x", "y"]), ("fmul", ["x", "two"]), ("fdiv", ["x", "eight"]), ("fmul", [("fneg", 32, "x"), "y"]), ("fma", ["x", ("fneg", 32, "y"), "z"])):
            plain = tuple(a if lookup(a) is None else ("const", 32, lookup(a)) for a in args)
            self.assertEqual(L.canonical_fp_node(op, 32, args, lookup, allow_arith_nan=False), (op, plain, ()))
            got, x, used = L.canonical_fp_node(op, 32, args, lookup, allow_arith_nan=True)
            self.assertTrue(used, (op, args, got, x))

    def test_the_gate_of_the_float_laws(self):
        """float_laws uses them only for a contract that never looks at the bits of a NaN."""
        from pare_contract import float_laws as F
        x, y = leaf("arg", 32, 0), leaf("arg", 32, 1)
        for looks in (False, True):
            nodes = [x, y, node("fsub", 32, 0, 1, fmf=[]), node("fneg", 32, 1, fmf=[]), node("fadd", 32, 0, 3, fmf=[]), *([const(32, 31), node("lshr", 32, 2, 5)] if looks else [])]
            c = contract(nodes, [arg(32), arg(32)])
            c["metadata"]["has_float"] = True
            c = runnable(c)
            self.assertEqual(B.build_blackboard(c).fp.nan_payload_observed, looks)
            check = F.Check(c)
            self.assertEqual(check.numbers, not looks)
            check.all_equal([("identity", lambda e: e.node(2), 0, ("node", 4))])
            self.assertEqual(bool(check.lemmas), not looks, check.lemmas)


# -- loops ----------------------------------------------------------------------------------------------------------------------

LOOPS = """#![crate_type = "cdylib"]
unsafe fn get<T: Copy>(p: *const u8, i: usize) -> T { (p as *const T).add(i).read_unaligned() }
unsafe fn put<T>(p: *mut u8, i: usize, x: T) { (p as *mut T).add(i).write_unaligned(x) }
macro_rules! loops {
    ($($name:ident($d:ident, $s:ident, $n:ident, $a:ident) $body:block)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name($d: *mut u8, $s: *const u8, $n: usize, $a: u64) -> u64 $body)* };
}
loops! {
    sub4(d, s, n, a) { let k = f32::from_bits(a as u32); for i in 0..n { put(d, i, get::<f32>(s, i) - k); } 0 }
    twice4(d, s, n, _a) { for i in 0..n { put(d, i, get::<f32>(s, i) * 2.0); } 0 }
    twice8(d, s, n, a) { let k = f64::from_bits(a); for i in 0..n { put(d, i, (get::<f64>(s, i) - k) * 2.0); } 0 }
    eighth4(d, s, n, a) { let k = f32::from_bits(a as u32); for i in 0..n { put(d, i, (get::<f32>(s, i) + k) / 8.0); } 0 }
    fnma4(d, s, n, _a) { for i in 0..n { let y: f32 = get(d, i); put(d, i, get::<f32>(s, i).mul_add(-y, y)); } 0 }
    fnma8(d, s, n, a) { let k = f64::from_bits(a); for i in 0..n { let y: f64 = get(d, i); put(d, i, k.mul_add(-get::<f64>(s, i), y)); } 0 }
    fnms8(d, s, n, a) { let k = f64::from_bits(a); for i in 0..n { let y: f64 = get(d, i); put(d, i, get::<f64>(s, i).mul_add(-y, -k)); } 0 }
    pluszero4(d, s, n, _a) { for i in 0..n { put(d, i, get::<f32>(s, i) + 0.0); } 0 }
    three4(d, s, n, a) { let k = f32::from_bits(a as u32); for i in 0..n { put(d, i, (get::<f32>(s, i) + get::<f32>(d, i)) + k); } 0 }
    left4(d, s, n, _a) { for i in 0..n { let (x, y): (f32, f32) = (get(s, i), get(d, i)); put(d, i, (x + y) + y); } 0 }
    right4(d, s, n, _a) { for i in 0..n { let (x, y): (f32, f32) = (get(s, i), get(d, i)); put(d, i, x + (y + y)); } 0 }
    plus8(d, s, n, _a) { for i in 0..n { put(d, i, get::<f64>(s, i) + get::<f64>(d, i)); } 0 }
    minus8(d, s, n, _a) { for i in 0..n { put(d, i, get::<f64>(s, i) - get::<f64>(d, i)); } 0 }
    twicebits4(d, s, n, _a) { for i in 0..n { put::<u32>(d, i, (get::<f32>(s, i) * 2.0).to_bits() ^ 0x55); } 0 }
    twicehigh4(d, s, n, _a) { for i in 0..n { put::<u32>(d, i, (get::<f32>(s, i) * 2.0).to_bits() >> 31); } 0 }
}
"""
SEEN = {"twicebits4", "twicehigh4"}  # these look at the bits of what they have calculated
NEW = {"twice4", "twice8", "fnms8"}  # LLVM writes the scalar loop and the block in two ways: refused until the lemmas were used


@functools.lru_cache(None)
def compiled():
    """{function: (turn, spec of a block of the most lanes, its machine code, the contract)}"""
    import test_pare_opt_x86_ext as X
    from pare_opt_x86_ext import planner, turns
    WORK.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="loops-", dir=WORK))
    (d / "in.rs").write_text(LOOPS)
    paths = X.survey(d / "in.rs", d)
    out = {}
    for found, x, turn, codes, *_ in planner.gather(*paths):
        spec = max((b for b in turn["blocks"] if isinstance(b, dict)), key=lambda b: b["lanes"], default=None)
        if spec and len(found) == 1:
            out[x["function"]] = turns.Turn(turn["text"]), turn["text"], spec, codes[spec["name"]], found[0]
    return paths, out


def answers(turn, spec, code, loose):
    """What Bitwuzla and Z3 say, each on its own, about each question for a block that is not answered by the terms being the same."""
    from pare_opt_x86_ext import proofs
    from pare_x86_core import solver
    texts = solver.as_text(proofs.block_queries(turn, spec, code, loose))
    return {name: (bz, z3) for name, bz, z3 in solver._ask(texts, 1, 60000, False)}


class Watched(unittest.TestCase):
    """Who looks at the bits of a NaN? Terms by hand."""

    def setUp(self):
        import z3
        from pare_opt_x86_ext import turns
        self.z, self.turns = z3, turns
        self.x, self.y = z3.BitVecs("x y", 32)

    def decide(self, stored, *others):
        """The terms are built by functions of the encoder."""
        on = self.turns.OnZ3(loose=True)
        return self.turns.nan_bits_decide(stored(on), [o(on) for o in others], on.made)

    def test_terms(self):
        z, sign, add = self.z, self.z.BitVecVal(1 << 31, 32), lambda on, *a: on.ieee("fadd", 32, a or (self.x, self.y))
        part = lambda hi, lo: lambda on: z.Extract(hi, lo, add(on))  # noqa: E731
        fine = {"stored whole": lambda on: {("d", 0): add(on)}, "with another sign": lambda on: {("d", 0): add(on) ^ sign}, "without a sign": lambda on: {("d", 0): add(on) & (1 << 31) - 1},
                "byte by byte": lambda on: {("d", k): part(8 * k + 7, 8 * k)(on) for k in range(4)}, "nothing calculated": lambda on: {("d", 0): self.x ^ 0x55},
                "two in one": lambda on: {("d", 0): z.Concat(add(on), add(on, self.y, self.y))}, "again in a sum": lambda on: {("d", 0): add(on, add(on), self.y)},
                "chosen": lambda on: {("d", 0): z.If(self.x == 0, add(on), self.y)}}
        seen = {"xor": lambda on: {("d", 0): add(on) ^ 0x55}, "shifted": lambda on: {("d", 0): z.LShR(add(on), 31)}, "a part": lambda on: {("d", 0): part(15, 0)(on)},
                "bytes in another order": lambda on: {("d", k): part(31 - 8 * k, 24 - 8 * k)(on) for k in range(4)}, "added": lambda on: {("d", 0): add(on) + 1},
                "one byte is missing": lambda on: {("d", k): part(8 * k + 7, 8 * k)(on) for k in range(3)}, "it decides": lambda on: {("d", 0): z.If(add(on) == 0, self.x, self.y)},
                "a bit field": lambda on: {("d", 0): z.Concat(z.Extract(30, 0, add(on)), z.BitVecVal(0, 1))}}
        for want, cases in ((False, fine), (True, seen)):
            for name, stored in cases.items():
                with self.subTest(name):
                    self.assertEqual(self.decide(stored), want)
        self.assertTrue(self.decide(lambda on: {("d", 0): self.x}, add))  # an address, or a condition

    def test_loops(self):
        _, loops = compiled()
        self.assertEqual({f for f, (t, *_) in loops.items() if self.turns.turn_observes_nan_payload(t)}, SEEN)
        self.assertEqual({f for f, x in loops.items() if B.build_blackboard(x[-1]).fp.nan_payload_observed}, SEEN)


class Blocks(unittest.TestCase):
    """Loops from Rust, with the machine code that LLVM made for blocks of several turns."""

    def test_planned(self):
        """All proofs of the planner: every loop is proved by both solvers, but for the two that show the bits of a result to integers."""
        from pare_opt_x86_ext import planner
        paths, loops = compiled()
        self.assertEqual(set(loops), set(re.findall(r"^    (\w+)\(", LOOPS, re.M)))
        entries, evidence, rows = planner.make(*paths, None, None, force="any")
        rows = {r["function"]: r for r in rows}
        for f, r in sorted(rows.items()):
            fp = next((p["fp"] for p in r.get("proofs", ()) if "fp" in p), {})
            print(f"\n{f:11} {'proved, ' + fp.get('nan', '') + ', ' + '; '.join(fp.get('lemmas', ())) if not r['why'] else 'refused: ' + r['why'][:90]}", end="")
            self.assertEqual(bool(r["why"]), f in SEEN, (f, r["why"]))
            if f not in SEEN:
                self.assertEqual(fp["nan"], "any NaN for a NaN")
        print()
        self.assertEqual({e["function"] for e in entries}, set(rows) - SEEN)

    def test_both_solvers(self):
        """The same questions put to each of the two: with the lemmas all are `unsat`, and the loops of NEW have one that is `sat` for both without."""
        _, loops = compiled()
        for f in ("sub4", "eighth4", "fnma4", "fnma8", *sorted(NEW)):
            turn, _, spec, code, _ = loops[f]
            with self.subTest(f):
                got = answers(turn, spec, code, True)
                self.assertEqual(set(got.values()), {("unsat", "unsat")})
                if f in NEW:
                    self.assertIn("sat", {a for a, _ in answers(turn, spec, code, False).values()})

    def test_somebody_looks(self):
        """Without the lemmas, which they may not use, both loops that look at the bits have a question that is not `unsat`."""
        from pare_opt_x86_ext import turns
        _, loops = compiled()
        for f in sorted(SEEN):
            turn, _, spec, code, _ = loops[f]
            with self.subTest(f):
                self.assertTrue(turns.turn_observes_nan_payload(turn))
                self.assertIn("sat", {a for a, _ in answers(turn, spec, code, False).values()})
                with self.assertRaises(Exception):  # and nobody gets them by asking
                    answers(turn, spec, code, True)

    def test_when_the_observer_says_yes(self):
        """The one switch: if a turn counts as one that looks, nothing but bits is compared, and the loops of NEW are refused again."""
        from pare_opt_x86_ext import proofs, turns
        _, loops = compiled()
        for f in sorted(NEW):
            turn, text, spec, code, _ = loops[f]
            with self.subTest(f), mock.patch.object(turns, "turn_observes_nan_payload", lambda t: True), mock.patch.object(proofs, "remembered", lambda name, subject, prove, files=None: prove()):
                r = proofs.block(text, spec, code)
                self.assertFalse(r.verified)
                self.assertEqual(r.details["fp"], {"nan": "bit for bit", "lemmas": []})

    def test_wrong_code(self):
        """The block of one loop is no block of another, whatever the lemmas allow: (x + y) + y is not x + (y + y), and x + y is not x - y. The two
        read and write the same places, so that the only thing that is wrong is the number. Bitwuzla has an input for it."""
        _, loops = compiled()
        for f, other in (("left4", "right4"), ("right4", "left4"), ("plus8", "minus8"), ("minus8", "plus8")):
            turn, _, spec, code, _ = loops[f]
            _, _, theirs, wrong, _ = loops[other]
            with self.subTest(f, other=other):
                self.assertEqual((spec["lanes"], spec["numbers"]), (theirs["lanes"], theirs["numbers"]))
                self.assertEqual(set(answers(turn, spec, code, True).values()), {("unsat", "unsat")})
                self.assertIn("sat", {a for a, _ in answers(turn, spec, wrong, True).values()})


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # no core files
    unittest.main(argv=argv)


if __name__ == "__main__":
    main(sys.argv[:])
