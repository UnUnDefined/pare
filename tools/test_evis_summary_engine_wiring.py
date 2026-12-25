#!/usr/bin/env python3
"""Tests of WG-5: what the layers below know reaches the planners, the router asks for the passes of Wave G, and Engine A follows a call into a small function.

    python3 /home/micah/work/pare-ood/pare_slot.py --slots 2 -- python3 -B tools/test_evis_summary_engine_wiring.py [Class ...]

    Context    blackboards, summaries and their digest in `_context.PlanContext`, and planners that take them or do not
    Adapters   the candidates of Wave G, and the front of a scan
    Router     every loop that a planner of Wave G can take is asked about. Each suite of Wave G in its own process
    Callees    loops that call a function: turn, machine code, results.
    Refused    what may not stand in place of its call, and turns with something wrong in them
    Audit      F-01 to F-07 of the review of this work: what once got through
    Sanitized  the same loops with a library that watches its memory

Classes do not depend on each other and may run side by side: the library is built once, under a lock.
"""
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
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

BASE = ROOT / "target/wg-5-test"

import test_evis_vec_plugin as T  # noqa: E402  how `opt` runs with the library
from evis_contract import blackboard, summaries, summary_verify  # noqa: E402
from evis_opt import _context, adapters, arbiter, plan_schema, types, vec  # noqa: E402
from evis_opt.types import CostVector, LoopFacts, OptCandidate  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_contract import region as regions  # noqa: E402
from pare_opt_x86_ext import kernels, machine, planner, strided_planner, turns, walker_planner, walker_turn  # noqa: E402

once = functools.lru_cache(None)
EARLY = "optimizer_early"

T.WORK = BASE / f"work-{os.getpid()}"


def setUpModule():
    """Whichever test comes first, and however it was started: it may put something there"""
    T.WORK.mkdir(parents=True, exist_ok=True)


# -- loops that call -------------------------------------------------------------------------------------------------------------------
# All of them are f(d, s, t, n, k): they write at d and read at s and t.

RUST = """
#![crate_type = "lib"]
macro_rules! loops { ($($name:ident $d:ty, $s:ty, |$to:ident, $x:ident, $y:ident, $k:ident| $e:expr;)*) => { $(#[no_mangle]
pub unsafe extern "C" fn $name($to: *mut $d, $x: *const $s, $y: *const $s, n: usize, $k: u32) { for i in 0..n { let ($to, $x, $y) = ($to.add(i), $x.add(i), $y.add(i)); $e } })* } }

macro_rules! own { ($($name:ident $t:ty, |$d:ident, $x:ident, $y:ident| $e:expr;)*) => { $(#[no_mangle] // Rust says of these that they are apart
pub unsafe fn $name($d: &mut [$t], $x: &[$t], $y: &[$t]) { for (($d, $x), $y) in $d.iter_mut().zip($x).zip($y) { $e } })* } }
macro_rules! rounds { ($y:ident $($c:literal)*) => { $($y = ($y ^ $y >> 7).rotate_left(5).wrapping_sub($c);)* } }

// whole numbers, and a way that data chooses. The contract of a loop has `level` in it, but `rounds` is too large for that
#[inline(never)] fn rounds(x: u32) -> u32 { let mut y = x; rounds!(y %SOME%); y }
#[inline(never)] fn level(x: u8) -> u8 { match x { 0..=31 => 1, 32..=99 => x / 2, 100 => 7, _ => x ^ 0x55 } }
// numbers with a point, each operation rounded by itself
#[inline(never)] fn blend(a: f32, b: f32) -> f32 { let d = b - a; let e = a + d * 0.3; e * e - d / 3.5 + (a * b).sqrt() }
#[inline(never)] fn bits(a: f32, b: f32) -> u32 { (a + b).to_bits().rotate_left(3) } // looks at the bits of a NaN
#[inline(never)] fn curve(x: f64, y: f64) -> f64 { x.mul_add(y, 0.25).mul_add(x, -1.5).mul_add(x - y, y) }
#[inline(never)] unsafe fn dot(a: *const [f32; 4], b: *const [f32; 4]) -> f32 { let (a, b) = (&*a, &*b); a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] }
// what comes back is written through a pointer that the caller passes
#[inline(never)] unsafe fn turned(out: *mut [f32; 2], a: *const [f32; 2], b: *const [f32; 2]) {
    let (a, b) = (*a, *b); (*out) = [b[0].mul_add(a[0], -(a[1] * b[1])), b[0].mul_add(a[1], a[0] * b[1])]
}
#[inline(never)] fn spread(x: u32, k: u32) -> [u32; 5] { [x ^ k, x >> 3, x.wrapping_mul(k), x & 0xFF00FF, x | 1] }
// matrices
#[inline(never)] unsafe fn mul4(out: *mut [f32; 16], a: *const [f32; 16], b: *const [f32; 16]) {
    let (a, b) = (&*a, &*b);
    let e = |i: usize, j: usize| b[4 * j].mul_add(a[i], b[4 * j + 1].mul_add(a[4 + i], b[4 * j + 2].mul_add(a[8 + i], b[4 * j + 3] * a[12 + i])));
    *out = [e(0, 0), e(1, 0), e(2, 0), e(3, 0), e(0, 1), e(1, 1), e(2, 1), e(3, 1), e(0, 2), e(1, 2), e(2, 2), e(3, 2), e(0, 3), e(1, 3), e(2, 3), e(3, 3)]
}
#[inline(never)] unsafe fn inv2(out: *mut [f64; 4], a: *const [f64; 4]) {
    let [a, b, c, d] = *a; let r = 1.0 / (a * d - b * c); *out = [d * r, -b * r, -c * r, a * r]
}
#[inline(never)] unsafe fn inv4(out: *mut [f64; 16], m: *const [f64; 16]) {
    let m = &*m;
    let s0 = m[0] * m[5] - m[4] * m[1]; let s1 = m[0] * m[6] - m[4] * m[2]; let s2 = m[0] * m[7] - m[4] * m[3];
    let s3 = m[1] * m[6] - m[5] * m[2]; let s4 = m[1] * m[7] - m[5] * m[3]; let s5 = m[2] * m[7] - m[6] * m[3];
    let c5 = m[10] * m[15] - m[14] * m[11]; let c4 = m[9] * m[15] - m[13] * m[11]; let c3 = m[9] * m[14] - m[13] * m[10];
    let c2 = m[8] * m[15] - m[12] * m[11]; let c1 = m[8] * m[14] - m[12] * m[10]; let c0 = m[8] * m[13] - m[12] * m[9];
    let r = 1.0 / (s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0);
    *out = [(m[5] * c5 - m[6] * c4 + m[7] * c3) * r, (-m[1] * c5 + m[2] * c4 - m[3] * c3) * r, (m[13] * s5 - m[14] * s4 + m[15] * s3) * r, (-m[9] * s5 + m[10] * s4 - m[11] * s3) * r,
            (-m[4] * c5 + m[6] * c2 - m[7] * c1) * r, (m[0] * c5 - m[2] * c2 + m[3] * c1) * r, (-m[12] * s5 + m[14] * s2 - m[15] * s1) * r, (m[8] * s5 - m[10] * s2 + m[11] * s1) * r,
            (m[4] * c4 - m[5] * c2 + m[7] * c0) * r, (-m[0] * c4 + m[1] * c2 - m[3] * c0) * r, (m[12] * s4 - m[13] * s2 + m[15] * s0) * r, (-m[8] * s4 + m[9] * s2 - m[11] * s0) * r,
            (-m[4] * c3 + m[5] * c1 - m[6] * c0) * r, (m[0] * c3 - m[1] * c1 + m[2] * c0) * r, (-m[12] * s3 + m[13] * s1 - m[14] * s0) * r, (m[8] * s3 - m[9] * s1 + m[10] * s0) * r]
}
loops! {
    int_rounds u32, u32, |d, x, _y, _k| *d = rounds(*x);
    int_level u8, u8, |d, x, _y, _k| *d = level(*x);
    fp_blend f32, f32, |d, x, y, _k| *d = blend(*x, *y);
    fp_bits u32, f32, |d, x, y, _k| *d = bits(*x, *y);
    fp_curve f64, f64, |d, x, y, _k| *d = curve(*x, *y);
    fp_dot f32, [f32; 4], |d, x, y, _k| *d = dot(x, y);
    out_turned [f32; 2], [f32; 2], |d, x, y, _k| turned(d, x, y);
    out_spread u32, u32, |d, x, _y, k| { let r = spread(*x, k); *d = r[0] ^ r[1] ^ r[2].wrapping_add(r[3]) ^ r[4] };
    mat_mul4 [f32; 16], [f32; 16], |d, x, y, _k| mul4(d, x, y);
    mat_inv2 [f64; 4], [f64; 4], |d, x, _y, _k| inv2(d, x);
    mat_inv4 [f64; 16], [f64; 16], |d, x, _y, _k| inv4(d, x);
}
own! {
    own_turned [f32; 2], |d, x, y| turned(d, x, y);
    own_inv4 [f64; 16], |d, x, _y| inv4(d, x);
}
""".replace("%SOME%", " ".join(str(0x9E3779B1 * i & 0x7FFFFFFF) for i in range(1, 43)))
FLAGS = "calls,undef,float,blocks,function,locs,acyclic=400"


def look(source, name):
    """(folder of contracts, folder of the survey) of one run"""
    d = T.fresh(name)
    for x in ("contracts", "survey"):
        (d / x).mkdir()
    T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=default<O3>", "-disable-output", source, env={"EVIS_CONTRACT_OUT": d / "contracts", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": FLAGS,
                                                                                                    "EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec"})
    return d / "contracts", d / "survey"


def each(f):
    """One answer for each source. `calls` is the one that nobody has to name."""
    kept = functools.lru_cache(None)(f)
    return lambda which="calls": kept(which)


@each
def surveyed(which="calls"):
    """(bitcode, contracts, survey) of the loops above"""
    path = T.WORK / f"{which}.rs"
    path.write_text({"calls": RUST, "refused": REFUSED}[which])
    bc = T.bitcode(path)
    return (bc, *look(bc, f"{which}.seen"))


@each
def context(which="calls"):
    return _context.load(surveyed(which)[1])


@each
def seen(which="calls"):
    """function -> (loop of the survey, its turn, hash of its function, module)"""
    return {x["function"]: (x, m["turns"].get(x.get("turn")), m["functions"][x["function"]], m) for m in kernels.survey(surveyed(which)[2] / "vec") for x in m["loops"]}


@each
def contracts_of(which="calls"):
    """function -> the contract of its loop"""
    return {c["metadata"]["function"]: c for c in context(which).regions if c["kind"] == "loop" and c["metadata"].get("header_block") == seen(which).get(c["metadata"]["function"], ({"header": None},))[0]["header"]}


def callee(which, name):
    """The id of the region of a Rust function"""
    return next(c["metadata"]["region_id"] for c in context(which).regions if c["kind"] == "acyclic_function" and c["metadata"]["demangled"].endswith(f"::{name}"))


def ask_vec(survey):
    return vec.candidates(surveyed()[1], survey, int(os.environ.get("EVIS_WORKERS", "2")))


@once
def found():
    """function -> the candidate that Engine A has for its loop, from the survey to the adapter, by the way that a compilation takes"""
    return {c.function: c for c in ask_vec(surveyed()[2])}


# -- Context ------------------------------------------------------------------------------------------------------------------------------

class Context(unittest.TestCase):
    def test_what_is_kept(self):
        """Each region has its blackboard, and its summary unless it can come back to itself. Functions are found by name if they write nothing but through arguments."""
        for which in ("calls", "refused"):
            ctx = context(which)
            by = {summaries.region_key(c): (c, bb, s) for c, bb, s in summaries.bottom_up(ctx.regions, {})}
            self.assertEqual(set(ctx.blackboards), set(by))
            self.assertEqual({k: s.digest for k, s in ctx.summaries.items()}, {k: s.digest for k, (_, _, s) in by.items() if s is not None})
            for c in ctx.regions:
                self.assertEqual(ctx.blackboard(c).digest, blackboard.digest_of(c))
        ctx, name = context("refused"), lambda x: next(c["metadata"]["function"] for c in ctx.regions if c["metadata"]["demangled"].endswith(f"::{x}"))
        s = next(s for (_, r), s in ctx.summaries.items() if r == callee("refused", "deep"))  # layer 1 stops where a function calls itself, so nothing is known about it
        self.assertEqual((s.pure, s.bounded, s.can_panic, set(s.writes_args)), (False, False, True, {-1}))
        self.assertNotIn(name("deep"), ctx.summaries_by_fn)
        self.assertNotIn(name("big_noted"), ctx.summaries_by_fn)  # writes to a static
        self.assertIn(-1, next(s for (_, r), s in ctx.summaries.items() if r == callee("refused", "big_noted")).writes_args)
        s = context().summaries_by_fn[next(c["metadata"]["function"] for c in context().regions if c["metadata"]["demangled"].endswith("::inv4"))]
        self.assertEqual((s.pure, s.bounded, s.can_panic, set(s.writes_args)), (False, True, False, {0}))

    def test_a_cycle(self):
        """Regions that run each other have no summary, neither of them, and a planner does not go in there. Whoever is not in the cycle keeps its own."""
        path, name = T.fresh("cycle"), callee("calls", "inv4")
        (source,) = surveyed()[1].glob("*.jsonl")
        some = [json.loads(line) for line in source.read_text().splitlines()]
        by = {c["metadata"]["region_id"]: c for c in some if "region_id" in c.get("metadata", {})}
        by[name]["effects"][0] = {**by["mat_inv4#L0"]["effects"][0], "callee": name}  # it calls itself
        (path / source.name).write_text("".join(json.dumps(c) + "\n" for c in some))
        ctx = _context.load(path)
        self.assertEqual({r for _, r in ctx.blackboards}, set(by))
        self.assertEqual({r for _, r in ctx.summaries}, set(by) - {name})
        self.assertEqual(vec.why_not(ctx.region(next(c for c in ctx.regions if c["kind"] == "loop")), name), "a function that nobody can vouch for")

    def test_a_region_knows_what_it_runs(self):
        ctx, c = context(), contracts_of()["mat_inv4"]
        r = ctx.region(c)
        self.assertEqual(set(r.child_summaries), {callee("calls", "inv4")})
        x = summary_verify.vouch(r, callee("calls", "inv4"))
        self.assertEqual((x.child.digest, x.summary.digest), (r.regions[x.child.id].digest,) * 2)
        self.assertEqual(ctx.region(contracts_of()["int_level"]).child_summaries, {})  # layer 1 has written that function out

    def test_what_old_answers_depend_on(self):
        """Another summary is another question, and the same one is the same"""
        ctx = context()
        (key, s), before = next(iter(sorted(ctx.summaries.items()))), _context.depends(ctx)
        other = dataclasses.replace(ctx, summaries={**ctx.summaries, key: dataclasses.replace(s, can_panic=not s.can_panic)})
        self.assertEqual(_context.depends(dataclasses.replace(ctx)), before)
        self.assertNotEqual(_context.depends(other), before)

    def test_planners_old_and_new(self):
        ctx = context()
        self.assertEqual(_context.knowing(lambda contracts, survey: 0, ctx), {})
        self.assertEqual(_context.knowing(lambda contracts, survey, *, summaries: 0, ctx), {"summaries": ctx.summaries})
        self.assertEqual(set(_context.knowing(lambda contracts, blackboards=None, summaries=None: 0, ctx)), {"summaries", "blackboards"})
        self.assertEqual(_context.knowing(lambda *a, **k: 0, ctx), {})  # whoever takes everything has not said that it knows what this is
        got, real = [], planner.make

        def make(contracts, survey, workers=None, only=None, force=None, summaries=None, blackboards=None, turn_of=None):
            got.append((summaries, blackboards))
            return real(contracts, survey, workers, lambda x: False, force)
        with mock.patch.object(planner, "make", make), mock.patch.object(_context, "remembered", lambda kind, about, names, work, **k: work(names)):
            ask_vec(surveyed()[2])
        self.assertTrue(got and all(a is ctx.summaries and b is ctx.blackboards for a, b in got), len(got))


# -- Adapters -----------------------------------------------------------------------------------------------------------------------------

class Adapters(unittest.TestCase):
    LOOP = LoopFacts(False, 1, 1, False)

    def candidate(self, engine, kind, params, **cost):
        cost = CostVector(**{**dict(scalar_uops_per_turn=20, kernel_uops_per_turn=2, entry_overhead_uops=9, peel_turns=0, min_turns=16, code_size_bytes=200, outlined=False), **cost})
        return OptCandidate(engine, kind, "m", "f", "OptimizerEarly", "1" * 64, 3, "f#L0", "", params, cost, "2" * 64, {}, self.LOOP)

    def test_wave_g(self):
        """Each takes its own kind with all that the plugin asks for, and nothing else"""
        a = self.candidate
        for take, engine, kind, params, front in WAVE_G:
            with self.subTest(take.__name__):
                good = a(engine, kind, params, short_exit_uops=front)
                self.assertEqual(plan_schema._bad_params(types.PLACES[engine, kind][2], params), None)
                (c,) = take([good])
                self.assertEqual((c.params, c.proof_id, c.cost.short_exit_uops), (good.params, good.proof_id, front))
                for k in params:
                    with self.assertRaises(adapters.AdapterError):
                        take([a(engine, kind, {x: v for x, v in params.items() if x != k})])
                with self.assertRaises(adapters.AdapterError):
                    take([a("evis_vec", "copy", params)])

    def test_what_shows_only_here(self):
        """Bytes in the function and in the helper, the stack of a function that called nothing, and what the planners do not count"""
        from evis_opt.adapters import STUB

        def taken(take, engine, kind, params, evidence=None, leaf=False, **cost):
            c = dataclasses.replace(self.candidate(engine, kind, params, **cost), evidence=evidence or {}, loop=dataclasses.replace(self.LOOP, is_leaf=leaf))
            (c,) = take([c])
            return c.cost.short_exit_uops, c.cost.inline_bytes, c.cost.helper_bytes, c.cost.has_runtime_backoff
        scan, varint, dynout = ((f, "evis_seq", k) for f, k in ((adapters.from_subset_scan, "subset_scan"), (adapters.from_varint, "varint_decode"), (adapters.from_dynout, "lanes")))
        dynout = (dynout[0], "evis_vec", "lanes")
        nib = adapters.CLASS["nib"][1]
        for short in (0, 2, 5, 8):  # what the planner says stays
            self.assertEqual(taken(*scan, SCAN, outlined=True, short_exit_uops=short), (short, 200, nib, False))
            self.assertEqual(taken(*scan, SCAN, outlined=True, short_exit_uops=short, leaf=True), (short + 2, 200, nib, False))
        self.assertTrue(taken(*scan, {**SCAN, "first": 8, "ask": 8, "cap": 64}, outlined=True, short_exit_uops=0)[3])
        for params, leaf, want in ((SUM, False, 3), (SUM, True, 5), (STORE, False, 9), (STORE, True, 9)):  # numbers that are stored: the stack is in the 9
            self.assertEqual(taken(*varint, params, leaf=leaf, outlined=True, short_exit_uops=9 if params is STORE else 3), (want, STUB, 200, False))
        for mode, forks, want, backoff in (("compact", 0, 2, False), ("compact", 2, 5, False), ("expand", 0, 2, False), ("expand", 1, 5, True), ("copy", 1, 2, False), ("blocks", 1, 2, False)):
            self.assertEqual(taken(*dynout, {**TURN, "dynout": {"mode": mode}}, {"forks": forks}, leaf=True, short_exit_uops=2), (want, 200, 0, backoff), (mode, forks))
        self.assertEqual(taken(*dynout, {**TURN, "dynout": {"mode": "blocks", "apart_first": 2}}, short_exit_uops=2)[0], 2 + 2 * adapters.APART)
        self.assertEqual(taken(*dynout, {**TURN, "dynout": {"mode": "copy"}}, outlined=True, leaf=True, short_exit_uops=2), (4, STUB, 200, False))
        for where in ({"params": {"backoff": 1}}, {"dynout": {"backoff": True}}, {"evidence": {"backoff": 256}}):
            params = {**TURN, "dynout": {"mode": "compact", **where.get("dynout", {})}, **where.get("params", {})}
            self.assertTrue(taken(*dynout, params, where.get("evidence"), short_exit_uops=2)[3], where)
        walker = {**TURN, "walker": 1, "again": 1}
        self.assertEqual([taken(adapters.from_walker, "evis_vec", "lanes", walker, {"cursors": 1, "backoff": x}, short_exit_uops=2)[3] for x in (0, 1)], [False, True])

    def test_the_length_comes_first(self):
        """`from_dynout` counts nothing for areas that may overlap, because blocks ask for the length before that. Here is where it would show if the plugin did it the other way round"""
        text = (ROOT / "llvm-plugin/evis/evis_vec_dynout.cpp").read_text()
        body = text[text.index("Ways3 lengthFirst("):]
        body = body[:body.index("\n}\n")]
        self.assertLess(body.index("CreateICmpULT(Len, I32)"), body.index("emitForwardApart("))

    def test_the_front_of_a_scan(self):
        """What stands in front is counted: the turns that are done one by one, and the bytes of their copies"""
        from evis_opt.adapters import LENGTH_TEST, _copies
        self.assertEqual(LENGTH_TEST, 2)
        self.assertEqual(_copies(0, 7), 0)
        self.assertLess(_copies(2, 7), _copies(9, 7))

    def test_functions_in_turns(self):
        """`from_callee_vec` finds those entries and no other, and refuses a function without a digest"""
        entries = [{"function": f, "ir": "1" * 64, "hook": "optimizer_early", "region": f"{f}#L0", "header": 2, "kind": "lanes", "lanes": 8, "turn": "3" * 64, "proof": p * 64} for f, p in (("f", "4"), ("g", "5"))]
        x = {"cost": 2, "steps": 20, "proofs": [], "turn_proof": {"contract": "6" * 64}}
        for digest in ("7" * 64, ""):
            path = Path(tempfile.mkdtemp(dir=T.WORK)) / "p.json"
            kernels.write_plan(path, entries)
            path.with_suffix(".proofs.json").write_text(json.dumps({"entries": {"4" * 64: {**x, "callees": [{"function": "h", "digest": digest}]}, "5" * 64: x}, "loops": []}))
            if digest:
                self.assertEqual([c.function for c in adapters.from_callee_vec(path)], ["f"])
            else:
                self.assertRaises(adapters.AdapterError, adapters.from_callee_vec, path)


SCAN = {"loads": ["4:0"], "class": "nib", "tables": ["00" * 16], "set": "f" * 60 + "0000", "copy": "none", "min": 32}
SUM, STORE = ({"loads": ["4:0"], "sink": sink, "width": 64, "kernel": "5" * 64, "min": 16} for sink in ("sum_add", "decode_u64"))
TURN = {"lanes": 8, "turn_sha256": "3" * 64, "min": 16}
WAVE_G = (  # adapter, engine, kind, what the plugin asks for, uops of a run that is too short
    (adapters.from_subset_scan, "evis_seq", "subset_scan", SCAN, 2),
    (adapters.from_varint, "evis_seq", "varint_decode", SUM, 3),
    (adapters.from_varint, "evis_seq", "varint_decode", STORE, 9),
    (adapters.from_coldexit, "evis_vec", "lanes", {**TURN, "cold": {"exits": 1}, "again": 0}, None),
    (adapters.from_dynout, "evis_vec", "lanes", {**TURN, "dynout": {"mode": "filter"}}, None),
)


# -- Router -------------------------------------------------------------------------------------------------------------------------------

def wave(suite):
    """What the library of a Wave G suite can take, against what the router asks. Each in a process of its own."""
    asked = {"dynout": "vec.dynout", "coldexit": "vec.coldexit", "varint": "seq.varint", "subset": "seq.subset_scan"}[suite]
    seen = []  # (contracts, {(function, header)})
    if suite == "dynout":
        import test_evis_vec_dynout as X
        d = X.fresh("wg5-source")
        (d / "loops.rs").write_text(X.RUST)
        X.run(["rustc", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ccodegen-units=1", "-Cno-vectorize-loops", "-Cno-vectorize-slp", "-Cllvm-args=-unroll-threshold=0 -unroll-runtime=false -unroll-allow-partial=false",
               "--emit=llvm-ir", d / "loops.rs", "-o", d / "loops.ll"])
        for name, text in {"cursors": X.module(*X.every_cursor().values()), "copies": X.module(*X.copies().values()), "rust": (d / "loops.ll").read_text()}.items():
            c, s = X.look(f"wg5-{name}", text)
            seen.append((c, {(x["function"], x["header"]) for m in kernels.survey(s) for x in m["loops"] if "turn" in x}))
    elif suite == "coldexit":
        import test_evis_vec_coldexit as X
        c, s = X.look("wg5-all", X.module(*X.ALL.values()))
        seen.append((c, {(x["function"], x["header"]) for m in kernels.survey(s / "coldexit") for x in m["loops"] if "turn" in x}))
        d = X.fresh("wg5-rs")
        (d / "in.rs").write_text(X.PROGRAM), (d / "c").mkdir(), (d / "s").mkdir()
        X.run(["rustc", "--edition=2021", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ccodegen-units=1", "--cap-lints=allow", d / "in.rs", "-o", d / "x", f"-Zllvm-plugins={X.evis()}"],
              {"EVIS_CONTRACT_OUT": d / "c", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": X.FLAGS, "EVIS_SURVEY": d / "s", "EVIS_SURVEY_ENGINES": "vec"})
        seen.append((d / "c", {(x["function"], x["header"]) for m in kernels.survey(d / "s/vec/coldexit") for x in m["loops"] if "turn" in x}))
    elif suite == "varint":
        import test_evis_seq_varint as X
        from pare_opt_x86 import varint_planner
        c, s = X.built().looked
        seen.append((c, {(f, x["header"]) for _, _, f, _, x in varint_planner.surveyed(s) if not x.get("why")}))
    else:
        import test_evis_subset_scan as X
        from pare_opt_parsers import subset_scan
        d = X.look("wg5-loops", X.rust())
        seen.append((d / "contracts", {(c["metadata"]["function"], c["metadata"]["header_block"]) for c, _, _ in subset_scan.gather(d / "contracts", d / "survey")[0]}))
    out = {"loops": 0, "missed": [], "regions": 0, "asked": 0}
    for folder, want in seen:
        ctx = _context.load(folder)
        plans = {(f, h): ps for (f, _, h), ps in ctx.routes.items()}
        out["loops"] += len(want)
        out["missed"] += [[f, h] for f, h in sorted(want) if (f, h) in plans and not any(asked in p.sub_passes for p in plans[f, h])]
        out["regions"] += sum(map(len, ctx.routes.values()))
        out["asked"] += sum(asked in p.sub_passes for ps in ctx.routes.values() for p in ps)
    print("WAVE " + json.dumps(out))


class Router(unittest.TestCase):
    def test_no_loop_of_wave_g_is_missed(self):
        def ask(suite):
            r = T.run([sys.executable, "-B", __file__, "--wave", suite], {"EVIS_WORKERS": 1, "PATH": os.environ["PATH"]})
            return json.loads(next(x for x in r.stdout.splitlines() if x.startswith("WAVE "))[5:])
        suites = ("dynout", "coldexit", "varint", "subset")
        for suite, said in zip(suites, T.together(*(functools.partial(ask, s) for s in suites))):
            print(f"  {suite}: {said['loops']} loops that the plugin can take, {said['asked']} of {said['regions']} regions are asked about", file=sys.stderr)
            self.assertGreater(said["loops"], 10, suite)
            self.assertEqual(said["missed"], [], suite)

    def test_loops_with_functions(self):
        """Calls of known functions do not keep a loop from Engine A, whether layer 1 has written the function out or not"""
        ctx = context()
        for f, (x, *_) in seen().items():
            self.assertTrue(ctx.permits("vec", f, EARLY, x["header"]), f)
        for f, want in (("mat_inv4", True), ("int_rounds", True), ("fp_blend", False)):
            self.assertEqual(ctx.blackboard(contracts_of()[f]).has_pure_summarized_callee, want, f)


# -- Callees ------------------------------------------------------------------------------------------------------------------------------

WHOLE = ("int_level", "int_rounds", "fp_bits")
FLOATS4 = ("fp_blend", "fp_dot", "out_turned", "own_turned", "mat_mul4")
FLOATS8 = ("fp_curve", "mat_inv2", "mat_inv4", "own_inv4")
SIZES = {"int_level": (1, 1), "int_rounds": (4, 4), "fp_bits": (4, 4), "fp_blend": (4, 4), "fp_curve": (8, 8), "fp_dot": (4, 16), "out_turned": (8, 8), "own_turned": (8, 8), "own_inv4": (128, 128), "out_spread": (4, 4), "mat_mul4": (64, 64), "mat_inv2": (32, 32),
         "mat_inv4": (128, 128)}  # bytes that a turn writes at d, and that it reads at s and at t


class Data:
    """Memory for f(d, s, t, n, k), filled with numbers of all kinds"""

    def __init__(self, name, n, rng, near=None):
        self.name, self.n, (to, of) = name, n, SIZES[name]
        a, b = to * n + 64, of * n + 64
        one = lambda size: b"".join(self.number(rng) for _ in range(size // 8 + 1))[:size]  # noqa: E731
        self.first = one(a + 2 * b) if near is None else one(a + b + 256)
        self.at = (32, a + 32, a + b + 32) if near is None else (128, 128 + near, 128 + near)  # areas in one piece of memory, perhaps on top of each other
        self.k = rng.getrandbits(32)

    def number(self, rng):
        special4 = (0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000 | rng.getrandbits(20), 0xFFC00000 | rng.getrandbits(20), 1, 0x3F800000)
        special8 = (0, 1 << 63, 0x7FF0 << 48, 0xFFF0 << 48, 0x7FF8 << 48 | rng.getrandbits(40), 0xFFF8 << 48 | rng.getrandbits(40), 1, 0x3FF0 << 48)
        if self.name in FLOATS8:
            return struct.pack("<Q", rng.choice(special8)) if rng.random() < 0.02 else struct.pack("<d", rng.gauss(0, 3))
        if self.name in FLOATS4 or self.name == "fp_bits":
            return b"".join(struct.pack("<I", rng.choice(special4)) if rng.random() < 0.04 else struct.pack("<f", rng.gauss(0, 3)) for _ in range(2))
        return rng.randbytes(8)

    def run(self, library):
        memory = ctypes.create_string_buffer(self.first, len(self.first))
        d, s, t = (ctypes.c_void_p(ctypes.addressof(memory) + x) for x in self.at)
        n, k = ctypes.c_size_t(self.n), ctypes.c_uint32(self.k)
        f = getattr(library, self.name)
        f.restype = None
        f(d, n, s, n, t, n) if self.name.startswith("own_") else f(d, s, t, n, k)
        return memory.raw


def alike(name, x, y):
    """Byte for byte, except that a result that is not a number may be any other one that is not. Not where the bits of a NaN are looked at."""
    if x == y:
        return True
    if name in WHOLE or name == "out_spread":
        return False
    code, size = ("d", 8) if name in FLOATS8 else ("f", 4)
    return all(a == b or all(math.isnan(struct.unpack(code, z)[0]) for z in (a, b)) for i in range(0, len(x), size) for a, b in [(x[i:i + size], y[i:i + size])])


class Callees(unittest.TestCase):
    # What WG-5 has timed against the call, for 16, 64 and 1000 turns (docs/wave_g_t5_summary_wiring_report.md)
    TIMED = {"mat_inv2": (32, (0.87, 0.92, 0.78), False), "mat_inv4": (8, (1.10, 1.15, 1.07), True), "mat_mul4": (8, (0.37, 0.21, 0.45), False)}

    def test_what_a_function_costs(self):
        """The numbers of `vec.after_slp`: its ratio says within 15% what was timed for the two inverses, and lies between the times of the product. By that the rule decides."""
        contracts, survey = surveyed()[1:]
        turns_ = {x["function"]: (x, turns.Turn(turn["text"])) for _, x, turn, *_ in planner.gather(contracts, survey / "vec")}
        spills = vec.stacks(survey / "vec", {(x["function"], x["header"]) for x, _ in turns_.values()})
        for f, (lanes, timed, pays) in self.TIMED.items():
            x, turn = turns_[f]
            code = next(codes[b["name"]] for _, y, t, codes, *_ in planner.gather(contracts, survey / "vec") if y["function"] == f for b in t["blocks"] if isinstance(b, dict) and b["lanes"] == lanes)
            cost, spill = machine.cost(code, len(turn.streams)) / lanes, spills[f, x["header"], lanes]
            self.assertEqual(spill, vec.stack_ops(code))
            scalar, kernel = adapters.block_cost(x["steps"], cost, lanes, spill, vec.after_slp(turn))
            said, middle = scalar / kernel / 1.4, sorted(timed)[1]
            if f != "mat_mul4":
                self.assertLess(abs(said / middle - 1), 0.15, (f, said))
            self.assertTrue(min(timed) * 0.95 <= said <= max(timed) * 1.05, (f, said))
            self.assertEqual(scalar >= 1.5 * kernel and scalar - kernel >= 4, pays, f)
            print(f"  {f}: {scalar} uops against {kernel:.1f}, {said:.2f}x, timed {min(timed)} to {max(timed)}", file=sys.stderr)
        self.assertEqual({f for f, (_, t) in turns_.items() if vec.after_slp(t) is not None}, {"mat_inv2", "mat_inv4", "mat_mul4", "own_inv4"})  # the others store less than 16 bytes of results
        c = found()["mat_inv4"]
        self.assertEqual((c.cost.slp_uops, c.cost.spill_ops), (vec.after_slp(turns_["mat_inv4"][1]), spills["mat_inv4", c.header_block, c.params["lanes"]]))
        self.assertTrue(1.5 <= c.cost.steady < 1.7)
        self.assertEqual((found()["int_rounds"].cost.slp_uops, found()["int_rounds"].cost.spill_ops), (None, 0))

    def for_the_walker(self):
        """function -> (its contracts, loop, turn, blocks, machine code), for the loops that evis_vec_walker.cpp has made blocks for"""
        contracts, survey = surveyed()[1:]
        return {x["function"]: (known, x, turn, [b for b in turn["blocks"] if isinstance(b, dict)], codes) for known, x, turn, codes, *_ in walker_planner.gather(contracts, survey / "vec")}

    def test_the_walker_counts_the_same(self):
        """It gets the loops that `with_functions` has refused, so it has to know what that knows. What LLVM makes of the function and what a block keeps on the stack are the same
        numbers there, and the inverse of a 2x2 matrix and the product of 4x4 ones are refused for what they cost, before anything is proved."""
        contracts, survey = surveyed()[1:]
        plain = {x["function"]: turns.Turn(turn["text"]) for _, x, turn, *_ in planner.gather(contracts, survey / "vec")}
        ours = self.for_the_walker()
        self.assertLessEqual({"mat_inv2", "mat_mul4", "fp_blend", "int_rounds"}, set(ours))
        for f, (known, x, turn, blocks, codes) in ours.items():
            t, (contract,) = walker_turn.Turn(turn["text"]), known
            for b in blocks:
                c = walker_planner.price(t, x["steps"], b, codes, contract=contract)
                self.assertEqual((c.slp_uops, c.spill_ops), (vec.after_slp(plain[f]), vec.stack_ops(codes[b["name"]])), (f, b["lanes"]))
                self.assertEqual(c.scalar, x["steps"] if c.slp_uops is None else c.slp_uops)
                self.assertEqual(walker_planner.pays(c, contract), f not in ("mat_inv2", "mat_mul4") and c.scalar >= 1.5 * c.kernel_uops_per_turn, (f, b["lanes"]))
            why = walker_planner.considered(known, x, turn, codes, None, context().blackboards)[0]
            self.assertEqual(why, "not cheaper" if f in ("mat_inv2", "mat_mul4") else "", f)
            if f in ("mat_inv2", "mat_mul4"):  # by its steps alone each would pay
                self.assertIsNotNone(walker_planner.width(t, x["steps"], blocks, codes))

    def test_the_bar_of_the_walker(self):
        """That of `with_functions` for a loop with a function, see `test_the_bar_for_functions`, and for any other loop the one that it had"""
        about = lambda effects=(), inlined=(): {"metadata": {"inlined_calls": list(inlined)}, "effects": list(effects)}  # noqa: E731
        call, cost = {"kind": "fn_call", "callee": "g"}, lambda steps, kernel, **more: CostVector(steps, kernel, 9, 0, 16, 200, False, **more)
        for contract, steps, kernel, slp, fine in ((None, 9, 6, None, True), (about(), 9, 6, None, True), (about(), 9, 6.1, None, False), (about(), 8, 5.1, None, False),
                                                   (about([call]), 9, 6, None, False), (about([call]), 12, 8, None, True), (about([], [call]), 9, 6, None, False),
                                                   (about([], [call]), 31, 14.75, None, True), (about([], [call]), 31, 14.75, 16, False), (about([], [call]), 31, 8, 12, True)):
            self.assertEqual(walker_planner.pays(cost(steps, kernel, slp_uops=slp), contract), fine, (contract, steps, kernel, slp))
        (contract,), _, turn, *_ = self.for_the_walker()["mat_inv2"]
        t = walker_turn.Turn(turn["text"])
        alone, dead = vec.after_slp(t), {**contract, "metadata": {**contract["metadata"], "inlined_calls": []}}
        self.assertEqual(walker_planner.besides(t, contract, 3), {"spill_ops": 3, "slp_uops": alone})
        self.assertEqual(walker_planner.besides(t, contract, 0), {"slp_uops": alone})
        self.assertEqual(walker_planner.besides(t, dead, 3), {})  # nothing about a function in there
        no_turn_calls = walker_turn.Turn({**t.d, "callees": []})
        self.assertEqual(walker_planner.besides(no_turn_calls, {**dead, "effects": [call]}, 3), {"spill_ops": 3})
        self.assertEqual(walker_planner.besides(t, {**dead, "effects": [call]}, 3), {"spill_ops": 3, "slp_uops": alone})
        # What the walker does besides storing is not free for LLVM either: a sum of one of the numbers that are there anyway is one uop more
        number = next(i for i, n in enumerate(t.nodes) if n["op"] == "load")
        adds = walker_turn.Turn({**t.d, "folds": [{"mask": None, "node": number, "op": walker_turn.REASSOC, "phi": 1 << 20, "width": 64}]})
        self.assertEqual(walker_planner.besides(adds, contract, 0), {"slp_uops": alone + 1})

    def test_what_a_block_keeps_on_the_stack(self):
        """An argument that lies there because there were no more registers is none of it: in the loop it has one"""
        # mov rax, [rsp + 8]; vmovdqu ymm0, [rsi]; vmovdqu [rsp - 40], ymm0; vpaddb ymm0, ymm0, [rsp - 40]; vmovdqu [rdx], ymm0; ret
        code, names = bytes.fromhex("488b442408" "c5fe6f06" "c5fe7f4424d8" "c5fdfc4424d8" "c5fe7f02" "c3"), ["numbers", "stream0", "stream1", "a", "b", "c", "d"]
        self.assertEqual(walker_planner.measured(code, {"numbers": []}, names), (4, 2))
        self.assertEqual(walker_planner.cost(code, {"numbers": []}, names), 4)
        self.assertEqual(vec.stack_ops(code), 3)

    def entry(self, name, lanes):
        x, turn, ir, _ = seen()[name]
        self.assertIn(lanes, T.lanes_in(turn))
        return T.entry(name, ir, x["header"], "vec_lanes", lanes=lanes, turn_sha256=x["turn"])

    def same_results(self, name, chosen):
        """All of these are lowered, and what they write is what LLVM's own code for the same source writes"""
        source = surveyed()[0]
        out, said = T.rewrite(source, "default<O3>", name, T.plan(name, chosen, source=kernels.evis_digest()))
        self.assertEqual({(f, a) for f, s in said.items() for _, a, _ in s}, {(e["function"], "lowered") for e in chosen}, said)
        plain = T.WORK / f"{name}.plain.bc"
        T.llvm("opt", "-passes=default<O3>", source, "-o", plain)
        fast, slow = (ctypes.CDLL(str(T.library(x))) for x in (out, plain))
        rng, runs = random.Random(name), 0
        for e in chosen:
            f, lanes = e["function"], e["params"]["lanes"]
            lengths = [*range(0, 2 * lanes + 3), 3 * lanes + 1, 5 * lanes, 8 * lanes + 5] * 3
            for n in lengths:
                x = Data(f, n, rng)
                self.assertTrue(alike(f, x.run(fast), x.run(slow)), (f, n))
                runs += 1
            for near in (-64, -16, -8, -4, -1, 0, 1, 4, 8, 16, 64) if not f.startswith("own_") else ():  # areas on top of each other
                x = Data(f, 4 * lanes + 1, rng, near)
                self.assertTrue(alike(f, x.run(fast), x.run(slow)), (f, "at a distance of", near))
                runs += 1
        return T.text(out), runs

    def test_from_the_survey_to_the_plan(self):
        """Every loop that Engine A gets is proved by the planners, with the functions named, and what the arbiter lets through does the same as before"""
        want = {"int_level", "int_rounds", "fp_blend", "fp_curve", "fp_dot", "out_turned", "own_turned", "out_spread", "mat_inv4", "own_inv4"}
        self.assertEqual(set(found()), want)  # 2x2 and 4x4 f32 do not pay
        # Not `fp_bits` either, since every load has a `freeze` (Wave H1, P0-9): LLVM then adds y + x where the loop has x + y. Of two NaNs the processor keeps the first one, and this
        # loop looks at its bits. The block at its best width is refused for that and for nothing else.
        contracts, survey = surveyed()[1:]
        (row,) = planner.make(contracts, survey / "vec", 2, lambda x: x["function"] == "fp_bits")[2]
        self.assertRegex(row["why"], "^not proved: block .*stream 0 byte 0")
        self.assertEqual({p["name"].split()[0]: p["proved"] for p in row["proofs"]}, {"block": False, "entrance": True, "order": True})
        for f, c in found().items():
            self.assertTrue(c.evidence["callees"], f)
            self.assertTrue(c.evidence["turn_proof"]["contract"] and c.evidence["proofs"] and all(p["proved"] for p in c.evidence["proofs"]), f)
        inside = {f: x["in"] for f, c in found().items() for x in c.evidence["callees"]}
        self.assertEqual({f for f, x in inside.items() if x == "its own contract"}, {"int_rounds", "mat_inv4", "own_inv4"})
        result = arbiter.arbitrate(list(found().values()))
        chosen = [d.candidate for d in result.decisions if d.verdict == types.ACCEPTED]
        self.assertTrue(chosen, [(d.candidate.label, d.reason) for d in result.decisions])
        _, runs = self.same_results("arbiter", [T.entry(c.function, c.ir_fingerprint, c.header_block, "vec_lanes", **c.params) for c in chosen])
        print(f"  {len(found())} loops proved, {len(chosen)} chosen, {runs} runs", file=sys.stderr)

    def test_every_proved_loop(self):
        """Also those that the arbiter would leave alone"""
        some = [self.entry(f, c.params["lanes"]) for f, c in sorted(found().items())]
        text, _ = self.same_results("proved", some)
        self.assertEqual(self.functions(text), self.functions(T.text(self.plain())), "a function that is called has changed")

    def plain(self):
        out = T.WORK / "functions.bc"
        T.llvm("opt", "-passes=default<O3>", surveyed()[0], "-o", out)
        return out

    def functions(self, text):
        """The functions that are called, instruction by instruction"""
        return {m[1]: re.sub(r"[%#!][\w.]+", "", m[0]) for m in re.finditer(r"^define [^\n]*@(_R\w+)\(.*?^}", text, re.M | re.S)}

    def test_matrices(self):
        """4x4 f32 eight at a time, which is proved and slower than the call, so the rules leave it alone. And the inverses at a width that was not chosen, for their results."""
        contracts, survey = surveyed()[1:]
        entries, _, rows = planner.make(contracts, survey / "vec", 2, lambda x: x["function"] == "mat_mul4", 8)
        self.assertEqual([(e["function"], e["lanes"]) for e in entries], [("mat_mul4", 8)], rows)
        self.assertEqual({"mat_mul4", "mat_inv2"} & set(found()), set())
        self.same_results("matrices", [self.entry("mat_mul4", 8), self.entry("mat_inv4", 4), self.entry("mat_inv2", 4)])

    def test_a_block_that_does_something_else(self):
        """SW-2: machine code of the 4x4 inverse against a turn that has two of the sixteen numbers in each other's place, and against one that adds where it subtracts"""
        x, turn, _, m = seen()["mat_inv4"]
        spec = next(b for b in turn["blocks"] if isinstance(b, dict) and b["lanes"] == 4)
        code = machine.compiled(m["blocks"], [spec["name"]])[spec["name"]]
        right, other, sign = (json.loads(turn["text"]) for _ in range(3))
        (a, p), (b, q) = other["outs"][0]["elements"][:2]
        other["outs"][0]["elements"][:2] = [[a, q], [b, p]]
        next(n for n in sign["nodes"] if n["op"] == "fsub")["op"] = "fadd"
        for text, fine in ((right, True), (other, False), (sign, False)):
            self.assertEqual(strided_planner.one_proof(("block", (json.dumps(text), spec, code)))["proved"], fine)

    def turn(self, name, change=None, which="calls"):
        """`planner.one_turn` or what `vec` has in its place, without a cache. `change` may spoil the turn"""
        x, turn, *_ = seen(which)[name]
        about, text = json.loads(json.dumps(x["about"])), json.loads(turn["text"])
        if change:
            change(about), change(text)
        c = contracts_of(which)[name]
        text = json.dumps(text) if change else turn["text"]
        return vec.inside(context(which).region(c), c, about, text) if any(e["kind"] == "fn_call" for e in c["effects"]) else planner.check(c, about, text)

    def test_a_formula_in_place_of_a_call(self):
        """SW-1: what `SummaryRegion` makes of a call, from a summary that claims a formula, is what the contract of the function computes there"""
        from pare_contract import hacks, verify
        c, name = contracts_of()["int_rounds"], callee("calls", "rounds")
        r = context().region(c)
        f = r.regions[name].contract
        s = dataclasses.replace(r.child_summaries[name], proved_claim_kind="SameAs", proved_claim_json=hacks.in_words(hacks.SameAs(f)))
        r = regions.RegionContract(c, regions=r.regions, child_summaries={name: s})
        with verify.one_builder():
            b = verify.builder()
            loop, k = summary_verify.SummaryRegion(c, b, region=r), b.sym("K", 64)
            step = loop.step(loop.symbols(), k, verify.Memory(b, "M"))
            self.assertIn(1, {u.mode for u in loop.used})
            (e,) = [e for e in c["effects"] if e["kind"] == "fn_call"]
            g = verify.Region(f, b, "again.", {i: loop.value(a, step.memo, loop.frame) for i, a in enumerate(e["args"])})
            value = verify._returns(g, g.step([], k, verify.Unknowns(b)))[1]
            ((_, _, stored, _),) = step.writes
            self.assertTrue(verify.prove(b, [], b.eq(stored, value[0]), verify.Stats()))
            self.assertFalse(verify.prove(b, [], b.eq(stored, b.add(value[0], b.const(32, 1))), verify.Stats()))

    def test_memory_that_is_apart(self):
        """A function that writes through a pointer, with `no_alias`: slices are apart, so nobody asks whether they are, and a function that writes through one leaves the other alone"""
        apart = lambda f: {ask for *_, ask in json.loads(seen()[f][1]["text"])["apart"]}  # noqa: E731
        self.assertEqual((apart("own_turned"), apart("out_turned")), ({False}, {True}))
        c = contracts_of()["own_inv4"]
        r = context().region(c)
        name = callee("calls", "inv4")
        (i,) = [i for i, e in enumerate(c["effects"]) if e["kind"] == "fn_call"]
        self.assertEqual(len(summary_verify.kept(r, i, r.child_summaries[name])), len(c["objects"]) - 1)
        self.assertEqual(summary_verify.kept(context().region(contracts_of()["mat_inv4"]), 0, r.child_summaries[name]), frozenset())


# -- Refused ------------------------------------------------------------------------------------------------------------------------------

REFUSED = """
#![crate_type = "lib"]
#![allow(static_mut_refs)]
macro_rules! loops { ($($name:ident |$x:ident| $e:expr;)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name(d: *mut u32, s: *const u32, n: usize) { for i in 0..n { let $x = *s.add(i); *d.add(i) = $e } })* } }
macro_rules! rounds { ($y:ident $($c:literal)*) => { $($y = ($y ^ $y >> 7).rotate_left(5).wrapping_sub($c);)* } }
#[no_mangle] pub static mut LAST: u32 = 0;
#[no_mangle] pub static FOUR: [u32; 4] = [3, 5, 7, 11];
#[inline(never)] fn noted(x: u32) -> u32 { unsafe { LAST = x } x.rotate_left(3) ^ 5 }
#[inline(never)] fn deep(x: u32) -> u32 { if x < 2 { x } else { (deep(x / 3) >> 1) ^ x } }
#[inline(never)] fn around(mut x: u32) -> u32 { let mut n = 0; while x > 1 { x = if x & 1 == 0 { x / 2 } else { x / 3 }; n += x & 5 } n }
#[inline(never)] fn panics(x: u32) -> u32 { FOUR[x as usize] ^ x }
#[inline(never)] fn below(x: u32) -> u32 { noted(x) ^ 1 }
#[inline(never)] fn vol(x: u32) -> u32 { unsafe { std::ptr::read_volatile(&raw const LAST) ^ x } }
#[inline(never)] fn large(x: u32) -> u32 { let mut y = x; rounds!(y %(many)s); y }
#[inline(never)] fn big_noted(x: u32) -> u32 { let mut y = x; rounds!(y %(some)s); unsafe { LAST = y } y }
#[inline(never)] fn big_panics(x: u32) -> u32 { let mut y = x; rounds!(y %(some)s); FOUR[y as usize] ^ x }
loops! {
    no_noted |x| noted(x);
    no_deep |x| deep(x);
    no_around |x| around(x);
    no_panics |x| panics(x);
    no_below |x| below(x);
    no_vol |x| vol(x);
    no_large |x| large(x);
    no_big_noted |x| big_noted(x);
    no_big_panics |x| big_panics(x);
}
""" % {"some": " ".join(str(0x9E3779B1 * i & 0x7FFFFFFF) for i in range(1, 43)), "many": " ".join(str(0x9E3779B1 * i & 0x7FFFFFFF) for i in range(1, 90))}
WHY = {"no_noted": "writes to memory it was not given", "no_deep": "calls itself", "no_around": "with a loop", "no_panics": "may panic", "no_below": "calls another one", "no_vol": "volatile", "no_large": "large function",
       "no_big_noted": "writes to memory it was not given", "no_big_panics": "may panic"}


class Refused(unittest.TestCase):
    turn = Callees.turn

    def test_by_the_plugin(self):
        """SW-4 (a), (b), (d) and more: no turn, and the reason"""
        self.assertEqual({f: ("turn" in x, WHY[f] in x.get("why", "")) for f, (x, *_) in seen("refused").items()}, {f: (False, True) for f in WHY}, {f: x.get("why") for f, (x, *_) in seen("refused").items()})

    def test_by_the_planner(self):
        """The same functions, by their contracts alone: whatever a plugin says, a turn does not go on in there"""
        ctx = context("refused")
        for f, name, why in (("no_big_noted", "big_noted", "a function that writes to memory it was not given"), ("no_big_panics", "big_panics", "a function that may not come back")):
            c = contracts_of("refused")[f]
            self.assertEqual(summaries.runs(c), [callee("refused", name)], f)
            self.assertEqual(vec.why_not(ctx.region(c), callee("refused", name)), why)
            self.assertEqual(vec.inside(ctx.region(c), c, {}, "{}"), (None, f"a turn calls {why}"))
        c = contracts_of("refused")["no_deep"]
        self.assertEqual([x["reason"] for x in c["unaccounted"]], ["incomplete_callee"])
        self.assertEqual(vec.inside(ctx.region(c), c, {}, "{}"), (None, "the contract is not complete"))

    def test_a_summary_that_lies(self):
        """One word of the summary is not true, or its contract is another one: nobody vouches for it"""
        c, name = contracts_of()["mat_inv4"], callee("calls", "inv4")
        good = context().region(c)
        self.assertIsNone(vec.why_not(good, name))
        s = good.child_summaries[name]
        for lie in ({"writes_args": frozenset()}, {"reads_args": frozenset()}, {"pure": True}, {"digest": "0" * 64}, {"can_panic": True}):
            r = regions.RegionContract(c, regions=good.regions, child_summaries={name: dataclasses.replace(s, **lie)})
            self.assertEqual(vec.why_not(r, name), "a function that nobody can vouch for", lie)
        for r in (regions.RegionContract(c, regions=good.regions), regions.RegionContract(c, child_summaries={name: s})):
            self.assertEqual(vec.why_not(r, name), "a function that nobody can vouch for")

    def swapped(self, op):
        """The operands of every such operation the other way round"""
        def change(d):
            some = [n for n in d["nodes"] if n["op"] == op and n["a"][0] != n["a"][1]]
            self.assertTrue(some, op)
            for n in some:
                n["a"] = [n["a"][1], n["a"][0], *n["a"][2:]]
        return change

    def test_bits_of_a_nan(self):
        """SW-4 (c), WD-06: of two NaNs the processor hands on the first one. Where somebody looks, x + y is not y + x, and a function that is followed counts as somebody who looks."""
        self.assertTrue(context().blackboard(contracts_of()["fp_bits"]).fp.nan_payload_observed)
        self.assertFalse(context().blackboard(contracts_of()["fp_blend"]).fp.nan_payload_observed)
        for f, op, fine in (("fp_bits", "fadd", False), ("fp_blend", "fmul", True), ("mat_inv4", "fmul", False)):
            self.assertIsNone(self.turn(f)[1], f)
            facts, why = self.turn(f, self.swapped(op))
            self.assertEqual((facts is not None, why), (True, None) if fine else (False, "a turn writes something else"), f)

    def test_a_turn_with_something_wrong_in_it(self):
        def other(d):  # another constant
            n = next(n for n in d["nodes"] if n["op"] == "sum" and int(n["c"][0]) and n["w"] == 32)
            n["c"] = [str(int(n["c"][0]) ^ 1), *n["c"][1:]]

        def less(d):  # one of the sixteen numbers is missing
            for o in d["outs"]:
                o["elements"].pop()

        def turned(d):  # two of them in each other's place
            (a, x), (b, y) = d["outs"][0]["elements"][:2]
            d["outs"][0]["elements"][:2] = [[a, y], [b, x]]
        for f, change, why in (("int_rounds", other, "a turn writes something else"), ("mat_inv4", less, "a turn writes more than the plugin says"), ("mat_inv4", turned, "a turn writes something else")):
            self.assertEqual(self.turn(f, change), (None, why), f)


# -- Audit --------------------------------------------------------------------------------------------------------------------------------

AUDIT = """target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
@changes = internal global [2 x i32] [i32 5, i32 6]
@stays = internal constant [2 x i32] [i32 5, i32 6]
declare void @llvm.assume(i1)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)
define internal %s #1 {
%s
}
define void @f(ptr noalias noundef %%d, ptr noalias noundef %%s, i64 noundef %%n) #0 {
entry:
  %%some = icmp ne i64 %%n, 0
  br i1 %%some, label %%loop, label %%end
loop:
  %%i = phi i64 [ 0, %%entry ], [ %%next, %%loop ]
  %%from = getelementptr inbounds i32, ptr %%s, i64 %%i
  %%to = getelementptr inbounds i32, ptr %%d, i64 %%i
%s
  %%next = add i64 %%i, 1
  %%more = icmp ult i64 %%next, %%n
  br i1 %%more, label %%loop, label %%end
end:
  ret void
}
@keep = global ptr @f
attributes #0 = { nounwind "target-cpu"="x86-64-v3" }
attributes #1 = { noinline nounwind %s }
!0 = !{}
!1 = !{i32 0, i32 1000}
"""


def calling(body, how="value", more="", load="!noundef !0"):
    """A loop that calls @h. With `value` that is i32 h(i32 %x), else void h(ptr %to, ptr %from). The loop stores something itself, or nobody would look at it if the
    call is refused."""
    if how == "value":
        return AUDIT % ("i32 @h(i32 noundef %x)", body, f"  %x = load i32, ptr %from, align 4, {load}\n  %y = call i32 @h(i32 noundef %x)\n  store i32 %y, ptr %to, align 4", more)
    return AUDIT % ("void @h(ptr noundef %to, ptr noundef %from)", body, "  store i32 1, ptr %to, align 4\n  call void @h(ptr noundef %to, ptr noundef %from)", more)


class Audit(unittest.TestCase):
    def seen(self, text):
        """(module of the survey, its only loop, path of the source)"""
        d = T.fresh(f"audit{len(list(T.WORK.glob('audit*')))}")
        (d / "in.ll").write_text(text)
        (d / "survey").mkdir()
        T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-survey", "-disable-output", d / "in.ll", env={"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec"})
        (m,) = kernels.survey(d / "survey/vec")
        (x,) = m["loops"]
        return m, x, d / "in.ll"

    def refused(self, text, why):
        x = self.seen(text)[1]
        self.assertNotIn("turn", x)
        self.assertEqual(x["why"], why)

    def test_f01_a_promise_in_the_function(self):
        """Another flag or another assumption in the function: the caller reads the same and the formula is the same, but the turn is another one, and an old plan does nothing.
        Whoever proved the turn may have used that promise."""
        copy = "  %%y = load i32, ptr %%from, align 4\n  call void @llvm.%s.p0.p0.i64(ptr align 4 %%to, ptr align 4 %%from, i64 4, i1 false)\n  %%z = add i32 %%y, 7\n  store i32 %%z, ptr %%to, align 4\n  ret void"
        some = {
            "nsw": ("  %y = add nsw i32 %x, 7\n  ret i32 %y", "  %y = add i32 %x, 7\n  ret i32 %y", "value"),
            "nuw": ("  %y = mul nuw i32 %x, 3\n  ret i32 %y", "  %y = mul i32 %x, 3\n  ret i32 %y", "value"),
            "exact": ("  %y = lshr exact i32 %x, 3\n  ret i32 %y", "  %y = lshr i32 %x, 3\n  ret i32 %y", "value"),
            "disjoint": ("  %y = or disjoint i32 %x, 4096\n  ret i32 %y", "  %y = or i32 %x, 4096\n  ret i32 %y", "value"),
            "assume": ("  %c = icmp ult i32 %x, 9\n  call void @llvm.assume(i1 %c)\n  %y = add i32 %x, 7\n  ret i32 %y", "  %c = icmp ult i32 %x, 9\n  %y = add i32 %x, 7\n  ret i32 %y", "value"),
            "range": ("  %y = load i32, ptr %from, align 4, !range !1\n  store i32 %y, ptr %to, align 4\n  ret void", "  %y = load i32, ptr %from, align 4\n  store i32 %y, ptr %to, align 4\n  ret void", "pointers"),
            "memcpy": (copy % "memcpy", copy % "memmove", "pointers"),
        }
        for name, (promise, plain, how) in some.items():
            with self.subTest(name):
                (a, x, _), (b, y, source) = (self.seen(calling(body, how)) for body in (promise, plain))
                self.assertEqual(a["functions"]["f"], b["functions"]["f"])  # nothing to see from outside
                one, two = (json.loads(m["turns"][z["turn"]]["text"]) for m, z in ((a, x), (b, y)))
                self.assertNotEqual(one.pop("callees"), two.pop("callees"))
                self.assertEqual(one, two)
                self.assertNotEqual(x["turn"], y["turn"])
                lanes = max(T.lanes_in(b["turns"][y["turn"]]))
                for turn, action in ((y["turn"], "lowered"), (x["turn"], "skipped")):
                    chosen = [T.entry("f", b["functions"]["f"], y["header"], "vec_lanes", lanes=lanes, turn_sha256=turn)]
                    _, said = T.rewrite(source, "evis-lower", f"{name}.{action}", T.plan(f"{name}.{action}", chosen, source=kernels.evis_digest()))
                    self.assertEqual([x[1] for x in said["f"]], [action], said)

    def test_f02_an_instruction_that_writes_and_is_no_call(self):
        self.refused(calling("  %y = va_arg ptr %from, i32\n  store i32 %y, ptr %to, align 4\n  ret void", "pointers"), "a call of a function with an effect that is not handled")

    def test_f03_a_loop_whose_promises_may_break(self):
        """The contract of the loop itself takes a pointer for one that is not null, and it may be poison. That there are blocks of machine code for the turn does not
        make up for it. Our plugin leaves such a promise out, so this puts it into the contract, as an older plugin did."""
        body = "  %a = xor i32 %x, 1234567\n  %b = mul i32 %a, 77\n  %c = lshr i32 %b, 5\n  %e = xor i32 %c, %a\n  %g = mul i32 %e, 12345\n  %y = xor i32 %g, %x\n  ret i32 %y"
        for promise, fine in (("nonnull noundef", True), ("nonnull", False)):
            with self.subTest(promise):
                text = calling(body).replace("ptr noalias noundef %d", f"ptr noalias {promise} %d")
                d = T.fresh(f"audit.f03.{fine}")
                (d / "in.ll").write_text(text)
                contracts, survey = look(d / "in.ll", f"audit.f03.{fine}.seen")
                if not fine:
                    self.assertEqual(_context.load(contracts).undefined, frozenset())
                    self.promise(contracts)
                ctx = _context.load(contracts)
                (c,) = [c for c in ctx.regions if c["kind"] == "loop"]
                (m,) = kernels.survey(survey / "vec")
                (x,) = m["loops"]
                turn = m["turns"][x["turn"]]
                self.assertTrue(T.lanes_in(turn))
                at = ("f", EARLY, x["header"])
                self.assertEqual(ctx.refused(*at), not fine)
                self.assertEqual([c.function for c in vec.candidates(contracts, survey, 1)], ["f"] if fine else [])
                want = None if fine else "a promise about a value that may be undefined"
                self.assertEqual(vec.inside(ctx.region(c), c, x["about"], turn["text"])[1], want)
                self.assertEqual(planner.check(c, x["about"], turn["text"])[1] if not fine else None, want)

    def promise(self, contracts):
        """Writes `nonnull` into the contract of the only loop, for the pointer %d"""
        changed = 0
        for p in sorted(contracts.rglob("*.json*")):
            old = p.read_text()
            rows = [json.loads(x) for x in old.splitlines()] if p.suffix == ".jsonl" else [json.loads(old)]
            for r in rows:
                for x in r.get("live_ins", ()) if r.get("kind") == "loop" else ():
                    if x["name"] == "d":
                        self.assertEqual((x["nonnull"], x["noundef"]), (False, False))
                        x["nonnull"], changed = True, changed + 1
            p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertEqual(changed, 1)

    def test_f04_a_variable_that_others_may_write(self):
        """A block reads what stays the same once, in front of the loop, even if there is no turn. The program would not have read it then."""
        value = "  %%g = load i32, ptr %s, align 4\n  %%y = add i32 %%x, %%g\n  ret i32 %%y"
        copy = "  call void @llvm.memcpy.p0.p0.i64(ptr align 4 %%to, ptr align 4 %s, i64 4, i1 false)\n  ret void"
        second = "getelementptr inbounds (i8, ptr %s, i64 4)"
        for at in ("@changes", second % "@changes"):
            self.refused(calling(value % at), "a call of a function that reads memory it was not given")
            self.refused(calling(copy % at, "pointers"), "a call of a function that reads memory it was not given")
        for at in ("@stays", second % "@stays"):
            self.assertIn("turn", self.seen(calling(value % at))[1])
        self.assertIn("turn", self.seen(calling("  %y = load i32, ptr %from, align 4\n  store i32 %y, ptr %to, align 4\n  ret void", "pointers"))[1])

    def test_f05_a_number_deep_in_a_constant(self):
        number = "inttoptr (i64 4096 to ptr)"
        other = "inttoptr (i64 add (i64 ptrtoint (ptr @stays to i64), i64 8) to ptr)"
        for at in (number, other, f"getelementptr (i8, ptr {other}, i64 -8)", f"inttoptr (i64 xor (i64 ptrtoint (ptr {other} to i64), i64 1) to ptr)"):
            with self.subTest(at):
                self.refused(calling(f"  %g = load i32, ptr {at}, align 4\n  %y = add i32 %x, %g\n  ret i32 %y"), "a call of a function that makes a pointer from a number")
        deep = f"ptrtoint (ptr getelementptr (i8, ptr {other}, i64 -8) to i64)"  # nowhere an address: a part of a number
        self.refused(calling(f"  %g = trunc i64 {deep} to i32\n  %y = add i32 %x, %g\n  ret i32 %y"), "a call of a function that makes a pointer from a number")

    def test_f07_a_function_that_may_not_be_copied(self):
        body = "  %y = add i32 %x, 7\n  ret i32 %y"
        self.assertIn("turn", self.seen(calling(body))[1])
        self.refused(calling(body, more="noduplicate"), "a call of a function of an unusual kind")


# -- Sanitized ----------------------------------------------------------------------------------------------------------------------------

class Sanitized(unittest.TestCase):
    def test_the_plugin(self):
        """AddressSanitizer and UndefinedBehaviorSanitizer while the plugin looks at all of these loops and lowers them. It finds the same turns as the plugin without them."""
        so = evis(True)
        asan = T.run(["g++", "-print-file-name=libasan.so"]).stdout.strip()
        env = {"LD_PRELOAD": asan, "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}

        def one(which):
            d = T.fresh(f"asan.{which}")
            T.llvm("opt", f"-load-pass-plugin={so}", "-passes=default<O3>", "-disable-output", surveyed(which)[0], env={**env, "EVIS_SURVEY": d, "EVIS_SURVEY_ENGINES": "vec"})
            here = {x["function"]: (x.get("turn"), x.get("why")) for m in kernels.survey(d / "vec") for x in m["loops"]}
            self.assertEqual(here, {f: (x.get("turn"), x.get("why")) for f, (x, *_) in seen(which).items()})
        surveyed("calls"), surveyed("refused"), seen("calls"), seen("refused")
        T.together(functools.partial(one, "calls"), functools.partial(one, "refused"))
        chosen = [T.entry(f, ir, x["header"], "vec_lanes", lanes=min(T.lanes_in(t)), turn_sha256=x["turn"]) for f, (x, t, ir, _) in sorted(seen().items()) if t and T.lanes_in(t)]
        plan = T.plan("asan", chosen, source=kernels.evis_digest())
        T.llvm("opt", f"-load-pass-plugin={so}", "-passes=default<O3>,verify", "-disable-output", surveyed()[0], env={**env, "EVIS_PLAN": plan, "EVIS_LOG": T.WORK / "asan.log"})
        self.assertEqual({(f, a) for f, s in T.log(T.WORK / "asan.log").items() for _, a, _ in s}, {(e["function"], "lowered") for e in chosen})


if __name__ == "__main__":
    if sys.argv[1:2] == ["--wave"]:
        wave(sys.argv[2])
    else:
        unittest.main(verbosity=2)
