#!/usr/bin/env python3
"""Tests of loops whose streams have gaps: fields of records, columns of matrices, long and negative steps. WF-T2.

    /home/micah/work/pare-ood/pare_slot.py --slots 1 -- python3 -B tools/test_evis_vec_strided.py [Class ...]

    Instructions   the eight gathers of AVX2: the formulas, this processor and x86-model say the same; a repeated register is refused
    Order          no turn sees what another one does. A step that is too short gives `sat` in both solvers, and the plugin refuses it
    Blocks         both solvers prove every block of every loop here; a block with one wrong byte gives `sat` in both
    Guarded        the machine code between two pages that nobody may touch, with the last byte right at the one or the other; every byte that
                   no turn writes is the same afterwards
    Whole          the loops as the real library rewrites them, under default<O3> and lto<O3>: the results of LLVM alone. Fast loops that are
                   moved out of a function with several loops, too
    Planned        contracts, survey, proofs and plan of the columns of matrices, from end to end. Copies of fields are not worth it

The library is the one that `test_evis_vec_plugin.py` builds: all of llvm-plugin/evis of this checkout.
"""
import collections
import ctypes
import functools
import inspect
import json
import random
import re
import shutil
import sys
import unittest
from pathlib import Path

import iced_x86 as iced
import z3 as z

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import test_evis_vec_plugin as T  # noqa: E402  the library, and how `opt` runs with it
from evis_opt import adapters, arbiter  # noqa: E402
from pare_opt_x86_ext import kernels, machine, planner, proofs, strided_isa, strided_planner, strided_proofs, turns  # noqa: E402
from pare_opt_x86_ext.machine import M, X  # noqa: E402
from pare_x86_core import elf, model_check, solver  # noqa: E402

WORK = T.BASE / f"strided-{T.WORK.name}"


def once(f):
    """Called once for the same arguments, whether the defaults are written out or not"""
    kept, form = functools.lru_cache(None)(f), inspect.signature(f)

    @functools.wraps(f)
    def call(*args, **more):
        bound = form.bind(*args, **more)
        bound.apply_defaults()
        return kept(*bound.args)
    return call


BOTH = ("sat", "sat")
LEGACY = ("leaves gaps in what it writes", "parts of large or backward elements", "an element with a gap behind it", "writes large or backward elements in parts")
STEPS, BYTES, LANES = (6, 12, 16, 24, 32, 64, 128), (1, 2, 4, 8), (4, 8, 16)


# -- loops ----------------------------------------------------------------------------------------------------------------

def places(step, size):
    """Where a turn reads twice and writes once: at both ends of what it goes on by, and in the middle"""
    return 0, step - size, (step - size) // 2


GRID = {f"{'back' if sign < 0 else 'step'}{step}_{8 * size}": (sign * step, size) for step in STEPS for size in BYTES for sign in (1, -1) if size <= step}
FIELDS = """
#![crate_type = "lib"]
macro_rules! steps { ($($name:ident $t:ty, $step:expr, $a:expr, $b:expr, $c:expr;)*) => { $(
#[no_mangle] pub unsafe extern "C" fn $name(p: *mut u8, n: usize) {
    for i in 0..n {
        let q = p.offset(i as isize * $step);
        let a = (q.offset($a) as *const $t).read_unaligned();
        let b = (q.offset($b) as *const $t).read_unaligned();
        (q.offset($c) as *mut $t).write_unaligned((a.wrapping_mul(3) ^ b.rotate_left(3)).wrapping_add(a ^ 0x55));
    }
})* } }
steps! {
""" + "".join(f"    {name} u{8 * size}, {step}, {', '.join(map(str, places(abs(step), size)))};\n" for name, (step, size) in GRID.items()) + "}\n"

COLUMNS = """
#![crate_type = "lib"]
// The even half of a cosine transform in whole numbers. A turn writes every second column of its row; eight turns are the eight rows.
macro_rules! columns { ($($name:ident $t:ty;)*) => { $(
#[no_mangle] pub unsafe extern "C" fn $name(m: *mut [$t; 8], n: usize) {
    for i in 0..n {
        let r = &mut *m.add(i);
        let (a, b, c, d) = (r[0] as i32, r[2] as i32, r[4] as i32, r[6] as i32);
        let (s, t) = (a.wrapping_add(c) << 13, a.wrapping_sub(c) << 13);
        let z = b.wrapping_add(d).wrapping_mul(4433);
        let (u, v) = (z.wrapping_add(b.wrapping_mul(6270)), z.wrapping_sub(d.wrapping_mul(15137)));
        r[0] = (s.wrapping_add(u).wrapping_add(1024) >> 11) as $t; r[2] = (t.wrapping_add(v).wrapping_add(1024) >> 11) as $t;
        r[4] = (t.wrapping_sub(v).wrapping_add(1024) >> 11) as $t; r[6] = (s.wrapping_sub(u).wrapping_add(1024) >> 11) as $t;
    }
})* } }
columns! { columns16 i16; columns32 i32; }
#[no_mangle] pub unsafe extern "C" fn turned16(m: *mut [i16; 8], n: usize) {
    for i in 0..n {
        let r = &mut *m.add(i);
        let (a, b, c, d) = (r[0] as i32, r[2] as i32, r[4] as i32, r[6] as i32);
        let (s, t, u, v) = (a + c, a - c, b * 1337 + d * 555 >> 11, b * 555 - d * 1337 >> 11);
        r[0] = (s + u) as i16; r[2] = (t + v) as i16; r[4] = (t - v) as i16; r[6] = (s - u) as i16;
    }
}
// All of it: eight numbers in, eight out, twelve products. The records have 32 bytes: half of them is a gap for i16, and nothing for i32.
macro_rules! eight { ($($name:ident $t:ty, $size:expr;)*) => { $(
#[no_mangle] pub unsafe extern "C" fn $name(m: *mut [$t; $size], n: usize) {
    for i in 0..n {
        let r = &mut *m.add(i);
        let a = [r[0] as i32, r[1] as i32, r[2] as i32, r[3] as i32, r[4] as i32, r[5] as i32, r[6] as i32, r[7] as i32];
        let z1 = a[2].wrapping_add(a[6]).wrapping_mul(4433);
        let (t2, t3) = (z1.wrapping_sub(a[6].wrapping_mul(15137)), z1.wrapping_add(a[2].wrapping_mul(6270)));
        let (t0, t1) = (a[0].wrapping_add(a[4]) << 13, a[0].wrapping_sub(a[4]) << 13);
        let e = [t0.wrapping_add(t3), t1.wrapping_add(t2), t1.wrapping_sub(t2), t0.wrapping_sub(t3)];
        let (y1, y2, y3, y4) = (a[7].wrapping_add(a[1]), a[5].wrapping_add(a[3]), a[7].wrapping_add(a[3]), a[5].wrapping_add(a[1]));
        let y5 = y3.wrapping_add(y4).wrapping_mul(9633);
        let (q1, q2, q3, q4) = (y1.wrapping_mul(-7373), y2.wrapping_mul(-20995), y3.wrapping_mul(-16069).wrapping_add(y5), y4.wrapping_mul(-3196).wrapping_add(y5));
        let o = [a[1].wrapping_mul(12299).wrapping_add(q1).wrapping_add(q4), a[3].wrapping_mul(25172).wrapping_add(q2).wrapping_add(q3),
                 a[5].wrapping_mul(16819).wrapping_add(q2).wrapping_add(q4), a[7].wrapping_mul(2446).wrapping_add(q1).wrapping_add(q3)];
        r[0] = (e[0].wrapping_add(o[0]).wrapping_add(1024) >> 11) as $t; r[7] = (e[0].wrapping_sub(o[0]).wrapping_add(1024) >> 11) as $t;
        r[1] = (e[1].wrapping_add(o[1]).wrapping_add(1024) >> 11) as $t; r[6] = (e[1].wrapping_sub(o[1]).wrapping_add(1024) >> 11) as $t;
        r[2] = (e[2].wrapping_add(o[2]).wrapping_add(1024) >> 11) as $t; r[5] = (e[2].wrapping_sub(o[2]).wrapping_add(1024) >> 11) as $t;
        r[3] = (e[3].wrapping_add(o[3]).wrapping_add(1024) >> 11) as $t; r[4] = (e[3].wrapping_sub(o[3]).wrapping_add(1024) >> 11) as $t;
    }
})* } }
eight! { eight16 i16, 16; eight32 i32, 8; }
#[no_mangle] pub unsafe extern "C" fn copies_field(m: *mut [u32; 4], n: usize) { for i in 0..n { let r = &mut *m.add(i); r[3] = r[0]; } }
#[no_mangle] pub unsafe extern "C" fn copies_two(d: *mut [u32; 5], s: *const [u32; 6], n: usize) { for i in 0..n { let r = &mut *d.add(i); let q = &*s.add(i); r[1] = q[0]; r[2] = q[5]; } }
#[no_mangle] pub unsafe extern "C" fn copies_half(d: *mut [u16; 6], s: *const [u16; 11], n: usize) { for i in 0..n { (*d.add(i))[1] = (*s.add(i))[4]; } }
"""

SEVERAL = """
#![crate_type = "lib"]
// Two streams that may lie on top of each other
#[no_mangle] pub unsafe extern "C" fn apart(d: *mut u8, s: *const u8, n: usize) {
    for i in 0..n { let (r, q) = (d.add(20 * i), s.add(28 * i)); let (a, b) = ((q.add(6) as *const u16).read_unaligned() as u32, (q.add(22) as *const u16).read_unaligned() as u32);
        (r.add(4) as *mut u32).write_unaligned(a.wrapping_mul(b) ^ 77); (r.add(16) as *mut u32).write_unaligned(a << 3 ^ b.wrapping_mul(5)); }
}
#[no_mangle] pub unsafe extern "C" fn against(d: *mut u8, s: *const u8, n: usize) {
    for i in 0..n { let (r, q) = (d.offset(-24 * i as isize), s.add(12 * i)); let x = (q.add(8) as *const u32).read_unaligned();
        (r.add(8) as *mut u16).write_unaligned((x.wrapping_mul(0x9E3779B1) >> 16) as u16); *r.add(3) = (x >> 5) as u8 ^ 9; }
}
// Two loops: the fast one of the inner loop becomes a function of its own
#[no_mangle] pub unsafe extern "C" fn rows(d: *mut u8, s: *const u8, n: usize) {
    for j in 0..3 { for i in 0..n { let (r, q) = (d.add(600 * j + 20 * i), s.add(28 * i)); let (a, b) = ((q.add(6) as *const u16).read_unaligned() as u32, (q.add(22) as *const u16).read_unaligned() as u32);
        (r.add(4) as *mut u32).write_unaligned(a.wrapping_mul(b) ^ j as u32); (r.add(16) as *mut u32).write_unaligned(a << 3 ^ b.wrapping_mul(5)); } }
}
// The same where data ends the loop, and how far it got is needed behind it
#[no_mangle] pub unsafe extern "C" fn until(d: *mut u8, s: *const u8, n: usize) -> usize {
    let mut at = 0;
    for _ in 0..3 { while at < n { let x = *s.add(at); if x == 0 { break; } *d.add(at) = x.wrapping_mul(29).rotate_left(3) ^ 0x35; at += 1; } at += 1; }
    at
}
// A state that goes on from one turn to the next
#[no_mangle] pub unsafe extern "C" fn counts(d: *mut u8, s: *const u8, n: usize) -> usize {
    let mut k = 7u32;
    for j in 0..2 { for i in 0..n { let q = d.add(24 * i); let x = (s.add(24 * i + 4) as *const u32).read_unaligned(); (q.add(8) as *mut u32).write_unaligned(x.wrapping_mul(k) ^ j); k = k.wrapping_add(3); } }
    k as usize
}
// Not to be rewritten
#[no_mangle] pub unsafe extern "C" fn overlaps(m: *mut u8, n: usize) { for i in 0..n { let q = m.add(2 * i); let x = (q.add(64) as *const u32).read_unaligned(); (q as *mut u32).write_unaligned(x.wrapping_mul(3) ^ 77); } }
#[no_mangle] pub unsafe extern "C" fn looks_back(m: *mut [u32; 6], n: usize) { for i in 0..n { let r = &mut *m.add(i); let x = *(r as *const [u32; 6] as *const u32).offset(-5); r[1] = x.wrapping_mul(77) ^ 5; } }
#[no_mangle] pub unsafe extern "C" fn far(m: *mut u8, n: usize) { for i in 0..n { let q = m.add(4100 * i); let x = (q.add(64) as *const u32).read_unaligned(); (q as *mut u32).write_unaligned(x.wrapping_mul(3) ^ 77); } }
"""
BUTTERFLIES = {"columns16": (16, 2), "columns32": (32, 4), "turned16": (16, 2), "eight16": (32, 2), "eight32": (32, 4)}  # (step, bytes of an element)
SOURCES = {"fields": FIELDS, "columns": COLUMNS, "several": SEVERAL}


@once
def compiled(name):
    """{pipeline: bitcode}"""
    path = WORK / f"{name}.rs"
    path.write_text(SOURCES[name])
    return T.pipelines(path)


@once
def surveyed(name, how="default"):
    return T.look(compiled(name)[how], T.PASSES[how], f"{name}.{how}")


@once
def blocks():
    """{loop: (turn, text of the turn, {lanes: (what the plugin says about the block, machine code)}, the conditions in front)} for the grid and the columns"""
    out = {}
    for name in ("fields", "columns"):
        m, = surveyed(name)
        codes, enter = machine.compiled(m["blocks"]), proofs.functions(m["blocks"])
        for x in m["loops"]:
            if "turn" in x:
                t = m["turns"][x["turn"]]
                out[x["function"]] = turns.Turn(t["text"]), t["text"], {b["lanes"]: (b, codes[b["name"]]) for b in t["blocks"] if isinstance(b, dict)}, (t["lanes"], enter[t["lanes"]["name"]])
    return out


@once
def plain(name, how="default"):
    out = WORK / f"{name}.plain.{how}.bc"
    T.llvm("opt", f"-passes={T.PASSES[how]}", compiled(name)[how], "-o", out)
    return T.library(out)


@once
def lowered(name, lanes=None, how="default"):
    """(library, IR, functions) with every loop that has a block for so many turns, or with as many as there is one for"""
    chosen = T.entries(surveyed(name, how), T.HOOK[how], lanes=lanes, min=1)
    label = f"{name}.{how}.{lanes}"
    out, said = T.rewrite(compiled(name)[how], T.PASSES[how], label, T.plan(label, chosen))
    bad = {f: s for f, s in said.items() if any(a != "lowered" for _, a, _ in s)}
    if bad or set(said) != {e["function"] for e in chosen}:
        raise AssertionError(f"{label}: {bad or set(said) ^ {e['function'] for e in chosen}}")
    return T.library(out), T.text(out), set(said)


def failed(queries):
    """{query: (Bitwuzla, Z3)} for those that are not proved, without the numbers that `Obligations` adds"""
    r = solver.decide(list(queries), stop_early=False, budget_ms=20000)
    return {name.split("/")[-1]: said for name, said in r["failed"].items()}


# -- Instructions -----------------------------------------------------------------------------------------------------------

class Instructions(unittest.TestCase):
    def test_this_processor(self):
        r = strided_isa.against_cpu()
        self.assertEqual(r["mismatches"], [])
        self.assertEqual(r["instructions"], 16 * 4 * 3)
        self.assertGreater(min(r["partial"], r["negative"], r["strays"]), 500)
        self.assertEqual({strided_isa.decode(x).mnemonic for x in strided_isa.forms()}, set(strided_isa.KINDS))
        print(f"\n  processor: {r['runs']} runs of {r['instructions']} encodings, {r['partial']} with partial masks, {r['negative']} with negative indices, {r['strays']} with unselected lanes in pages without access", end="")

    def test_the_model(self):
        r = strided_isa.against_model()
        self.assertEqual(r["errors"], {})
        self.assertTrue(r["passed"])
        self.assertEqual((r["agree"], r["ud"], r["refused"], r["axioms"]), (64, 48, [True] * 4, "none"))

    def test_wrong_rules_are_noticed(self):
        for name, rules in strided_isa.wrong().items():
            with self.subTest(name):
                self.assertGreater(len(strided_isa.against_cpu(trials=8, rules=rules)["mismatches"]), 20)
        self.assertEqual(strided_isa.against_cpu(strided_isa.forms()[:8], trials=4)["mismatches"], [])  # and are gone again

    def test_repeated_registers(self):
        """#UD on the processor, a refusal here: of the executor, because iced-x86 knows about it, and of the rule itself."""
        raws = strided_isa.repeated()
        self.assertEqual(strided_isa.signals(raws.values()), ["SIGILL"] * 48)
        for name, raw in raws.items():
            with self.subTest(name):
                with self.assertRaises(solver.Reject):
                    X.execute(X.State.symbolic("", model_check.RecordingEnv()), strided_isa.decode(raw))
                with self.assertRaisesRegex(solver.Reject, "#UD"):
                    X.execute(X.State.symbolic("", model_check.RecordingEnv()), strided_isa.decode(raw, checked=False))

    def test_every_lane_asks_for_permission(self):
        """A lane whose mask is a symbol may be loaded. One that is not selected is not."""
        C, R = iced.Code, iced.Register
        ins = strided_isa.decode(strided_isa.encode(strided_isa.form(C.VEX_VPGATHERDD_YMM_VM32Y_YMM, "YMM", "YMM", 4, 16)))
        st = X.State.symbolic("", model_check.RecordingEnv())
        X.execute(st, ins)
        self.assertEqual([n for _, n, _ in st.env.loads], [4] * 8)
        st = X.State.symbolic("", model_check.RecordingEnv())
        st.vec[3] = z.BitVecVal(1 << 63 | 1 << 255 | (1 << 31) - 1, 256)
        old = st.vec[1]
        X.execute(st, ins)
        self.assertEqual(len(st.env.loads), 2)
        self.assertEqual(failed([("unselected", z.Extract(31, 0, st.vec[1]) != z.Extract(31, 0, old)), ("mask", st.vec[3] != 0)]), {})
        self.assertEqual(R.YMM1, ins.op0_register)


# -- Order -----------------------------------------------------------------------------------------------------------------

def restepped(text, old, new):
    """The same turn, going on by another number of bytes"""
    d = json.loads(text)
    for s in d["streams"]:
        s["stride"] = new if s["stride"] == old else s["stride"]
    for n in d["nodes"]:
        if n["op"] == "sum":
            n["c"] = [n["c"][0]] + [str(new % 2**64) if d["nodes"][a]["op"] == "turn" and int(k) == old % 2**64 else k for a, k in zip(n["a"], n["c"][1:])]
    return json.dumps(d)


class Order(unittest.TestCase):
    def test_steps_that_are_too_short(self):
        """Four bytes are written, and the next turn begins two bytes further, or three."""
        _, text, *_ = blocks()["step24_32"]
        self.assertEqual(failed(strided_proofs.order_queries(turns.Turn(text))), {})
        for step in (2, 3, -2, -3):
            turn = turns.Turn(restepped(text, 24, step))
            self.assertEqual((strided_proofs.stored(turn, 0), turn.streams[0]["stride"]), ([(10, 14)], step))
            with self.subTest(step):
                self.assertEqual(failed(strided_proofs.order_queries(turn))["own bytes 0"], BOTH)
        self.assertNotIn("own bytes 0", failed(strided_proofs.order_queries(turns.Turn(restepped(text, 24, 4)))))  # just enough for that

    def test_turns_that_read_what_others_write(self):
        """10 to 14 is written, 0 to 4 and 20 to 24 are read. With a step of 10 the next turn finds at 0 what this one wrote, and this one reads what the
        turn after the next writes. With 12 only one byte pair meets: 20 to 24 and 22 to 26. With 24 nothing does."""
        _, text, *_ = blocks()["step24_32"]
        meets = lambda step: {k[:-2] for k, v in failed(strided_proofs.order_queries(turns.Turn(restepped(text, 24, step)))).items() if v == BOTH}  # noqa: E731
        self.assertEqual(meets(10), {"loads of later turns", "loads of earlier turns"})
        self.assertEqual(meets(12), {"loads of later turns", "loads of earlier turns"})
        self.assertEqual(meets(7), {"loads of later turns", "loads of earlier turns"})
        self.assertEqual(meets(24), set())
        self.assertEqual(meets(-24), set())

    def test_the_numbers_of_turns(self):
        """With 2^56 turns of 128 bytes the address would go around once."""
        _, text, *_ = blocks()["step128_32"]
        turn = turns.Turn(text)
        self.assertEqual(strided_proofs.most(turn), 1 << 50)
        self.assertEqual(failed(strided_proofs.order_queries(turn)), {})
        keep = strided_proofs.most
        try:
            strided_proofs.most = lambda turn: 1 << 58
            self.assertEqual(failed(strided_proofs.order_queries(turn)), {"far 0": BOTH})
        finally:
            strided_proofs.most = keep

    def test_the_plugin_refuses_them(self):
        m, = surveyed("several")
        why = {x["function"]: x["why"] for x in m["loops"] if "turn" not in x}
        self.assertEqual({k: why.get(k) for k in ("overlaps", "looks_back", "far")},
                         {"overlaps": "writes further than a step", "looks_back": "reads what an earlier turn wrote", "far": "steps that are too long"})


# -- Blocks ----------------------------------------------------------------------------------------------------------------

def in_front(code, *asm):
    """The same block with some instructions in front. The constants behind it stay at multiples of 32."""
    more, _ = elf.assemble("front", "\n".join(asm))
    return more + b"\x90" * (-len(more) % 32) + code


def gather(code):
    return next(i for i in machine.decode(code) if i.mnemonic in strided_isa.KINDS)


class Blocks(unittest.TestCase):
    def prove(self, names):
        """Loads, stores, results and gaps of the machine code, the conditions in front, and the order: `unsat` in Bitwuzla and in Z3"""
        jobs = []
        for name in names:
            turn, text, some, (head, body) = blocks()[name]
            self.assertTrue(strided_proofs.sparse(turn), name)
            jobs += [(name, ("order", (text,))), (name, ("entrance", (text, head, body))), *((name, ("block", (text, *some[w]))) for w in LANES)]
        rows = planner.each(strided_planner.one_proof, [job for _, job in jobs], T.JOBS, [f"{job[0]} {name}" for name, job in jobs])
        self.assertEqual({(name, r["name"]): r["why"] for (name, _), r in zip(jobs, rows) if not r["proved"]}, {})
        self.assertTrue(all(r["queries"] for r in rows))
        print(f"\n  {len(names)} loops, {len(names) * len(LANES)} blocks, {sum(r['queries'] for r in rows)} queries, all unsat in both solvers, {sum(r['seconds'] for r in rows):.0f} s when they were asked", end="")

    def test_nobody_is_forgotten(self):
        """The methods below have all loops."""
        self.assertEqual(sorted(n for some in PROVED.values() for n in some), sorted(blocks()))

    def test_nothing_is_left_out(self):
        """The queries that are asked, and what they allow, for one loop, against numbers written down here"""
        turn, _, some, _ = blocks()["step24_32"]
        names = [n.split("/")[-1] for n, _ in strided_proofs.block_queries(turn, *some[4])]
        self.assertLessEqual({"reads of stream 0", "writes of stream 0", "gaps of stream 0"}, set(names))
        self.assertEqual({int(re.match(r"stream 0 byte (\d+)", n)[1]) for n in names if n.startswith("stream 0 byte")}, {10, 34, 58, 82})
        self.assertEqual(strided_proofs.loaded(turn, 0, 4), [(0, 4), (20, 28), (44, 52), (68, 76), (92, 96)])
        self.assertEqual(strided_proofs.together(strided_proofs.stored(turn, 0), 24, 4), [(10, 14), (34, 38), (58, 62), (82, 86)])
        turn, *_ = blocks()["columns16"]
        self.assertEqual(strided_proofs.loaded(turn, 0, 4), [(0, 62)])  # a step of 16: gaps of two bytes may be loaded
        self.assertEqual(strided_proofs.together(strided_proofs.stored(turn, 0), 16, 1), [(0, 2), (4, 6), (8, 10), (12, 14)])

    def test_no_masked_moves(self):
        """A store is one element of its own. Nothing that writes several and leaves some out."""
        seen = set()
        for name, (turn, _, some, _) in blocks().items():
            for lanes, (_, code) in some.items():
                for i in machine.decode(code):
                    self.assertNotIn(X.MNEMONIC[i.mnemonic], ("VPMASKMOVD", "VPMASKMOVQ", "VMASKMOVPS", "VMASKMOVPD", "VMASKMOVDQU"))
                    seen.add(i.mnemonic)
        self.assertLessEqual({M.VPGATHERDD, M.VPGATHERDQ, M.VPINSRB, M.VPINSRW}, seen)

    def test_a_store_into_a_gap(self):
        """One byte more is written: `writes` and `gaps` find it, and so does `stream` where another turn loads that byte. If it is written back as
        it was, only the permissions say no: another thread may use it."""
        for name, gap in (("step24_32", 9), ("step24_32", 14), ("columns16", 2), ("columns32", 31), ("back32_16", -1), ("step6_8", 5)):
            turn, _, some, _ = blocks()[name]
            for lanes in LANES[:2]:
                spec, code = some[lanes]
                with self.subTest(f"{name} {gap} {lanes}"):
                    said = failed(strided_proofs.block_queries(turn, spec, in_front(code, f"mov byte ptr [rsi + {gap}], 7")))
                    self.assertEqual((said.pop("writes of stream 0"), said.pop("gaps of stream 0")), (BOTH, BOTH))
                    self.assertEqual(bool(said), any(lo <= gap < hi for lo, hi in strided_proofs.together(strided_proofs.fetched(turn, 0), turn.streams[0]["stride"], lanes)))
                    self.assertTrue(all(k.startswith("stream 0 byte") and v == BOTH for k, v in said.items()), said)
        turn, _, some, _ = blocks()["step24_32"]
        spec, code = some[8]
        self.assertEqual(failed(strided_proofs.block_queries(turn, spec, in_front(code, "movzx eax, byte ptr [rsi + 21]", "mov byte ptr [rsi + 9], al"))), {"writes of stream 0": BOTH, "gaps of stream 0": BOTH})
        said = failed(strided_proofs.block_queries(turn, spec, in_front(code, "movzx eax, byte ptr [rsi + 9]", "mov byte ptr [rsi + 9], al")))
        self.assertEqual(said, {"reads of stream 0": BOTH, "writes of stream 0": BOTH})

    def test_a_gather_that_reads_one_byte_too_far(self):
        """The last bytes of a turn are 20 to 24 of 24, say. One byte further is the first of the next turn, so it is there for all lanes but the last,
        and the results are wrong. Behind the last lane nobody loads anything, and `reads` says so."""
        for name in ("step24_32", "back24_32", "step64_64", "step128_32"):
            turn, _, some, _ = blocks()[name]
            for lanes in LANES:
                spec, code = some[lanes]
                far = max((i for i in machine.decode(code) if i.mnemonic in strided_isa.KINDS), key=lambda i: turns.signed(i.memory_displacement, 64))
                at = iced.Decoder(64, code[far.ip:far.ip + far.len], ip=0)
                at = far.ip + at.get_constant_offsets(at.decode()).displacement_offset
                bad = bytearray(code)
                self.assertNotIn(bad[at], (0x7F, 0xFF))
                bad[at] += 1
                with self.subTest(f"{name} {lanes}"):
                    said = failed(strided_proofs.block_queries(turn, spec, bytes(bad)))
                    self.assertEqual(said.pop("reads of stream 0", None), BOTH)
                    self.assertTrue(said and all(k.startswith("stream 0 byte") for k in said), said)

    def test_a_gather_with_one_register_twice(self):
        turn, text, some, _ = blocks()["step24_32"]
        spec, code = some[8]
        i, bad = gather(code), bytearray(code)
        d = iced.RegisterExt.number(i.op0_register)
        self.assertEqual(code[i.ip], 0xC4)
        bad[i.ip + 2] = bad[i.ip + 2] & 0x87 | (~d & 15) << 3  # VEX.vvvv is the mask
        with self.assertRaises((solver.Reject, ValueError)):
            strided_proofs.block_queries(turn, spec, bytes(bad))
        self.assertFalse(solver.conclude("repeated", lambda: strided_proofs.block_queries(turn, spec, bytes(bad))).verified)

    def test_a_wrong_result(self):
        turn, _, some, _ = blocks()["step24_32"]
        spec, code = some[4]
        said = failed(strided_proofs.block_queries(turn, spec, in_front(code, "add dword ptr [rsi + 48], 1")))
        self.assertEqual({k.split(".")[0] for k in said}, {"stream 0 byte 58", "writes of stream 0", "gaps of stream 0"})
        self.assertEqual(set(said.values()), {BOTH})


# One method for each step, so that parts can run on their own
PROVED = {f"step_{step}": [n for n, (x, _) in GRID.items() if abs(x) == step] for step in STEPS} | {"records": [*BUTTERFLIES, "copies_field", "copies_two", "copies_half"]}
for _name, _some in PROVED.items():
    setattr(Blocks, f"test_proved_{_name}", lambda self, some=_some: self.prove(some))


# -- Guarded ---------------------------------------------------------------------------------------------------------------

_CHILD = """
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
from pare_opt_x86_ext import machine
from pare_x86_core import model_check
machine.quiet()
job = json.loads(sys.stdin.read())
start = bytes((0xA5 ^ i * 37) & 255 for i in range(4096))
a, b = model_check.Arena(1), model_check.Arena(1)
plain, out = ctypes.CDLL(job["plain"]), []
numbers = (ctypes.c_uint64 * 1)(0)  # the only number from outside: how many turns were done before
for name, code, library, step, low, high, turns, own in job["runs"]:
    old = getattr(plain, name)
    old.argtypes, old.restype = [ctypes.c_void_p, ctypes.c_size_t], None
    if code:
        block = model_check.Executable(bytes.fromhex(code), ctypes.c_uint64, [ctypes.c_void_p, ctypes.c_void_p])
        new = lambda p, n: block.call(numbers, p)
    else:
        new = getattr(ctypes.CDLL(library), name)
        new.argtypes, new.restype = [ctypes.c_void_p, ctypes.c_size_t], None
    far = (turns - 1) * step
    first, last = low + min(0, far), high + max(0, far)
    # The first byte that is used is the first of the page, and then the last one is the last
    for at in (-first, 4096 - last):
        for x in (a, b):
            x.write(x.lo, start)
        print(name, turns, at, file=sys.stderr, flush=True)
        old(a.lo + at, turns)
        new(b.lo + at, turns)
        want, got = a.read(a.lo, 4096), b.read(b.lo, 4096)
        mine = {at + t * step + o for t in range(turns) for lo, hi in own for o in range(lo, hi)}
        out.append([got == want, all(got[i] == start[i] for i in range(4096) if i not in mine), sum(got[i] != start[i] for i in mine)])
    if code:
        block.close()
print(json.dumps(out))
"""


class Guarded(unittest.TestCase):
    def run_all(self, runs):
        r = model_check.run_isolated(_CHILD, json.dumps({"plain": str(plain("fields")), "runs": runs}).encode(), args=[str(TOOLS)])
        self.assertFalse(model_check.faulted(r), f"a page was touched that must not be: {r.stderr.decode()[-200:]}")
        self.assertEqual(r.returncode, 0, r.stderr.decode()[-2000:])
        rows = json.loads(r.stdout)
        self.assertEqual(len(rows), 2 * len(runs))
        for k, (same, gaps, changed) in enumerate(rows):
            if not same or not gaps or not changed:
                self.fail(f"{runs[k // 2][0]} {runs[k // 2][6]} turns: same results {same}, gaps untouched {gaps}, {changed} bytes changed")
        return len(rows)

    def test_the_grid(self):
        """Every step, size and direction is there, with a block for each of these numbers of turns."""
        self.assertEqual(len(GRID), 2 * (len(STEPS) * len(BYTES) - 1))
        self.assertLessEqual(set(GRID), set(blocks()))
        for name, (step, size) in GRID.items():
            turn, _, some, _ = blocks()[name]
            self.assertEqual((turn.streams[0]["stride"], len(turn.streams)), (step, 1))
            self.assertLessEqual(set(LANES), set(some))
            self.assertEqual(some[4][0]["numbers"], [-1])

    def own(self, name):
        turn = blocks()[name][0]
        used = strided_proofs.stored(turn, 0) + strided_proofs.fetched(turn, 0)
        return min(lo for lo, _ in used), max(hi for _, hi in used), strided_proofs.stored(turn, 0)

    def test_blocks(self):
        """The machine code of each block by itself, which is where the vectors are"""
        runs = []
        for name, (step, size) in GRID.items():
            low, high, own = self.own(name)
            self.assertEqual((low, high), (0, abs(step)))
            runs += [[name, blocks()[name][2][w][1].hex(), "", step, low, high, w, own] for w in LANES]
        n = self.run_all(runs)
        print(f"\n  {len(runs)} blocks, {n} runs with the first or the last byte at a page without access: no fault, every gap as before", end="")

    def test_whole_functions(self):
        """The loops with these blocks inside, for several numbers of turns"""
        runs = []
        for w in LANES:
            so, _, names = lowered("fields", w)
            self.assertEqual(names, set(GRID))
            for name, (step, size) in GRID.items():
                low, high, own = self.own(name)
                runs += [[name, "", str(so), step, low, high, n, own] for n in (1, w - 1, w, w + 1, 2 * w, 2 * w + 3, 4096 // abs(step)) if n * abs(step) <= 4096]
        n = self.run_all(runs)
        print(f"\n  {len(runs)} calls of rewritten functions, {n} runs with the first or the last byte at a page without access: no fault, every gap as before", end="")

    def test_a_canary_that_is_hit(self):
        """The harness itself: a block that writes one byte too many is noticed, and one that leaves the page is stopped."""
        name = "step24_32"
        low, high, own = self.own(name)
        code = blocks()[name][2][4][1]
        with self.assertRaisesRegex(AssertionError, "gaps untouched False"):
            self.run_all([[name, in_front(code, "not byte ptr [rsi + 33]").hex(), "", 24, low, high, 4, own]])
        with self.assertRaisesRegex(AssertionError, "a page was touched"):
            self.run_all([[name, in_front(code, "movzx eax, byte ptr [rsi + 96]").hex(), "", 24, low, high, 4, own]])


# -- Whole -----------------------------------------------------------------------------------------------------------------

def call(library, name, count, *result):
    f = getattr(ctypes.CDLL(str(library)), name)
    f.argtypes, f.restype = [ctypes.c_void_p] * count + [ctypes.c_size_t], ctypes.c_size_t if result else None
    return f


class Whole(unittest.TestCase):
    def same(self, a, b, size, calls):
        """The same buffer afterwards, and the same result. `calls`: (offsets of the pointers, turns)"""
        done = 0
        for (offsets, n), data in calls:
            got = []
            for f in (a, b):
                mem = (ctypes.c_ubyte * size).from_buffer_copy(data)
                got.append((f(*(ctypes.addressof(mem) + o for o in offsets), n), bytes(mem)))
            if got[0] != got[1]:
                at = [i for i in range(size) if got[0][1][i] != got[1][1][i]]
                self.fail(f"{offsets}, {n} turns: results {got[0][0]} {got[1][0]}, bytes {at[:12]}")
            done += 1
        return done

    def test_none_of_the_old_refusals(self):
        for name in SOURCES:
            for how in T.PASSES:
                for m in surveyed(name, how):
                    for x in m["loops"]:
                        for s in [x.get("why") or "", *(b for b in (m["turns"][x["turn"]]["blocks"] if "turn" in x else ()) if isinstance(b, str))]:
                            self.assertFalse(any(old in s for old in LEGACY), f"{name} {x['function']}: {s}")
        by = {x["function"]: x for x in surveyed("columns")[0]["loops"]}
        for name, (step, _) in BUTTERFLIES.items():
            self.assertEqual({(a["stride"], a["strategy"]) for a in by[name]["access"]}, {(step, "gather_scatter")})
        self.assertEqual(by["columns16"]["access"][0]["writes"], [[0, 2], [4, 2], [8, 2], [12, 2]])

    def matrices(self, name, size, rng):
        for n in (*range(0, 40), 64, 65, 100):
            for at in (64, 64 + rng.randrange(1, 64)):
                yield ((at,), n), rng.randbytes(4096)

    def test_columns(self):
        """Rows of 16 and of 32 bytes, written in every second column or in all of eight. The first half of an lto makes vector code of the
        eight itself, so nothing is left to lower there."""
        total = 0
        for how in T.PASSES:
            for lanes in (*LANES, 32):
                so, ir, names = lowered("columns", lanes, how)
                mine = {*BUTTERFLIES, "copies_field"} - ({"eight16", "eight32"} if how == "lto" else set())
                self.assertLessEqual(mine, names)
                for name in sorted(mine):
                    total += self.same(call(plain("columns", how), name, 1), call(so, name, 1), 4096, self.matrices(name, 4096, random.Random(f"{name}{lanes}{how}")))
        print(f"\n  {total} calls with the same result", end="")

    def overlapping(self, name, rng):
        """One stream in front of the other, behind it, and on top of it"""
        middle = {"against": 1700}.get(name, 100)
        for _ in range(500):
            n = rng.choice((0, 1, 3, 4, 5, 8, 9, 15, 16, 17, 31, 33, 40))
            d = middle + rng.randrange(64)
            s = d + rng.randrange(-90, 91) if rng.random() < 0.6 else rng.randrange(100, 1500) if name == "against" else 2100 + rng.randrange(400)
            yield ((d, max(s, 0)), n), rng.randbytes(4096)

    def test_streams_that_may_overlap(self):
        total = 0
        for how in T.PASSES:
            for lanes in LANES:
                so, ir, names = lowered("several", lanes, how)
                for name in ("apart", "against", "rows", "counts"):
                    self.assertIn(name, names)
                    result = [1] if name == "counts" else []
                    total += self.same(call(plain("several", how), name, 2, *result), call(so, name, 2, *result), 4096, self.overlapping(name, random.Random(f"{name}{lanes}{how}")))
        print(f"\n  {total} calls with the same result", end="")

    def test_data_that_ends_the_loop(self):
        total = 0
        for how in T.PASSES:
            so, _, names = lowered("several", 16, how)
            self.assertIn("until", names)
            rng, some = random.Random(how), []
            for _ in range(1500):
                data = bytearray(rng.randbytes(2048).replace(b"\0", b"\1"))
                for _ in range(rng.randrange(6)):
                    data[rng.randrange(600)] = 0
                some.append((((1024 + rng.randrange(64), rng.randrange(64)), rng.randrange(600)), bytes(data)))
            total += self.same(call(plain("several", how), "until", 2, 1), call(so, "until", 2, 1), 2048, some)
        print(f"\n  {total} calls with the same result", end="")

    def test_a_function_of_its_own(self):
        """Where there are several loops, the fast one is moved out. What stays are the conditions and a call. The first half of an lto unrolls
        loops and leaves a second one behind for the rest, so there every function has several."""
        sizes = {}
        for how in T.PASSES:
            so, ir, _ = lowered("several", 16, how)
            names = set(re.findall(r"^define internal preserve_mostcc [^\n]*@([\w.]+\.evis\.vec_lanes[\w.]*)\(", ir, re.M))
            loops = collections.Counter(x["function"] for m in surveyed("several", how) for x in m["loops"])
            alone = {n for n in ("apart", "against", "rows", "until", "counts") if loops[n] == 1}
            self.assertEqual(alone, {"apart", "against"} if how == "default" else set())
            self.assertEqual({n.split(".evis.")[0] for n in names}, {"apart", "against", "rows", "until", "counts"} - alone, names)
            for n in names:
                self.assertRegex(T.body(ir, n), r"^define internal preserve_mostcc ")
                self.assertRegex(T.body(ir, n.split(".evis.")[0]), rf"call preserve_mostcc [^\n]*@{re.escape(n)}\(")
                self.assertRegex(T.body(ir, n), r"<\d+ x i\d+>")
                self.assertNotRegex(T.body(ir, n.split(".evis.")[0]), r"@llvm\.x86\.avx2\.gather")
            for n in alone:  # the only loop of its function stays where it is
                self.assertIn("evis.fast", T.body(ir, n))
            size = lambda so: {x.split()[3]: int(x.split()[1], 16) for x in T.run(["nm", "-S", so]).stdout.splitlines() if len(x.split()) == 4}  # noqa: E731
            old, new = size(plain("several", how)), size(so)
            sizes[how] = {n: (old[n], new[n], sum(v for k, v in new.items() if k.startswith(n + ".evis.vec_lanes"))) for n in ("rows", "until", "counts")}
        print(f"\n  bytes of the function before, after, and of the part that was moved out: {sizes}", end="")

    def test_the_older_loops(self):
        """`test_evis_vec_plugin.py` compares all of them with the older plugin. Here: which strategy each stream of theirs has."""
        seen = {}
        for x in T.look(T.bitcode(T.ext.loops()), "default<O3>", "older")[0]["loops"]:
            for a in x.get("access", ()):
                seen.setdefault(a["strategy"], set()).add(a["stride"])
        self.assertEqual(set(seen), {"contiguous", "frame_weave"}, seen)
        self.assertLessEqual(max(seen["frame_weave"]), 16)


# -- Planned ---------------------------------------------------------------------------------------------------------------

@once
def contracts():
    """(contracts, survey) of the columns, both from one run of the real library"""
    d = T.fresh("columns.both")
    (d / "contracts").mkdir()
    T.llvm("opt", f"-load-pass-plugin={T.evis()}", "-passes=default<O3>", "-disable-output", compiled("columns")["default"],
           env={"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec", "EVIS_CONTRACT_OUT": d / "contracts", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks,function,locs,acyclic=400"})
    return d / "contracts", d / "survey/vec"


@once
def made(force):
    return strided_planner.make(*contracts(), T.JOBS, force=force)


class Planned(unittest.TestCase):
    def test_from_end_to_end(self):
        """Eight rows at once. The contract of the loop is the turn of the plugin, the block does eight of them, and what is lowered is what was proved."""
        entries, evidence, rows = made(8)
        self.assertEqual({r["function"]: r["why"] for r in rows if r["why"]}, {})
        self.assertLessEqual(set(BUTTERFLIES), {e["function"] for e in entries})
        for e in evidence.values():
            self.assertEqual({p["name"].split()[1] for p in e["proofs"]}, {"block", "entrance", "order"})
            self.assertTrue(all(p["proved"] and p["queries"] for p in e["proofs"]))
            self.assertGreater(e["turn_proof"]["goals"], 0)
        chosen = [T.entry(e["function"], e["ir"], e["header"], "vec_lanes", e["hook"], lanes=e["lanes"], turn_sha256=e["turn"]) for e in entries]
        out, said = T.rewrite(compiled("columns")["default"], "default<O3>", "planned", T.plan("planned", chosen))
        self.assertEqual({f: [a for _, a, _ in s] for f, s in said.items()}, {e["function"]: ["lowered"] for e in entries})
        so, done = T.library(out), 0
        for name in BUTTERFLIES:
            rng = random.Random(name)
            for f in range(3):
                done += Whole.same(self, call(plain("columns"), name, 1), call(so, name, 1), 4096, Whole.matrices(self, name, 4096, rng))
        print(f"\n  {', '.join(sorted(e['function'] for e in entries))}: {sum(p['queries'] for e in evidence.values() for p in e['proofs'])} queries unsat in both solvers, {done} calls with the same result", end="")

    def test_a_block_that_llvm_makes_a_call_of(self):
        """Many turns that write zeros are `memset` for LLVM, which is no code that could be proved. It used to end the plan of a whole workspace."""
        text = "\n".join(f"""define void @pare_ext_{name}(ptr %numbers, ptr noalias %p) #0 {{
  call void @llvm.memset.p0.i64(ptr align 1 %p, i8 0, i64 {n}, i1 false)
  ret void
}}""" for name, n in (("few_4", 64), ("many_32", 2048)))
        path = T.fresh("zeros") / "zeros.ll"
        path.write_text(text + '\ndeclare void @llvm.memset.p0.i64(ptr, i8, i64, i1)\nattributes #0 = { nounwind "target-cpu"="x86-64-v3" }\n')
        codes = machine.compiled(path)
        self.assertEqual(set(codes), {"pare_ext_few_4", "pare_ext_many_32"})
        few, many = ({"name": f"pare_ext_{name}", "lanes": n} for name, n in (("few_4", 4), ("many_32", 32)))
        self.assertEqual(machine.usable({"text": "t", "blocks": [few, many, "no"]}, codes), {"text": "t", "blocks": [few, "32 turns at once are a call or have a branch", "no"]})

    def test_what_is_worth_it(self):
        """Nobody forces anything: no copy of fields, and the columns where LLVM has no vectors of its own"""
        entries, evidence, rows = made(None)
        why = {r["function"]: r["why"] for r in rows}
        self.assertEqual({why[n] for n in ("copies_field", "copies_two", "copies_half")}, {"not cheaper"})
        self.assertTrue(all(why[r["function"]] in ("", "LLVM vectorizes this loop itself") for r in rows if not r["function"].startswith("copies")), why)
        print(f"\n  planned: {[(e['function'], e['lanes'], evidence[e['proof']]['cost'], evidence[e['proof']]['steps']) for e in entries]}", end="")

    def test_steady(self):
        """What the arbiter divides: uops of a turn as it is, by uops of a turn in the block"""
        best = {}
        for name in (*BUTTERFLIES, "copies_field", "copies_two", "copies_half"):
            turn, text, some, _ = blocks()[name]
            steps = next(x["steps"] for x in surveyed("columns")[0]["loops"] if x["function"] == name)
            best[name] = max(strided_planner.scalar(turn, steps) / strided_planner.kernel(code, turn, w) for w, (_, code) in some.items())
        for name, x in best.items():
            with self.subTest(name):
                (self.assertLess if name.startswith("copies") else self.assertGreaterEqual)(x, 1.5)
        print("\n  best steady: " + ", ".join(f"{n} {x:.2f}" for n, x in best.items()), end="")

    def test_the_arbiter_reads_it(self):
        """The plan and its evidence have the form of `planner.py`, so `adapters.from_x86_ext` takes them. Its gate about steady decides as above."""
        entries, evidence, _ = made(8)
        path = WORK / "arbiter.json"
        kernels.write_plan(path, entries)
        path.with_suffix(".proofs.json").write_text(json.dumps({"entries": evidence, "loops": []}))
        said = {}
        for c in adapters.from_x86_ext(path):
            said[c.function] = {g.name: g.passed for g in arbiter.gates(c)}["steady_state"]
        self.assertEqual(said, {**dict.fromkeys(BUTTERFLIES, True), "copies_field": False, "copies_two": False, "copies_half": False})


def setUpModule():
    machine.quiet()
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    T.WORK = WORK
    T.ext.WORK = WORK / "ext"
    T.ext.WORK.mkdir()


def tearDownModule():
    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
