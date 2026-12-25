#!/usr/bin/env python3
"""Loops in which data chooses between two ways, for `llvm-plugin/evis/evis_vec_symbolic.cpp` and `tools/pare_opt_x86_ext`.

    python3 -B tools/test_pare_opt_x86_ext_ifconv.py [Class ...]

    Rules      the rules of `ifconv_isa.py` against those of the executor, by both solvers; against this processor and x86-model
    Proofs     every loop below is planned with all its proofs; changed claims, changed machine code and unsafe loops are refused
    Exact      the lowered library gives the same bytes as rustc's own: every alignment, 0 to 256 turns, next to pages without access
    Random     loops with two or more ways made up by a random generator, lowered without a proof
    Profit     which loops are left alone although a block of them would be faster

The classes do not depend on each other and may run side by side. What they share with `test_pare_opt_x86_ext.py` comes from there.
"""
import copy
import ctypes
import json
import mmap
import random
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import test_pare_opt_x86_ext as base  # noqa: E402
from pare_opt_x86_ext import ifconv_isa, kernels, machine, meaning, planner, proofs, turns  # noqa: E402
from pare_x86_core import solver  # noqa: E402

BOTH = (0, 1)
# name -> as in `base.SHAPES`
SHAPES = {"clamp": (1, 0, 2, 0, 0, BOTH), "letters_case": (1, 0, 1, 0, 0, BOTH), "charset": (1, 0, 1, 0, 0, BOTH), "eight_modes": (1, 0, 2, 0, 0, BOTH), "pack": (2, 0, 4, 0, 0, BOTH),
          "mode_select": (1, 0, 3, 0, 0, BOTH), "transform": (8, 0, 8, 0, 0, BOTH), "alpha": (4, 0, 4, 0, 0, BOTH), "threshold": (1, 0, 2, 0, 0, BOTH), "accumulate": (4, 0, 2, 0, 0, BOTH),
          "two_tables": (1, 0, 1, 0, 0, BOTH), "real4": (4, 0, 8, 0, 1, BOTH), "leaves_on_one_way": (1, 0, 1, 0, 0, BOTH), "last_chosen": (1, 0, 1, 0, 0, BOTH), "short_circuit": (1, 0, 3, 0, 0, BOTH),
          "nested": (2, 0, 2, 0, 0, BOTH), "variable_shift": (4, 0, 8, 0, 0, BOTH), "both_read": (1, 0, 2, 0, 0, BOTH),
          "last_store_moves": (2, 0, 1, 0, 0, BOTH)}
# name -> (shape, what the plugin says about it)
UNSAFE = {"one_way_writes": ((1, 0, 1, 0, 0, (0,)), "only one of two ways writes"), "divides": ((1, 0, 1, 0, 0, (0,)), "a division by something that is not a constant"),
          "writes_here_or_there": ((2, 0, 1, 0, 0, (0,)), "data decides where the loop writes"),
          "remainder": ((4, 0, 4, 0, 0, (0,)), "a division by something that is not a constant"),
          "one_way_reads": ((1, 0, 2, 0, 0, (0,)), "a value from the turn before that the first turns do not read"), "index_of_one_way": ((1, 0, 1, 0, 0, (0,)), "a table that may be smaller"),
          "running_sum": ((4, 0, 4, 0, 0, (0,)), "a carried value"), "calls": ((1, 0, 1, 0, 0, (0,)), "a call"), "loop_inside": ((1, 0, 1, 0, 0, (0,)), "through a loop with a loop inside"),
          "volatile": ((1, 0, 1, 0, 0, (0,)), "a store of an unusual kind"), "state_of_one_way": ((1, 0, 1, 0, 0, (0,)), "only one of two ways changes some state"),
          "data_moves_on": ((1, 0, 1, 1, 0, (0,)), "")}

SOURCE = r"""
extern "C" { fn getpid() -> i32; }
#[inline(always)] fn swirl(x: u8, k: u8) -> u8 { (x.wrapping_mul(29) ^ k).rotate_left(3).wrapping_add(x >> 2) }
loops! {
    clamp(d, s, n, a, _b) {
        for i in 0..n {
            let x = (get::<i16>(s, i) as i32 * a as i16 as i32 + 64) >> 7;
            if x < 0 { *d.add(i) = (x >> 9) as u8 & 3; } else if x > 255 { *d.add(i) = 255 - ((x >> 12) as u8 & 7); } else { *d.add(i) = x as u8; }
        }
        0
    }
    letters_case(d, s, n, _a, _b) {
        for i in 0..n {
            let c = *s.add(i);
            *d.add(i) = if c.is_ascii_uppercase() { swirl(c, 32) } else if c.is_ascii_digit() { swirl(b'9' - c, 7) ^ 0x11 } else if c == b'_' { b'-' } else { c.wrapping_add(c >> 3).wrapping_mul(5) };
        }
        0
    }
    charset(d, s, n, _a, _b) {
        for i in 0..n {
            *d.add(i) = match *s.add(i) { c @ b'A'..=b'Z' => c - 65, c @ b'a'..=b'z' => c - 71, c @ b'0'..=b'9' => c + 4, b'+' => 62, b'/' => 63, c => swirl(c, 1) | 0x80 };
        }
        0
    }
    eight_modes(d, s, n, a, _b) {
        for i in 0..n {
            let (c, k) = (*s.add(2 * i), *s.add(2 * i + 1));
            *d.add(i) = match k & 7 {
                0 => swirl(c, 5), 1 => c.wrapping_mul(7).wrapping_add(k), 2 => (c ^ k).rotate_left(1).wrapping_mul(3), 3 => c.wrapping_sub(k).wrapping_mul(11) ^ c,
                4 => (c >> 3 ^ k).wrapping_mul(a as u8), 5 => !c.wrapping_add(k << 2).wrapping_mul(13), 6 => swirl(k, 9) & c, _ => c.wrapping_mul(c) >> 1,
            };
        }
        0
    }
    pack(d, s, n, a, _b) {
        for i in 0..n {
            let x = get::<u32>(s, i);
            if x & 1 != 0 { put::<u16>(d, i, ((x >> 3 & 31) << 11 | (x >> 10 & 63) << 5 | x >> 27) as u16); }
            else { put::<u16>(d, i, ((x >> 1 & 0x7fff) as u16).wrapping_mul(a as u16 | 1) ^ (x >> 16) as u16); }
        }
        0
    }
    mode_select(d, s, n, _a, _b) {
        for i in 0..n { // a pixel is predicted from one of three neighbours
            let (a, b, c) = (*s.add(3 * i) as i16, *s.add(3 * i + 1) as i16, *s.add(3 * i + 2) as i16);
            *d.add(i) = if a <= b && a <= c { (((a << 1) ^ (a >> 3)) + 1) as u8 } else if b <= c { (((b >> 1) ^ b) - 9) as u8 } else { ((c ^ (c << 2)) + (b >> 2)) as u8 };
        }
        0
    }
    transform(d, s, n, _a, _b) {
        for i in 0..n { // a row of the inverse transform of H.264, with a short cut for rows that are nearly zero
            let x: [i16; 4] = get(s, i);
            if (x[1] | x[2] | x[3]) & 0x7000 == 0 { put(d, i, [x[0].wrapping_shl(3); 4]); continue; }
            let (e0, e1) = (x[0].wrapping_add(x[2]), x[0].wrapping_sub(x[2]));
            let (o0, o1) = ((x[1] >> 1).wrapping_sub(x[3]), x[1].wrapping_add(x[3] >> 1));
            put(d, i, [e0.wrapping_add(o1), e1.wrapping_add(o0), e1.wrapping_sub(o0), e0.wrapping_sub(o1)]);
        }
        0
    }
    alpha(d, s, n, _a, _b) {
        for i in 0..n {
            let (x, y) = (get::<u32>(s, i), get::<u32>(d, i));
            let w = x >> 24;
            if w == 255 { put::<u32>(d, i, x); } else if w < 8 { put::<u32>(d, i, y | 0xff00_0000); } else {
                let (even, odd) = ((y & 0xff00ff).wrapping_mul(256 - w) >> 8, (y >> 8 & 0xff00ff).wrapping_mul(256 - w));
                put::<u32>(d, i, x.wrapping_add(even & 0xff00ff | odd & 0xff00ff00));
            }
        }
        0
    }
    threshold(d, s, n, a, b) {
        for i in 0..n {
            let x = get::<u16>(s, i);
            *d.add(i) = if x > a as u16 { ((x - a as u16).wrapping_mul(3) >> 5) as u8 ^ b as u8 } else { ((a as u16).wrapping_sub(x) >> 7) as u8 | 1 };
        }
        0
    }
    accumulate(d, s, n, a, _b) {
        for i in 0..n {
            let (x, y) = (get::<i16>(s, i) as i32, get::<i32>(d, i));
            if x > a as i16 as i32 { put(d, i, y.wrapping_add(x.wrapping_mul(x))); } else { put(d, i, y.wrapping_sub(x >> 1) ^ (y >> 7 & 1)); }
        }
        0
    }
    two_tables(d, s, n, a, _b) {
        for i in 0..n {
            let c = *s.add(i);
            *d.add(i) = if c & 0x80 != 0 { T256[(c ^ 0x5a) as usize].wrapping_mul(3) ^ a as u8 } else { T16[(c >> 4) as usize].wrapping_add(c.wrapping_mul(9)) };
        }
        0
    }
    real4(d, s, n, a, _b) {
        let k = f32::from_bits(a as u32);
        for i in 0..n {
            let (x, y) = (get::<f32>(s, 2 * i), get::<f32>(s, 2 * i + 1));
            if x > y { put(d, i, (x * k - y) * k); } else { put(d, i, (y * y - x) * x); }
        }
        0
    }
    leaves_on_one_way(d, s, n, _a, _b) {
        let mut i = 0;
        while i < n {
            let c = *s.add(i);
            if c & 1 != 0 { let x = swirl(c, 3); if x == 0x77 { break; } *d.add(i) = x ^ 1; } else { *d.add(i) = (c >> 1).wrapping_mul(7) ^ c; }
            i += 1;
        }
        i as u64
    }
    last_chosen(d, s, n, a, _b) {
        let (mut last, mut i) = (3u8, 0usize);
        while i < n {
            let c = *s.add(i);
            last = if c > a as u8 { swirl(c, 77) } else { c.wrapping_mul(3).wrapping_add(c >> 4) ^ 5 };
            *d.add(i) = last;
            i += 1;
        }
        last as u64 | (i as u64) << 8
    }
    short_circuit(d, s, n, a, b) {
        for i in 0..n {
            let (x, y, z) = (*s.add(3 * i), *s.add(3 * i + 1), *s.add(3 * i + 2));
            *d.add(i) = if x > a as u8 && (swirl(y, 1) < b as u8 || swirl(z, 2) & 3 == 3) { swirl(x ^ y, 1) } else { swirl(z, 8).wrapping_sub(y) };
        }
        0
    }
    nested(d, s, n, a, _b) {
        for i in 0..n {
            let x = get::<u16>(s, i);
            let y = if x & 4 != 0 { if x > 9000 { if x & 8 != 0 { x.wrapping_mul(77) ^ 5 } else { x.rotate_left(5).wrapping_mul(3) } } else { x.wrapping_mul(x) >> 3 } }
                    else if x < a as u16 { (x >> 5).wrapping_mul(1001) } else { x.wrapping_sub(a as u16).wrapping_mul(9) };
            put(d, i, y ^ x >> 8);
        }
        0
    }
    variable_shift(d, s, n, _a, _b) {
        for i in 0..n {
            let (x, k) = (get::<u32>(s, 2 * i), get::<u32>(s, 2 * i + 1) & 0xffff003f);
            if k < 32 { put(d, i, (x << k).wrapping_mul(5) ^ x); } else { put(d, i, (x >> (k & 15)).wrapping_add(x.wrapping_mul(3))); }
        }
        0
    }
    last_store_moves(d, s, n, a, _b) {
        for i in 0..n { // LLVM keeps one store for the last ones of both ways, at an address that depends on the way
            let c = *s.add(i);
            if c > a as u8 && swirl(c, 5) & 6 != 0 && swirl(c, 6) & 9 != 0 { let x = c ^ 0x55; *d.add(i) = x; *d.add(n + i) = x; }
            else { let (x, y) = (swirl(c, 9), (c >> 1).wrapping_mul(7).wrapping_add(3)); *d.add(n + i) = x; *d.add(i) = y; }
        }
        0
    }
    both_read(d, s, n, _a, _b) {
        for i in 0..n {
            let c = *s.add(2 * i);
            if c & 1 != 0 { let y = *s.add(2 * i + 1); *d.add(i) = swirl(y, c); } else { let y = *s.add(2 * i + 1); *d.add(i) = (y >> 2).wrapping_mul(c) ^ y; }
        }
        0
    }
}
// None of these may get a block: on the way that is not taken it would do something that the program does not.
loops! {
    one_way_writes(d, s, n, _a, _b) { for i in 0..n { let c = *s.add(i); if c > 99 { *d.add(i) = swirl(c, 3); } } 0 }
    divides(d, s, n, a, _b) { for i in 0..n { let c = *s.add(i); *d.add(i) = if c > 9 { (a as u32 / c as u32) as u8 } else { swirl(c, 3) }; } 0 }
    remainder(d, s, n, a, _b) { for i in 0..n { let c = get::<i32>(s, i); put::<i32>(d, i, if c > 0 { (a as i32 >> 1) % c } else { c.wrapping_mul(3) ^ 9 }); } 0 }
    one_way_reads(d, s, n, _a, _b) { for i in 0..n { let c = *s.add(i); *d.add(i) = if c & 1 != 0 { swirl(*s.add(n + i), c) } else { c.wrapping_mul(3) ^ 9 }; } 0 }
    index_of_one_way(d, s, n, _a, _b) { for i in 0..n { let c = *s.add(i); *d.add(i) = if c < 64 { *T64.get_unchecked(c as usize) ^ 3 } else { swirl(c, 3) }; } 0 }
    writes_here_or_there(d, s, n, _a, _b) { for i in 0..n { let c = *s.add(i); if c > 99 { *d.add(i) = swirl(c, 3); } else { *d.add(n + i) = swirl(c, 5); } } 0 }
    running_sum(d, s, n, _a, _b) { let mut x = 0u32; for i in 0..n { let c = get::<u32>(s, i); x = if c & 1 != 0 { x.wrapping_add(c).wrapping_mul(3) } else { x ^ c >> 3 }; put(d, i, x); } x as u64 }
    calls(d, s, n, _a, _b) { for i in 0..n { let c = *s.add(i); *d.add(i) = if c == 7 { (getpid() > 0) as u8 } else { swirl(c, 3) }; } 0 }
    loop_inside(d, s, n, _a, _b) { for i in 0..n { let c = *s.add(i); let mut x = c; if c & 1 != 0 { let mut k = c; while k > 3 { x = swirl(x, k); k >>= 1; } } *d.add(i) = x; } 0 }
    volatile(d, s, n, _a, _b) { for i in 0..n { let c = *s.add(i); if c & 1 != 0 { d.add(i).write_volatile(swirl(c, 1)); } else { d.add(i).write_volatile(swirl(c, 2)); } } 0 }
    state_of_one_way(d, s, n, a, _b) {
        let mut hits = a; let p = hidden(&mut hits as *mut u64 as *const usize) as *mut u64;
        for i in 0..n { let c = *s.add(i); if c > 200 { *p = 17; *d.add(i) = swirl(c, 1); } else { *d.add(i) = swirl(c, 2) ^ 1; } }
        *p
    }
    data_moves_on(d, s, n, _a, _b) { let (mut i, mut k) = (0, 0); while i < n { let c = *s.add(i); if c & 0x80 != 0 { *d.add(k) = swirl(c, 1); i += 2; } else { *d.add(k) = c; i += 1; } k += 1; } k as u64 }
}
"""


@base.once
def loops():
    path = base.WORK / "branches.rs"
    path.write_text((base.HERE / "test_loops.rs").read_text().split("loops! {")[0] + SOURCE)
    return path


@base.once
def surveyed():
    return base.survey(loops(), base.WORK / "survey_branches")


@base.once
def plain():
    return base.rustc(loops(), base.WORK / "plain_branches")


@base.once
def planned():
    return planner.make(*surveyed(), base.JOBS, lambda x: x["function"] in {**SHAPES, **UNSAFE}, force="any")


def best(name):
    """(contract, loop, turn, the block that is planned, its code, the entrance) of one loop"""
    (found, x, turn, codes, enter, _), = planner.gather(*surveyed(), lambda x: x["function"] == name)
    lanes = planner.width(turns.Turn(turn["text"]), turn["blocks"], codes, x["steps"], "any")[0]
    spec = next(b for b in turn["blocks"] if isinstance(b, dict) and b["lanes"] == lanes)
    return found[0], x, turn, spec, codes[spec["name"]], (turn["lanes"], enter[turn["lanes"]["name"]])


class Rules(unittest.TestCase):
    def test_two_definitions_agree(self):
        got = ifconv_isa.agree()
        self.assertEqual(len(got), 2 * len(ifconv_isa.RULES))
        self.assertEqual([k for k, same in got.items() if not same], [])

    def test_wrong_rules_are_noticed(self):
        bad, table = ifconv_isa.wrong()
        got, names = ifconv_isa.agree(table), {machine.X.MNEMONIC[m].lower() for m in bad}
        self.assertEqual({k.split()[0] for k, same in got.items() if not same}, names)

    def test_processor(self):
        """Every instruction in the blocks of the library here, and every rule of `ifconv_isa` by itself"""
        forms, without = meaning.instructions([surveyed()[1]])
        self.assertEqual(without, {})
        encoder, some = __import__("iced_x86").Encoder(64), []
        for m in ifconv_isa.RULES:
            for wide in (False, True):
                encoder.encode(ifconv_isa._instruction(m, wide), 0)
                some.append(encoder.take_buffer())
        r = meaning.against_cpu([*forms.values(), *some], 60, 3)
        self.assertEqual(r["mismatches"], [])
        kept = dict(machine.X._EXEC)
        try:  # and the rules of `ifconv_isa` themselves, not the ones that the executor had
            machine.X._EXEC.update(ifconv_isa.RULES)
            own = meaning.against_cpu(some, 200, 4)
            machine.X._EXEC.update(ifconv_isa.wrong()[1])
            bad = meaning.against_cpu(some, 200, 4)
        finally:
            machine.X._EXEC.clear()
            machine.X._EXEC.update(kept)
        self.assertEqual(own["mismatches"], [])
        self.assertGreaterEqual(len(bad["mismatches"]), 5)
        print(f"\n  {r['runs'] + own['runs']:,} runs of {r['instructions']} instructions on this processor, 0 differ")

    def test_formal_model(self):
        """x86-model executes one form of each and accepts what the processor answered; one wrong bit is refused."""
        said, refused = meaning.against_model(sorted(machine.X.MNEMONIC[m].lower() for m in ifconv_isa.RULES))
        self.assertEqual({k: v for k, v in said.items() if v}, {})
        self.assertTrue(all(refused.values()), refused)
        self.assertEqual(len(said), len(ifconv_isa.RULES))


def swapped(d):
    """The two sides of the first choice, exchanged"""
    below = turns.Turn(json.dumps(d)).below([n for o in d["outs"] for _, n in o["elements"]])
    n = next((n for i, n in enumerate(d["nodes"]) if n["op"] == "select" and i in below), None)
    if n is None:
        return False
    n["a"][1], n["a"][2] = n["a"][2], n["a"][1]


def bound(ops, change):
    def edit(d):
        """Another constant in an operation that decides or masks"""
        below = turns.Turn(json.dumps(d)).below([n for o in d["outs"] for _, n in o["elements"]] + [g["node"] for g in d["stop"]])
        for i, n in enumerate(d["nodes"]):
            if n["op"] in ops and i in below:
                for k, a in enumerate(n["a"]):
                    c = d["nodes"][a]
                    if c["op"] == "const" and c["w"] > 1:
                        d["nodes"].insert(i, {**c, "c": [str(change(int(c["c"][0])) % (1 << c["w"]))]})  # a number of its own: others may use the old one
                        renumber(d, i)
                        d["nodes"][i + 1]["a"][k] = i
                        return None
        return False
    return edit


def renumber(d, at):
    """A node was put in at this place: all numbers from there on move by one."""
    up = lambda x: x + (x >= at)  # noqa: E731
    for i, n in enumerate(d["nodes"]):
        if i != at:
            n["a"] = [up(a) for a in n["a"]]
    for s in d["slots"]:
        s.update({k: up(s[k]) for k in ("first", "form", "now", "at") if k in s})
    for name in ("once", "count", "stop"):
        for g in d[name]:
            g["node"] = up(g["node"])
    d["late"] = [up(x) for x in d["late"]]
    for name in ("streams", "tables", "blocks", "scratch", "kept"):
        for x in d[name]:
            x["root"] = up(x["root"])
            if "now" in x:
                x["now"] = up(x["now"])
    for o in d["outs"]:
        o["elements"] = [[off, up(n)] for off, n in o["elements"]]


LIES = {"the other way round": swapped, "another bound": bound(("ult", "slt"), lambda c: c + 2), "another mask": bound(("and",), lambda c: c ^ 1), "another number to compare with": bound(("eq",), lambda c: c ^ 1)}


def lie(job):
    """(what, who refuses it). The contract is the real one; so are the code of the block and the entrance."""
    machine.quiet()
    name, what, contract, about, text, spec, code = job
    d = json.loads(text)
    given = iter(n["of"] for n in about["nodes"] if "of" in n)  # the same places in the same order: symbols are never added
    nodes = [{**n, "of": next(given)} if "of" in n else n for n in d["nodes"]]
    fits = json.loads(json.dumps(about["live"]))
    names = {json.dumps(n["of"], sort_keys=True): i for i, n in enumerate(nodes) if "of" in n}
    for x in fits:
        x["node"] = names.get(json.dumps(x["what"], sort_keys=True), 0)
    facts, _ = planner.check(contract, {**about, **{k: v for k, v in d.items() if k in about}, "nodes": nodes, "live": fits}, text)
    who = [] if facts else ["contract"]
    try:
        if not solver.conclude("block", lambda: list(proofs.block_queries(turns.Turn(text), spec, code)), {}, budget_ms=10000).verified:
            who.append("block")
    except (solver.Reject, KeyError, IndexError, ValueError):
        who.append("block")
    return f"{name}: {what}", who


class Proofs(unittest.TestCase):
    def test_every_loop_is_planned_with_all_its_proofs(self):
        entries, evidence, rows = planned()
        self.assertEqual({e["function"] for e in entries}, set(SHAPES), [(r["function"], r["why"]) for r in rows if r["why"]])
        forks = {r["function"]: r["forks"] for r in rows if not r["why"]}
        self.assertGreaterEqual(sum(n > 0 for n in forks.values()), 12, forks)
        seconds = {}
        for e in entries:
            x = evidence[e["proof"]]
            self.assertTrue(all(p["proved"] and p["queries"] for p in x["proofs"]))
            self.assertLessEqual({"block", "entrance", "order"} | ({"page"} if e["function"] == "leaves_on_one_way" else set()), {p["name"].split()[0] for p in x["proofs"]})
            seconds[e["function"]] = e["lanes"], forks[e["function"]], x["cost"], x["steps"], sum(p["queries"] for p in x["proofs"]), round(sum(p["seconds"] for p in x["proofs"]), 1)
        used = set()
        for e in entries:
            for i in machine.decode(best(e["function"])[4]):
                used.add(machine.X.MNEMONIC[i.mnemonic].lower())
        self.assertTrue(used & {"vpblendvb", "vblendvps"}, used)
        print("\n  loop: (turns at once, choices, instructions per turn, steps, questions, seconds)", *seconds.items(), sep="\n    ")
        print("  choosing instructions in these blocks:", sorted(u for u in used if u.startswith(("vpblendv", "vblendv", "vpcmp", "vcmp", "vpmin", "vpmax", "vpand", "vptest", "vpmovmsk"))))

    def test_unsafe_loops_are_refused(self):
        entries, _, rows = planned()
        self.assertEqual({e["function"] for e in entries} & set(UNSAFE), set())
        why = {}
        for m in kernels.survey(surveyed()[1]):
            for x in m["loops"]:
                if x["function"] in UNSAFE and (x["innermost"] or x["function"] == "loop_inside"):
                    why.setdefault(x["function"], []).append(x.get("why", "understood"))
        for name, (_, reason) in UNSAFE.items():
            self.assertTrue(name in why and all("understood" != w for w in why[name]), (name, why.get(name)))
            self.assertTrue(any(reason in w for w in why[name]), (name, reason, why[name]))
        # An entry that somebody writes by hand does not help either.
        like, hashes, headers = {e["function"]: e for e in entries}["threshold"], {}, {}
        for m in kernels.survey(surveyed()[1]):
            hashes.update(m["functions"])
            headers.update({x["function"]: x["header"] for x in m["loops"] if x["function"] in UNSAFE})
        forged = [{**{k: v for k, v in like.items() if k != "digest"}, "function": f, "ir": hashes[f], "header": headers[f]} for f in UNSAFE if f in headers]
        so, log = base.lowered(loops(), "forged_branches", forged)
        self.assertEqual({f: s[0][0] for f, s in log.items()}, {e["function"]: "skipped" for e in forged}, log)
        self.assertEqual(base.text_of(so), base.text_of(plain()))

    def test_lies_about_choices_are_refused(self):
        jobs = []
        for name in ("clamp", "charset", "pack", "threshold", "two_tables", "last_chosen", "real4", "leaves_on_one_way", "last_store_moves"):
            contract, x, turn, spec, code, _ = best(name)
            for what, edit in LIES.items():
                d = json.loads(turn["text"])
                if edit(d) is not False:
                    jobs.append((name, what, contract, x["about"], json.dumps(d), spec, code))
        self.assertGreater(len(jobs), 18)
        self.assertEqual({j[1] for j in jobs}, set(LIES))
        contract, x, turn, spec, code, _ = best("threshold")
        self.assertEqual(lie(("threshold", "nothing", contract, x["about"], turn["text"], spec, code))[1], [], "the real claim must pass the same way")
        with base.pool() as p:
            got = dict(p.map(lie, jobs))
        self.assertEqual({k for k, who in got.items() if "contract" not in who}, set(), got)
        self.assertGreaterEqual(sum("block" in who for who in got.values()), 3 * len(got) // 4, got)
        print(f"\n  {len(got)} lies, all refused by the contract, {sum('block' in who for who in got.values())} by the machine code too")

    def test_shifts_and_lookups_on_the_way_not_taken(self):
        """What the proof of a block takes for granted has to be proved for both ways. A shift without its mask and a table that is too
        small would only go wrong on the way that the loop does not take."""
        contract, x, turn, *_ = best("variable_shift")
        d = json.loads(turn["text"])
        t = turns.Turn(turn["text"])
        outs = [n for o in d["outs"] for _, n in o["elements"]]
        self.assertTrue(all(t.counts(t.below([n]) - t.always(n)) for n in outs))
        for i in t.counts(t.below(outs)):  # x << (k & 31) becomes x << k
            at = d["nodes"][i]
            holder, slot = (d["nodes"][at["a"][1]], 0) if d["nodes"][at["a"][1]]["op"] == "zext" else (at, 1)
            by = d["nodes"][holder["a"][slot]]
            if by["op"] == "and" and at["op"] == "shl":
                holder["a"][slot] = by["a"][0]
        self.assertNotEqual(d, json.loads(turn["text"]))
        print("\n  refused:", self.refused(contract, x, d))

    def refused(self, contract, x, d):
        nodes = [{**n, "of": of["of"]} if "of" in n else n for n, of in zip(d["nodes"], x["about"]["nodes"])]
        facts, why = planner.check(contract, {**x["about"], "nodes": nodes, "tables": d["tables"]}, json.dumps(d))
        self.assertIsNone(facts)
        return why

    def test_a_table_that_is_too_small_for_one_way(self):
        contract, x, turn, *_ = best("two_tables")
        d = json.loads(turn["text"])
        at = max(range(len(d["tables"])), key=lambda i: d["tables"][i]["size"])
        d["tables"][at]["size"] = 128
        self.refused(contract, x, d)

    def test_changed_blends_are_not_proved(self):
        """The mask of a blend comes from another register, or its two sources change places. That may be proved only where it makes no
        difference: the wrong mask of an inner choice does no harm if the outer one never asks for it. The processor has the last word."""
        jobs, alike = [], []
        for name in ("clamp", "charset", "pack", "alpha", "two_tables", "nested"):
            _, _, turn, spec, code, _ = best(name)
            for i in [i for i in machine.decode(code) if i.mnemonic in (machine.M.VPBLENDVB, machine.M.VBLENDVPS, machine.M.VBLENDVPD)][:2]:
                raw = bytearray(code[i.ip:i.ip + i.len])
                raw[-1] ^= 0x10
                jobs.append((turn["text"], spec, code, i.ip, bytes(raw)))
                alike.append(same_here(turns.Turn(turn["text"]), code, code[:i.ip] + bytes(raw) + code[i.ip + i.len:]))
        self.assertGreater(len(jobs), 9)
        with base.pool() as p:
            proved = list(p.map(base.broken_code, jobs))
        self.assertEqual([k for k, (yes, same) in enumerate(zip(proved, alike)) if yes and not same], [])
        self.assertLessEqual(sum(proved), 1)
        print(f"\n  {len(jobs)} blocks with a changed blend: {len(jobs) - sum(proved)} refused, {sum(proved)} proved, which does the same as the right one in 40,000 runs on this processor")


def same_here(turn, *codes, runs=40000):
    """Do these blocks leave the same memory behind on this processor? They get pointers: the outer values, the streams, the tables."""
    rng, made, size = random.Random(9), [], 8192
    for code in codes:
        page = mmap.mmap(-1, 1 << 16, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
        page.write(code)
        made.append((ctypes.CFUNCTYPE(ctypes.c_uint64, *[ctypes.c_void_p] * 6)(ctypes.addressof(ctypes.c_char.from_buffer(page))), page))
    count = 1 + len(turn.streams) + len(turn.tables)
    assert count <= 6 and not turn.d["paged"]
    room = ctypes.create_string_buffer(count * size)
    at = [ctypes.addressof(room) + k * size + size // 2 for k in range(count)] + [0] * (6 - count)
    for k in range(runs):
        if k % 64 == 0:
            start = rng.randbytes(count * size)
        near = [rng.randbytes(256) for _ in range(count)]
        left = []
        for f, _ in made:
            ctypes.memmove(room, start, count * size)
            for a, x in zip(at, near):
                ctypes.memmove(a, x, 256)
            left.append((f(*at), room.raw))
        if left[0] != left[1]:
            return False
    return True


class Exact(unittest.TestCase):
    def test_the_proved_library(self):
        so, log = base.lowered(loops(), "proved_branches", planned()[0])
        self.assertEqual({k: {a for a, _ in v} for k, v in log.items()}, dict.fromkeys(SHAPES, {"lowered"}), log)
        calls, nans = base.exact(self, plain(), so, {**SHAPES, **{k: s for k, (s, _) in UNSAFE.items() if k != "divides"}})
        self.assertLessEqual(set(nans), {"real4"})
        print(f"\n  {calls:,} calls in {len(SHAPES)} loops next to pages without access, 0 differ; NaNs with other bits: {nans or 'none'}")

    def test_every_number_of_turns_at_once(self):
        total = {}
        for w in base.WIDTHS:
            entries = base.unproved(surveyed()[1], w, SHAPES)
            if entries:
                so, log = base.lowered(loops(), f"branches_w{w}", entries)
                self.assertEqual({a for v in log.values() for a, _ in v}, {"lowered"}, log)
                total[w] = len(entries), base.exact(self, plain(), so, {n: SHAPES[n] for n in log}, last=80, seed=w)[0]
        self.assertGreaterEqual(len(total), 3)
        print("\n  turns at once: (loops, calls)", total)


def random_ways(rng, t, to, leaves, data, writes, depth):
    """Statements that write all elements, on every way through nested tests of the data"""
    if not depth or rng.random() < 0.15:
        return " ".join(f"put::<{to}>(d, {writes} * i + {k}, {base.expression(rng, t, leaves, rng.randrange(2, 4))} as {to});" for k in range(writes))
    x, y = rng.choice(data), rng.choice(leaves)
    test = rng.choice([f"({x} as {t}) < ({y} as {t})", f"{x} & 5 == 4", f"{x} as u8 > {rng.randrange(20, 230)}", f"{x} as u8 & 3 != 0 && ({y} as u8).wrapping_mul(7) > 60", f"{x} == {rng.choice(data)} as _"])
    if rng.random() < 0.2:
        arms = " ".join(f"{k} => {{ {random_ways(rng, t, to, leaves, data, writes, 0)} }}" for k in range(3))
        return f"match {x} as u8 & 3 {{ {arms} _ => {{ {random_ways(rng, t, to, leaves, data, writes, depth - 1)} }} }}"
    a, b = (random_ways(rng, t, to, leaves, data, writes, depth - 1) for _ in range(2))
    leave = f"if {x} as u8 == {rng.randrange(256)} {{ break; }} " if rng.random() < 0.08 else ""
    return f"if {test} {{ {leave}{a} }} else {{ {b} }}"


def random_library(seed, count):
    rng, prelude, made = random.Random(seed), (base.HERE / "test_loops.rs").read_text().split("loops! {")[0], {}
    for i in range(count):
        ti, to, t = (rng.choice(["u8", "i8", "u16", "i16", "u32", "i32"]) for _ in range(3))
        reads, writes, inside = rng.randrange(1, 4), rng.randrange(1, 3), rng.random() < 0.3
        lines = [f"let x{k} = get::<{ti}>(s, {reads} * i + {k});" for k in range(reads)]
        data = [f"x{k}" for k in range(reads)]
        if inside:
            lines.append(f"let y = get::<{to}>(d, {writes} * i);")
        leaves = data + ["y"] * inside + ["a"]
        after, result, before = "", "i as u64", ""
        if rng.random() < 0.3:
            before, after, result = f"let mut last = 9 as {ti};", f"last = if {rng.choice(data)} as u8 > 77 {{ {rng.choice(data)}.wrapping_mul(3) ^ 5 }} else {{ {rng.choice(data)} }};", "(i as u64) ^ (last as u64) << 20"
        made[f"w{i}"] = f"""#[no_mangle] pub unsafe extern "C" fn w{i}(d: *mut u8, s: *const u8, n: usize, a: u64, _b: u64) -> u64 {{
    let mut i = 0usize; {before}
    while i < n {{ {' '.join(lines)} {random_ways(rng, t, to, leaves, data, writes, rng.randrange(1, 4))} {after} i += 1; }}
    {result}
}}""", (writes * base.INTS[to] // 8, 0, reads * base.INTS[ti] // 8, 0, 0, BOTH)
    return prelude + "\n".join(x for x, _ in made.values()), {k: s for k, (_, s) in made.items()}


class Random(unittest.TestCase):
    SEEDS = (1, 2)

    def test_random_ways(self):
        by, calls, forks = {}, 0, 0
        for seed in self.SEEDS:
            text, shapes = random_library(seed, 90)
            source = base.WORK / f"ways{seed}.rs"
            source.write_text(text)
            a, (_, found) = base.rustc(source, base.WORK / f"ways{seed}_plain"), base.survey(source, base.WORK / f"ways{seed}_survey", contracts=False)
            split = {x["function"] for m in kernels.survey(found) for x in m["loops"] if x.get("forks")}
            forks += len(split)
            for w in base.WIDTHS:
                entries = base.unproved(found, w, split)
                so, log = base.lowered(source, f"ways{seed}_w{w}", entries)
                self.assertEqual({x for v in log.values() for x, _ in v} - {"lowered"}, set(), log)
                by[w] = by.get(w, 0) + len(log)
                calls += base.exact(self, a, so, {n: shapes[n] for n in log}, last=70, seed=seed * 100 + w)[0]
        print(f"\n  {calls:,} calls, 0 differ; {forks} loops with ways that data chooses, lowered by turns at once: {by}")
        self.assertGreater(forks, 45)
        self.assertGreater(sum(by.values()), 100)

    def test_no_byte_that_nobody_needs_spoils_others(self):
        source = base.WORK / "ways_lint.rs"
        source.write_text(random_library(7, 90)[0])
        for folder in (surveyed()[1], base.survey(source, base.WORK / "ways_lint", contracts=False)[1]):
            for m in kernels.survey(folder):
                self.assertEqual(base.spoiled(base.run([kernels.LLVM / "opt", "-S", "-passes=verify", m["blocks"], "-o", "-"], base.LIB).stdout), [])


class Profit(unittest.TestCase):
    def test_what_is_left_alone(self):
        """Fills and plain moves in few steps stay as they are; loops that compute something are judged by their cost."""
        found = {}
        for _, x, turn, codes, _, _ in planner.gather(*base.surveyed(), lambda x: x["function"] in base.SHAPES):
            t = turns.Turn(turn["text"])
            found[x["function"]] = t.calculates(), planner.idle(t, x["steps"]), planner.idle(t, planner.PLAIN)
        for name in ("copy_apart", "fill_pixels"):
            self.assertEqual(found[name], (False, True, False), name)
        for name in ("bgr", "swap16"):  # nothing is computed, but every byte gets to another place
            self.assertEqual(found[name], (False, False, False), name)
        for name in ("ycbcr", "hex_digits", "five_bits", "table32", "blend", "axpy4"):
            self.assertEqual(found[name][:2], (True, False), name)

    def test_two_ways_need_a_larger_gain(self):
        _, x, turn, *_ = best("clamp")
        t = turns.Turn(turn["text"])
        codes = planner.gather(*surveyed(), lambda x: x["function"] == "clamp")[0][3]
        least = min(machine.cost(codes[b["name"]], len(t.streams)) / b["lanes"] for b in turn["blocks"] if isinstance(b, dict))
        steps = int(1.7 * least) + 5 if least > 25 else None
        for forks, factor in ((0, 1.5), (3, 2)):
            self.assertIsNone(planner.width(t, turn["blocks"], codes, factor * least - 0.01, None, forks))
            self.assertIsNotNone(planner.width(t, turn["blocks"], codes, max(factor * least, least + 4) * 1.3 + 0.01, None, forks))
        self.assertTrue(steps is None or planner.width(t, turn["blocks"], codes, steps, None, 3) is None)


def setUpModule():
    base.setUpModule()


def tearDownModule():
    base.tearDownModule()


if __name__ == "__main__":
    unittest.main(verbosity=2)
