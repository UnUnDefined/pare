#!/usr/bin/env python3
"""Tests of partitions that write each element once, to the end of the output where it stays: *(x <= pivot ? a++ : b++) = x. LLVM makes one store of that, to an address that is a
`select`. Also of what comes with such loops in real sorts: a pivot that is read again for each element, a carried value that is calculated when a turn is over, and loops with a
single step in a turn. `Target::Tight`, `Stream::Stride` = 0, `Carried::Form` and `Lift` in evis_vec_dynout.cpp, `Cut` and what follows it in dynout_proofs.py.

    python3 tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_w4_semantic_partition.py [Class ...]
"""
import copy
import ctypes
import functools
import json
import random
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import test_evis_vec_dynout as base  # noqa: E402  (what it has for loops, memory and `opt`; its tests stay there)
from evis_opt import arbiter, plan_schema  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86_ext import dynout_isa, dynout_planner, dynout_proofs as proofs_of, kernels, planner, proofs  # noqa: E402
from pare_x86_core import solver  # noqa: E402

base.WORK = base.ROOT / "target/w4-partition-test" / base.WORK.name
PROVED, SPOILED = base.PROVED, base.SPOILED
planned, lowered, library, answers, Arena, module, function = base.planned, base.lowered, base.library, base.answers, base.Arena, base.module, base.function
once = functools.lru_cache(None)
SHAPES = {}  # name -> what the generators below were told, for `data` and for the numbers that the tests expect


# -- loops ----------------------------------------------------------------------------------------------------------------------
# All of them are f(p, n, q, t, r): n turns read at p and write at q and r. t is what the data is compared with, or where that lies.

def choice(name, w=32, key=None, steps=8, ways=("up", "up"), pred="ule", pivot=False, run=False, how="gep", back=False, alias="", pivot_once=False, limit=False):
    """`steps` elements in a turn, each of which goes to the output q if it compares like `pred`, and else to r. `ways`: where the two grow. `pivot`: t is an address, and every step
    reads there again. `run`: the number of elements seen when one of the outputs was last empty. `how`: a cursor moves on by a number (gep) or by a choice (select). `back`: the
    input is read from its end on. `limit`: the loop ends when there are not enough elements left for one more turn, so its counter is one of elements."""
    size, key = w // 8, key or w
    SHAPES[name] = {"w": w, "key": key, "steps": steps, "pivot": pivot, "outputs": 2, "wide": 8 if size < 8 and set(ways) == {"up"} and not back and steps != 4 else 4, "lift": 1}
    if steps < 4:
        SHAPES[name]["lift"] = 4 if w == 64 else 8  # turns that become one
    begin = f"  %all = mul i64 %n, {steps * size}\n"
    begin += "".join(f"  %{a}.last = sub i64 %all, {size}\n  %{a}.first = getelementptr i8, ptr %{a}, i64 {f'%{a}.last' if way == 'down' else 0}\n" for a, way in zip("qr", ways))
    begin += f"  %in = getelementptr i8, ptr %p, i64 {'%all' if back else 0}\n"
    begin += "  %at = inttoptr i64 %t to ptr\n" if pivot else "" if key == 64 else f"  %tt = trunc i64 %t to i{key}\n"
    phis = [("a0", "ptr", "%q.first", f"%a{steps}"), ("b0", "ptr", "%r.first", f"%b{steps}"), ("scan", "ptr", "%in", "%scan.next")]
    lines = []
    if run:
        phis += [("seen", "i64", "0", "%seen.next"), ("run", "i64", "0", "%run.next")]
    for s in range(steps):
        off = -(s + 1) * size if back else s * size
        lines.append(f"  %ax{s} = getelementptr inbounds i8, ptr %scan, i64 {off}\n  %x{s} = load i{w}, ptr %ax{s}, align 1\n")
        x, v = f"%x{s}", "%t" if key == 64 else "%tt"
        if key < w:
            lines.append(f"  %k{s} = trunc i{w} {x} to i{key}\n")
            x = f"%k{s}"
        if pivot:
            v = "%v0" if pivot_once else f"%v{s}"
            if not (pivot_once and s):
                lines.append(f"  %v{s} = load i{key}, ptr %at, align 1\n")
        lines.append(f"  %is{s} = icmp {pred} i{key} {x}, {v}\n  %to{s} = select i1 %is{s}, ptr %a{s}, ptr %b{s}\n  store i{w} %x{s}, ptr %to{s}, align 1\n")
        for o, way, bit in zip("ab", ways, (f"%is{s}", f"%no{s}")):
            far = size if way == "up" else -size
            if o == "b":
                lines.append(f"  %no{s} = xor i1 %is{s}, true\n")
            if how == "select":
                lines.append(f"  %{o}{s}.on = getelementptr inbounds i8, ptr %{o}{s}, i64 {far}\n  %{o}{s + 1} = select i1 {bit}, ptr %{o}{s}.on, ptr %{o}{s}\n")
            else:
                lines.append(f"  %{o}{s}.z = zext i1 {bit} to i64\n  %{o}{s}.m = mul nsw i64 %{o}{s}.z, {far}\n  %{o}{s + 1} = getelementptr inbounds i8, ptr %{o}{s}, i64 %{o}{s}.m\n")
    lines.append(f"  %scan.next = getelementptr inbounds i8, ptr %scan, i64 {(-steps if back else steps) * size}\n")
    ends = f"  %e0 = ptrtoint ptr %a{steps} to i64\n  %e1 = ptrtoint ptr %q.first to i64\n  %e2 = sub i64 %e0, %e1\n"
    if run:
        lines.append(f"  %seen.next = add i64 %seen, {steps}\n  %none.a = icmp eq ptr %a{steps}, %q\n  %none.b = icmp eq ptr %b{steps}, %r\n  %bare = or i1 %none.a, %none.b\n  %run.next = select i1 %bare, i64 %seen.next, i64 %run\n")
        ends += "  %e3 = shl i64 %run.next, 32\n  %e4 = xor i64 %e2, %e3\n  ret i64 %e4"
    else:
        ends += "  ret i64 %e2"
    more = {"latch": f"  %after = add i64 %seen.next, {steps}\n  %more = icmp ule i64 %after, %all.steps\n  br i1 %more, label %loop, label %end"} if limit else {}
    begin += f"  %all.steps = mul i64 %n, {steps}\n" * limit
    text = base.shape(name, phis, "".join(lines).rstrip("\n"), ends, back="loop", alias=alias, begin=begin, **more)
    return text.replace("i64 noundef %cap)", f"ptr {alias}noundef %r)")


def offsets(name, w=64, block=128, steps_back=False, pred="uge", size=128, escape="", at=0, count=None):
    """pdqsort: how far the elements are away that belong on the other side, one byte each, goes to a buffer on the stack. The outer
    loop fills the same buffer again and again. f(p, n, q, t, r): n blocks of `block` elements at p, and what was found goes to q, all blocks one after the other.
    Behind each block the whole buffer goes to r, so that a byte too many is seen. `escape`: more code in front of the loops. `at`: where in the buffer the elements go. `count`: the number of turns, if that is not a constant."""
    far = w // 8
    SHAPES[name] = {"w": w, "key": w, "steps": block, "pivot": False, "outputs": 1, "wide": 8, "lift": 8, "own": size, "count": count}
    step = lambda by: f"  %scan.next = getelementptr inbounds i8, ptr %scan, i64 {by}"  # noqa: E731
    before, after = (step(-far), "") if steps_back else ("", step(far))
    return f"""define i64 @{name}(ptr noalias noundef %p, i64 noundef %n, ptr noalias noundef %q, i64 noundef %t, ptr noalias noundef %r) #0 {{
entry:
  %buffer = alloca [{size} x i8], align 1
  call void @llvm.memset.p0.i64(ptr %buffer, i8 -86, i64 {size}, i1 false)
{escape}  %tt = {f'trunc i64 %t to i{w}' if w < 64 else 'add i64 %t, 0'}
  %some = icmp ne i64 %n, 0
  br i1 %some, label %outer, label %none
none:
  ret i64 0
outer:
  %b = phi i64 [ 0, %entry ], [ %b.next, %next ]
  %all = phi i64 [ 0, %entry ], [ %all.next, %next ]
  %at = mul i64 %b, {block * far}
  %behind = add i64 %at, {block * far}
  %first = getelementptr i8, ptr %p, i64 {'%behind' if steps_back else '%at'}
  %start = getelementptr inbounds i8, ptr %buffer, i64 {at}
  br label %loop
loop:
  %i = phi i64 [ 0, %outer ], [ %i.next, %loop ]
  %end = phi ptr [ %start, %outer ], [ %end.next, %loop ]
  %scan = phi ptr [ %first, %outer ], [ %scan.next, %loop ]
{before}
  %v = trunc i64 %i to i8
  store i8 %v, ptr %end, align 1
  %x = load i{w}, ptr {'%scan.next' if steps_back else '%scan'}, align 1
  %is = icmp {pred} i{w} %x, %tt
  %one = zext i1 %is to i64
  %end.next = getelementptr inbounds i8, ptr %end, i64 %one
{after}
  %i.next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %i.next, {count or block}
  br i1 %more, label %loop, label %found
found:
  %from = ptrtoint ptr %start to i64
  %to = ptrtoint ptr %end.next to i64
  %many = sub i64 %to, %from
  %all.next = add i64 %all, %many
  %whole = mul i64 %b, {size}
  %copy = getelementptr i8, ptr %r, i64 %whole
  call void @llvm.memcpy.p0.p0.i64(ptr %copy, ptr %buffer, i64 {size}, i1 false)
  %put = getelementptr i8, ptr %q, i64 %all
  call void @llvm.memmove.p0.p0.i64(ptr %put, ptr %start, i64 %many, i1 false)
  br label %next
next:
  %b.next = add nuw i64 %b, 1
  %again = icmp ult i64 %b.next, %n
  br i1 %again, label %outer, label %out
out:
  ret i64 %all.next
}}
"""


@once
def every():
    return {
        # fluxsort: eight steps in a turn, the pivot in memory, and how far one side has been empty
        "flux32": choice("flux32", pivot=True, run=True, limit=True), "count32": choice("count32", pivot=True, run=True), "flux64": choice("flux64", 64, pivot=True, run=True), "reverse32": choice("reverse32", pred="ult", pivot=True),
        "steps4": choice("steps4", 64, steps=4), "steps16": choice("steps16", steps=16, pred="slt"), "selects": choice("selects", how="select", pred="sgt"),
        # keys of 4 bytes with 4 more that belong to them
        "pair": choice("pair", 64, 32, pivot=True), "bytes": choice("bytes", 8, steps=8, pivot=True), "bytes16": choice("bytes16", 8, steps=16, pred="ugt"),
        # the second output grows towards the first one, or the input is read from its end on
        "ends32": choice("ends32", ways=("up", "down")), "ends64": choice("ends64", 64, ways=("up", "down"), pred="sge"), "back32": choice("back32", ways=("down", "down"), back=True), "down64": choice("down64", 64, ways=("down", "up"), back=True, pivot=True),
        # a single step in a turn: 4 or 8 turns at once
        "one32": choice("one32", steps=1), "one64": choice("one64", 64, steps=1, pred="slt"), "one8": choice("one8", 8, steps=1), "one32p": choice("one32p", steps=1, pivot=True, how="select"), "one64p": choice("one64p", 64, steps=1, pivot=True),
        "onepair": choice("onepair", 64, 32, steps=1, pivot=True), "two32": choice("two32", steps=2, pivot=True), "oneends": choice("oneends", steps=1, ways=("up", "down")), "oneback": choice("oneback", 64, steps=1, ways=("down", "down"), back=True),
        "noalias": choice("noalias", alias="noalias "),
        # one output: how far away something is, in a buffer on the stack, and elements of 8 bytes
        "left": offsets("left"), "right": offsets("right", steps_back=True, pred="ult"), "left32": offsets("left32", 32, pred="sgt"), "inside": offsets("inside", block=64, size=100, at=20),
    }


KEY = 100


def data(name, n, share, rng):
    """n turns of elements, of which about `share` percent are below KEY"""
    w, key, steps = (SHAPES[name][k] for k in ("w", "key", "steps"))
    top, out = 1 << key, []
    for _ in range(n * steps):
        k = rng.choice((0, KEY - 1, KEY, rng.randrange(KEY))) if rng.randrange(100) < share else rng.choice((KEY, KEY + 1, top - 1, top // 2, top // 2 - 1, rng.randrange(KEY, top)))
        out.append(k | rng.getrandbits(w - key) << key if key < w else k)
    return base.packed(out, w)


def fast_turns(name, n):
    """How many turns the new loop makes of n: all of them, or 4 or 8 at once, and then at least one is left for the loop itself if that is one of single steps"""
    x = SHAPES[name]
    if "own" in x:  # all blocks together
        return n * ((x["steps"] - 1) // 8)
    return (n - 1) // x["lift"] if x["lift"] > 1 else n if n >= 2 else 0


def fast_block(body):
    """The new loop in the text of a function: a block of its own if some turns become one, and else the loop itself, of which the old one is a copy"""
    label = "evis.fast" if "\nevis.fast:" in body else "loop"
    return re.search(rf"^{re.escape(label)}:.*?(?=^\S)", body, re.M | re.S)[0]


def counted(text):
    """The same module, but it counts in @blocks how many turns the new loops make"""
    def one(m):
        old = fast_block(m[0])
        lines = old.splitlines(keepends=True)
        at = next(i for i, x in enumerate(lines) if i and " = phi " not in x)
        lines[at:at] = ["  %blocks = load i64, ptr @blocks\n", "  %more.blocks = add i64 %blocks, 1\n", "  store i64 %more.blocks, ptr @blocks\n"]
        return m[0].replace(old, "".join(lines))
    return re.sub(r"^define i64 .*?^}", one, text, flags=re.M | re.S) + "\n@blocks = global i64 0\n"


@once
def everything():
    """(loops, candidates, rows, module after lowering, what the plugin said, (scalar, fast), folder)"""
    loops = every()
    text = module(*loops.values())
    found, rows, folder = planned("every", text)
    now, log = lowered(folder, found)
    return loops, found, rows, now, log, (library(folder, "scalar", text, "verify"), library(folder, "fast", counted(now))), folder


@once
def surveyed():
    """({loop: (loop, turn)}, {loop: contract}, survey of the module, machine code of its pieces)"""
    contracts, survey = base.look("surveyed", module(*every().values()))
    (m,) = kernels.survey(survey)
    known = {planner.key(c)[0]: c for c in schema.load(contracts, check=False).contracts if c["kind"] == "loop"}
    return {x["function"]: (x, m["turns"].get(x.get("turn"))) for x in m["loops"]}, known, m, proofs_of.compiled(m["blocks"])


LENGTHS = (*range(1, 26), 33, 100, 257)
SHARES = (0, 5, 50, 95, 100)


class Everything(unittest.TestCase):
    """All loops: found, proved from the contract to the machine code, lowered, run"""

    def test_proved(self):
        loops, found, rows, *_ = everything()
        self.assertEqual({r["function"]: r["why"] for r in rows if r["why"]}, {})
        self.assertEqual({c.function for c in found}, set(loops))
        for r in rows:
            name, x = r["function"], SHAPES[r["function"]]
            self.assertEqual((r["mode"], r["lanes"], r["slack"]), ("partition", x["wide"], False), name)
            pieces = ["eight" if x["wide"] == 8 else "four"] * x["outputs"]
            kinds = [p["name"] for p in r["proofs"]]
            self.assertEqual(len(kinds), 2 + len(pieces) + ("own" in x), (name, kinds))
            self.assertEqual(sum(f"pare_dynout_{pieces[0]}" in k for k in kinds), len(pieces), (name, kinds))
            self.assertEqual(sum(k.startswith("saved") for k in kinds), int("own" in x), (name, kinds))
            self.assertTrue(all(p["proved"] for p in r["proofs"]) and r["turn_proof"]["goals"] >= 5, name)
            for p in r["proofs"]:
                if "pare_dynout_" in p["name"] and p["name"].startswith("four"):  # each mask by itself
                    self.assertGreaterEqual(p["queries"], 3 * 2 ** x["wide"] - 2 ** x["wide"], p["name"])

    def test_lowered(self):
        _, found, _, now, log, *_ = everything()
        self.assertEqual([x for x in log if x["action"] != "lowered"], [])
        self.assertEqual(len(log), len(found))
        self.assertEqual(len(re.findall(r"^evis\.apart\d*:", now, re.M)), len(found))

    def test_the_offsets(self):
        """The proof of a piece that writes offsets starts from eight bytes, and is right if all of them are the offset of the first step. The loop around it has to see to that: the
        first turn has the same number eight times, and each other one eight more than the turn before."""
        *_, now, _, _, _ = everything()
        for name in (k for k in every() if "own" in SHAPES[k]):
            body = re.search(rf"^define i64 @{re.escape(name)}\(.*?^}}", now, re.M | re.S)[0]
            phi = re.findall(r"%evis\.index = phi <8 x i8> \[ (\S+|splat \(i8 \d+\)), %evis\.enter \], \[ (%\S+), %evis\.fast \]\n", body)
            self.assertEqual(len(phi), 1, name)
            (start, after), = phi
            if start != "zeroinitializer" and not start.startswith("splat"):
                self.assertRegex(body, rf"{re.escape(start)} = shufflevector <8 x i8> %\S+, <8 x i8> poison, <8 x i32> zeroinitializer\n", name)
            self.assertIn(f"{after} = add <8 x i8> %evis.index, splat (i8 8)\n", body, name)

    def test_each_load_is_frozen_once(self):
        """All that a turn reads is looked at more than once: who goes where, and what is written. That has to be the same number each time, also if it is undef or poison. The same for
        the bits that decide: the mask that says what is written and the number of elements that the cursor moves on by come from one frozen number."""
        *_, now, _, _, _ = everything()
        blocks = {}
        for name in every():
            blocks[name] = fast_block(re.search(rf"^define i64 @{re.escape(name)}\(.*?^}}", now, re.M | re.S)[0])
        for name, block in blocks.items():
            loads = [x for x, at in re.findall(r"(%\S+) = load <\d+ x i8>, ptr (%\S+), align 1\n", block)]
            self.assertTrue(loads, block)
            for x in loads:
                self.assertEqual(len(re.findall(rf"{re.escape(x)}\b", block)), 2, block)
                self.assertRegex(block, rf"= freeze <\d+ x i8> {re.escape(x)}\n")
            masks = re.findall(r"(%\S+) = bitcast <(\d+) x i1> %\S+ to i\2\n", block)
            self.assertEqual(len(masks), 1 if "own" in SHAPES[name] else SHAPES[name]["steps"] * SHAPES[name]["lift"] // SHAPES[name]["wide"], name)
            for x, bits in masks:
                self.assertEqual(re.findall(rf"^.*{re.escape(x)}\b.*$", block, re.M)[1:], [f"  {y} = freeze i{bits} {x}" for y in re.findall(rf"(%\S+) = freeze i{bits} {re.escape(x)}\n", block)], name)
            for n in re.findall(r"@llvm\.ctpop\.i64\(i64 (%\S+)\)", block):
                self.assertRegex(block, rf"{re.escape(n)} = (zext i\d+ %\S+ to i64|and i64|lshr i64)")

    def test_machine_code(self):
        """What the pieces are made of: compress-stores with a table, and nothing but masked stores for elements of 4 and 8 bytes"""
        *_, codes = surveyed()
        for name, code in codes.items():
            k = proofs_of.FOURS.fullmatch(name)
            if not k:
                continue
            ops = {x.split()[0] for x in dynout_isa.instructions([code])}
            self.assertIn("popcnt", ops, name)
            if k[1] in "48":
                self.assertTrue(ops & {"vpmaskmovd", "vpmaskmovq", "vmaskmovps", "vmaskmovpd"} and any(x.startswith(("vperm", "vpshuf")) for x in ops), (name, ops))
            elif k[7]:
                self.assertTrue("vpaddb" in ops or "vpaddb" in str(ops), (name, ops))
            else:
                self.assertIn("vpshufb", ops, name)

    def one(self, name, f, n, source, places, pivot, behind=64):
        """What the function returns, and all memory afterwards"""
        p, q, r = places
        a = p.put(source, behind)
        q.put(b""), r.put(b"")
        key = KEY
        if SHAPES[name]["pivot"]:  # it lies behind the input
            key = pivot.put(KEY.to_bytes(SHAPES[name]["key"] // 8, "little"), 64)
        return f(a, n, q.at + 4096, key, r.at + 4096), p.all(), q.all(), r.all()

    def test_run(self):
        """The same result and the same memory everywhere, whatever share of the data stays, and also behind the last element that stays"""
        *_, libs, _ = everything()
        blocks, rng = ctypes.c_int64.in_dll(libs[1], "blocks"), random.Random(41)
        places, pivot = (Arena(16), Arena(16), Arena(16)), Arena(1)
        for name, x in SHAPES.items():
            if name not in every():
                continue
            scalar, fast = (function(lib, name) for lib in libs)
            for n in (1, 2, 3, 5, 8) if "own" in x else LENGTHS:
                for share in SHARES:
                    source, out, ran = data(name, n, share, rng), [], []
                    for f in (scalar, fast):
                        blocks.value = 0
                        out.append(self.one(name, f, n, source, places, pivot))
                        ran.append(blocks.value)
                    self.assertEqual(out[0][0], out[1][0], (name, n, share))
                    self.assertTrue(out[0] == out[1], (name, n, share))
                    self.assertEqual(ran, [0, fast_turns(name, n)], (name, n, share))

    def test_no_byte_too_many(self):
        """The last byte that the scalar loop writes is the last one in front of a page that nobody may touch"""
        *_, libs, _ = everything()
        rng, p, q, r, pivot = random.Random(42), Arena(), Arena(), Arena(), Arena(1)
        for name, x in SHAPES.items():
            if name not in every() or "own" in x:
                continue
            scalar, fast = (function(lib, name) for lib in libs)
            for n in (2, 3, 5, 17, 24, 25):
                for share in SHARES:
                    a = p.put(data(name, n, share, rng), 64)
                    key = pivot.put(KEY.to_bytes(x["key"] // 8, "little")) if x["pivot"] else KEY
                    places = [y.at + 4096 for y in (q, r)]
                    ends = []
                    for one, two in ((q, r), (r, q)):  # who writes how far? Two runs over different contents: what is the same afterwards was written
                        seen = []
                        for fill in (b"\0", b"\xff"):
                            two.put(b"")
                            ctypes.memmove(one.at, fill * one.size, one.size)
                            scalar(a, n, places[0], key, places[1])
                            seen.append(one.all())
                        ends.append(max((i + 1 for i, (c, d) in enumerate(zip(*seen)) if c == d), default=4096))
                    at, out = [y.at + y.size - (end - 4096) for y, end in zip((q, r), ends)], []
                    for f in (scalar, fast):
                        q.put(b""), r.put(b"")
                        out.append((f(a, n, at[0], key, at[1]), q.all(), r.all()))
                    self.assertTrue(out[0] == out[1], (name, n, share))

    def test_areas_that_overlap(self):
        """However input, outputs and the pivot lie, the result is that of one step after the other. In place, as sorts partition: the first output is the input, and the other one a swap area."""
        *_, libs, _ = everything()
        rng, p, blocks = random.Random(43), Arena(4), ctypes.c_int64.in_dll(libs[1], "blocks")
        ran = {}
        for name in ("flux32", "count32", "flux64", "reverse32", "steps4", "pair", "bytes", "ends32", "back32", "one32", "one64", "one8", "one32p", "one64p", "onepair", "two32", "oneends"):
            x = SHAPES[name]
            scalar, fast, size = *(function(lib, name) for lib in libs), x["w"] // 8
            turns = (24, 41) if x["lift"] > 1 else (3, 9)
            for n in turns:
                long = n * x["steps"] * size
                far = (0, size, 3, 8, 32, 64, long - 32, long - size, long, long + size)
                spots = sorted({s * y for y in far for s in (1, -1)})
                for d in spots:
                    for e in rng.sample(spots, 4) + [d, 2 * long, -2 * long]:
                        for where in (3 * long, *((d, e + size, long - size, 0) if x["pivot"] else ())):  # the pivot: far away, or in one of the areas
                            source, out = data(name, n, 50, rng), []
                            for f in (scalar, fast):
                                p.put(b"")
                                a, blocks.value = p.at + 8192, 0
                                if x["pivot"]:
                                    ctypes.memmove(a + where, KEY.to_bytes(x["key"] // 8, "little"), x["key"] // 8)
                                ctypes.memmove(a, source, len(source))
                                if x["pivot"] and where == 3 * long:
                                    ctypes.memmove(a + where, KEY.to_bytes(x["key"] // 8, "little"), x["key"] // 8)
                                out.append((f(a, n, a + d, a + where if x["pivot"] else KEY, a + e), p.all()))
                            self.assertTrue(out[0] == out[1], (name, n, d, e, where))
                            ran.setdefault(name, {})[n, d, e, where] = blocks.value
        for name, some in ran.items():
            self.assertEqual({bool(x) for x in some.values()}, {False, True}, name)  # some do and some do not
        long = 9 * 8 * 4
        self.assertGreater(ran["reverse32"][9, 0, 2 * long, 3 * long], 0)  # fluxsort: into its own input and a swap area, with the pivot outside of both
        self.assertEqual(ran["reverse32"][9, 0, 2 * long, 0], 0)  # and with the pivot in the output nobody may rely on its staying the same


class Masks(unittest.TestCase):
    """The pieces that write four or eight steps: proved for each mask by itself, run, and spoiled"""

    @classmethod
    def setUpClass(cls):
        *_, cls.m, cls.codes = surveyed()
        cls.text = cls.m["blocks"].read_text()
        cls.pieces = {}
        for n in cls.codes:
            if k := proofs_of.FOURS.fullmatch(n):
                cls.pieces[n] = {"size": int(k[1]), "kept": k[2] == "yes", "up": k[3] == "up", "reverse": k[4] == "rev", "code": cls.codes[n], "tight": bool(k[5]), "over": bool(k[6]), "index": bool(k[7]), "wide": 8 if "_eight_" in n else 4}

    def queries(self, name, code=None, masks=None):
        return proofs_of.four_queries(**{**self.pieces[name], **({"code": code} if code else {})}, masks=masks)

    def changed(self, name, old, new):
        """The machine code of a piece with another line in its IR"""
        body = re.search(rf"^define \w+ @{name}\(.*?^}}", self.text, re.M | re.S)[0]
        self.assertGreaterEqual(len(re.findall(old, body, re.M)), 1, (old, body))
        return proofs_of.assembled(self.text.replace(body, re.sub(old, new, body, count=1, flags=re.M)).encode(), [name])[name]

    def some_masks(self, name):
        return range(16) if self.pieces[name]["wide"] == 4 else (0, 1, 0x80, 0x5A, 0xA5, 0x7F, 0xFE, 0xFF)

    def test_proved_for_each_mask(self):
        """All 16 or 256 masks, both solvers. (`four` asks the same and remembers it.)"""
        kinds = {(x["size"], x["wide"], x["tight"], x["over"], x["index"]) for x in self.pieces.values()}
        self.assertLessEqual({(4, 8, True, False, False), (4, 4, True, False, False), (8, 4, True, False, False), (1, 8, True, False, False), (1, 8, False, True, True)}, kinds)
        for name, x in self.pieces.items():
            every_mask = {f"{m:0{x['wide']}b}" for m in range(1 << x["wide"])}
            some = self.queries(name)
            self.assertEqual({q[0].split()[1].split("/")[0] for q in some}, every_mask, name)
            self.assertGreaterEqual(len(some), 2 << x["wide"], name)
            self.assertEqual(answers(some), PROVED, name)
            r = proofs_of.four(name, x["code"])
            self.assertTrue(r["proved"] and r["queries"] == len(some), (name, r))

    def test_the_processor_agrees(self):
        """Every instruction in all pieces of all loops: what the proofs take it for is what this processor does, and what x86-model says"""
        r = dynout_isa.against_cpu(list(self.codes.values()))
        self.assertEqual(r["mismatches"], [])
        self.assertGreater(r["instructions"], 30)
        said, refused = dynout_isa.against_model({x.split()[0] for x in dynout_isa.instructions(list(self.codes.values()))})
        self.assertEqual({k: v for k, v in said.items() if v}, {})
        self.assertTrue(all(refused.values()))

    def test_run(self):
        """The very code that is proved, against the program written out in Python, for all masks. Where it may write nothing more, the output ends at the guard page."""
        lib, rng, p, q = library(base.fresh("pieces"), "pieces", self.text), random.Random(44), Arena(1), Arena(1)
        for name, x in self.pieces.items():
            f, size, wide = getattr(lib, name), x["size"], x["wide"]
            f.restype, f.argtypes = ctypes.c_int64, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
            for m in range(1 << wide):
                vals = bytearray(rng.randbytes(wide * size))
                if x["index"]:
                    vals = bytearray(vals[:1] * 8)  # the offset of the first step, eight times: `test_the_offsets` looks at the loops for that
                places, count = proofs_of.steps_of(m, x["kept"], x["reverse"], x["tight"] or x["over"], wide)
                a = p.put(bytes(vals))
                for behind in (0, 64):
                    q.put(b"")
                    to = q.at + q.size - behind - size * ((wide if x["over"] else max(len(places), 0)) if x["up"] else 1)
                    want = bytearray(q.all())
                    for k, lane in places.items():
                        at = to - q.at + size * (k if x["up"] else -k)
                        want[at:at + size] = [vals[0] + (wide - 1 - lane if x["reverse"] else lane) & 255] if x["index"] else vals[size * lane:size * (lane + 1)]
                    if x["index"]:
                        p.put(bytes(vals))
                    self.assertEqual(f(a, to, m), count if x["up"] else -count, (name, m))
                    if x["index"]:  # what the next turn starts with
                        self.assertEqual(ctypes.string_at(a, 8), bytes([vals[0] + 8 & 255] * 8), (name, m))
                    got = bytearray(q.all())
                    if x["over"]:  # eight bytes, and those behind the ones that stay may be anything
                        at = to - q.at
                        got[at + count:at + 8] = want[at + count:at + 8]
                    self.assertEqual(got, want, (name, m))

    def test_mutant_wrong_bytes_in_the_tables(self):
        """Another lane, or a place that should not be written, in the row of one mask: that mask is refuted by both solvers, and the others stay proved"""
        for name, x in self.pieces.items():
            size, code = x["size"], x["code"]
            if x["wide"] == 4:
                kind, m = int(x["kept"]) | x["up"] << 1 | x["reverse"] << 2, 5
                row = code.index(proofs_of.places_table(size, x["tight"])) + (16 * kind + m) * 8 * size
                spots = [next(row + i for i in range(4 * size) if code[row + 4 * size + i])]  # the lane of a place that counts
                spots.append(next(row + 4 * size * 1 + i + size - 1 for i in range(0, 4 * size, size)))  # the highest bit of a mask of places
                flips = (1, 0x80)
            else:
                m = 0x5A if x["kept"] else 0xA5
                table = proofs_of.steps_back() if x["reverse"] else proofs_of.table(size)
                rows = len(table) // 256
                at = m if x["kept"] else m ^ 255
                spots, flips = [code.index(table) + rows * at], (1,)
            for at, flip in zip(spots, flips):
                bad = code[:at] + bytes([code[at] ^ flip]) + code[at + 1:]
                with self.subTest(name=name, at=at):
                    said = [answers([q]) for q in self.queries(name, bad, [m])]
                    self.assertIn(SPOILED, said)
                    self.assertTrue(set(said) <= {PROVED, SPOILED})
                    self.assertEqual(answers(self.queries(name, bad, [m ^ 1])), PROVED)  # the other rows are as they were
                    with self.assertRaises(solver.Reject):
                        proofs_of.four(name, bad)

    def test_mutant_a_wrong_bit_of_the_mask(self):
        """The bit of another step decides"""
        for name, x in self.pieces.items():
            body = re.search(rf"^define \w+ @{name}\(ptr[^,]*?(%\S+), ptr[^,]*?(%\S+), i64[^,]*?(%\S+)\)[^\n]*\n(?:\w[^\n]*:\n)?", self.text, re.M)
            self.assertIsNotNone(body, name)
            head, mask = body[0], body[3]
            whole = re.search(rf"^define \w+ @{name}\(.*?^}}", self.text, re.M | re.S)[0]
            rest = whole[len(head):].replace(mask + ")", "%wrong)").replace(mask + ",", "%wrong,").replace(mask + "\n", "%wrong\n")
            code = proofs_of.assembled(self.text.replace(whole, head + f"  %wrong = xor i64 {mask}, 2\n" + rest).encode(), [name])[name]
            for m in (0, 6):
                said = [answers([q]) for q in self.queries(name, code, [m])]
                self.assertIn(SPOILED, said, (name, m))
                self.assertTrue(set(said) <= {PROVED, SPOILED})

    def test_mutant_a_wrong_count(self):
        for name, x in self.pieces.items():
            bad = self.changed(name, r"call i64 @llvm\.ctpop\.i64\(i64 (%\d+)\)", r"and i64 \1, 7")
            some = self.queries(name, bad, [9 if x["wide"] == 4 else 0x18])
            wrong = [q for q in some if q[0].split("/")[-1].startswith("count")]
            self.assertEqual([answers([q]) for q in wrong], [SPOILED], name)
            if x["wide"] == 4 or x["over"]:  # the others look up by the number of elements how many they write
                self.assertEqual(answers([q for q in some if q not in wrong]), PROVED)

    def test_mutant_a_store_that_is_too_wide(self):
        """Everything is written, and not only the elements that stay: that is right for a buffer of this function alone, and wrong for all others"""
        for name, x in self.pieces.items():
            if x["over"]:  # as wide as it may be: eight bytes more are too many
                code = self.changed(name, r"  store <8 x i8> (%\d+), ptr (%\d+), align 1", r"  %more = getelementptr i8, ptr \2, i64 1\n  store <8 x i8> \1, ptr %more, align 1\n  store <8 x i8> \1, ptr \2, align 1")
                self.assertEqual([answers([q]) for q in self.queries(name, code, [3]) if "nothing else" in q[0]], [SPOILED], name)
            elif x["size"] > 1:
                lanes = r"<(\d) x i(\d+)>"
                code = self.changed(name, rf"@llvm\.x86\.avx2\.maskstore\.(d\.256|d|q\.256)\(ptr (%\d+), {lanes} (%\d+), ", r"@llvm.x86.avx2.maskstore.\1(ptr \2, <\3 x i\4> splat (i\4 -1), ")
                try:  # LLVM may write a store with a mask of ones as a plain one, and that is refused without a question
                    said = [answers([q]) for q in self.queries(name, code, [0 if x["kept"] else (1 << x["wide"]) - 1]) if "nothing else" in q[0]]
                except solver.Reject as e:
                    self.assertIn("something else than a masked store", str(e))
                    said = [SPOILED]
                self.assertEqual(said, [SPOILED], name)
            else:  # bytes have no masked stores: what stays is written with stores of 4, 2 and 1, and `tight` must not go further
                as_over = self.queries(name, masks=[1])
                self.assertEqual(answers(as_over), PROVED, name)
                wide = proofs_of.assembled(re.sub(rf"(?s)^(define \w+ @{name}\(ptr[^,]*?(%\S+), ptr[^,]*?(%\S+), i64[^,]*?%\S+\)[^\n]*\n(?:\w[^\n]*:\n)?)", r"\1  store i64 0, ptr \3, align 1\n", self.text, flags=re.M).encode(), [name])[name]
                self.assertEqual([answers([q]) for q in self.queries(name, wide, [1]) if "nothing else" in q[0]], [SPOILED], name)


class Refused(unittest.TestCase):
    def test_loops_that_are_none_of_these(self):
        flux = lambda name, **more: choice(name, pivot=True, **more)  # noqa: E731
        some = {
            # the second cursor does not count what the first one leaves
            "both.move": (flux("both.move").replace("%b3.z = zext i1 %no3", "%b3.z = zext i1 %is3"), ""),
            "other.pivot": (flux("other.pivot").replace("%is5 = icmp ule i32 %x5, %v5", "%is5 = icmp ult i32 %x5, %v5"), ""),
            "other.value": (flux("other.value").replace("store i32 %x5, ptr %to5", "store i32 %v5, ptr %to5"), ""),
            "volatile.pivot": (flux("volatile.pivot").replace("%v5 = load i32", "%v5 = load volatile i32"), ""),
            "volatile.store": (flux("volatile.store").replace("store i32 %x5, ptr %to5", "store volatile i32 %x5, ptr %to5"), ""),
            "atomic.store": (flux("atomic.store").replace("store i32 %x5, ptr %to5, align 1", "store atomic i32 %x5, ptr %to5 monotonic, align 4"), ""),
            "floats": (choice("floats").replace("%is5 = icmp ule i32 %x5, %tt", "%fl5 = uitofp i32 %x5 to float\n  %is5 = fcmp ole float %fl5, 1.0"), ""),
            # the pivot goes on, and is one of the elements
            "moving.pivot": (choice("moving.pivot", steps=1).replace("%is0 = icmp ule i32 %x0, %tt", "%is0 = icmp ule i32 %x0, %was").replace("%scan = phi ptr", "%was = phi i32 [ 0, %entry ], [ %x0, %loop ]\n  %scan = phi ptr"), ""),
            # what is known of the end of a run is used while the turn goes on
            "early.run": (flux("early.run", run=True).replace("store i32 %x7, ptr %to7", "%rr = trunc i64 %run to i32\n  store i32 %rr, ptr %to7"), ""),
            "calls": (flux("calls").replace("  %ax0 =", "  call void @elsewhere()\n  %ax0 =", 1), ""),
            "few": (offsets("few", block=8, size=64), "a loop of a few turns"),
            "three": (choice("three", steps=3), ""), "three64": (choice("three64", 64, steps=3), ""),
        }
        for name, (f, _) in some.items():
            self.assertNotEqual(f, every().get(name))
        text = module(*[f for f, _ in some.values()], flux("x"), "declare void @elsewhere()\n")
        (m,) = kernels.survey(base.look("refused", text)[1])
        said = {x["function"]: x for x in m["loops"]}
        self.assertEqual(said.pop("x")["mode"], "partition")
        for name, (_, want) in some.items():
            with self.subTest(loop=name):
                x = said.get(name, {})
                self.assertTrue(x.get("mode") != "partition" or x.get("why"), x)
                self.assertIn(want, x.get("why", want))

    def test_a_buffer_that_somebody_else_knows(self):
        """More than the program writes may only go to memory that nobody else can look at. If its address gets out, by whatever way, the loop is no partition, and what the plugin may do
        with it writes no byte more than the loop."""
        look = "declare void @look(ptr)\ndeclare void @glance(ptr nocapture)\n@known = global ptr null\n@known.number = global i64 0\n"
        ways = {"given": "  call void @look(ptr %buffer)\n", "kept": "  store ptr %buffer, ptr @known\n", "inside": "  %mid = getelementptr i8, ptr %buffer, i64 64\n  store ptr %mid, ptr @known\n",
                "number": "  %num = ptrtoint ptr %buffer to i64\n  store i64 %num, ptr @known.number\n", "again": "  %num = ptrtoint ptr %buffer to i64\n  %back = inttoptr i64 %num to ptr\n  store i8 1, ptr %back\n",
                "chosen": "  %pick = select i1 %some.b, ptr %buffer, ptr %q\n  store ptr %pick, ptr @known\n"}
        loops = {k: offsets(k, escape=v.replace("%some.b", "true")) for k, v in ways.items()}
        loops |= {"huge": offsets("huge", size=300), "dynamic": offsets("dynamic").replace("alloca [128 x i8], align 1", "alloca i8, i64 %n, align 1"), "local": offsets("local", escape="  call void @glance(ptr %buffer)\n"),
                  "reads": offsets("reads").replace("%v = trunc i64 %i to i8", "%near = getelementptr i8, ptr %buffer, i64 %i\n  %v = load i8, ptr %near, align 1")}
        (m,) = kernels.survey(base.look("escapes", module(*loops.values()) + look)[1])
        said = {x["function"]: x for x in m["loops"]}
        for name in loops:
            x = said.get(name, {})
            with self.subTest(buffer=name):
                if name == "local":  # whoever looks at it and forgets where it was does no harm
                    self.assertEqual((x["mode"], x["about"]["own"], x["about"]["targets"][0]["over"]), ("partition", 128, True))
                else:
                    self.assertTrue(x.get("mode") != "partition" or x.get("why"), x)
                    self.assertFalse((x.get("about") or {}).get("own"))
                    self.assertFalse(x.get("fresh"))

    def test_a_buffer_that_is_too_small(self):
        """Nobody knows how many turns there will be, and the program may keep few elements only. So it is asked in front of the loop whether everything would fit, and if not the loop runs alone."""
        text = module(offsets("long", block=200, size=128, count="%turns", escape="  %turns = and i64 %t, 255\n"))
        found, rows, folder = planned("small", text)
        self.assertEqual([r["why"] for r in rows], [""])
        now, _ = lowered(folder, found)
        libs = library(folder, "scalar", text, "verify"), library(folder, "fast", counted(now))
        blocks, rng, p, q, r = ctypes.c_int64.in_dll(libs[1], "blocks"), random.Random(45), Arena(16), Arena(1), Arena(1)
        for turns, fast in ((9, 1), (64, 7), (121, 15), (128, 15), (129, 0), (136, 0), (200, 0)):
            source = base.packed([0 if rng.randrange(4) else 1 << 20 for _ in range(400)], 64)  # `turns` in the low bits of what the elements are compared with
            out = []
            for lib in libs:
                a, blocks.value = p.put(source, 64), 0
                q.put(b""), r.put(b"")
                out.append((function(lib, "long")(a, 2, q.at, 1 << 16 | turns, r.at), q.all(), r.all()))
            self.assertTrue(out[0] == out[1], turns)
            self.assertEqual(blocks.value, 2 * fast, turns)

    def test_a_plan_that_says_otherwise(self):
        found, _, folder = planned("otherwise", module(*(every()[k] for k in ("flux32", "one32", "left"))))
        self.assertEqual({x["action"] for x in lowered(folder, found)[1]}, {"lowered"})
        param = lambda **new: lambda e: e["params"].update(new)  # noqa: E731
        for change, why in ((param(turn_sha256="0" * 64), "not the one that was proved"), (lambda e: e["params"]["dynout"].update(mode="compact"), "another kind"), (lambda e: e.update(ir_sha256="0" * 64), "not the one that was proved"),
                            (param(lanes=4, width=4), "no such number of lanes")):
            now, log = lowered(folder, found, change)
            with self.subTest(why=why):
                self.assertEqual({x["action"] for x in log}, {"skipped"})
                self.assertTrue(all(why in x["why"] for x in log), log)
                self.assertNotIn("@llvm.ctpop", re.sub(r"(?m)^declare.*$", "", now))


class Spoiled(unittest.TestCase):
    """Descriptions, contracts and conditions with something wrong in them"""

    @classmethod
    def setUpClass(cls):
        cls.loops, cls.contracts, cls.m, cls.codes = surveyed()
        cls.enter, cls.text = proofs.functions(cls.m["blocks"]), cls.m["blocks"].read_text()

    def check(self, name, change=lambda d: None, contract=None, of=lambda c: None):
        x, t = self.loops[name]
        about, text, c = copy.deepcopy(x["about"]), json.loads(t["text"]), copy.deepcopy(self.contracts[contract or name])
        of(c)
        for d in (about, text):
            change(d)
        return proofs_of.check(c, about, json.dumps(text))

    def refuses(self, name, change, **more):
        """Nobody lets this pass: the description, the turn or a question about it"""
        try:
            facts, why = self.check(name, change, **more)
        except proofs_of.turns.MALFORMED as e:
            facts, why = None, str(e)
        self.assertIsNone(facts, name)
        self.assertTrue(why, name)

    def test_a_turn_with_something_wrong_in_it(self):
        first = lambda k, n=0, **new: lambda d: d[k][n].update(new)  # noqa: E731

        def swapped(d):
            v = d["targets"][0]["vals"]
            v[1], v[2] = v[2], v[1]

        def bits(d):
            w = d["groups"][0]["when"]
            w[0], w[1] = w[1], w[0]

        def order(d):
            i, j = (k for k, x in enumerate(d["order"]) if x[0] == 0 and x[1] in (0, 1))
            d["order"][i], d["order"][j] = d["order"][j], d["order"][i]
        phi = lambda which, **new: lambda d: next(p for p in d["phis"] if p["group"] == which).update(new)  # noqa: E731
        changes = {"elements": swapped, "bits": bits, "order": order, "count": phi(0, always="1"), "unit": phi(0, unit="2"), "kept": lambda d: d["targets"][0].update(kept=not d["targets"][0]["kept"]),
                   "other way": lambda d: d["targets"][0].update(up=not d["targets"][0]["up"]), "size": first("targets", size=8), "a value that stays": lambda d: d["phis"].pop(0), "another end": lambda d: d["more"].update({"is": not d["more"]["is"]}),
                   "stream": lambda d: d["streams"][0].update(hi=d["streams"][0]["hi"] + 8), "no question": lambda d: d["pairs"].pop(), "turns": lambda d: d.update(lift={1: 8, 8: 4, 4: 8}[d.get("lift", 1)])}
        two = {"not tight": first("targets", tight=False), "over": first("targets", tight=False, over=True), "one output": lambda d: d["targets"].pop(), "a buffer": lambda d: d.update(own=128)}
        pivot = {"no pivot": lambda d: d.pop("steady"), "another pivot": first("steady", lo=4, hi=8), "a pivot that moves": first("steady", stride=4), "a pivot behind": lambda d: next(x for x in d["pairs"] if x["read"] and x["with"] == 1).update(how="behind"),
                 "more to spare": lambda d: next(x for x in d["pairs"] if x["read"] and x["with"] == 1).update(spare=2)}
        run = {"run is another": lambda d: phi(-2, next=d["targets"][0]["root"])(d), "run stays": phi(-2, group=-1), "run is needed": lambda d: d["groups"][0]["when"].__setitem__(0, next(p for p in d["phis"] if p["group"] == -2)["next"])}
        lifted = {"one turn": phi(-1, once="3"), "many turns": phi(-1, always="7")}
        own = {"exact": first("targets", over=False, tight=True, index=False), "no buffer": lambda d: d.update(own=0), "small": lambda d: d.update(own=8), "large": lambda d: d.update(own=512), "asked": lambda d: d["pairs"][0].update(ask=True),
               "behind": lambda d: d["pairs"][0].update(how="behind"), "the rest": lambda d: d["targets"][0].update(kept=False)}
        # A single store with two addresses has no order between its outputs, so it is as true if two outputs of one kind change places. Not if one grows downwards, or eight lanes at once
        places = {"outputs change places": lambda d: d["targets"].reverse(), "wide": lambda d: d.update(wide=8)}
        for name, some in (("flux32", changes | two | pivot | run), ("one32p", changes | two | pivot | lifted), ("ends32", changes | two | places), ("left", changes | lifted | own)):
            self.assertIsNone(self.check(name)[1], name)
            for what, change in some.items():
                with self.subTest(loop=name, change=what):
                    self.refuses(name, change)

    def test_the_turn_of_another_loop(self):
        for claim, contract in (("flux32", "count32"), ("count32", "flux32"), ("reverse32", "flux32"), ("one32", "one32p"), ("one32p", "one32"), ("ends32", "back32"), ("left", "right"), ("left", "left32"), ("steps4", "one64"), ("pair", "flux64"), ("one64", "steps4")):
            with self.subTest(claim=claim, contract=contract):
                self.refuses(claim, lambda d: None, contract=contract)

    def test_an_element_that_is_read_too_late(self):
        """In place an output may only run behind the input if a turn reads all its elements before it writes there: a contract in which the last load comes behind the stores is refused"""
        def late(c):
            e = c["effects"]
            loads, last = [x for x in e if x["kind"] == "load"], max(x["ord"] for x in e)
            loads[-1]["ord"] = last + 1
        for name in ("reverse32", "steps4", "one32", "one64"):
            x = self.loops[name][0]
            self.assertIn("behind", {p["how"] for p in x["about"]["pairs"]}, name)
            self.refuses(name, lambda d: None, of=late)

    def test_undef_and_poison(self):
        """Every loop goes through pare_alive2/noundef_gate.py, which wants each key to be initialized: that is what the freeze behind each load of the new loop is for"""
        for name in ("flux32", "one32p", "ends32", "left"):
            with mock.patch.object(proofs_of.noundef_gate, "judge", wraps=proofs_of.noundef_gate.judge) as judge:
                self.assertIsNone(self.check(name)[1])
                judge.assert_called_once()
            nodes = self.contracts[name]["body"]["nodes"]
            wants = {i for n in proofs_of.noundef_gate.judge(self.contracts[name]).requires if n.kind == "initialized" for i in n.nodes}
            loads = {i for i, n in enumerate(nodes) if n["op"] == "load"}
            self.assertEqual(bool(loads & wants), name != "left")  # there no element is written, so each is looked at once
            for i in loads - wants:  # a pivot that is read again for each element is used once each time, and any number will do. The new loop freezes that as well
                self.assertEqual(sum(n.get("a", []).count(i) for n in nodes), 1, name)
            with mock.patch.object(proofs_of.noundef_gate, "judge", return_value=mock.Mock(refused=["load 3 is poison"], requires=[])):
                self.assertEqual(self.check(name), (None, "undef or poison: load 3 is poison"))

        def promised(c):
            (x,) = [x for x in c["live_ins"] if x["kind"] == "argument" and x["arg"] == 3]
            x["range"], x["noundef"] = ["0", "100"], False
        facts, why = self.check("one64", of=promised)
        self.assertIsNone(facts)
        self.assertRegex(why, r"undef or poison: live-in \d+ has range without noundef")

    def test_mutant_a_mask_that_is_not_frozen(self):
        """Without its freeze a comparison with undef may answer something else each time that it is looked at: the table gets one number, and the cursor moves on by another. Here that
        second answer comes from outside, and both solvers find one with which the cursor is wrong."""
        for name in sorted({u for x, t in self.loops.values() for u in t["blocks"][0]["units"]}):
            size, kept, up, way, tight, over, index = proofs_of.FOURS.fullmatch(name).groups()
            wide, w = 8 if "_eight_" in name else 4, 8 * int(size)
            body = re.search(rf"^define \w+ @{name}\(.*?^}}", self.text, re.M | re.S)[0]
            vals, mask = re.match(rf"define \w+ @{name}\(ptr[^,]*?(%\S+), ptr[^,]*?%\S+, i64[^,]*?(%\S+)\)", body).groups()
            head = body[:re.search(r"^  ", body, re.M).start()]
            for other, want in ((f"  %seen = and i64 {mask}, {(1 << wide) - 1}\n", PROVED), (f"  %again = load i{w}, ptr {vals}, align {size}\n  %others = {'add i64 %again, 0' if w == 64 else f'zext i{w} %again to i64'}\n  %seen = and i64 %others, {(1 << wide) - 1}\n", SPOILED)):
                ends = f"  %n.seen = call i64 @llvm.ctpop.i64(i64 %seen)\n  %n.stay = {'add i64 0' if kept == 'yes' else f'sub i64 {wide}'}, %n.seen\n  %n.go = {'add' if up == 'up' else 'sub'} i64 0, %n.stay\n  ret i64 %n.go"
                bad = re.sub(r"(?m)^  ret i64 %\d+", ends, head + other + body[len(head):])
                code = proofs_of.assembled(self.text.replace(body, bad).encode(), [name])[name]
                some = proofs_of.four_queries(int(size), kept == "yes", up == "up", way == "rev", code, (5,), tight=bool(tight), wide=wide, over=bool(over), index=bool(index))
                (count,) = [q for q in some if q[0].split("/")[-1].startswith("count") or " count" in q[0]]
                self.assertEqual(answers([count]), want, name)

    def entrance(self, name, change):
        """(queries of the conditions in front as they are, and with something else in their IR)"""
        _, t = self.loops[name]
        spec, turn = t["blocks"][0]["entrance"], proofs_of.turn_of(t["text"])
        body = self.enter[spec["name"]]
        bad = change(body)
        self.assertNotEqual(body, bad)
        return list(proofs_of.cut_entrance_queries(turn, spec, body)), lambda: list(proofs_of.cut_entrance_queries(proofs_of.turn_of(t["text"]), spec, bad))

    def spoiled(self, name, change):
        """The questions that fail with these conditions, for both solvers, and no solver may say anything else than yes or no"""
        try:
            said = {q[0]: answers([q]) for q in self.entrance(name, change)[1]()}
        except (solver.Reject, *proofs_of.turns.MALFORMED) as e:
            return {f"refused: {e}"}
        self.assertTrue(set(said.values()) <= {PROVED, SPOILED}, (name, {k: v for k, v in said.items() if v not in (PROVED, SPOILED)}))
        return {k for k, v in said.items() if v == SPOILED}

    def test_conditions_that_are_not_enough(self):
        """Each question whether two areas are apart is left out once: a pivot in one of the outputs, or two outputs that grow into each other, and nobody asks"""
        for name in ("flux32", "one32p", "ends32", "back32"):
            _, t = self.loops[name]
            body = self.enter[t["blocks"][0]["entrance"]["name"]]
            self.assertEqual(answers(self.entrance(name, lambda b: b + "\n")[0]), PROVED, name)
            pairs = [x for x in self.loops[name][0]["about"]["pairs"] if x["ask"]]
            asked = [x for x in re.findall(r"^  (%\d+) = icmp ule i64 (?!.*, \d+$).*$", body, re.M)]
            self.assertEqual(len(asked), len(pairs), name)
            pivot = 0
            for x in asked:
                bad = self.spoiled(name, lambda b, x=x: re.sub(rf"^  {x} = icmp ule i64 .*$", f"  {x} = icmp eq i64 0, 0", b, flags=re.M))
                self.assertEqual(len({k.split()[1] for k in bad}), 1, (name, x, bad))  # this pair, and no other
                (at,) = {int(k.split()[1]) for k in bad}
                pivot += pairs[pairs.index(self.loops[name][0]["about"]["pairs"][at])]["read"] and self.loops[name][0]["about"]["pairs"][at]["with"] == 1
            self.assertEqual(pivot, 2 * ("steady" in self.loops[name][0]["about"]), name)  # the pivot against both outputs

    def test_whole_elements(self):
        for name in ("flux32", "one64"):
            low = SHAPES[name]["w"] // 8 - 1
            bad = self.spoiled(name, lambda b, low=low: re.sub(rf"and i64 (%\d+), {low}$", rf"and i64 \1, {low >> 1}", b, flags=re.M))
            self.assertTrue(any(k.endswith("in all, one") for k in bad), (name, bad))

    def test_how_many_turns(self):
        """A counter that moves on by eight may wrap past the end of all numbers, and then the loop does not end where a division says. One turn too many, or no turn left for the loop itself"""
        self.assertIn("the last one", self.spoiled("flux32", lambda b: re.sub(r"^  (%\d+) = icmp ult i64 (%\d+, %\d+)\n(?=  %\d+ = and i1 .*\n  %\d+ = select)", r"  \1 = icmp eq i64 0, 0\n", b, flags=re.M)))
        for name in ("one32", "left"):
            shift = re.search(r"= lshr i64 (%\d+), 3$", self.enter[self.loops[name][1]["blocks"][0]["entrance"]["name"]], re.M)[1]
            bad = self.spoiled(name, lambda b, shift=shift: b.replace(f"lshr i64 {shift}, 3", f"lshr i64 {shift}, 2"))
            self.assertTrue(bad, name)
            bad = self.spoiled(name, lambda b, shift=shift: re.sub(rf"^  {shift} = select i1 (%\d+), i64 (%\d+), i64 0$", rf"  %more.of.them = add i64 \2, 1\n  {shift} = select i1 \1, i64 %more.of.them, i64 0", b, flags=re.M))
            self.assertTrue({k for k in bad if "goes on" in k or "refused" in k or "which" in k or "how many" in k}, (name, bad))

    def test_mutant_no_room_behind_the_cursor(self):
        """Eight bytes are stored at the cursor each time, so the last ones of them have to lie in the buffer as well"""
        for name in ("left", "right", "left32", "inside"):
            entrance = self.enter[self.loops[name][1]["blocks"][0]["entrance"]["name"]]
            self.assertEqual(answers(self.entrance(name, lambda b: b + "\n")[0]), PROVED, name)
            (more,) = re.findall(r"^  (%\d+) = add i64 (%\d+), 1\n  %\d+ = shl i64 \1, 3$", entrance, re.M)
            self.assertEqual(self.spoiled(name, lambda b, more=more: b.replace(f"{more[0]} = add i64 {more[1]}, 1", f"{more[0]} = add i64 {more[1]}, 0")), {"buffer"}, name)  # nothing left for the bytes behind
            (fits, inside) = re.findall(r"^  (%\d+) = icmp ule i64 %\d+, %\d+$", entrance, re.M)[-2:]
            for x in (fits, inside):
                self.assertEqual(self.spoiled(name, lambda b, x=x: re.sub(rf"^  {x} = icmp ule .*$", f"  {x} = icmp eq i64 0, 0", b, flags=re.M)), {"buffer"}, (name, x))

    def test_mutant_a_buffer_that_is_not_put_right(self):
        """The copy of the buffer, and the eight bytes that go back behind the last element: each byte of both"""
        spec = self.loops["left"][1]["blocks"][0]["own"]
        size, save, back = spec["size"], self.codes[spec["save"]], self.codes[spec["back"]]
        self.assertEqual(answers(proofs_of.saved_queries(size, save, back)), PROVED)
        self.assertTrue(proofs_of.saved(size, save, back)["proved"])

        def piece(name, old, new):
            body = re.search(rf"^define \w+ @{name}\(.*?^}}", self.text, re.M | re.S)[0]
            self.assertEqual(len(re.findall(old, body)), 1, body)
            return proofs_of.assembled(self.text.replace(body, re.sub(old, new, body)).encode(), [name])[name]
        few = piece(spec["save"], r"i64 128, i1 false", "i64 127, i1 false")
        one_off = piece(spec["back"], r"(?m)^  store <8 x i8> (%\d+), ptr (%\d+), align 1$", r"  %there = getelementptr i8, ptr \2, i64 1\n  store <8 x i8> \1, ptr %there, align 1")
        seven = piece(spec["back"], r"(?m)^  store <8 x i8> (%\d+), ptr (%\d+), align 1$", r"  %some = shufflevector <8 x i8> \1, <8 x i8> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n  store <4 x i8> %some, ptr \2, align 1")
        for what, args in (("all of it", (few, back)), ("put back", (save, one_off)), ("nothing else", (save, one_off)), ("put back", (save, seven))):
            some = [q for q in proofs_of.saved_queries(size, *args) if what in q[0]]
            said = {answers([q]) for q in some[:12]}
            self.assertIn(SPOILED, said, what)
            self.assertTrue(said <= {PROVED, SPOILED})
            self.assertFalse(proofs_of.saved(size, *args)["proved"])

    def test_mutants_of_the_front(self):
        """Another comparison, another carried value, a bit of another step"""
        for name, compare in (("flux32", (r"icmp ult <8 x i32>", "icmp ule <8 x i32>")), ("one64", (r"icmp slt <4 x i64>", "icmp ult <4 x i64>")), ("left", (r"icmp ult <8 x i64>", "icmp ule <8 x i64>"))):
            _, t = self.loops[name]
            turn, spec = (lambda: proofs_of.turn_of(t["text"])), t["blocks"][0]  # noqa: B023
            body = re.search(rf"^define i64 @{spec['name']}\(.*?^}}", self.text, re.M | re.S)[0]
            self.assertEqual(answers(proofs_of.whole_queries(turn(), spec, self.codes[spec["name"]])), PROVED, name)
            for (old, new), what in ((compare, "group"), ((r"call i64 @llvm\.ctpop\.i64\(i64 (%\d+)\)", r"and i64 \1, 7"), "carried"), ((r"ret i64 (%\d+)", r"%flip = xor i64 \1, 4\n  ret i64 %flip"), "group")):
                self.assertEqual(len(re.findall(old, body)), 1, body)
                bad = proofs_of.assembled(self.text.replace(body, re.sub(old, new, body)).encode(), [spec["name"]])[spec["name"]]
                said = {q[0]: answers([q]) for q in proofs_of.whole_queries(turn(), spec, bad)}
                self.assertIn(SPOILED, [v for k, v in said.items() if what in k], (name, what, said))
                self.assertTrue(set(said.values()) <= {PROVED, SPOILED})

    def test_pieces_for_other_outputs(self):
        """The planner looks at the names of the pieces: one that puts what is kept where the rest should go is proved, and wrong here. The same for a piece that writes too much, and for a
        buffer that is larger than it is."""
        x, t = self.loops["flux32"]
        t = copy.deepcopy(t)
        spec = t["blocks"][0]
        self.assertEqual(len(dynout_planner.needed(x, t, spec, self.codes, self.enter, 0)), 4)
        spec["units"][0], spec["units"][1] = spec["units"][1], spec["units"][0]
        with self.assertRaisesRegex(ValueError, "pieces for other outputs"):
            dynout_planner.needed(x, t, spec, self.codes, self.enter, 0)
        x, t = copy.deepcopy(self.loops["left"])
        self.assertEqual(len(dynout_planner.needed(x, t, t["blocks"][0], self.codes, self.enter, 0)), 4)
        t["blocks"][0]["own"]["size"] = 256
        self.assertRaises(ValueError, dynout_planner.needed, x, t, t["blocks"][0], self.codes, self.enter, 0)
        # How many steps are done at once, and in which lanes they lie, is no matter of the loop but of the block that was made for it
        for name, change in (("left", lambda d: d["groups"][0].update(reversed=True)), ("flux32", lambda d: d.update(wide=4))):
            x, t = copy.deepcopy(self.loops[name])
            text = json.loads(t["text"])
            change(x["about"]), change(text)
            t["text"] = json.dumps(text)
            self.assertRaises((ValueError, solver.Reject), lambda: [proofs_of.whole_queries(proofs_of.turn_of(t["text"]), t["blocks"][0], self.codes[t["blocks"][0]["name"]]), dynout_planner.needed(x, t, t["blocks"][0], self.codes, self.enter, 0)])  # noqa: B023
        x, t = copy.deepcopy(self.loops["left"])
        del t["blocks"][0]["own"]
        self.assertRaises(ValueError, dynout_planner.needed, x, t, t["blocks"][0], self.codes, self.enter, 0)


class Plans(unittest.TestCase):
    """What evis_opt/vec.py asks for, and what the arbiter lets go"""
    NAMES = ("EVIS_DYNOUT_COMPACT", "EVIS_DYNOUT_COPIES", "EVIS_DYNOUT_BLOCKS", "EVIS_DYNOUT_PARTITION", "EVIS_WALKER")
    # One turn of each, or two: a filter with an `if`, filters without, a buffer on the stack, and partitions
    LOOPS = ("flux32", "one32", "one64p", "ends32", "left")

    @classmethod
    def setUpClass(cls):
        others = {**base.compactions(), **base.expansions()}
        cls.filters = {k: others[k] for k in ("keep8", "keep32", "scribble8", "scribble32")}
        cls.contracts, survey = base.look("enabled", module(*(every()[k] for k in cls.LOOPS), *cls.filters.values()))
        cls.survey = survey.parents[1]

    def planned(self, **env):
        from evis_opt import _context, vec
        with _context.environment(**{**dict.fromkeys(self.NAMES), "EVIS_WALKER": "0", **env}):
            made = vec.candidates(self.contracts, self.survey, 1)
        return {c.function: c for c in made if "dynout" in c.params}, arbiter.arbitrate(made)

    def test_loops_without_a_branch_and_loops_with_an_if(self):
        """By default all but the filters with an `if`: these are fast if data keeps little, and no kernel is"""
        found, said = self.planned()
        self.assertEqual(set(found), {*self.LOOPS, "scribble8", "scribble32"})
        self.assertEqual({x.candidate.function for x in said.accepted}, set(found))
        for k, c in found.items():
            self.assertFalse(arbiter.blind(c), k)
            self.assertEqual(c.cost.has_runtime_backoff, k.startswith("scribble"))
        least = {e["function"]: e["params"]["min"] for e in arbiter.make_plan(said, kernels.evis_digest(), "0" * 64)[0]["stage2_lowering"]}
        self.assertEqual({k: least[k] for k in ("scribble8", "scribble32")}, dict.fromkeys(("scribble8", "scribble32"), 64))  # they lose with 16 turns
        self.assertEqual({k: least[k] for k in self.LOOPS}, dict.fromkeys(self.LOOPS, 32))  # what they ask in front costs more than 24 instructions

    def test_a_filter_with_an_if_stays_blocked(self):
        found, said = self.planned(EVIS_DYNOUT_COMPACT=1)
        self.assertEqual(set(found), {*self.LOOPS, *self.filters})
        for k in ("keep8", "keep32"):
            self.assertTrue(arbiter.blind(found[k]), k)
            self.assertFalse(found[k].cost.has_runtime_backoff)
        self.assertEqual({x.candidate.function for x in said.accepted}, {*self.LOOPS, "scribble8", "scribble32"})

    def test_switches(self):
        self.assertEqual(set(self.planned(EVIS_DYNOUT_COMPACT=0)[0]), set(self.LOOPS) - {"left"})
        self.assertEqual(set(self.planned(EVIS_DYNOUT_PARTITION=0)[0]), {"scribble8", "scribble32"})
        self.assertEqual(set(self.planned(EVIS_DYNOUT_PARTITION=0, EVIS_DYNOUT_COMPACT=0)[0]), set())

    def test_what_counts_as_branch_free(self):
        from evis_opt import vec
        good = {"mode": "compact", "about": {"scribbles": True}}
        self.assertTrue(vec.branch_free(good))
        self.assertTrue(dynout_planner.steady(good, {"metadata": {"blocks": 1}}))
        self.assertFalse(dynout_planner.steady(good, {"metadata": {"blocks": 2}}))  # it stores in every turn, and still data decides about a branch
        self.assertFalse(dynout_planner.steady({**good, "about": {"scribbles": False}}, {"metadata": {"blocks": 1}}))
        self.assertTrue(vec.branch_free({"mode": "partition", "about": {"own": 128}}))
        for bad in ({**good, "about": {"scribbles": False}}, {**good, "about": {}}, {**good, "mode": "expand"}, {"mode": "partition", "about": {}}, {}):
            self.assertFalse(vec.branch_free(bad), bad)

    def test_all_of_them_pay_on_paper(self):
        found, rows, _ = planned("plans", module(*every().values()), None)
        self.assertEqual({r["function"]: r["why"] for r in rows if r["why"]}, {})
        for c in found:
            self.assertEqual((c.engine, c.kind, c.plan_kind, c.params["dynout"]), ("evis_vec", "lanes", "vec_lanes", {"mode": "partition"}))
            self.assertLess(1.25 * c.cost.kernel_uops_per_turn, c.cost.scalar_uops_per_turn)
            self.assertGreaterEqual(c.cost.min_turns, 2 * SHAPES[c.function]["lift"])
        result = arbiter.arbitrate(found)
        self.assertEqual({x.candidate.function for x in result.accepted}, set(every()))
        self.assertEqual(plan_schema.verify_plan(arbiter.make_plan(result, kernels.evis_digest(), "0" * 64)[0]), (True, []))


C = """#include <stddef.h>
#include <stdint.h>
// fluxsort's partition: one store for each element, to the end of the side where it belongs, and the pivot by its address
#define CHOICE(name, T, OP)                                                                           \\
  size_t name(T *array, size_t nmemb, T *out, const T *piv, T *swap) {                                \\
    T *pta = array, *ptx = array, *pts = swap;                                                        \\
    size_t a, run = 0, m;                                                                             \\
    nmemb *= 8;                                                                                       \\
    for (a = 8; a <= nmemb; a += 8) {                                                                 \\
      for (int k = 8; k--; ptx++) { m = *ptx OP *piv; *(m ? pta : pts) = *ptx; pta += m; pts += !m; } \\
      if (pta == array || pts == swap) run = a;                                                       \\
    }                                                                                                 \\
    return (size_t)(pta - array) ^ run << 32;                                                         \\
  }
#define ROLLED(name, T, OP)                                                                           \\
  size_t name(T *array, size_t nmemb, T *out, const T *piv, T *swap) {                                \\
    T *pta = array, *pts = swap;                                                                      \\
    for (size_t i = 0; i < nmemb * 8; i++) { size_t m = array[i] OP *piv; *(m ? pta : pts) = array[i]; pta += m; pts += !m; } \\
    return pta - array;                                                                               \\
  }
CHOICE(choice_u32, uint32_t, <=) CHOICE(choice_i32, int32_t, <=) CHOICE(choice_u64, uint64_t, <=) CHOICE(choice_i64, int64_t, <)
ROLLED(rolled_u32, uint32_t, <=) ROLLED(rolled_u64, uint64_t, <)
"""

RUST = """
/// pdqsort's search for elements on the wrong side: how far each is away goes to a buffer on the stack, and the cursor moves on by the answer
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blocks_left(p: *const u64, n: usize, q: *mut u8, t: u64, _r: *mut u8) -> usize {
    unsafe {
        let mut all = 0usize;
        for b in 0..n {
            let mut offsets = [std::mem::MaybeUninit::<u8>::uninit(); 128];
            let start = offsets.as_mut_ptr() as *mut u8;
            let (mut end, mut elem) = (start, p.add(b * 128));
            for i in 0..128usize {
                *end = i as u8;
                end = end.offset(!(*elem < t) as isize);
                elem = elem.offset(1);
            }
            let k = end as usize - start as usize;
            std::ptr::copy_nonoverlapping(start, q.add(all), k);
            all += k;
        }
        all
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn blocks_right(p: *const u32, n: usize, q: *mut u8, t: u64, _r: *mut u8) -> usize {
    unsafe {
        let mut all = 0usize;
        for b in 0..n {
            let mut offsets = [std::mem::MaybeUninit::<u8>::uninit(); 128];
            let start = offsets.as_mut_ptr() as *mut u8;
            let (mut end, mut elem) = (start, p.add(b * 128 + 128));
            for i in 0..128usize {
                elem = elem.offset(-1);
                *end = i as u8;
                end = end.offset((*elem < t as u32) as isize);
            }
            let k = end as usize - start as usize;
            std::ptr::copy_nonoverlapping(start, q.add(all), k);
            all += k;
        }
        all
    }
}
"""


class FromSource(unittest.TestCase):
    """Loops as clang and rustc write them. The names are those of this file: nothing in the plugin or in the planner knows a function by its name."""

    def compare(self, folder, text, found, sizes, pivots, in_place):
        now, log = lowered(folder, found)
        self.assertEqual([x["action"] for x in log], ["lowered"] * len(found))
        libs = library(folder, "o3", text), library(folder, "fast", now)
        rng, p, q, r, piv = random.Random(46), Arena(16), Arena(16), Arena(16), Arena(1)
        for name, (like, w) in sizes.items():
            for n in LENGTHS[:24] if in_place else range(1, 9):
                for share in SHARES:
                    source, out = data(like, n, share, rng), []
                    for lib in libs:
                        a = p.put(source, 256)
                        q.put(b""), r.put(b"")
                        key = piv.put(KEY.to_bytes(w // 8, "little"), 64) if pivots else KEY
                        out.append((function(lib, name)(a, n, q.at + 64, key, r.at + 64), p.all(), q.all(), r.all()))
                    self.assertTrue(out[0] == out[1], (name, n, share))

    def test_c(self):
        d = base.fresh("c-source")
        (d / "loops.c").write_text(C)
        clang = Path.home() / ".cache/pare-clang/clang-23.1.0/bin/clang"
        if not clang.exists():
            self.skipTest("no clang")
        base.run([clang, "-O3", "-march=x86-64-v3", "-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm", d / "loops.c", "-o", d / "raw.ll"])
        survey, contracts = d / "survey", d / "contracts"
        survey.mkdir(), contracts.mkdir()
        # The loops as they are where the engine sees them: behind the passes that unroll the inner loop. The plugin writes both down on its way through -O3
        base.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=default<O3>", "-disable-output", d / "raw.ll", env={"EVIS_SURVEY": survey, "EVIS_SURVEY_ENGINES": "vec", "EVIS_CONTRACT_OUT": contracts, "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks"})
        found, _, rows = dynout_planner.make(contracts, survey / "vec", None, None, "any")
        self.assertEqual({r["function"]: (r["mode"], r["why"]) for r in rows if r["mode"] == "partition"}, dict.fromkeys(("choice_u32", "choice_i32", "choice_u64", "choice_i64", "rolled_u32", "rolled_u64"), ("partition", "")))
        found = [c for c in found if c.params["dynout"]["mode"] == "partition"]
        plan, log = d / "plan.json", d / "log"
        plan_schema.write_plan(plan, plan_schema.build_plan({"stage2_lowering": dynout_planner.entries(found)}, kernels.evis_digest(), "0" * 64))
        base.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=default<O3>,verify", "-S", d / "raw.ll", "-o", d / "fast.ll", env={"EVIS_PLAN": plan, "EVIS_LOG": log})
        self.assertEqual(sorted(x["function"] for x in map(json.loads, log.read_text().splitlines()) if x.get("action") == "lowered"), sorted(c.function for c in found))
        libs = library(d, "o3", (d / "raw.ll").read_text()), library(d, "new", (d / "fast.ll").read_text(), "verify")
        rng, p, q, r, piv = random.Random(47), Arena(16), Arena(1), Arena(16), Arena(1)
        self.assertTrue(every())  # whose shapes `data` knows
        for name, like in (("choice_u32", "count32"), ("choice_i32", "count32"), ("choice_u64", "flux64"), ("choice_i64", "flux64"), ("rolled_u32", "count32"), ("rolled_u64", "flux64")):
            w = SHAPES[like]["w"]
            for n in (*range(0, 12), 32, 33, 64, 100):
                for share in SHARES:
                    source, out = data(like, n, share, rng), []
                    for lib in libs:
                        a, key = p.put(source, 256), piv.put(KEY.to_bytes(w // 8, "little"), 64)
                        r.put(b"")
                        out.append((function(lib, name)(a, n, q.at, key, r.at + 64), p.all(), r.all()))
                    self.assertTrue(out[0] == out[1], (name, n, share))

    def test_rust(self):
        d = base.fresh("rust-source")
        (d / "loops.rs").write_text(RUST)
        base.run(["rustc", "--edition=2024", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ccodegen-units=1", "-Cno-vectorize-loops", "-Cno-vectorize-slp", "-Cllvm-args=-unroll-threshold=0 -unroll-runtime=false -unroll-allow-partial=false", "--crate-type=lib",
                  "--emit=llvm-ir", d / "loops.rs", "-o", d / "loops.ll"])
        text = (d / "loops.ll").read_text()
        found, rows, folder = planned("rust", text)
        self.assertEqual({r["function"]: (r["mode"], r["why"]) for r in rows if r["mode"] == "partition"}, dict.fromkeys(("blocks_left", "blocks_right"), ("partition", "")))
        SHAPES.setdefault("rust64", {"w": 64, "key": 64, "steps": 128}), SHAPES.setdefault("rust32", {"w": 32, "key": 32, "steps": 128})
        self.compare(folder, text, found, {"blocks_left": ("rust64", 64), "blocks_right": ("rust32", 32)}, False, False)


class Sanitized(unittest.TestCase):
    """The plugin with ASan and UBSan looks at all loops and lowers them, and does the same as without. Always with `opt`: rustc waits for ever if it loads that plugin."""

    def test_unrolled(self):
        self.check([f for k, f in every().items() if SHAPES[k]["lift"] == 1 and not k.endswith("16")])

    def test_sixteen_steps(self):
        self.check([f for k, f in every().items() if k.endswith("16")])

    def test_single_steps_and_buffers(self):
        self.check([f for k, f in every().items() if SHAPES[k]["lift"] > 1])

    def check(self, some):
        texts = [*some, offsets("given", escape="  call void @look(ptr %buffer)\n"), offsets("few", block=8, size=64), choice("odd", steps=8).replace("icmp ule i32 %x5", "icmp ult i32 %x5"), "declare void @look(ptr)\n"]
        found, _, folder = planned(self.id().rsplit(".", 1)[1], module(*texts))
        plain, _ = lowered(folder, found)
        (plan,), so = folder.glob("plan*.json"), evis(sanitize=True)
        env = {"LD_PRELOAD": " ".join(base.run(["gcc", f"-print-file-name={x}"]).stdout.strip() for x in ("libasan.so", "libubsan.so")), "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0", "UBSAN_OPTIONS": "print_stacktrace=1"}
        (folder / "sane").mkdir()
        for passes, out, more in (("evis-survey", folder / "nothing.ll", {"EVIS_SURVEY": folder / "sane", "EVIS_SURVEY_ENGINES": "vec"}), ("evis-lower,verify", folder / "sane.ll", {"EVIS_PLAN": plan, "EVIS_LOG": folder / "sane.log"})):
            r = base.llvm("opt", f"-load-pass-plugin={so}", f"-passes={passes}", "-S", folder / "in.ll", "-o", out, env={**env, **more})
            self.assertNotIn("runtime error", r.stderr)
            self.assertNotIn("AddressSanitizer", r.stderr)
        self.assertEqual((folder / "sane.ll").read_text(), plain)
        self.assertEqual([json.loads(x)["action"] for x in (folder / "sane.log").read_text().splitlines()], ["lowered"] * len(found))
        same = [[f.read_bytes() for f in sorted((folder / d / "vec/dynout").iterdir())] for d in ("survey", "sane")]
        self.assertEqual(same[0], same[1])


class Times(unittest.TestCase):
    """LLVM -O3 alone against -O3 behind Engine A. The bounds are far from what is measured (docs/w4_semantic_partition_report.md): this finds a kernel that has become useless."""

    def test_partitions(self):
        names = ("flux32", "flux64", "one32p", "left")
        text = module(*(every()[k] for k in names))
        found, _, d = planned("times", text)
        libs = library(d, "o3", text), library(d, "fast", lowered(d, found)[0])
        (d / "timer.c").write_text(base.TIMER)
        base.run(["cc", "-O2", "-shared", "-fPIC", d / "timer.c", "-o", d / "timer.so"])
        calls = ctypes.CDLL(str(d / "timer.so")).calls
        calls.restype, calls.argtypes = ctypes.c_double, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64)]
        p, q, r, piv = Arena(256), Arena(256), Arena(256), Arena(1)
        for name in names:
            x, rng, at, rows = SHAPES[name], random.Random(48), p.at, []
            key, n = piv.put(KEY.to_bytes(x["key"] // 8, "little"), 64) if x["pivot"] else KEY, 4096 // x["steps"]
            for _ in range(16):
                source = data(name, n, 50, rng)
                ctypes.memmove(at, source, len(source))
                rows.append((at, n, q.at, key, r.at))
                at += len(source)
            table, fs = (ctypes.c_uint64 * (5 * len(rows)))(*[x for row in rows for x in row]), [ctypes.cast(getattr(lib, name), ctypes.c_void_p) for lib in libs]
            best, sums = [1e18, 1e18], [0, 0]
            for _ in range(40):
                for k, f in enumerate(fs):
                    s = ctypes.c_int64()
                    best[k], sums[k] = min(best[k], calls(f, table, len(rows), s)), s.value
            self.assertEqual(*sums)
            print(f"  {name:8} {best[0] / 65536:6.3f} ns -> {best[1] / 65536:6.3f} ns for each element  {best[0] / best[1]:5.2f}x", flush=True)
            self.assertGreater(best[0] / best[1], 1.2, name)


if __name__ == "__main__":
    unittest.main()
