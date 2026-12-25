#!/usr/bin/env python3
"""Tests of the walker of Engine A, which puts guards, filters, sums, calls and slots into one turn: `evis_vec_walker.cpp` reads it, `evis_vec_lower.cpp` makes code of it.

    /home/micah/work/pare-ood/pare_slot.py --slots 4 -- python3 -B tools/test_evis_vec_walker.py [Class ...]

    Shared        the declarations that both files repeat are the same text
    Fixture       the turns and refusals of tools/fixtures/walker_turns.json, which the prover reads too
    Everything    each loop with 4, 8, 16 and 32 lanes against LLVM alone: results, all memory, state at every way out, with a page behind each area that nobody may touch
    Overlap       areas that overlap at every distance, filters in place
    Invariants    the four rules I1 to I4 in the code of every loop, and that the check finds code that breaks them
    Blocks        the blocks that a prover gets, run on numbers against the text of their turn
    Rust          `Vec::push` and the like with rustc: results, messages of panics, unwinding, what is dropped
    Proved        the whole way: survey, contracts, the real planner with Bitwuzla and Z3, its plan, the plugin, compiled loops and a Rust program
    Refused       what must not go together, and why. Plans that ask for something else
    Hooks         the survey of one function says what that of its module says
    Sanitized     the plugin with ASan and UBSan, and the loops with ASan
    Account       when the fast loop gives up, without a clock
    Times         filters that keep 5 of 100 lose nothing, those that keep half gain

Only `Proved` proves something: the entries of all others say "none, this is a test of the plugin".
"""
import collections
import contextlib
import ctypes
import functools
import itertools
import json
import mmap
import os
import random
import re
import sqlite3
import statistics
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import test_evis_vec_dynout as dynout  # noqa: E402  memory with a page behind it, and the clock
import test_evis_vec_plugin as T  # noqa: E402  how `opt` runs, and entries of plans
from evis_cache import smt_cache  # noqa: E402
from evis_opt import plan_schema  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_opt_x86_ext import coldexit_proofs, kernels, turns as reader, walker_turn  # noqa: E402

BASE = ROOT / "target/wh-h2a-test"
WORK = BASE / f"work-{os.getpid()}"
EVIS = ROOT / "llvm-plugin/evis"
Arena, PAGE, packed = dynout.Arena, dynout.PAGE, dynout.packed
once = functools.lru_cache(None)


class Large(Arena):
    """An area of more than 64 KiB, which is all that the canary of `Arena` has"""

    def put(self, data, behind=0):
        ctypes.memset(self.at, 0xA5, self.size)
        ctypes.memmove(to := self.at + self.size - behind - len(data), data, len(data))
        return to


LANES = (8, 16, 32)


def fresh(*names):
    d = WORK.joinpath(*map(str, names))
    d.mkdir(parents=True)
    return d


# -- loops ----------------------------------------------------------------------------------------------------------------------------
# Each is a function of some of these arguments, by name. `a` is read, `out` and `high` are written. What a loop knows when it ends, on whichever way, goes to @seen.

TYPES = {"a": "ptr", "b": "ptr", "out": "ptr", "high": "ptr", "table": "ptr", "n": "i64", "len": "i64", "cap": "i64", "n1": "i64", "k": "i8", "most": "i8", "other": "i8", "k32": "i32", "k16": "i16", "s0": "i32", "f0": "float"}
C = {"ptr": ctypes.c_void_p, "i64": ctypes.c_uint64, "i32": ctypes.c_uint32, "i16": ctypes.c_uint16, "i8": ctypes.c_uint8, "float": ctypes.c_float}


def left(label, code, *values):
    """A way out: what is known there, as (type, value)"""
    return f"{label}:\n" + "".join(f"  %{label}.{i} = getelementptr inbounds i8, ptr @seen, i64 {8 * i}\n  store {t} {v}, ptr %{label}.{i}, align 8\n" for i, (t, v) in enumerate(values)) + f"  ret i64 {code}\n"


def loop(name, args, phis, body, *, begin="", back="back", blocks="", end=(), step=1, attributes="#0", noalias=False, more=""):
    """`phis`: (name, type, begin, next). `body` ends with the label `back` and its phis, or `back` is the header"""
    lines = "".join(f"  %{p} = phi {t} [ {x}, %entry ], [ {y}, %{back} ]\n" for p, t, x, y in phis)
    given = ", ".join(TYPES[x] + (" noalias" if noalias and TYPES[x] == "ptr" else "") + f" noundef %{x}" for x in args.split())
    return f"""define i64 @{name}({given}) {attributes} {{
entry:
{begin}  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %none
none:
  ret i64 0
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %{back} ]
{lines}{body}
  %next = add nuw i64 %i, {step}
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %end
{blocks}{left("end", 1, ("i64", "%i"), *end)}}}
{more}"""


def get(w=8, name="x", array="%a", at="%i"):
    return f"  %p{name} = getelementptr inbounds i{w}, ptr {array}, i64 {at}\n  %{name} = load i{w}, ptr %p{name}, align 1\n"


def put(value, w=8, array="%out", at="%c", k=""):
    return f"  %o{k} = getelementptr inbounds i{w}, ptr {array}, i64 {at}\n  store i{w} {value}, ptr %o{k}, align 1\n"


def bad(*values, label="bad", code=-1):
    return left(label, code, ("i64", "%i"), *values)


ASK = "  %is.bad = icmp eq i8 %x, -1\n  br i1 %is.bad, label %bad, label %ok\nok:\n"
KEEP = "  %keep = icmp ult i8 %x, %k\n  br i1 %keep, label %yes, label %back\nyes:\n"
MOVE = "  %c1 = add nuw i64 %c, 1\n"
CURSOR, COUNTED = ("c", "i64", "%len", "%cn"), [("i64", "%c")]
FROM0 = ("c", "i64", "0", "%cn")


def merged(over, yes="yes", phis=("c",), end="back"):
    """The block where both ways meet: each cursor or sum as it was, or its next value"""
    types = {"s": "i32"}
    return f"  br label %{end}\n{end}:\n" + "\n".join(f"  %{p}n = phi {types.get(p, 'i64')} [ %{p}, %{over} ], [ %{p}1, %{yes} ]" for p in phis)


ROOM = "  %full = icmp eq i64 %c, %cap\n  br i1 %full, label %bad2, label %room\nroom:\n"
SUM = ("s", "i32", "0", "%sn")
SUMMED = "  %z = zext i8 %x to i32\n"
SLOT = "  %slot = alloca [16 x i8], align 8\n"
LIVE = "  call void @llvm.lifetime.start.p0(ptr %slot)\n  store i8 %x, ptr %slot, align 8\n  %slot1 = getelementptr inbounds i8, ptr %slot, i64 1\n  store i8 %k, ptr %slot1, align 1\n"
DEAD = "  %u = load i8, ptr %slot, align 8\n  %u1 = load i8, ptr %slot1, align 1\n  %v = xor i8 %u, %u1\n  call void @llvm.lifetime.end.p0(ptr %slot)\n"
CALLED = """define internal zeroext i1 @{0}(i8 noundef %y, i8 noundef %m) #1 {{
  %d = xor i8 %y, %m
  %r = icmp ult i8 %d, 100
  ret i1 %r
}}
"""


def fixtures():
    """The loops of tools/fixtures/walker_turns.json, in its order: name -> (IR, the names of the arguments that its symbols are)"""
    return {
        "push": (loop("push", "a n k len cap out", [CURSOR], get() + ASK + KEEP + ROOM + put("%x") + MOVE + merged("ok", "room"), blocks=bad(*COUNTED) + bad(*COUNTED, label="bad2", code=-2), end=[("i64", "%cn")]), "n a k len cap out"),
        "checked_sum": (loop("checked_sum", "a n most", [SUM], get() + "  %is.bad = icmp ugt i8 %x, %most\n  br i1 %is.bad, label %bad, label %back\nback:\n" + SUMMED + "  %sn = add i32 %s, %z", blocks=bad(("i32", "%s")), end=[("i32", "%sn")]), "n a most"),
        "kept_sum": (loop("kept_sum", "a n k out len", [CURSOR, SUM], get() + KEEP + put("%x") + MOVE + SUMMED + "  %s1 = add i32 %s, %z\n" + merged("loop", phis="cs"), end=[("i64", "%cn"), ("i32", "%sn")]), "n a k out len"),
        "zeros": (loop("zeros", "a n", [SUM], get() + "  %y = call i8 @llvm.ctlz.i8(i8 %x, i1 false)\n  %z = zext i8 %y to i32\n  %sn = add i32 %s, %z", back="loop", end=[("i32", "%sn")]), "n a"),
        "one_of_two": (loop("one_of_two", "a n k other out", [], get() + ASK + "  %keep = icmp ult i8 %x, %k\n  br i1 %keep, label %yes, label %back\nyes:\n  %x1 = add i8 %x, 1\n  %x2 = freeze i8 %x1\n  br label %back\nback:\n  %v = phi i8 [ %x2, %yes ], [ %other, %ok ]\n" + put("%v", at="%i"), blocks=bad()), "n a k other out"),
        "called": (loop("called", "a n k out len", [CURSOR], get() + "  %keep = call zeroext i1 @ok(i8 noundef %x, i8 noundef %k)\n  br i1 %keep, label %yes, label %back\nyes:\n" + put("%x") + MOVE + merged("loop"), end=[("i64", "%cn")], more=CALLED.format("ok")), "n a k out len"),
        "asked_first": (loop("asked_first", "a n k out", [], get() + "  %y = call i8 @llvm.uadd.sat.i8(i8 %x, i8 %k)\n  %is.bad = icmp eq i8 %y, -1\n  br i1 %is.bad, label %bad, label %back\nback:\n" + put("%y", at="%i"), blocks=bad()), "n a k out"),
        "until_zero": (loop("until_zero", "a n out k", [], get() + "  %is.bad = icmp eq i8 %x, 0\n  br i1 %is.bad, label %bad, label %back\nback:\n  %v = xor i8 %x, %k\n" + put("%v", at="%i"), blocks=bad()), "n a out k"),
        "looks_ahead": (loop("looks_ahead", "a n k out", [], get() + "  %keep = icmp ult i8 %x, %k\n  br i1 %keep, label %yes, label %back\nyes:\n  %i1 = add nuw i64 %i, 1\n" + get(name="y", at="%i1") + "  br label %back\nback:\n  %v = phi i8 [ %y, %yes ], [ %x, %loop ]\n" + put("%v", at="%i")), "n a k out"),
        "gaps": (loop("gaps", "a n", [SUM], "  %i4 = shl nuw i64 %i, 2\n" + get(at="%i4") + "  %is.bad = icmp eq i8 %x, -1\n  br i1 %is.bad, label %bad, label %back\nback:\n" + SUMMED + "  %sn = add i32 %s, %z", blocks=bad(("i32", "%s")), end=[("i32", "%sn")]), "n a"),
        "two_each": (loop("two_each", "a n out len", [CURSOR], get() + ASK.replace("ok", "back") + put("%x") + "  %at1 = add nuw i64 %c, 1\n" + put("0", at="%at1", k="1") + "  %cn = add nuw i64 %c, 2", blocks=bad(*COUNTED), end=[("i64", "%cn")]), "n a out len"),
        "in_place": (loop("in_place", "a n len k", [CURSOR], get() + "  %is.bad = icmp eq i8 %x, 0\n  br i1 %is.bad, label %bad, label %ok\nok:\n" + KEEP + put("%x", array="%a") + MOVE + merged("ok"), blocks=bad(*COUNTED), end=[("i64", "%cn")]), "n a len k"),
        "in_order": (loop("in_order", "a n", [("s", "float", "0.0", "%sn")], "  %px = getelementptr inbounds float, ptr %a, i64 %i\n  %x = load float, ptr %px, align 1\n  %sn = fadd float %s, %x", back="loop", end=[("float", "%sn")]), "n a"),
        "asked_table": (loop("asked_table", "a n table", [SUM], get() + "  %at = zext i8 %x to i64\n" + get(name="y", array="%table", at="%at") + "  %is.bad = icmp eq i8 %y, -1\n  br i1 %is.bad, label %bad, label %back\nback:\n" + SUMMED + "  %sn = add i32 %s, %z", blocks=bad(("i32", "%s")), end=[("i32", "%sn")]).replace("ptr noundef %table", "ptr noundef dereferenceable(256) %table"), "n a table"),
        "two_cursors": (loop("two_cursors", "a n k out len high n1", [CURSOR, ("d", "i64", "%n1", "%dn"), SUM], get() + "  %keep = icmp ult i8 %x, %k\n  br i1 %keep, label %yes, label %not\nyes:\n" + put("%x") + MOVE + SUMMED + "  %s1 = add i32 %s, %z\n  br label %back\nnot:\n" + put("%x", array="%high", at="%d", k="1") +
                             "  %d1 = add nuw i64 %d, 1\n  br label %back\nback:\n  %cn = phi i64 [ %c1, %yes ], [ %c, %not ]\n  %dn = phi i64 [ %d, %yes ], [ %d1, %not ]\n  %sn = phi i32 [ %s1, %yes ], [ %s, %not ]", end=[("i64", "%cn"), ("i64", "%dn"), ("i32", "%sn")]), "n a k out len high n1"),
    }


def compositions():
    """More that goes together, two by two and all at once. name -> IR"""
    keep = lambda w, name, **more: loop(name, f"a n k{w if w > 8 else ''} len out", [CURSOR], get(w) + f"  %keep = icmp ult i{w} %x, %k{w if w > 8 else ''}\n  br i1 %keep, label %yes, label %back\nyes:\n" + put("%x", w) + MOVE + merged("loop"), end=[("i64", "%cn")], **more)  # noqa: E731
    wide = lambda w, name: loop(name, f"a n k{w} len cap out", [CURSOR], get(w) + f"  %is.bad = icmp eq i{w} %x, -1\n  br i1 %is.bad, label %bad, label %ok\nok:\n  %keep = icmp ult i{w} %x, %k{w}\n  br i1 %keep, label %yes, label %back\nyes:\n" + ROOM + put("%x", w) + MOVE + merged("ok", "room"),  # noqa: E731
                                blocks=bad(*COUNTED) + bad(*COUNTED, label="bad2", code=-2), end=[("i64", "%cn")])
    sums = lambda *phis: [(p, t, b, f"%{p}n") for p, t, b in phis]  # noqa: E731
    calls = "  %keep = call zeroext i1 @{0}(i8 noundef %x, i8 noundef %k)\n"
    return {
        "keep8": keep(8, "keep8"), "keep16": keep(16, "keep16"), "keep32": keep(32, "keep32"), "own8": keep(8, "own8", noalias=True),
        "push16": wide(16, "push16"), "push32": wide(32, "push32"),
        # bits x a cold way out, bits x a filter
        "swapped": loop("swapped", "a n out", [], get(16) + "  %y = call i16 @llvm.bswap.i16(i16 %x)\n  %is.bad = icmp eq i16 %y, 255\n  br i1 %is.bad, label %bad, label %back\nback:\n  %r = call i16 @llvm.bitreverse.i16(i16 %y)\n" + put("%r", 16, at="%i"), blocks=bad()),
        "few_bits": loop("few_bits", "a n out len", [CURSOR], get() + ASK + "  %y = call i8 @llvm.cttz.i8(i8 %x, i1 false)\n  %keep = icmp ult i8 %y, 1\n  br i1 %keep, label %yes, label %back\nyes:\n  %r = call i8 @llvm.fshl.i8(i8 %x, i8 %x, i8 3)\n" + put("%r") + MOVE + merged("ok"), blocks=bad(*COUNTED), end=[("i64", "%cn")]),
        # a choice in a turn x sums, all and some
        "chosen_sum": loop("chosen_sum", "a n k", [SUM], get() + "  %keep = icmp ult i8 %x, %k\n  br i1 %keep, label %yes, label %not\nyes:\n  %y1 = shl i8 %x, 1\n  br label %back\nnot:\n  %y2 = xor i8 %x, 85\n  br label %back\nback:\n  %y = phi i8 [ %y1, %yes ], [ %y2, %not ]\n  %z = zext i8 %y to i32\n  %sn = add i32 %s, %z", end=[("i32", "%sn")]),
        "sum_of_some": loop("sum_of_some", "a n k s0", [("s", "i32", "%s0", "%sn")], get() + ASK + KEEP + SUMMED + "  %s1 = add i32 %s, %z\n" + merged("ok", phis="s"), blocks=bad(("i32", "%s")), end=[("i32", "%sn")]),
        "four_folds": loop("four_folds", "a n", sums(("s", "i32", "7"), ("lo", "i8", "-1"), ("hi", "i8", "0"), ("xo", "i8", "3")),
                           get() + ASK.replace("ok", "back") + SUMMED + "  %sn = add i32 %s, %z\n  %lon = call i8 @llvm.umin.i8(i8 %lo, i8 %x)\n  %hin = call i8 @llvm.umax.i8(i8 %hi, i8 %x)\n  %xon = xor i8 %xo, %x",
                           blocks=bad(("i32", "%s"), ("i8", "%lo"), ("i8", "%hi"), ("i8", "%xo")), end=[("i32", "%sn"), ("i8", "%lon"), ("i8", "%hin"), ("i8", "%xon")]),
        "more_folds": loop("more_folds", "a n", sums(("sl", "i16", "127"), ("sh", "i16", "-128"), ("an", "i16", "-1"), ("ro", "i16", "0")),
                           get(16) + "  %sln = call i16 @llvm.smin.i16(i16 %sl, i16 %x)\n  %shn = call i16 @llvm.smax.i16(i16 %sh, i16 %x)\n  %ann = and i16 %an, %x\n  %ron = or i16 %ro, %x", back="loop", end=[("i16", f"%{p}n") for p in ("sl", "sh", "an", "ro")]),
        "any_order": loop("any_order", "a n f0", [("s", "float", "%f0", "%sn")], get(32) + "  %is.bad = icmp eq i32 %x, -1\n  br i1 %is.bad, label %bad, label %back\nback:\n  %y = bitcast i32 %x to float\n  %sn = fadd reassoc float %s, %y", blocks=bad(("float", "%s")), end=[("float", "%sn")]),
        # calls x everything
        "called_sum": loop("called_sum", "a n k", [SUM], get() + calls.format("ok2") + "  br i1 %keep, label %yes, label %back\nyes:\n" + SUMMED + "  %s1 = add i32 %s, %z\n" + merged("loop", phis="s"), end=[("i32", "%sn")], more=CALLED.format("ok2")),
        "called_ask": loop("called_ask", "a n k out", [], get() + calls.format("ok3") + "  br i1 %keep, label %back, label %bad\nback:\n  %v = xor i8 %x, 90\n" + put("%v", at="%i"), blocks=bad(), more=CALLED.format("ok3")),
        # what lives for one turn only
        "slot_ask": loop("slot_ask", "a n k out", [], get() + LIVE + "  %is.bad = icmp eq i8 %x, -1\n  br i1 %is.bad, label %bad, label %back\nback:\n" + DEAD + put("%v", at="%i"), begin=SLOT, blocks=bad()),
        "slot_sum": loop("slot_sum", "a n k", [SUM], get() + LIVE + DEAD + "  %z = zext i8 %v to i32\n  %sn = add i32 %s, %z", back="loop", begin=SLOT, end=[("i32", "%sn")]),
        "slot_keep": loop("slot_keep", "a n k len out", [CURSOR], get() + LIVE + DEAD + KEEP + put("%v") + MOVE + merged("loop"), begin=SLOT, end=[("i64", "%cn")]),
        # a call that only an unusual turn makes, and the loop goes on
        "told": loop("told", "a n out", [SUM], get() + "  %is.bad = icmp eq i8 %x, -1\n  br i1 %is.bad, label %tell, label %back, !prof !0\ntell:\n  call void @tell(i64 %i, i32 %s) #2\n  br label %back\nback:\n" + SUMMED + "  %sn = add i32 %s, %z\n" + put("%x", at="%i"), end=[("i32", "%sn")]),
        "grown": loop("grown", "a n k table", [FROM0], get() + "  %keep = icmp ult i8 %x, %k\n  br i1 %keep, label %yes, label %back\nyes:\n  %room = load i64, ptr %table, align 8\n  %full = icmp eq i64 %c, %room\n  br i1 %full, label %grow, label %room.is, !prof !0\ngrow:\n  call void @grow(ptr %table) #2\n  br label %room.is\nroom.is:\n"
                      "  %pbuf = getelementptr inbounds i8, ptr %table, i64 8\n  %buf = load ptr, ptr %pbuf, align 8\n" + put("%x", array="%buf") + MOVE + "  %plen = getelementptr inbounds i8, ptr %table, i64 16\n  store i64 %c1, ptr %plen, align 8\n" + merged("loop", "room.is"), end=[("i64", "%cn")]).replace("ptr noundef %table", "ptr noundef dereferenceable(24) %table"),
        # two cursors, and what each of them leaves
        "parted": loop("parted", "a n k out len high n1", [CURSOR, ("d", "i64", "%n1", "%dn")], get() + ASK + "  %keep = icmp ult i8 %x, %k\n  br i1 %keep, label %yes, label %not\nyes:\n" + put("%x") + MOVE + "  br label %back\nnot:\n" + put("%x", array="%high", at="%d", k="1") +
                       "  %d1 = add nuw i64 %d, 1\n  br label %back\nback:\n  %cn = phi i64 [ %c1, %yes ], [ %c, %not ]\n  %dn = phi i64 [ %d, %yes ], [ %d1, %not ]", blocks=bad(("i64", "%c"), ("i64", "%d")), end=[("i64", "%cn"), ("i64", "%dn")]),
        # a filter that stays in its area
        "retain8": keep(8, "retain8").replace(" noundef %out", " noundef %none.out").replace("ptr %out", "ptr %a"), "retain32": keep(32, "retain32").replace(" noundef %out", " noundef %none.out").replace("ptr %out", "ptr %a"),
        # a table, where no guard needs it; two columns; numbers of turns; every second element
        "looked_up": loop("looked_up", "a n table out", [SUM], get() + ASK.replace("ok", "back") + "  %at = zext i8 %x to i64\n" + get(name="y", array="%table", at="%at") + "  %z = zext i8 %y to i32\n  %sn = add i32 %s, %z\n" + put("%y", at="%i"), blocks=bad(("i32", "%s")), end=[("i32", "%sn")]).replace("ptr noundef %table", "ptr noundef dereferenceable(256) %table"),
        "column": loop("column", "a b n k len out", [CURSOR], get() + get(32, "y", "%b") + ASK + KEEP + put("%y", 32) + MOVE + merged("ok"), blocks=bad(*COUNTED), end=[("i64", "%cn")]),
        "numbers": loop("numbers", "a n k len out", [CURSOR], get() + ASK + KEEP + "  %i32 = trunc i64 %i to i32\n" + put("%i32", 32) + MOVE + merged("ok"), blocks=bad(*COUNTED), end=[("i64", "%cn")]),
        "every_other": loop("every_other", "a n k out", [SUM], "  %i2 = shl nuw i64 %i, 1\n" + get(at="%i2") + "  %v = xor i8 %x, %k\n" + SUMMED + "  %sn = add i32 %s, %z\n" + put("%v", at="%i2"), back="loop", end=[("i32", "%sn")]),
        # guards, a filter, a sum of some, a call, bits, a choice and a slot in one turn
        "all_of_it": loop("all_of_it", "a n k len cap out", [CURSOR, SUM], get() + LIVE + "  %w = call i8 @llvm.ctlz.i8(i8 %x, i1 false)\n  %is.bad = icmp eq i8 %w, 8\n  br i1 %is.bad, label %bad, label %ok\nok:\n" + DEAD + calls.format("ok4") + "  br i1 %keep, label %yes, label %back\nyes:\n" + ROOM + "  %odd = trunc i8 %x to i1\n"
                          "  br i1 %odd, label %one, label %two\none:\n  %v1 = call i8 @llvm.bitreverse.i8(i8 %v)\n  br label %both\ntwo:\n  %v2 = add i8 %v, %w\n  br label %both\nboth:\n  %vv = phi i8 [ %v1, %one ], [ %v2, %two ]\n" + put("%vv") + MOVE + "  %z = zext i8 %vv to i32\n  %s1 = add i32 %s, %z\n" + merged("ok", "both", phis="cs"),
                          begin=SLOT, blocks=bad(*COUNTED, ("i32", "%s")) + bad(*COUNTED, ("i32", "%s"), label="bad2", code=-2), end=[("i64", "%cn"), ("i32", "%sn")], more=CALLED.format("ok4")),
    }


TAIL = """@seen = global [16 x i64] zeroinitializer
declare void @tell(i64, i32) #2
declare void @grow(ptr) #2
declare void @llvm.lifetime.start.p0(ptr)
declare void @llvm.lifetime.end.p0(ptr)
!0 = !{!"branch_weights", i32 1, i32 4000}
attributes #0 = { nounwind "target-cpu"="x86-64-v3" }
attributes #1 = { nounwind noinline "target-cpu"="x86-64-v3" }
attributes #2 = { nounwind cold noinline }
"""
RUNTIME = """#include <stdint.h>
#include <string.h>
extern uint64_t seen[16];
struct vec { uint64_t cap; uint8_t *ptr; uint64_t len; };
void tell(uint64_t i, uint32_t s) { seen[8] = seen[8] * 31 + i, seen[9] = seen[9] * 31 + s, ++seen[10]; }
void grow(struct vec *v) { ++seen[10]; memmove(v->ptr + 3, v->ptr, v->len); memset(v->ptr, 0xEE, 3); v->ptr += 3, v->cap = v->cap ? 2 * v->cap : 8; }
"""


def module(*functions):
    return dynout.HEAD + "\n".join(functions) + TAIL


def every():
    return {**{k: v[0] for k, v in fixtures().items() if k in ALLOWED}, **compositions()}


FIXTURE = json.loads((TOOLS / "fixtures/walker_turns.json").read_text())["turns"]
ALLOWED = [x["name"] for x in FIXTURE if x["refused"] is None]


# -- what `opt` does --------------------------------------------------------------------------------------------------------------------------

def look(name, text, plugin=None, env=None, passes="evis-survey"):
    """What the walker says about a module: (its folder, the file, the IR of its samples)"""
    d = fresh(name)
    (d / "in.ll").write_text(text)
    (d / "survey").mkdir()
    r = T.llvm("opt", f"-load-pass-plugin={plugin or evis()}", f"-passes={passes}", "-disable-output", d / "in.ll", env={"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec", **(env or {})})
    files = sorted((d / "survey/vec/walker").glob("*.json"))
    return d, [json.loads(f.read_text()) for f in files], [f.with_suffix(".ll") for f in files], r.stderr


def loops_of(survey):
    return {x["function"]: x for m in survey for x in m["loops"] if "turn" in x}


def refused(survey):
    return {x["function"]: x["why"] for m in survey for x in m["loops"] + m.get("refused", []) if "turn" not in x}


def entries(survey, lanes, **more):
    return [T.entry(x["function"], m["functions"][x["function"]], x["header"], "vec_lanes", m["hook"], **{"lanes": lanes, "turn_sha256": x["turn"], "min": lanes, "walker": 2, **more}) for m in survey for x in m["loops"] if "turn" in x]


def applied(folder, lines, plugin=None, env=None, source="in.ll"):
    """(the module after Engine A has done what these lines of a plan say, what it said about each, what else it wrote)"""
    n = len(list(folder.glob("plan*.json")))
    plan, log, out = folder / f"plan{n}.json", folder / f"log{n}", folder / f"out{n}.ll"
    plan_schema.write_plan(plan, plan_schema.build_plan({"stage2_lowering": lines}, kernels.evis_digest(), "0" * 64))
    r = T.llvm("opt", f"-load-pass-plugin={plugin or evis()}", "-passes=evis-lower,verify", "-S", folder / source, "-o", out, env={"EVIS_PLAN": plan, "EVIS_LOG": log, **(env or {})})
    return out.read_text(), {k: v[0][1:] for k, v in T.log(log).items()}, r.stderr


BLOCKS = ("evis.fast", "evis.act", "evis.leave", "evis.top", "evis.untouched")


def counted(text):
    """The same module, but it counts in @ran how often each of these blocks runs"""
    out, inside, n = [], None, 0
    for line in text.splitlines():
        if inside is not None and " = phi " not in line:
            out += [f"  %ran{n} = getelementptr i8, ptr @ran, i64 {8 * inside}", f"  %a.ran{n} = load i64, ptr %ran{n}", f"  %b.ran{n} = add i64 %a.ran{n}, 1", f"  store i64 %b.ran{n}, ptr %ran{n}"]
            inside, n = None, n + 1
        out.append(line)
        if m := re.match(r"(evis\.[a-z]+)\d*:", line):
            inside = BLOCKS.index(m[1]) if m[1] in BLOCKS else None
    return "\n".join(out) + "\n@ran = global [8 x i64] zeroinitializer\n"


@once
def runtime():
    d = fresh("runtime")
    (d / "runtime.c").write_text(RUNTIME)
    T.run(["cc", "-O1", "-fPIC", "-c", d / "runtime.c", "-o", d / "runtime.o"])
    return d / "runtime.o"


def library(folder, name, text):
    return dynout.library(folder, name, text, link=("-Wl,-Bsymbolic", runtime()))  # each library has a @seen of its own


def call(lib, name, args):
    """(what the function returns, what it has seen), `args` by name"""
    (seen := (ctypes.c_uint64 * 16).in_dll(lib, "seen"))[:] = [0] * 16
    names = ARGUMENTS[name]
    f = getattr(lib, name)
    f.restype, f.argtypes = ctypes.c_int64, [C[TYPES[x]] for x in names]
    return f(*[args[x] for x in names]), tuple(seen)


def arguments(text):
    return {name: ["out" if x == "none.out" else x for x in re.findall(r"%([\w.]+)", given)] for name, given in re.findall(r"define i64 @(\w+)\((.*?)\) #0", text)}


ARGUMENTS = arguments("".join([x for x, _ in fixtures().values()] + [*compositions().values()]))


# -- the turns that the prover reads -----------------------------------------------------------------------------------------------------------------

def plain(turn, symbols):
    """A turn without the numbers of its nodes: a formula stands where its number stood. `symbols`: the name of each symbol, or 0"""
    nodes, memo = turn["nodes"], {}

    def form(i):
        if i in memo:
            return memo[i]
        x = nodes[i]
        a, c = [form(j) for j in x["a"]], list(x["c"])
        if x["op"] == "sym" and symbols[x["of"]] == 0:
            memo[i] = ("const", x["w"], ("0",), (), None)
            return memo[i]
        if x["op"] == "sum":
            a = sorted(((k, y) for k, y in zip(c[1:], a) if y[:3] != ("const", x["w"], ("0",))), key=repr)
            c = c[:1]
            if [k for k, _ in a] == ["1"] and c == ["0"]:
                memo[i] = a[0][1]
                return memo[i]
        elif x["op"] in ("eq", "and", "or", "xor", "uadd_sat"):
            zero = ("const", nodes[x["a"][0]]["w"], ("0",), (), None)
            if x["op"] == "eq" and zero in a and (y := next(y for y in a if y != zero))[0] == "sum":  # x = y as x - y = 0 or y - x = 0
                less = lambda k: str(-int(k) % (1 << y[1]))  # noqa: E731
                a = [zero, min(y, ("sum", y[1], (less(y[2][0]),), tuple(sorted(((less(k), z) for k, z in y[3]), key=repr)), None), key=repr)]
            a = sorted(a, key=repr)
        memo[i] = (x["op"], x["w"], tuple(c), tuple(a), symbols[x["of"]] if "of" in x else None)
        return memo[i]
    # That the number of a turn, or of one a little later, is no negative number says nothing: there are 2^56 turns at most
    small = lambda x: x[0] == "turn" or x[0] == "sum" and len(x[3]) == 1 and x[3][0][0] == "1" and x[3][0][1][0] == "turn" and int(x[2][0]) < 1 << 32  # noqa: E731
    guards = lambda k: sorted({(g["kind"], g["is"], form(g["node"])) for g in turn[k] if g["kind"] != "signed" or not small(form(g["node"]))}, key=repr)  # noqa: E731
    return {**{k: turn[k] for k in ("copy", "freeze", "lookahead", "paged", "rewind", "scratch", "tables", "late", "beside", "apart", "asks", "callees", "blocks", "kept", "v")},
            **{k: guards(k) for k in ("count", "stop", "once")},
            "streams": [{**s, "root": form(s["root"])} for s in turn["streams"]],
            "outs": [{**o, "elements": [(off, form(j)) for off, j in o["elements"]]} for o in turn["outs"]],
            "slots": [{k: form(v) if k in ("first", "form", "now") else v for k, v in s.items()} for s in turn["slots"]],
            "cursors": [{**x, "mask": form(x["mask"])} for x in turn["cursors"]],
            "folds": [{**x, "node": form(x["node"]), "mask": x["mask"] if x["mask"] is None else form(x["mask"])} for x in turn["folds"]],
            "looks": [{**x, **{k: form(x[k]) for k in ("load", "root", "index")}} for x in turn["looks"]],
            "first": sorted((form(j) for j in turn["first"]), key=repr)}


def same_turn(mine, theirs, symbols, again):
    """Is there a way to name the symbols of `mine` so that both turns are the same one? If not, where they differ under the names that agree best. `again`: the loop may begin at any
    turn, so what the first phi begins with is a symbol, and `theirs` is the turn for 0"""
    theirs, widths = plain(theirs, symbols), {x["of"]: x["w"] for x in mine["nodes"] if x["op"] == "sym"}
    zero = {mine["nodes"][mine["slots"][0]["first"]]["of"]: 0} if again else {}
    widths, best = {k: w for k, w in widths.items() if k not in zero}, None
    for names in itertools.permutations([*symbols, *["?"] * max(0, len(widths) - len(symbols))], len(widths)):
        got = plain(mine, {**zero, **dict(zip(sorted(widths), names))})
        apart = {k: (got[k], theirs[k]) for k in theirs if got[k] != theirs[k]}
        if best is None or len(apart) < len(best):
            best = apart
        if not apart:
            break
    return best


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        loops = fixtures()
        cls.assertEqual(cls(), [x["name"] for x in FIXTURE], list(loops))
        _, cls.survey, _, _ = look("fixture", module(*(x for x, _ in loops.values())))
        cls.loops, cls.turns = loops_of(cls.survey), {k: json.loads(v["text"]) for m in cls.survey for k, v in m["turns"].items()}
        cls.refused = refused(cls.survey)

    def test_turns(self):
        """The same turns, up to the order in which nodes and symbols are numbered. Two rules of the specification differ from the file: a loop with a stop and neither folds nor cursors may always go
        back (`rewind`), and a loop that comes back to the test does not begin at turn 0 (`first` is a symbol there)"""
        for x in FIXTURE:
            if x["refused"] is not None:
                continue
            with self.subTest(x["name"]):
                self.assertNotIn(x["name"], self.refused)
                mine, theirs, symbols = self.turns[self.loops[x["name"]]["turn"]], json.loads(json.dumps(x["turn"])), list(x["symbols"])
                if theirs["stop"] and not theirs["folds"] and not theirs["cursors"]:
                    theirs["rewind"] = "idempotent"
                for c in theirs["callees"]:
                    self.assertRegex(mine["callees"][0]["fingerprint"], "^[0-9a-f]{64}$")
                    c["fingerprint"] = mine["callees"][0]["fingerprint"]
                again = self.loops[x["name"]]["again"]
                self.assertEqual(again, x["name"] in ("push", "checked_sum"))
                self.assertEqual(same_turn(mine, theirs, symbols, again), {})
                spoiled = {**theirs, "streams": [{**theirs["streams"][0], "stride": 2}, *theirs["streams"][1:]]}
                self.assertEqual(set(same_turn(mine, spoiled, symbols, again)), {"streams"})

    def test_refusals(self):
        for x in FIXTURE:
            if x["refused"] is not None:
                with self.subTest(x["name"]):
                    self.assertNotIn(x["name"], self.loops)
                    self.assertEqual(self.refused[x["name"]], x["refused"])


class Shared(unittest.TestCase):
    def test_both_files_say_the_same(self):
        texts = []
        for name in ("evis_vec_walker.cpp", "evis_vec_lower.cpp"):
            text = (EVIS / name).read_text()
            self.assertEqual((text.count("\n// -- shared: the same text"), text.count("\n// -- shared: the end")), (1, 1), name)
            texts.append(text[text.index("\n// -- shared: the same text"):text.index("\n// -- shared: the end")])
        self.assertGreater(len(texts[0]), 3000)
        self.assertEqual(*texts)


# -- running loops -------------------------------------------------------------------------------------------------------------------------------

READS = {"push16": 2, "push32": 4, "keep16": 2, "keep32": 4, "retain32": 4, "swapped": 2, "more_folds": 2, "any_order": 4}  # bytes of an element of `a`, where it is not one
WRITES = {"push16": 2, "push32": 4, "keep16": 2, "keep32": 4, "retain32": 4, "swapped": 2, "column": 4, "numbers": 4}
IN_PLACE = ("retain8", "retain32")
KEEPS = [k for k, v in every().items() if "%c = phi" in v]  # loops with a cursor: how far it came is the second thing that they tell
STOPS = [k for k, v in every().items() if "\nbad:" in v]
K, MOST = 100, 200


def element(name, kind, rng):
    """An element of `a` that a turn keeps ("keep"), that it does not keep ("drop"), or that ends the loop or does something unusual ("stop")"""
    r = rng.randrange
    if name == "any_order":
        return 0xFFFFFFFF if kind == "stop" else int.from_bytes(ctypes.c_float(r(1000)), "little")  # numbers whose sum is exact in any order
    if name in ("called", "called_sum", "called_ask", "all_of_it"):
        if name == "all_of_it" and kind == "stop":
            return 0
        x = r(1, 100) if (kind == "keep" or name == "called_ask" and kind != "stop") else r(101, 256)
        return x ^ K
    if name == "until_zero":
        return 0 if kind == "stop" else r(1, 256)
    if name == "checked_sum":
        return r(MOST + 1, 256) if kind == "stop" else r(MOST + 1)
    if name == "asked_first":
        return r(255 - K, 256) if kind == "stop" else r(255 - K)
    if name == "swapped":
        return 0xFF00 if kind == "stop" else r(0xFF00)
    if name == "few_bits":
        return 255 if kind == "stop" else r(0, 255, 2) + (kind == "keep" and r(255) < 254) if kind == "keep" else r(0, 255, 2)
    top = 1 << 8 * READS.get(name, 1)
    return top - 1 if kind == "stop" else rng.choice((r(K), K - 1, 0)) if kind == "keep" else rng.choice((r(K, top - 1), K, top - 2))


class Run:
    """Two libraries, the loops as LLVM makes them and as they are behind Engine A, and memory for both"""

    def __init__(self, plain, fast):
        self.libs = plain, fast
        self.areas = {x: Arena() for x in ("a", "b", "out", "high", "table")}
        self.ran = (ctypes.c_uint64 * 8).in_dll(fast, "ran")

    def both(self, name, begin):
        """What both do with the same arguments. `begin` fills the memory and gives the arguments"""
        got = []
        for lib in self.libs:
            for x in self.areas.values():
                x.put(b"")
            got.append((*call(lib, name, begin()), *(x.all() for x in self.areas.values())))
        return got

    def data(self, name, kinds, rng, more=0):
        w = READS.get(name, 1)
        xs = [element(name, k, rng) for k in kinds]
        if name == "every_other":
            xs = [x for y in xs for x in (y, rng.randrange(256))]
        return packed(xs, 8 * w) + rng.randbytes(1 + more if name == "looks_ahead" else more)

    def arguments(self, name, data, n, rng, exact=None, room=None):
        """`exact`: so many elements are written, and the areas end behind the last one. `room`: for `cap`"""
        w, begin = WRITES.get(name, 1), 3
        many = (2 if name == "every_other" else 1) * n
        side, table = rng.randbytes(4 * n), rng.randbytes(256)

        def fill():
            A = self.areas
            a, given = A["a"].put(data), {"n": n, "k": K, "k16": K, "k32": K, "most": MOST, "other": 77, "s0": 4000000000, "f0": 3.0, "len": begin, "n1": 2, "cap": begin + (n if room is None else room)}
            size = (begin + (exact[0] if exact else many) if name in KEEPS else many) * w
            given |= {"a": a, "b": A["b"].put(side), "out": A["out"].at + A["out"].size - size - (0 if exact else 64), "high": A["high"].at + A["high"].size - (2 + (exact[1] if exact else many)) - (0 if exact else 64), "table": A["table"].put(table)}
            if name in IN_PLACE:
                given |= {"out": 0, "len": 0}
            if name == "grown":  # a struct with room for `cap`, a place and a length
                cap = 0 if room is None else room
                at = A["out"].at + (A["out"].size - 40 - 2 * n - 100 if not exact else 0)
                given["table"] = A["table"].put(cap.to_bytes(8, "little") + at.to_bytes(8, "little") + bytes(8))
            return given
        return fill


def kinds_of(n, share, stop, rng):
    """n turns of which `share` percent keep something, and one at each place of `stop` that is unusual"""
    kinds = ["keep" if rng.randrange(100) < share else "drop" for _ in range(n)]
    for i in stop:
        if i < n:
            kinds[i] = "stop"
    return kinds


@once
def built(lanes, plugin="release"):
    """(the module, what the log says, both libraries) of all loops with so many lanes"""
    text = module(*every().values())
    d, survey, _, _ = look(f"all{lanes}", text)
    now, log, _ = applied(d, entries(survey, lanes))
    return now, log, library(d, "plain", text), library(d, "fast", counted(now)), survey


LENGTHS = (*range(1, 70), 100, 257, 1000, 4096)


def compared(test, names, slow, fast, rng, lengths=LENGTHS):
    """These loops with all kinds of data, as LLVM alone makes them and as they are behind Engine A: what they return, all they have seen at every way out, and all memory, with a page behind
    each area that nobody may touch. {name: (how often each block ran, how often the loop ended early)}"""
    run, out = Run(slow, fast), {}
    for name in names:
        run.ran[:] = [0] * 8
        leaves = 0
        with test.subTest(name):
            for n in lengths:
                for share in ((0, 5, 50, 95, 100) if n in (40, 257, 1000) else (50, rng.choice((5, 95)))):
                    for stop in ((), (rng.randrange(n),), (0, n - 1), tuple(rng.sample(range(n), n // 60))) if name in STOPS or name == "told" else ((),):
                        kinds = kinds_of(n, share, stop, rng)
                        data, room = run.data(name, kinds, rng), rng.choice((None, None, rng.randrange(n + 1)))
                        got = run.both(name, run.arguments(name, data, n, rng, None, room))
                        test.assertEqual(got[0][:2], got[1][:2], (name, n, share, stop, room))
                        test.assertTrue(got[0] == got[1], (name, n, share, stop, room, "memory"))
                        leaves += got[0][0] < 0
                        if name in KEEPS or name in STOPS:  # and now nobody may touch anything behind what the loop itself needs
                            seen = got[0][1]
                            m = min(stop) + 1 if stop and name in STOPS else n
                            moved = max(0, seen[1] - (3 if name != "grown" and name not in IN_PLACE else 0)), max(0, seen[2] - 2)
                            more = rng.choice((0, 0, 100)) if m < n and name not in ("column",) else 0
                            short = data[:m * READS.get(name, 1)]
                            if name == "looks_ahead" or name == "grown":
                                continue
                            again = run.both(name, run.arguments(name, short, m + more, rng, moved if name in KEEPS else (m, m), room))
                            test.assertEqual(again[0][:2], again[1][:2], (name, n, share, stop, room, "exact"))
                            test.assertTrue(again[0] == again[1], (name, n, share, stop, room, "exact memory"))
        out[name] = dict(zip(BLOCKS, run.ran)), leaves
    return out


class Everything(unittest.TestCase):
    def one(self, lanes):
        _, log, slow, fast, _ = built(lanes)
        self.assertEqual(log, {name: ("lowered", "") if lanes > 4 or name not in KEEPS else ("skipped", "a filter with fewer than eight lanes") for name in every()})
        ran = compared(self, [x for x in every() if log[x][0] == "lowered"], slow, fast, random.Random(lanes))
        for name, (blocks, leaves) in ran.items():
            with self.subTest(name):
                self.assertGreater(blocks["evis.fast"], 100)
                if name in STOPS:
                    self.assertTrue(blocks["evis.act"] > 100 and blocks["evis.leave"] > 10 and leaves > 20, (blocks, leaves))
        print(f"\n  {lanes} lanes: " + ", ".join(f"{k} {v['evis.fast']}" for k, (v, _) in ran.items()), file=sys.stderr)

    def test_4(self):
        self.one(4)

    def test_8(self):
        self.one(8)

    def test_16(self):
        self.one(16)

    def test_32(self):
        self.one(32)


class Overlap(unittest.TestCase):
    """Areas that overlap at every distance. Nothing is promised about them, so the loop has to find out"""

    def test_every_distance(self):
        for lanes in LANES:
            _, _, slow, fast, _ = built(lanes)
            run, rng = Run(slow, fast), random.Random(5)
            for name in ("keep8", "push", "asked_first", "one_of_two", "until_zero", "looks_ahead", "keep32", "push16", "swapped", "every_other", "told", "kept_sum", "numbers", "all_of_it", "slot_ask"):
                n, w = 150, READS.get(name, 1)
                size, far = max(w, WRITES.get(name, 1)) * n * 2, 0
                near = [d for d in range(-70, 71)] + [d * j for d in (-1, 1) for j in (n - 1, n, n + 1, n * w - 1, n * w, n * w + 1, size - 1, size, size + 1, 2 * size)]
                for distance in near:
                    data = run.data(name, kinds_of(n, 50, (), rng), rng)
                    fill = run.arguments(name, data, n, rng)

                    def begin():
                        given = fill()
                        middle = run.areas["a"].at + run.areas["a"].size // 2
                        ctypes.memmove(middle, data, len(data))
                        return {**given, "a": middle, "out": middle + distance, "len": 0}  # noqa: B023
                    run.ran[:] = [0] * 8
                    got = run.both(name, begin)
                    self.assertTrue(got[0] == got[1], (name, lanes, distance))
                    far += run.ran[0] > 0
                with self.subTest(name, lanes=lanes):
                    self.assertGreater(far, 3)  # it was not refused each time

    def test_in_place(self):
        """A filter into its own area may be behind what it reads, or at the same place, and never ahead of it"""
        for lanes in LANES:
            text = module(*(compositions()[x].replace("ptr %a, i64 %c", "ptr %out, i64 %c").replace("%none.out", "%out") for x in IN_PLACE),
                          *(compositions()[x].replace("@" + x, "@from_" + x) for x in IN_PLACE))
            d, survey, _, _ = look(f"in_place{lanes}", text)
            turns = {f: json.loads(survey[0]["turns"][x["turn"]]["text"]) for f, x in loops_of(survey).items()}
            self.assertEqual({f: (t["cursors"][0]["in_place"], len(t["apart"])) for f, t in turns.items()}, {**dict.fromkeys(IN_PLACE, (False, 1)), **{"from_" + x: (True, 0) for x in IN_PLACE}})
            now, log, _ = applied(d, entries(survey, lanes))
            self.assertEqual({x[0] for x in log.values()}, {"lowered"}, log)
            ARGUMENTS.update(arguments(text))
            run, rng = Run(library(d, "plain", text), library(d, "fast", counted(now))), random.Random(6)
            for name in turns:
                like, n = name.removeprefix("from_"), 200
                w, ran = READS.get(like, 1), {}
                for distance in (*range(-80, 81), -400, 400, 5000):
                    data = run.data(like, kinds_of(n, 50, (), rng), rng)

                    def begin():
                        middle = run.areas["a"].at + run.areas["a"].size // 2
                        ctypes.memmove(middle, data, len(data))  # noqa: B023
                        return {"a": middle, "n": n, "k": K, "k32": K, "len": distance // w % 2**64 if name.startswith("from_") else 0, "out": middle + distance}  # noqa: B023
                    run.ran[:] = [0] * 8
                    got = run.both(name, begin)
                    self.assertTrue(got[0] == got[1], (name, lanes, distance))
                    ran[distance] = run.ran[0] > 0
                with self.subTest(name, lanes=lanes):
                    self.assertTrue(ran[5000] and not ran[w])
                    if name.startswith("from_"):
                        self.assertTrue(all(ran[x] for x in ran if x <= 0))


# -- the four rules ---------------------------------------------------------------------------------------------------------------------------------------

class Code:
    """The blocks of a function: label -> its lines; who goes where; who uses what"""

    def __init__(self, text):
        self.blocks, at = collections.OrderedDict(), "entry"
        for line in text.splitlines()[1:]:
            if m := re.match(r'"?([\w.$-]+)"?:', line):
                at = m[1]
                self.blocks[at] = []
            elif line.startswith("  ") and line.strip():
                self.blocks.setdefault(at, []).append(line.strip())
        self.defined = {m[1]: (b, x) for b, xs in self.blocks.items() for x in xs if (m := re.match(r"(%[\w.$-]+) = ", x))}
        self.uses = collections.defaultdict(list)
        for b, xs in self.blocks.items():
            for x in xs:
                body = x.split(" = ", 1)[1] if re.match(r"%[\w.$-]+ = ", x) else x
                for v in re.findall(r"(?<!label )%[\w.$-]+", re.sub(r", %[\w.$-]+ \]", " ]", body)):  # not the blocks of a phi
                    self.uses[v].append((b, x))
        self.next = {b: re.findall(r"label %([\w.$-]+)", " ".join(xs)) for b, xs in self.blocks.items()}

    def named(self, name):
        return [b for b in self.blocks if re.fullmatch(re.escape(name) + r"\d*", b)]

    def phis(self, block):
        """[(name, {block it comes from: value})]"""
        return [(m[1], dict((b, v) for v, b in re.findall(r"\[ (.+?), %([\w.$-]+) \]", x))) for x in self.blocks[block] if (m := re.match(r"(%[\w.$-]+) = phi ", x))]


TABLES = re.compile(r"@evis\.(compact|stairs)\.")


def broken(text):
    """Which of the rules I1 to I4 the lowered function breaks, and where"""
    code, out = Code(text), []
    new = [b for b in code.blocks if b.startswith("evis.") and not b.startswith("evis.untouched")]
    (head,), asks, leaves = code.named("evis.fast"), code.named("evis.ask"), code.named("evis.leave")
    phis = {p for p, _ in code.phis(head)}
    if asks:
        (ask,), (leave,), (act,) = asks, leaves, code.named("evis.act")
        pages = code.named("evis.page") + code.named("evis.back")
        if not re.fullmatch(rf"br i1 %\S+, label %{leave}, label %{act}(, !prof !\d+)?", code.blocks[ask][-1]):
            out.append("I1: the phase Ask does not end with one branch")
        if {b for b, to in code.next.items() if leave in to} - {ask, *pages}:
            out.append("I1: another way to evis.leave")
        for b in (head, *pages, ask):
            for x in code.blocks[b]:
                if x.startswith("store") or re.search(r"= (load|atomicrmw|cmpxchg) ", x):
                    out.append(f"I1: memory in front of the branch behind Ask: {x}")
                if " call " in x and "asm sideeffect" not in x and not re.search(r"@llvm\.(umin|umax|smin|smax|abs|ctlz|cttz|bitreverse|bswap|[us]add\.sat|[us]sub\.sat|fshl|fshr|vector\.reverse|x86\.\w+)", x):
                    out.append(f"I1: a call in front of the branch behind Ask: {x}")
                if "asm sideeffect" in x and "~{memory}" not in x:
                    out.append(f"I1: assembly that LLVM may move: {x}")
        if [p for b in (*pages,) for p in code.phis(b)] or len(code.phis(ask)) > (1 if code.named("evis.back") else 0):
            out.append("I1: a phi is changed in front of the branch behind Ask")
        waits = {p for p, _ in code.phis(leave)}
        if len(waits) != 1 or len(code.blocks[leave]) != 3:
            out.append("I2: evis.leave does something")
        inside = {v for v, (b, _) in code.defined.items() if b in (head, *pages, ask, act, *code.named("evis.pay"), *code.named("evis.next"))}
        for b in code.next[leave]:
            for p, came in code.phis(b):
                if came.get(leave) in inside - phis:
                    out.append(f"I2: {p} gets something from a block that was given up: {came[leave]}")
        (end,) = code.named("evis.end")
        got = {came[leave] for _, came in code.phis(end) if leave in came}
        if got - phis - waits or not any(x.startswith("%evis.k") for x in got):
            out.append(f"I2: evis.end gets {got - phis}")
    for v, (b, x) in code.defined.items():
        if b in new and re.search(r"= load ", x):
            address = re.search(r"ptr (\S+?),", x)[1]
            if TABLES.search(x) or address in code.defined and TABLES.search(code.defined[address][1]):
                continue
            if len(code.uses[v]) != 1 or " = freeze " not in code.uses[v][0][1]:
                out.append(f"I3: a load whose only user is not its freeze: {x}")
    (count,) = code.named("evis.count")
    clamps = [x for x in code.blocks[count] if re.search(r"@llvm\.umin\.i64\(i64 (72057594037927936|1125899906842624),", x)]
    if len(clamps) != 1:
        out.append("I4: the number of turns is not limited")
    if not re.search(r"@llvm\.usub\.sat\.i64\(i64 %\S+, i64 [1-9]\d*\)", "\n".join(code.blocks[count])):
        out.append("I4: no turn stays with the loop")
    return out


def function(text, name):
    return re.search(rf"^define [^\n]*@{name}\(.*?^}}$", text, re.M | re.S)[0]


class Invariants(unittest.TestCase):
    def test_every_loop(self):
        for lanes in LANES:
            now = built(lanes)[0]
            for name in every():
                with self.subTest(name, lanes=lanes):
                    self.assertEqual(broken(function(now, name)), [])
                    self.assertEqual("evis.ask" in function(now, name), name in STOPS or name == "told")

    def test_the_check_sees_something(self):
        """Code that breaks one rule each"""
        text = function(built(16)[0], "push")
        code = Code(text)
        ask, act = "\n".join("  " + x for x in code.blocks["evis.ask"]), code.blocks["evis.act"]
        store, load = next(x for x in act if x.startswith("store")), "%zz = load i8, ptr %a, align 1"
        kept = next(p for p, _ in code.phis("evis.fast") if "kept" in p)
        later = next(v for b, v in dict(code.phis("evis.fast"))[kept].items() if b != "evis.enter")
        first = ask.splitlines()[0]
        for rule, old, new in (("I1", first, f"  {store}\n{first}"), ("I1", first, f"  {load}\n{first}"), ("I1", ",~{memory}", ""), ("I2", f"[ {kept}, %evis.leave ]", f"[ {later}, %evis.leave ]"),
                               ("I3", next("  " + x for x in code.blocks["evis.count"] if " = freeze " in x), "  %zz = load i64, ptr %a, align 1"), ("I4", "@llvm.umin.i64(i64 72057594037927936,", "@llvm.umin.i64(i64 -1,"), ("I4", "@llvm.usub.sat.i64(", "@llvm.uadd.sat.i64(")):
            with self.subTest(rule, old=old):
                self.assertIn(old, text)
                self.assertIn(rule, {x[:2] for x in broken(text.replace(old, new))})

    def test_long_steps(self):
        """Steps of more than 64 bytes: at most 2^50 turns"""
        text = module(loop("far", "a n out", [], "  %j = mul nuw i64 %i, 128\n" + get(at="%j") + put("%x", at="%i"), back="loop"), loop("near", "a n out", [], "  %j = mul nuw i64 %i, 64\n" + get(at="%j") + put("%x", at="%i"), back="loop"))
        d, survey, _, _ = look("far", text)
        now, log, _ = applied(d, entries(survey, 8))
        self.assertEqual({x[0] for x in log.values()}, {"lowered"}, (log, refused(survey)))
        for name, most in (("far", 1 << 50), ("near", 1 << 56)):
            self.assertEqual(broken(function(now, name)), [])
            self.assertIn(f"@llvm.umin.i64(i64 {most},", function(now, name))


# -- rustc ------------------------------------------------------------------------------------------------------------------------------------------------------

PROGRAM = r"""
use std::panic::{catch_unwind, AssertUnwindSafe};
struct Seen(&'static str);
impl Drop for Seen { fn drop(&mut self) { println!("dropped {}", self.0); } }
#[inline(never)] fn fits(x: u8, k: u8) -> bool { x ^ k < 100 }
#[inline(never)] pub fn push_new(s: &[u32], t: u32) -> Vec<u32> { let mut v = Vec::new(); for &x in s { if x < t { v.push(x); } } v }
#[inline(never)] pub fn push_cap(s: &[u16], t: u16) -> Vec<u16> { let mut v = Vec::with_capacity(s.len()); for &x in s { if x < t { v.push(x); } } v }
#[inline(never)] pub fn push_mut(s: &[u8], v: &mut Vec<u8>, t: u8) { for &x in s { if x < t { v.push(x); } } }
#[inline(never)] pub fn push_all(s: &[u8], v: &mut Vec<u8>, t: u8) { for &x in s { v.push(x ^ t); } }
#[inline(never)] pub fn push_checked(s: &[u8], t: u8) -> Vec<u8> { let _seen = Seen("push_checked"); let mut v = Vec::new(); for &x in s { assert!(x != 255, "bad byte"); if x < t { v.push(x); } } v }
#[inline(never)] pub fn push_fits(s: &[u8], k: u8) -> Vec<u8> { let mut v = Vec::new(); for &x in s { if fits(x, k) { v.push(x); } } v }
#[inline(never)] pub fn sum_checked(s: &[u8], most: u8) -> u32 { let _seen = Seen("sum_checked"); let mut sum = 0u32; for (i, &x) in s.iter().enumerate() { if x > most { panic!("too much: {x} at {i}, {sum} before"); } sum = sum.wrapping_add(x as u32); } sum }
#[inline(never)] pub fn sum_kept(s: &[u8], v: &mut Vec<u8>, t: u8) -> u32 { let mut sum = 0u32; for &x in s { if x < t { v.push(x); sum = sum.wrapping_add(x as u32); } } sum }
#[inline(never)] pub fn to_slice(s: &[u32], q: &mut [u32], t: u32) -> usize { let mut k = 0; for &x in s { if x < t { q[k] = x; k += 1; } } k }
#[inline(never)] pub fn until(s: &[u8], q: &mut [u8]) -> usize { let n = s.len().min(q.len()); let mut i = 0; while i < n && s[i] != 0 { q[i] = s[i].to_ascii_uppercase(); i += 1; } i }
#[inline(never)] pub fn zeros(s: &[u32]) -> u32 { let mut n = 0u32; for &x in s { n += x.leading_zeros(); } n }
#[inline(never)] pub fn swap_checked(s: &[u16], q: &mut [u16]) -> usize { let _seen = Seen("swap_checked"); for (i, (&x, to)) in s.iter().zip(q.iter_mut()).enumerate() { let y = x.swap_bytes(); assert!(y != 255, "bad half at {i}: {x}"); *to = y.reverse_bits(); } s.len() }
#[inline(never)] pub fn sum_fits(s: &[u8], k: u8) -> u32 { let mut sum = 0u32; for &x in s { if fits(x, k) { sum = sum.wrapping_add(x as u32); } } sum }
extern "C" { fn mmap(at: *mut u8, size: usize, may: i32, how: i32, file: i32, from: i64) -> *mut u8; fn mprotect(at: *mut u8, size: usize, may: i32) -> i32; }
// a copy that ends in front of a page that nobody may touch
#[inline(never)] fn guarded<T: Copy>(v: &[T]) -> &'static mut [T] {
    unsafe {
        let size = std::mem::size_of_val(v);
        let room = (size + 4095) / 4096 * 4096;
        let at = mmap(std::ptr::null_mut(), room + 4096, 3, 0x22, -1, 0);
        assert!(at as isize != -1 && mprotect(at.add(room), 4096, 0) == 0);
        let to = at.add(room - size) as *mut T;
        std::ptr::copy_nonoverlapping(v.as_ptr(), to, v.len());
        std::slice::from_raw_parts_mut(to, v.len())
    }
}
fn say(name: &str, n: usize, k: usize, f: impl FnOnce() -> String) {
    let what = match catch_unwind(AssertUnwindSafe(f)) { Ok(x) => x, Err(e) => format!("PANIC {}", e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|x| x.to_string())).unwrap_or("?".into())) };
    println!("{name} {n} {k}: {what}");
}
fn main() {
    std::panic::set_hook(Box::new(|x| println!("{x}"))); // the message and the line
    for n in [0usize, 1, 7, 16, 40, 65, 200, 3000] {
        for (j, k) in [0usize, 1, 15, 16, 17, 33, 64, 150, 2999, usize::MAX].into_iter().enumerate() {
            let some: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2654435761) >> 8 & 0xff).map(|x| x.min(254).max(1)).collect();
            let bytes = guarded(&some.iter().map(|&x| x as u8).collect::<Vec<u8>>());
            let half = guarded(&some.iter().map(|&x| x as u16 * 256).collect::<Vec<u16>>());
            let some = guarded(&some);
            let t = [128u32, 10, 250, 0, 256][j % 5];
            say("push_new", n, k, || { let v = push_new(&some, t); format!("{v:?} {}", v.capacity()) });
            say("push_cap", n, k, || { let v = push_cap(&half, (t * 256).min(65535) as u16); format!("{v:?} {}", v.capacity()) });
            say("push_mut", n, k, || { let mut v = vec![9u8; j]; push_mut(&bytes, &mut v, t.min(255) as u8); push_mut(&bytes, &mut v, 99); format!("{v:?} {}", v.capacity()) });
            say("push_all", n, k, || { let mut v = vec![9u8; j]; push_all(&bytes, &mut v, t.min(255) as u8); format!("{v:?} {}", v.capacity()) });
            say("push_fits", n, k, || { let v = push_fits(&bytes, t as u8); format!("{v:?} {}", v.capacity()) });
            say("sum_kept", n, k, || { let mut v = Vec::new(); let s = sum_kept(&bytes, &mut v, t.min(255) as u8); format!("{s} {v:?} {}", v.capacity()) });
            say("to_slice", n, k, || { let q = guarded(&vec![7u32; k.min(n)]); let r = catch_unwind(AssertUnwindSafe(|| to_slice(&some, q, t))); format!("{:?} {q:?}", r.ok()) });
            say("zeros", n, k, || format!("{}", zeros(&some)));
            say("sum_fits", n, k, || format!("{}", sum_fits(&bytes, t as u8)));
            if k < n { bytes[k] = 255; half[k] = 0xFF00; }
            say("swap_checked", n, k, || { let q = guarded(&vec![7u16; n]); let r = catch_unwind(AssertUnwindSafe(|| swap_checked(&half, q))); format!("{:?} {q:?}", r.ok()) });
            say("push_checked", n, k, || format!("{:?}", push_checked(&bytes, t.min(255) as u8)));
            say("sum_checked", n, k, || format!("{}", sum_checked(&bytes, 254)));
            if k < n { bytes[k] = 0; }
            say("until", n, k, || { let q = guarded(&vec![7u8; n]); let i = until(&bytes, q); format!("{i} {q:?}") });
        }
    }
}
"""


RUST = {"push_new", "push_cap", "push_mut", "push_all", "push_checked", "push_fits", "sum_checked", "sum_kept", "to_slice", "until", "zeros", "swap_checked", "sum_fits"}


def short(f):
    """The last part of a mangled name"""
    return re.sub(r".*?(\d+)([a-z_]+)$", lambda m: m[2][:int(m[1])], f)


@once
def rust():
    """(a folder, how rustc is called, what the program says without Engine A). In the folder are s: the survey, and c: the contracts of all loops, both from one call of rustc"""
    d = fresh("rust")
    (d / "in.rs").write_text(PROGRAM)
    (d / "s").mkdir(), (d / "c").mkdir()
    command = ["rustc", "--edition=2021", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ccodegen-units=1", "--cap-lints=allow", d / "in.rs", "-o"]
    T.run([*command, d / "plain"])
    T.run([*command, d / "x", f"-Zllvm-plugins={evis()}"], {"EVIS_SURVEY": d / "s", "EVIS_SURVEY_ENGINES": "vec", "EVIS_CONTRACT_OUT": d / "c", **CONTRACTS})
    return d, command, T.run([d / "plain"]).stdout


CONTRACTS = {"EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks"}  # as in a build


def rust_with(test, name, plan, want):
    """The program with this plan: these functions are lowered, and it says the same as before"""
    d, command, text = rust()
    T.run([*command, d / name, f"-Zllvm-plugins={evis()}"], {"EVIS_PLAN": plan, "EVIS_LOG": d / f"{name}.log"})
    log = [json.loads(x) for x in (d / f"{name}.log").read_text().splitlines()]
    test.assertEqual(sorted((short(x["function"]), x["action"], x["why"]) for x in log), sorted((x, "lowered", "") for x in want))
    apart = [(x[:500], y[:500]) for x, y in itertools.zip_longest(text.splitlines(), T.run([d / name]).stdout.splitlines(), fillvalue="") if x != y]
    test.assertEqual(apart[:3], [], f"{name}: the program says something else")


class Rust(unittest.TestCase):
    """rustc with libevis.so: the way `Vec` is written, real panics, and what is dropped on the way out"""

    def test_program(self):
        d, _, text = rust()
        survey = [json.loads(f.read_text()) for f in sorted((d / "s/vec/walker").glob("*.json"))]
        named = {short(f): x for f, x in loops_of(survey).items()}
        self.assertLessEqual(RUST, set(named), refused(survey))
        self.assertEqual({k for k in RUST if named[k]["again"]}, RUST - {"until", "zeros", "sum_fits", "swap_checked"})
        turn = lambda k: json.loads(next(m["turns"] for m in survey if named[k]["turn"] in m["turns"])[named[k]["turn"]]["text"])  # noqa: E731
        self.assertEqual({k: (len(turn(k)["cursors"]), len(turn(k)["folds"]), bool(turn(k)["stop"])) for k in ("push_checked", "sum_checked", "sum_kept", "push_all", "swap_checked", "sum_fits")},
                         {"push_checked": (1, 0, True), "sum_checked": (0, 1, True), "sum_kept": (1, 1, False), "push_all": (0, 0, False), "swap_checked": (0, 0, True), "sum_fits": (0, 1, False)})
        for lanes in LANES:
            lines = [x for x in entries(survey, lanes) if short(x["function"]) in RUST]
            plan_schema.write_plan(d / f"plan{lanes}.json", plan_schema.build_plan({"stage2_lowering": lines}, kernels.evis_digest(), "0" * 64))
            rust_with(self, f"fast{lanes}", d / f"plan{lanes}.json", RUST)
        for x in ("bad byte", "too much: 255 at 150, ", "index out of bounds: the len is 33 but the index is 33", "bad half at 64: 65280"):
            self.assertIn(x, text)
        self.assertGreater(text.count("PANIC"), 50)
        self.assertEqual([text.count(f"dropped {x}") for x in ("push_checked", "sum_checked", "swap_checked")], [80] * 3)


# -- the whole way ----------------------------------------------------------------------------------------------------------------------------------------------

LEFT = {  # what the planner does not take, and why. All others it has to prove
    "one_of_two": "a turn writes something else", "retain8": "a filter in place", "retain32": "a filter in place", "looked_up": "not cheaper",
    **dict.fromkeys(("zeros", "chosen_sum", "more_folds", "every_other"), "LLVM vectorizes this loop itself")}
SIX = {  # what Wave H2.1 is about -> (loops in IR, functions in Rust)
    "a cold way out x a filter": (("push", "push16", "push32", "grown"), ("push_new", "push_cap", "push_mut", "push_checked")), "a cold way out x a sum": (("checked_sum", "sum_of_some", "four_folds"), ("sum_checked",)),
    "a filter x a sum": (("kept_sum",), ("sum_kept",)), "bits x a cold way out, a call x a sum": (("swapped", "called_sum"), ("swap_checked", "sum_fits")),
    "a slot for one turn x a cold way out": (("slot_ask", "all_of_it"), ("sum_checked",)), "a call that only an unusual turn makes": (("told", "grown"), ("push_new", "push_mut"))}


PLANNER = """import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
contracts, survey, out = map(Path, sys.argv[2:])
from evis_opt import _context
from pare_opt_x86_ext import kernels, machine, planner, walker_planner
machine.OUT = out / "kept"  # an empty folder, here and in each of the processes that prove: what this worktree has proved before is not looked at
stages, each = iter(("turn", "proofs")), planner.each


def one_stage(*all_):  # the answers to each of the two stages, first all turns and then all other proofs, go to a cache of their own
    with _context.environment(EVIS_PROOF_CACHE=str(out / next(stages))):
        return each(*all_)


if __name__ == "__main__":
    planner.each = one_stage
    with _context.environment(EVIS_FRESH_PROOFS="1"):
        ctx = _context.load(contracts)
        candidates, evidence, rows = walker_planner.make(contracts, survey / "vec", summaries=ctx.summaries, blackboards=ctx.blackboards)
    walker_planner.write_plan(out / "plan.json", candidates, kernels.evis_digest())
    (out / "said.json").write_text(json.dumps([[{"function": c.function, "params": c.params, "proof": evidence[c.proof_id]} for c in candidates], rows]))
"""


def planned(name, contracts, survey):
    """({function: what the real planner says about it}, a row for each loop, {"turn", "proofs"}: [(what Bitwuzla said, what Z3 said, ms, ms)] for every question, its plan)"""
    d = fresh(name)
    (d / "plan.py").write_text(PLANNER)
    T.run([sys.executable, "-B", d / "plan.py", TOOLS, contracts, survey, d])
    candidates, rows = json.loads((d / "said.json").read_text())
    said = {}
    for stage in ("turn", "proofs"):
        (file,) = (d / stage).rglob(smt_cache.FILE)
        with contextlib.closing(sqlite3.connect(file)) as db:
            said[stage] = db.execute("SELECT bz_res, z3_res, bz_ms, z3_ms FROM smt").fetchall()
    return {c["function"]: c for c in candidates}, rows, said, d / "plan.json"


class Proved(unittest.TestCase):
    """Nothing here is made up: the plugin says what a loop is, Layer 1 what it does, `walker_planner` proves with Bitwuzla and Z3 that the blocks do that, and the plugin lowers its plan"""

    def every_proof(self, survey, taken, rows, said):
        """Each loop that is planned has all of the eleven obligations behind it, and both solvers have answered each question, now"""
        # The proof of a turn also asks which way a branch goes, and there `sat` says that data decides. What it claims has to be `unsat`, or there is no candidate. All other proofs only claim.
        self.assertEqual({x[:2] for x in said["proofs"]}, {("unsat", "unsat")})
        self.assertLessEqual({x[:2] for x in said["turn"]}, {("unsat", "unsat"), ("sat", "sat")})
        self.assertTrue(all(a > 0 and b > 0 for x in said.values() for got, _, a, b in x if got == "unsat"))  # each of them has worked on it
        for name, c in taken.items():
            e, params = c["proof"], c["params"]
            t = walker_turn.Turn(next(m["turns"] for m in survey if e["turn"] in m["turns"])[e["turn"]]["text"])
            with self.subTest(name):
                want = {"block", "entrance", "done", "frozen"}  # block: early, rollback, seen. `undefined` is part of the proof of the turn
                want |= {k for k, x in (("fold", t.folds), ("compact", t.cursors), ("page", t.d["stop"]), ("order", [x for x in t.d["outs"] if "cursor" not in x])) if x}
                self.assertEqual({p["name"].split()[0] for p in e["proofs"]}, want)
                self.assertTrue(all(p["proved"] is True and p["why"] == "" for p in e["proofs"]), e["proofs"])
                self.assertEqual({p["name"].split()[0] for p in e["proofs"] if not p["queries"]}, {"frozen"})  # this one is about the text of the block
                self.assertGreater(e["turn_proof"]["goals"], 0)
                self.assertGreaterEqual(params["min"], max(16, 2 * params["lanes"] + 1))
                if t.cursors and not t.d["stop"] and not params["again"]:
                    self.assertGreaterEqual(params["min"], 64)  # `Backoff` looks at so many turns first
        print(f"\n  {len(taken)} of {len(rows)} loops proved, with {len(said['turn'])} different questions about turns and {len(said['proofs'])} others to both solvers", file=sys.stderr)
        self.assertGreater(len(said["proofs"]), 1000)

    def test_loops(self):
        """Loops in IR, and memory with a page behind it that nobody may touch"""
        d, survey, _, _ = look("proved", text := module(*every().values()))
        (d / "c").mkdir()
        T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-contract", "-disable-output", d / "in.ll", env={"EVIS_CONTRACT_OUT": d / "c", **CONTRACTS})
        taken, rows, said, plan = planned("proved_loops", d / "c", d / "survey")
        self.every_proof(survey, taken, rows, said)
        self.assertEqual({r["function"]: r["why"] for r in rows}, {**dict.fromkeys(every(), ""), **LEFT})
        self.assertEqual(set(taken), set(every()) - set(LEFT))
        for what, (names, _) in SIX.items():
            self.assertLessEqual(set(names), set(taken), what)
        T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-lower,verify", "-S", d / "in.ll", "-o", d / "proved.ll", env={"EVIS_PLAN": plan, "EVIS_LOG": d / "proved.log"})
        self.assertEqual({k: v[0][1:] for k, v in T.log(d / "proved.log").items()}, dict.fromkeys(taken, ("lowered", "")))
        ran = compared(self, sorted(taken), library(d, "plain", text), library(d, "fast", counted((d / "proved.ll").read_text())), random.Random(21), (*range(1, 70, 6), 63, 64, 65, 80, 100, 130, 257, 500, 777, 1000, 1000, 4096))
        for name, (blocks, leaves) in ran.items():
            with self.subTest(name):
                self.assertGreater(blocks["evis.fast"], 50)
                if name in STOPS:
                    self.assertTrue(blocks["evis.leave"] > 0 and leaves > 10, (blocks, leaves))

    def test_rust(self):
        """rustc: real panics with their messages, unwinding, what is dropped, and slices that end in front of such a page"""
        d, _, _ = rust()
        survey = [json.loads(f.read_text()) for f in sorted((d / "s/vec/walker").glob("*.json"))]
        taken, rows, said, plan = planned("proved_rust", d / "c", d / "s")
        self.every_proof(survey, taken, rows, said)
        self.assertEqual({short(r["function"]): r["why"] for r in rows if short(r["function"]) in RUST}, {**dict.fromkeys(RUST, ""), "zeros": LEFT["zeros"]})
        self.assertEqual({short(f) for f in taken}, RUST - {"zeros"})
        for what, (_, names) in SIX.items():
            self.assertLessEqual(set(names), {short(f) for f in taken}, what)
        rust_with(self, "proved", plan, RUST - {"zeros"})


# -- the blocks that a prover gets ----------------------------------------------------------------------------------------------------------------------------------

class Numbers(reader.Turn):
    """The text of a turn, calculated with plain numbers"""

    def __init__(self, text, given, rng):
        super().__init__(text)
        self.on, self.tables_ = reader.OnNumbers(), {x["load"]: (k, x) for k, x in enumerate(self.d["looks"])}
        self.known = {j: (given.get(j, rng.getrandbits(n["w"])) & (1 << n["w"]) - 1, n["w"]) for j, n in enumerate(self.nodes) if n["op"] in ("sym", "init", "kept")}
        self.streams_, self.tables_at, self.memo = [], [], {}

    def at(self, node, t):
        """A node at turn t. `streams_` are functions: (offset, bytes) -> number"""
        memo = self.memo.setdefault(t, {})

        def leaf(j, n):
            if j in self.known:
                return self.known[j]
            if n["op"] == "turn":
                return t & (1 << n["w"]) - 1, n["w"]
            if n["op"] == "load":
                size = n["w"] // 8
                if j in self.tables_:
                    k, x = self.tables_[j]
                    at = self.value(self.on, x["index"], leaf, memo)[0] * x["scale"]
                    return int.from_bytes(self.tables_at[k][at:at + size], "little"), n["w"]
                kind, k, off = self.place(j)
                assert kind == "stream", kind
                return self.streams_[k](off + t * self.streams[k]["stride"], size), n["w"]
            return None
        return self.value(self.on, node, leaf, memo)

    def combined(self, op, a, b):
        on = self.on
        if op == "fadd_reassoc":
            return on.ieee("fadd", a[1], [a, b])
        if op in ("umin", "umax", "smin", "smax"):
            return self.compute(on, {"op": op, "w": a[1], "c": []}, [a, b])
        return {"add": on.add, "xor": on.xor, "or": on.or_, "and": on.and_}[op](a, b)

    def holds(self, guard, t):
        """Does turn t of a loop that begins at turn 0 find that this is so?"""
        v = self.at(guard["node"], t)
        if guard["kind"] == "fact":
            return bool(v[0]) == guard["is"]
        (a, w), (b, _) = self.at(guard["node"], 0), self.at(guard["node"], 1)  # begins at a and moves by b - a, without wrapping around
        read = reader.signed if guard["kind"] == "signed" else lambda x, _: x
        return read(*v) == read(a, w) + t * reader.signed(b - a & (1 << w) - 1, w)


@once
def samples():
    """The blocks of all loops as functions: [(loop, its text, its nodes with names, {lanes: what the survey says about the block or why there is none})], and the library"""
    d, survey, lls, _ = look("samples", module(*every().values()))
    (m,), (ll,) = survey, lls
    out = [(name, m["turns"][x["turn"]]["text"], x["about"]["nodes"], dict(zip((4, 8, 16, 32), m["turns"][x["turn"]]["blocks"]))) for name, x in loops_of(survey).items()]
    return out, dynout.library(d, "blocks", ll.read_text())


def distinct(d):
    """The masks of the cursors, each once, in their order"""
    return list(dict.fromkeys(x["mask"] for x in d["cursors"]))


def whole32(n):
    return (n + 31) // 32 * 32


class Blocks(unittest.TestCase):
    def given(self, name, nodes, rng, **more):
        """node -> number for the arguments whose value matters"""
        known = {"k": K, "k16": K, "k32": K, "most": MOST, "other": 77, "n": 1 << 20, **more}
        names = ARGUMENTS[name]
        return {j: known[names[n["of"]["arg"]]] for j, n in enumerate(nodes) if n["op"] == "sym" and "arg" in n["of"] and names[n["of"]["arg"]] in known}

    def one(self, lib, areas, name, text, nodes, block, rng, stop):
        """One call of a block, with a page that nobody may touch behind the last byte of each area. Returns if a turn has left"""
        W = block["lanes"]
        t = Numbers(text, self.given(name, nodes, rng), rng)
        d, first = t.d, rng.choice((0, 1, rng.randrange(1000), (1 << 32) - 5))
        kinds = kinds_of(W, rng.choice((0, 20, 50, 80, 100)), stop, rng)
        masks = distinct(d)
        lines, folds = [x for x in d["outs"] if "cursor" in x], [(x, t.nodes[x["node"]]["w"] // 8) for x in d["folds"]]
        kept = [rng.randrange(50) for _ in masks]
        # what the streams hold. Byte 0 of stream k at the first of these turns has the offset 0 here
        spans = []  # [low, high) of what W turns touch
        for k, x in enumerate(d["streams"]):
            far = (W - 1) * x["stride"]
            spans.append((x["lo"] + min(far, 0), x["hi"] + max(far, 0)))
        held = [bytearray(rng.randbytes(b - a)) for a, b in spans]
        held[0][:] = (b"".join(element(name, kind, rng).to_bytes(READS.get(name, 1), "little") + (rng.randbytes(1) if name == "every_other" else b"") for kind in kinds) + rng.randbytes(8))[:len(held[0])]
        for k, x in enumerate(d["streams"]):
            t.streams_.append(lambda off, size, k=k, x=x: int.from_bytes(held[k][off - first * x["stride"] - spans[k][0]:][:size], "little"))
        t.tables_at = [rng.randbytes(256) for _ in d["looks"]]

        leaves = any(not t.holds(g, first + i) for g in d["stop"] for i in range(W))
        count = [sum(t.at(m, first + i)[0] for i in range(W)) for m in masks]
        # memory: each stream ends in front of the page. Where a cursor writes the block says only what and which turns: `compactEight` is for `test_units`
        at, wants = {}, {}
        for k, x in enumerate(d["streams"]):
            if k not in {y["stream"] for y in lines}:
                at[f"stream{k}"] = areas[k].put(bytes(held[k])) - spans[k][0]
                wants[k] = bytearray(areas[k].all())
        for i in range(W) if not leaves else ():
            for x in d["outs"]:
                if "cursor" not in x:
                    for off, node in x["elements"]:
                        k, v = x["stream"], t.at(node, first + i)
                        to = at[f"stream{k}"] + off + i * d["streams"][k]["stride"] - areas[k].at
                        wants[k][to:to + v[1] // 8] = v[0].to_bytes(v[1] // 8, "little")
        lanes, size = [], 0  # of each sum: where it begins, and what it is afterwards
        for x, b in folds:
            now = [bytes(ctypes.c_float(rng.randrange(1000))) if x["op"] == "fadd_reassoc" else rng.randbytes(b) for _ in range(W)]
            then = [t.combined(x["op"], (int.from_bytes(v, "little"), 8 * b), t.at(x["node"], first + i))[0].to_bytes(b, "little") if not leaves and (x["mask"] is None or t.at(x["mask"], first + i)[0]) else v for i, v in enumerate(now)]
            lanes.append((size, b"".join(now), b"".join(then)))
            size += whole32(W * b)
        given = bytearray(rng.randbytes(size))
        for a, now, _ in lanes:
            given[a:a + len(now)] = now
        values = [b"".join(t.at(x["elements"][0][1], first + i)[0].to_bytes(t.nodes[x["elements"][0][1]]["w"] // 8, "little") for i in range(W)) for x in lines]
        words = [sum(t.at(m, first + i)[0] << i for i in range(W)) for m in masks]
        untouched = b"\x5a" * 512
        buffers = {"numbers": b"".join((first if j == -1 else t.at(j, first)[0]).to_bytes(8, "little") for j in block["numbers"]) or bytes(8), "acc_in": bytes(given), "kept_in": b"".join(x.to_bytes(8, "little") for x in kept),
                   **{x: untouched for x in ("acc_out", "kept_out", "vals", "masks")}, **{f"table{k}": x for k, x in enumerate(t.tables_at)}}
        there = {x: ctypes.create_string_buffer(v, len(v) or 1) for x, v in buffers.items()}
        self.assertLessEqual(max(size, sum(whole32(len(v)) for v in values)), len(untouched))
        self.assertEqual(block["args"], ["numbers", *(["acc_in", "acc_out"] if folds else []), *(["kept_in", "kept_out"] if masks else []), *(["vals"] if lines else []), *(["masks"] if masks else []), *at, *(f"table{k}" for k in range(len(t.tables_at)))])
        f = getattr(lib, block["name"])
        f.restype, f.argtypes = ctypes.c_int32, [ctypes.c_void_p] * len(block["args"])
        code = f(*[at[x] if x in at else ctypes.addressof(there[x]) for x in block["args"]])

        self.assertEqual(code, int(leaves))
        for k, x in wants.items():
            self.assertTrue(areas[k].all() == x, f"stream {k}")
        for a, _, then in lanes:
            self.assertEqual(there["acc_out"].raw[a:a + len(then)], then)
        if masks:
            self.assertEqual(there["kept_out"].raw, (b"".join(x.to_bytes(8, "little") for x in (kept if leaves else [a + b for a, b in zip(kept, count)])) + untouched)[:512])
        self.assertEqual(there["masks"].raw, (b"".join(x.to_bytes(8, "little") for x in words if not leaves) + untouched)[:512])
        for k, v in enumerate(values):
            a = sum(whole32(len(x)) for x in values[:k])
            self.assertEqual(there["vals"].raw[a:a + len(v)], untouched[:len(v)] if leaves else v, f"vals {k}")
        return leaves

    def test_blocks(self):
        """Results, sums, how much was kept, and every byte of memory. A block that a turn leaves has changed nothing"""
        known, lib = samples()
        areas, ran = [Arena(1) for _ in range(4)], collections.Counter()
        for name, text, nodes, blocks in known:
            rng = random.Random(name)
            for W, block in blocks.items():
                if isinstance(block, str):
                    self.assertEqual((W, block), (4, "a filter with fewer than eight lanes"))
                    continue
                stops = [(), (), (), (0,), (W - 1,), (rng.randrange(W),)] if json.loads(text)["stop"] else [()] * 3
                with self.subTest(name, lanes=W):
                    left = [self.one(lib, areas, name, text, nodes, block, rng, stop) for stop in stops * 8]
                    self.assertEqual(sorted(set(left)), [False, True] if json.loads(text)["stop"] else [False])
                    ran[W] += len(left)
        self.assertGreater(min(ran[W] for W in (8, 16, 32)), 700)

    def test_sums(self):
        """All lanes of a sum and what it began with, in one number"""
        known, lib = samples()
        ran = 0
        for name, text, _, blocks in known:
            rng, t = random.Random(name), Numbers(text, {}, random.Random(name))
            folds = [(x["op"], t.nodes[x["node"]]["w"]) for x in t.d["folds"]]
            for W, block in blocks.items():
                if isinstance(block, str) or not folds:
                    self.assertTrue(isinstance(block, str) or block["fold"] is None, name)
                    continue
                f = getattr(lib, block["fold"])
                f.restype, f.argtypes = None, [ctypes.c_void_p] * 3
                for _ in range(20):
                    given, first, want = b"", b"", []
                    for op, w in folds:
                        bits = lambda: int.from_bytes(bytes(ctypes.c_float(rng.randrange(1000))), "little") if op == "fadd_reassoc" else rng.getrandbits(w)  # noqa: B023, E731
                        now, all_ = [bits() for _ in range(W)], bits()
                        given += (b"".join(x.to_bytes(w // 8, "little") for x in now) + bytes(32))[:whole32(W * w // 8)]
                        first += all_.to_bytes(8, "little")
                        want.append(functools.reduce(lambda x, y: t.combined(op, (x, w), (y, w))[0], now, all_))  # noqa: B023
                    out = (ctypes.c_uint64 * len(folds))()
                    f(ctypes.create_string_buffer(given, len(given)), ctypes.create_string_buffer(first, len(first)), out)
                    self.assertEqual([x & (1 << w) - 1 for x, (_, w) in zip(out, folds)], want, (name, W))
                    ran += 1
        self.assertGreater(ran, 500)

    def test_units(self):
        """Eight elements next to each other, for all 256 masks. Up to eight elements from `out` on may be anything, and nothing else changes"""
        known, lib = samples()
        names, area, rng = {x for *_, blocks in known for b in blocks.values() if not isinstance(b, str) for x in b["units"]}, Arena(1), random.Random(5)
        self.assertEqual({tuple(x.split("_")[3:5]) for x in names}, {(str(e), str(half)) for e in (1, 2, 4) for half in range(4)})
        for name in names:
            size, half = map(int, name.split("_")[3:5])
            f = getattr(lib, name)
            f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
            for mask in range(256):
                values, bits = rng.randbytes(32 * 4), rng.getrandbits(32) & ~(255 << 8 * half) | mask << 8 * half
                want = b"".join(values[size * i:][:size] for i in range(8 * half, 8 * half + 8) if bits >> i & 1)
                out = area.put(bytes(8 * size))
                before = area.all()[:out - area.at]
                self.assertEqual(f(ctypes.create_string_buffer(values, len(values)), out, bits), mask.bit_count(), (name, mask))
                self.assertEqual(ctypes.string_at(out, len(want)), want, (name, mask))
                self.assertTrue(area.all()[:out - area.at] == before, (name, mask))

    def test_ends(self):
        """What the loop goes on with in each phi and each number in memory, after so many turns, against the text"""
        known, lib = samples()
        ran = collections.Counter()
        for name, text, nodes, blocks in known:
            rng, d = random.Random(name), json.loads(text)
            for block in (b for b in blocks.values() if not isinstance(b, str)):
                rows = {(what, x[what]): x for x in block["done"] for what in ("phi", "cell") if what in x}
                self.assertEqual(set(rows), {("phi", x["phi"]) for x in d["slots"] + d["cursors"] if "phi" in x} | {("cell", i) for i in range(len(d["kept"]))}, name)
                for turns in (1, 7, 64, 1000, (1 << 40) + 3):
                    t = Numbers(text, self.given(name, nodes, rng), rng)
                    first, kept = [rng.getrandbits(64) for _ in d["cursors"]], [rng.randrange(turns + 1) for _ in distinct(d)]
                    t.known.update({j: (kept[int(n["c"][0])], 64) for j, n in enumerate(t.nodes) if n["op"] == "kept"})
                    want = {("phi", x["phi"]): t.at(x["form"], turns) for x in d["slots"] if "phi" in x}
                    want |= {("phi", x["phi"]): (first[c] + x["unit"] * kept[distinct(d).index(x["mask"])] & (1 << 64) - 1, 64) for c, x in enumerate(d["cursors"]) if "phi" in x}
                    want |= {("cell", i): t.at(x["now"], turns - 1) for i, x in enumerate(d["kept"])}
                    for key, x in rows.items():
                        f = getattr(lib, x["name"])
                        f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_void_p]
                        given = [turns if n == -1 else first[n["first"]] if isinstance(n, dict) and "first" in n else kept[n["kept"]] if isinstance(n, dict) else t.known[n][0] for n in x["numbers"]]
                        self.assertEqual(f((ctypes.c_uint64 * max(1, len(given)))(*given)) & (1 << want[key][1]) - 1, want[key][0], (name, key, turns))
                        ran[key[0]] += 1
        self.assertTrue(ran["phi"] > 500 and ran["cell"] >= 15, ran)  # one loop has a length in memory

    def test_entrances(self):
        """How many turns the fast loop gets, and where areas may lie, against counting them one by one"""
        known, lib = samples()
        entered = collections.Counter()
        for name, text, nodes, blocks in known:
            rng, d = random.Random(name), json.loads(text)
            for W in (8, 16):
                block = blocks[W]
                f = getattr(lib, block["enter"]["name"])
                f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_void_p]
                for _ in range(250):
                    base = 1 << 32
                    spots = {x: base + rng.choice((1, 1, 4)) * rng.randrange(-300, 300) + (i * rng.choice((0, 1000, 1000)) if x != "table" else 9000 * rng.randrange(2)) for i, x in enumerate(("a", "b", "out", "high", "table"))}
                    n = rng.randrange(120)
                    given = self.given(name, nodes, rng, **{**spots, "n": n, "len": rng.randrange(9), "n1": rng.randrange(9), "cap": rng.randrange(150)})
                    for j, x in enumerate(nodes):
                        if x["op"] == "sym" and j not in given:
                            given[j] = base + 5000 if "at" in x["of"] else rng.randrange(n + 1)  # a slot, or the turn at which it comes back
                        if x["op"] == "init":
                            given[j] = rng.randrange(150) if x["a"][0] == min(y["a"][0] for y in nodes if y["op"] == "init") else spots["out"]
                    t = Numbers(text, given, rng)
                    turns = 0
                    while turns < 1000 and all(t.holds(g, turns) for g in d["count"]):
                        turns += 1
                    turns = max(0, turns - d["lookahead"] - 1)
                    want = turns if turns >= W and all(t.holds(g, 0) for g in d["once"]) else 0
                    if want:
                        spans = []
                        for x in d["streams"]:
                            root, far = t.at(x["root"], 0)[0], (turns - 1) * x["stride"]
                            spans.append((root + x["lo"] + min(0, far), root + x["hi"] + max(0, far)))
                        spans += [(t.at(x["root"], 0)[0] + x["lo"], t.at(x["root"], 0)[0] + x["hi"]) for x in d["blocks"] + d["scratch"]]
                        apart = lambda x, y: x[1] <= y[0] or y[1] <= x[0]  # noqa: E731
                        if not all(apart(spans[a], spans[b]) for a, b, ask in d["apart"] if ask):
                            want = 0
                        for x in d["cursors"]:
                            if x["in_place"]:  # what it writes may begin at what it reads, or in front of it
                                (read, _), (write, _) = spans[0], spans[next(o["stream"] for o in d["outs"])]
                                if not (apart(spans[0], spans[next(o["stream"] for o in d["outs"])]) or write <= read):
                                    want = 0
                        for a, b, ask in d["beside"]:
                            y = d["looks"][a]
                            root = t.at(y["root"], 0)[0]
                            if ask and not apart((root, root + t.at(y["bound"], 0)[0] * y["scale"] + y["bytes"]), spans[b]):
                                want = 0
                    numbers = (ctypes.c_uint64 * len(block["enter"]["numbers"]))(*[t.known[j][0] for j in block["enter"]["numbers"]])
                    self.assertEqual(f(ctypes.addressof(numbers)), want, (name, W, given, turns))
                    entered[name] += want > 0
        self.assertEqual(set(entered), set(every()))
        self.assertGreater(min(entered.values()), 20, entered)

    def test_pages(self):
        """No block reads a byte in the phase Ask of a page that its first turn does not touch in any case"""
        known, lib = samples()
        said = collections.Counter()
        for name, text, nodes, blocks in known:
            rng, d = random.Random(name), json.loads(text)
            for W, block in blocks.items():
                if isinstance(block, str):
                    continue
                self.assertEqual(block["page"] is None, not d["stop"], name)
                if block["page"] is None:
                    continue
                f = getattr(lib, block["page"]["name"])
                f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_void_p]
                asks = {x["stream"]: x for x in d["asks"]}
                self.assertEqual(sorted(asks), sorted(k for k in block["page"]["numbers"] if k != -1))

                def well(at, back):
                    for k, x in asks.items():
                        stride, p = d["streams"][k]["stride"], at[k] - back * d["streams"][k]["stride"]
                        if not {(p + x["low"]) // PAGE, (p + x["high"] - 1 + (W - 1) * stride) // PAGE} <= {(p + x["first_min"]) // PAGE, (p + x["sure"]) // PAGE}:
                            return False
                    return True
                for off in range(PAGE - 4 * W, PAGE + 2):
                    done = rng.choice((0, 1, W // 2, W - 1, W, 1000))
                    at = {k: (1 << 32) + (off if i == 0 else rng.randrange(PAGE)) for i, k in enumerate(asks)}
                    got = f(ctypes.addressof((ctypes.c_uint64 * len(block["page"]["numbers"]))(*[done if k == -1 else at[k] for k in block["page"]["numbers"]])))
                    want = 0 if well(at, 0) else next((r for r in range(1, min(W - 1, done) + 1) if well(at, r)), W) if d["rewind"] == "idempotent" else W
                    self.assertEqual(got, want, (name, W, off, done))
                    said["on" if not got else "leave" if got == W else "back"] += 1
        self.assertGreater(min(said[x] for x in ("on", "leave", "back")), 100, said)


# -- what is refused --------------------------------------------------------------------------------------------------------------------------------------------------------

def more_refusals():
    """name -> (IR, why)"""
    twice = put("%x") + "  %at1 = add nuw i64 %c, 1\n" + put("%k", at="%at1", k="1") + "  %c1 = add nuw i64 %c, 2\n"
    simple = lambda name, body, args="a n k out", **more: loop(name, args, [], get() + body, back=more.pop("back", "loop"), **more)  # noqa: E731
    checked = "  %is.bad = icmp eq i8 %x, -1\n  br i1 %is.bad, label %bad, label %back\nback:\n"
    return {
        # it stores in every turn, also behind the last element that it keeps: a thread that has these bytes would see it
        "scribbles": (loop("scribbles", "a n k len out", [CURSOR], get() + "  %keep = icmp ult i8 %x, %k\n" + put("%x") + "  %step = zext i1 %keep to i64\n  %cn = add nuw i64 %c, %step", back="loop", end=[("i64", "%cn")]), None),
        "two_at_once": (loop("two_at_once", "a n k len out", [CURSOR], get() + KEEP + twice + merged("loop"), end=[("i64", "%cn")]), None),
        "volatile_load": (simple("volatile_load", checked + put("%x", at="%i"), back="back", blocks=bad()).replace("load i8, ptr %px", "load volatile i8, ptr %px"), "a load of an unusual kind"),
        "atomic_load": (simple("atomic_load", checked + put("%x", at="%i"), back="back", blocks=bad()).replace("load i8, ptr %px", "load atomic i8, ptr %px monotonic"), "a load of an unusual kind"),
        "volatile_store": (simple("volatile_store", checked + put("%x", at="%i"), back="back", blocks=bad()).replace("store i8 %x, ptr %o", "store volatile i8 %x, ptr %o"), "a store of an unusual kind"),
        "hot_call": (simple("hot_call", "  call void @other(i64 %i)\n" + put("%x", at="%i"), more="declare void @other(i64) #3\nattributes #3 = { nounwind }\n"), None),
        "oversized": (simple("oversized", "  %y = shl i8 1, %x\n  %z = freeze i8 %y\n" + put("%z", at="%i")), "a freeze of a shift that may have no value"),
        "too_many": (loop("too_many", "a n", [(f"s{i}", "i32", "0", f"%s{i}n") for i in range(5)], get(32) + "".join(f"  %s{i}n = {op} i32 %s{i}, %x\n" for i, op in enumerate(("add", "xor", "or", "and"))) + "  %s4n = call i32 @llvm.umax.i32(i32 %s4, i32 %x)", back="loop", end=[("i32", f"%s{i}n") for i in range(5)]), "too many sums"),
        "population": (loop("population", "a n", [SUM], get(32) + "  %y = call i32 @llvm.ctpop.i32(i32 %x)\n  %sn = add i32 %s, %y", back="loop", end=[("i32", "%sn")]), "a call of llvm.ctpop"),
        # the sum stands in a guard: no lane knows it
        "asks_the_sum": (loop("asks_the_sum", "a n", [SUM], get() + SUMMED + "  %sn = add i32 %s, %z\n  %is.bad = icmp ugt i32 %sn, 1000\n  br i1 %is.bad, label %bad, label %back\nback:", blocks=bad(("i32", "%s")), end=[("i32", "%sn")]), None),
    }


class Refused(unittest.TestCase):
    def test_loops(self):
        """Each for a reason, and whatever a plan says"""
        loops = more_refusals()
        text = module(*(x for x, _ in loops.values()))
        d, survey, _, _ = look("refused", text)
        why = refused(survey)
        print("\n  " + "\n  ".join(f"{k}: {v}" for k, v in sorted(why.items())), file=sys.stderr)
        self.assertEqual((set(loops_of(survey)), set(why)), (set(), set(loops)))
        for name, (_, reason) in loops.items():
            if reason is not None:
                self.assertEqual(why[name], reason, name)
        (m,) = survey
        lines = [T.entry(x["function"], m["functions"][x["function"]], x["header"], "vec_lanes", m["hook"], lanes=16, min=16, walker=2, turn_sha256="0" * 64) for x in m["loops"]]
        now, log, _ = applied(d, lines)
        self.assertEqual({k: v[0] for k, v in log.items()}, dict.fromkeys(loops, "skipped"))
        self.assertNotIn("evis.fast", now)

    def test_eight_bytes(self):
        """The turn is known, but there is no block with it for any number of lanes, so nobody can prove one, and no plan gets one"""
        d, survey, _, _ = look("eight", module(loop("eight_bytes", "a n len out", [CURSOR], get(64) + "  %keep = icmp ult i64 %x, 1000\n  br i1 %keep, label %yes, label %back\nyes:\n" + put("%x", 64) + MOVE + merged("loop"), end=[("i64", "%cn")])))
        ((_, turn),) = survey[0]["turns"].items()
        why = "a filter of elements of another size than 1, 2 or 4 bytes"
        self.assertEqual(turn["blocks"], ["a filter with fewer than eight lanes", why, why, why])
        for lanes in LANES:
            now, log, _ = applied(d, entries(survey, lanes))
            self.assertEqual((log["eight_bytes"], "evis.fast" in now), (("skipped", why), False))

    def test_assume(self):
        """What a program promises with `llvm.assume` is no fact: with a promise that is broken the loop does the same as before"""
        plain_ = loop("promised", "a n k out", [], get() + ASK.replace("ok", "back") + "  %fine = icmp ult i8 %x, %k\n  call void @llvm.assume(i1 %fine)\n  %v = select i1 %fine, i8 %x, i8 7\n" + put("%v", at="%i"), blocks=bad())
        d, survey, _, _ = look("assume", module(plain_) + "declare void @llvm.assume(i1)\n")
        text = json.loads(next(iter(survey[0]["turns"].values()))["text"])
        self.assertEqual((len(text["count"]), len(text["stop"]), text["once"]), (2, 1, []))
        self.assertIn("select", {x["op"] for x in text["nodes"]})
        now, log, _ = applied(d, entries(survey, 16))
        self.assertEqual(log["promised"], ("lowered", ""))
        new = Code(function(now, "promised"))
        self.assertFalse([x for b in ("evis.fast", "evis.ask", "evis.act") for x in new.blocks[b] if "llvm.assume" in x])

    def test_plans(self):
        """Plans that ask for something else change nothing"""
        text = module(every()["push"], every()["checked_sum"])
        d, survey, _, _ = look("plans", text)
        asked = {
            "another turn": ({"turn_sha256": "1" * 64}, "the turn is not the one that was proved"),
            "5 lanes": ({"lanes": 5}, "no such number of lanes"),
            "64 lanes": ({"lanes": 64}, "no such number of lanes"),
            "2 lanes": ({"lanes": 2}, "no such number of lanes"),
            "version 1": ({"walker": 1}, None),
            "4 lanes": ({"lanes": 4}, "a filter with fewer than eight lanes"),
        }
        plain_ = T.llvm("opt", "-passes=verify", "-S", d / "in.ll", "-o", d / "plain.ll") and (d / "plain.ll").read_text()
        code = lambda text: [x for x in text.splitlines() if not x.startswith((";", "source_filename"))]  # noqa: E731
        for name, (more, why) in asked.items():
            with self.subTest(name):
                lines = [x for x in entries(survey, 16) if x["function"] == "push"]
                lines[0]["params"].update(more)
                now, log, _ = applied(d, lines)
                self.assertEqual(log["push"][0], "skipped")
                if why:
                    self.assertEqual(log["push"][1], why)
                self.assertEqual(code(now), code(plain_))
        lines = entries(survey, 16)
        for x in lines:
            x["ir_sha256"] = "2" * 64
        now, log, _ = applied(d, lines)
        self.assertEqual((code(now), {x[0] for x in log.values()} - {"skipped"}), (code(plain_), set()))
        for again in (0, 1):  # only once, or whenever the loop comes back from a cold way
            now, log, _ = applied(d, entries(survey, 16, again=again))
            self.assertEqual({x[0] for x in log.values()}, {"lowered"})
            self.assertEqual("evis.top" in now, bool(again))

    def test_another_callee(self):
        """The turn names the functions that it calls: with another one behind the same name it is another turn"""
        text = module(every()["called"])
        d, survey, _, _ = look("callee", text)
        other = text.replace("icmp ult i8 %d, 100", "icmp ult i8 %d, 99")
        self.assertNotEqual(text, other)
        (d / "other.ll").write_text(other)
        _, theirs, _, _ = look("callee2", other)
        (a,), (b,) = loops_of(survey).values(), loops_of(theirs).values()
        self.assertNotEqual(a["turn"], b["turn"])
        now, log, _ = applied(d, entries(survey, 16), source="other.ll")
        self.assertEqual((log["called"][0], "evis.fast" in now), ("skipped", False))
        now, log, _ = applied(d, entries(survey, 16, turn_sha256=a["turn"]), source="in.ll")
        self.assertEqual(log["called"], ("lowered", ""))


# -- one function at a time -------------------------------------------------------------------------------------------------------------------------------------------

class Hooks(unittest.TestCase):
    def test_a_function_and_its_module(self):
        """What the survey of a module says about all functions, the survey of one says about it: loops, turns and blocks"""
        text = module(*every().values(), *(x for x, _ in more_refusals().values()))
        _, whole, lls, _ = look("whole", text)
        _, parts, few, _ = look("parts", text, passes="function(evis-survey)")
        rows = lambda ms, key: sorted(json.dumps(x, sort_keys=True) for m in ms for x in m.get(key, ()))  # noqa: E731
        self.assertGreater(len(parts), 40)
        for key in ("loops", "refused"):
            self.assertEqual(rows(parts, key), rows(whole, key))
        self.assertEqual({k: v for m in parts for k, v in m["turns"].items()}, whole[0]["turns"])
        blocks = lambda files: {name: re.sub(r" #\d+", "", body) for f in files if f.exists() for name, body in re.findall(r"^define [^\n]*@(pare_walker_\w+)\([^\n]*\n(.*?)^}$", f.read_text(), re.M | re.S)}  # noqa: E731
        ours, theirs = blocks(few), blocks(lls)
        self.assertEqual(set(ours), set(theirs))
        self.assertEqual([k for k in ours if ours[k] != theirs[k]], [])
        self.assertGreater(len(ours), 100)
        for m in parts:
            self.assertEqual(len(m["functions"]), 1)


# -- with sanitizers --------------------------------------------------------------------------------------------------------------------------------------------------------

DRIVER = """#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern uint64_t seen[16];
typedef union { uint64_t u; void *p; } word;
%(declared)s
static uint64_t state = 88172645463325252ull;
static uint32_t dice(uint32_t n) { state ^= state << 13, state ^= state >> 7, state ^= state << 17; return (uint32_t)(state >> 20) %% n; }
static void must(int ok, const char *name, unsigned n) { if (!ok) { printf("%%s with n = %%u goes wrong\\n", name, n); exit(1); } }
int main(void) {
  static const unsigned lengths[] = {1, 7, 8, 9, 16, 31, 33, 40, 63, 64, 65, 100, 127, 129, 200, 300, 1000};
%(calls)s
  puts("all good");
}
"""
# name, bytes of an element that is read and of one that is written, the call. All areas end where the loop has to stop, and ASan knows it
ONE = """  for (unsigned round = 0; round < 6 * sizeof lengths / sizeof *lengths; ++round) {
    const unsigned n = lengths[round %% (sizeof lengths / sizeof *lengths)], stop = %(stops)s && round %% 3 ? dice(n) : n, room = %(room)s;
    const uint8_t k = 100;
    uint8_t *from = malloc((size_t)n * %(each)d), *table = malloc(256), *side = malloc((size_t)n * 4);
    for (unsigned i = 0; i < n * %(each)d; ++i) from[i] = (uint8_t)(%(read)d == 1 || i %% %(read)d == %(read)d - 1 ? dice(round %% 2 ? 200 : 110) %% 255 : dice(256));
    for (unsigned i = 0; %(whole)d && i < n; ++i) { const float x = dice(1000); memcpy(from + 4 * i, &x, 4); } // whole numbers: their sum is exact in any order
    for (unsigned i = 0; i < 256; ++i) table[i] = (uint8_t)dice(256);
    for (unsigned i = 0; i < 4 * n; ++i) side[i] = (uint8_t)dice(256);
    if (stop < n) memset(from + stop * %(each)d, %(ends)s, %(read)d);
    int64_t r[2]; uint64_t s[2][16]; uint8_t *b[2], *c[2];
    for (int which = 0; which < 2; ++which) {
      const size_t size = 3 * %(write)d + (size_t)n * %(out)d;
      uint8_t *out = b[which] = malloc(size), *high = c[which] = malloc(n + 2), *a = malloc((size_t)n * %(each)d + 1) ;
      memset(out, 7, size), memset(high, 7, n + 2), free(a), a = malloc((size_t)n * %(each)d), memcpy(a, from, (size_t)n * %(each)d), memset(seen, 0, sizeof(uint64_t) * 16);
      r[which] = (which ? %(name)s : old_%(name)s)(%(given)s);
      memcpy(s[which], seen, sizeof s[0]);
      if (which) must(r[0] == r[1] && !memcmp(s[0], s[1], sizeof s[0]) && !memcmp(b[0], b[1], size) && !memcmp(c[0], c[1], n + 2), "%(name)s", n);
      free(a);
    }
    free(b[0]), free(b[1]), free(c[0]), free(c[1]), free(from), free(table), free(side);
  }
"""
CTYPE = {"ptr": "void *", "i64": "uint64_t", "i32": "uint32_t", "i16": "uint16_t", "i8": "uint8_t", "float": "float"}
GIVEN = {"a": "a", "b": "side", "out": "out", "high": "high", "table": "table", "n": "n", "len": "3", "n1": "2", "cap": "3 + room", "k": "k", "k16": "25600", "k32": "1677721600u", "most": "200", "other": "77", "s0": "4000000000u", "f0": "3.0f"}


@once
def watched():
    """(the plugin with ASan and UBSan, what `opt` needs to load it)"""
    pre = " ".join(T.run(["gcc", f"-print-file-name={x}"]).stdout.strip() for x in ("libasan.so", "libubsan.so"))
    return evis(sanitize=True), {"LD_PRELOAD": pre, "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0", "UBSAN_OPTIONS": "print_stacktrace=1"}


class Sanitized(unittest.TestCase):
    """AddressSanitizer and UndefinedBehaviorSanitizer, in the plugin and in the loops"""

    def test_the_plugin(self):
        """It has nothing to complain about, and does the same as without"""
        so, env = watched()
        text = module(*every().values(), *(x for x, _ in fixtures().values() if not any(f"@{name}(" in x for name in ALLOWED)), *(x for x, _ in more_refusals().values()))
        d, plain_, lls, _ = look("no_asan", text)
        e, survey, theirs, said = look("asan", text, so, env)
        self.assertNotRegex(said, "runtime error|AddressSanitizer")
        for m in (*plain_, *survey):
            m.pop("module")
        self.assertEqual(survey, plain_)
        self.assertEqual([re.sub(r"(?m)^(; ModuleID|source_filename).*$", "", f.read_text()) for f in theirs], [re.sub(r"(?m)^(; ModuleID|source_filename).*$", "", f.read_text()) for f in lls])
        for lanes in LANES:
            lines = entries(plain_, lanes)
            now, log, _ = applied(d, lines)
            same, watched_log, said = applied(d, lines, so, env)
            self.assertNotRegex(said, "runtime error|AddressSanitizer")
            self.assertEqual((same, watched_log), (now, log))
            self.assertEqual({x[0] for x in log.values()}, {"lowered"})

    def loops(self, lanes):
        names = [x for x in every() if x not in ("grown", "looks_ahead", *IN_PLACE)]  # `grown` moves its area; `looks_ahead` reads one more
        calls, declared = [], []
        for x in names:
            types = ", ".join(CTYPE[TYPES[y]] for y in ARGUMENTS[x])
            declared.append(f"int64_t {x}({types}), old_{x}({types});")
            w = READS.get(x, 1)
            kind = {"until_zero": "0", "all_of_it": "0"}.get(x, "255")
            calls.append(ONE % {"name": x, "stops": int(x in STOPS or x == "told"), "read": w, "each": 2 * w if x == "every_other" else w, "write": WRITES.get(x, 1), "out": 2 * WRITES.get(x, 1) if x == "every_other" else WRITES.get(x, 1), "ends": kind, "whole": x == "any_order",
                                "room": "round % 4 ? n : dice(n)", "given": ", ".join(GIVEN[y] for y in ARGUMENTS[x])})
        d, survey, _, _ = look(f"driver{lanes}", module(*(every()[x] for x in names)))
        now, log, _ = applied(d, entries(survey, lanes))
        self.assertEqual({k: v[0] for k, v in log.items()}, dict.fromkeys(names, "lowered"))
        watched_ = re.sub(r"^(attributes #\d+ = \{ (?:mustprogress )?nounwind )", r"\1sanitize_address ", now, flags=re.M)
        self.assertGreater(watched_.count("sanitize_address"), 0)
        (d / "fast.ll").write_text(watched_)
        (d / "old.ll").write_text(re.sub(rf"@({'|'.join(names)})\(", r"@old_\1(", (d / "in.ll").read_text()).replace("@seen = global [16 x i64] zeroinitializer", "@seen = external global [16 x i64]"))
        T.llvm("opt", "-passes=default<O3>,asan", d / "fast.ll", "-o", d / "fast.bc")
        for x in ("fast.bc", "old.ll"):
            T.llvm("llc", "-O2", "-relocation-model=pic", "-filetype=obj", d / x, "-o", d / f"{x}.o")
        self.assertIn("__asan_report_load", T.run(["nm", d / "fast.bc.o"]).stdout)
        (d / "driver.c").write_text(DRIVER % {"declared": "\n".join(declared), "calls": "".join(calls)})
        T.run(["gcc", "-O1", "-g", "-w", "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", d / "driver.c", runtime(), d / "fast.bc.o", d / "old.ll.o", "-o", d / "driver"])
        r = T.run([d / "driver"], {"ASAN_OPTIONS": "detect_leaks=0"}, ok=False)
        self.assertEqual((r.returncode, r.stdout), (0, "all good\n"), r.stderr[-3000:])

    def test_the_loops_8(self):
        self.loops(8)

    def test_the_loops_32(self):
        self.loops(32)


# -- when the fast loop gives up --------------------------------------------------------------------------------------------------------------------------------------------------

class Account(unittest.TestCase):
    """`Backoff` without a clock: how many turns the fast loop does"""

    @classmethod
    def setUpClass(cls):
        text = module(*(every()[x] for x in ("keep8", "push")))
        d, survey, _, _ = look("account", text)
        cls.run_ = Run(library(d, "plain", text), library(d, "fast", counted(applied(d, entries(survey, 16, min=64))[0])))
        for x in cls.run_.areas:
            cls.run_.areas[x] = Large(300)  # `b` has 4 bytes for each element

    def turns(self, name, *parts):
        """What part of the turns the fast loop does if so many turns come of which so many of 100 keep something"""
        rng = random.Random(repr(parts))
        kinds = [k for n, share in parts for k in kinds_of(n, share, (), rng)]
        self.run_.ran[:] = [0] * 8
        got = self.run_.both(name, self.run_.arguments(name, self.run_.data(name, kinds, rng), len(kinds), rng))
        self.assertTrue(got[0] == got[1])
        return 16 * self.run_.ran[0]

    def test_what_pays(self):
        n = 1 << 16
        for share in (0, 1, 3, 98, 100):  # the first 64 turns say no
            self.assertEqual(self.turns("keep8", (n, share)), 0, share)
        for share in (25, 50, 75):
            self.assertEqual(self.turns("keep8", (n, share)), n - 16, share)  # all but the last block
        for share in (0, 5, 50, 100):  # several ways out: a block is always faster
            self.assertEqual(self.turns("push", (n, share)), n - 16, share)

    def test_data_that_changes(self):
        """A filter that began well goes back to LLVM's loop when it has lost what it had earned, and not before"""
        first = self.turns("keep8", (64, 50), (1 << 18, 0))
        self.assertTrue(64 <= first <= 1024, first)
        begun = self.turns("keep8", (4096, 50), (1 << 18, 0))
        # 32 of 64 earn 32 * 128 - 640, none of 64 cost 640
        self.assertTrue(0.85 < (begun - 4096) / (64 * (1024 + 64 * (32 * 128 - 640)) / 640) < 1.02, begun)
        self.assertLess(begun, 1 << 15)


# -- time ---------------------------------------------------------------------------------------------------------------------------------------------------------------------

CLOCK = """#include <stdint.h>
#include <stddef.h>
#include <time.h>
typedef uint64_t u;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
double calls(int64_t (*f)(u, u, u, u, u, u, u, u), u (*r)[8], size_t m, int64_t *sum) {
  const double begin = now(); int64_t s = 0;
  for (size_t i = 0; i < m; ++i) s += f(r[i][0], r[i][1], r[i][2], r[i][3], r[i][4], r[i][5], r[i][6], r[i][7]);
  *sum = s; return now() - begin;
}
"""


class Times(unittest.TestCase):
    """`Backoff`: filters that keep little lose nothing, those that keep half gain. The best of several rounds, LLVM's code and the new one in turns. How much a filter gains depends
    on how well the processor guesses what is kept. New data in each call is the honest case. With a few calls again and again it learns them by heart."""

    USUAL = {"keep8": 16, "keep16": 16, "keep32": 8, "push": 16}  # what the bounds are about: 8 lanes for elements of 4 bytes, 16 for smaller ones

    @classmethod
    def setUpClass(cls):
        text = module(*(every()[x] for x in cls.USUAL))
        d, survey, _, _ = look("times", text)
        cls.libs = {"plain": library(d, "plain", text), "same": library(d, "same", text)}
        for lanes in LANES:
            now, log, _ = applied(d, entries(survey, lanes, min=64))
            assert {x[0] for x in log.values()} == {"lowered"}, log
            cls.libs[lanes] = library(d, f"fast{lanes}", now)
        (d / "clock.c").write_text(CLOCK)
        T.run(["cc", "-O2", "-shared", "-fPIC", d / "clock.c", "-o", d / "clock.so"])
        cls.calls = ctypes.CDLL(str(d / "clock.so")).calls
        cls.calls.restype, cls.calls.argtypes = ctypes.c_double, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64)]
        cls.out = Arena(16)

    def gain(self, what, name, rows, rounds):
        """library -> how many times as fast as LLVM's code"""
        table = (ctypes.c_uint64 * (8 * len(rows)))(*[x for r in rows for x in ([r[y] for y in ARGUMENTS[name]] + [0] * 8)[:8]])
        best, sums = dict.fromkeys(self.libs, 1e18), set()
        for i in range(rounds):
            for which in (self.libs if i % 2 else reversed(self.libs)):
                s = ctypes.c_int64()
                best[which] = min(best[which], self.calls(ctypes.cast(getattr(self.libs[which], name), ctypes.c_void_p), table, len(rows), s) / len(rows))
                sums.add(s.value)
        self.assertEqual(len(sums), 1)
        gain = {k: best["plain"] / v for k, v in best.items() if k != "plain"}
        print(f"  {name:6} {what}: {best['plain']:7.0f} ns   the same code {gain['same']:5.2f}x   " + "   ".join(f"{k} lanes {gain[k]:5.2f}x" for k in LANES), file=sys.stderr, flush=True)
        return gain

    def test_new_data(self):
        """4 MB that no round reads twice: too much to be learned, and it fits into the cache"""
        size, n, lost = 1 << 22, 4096, []
        data = mmap.mmap(-1, size)
        data[:] = random.Random(1).randbytes(size).translate(bytes([*range(255), 0]))  # 255 would end `push`
        base = ctypes.addressof(ctypes.c_char.from_buffer(data))
        print("", file=sys.stderr)
        for name, lanes in self.USUAL.items():
            w = READS.get(name, 1)
            for share, least in ((0, None), (1, None), (5, 0.98 if name == "push" else None), (50, 10), (95, None), (100, None)):  # 5% of the others: see below
                k = min(share * (1 << 8 * w) // 100, (1 << 8 * w) - 1)
                rows = [{"a": base + i * n * w, "n": n, "k": k, "k16": k, "k32": k, "len": 0, "cap": n, "out": self.out.at} for i in range(size // (n * w))]
                gain = self.gain(f"{share:3}%, new data", name, rows, 12)
                if least and gain[lanes] < least * min(1, gain["same"]):
                    lost.append((name, share, gain))
        self.assertEqual(lost, [])

    def test_little_is_kept(self):
        """5 of 100, new data. Such a filter runs LLVM's own loop, whose speed differs by up to 8% with the place where it happens to stand and with the registers that it gets. So
        this takes the mean over 24 of them: six orders of the arguments, and four places for each. One pair alone says nothing about 2%.
        LLVM gives its loop other registers when more code stands in the function. That alone is 1 to 2%, also if neither the trial nor the fast loop ever runs, and `keep16` gets the
        worst of it: 0.978x to 0.989x. So 0.98x is asked of all filters together, and 0.97x of each"""
        size, n, share = 1 << 22, 4096, 5
        data = mmap.mmap(-1, size)
        data[:] = random.Random(1).randbytes(size)
        base, means = ctypes.addressof(ctypes.c_char.from_buffer(data)), {}
        print("", file=sys.stderr)
        for name, lanes in self.USUAL.items():
            if name == "push":
                continue
            text = every()[name]
            given = re.search(r"\((.*?)\) #0", text)[1]
            loops = {f"{name}_{j}": text.replace(given, ", ".join(order), 1).replace(f"@{name}(", f"@{name}_{j}(") for j, order in enumerate(random.Random(3).sample(list(itertools.permutations(given.split(", "))), 6))}
            order = arguments("".join(loops.values()))
            d, survey, _, _ = look(f"places-{name}", module(*loops.values()))
            now, log, _ = applied(d, entries(survey, lanes, min=64))
            self.assertEqual({x[0] for x in log.values()}, {"lowered"})
            libs = {}
            for which, code in (("plain", module(*loops.values())), ("fast", now)):
                (d / f"{which}.ll").write_text(code)
                T.llvm("opt", "-passes=default<O3>", d / f"{which}.ll", "-o", d / f"{which}.bc")
                T.llvm("llc", "-O3", "-relocation-model=pic", "-filetype=asm", d / f"{which}.bc", "-o", d / f"{which}.s")
                for by in (0, 16, 32, 48):  # bytes behind the beginning of a cache line
                    (d / f"{which}{by}.s").write_text(re.sub(r"(?m)^(\w+):(\s+# @\1)$", lambda m: f"\t.p2align 6\n\t.skip {by}, 0xcc\n{m[1]}:{m[2]}", (d / f"{which}.s").read_text()))
                    T.llvm("llvm-mc", "-triple=x86_64-unknown-linux-gnu", "-filetype=obj", d / f"{which}{by}.s", "-o", d / f"{which}{by}.o")
                    T.run(["cc", "-shared", d / f"{which}{by}.o", runtime(), "-Wl,-Bsymbolic", "-o", d / f"{which}{by}.so"])
                    libs[which, by] = ctypes.CDLL(str(d / f"{which}{by}.so"))
            w, gains = READS.get(name, 1), []
            k = share * (1 << 8 * w) // 100
            for x in loops:
                rows = [{"a": base + i * n * w, "n": n, "k": k, "k16": k, "k32": k, "len": 0, "out": self.out.at} for i in range(size // (n * w))]
                table = (ctypes.c_uint64 * (8 * len(rows)))(*[v for r in rows for v in ([r[y] for y in order[x]] + [0] * 8)[:8]])
                for y in ctypes.cast(getattr(libs["fast", 0], x), ctypes.c_void_p).value, ctypes.cast(getattr(libs["fast", 16], x), ctypes.c_void_p).value - 16:
                    self.assertEqual(y % 64, 0)
                best = dict.fromkeys(libs, 1e18)
                for i in range(48):
                    for lib in (libs if i % 2 else reversed(libs)):
                        s = ctypes.c_int64()
                        best[lib] = min(best[lib], self.calls(ctypes.cast(getattr(libs[lib], x), ctypes.c_void_p), table, len(rows), s) / len(rows))
                gains.append(sum(v for (which, _), v in best.items() if which == "plain") / sum(v for (which, _), v in best.items() if which == "fast"))
            means[name] = statistics.geometric_mean(gains)
            print(f"  {name:6}   5%, 24 places: {means[name]:.3f}x, one order of the arguments from {min(gains):.3f}x to {max(gains):.3f}x", file=sys.stderr, flush=True)
        self.assertGreaterEqual(statistics.geometric_mean(means.values()), 0.98, means)
        self.assertGreaterEqual(min(means.values()), 0.97, means)

    def test_the_same_data(self):
        """50 of 100, the same calls again and again: 16 of them, as test_evis_vec_dynout.py does it, and 4. Those the processor learns, and nothing is promised about them"""
        n, rng, lost = 4096, random.Random(2), []
        area = Large(80)
        print("", file=sys.stderr)
        for name, lanes in self.USUAL.items():
            w = READS.get(name, 1)
            at = area.put(b"".join(packed([element(name, k, rng) for k in kinds_of(n, 50, (), rng)], 8 * w) for _ in range(16)))
            rows = [{"a": at + i * n * w, "n": n, "k": K, "k16": K, "k32": K, "len": 0, "cap": n, "out": self.out.at} for i in range(16)]
            gain = self.gain(" 50%, 16 calls ", name, rows, 60)
            if gain[lanes] < 10 * min(1, gain["same"]):
                lost.append((name, gain))
            self.gain(" 50%,  4 calls ", name, rows[:4] * 4, 60)
        self.assertEqual(lost, [])


if __name__ == "__main__":
    unittest.main()
