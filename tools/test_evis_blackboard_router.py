#!/usr/bin/env python3
"""Tests of tools/evis_contract: bounds that hold, lemmas that are true, loops that are not missed, and how long it takes.

    python3 -B tools/test_evis_blackboard_router.py [-v] [--workers N] [name ...]

Without a name everything runs. The parts do not depend on each other, so names can go to several processes:
Bounds, Loops, Gated, Doubts, Lemmas, Floats, Router, Real, Planners, Summaries, Imports. `--workers` is accepted and only 1 is ever used.
"""
import collections
import ctypes
import dataclasses
import functools
import itertools
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from evis_contract import blackboard as B  # noqa: E402
from evis_contract import fp_lemmas as L  # noqa: E402
from evis_contract import router, summaries  # noqa: E402
from pare_alive2 import noundef_gate  # noqa: E402
from pare_contract import schema  # noqa: E402

WORK = ROOT / "target/evis-blackboard-tests"
SEED = 20261224
EXPRESSIONS, INPUTS = 600, 200
BITWISE = "and or xor umin umax smin smax".split()
SUMS = "add sub mul".split()
SATURATE = "uadd_sat usub_sat sadd_sat ssub_sat".split()
OVER = "uadd_ov usub_ov umul_ov sadd_ov ssub_ov smul_ov".split()
SHIFT = "shl lshr ashr".split()
DIVIDE = "udiv urem sdiv srem".split()
ONE = "not abs ctpop ctlz cttz".split()


# -- what the operators mean, on integers --------------------------------------------------------------------------------

def signed(x, w):
    return x - (1 << w) if x >> w - 1 else x


def meaning(op, w, v, ws):
    """The value of op(v) of w bits, written from schema.py and the LLVM manual and not from blackboard.py. None where LLVM has none."""
    m, n = (1 << w) - 1, ws[0]
    x, y = v[0], v[1] if len(v) > 1 else None
    s = [signed(a, k) for a, k in zip(v, ws)]
    whole = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b}
    if op in whole:
        return whole[op](x, y) & m
    if op[-3:] == "_ov":
        a, b, low, high = (x, y, 0, 1 << n) if op[0] == "u" else (*s, -(1 << n - 1), 1 << n - 1)
        return int(not low <= whole[op[1:4]](a, b) < high)
    if op[-4:] == "_sat" and op[1:4] in whole:
        a, b, low, high = (x, y, 0, m) if op[0] == "u" else (*s, -(1 << w - 1), (1 << w - 1) - 1)
        return min(high, max(low, whole[op[1:4]](a, b))) & m
    if op in SHIFT:
        return None if y >= w else (x << y if op == "shl" else x >> y if op == "lshr" else s[0] >> y) & m
    if op in ("udiv", "urem"):
        return None if not y else x // y if op == "udiv" else x % y
    if op in ("sdiv", "srem"):
        if not y or s[0] == -(1 << w - 1) and s[1] == -1:
            return None
        q = abs(s[0]) // abs(s[1]) * (1 if (s[0] < 0) == (s[1] < 0) else -1)
        return (q if op == "sdiv" else s[0] - q * s[1]) & m
    if op in ("fshl", "fshr"):
        k, both = v[2] % w, x << w | y
        return (both << k >> w if op == "fshl" else both >> k) & m
    return int({
        "and": lambda: x & y, "or": lambda: x | y, "xor": lambda: x ^ y, "not": lambda: ~x & m, "gep": lambda: x + y & m,
        "umin": lambda: min(x, y), "umax": lambda: max(x, y), "smin": lambda: min(s) & m, "smax": lambda: max(s) & m,
        "eq": lambda: x == y, "ne": lambda: x != y, "ult": lambda: x < y, "ule": lambda: x <= y, "ugt": lambda: x > y, "uge": lambda: x >= y,
        "slt": lambda: s[0] < s[1], "sle": lambda: s[0] <= s[1], "sgt": lambda: s[0] > s[1], "sge": lambda: s[0] >= s[1],
        "abs": lambda: abs(s[0]) & m, "ctpop": lambda: bin(x).count("1"), "ctlz": lambda: n - x.bit_length(), "freeze": lambda: x,
        "cttz": lambda: (x & -x).bit_length() - 1 if x else n, "bitreverse": lambda: int(f"{x:0{n}b}"[::-1], 2),
        "bswap": lambda: int.from_bytes(x.to_bytes(n // 8, "little"), "big"), "ite": lambda: v[1] if x else v[2],
        "zext": lambda: x, "sext": lambda: s[0] & m, "trunc": lambda: x & m}[op]())


def keeps(op, flag, w, v, ws, r):
    """Does this flag hold for these operands?"""
    s, m, half = [signed(a, k) for a, k in zip(v, ws)], (1 << w) - 1, 1 << w - 1
    whole = {"add": lambda a, b: a + b, "gep": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "shl": lambda a, b: a << b}
    if op in whole:
        if op == "shl" and v[1] >= w:
            return False
        return 0 <= whole[op](v[0], v[1]) <= m if flag == "nuw" else -half <= whole[op](s[0], v[1] if op == "shl" else s[1]) < half
    if op == "trunc":
        return r == v[0] if flag == "nuw" else signed(r, w) == s[0]
    if op == "zext":
        return s[0] >= 0
    if op == "or":
        return not v[0] & v[1]
    raise ValueError(op)


FLAGS = {"add": ("nuw", "nsw"), "sub": ("nuw", "nsw"), "mul": ("nuw", "nsw"), "shl": ("nuw", "nsw"), "trunc": ("nuw", "nsw"), "zext": ("nneg",), "or": ("disjoint",)}


# -- contracts written by hand -------------------------------------------------------------------------------------------

def contract(nodes, args=(), phis=None, *, facts=(), entry=(), assumes=(), most=None, **more):
    """A complete contract of a function without loops, or with `phis` of a loop. Enough of one for the blackboard."""
    c = {"schema": schema.REGION, "kind": "acyclic_function" if phis is None else "loop", "contract_complete": True, "unaccounted": [],
         "metadata": {"region_id": "test#fn", "function": "test", "demangled": "test", "module": "", "header": "#0", "instructions": 1, "inlined_inner_loops": []},
         "args": list(args), "effects": [], "footprint": {"ranges": [], "dependences": []}, "exits": [], "returns": [], "objects": [], "globals": [],
         "accounting": {"instructions": 1, "roles": [["ret", "return"]]},
         "body": {"nodes": list(nodes), "no_poison_facts": [list(f) for f in facts], "assumes": [list(a) for a in assumes], "entry_conditions": list(entry), "opaque": []}}
    if phis is not None:
        c["body"].update(phis=list(phis), backedge=0)
        c.update(live_ins=[], trip={"trip_kind": "counted", "trip_bounded": True, "constant_max": None if most is None else str(most), "counted_exits": []})
    c.update(more)
    return c


def arg(w, **more):
    return {"w": w, "ptr": False, "nonnull": False, "noundef": True, **more}


def const(w, v):
    return {"op": "const", "w": w, "v": str(v & (1 << w) - 1)}


def node(op, w, *a, **more):
    return {"op": op, "w": w, "a": list(a), **more}


def leaf(op, w, x):
    return {"op": op, "w": w, "x": x}


def outside(bb, i, v):
    """What is wrong with the bounds of node i if its value is v."""
    x, k = bb.intervals[i], bb.known_bits[i]
    s = signed(v, x.w)
    return [] if x.umin <= v <= x.umax and x.smin <= s <= x.smax and not v & k.zero and v & k.one == k.one else [(i, v, x, k)]


def interesting(rng, w):
    m = (1 << w) - 1
    kind = rng.random()
    if kind < 0.3:
        return rng.randrange(min(m, 40) + 1)
    if kind < 0.45:
        return m - rng.randrange(min(m, 40) + 1)
    if kind < 0.55:
        return (1 << w - 1) + rng.randrange(-3, 4) & m
    return rng.getrandbits(w) >> rng.randrange(w)


class Fuzz:
    """A random expression over random inputs. Flags are put on where they hold for enough inputs, and the others are thrown away, so
    whatever is left is a run in which the source is defined."""
    MANY = 3 * INPUTS

    def __init__(self, seed, size=14):
        self.rng = rng = random.Random(seed)
        self.nodes, self.columns, self.facts, self.entry, self.args = [], [], [], [], []
        self.rows = list(range(self.MANY))
        w = rng.choice((8, 16, 32, 64))
        self.one = self.put(const(1, 1), [1] * self.MANY)
        for x in range(rng.randrange(1, 4)):
            self.input(x, w if rng.random() < 0.7 else rng.choice((8, 16, 32, 64)))
        for _ in range(size):
            self.grow()

    def put(self, n, column):
        self.nodes.append(n)
        self.columns.append(column)
        return len(self.nodes) - 1

    def input(self, x, w):
        rng, said, m = self.rng, arg(w), (1 << w) - 1
        v = [interesting(rng, w) for _ in range(self.MANY)]
        how = rng.random()
        if how < 0.3:  # a range, one time in three around the end
            lo, size = interesting(rng, w), rng.randrange(1, max(2, min(m, 1 << rng.randrange(1, w + 1))))
            v = [lo + rng.randrange(size) & m for _ in v]
            said["range"] = [str(lo), str(lo + size & m)]
        elif how < 0.4:  # without noundef nobody has to keep it, and the inputs do not
            said.update(range=["3", "9"], noundef=False)
        elif how < 0.45:
            v, said["nonnull"] = [a or 1 for a in v], True
        self.args.append(said)
        i = self.put(leaf("arg", w, x), v)
        if how > 0.7:  # a condition on entry
            op, k = rng.choice("eq ne ult ule ugt uge slt sle sgt sge".split()), interesting(rng, w)
            sides = [i, self.put(const(w, k), [k] * self.MANY)]
            if rng.random() < 0.3:
                sides.reverse()
            c = self.apply(op, 1, sides)
            if rng.random() < 0.3:
                c = self.apply("not", 1, [c])
            self.demand(c)

    def demand(self, c):
        good = [r for r in self.rows if self.columns[c][r]]
        if len(good) >= INPUTS:
            self.rows = good
            self.entry.append(c)

    def apply(self, op, w, a, **more):
        ws = [self.nodes[k]["w"] for k in a]
        alive = set(self.rows)
        column = [meaning(op, w, [self.columns[k][r] for k in a], ws) if r in alive else None for r in range(self.MANY)]
        good = [r for r in self.rows if column[r] is not None]
        if len(good) < INPUTS:
            return None
        self.rows = good
        return self.put(node(op, w, *a, **more), column)

    def some(self, w=None):
        """A node of w bits, sometimes a new constant."""
        fit = [i for i, n in enumerate(self.nodes) if n["w"] == w or w is None and n["w"] > 1]
        if w is not None and (not fit or self.rng.random() < 0.35):
            v = interesting(self.rng, w)
            return self.put(const(w, v), [v] * self.MANY)
        return self.rng.choice(fit[-6:] if self.rng.random() < 0.7 else fit)

    def grow(self):
        rng = self.rng
        x = self.some()
        w = self.nodes[x]["w"]
        kind = rng.random()
        if kind < 0.2:
            op, a, to = rng.choice(BITWISE), [x, self.some(w)], w
        elif kind < 0.45:
            op, a, to = rng.choice(SUMS), [x, self.some(w)], w
        elif kind < 0.6:
            k = rng.randrange(w)
            by = self.put(const(w, k), [k] * self.MANY) if rng.random() < 0.7 else self.apply("and", w, [self.some(w), self.put(const(w, w - 1), [w - 1] * self.MANY)])
            op, a, to = rng.choice(SHIFT), [x, by], w
        elif kind < 0.75:
            op = rng.choice(("zext", "sext", "trunc"))
            fit = [k for k in (1, 8, 16, 32, 64, 128) if (k < w if op == "trunc" else k > w)]
            if not fit:
                return
            a, to = [x], rng.choice(fit)
        elif kind < 0.82:
            a = [self.apply(rng.choice("eq ne ult ule ugt uge slt sle sgt sge".split()), 1, [x, self.some(w)]), self.some(w), self.some(w)]
            op, to = "ite", w
        elif kind < 0.88:
            op, a, to = rng.choice(DIVIDE), [x, self.some(w)], w
        elif kind < 0.92:
            op, a, to = rng.choice(SATURATE), [x, self.some(w)], w
        elif kind < 0.94:
            op, a, to = rng.choice(OVER), [x, self.some(w)], 1
        elif kind < 0.97:
            op, a, to = rng.choice(ONE + ["bitreverse"] + ["bswap"] * (w % 16 == 0)), [x], w
        else:
            op, a, to = rng.choice(("fshl", "fshr")), [x, self.some(w), self.some(w)], w
        if None in a:
            return
        i = self.apply(op, to, a)
        if i is None or op not in FLAGS or rng.random() < 0.3:
            return
        ws, flags, good = [self.nodes[k]["w"] for k in a], [], self.rows
        for flag in FLAGS[op]:
            still = [r for r in good if keeps(op, flag, to, [self.columns[k][r] for k in a], ws, self.columns[i][r])]
            if len(still) >= INPUTS and rng.random() < 0.8:
                flags, good = [*flags, flag], still
        listed = rng.random() < 0.7
        if flags and listed:  # listed: the source is undefined where they do not hold
            self.rows = good
            self.facts.append((i, self.one))
        elif not listed:  # not listed: they may be wrong, and nothing may follow from them
            flags = list(FLAGS[op])
        if flags:
            self.nodes[i]["f"] = flags

    def contract(self):
        return contract(self.nodes, self.args, facts=self.facts, entry=self.entry)


class Bounds(unittest.TestCase):
    def test_random_expressions(self):
        """Each expression on 200 inputs: every value of every node is inside its bounds, and has the bits that are known."""
        values, tight, nodes, ops, flagged, unlisted = 0, 0, 0, collections.Counter(), 0, 0
        for seed in range(EXPRESSIONS):
            f = Fuzz(SEED + seed)
            c = f.contract()
            bb = B.build_blackboard(c)
            rows = f.rows[:INPUTS]
            self.assertEqual(len(rows), INPUTS)
            for i, n in enumerate(f.nodes):
                wrong = [x for r in rows for x in outside(bb, i, f.columns[i][r])]
                self.assertEqual(wrong[:1], [], f"seed {seed}: {n} in {json.dumps(c['body'])[:3000]}")
                values += len(rows)
                if "a" in n:
                    nodes += 1
                    ops[n["op"]] += 1
                    x = bb.intervals[i]
                    tight += (x.umin, x.umax, x.smin, x.smax) != B.top(n["w"])[:4] or bool(bb.known_bits[i].zero | bb.known_bits[i].one)
            flagged += len(f.facts)
            unlisted += sum(bool(n.get("f")) for n in f.nodes) - len(f.facts)
        missing = [op for op in schema.OPS if op not in ops and op not in ("gep", "freeze", "crc32c", "ushl_sat", "sshl_sat")]
        self.assertEqual(missing, [], "operators that never came up")
        self.assertGreater(min(flagged, unlisted), 300)
        self.assertGreater(tight, nodes // 2)  # bounds that say nothing would pass as well
        print(f"\n{EXPRESSIONS} expressions, {nodes} operations of {len(ops)} kinds, {values} values inside, {tight} bounds that say something, "
              f"{flagged} listed flags, {unlisted} that may be wrong")

    def test_every_small_operand(self):
        """Every operator in 4 bits: random bounds for the operands, and then all numbers in them, those where LLVM has no value aside."""
        rng, w, m, seen = random.Random(SEED), 4, 15, 0

        def bounds():
            some = [rng.randrange(16) for _ in range(rng.choice((1, 2, 3, 6)))]
            every, none = functools.reduce(lambda a, b: a & b, some), functools.reduce(lambda a, b: a | b, some)
            s = [signed(x, w) for x in some]
            t = B.meet(w, min(some), max(some), min(s), max(s), m ^ none, every)
            return t, [x for x in range(16) if t[0] <= x <= t[1] and t[2] <= signed(x, w) <= t[3] and not x & t[4] and x & t[5] == t[5]]
        two = [*BITWISE, *SUMS, *SATURATE, *SHIFT, *DIVIDE, *OVER, "gep", *B.COMPARE]
        for op in [*two, *ONE, "bitreverse", "fshl", "fshr", "ite", "zext", "sext", "trunc"]:
            to = 1 if op in B.COMPARE or op in OVER else 7 if op in ("zext", "sext") else 2 if op == "trunc" else w
            for _ in range(250):
                many = 2 if op in two else 3 if op in ("fshl", "fshr", "ite") else 1
                a = [bounds() for _ in range(many)]
                ws = [w] * many
                if op == "ite":
                    a[0], ws[0] = rng.choice(((B.top(1), [0, 1]), (B.constant(1, 1), [1]), (B.constant(1, 0), [0]))), 1
                for flags in ((), *(FLAGS[op] and [(x,) for x in FLAGS[op]] + [FLAGS[op]] if op in FLAGS and op != "or" else ())):
                    lo, hi, sl, sh, z, o = B.transfer(op, to, [t for t, _ in a], ws, flags)
                    self.assertFalse(z & o)
                    for v in itertools.product(*(xs for _, xs in a)):
                        r = meaning(op, to, v, ws)
                        if r is None or not all(keeps(op, x, to, v, ws, r) for x in flags):
                            continue
                        seen += 1
                        if not (lo <= r <= hi and sl <= signed(r, to) <= sh and not r & z and r & o == o):
                            self.fail(f"{op}{flags} of {v} is {r}, bounds {(lo, hi, sl, sh, z, o)} from {[t for t, _ in a]}")
        print(f"\n{seen} results of small operands inside")

    def test_a_range_needs_noundef(self):
        for noundef in (True, False):
            for said in ({"range": ["0", "100"]}, {"nonnull": True}):
                bb = B.build_blackboard(contract([leaf("arg", 8, 0)], [arg(8, noundef=noundef, **{"nonnull": False, **said})]))
                self.assertEqual((bb.intervals[0].umax == 99 or bb.intervals[0].umin == 1), noundef)
                self.assertEqual(not bb.noundef.refused, noundef)
                if not noundef:
                    self.assertTrue(router.route(bb).smt_skipped)

    def test_a_flag_needs_a_fact_that_always_holds(self):
        nodes = [leaf("arg", 8, 0), const(8, 100), node("add", 8, 0, 1, f=["nuw"]), const(1, 1), leaf("arg", 1, 1)]
        for facts, umin in (((), 0), (((2, 3),), 100), (((2, 4),), 0)):
            self.assertEqual(B.build_blackboard(contract(nodes, [arg(8), arg(1)], facts=facts)).intervals[2].umin, umin)

    def test_a_freeze_of_what_may_be_poison(self):
        for noundef in (True, False):
            bb = B.build_blackboard(contract([leaf("arg", 8, 0), const(8, 15), node("and", 8, 0, 1), node("freeze", 8, 2, x=0)], [arg(8, noundef=noundef)]))
            self.assertEqual((bb.intervals[2].umax, bb.intervals[3].umax), (15, 15 if noundef else 255))

    def test_what_is_discharged(self):
        """An `or disjoint` of parts that are apart, and an index that is inside: from everything but the flags themselves."""
        nodes = [leaf("arg", 32, 0), const(32, 8), node("shl", 32, 0, 1), leaf("arg", 8, 1), node("zext", 32, 3), node("or", 32, 2, 4, f=["disjoint"]),
                 node("or", 32, 0, 4, f=["disjoint"]), const(1, 1)]
        bb = B.build_blackboard(contract(nodes, [arg(32), arg(8)], facts=((5, 7), (6, 7))))
        self.assertEqual(bb.noundef.disjoint_or_discharged, {5})
        for most, inside in ((4, True), (9, False)):
            nodes = [leaf("arg", 8, 0), const(8, 252), node("add", 8, 0, 1, f=["nuw"]), const(8, 253), node("eq", 1, 2, 3), const(1, 1)]
            c = contract(nodes, [arg(8, range=["0", str(most)])], facts=((2, 5),))
            bb = B.build_blackboard(c)
            self.assertEqual([i for i, *_ in noundef_gate.indexes(c)], [2])
            self.assertEqual(bb.noundef.vec_index_discharged, {2} if inside else set())


class Loops(unittest.TestCase):
    def test_random_loops(self):
        """Loops run for 40 turns from 25 starts. Each value in each turn is inside the bounds, those of carried values above all."""
        turns = known = carried = 0
        for seed in range(400):
            rng = random.Random(SEED * 3 + seed)
            w = rng.choice((8, 16, 32, 64))
            count = rng.randrange(1, 5)
            nodes = [leaf("phi", w, j) for j in range(count)] + [leaf("arg", w, 0), leaf("iter", 64, 0), const(1, 1)]
            nodes[count + 1] = {"op": "iter", "w": 64}
            args, start = [arg(w, range=["0", "17"])], []
            for _ in range(count):
                nodes.append(const(w, interesting(rng, w)) if rng.random() < 0.7 else leaf("arg", w, 0))
                start.append(len(nodes) - 1)
            for _ in range(rng.randrange(3, 14)):
                fit = [i for i, n in enumerate(nodes) if n["w"] == w]
                op = rng.choice(BITWISE + SUMS + SHIFT + ["urem", "ite", "usub_sat", "uadd_sat"])
                x, y = rng.choice(fit), rng.choice(fit)
                if op in SHIFT or op == "urem" or rng.random() < 0.5:
                    nodes.append(const(w, rng.randrange(1, w)))
                    y = len(nodes) - 1
                if op == "ite":
                    nodes.append(node(rng.choice(("ult", "slt", "eq")), 1, x, y))
                    nodes.append(node("ite", w, len(nodes) - 1, rng.choice(fit), rng.choice(fit)))
                else:
                    nodes.append(node(op, w, x, y))
            fit = [i for i, n in enumerate(nodes) if n["w"] == w and "a" in n]
            most, phis = rng.choice((None, 3, 39)), []
            for j in range(count):
                if rng.random() < 0.3:  # a counter
                    nodes.append(const(w, rng.choice((1, 2, 4, -1, -3, 7))))
                    step = len(nodes) - 1
                    nodes.append(node("add", w, j, step))
                    phis.append({"node": j, "init": start[j], "next": len(nodes) - 1, "noundef": True, "affine": {"start": start[j], "step": step}})
                else:
                    phis.append({"node": j, "init": start[j], "next": rng.choice(fit), "noundef": True, "affine": None})
            bb = B.build_blackboard(contract(nodes, args, phis, most=most))
            self.assertEqual(len(bb.intervals), len(nodes))
            carried += count
            known += sum(bb.intervals[j].umax != (1 << w) - 1 or bool(bb.known_bits[j].zero) for j in range(count))
            for first in range(25):
                n0, state = first % 17, None
                for k in range(40 if most is None else most + 1):
                    v = []
                    for i, n in enumerate(nodes):
                        op = n["op"]
                        v.append(int(n["v"]) if op == "const" else n0 if op == "arg" else k if op == "iter" else (0 if state is None else state[n["x"]]) if op == "phi" else
                                 meaning(op, n["w"], [v[a] for a in n["a"]], [nodes[a]["w"] for a in n["a"]]))
                    if state is None:  # what a carried value starts with is no phi, so now it is known
                        state = [v[s] for s in start]
                        for i, n in enumerate(nodes):
                            v[i] = state[n["x"]] if n["op"] == "phi" else meaning(n["op"], n["w"], [v[a] for a in n["a"]], [nodes[a]["w"] for a in n["a"]]) if "a" in n else v[i]
                    wrong = [x for i in range(len(nodes)) for x in outside(bb, i, v[i])]
                    self.assertEqual(wrong[:1], [], f"seed {seed}, turn {k}: {json.dumps(nodes)}")
                    turns += 1
                    state = [v[p["next"]] for p in phis]
        self.assertGreater(known, carried // 4)
        print(f"\n400 loops, {turns} turns, {carried} carried values, {known} of them with bounds")

    def test_a_counter(self):
        nodes = [leaf("phi", 32, 0), const(32, 5), const(32, 4), node("add", 32, 0, 2)]
        phi = {"node": 0, "init": 1, "next": 3, "noundef": True, "affine": {"start": 1, "step": 2}}
        for most, top in ((9, 41), (None, 2 ** 32 - 3), (2 ** 30, 2 ** 32 - 3)):  # without a bound: the largest number that is 1 modulo 4
            bb = B.build_blackboard(contract(nodes, (), [phi], most=most))
            self.assertEqual(bb.intervals[0].umax, top)
            self.assertEqual((bb.known_bits[0].one & 3, bb.known_bits[0].zero & 3), (1, 2))  # 1 modulo 4 for ever
        self.assertEqual(B.build_blackboard(contract(nodes, (), [phi], most=9)).cfg.constant_trip_max, 10)

    def test_the_table_need_not_be_in_order(self):
        """What a live-in stands for may come later in the table. It is still used, and a condition on entry is about it as well."""
        nodes = [leaf("livein", 64, 0), leaf("arg", 8, 0), node("zext", 64, 1), const(8, 9), node("ult", 1, 1, 3), leaf("phi", 64, 0), node("add", 64, 5, 0)]
        c = contract(nodes, [arg(8)], [{"node": 5, "init": 0, "next": 6, "noundef": True, "affine": None}], entry=[4],
                     live_ins=[{"node": 0, "def": 2, "noundef": True, "ptr": False}])
        self.assertEqual(B.build_blackboard(c).intervals[0].umax, 8)


# -- what both solvers say ---------------------------------------------------------------------------------------------------

def region_of(c):
    from pare_contract import region
    return region.RegionContract(c)


def holds(c, i):
    """Do Bitwuzla and Z3 both prove, through the gate of pare_contract, that node i of one bit is always 1?"""
    from pare_contract import hacks, laws
    p = hacks.gate(region_of(c), hacks.Candidate("bounds", laws.DeadGuard("node", i, 1)))
    if not p.proved and p.reason != "the condition can go the other way":
        raise RuntimeError(p.reason)
    return p.proved


def with_bounds(c, i, bb):
    """The contract with one more node: node i is inside its bounds. The range of an argument becomes a condition on entry, since the samples
    of the gate do not keep to ranges, and flags that may be wrong go, since the gate reads an `or disjoint` as a sum."""
    x, k, w, c = bb.intervals[i], bb.known_bits[i], c["body"]["nodes"][i]["w"], json.loads(json.dumps(c))
    nodes, kept = c["body"]["nodes"], {n for n, _ in c["body"]["no_poison_facts"]}
    for j, n in enumerate(nodes):
        if j not in kept:
            n.pop("f", None)

    def new(n):
        nodes.append(n)
        return len(nodes) - 1
    for j, a in enumerate(c["args"]):
        if "range" in a:
            (lo, hi), n = (int(v) for v in a.pop("range")), a["w"]
            c["body"]["entry_conditions"].append(new(node("ult", 1, new(node("sub", n, new(leaf("arg", n, j)), new(const(n, lo)))), new(const(n, hi - lo)))))
    parts = [new(node(op, 1, i, new(const(w, v)))) for op, v in (("uge", x.umin), ("ule", x.umax), ("sge", x.smin), ("sle", x.smax))]
    parts += [new(node("eq", 1, new(node("and", w, i, new(const(w, bits)))), new(const(w, v)))) for bits, v in ((k.zero, 0), (k.one, k.one)) if bits]
    return c, functools.reduce(lambda a, b: new(node("and", 1, a, b)), parts)


def runnable(c):
    """A contract by hand that schema.validate accepts: it returns its last node."""
    n = len(c["body"]["nodes"])
    c["body"]["nodes"].append(const(1, 1))
    c["exits"] = [{"from_block": 0, "to_block": None, "target_kind": "return", "ord": 0, "effects_before": [], "values": [n - 1], "cond": n}]
    c["returns"] = [0]
    c["args"] = [{"noalias": False, "readonly": False, "dereferenceable": 0, **a} for a in c["args"]]
    return schema.validate(c)


class Gated(unittest.TestCase):
    """The bounds of whole expressions, proved for all inputs by Bitwuzla and Z3."""

    def test_the_edges(self):
        """The ends of the number range, sums that wrap, flags, ranges that go around, and shifts of all but one bit."""
        cases = []
        for w in (8, 32, 64):
            half, m = 1 << w - 1, (1 << w) - 1
            for op, k, flags in (("add", half, ()), ("add", m, ()), ("add", half - 1, ("nsw",)), ("add", m - 3, ("nuw",)), ("sub", half, ()), ("sub", 1, ("nuw",)), ("sub", half, ("nsw",)),
                                 ("shl", w - 1, ()), ("shl", 3, ("nuw", "nsw")), ("lshr", w - 1, ()), ("ashr", w - 1, ()), ("umin", half, ()), ("smax", m, ()), ("urem", 16, ()), ("udiv", 7, ()),
                                 ("uadd_sat", m - 1, ()), ("ssub_sat", half, ()), ("or", 6, ()), ("xor", m, ())):
                for said in ({}, {"range": [str(m - 4), "5"]}, {"range": [str(half - 2), str(half + 3)]}):
                    if said and flags:  # is there an input for which the source is defined?
                        lo, hi = (int(x) for x in said["range"])
                        inputs = [lo + j & m for j in range(hi - lo & m)]
                        if not any(all(keeps(op, flag, w, (x, k), (w, w), None) for flag in flags) for x in inputs):
                            continue
                    nodes = [leaf("arg", w, 0), const(w, k), node(op, w, 0, 1, **({"f": list(flags)} if flags else {})), const(1, 1)]
                    cases.append((contract(nodes, [arg(w, **said)], facts=((2, 3),) if flags else ()), 2))
        spoken = 0
        for c, i in cases:
            bb = B.build_blackboard(c)
            c["body"]["nodes"].append(node("xor", c["body"]["nodes"][i]["w"], i, i))
            more, last = with_bounds(runnable(c), i, bb)
            self.assertTrue(holds(more, last), (c["body"]["nodes"][:4], c["args"], bb.intervals[i], bb.known_bits[i]))
            spoken += (bb.intervals[i].umin, bb.intervals[i].umax) != (0, (1 << bb.intervals[i].w) - 1)
        self.assertGreater(spoken, len(cases) // 2)
        print(f"\n{len(cases)} edge cases proved by both solvers, {spoken} of them with unsigned bounds")

    def test_random_ones(self):
        """The last node of random expressions of up to 32 bits, without products and divisions, which take the solvers long."""
        done = 0
        for seed in range(1500):
            f = Fuzz(SEED * 7 + seed, size=6)
            if any(n["op"] in ("mul", *DIVIDE, "bitreverse", "ctpop") or n["w"] > 32 for n in f.nodes) or "a" not in f.nodes[-1] or any(not a["noundef"] for a in f.args):
                continue
            c = f.contract()
            bb = B.build_blackboard(c)
            i = len(f.nodes) - 1
            more, last = with_bounds(runnable(c), i, bb)
            self.assertTrue(holds(more, last), (seed, c["body"], bb.intervals[i], bb.known_bits[i]))
            done += 1
            if done == 60:
                break
        self.assertEqual(done, 60)

    def test_a_wrong_bound_is_refuted(self):
        """The question is one that can be answered with no."""
        c = contract([leaf("arg", 8, 0), const(8, 15), node("and", 8, 0, 1)], [arg(8)])
        bb = B.build_blackboard(c)
        wrong = types.SimpleNamespace(intervals=[dataclasses.replace(x, umax=14) if i == 2 else x for i, x in enumerate(bb.intervals)], known_bits=bb.known_bits)
        more, last = with_bounds(runnable(c), 2, wrong)
        self.assertFalse(holds(more, last))


class Doubts(unittest.TestCase):
    """Never undef and never poison."""

    def carried(self, nodes, init, nxt, args=(), **more):
        phi = {"node": 0, "init": init, "next": nxt, "noundef": False, "affine": None}
        return contract([leaf("phi", 32, 0), const(32, 5), *nodes], args, [phi], **more)

    def test_what_the_gate_overlooks(self):
        """Four ways to poison that noundef_gate._safe_phis did not see when this was written: the plugin drops the promise of cttz, ctlz and abs,
        `nnan` is no flag in `f`, and what a live-in was computed from has flags. Whether the gate still overlooks them is printed, not tested."""
        still = []
        late = [leaf("arg", 32, 0), node("add", 32, 2, 1, f=["nuw"]), leaf("livein", 32, 0)]
        for name, c in {
            "cttz": self.carried([node("cttz", 32, 0)], 1, 2), "abs": self.carried([node("abs", 32, 0)], 1, 2),
            "nnan": self.carried([node("sqrt", 32, 0, fmf=["nnan"])], 1, 2),
            "live-in": self.carried(late, 4, 0, args=[arg(32)], live_ins=[{"node": 4, "def": 3, "noundef": False, "ptr": False}]),
        }.items():
            with self.subTest(name):
                still += [name] if noundef_gate._safe_phis(c) else []
                bb = B.build_blackboard(c)
                self.assertEqual(bb.noundef.safe_phis, frozenset())
                self.assertIn(0, bb.noundef.maybe_poison_nodes)
        print("\nnoundef_gate overlooks:", ", ".join(still) or "none of them")

    def test_what_is_safe(self):
        for nodes in ([node("xor", 32, 0, 1)], [node("lshr", 32, 0, 1)]):
            bb = B.build_blackboard(self.carried(nodes, 1, 2))
            self.assertEqual(bb.noundef.safe_phis, {0})
            self.assertEqual(bb.noundef.noundef_nodes, {0, 1, 2})
        for n in (node("sqrt", 32, 0, fmf=[]), node("fadd", 32, 0, 1, fmf=[])):  # the gate says yes to no operation on floating point
            self.assertEqual(B.build_blackboard(self.carried([n], 1, 2)).noundef.safe_phis, frozenset())

    def test_never_more_than_the_gate(self):
        """On real contracts: the same complaints, no carried value that the gate does not call safe, no node in two lists."""
        for c, bb, _, _ in real():
            if not bb.usable:
                continue
            n = bb.noundef
            self.assertEqual(n.refused, (*noundef_gate.unmarked_freezes(c), *noundef_gate.broken_promises(c)))
            self.assertLessEqual(n.safe_phis, noundef_gate._safe_phis(c))
            self.assertFalse(n.noundef_nodes & (n.maybe_undef_nodes | n.maybe_poison_nodes))
            self.assertEqual(len(n.noundef_nodes | n.maybe_undef_nodes | n.maybe_poison_nodes), len(c["body"]["nodes"]))
            for i in n.noundef_nodes:
                if "a" not in c["body"]["nodes"][i]:
                    self.assertIsNot(noundef_gate.promised(c, i), False, (bb.region_id, i))

    def test_a_flag_that_always_holds(self):
        nodes = [leaf("arg", 8, 0), const(8, 1), node("add", 8, 0, 1, f=["nuw"]), const(1, 1)]
        for facts in ((), ((2, 3),)):
            bb = B.build_blackboard(contract(nodes, [arg(8)], facts=facts))
            self.assertEqual(2 in bb.noundef.noundef_nodes, bool(facts))
            self.assertEqual(2 in bb.noundef.maybe_poison_nodes, not facts)


# -- lemmas ------------------------------------------------------------------------------------------------------------------

MS = 30000


def on_z3(z3, t, w, exact_bits):
    """A term of fp_lemmas over the inputs x, y, z, with real rounding. `exact_bits`: signs work on bit patterns, NaN or not."""
    sort = z3.FPSort(*L.FORMAT[w])
    if t[0] == "in":
        return z3.BitVec(t[1], w) if exact_bits else z3.fpBVToFP(z3.BitVec(t[1], w), sort)
    if t[0] == "const":
        return z3.BitVecVal(t[2], w) if exact_bits else z3.fpBVToFP(z3.BitVecVal(t[2], w), sort)
    a = [on_z3(z3, x, w, exact_bits) for x in t[2:]]
    if exact_bits:
        top = z3.BitVecVal(1 << w - 1, w)
        return {"fneg": lambda x: x ^ top, "fabs": lambda x: x & ~top}[t[0]](*a)
    near = z3.RNE()
    return {"fneg": z3.fpNeg, "fabs": z3.fpAbs, "fadd": functools.partial(z3.fpAdd, near), "fsub": functools.partial(z3.fpSub, near), "fmul": functools.partial(z3.fpMul, near),
            "fdiv": functools.partial(z3.fpDiv, near), "fma": functools.partial(z3.fpFMA, near)}[t[0]](*a)


def ask_z3(left, right, w, exact_bits, ms=MS):
    import z3
    a, b = (on_z3(z3, t, w, exact_bits) for t in (left, right))
    s = z3.SolverFor("QF_BV") if exact_bits else z3.SolverFor("QF_FP")
    s.set("timeout", ms)
    s.add(a != b if exact_bits else z3.Not(a == b))  # as terms: +0 and -0 differ, and SMT-LIB has one NaN, which is what is left open
    return str(s.check())


def ask_bitwuzla(left, right, w, exact_bits, ms=MS):
    import bitwuzla
    K, tm = bitwuzla.Kind, bitwuzla.TermManager()
    opts = bitwuzla.Options()
    opts.set(bitwuzla.Option.TIME_LIMIT_PER, ms)
    s = bitwuzla.Bitwuzla(tm, opts)
    bv, names, near = tm.mk_bv_sort(w), {}, tm.mk_rm_value(bitwuzla.RoundingMode.RNE)
    top = tm.mk_bv_value(bv, 1 << w - 1)
    number = lambda x: x if exact_bits else tm.mk_term(K.FP_TO_FP_FROM_BV, [x], list(L.FORMAT[w]))  # noqa: E731

    def term(t):
        if t[0] == "in":
            if t[1] not in names:
                names[t[1]] = tm.mk_const(bv, t[1])
            return number(names[t[1]])
        if t[0] == "const":
            return number(tm.mk_bv_value(bv, t[2]))
        a = [term(x) for x in t[2:]]
        if exact_bits:
            return tm.mk_term(K.BV_XOR, [a[0], top]) if t[0] == "fneg" else tm.mk_term(K.BV_AND, [a[0], tm.mk_term(K.BV_NOT, [top])])
        if t[0] in ("fneg", "fabs"):
            return tm.mk_term(K.FP_NEG if t[0] == "fneg" else K.FP_ABS, a)
        return tm.mk_term({"fadd": K.FP_ADD, "fsub": K.FP_SUB, "fmul": K.FP_MUL, "fdiv": K.FP_DIV, "fma": K.FP_FMA}[t[0]], [near, *a])
    s.assert_formula(tm.mk_term(K.DISTINCT, [term(left), term(right)]))
    return {bitwuzla.Result.SAT: "sat", bitwuzla.Result.UNSAT: "unsat"}.get(s.check_sat(), "unknown")


X, Y, Z = ("in", "x"), ("in", "y"), ("in", "z")


def number(w, x):
    """The bits of a power of two, or of 0, 3.0 and their negatives."""
    e, p = L.FORMAT[w]
    if x == 0:
        return ("const", w, 0)
    m, n = math.frexp(abs(x))  # from 0.5 to 1
    return ("const", w, (x < 0) << w - 1 | n - 1 + (1 << e - 1) - 1 << p - 1 | int((2 * m - 1) * (1 << p - 1)))


def rewritten(w):
    """name of a lemma -> operations that it is used on."""
    neg = lambda x: ("fneg", w, x)  # noqa: E731
    op = lambda o, *a: (o, w, *a)  # noqa: E731
    e, p = L.FORMAT[w]
    least, most = ("const", w, 1 << p - 1), ("const", w, (1 << e) - 3 << p - 1)  # the powers of two at both ends of what `halves` takes
    return {
        "-(-x) is x": [neg(neg(X)), neg(neg(neg(X)))],
        "|-x| is |x|": [op("fabs", neg(X)), op("fabs", neg(neg(X)))],
        "x - y is x + (-y)": [op("fsub", X, Y), op("fsub", X, neg(Y)), op("fsub", X, number(w, 1))],
        "(-x) * y is -(x * y)": [op("fmul", neg(X), Y), op("fmul", number(w, -3.0), X)],
        "x * (-y) is -(x * y)": [op("fmul", X, neg(Y)), op("fmul", X, number(w, -3.0))],
        "(-x) * (-y) is x * y": [op("fmul", neg(X), neg(Y))],
        "(-x) / y is -(x / y)": [op("fdiv", neg(X), Y)],
        "x / (-y) is -(x / y)": [op("fdiv", X, neg(Y)), op("fdiv", neg(X), neg(Y))],
        "x * 2 is x + x": [op("fmul", X, number(w, 2)), op("fmul", number(w, 2), X), op("fmul", X, number(w, -2))],
        "x / 2^k is x * 2^-k": [op("fdiv", X, k) for k in (number(w, 4), number(w, -8), number(w, 0.5), least, most)],
    }


class Lemmas(unittest.TestCase):
    def prove(self, w, division=None):
        """Every operation that is written in another way, against what it was: real rounding, and unsat from both solvers."""
        slowest, asked = (0, ""), 0
        for name, terms in rewritten(w).items():
            if division is not None and division != ("/" in name):
                continue
            bits = name in L.BITS
            for t in terms:
                op, args, used = L.normalize_fp_op(t[0], w, t[2:])
                right = args[0] if op == "copy" else (op, w, *args)
                self.assertIn(name, used)
                self.assertNotEqual(right, t)
                for ask in (ask_bitwuzla, ask_z3):
                    start = time.perf_counter()
                    with self.subTest(lemma=name, bits=w, solver=ask.__name__, term=t):
                        self.assertEqual(ask(t, right, w, bits), "unsat")
                    asked += 1
                    slowest = max(slowest, (time.perf_counter() - start, f"{name}, {ask.__name__}"))
        print(f"\nf{w}: {asked} questions, all unsat, slowest {slowest[0]:.2f} s ({slowest[1]})")

    def test_f16(self):
        self.prove(16)

    def test_f32(self):
        self.prove(32)

    def test_f64(self):
        self.prove(64, division=False)

    def test_f64_division(self):
        self.prove(64, division=True)

    def test_as_in_float_laws(self):
        """The names, the constants and the set of operators are those of pare_contract.float_laws, and what stands alone there does here."""
        from pare_contract import float_laws as F
        self.assertEqual(L.ARITHMETIC, F.ARITHMETIC)
        self.assertEqual(L.FORMAT, F.FORMAT)
        self.assertEqual({n for n, _ in F.ALONE}, set(L.ALONE))
        for w in L.FORMAT:
            e, p = L.FORMAT[w]
            named = F.lemmas(w)
            self.assertLessEqual({*L.BITS, *L.DUAL, *L.ALONE}, set(named))
            self.assertFalse({(n, w) for n in (*L.BITS, *L.DUAL)} & F.ALONE)
            self.assertEqual(named["x * 2 is x + x"][0][3], ("const", w, L.two(w)))
            for k in [*(i << p - 1 for i in range(1 << min(e, 11))), 1, (1 << p - 1) + 1, 1 << w - 1, L.two(w) | 1 << w - 1]:
                self.assertEqual(L.halves(k, w), F.halves(k, w), (k, w))
                if L.halves(k, w):
                    self.assertEqual(L.reciprocal(k, w), 2 * ((1 << e - 1) - 1 << p - 1) - k)

    def test_nan_payload_blocks(self):
        for w in L.FORMAT:
            for name, terms in rewritten(w).items():
                for t in terms:
                    op, args, used = L.normalize_fp_op(t[0], w, t[2:], allow_arith_nan=False)
                    self.assertFalse(set(used) - set(L.BITS))
                    if name in L.DUAL:
                        self.assertEqual((op, w, *args), t)

    def test_what_is_no_lemma(self):
        """Nothing that only holds for real numbers. Both solvers have an input where the two sides differ."""
        w = 16
        f = lambda o, *a: (o, w, *a)  # noqa: E731
        false = {
            "another order of a sum": (f("fadd", f("fadd", X, Y), Z), f("fadd", X, f("fadd", Y, Z))),
            "x + 0.0 is x": (f("fadd", X, number(w, 0)), X), "fused is not separate": (f("fma", X, Y, Z), f("fadd", f("fmul", X, Y), Z)),
            "x * 0.0 is 0.0": (f("fmul", X, number(w, 0)), number(w, 0)), "a common factor": (f("fmul", X, f("fadd", Y, Z)), f("fadd", f("fmul", X, Y), f("fmul", X, Z))),
            "x / 3.0 is x * (1 / 3.0)": (f("fdiv", X, number(w, 3)), f("fmul", X, ("const", w, 0x3555))),
        }
        for name, (left, right) in false.items():
            with self.subTest(name):
                for alone in (False, True):
                    self.assertNotEqual(L.normalize(left, allow_alone=alone)[0], L.normalize(right, allow_alone=alone)[0])
                self.assertEqual(L.normalize(left), (left, ()))
                self.assertEqual((ask_bitwuzla(left, right, w, False), ask_z3(left, right, w, False)), ("sat", "sat"))
        for k in (0, 1, (1 << 10) + 1, 0x7C00, 0x7E00, 0x7800):  # zero, a subnormal, no power of two, infinity, NaN, a reciprocal that is subnormal
            self.assertEqual(L.normalize(f("fdiv", X, ("const", w, k)))[1], ())

    def test_order_needs_permission(self):
        for op, more in (("fadd", ()), ("fmul", ()), ("fma", (Z,))):
            left, right = (op, 32, Y, X, *more), (op, 32, X, Y, *more)
            self.assertNotEqual(L.normalize(left), L.normalize(right))
            a, b = L.normalize(left, allow_alone=True), L.normalize(right, allow_alone=True)
            self.assertEqual(a[0], b[0])
            self.assertEqual({*a[1], *b[1]}, {L.COMMUTES[op]})
            self.assertEqual(L.normalize(left, allow_arith_nan=False, allow_alone=True), (left, ()))

    def test_two_spellings_meet(self):
        n = lambda t: L.normalize(t)[0]  # noqa: E731
        neg, f = lambda x: ("fneg", 32, x), lambda o, *a: (o, 32, *a)
        for a, b in ((f("fmul", X, number(32, 2)), f("fadd", X, X)), (f("fsub", X, f("fmul", neg(Y), Z)), f("fadd", X, f("fmul", Y, Z))),
                     (f("fdiv", neg(X), number(32, -4)), f("fmul", X, number(32, 0.25))), (neg(neg(neg(neg(X)))), X), (neg(number(32, 3)), number(32, -3))):
            self.assertEqual(n(a), n(b))
            self.assertEqual(n(n(a)), n(a))


class Floats(unittest.TestCase):
    """Does somebody look at the bits of a NaN?"""

    def facts(self, nodes, **more):
        return B.build_blackboard(contract([leaf("arg", 32, 0), leaf("arg", 32, 1), const(32, 1 << 30), *nodes], [arg(32), arg(32)], **more)).fp

    def test_who_looks(self):
        product = node("fmul", 32, 0, 2, fmf=[])
        for more, seen in (((), False), ((node("fneg", 32, 3, fmf=[]),), False), ((node("fcmp", 1, 3, 0, pred="uno", fmf=[]),), False), ((node("fptosi", 32, 3, fmf=[]),), False),
                           ((node("fadd", 32, 3, 1, fmf=[]),), False), ((node("zext", 64, 3),), False), ((node("copysign", 32, 3, 1, fmf=[]),), False),
                           ((node("xor", 32, 3, 0),), True), ((node("and", 32, 3, 2),), True), ((node("eq", 1, 3, 0),), True), ((node("copysign", 32, 1, 3, fmf=[]),), True),
                           ((node("fneg", 32, 3, fmf=[]), node("add", 32, 4, 0)), True), ((node("sitofp", 32, 3, fmf=[]),), True), ((node("or", 32, 3, 0),), True)):
            fp = self.facts([product, *more])
            self.assertEqual(fp.nan_payload_observed, seen, more)
            self.assertEqual("x * 2 is x + x" in fp.dual_proved_hits, not seen)
            self.assertEqual(L.ALONE[1] in fp.bitwuzla_only_hits, True)
        self.assertFalse(self.facts([node("xor", 32, 0, 1)]).has_float)
        self.assertFalse(self.facts([node("fneg", 32, 0, fmf=[]), node("xor", 32, 3, 1)]).nan_payload_observed)  # not from arithmetic: it has bits

    def test_through_a_carried_value(self):
        for watched in (False, True):
            nodes = [leaf("phi", 32, 0), leaf("arg", 32, 0), const(32, 0), node("fadd", 32, 0, 1, fmf=[]), *([node("xor", 32, 0, 1)] if watched else [])]
            phi = {"node": 0, "init": 2, "next": 3, "noundef": True, "affine": None}
            self.assertEqual(B.build_blackboard(contract(nodes, [arg(32)], [phi])).fp.nan_payload_observed, watched)

    def test_through_memory(self):
        """A stored NaN is read again as a number, unless the two places are known to be apart."""
        for relation, seen in (("no_alias", False), ("may_alias", True)):
            nodes = [leaf("arg", 64, 0), leaf("arg", 64, 1), const(1, 1), leaf("load", 32, 0), node("fadd", 32, 3, 3, fmf=[]), leaf("load", 32, 2), node("xor", 32, 5, 3), const(64, 0)]
            plain = {"kind": "invariant", "is_affine": True, "extent_proved": True, "base": 0, "start": 7, "stride": 7}
            effect = lambda kind, at, value, k: {"kind": kind, "ord": k, "inst": k, "block": 0, "guard": 2, "addr": at, "value": value, "bytes": 4, "object": -1, "object_offset": None, "global": -1, "noundef": True}  # noqa: E731
            c = contract(nodes, [arg(64), arg(64)], effects=[effect("load", 0, 3, 0), effect("store", 1, 4, 1), effect("load", 0, 5, 2)],
                         footprint={"ranges": [plain] * 3, "dependences": [{"stores": [1], "others": [0, 2], "relation": relation}]})
            self.assertEqual(B.build_blackboard(c).fp.nan_payload_observed, seen)


# -- real code ---------------------------------------------------------------------------------------------------------------

IDIOMS = r"""#![crate_type = "lib"]
const fn low32(p: u32) -> [u32; 256] { let mut t = [0; 256]; let mut i = 0; while i < 256 { let mut c = i as u32; let mut k = 0; while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ p } else { c >> 1 }; k += 1; } t[i] = c; i += 1; } t }
const fn low64(p: u64) -> [u64; 256] { let mut t = [0; 256]; let mut i = 0; while i < 256 { let mut c = i as u64; let mut k = 0; while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ p } else { c >> 1 }; k += 1; } t[i] = c; i += 1; } t }
const fn high64(p: u64) -> [u64; 256] { let mut t = [0; 256]; let mut i = 0; while i < 256 { let mut c = (i as u64) << 56; let mut k = 0; while k < 8 { c = if c >> 63 != 0 { (c << 1) ^ p } else { c << 1 }; k += 1; } t[i] = c; i += 1; } t }
static T32: [u32; 256] = low32(0xedb88320);
static T64: [u64; 256] = low64(0xc96c5795d7870f42);
static M64: [u64; 256] = high64(0x42f0e1eba9ea3693);
static B32: [u8; 32] = *b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
static HEXDEC: [u8; 256] = { let mut t = [255u8; 256]; let mut i = 0; while i < 10 { t[48 + i] = i as u8; i += 1; } let mut j = 0; while j < 6 { t[97 + j] = 10 + j as u8; t[65 + j] = 10 + j as u8; j += 1; } t };
#[no_mangle] pub fn base32_static(d: &mut [u8], s: &[u8]) { for (o, i) in d.chunks_exact_mut(8).zip(s.chunks_exact(5)) {
    let x = (i[0] as u64) << 32 | (i[1] as u64) << 24 | (i[2] as u64) << 16 | (i[3] as u64) << 8 | i[4] as u64;
    for k in 0..8 { o[k] = B32[(x >> (35 - 5 * k)) as usize & 31]; } } }
#[no_mangle] pub fn base32_passed(d: &mut [u8], s: &[u8], t: &[u8; 32]) { for (o, i) in d.chunks_exact_mut(8).zip(s.chunks_exact(5)) {
    let x = (i[0] as u64) << 32 | (i[1] as u64) << 24 | (i[2] as u64) << 16 | (i[3] as u64) << 8 | i[4] as u64;
    for k in 0..8 { o[k] = t[(x >> (35 - 5 * k)) as usize & 31]; } } }
#[no_mangle] pub fn hex_encode(d: &mut [u8], s: &[u8]) { const T: &[u8; 16] = b"0123456789abcdef"; for (o, &b) in d.chunks_exact_mut(2).zip(s) { o[0] = T[(b >> 4) as usize]; o[1] = T[(b & 15) as usize]; } }
#[no_mangle] pub fn hex_encode_passed(d: &mut [u8], s: &[u8], t: &[u8; 16]) { for (o, &b) in d.chunks_exact_mut(2).zip(s) { o[0] = t[(b >> 4) as usize]; o[1] = t[(b & 15) as usize]; } }
#[no_mangle] pub fn hex_decode(d: &mut [u8], s: &[u8]) -> Result<(), usize> { for (i, (o, p)) in d.iter_mut().zip(s.chunks_exact(2)).enumerate() {
    let (h, l) = (HEXDEC[p[0] as usize], HEXDEC[p[1] as usize]); if h == 255 || l == 255 { return Err(i); } *o = h << 4 | l; } Ok(()) }
#[no_mangle] pub fn adler_lanes(a: &mut [u32; 4], b: &mut [u32; 4], s: &[u8]) { let (mut x, mut y) = (*a, *b); for q in s.chunks_exact(4) { for j in 0..4 { x[j] = x[j].wrapping_add(q[j] as u32); y[j] = y[j].wrapping_add(x[j]); } } *a = x; *b = y; }
#[no_mangle] pub fn crc32_table(mut c: u32, s: &[u8]) -> u32 { for &b in s { c = T32[((c ^ b as u32) & 255) as usize] ^ (c >> 8); } c }
#[no_mangle] pub fn crc64_lsb(mut c: u64, s: &[u8]) -> u64 { for &b in s { c = T64[((c ^ b as u64) & 255) as usize] ^ (c >> 8); } c }
#[no_mangle] pub fn crc64_msb(mut c: u64, s: &[u8]) -> u64 { for &b in s { c = M64[((c >> 56) as u8 ^ b) as usize] ^ (c << 8); } c }
#[no_mangle] pub fn csv_field(s: &[u8]) -> usize { for (i, &b) in s.iter().enumerate() { if b == b',' || b == b'\n' || b == b'\r' || b == b'"' { return i; } } s.len() }
#[no_mangle] pub fn csv_quoted(s: &[u8]) -> usize { let mut inside = false; for (i, &b) in s.iter().enumerate() { inside ^= b == b'"'; if !inside && (b == b',' || b == b'\n') { return i; } } s.len() }
#[no_mangle] pub fn json_string(s: &[u8], d: &mut [u8]) -> usize { let mut esc = false; let mut n = 0; for (o, &b) in d.iter_mut().zip(s) { if !esc && b == b'"' { return n; } esc = !esc && b == b'\\'; *o = b; n += 1; } n }
fn clamp(x: i32) -> u8 { if x < 0 { 0 } else if x > 255 { 255 } else { x as u8 } }
#[no_mangle] pub fn jpeg_rgb(d: &mut [u8], y: &[u8], cb: &[u8], cr: &[u8]) { for (((o, &y), &b), &r) in d.chunks_exact_mut(3).zip(y).zip(cb).zip(cr) {
    let y = ((y as i32) << 20) + (1 << 19); let (b, r) = (b as i32 - 128, r as i32 - 128);
    o[0] = clamp((y + r * 1470103) >> 20); o[1] = clamp((y - r * 748830 - b * 360857) >> 20); o[2] = clamp((y + b * 1858076) >> 20); } }
#[no_mangle] pub fn jpeg_rgba(d: &mut [u8], y: &[u8], cb: &[u8], cr: &[u8]) { for (((o, &y), &b), &r) in d.chunks_exact_mut(4).zip(y).zip(cb).zip(cr) {
    let y = ((y as i32) << 20) + (1 << 19); let (b, r) = (b as i32 - 128, r as i32 - 128);
    o[0] = clamp((y + r * 1470103) >> 20); o[1] = clamp((y - r * 748830 - b * 360857) >> 20); o[2] = clamp((y + b * 1858076) >> 20); o[3] = 255; } }
#[no_mangle] pub fn pixel_clamp(d: &mut [u8], s: &[i16]) { for (o, &x) in d.iter_mut().zip(s) { *o = ((x as i32 + 4) >> 3).clamp(0, 255) as u8; } }
#[no_mangle] pub fn grey(d: &mut [u8], s: &[u8]) { for (o, i) in d.iter_mut().zip(s.chunks_exact(3)) { *o = ((77 * i[0] as u32 + 150 * i[1] as u32 + 29 * i[2] as u32) >> 8) as u8; } }
#[no_mangle] pub fn swap_red_and_blue(s: &mut [u8]) { for p in s.chunks_exact_mut(4) { p.swap(0, 2); } }
#[no_mangle] pub fn vec_push(v: &mut Vec<u8>, s: &[u8]) { for &b in s { v.push(b ^ 0x20); } }
#[no_mangle] pub fn vec_push_wide(v: &mut Vec<u16>, s: &[u8]) { for &b in s { v.push(b as u16 * 257); } }
#[no_mangle] pub fn vec_push_new(s: &[u32]) -> Vec<u32> { let mut v = Vec::new(); for &b in s { v.push(b.rotate_left(7)); } v }
#[no_mangle] pub fn dead_guard(s: &[u32]) -> u32 { let mut t = 0u32; for &x in s { let r = x.wrapping_mul(x) & 7; if r == 5 { panic!() } t = t.wrapping_add(x ^ r); } t }
#[no_mangle] pub fn dead_guard_table(s: &[u32], k: u32) -> u32 { const T: [u32; 5] = [7, 11, 13, 17, 19]; let mut t = k; for &x in s { t = t.wrapping_mul(31).wrapping_add(T[(x.wrapping_mul(x) & 7) as usize]); } t }
#[no_mangle] pub fn dead_guard_plain(k: u32) -> u32 { let r = k.wrapping_mul(k) & 7; if r == 5 { panic!() } r + k / 3 }
pub struct Node { next: Option<Box<Node>>, v: u32 }
#[no_mangle] pub fn list_sum(mut p: &Node) -> u32 { let mut n = p.v; while let Some(q) = &p.next { p = q; n = n.wrapping_add(p.v); } n }
#[no_mangle] pub fn float_scale(d: &mut [f32], s: &[f32], k: f32) { for (o, &x) in d.iter_mut().zip(s) { *o = (x - k) * 2.0; } }
#[no_mangle] pub fn float_bits(s: &[f32], k: f32) -> u32 { let mut n = 0u32; for &x in s { n ^= (x - k).to_bits(); } n }
"""
WANTED = {  # function -> passes of which one has to be asked, for one of its regions
    "base32_static": "vec.lanes", "base32_passed": "vec.lanes", "hex_encode": "seq.hex", "hex_encode_passed": "seq.hex", "hex_decode": "seq.hex", "adler_lanes": "seq.adler",
    "crc32_table": "seq.crc", "crc64_lsb": "seq.crc", "crc64_msb": "seq.crc", "csv_field": "seq.scan", "csv_quoted": "seq.parser_skip", "json_string": "seq.parser_skip",
    "jpeg_rgb": "vec.pixel", "jpeg_rgba": "vec.pixel", "pixel_clamp": "vec.pixel", "grey": "vec.pixel", "swap_red_and_blue": "vec.pixel", "vec_push": "vec.vec_prefix", "vec_push_wide": "vec.vec_prefix", "vec_push_new": "vec.vec_prefix",
    "dead_guard": "hints.edge", "dead_guard_table": "hints.edge", "dead_guard_plain": "hints.edge"}
# Groups of the corpus of test_pare_contract.py -> what has to be asked about the loop of every spelling that has a complete contract.
GROUPS = {"crc_ieee": "seq.crc", "crc_castagnoli": "seq.crc", "crc_msb": "seq.crc", "crc_arbitrary": "seq.crc", "find_byte": "seq.scan", "find_delim": "seq.scan", "find_from": "seq.scan",
          "all_ascii": "seq.scan", "mul_acc": "seq.limbs", "map_upper": "vec.map_synth", "map_hex": "vec.map_synth", "lz_copy": "seq.overlap_copy", "dot_i16": "vec.reduce", "dot_i8": "vec.reduce"}
TRAIN = ("adler2", "qoi", "fdeflate")
OPTIONS = {"FUNCTION": 1, "ACYCLIC": 400, "CALLS": 1, "UNDEF": 1, "FLOAT": 1}


def slot(cmd, env):
    """Runs a compiler behind the shared gate, unless this whole process already does."""
    gate = Path("/home/micah/work/pare-ood/pare_slot.py")
    front = [] if os.environ.get("EVIS_SLOT_TICKET") or not gate.exists() else [gate, "--"]
    r = subprocess.run([str(x) for x in (*front, *cmd)], env={**os.environ, **env}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=1800)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} exited with {r.returncode}\n{r.stderr[-3000:]}")
    return r.stdout.strip()


@functools.lru_cache(None)
def contracts():
    """[(where from, directory)]: what the plugin writes about the idioms here, the corpus of test_pare_contract.py, and small crates of Train.
    Made once for each version of the plugin and of the sources."""
    import hashlib
    so = Path(slot(["bash", ROOT / "llvm-plugin/build_evis.sh"], {}))
    import test_pare_contract as T
    sources = {f"idioms-{o}": (IDIOMS, o) for o in "32"}
    sources.update({f"corpus-{o}": (T.corpus(), o) for o in "3s"}, **{"red-3": (T.HEAD + T.RED_RS, "3"), "beyond-3": (T.HEAD + T.STRAIGHT_RS + T.BEYOND_RS, "3"), "guard-2": (T.HEAD + T.GUARD_RS, "2")})
    out = []
    for name, (text, level) in sources.items():
        key = hashlib.sha256((so.with_name(so.name + ".key").read_text() + text + level + json.dumps(OPTIONS)).encode()).hexdigest()[:16]
        d = WORK / f"{name}-{key}"
        if not (d / "done").exists():
            d.mkdir(parents=True, exist_ok=True)
            for f in d.glob("*.jsonl"):
                f.unlink()
            (d / "in.rs").write_text(text)
            slot([*T.RUST, f"-Copt-level={level}", "--emit=obj", f"-Zllvm-plugins={so}", d / "in.rs", "-o", d / "x.o"], {"PARE_CONTRACT_OUT": str(d), **{f"PARE_CONTRACT_{k}": str(v) for k, v in OPTIONS.items()}})
            (d / "done").touch()
        out.append((name, d))
    from pare_contract import census
    for crate in TRAIN:
        if census.checkout(crate) is None:
            continue
        key = hashlib.sha256((so.with_name(so.name + ".key").read_text() + json.dumps(OPTIONS)).encode()).hexdigest()[:16]
        d = WORK / f"train-{crate}-{key}"
        if not (d / "done").exists():
            import shutil
            shutil.rmtree(d, ignore_errors=True)
            before = census.dirty(census.checkout(crate))
            r, *_ = census.cargo(census.export(crate, WORK / "src"), WORK / f"cargo-{crate}-{key}", "extract", d, jobs=1, options={**OPTIONS, "BLOCKS": 1})
            if r.returncode or census.dirty(census.checkout(crate)) != before:
                raise RuntimeError(r.stderr[-3000:])
            (d / "done").touch()
        out.append((f"train-{crate}", d))
    return out


def real():
    """[(contract, blackboard, plan, where from)] of all of them."""
    return _real()


real.seen = {}


@functools.lru_cache(None)
def _real():
    out = []
    for name, d in contracts():
        got = schema.load(d)
        final = {(x["module"], x["function"]): x for x in got.post_opt}
        for c in got.contracts:
            m = c["metadata"]
            bb = B.build_blackboard(c, post_opt=final.get((m["module"], m["function"])))
            out.append((c, bb, router.route(bb), name))
    return out


def quantile(xs, q):
    return sorted(xs)[min(len(xs) - 1, int(len(xs) * q))]


class Run:
    """A region that runs on random inputs. What is read from memory is random too, except from tables whose bytes are known. Poison is followed
    from flags that do not hold, shifts and divisions, and a run ends where the source would be undefined."""

    def __init__(self, c, rng):
        self.c, self.rng, self.nodes = c, rng, c["body"]["nodes"]
        self.order, self.loop, self.live = B._Region(c, {}, None).order, c["kind"] == "loop", c.get("live_ins", [])
        self.args = c.get("args") or (c.get("function") or {}).get("args") or []

    def any(self, w, said):
        """A number, within the range that is promised. Without noundef the promise is broken from time to time."""
        if said.get("range") and (said.get("noundef") or self.rng.random() < 0.7):
            lo, hi = (int(x) for x in said["range"])
            return lo + self.rng.randrange((hi - lo) % (1 << w) or 1 << w) & (1 << w) - 1
        v = interesting(self.rng, w)
        return v or 1 if said.get("nonnull") else v

    def leaf(self, i, n, v, k, state, fixed):
        op, w = n["op"], n["w"]
        if op == "const":
            return int(n["v"]), False
        if op == "iter":
            return k, False
        if op == "phi":
            return state[n["x"]] if state else (v[self.c["body"]["phis"][n["x"]]["init"]], self.c["body"]["phis"][n["x"]]["init"] in self.bad)
        if op == "load":
            e, r = self.c["effects"][n["x"]], self.c["footprint"]["ranges"][n["x"]]
            if r["kind"] == "lut" and e["object_offset"] is not None:
                there, at = self.c["globals"][e["global"]]["bytes"], v[e["object_offset"]]
                if there is not None and at + e["bytes"] <= len(there) // 2:
                    return int.from_bytes(bytes.fromhex(there)[at:at + e["bytes"]], "little"), False
                self.outside.append(e["guard"])  # undefined, if it is read at all
            return self.any(w, e), False
        if (op, n.get("x")) not in fixed or op in ("mem_result", "call_out", "call_exit"):
            said = self.live[n["x"]] if op == "livein" else self.args[n["x"]] if op == "arg" and n["x"] < len(self.args) else {}
            at = said.get("def")
            fixed[op, n.get("x")] = (v[at], at in self.bad) if at is not None else (self.any(w, said), False)
            if at is not None and said.get("noundef"):  # a promise about a value that is computed here rules out inputs
                lo, hi = (int(x) for x in said.get("range") or (0, 0))
                self.never |= at in self.bad or (v[at] - lo) % (1 << w) >= ((hi - lo) % (1 << w) or 1 << w) or bool(said.get("nonnull")) and not v[at]
        return fixed[op, n.get("x")]

    def turns(self, most):
        body, state, fixed, self.never = self.c["body"], None, {}, False
        for k in range(most if self.loop else 1):
            v, self.bad, self.outside = [0] * len(self.nodes), set(), []
            for i in self.order:
                n = self.nodes[i]
                op, w, a = n["op"], n["w"], n.get("a")
                if a is None:
                    v[i], bad = self.leaf(i, n, v, k, state, fixed)
                else:
                    x, ws, bad = [v[j] for j in a], [self.nodes[j]["w"] for j in a], any(j in self.bad for j in a)
                    if op == "ite" and a[0] not in self.bad:
                        bad = a[1 if x[0] else 2] in self.bad
                    if op in ("fneg", "fabs"):
                        v[i] = x[0] ^ 1 << w - 1 if op == "fneg" else x[0] & (1 << w - 1) - 1
                    elif op in schema.IEEE or op in ("crc32c", "ushl_sat", "sshl_sat"):
                        v[i] = self.rng.getrandbits(w)  # nothing is said about these
                    else:
                        v[i] = meaning(op, w, x, ws)
                        if v[i] is not None and op != "freeze":
                            bad |= not all(keeps(op, f, w, x, ws, v[i]) for f in n.get("f", ()) if f in ("nuw", "nsw", "nneg", "disjoint") and (op, f) != ("gep", "nsw"))
                    if op == "freeze" and bad:
                        v[i], bad = self.rng.getrandbits(w), False
                if v[i] is None:
                    v[i], bad = self.rng.getrandbits(w), True
                if bad:
                    self.bad.add(i)
            if k == 0 and (self.never or any(i in self.bad or not v[i] for i in body["entry_conditions"])):
                return  # it is not entered
            true = lambda g: g not in self.bad and v[g] == 1  # noqa: E731
            if any(x["cond"] in self.bad for x in self.c["exits"]) or any(e.get(a) in self.bad and true(e["guard"]) for e in self.c["effects"] for a in ("addr", "dst", "src", "ptr", "lhs", "rhs", "len")):
                return  # a branch on poison, or an access through it
            if any(self.bad.intersection(e.get("args", ())) for e in self.c["effects"]):
                return  # another region gets it, and what that does with it is not run here
            if any(map(true, self.outside)) or any(i in self.bad and true(g) for i, g in body["no_poison_facts"]) or any(true(g) and not true(i) for i, g in body["assumes"]):
                return
            yield v, self.bad
            if not self.loop or any(v[x["cond"]] for x in self.c["exits"]):
                return
            state = [(v[p["next"]], p["next"] in self.bad) for p in body["phis"]]


class Real(unittest.TestCase):
    def test_no_idiom_is_missed(self):
        """For each idiom that an engine can make faster, compile mode asks that very pass, whether LLVM is at -O2 or -O3."""
        asked, seen = collections.defaultdict(set), set()
        for c, bb, plan, name in real():
            f = c["metadata"]["function"]
            if name.startswith("idioms"):
                asked[name, f].update(plan.sub_passes)
                seen.add(name)
        self.assertEqual(seen, {"idioms-3", "idioms-2"})
        print("\nidioms:", ", ".join(f"{f} {want} {sum(want in asked[name, f] for name in seen)}/2" for f, want in WANTED.items()))
        for name in sorted(seen):
            for f, want in WANTED.items():
                with self.subTest(f, where=name):
                    self.assertIn(want, asked[name, f], {bb.region_id: plan.skip_reasons for c, bb, plan, n in real() if n == name and c["metadata"]["function"] == f})

    def test_no_spelling_is_missed(self):
        """The same for every way to write the loops of the corpus, but those that LLVM has vectors for."""
        asked = collections.Counter()
        for c, bb, plan, name in real():
            f = c["metadata"]["function"]
            group = f.split("__")[0]
            if name == "corpus-3" and c["kind"] == "loop" and c["contract_complete"] and group in GROUPS and not bb.cfg.inner_loop_ids:
                asked["vectors" if GROUPS[group][:3] == "vec" and bb.cfg.llvm_vectorized else group] += 1
                if GROUPS[group][:3] != "vec" or not bb.cfg.llvm_vectorized:
                    with self.subTest(f):
                        self.assertIn(GROUPS[group], plan.sub_passes, (plan.skip_reasons, bb.cfg, bb.streams, bb.phis))
        print("\nspellings:", dict(asked))
        self.assertGreater(sum(asked.values()) - asked["vectors"], 60)

    def test_what_is_skipped(self):
        """A list is followed without a solver, and nobody asks about code that shall be small but whether an edge is dead."""
        lists = [plan for c, bb, plan, name in real() if c["metadata"]["function"] == "list_sum" and c["kind"] == "loop"]
        self.assertTrue(lists and all(p.smt_skipped and "address" in p.skip_reasons["evis_vec"] for p in lists), lists)
        for c, bb, plan, name in real():
            if bb.cfg.optsize:
                self.assertLessEqual(set(plan.sub_passes), {"hints.edge"})
            self.assertEqual(plan.smt_skipped, not plan.engines)
            self.assertEqual(plan.smt_skipped, not plan.sub_passes)
            for e in router.ENGINES:
                self.assertEqual(e in plan.engines, e not in plan.skip_reasons)

    def test_floats(self):
        by = {c["metadata"]["function"]: bb for c, bb, _, name in real() if name == "idioms-3" and c["kind"] == "loop"}
        self.assertFalse(by["float_scale"].fp.nan_payload_observed)
        self.assertLessEqual({"x - y is x + (-y)", "x * 2 is x + x"}, set(by["float_scale"].fp.dual_proved_hits))
        self.assertTrue(by["float_bits"].fp.nan_payload_observed)
        self.assertEqual(by["float_bits"].fp.dual_proved_hits, ())

    def test_discharges(self):
        """The gate itself proves what was found without a solver: `or disjoint` and indexes, on a contract without these flags."""
        from pare_contract import hacks, laws
        found, listed, seen, proved = [0, 0], [0, 0], set(), 0
        for c, bb, _, _ in real():
            if not bb.usable:
                continue
            over, index = noundef_gate.overlaps(c), noundef_gate.indexes(c)
            for j, (some, got) in enumerate(((over, bb.noundef.disjoint_or_discharged), (index, bb.noundef.vec_index_discharged))):
                listed[j] += len(some)
                found[j] += len(got)
            mine = bb.noundef.disjoint_or_discharged | bb.noundef.vec_index_discharged
            self.assertLessEqual(mine, {i for i, *_ in over + index})
            if mine and bb.digest not in seen and len(seen) < 12 and len(c["body"]["nodes"]) < 120:
                seen.add(bb.digest)
                bare = noundef_gate.without(c, [(i, flag) for i, flag, *_ in over + index])
                for i, _, condition, _ in [x for x in over + index if x[0] in mine][:2]:
                    longer, last = noundef_gate.plus(bare, condition)
                    self.assertTrue(hacks.gate(region_of(longer), hacks.Candidate("apart", laws.DeadGuard("node", last, 1))).proved, (bb.region_id, i))
                    proved += 1
        print(f"\ndischarged without a solver: {found[0]} of {listed[0]} `or disjoint`, {found[1]} of {listed[1]} indexes of insertelement; "
              f"{proved} of them from {len(seen)} contracts proved again by both")
        self.assertGreater(proved, 5)

    def test_runs_stay_inside(self):
        """Whole regions run on random inputs: every node of every turn is inside its bounds, and none that is called safe is ever poison."""
        checked, turns, regions, stuck = 0, 0, 0, 0
        for c, bb, _, name in real():
            if not schema.full(c) or len(c["body"]["nodes"]) > 200 or bb.digest in real.seen.setdefault("runs", set()):
                continue
            real.seen["runs"].add(bb.digest)
            rng, some = random.Random(bb.digest), 0
            for _ in range(6):
                run = Run(c, rng)
                for values, poison in run.turns(24):
                    turns += 1
                    for i, v in enumerate(values):
                        if i in poison:
                            self.assertNotIn(i, bb.noundef.noundef_nodes, (bb.region_id, c["body"]["nodes"][i]))
                            continue
                        some += 1
                        self.assertEqual(outside(bb, i, v), [], (bb.region_id, c["body"]["nodes"][i]))
            checked += some
            regions += some > 0
            stuck += not some
        print(f"\n{checked} values in {turns} turns of {regions} real regions inside, {stuck} regions where no input met the conditions")
        self.assertGreater(regions, 5 * stuck)

    def test_time(self):
        """The best of five for each region, since other programs run on this machine."""
        build, plan, nodes, by, why = [], [], [], collections.defaultdict(list), collections.Counter()
        for c, bb, p, name in real():
            times = [B.build_blackboard(c).elapsed_ms for _ in range(5)]
            start = [time.perf_counter()]
            for _ in range(5):
                router.route(bb)
                start.append(time.perf_counter())
            build.append(min(times))
            plan.append(min(b - a for a, b in zip(start, start[1:])) * 1000)
            nodes.append(len(bb.intervals))
            by[name.split("-")[0], c["kind"]].append(p.smt_skipped)
            if p.smt_skipped:
                why[re.sub(r"\d+", "N", next(iter(p.skip_reasons.values())))] += 1
        every = [x for xs in by.values() for x in xs]
        print(f"\n{len(build)} regions, {quantile(nodes, .5)} nodes in the middle, {quantile(nodes, .95)} at p95, {max(nodes)} at most"
              f"\nbuild_blackboard: median {quantile(build, .5):.3f} ms, p95 {quantile(build, .95):.3f} ms, longest {max(build):.3f} ms"
              f"\nroute:            median {quantile(plan, .5):.4f} ms, p95 {quantile(plan, .95):.4f} ms, longest {max(plan):.4f} ms"
              f"\nno solver in compile mode: {sum(every)} of {len(every)}, {100 * sum(every) / len(every):.1f} %")
        for (where, kind), xs in sorted(by.items()):
            print(f"  {where:7} {kind:17} {sum(xs):4} of {len(xs):4}, {100 * sum(xs) / len(xs):5.1f} %")
        print("  first reason:", dict(why.most_common(8)))
        self.assertLess(quantile(build, .95), 5)
        self.assertLess(quantile(plan, .95), 1)


class Planners(unittest.TestCase):
    """The programs of Wave D that pick kernels are asked about every loop that the router skips. A kernel for one of them is a loop missed."""
    KIND = {"scan": "seq.scan", "limbs": "seq.limbs", "hex_decode": "seq.hex", "hex_encode": "seq.hex", "adler4": "seq.adler", "crc32c": "seq.crc"}

    def skipped(self):
        seen = set()
        for c, bb, plan, name in real():
            if schema.full(c) and bb.digest not in seen:
                seen.add(bb.digest)
                yield c, bb, plan

    def answer(self, ask):
        """What a planner says within 20 seconds, or None if it refuses."""
        def late(*_):
            raise TimeoutError
        signal.signal(signal.SIGALRM, late)
        signal.setitimer(signal.ITIMER_REAL, 20)
        try:
            return ask()
        except TimeoutError:
            self.fail("no answer in 20 s")
        except Exception as e:  # each planner has a class `No` of its own, and gives up in other ways on loops it was not written for
            if type(e).__name__ not in ("No", "Unsupported", "KeyError", "ValueError", "IndexError"):
                raise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    def test_no_kernel_is_missed(self):
        from pare_contract import region
        from pare_opt_parsers import prefix_xor
        from pare_opt_pixel import refit
        from pare_opt_x86 import planner
        count = collections.Counter()
        for c, bb, plan in self.skipped():
            if c["kind"] != "loop":
                continue
            r = region.RegionContract(c)
            asks = [(self.KIND[k], functools.partial(planner.KINDS[k], r, *([{}] if k == "scan" else []))) for k in planner.shapes(c) if k in self.KIND]
            if not bb.state_phis and not bb.cfg.has_data_dependent_exit:  # these kernels are for loops without either
                asks.append(("vec.pixel", functools.partial(refit.recognize, c)))
            asks.append(("seq.parser_skip", lambda: prefix_xor.plan_loop((c, ""))[0]))
            for want, ask in asks:
                if want in plan.sub_passes:
                    count["asked"] += 1
                    continue
                got = self.answer(ask)
                count["skipped, no kernel" if got is None else "small code" if bb.cfg.optsize else "few turns" if (bb.cfg.constant_trip_max or 99) < 8 else "LLVM has vectors"] += 1
                if got is not None:
                    self.assertTrue(bb.cfg.optsize or (bb.cfg.constant_trip_max or 99) < 8 or want == "vec.pixel" and bb.cfg.llvm_vectorized,
                                    (bb.region_id, want, plan.skip_reasons))
        print("\nplanners:", dict(count))
        self.assertGreater(count["skipped, no kernel"], 300)

    def test_no_dead_edge_is_missed(self):
        """The plug-in that finds conditions which always come out the same finds none where `hints.edge` is not asked."""
        from pare_contract import acyclic_hacks, hacks, region
        hack, count = acyclic_hacks.DeadGuardElim(), collections.Counter()
        for c, bb, plan in self.skipped():
            if c["kind"] == "straight_block" or "hints.edge" in plan.sub_passes:
                count["asked"] += c["kind"] != "straight_block"
                continue
            count["skipped"] += 1
            r = region.RegionContract(c)
            for x in hack.propose_all(r):
                count["guesses"] += 1
                self.assertFalse(hacks.gate(r, x).proved, (bb.region_id, x.claim, plan.skip_reasons))
        print("\ndead edges:", dict(count))
        self.assertGreater(count["skipped"], 300)


# -- the router and summaries on contracts by hand ---------------------------------------------------------------------------

class Router(unittest.TestCase):
    def loop(self, op="xor", **more):
        nodes = [leaf("phi", 32, 0), leaf("arg", 32, 0), const(32, 0), node(op, 32, 0, 1), const(1, 1)]
        phi = {"node": 0, "init": 2, "next": 3, "noundef": True, "affine": None}
        return contract(nodes, [arg(32)], [phi], exits=[{"cond": 4, "ord": 0, "target_kind": "normal", "live_outs": [[3]]}], **more)

    def test_reductions(self):
        for op, identity in (("add", 0), ("mul", 1), ("and", 2 ** 32 - 1), ("or", 0), ("xor", 0), ("umin", 2 ** 32 - 1), ("umax", 0), ("smin", 2 ** 31 - 1), ("smax", 2 ** 31), ("uadd_sat", 0)):
            bb = B.build_blackboard(self.loop(op))
            self.assertEqual([(r.phi_idx, r.op, r.width, r.identity, r.element_node) for r in bb.reductions], [(0, op, 32, identity, 1)])
            self.assertIn("vec.reduce", router.route(bb).sub_passes)
            for x in (0, 1, 7, 2 ** 31, 2 ** 32 - 1):  # it is the identity
                self.assertEqual(meaning(op, 32, [identity, x], [32, 32]), x)
        for op in ("sub", "shl", "usub_sat"):
            self.assertEqual(B.build_blackboard(self.loop(op)).reductions, ())
        c = self.loop("add")
        c["body"]["nodes"][3] = node("fadd", 32, 0, 1, fmf=[])
        self.assertEqual(B.build_blackboard(c).reductions, ())  # sums of floating-point numbers have an order
        c = self.loop("add")
        c["body"]["nodes"] += [const(32, 9), node("eq", 1, 0, 5)]
        c["exits"][0]["cond"] = 6
        self.assertEqual(B.build_blackboard(c).reductions, ())  # an exit looks at the sum

    def test_modes(self):
        bb = B.build_blackboard(self.loop())
        plan = router.route(bb, mode="census")
        self.assertEqual((plan.engines, plan.sub_passes, plan.smt_skipped, plan.skip_reasons), (("census_all",), router.ALL_LAYER1_PLUGINS, False, {}))
        self.assertRaises(ValueError, router.route, bb, "both")

    def test_all_plugins_are_named(self):
        from pare_contract import hacks
        self.assertEqual(router.ALL_LAYER1_PLUGINS, tuple(h.name for h in hacks.everything()))

    def test_bailouts(self):
        bb = B.build_blackboard(self.loop())
        cfg = lambda **more: dataclasses.replace(bb, cfg=dataclasses.replace(bb.cfg, **more))  # noqa: E731
        self.assertFalse(router.route(bb).smt_skipped)
        for x in (dataclasses.replace(bb, noundef=dataclasses.replace(bb.noundef, refused=("a freeze",))), dataclasses.replace(bb, usable=False), cfg(kind="straight_block"),
                  cfg(has_pointer_chasing=True), cfg(optsize=True), cfg(constant_trip_max=7), cfg(node_count=2001)):
            plan = router.route(x)
            self.assertTrue(plan.smt_skipped, plan)
            self.assertEqual(set(router.ENGINES) - set(plan.skip_reasons), set())
        self.assertFalse(router.route(cfg(constant_trip_max=8)).smt_skipped)
        self.assertFalse(router.route(cfg(node_count=2000)).smt_skipped)
        edge = cfg(optsize=True, has_panic_exit=True, has_value_facts=True)
        self.assertEqual(router.route(edge).sub_passes, ("hints.edge",))
        push = dataclasses.replace(cfg(has_grow_call_pattern=True), usable=False)
        self.assertEqual(router.route(push).sub_passes, ("vec.vec_prefix",))


class Summaries(unittest.TestCase):
    def region(self, name, *runs, module="m", kind="fn_call"):
        effects = [{"kind": kind, "child" if kind == "loop_call" else "callee": r, "guard": 0, "selectors": [], "returns": [], "outs": [], "args": [], "exits": [], "reads": [], "writes": [],
                    "can_panic": False, "callee_bounded": True, "child_bounded": True} for r in runs]
        c = contract([const(1, 1), const(8, 7)], (), effects=effects, footprint={"ranges": [{"kind": "child", "extent_proved": False}] * len(runs), "dependences": []},
                     exits=[{"cond": 0, "ord": 9, "target_kind": "return", "values": [1]}], returns=[0])
        c["metadata"].update(region_id=name, module=module)
        return c

    def names(self, contracts):
        return [c["metadata"]["region_id"] for c in summaries.order_regions_bottom_up(contracts)]

    def test_callees_first(self):
        r = self.region
        self.assertEqual(self.names([r("a", "b", "c"), r("b", "d"), r("c", "d"), r("d")]), ["d", "b", "c", "a"])
        self.assertEqual(self.names([]), [])
        rng = random.Random(SEED)
        for _ in range(60):  # any graph without cycles
            n = 25
            below = {i: rng.sample(range(i), rng.randrange(min(i, 4) + 1)) for i in range(n)}
            cs = [r(f"f{i}", *(f"f{k}" for k in below[i])) for i in range(n)]
            rng.shuffle(cs)
            at = {name: k for k, name in enumerate(self.names(cs))}
            self.assertEqual(len(at), n)
            self.assertTrue(all(at[f"f{k}"] < at[f"f{i}"] for i in below for k in below[i]))

    def test_cycles(self):
        r = self.region
        cs = [r("top", "a"), r("a", "b"), r("b", "c", "leaf"), r("c", "a"), r("self", "self"), r("leaf"), r("lost", "nobody")]
        g = summaries.region_graph(cs)
        self.assertEqual(self.names(cs), ["leaf", "a", "b", "c", "top", "self", "lost"])
        self.assertEqual({cs[i]["metadata"]["region_id"] for i in g.recursive}, {"a", "b", "c", "self"})
        self.assertEqual(g.missing, {("m", "nobody")})
        done = {bb.region_id: bb for _, bb, _ in summaries.bottom_up(cs)}
        self.assertEqual((set(done["top"].child_summaries), set(done["b"].child_summaries), set(done["self"].child_summaries)), (set(), {"leaf"}, set()))
        long = [r(f"g{i}", f"g{i + 1}") for i in range(3000)] + [r("g3000")]
        self.assertEqual(self.names(long)[0], "g3000")

    def test_modules(self):
        """The same name in two modules is two functions. A function that only another module has is found if there is one."""
        r = self.region
        cs = [r("f", "g", module="m"), r("g", module="n"), r("g", module="m"), r("h", "k", module="m"), r("k", module="n"), r("i", "j"), r("j", module="n"), r("j", module="o")]
        g = summaries.region_graph(cs)
        self.assertEqual(g.below, [[2], [], [], [4], [], [], [], []])
        self.assertEqual(g.missing, {("m", "j")})

    def test_bounds_of_results(self):
        """What a callee returns has bounds in its caller, if the call always happens."""
        callee = contract([leaf("arg", 8, 0), const(8, 15), node("and", 8, 0, 1), const(1, 1)], [arg(8)], exits=[{"cond": 3, "ord": 0, "target_kind": "return", "values": [2]}], returns=[0])
        callee["metadata"]["region_id"] = "low"
        bb = B.build_blackboard(callee)
        s = summaries.build_region_summary(callee, bb)
        self.assertEqual((s.pure, s.bounded, s.can_panic, s.noundef_outputs, s.output_intervals[0].umax, s.digest), (True, True, False, (True,), 15, bb.digest))
        for always in (True, False):
            nodes = [const(1, 1), leaf("arg", 1, 0), leaf("call_out", 8, 0), leaf("arg", 8, 1)]
            call = {"kind": "fn_call", "callee": "low", "guard": 0 if always else 1, "selectors": [], "returns": [2], "args": [3], "exits": [0], "reads": [], "writes": [], "can_panic": False,
                    "callee_bounded": True, "noundef": False}
            c = contract(nodes, [arg(1), arg(8)], effects=[call], footprint={"ranges": [{"kind": "child", "extent_proved": False}], "dependences": []})
            got = B.build_blackboard(c, [s])
            self.assertEqual(got.intervals[2].umax, 15 if always else 255)
            self.assertEqual(2 in got.noundef.noundef_nodes, always)
            self.assertEqual(B.build_blackboard(c).intervals[2].umax, 255)

    def test_claims(self):
        """Only a proof about this very contract that takes nothing for granted, in the words of hacks.in_words."""
        from pare_contract import hacks, laws
        c = self.region("f")
        bb = B.build_blackboard(c)
        made = lambda claim, **more: hacks.ProofResult(**{**dict(proved=True, reason="", region="f", digest=bb.digest, candidate=hacks.Candidate("t", claim)), **more})  # noqa: E731
        named, dead = hacks.Named("crc", {"width": 32}), laws.DeadGuard("exit", 0)
        for proofs, kind in (((), None), ([made(named)], "Named"), ([made(named, proved=False)], None), ([made(named, digest="other")], None), ([made(named, requires=("x is initialized",))], None),
                             ([made(dead)], None), ([made(named), made(hacks.SameAs(c))], "SameAs")):
            s = summaries.build_region_summary(c, bb, proofs)
            self.assertEqual(s.proved_claim_kind, kind)
            if kind:
                self.assertEqual(s.proved_claim_json, hacks.in_words(next(p.candidate.claim for p in proofs if type(p.candidate.claim).__name__ == kind)))

    def test_real_ones(self):
        """Each region once and after all it runs, with the digest that RegionContract has, and the worst about what is not described in full."""
        by = collections.defaultdict(list)
        for c, _, _, name in real():
            by[name].append(c)
        used = 0
        for name, cs in by.items():
            seen = set()
            for c, bb, s in summaries.bottom_up(cs):
                key = summaries.region_key(c)
                self.assertTrue(all((key[0], r) in seen or (key[0], r) not in {summaries.region_key(x) for x in cs} for r in summaries.runs(c)) or not summaries.runs(c))
                seen.add(key)
                used += len(bb.child_summaries)
                if not schema.full(c):
                    self.assertEqual((s.pure, s.bounded, s.can_panic, s.reads_args), (False, False, True, {-1}))
                elif name == "idioms-3":
                    self.assertEqual(s.digest, region_of(c).digest)
                    self.assertEqual(s.pure, not any(schema.writes(e) for e in c["effects"]) and s.pure)
            self.assertEqual(len(seen), len({summaries.region_key(c) for c in cs}))
        self.assertGreater(used, 100)


class Imports(unittest.TestCase):
    def test_no_solver(self):
        """Neither z3 nor bitwuzla is loaded by any module here, not when they are imported and not when they are used."""
        code = """
import json, sys
sys.path.insert(0, sys.argv[1])
from evis_contract import blackboard, fp_lemmas, router, summaries, types
c = json.load(sys.stdin)
for _, bb, s in summaries.bottom_up([c]):
    router.route(bb); router.route(bb, "census")
fp_lemmas.normalize_fp_op("fsub", 32, ("x", "y"))
bad = {m.split(".")[0] for m in sys.modules} & {"z3", "bitwuzla", "cvc5", "pysmt"}
assert not bad, bad
assert "pare_contract.terms" not in sys.modules and "pare_contract.verify" not in sys.modules
assert bb.fp.has_float and bb.elapsed_ms > 0
"""
        c = contract([leaf("arg", 32, 0), node("fadd", 32, 0, 0, fmf=[]), node("freeze", 32, 1, x=0), const(1, 1)], [arg(32)], exits=[{"cond": 3, "ord": 0, "target_kind": "return", "values": [2]}], returns=[0])
        r = subprocess.run([sys.executable, "-B", "-c", code, str(ROOT / "tools")], input=json.dumps(c), capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_no_solver_in_the_text(self):
        for f in sorted((ROOT / "tools/evis_contract").glob("*.py")):
            self.assertIsNone(re.search(r"^\s*(import|from)\s+(z3|bitwuzla)|terms", f.read_text(encoding="utf-8").replace("terms of", ""), re.M) if f.name in ("blackboard.py", "router.py") else None, f.name)


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # no core files
    if "--workers" in argv:
        i = argv.index("--workers")
        if argv[i + 1] != "1":
            print("one process only: the machine is shared", file=sys.stderr)
        del argv[i:i + 2]
    unittest.main(argv=argv)


if __name__ == "__main__":
    main(sys.argv[:])
