#!/usr/bin/env python3
"""Contracts made to hurt the checker of tools/pare_contract: very deep ones, ones whose parts are shared, values that nobody decides, odd widths.

    python3 -B tools/test_evis_contract_hardening.py [Class ...]

Every test here fails with the code as it was at 10ac373, but for those whose name begins with `test_still`: they say what must go on working.
Nothing is a mock of a solver: each answer is one that Bitwuzla and Z3 both gave just now. What is right is worked out here once more, on Python's
integers and fractions, or by both solvers on terms that the rewriter has not touched.

    Walks      terms.py, verify.py   2^n ways through shared parts, and chains that are longer than Python's stack
    Searches   bits.py, fingerprint.py, branches.py, verify.py   the same in what makes suggestions, and in the search on real bytes
    Whole      hacks.gate            deep contracts from end to end, and what is said of one that is too deep
    Families   region.py, corpus.py  digests of regions that run each other
    Open       verify.py             undef, poison, freeze and flags
    Rounding   float_laws.py, float_independent.py   what LLVM may do in more than one way: fmuladd, minnum, maxnum
    Numbers    the same              NaN, both zeros and the infinities under all fourteen predicates
    Widths     terms.py, hacks.gate  1, 24, 128 and 256 bits
    Shapes     the whole way from LLVM IR: vectors, structs, a switch without cases, blocks that nobody gets to
    Workers    census.py             processes that are not left behind
    Stable     all of tools/pare_contract   nothing depends on the hash seed, on an earlier call, or stays forever
"""
import ast
import collections
import contextlib
import copy
import functools
import hashlib
import io
import itertools
import json
import os
import random
import signal
import struct
import subprocess
import sys
import time
import types
import unittest
import weakref
from fractions import Fraction
from pathlib import Path
from unittest import mock

os.environ["EVIS_NO_PROOF_CACHE"] = "1"  # an answer that somebody got earlier says nothing about the code as it is
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import test_evis_blackboard_router as R  # noqa: E402  what the operators mean, on integers
from pare_contract import bits, branches, census, claims, corpus, fingerprint, float_independent, float_laws, hacks, laws, region, schema, terms, verify  # noqa: E402
from test_evis_blackboard_router import arg, const, contract, leaf, node  # noqa: E402

DEEP = 3000  # three times as deep as Python goes without being asked


class Late(BaseException):
    """Not an Exception, so that nobody takes it for a refusal"""


@contextlib.contextmanager
def at_most(seconds):
    """What once took 2^n steps takes a small part of this now, on a busy machine as well."""
    def stop(*_):
        raise Late
    old = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    except Late:
        raise AssertionError(f"not done after {seconds} s") from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def value(t, symbols):
    """What a term comes to for these values of its symbols"""
    done, stack = {}, [t]
    while stack:
        x = stack[-1]
        todo = [a for a in x.args if a.id not in done] if x.id not in done else ()
        if todo:
            stack += todo
            continue
        stack.pop()
        if x.id not in done:
            done[x.id] = symbols[x.val] if x.op == "sym" else x.val if x.op == "const" else terms.evaluate(x.op, x.w, x.val, x.args, [done[a.id] for a in x.args])
    return done[t.id]


def never_differ(b, x, y):
    """Do both solvers say that x and y are the same for all inputs? The question is put together without the rewriter."""
    differ = b._raw("ult", 1, (b.const(x.w, 0), b._raw("xor", x.w, (x, y), 0)))
    return verify.session(b).refute([differ], True, 20000)


def sketch(args, build, opaque=()):
    """A contract of a function without loops. `build` gets a hacks.Sketch and gives (results, node of the panic or None). `opaque`: what its nodes of that kind are."""
    s = hacks.Sketch(types.SimpleNamespace(contract={"args": args}, id="test"))
    out, panic = build(s)
    c = s.contract(out, panic)
    c["body"]["opaque"] = list(opaque)
    for n in c["body"]["nodes"]:
        if n["op"] in schema.IEEE:
            n.setdefault("fmf", [])
            c["metadata"]["has_float"] = True
    return schema.validate(c)


def twin(s, op, w, *a, **more):
    """Another node with the same words. The sketch would give the one that is there."""
    s.nodes.append({"op": op, "w": w, "a": list(a), **more})
    return len(s.nodes) - 1


def gate(c, claim):
    with verify.one_builder():
        return hacks.gate(region.RegionContract(copy.deepcopy(c)), hacks.Candidate("test", claim))


def same_as(c, other):
    return gate(c, hacks.SameAs(copy.deepcopy(other)))


TWO = [arg(32), arg(32)]


# -- the rewriter and the prover -----------------------------------------------------------------------------------------------

def diamond(b, op, n):
    """n levels, in each of which the last value is used twice, and the names of the 2 n + 1 conditions in it"""
    f, t = (b.and_ if op == "and" else b.or_), b.sym("t", 1)
    for i in range(n):
        t = f(f(t, b.sym(f"a{i}", 1)), f(t, b.sym(f"b{i}", 1)))
    return t, {"t", *(f"{x}{i}" for x in "ab" for i in range(n))}


class Walks(unittest.TestCase):
    def test_conditions_with_shared_parts(self):
        for op, look in (("and", lambda b, t: verify._literals(b, [t])[0]), ("or", verify._alternatives), ("or", lambda b, t: [b.inv(x) for x in verify._literals(b, [b.inv(t)])[0]])):
            with self.subTest(op=op), at_most(20):
                b = verify.builder()
                t, names = diamond(b, op, 60)
                found = look(b, t)
                self.assertEqual({x.val for x in found}, names)
                self.assertEqual(len(found), len(names), "one of them came twice")

    def test_a_goal_of_many_parts(self):
        for how, n in (("all", DEEP), ("any", 1200)):
            with self.subTest(how), at_most(60):
                b = verify.builder()
                some = [b.ult(b.sym(f"p{i}", 8), b.sym(f"q{i}", 8)) for i in range(n)]
                goal = b.all(some) if how == "all" else b.any(some)
                known = some if how == "all" else [some[n // 2]]
                self.assertTrue(verify.prove(b, known, goal, verify.Stats()))
                wrong = known[:-1] if how == "all" else [b.inv(known[0])]
                self.assertFalse(verify.prove(b, wrong, goal, verify.Stats(), limit=50))

    def test_a_deep_truth_table(self):
        """A circuit over four conditions, against the list of all the rows in which it is true"""
        rng, b = random.Random(12), verify.builder()
        names = [b.sym(f"c{i}", 1) for i in range(4)]
        t = b._raw("and", 1, names[:2])
        for _ in range(DEEP):
            op = rng.choice(("and", "or", "xor", "ite"))
            x, y = rng.sample(names, 2)
            t = b._raw(op, 1, (x, t, b._raw("xor", 1, (t, y), 1)) if op == "ite" else (t, x), rng.randrange(2) if op == "xor" else None)
        rows = [dict(zip(("c0", "c1", "c2", "c3"), row)) for row in itertools.product((0, 1), repeat=4)]
        true = [row for row in rows if value(t, row)]

        def listed(some):
            return b.any(b.all(x if row[x.val] else b.inv(x) for x in names) for row in some)
        self.assertTrue(verify.by_truth_table([], b._raw("xor", 1, (t, listed(true)), 1)))
        other = [row for row in rows if row not in true] + true[1:] if true else rows[:1]
        self.assertFalse(verify.by_truth_table([], b._raw("xor", 1, (t, listed(other)), 1)))

    def test_a_deep_checksum(self):
        """f(x) ^ f(y) ^ f(x ^ y) ^ f(0) is 0 for every f that only mixes bits, and not if an addition is in it"""
        b = verify.builder()
        x = b.sym("x", 32)
        c = 0x12345678

        def crc_bits(t, start=None):
            t = t if start is None else b._raw("lin", 32, (t,), (start, (1,)))
            for i in range(600):  # 1800 nodes deep: IEEE 802.3 CRC-32 polynomial step
                top = b._raw("slt", 1, (t, b.const(32, 0)))
                poly = b._raw("ite", 32, (top, b.const(32, 0x04C11DB7), b.const(32, 0)))
                t = b._raw("xor", 32, (b._raw("lin", 32, (t,), (0, (2,))), poly), i)
            return t

        def crc_lut(t, start=None):
            tbl = terms.crc32c_table()
            t = t if start is None else b._raw("lin", 32, (t,), (start, (1,)))
            for i in range(600):  # 2400 nodes deep: table-driven CRC-32C step
                idx = b._raw("lin", 64, (b._raw("zext", 64, (b._raw("ext", 8, (t,), 0),)),), (0, (4,)))
                t = b._raw("xor", 32, (b._raw("lut", 32, (idx,), (4, tbl)), b._raw("zext", 32, (b._raw("ext", 24, (t,), 8),))), i)
            return t

        y = b.sym("y", 32)
        bits_goal = lambda *more: b._raw("eq0", 1, (b._raw("xor", 32, tuple(crc_bits(t, *more) for t in (x, b._raw("xor", 32, (x,), c), b.const(32, c), b.const(32, 0))), 0),))  # noqa: E731
        lut_goal = lambda *more: b._raw("eq0", 1, (b._raw("xor", 32, tuple(crc_lut(t, *more) for t in (x, y, b.xor(x, y), b.const(32, 0))), 0),))  # noqa: E731
        with at_most(60):
            stats = verify.Stats()
            self.assertTrue(verify._by_slices(b, bits_goal(), stats))
            self.assertGreater(stats.queries, 0)
            self.assertFalse(verify._by_slices(b, bits_goal(1), verify.Stats()))
            self.assertTrue(verify._by_slices(b, lut_goal(), verify.Stats()))
            self.assertFalse(verify._by_slices(b, lut_goal(1), verify.Stats()))

    def test_two_values_that_change_places(self):
        """Whoever is where, their sum is the same."""
        b = verify.builder()
        x, y = first = b.sym("x", 32), b.sym("y", 32)
        with at_most(20):
            for i in range(200):
                c = b.sym(f"c{i}", 1)
                x, y = b.ite(c, x, y), b.ite(c, y, x)
            self.assertIs(b.add(x, y), b.add(*first))
            self.assertIs(b.sub(b.add(x, y), first[0]), first[1])

    def mix(self, b, n, w=32):
        """Values that are mixed again and again: (what they come to in the end, the same on numbers)"""
        u, v = b.sym("u", w), b.sym("v", w)
        for i in range(n):
            c = b.sym(f"c{i}", 1)
            u, v = b.ite(c, b.combine(u, 1, v, 2), v), b.ite(c, b.combine(u, 3, v, 1), u)

        def run(at):
            p, q = at["u"], at["v"]
            for i in range(n):
                p, q = (p + 2 * q, 3 * p + q) if at[f"c{i}"] else (q, p)
            return p + q & 0xffffffff
        return b.add(u, v), run

    def test_two_values_that_are_mixed(self):
        rng = random.Random(3)
        for n in (5, 12, 80):
            with self.subTest(n), at_most(30):
                b = verify.builder()
                t, run = self.mix(b, n)
                for _ in range(40):
                    at = {**{f"c{i}": rng.randrange(2) for i in range(n)}, "u": rng.getrandbits(32), "v": rng.getrandbits(32)}
                    self.assertEqual(value(t, at), run(at))

    CHAINS = {"or": lambda b, t, x, c: b.or_(t, x), "and": lambda b, t, x, c: b.and_(t, x), "ite": lambda b, t, x, c: b.ite(c, t, x), "xor and or": lambda b, t, x, c: b.xor(b.or_(t, x), b.zext(c, 32)),
              "sum": lambda b, t, x, c: b.ite(c, b.add(t, x), t), "number": lambda b, t, x, c: b.ite(c, t, b.const(32, x.id))}

    def chain(self, b, kind, n):
        t = b.sym("t", 32)
        for i in range(n):
            t = self.CHAINS[kind](b, t, b.sym(f"x{i}", 32), b.sym(f"c{i}", 1))
        return t

    def asked(self, b, t):
        """(what the rewriter makes of a question about t, the same question as it is)"""
        zero = b.const(32, 0)
        yield b.ext(t, 3, 5), b._raw("ext", 5, (t,), 3)
        yield b.ext(t, 0, 16), b._raw("ext", 16, (t,), 0)
        yield b.eq(t, zero), b._raw("eq0", 1, (t,))
        yield b.eq(t, b.const(32, 9)), b._raw("eq0", 1, (b._raw("xor", 32, (t,), 9),))

    def test_parts_of_a_long_chain(self):
        rng = random.Random(4)
        for kind in self.CHAINS:
            with self.subTest(kind), at_most(60):
                b = verify.builder()
                t = self.chain(b, kind, DEEP if kind != "sum" else 1200)
                names = [x for x in verify.closure([t]) if x.op == "sym"]
                pairs = list(self.asked(b, t))
                for k in range(6):  # with few bits set as well, or all would be 1 below an `or`
                    at = {x.val: rng.getrandbits(x.w) if k % 2 else 0 if x.w > 1 or k == 0 else 1 for x in names}
                    for got, plain in pairs:
                        self.assertEqual(value(got, at), value(plain, at))

    def test_still_the_same_answer_from_either_way_down(self):
        """The first steps are taken as they always were, those below with a list in place of Python's stack. Both solvers say that it makes no difference."""
        for kind in self.CHAINS:
            b = verify.builder()
            t = self.chain(b, kind, 60)
            for nest in (0, 7, 10 ** 9):
                with self.subTest(kind=kind, nest=nest), mock.patch.object(terms, "NEST", nest, create=True):
                    b.cut.clear()
                    getattr(b, "same", {}).clear()
                    for got, plain in self.asked(b, t):
                        self.assertEqual(never_differ(b, got, plain), "unsat")
        for pairs in (1024, 4):
            with self.subTest(kind="add_sub_mix", pairs=pairs):
                b = verify.builder()
                with mock.patch.object(terms, "PAIRS", pairs):
                    u, v = b.sym("u", 32), b.sym("v", 32)
                    for i in range(4):
                        c = b.sym(f"c{i}", 1)
                        u, v = b.ite(c, b.add(u, v), v), b.ite(c, b.sub(u, v), u)
                    t = b.add(u, v)
                u, v = b.sym("u", 32), b.sym("v", 32)
                cs = [b.sym(f"c{i}", 1) for i in range(4)]
                for c in cs:
                    p, q = b._raw("lin", 32, (u, v), (0, (1, 1))), b._raw("lin", 32, (u, v), (0, (1, (1 << 32) - 1)))
                    u, v = b._raw("ite", 32, (c, p, v)), b._raw("ite", 32, (c, q, u))
                rhs = b._raw("lin", 32, (u, v), (0, (1, 1)))
                differ = b._raw("ult", 1, (b.const(32, 0), b._raw("xor", 32, (t, rhs), 0)))
                for bits_ in itertools.product((0, 1), repeat=4):
                    assign = [b._raw("eq0", 1, (b._raw("xor", 1, (c,), bit),)) for c, bit in zip(cs, bits_)]
                    self.assertEqual(verify.session(b).refute([*assign, differ], True, 20000), "unsat")
                self.assertEqual(never_differ(b, t, b._raw("lin", 32, (u, v), (1, (1, 1)))), "sat")
        with self.subTest(kind="scaled_mix"):
            b = verify.builder()
            t, _ = self.mix(b, 3, 8)
            u, v = b.sym("u", 8), b.sym("v", 8)
            cs = [b.sym(f"c{i}", 1) for i in range(3)]
            for c in cs:
                p, q = b._raw("lin", 8, (u, v), (0, (1, 2))), b._raw("lin", 8, (u, v), (0, (3, 1)))
                u, v = b._raw("ite", 8, (c, p, v)), b._raw("ite", 8, (c, q, u))
            rhs = b._raw("lin", 8, (u, v), (0, (1, 1)))
            differ = b._raw("ult", 1, (b.const(8, 0), b._raw("xor", 8, (t, rhs), 0)))
            for bits_ in itertools.product((0, 1), repeat=3):
                assign = [b._raw("eq0", 1, (b._raw("xor", 1, (c,), bit),)) for c, bit in zip(cs, bits_)]
                self.assertEqual(verify.session(b).refute([*assign, differ], True, 20000), "unsat")
            self.assertEqual(never_differ(b, t, b._raw("lin", 8, (u, v), (1, (1, 1)))), "sat")


class Searches(unittest.TestCase):
    def test_a_load_below_shared_parts(self):
        nodes, t = [leaf("arg", 64, 0)], 0
        for i in range(60):
            k = len(nodes)
            nodes += [const(64, i), node("or", 64, t, k), node("or", 64, t, k + 1)]
            t = k + 2
        s = object.__new__(bits.Steps)
        s.nodes, s.root = nodes, -1
        with at_most(20):
            self.assertIsNone(s._leaves(t, "or"))  # it stands for more parts than any loop has
            self.assertEqual(sorted(s._leaves(nodes.index(const(64, 1)) + 1, "or")), [0, 0, 1, 4])

    def test_a_wish_about_shared_parts(self):
        nodes, t = [leaf("arg", 1, 0), leaf("arg", 1, 1)], 0
        for _ in range(60):
            k = len(nodes)
            nodes += [node("and", 1, t, 1), node("and", 1, t, k)]
            t = k + 1
        x = object.__new__(fingerprint.Turn)
        x.c = contract(nodes, [arg(1), arg(1)], entry=[t])
        with at_most(20):
            self.assertLess(len(list(x._repairs(t, True))), 200)

    def test_a_sample_below_shared_parts(self):
        b = verify.builder()
        t = b.sym("t", 32)
        for i in range(60):
            t = b._raw("and", 32, [b._raw("and", 32, [t, b.sym(f"a{i}", 32)]), b._raw("and", 32, [t, b.sym(f"z{i}", 32)])])
        with at_most(20):
            branches.aim(t, 0xffffffff, lambda x: 0, 0)
        x, y = b.sym("x", 32), b.sym("y", 32)  # and it still finds what is easy to find
        t = b._raw("and", 32, [x, y])
        at = {"x": 5, "y": 3}
        got = branches.aim(t, 7, lambda t: value(t, at), 0)
        self.assertEqual(value(t, {**at, **got}), 7)

    def test_a_search_in_a_long_text(self):
        data = collections.defaultdict(int)
        data[5 + (1 << 20) + 3] = 7
        m = verify.ConcreteMemory(terms.Builder(), data)
        look = lambda start, n: m.find(m.b.const(1, 1), m.b.const(64, start), m.b.const(8, 7), m.b.const(64, n))  # noqa: E731
        with self.assertRaises(verify.Unsupported):  # not "there is none"
            look(5, 1 << 21)
        self.assertEqual(look(1 << 20, 64)[0].val, (1 << 20) + 8)

    def test_a_search_across_the_end_of_memory(self):
        data = {i % 2 ** 64: 0 for i in range(-4, 4)}
        data[2] = 7
        m = verify.ConcreteMemory(terms.Builder(), data)
        self.assertEqual(m.find(m.b.const(1, 1), m.b.const(64, -4), m.b.const(8, 7), m.b.const(64, 8))[0].val, 2)


# -- contracts from end to end -------------------------------------------------------------------------------------------------

def ladder(kind, n, other=False, wrong=False):
    """n steps on x and y, and then the low 8 bits. `other`: these bits first. `wrong`: another constant at the very bottom."""
    def build(s):
        w = 8 if other else 32
        cut = lambda i: s.node("trunc", 8, i) if other else i  # noqa: E731
        x, y = s.arg(0), s.arg(1)
        t = cut(s.node("xor", 32, x, s.const(32, 1))) if wrong else cut(x)
        for i in range(n):
            if kind == "ite":
                t = s.node("ite", w, s.node("ne", 1, y, s.const(32, i)), t, cut(s.node("xor", 32, x, s.const(32, i))))
            else:
                t = s.node("or" if kind == "or" else "and", w, t, cut(s.node("xor", 32, y, s.const(32, 3 * i))))
        return [t if other else s.node("trunc", 8, t)], None
    return sketch(TWO, build)


def swaps(n, wrong=False):
    def build(s):
        x, y = s.arg(0), s.arg(1)
        for i in range(n):
            c = s.node("trunc", 1, s.node("lshr", 32, s.arg(1), s.const(32, i % 32)))
            x, y = s.node("ite", 32, c, x, y), s.node("ite", 32, c, y, x)
        return [s.node("add" if not wrong else "sub", 32, x, y)], None
    return sketch(TWO, build)


SUM = sketch(TWO, lambda s: ([s.node("add", 32, s.arg(0), s.arg(1))], None))


class Whole(unittest.TestCase):
    def test_deep_contracts(self):
        for kind in ("ite", "or", "and"):
            with self.subTest(kind), at_most(120):
                c = ladder(kind, 900)
                self.assertTrue(verify.check_self(c).ok)
                p = same_as(c, ladder(kind, 900, other=True))
                self.assertTrue(p.proved, p.reason)

    def test_a_wrong_one_is_noticed_at_the_bottom(self):
        """The constant at the bottom only matters for a y that is none of the 300 numbers above it."""
        with at_most(120):
            p = same_as(ladder("ite", 300), ladder("ite", 300, other=True, wrong=True))
        self.assertFalse(p.proved)
        self.assertNotEqual(p.reason, getattr(verify, "TOO_DEEP", None))

    def test_a_sum_of_two_that_change_places(self):
        with at_most(60):
            self.assertTrue(same_as(swaps(60), SUM).proved)
            self.assertFalse(same_as(swaps(60, wrong=True), SUM).proved)

    def test_a_panic_below_shared_conditions(self):
        """x < 5, and 40 times both sides of a condition that is made of the last one: it never panics."""
        def build(s, first):
            x, y = s.arg(0), s.arg(1)
            t = s.node("ult", 1, x, s.const(32, first))
            for i in range(40):
                t = s.node("and", 1, s.node("and", 1, t, s.node("ne", 1, y, s.const(32, i))), s.node("and", 1, t, s.node("ne", 1, y, s.const(32, 1000 + i))))
            return [x], s.node("and", 1, t, s.node("ugt", 1, x, s.const(32, 7)))
        with at_most(120):
            self.assertTrue(gate(sketch(TWO, lambda s: build(s, 5)), laws.DeadGuard("exit", 1, 0)).proved)
            self.assertFalse(gate(sketch(TWO, lambda s: build(s, 9)), laws.DeadGuard("exit", 1, 0)).proved)

    def test_too_deep_is_an_answer(self):
        """Nobody dies of it, nothing is proved, and nobody remembers it: how deep is too deep depends on who asks."""
        def deeper(*_, **__):
            raise RecursionError
        c = ladder("or", 3)
        with mock.patch.object(verify, "_check_twice", deeper):
            r = verify.check_self(c)
        self.assertEqual((r.ok, r.problems), (False, [verify.TOO_DEEP]))
        self.assertTrue(verify.check_self(c).ok)
        for where, name in ((hacks, "_decide"), (verify, "_check_twice")):
            with self.subTest(name):
                c["metadata"]["region_id"] = name
                with mock.patch.object(where, name, deeper):
                    p = same_as(c, c)
                self.assertFalse(p.proved)
                self.assertIn(verify.TOO_DEEP, p.reason)
                self.assertTrue(same_as(c, c).proved)
        import tempfile
        with tempfile.TemporaryDirectory() as cache_dir, mock.patch.dict(os.environ, {"PARE_CONTRACT_CACHE": cache_dir}):
            c["metadata"]["region_id"] = "cached_too_deep"
            with mock.patch.object(verify, "_check_twice", deeper):
                p = same_as(c, c)
            self.assertFalse(p.proved)
            self.assertIn(verify.TOO_DEEP, p.reason)
            self.assertEqual(list(Path(cache_dir).iterdir()), [])
            self.assertTrue(same_as(c, c).proved)

    def test_too_deep_to_compare(self):
        def compare(b):
            raise RecursionError
        self.assertEqual(verify.on_its_own(compare)().reason, verify.TOO_DEEP)


# -- regions that run each other -----------------------------------------------------------------------------------------------

def plain_digest(r, above=()):
    """RegionContract.deep as it was written first: right, but it goes every way there is"""
    known = {e["callee"]: r.regions.get(e["callee"]) for e in r.contract["effects"]}
    return region.deep_digest(r.digest, {name: "missing" if x is None else "itself" if name in above else plain_digest(x, (*above, r.id)) for name, x in known.items()})


def functions(runs, size=1):
    """Regions from {number: numbers of those that it runs}. What is not a key has no contract."""
    regions = {}
    for i in runs:
        c = contract([const(32, i // size)])
        c["metadata"]["region_id"] = f"f{i}#fn"
        c["effects"] = [{"kind": "fn_call", "callee": f"f{j}#fn"} for j in runs[i]]
        r = regions[f"f{i}#fn"] = object.__new__(region.RegionContract)  # there is more to a valid contract, but nothing that matters here
        r.contract, r.regions, r.child_summaries, r.post_opt, r.scan = c, regions, {}, None, None
    return regions


def corpus_of(runs):
    rows = [[i, 1, f"key{i}", f"line{i}", "acyclic_function", True, False, "m", f"f{i}#fn", f"f{i}", [f"f{j}#fn" for j in some]] for i, some in runs.items()]
    return corpus.Corpus([("crate", "file", rows, [])], ("acyclic_function",))


class Families(unittest.TestCase):
    def test_many_ways_to_one_region(self):
        runs = {i: [j for j in (i + 1, i + 2) if j < 200] for i in range(200)}
        with at_most(20):
            self.assertEqual(len(functions(runs)["f0#fn"].deep()), 64)
            all_ = corpus_of(runs)
            e = all_.places["file", "m", "f0#fn"]
            self.assertEqual((len(all_.deep(e)), all_.level(e)), (64, 199))

    def test_a_long_row_of_functions(self):
        runs = {i: [i + 1] if i < DEEP else [] for i in range(DEEP + 1)}
        with at_most(60):
            self.assertEqual(len(functions(runs)["f0#fn"].deep()), 64)
            all_ = corpus_of(runs)
            self.assertEqual(all_.level(all_.places["file", "m", "f0#fn"]), DEEP)

    def test_still_the_same_digests(self):
        """Circles, regions without a contract, regions that run themselves, and two that are the same apart from what they run"""
        rng, circles = random.Random(6), 0
        for _ in range(150):
            n = rng.randrange(1, 7)
            runs = {i: sorted({rng.randrange(n + 1) for _ in range(rng.randrange(4))}) for i in range(n)}
            regions, all_ = functions(runs, 2), corpus_of(runs)
            for name, r in regions.items():
                self.assertEqual(r.deep(), plain_digest(r), runs)
                circles += any(name in (e["callee"] for e in x.contract["effects"]) for x in r.below())

            def slow(e, above=()):
                return region.deep_digest(e.key, {name: "missing" if x is None else "itself" if name in above else slow(x, (*above, e.region)) for name, x in all_.children(e)})

            def height(e, above=()):
                return max((1 + height(x, (*above, e.region)) for name, x in all_.children(e) if x is not None and name not in above), default=0)
            for e in all_.places.values():
                self.assertEqual((all_.deep(e), all_.level(e)), (slow(e), height(e)), runs)
        self.assertGreater(circles, 50)


# -- values that are open ------------------------------------------------------------------------------------------------------

def frozen(leaf_, why=None, once=False, args=TWO):
    """Panics if two freezes of one value differ. With `once` it is one freeze, used twice."""
    def build(s):
        s.arg(0)
        s.nodes.append(leaf_)
        x = len(s.nodes) - 1
        one = twin(s, "freeze", leaf_["w"], x)
        return [s.arg(0)], s.node("ne", 1, one, one if once else twin(s, "freeze", leaf_["w"], x))
    return sketch(args, build, [why] if why else [])


class Open(unittest.TestCase):
    NEVER = laws.DeadGuard("exit", 1, 0)

    def test_two_freezes_of_a_value_nobody_explains(self):
        """It can be undef, and then each `freeze` picks a value of its own."""
        self.assertFalse(gate(frozen(leaf("opaque", 32, 0), "call"), self.NEVER).proved)
        c = frozen(leaf("loopout", 32, 0))
        with verify.one_builder():
            r = verify.Region(c, verify.builder())
            gone = r.no_value(1, {}, {"loopout": lambda x, w: r.b.sym(f"out{x}", w)})
            self.assertIsNotNone(gone)
            self.assertEqual((gone.op, gone.val), ("const", 1))

    def test_still_two_freezes(self):
        for what, c, right in (("an argument that may be undef", frozen(leaf("arg", 32, 1), args=[arg(32), arg(32, noundef=False)]), False), ("an argument", frozen(leaf("arg", 32, 1)), True),
                               ("a place on the stack", frozen(leaf("opaque", 64, 0), "alloca"), True), ("one freeze", frozen(leaf("arg", 32, 1), once=True), True)):
            with self.subTest(what):
                p = gate(c, self.NEVER)
                self.assertEqual(p.proved, right, p.reason)
        with self.assertRaisesRegex(schema.SchemaError, "an undefined value decides something"):  # of this nobody makes a contract
            frozen(leaf("undef", 32, 0))

    FLAGS = [(op, f) for op in ("add", "sub", "mul", "shl") for f in ("nuw", "nsw")] + [(op, "exact") for op in ("lshr", "ashr", "udiv", "sdiv")] + \
            [("or", "disjoint"), ("zext", "nneg"), ("trunc", "nuw"), ("trunc", "nsw")] + [(op, "samesign") for op in ("ult", "ule", "slt", "eq")]

    def with_flag(self, op, flag):
        def build(s):
            w = {"zext": 64, "trunc": 8}.get(op, 1 if op in ("ult", "ule", "slt", "eq") else 32)
            x, y = s.arg(0), s.arg(1)
            y = s.node("and", 32, y, s.const(32, 15)) if op in ("shl", "lshr", "ashr") else s.node("or", 32, y, s.const(32, 1)) if op[1:] == "div" else y
            n = s.node(op, w, *([x] if op in ("zext", "trunc") else [x, y]))
            if flag:
                s.nodes[n]["f"] = [flag]
            return [n], None
        c = sketch(TWO, build)
        if op == "sdiv":  # minus the smallest number has no value, whatever the flags say
            c["args"] = [{**arg(32), "range": ["0", str(1 << 31)]}, arg(32)]
        return c

    def test_still_no_flag_is_lost(self):
        """Code in which a value is poison more often than before is no replacement. The gate says no, or on which condition."""
        for op, flag in self.FLAGS:
            with self.subTest(op=op, flag=flag):
                p = same_as(self.with_flag(op, None), self.with_flag(op, flag))
                self.assertTrue(not p.proved or any("poison" in x for x in p.requires), (p.reason, p.requires))
                p = same_as(self.with_flag(op, flag), self.with_flag(op, None))
                self.assertTrue(p.proved or flag == "disjoint", p.reason)  # `or disjoint` is taken for a sum, and here nothing says that it is one

    def test_still_too_far_to_the_left(self):
        """x << y has no value from 32 on, so it does not replace code that asks first."""
        ask = sketch(TWO, lambda s: ([s.node("ite", 32, s.node("ult", 1, s.arg(1), s.const(32, 32)), s.node("shl", 32, s.arg(0), s.arg(1)), s.const(32, 0))], None))
        just = sketch(TWO, lambda s: ([s.node("shl", 32, s.arg(0), s.arg(1))], None))
        p = same_as(ask, just)
        self.assertTrue(not p.proved or p.requires, p.reason)
        self.assertTrue(same_as(just, ask).proved)

    def test_still_an_argument_that_may_be_undef(self):
        """x ^ x is 0 only for an x that has a value: each use of undef is another number."""
        for noundef in (True, False):
            args = [arg(32, noundef=noundef)]
            zero, both = sketch(args, lambda s: ([s.const(32, 0)], None)), sketch(args, lambda s: ([s.node("xor", 32, s.arg(0), s.arg(0))], None))
            p = same_as(zero, both)
            with self.subTest(noundef=noundef):
                self.assertTrue(p.proved and not p.requires if noundef else not p.proved or p.requires, (p.reason, p.requires))
                self.assertTrue(same_as(both, zero).proved)


# -- floating point ------------------------------------------------------------------------------------------------------------

def f32(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def nearest(x):
    """The f32 nearest to a fraction in the normal range, ties to even"""
    if not x:
        return Fraction(0)
    e = 0
    while abs(x) / Fraction(2) ** e >= 2:
        e += 1
    while abs(x) / Fraction(2) ** e < 1:
        e -= 1
    unit = Fraction(2) ** (e - 23)
    return round(x / unit) * unit


def twins(op, bits_too=True):
    """(contract that panics if two nodes with the same operator and operands differ, the condition)"""
    n = 3 if op in ("fmuladd", "fma") else 2

    def build(s):
        a = [s.arg(i) for i in range(n)]
        one, two = twin(s, op, 32, *a), twin(s, op, 32, *a)
        real = [s.node("fcmp", 1, x, x, pred="ord") for x in (one, two)]
        there = s.node("and", 1, *real)
        return [s.const(32, 0)], s.node("and", 1, there, s.node("ne", 1, one, two) if bits_too else s.node("fcmp", 1, one, two, pred="one"))
    return sketch([arg(32)] * n, build)


def second_opinion(c, kind, claim):
    return float_independent.Floats(c).check(kind, claim)


def always_false(c):
    """(the gate, the second translator) about: the panic never happens"""
    return gate(c, claims.FloatDeadGuard("exit", 1, 0)).proved, second_opinion(c, "FloatDeadGuard", {"what": "exit", "index": 1, "value": 0, "invariants": []})


def equal(x, y, assume=()):
    p = float_laws.verify_float_claim(None, claims.FloatEqual(x, y, assume))
    q, why = second_opinion(None, "FloatEqual", {"left": x, "right": y, "assume": assume})
    return p.ok, q == "agreed", (p.reason, q, why)


X, Y, Z = (("in", 32, name) for name in "xyz")


class Rounding(unittest.TestCase):
    def test_two_fmuladds_need_not_agree(self):
        """LLVM decides for each of them whether it rounds once or twice. For these three numbers it matters."""
        x, z = Fraction(1) + Fraction(1, 1 << 12), -(Fraction(1) + Fraction(1, 1 << 11))
        self.assertEqual((nearest(x), nearest(z)), (x, z))
        self.assertEqual((nearest(x * x + z), nearest(nearest(x * x) + z)), (Fraction(1, 1 << 24), 0))
        proved, (second, why) = always_false(twins("fmuladd"))
        self.assertFalse(proved)
        self.assertEqual(second, "refuted", why)

    def test_two_minnums_need_not_agree(self):
        """Of two zeros either may come out, and LLVM does not say that it is always the same one."""
        for op in ("minnum", "maxnum"):
            with self.subTest(op):
                proved, (second, why) = always_false(twins(op))
                self.assertFalse(proved)
                self.assertEqual(second, "refuted", why)

    def test_still_the_same_number(self):
        """Both zeros are equal, so for whoever compares them as numbers it makes no difference which one came out."""
        for op in ("minnum", "maxnum"):
            with self.subTest(op):
                self.assertTrue(gate(twins(op, bits_too=False), claims.FloatDeadGuard("exit", 1, 0)).proved)

    def test_still_decided(self):
        for op in ("fma", "fadd", "fmul", "fdiv", "minimum", "maximumnum"):
            with self.subTest(op):
                proved, (second, why) = always_false(twins(op))
                self.assertTrue(proved)
                self.assertEqual(second, "agreed", why)

    def test_still_a_formula_for_each(self):
        """A formula says what a node gives, whatever was decided there."""
        for op, n in (("fmuladd", 3), ("minnum", 2), ("fma", 3)):
            def build(s, op=op, n=n):
                t = s.node(op, 32, *(s.arg(i) for i in range(n)))
                return [s.node("fneg", 32, t)], None
            c = sketch([arg(32)] * n, build)
            at = next(i for i, x in enumerate(c["body"]["nodes"]) if x["op"] == "fneg")
            a = [("node", next(i for i, x in enumerate(c["body"]["nodes"]) if x["op"] == "arg" and x["x"] == k)) for k in range(n)]
            for f, right in ((("fneg", 32, (op, 32, *a)), True), ((op, 32, *a), False)):
                with self.subTest(op=op, right=right):
                    p = gate(c, claims.FloatIdentity(at, f))
                    self.assertEqual(p.proved, right, p.reason)
                    self.assertEqual(second_opinion(c, "FloatIdentity", {"node": at, "formula": f})[0] == "agreed", right)

    def test_still_neither_fma_nor_two_steps(self):
        once, twice, open_ = ("fma", 32, X, Y, Z), ("fadd", 32, ("fmul", 32, X, Y), Z), ("fmuladd", 32, X, Y, Z)
        for a, b, right in ((open_, open_, True), (open_, once, False), (open_, twice, False), (once, twice, False), (once, ("fma", 32, Y, X, Z), True), (open_, ("fmuladd", 32, X, Y, ("fneg", 32, ("fneg", 32, Z))), True)):
            with self.subTest(a=a, b=b):
                p, q, why = equal(a, b)
                self.assertEqual((p, q), (right, right), why)


SPECIAL = {"-inf": 0xff800000, "-1": f32(-1.0), "-0": 0x80000000, "+0": 0, "tiny": 1, "1": f32(1.0), "inf": 0x7f800000, "nan": 0x7fc00000, "-nan": 0xffc00000, "signaling": 0x7f800001}


def predicate(p, x, y):
    """fcmp as the LLVM manual has it"""
    x, y = (struct.unpack("<f", struct.pack("<I", v))[0] for v in (x, y))
    lost = x != x or y != y
    if p in ("ord", "uno"):
        return int(lost == (p == "uno"))
    holds = {"eq": x == y, "ne": x != y and not lost, "lt": x < y, "le": x <= y, "gt": x > y, "ge": x >= y}[p[1:]]
    return int(holds and not lost if p[0] == "o" else holds or lost)


class Numbers(unittest.TestCase):
    PAIRS = list(itertools.product(SPECIAL.values(), repeat=2))
    PREDICATES = sorted(schema.PREDICATES)

    def test_still_every_predicate_on_every_special_number(self):
        self.assertEqual(len(self.PREDICATES), 14)
        for kind in (float_laws.OnBitwuzla, float_laws.OnZ3):
            e = kind(None, True)
            for p in self.PREDICATES:
                with self.subTest(solver=kind.__name__, predicate=p):
                    got = [(e.formula(("fcmp", 1, p, ("const", 32, x), ("const", 32, y))), predicate(p, x, y)) for x, y in self.PAIRS]
                    self.assertEqual({want for _, want in got}, {0, 1})
                    self.assertEqual(e.ask([e.any_of([e.is_bit(t, 1 - want) for t, want in got])], 20000)[0], "unsat")

    def test_still_the_second_translator_says_the_same(self):
        for p in self.PREDICATES:
            def build(s, wrong, p=p):
                bad = s.const(1, 0)
                for k, (x, y) in enumerate(self.PAIRS):  # the numbers come from the arguments, so that nobody works it out beforehand
                    here = s.node("and", 1, s.node("eq", 1, s.arg(0), s.const(32, x)), s.node("eq", 1, s.arg(1), s.const(32, y)))
                    want = s.const(1, predicate(p, x, y) ^ (wrong and k == 77))
                    bad = s.node("or", 1, bad, s.node("and", 1, here, s.node("xor", 1, s.node("fcmp", 1, s.arg(0), s.arg(1), pred=p), want)))
                return [s.const(32, 0)], bad
            for wrong in (False, True):
                with self.subTest(predicate=p, wrong=wrong):
                    proved, (second, why) = always_false(sketch(TWO, lambda s: build(s, wrong)))
                    self.assertEqual((proved, second), (not wrong, "refuted" if wrong else "agreed"), why)

    def test_still_what_a_nan_and_two_zeros_change(self):
        cmp_ = lambda p, x=X, y=Y: ("fcmp", 1, p, x, y)  # noqa: E731
        no = lambda f: ("not", 1, f)  # noqa: E731
        zero, minus, one = ("const", 32, 0), ("const", 32, 1 << 31), ("const", 32, f32(1.0))
        real = (cmp_("ord", X, X),)
        rows = [(cmp_(p), no(cmp_(q)), (), True) for p, q in (("oeq", "une"), ("ogt", "ule"), ("oge", "ult"), ("olt", "uge"), ("ole", "ugt"), ("one", "ueq"), ("ord", "uno"))]
        rows += [(cmp_(p), no(cmp_(q)), (), False) for p, q in (("oeq", "one"), ("olt", "oge"), ("ult", "uge"), ("ueq", "une"))]  # a NaN is on neither side
        rows += [(cmp_("oeq"), ("eq", 1, X, Y), (), False), (cmp_("oeq", zero, minus), ("const", 1, 1), (), True),
                 (cmp_("ueq", X, X), ("const", 1, 1), (), True), (cmp_("oeq", X, X), ("const", 1, 1), (), False), (cmp_("oeq", X, X), ("const", 1, 1), real, True),
                 (("fadd", 32, X, zero), X, real, False), (("fadd", 32, X, minus), X, real, True), (("fsub", 32, X, zero), X, real, True), (("fsub", 32, X, minus), X, real, False),
                 (("fsub", 32, zero, X), ("fneg", 32, X), real, False), (("fsub", 32, minus, X), ("fneg", 32, X), real, True), (("fmul", 32, X, one), X, real, True),
                 (("fmul", 32, X, zero), zero, real, False), (("fsub", 32, X, X), zero, real, False), (("fneg", 32, ("fneg", 32, X)), X, (), True), (("fabs", 32, minus), zero, (), True)]
        for a, b, given, right in rows:
            with self.subTest(a=a, b=b, given=given):
                p, q, why = equal(a, b, given)
                self.assertEqual((p, q), (right, right), why)


# -- unusual widths ------------------------------------------------------------------------------------------------------------

class Widths(unittest.TestCase):
    SHAPE = {"WW": lambda w: [w, w], "W": lambda w: [w], "WWW": lambda w: [w] * 3, "1WW": lambda w: [1, w, w], "==": lambda w: [w, w]}

    def cases(self, w):
        """(operator, width of the result, widths of the operands)"""
        for op, shape in schema.OPS.items():
            if op in ("gep", "crc32c", "freeze", "ushl_sat", "sshl_sat") or op == "bswap" and w % 16:
                continue
            if shape == "*":
                yield from [(op, w, [n]) for n in ({1: (8, 24, 256), 24: (32, 128), 128: (129, 256), 256: (257,)}[w] if op == "trunc" else {1: (), 24: (1, 23), 128: (1, 24, 127), 256: (1, 24, 128)}[w])]
            else:
                yield op, 1 if shape == "==" else w, self.SHAPE[shape](w)

    def test_still_every_operator(self):
        """Both solvers, on terms with symbols whose values are given only in the question"""
        rng, asked = random.Random(8), 0
        for w in (1, 24, 128, 256):
            for op, out, widths in self.cases(w):
                b, facts, wrong, off = verify.builder(), [], [], []
                for k in range(12):
                    v = [rng.choice((rng.getrandbits(n), rng.randrange(min(1 << n, 40)), 0, (1 << n) - 1, 1 << n - 1, (1 << n - 1) - 1)) for n in widths]
                    want = R.meaning(op, out, v, widths)
                    if want is None or len(wrong) == 4:  # has no value
                        continue
                    a = [b.sym(f"{'xyz'[i]}{k}", n) for i, n in enumerate(widths)]
                    facts += [b._raw("eq0", 1, (b._raw("xor", n, (x,), y),)) for x, n, y in zip(a, widths, v)]
                    t = b.apply(op, out, a)
                    self.assertEqual(t.w, out)
                    wrong.append(b._raw("ult", 1, (b.const(out, 0), b._raw("xor", out, (t,), want))))
                    off.append(b._raw("ult", 1, (b.const(out, 0), b._raw("xor", out, (t,), want ^ 1 << out - 1))))
                with self.subTest(op=op, width=out, operands=widths):
                    self.assertTrue(wrong or w == 1, "no operands for which it has a value")
                    if wrong:
                        some = functools.reduce(lambda x, y: b._raw("or", 1, (x, y)), wrong)
                        self.assertEqual(verify.session(b).refute([*facts, some], True, 20000), "unsat")
                        self.assertEqual(verify.session(b).refute([*facts, off[0]], True, 20000), "sat")
                        asked += 1
        self.assertGreater(asked, 150)

    def test_still_proved_for_every_width(self):
        """x + y is (x ^ y) + 2 (x & y), and not with | in place of &."""
        for w in (1, 24, 128, 256):
            args = [arg(w), arg(w)]

            def build(s, op, w=w):
                return [s.node("add", w, s.node("xor", w, s.arg(0), s.arg(1)), s.node("mul", w, s.const(w, 2 & (1 << w) - 1), s.node(op, w, s.arg(0), s.arg(1))))], None
            c = sketch(args, lambda s: ([s.node("add", s.args[0]["w"], s.arg(0), s.arg(1))], None))
            with self.subTest(w):
                p = same_as(c, sketch(args, lambda s: build(s, "and")))
                self.assertTrue(p.proved, p.reason)
                self.assertEqual(same_as(c, sketch(args, lambda s: build(s, "or"))).proved, w == 1)  # for one bit twice anything is 0


# -- from LLVM IR --------------------------------------------------------------------------------------------------------------

IR = """
declare void @panic() noreturn

define noundef i32 @no_cases(i32 noundef %x, i32 noundef %y) nounwind {
  switch i32 %x, label %only [ ]
only:
  %r = add i32 %x, %y
  ret i32 %r
}

define noundef i32 @nobody_gets_there(i32 noundef %x, i32 noundef %y) nounwind {
  br label %out
lost:
  %z = mul i32 %x, 77
  br label %out
out:
  %w = phi i32 [ %y, %0 ], [ %z, %lost ]
  %r = add i32 %x, %w
  ret i32 %r
}

define noundef i32 @lanes(i32 noundef %x, i32 noundef %y) nounwind {
  %a = insertelement <2 x i32> poison, i32 %x, i64 0
  %b = insertelement <2 x i32> %a, i32 %y, i64 1
  %c = shufflevector <2 x i32> %b, <2 x i32> poison, <2 x i32> <i32 1, i32 0>
  %t = icmp ult <2 x i32> %b, %c
  %s = select <2 x i1> %t, <2 x i32> %b, <2 x i32> zeroinitializer
  %p = extractelement <2 x i32> %s, i64 0
  %q = extractelement <2 x i32> %s, i64 1
  %r = or i32 %p, %q
  ret i32 %r
}

define noundef i32 @fields(i32 noundef %x, i32 noundef %y) nounwind {
  %a = insertvalue { i32, { i32, i32 } } poison, i32 %x, 0
  %b = insertvalue { i32, { i32, i32 } } %a, i32 %y, 1, 1
  %p = extractvalue { i32, { i32, i32 } } %b, 0
  %q = extractvalue { i32, { i32, i32 } } %b, 1, 1
  %r = add i32 %p, %q
  ret i32 %r
}

define noundef i32 @a_field_without_a_value(i32 noundef %x, i32 noundef %y) nounwind {
  %a = insertvalue { i32, i32 } poison, i32 %x, 0
  %p = extractvalue { i32, i32 } %a, 1
  %f = freeze i32 %p
  %c = icmp eq i32 %f, 0
  br i1 %c, label %ok, label %bad
bad:
  call void @panic()
  unreachable
ok:
  ret i32 %x
}

define noundef i24 @w24(i24 noundef %x, i24 noundef %y) nounwind {
  %r = add i24 %x, %y
  ret i24 %r
}

define noundef i128 @w128(i128 noundef %x, i128 noundef %y) nounwind {
  %r = add i128 %x, %y
  ret i128 %r
}

define noundef i256 @w256(i256 noundef %x, i256 noundef %y) nounwind {
  %r = add i256 %x, %y
  ret i256 %r
}

define noundef i1 @w1(i1 noundef %x, i1 noundef %y) nounwind {
  %r = add i1 %x, %y
  ret i1 %r
}
"""


class Shapes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_evis_summaries_lto as S  # opt with the library
        cls.contracts = {c["metadata"]["function"]: c for c in S.extract(S.HEAD + IR)}

    def say(self, name, build):
        """What the gate says to these results in place of what the function returns"""
        c = self.contracts[name]
        self.assertTrue(c["contract_complete"], c.get("unaccounted"))
        s = hacks.Sketch(region.RegionContract(c))
        return same_as(c, s.contract([build(s, c["args"][0]["w"], s.arg(0), s.arg(1))]))

    def test_still_all_of_them_are_understood(self):
        add, sub = (lambda s, w, x, y, op=op: s.node(op, w, x, y) for op in ("add", "sub"))
        small = lambda s, w, x, y, op="ult": s.node("ite", w, s.node("eq", 1, x, y), s.const(w, 0), s.node("ite", w, s.node(op, 1, x, y), x, y))  # noqa: E731
        for name, right, wrong in (("no_cases", add, sub), ("nobody_gets_there", add, sub), ("fields", add, sub), ("lanes", small, functools.partial(small, op="ugt")),
                                   ("w24", add, sub), ("w128", add, sub), ("w256", add, sub), ("w1", add, lambda s, w, x, y: s.node("or", w, x, y))):
            with self.subTest(name):
                p = self.say(name, right)
                self.assertTrue(p.proved, p.reason)
                self.assertFalse(self.say(name, wrong).proved)

    def test_still_a_field_that_was_never_set(self):
        """`freeze` gives any number for it, so the way to the panic is not dead."""
        c = self.contracts["a_field_without_a_value"]
        panic = next(i for i, x in enumerate(c["exits"]) if x["target_kind"] == "noreturn_panic")
        self.assertFalse(gate(c, laws.DeadGuard("exit", panic, 0)).proved)


# -- processes -----------------------------------------------------------------------------------------------------------------

def slowly(job):
    if job:
        time.sleep(60)
    return job


def hang_up(job):
    """The first time, closes its end of the pipe and goes on without anybody"""
    flag = Path(job)
    if not flag.exists():
        flag.write_text("here")
        os.closerange(3, 200)
        time.sleep(60)
    return "done"


def children():
    return Path(f"/proc/self/task/{os.getpid()}/children").read_text().split()


class Workers(unittest.TestCase):
    def test_nothing_is_left_of_an_early_end(self):
        before, files = children(), []
        with at_most(60):
            for _ in range(4):
                for answer in census.in_processes(slowly, [0, 1, 1, 1], 2):
                    self.assertEqual(answer, 0)
                    break
                self.assertEqual(children(), before)
                files.append(len(os.listdir("/proc/self/fd")))
        self.assertEqual(files[1:], files[:1] * 3)

    def test_a_worker_that_hangs_up_and_stays(self):
        flag = ROOT / f"target/evis-hardening-{os.getpid()}"
        flag.parent.mkdir(exist_ok=True)
        self.addCleanup(flag.unlink, missing_ok=True)
        done = len(census.CRASHES)
        self.addCleanup(lambda: census.CRASHES.__delitem__(slice(done, None)))
        with at_most(30), mock.patch.object(census, "GRACE", 0.5, create=True), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(list(census.in_processes(hang_up, [str(flag)], 1)), ["done"])
        self.assertEqual([x["try"] for x in census.CRASHES[done:]], [1])
        self.assertEqual(children(), [])


# -- the same every time -------------------------------------------------------------------------------------------------------

def report():
    """Digests, questions and answers about some contracts, for a process with another hash seed"""
    verify.TEXTS = []
    out, args = [], [arg(32), arg(32, noundef=False)]
    many = {i: [j for j in (i + 3, i + 1, i // 2, 40) if j != i] for i in range(12)}
    out += [functions(many)[f"f{i}#fn"].deep() for i in range(12)]
    two = lambda f: sketch(TWO, lambda s: ([f(lambda op, *a: s.node(op, 32, *a), s.arg(0), s.arg(1), s)], None))  # noqa: E731
    pairs = [(ladder("ite", 60), ladder("ite", 60, other=True)), (swaps(20), SUM), (SUM, two(lambda f, x, y, s: f("add", f("xor", x, y), f("shl", f("and", x, y), s.const(32, 1))))),
             (SUM, two(lambda f, x, y, s: f("add", f("or", x, y), f("and", x, y)))), (two(lambda f, x, y, s: f("and", x, y)), two(lambda f, x, y, s: f("sub", f("or", x, y), f("xor", x, y)))),
             (sketch(args, lambda s: ([s.const(32, 0)], None)), sketch(args, lambda s: ([s.node("mul", 32, s.arg(1), s.node("shl", 32, s.arg(0), s.arg(1)))], None)))]
    for a, b in pairs:
        p = same_as(a, b)
        out.append([p.proved, p.reason, p.requires, p.queries, p.rewritten, p.digest])
    for op in ("fmuladd", "minnum"):
        c = twins(op)
        p = gate(c, claims.FloatDeadGuard("exit", 1, 0))
        out.append([p.proved, p.reason, p.queries, second_opinion(c, "FloatDeadGuard", {"what": "exit", "index": 1, "value": 0, "invariants": []})[0]])
    return {"answers": out, "questions": len(verify.TEXTS), "texts": hashlib.sha256("\n".join(verify.TEXTS).encode()).hexdigest()}


def sources():
    for f in sorted((ROOT / "tools/pare_contract").glob("*.py")):
        yield f.name, ast.parse(f.read_text())


class Stable(unittest.TestCase):
    def test_still_the_same_with_every_hash_seed(self):
        said = []
        for seed in ("0", "1", "4711"):
            r = subprocess.run([sys.executable, "-B", "-c", "import json, test_evis_contract_hardening as t; print(json.dumps(t.report()))"], cwd=ROOT / "tools", capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": seed})
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            said.append(json.loads(r.stdout.splitlines()[-1]))
        self.assertGreater(said[0]["questions"], 2)
        self.assertEqual(said[0], said[1])
        self.assertEqual(said[0], said[2])

    def test_still_no_default_that_can_change(self):
        kinds = ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp
        fresh = {"list", "dict", "set", "defaultdict", "Counter", "OrderedDict", "deque", "bytearray"}
        bad = []
        for name, tree in sources():
            for f in ast.walk(tree):
                if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    for d in (*f.args.defaults, *f.args.kw_defaults):
                        if isinstance(d, kinds) or isinstance(d, ast.Call) and getattr(d.func, "attr", getattr(d.func, "id", "")) in fresh:
                            bad.append(f"{name}:{d.lineno}")
        self.assertEqual(bad, [])

    def test_no_cache_that_keeps_objects_alive(self):
        """functools.lru_cache on a method holds on to every object that it was ever called on, with all that belongs to it."""
        bad = [f"{name}:{f.lineno} {f.name}" for name, tree in sources() for c in ast.walk(tree) if isinstance(c, ast.ClassDef) for f in c.body
               if isinstance(f, ast.FunctionDef) and any(isinstance(x, (ast.Name, ast.Attribute)) and getattr(x, "attr", getattr(x, "id", "")) in ("lru_cache", "cache") for d in f.decorator_list for x in ast.walk(d))]
        self.assertEqual(bad, [])
        all_ = corpus_of({0: [1], 1: []})
        e = all_.places["file", "m", "f0#fn"]
        self.assertEqual(all_.level(e), 1)
        self.assertTrue(all_.deep(e))
        gone = weakref.ref(all_)
        del all_
        self.assertIsNone(gone())

    def test_still_nothing_is_kept_of_a_builder(self):
        """Terms, both solvers and all their questions go when the builder goes, and not when the garbage collector feels like it."""
        import z3
        main, gone = z3.main_ctx(), []
        for i in range(3):
            with verify.one_builder():
                b = verify.builder()
                x, y = b.sym("x", 32), b.sym("y", 32)
                self.assertTrue(verify.prove(b, [b.ult(x, y)], b.inv(b.eq(b.mul(x, b.const(32, 2)), b.add(b.mul(y, b.const(32, 2)), b.const(32, 2 * i + 1)))), verify.Stats()))
                self.assertIsNotNone(b.session)
                gone += [weakref.ref(b), weakref.ref(b.session)]
                del b, x, y
        self.assertEqual([r() for r in gone], [None] * 6)
        self.assertIs(z3.main_ctx(), main)


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("-")]
    unittest.main(argv=[sys.argv[0], *(a for a in sys.argv[1:] if a.startswith("-")), *names], verbosity=2)
