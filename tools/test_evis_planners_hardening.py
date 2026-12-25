#!/usr/bin/env python3
"""Tests of what the planners of Engine A do with loops that they do not plan and with texts that are broken: `turns.py`, `walker_turn.py`, `byte_class.py`, `coldexit_planner.py`,
`dynout_planner.py`, `reduce_planner.py`.

    python3 tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_planners_hardening.py [Class ...]

Three things. Every loop that a survey names comes back as a row, and one without a plan says why. A text from outside may be as broken as it likes and is refused, while a
mistake in the program stops the run. And what a candidate of `dynout_planner` says about its cost is what the plugin does.
"""
import contextlib
import copy
import io
import itertools
import json
import os
import random
import shutil
import struct
import sys
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import test_evis_vec_coldexit as cold  # noqa: E402
import test_evis_vec_dynout as dyn  # noqa: E402
import test_evis_vec_reduce as red  # noqa: E402
import z3 as z  # noqa: E402
from evis_opt import adapters  # noqa: E402
from pare_opt_x86 import byte_class  # noqa: E402
from pare_opt_x86_ext import coldexit_planner, coldexit_proofs, dynout_planner, dynout_proofs, reduce_planner, reduce_proofs, turns, walker_turn  # noqa: E402
from pare_x86_core import solver  # noqa: E402

MISTAKES = TypeError, AttributeError, NameError, UnboundLocalError
WALKER = {x["name"]: x["turn"] for x in json.loads((TOOLS / "fixtures/walker_turns.json").read_text())["turns"]}


def node(op, w, a=(), c=(), **more):
    return {"op": op, "w": w, "a": list(a), "c": [str(x) for x in c], **more}


def text(*nodes, **more):
    """A turn of a loop that does nothing but compute these"""
    return {"nodes": list(nodes), **{k: [] for k in ("streams", "tables", "blocks", "slots")}, **more}


def stream(root, stride, lo, hi, reads=True):
    return {"root": root, "stride": stride, "lo": lo, "hi": hi, "reads": reads, "writes": not reads}


def addressed(stride, *offsets, w=8, **more):
    """Loads of w bits at root + stride * turn + offset. The root is node 0, the turn node 1, and the loads are nodes 3, 5, .."""
    nodes = [node("sym", 64, of=0), node("turn", 64)]
    for off in offsets:
        nodes += [node("sum", 64, [0, 1], [off % 2**64, 1, stride % 2**64]), node("load", w, [len(nodes)])]
    return text(*nodes, **more)


# -- a turn as text ---------------------------------------------------------------------------------------------------------------------

class Texts(unittest.TestCase):
    """`Turn` takes what the plugin writes, and refuses everything else with a ValueError, a KeyError or an IndexError"""

    def refuses(self, d, why, kind=turns.Turn):
        with self.assertRaises(ValueError) as e:
            kind(d)
        self.assertIn(why, str(e.exception))

    def test_what_is_no_turn(self):
        for d in ("[]", "7", '"x"', "null", [], None, 7):
            self.refuses(d, "no object")
        self.refuses("{", "")  # no JSON at all
        for k in turns.LISTS:
            with self.assertRaises(KeyError):
                turns.Turn({x: v for x, v in text().items() if x != k})
            self.refuses(text(**{k: None}) if k != "nodes" else dict(text(), nodes=None), "no list of objects")
            self.refuses(dict(text(), **{k: [None]}), "no list of objects")
        self.assertEqual(turns.Turn(json.dumps(text())).nodes, [])  # an empty one is a turn
        for k in ("op", "w", "a", "c"):
            with self.assertRaises(KeyError):
                turns.Turn(text({x: v for x, v in node("sym", 8).items() if x != k}))

    def test_formulas_that_go_in_circles(self):
        """An operand of -1 was the last formula of all, and if that is the one with this operand `value` never came to an end"""
        for a in ([-1, 0], [1, 0], [2, 0], [99, 0]):
            self.refuses(text(node("sym", 8, of=0), node("add" if a == [99, 0] else "mul", 8, a)), "made of a later one")

    def test_operands_that_do_not_fit(self):
        """Python and Z3 have errors of their own for these, which are none that a planner refuses a loop for"""
        a, b, c = node("sym", 8, of=0), node("sym", 24, of=1), node("sym", 1, of=2)
        for bad in (node("mul", 8, [0]), node("mul", 8, [0, 1]), node("mul", 24, [0, 0]), node("eq", 8, [0, 0]), node("eq", 1, [0, 1]), node("not", 8, []), node("select", 8, [0, 0, 0]), node("select", 8, [2, 0, 1]),
                    node("zext", 8, [1]), node("sext", 1, [0]), node("ext", 8, [0], [1]), node("ext", 8, [1], [-1]), node("ext", 8, [1]), node("concat", 16, [0, 1]), node("concat", 8, []), node("sum", 8, [0], [1]),
                    node("sum", 8, [1], [0, 1]), node("const", 8), node("fcmp", 1, [0, 0], [16]), node("fma", 8, [0, 0]), node("udiv", 8, [0], [0]), node("srem", 8, [0], [256]), node("load", 8, [0]),
                    node("uadd_sat", 8, [0]), node("ctlz", 8, [1]), node("sitofp", 32, [])):
            with self.subTest(node=bad):
                self.refuses(text(a, b, c, bad), "other operands")
        for bad in (dict(a, w=0), dict(a, w=-8), dict(a, w=10**30), dict(a, w="8"), dict(a, w=None), dict(a, w=True), dict(a, a=None), dict(a, a=["0"]), dict(a, c=[None]), dict(a, c="1"), dict(a, op=None)):
            self.refuses(text(bad), "no formula")

    def test_bytes_only(self):
        """A load of seven bits was one of no byte at all, and everything about it was true"""
        for w in (1, 7, 12):
            self.refuses(text(node("sym", 64, of=0), node("load", w, [0])), "other operands")
            self.refuses(text(node("sym", w, of=0), node("sym", 64, of=1), streams=[stream(1, 1, 0, 1, False)], outs=[{"stream": 0, "elements": [[0, 0]]}]), "made of bytes")
        self.assertEqual(turns.Turn(addressed(3, 0, w=24, streams=[stream(0, 3, 0, 3)])).place(3), ("stream", 0, 0))
        self.assertEqual(turns.Turn(addressed(16, 0, w=128, streams=[stream(0, 16, 0, 16)])).place(3), ("stream", 0, 0))

    def test_areas(self):
        one = lambda **change: addressed(4, 0, streams=[{**stream(0, 4, 0, 4), **change}])  # noqa: E731
        for change in (dict(stride=0), dict(lo=4), dict(hi=0)):
            self.refuses(one(**change), "does not move, or without a byte")
        for change in (dict(stride="4"), dict(stride=None), dict(lo=None), dict(hi=4.0), dict(root=None), dict(root="0"), dict(root=[0])):
            self.refuses(one(**change), "something else than a number")
        for root in (-1, 4):
            self.refuses(one(root=root), "a formula that is not there")
        for k in ("tables", "blocks"):
            self.refuses(text(**{k: [{"root": 0}]}), "a formula that is not there")
        self.refuses(text(node("sym", 64, of=0), slots=[{"first": 0, "form": 0, "now": 1}]), "a formula that is not there")
        self.refuses(text(node("sym", 8, of=0), outs=[{"stream": -1, "elements": [[0, 0]]}]), "a stream that is not there")
        turns.Turn(text(outs=[{"stream": -1, "elements": []}]))  # `reduce_proofs` writes this for a turn that stores nothing

    def test_references_outside_formulas(self):
        # These indices never appear in a node's operand list. A negative one would select a different formula.
        for change in (dict(first=[[]]), dict(late=[-1]), dict(apart=[None]), dict(beside=[[0, -1, True]]),
                       dict(looks=[{"bound": {}}]), dict(reductions=[{"lane_node": -1}]), dict(cursors=[{"first": 1}]),
                       dict(when=-1), dict(when=0), dict(distance=[]), dict(out={"root": -1, "stride": 1}),
                       dict(elements=[[0, -1]]), dict(elements=[[0, 0, 0]])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                turns.Turn(text(node("sym", 64, of=0), **change))
        for parser in (turns.Turn, walker_turn.Turn):
            with self.assertRaises(ValueError):
                parser("[" * 2000 + "]" * 2000)

    def test_an_opcode_that_nobody_knows(self):
        """The text may have it, since somebody else may know it, but nobody computes it"""
        t = turns.Turn(text(node("sym", 8, of=0), node("rotate", 8, [0])))
        for on in (turns.OnNumbers(), turns.OnZ3()):
            with self.assertRaisesRegex(ValueError, "node rotate"):
                t.value(on, 1, lambda i, n: on.const(8, 1) if n["op"] == "sym" else None, {})

    def broken(self, d, rng):
        """The text with one thing in it that does not belong there"""
        d = copy.deepcopy(d)
        spots = []

        def walk(x):
            for k in x if isinstance(x, dict) else range(len(x)):
                spots.append((x, k))
                if isinstance(x[k], (dict, list)):
                    walk(x[k])
        walk(d)
        x, k = rng.choice(spots)
        how = rng.randrange(8)
        if how == 0:
            del x[k]
        else:
            x[k] = [None, "x", -1, 10**30, [], {}, 1.5][how - 1]
        return d

    def everything(self, t):
        """All that somebody asks a turn"""
        on = turns.OnNumbers()
        known = lambda i, n: on.const(n["w"], 5) if n["op"] in ("sym", "init", "start", "turn", "load", "kept", "carried") else None  # noqa: E731
        t.below(range(len(t.nodes))), t.counts(range(len(t.nodes)))
        for i, n in enumerate(t.nodes):
            t.lin(i), t.always(i)
            if n["op"] == "load":
                t.place(i)
            t.value(on, i, known, {})

    def test_anything_that_is_broken(self):
        """Whatever is wrong with a text, it is refused or it is read. No other error, and it always comes to an end"""
        rng, refused, some = random.Random(1), 0, [(walker_turn.Turn, d) for d in WALKER.values()]
        some += [(turns.Turn, addressed(-4, 0, 1, streams=[stream(0, -4, 0, 2)], outs=[], slots=[{"first": 0, "form": 0, "now": 0}]))]
        for kind, d in some:
            self.everything(kind(d))
            for _ in range(400):
                bad = self.broken(d, rng)
                try:
                    self.everything(kind(bad))
                except turns.MALFORMED:
                    refused += 1
                except Exception as e:
                    raise AssertionError(f"{type(e).__name__}: {e}\n{json.dumps(bad)}") from e
        self.assertGreater(refused, 3000)

    def test_a_walker_turn(self):
        good = next(iter(WALKER.values()))
        for d in (None, [], "null", "[1]", {}, {**good, "v": 1}, {k: v for k, v in good.items() if k != "asks"}, {**good, "more": 1}):
            self.refuses(d, "another version", walker_turn.Turn)
        moved = next(d for d in WALKER.values() if d["cursors"])
        for k, bad in (("mask", -1), ("mask", None), ("mask", 10**6), ("unit", 0), ("unit", "1")):
            with self.assertRaises(ValueError, msg=(k, bad)):
                walker_turn.Turn({**moved, "cursors": [{**moved["cursors"][0], k: bad}, *moved["cursors"][1:]]})
        for more in (dict(streams=[{**s, "stride": 0} for s in moved["streams"]]), dict(lookahead=None), dict(first=[-1]), dict(apart=[[0]]), dict(asks=[{"stream": 0}])):
            with self.assertRaises(turns.MALFORMED, msg=more):
                walker_turn.Turn({**moved, **more})


class Streams(unittest.TestCase):
    """Which stream a load is one of"""

    def test_backwards(self):
        t = turns.Turn(addressed(-4, 0, -4, w=32, streams=[stream(0, -4, -4, 4)]))
        self.assertEqual([t.place(3), t.place(5)], [("stream", 0, 0), ("stream", 0, -4)])

    def test_two_clusters_of_one_array(self):
        """a[8 i] and a[8 i + 4096], far apart, are two streams with one root and one stride. The first one was taken for both"""
        far = [stream(0, 8, 0, 8), stream(0, 8, 4096, 4104)]
        for streams in (far, far[::-1]):
            t = turns.Turn(addressed(8, 0, 4096, 4100, w=32, streams=streams))
            low, high = (streams.index(s) for s in far)
            self.assertEqual([t.place(i) for i in (3, 5, 7)], [("stream", low, 0), ("stream", high, 4096), ("stream", high, 4100)])

    def test_what_turn_0_reads(self):
        d = text(node("sym", 64, of=0), node("sum", 64, [0], [4096, 1]), node("load", 64, [1]), streams=[stream(0, 8, 0, 8), stream(0, 8, 4096, 4104)])
        self.assertEqual(turns.Turn(d).place(2), ("first", 1, 4096))

    def test_as_before_if_none_has_it(self):
        """A load that is in none of them stays with the first one, and whoever compares bytes and area finds out"""
        t = turns.Turn(addressed(8, 4, w=64, streams=[stream(0, 4, 0, 99), stream(0, 8, 0, 8), stream(0, 8, 4096, 4104)]))
        self.assertEqual(t.place(3), ("stream", 1, 4))
        with self.assertRaisesRegex(ValueError, "neither in a stream nor in a table"):
            turns.Turn(addressed(8, 0, streams=[stream(0, 4, 0, 4)])).place(3)


# -- formulas ---------------------------------------------------------------------------------------------------------------------------

class Formulas(unittest.TestCase):
    def test_odd_numbers_of_bits(self):
        """Each operation for widths that no register has: the integers of Python say what the formula of Z3 says"""
        rng = random.Random(2)
        two = ("mul", "and", "or", "xor", "shl", "lshr", "ashr", "umin", "umax", "smin", "smax", *turns.PAIRS)
        for w in (1, 2, 7, 24, 33, 128):
            a, b, c = node("sym", w, of=0), node("sym", w, of=1), node("sym", 1, of=2)
            asked = [node(op, w, [0, 1]) for op in two] + [node(op, 1, [0, 1]) for op in ("eq", "ult", "slt")] + [node(op, w, [0]) for op in ("not", *turns.UNARY)]
            asked += [node("select", w, [2, 0, 1]), node("zext", w + 5, [0]), node("sext", w + 5, [0]), node("ext", 1, [0], [w - 1]), node("concat", 2 * w + 1, [0, 2, 1]), node("sum", w, [0, 1], [3 % 2**w, 2**w - 1, 1])]
            t = turns.Turn(text(a, b, c, *asked))
            edges = {0, 1, 2**w - 1, 2 ** (w - 1), 2 ** (w - 1) - 1}
            pairs = [*itertools.product(edges, edges), *((rng.randrange(2**w), rng.randrange(2**w)) for _ in range(20))]
            for (x, y), i in itertools.product(pairs, range(3, len(t.nodes))):
                given = {0: x, 1: y, 2: x & 1}
                n, s = (t.value(on, i, lambda j, m: on.const(m["w"], given[j]) if j < 3 else None, {}) for on in (turns.OnNumbers(), turns.OnZ3()))  # noqa: B023
                self.assertEqual(n, (z.simplify(s).as_long(), s.size()), (t.nodes[i], x, y))

    def test_the_bits_of_one_bit_backwards(self):
        """Z3 puts together two things or more"""
        x = z.BitVec("x", 1)
        self.assertTrue(turns.on_bits("bitreverse", x).eq(x))

    def test_an_integer_is_rounded_once(self):
        """2^60 + 2^36 + 1 is a little more than half the way between two numbers of 24 digits. In double precision the little is lost first"""
        one = lambda w, v, out: turns.OnNumbers().ieee("sitofp", out, [(v % 2**w, w)])[0]  # noqa: E731
        self.assertEqual(one(64, 2**60 + 2**36 + 1, 32), struct.unpack("<I", struct.pack("<f", 2.0**60 + 2.0**37))[0])
        rng = random.Random(3)
        for v in (0, 1, -1, 2**31 - 1, -(2**31), 2**24 + 1, *(rng.randrange(-(2**31), 2**31) for _ in range(300))):  # no digit is lost on the way through double precision
            self.assertEqual(one(32, v, 32), struct.unpack("<I", struct.pack("<f", v))[0], v)
            self.assertEqual(one(64, v, 64), struct.unpack("<Q", struct.pack("<d", v))[0], v)

    def test_numbers_of_other_sizes(self):
        on = turns.OnNumbers()
        for name, w, args in (("fadd", 16, [(1, 16)] * 2), ("fpext", 32, [(1, 16)]), ("fptrunc", 16, [(1, 64)]), ("sitofp", 16, [(1, 32)]), ("less", 1, [(1, 80)] * 2)):
            with self.assertRaisesRegex(ValueError, "with numbers of"):
                on.ieee(name, w, args)


class Deep(unittest.TestCase):
    """Formulas that nobody can walk down into without running out of stack"""
    N = 20000

    def sums(self, n):
        return text(node("sym", 64, of=0), node("turn", 64), *(node("sum", 64, [i + 1, 0], [1, 1, 1]) for i in range(n)))

    def test_sums_in_sums(self):
        t = turns.Turn(self.sums(self.N))
        self.assertEqual(t.lin(self.N + 1), (self.N, {0: self.N, 1: 1}))
        self.assertEqual(t.counter({"kind": "unsigned", "node": self.N + 1}), (self.N, [0], 1))
        on = turns.OnNumbers()
        self.assertEqual(t.value(on, self.N + 1, lambda i, n: on.const(64, 1) if i < 2 else None, {}), (2 * self.N + 1, 64))

    def test_a_number_in_many_pieces(self):
        """The pieces of a constant come in the order in which they stand there, however they are put together"""
        x, y, want = z.BitVecVal(1, 8), z.BitVecVal(1, 8), 1
        for k in range(3000):
            x = z.Concat(x, z.BitVecVal(k % 256, 8))
            y = z.Concat(z.BitVecVal(k % 256, 8), y)
            want = want << 8 | k % 256
        self.assertEqual(turns.constant(x), want)
        self.assertEqual(turns.constant(y), sum(k % 256 << 8 * (k + 1) for k in range(3000)) + 1)
        self.assertEqual(turns.constant(z.Concat(z.Concat(z.BitVecVal(5, 3), z.BitVecVal(1, 1)), z.BitVecVal(2, 4))), 0b10110010)
        self.assertIsNone(turns.constant(z.Concat(z.BitVecVal(5, 3), z.BitVec("x", 1))))

    def test_what_is_deep(self):
        self.assertTrue(turns.deep(json.dumps(self.sums(turns.DEEP + 1))))
        self.assertTrue(turns.deep("block", None, b"\x90", {"body": {"nodes": self.sums(turns.DEEP + 1)["nodes"]}}))
        self.assertFalse(turns.deep(self.sums(turns.DEEP // 2), "expand", 8, None, {"kind": "loop"}, json.dumps(next(iter(WALKER.values())))))

    def test_only_a_deep_formula_is_a_reason(self):
        def down(*_):
            return down()
        self.assertEqual(turns.answer(down, (json.dumps(self.sums(turns.DEEP + 1)),)), (None, turns.TOO_DEEP))
        with self.assertRaises(RecursionError):  # the program has no end, not the formula
            turns.answer(down, (json.dumps(self.sums(3)),))


# -- sets of bytes ------------------------------------------------------------------------------------------------------------------------

class Bytes(unittest.TestCase):
    ALL = frozenset(range(256))

    def test_no_byte_and_every_byte(self):
        for kind, name in itertools.product(byte_class.ORDERS, byte_class.TABLES):
            for s in (frozenset(), self.ALL):
                self.assertIsNone(byte_class.rows(name, s))
                with self.assertRaisesRegex(ValueError, "nothing to look for"):
                    byte_class.choose(kind, s)

    def test_one_byte_and_all_but_one(self):
        """Every order says each of these sets, and says exactly it"""
        for kind, x in itertools.product(byte_class.ORDERS, range(256)):
            for s in ({x}, self.ALL - {x}):
                name, tables = byte_class.choose(kind, s)
                self.assertEqual(byte_class.skipped(name, tables), s)
            self.assertEqual(name, "eq1")
            self.assertEqual(byte_class.choose(kind, {x})[0], "range")

    def test_the_same_every_time(self):
        """Whatever the set was made of, and in whatever order"""
        rng = random.Random(4)
        for _ in range(200):
            some = rng.sample(range(256), rng.randrange(1, 256))
            for kind in byte_class.ORDERS:
                got = byte_class.choose(kind, some)
                self.assertEqual(got, byte_class.choose(kind, set(reversed(some))))
                self.assertEqual(got, byte_class.choose(kind, bytes(sorted(some))))
                self.assertEqual(byte_class.skipped(*got), frozenset(some))

    def test_classes_that_nobody_knows(self):
        """Not only if the set is one that could have tables"""
        for s in ((), self.ALL, {1}):
            for name in ("eq4", "", None, "rows"):
                with self.assertRaisesRegex(ValueError, "no such class"):
                    byte_class.rows(name, s)
                with self.assertRaisesRegex(ValueError, "no such class"):
                    byte_class.skipped(name, [])
            with self.assertRaisesRegex(ValueError, "no such order"):
                byte_class.choose("arm", s)

    def test_what_is_no_byte(self):
        for s in ({256}, {-1}, {1, 300}, {"a"}, {None}, {1.5}):
            with self.assertRaisesRegex(ValueError, "something else than bytes"):
                byte_class.choose("x86", s)
            with self.assertRaisesRegex(ValueError, "something else than bytes"):
                byte_class.rows("eq1", s)

    def test_read_the_validated_rows(self):
        for name in ("eq1", "range", "nib", "full"):
            idle = self.ALL - {65}
            tables = byte_class.rows(name, idle)
            self.assertEqual(byte_class.skipped(name, iter(tables)), idle)
            self.assertEqual(byte_class.skipped(name, [iter(r) for r in tables]), idle)
        for bad in ([16], [None], [[False] * 16], [[-1] * 16], [[256] * 16]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                byte_class.skipped("eq1", bad)
        for bad in ([False], [1, 1.0], [[1]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                byte_class.choose("x86", bad)

    def test_tables_that_the_plugin_would_not_take(self):
        """`classFits` of evis_seq_byterun.cpp: the number of rows, their size, and what stands in those that are there for the instructions"""
        self.assertEqual(set(byte_class.TABLES), {x for order in byte_class.ORDERS.values() for x in order})
        sets = [{1}, self.ALL - {9}, self.ALL - {9, 10}, self.ALL - {1, 5, 9}, set(range(128)), set(range(32, 127)), self.ALL - {34, 92}, {*range(128, 256), 65}, {48, 200, 201}]
        seen = set()
        for name, s in itertools.product(byte_class.TABLES, sets):
            if (tables := byte_class.rows(name, s)) is None:
                continue
            seen.add(name)
            self.assertEqual(len(tables), byte_class.TABLES[name])
            wrong = [tables + [bytes(16)], tables[:-1] if tables else [b""], [r[:15] for r in tables] or [bytes(16)]]
            if name.startswith("eq") or name == "range":
                wrong.append([bytes([r[0]] * 15 + [r[0] ^ 1]) for r in tables])  # looks for another byte in the last place
            if name in ("low", "high", "full"):
                wrong.append([*tables[:2], bytes(16), *tables[3:]])
            for bad in wrong:
                with self.subTest(name=name, bad=bad), self.assertRaisesRegex(ValueError, "do not fit"):
                    byte_class.skipped(name, bad)
        self.assertEqual(seen, set(byte_class.TABLES))


# -- planners -------------------------------------------------------------------------------------------------------------------------------

DIAMOND = dyn.shape("diamond", [], dyn.element(8) + "  %tt = trunc i64 %t to i8\n  %k = icmp ult i8 %x, %tt\n  %two = shl nuw i64 %i, 1\n  br i1 %k, label %one, label %other\none:\n" + dyn.put(8, "%x", "%two", k="0") +
                    "  %w0 = or disjoint i64 %two, 1\n" + dyn.put(8, "7", "%w0", k="1") + "  br label %back\nother:\n" + dyn.put(8, "9", "%two", k="2") + "  %w1 = or disjoint i64 %two, 1\n" + dyn.put(8, "%x", "%w1", k="3") + "  br label %back\nback:", "  ret i64 %n")
TWO = """define void @nested(ptr noalias noundef %p, i64 noundef %n, ptr noalias noundef %q) #0 {
entry:
  br label %outer
outer:
  %j = phi i64 [ 0, %entry ], [ %jn, %outer.end ]
  br label %loop
loop:
  %i = phi i64 [ 0, %outer ], [ %in, %loop ]
  %a = getelementptr inbounds i8, ptr %p, i64 %i
  %x = load volatile i8, ptr %a, align 1
  %in = add nuw i64 %i, 1
  %more = icmp ult i64 %in, 77
  br i1 %more, label %loop, label %outer.end
outer.end:
  %jn = add nuw i64 %j, 1
  %again = icmp ult i64 %jn, %n
  br i1 %again, label %outer, label %end
end:
  ret void
}
"""


class Planner:
    """One of the three, with a module that has loops for it, loops that it does not want, and loops that the plugin refuses"""

    def __init__(self, name, planner, proofs, tests, text):
        self.name, self.planner, self.proofs, self.tests, self.text = name, planner, proofs, tests, text
        self.at = None

    def look(self):
        """(contracts, folder with the survey, the files of the survey), made once"""
        if self.at is None:
            contracts, survey = self.tests.look(f"hard-{self.name}", self.text)
            self.at = contracts, survey if survey.name == "vec" else survey.parent
        return *self.at, sorted((self.at[1] / self.name).glob("*.json"))


PLANNERS = {
    "coldexit": Planner("coldexit", coldexit_planner, coldexit_proofs, cold, cold.module(cold.CHECKED, cold.ADD8, cold.TABLE8, TWO)),
    "dynout": Planner("dynout", dynout_planner, dynout_proofs, dyn, dyn.module(dyn.keep(32), dyn.expansions()["twice"], dyn.expansions()["escape"], DIAMOND, *dyn.copies().values(), dyn.keep(8, "volatile").replace("store i8", "store volatile i8"), TWO)),
    "reduce": Planner("reduce", reduce_planner, reduce_proofs, red, red.module(red.plain("add", 32), red.chosen("umin", 16), *(f for f, _ in red.refused().values()), TWO)),
}


@contextlib.contextmanager
def environment(**new):
    """Set, or gone if None"""
    with mock.patch.dict(os.environ, {k: v for k, v in new.items() if v is not None}):
        for k, v in new.items():
            if v is None:
                os.environ.pop(k, None)
        yield


SWITCHES = dict.fromkeys(("EVIS_DYNOUT_COMPACT", "EVIS_DYNOUT_COPIES", "EVIS_DYNOUT_BLOCKS"))


class NoLoopIsLost(unittest.TestCase):
    """Whatever the survey names comes back with a plan or with a reason"""

    def named(self, files):
        """[(function, header)] of all loops in the files of a survey, and those whose turn the plugin has understood"""
        loops = [x for f in files for m in (json.loads(f.read_text()),) for x in (*m["loops"], *m.get("refused", ()))]
        return sorted((x["function"], x["header"]) for x in loops), {(x["function"], x["header"]) for x in loops if "turn" in x}

    def complete(self, files, found, rows, force=None):
        """A test that forces a number of turns gets no rows for what the plugin has refused. Everybody else gets all"""
        everything, understood = self.named(files)
        self.assertEqual(sorted((r["function"], r["header"]) for r in rows), everything if force is None else sorted(understood))
        for r in rows:
            self.assertIsInstance(r["why"], str, r["function"])
        self.assertEqual(sorted((r["function"], r["header"]) for r in rows if not r["why"]), sorted((c.function, c.header_block) for c in found))

    def test_each_loop_has_a_row(self):
        for name, p in PLANNERS.items():
            with self.subTest(planner=name), environment(**SWITCHES):
                contracts, survey, files = p.look()
                everything, understood = self.named(files)
                self.assertTrue(understood and len(everything) > len(understood))
                for force in (None, "any"):
                    found, evidence, rows = p.planner.make(contracts, survey, force=force)
                    self.complete(files, found, rows, force)
                    self.assertTrue(found)
                    self.assertEqual(set(evidence), {c.proof_id for c in found})
                    refused = {(r["function"], r["header"]): r["why"] for r in rows if "turn" not in r} if force is None else refused
                self.assertEqual(set(refused), set(everything) - understood)
                for why in refused.values():
                    self.assertRegex(why, r"^the plugin: .{6,}")

    def test_only_some_of_them(self):
        """Who asks for some loops gets no rows about others, whether they are refused or not. A question about something that a refused loop does not have is none about it"""
        for name, p in PLANNERS.items():
            with self.subTest(planner=name):
                contracts, survey, _ = p.look()
                self.assertEqual({r["function"] for r in p.planner.make(contracts, survey, only=lambda x: x["function"] == "nested")[2]}, {"nested"})
                self.assertEqual(p.planner.make(contracts, survey, only=lambda x: x["steps"] < 0)[2], [])
                with self.assertRaises(TypeError):
                    p.planner.make(contracts, survey, only=lambda x: x["function"] < 1)

    def test_the_file_beside_the_plan(self):
        """`main` writes all rows, and says how many loops there were of its own kind"""
        for name, p in PLANNERS.items():
            with self.subTest(planner=name), environment(**SWITCHES):
                contracts, survey, files = p.look()
                plan, out = contracts.parent / "hard.json", io.StringIO()
                with contextlib.redirect_stdout(out):
                    p.planner.main([str(contracts), str(survey), str(plan)])
                rows, (everything, understood) = json.loads(plan.with_suffix(".proofs.json").read_text())["loops"], self.named(files)
                self.assertEqual(sorted((r["function"], r["header"]) for r in rows), everything)
                self.assertTrue(out.getvalue().startswith(f"{len(understood)} loops with "), out.getvalue()[:100])
                self.assertIn("the plugin: ", out.getvalue())

    # what somebody has done to the survey of a loop -> what the planner has to say about it
    def spoiled(self, p, change, name):
        """(files, candidates, rows) of the same survey after `change(module, loop, its turn)` for the first loop that is understood, and which one that was"""
        contracts, survey, files = p.look()
        folder = survey.parent / f"spoiled-{name}" / survey.name
        shutil.copytree(survey, folder)
        mine = sorted((folder / p.name).glob("*.json"))
        m = json.loads(mine[0].read_text())
        first = next(x for x in m["loops"] if "turn" in x and x["function"] in ("checked", "keep32", "plain_add_32"))
        turn = m["turns"][first["turn"]]
        change(m, first, turn)
        mine[0].write_text(json.dumps(m))
        with environment(**SWITCHES):
            found, _, rows = p.planner.make(contracts, folder, force="any")
        self.complete(mine, found, rows, "any")
        (why,) = (r["why"] for r in rows if (r["function"], r["header"]) == (first["function"], first["header"]))
        self.assertTrue(found, "one bad loop, and all the others are lost")
        return why

    def test_a_loop_that_cannot_be_read(self):
        """It is refused, and the others get their plans. One of these used to end the run for the whole module"""
        def nodes(**new):
            def change(m, x, t):
                d = json.loads(t["text"])
                d["nodes"][-1].update(new)
                t["text"] = json.dumps(d)
            return change
        some = {
            "no-json": (lambda m, x, t: t.update(text="{"), "cannot be read: "),
            "no-object": (lambda m, x, t: t.update(text="[]"), "cannot be read: "),
            "circle": (nodes(a=[-1]), "made of a later one"),
            "opcode": (nodes(op="rotate", w=0), "no formula"),
            "no-block": (lambda m, x, t: t.update(blocks=["too much for one block", "too much for one block", "no such instruction"]), "no block: too much for one block; no such instruction"),
            "empty": (lambda m, x, t: t.update(blocks=[]), "no block: the plugin does not say why"),
            "silent": (lambda m, x, t: t.update(blocks=["", ""]), "no block: the plugin does not say why"),
            "lost": (lambda m, x, t: m["turns"].pop(x["turn"]), "the survey has lost its turn"),
            "lanes": (lambda m, x, t: t.update(blocks=[{"name": "zero", "lanes": 0}]), "malformed block"),
            "units": (lambda m, x, t: t.update(blocks=[{"name": "bad", "units": None}]), "malformed block"),
            "no-code": (lambda m, x, t: [b.update(name="pare_of_nobody") for b in t["blocks"] if isinstance(b, dict)], ""),
        }
        for (name, p), (what, (change, want)) in itertools.product(PLANNERS.items(), some.items()):
            if name == "reduce" and what == "no-code":
                want = "no block: 4 turns at once have no code"
            with self.subTest(planner=name, what=what):
                why = self.spoiled(p, change, f"{name}-{what}")
                self.assertTrue(why)
                self.assertIn(want, why)

    def test_a_refusal_without_a_reason(self):
        for name, p in PLANNERS.items():
            for what, change in (("silent-none", lambda x: x.pop("why")), ("silent-empty", lambda x: x.update(why=""))):
                with self.subTest(planner=name, what=what):
                    contracts, survey, _ = p.look()
                    folder = survey.parent / f"{name}-{what}" / survey.name
                    shutil.copytree(survey, folder)
                    (f,) = (folder / name).glob("*.json")
                    m = json.loads(f.read_text())
                    change(next(x for x in (*m["loops"], *m.get("refused", ())) if "turn" not in x))
                    f.write_text(json.dumps(m))
                    self.assertIn("the plugin: it does not say why", [r["why"] for r in p.planner.make(contracts, folder, only=lambda x: "steps" not in x)[2]])

    def test_missing_processor_samples(self):
        why = self.spoiled(PLANNERS["reduce"], lambda m, x, t: x.update(samples="missing_p1"), "reduce-samples")
        self.assertIn("samples", why)

    def test_missing_entrance(self):
        def change(m, x, t):
            if "reductions" in x:
                t["lanes"]["name"] = "missing_entrance"
            else:
                for block in t["blocks"]:
                    if isinstance(block, dict):
                        block["entrance" if "mode" in x else "enter"]["name"] = "missing_entrance"
        for name, p in PLANNERS.items():
            with self.subTest(planner=name):
                self.assertIn("missing_entrance", self.spoiled(p, change, f"{name}-entrance"))

    def test_no_reduction_in_the_survey(self):
        """A turn that is understood, but nothing says what it adds up: that was dropped without a word"""
        why = self.spoiled(PLANNERS["reduce"], lambda m, x, t: x.update(reductions=[]), "reduce-nothing")
        self.assertEqual(why, "the survey has no reductions for it")

    def test_a_turn_that_is_not_proved_and_nobody_says_why(self):
        for name, p in PLANNERS.items():
            for why in ("", None):
                contracts, survey, files = p.look()
                with self.subTest(planner=name, why=why), environment(**SWITCHES), mock.patch.object(p.planner, "one_turn", None), mock.patch.object(p.planner.planner, "each", lambda task, jobs, *_, why=why: [(None, why) if task is None else {"name": "x", "proved": False, "why": why} for _ in jobs]):
                    found, _, rows = p.planner.make(contracts, survey, force="any")
                    self.assertEqual(found, [])
                    self.assertTrue(all(r["why"] for r in rows))


class Mistakes(unittest.TestCase):
    """What is wrong with the program is not wrong with the loop"""
    KINDS = {"coldexit": "block", "dynout": "expand", "reduce": "fold"}
    FLAT = json.dumps(text(node("sym", 8, of=0)))

    def each(self):
        for name, p in PLANNERS.items():
            for call, job, what in ((p.planner.one_turn, ({}, {}, self.FLAT), "turn"), (p.planner.one_proof, (self.KINDS[name], (self.FLAT, {}, b"")), self.KINDS[name])):
                yield p, call, job, what

    def test_a_mistake_is_heard(self):
        for (p, call, job, what), kind in itertools.product(self.each(), (*MISTAKES, z.Z3Exception, AssertionError, RecursionError, MemoryError)):
            with self.subTest(planner=p.name, what=what, kind=kind.__name__), mock.patch.object(p.proofs, what, side_effect=kind("a mistake")), self.assertRaises(kind):
                call(job)

    def test_a_refusal_is_none(self):
        for (p, call, job, what), kind in itertools.product(self.each(), (solver.Reject, ValueError, KeyError, IndexError, UnicodeDecodeError)):
            e = kind("utf-8", b"", 0, 1, "outside") if kind is UnicodeDecodeError else kind("outside")
            with self.subTest(planner=p.name, what=what, kind=kind.__name__), mock.patch.object(p.proofs, what, side_effect=e):
                said = call(job)
                why = said[1] if what == "turn" else said["why"]
                self.assertRegex(why, f"^error {kind.__name__}")
                self.assertFalse(said[0] if what == "turn" else said["proved"])

    def test_a_kind_of_proof_that_is_not_there(self):
        for p in PLANNERS.values():
            with self.assertRaises(AttributeError):
                p.planner.one_proof(("no_such_proof", ()))

    def test_a_deep_formula(self):
        deep = json.dumps(Deep.sums(self, turns.DEEP + 1))
        for name, p in PLANNERS.items():
            with mock.patch.object(p.proofs, "turn", side_effect=RecursionError), mock.patch.object(p.proofs, self.KINDS[name], side_effect=RecursionError):
                self.assertEqual(p.planner.one_turn(({}, {}, deep)), (None, turns.TOO_DEEP))
                self.assertEqual(p.planner.one_proof((self.KINDS[name], (deep, {}, b"")))["why"], turns.TOO_DEEP)

    def test_while_the_cost_is_counted(self):
        for (name, p), kind in itertools.product(PLANNERS.items(), MISTAKES):
            contracts, survey, _ = p.look()
            with self.subTest(planner=name, kind=kind.__name__), environment(**SWITCHES), mock.patch.object(p.planner, "width", side_effect=kind("a mistake")), self.assertRaises(kind):
                p.planner.make(contracts, survey)


# -- what a loop with a cursor costs -----------------------------------------------------------------------------------------------------------

class Costs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contracts, cls.survey, _ = PLANNERS["dynout"].look()
        with environment(**SWITCHES):
            cls.found = {c.function: c for c in dynout_planner.make(cls.contracts, cls.survey, force="any", copies=True)[0]}

    def test_who_keeps_count(self):
        """`PreparedDynOut::asks`: an expansion whose turns are not all of the usual kind. A compaction has nothing of the sort, and neither have copies"""
        self.assertEqual({f for f, c in self.found.items() if c.cost.has_runtime_backoff}, {"escape"})
        self.assertEqual(set(self.found), {"keep32", "twice", "escape", "diamond", *dyn.copies()})
        text = (self.contracts.parent / "in.ll").read_text()
        for f, c in self.found.items():
            now, log = dyn.lowered(self.contracts.parent, [c])
            self.assertEqual([x["action"] for x in log], ["lowered"], text[:0])
            self.assertEqual("%evis.credit" in now, c.cost.has_runtime_backoff, f)

    def test_two_ways_that_do_the_same(self):
        """Data decides about the branch, but every turn is of the usual kind: no count is kept, and nobody has to pay for one"""
        c = self.found["diamond"]
        self.assertGreater(c.evidence["forks"], 0)
        self.assertEqual(c.params["dynout"]["mode"], "expand")
        self.assertEqual((c.cost.has_runtime_backoff, c.cost.min_turns), (False, 2 * c.params["lanes"]))
        self.assertEqual(self.found["escape"].cost.min_turns, 4 * self.found["escape"].params["lanes"])

    def test_what_stays_in_the_function(self):
        """A copy has its kernel for long ones in a helper. The rest is in line: it was said to be a call of 24 bytes"""
        for f, c in self.found.items():
            self.assertEqual(c.cost.inline_bytes, c.cost.code_size_bytes, f)
            self.assertEqual(c.cost.helper_bytes, adapters.KERNELS["copy"].size if c.params["dynout"]["mode"] == "copy" else 0, f)
        for c in adapters.from_dynout([self.found["match"], self.found["strangers"]]):
            self.assertGreater(c.cost.inline_bytes, 4 * adapters.STUB)

    def test_against_the_size_of_the_code(self):
        """How much each function has grown over one that LLVM has not made vectors of. What the planner says is near that"""
        d = self.contracts.parent
        sizes = lambda name, text: self.sizes(d, name, text)  # noqa: E731
        before = sizes("size-before", (d / "in.ll").read_text())
        for f, c in self.found.items():
            now, _ = dyn.lowered(d, [c])
            grown = sizes(f"size-{f}", now)[f] - before[f]
            print(f"  {f:10} {c.params['dynout']['mode']:8} grows by {grown:5} bytes, the planner says {c.cost.inline_bytes}", flush=True)
            self.assertLess(grown / 3, c.cost.inline_bytes, f)
            self.assertLess(c.cost.inline_bytes, 3 * grown, f)

    @staticmethod
    def sizes(d, name, text):
        (d / f"{name}.ll").write_text(text)
        dyn.llvm("opt", "-passes=default<O3>", "-vectorize-loops=false", "-vectorize-slp=false", "-unroll-runtime=false", d / f"{name}.ll", "-o", d / f"{name}.bc")
        dyn.llvm("llc", "-O3", "-filetype=obj", d / f"{name}.bc", "-o", d / f"{name}.o")
        out = dyn.run(["nm", "-S", "--defined-only", d / f"{name}.o"]).stdout.split("\n")
        return {x[3]: int(x[1], 16) for x in map(str.split, out) if len(x) == 4}

    # n, i, 3 i, i < n, p, 3 i < n, p < n, moves, n + 5 - moves, where i begins, that + 2 i, that + i < n
    NODES = [node("sym", 64, of=0), node("turn", 64), node("sum", 64, [1], [0, 3]), node("ult", 1, [1, 0]), node("sym", 64, of=1), node("ult", 1, [2, 0]), node("ult", 1, [4, 0]),
             node("kept", 64), node("sum", 64, [0, 7], [5, 1, 2**64 - 1]), node("sym", 64, of=2), node("sum", 64, [9, 1], [0, 1, 2]), node("sum", 64, [9, 1], [0, 1, 1]), node("ult", 1, [11, 0])]

    def front(self, mode="expand", **more):
        return dynout_planner.front(turns.Turn(text(*self.NODES, **{**dict(count=[], once=[], room=[], scribbles=False, slots=[{"first": 9, "form": 11, "now": 11}]), **more})), mode)

    def test_what_a_short_run_pays(self):
        counter, thirds, fact, from_there = ({"kind": "fact", "node": i, "is": True} for i in (3, 5, 6, 12))
        fixed, signed = {"kind": "signed", "node": 10, "is": True}, {"kind": "signed", "node": 0, "is": True}
        room = lambda step, most: {"kind": "unsigned", "node": 8, "is": True, "step": step, "most": most}  # noqa: E731
        test, least, clamp = adapters.LENGTH_TEST, dynout_planner.LEAST, dynout_planner.CLAMP
        for some in ([], [counter], [from_there], [counter, fixed, fixed]):  # from a number that the compiler knows to one that it does not
            self.assertEqual(self.front(count=some), test)
        self.assertEqual(self.front(count=[thirds]), test + 3 - 1)  # a division by three
        self.assertEqual(self.front(count=[counter, thirds]), test + 3 + least - 1)  # and the smaller one of two
        self.assertEqual(self.front(count=[counter, signed]), test + dynout_planner.SIGN + least - 1)
        self.assertEqual(self.front(room=[room(1, 1)]), test)  # n + 5, and the test has room for one sum
        self.assertEqual(self.front(room=[room(1, 3)]), test + 1 + 1 + least + 1 - 1)
        self.assertEqual(self.front(room=[room(2, 3)]), test + 1 + 1 + least + 2 - 1)
        self.assertEqual(self.front(count=[counter], scribbles=True), test + 2 - 1)
        # The clamp, and what is asked once, stand before the first branch of a copy, and behind the test of the length everywhere else
        self.assertEqual((self.front("copy", count=[counter]), self.front("copy", count=[counter], once=[fact])), (test + clamp - 1, test + clamp + 2 - 1))
        self.assertEqual(self.front("expand", once=[fact]), test)

    def test_the_front_of_real_loops(self):
        """Counted in the machine code, from where the loop is known to have a turn to the first branch that leaves"""
        self.assertEqual({f: c.cost.short_exit_uops for f, c in self.found.items() if c.params["dynout"]["mode"] != "blocks"}, {"keep32": 2, "twice": 2, "escape": 2, "diamond": 2, "strangers": 5, "match": 9})
        for f, c in self.found.items():
            self.assertGreaterEqual(c.cost.entry_overhead_uops, c.cost.short_exit_uops, f)

    def test_blocks_with_a_kernel_of_their_own(self):
        """With --longest each block pays for one more question, there is a call more in line, and a kernel behind it"""
        some = [{c.function: c.cost for c in dynout_planner.make(self.contracts, self.survey, force="any", longest=n)[0]} for n in (0, 256)]
        for f in ("records", "moves"):
            short, long = (x[f] for x in some)
            self.assertEqual((long.short_exit_uops, long.entry_overhead_uops), (short.short_exit_uops + 1, short.entry_overhead_uops + 1))
            self.assertEqual(long.inline_bytes, short.inline_bytes + adapters.BYTES_PER_INSTRUCTION + adapters.STUB)
            self.assertEqual((short.helper_bytes, long.helper_bytes), (0, dynout_planner.wide_size()))
            self.assertGreater(long.helper_bytes, 32)


class Switches(unittest.TestCase):
    """EVIS_DYNOUT_COMPACT, EVIS_DYNOUT_COPIES, EVIS_DYNOUT_BLOCKS"""
    BLOCKS = "records", "moves"

    def rows(self, force=None, copies=False, **set_):
        contracts, survey, _ = PLANNERS["dynout"].look()
        with environment(**{**SWITCHES, **set_}):
            found, _, rows = dynout_planner.make(contracts, survey, force=force, copies=copies)
        self.assertEqual({c.function for c in found}, {r["function"] for r in rows if not r["why"]})
        return {r["function"]: r for r in rows}

    def test_blocks(self):
        off, on, unset = self.rows(EVIS_DYNOUT_BLOCKS="0"), self.rows(EVIS_DYNOUT_BLOCKS="1"), self.rows()
        for f in self.BLOCKS:
            self.assertEqual((off[f]["why"], off[f]["switch"]), ("loops of this kind are switched off: only with EVIS_DYNOUT_BLOCKS=1", "EVIS_DYNOUT_BLOCKS=0"))
            self.assertEqual((on[f]["why"], on[f]["switch"]), ("", "EVIS_DYNOUT_BLOCKS=1"))
            self.assertEqual((unset[f]["why"], unset[f]["switch"]), ("", "EVIS_DYNOUT_BLOCKS is not set"))  # as before: who calls the planner has asked for them
            self.assertTrue(all(p["proved"] for p in on[f]["proofs"]))
        same = lambda rows: {f: r["why"] for f, r in rows.items() if f not in self.BLOCKS}  # noqa: E731
        self.assertEqual(same(off), same(on))

    def test_the_other_kinds(self):
        kinds = {"keep32": "EVIS_DYNOUT_COMPACT", "escape": "EVIS_DYNOUT_COPIES", "match": "EVIS_DYNOUT_COPIES"}
        off = self.rows(copies=True, **dict.fromkeys(SWITCHES, "0"))
        for f, name in kinds.items():
            self.assertEqual(off[f]["why"], f"loops of this kind are switched off: only with {name}=1")
        self.assertEqual({r["why"] for r in self.rows(force="any", copies=True, **dict.fromkeys(SWITCHES, "0")).values() if "turn" in r}, {""})  # tests that force a loop get it
        self.assertEqual(self.rows()["match"]["why"], "areas that may overlap: only with --copies")
        self.assertEqual(self.rows(EVIS_DYNOUT_COPIES="1")["match"]["why"], "")

    def test_a_typing_mistake(self):
        for bad in ("2", "yes", " 1"):
            with self.assertRaisesRegex(SystemExit, "EVIS_DYNOUT_BLOCKS=.*: 0 or 1"):
                self.rows(EVIS_DYNOUT_BLOCKS=bad)

    def test_copy_description_must_match(self):
        x = {"mode": "blocks", "about": {"mode": "blocks", "copies": ["memcpy"]}}
        block = {"name": "sample"}
        for description in ({}, {"mode": "blocks", "copies": ["memmove"]}):
            with self.assertRaisesRegex(ValueError, "inconsistent block copies"):
                dynout_planner.price(x, {"text": json.dumps(description), "blocks": [block]}, block, {"sample": b"\xc3"})

    def test_a_switch_changes_no_proof(self):
        """The same loop has the same evidence, whoever has allowed it"""
        contracts, survey, _ = PLANNERS["dynout"].look()
        some = []
        for value in (None, "1"):
            with environment(**{**SWITCHES, "EVIS_DYNOUT_BLOCKS": value}):
                some.append({c.function: c.proof_id for c in dynout_planner.make(contracts, survey)[0]})
        self.assertEqual(*some)


if __name__ == "__main__":
    unittest.main(verbosity=1)
