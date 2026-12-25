#!/usr/bin/env python3
"""Tests of what lets the solvers finish: x * 1.0 is x, comparisons without an order, cuts in sums of products, products of turns that are taken apart, and a model that ends
the search of the other solver.

    python3 -B tools/test_evis_vec_cuts.py [-v] [name ...]

The parts do not depend on each other, so names can go to several processes: Copies, Direction, Order, Products, Inside, Cuts, Blocks, Fast.

Each of these is a way to prove more, so each comes with something false that has to stay unproved. Where a proof was taken apart, the lemmas are put together again by both
solvers, with a function that nobody knows in the place of each multiplication, and what comes out has to be the claim that was there before.
"""
import contextlib
import functools
import json
import os
import random
import subprocess
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import z3 as z  # noqa: E402
import test_pare_float_laws as laws  # noqa: E402  the encoders with real rounding
from evis_contract import blackboard, fp_lemmas  # noqa: E402
from pare_contract import float_laws  # noqa: E402
from pare_opt_x86_ext import cuts, machine, proofs, strided_proofs, turns  # noqa: E402
from pare_x86_core import elf, solver  # noqa: E402
from pare_x86_core.solver import bv, conj, extract  # noqa: E402
from test_evis_blackboard_router import arg, const, contract, leaf, node, runnable  # noqa: E402

YES, NO = ("unsat", "unsat"), ("sat", "sat")
ONE = {16: 0x3C00, 32: 0x3F800000, 64: 0x3FF0000000000000}


def ask(bad, budget=20000):
    """What Bitwuzla and Z3 say about one formula, without any cache"""
    return tuple(solver._judge(solver.Printer().query(bad), budget)["answers"])


def setUpModule():
    machine.quiet()


# -- x * 1.0 is x ------------------------------------------------------------------------------------------------------------------

def forms(w):
    """[(operation, what is left of it, is that negative)]"""
    x, one, minus = ("in", w, "x"), ("const", w, ONE[w]), ("const", w, ONE[w] | 1 << w - 1)
    neg = ("fneg", w, x)
    return [(("fmul", w, x, one), x, False), (("fmul", w, one, x), x, False), (("fmul", w, x, minus), x, True), (("fmul", w, minus, x), x, True), (("fmul", w, neg, one), x, True),
            (("fmul", w, neg, minus), x, False), (("fdiv", w, x, one), x, False), (("fdiv", w, x, minus), x, True)]


class Copies(unittest.TestCase):
    """The lemma itself, with IEEE rounding, and those who use it"""

    def test_real_rounding(self):
        """x * 1.0 and x are the same number or a NaN each, for every x of 16, 32 and 64 bits: `unsat` from both solvers"""
        for w in fp_lemmas.FORMAT:
            for f, x, minus in forms(w):
                op, args, used = fp_lemmas.normalize_fp_op(f[0], w, f[2:])
                self.assertEqual(args[0] if op == "copy" else (op, w, *args), ("fneg", w, x) if minus else x, f)
                self.assertIn("x * 1 is x", used)
                for encoder in laws.REAL:
                    with self.subTest(float_laws.text(f), bits=w, solver=encoder.name):
                        e = encoder(None, (), 0)  # no lemmas: the operation is the real one
                        left = e.formula(f)
                        right = e.formula(("fmul", w, x, ("const", w, ONE[w] | minus << w - 1)))
                        self.assertEqual(e.ask([e.differ(left, 0, right)], 30000)[0], "unsat")

    def test_as_written(self):
        """The statement in float_laws, and one that is wrong in each of its two halves"""
        for w in fp_lemmas.FORMAT:
            for i in (0, 1):
                with self.subTest(bits=w, solver=i):
                    self.assertEqual(laws.lemma_one((i, w, "x * 1 is x"))[3], "unsat")
            x, k = ("in", w, "x"), ("const", w, ONE[w])
            for name, wrong in (("bit for bit", ("fmul", w, x, k)), ("one more", ("fmul", w, x, ("const", w, ONE[w] + 1)))):
                for encoder in laws.REAL:
                    with self.subTest(name, bits=w, solver=encoder.name):
                        e = encoder(None, (), 0)
                        self.assertEqual(e.ask([e.differ(e.formula(wrong), 0, e.formula(x))], 30000)[0], "sat")

    def test_as_applied(self):
        """What each encoder of float_laws makes of the operation, against the operation with real rounding"""
        for w in fp_lemmas.FORMAT:
            for f, _, _ in forms(w):
                for encoder in laws.REAL:
                    with self.subTest(float_laws.text(f), bits=w, solver=encoder.name):
                        e = encoder(None, (), 2)
                        mine = e.formula(f)
                        self.assertIn("x * 1 is x", e.used)
                        e.lemmas = 0
                        self.assertEqual(e.ask([e.differ(e.formula(laws.json_copy(f)), 0, mine)], 30000)[0], "unsat")

    def test_only_one(self):
        """No other factor, and not with an order to keep the bits of a NaN"""
        for w in fp_lemmas.FORMAT:
            x = ("in", w, "x")
            for k in (0, 1 << w - 1, 1, ONE[w] + 1, ONE[w] - 1, (1 << w) - 1, fp_lemmas.reciprocal(fp_lemmas.two(w), w), fp_lemmas.two(w)):
                self.assertNotIn("x * 1 is x", fp_lemmas.normalize_fp_op("fmul", w, (x, ("const", w, k)))[2], hex(k))
            for op in ("fadd", "fsub"):
                self.assertEqual(fp_lemmas.normalize_fp_op(op, w, (x, ("const", w, ONE[w])))[0], "fadd")
            for f, _, _ in forms(w):
                op, args, used = fp_lemmas.normalize_fp_op(f[0], w, f[2:], allow_arith_nan=False)
                self.assertEqual((op, w, *args), f)
                self.assertEqual(used, ())

    def test_float_laws(self):
        """A claim about numbers holds without any rounding. One about the bits does not hold."""
        for w in (32, 64):
            x = ("in", w, "x")
            for f, _, minus in forms(w):
                with self.subTest(float_laws.text(f), bits=w):
                    right = ("fmul", w, x, ("const", w, ONE[w] | minus << w - 1))
                    p = float_laws.verify_float_claim(None, float_laws.FloatEqual(f, right))
                    self.assertTrue(p.ok, p.reason)
                    self.assertFalse(float_laws.verify_float_claim(None, float_laws.FloatEqual(("eq", 1, f, ("fneg", w, x) if minus else x), ("const", 1, 1))).ok)

    def test_the_blackboard(self):
        """It says that the lemma would apply. Not for a function that looks at the bits of the product."""
        for looks in (False, True):
            nodes = [leaf("arg", 32, 0), const(32, ONE[32]), node("fmul", 32, 0, 1, fmf=[]), *([const(32, 31), node("lshr", 32, 2, 3)] if looks else [])]
            c = contract(nodes, [arg(32)])
            c["metadata"]["has_float"] = True
            fp = blackboard.build_blackboard(runnable(c)).fp
            self.assertEqual(fp.nan_payload_observed, looks)
            self.assertEqual("x * 1 is x" in fp.dual_proved_hits, not looks)


# -- turns and blocks written by hand ----------------------------------------------------------------------------------------------

def turn(values, outs, loads=(0,), stride=4, out_stride=None, numbers=0):
    """The text of a turn: `loads` are 32 bits each, at these offsets of the one stream it reads. In `values` node ("x", i) is one of them, ("n", i) a number from outside, 32 bits
    of it, and ("v", i) an earlier value. `outs`: [(offset, one of these)]"""
    nodes = [("const", 64, [], [0]), ("turn", 64, [], []), ("sum", 64, [1], [1, 1]), ("sym", 64, [], [], 0), ("sum", 64, [3, 1], [-1, 1, -1]), ("eq", 1, [4, 0], []), ("sym", 64, [], [], 1), ("sym", 64, [], [], 2)]
    where, given = {}, []
    for i, off in enumerate(loads):
        nodes += [("sum", 64, [7, 1], [off, 1, stride]), ("load", 32, [len(nodes)], [])]
        where["x", i] = len(nodes) - 1
    for i in range(numbers):
        given.append(len(nodes))
        nodes += [("sym", 64, [], [], 3 + i), ("ext", 32, [len(nodes)], [0])]
        where["n", i] = len(nodes) - 1
    for i, (op, w, a, c) in enumerate(values):
        nodes.append((op, w, [where[x] for x in a], c))
        where["v", i] = len(nodes) - 1
    far = out_stride or stride
    told = [{"op": op, "w": w, "a": a, "c": [str(k % (1 << 64)) for k in c], **({"of": of[0]} if of else {})} for op, w, a, c, *of in nodes]
    stream = lambda root, step, lo, hi, writes: {"hi": hi, "lo": lo, "reads": not writes, "root": root, "stride": step, "writes": writes}  # noqa: E731
    d = {"apart": [[0, 1, True]], "blocks": [], "copy": False, "count": [{"is": True, "kind": "signed", "node": 1}, {"is": False, "kind": "fact", "node": 5}], "kept": [], "late": [], "nodes": told, "once": [],
         "outs": [{"elements": [[off, where[x]] for off, x in outs], "stream": 0}], "paged": None, "scratch": [], "slots": [{"first": 0, "form": 1, "now": 2, "phi": 0}], "stop": [],
         "streams": [stream(6, far, 0, far, True), stream(7, stride, min(loads), max(loads) + 4, False)], "tables": []}
    return json.dumps(d, sort_keys=True), given


def code_of(asm):
    return elf.assemble("w1_block", asm + f"\nxor eax, eax\nvzeroupper\nret\n.p2align 4\nw1_one: .long {ONE[32]}, {ONE[32] | 1 << 31}\n")[0]


def judged(text, given, code, lanes=8):
    """The proof about this machine code, as a planner asks for it but without its cache"""
    spec = {"name": "w1_block", "lanes": lanes, "low": 0, "high": 0, "numbers": [-1, *given]}
    return proofs.conclude_block(text, spec, code, {}, proofs._block_queries)


LOAD, STORE = "vmovups ymm0, [rdx]", "vmovups [rsi], ymm0"
ONES, MINUS = "vbroadcastss ymm1, dword ptr [rip + w1_one]", "vbroadcastss ymm1, dword ptr [rip + w1_one + 4]"
SIGNS = "vpcmpeqd ymm1, ymm1, ymm1\nvpslld ymm1, ymm1, 31"
X0, UNIT = ("x", 0), ("fmul", 32, [("x", 0), ("v", 0)], [])


class Direction(unittest.TestCase):
    """The source may take x for x * 1.0. Machine code may not take x * 1.0 for x."""
    times = staticmethod(lambda k=ONE[32]: turn([("const", 32, [], [k]), UNIT], [(0, ("v", 1))]))

    def test_a_product_that_is_stored(self):
        for name, k, asm in (("copied", 0, []), ("multiplied", 0, [ONES, "vmulps ymm0, ymm0, ymm1"]), ("the sign turned", 1 << 31, [SIGNS, "vxorps ymm0, ymm0, ymm1"]),
                             ("multiplied by -1.0", 1 << 31, [MINUS, "vmulps ymm0, ymm1, ymm0"])):
            with self.subTest(name):
                r = judged(*self.times(ONE[32] | k), code_of("\n".join([LOAD, *asm, STORE])))
                self.assertTrue(r.verified, r.details)
                self.assertIn("x * 1 is x", r.details["fp"]["lemmas"])
        for name, k, asm in (("no sign turned", 1 << 31, []), ("a sign turned", 0, [SIGNS, "vxorps ymm0, ymm0, ymm1"]), ("another factor", 1, []), ("doubled", 0, ["vaddps ymm0, ymm0, ymm0"])):
            with self.subTest(name):
                r = judged(*self.times((ONE[32] | k) if k != 1 else ONE[32] + 1), code_of("\n".join([LOAD, *asm, STORE])))
                self.assertFalse(r.verified)
                self.assertEqual((r.bitwuzla_status, r.z3_status), NO, r.details)

    def test_a_copy_that_is_stored(self):
        """dst[0] = x * 1.0 and dst[1] = x. Code that multiplies both makes a quiet NaN of a signaling one in dst[1]: refused, while the lemma is in use for the other number."""
        text, given = turn([("const", 32, [], [ONE[32]]), UNIT], [(0, ("v", 1)), (4, ("x", 1))], loads=(0, 4), stride=8)
        for name, asm, right in (("both copied", [], True), ("one multiplied", [ONES, "vmulps ymm2, ymm0, ymm1", "vblendps ymm0, ymm0, ymm2, 0x55"], True),
                                 ("both multiplied", [ONES, "vmulps ymm0, ymm0, ymm1"], False), ("the wrong one multiplied", [ONES, "vmulps ymm2, ymm0, ymm1", "vblendps ymm0, ymm0, ymm2, 0xAA"], False)):
            with self.subTest(name):
                r = judged(text, given, code_of("\n".join([LOAD, *asm, STORE])), lanes=4)
                self.assertEqual(r.verified, right, r.details)
                if not right:
                    self.assertEqual((r.bitwuzla_status, r.z3_status), NO, r.details)

    def test_a_turn_that_looks_at_the_bits(self):
        """dst = bits(x * 1.0) ^ 0x55, or its highest bit. The bits of a NaN decide, so no lemma: only the code that multiplies is right."""
        pattern = "vpcmpeqd ymm2, ymm2, ymm2\nvpsrld ymm2, ymm2, 31\nvpslld ymm3, ymm2, 2\nvpor ymm2, ymm2, ymm3\nvpslld ymm3, ymm2, 4\nvpor ymm2, ymm2, ymm3"
        for name, more, last in (("another pattern", [("const", 32, [], [0x55]), ("xor", 32, [("v", 1), ("v", 2)], [])], pattern + "\nvpxor ymm0, ymm0, ymm2"),
                                 ("the sign", [("const", 32, [], [31]), ("lshr", 32, [("v", 1), ("v", 2)], [])], "vpsrld ymm0, ymm0, 31")):
            product = [("const", 32, [], [ONE[32]]), UNIT, *more]
            text, given = turn(product, [(0, ("v", 3))])
            self.assertTrue(turns.turn_observes_nan_payload(turns.Turn(text)))
            plain, _ = turn([("const", 32, [], [0]), ("or", 32, [X0, ("v", 0)], []), *more], [(0, ("v", 3))])
            for what, source, asm, right in (("multiplied", text, ONES + "\nvmulps ymm0, ymm0, ymm1", True), ("not multiplied", text, "", False), ("nothing to multiply", plain, "", True)):
                with self.subTest(name, code=what):
                    r = judged(source, given, code_of("\n".join([LOAD, asm, last, STORE])))
                    self.assertEqual(r.verified, right, r.details)
                    if source is text:
                        self.assertEqual(r.details["fp"], {"nan": "bit for bit", "lemmas": []})
        self.assertFalse(turns.turn_observes_nan_payload(turns.Turn(self.times()[0])))

    def test_a_carried_product(self):
        """What is asked about the turn itself never sees x in the place of x * 1.0: the analysis has an encoder of its own"""
        on = turns.OnZ3(loose=True)
        x = z.BitVec("x", 32)
        r = on.ieee("fmul", 32, [x, on.const(32, ONE[32])])
        self.assertFalse(r.eq(x))
        self.assertTrue(on.settled(r).eq(r))
        self.assertIn(r.get_id(), on.made)
        self.assertTrue(on.bare(r).eq(x))
        with on.being(True):
            r = on.ieee("fmul", 32, [on.ieee("fmul", 32, [x, on.const(32, ONE[32])]), on.const(32, ONE[32] | 1 << 31)])
            self.assertTrue(z.simplify(on.settled(r) == x ^ bv(1 << 31, 32)).eq(z.BoolVal(True)))
        for loose in (False,):
            with on.being(loose):
                r = on.ieee("fmul", 32, [x, on.const(32, ONE[32])])
                self.assertEqual((on.copies, on.lemmas), ({}, set()))
                self.assertTrue(on.settled(r).eq(r) and on.bare(r).eq(r))


# -- comparisons without an order --------------------------------------------------------------------------------------------------

class Order(unittest.TestCase):
    def test_equal_and_unordered(self):
        """The same term for both orders, whatever the terms are, and also if two terms have the same hash"""
        x, y = z.BitVecs("x y", 32)
        pairs = [(x, y), (x + y, y), (x, x), (extract(31, 0, z.Concat(x, y)), x ^ y)]
        for hashed in (None, lambda self: 7):
            with mock.patch.object(z.ExprRef, "hash", hashed) if hashed else contextlib.nullcontext():
                on = turns.OnZ3(loose=True)
                for p, q in pairs:
                    for relation in (4, 8, 12):
                        self.assertTrue(turns.compare(on, relation, p, q).eq(turns.compare(on, relation, q, p)), (p, q, relation))
                    self.assertEqual({t.get_id() for t in turns.order(on, p, q)}, {p.get_id(), q.get_id()})

    def test_operands_in_two_spellings(self):
        """Where equal operands may be written in two ways, the smaller number goes first: for the solvers"""
        x, y = z.BitVecs("x y", 32)
        other = (x & 0xFFFF) | (x & bv(0xFFFF0000, 32))
        for loose in (False, "value"):
            on = turns.OnZ3(loose=loose)
            for relation in (4, 8, 12):
                with self.subTest(loose=loose, relation=relation):
                    self.assertEqual(ask(turns.compare(on, relation, x, y) != turns.compare(on, relation, y, other)), YES)

    def test_less_has_an_order(self):
        x, y = z.BitVecs("x y", 32)
        for loose in (True, "value", False):
            on = turns.OnZ3(loose=loose)
            for relation in (1, 2, 5):
                with self.subTest(loose=loose, relation=relation):
                    self.assertEqual(ask(turns.compare(on, relation, x, y) != turns.compare(on, relation, y, x)), NO)
            self.assertEqual(ask(turns.compare(on, 4, x, y) != turns.compare(on, 8, x, y)), NO)

    def test_in_machine_code(self):
        """x == y ? 5 : 0, and the code compares y with x. Not with "less" """
        five = [("fcmp", 1, [("x", 0), ("x", 1)], [0]), ("const", 32, [], [5]), ("const", 32, [], [0]), ("select", 32, [("v", 0), ("v", 1), ("v", 2)], [])]
        code = "vmovups ymm0, [rdx]\nvmovups ymm1, [rdx + 4]\nvcmpps ymm2, ymm1, ymm0, {}\nvpcmpeqd ymm3, ymm3, ymm3\nvpsrld ymm3, ymm3, 31\nvpslld ymm4, ymm3, 2\nvpor ymm3, ymm3, ymm4\nvpand ymm0, ymm2, ymm3\nvmovups [rsi], ymm0"
        for relation, imm, right in ((4, 0, True), (8, 3, True), (4, 3, False), (1, 1, False)):
            predicate = next(k for k, v in turns.FCMP.items() if v == relation) if isinstance(turns.FCMP, dict) else list(turns.FCMP).index(relation)
            five[0] = ("fcmp", 1, [("x", 0), ("x", 1)], [predicate])
            with self.subTest(relation=relation, imm=imm):
                r = judged(*turn(five, [(0, ("v", 3))], loads=(0, 4)), code_of(code.format(imm)))
                self.assertEqual(r.verified, right, r.details)


# -- products of a turn, taken apart -----------------------------------------------------------------------------------------------

def unknown_products(formulas):
    """The same formulas with f<bits>(x, D) for each x * D. What is proved then holds for any function, so nobody multiplies."""
    out = []
    for e in formulas:
        found = [x for x, kind, args in solver.subterms(e) if kind == z.Z3_OP_BMUL]
        pairs = []
        for x in found:
            (k, y) = sorted(x.children(), key=lambda a: not z.is_bv_value(a))
            pairs.append((x, z.Function(f"times{k.as_long()}_{x.size()}", y.sort(), x.sort())(y)))
        out.append(z.substitute(e, *pairs) if pairs else e)
    return out


def used_at(bad, **values):
    """What a lemma says about these values, given the query for its opposite"""
    names = {str(x): x for x, kind, args in solver.subterms(bad) if kind == z.Z3_OP_UNINTERPRETED and not args}
    return z.Not(z.substitute(bad, *[(names[n], v) for n, v in values.items() if n in names]))


def together(lemmas, claim):
    """Do the lemmas say the claim? The query is their opposite."""
    return conj(*unknown_products([*lemmas, claim]))


class Products(unittest.TestCase):
    NAMES = ("split", "fits", "share", "least", "monotone", "strict")

    @staticmethod
    def before(d, w):
        """The three questions as they were"""
        q, t = z.BitVecs("q t", w)
        fits, k = z.ULE(q, bv(((1 << w) - 1) // d, w)), bv(d, w)
        return {"monotone": conj(fits, z.ULE(t, q), z.UGT(t * k, q * k)), "strict": conj(fits, z.ULT(t, q), z.Not(conj(z.ULE(t * k, q * k - k), z.UGE(q * k, k)))),
                "exact": conj(z.ULE(t, bv(((1 << w) - 1) // d, w)), z.ZeroExt(128 - w, t) * bv(d, 128) != z.ZeroExt(128 - w, t * k))}

    @staticmethod
    def lemmas(d, w, queries=None):
        """{name: what it says about q, t and q - t}"""
        q, t = z.BitVecs("q t", w)
        r, k, wide = q - t, bv(d, w), lambda x: z.ZeroExt(128 - w, x)
        bad = queries or {n.split()[0]: b for n, b in proofs.product_queries(d, w)}
        sums = dict(P=t * k, S=r * k, Q=q * k)
        return {"split": [used_at(bad["split"], q=q, t=t)], "fits": [used_at(bad["fits"], x=x) for x in (q, t, r)], "share": [used_at(bad["share"], a=wide(t), b=wide(r))],
                "least": [used_at(bad["least"], x=r)], "monotone": [used_at(bad["monotone"], **sums)], "strict": [used_at(bad["strict"], **sums)]}

    def test_each_is_true(self):
        """For steps that stopped both solvers before, 2359 of `lzfse_compress` among them, at 32 and at 64 bits"""
        for w in (32, 64):
            for d in (1, 2, 3, 24, 255, 2000, 2359, 65535):
                queries = dict(proofs.product_queries(d, w))
                self.assertEqual([*queries], [f"{n} {d} {w}" for n in self.NAMES])
                for name, bad in queries.items():
                    with self.subTest(name):
                        self.assertEqual(ask(bad), YES)

    def test_all_small_ones(self):
        """Every D at 7 bits, and what was asked before is answered there as well: the same yes"""
        for d in range(1, 128):
            for name, bad in (*proofs.product_queries(d, 7), *self.before(d, 7).items()):
                self.assertEqual(ask(bad), YES, (name, d))

    def test_together_they_say_what_was_there_before(self):
        for d, w in ((2359, 32), (2359, 64), (3, 32), (1, 64), (2000, 16), (24, 32), (255, 64), (65535, 32), (1 << 31, 32), ((1 << 32) - 1, 32)):
            said = [x for some in self.lemmas(d, w).values() for x in some]
            for name, bad in self.before(d, w).items():
                with self.subTest(name, step=d, bits=w):
                    self.assertEqual(ask(together(said, bad)), YES)

    def test_what_is_needed(self):
        """Without one of the three about products there is no proof, so the test above would notice one that says nothing. The other three are about sums. Both solvers find
        those by themselves once the products are symbols, and `test_nearly_right` shows that they are no empty words."""
        needed = set()
        for left in self.NAMES:
            said = [x for name, some in self.lemmas(2359, 32).items() if name != left for x in some]
            got = {name: ask(together(said, bad)) for name, bad in self.before(2359, 32).items()}
            self.assertLessEqual(set(got.values()), {YES, NO}, left)
            needed |= {left} if NO in got.values() else set()
        self.assertEqual(needed, {"fits", "share", "least"})

    def test_nearly_right(self):
        """Each lemma with one thing wrong has a counterexample"""
        w, d = 32, 2359
        q, t, x, P, S, Q = z.BitVecs("q t x P S Q", w)
        a, b = z.BitVecs("a b", 128)
        k, top, wide = bv(d, w), bv(((1 << w) - 1) // d, w), lambda y: z.ZeroExt(128 - w, y)
        wrong = {"split without t <= q": conj(z.ULE(q, top), wide(q) != wide(t) + wide(q - t)), "split: t < q for t <= q": conj(z.ULE(q, top), z.ULE(t, q), z.Not(z.UGE(q - t, bv(1, w)))),
                 "fits, one further": conj(z.ULE(x, top + 1), wide(x) * bv(d, 128) != wide(x * k)), "share with another step": (a + b) * bv(d, 128) != a * bv(d, 128) + b * bv(d + 1, 128),
                 "least of nothing": conj(z.ULE(x, top), z.ULT(x * k, k)), "least without a bound": conj(z.UGE(x, bv(1, w)), z.ULT(x * k, k)), "monotone in 32 bits": conj(Q == P + S, z.UGT(P, Q)),
                 "strict, one less": conj(wide(Q) == wide(P) + wide(S), z.UGE(S, k - 1), z.UGT(P, Q - k)), "monotone, turned around": conj(z.ULE(q, top), z.ULE(q, t), z.UGT(t * k, q * k))}
        for name, bad in wrong.items():
            with self.subTest(name):
                self.assertEqual(ask(bad), NO)

    def test_who_asks(self):
        """`Count` asks them for each quotient"""
        count = proofs.Count.__new__(proofs.Count)
        count.lemmas = {(2359, 32): True, (24, 64): True}
        self.assertEqual([n for n, _ in count.proofs()], [f"{n} {d} {w}" for d, w in count.lemmas for n in self.NAMES])


# -- how far a stream goes ---------------------------------------------------------------------------------------------------------

class Inside(unittest.TestCase):
    @staticmethod
    def before(step, lo, hi, limit):
        """`inside k` as one question"""
        t, count, o = z.BitVecs("t turns o", 64)
        far, last = abs(step), (count - bv(1)) * bv(abs(step))
        up, down = (last, bv(0)) if step > 0 else (bv(0), last)
        return conj(z.UGE(count, bv(1)), z.ULE(count, bv(limit)), z.ULT(t, count), o >= bv(lo), o < bv(hi),
                    z.Not(conj(o + bv(step) * t >= bv(lo) - down, o + bv(step) * t < bv(hi) + up, z.ULE(last, bv(limit * far)))))

    @staticmethod
    def split(step, lo, hi, limit):
        return dict(proofs.inside_queries([{"stride": step, "lo": lo, "hi": hi}], limit))

    def test_each_is_true(self):
        """6 is `diff`, which had no answer before"""
        for limit, steps in ((proofs.MOST, (0, 1, 3, 6, 24, 64)), (strided_proofs.FAR, (6, 100, 2000, 4096))):
            for step in (s * sign for s in steps for sign in (1, -1)):
                for name, bad in self.split(step, -5, 40, limit).items():
                    with self.subTest(name, step=step):
                        self.assertEqual(ask(bad), YES)

    def test_together_they_say_what_was_there_before(self):
        t, count, o = z.BitVecs("t turns o", 64)
        for limit, step in ((proofs.MOST, 6), (proofs.MOST, -6), (proofs.MOST, 0), (strided_proofs.FAR, 2000), (strided_proofs.FAR, -2000)):
            bad, far, rest = self.split(step, -5, 40, limit), bv(abs(step)), count - bv(1) - t
            said = {"turns": [used_at(bad["inside: turns"], t=t, count=count)], "share": [used_at(bad["inside 0: share"], t=t, count=count)],
                    "no wrap": [used_at(bad["inside 0: no wrap"], x=x) for x in (t, count - bv(1), rest)], "main": [used_at(bad["inside 0"], now=t * far, rest=rest * far, o=o)]}
            if step < 0:
                said["sign"] = [used_at(bad["inside 0: sign"], t=t)]
            with self.subTest(step=step):
                self.assertEqual(ask(together([x for some in said.values() for x in some], self.before(step, -5, 40, limit))), YES)
                for left in {"share", "no wrap", "sign"} & {*said} if step else ():  # the others are about sums, which both solvers find by themselves once the products are symbols
                    got = ask(together([x for name, some in said.items() if name != left for x in some], self.before(step, -5, 40, limit)))
                    self.assertEqual(got, NO, f"nobody needs {left}")

    def test_the_same_answer_as_before(self):
        """With few turns the old question can be answered for any step: yes where the split says yes, and no where a step is so long that it wraps"""
        seen = set()
        for limit in (1, 5, 64):
            for step in (1, -1, 6, -6, 24, -2359, 1 << 56, -(1 << 56), 1 << 60, 3 << 60, -(3 << 60)):
                old, new = ask(self.before(step, -5, 40, limit)), {ask(bad) for bad in self.split(step, -5, 40, limit).values()}
                with self.subTest(step=step, turns=limit):
                    self.assertIn(old, (YES, NO))
                    if old == NO:  # never a yes where there was a no
                        self.assertIn(NO, new)
                    elif abs(step) * limit < 1 << 62:
                        self.assertEqual(new, {YES})
                seen.add((old, NO in new))
        self.assertLessEqual({(YES, False), (NO, True)}, seen)

    def test_nearly_right(self):
        now, rest, o, t, count, x = z.BitVecs("now rest o t count x", 64)
        limit, far, lo, hi = 1 << 56, 6, bv(-5), bv(40)
        given = [z.ULT(now, bv(1 << 63)), z.ULT(rest, bv(1 << 63)), z.ULE(now + rest, bv(limit * far)), o >= lo, o < hi]
        wrong = {"one byte less": conj(*given, z.Not(o + now < hi + now + rest - 1)), "backwards as forwards": conj(*given, z.Not(o - now >= lo)), "rest may be negative": conj(given[0], *given[2:], z.Not(o + now < hi + now + rest)),
                 "one turn more": conj(z.UGE(count, bv(1)), z.ULE(count, bv(limit)), z.ULE(t, count), z.Not(z.ULT(count - bv(1) - t, bv(limit)))),
                 "share without the last turn": (count - bv(1)) * bv(far) != t * bv(far) + (count - t) * bv(far), "a wrap": conj(z.ULT(x, bv(limit)), z.Not(z.ULT(x * bv(256), bv(1 << 63)))), "sign of another step": t * bv(-6) != -(t * bv(5))}
        for name, bad in wrong.items():
            with self.subTest(name):
                self.assertEqual(ask(bad), NO)

    def test_both_kinds_of_planners_ask_the_same(self):
        """`strided_proofs` has no version of its own any more, and as many turns as `most` says"""
        text, _ = turn([], [(0, X0)], stride=6, out_stride=4)
        body = "define i64 @f(i64 %n) {\n  ret i64 %n\n}"
        for step, most in ((6, proofs.MOST), (2000, strided_proofs.FAR)):
            t = turns.Turn(text)
            t.streams[1]["stride"] = step
            self.assertEqual(strided_proofs.most(t), most)
            asked = []
            with mock.patch.object(strided_proofs._far, "inside_queries", lambda streams, limit: asked.append(limit) or []), mock.patch.object(proofs, "inside_queries", lambda streams, limit: asked.append(limit) or []), \
                    mock.patch.object(proofs, "Count", self.bound), mock.patch.object(strided_proofs._far, "Count", self.bound), \
                    mock.patch.object(proofs, "read_ir", lambda *_: (None, {}, {})), mock.patch.object(strided_proofs._far, "read_ir", lambda *_: (None, {}, {})):
                list(strided_proofs.entrance_queries(t, {"numbers": [3, 6, 7], "name": "f"}, body))
            self.assertEqual(asked, [most])

    @staticmethod
    def bound(value, quotients, minima, t, *more):
        """A `Count` that says nothing"""
        count = z.BitVec("turns", 64)
        return mock.Mock(count=count, value=count, given=[z.UGE(count, bv(1))], least=[z.BoolVal(True)] * 3, about=lambda goal, only=None: z.Not(goal), proofs=lambda: [])


# -- cuts --------------------------------------------------------------------------------------------------------------------------

def filtered(x, bits=32):
    """What a filter does with its sum: rounded, shifted, put between 0 and 255"""
    y = (x + bv(64, bits)) >> 7
    return extract(7, 0, z.If(y < 0, bv(0, bits), z.If(y > 255, bv(255, bits), y)))


@functools.lru_cache(None)
def pvrtc():
    """Four numbers, each made from bytes, times two weights: the source adds them up in one order, the code in another and with its factors turned around"""
    bytes_ = z.BitVecs(" ".join(f"b{i}" for i in range(16)), 8)
    c = [z.Concat(*reversed(bytes_[4 * i:4 * i + 4])) for i in range(4)]
    u, v = z.BitVecs("u v", 64)
    a, b = extract(31, 0, u), extract(31, 0, v)
    left = c[0] * a * b + c[1] * b + c[2] * a + c[3] * bv(5, 32)
    right = a * c[2] + (b * (a * c[0]) + ((c[3] << 2) + c[3])) + b * c[1]
    return a, b, c, left, right


def asked_by(queries, budget=20000):
    """(the result of `cuts.conclude`, [the names in each round of questions])"""
    rounds, real = [], solver.conclude

    def conclude(name, what, *a, **more):
        what = list(what())
        rounds.append([n for n, _ in what])
        return real(name, lambda: what, *a, **more)
    with mock.patch.object(solver, "conclude", conclude):
        return cuts.conclude("cuts", lambda: queries, {"about": 1}, budget_ms=budget), rounds


class Cuts(unittest.TestCase):
    def test_the_shape_of_pvrtc(self):
        """Sums in two orders below a shift and two bounds: proved in no time, with one symbol"""
        _, _, _, left, right = pvrtc()
        bad = filtered(left) != filtered(right)
        c = cuts.Cuts([("q", bad)])
        self.assertEqual((len(c.symbols), len(c.lemmas)), (1, 2))  # one form, and two ways to write it
        self.assertFalse([x for x, kind, args in solver.subterms(c.queries[0][1]) if cuts.Cuts.unknown(kind, args)])
        began = time.monotonic()
        r, rounds = asked_by([("q", bad)])
        self.assertTrue(r.verified, r.details)
        self.assertLess(time.monotonic() - began, 10)
        self.assertEqual(rounds, [["sum 0", "sum 1"], ["q"]])
        self.assertEqual({k: r.details[k] for k in ("about", "queries", "cuts", "lemmas")}, {"about": 1, "queries": 3, "cuts": 1, "lemmas": 2})
        self.assertEqual((r.bitwuzla_status, r.z3_status), YES)

    def test_both_solvers_prove_the_lemmas(self):
        _, _, _, left, right = pvrtc()
        for name, bad in cuts.Cuts([("q", filtered(left) != filtered(right))]).lemmas:
            self.assertEqual(ask(bad, cuts.LEMMA_MS), YES, name)

    def test_what_is_wrong_is_not_proved(self):
        """A symbol may be anything, so the reduced query has a model. It is the original one that is asked then, and says no."""
        a, b, c, left, right = pvrtc()
        wrong = {"another coefficient": right + c[3], "a coefficient of a product": right + a * c[2], "factors of two products changed places": a * c[1] + (b * (a * c[0]) + c[3] * bv(5, 32)) + b * c[2],
                 "a factor twice": right - b * c[1] + c[1] * c[1], "a product is missing": right - b * c[1], "one more": right + 1, "a sign": right - 2 * (b * c[1])}
        for name, other in wrong.items():
            for below in (filtered, lambda x: x):
                with self.subTest(name, below=below.__name__):
                    r, rounds = asked_by([("q", below(left) != below(other))])
                    self.assertFalse(r.verified)
                    self.assertEqual((r.bitwuzla_status, r.z3_status), NO, r.details)
                    self.assertEqual(rounds[1:], [["q"], ["q"]])
                    self.assertEqual(r.details["failed"], ["q"])
                    self.assertNotIn("cuts", r.details)

    def test_another_width(self):
        """A sum of 16 bits is not the one of 32 bits, nor the lower half of it that somebody has named the same"""
        a, b, c, d = z.BitVecs("a b c d", 16)
        wide = lambda x: z.ZeroExt(16, x)  # noqa: E731
        short, long_ = a * b + c * d, wide(a) * wide(b) + wide(c) * wide(d)
        q = cuts.Cuts([("q", wide(short) != long_)])
        self.assertEqual(sorted(w for w, _ in q.symbols), [16, 32])
        r, _ = asked_by([("q", wide(short) != long_)])
        self.assertEqual((r.verified, r.bitwuzla_status, r.z3_status), (False, *NO))
        x, y = z.BitVecs("x y", 8)  # and that is true, but not for the cut: the original has to say it
        r, rounds = asked_by([("q", extract(7, 0, z.ZeroExt(8, x) * z.ZeroExt(8, y)) != x * y)])
        self.assertTrue(r.verified, r.details)
        self.assertGreater(len(rounds), 2)

    def test_the_reduced_query_refutes_nothing(self):
        """True only because of what a product is: the symbol does not know it, the original does"""
        a, b = z.BitVecs("a b", 8)
        for name, bad in {"lowest bit": extract(0, 0, a * b + a) != (extract(0, 0, a) & (extract(0, 0, b) ^ 1)), "a square": (a * a) & 3 == 2}.items():
            with self.subTest(name):
                c = cuts.Cuts([("q", bad)])
                self.assertEqual(ask(c.queries[0][1]), NO)
                r, rounds = asked_by([("other", a * b != b * a), ("q", bad)])
                self.assertTrue(r.verified, r.details)
                self.assertEqual(rounds[1:], [["other", "q"], ["q"], ["other", "q"]])
                self.assertEqual(r.details["queries"], 2)

    def test_names_that_are_taken(self):
        """sum != "cut 0", where a program has a number of this name. If the cut had that name too, this would be proved."""
        a, b, c = z.BitVecs("a b c", 32)
        for taken in ("cut 0", "cut part 0", "cut", "cut_ 0", "cut_", "cut__ part 1"):
            with self.subTest(taken):
                n = z.BitVec(taken, 32)
                f = z.Function(taken.replace(" ", "_") + "f", n.sort(), n.sort())
                for i, bad in enumerate((a * b + c != n, f(a * b) != n, a * b + n - n != c)):
                    q = cuts.Cuts([("other", a * c == 3), ("q", bad)])
                    self.assertFalse(taken.startswith(q.prefix))
                    made = {str(s) for s, _ in q.symbols.values()} | {str(x) for _, bad_ in q.lemmas for x, kind, args in solver.subterms(bad_) if kind == z.Z3_OP_UNINTERPRETED and not args}
                    self.assertEqual(taken in made, i == 2)  # there it is a part that cancels out, and stands in the lemma as itself
                    r, _ = asked_by([("q", bad)])
                    self.assertEqual((r.verified, r.bitwuzla_status, r.z3_status), (False, *NO))
        with mock.patch.object(cuts, "fresh", lambda names: "cut"):  # what it is there for
            r, _ = asked_by([("q", a * b + c != z.BitVec("cut 0", 32))])
            self.assertTrue(r.verified, "a name that is taken did no harm, so this test shows nothing")

    def test_a_lemma_that_is_not_proved(self):
        """Whatever a solver says instead of `unsat`: no cut is used, and the original question decides"""
        _, _, _, left, right = pvrtc()
        real = solver._judge
        for right_ in (True, False):
            bad = (extract(3, 0, left) != extract(3, 0, right if right_ else right + 1))
            for said in (["unsat", "unknown"], ["unknown", "unsat"], ["unknown", "unknown"], ["sat", "unsat"], ["sat", "sat"]):
                seen = []

                def judge(query, budget):
                    seen.append("cut part" in query)
                    return {**real(query, budget), "answers": said} if seen[-1] else real(query, budget)
                with self.subTest(said=said, right=right_), mock.patch.object(solver, "_judge", judge), mock.patch.object(solver, "shared_cache", lambda part: None):
                    r, rounds = asked_by([("q", bad)])
                    self.assertEqual(rounds, [["sum 0", "sum 1"], ["q"]])
                    self.assertEqual(r.verified, right_ and (r.bitwuzla_status, r.z3_status) == YES)
                    self.assertIn(True, seen)
                    self.assertNotIn("cuts", r.details)

    def test_a_form_that_is_wrong(self):
        """Nobody has to trust how the form is found: each of these mistakes is a lemma with a counterexample, and the original question decides"""
        _, _, _, left, right = pvrtc()
        form, spelled = cuts.Cuts.form, cuts.Cuts.spelled
        doubled = lambda w, kind, args: (lambda f: f and {m: k * 2 % (1 << w) for m, k in f.items()} if kind == z.Z3_OP_BADD else f)(form(w, kind, args))  # noqa: E731
        dropped = lambda self, w, f: spelled(self, w, dict([*f.items()][1:]))  # noqa: E731
        same = lambda w, kind, args: form(w, z.Z3_OP_BADD if kind == z.Z3_OP_BMUL else kind, args)  # noqa: E731
        for name, patch in {"a coefficient": ("form", staticmethod(doubled)), "a product": ("spelled", dropped)}.items():
            with self.subTest(name), mock.patch.object(cuts.Cuts, *patch):
                c = cuts.Cuts([("q", left != right + 1)])
                self.assertIn(NO, {ask(bad) for _, bad in c.lemmas})
                r, rounds = asked_by([("q", left != right + 1)])
                self.assertFalse(r.verified)
                self.assertEqual(rounds, [[n for n, _ in c.lemmas], ["q"]])
        self.assertEqual(same(8, z.Z3_OP_BADD, [{(0,): 1}, {(0,): 1}]), {(0,): 2})

    def test_parts_in_two_spellings(self):
        """Four bytes that are put together in two ways are one part, and 64 made from ones and two shifts is a number. Two bytes that change places are another part."""
        b = z.BitVecs("b0 b1 b2 b3", 8)
        k, reg = z.BitVecs("k reg", 32)
        flat, nested = z.Concat(b[3], b[2], b[1], b[0]), z.Concat(z.Concat(z.Concat(b[3], b[2]), b[1]), b[0])
        ones = z.If(reg == reg, bv(0xFFFFFFFF, 32), bv(0, 32))
        for name, left, right, same in (("glued", flat * k + 5, k * nested + 5, True), ("a constant", flat * k + bv(64, 32), z.LShR(ones, 31) * bv(64, 32) + k * nested, True),
                                        ("shifted", flat * k + bv(64, 32), (z.LShR(ones, 31) << 6) + k * nested, True), ("another order", flat * k, k * z.Concat(z.Concat(z.Concat(b[3], b[1]), b[2]), b[0]), False),
                                        ("another constant", flat * k + bv(64, 32), (z.LShR(ones, 30) << 6) + k * nested, False)):
            with self.subTest(name):
                bad = filtered(left) != filtered(right)
                c = cuts.Cuts([("q", bad)])
                self.assertEqual(len(c.symbols), 1 if same else 2)
                r, _ = asked_by([("q", bad)])
                self.assertEqual((r.bitwuzla_status, r.z3_status), YES if same else NO, r.details)
                self.assertEqual("cuts" in r.details, same)

    def test_parts_that_are_not_the_same(self):
        """If Z3 said so of parts that differ, or of a number, that is a lemma with a counterexample"""
        a, b, c = z.BitVecs("a b c", 32)
        bad = (a ^ 1) * c != (b ^ 1) * c
        for name, said in {"one part": lambda x: z.BitVec("same", x.size()), "a number": lambda x: bv(3, x.size())}.items():
            with self.subTest(name), mock.patch.object(cuts, "z", types.SimpleNamespace(**{**vars(z), "simplify": said})):
                k = cuts.Cuts([("q", bad)])
                if name == "one part":
                    self.assertEqual(ask(k.queries[0][1]), YES)  # so only the lemmas are in the way
                    self.assertIn(NO, {ask(x) for _, x in k.lemmas})
                r, rounds = asked_by([("q", bad)])
                self.assertEqual((r.verified, r.bitwuzla_status, r.z3_status), (False, *NO))
                self.assertEqual(rounds[-1], ["q"])

    def test_nothing_to_cut(self):
        """No product of two unknown numbers below 64 bits: the queries go through as they are, and nobody is asked twice"""
        a, b = z.BitVecs("a b", 64)
        x = extract(31, 0, a)
        queries = [("wide", a * b != b * a), ("constant", x * 3 != x + x + x), ("shift", (x << 2) != 4 * x)]
        c = cuts.Cuts(queries)
        self.assertEqual((c.lemmas, c.queries), ([], queries))
        r, rounds = asked_by(queries)
        self.assertTrue(r.verified)
        self.assertEqual(rounds, [["wide", "constant", "shift"]])

    def test_too_many_products(self):
        """A product of long sums stays what it is"""
        some = z.BitVecs(" ".join(f"x{i}" for i in range(20)), 32)
        total = functools.reduce(lambda x, y: x + y, some)
        self.assertEqual(cuts.Cuts([("q", total * total == 1)]).lemmas, [])
        few = some[0] + some[1]
        self.assertEqual(len(cuts.Cuts([("q", few * few == 1)]).lemmas), 1)

    def test_a_refusal(self):
        def nothing():
            raise solver.Reject("no such block")
        r = cuts.conclude("cuts", nothing, {"about": 1}, budget_ms=1000)
        self.assertEqual((r.verified, r.bitwuzla_status, r.z3_status, r.details), (False, "error", "error", {"about": 1, "error": "no such block"}))
        self.assertEqual(cuts.conclude("cuts", list, {}, budget_ms=1000).details, solver.conclude("cuts", list, {}, budget_ms=1000).details)

    def test_values(self):
        """Random formulas with sums inside of sums. With the value of its form for each symbol the reduced query is the original one, and no lemma has a counterexample there."""
        rng, cut = random.Random(1), 0
        for _ in range(150):
            names = z.BitVecs("a b c d", 8)

            def grow(depth, w=8):
                if depth == 0 or rng.random() < 0.1:
                    x = rng.choice([*names, bv(rng.getrandbits(8), 8)])
                    return x if w == 8 else z.SignExt(w - 8, x)
                x, y = grow(depth - 1, w), grow(depth - 1, w)
                kind = rng.randrange(10)
                if kind < 7:
                    return (x * y, x * y, x + y, x - y, -x, x << bv(rng.randrange(w + 2), w), x * bv(rng.getrandbits(w), w))[kind]
                return z.If(z.ULT(x, y), x, x ^ y) if kind == 7 else z.LShR(x, 3) if kind == 8 or w == 16 else extract(7, 0, grow(depth - 1, 16))
            bad = z.And(grow(4) != grow(4), z.ULE(grow(3), grow(2)))
            c = cuts.Cuts([("q", bad)])
            cut += len(c.lemmas) > 1
            for _ in range(4):
                values = [(x, bv(rng.getrandbits(8), 8)) for x in names]
                for symbol, same in c.symbols.values():  # an inner one has its number before the outer one
                    values.append((symbol, z.simplify(z.substitute(same, *values))))
                    self.assertTrue(z.is_bv_value(values[-1][1]))
                now, before = (z.simplify(z.substitute(x, *values)) for x in (c.queries[0][1], bad))
                self.assertTrue(now.eq(before), bad)
                for _, lemma in c.lemmas:
                    free = {x.get_id(): x for x, kind, args in solver.subterms(lemma) if kind == z.Z3_OP_UNINTERPRETED}
                    self.assertTrue(z.is_false(z.simplify(z.substitute(lemma, *[(x, bv(rng.getrandbits(x.size()), x.size())) for x in free.values()]))))
        self.assertGreater(cut, 60)

    def test_the_same_text_every_time(self):
        """The text of a question decides where its answer is kept. It does not depend on what else Z3 has seen, nor on the process."""
        script = "import sys, z3 as z, hashlib; sys.path.insert(0, sys.argv[1])\nimport test_evis_vec_cuts as T\nfrom pare_opt_x86_ext import cuts\nfrom pare_x86_core import solver\n" \
                 "junk = [z.BitVec(f'j{i}', 32) * z.BitVec(f'k{i % 7}', 32) for i in range(int(sys.argv[2]))]\n_, _, _, a, b = T.pvrtc()\n" \
                 "c = cuts.Cuts([('p', a * 3 != b + b + a), ('q', T.filtered(a) != T.filtered(b))])\nprint(hashlib.sha256(repr(solver.as_text(c.lemmas + c.queries)).encode()).hexdigest())"
        said = {subprocess.run([sys.executable, "-B", "-c", script, TOOLS, str(n)], env={**os.environ, "PYTHONHASHSEED": str(n)}, capture_output=True, text=True, check=True).stdout for n in (0, 1, 3001)}
        self.assertEqual(len(said), 1, said)


# -- a block of machine code -------------------------------------------------------------------------------------------------------

FILTER = """vpbroadcastd ymm0, dword ptr [rdi + 8]
vpbroadcastd ymm1, dword ptr [rdi + 16]
vpbroadcastd ymm2, dword ptr [rdi + 24]
vpmulld ymm3, ymm2, [rdx + 8]
vpmulld ymm4, ymm0, [rdx]
vpmulld ymm5, ymm1, [rdx + 4]
vpcmpeqd ymm6, ymm6, ymm6
vpsrld ymm7, ymm6, 31
vpslld ymm7, ymm7, 6
vpaddd ymm3, ymm3, ymm7
vpaddd ymm4, ymm4, ymm3
vpaddd ymm4, ymm4, ymm5
vpsrld ymm4, ymm4, 7
vpsrld ymm6, ymm6, 24
vpminud ymm4, ymm4, ymm6
vmovdqu [rsi], ymm4"""


def filter_turn():
    """dst[i] = min(x[i] a + x[i + 1] b + x[i + 2] c + 64 >> 7, 255)"""
    x, n, v = (lambda i, k=k: (k, i) for k in "xnv")
    values = [("mul", 32, [x(0), n(0)], []), ("mul", 32, [x(1), n(1)], []), ("mul", 32, [x(2), n(2)], []), ("sum", 32, [v(0), v(1), v(2)], [64, 1, 1, 1]),
              ("const", 32, [], [7]), ("lshr", 32, [v(3), v(4)], []), ("const", 32, [], [255]), ("umin", 32, [v(5), v(6)], [])]
    return turn(values, [(0, v(7))], loads=(0, 4, 8), numbers=3)


class Blocks(unittest.TestCase):
    def test_right(self):
        r = judged(*filter_turn(), code_of(FILTER))
        self.assertTrue(r.verified, r.details)
        self.assertEqual(r.details["cuts"], 8)  # one for each lane

    def test_one_byte_of_an_instruction(self):
        """Every multiplication and every addition of vectors with another register: a counterexample from both solvers, for the original question"""
        code, wrong = code_of(FILTER), {}
        for i in machine.decode(code):
            if str(i).split()[0] in ("vpmulld", "vpaddd"):
                raw = bytearray(code)
                raw[i.ip + (2 if raw[i.ip] == 0xC4 else 1)] ^= 0x08  # the lowest bit of the second register
                wrong[str(i)] = bytes(raw)
        self.assertEqual(len(wrong), 6)
        for name, other in wrong.items():
            with self.subTest(name):
                self.assertEqual(sum(a != b for a, b in zip(code, other)), 1)
                began = time.monotonic()
                r = judged(*filter_turn(), other)
                self.assertFalse(r.verified)
                self.assertEqual((r.bitwuzla_status, r.z3_status), NO, r.details)
                self.assertNotIn("cuts", r.details)
                self.assertLess(time.monotonic() - began, 30)

    def test_who_uses_it(self):
        """The blocks of `strided_proofs` and of walkers go through `proofs.conclude_block` as well"""
        text, given = filter_turn()
        spec = {"name": "w1_block", "lanes": 8, "low": 0, "high": 0, "numbers": [-1, *given]}
        with mock.patch.object(cuts, "conclude", side_effect=cuts.conclude) as asked:
            r = proofs.conclude_block(text, spec, code_of(FILTER), {}, strided_proofs.block_queries)
        self.assertTrue(r.verified, r.details)
        self.assertEqual(asked.call_count, 1)
        self.assertGreater(r.details["cuts"], 0)
        self.assertIn(Path(cuts.__file__), proofs.HERE)  # so an edit there makes all proofs new


# -- a model ends the search ---------------------------------------------------------------------------------------------------------

def children():
    """The processes that this one has started and that are still there, zombies too"""
    return {int(p) for t in Path("/proc/self/task").iterdir() for p in (t / "children").read_text().split()}


@contextlib.contextmanager
def worker_with(*edits):
    """The child with other code in some places"""
    text = solver._WORKER
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    with mock.patch.object(solver, "_WORKER", text):
        solver.close_workers()
        try:
            yield
        finally:
            solver.close_workers()


SLOW_BITWUZLA = ("return str(parser.bitwuzla().check_sat())", "again = [str(parser.bitwuzla().check_sat())]\n        while budget > LOOK and not stop() and time.monotonic() < end + budget / 1000:\n"
                 "            time.sleep(0.001)\n        return \"unknown\" if budget > LOOK else again[0]")
SLOW_Z3 = ("    answer = str(solver.check())\n", "    x = [z.BitVec(f'x{i}', 64, ctx) for i in range(3)]\n    if budget > LOOK:\n        solver.add(x[0] * x[1] * x[2] == 0xFFFFFFFFFFFFFFC5, *[z.UGT(y, 1) for y in x], *[z.ULT(y, 1 << 21) for y in x])\n"
           "    answer = str(solver.check())\n")


class Fast(unittest.TestCase):
    BUDGET = 20000

    def setUp(self):
        solver.close_workers()
        self.before = children()
        a, b = z.BitVecs("a b", 64)
        f = z.Function("f", a.sort(), a.sort(), a.sort())
        self.models = {"numbers": a * 3 == b + 1, "functions": z.And(f(a, b) != f(b, a), f(a, f(a, b)) == 7), "truth": z.And(z.Bool("p"), a == 5, z.Not(z.Bool("q r"))), "array": z.Select(z.Array("m", a.sort(), z.BitVecSort(8)), a) == 7}

    def tearDown(self):
        solver.close_workers()
        self.assertEqual(children() - self.before, set(), "a process is left behind")

    def ask(self, bad, budget=BUDGET):
        began = time.monotonic()
        said = solver._judge(solver.Printer().query(bad), budget)
        return tuple(said["answers"]), time.monotonic() - began, said

    def test_a_model_of_z3(self):
        """Bitwuzla would search for the whole budget. Z3 has a model, so it stops, and then says `sat` of that model."""
        with worker_with(SLOW_BITWUZLA):
            for name, bad in self.models.items():
                with self.subTest(name):
                    answers, seconds, said = self.ask(bad)
                    self.assertEqual((answers, said["stuck"]), (NO, False))
                    self.assertLess(seconds, 5)
            self.assertEqual([w.asked for w in solver._WORKERS], [len(self.models)])  # one child did all of it

    def test_a_model_of_bitwuzla(self):
        with worker_with(SLOW_Z3):
            for name in ("numbers", "truth"):
                with self.subTest(name):
                    answers, seconds, said = self.ask(self.models[name])
                    self.assertEqual((answers, said["stuck"]), (NO, False))
                    self.assertLess(seconds, 5)
            self.assertEqual([w.asked for w in solver._WORKERS], [2])
            self.assertEqual(self.ask(z.BitVec("a", 8) != z.BitVec("a", 8), 2000)[0], YES)  # and the child is as good as new

    def test_real_searches(self):
        """Without help: factors, which Z3 does not find in 15 s, and long chains of functions, which Bitwuzla does not"""
        a, b = z.BitVecs("a b", 64)
        wide, xs = lambda x: z.ZeroExt(64, x), z.BitVecs(" ".join(f"x{i}" for i in range(40)), 64)  # noqa: E731
        f = z.Function("f", a.sort(), a.sort(), a.sort())
        chain = lambda turned: functools.reduce(lambda r, i: f(xs[i], r) if turned and i % 2 == 0 else f(r, xs[i]), range(1, 40), xs[0])  # noqa: E731
        for name, bad in (("factors", z.And(wide(a) * wide(b) == bv(0x9E3779B185EBCA87 * 3, 128), z.UGT(a, 1), z.UGT(b, 1), z.ULT(a, b))), ("functions", chain(True) != chain(False))):
            with self.subTest(name):
                answers, seconds, _ = self.ask(bad)
                self.assertEqual(answers, NO)
                self.assertLess(seconds, 10)

    def test_no_model_no_end(self):
        """`unsat` of one solver ends nothing: the other one has to find it by itself, and if it does not, nothing is proved"""
        a, b, c, d, e = z.BitVecs("a b c d e", 32)
        hard = filtered(c * a * b + d * b + e * a) != filtered(a * e + (b * (a * c) + b * d))
        with mock.patch.dict(os.environ, {"EVIS_SECOND_SOLVER": "z3"}):
            solver.close_workers()
            answers, _, said = self.ask(hard, 1500)
            self.assertEqual(answers, ("unsat", "unknown"))
            self.assertGreater(said["ms"][1], 1000)  # Z3 had its time
            with mock.patch.object(solver, "shared_cache", lambda part: None):
                got = solver.decide([("hard", hard)], budget_ms=1500)
            self.assertEqual((got["proved"], got["failed"]), (False, {"hard": ("unsat", "unknown")}))
        for old, new, want in (("answer = str(solver.check())", 'answer = "unknown"', ("unsat", "unknown")), ("return str(parser.bitwuzla().check_sat())", 'return "unknown"', ("unknown", "unsat"))):
            with self.subTest(new), worker_with((old, new)), mock.patch.object(solver, "shared_cache", lambda part: None):
                a = z.BitVec("a", 32)
                got = solver.decide([("true", a * 3 != a + a + a)], budget_ms=5000)
                self.assertEqual((got["proved"], got["failed"]), (False, {"true": want}))

    def test_a_solver_that_is_wrong(self):
        """A `sat` that is none: the look at the model fails, and the other solver searches as if nobody had said anything. Its `unsat` stays, and so nothing is proved."""
        a = z.BitVec("a", 32)
        true, z3_says = a * 3 != a + a + a, "answer = str(solver.check())"
        lies = {"without a model": [(z3_says, 'answer = "sat"')], "a model that is none": [(z3_says, 'answer = "sat"'), ("values = values_of(solver)", 'values = {"a": ([], "(_ bv5 32)")}')],
                "a model of something else": [(z3_says, 'answer = "sat"'), ("values = values_of(solver)", 'values = {"b": ([], "(_ bv5 8)")}')], "an error": [(z3_says, 'answer = "sat"'), ("values = values_of(solver)", "values = 1 // 0")],
                "a text that is none": [(z3_says, 'answer = "sat"'), ("values = values_of(solver)", 'values = {"a": ([], "(nobody knows")}')]}
        for name, edits in lies.items():
            with self.subTest(name), worker_with(*edits):
                self.assertEqual(self.ask(true, 5000)[0], ("unsat", "sat"))
        with worker_with(("answer = str(solver.check_sat())", 'answer = "sat"'), ("return str(parser.bitwuzla().check_sat())", 'return "sat"')):
            self.assertEqual(self.ask(true, 5000)[0], ("sat", "unsat"))
        with worker_with(("answer = str(solver.check_sat())", 'model.append({"a": ([], "(_ bv5 32)")})\n    return "sat"'), ("return str(parser.bitwuzla().check_sat())", 'return "sat"'),
                         (z3_says, "time.sleep(budget > LOOK)\n    " + z3_says)):  # and Z3 is still at work when it is asked to look at that model
            self.assertEqual(self.ask(true, 8000)[0], ("sat", "unsat"))

    def test_nobody_is_left_behind(self):
        """Many models and proofs in turns, from several threads: as many children as threads at most, no zombie, and every answer is right"""
        a, b = z.BitVecs("a b", 16)
        texts = [(solver.Printer().query(a * b == bv(k, 16)), NO) if k % 2 else (solver.Printer().query(z.And(a & 1 == 0, a * b == bv(k * 2 + 1, 16))), YES) for k in range(60)]
        got = {}

        def run(some):
            for i in some:
                got[i] = tuple(solver._judge(texts[i][0], 10000)["answers"])
        threads = [threading.Thread(target=run, args=(range(k, 60, 3),)) for k in range(3)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual([got[i] for i in range(60)], [want for _, want in texts])
        self.assertLessEqual(len(children() - self.before), 3)
        for p in children() - self.before:
            self.assertNotIn(") Z ", Path(f"/proc/{p}/stat").read_text())
            self.assertLessEqual(len(list(Path(f"/proc/{p}/task").iterdir())), 4, "threads that still search")

    def test_the_key_of_an_answer(self):
        """What is kept is kept under the text of the question and the versions of the solvers: nothing of a model is in either"""
        bad = self.models["functions"]
        first = solver.Printer().query(bad)
        self.ask(bad)
        self.assertEqual(solver.Printer().query(bad), first)
        self.assertNotIn("look", first)


if __name__ == "__main__":
    unittest.main(verbosity=2)
