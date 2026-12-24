#!/usr/bin/env python3
"""Tests of two repairs that make a search for claims faster: a piece with a floating-point result in it, and formulas that share their parts.

    python3 -B tools/test_evis_infra3_hooks.py [-v] [Class ...]

    Pieces      isa_cover.Piece on a piece that is no function of its leaves: no crash, no answers, and it is like no instruction
    Formulas    algebra.Phrases.spell, varlen.Coded.formula and varlen.Scout.spell say what they said without their decorators, in a few steps and not in 2^40
    Real        the same claims, word for word, for real loops of Train with and without the decorators

Without the survey of Train on this machine the tests on real loops are skipped, and that is said.
"""
import contextlib
import json
import unittest
from unittest import mock

import test_evis_wg0a_discovery_speed as wg0a  # first: it sets up the paths and turns the proof cache off
from pare_contract import algebra, census, isa_cover, laws, region as regions, terms, varlen

HOOKS = (algebra.Phrases, "spell"), (varlen.Coded, "formula"), (varlen.Scout, "spell")


@contextlib.contextmanager
def plain():
    """The three methods as they are without their decorators."""
    with contextlib.ExitStack() as all_:
        for owner, name in HOOKS:
            all_.enter_context(mock.patch.object(owner, name, owner.__dict__[name].__wrapped__))
        yield


def some_loops(*args, **more):
    """wg0a.some_loops, without the folders that somebody is still filling: they are renamed, and then their files are gone."""
    find = wg0a.glob.glob
    with mock.patch.object(wg0a.glob, "glob", lambda *a, **k: [f for f in find(*a, **k) if ".part-" not in f]):
        return wg0a.some_loops(*args, **more)


# -- pieces ------------------------------------------------------------------------------------------------------

def half_float():
    """|(a + b) - c| * k, where a + b is a sum of floats and all the rest is about integers."""
    op = lambda o, w, *a, **more: {"op": o, "w": w, "a": list(a), **more}  # noqa: E731
    nodes = [*({"op": "arg", "w": 32, "x": i} for i in range(3)), op("fadd", 32, 1, 2, fmf=[]), op("ult", 1, 4, 3), op("sub", 32, 4, 3), op("sub", 32, 3, 4), op("ite", 32, 5, 7, 6),
             {"op": "const", "w": 32, "v": str(0x9E3779B1)}, op("mul", 32, 8, 9)]
    return wg0a.function(nodes, [32] * 3, 10)


class Pieces(unittest.TestCase):
    def setUp(self):
        isa_cover._known.clear()

    def test_a_piece_that_is_no_function_of_its_leaves(self):
        c = half_float()
        for root, leaves in ((10, (1, 2, 3)), (8, (1, 2, 3)), (4, (1, 2))):
            p = isa_cover.Piece(c, root, leaves)
            self.assertFalse(p.ok)
            self.assertEqual(p.got, [])
            self.assertFalse(p.is_(lambda *x: 0))  # it fits nothing. all() of no answers would say that it fits everything
            for find in (isa_cover.one_input, isa_cover.two_inputs, isa_cover.three_inputs, isa_cover.many_inputs):
                self.assertFalse(isa_cover.looks_like(c, root, leaves, (find,)))
                isa_cover._known.clear()

    def test_other_pieces_are_as_before(self):
        p = isa_cover.Piece(half_float(), 8, (4, 3))
        self.assertTrue(p.ok)
        self.assertEqual(p.got, [abs(x - y) for x, y in p.tried])
        self.assertTrue(p.is_(lambda x, y: abs(x - y)))
        self.assertFalse(p.is_(lambda x, y: x))

    def test_the_search_goes_on_behind_it(self):
        """The largest pieces come first, and they contain the sum of floats. The difference below them is one instruction."""
        c = half_float()
        self.assertEqual([x.claim.op for x in isa_cover.ISACover().propose_all(regions.RegionContract(c))], ["absdiff"])
        self.assertEqual(census.discover_region(c, {})["errors"], [])  # a row with an error is never kept in the proof cache

    def test_real_float_loops(self):
        c, some = some_loops("train", 60, 3, lambda line: any(x in line for x in wg0a.FLOATS))
        ok = []

        class Watched(isa_cover.Piece):
            def __init__(self, *args):
                super().__init__(*args)
                ok.append(self.ok)
        with mock.patch.object(isa_cover, "Piece", Watched):
            for e in some:
                isa_cover.ISACover().propose_all(regions.RegionContract(wg0a.read(c, e)[0]))
        self.assertGreater(ok.count(False), 10)
        self.assertGreater(ok.count(True), 10)
        print(f"\n  {len(some)} float loops of Train without an error, {ok.count(False)} of {len(ok)} pieces are no function of their leaves")


# -- formulas ----------------------------------------------------------------------------------------------------

class Phrase(algebra.Phrases):
    """Only what `spell` needs."""

    def __init__(self, b, leaves):
        self.b, self.next, self.named = b, {}, 0
        self.node_of = {t.id: n for n, t in enumerate(leaves)}

    def _name(self, piece):
        self.named += 1
        return super()._name(piece)


class Reader(varlen.Scout):
    """Only what `spell` and `formula` need: the nodes are these terms."""

    def __init__(self, b, leaves):
        self.b, self.nodes, self.next, self.whole, self.sets, self.named, self.reads = b, leaves, {}, {}, set(), 0, 0
        self.node_of = {t.id: n for n, t in enumerate(leaves)}

    def _name(self, piece):
        self.named += 1
        return super()._name(piece)

    def value(self, n):
        self.reads += 1
        return self.nodes[n]


def tower(b, floors):
    """A term in which every floor needs the one below twice, and its leaves."""
    x, y = b.sym("x", 64), b.sym("y", 64)
    t, leaves = x, [x, y]
    for i in range(floors):
        leaves.append(b.sym(f"z{i}", 64))
        t = b.mul(b.xor(t, y), b.and_(t, leaves[-1]))
    return t, leaves


class Formulas(unittest.TestCase):
    def test_the_same_lists_and_terms(self):
        b = terms.Builder()
        t, leaves = tower(b, 9)
        inner = tower(b, 4)[0]
        for kind in (Phrase, Reader):
            for known in ({}, {leaves[0].id: ["const", 64, 7]}, {inner.id: ["node", 1]}, {t.id: ["node", 0]}):
                now, before = kind(b, leaves), kind(b, leaves)
                x = now.spell(t, known)
                with plain():
                    self.assertEqual(x, before.spell(t, known))
                    want = Reader(b, leaves).formula(x)
                self.assertIs(Reader(b, leaves).formula(x), want)
                if not known:
                    self.assertIs(want, t)
                    self.assertEqual(now.named, len(leaves))
                    self.assertGreater(before.named, 2 ** 9)
        self.assertIsNone(Phrase(b, leaves[1:]).spell(t, {}))  # x has no place in the contract

    def test_a_node_and_a_choice(self):
        """The two things that Scout.spell says in its own way."""
        b = terms.Builder()
        t, leaves = tower(b, 5)
        leaves.append(tower(b, 3)[0])
        t = b.ite(b.ult(t, leaves[1]), b.xor(t, leaves[0]), t)
        self.assertEqual(t.op, "ite")
        x = Reader(b, leaves).spell(t, {})
        with plain():
            self.assertEqual(x, Reader(b, leaves).spell(t, {}))
        self.assertIn(json.dumps(["node", len(leaves) - 1]), json.dumps(x))
        self.assertIs(Reader(b, leaves).formula(x), t)

    def test_forty_floors(self):
        b = terms.Builder()
        t, leaves = tower(b, 40)
        for kind in (Phrase, Reader):
            n, r = kind(b, leaves), Reader(b, leaves)
            x = n.spell(t, {})
            self.assertIs(r.formula(x), t)
            self.assertEqual((n.named, r.reads), (len(leaves), len(leaves)))  # each of them once

    def test_what_a_reader_writes_down(self):
        """Coded.formula and Worded.formula also remember which bytes and words they met."""
        b = terms.Builder()
        leaves = [b.sym("c", 8), b.sym("d", 8)]
        word = ["among", 1, [[48, 57], [65, 70]], ["node", 0]]
        x = ["or", 1, ["and", 1, word, ["ult", 1, ["node", 1], ["const", 8, 9]]], ["and", 1, word, ["among", 1, [[1, 2]], ["node", 1]]]]
        now, before = Reader(b, leaves), Reader(b, leaves)
        t = now.formula(x)
        with plain():
            self.assertIs(before.formula(x), t)
        self.assertEqual((now.sets, now.whole), (before.sets, before.whole))
        self.assertEqual(now.sets, {s.id for s in leaves})
        self.assertEqual(len(now.whole), 2)

    def test_a_refused_formula_leaves_nothing_behind(self):
        b = terms.Builder()
        t, leaves = tower(b, 3)
        n = Reader(b, leaves)
        x = n.spell(t, {})
        for _ in range(2):
            with self.assertRaises(laws.Refused):
                n.formula(["add", 64, x, ["node", len(leaves)]])
            self.assertIsNone(n._reading)
            self.assertIs(n.formula(x), t)


class Real(unittest.TestCase):
    def test_the_same_claims(self):
        c, some = some_loops("train", 12, 29, lambda line: line.count(b'"kind":"load"') > 1, most=20000)
        rows = []
        for how in (contextlib.nullcontext, plain):
            with how(), mock.patch.object(census, "BUDGET", 2):
                rows.append([json.dumps([(p["by"], p["says"], p["claim"]) for p in census.discover_region(*wg0a.read(c, e))["proofs"]], sort_keys=True) for e in some])
        self.assertEqual(*rows)
        self.assertGreater(sum(x != "[]" for x in rows[0]), 4)


if __name__ == "__main__":
    unittest.main()
