#!/usr/bin/env python3
"""Tests of what makes a cold search for claims faster: does it ever change what counts as proved?

    python3 -B tools/test_evis_wg0a_discovery_speed.py [-v] [Class ...]

    Numbers     the arithmetic of fast_filter.py against the floating point of Bitwuzla and of Z3, every operation in three formats
    Mutants     claims that are wrong in one place: a zero with the other sign, bits of a NaN, a subnormal number, one input of 2^32
    Audit       everything that both solvers refute in a search on real regions, in proofs of machine code, and in what the shared cache holds, is asked again
                on the concrete inputs: not one may be called wrong
    Clones      one search for several copies of a region: each claim goes through hacks.gate again, a region that is nearly the same is refused
    Formulas    a term that is made, written or read once and not a million times is the same term
    Texts       canonical SMT-LIB of the library against Python, on what the shared cache really holds
    Batch       many questions in one call against one after the other
    Pool        two solvers at once: the same answers and the same counted cost, no disagreement is hidden, nothing that is not definite is kept
    Printer     the text of a machine-code query depends on that query alone
    Keys        what the proof cache takes into account

The regions are those of the surveys of dev84 (Train, Val, Val-2) of this user. Without them their tests are skipped, and that is said.
"""
import collections
import contextlib
import copy
import ctypes
import functools
import glob
import hashlib
import io
import json
import os
import random
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from unittest import mock

ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # a crash is not dumped, which can stall WSL
os.environ["EVIS_NO_PROOF_CACHE"] = "1"  # the solvers have to be asked. Tests of the cache give themselves one of their own
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bitwuzla  # noqa: E402
import z3  # noqa: E402

from evis_cache import canon_smt2, smt_cache  # noqa: E402
from evis_contract import blackboard  # noqa: E402
from pare_contract import canonical_cache as cc, census, claims, corpus, fast_filter, float_laws as F, hacks, monomorph_dedup as dedup, proof_cache, region as regions, schema, solver_pool, solvers, terms, verify  # noqa: E402
from pare_x86_core import fast_reject, solver as x86  # noqa: E402

SURVEYS = Path.home() / ".cache/evis-dev84-cache/surveys"
SPLITS = "train", "val", "val2"  # by name: there are others that nobody may look at
SHARED = Path.home() / ".cache/evis-proof-cache/smt_v1.sqlite3"
ONE = {16: 0x3C00, 32: 0x3F800000, 64: 0x3FF0000000000000}
X, Y = (lambda w: ("in", w, "x")), (lambda w: ("in", w, "y"))


def number(w, v):
    return "const", w, v


def is_number(f):
    return "fcmp", 1, "ord", f, f


@contextlib.contextmanager
def switched(**env):
    with mock.patch.dict(os.environ, {k: v for k, v in env.items() if v is not None}):
        for k in [k for k, v in env.items() if v is None]:
            os.environ.pop(k, None)
        yield


@contextlib.contextmanager
def own_cache():
    """A cache of proofs of its own for the time of a test."""
    with tempfile.TemporaryDirectory() as d, switched(EVIS_NO_PROOF_CACHE=None, EVIS_PROOF_CACHE=d):
        try:
            yield Path(d)
        finally:
            smt_cache.default_smt_cache().close()


# -- regions ----------------------------------------------------------------------------------------------------

def function(nodes, args, returned, name="f"):
    """A complete contract of a function that computes something and returns it. `nodes[0]` is true."""
    nodes = [{"op": "const", "w": 1, "v": "1"}, *nodes]
    args = [{"w": w, "ptr": False, "dereferenceable": 0, "dereferenceable_or_null": 0, "can_be_freed": False, "align": 1, "noalias": False, "nonnull": False,
             "readonly": True, "writeonly": False, "noundef": True} for w in args]
    return schema.validate({
        "schema": schema.REGION, "kind": "acyclic_function", "contract_complete": True, "region_mode": "full", "has_fallback_exit": False,
        "metadata": {"module": name, "function": name, "demangled": name, "region_id": f"{name}#fn", "hook": "optimizer_early", "opt_level": "3", "optsize": False, "header": "#0", "header_block": 0,
                     "blocks": 1, "instructions": 1, "inlined_inner_loops": [], "inlined_calls": [], "has_undef": False, "undef_decides": False, "has_float": any("fmf" in n for n in nodes), "locs": []},
        "args": args, "effects": [], "footprint": {"ranges": [], "dependences": []},
        "exits": [{"from_block": 0, "to_block": None, "target_kind": "return", "cond": 0, "ord": 0, "effects_before": [], "values": [returned]}], "returns": [0],
        "accounting": {"instructions": 1, "roles": [["ret", "return", returned]]},
        "function": {"complete": True, "enter": None, "args": args, "effects": [], "ends": [{"kind": "return", "guard": 0, "values": [returned]}]},
        "body": {"no_poison_facts": [], "assumes": [], "entry_conditions": [], "opaque": [], "nodes": nodes}, "objects": [], "globals": [], "unaccounted": []})


def mixer(k=0x9E3779B1, turned=False, name="f"):
    """((x ^ x >> 15) * k) ^ y. `turned`: the same with its nodes in another order."""
    arg = [{"op": "arg", "w": 32, "x": i} for i in range(2)]
    c15, ck = {"op": "const", "w": 32, "v": "15"}, {"op": "const", "w": 32, "v": str(k)}
    op = lambda o, *a: {"op": o, "w": 32, "a": list(a)}  # noqa: E731
    if turned:
        nodes = [ck, arg[1], arg[0], c15, op("lshr", 3, 4), op("xor", 5, 3), op("mul", 6, 1), op("xor", 2, 7)]
    else:
        nodes = [*arg, c15, op("lshr", 1, 3), op("xor", 1, 4), ck, op("mul", 5, 6), op("xor", 7, 2)]
    return function(nodes, [32, 32], 8, name)


@functools.lru_cache(None)
def survey(split):
    """The loops of one of the dev splits as a Corpus, or None if it is not on this machine."""
    assert split in SPLITS
    files = sorted(glob.glob(str(SURVEYS / split / "*/out/contracts-*.jsonl")))
    return corpus.Corpus([corpus.look((split, f)) for f in files], ("loop",)) if files else None


def read(c, e):
    with open(e.file, "rb") as f:
        f.seek(e.at)
        one = schema.validate(json.loads(f.readline()))
    return one, census.read_nested(e.file, c.nested(e))


def some_loops(split, n, seed, wanted=lambda line: True, most=60000):
    """A fixed sample of n loops with less than so many bytes."""
    c = survey(split)
    if c is None:
        raise unittest.SkipTest(f"no survey of {split} in {SURVEYS}")
    rng, out = random.Random(seed), []
    for e in rng.sample(c.jobs, len(c.jobs)):
        if e.length <= most:
            with open(e.file, "rb") as f:
                f.seek(e.at)
                if wanted(f.read(e.length)):
                    out.append(e)
        if len(out) == n:
            break
    return c, out


FLOATS = tuple(f'"op":"{x}"'.encode() for x in ("fadd", "fmul", "fsub", "fdiv", "fcmp", "fma", "fmuladd", "sitofp", "uitofp", "sqrt"))


def with_floats(line):
    return any(x in line for x in FLOATS)


def kept_questions(n, most=1 << 30):
    """(name, text, answer of Bitwuzla, answer of Z3) of up to n questions in the shared cache of this user, which is only read."""
    if not SHARED.exists():
        raise unittest.SkipTest(f"no {SHARED}")
    db = sqlite3.connect(f"file:{SHARED}?mode=ro", uri=True, timeout=20)
    try:
        table = next(name for name, in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'") if "words" in [r[1] for r in db.execute(f"PRAGMA table_info({name})")])
        rows = db.execute(f"SELECT smt_sha, words, bz_res, z3_res FROM {table} WHERE words IS NOT NULL AND smt_len < ? ORDER BY key LIMIT ?", (most, n)).fetchall()
    finally:
        db.close()
    for sha, words, *answers in rows:
        try:
            text = zlib.decompress(words).decode()
        except (zlib.error, TypeError):
            continue
        if hashlib.sha256(text.encode()).hexdigest() == sha:  # as the cache does before it believes one
            yield sha, text, *answers


def verdicts(row):
    """Who proved what kind of claim, and how much that explains."""
    return sorted((p["by"], p["says"], str(p["what"].get("tier"))) for p in row["proofs"])


# -- floating point ---------------------------------------------------------------------------------------------

def both(build, exact=True, limit=20000):
    """What the solvers say about a question, without anything of this track in front of them."""
    out = []
    for solver in F.SOLVERS:
        e = solver(None, exact)
        out.append(e.ask(build(e), limit)[0])
    return tuple(out)


class Numbers(unittest.TestCase):
    """Each solver folds the constants by itself, so both have to find our result, bit for bit."""

    def operations(self, w):
        v, rng = fast_filter.VECTORS[w], random.Random(w)
        near = lambda: ONE[w] + rng.randrange(-3, 4)  # noqa: E731
        pairs = [(x, y) for x in v for y in v]
        threes = [(rng.choice(v), rng.choice(v), rng.choice(v)) for _ in range(150)] + [(near(), near(), near() | 1 << w - 1) for _ in range(50)]
        for op in ("fadd", "fsub", "fmul", "fdiv", "minnum", "maxnum", "minimum", "maximum"):
            yield op, w, w, pairs
        yield "fma", w, w, threes
        for op in ("sqrt", "ffloor", "fceil", "ftrunc", "fround", "froundeven"):
            yield op, w, w, [(x,) for x in v]
        for other in F.FORMAT:
            if other != w:
                yield "fpext" if other > w else "fptrunc", w, other, [(x,) for x in v]
        whole = [rng.getrandbits(rng.randrange(1, 65)) for _ in range(20)] + [0, 1, (1 << 64) - 1, 1 << 63, (1 << 63) - 1, (1 << 24) + 1, (1 << 53) + 1]
        for op in ("sitofp", "uitofp"):
            for n in (8, 32, 64):
                yield op, n, w, [(x & (1 << n) - 1,) for x in whole]
        for op in ("fptosi_sat", "fptoui_sat", "fptosi", "fptoui"):
            for n in (8, 32, 64):
                yield op, w, n, [(x,) for x in v]

    def one_format(self, w):
        seen, left_out = collections.Counter(), collections.Counter()
        constant = lambda e, w, v: e.formula(number(w, v))  # noqa: E731
        for op, w_in, w_out, rows in self.operations(w):
            right, wrong, one_of_two = [], None, []
            for a in rows:
                got = fast_filter.computed(op, w_out, w_in, a)
                if got is None:
                    left_out[op] += 1
                    continue
                seen[op] += 1
                f = (op, w_out, *(number(w_in, x) for x in a))
                if op in ("minnum", "maxnum") and sum(fast_filter.is_nan(x, w) for x in a) == 1:  # the encoders let it be a NaN as well, whatever kind of NaN went in
                    one_of_two.append(lambda e, f=f, got=got: e.no(e.differ(e.formula(f), 0, constant(e, w_out, got))))
                elif w_out in F.FORMAT and op not in ("fptosi_sat", "fptoui_sat", "fptosi", "fptoui") and fast_filter.is_nan(got, w_out):
                    right.append(lambda e, f=f: e.no(e.invariant(e.formula(("fadd", w_out, f, number(w_out, 0))), "not nan")))  # some NaN
                else:
                    right.append(lambda e, f=f, got=got: e.no(e.differ(e.formula(f), 0, constant(e, w_out, got))))
                    wrong = wrong or (lambda e, f=f, got=got: [e.no(e.differ(e.formula(f), 0, constant(e, w_out, got ^ 1)))])
            answer = both(lambda e: [e.any_of([e.no(t(e)) for t in right])])  # noqa: B023
            self.assertEqual(answer, ("unsat", "unsat"), f"{op} {w_in} -> {w_out}")
            if one_of_two:  # what we say must be possible, for all of them at once
                self.assertEqual(both(lambda e: [t(e) for t in one_of_two]), ("sat", "sat"), f"{op} {w_in} -> {w_out}")  # noqa: B023
            if wrong:
                self.assertEqual(both(wrong), ("unsat", "unsat"), f"{op} {w_in} -> {w_out}: one bit off, and nobody minds")
        return seen, left_out

    def test_16(self):
        seen, _ = self.one_format(16)
        self.assertGreater(sum(seen.values()), 4000)

    def test_32(self):
        seen, _ = self.one_format(32)
        self.assertGreater(sum(seen.values()), 4000)

    def test_64(self):
        seen, left_out = self.one_format(64)
        self.assertGreater(sum(seen.values()), 4000)
        self.assertLessEqual(set(left_out), {"minnum", "maxnum", "fptosi", "fptoui"})  # where there is more than one right answer

    def test_the_24(self):
        for w, v in fast_filter.VECTORS.items():
            f, inf, _, top = fast_filter.LAYOUT[w]
            self.assertEqual((len(v), len(set(v))), (24, 24))
            self.assertLessEqual({0, top, inf, top | inf, 1, inf - 1, 1 << f, (1 << f) - 1}, set(v))
            self.assertTrue(any(fast_filter.is_signaling(x, w) for x in v))
            self.assertGreater(len({x for x in v if fast_filter.is_nan(x, w)}), 2)


class Mutants(unittest.TestCase):
    def judged(self, left, right, assume=()):
        """(what check_equal says, how many solvers were asked)."""
        F.LOG.clear()
        try:
            F.check_equal(None, F.FloatEqual(left, right, assume))
            return "proved", len(F.LOG)
        except F.Refused as e:
            return str(e), len(F.LOG)

    def refused(self, left, right, assume=()):
        said, asked = self.judged(left, right, assume)
        self.assertIn("the formula is something else", said)
        self.assertEqual(asked, 0, "the rows should have seen it")
        with switched(EVIS_NO_FAST_FILTER="1"):  # and the solvers agree
            said, asked = self.judged(left, right, assume)
        self.assertIn("the formula is something else", said)
        self.assertGreater(asked, 0)

    def proved(self, left, right, assume=()):
        said, asked = self.judged(left, right, assume)
        self.assertEqual(said, "proved")
        self.assertGreaterEqual(asked, 2, "proved without a solver")

    def test_zeros(self):
        for w in F.FORMAT:
            x, zero, minus = X(w), number(w, 0), number(w, 1 << w - 1)
            self.refused(("fadd", w, x, zero), x, (is_number(x),))  # -0.0 + 0.0 is 0.0
            self.proved(("fadd", w, x, minus), x, (is_number(x),))
            self.proved(("fsub", w, x, zero), x, (is_number(x),))
            self.refused(("fsub", w, zero, x), ("fneg", w, x), (is_number(x),))
            self.refused(("fmul", w, x, zero), zero, (is_number(x),))

    def test_nans(self):
        for w in F.FORMAT:
            x = X(w)
            self.refused(("fadd", w, x, number(w, 1 << w - 1)), x)  # x keeps its payload, a sum does not have to
            self.refused(("fcmp", 1, "oeq", x, x), number(1, 1))
            self.refused(("fsub", w, x, x), number(w, 0), (is_number(x),))  # infinity
            self.proved(("fneg", w, ("fneg", w, x)), x)
            self.refused(("fabs", w, x), ("fneg", w, x))

    def test_subnormal_and_rounding(self):
        for w in F.FORMAT:
            half, two = ONE[w] - (1 << fast_filter.LAYOUT[w][0]), ONE[w] + (1 << fast_filter.LAYOUT[w][0])
            x, y = X(w), Y(w)
            self.refused(("fmul", w, ("fmul", w, x, number(w, half)), number(w, two)), x, (is_number(x),))
            self.refused(("fsub", w, ("fadd", w, x, y), y), x, (is_number(x), is_number(y)))
            self.proved(("fmul", w, x, number(w, two)), ("fadd", w, x, x), (is_number(x),))

    def test_bits_of_a_nan_that_somebody_looks_at(self):
        """A region that returns a sum: whoever called it sees the bits."""
        nodes = [{"op": "arg", "w": 32, "x": 0}, {"op": "const", "w": 32, "v": str(1 << 31)}, {"op": "fadd", "w": 32, "a": [1, 2], "fmf": []}, {"op": "xor", "w": 32, "a": [3, 2]}]
        c = function(nodes, [32], 4)
        self.assertTrue(blackboard.build_blackboard(c).fp.nan_payload_observed)
        for node, right in ((3, ("node", 1)), (4, ("xor", 32, ("node", 1), ("node", 2)))):  # right for all numbers, and not for a NaN
            F.LOG.clear()
            with self.assertRaises(F.Refused):
                F.check_identity(c, F.FloatIdentity(node, right))
            self.assertEqual(F.LOG, [])
            with switched(EVIS_NO_FAST_FILTER="1"), self.assertRaises(F.Refused):
                F.check_identity(c, F.FloatIdentity(node, right))
        F.check_identity(c, F.FloatIdentity(4, ("xor", 32, ("node", 3), ("node", 2))))

    def test_the_gate_as_a_whole(self):
        c = function([{"op": "arg", "w": 32, "x": 0}, {"op": "const", "w": 32, "v": "0"}, {"op": "fadd", "w": 32, "a": [1, 2], "fmf": []}, {"op": "fsub", "w": 32, "a": [1, 2], "fmf": []}], [32], 3)
        r = regions.RegionContract(c)
        self.assertFalse(F.verify_extra_claim(r, F.FloatIdentity(3, ("node", 1))).proved)
        self.assertFalse(F.verify_extra_claim(r, F.FloatIdentity(3, ("node", 4))).proved)
        self.assertTrue(F.verify_extra_claim(r, F.FloatIdentity(3, ("fadd", 32, ("node", 1), number(32, 0)))).proved)

    def test_one_input_of_many(self):
        """x < x + 1 is wrong for one number only, and so on. Each is a claim that arbitrary inputs do not refute."""
        for w in (8, 16, 32, 64, 128):
            b = verify._new_builder()
            x = b.sym("x", w)
            one, least = b.const(w, 1), b.const(w, 1 << w - 1)
            wrong = [b.ult(x, b.add(x, one)), b.slt(x, b.add(x, one)), b.inv(b.eq(x, least)), b.inv(b.eq(b.sub(b.const(w, 0), x), least))]
            if w != 64:  # there the last row has a number that looks like an address
                wrong.append(b.inv(b.eq(x, b.const(w, terms.mask(w) - 1))))
            for g in wrong:
                self.assertTrue(verify.falsified(b, [], g), w)
                self.assertFalse(verify.prove(b, [], g, verify.Stats()))
            right = b.inv(b.eq(x, b.add(x, one)))
            self.assertFalse(verify.falsified(b, [], right))
            self.assertTrue(verify.prove(b, [], right, verify.Stats()))
        bits = z3.BitVec("x", 32)
        for bad in (z3.Not(z3.ULT(bits, bits + 1)), z3.Not(bits < bits + 1), bits == 0x80000000):
            self.assertEqual(fast_reject.refute_batch([("q", bad)]).keys(), {"q"})
            self.assertEqual(x86.dual(x86.Printer().query(bad))["bitwuzla"], "sat")

    def test_rows_are_added_behind_the_others(self):
        rows = terms.first_rows()
        with switched(EVIS_NO_FAST_FILTER="1"):
            old = terms.first_rows()
        self.assertEqual((rows[:len(old)], len(rows) - len(old)), (old, 8))
        self.assertEqual([terms.boundary(k, 32) for k in range(8)], [0, 1, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, 0x55555555, 0xAAAAAAAA, 0xFFFFFFFE])


# -- real regions ------------------------------------------------------------------------------------------------

class Audit(unittest.TestCase):
    """A question that both solvers refute has no model. So none of the concrete inputs may be one."""

    def test_integers(self):
        asked, bad = collections.Counter(), []
        real_, edges = solvers.Session.refute, [r for r in terms.first_rows() if "boundary" in r]
        self.assertEqual(len(edges), 8)

        def refute(session, ts, exact, limit):  # the search has the old inputs only, so what the new ones say has had no part in what is asked
            r = real_(session, ts, exact, limit)
            asked[r] += 1
            if r != "unknown" and terms.Inputs(edges).where(ts):
                asked["seen by the new inputs, " + r] += 1
                if r == "unsat":
                    bad.append((ts, exact))
            return r
        for split, n in (("train", 20), ("val2", 10)):
            c, some = some_loops(split, n, 20261224, most=25000)
            with mock.patch.object(solvers.Session, "refute", refute), mock.patch.object(census, "BUDGET", 3), switched(EVIS_NO_FAST_FILTER="1"):
                for e in some:
                    census.discover_region(*read(c, e), None)
        self.assertEqual(bad, [])
        self.assertGreater(asked["unsat"], 25, asked)  # most of what a search asks is wrong, or the rewriter closes it. `test_what_both_solvers_once_said` has many more
        print(f"\n  integers: {asked['unsat']} questions that both solvers refuted, 0 of them called wrong; {asked['sat']} with a counterexample, the new inputs know {asked['seen by the new inputs, sat']}")

    def test_what_both_solvers_once_said(self):
        """Real questions from the shared cache, of machine code and of contracts, on the 16 inputs of fast_reject.py."""
        asked, started = collections.Counter(), time.perf_counter()
        for sha, words, bz, z3_ in kept_questions(4000, most=12000):
            if time.perf_counter() - started > 25:
                break
            c = z3.Context()
            try:
                bad = z3.And(*z3.parse_smt2_string(words, ctx=c))
            except z3.Z3Exception:
                asked["not read"] += 1
                continue
            row = fast_reject.FastEvaluator().refuted(bad)
            self.assertFalse(row is not None and "unsat" in (bz, z3_), sha)
            asked[bz, "refuted" if row is not None else "open"] += 1
        self.assertGreater(asked["unsat", "open"], 500, asked)
        print(f"\n  questions of the shared cache: {asked['unsat', 'open']} with unsat from both, 0 of them called wrong; of {asked['sat', 'open'] + asked['sat', 'refuted']} with sat the inputs know {asked['sat', 'refuted']}")

    def test_floats(self):
        asked, bad = collections.Counter(), []
        real_ = F.Check.open

        def open_(k, builds, exact, *more, **named):
            left = real_(k, builds, exact, *more, **named)
            with switched(EVIS_NO_FAST_FILTER="0"):
                rows = fast_filter.reader(k.c)
            for i, build in enumerate(builds):
                asked["open" if i in left else "closed"] += 1
                if rows and i not in left and fast_filter.refuted(rows, build):
                    bad.append((k.c and k.c["metadata"]["function"], i))
            return left
        for split, n in (("train", 12), ("val2", 6)):
            c, some = some_loops(split, n, 7, with_floats)
            with mock.patch.object(F.Check, "open", open_), mock.patch.object(census, "BUDGET", 3), switched(EVIS_NO_FAST_FILTER="1"):
                for e in some:
                    census.discover_region(*read(c, e), None)
        self.assertEqual(bad, [])
        self.assertGreater(asked["closed"], 50, asked)
        print(f"\n  floating point: {asked['closed']} questions that both solvers refuted, 0 of them called wrong; {asked['open']} stayed open")

    def test_the_same_proofs_with_and_without(self):
        c, some = some_loops("train", 8, 99, with_floats)
        rows = []
        for off in ("1", "0"):
            with switched(EVIS_NO_FAST_FILTER=off):
                rows.append([verdicts(census.discover_region(*read(c, e), None)) for e in some])
        self.assertEqual(*rows)
        self.assertTrue(any(rows[0]))

    def test_machine_code(self):
        """Random terms over words and arrays."""
        import test_evis_fast_solver as T
        seen = collections.Counter()
        for seed in range(200):
            term = T.random_terms(seed, arrays=seed % 3 > 0)
            row = fast_reject.FastEvaluator().refuted(term)
            said = x86.dual(x86.Printer().query(term))
            answers = said["bitwuzla"], said["z3"]
            self.assertIn(answers, x86.DEFINITE)
            self.assertFalse(row is not None and answers != ("sat", "sat"), seed)
            seen[answers[0], row is not None] += 1
        self.assertGreater(min(seen["unsat", False], seen["sat", True]), 30, seen)

    def test_operators_of_machine_code(self):
        """Every operator, on all 16 inputs, against Z3's own arithmetic."""
        two = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "and": lambda a, b: a & b, "or": lambda a, b: a | b, "xor": lambda a, b: a ^ b,
               "shl": lambda a, b: a << b, "lshr": z3.LShR, "ashr": lambda a, b: a >> b, "udiv": z3.UDiv, "urem": z3.URem, "ult": z3.ULT, "ule": z3.ULE, "ugt": z3.UGT, "uge": z3.UGE,
               "slt": lambda a, b: a < b, "sle": lambda a, b: a <= b, "sgt": lambda a, b: a > b, "sge": lambda a, b: a >= b, "eq": lambda a, b: a == b, "ne": lambda a, b: a != b,
               "neg": lambda a, b: -a, "not": lambda a, b: ~a, "concat": z3.Concat, "extract": lambda a, b: z3.Extract(a.size() - 2, 1, a), "zext": lambda a, b: z3.ZeroExt(5, a),
               "sext": lambda a, b: z3.SignExt(5, a), "ite": lambda a, b: z3.If(z3.ULT(a, b), a, b), "logic": lambda a, b: z3.And(z3.Or(a == 0, b != 1), z3.Not(z3.Xor(a < b, b == 3)), z3.Implies(a == b, a > 1))}
        for w in (4, 8, 32, 64, 128):
            a, b = z3.BitVecs("a b", w)
            va, vb = fast_reject.symbol("a", w), fast_reject.symbol("b", w)
            for name, f in two.items():
                got = fast_reject.FastEvaluator().values(f(a, b))
                for i, value in enumerate(got):
                    want = z3.simplify(z3.substitute(f(a, b), (a, z3.BitVecVal(va[i], w)), (b, z3.BitVecVal(vb[i], w))))
                    self.assertEqual(value, int(z3.is_true(want)) if z3.is_bool(want) else want.as_long(), (name, w, i))

    def test_what_has_no_value(self):
        x, f = z3.BitVec("x", 32), z3.Function("f", z3.BitVecSort(32), z3.BitVecSort(32))
        a, b = z3.Array("a", z3.BitVecSort(64), z3.BitVecSort(8)), z3.Array("b", z3.BitVecSort(64), z3.BitVecSort(8))
        number_ = z3.fpBVToFP(x, z3.Float32())
        for q in (f(x) == f(x), a == b, z3.fpLT(number_, number_), z3.And(f(x) == 1, x == x)):
            self.assertIsNone(fast_reject.FastEvaluator().refuted(q))
        self.assertIsNotNone(fast_reject.FastEvaluator().refuted(z3.Or(f(x) == 1, x == x)))  # true whatever f is
        i = z3.BitVec("i", 64)
        self.assertIsNone(fast_reject.FastEvaluator().refuted(z3.Select(z3.Store(a, i, z3.Select(b, i)), i) != z3.Select(b, i)))
        self.assertIsNotNone(fast_reject.FastEvaluator().refuted(z3.Select(z3.Store(a, i, 1), i + 1) != 1))

    def test_kernels_of_the_plugin(self):
        """The proofs of four kernels and of one that is wrong."""
        from pare_opt_x86 import proofs
        asked, real_ = [], x86.decide

        def decide(queries, **k):
            r = real_(queries, **k)
            asked.append((queries, r["proved"]))
            return r
        with mock.patch.object(x86, "decide", decide):
            rows = [proofs.one(("block", n)) for n in ("pare_hex_encode", "pare_adler4", "pare_crc32c", "pare_crc32c_byte")]
        self.assertTrue(all(r["proved"] for r in rows), rows)
        n = 0
        for queries, proved in asked:
            self.assertTrue(proved)
            self.assertEqual(fast_reject.refute_batch(queries), {})
            n += len(queries)
        self.assertGreater(n, 50)
        name, bad = asked[0][0][-1]  # what if a query is about something wrong? The rows see it, and nobody else is asked
        with mock.patch.object(x86, "_ask", side_effect=AssertionError("a solver was asked")):
            r = x86.decide([(name, z3.Or(bad, z3.BitVec("x", 8) == 0xFF))])
        self.assertEqual((r["proved"], r["failed"], r["missing"]), (False, {name: ("sat", "sat")}, []))


# -- copies ------------------------------------------------------------------------------------------------------

class Clones(unittest.TestCase):
    def counted(self, find):
        """What `find` gives, and how often the gate was asked and said yes."""
        calls, real_ = [], hacks.gate

        def gate(region, candidate):
            p = real_(region, candidate)
            calls.append((region.contract["metadata"]["module"], p.proved))
            return p
        with mock.patch.object(hacks, "gate", gate):
            return find(), calls

    def test_shapes(self):
        a, b, c = mixer(), mixer(turned=True, name="g"), mixer(k=0x9E3779B3, name="h")
        fa, fb, fc = (dedup.family(x) for x in (a, b, c))
        self.assertEqual((fa.key, fa.text), (fb.key, fb.text))
        self.assertNotEqual(fa.key, fc.key)
        self.assertEqual(dedup.rough(a), dedup.rough(b))
        self.assertIsNone(dedup.differs(b, {}, fb))
        for x in (b, c):  # with the numbering of another one, even of an equal one, same_region says what the difference is
            self.assertIsNotNone(dedup.differs(x, {}, fa))
        with self.assertRaises(ValueError):
            dedup.carried({}, fa, fc)
        self.assertEqual([dedup.rough(x) for x in ({}, [], {"kind": "loop", "body": {"nodes": [{}]}}, {"kind": 3})], [0] * 4)

    def test_another_region_is_never_taken_for_a_copy(self):
        """Even if the canonical text were wrong: with a forged one, the comparison sees it, and the region is searched like any other."""
        a, c = mixer(), mixer(k=0x9E3779B3, name="h")
        k, fa = dedup.Class(), dedup.family(a)
        first = k.discover(a, {})
        with mock.patch.object(dedup, "family", lambda *_: fa):
            row, how = k.discover(c, {})
        self.assertTrue(how.startswith("another region"), how)
        self.assertEqual(first[1], "searched")
        self.assertEqual(verdicts(row), verdicts(census.discover_region(c, {}, None)))

    def test_a_wrong_claim_is_not_carried_over(self):
        """What the first one left is changed. Then the gate refuses it for the copy, which is searched instead."""
        a, b = mixer(), mixer(turned=True, name="g")
        k = dedup.Class()
        k.discover(a, {})
        (key, (words, status, answer)), = k.first.known.items()
        text = json.dumps(answer)
        honest = verdicts(census.discover_region(b, {}, None))
        self.assertTrue(honest, "this test needs a region about which something is found")
        for old, new in (("2654435761", "2654435763"), ("15", "14")):
            if old in text:
                k.first.known[key] = words, status, json.loads(text.replace(old, new))
                (row, how), calls = self.counted(lambda: k.discover(b, {}))
                self.assertEqual(verdicts(row), honest)
                self.assertFalse(all(ok for _, ok in calls), how)

    def test_from_files_to_rows(self):
        """corpus.py to discover_class, on a file with two copies, a region that is nearly the same, and one more."""
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "contracts-1.jsonl"
            some = [mixer(name="a"), mixer(k=0x9E3779B3, name="near"), mixer(turned=True, name="b"), mixer(turned=True, name="c")]
            file.write_text("".join(json.dumps(c) + "\n" for c in some) + json.dumps({"schema": schema.SUMMARY}) + "\n")
            all_ = corpus.Corpus([corpus.look(("x", str(file)))], ("acyclic_function",))
            groups = all_.classes()
            names = sorted(sorted(e.function for e in g) for g in groups)
            self.assertIn(names, ([["a", "b", "c"], ["near"]], [["a", "b"], ["near"]], [["a", "c"], ["near"]]))  # b and c are equal word for word, and once in the corpus
            jobs = dedup.grouped(all_, [(e, all_.nested(e), ("x", e.key), None) for e in all_.jobs])
            dedup.STATS.clear()
            rows, calls = self.counted(lambda: {e.function: r for g in jobs for e, r in dedup.discover_class(g)})
            self.assertEqual(dedup.STATS["carried over"], len(all_.jobs) - 2)
            plain = {e.function: census.discover_region(*read(all_, e), None) for e in all_.jobs}
            self.assertEqual({k: verdicts(r) for k, r in rows.items()}, {k: verdicts(r) for k, r in plain.items()})
            for name, r in rows.items():  # nothing is in a row that has not been through the gate for this very region
                self.assertGreaterEqual(sum(ok for m, ok in calls if m == name), len(r["proofs"]), name)
            with switched(EVIS_MONOMORPH_DEDUP="0"):
                self.assertEqual(sorted(map(len, all_.classes())), [1] * len(all_.jobs))

    def test_real_copies(self):
        """Loops of Train that several crates or types share: the copies get the verdicts that a search would have given them, each from the gate."""
        c = survey("train")
        if c is None:
            self.skipTest("no survey of train")
        started = time.perf_counter()
        groups = c.classes()
        grouping = time.perf_counter() - started
        self.assertEqual(sum(map(len, groups)), len(c.jobs))
        several = sorted((g for g in groups if len(g) > 1), key=lambda g: g[0].length)
        some = random.Random(5).sample(several[:len(several) // 2], 12)
        took, lost, copies = [0.0, 0.0], [], 0
        for g in some:
            k = dedup.Class()
            for i, e in enumerate(g[:3]):
                one, below = read(c, e)
                t = time.perf_counter()
                (row, how), calls = self.counted(lambda: k.discover(one, below, None))  # noqa: B023
                took[0] += time.perf_counter() - t
                t = time.perf_counter()
                plain = census.discover_region(one, below, None)
                took[1] += time.perf_counter() - t
                if i:
                    self.assertEqual(how, "carried over")
                    self.assertGreaterEqual(sum(ok for _, ok in calls), len(row["proofs"]))
                    copies += 1
                self.assertEqual(census.verdict(row)[0], census.verdict(plain)[0])  # how much of the region is explained
                lost += [x[:2] for x in verdicts(plain) if x not in verdicts(row)]  # a plug-in may find a second claim for one copy and not for another
        self.assertLessEqual(len(lost), 2, lost)
        print(f"\n  copies: {len(c.jobs)} loops in {len(groups)} classes ({100 * (1 - len(groups) / len(c.jobs)):.1f}% need no search, grouped in {grouping:.1f} s); 12 classes with {copies} copies, second claims that only a search of the copy finds: {lost}: search {took[1]:.2f} s -> {took[0]:.2f} s ({took[1] / took[0]:.2f}x)")

    def test_rust_and_python_group_alike(self):
        import evis_accel
        c = survey("val2")
        lines = [json.dumps(x) for x in (mixer(), mixer(turned=True), {}, [1], {"kind": "loop"}, {"kind": 'a"b\n\\'})] + ["{", "null"]
        if c:
            lines += [x.decode() for x in dedup._lines(random.Random(3).sample(c.jobs, 150)).values()]
        ours = []
        for line in lines:
            try:
                ours.append(dedup.rough(json.loads(line)))
            except ValueError:
                ours.append(0)
        self.assertEqual(evis_accel.struct_hash_jsonl("\n".join(x.strip() for x in lines).encode()), ours)


# -- terms and formulas -------------------------------------------------------------------------------------------

class Notebook:
    """Writes terms as lists and reads them, as algebra.Phrases.spell and laws.Model.formula do."""

    def __init__(self, b):
        self.b, self.written, self.reads = b, 0, 0

    def spell(self, t, known):
        self.written += 1
        if t.id in known:
            return known[t.id]
        if t.op == "sym":
            return ["name", t.w, t.val]
        if t.op == "const":
            return ["const", t.w, t.val]
        return [{"lin": "add", "mul": "mul", "and": "and", "udiv": "udiv"}[t.op], t.w, *[self.spell(x, known) for x in t.args]]

    def formula(self, x):
        self.reads += 1
        if x[0] == "name":
            return self.b.sym(x[2], x[1])
        if x[0] == "const":
            return self.b.const(x[1], x[2])
        if x[0] == "twice":  # makes a list of its own and drops it, so that its id is free again
            return self.formula(["add", x[1], x[2], x[2]])
        return self.b.apply(x[0], x[1], [self.formula(y) for y in x[2:]])


class Sharing(Notebook):
    spell = terms.spelled_once(Notebook.spell)
    formula = terms.read_once(Notebook.formula)


class Formulas(unittest.TestCase):
    def test_a_builder_makes_the_same_again(self):
        """verify.Paid remembers what it was asked for, and says what Builder says."""
        rng, n = random.Random(4), 0
        for w in (1, 8, 32, 64):
            b, plain = verify.Paid(), terms.Builder()
            for op, kinds in schema.OPS.items():
                for _ in range(6):
                    if op in ("freeze", "zext", "sext", "trunc", "ite", "crc32c", "bswap", "gep"):
                        continue
                    pick = [rng.choice(("x", "y", "x", rng.getrandbits(w))) for _ in kinds]
                    flags = ("disjoint",) if op == "or" and rng.random() < 0.5 else ()
                    to = lambda b: [b.sym(p, w) if isinstance(p, str) else b.const(w, p) for p in pick]  # noqa: B023, E731
                    out = 1 if op.endswith("_ov") or op in ("eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge") else w
                    try:
                        want = terms.Builder.apply(plain, op, out, to(plain), flags)
                    except ZeroDivisionError:
                        continue
                    got = b.apply(op, out, to(b), flags)
                    self.assertIs(b.apply(op, out, to(b), flags), got)
                    rows = [{"*": j, "x": rng.getrandbits(w), "y": rng.getrandbits(w)} for j in range(8)]
                    self.assertEqual(terms.Inputs(rows).column(got), terms.Inputs(rows).column(want), (op, w, pick, flags))
                    n += 1
            self.assertIs(b.const(w, 1), b.const(w, 1))
            self.assertEqual(b.const(w, -1).val, terms.mask(w))
        self.assertGreater(n, 500)

    def test_a_term_that_is_a_large_tree(self):
        for deep, kind in ((9, Notebook), (9, Sharing), (200, Sharing)):
            b = terms.Builder()
            t, y, start = b.sym("x", 64), b.sym("y", 64), time.perf_counter()
            for i in range(deep):
                t = b.mul(b.and_(t, y), b._raw("udiv", 64, [t, b.sym(f"z{i}", 64)]))
            n = kind(b)
            x = n.spell(t, {})
            self.assertIs(n.formula(x), t)
            if deep == 9:
                self.assertEqual(x, Notebook(b).spell(t, {}))
            if kind is Sharing:
                self.assertLess(max(n.written, n.reads), 10 * deep)
                self.assertLess(time.perf_counter() - start, 5)
            else:
                self.assertGreater(min(n.written, n.reads), 2 ** deep)

    def test_known_parts_and_lists_that_are_dropped(self):
        b = terms.Builder()
        x, y = b.sym("x", 32), b.sym("y", 32)
        t = b.mul(b.mul(x, y), b._raw("udiv", 32, [b.mul(x, y), y]))
        n, m = Sharing(b), Notebook(b)
        for known in ({}, {b.mul(x, y).id: ["name", 32, "p"]}, {y.id: ["const", 32, 7]}, {t.id: ["name", 32, "all"]}):
            self.assertEqual(n.spell(t, known), m.spell(t, known))
        some = ["add", 32] + [["twice", 32, ["mul", 32, ["name", 32, "x"], ["const", 32, k]]] for k in range(2)]
        for k in range(2, 60):  # each of these reads lists that live for a moment only
            some = ["add", 32, some, ["twice", 32, ["mul", 32, ["name", 32, "x"], ["const", 32, k]]]]
        self.assertIs(n.formula(some), m.formula(some))
        for _ in range(2):  # and a call that fails leaves nothing behind
            with self.assertRaises(KeyError):
                n.formula(["add", 32, {}, {}])
            self.assertIs(n.formula(some), m.formula(some))

    def test_real_claims_with_the_hooks(self):
        """What the report proposes for laws.py, algebra.py and varlen.py: the same rows for the same loops, word for word."""
        from pare_contract import algebra, laws, varlen
        c, some = some_loops("train", 25, 11, lambda line: line.count(b'"kind":"load"') > 1, most=30000)
        rows = []
        for hooks in (False, True):
            with contextlib.ExitStack() as all_:
                for owner, name, how in ((laws.Model, "formula", terms.read_once), (varlen.Coded, "formula", terms.read_once), (algebra.Phrases, "spell", terms.spelled_once), (varlen.Scout, "spell", terms.spelled_once)):
                    if hooks and not hasattr(owner.__dict__[name], "__wrapped__"):  # nothing to do once they are in the files
                        all_.enter_context(mock.patch.object(owner, name, how(owner.__dict__[name])))
                with mock.patch.object(census, "BUDGET", 2):
                    rows.append([json.dumps([(p["by"], p["says"], p["claim"]) for p in census.discover_region(*read(c, e), None)["proofs"]], sort_keys=True) for e in some])
        self.assertEqual(*rows)
        self.assertGreater(sum(x != "[]" for x in rows[0]), 10)


# -- the library -------------------------------------------------------------------------------------------------

class Texts(unittest.TestCase):
    def reference(self, text):
        try:
            words = canon_smt2.in_python(text)
        except canon_smt2.NotCanonical:
            return None
        return words, hashlib.sha256(words).hexdigest(), hashlib.blake2b(words, digest_size=32).hexdigest()

    def test_real_questions(self):
        """At least 500 of those that the shared cache holds, as they are and with comments, blanks and line breaks put in."""
        import evis_accel
        rng, n, sizes = random.Random(1), 0, 0
        for _, text, _, _ in kept_questions(1500):
            loose = text.replace(") (", ")\n  ( ").replace("(assert", "; said ( \" |\n(assert", 1) if rng.random() < 0.5 else text.replace(" ", " \t\n", 40)
            for t in (text, loose):
                self.assertEqual(evis_accel.canon_smt2_hash(t), self.reference(t))
            n, sizes = n + 1, sizes + len(text)
        self.assertGreater(n, 500)
        print(f"\n  {n} real questions, {sizes / 1e6:.1f} MB, twice each: the same bytes, SHA-256 and BLAKE2b")

    def test_what_is_turned_down(self):
        import evis_accel
        rng = random.Random(2)
        some = ['(a "b', "(a |b", "a\0b", "; x\r\n(a)", "; é\n(a)", "", "  ", "(", ")", '("; no" |; no| ; yes\n b)', "(a\x0bb)", "é", "(\t( a )\r\n)"]
        some += ["".join(rng.choice('() \t\n;"|ab\r\x01é') for _ in range(rng.randrange(30))) for _ in range(5000)]
        some += ["(x)" * k + " " * (k % 7) for k in range(200)]
        for t in some:
            self.assertEqual(evis_accel.canon_smt2_hash(t), self.reference(t), repr(t[:80]))

    def test_without_the_library(self):
        """The same answers from Python alone."""
        text = "(set-logic QF_BV)\n; a comment\n" + "(assert  ( = #b1   #b1 ))\n" * 30
        want = self.reference(text)
        self.assertEqual(canon_smt2.canonical_and_hashes(text), want)
        try:
            for env in ({"EVIS_NO_ACCEL": "1"}, {"EVIS_ACCEL_OUT": "/nowhere/x.so"}):
                with switched(**env):
                    canon_smt2._library.cache_clear()
                    self.assertIsNone(canon_smt2._library())
                    self.assertEqual(canon_smt2.canonical_and_hashes(text), want)
                    self.assertEqual(canon_smt2.canonical_smt2(text), want[0])
        finally:
            canon_smt2._library.cache_clear()
        lines = b"\n".join(json.dumps(c).encode() for c in (mixer(), mixer(3)))
        with switched(EVIS_NO_ACCEL="1"):
            slow = dedup.rough_lines(lines)
        self.assertEqual(slow, dedup.rough_lines(lines))


class Batch(unittest.TestCase):
    def test_many_questions_in_one_call(self):
        import evis_accel
        import test_evis_accel as A
        seen = collections.Counter()
        for seed in range(12):
            b, rng = terms.Builder(), random.Random(seed)
            bits = [t for t in A.grow(b, rng, 400) if t.w == 1]
            pairs = [([rng.choice(bits) for _ in range(rng.randrange(4))], rng.choice(bits)) for _ in range(150)]
            want = [verify.falsified(b, *p) for p in pairs]
            self.assertEqual(fast_filter.bv_falsified_batch(b, pairs), want)
            self.assertEqual(evis_accel.falsified_batch(b, pairs), want)
            seen.update(want)
        self.assertGreater(min(seen[True], seen[False]), 100, seen)
        self.assertEqual(evis_accel.falsified_batch(terms.Builder(), []), [])


# -- solvers -----------------------------------------------------------------------------------------------------

def asked_for(n, *names):
    return "(set-logic QF_AUFBV)\n" + "".join(f"(declare-const {x} (_ BitVec {n}))\n" for x in names)


def spread(n):
    return asked_for(n, "x", "y", "z") + f"(assert (not (= (bvmul x (bvxor y z)) (bvsub (bvadd (bvmul x y) (bvmul z x)) (bvshl (bvmul x (bvand z y)) (_ bv1 {n}))))))\n(check-sat)\n"


def divided(n, wrong=False):
    return asked_for(n, "x", "y") + f"(assert (not (= y (_ bv{int(wrong)} {n}))))\n(assert (not (= (bvadd (bvmul (bvudiv x y) y) (bvurem x y)) {'y' if wrong else 'x'})))\n(check-sat)\n"


class Pool(unittest.TestCase):
    def test_texts(self):
        """The same answers and the same counted cost as one after the other."""
        for text, want in ((spread(5), "unsat"), (divided(7), "unsat"), (divided(8, True), "sat"), (asked_for(8, "x") + "(assert (= x x))\n(check-sat)\n", "sat")):
            rows = []
            for serial in ("1", "0"):
                with switched(EVIS_SOLVER_SERIAL=serial):
                    ms = solvers.CLOCK.ms
                    rows.append((solvers.refute(text, 20000), round(solvers.CLOCK.ms - ms, 6)))
            self.assertEqual(rows[0], rows[1])
            self.assertEqual(rows[0][0], want)

    def test_floats(self):
        """Claims that need real rounding, with both ways to ask and with both clocks."""
        w = 32
        x, two, half = X(w), number(w, 0x40000000), number(w, 0x3F000000)
        some = [(("fdiv", w, x, two), ("fmul", w, x, half)), (("ftrunc", w, ("ffloor", w, x)), ("ffloor", w, x)), (("fmul", w, x, number(w, ONE[w])), x), (("fadd", w, x, x), ("fmul", w, x, half))]
        got = collections.defaultdict(set)
        for counted in (False, True):
            for serial in ("1", "0"):
                with switched(EVIS_SOLVER_SERIAL=serial, EVIS_NO_FAST_FILTER="1"), mock.patch.dict(vars(F), solvers.COUNTED if counted else {"bitwuzla": bitwuzla, "z3": z3}):
                    for i, (a, b) in enumerate(some):
                        ms = solvers.CLOCK.ms
                        try:
                            k, _, _ = F.check_equal(None, F.FloatEqual(a, b, (is_number(x),)))
                            r = "proved", str(k.trust(None))
                        except F.Refused as e:
                            r = str(e)
                        got[i].add(r)
                        self.assertEqual(solvers.CLOCK.ms > ms, counted)
        self.assertEqual({i: len(v) for i, v in got.items()}, dict.fromkeys(range(4), 1), got)
        self.assertEqual([next(iter(got[i]))[0] == "proved" for i in range(4)], [True, True, True, False])

    def test_the_logic_knows_unknown_functions(self):
        """QF_FPBV has none by its name, and questions about code have some."""
        c = z3.Context()
        s, x, y = z3.BitVecSort(32, c), z3.BitVec("x", 32, c), z3.BitVec("y", 32, c)
        f, real_ = z3.Function("f", s, s, s), lambda t: z3.fpBVToFP(t, z3.Float32(c), c)  # without the last c, z3 mixes two contexts and crashes later
        less = z3.fpLT(real_(x), real_(y), c)
        for facts, want in (([x == y, f(x, y) != f(y, x)], "unsat"), ([f(x, y) != f(y, x)], "sat"), ([less, z3.fpLT(real_(y), real_(x), c), f(x, x) == y], "unsat"), ([less, f(x, y) == f(y, x)], "sat")):
            solver = z3.SolverFor(F.LOGIC, ctx=c)
            solver.add(*facts)
            self.assertEqual(str(solver.check()), want)

    def test_runner(self):
        run = solver_pool.DualRunner().run
        here, there = [], []

        def second(answer, wait=0.0):
            def go(started):
                there.append(threading.get_ident())
                started()
                time.sleep(wait)
                return answer, 7
            return go
        self.assertEqual(run(lambda: (here.append(threading.get_ident()), ("unsat", 1))[1], second("unsat")), (("unsat", 1), ("unsat", 7)))
        self.assertNotEqual(here, there)
        self.assertEqual(run(lambda: ("unsat", 1), second("unknown")), (("unsat", 1), ("unknown", 7)))
        for a, b in (("unsat", "sat"), ("sat", "unsat")):
            with self.assertRaises(solver_pool.Disagreement):
                run(lambda: (time.sleep(0.05), (a, 1))[1], second(b))  # noqa: B023
        ended = threading.Event()

        def endless(started):
            started()
            ended.wait(20)
            return "unknown", 0
        t = time.perf_counter()
        self.assertEqual(run(lambda: ("sat", 1), endless, ended.set), (("sat", 1), None))  # nobody waits for the other one then
        ended.clear()
        with self.assertRaises(TimeoutError):
            run(mock.Mock(side_effect=TimeoutError), endless, ended.set)
        self.assertLess(time.perf_counter() - t, 5)
        with self.assertRaises(ZeroDivisionError):
            run(lambda: ("unsat", 1), lambda started: 1 // 0)
        self.assertEqual(threading.active_count(), 1)

    def test_a_disagreement_is_loud_and_not_kept(self):
        text = divided(6)
        with own_cache():
            for lie in ("sat", "unknown"):
                with mock.patch.object(solvers, "_measured", lambda *a, started=lambda: None, **k: (started(), (lie, 1.0, False))[1]), mock.patch.object(solvers, "_untouched", lambda: True):  # noqa: B023
                    if lie == "sat":
                        with self.assertRaises(RuntimeError):
                            solvers.refute(text, 5000)
                    else:
                        self.assertEqual(solvers.refute(text, 5000), "unknown")
            self.assertEqual(smt_cache.lookup_many([text], solvers.MODE, solvers._how()), {})
            self.assertEqual(solvers.refute(text, 5000), "unsat")
            self.assertEqual(len(smt_cache.lookup_many([text], solvers.MODE, solvers._how())), 1)

    def test_floats_are_kept(self):
        """The second time nobody is asked. An answer that was `unknown`, or no `unsat`, is not there."""
        w, x = 32, X(32)
        right = F.FloatEqual(("fmul", w, x, number(w, ONE[w])), x, (is_number(x),))
        kinds = lambda: collections.Counter((k, r) for _, k, r, _ in F.LOG)  # noqa: E731
        with own_cache():
            for i in range(2):
                F.LOG.clear()
                F.check_equal(None, right)
                self.assertEqual(kinds()["exact", "unsat"], 0 if i else 2)
            F.LOG.clear()
            hard = ("fdiv", 64, ("fdiv", 64, X(64), number(64, ONE[64] + (1 << 52))), number(64, ONE[64] + (1 << 52))), ("fdiv", 64, X(64), number(64, ONE[64] + (2 << 52)))
            before = smt_cache.stats().stored
            with mock.patch.object(F, "EXACT_MS", 40), mock.patch.dict(vars(F), solvers.COUNTED), self.assertRaises(F.Refused):
                F.check_equal(None, F.FloatEqual(*hard, (is_number(X(64)),)))
            self.assertIn("unknown", {r for _, k, r, _ in F.LOG if k == "exact"})
            self.assertEqual(smt_cache.stats().stored, before)

    def test_two_unknowns_with_one_name_are_not_kept(self):
        tm = bitwuzla.TermManager()
        s = bitwuzla.Bitwuzla(tm, bitwuzla.Options())
        a, b = (tm.mk_const(tm.mk_bv_sort(8), "x") for _ in range(2))
        s.assert_formula(tm.mk_term(bitwuzla.Kind.DISTINCT, [a, b]))
        self.assertIsNone(F._spelled(s, z3.Solver()))
        for names, kept in ((("x", "x"), False), (("x", "y"), True), (("x", "?x1"), False)):
            s, t = bitwuzla.Bitwuzla(tm, bitwuzla.Options()), z3.Solver()
            s.assert_formula(tm.mk_term(bitwuzla.Kind.DISTINCT, [tm.mk_const(tm.mk_bv_sort(8), "p"), tm.mk_const(tm.mk_bv_sort(8), "q")]))
            t.add(z3.BitVec(names[0], 8) == 1, z3.BitVec(names[1], 16) == 2)  # to Z3, one name with two widths is two unknowns
            self.assertEqual(F._spelled(s, t) is not None, kept, names)

    def test_a_solver_that_is_kept(self):
        """The same answers as from a new one for each question, on a few hundred about shared terms."""
        import test_evis_accel as A
        n, rows = 0, []
        for keep in (False, True):
            got = []
            with mock.patch.object(solvers, "KEEP_Z3", keep):
                for seed in range(6):
                    b, rng = verify._new_builder(), random.Random(seed)
                    bits = [t for t in A.grow(b, rng, 150) if t.w == 1 and t.op != "const" and not any(t.uses(x) for x in ("select", "lut", "mul", "udiv", "urem", "sdiv", "srem"))]
                    for _ in range(25):
                        got.append(verify.session(b).refute([rng.choice(bits) for _ in range(rng.randrange(1, 4))], False, 1000) if len(bits) > 3 else None)
            rows.append(got)
        n = sum(x is not None for x in rows[0])
        self.assertFalse([p for p in zip(*rows) if set(p) == {"sat", "unsat"}])
        self.assertLess(sum(a != b for a, b in zip(*rows)), 0.05 * n)  # one that is close to its limit can have an answer here and none there
        self.assertGreater(n, 60)


class Printer(unittest.TestCase):
    def test_the_text_depends_on_the_query_alone(self):
        import test_evis_fast_solver as T
        some = [T.random_terms(seed, arrays=seed % 2 == 0) for seed in range(25)]
        shared = x86.Printer()
        for t in some[::-1] + some:
            alone = x86.Printer().query(t)
            self.assertEqual(shared.query(t), alone)
            names = [line.split(" ", 2)[1] for line in alone.splitlines() if line.startswith("(define-fun")]
            self.assertEqual(names, [f"t{i}" for i in range(len(names))])

    def test_a_symbol_that_is_called_like_a_definition(self):
        a, b = z3.BitVecs("t0 t1", 8)
        for bad in (a + b != b + a, a + b == b):
            text = x86.Printer().query(bad)
            names = [line.split(" ", 2)[1].strip("|") for line in text.splitlines() if line.startswith(("(define-fun", "(declare-"))]
            self.assertEqual(len(names), len(set(names)))
            said = x86.dual(text)
            self.assertEqual((said["bitwuzla"], said["z3"]), ("unsat", "unsat") if "distinct" in text or bad.decl().kind() == z3.Z3_OP_DISTINCT else ("sat", "sat"))


class Keys(unittest.TestCase):
    def test_what_has_a_say(self):
        for f in ("evis_contract/fp_lemmas.py", "evis_contract/blackboard.py", "evis_contract/router.py", "evis_contract/summaries.py", "pare_alive2/noundef_gate.py", "evis_accel/src/canon_and_smt.rs",
                  "evis_accel/src/lib.rs", "evis_cache/canon_smt2.py"):
            self.assertIn((ROOT / "tools" / f).resolve(), proof_cache.OUTSIDE)
        for f in ("fast_filter.py", "monomorph_dedup.py", "solver_pool.py"):
            self.assertIn(Path(proof_cache.__file__).parent / f, proof_cache._SOURCES)

    def test_an_edit_of_the_filter_makes_a_float_proof_again(self):
        file = Path(proof_cache.__file__).parent / "fast_filter.py"
        clear = lambda: [x.cache_clear() for x in (proof_cache.outside, proof_cache._everything, proof_cache._code)]  # noqa: E731
        before = proof_cache.checker()
        try:
            with mock.patch.dict(proof_cache._SOURCES, {file: (proof_cache._SOURCES[file][0], proof_cache._SOURCES[file][1] + b"\nVECTORS = {}\n")}):
                clear()
                self.assertNotEqual(proof_cache.checker(), before)
        finally:
            clear()
        self.assertEqual(proof_cache.checker(), before)


if __name__ == "__main__":
    unittest.main()
