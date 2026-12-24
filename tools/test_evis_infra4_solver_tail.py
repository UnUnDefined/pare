#!/usr/bin/env python3
"""Tests of the last hooks of Wave G Track 0a, of what ends the long tail of `unknown`, and of undefined values in `equivalent` and `replaces`.

    pare_slot.py --slots 2 -- python3 -B tools/test_evis_infra4_solver_tail.py [-v] [Class ...]

    Shared      laws.Model.formula computes a list once, however often it is a part of others, and gives the terms it gave before
    Copies      census.discover_all searches regions that are the same apart from names once: the same verdicts as with a search for each, in waves, with the
                summaries of what each one runs, and nobody's limits are changed
    Tail        a Bitwuzla that is kept is replaced after so many `unknown`: at the same question every time, no answer is wrong, no claim is lost. And why the
                last question of a proof keeps its time
    Undefined   T4-P0-3: a choice for an undefined value holds for the whole region, facts included, and has to be one that the facts allow

The regions are those of the surveys of dev84 (Val, Val-2) of this user, in their newest version. Without them their tests are skipped, and that is said.
"""
import collections
import contextlib
import ctypes
import functools
import glob
import io
import json
import multiprocessing
import os
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # a crash is not dumped, which can stall WSL
os.environ["EVIS_NO_PROOF_CACHE"] = "1"  # the solvers have to be asked
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from pare_contract import census, corpus, hacks, laws, monomorph_dedup as dedup, proof_cache, schema, solvers, terms, verify  # noqa: E402

SURVEYS = Path.home() / ".cache/evis-dev84-cache/surveys"
SPLITS = "train", "val", "val2"  # by name: there are others that nobody may look at


# -- contracts ---------------------------------------------------------------------------------------------------

def function(nodes, returned, args=(), assumes=(), flags=(), panics=None, globals_=(), stores=None, name="f"):
    """A complete contract of a function without loops. Node 0 is true, `nodes` come after it. `args`: widths, 0 for a pointer. `flags`: nodes that are not
    poison. `panics`: the condition under which it panics and does not return. `stores`: the nodes of an address and of the four bytes that are written there."""
    nodes = [{"op": "const", "w": 1, "v": "1"}, *nodes]
    args = [{"w": w or 64, "ptr": not w, "dereferenceable": 0, "dereferenceable_or_null": 0, "can_be_freed": False, "align": 1, "noalias": False, "nonnull": False,
             "readonly": False, "writeonly": False, "noundef": True} for w in args]
    effects = [] if stores is None else [{"kind": "store", "ord": 0, "block": 0, "inst": 1, "guard": 0, "volatile": False, "atomic": False, "per_iteration_noalias_metadata": False,
                                          "addr": stores[0], "value": stores[1], "bytes": 4, "align": 1, "object": -1, "object_offset": None, "global": -1}]
    guard, exits, ends = 0, [], []
    if panics is not None:
        nodes.append({"op": "xor", "w": 1, "a": [0, panics]})
        guard = len(nodes) - 1
        exits.append({"from_block": 0, "to_block": None, "target_kind": "noreturn_panic", "noreturn_callee": "panic", "cond": panics, "ord": 11, "effects_before": [], "values": [], "effects_on_the_way": False})
        ends.append({"kind": "noreturn_panic", "guard": panics, "values": []})
    exits.insert(0, {"from_block": 0, "to_block": None, "target_kind": "return", "cond": guard, "ord": 10, "effects_before": list(range(len(effects))), "values": returned})
    ends.insert(0, {"kind": "return", "guard": guard, "values": returned})
    return schema.validate({
        "schema": schema.REGION, "kind": "acyclic_function", "contract_complete": True, "region_mode": "full", "has_fallback_exit": False,
        "metadata": {"module": name, "function": name, "demangled": name, "region_id": f"{name}#fn", "hook": "optimizer_early", "opt_level": "3", "optsize": False, "header": "#0", "header_block": 0,
                     "blocks": 1, "instructions": 1 + len(effects), "inlined_inner_loops": [], "inlined_calls": [], "has_undef": any(n["op"] == "undef" for n in nodes),
                     "undef_decides": any(n["op"] == "undef" for n in nodes) and (panics is not None or stores is not None), "has_float": False, "locs": []},
        "args": args, "effects": effects, "exits": exits, "returns": [0],
        "footprint": {"ranges": [{"kind": "opaque_addr", "is_affine": False, "extent_proved": False} for _ in effects],
                      "dependences": [{"store_object": -1, "other_object": -1, "relation": "may_alias", "obligation": "prove_disjoint_or_keep_order", "per_iter_noalias_ignored": False, "stores": [0], "others": [0]} for _ in effects]},
        "accounting": {"instructions": 1 + len(effects), "roles": [["ret", "return", *returned], *(["store", "store", e["value"]] for e in effects)]},
        "function": {"complete": True, "enter": None, "args": args, "effects": [], "ends": ends},
        "body": {"no_poison_facts": [[n, 0] for n in flags], "assumes": [[n, 0] for n in assumes], "entry_conditions": [], "opaque": [], "nodes": nodes},
        "objects": [], "globals": list(globals_), "unaccounted": []})


def op(name, w, *a, **more):
    return {"op": name, "w": w, "a": list(a), **more}


def const(v, w=32):
    return {"op": "const", "w": w, "v": str(v)}


def arg(i, w=32):
    return {"op": "arg", "w": w, "x": i}


def undef(i=0, w=32):
    return {"op": "undef", "w": w, "x": i}


def mixer(k=0x9E3779B1, name="f", turned=False):
    """((x ^ x >> 15) * k) ^ y. `turned`: the same with its nodes in another order."""
    if turned:
        nodes = [const(k), arg(1), arg(0), const(15), op("lshr", 32, 3, 4), op("xor", 32, 5, 3), op("mul", 32, 6, 1), op("xor", 32, 2, 7)]
    else:
        nodes = [arg(0), arg(1), const(15), op("lshr", 32, 1, 3), op("xor", 32, 1, 4), const(k), op("mul", 32, 5, 6), op("xor", 32, 7, 2)]
    return function(nodes, [8], [32, 32], name=name)


# -- real regions -------------------------------------------------------------------------------------------------

def files(split):
    """The contracts of one of the dev splits, as the newest plugin wrote them."""
    assert split in SPLITS
    versions = [d for d in (SURVEYS / split).iterdir() if (d / "out").is_dir()] if (SURVEYS / split).is_dir() else []
    if not versions:
        raise unittest.SkipTest(f"no survey of {split} in {SURVEYS}")
    return sorted(glob.glob(str(max(versions, key=lambda d: d.stat().st_mtime) / "out/contracts-*.jsonl")))


def region_of(split, function_, region):
    """A region of a survey and all it runs, by a part of its function's name and the end of its id."""
    for f in files(split):
        if function_.encode() in Path(f).read_bytes():
            c = corpus.Corpus([corpus.look((split, f))], ("loop",))
            for e in c.jobs:
                if function_ in e.function and e.region.endswith(region):
                    return census.read_one(e), census.read_nested(e.file, c.nested(e))
    raise unittest.SkipTest(f"{function_} is not in the survey of {split}")


@functools.cache
def small_corpus(split="val", most=1 << 20, enough=24 << 20):
    """Some files of a survey, none of them large, with every kind of region."""
    rng, out, size = random.Random(7), [], 0
    some = files(split)
    for f in rng.sample(some, len(some)):
        n = os.path.getsize(f)
        if n <= most and size < enough:
            size += n
            out.append(corpus.look((split, f)))
    return corpus.Corpus(out, census.KINDS)


def verdicts(row):
    return census.verdict(row), row["sound"], row["kind"], len(row["errors"])


def claimed(row):
    """What is claimed, word for word."""
    return sorted((p["by"], p["says"], json.dumps(p["claim"], sort_keys=True)) for p in row["proofs"])


class NoCache:
    """In place of a proof cache: every region is a new one."""

    def get(self, *question):
        return None

    def put(self, *_):
        pass


# -- laws.py ------------------------------------------------------------------------------------------------------

class Plain(laws.Model):
    """As it was: a list that is a part of several others is read for each of them."""

    def formula(self, x):
        self._reading = None  # what was read is forgotten
        return super().formula(x)


class Shared(unittest.TestCase):
    def test_a_list_that_is_part_of_many(self):
        """Seventy steps, each of which uses the one before twice. Written out that is 2^70 lists."""
        with verify.one_builder() as b:
            m = laws.Model(mixer())
            x, want, start = ["node", 1], m.value(1), time.perf_counter()
            for i in range(70):
                x = ["add", 32, ["mul", 32, x, ["node", 2]], ["xor", 32, x, ["const", 32, 2 * i + 1]]]
                want = b.apply("add", 32, [b.apply("mul", 32, [want, m.value(2)]), b.apply("xor", 32, [want, b.const(32, 2 * i + 1)])])
            self.assertIs(m.formula(x), want)
            self.assertLess(time.perf_counter() - start, 5)
            self.assertIsNone(m._reading)

    def test_it_reads_each_list_once(self):
        """A list with several parts is computed once in one call, and again in the next. Under the decorator of the other readers it is the same."""
        class Decorated(laws.Model):
            formula = terms.read_once(lambda self, x: super(Decorated, self).formula(x))
        with verify.one_builder() as b:
            for m in (laws.Model(mixer()), Decorated(mixer())):
                shared = ["mul", 32, ["node", 1], ["node", 2]]
                x = ["add", 32, ["xor", 32, shared, ["const", 32, 1]], ["bits", 32, 0, shared]]
                with mock.patch.object(b, "apply", wraps=b.apply) as apply:
                    t = m.formula(x)
                    self.assertEqual(collections.Counter(c.args[0] for c in apply.call_args_list), {"mul": 1, "xor": 1, "add": 1})
                    self.assertIs(m.formula(x), t)
                    self.assertEqual(apply.call_count, 6)

    def test_the_same_terms_as_before(self):
        """Random formulas in which parts are shared, with every special operator."""
        rng = random.Random(3)
        with verify.one_builder():
            m, plain = laws.Model(mixer()), Plain(mixer())
            for _ in range(150):
                pool = [["node", rng.randrange(1, 9)] for _ in range(3)] + [["const", 32, rng.getrandbits(32)]]
                for _ in range(9):
                    x, y = rng.choice(pool), rng.choice(pool)
                    byte = ["bits", 8, rng.randrange(24), x]
                    pool.append(rng.choice((["add", 32, x, y], ["xor", 32, x, y], ["mul", 32, x, y], ["concat", 32, ["bits", 16, 0, x], ["bits", 16, 16, y]],
                                            ["zext", 32, ["table", 8, [(7 * i + 1) & 255 for i in range(256)], byte]], ["matrix", 32, [1 << (5 * j % 32) for j in range(8)], byte])))
                self.assertIs(m.formula(pool[-1]), plain.formula(pool[-1]))

    def test_what_is_refused(self):
        """The same reasons, and nothing of a formula that failed is left for the next one."""
        with verify.one_builder():
            m, plain = laws.Model(mixer()), Plain(mixer())
            good = ["add", 32, ["node", 1], ["node", 2]]
            for bad in (["node", 99], ["add", 32, good, ["node", 99]], ["add", 0, good, good], ["add", 32, good, ["bits", 8, 0, good]], ["freeze", 32, good], ["bits", 8, 30, good]):
                said = []
                for x in (m, plain):
                    with self.assertRaises(laws.Refused) as e:
                        x.formula(bad)
                    said.append(str(e.exception))
                self.assertEqual(*said)
                self.assertIs(m.formula(good), plain.formula(good))


# -- census.py ------------------------------------------------------------------------------------------------------

class Copies(unittest.TestCase):
    def discovered(self, all_, on):
        """The rows of census.discover_all about this corpus, by key, and what it printed."""
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"EVIS_MONOMORPH_DEDUP": "1" if on else "0"}), mock.patch.object(census, "OUT", Path(d)), \
                mock.patch.object(census, "distinct", lambda *_: all_), mock.patch.object(census, "SCAN", False), mock.patch.object(census, "BUDGET", 10), \
                mock.patch.object(proof_cache, "current", NoCache), contextlib.redirect_stdout(io.StringIO()) as said:
            census.discover_all(sorted({e.crate for e in all_.jobs}), 1)
            return {r["digest"]: r for r in json.loads((Path(d) / "discovered.json").read_text())}, said.getvalue()

    def test_a_corpus_of_files(self):
        """Two copies, a region that differs in one constant, and one more copy: one search less, and the same rows."""
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "contracts-1.jsonl"
            some = [mixer(name="a"), mixer(0x9E3779B3, name="near"), mixer(name="b", turned=True)]
            file.write_text("".join(json.dumps(c) + "\n" for c in some) + json.dumps({"schema": schema.SUMMARY}) + "\n")
            all_ = corpus.Corpus([corpus.look(("x", str(file)))], census.KINDS)
            self.assertEqual(len(all_.jobs), 3)
            (rows, said), (plain, _) = self.discovered(all_, True), self.discovered(all_, False)
        self.assertIn("1 of the others are copies", said)
        self.assertEqual({k: verdicts(r) for k, r in rows.items()}, {k: verdicts(r) for k, r in plain.items()})
        self.assertTrue(all(r["proofs"] for r in rows.values()))
        self.assertEqual({r["function"] for r in rows.values()}, {"a", "b", "near"})  # each row is about its own region

    def test_real_copies(self):
        """Real regions that several crates or types share, and what they run, through discover_all with one search for all copies and with one for each."""
        c = small_corpus()
        several = [g for g in dedup.classes(c, [e for e in c.jobs if e.length < 8000]) if len(g) > 1]
        self.assertGreater(len(several), 15)
        rng = random.Random(1)
        with_calls, alone = [g for g in several if g[0].refers], [g for g in several if not g[0].refers]
        some = [g[:3] for g in rng.sample(with_calls, min(4, len(with_calls))) + rng.sample(alone, min(8, len(alone)))]
        jobs = list(dict.fromkeys(e for g in some for e in g))
        jobs += [x for e in list(jobs) for _, x in c.children(e) if x is not None and x.usable and x.kind in census.KINDS and x.length < 8000][:6]
        jobs = list({e.key: e for e in jobs}.values())
        all_ = mock.Mock(wraps=c, jobs=jobs)
        rows, said = self.discovered(all_, True)
        plain, _ = self.discovered(all_, False)
        copies = int(said.split(" of the others are copies")[0].split()[-1])
        self.assertGreaterEqual(copies, 8)
        self.assertEqual({k: verdicts(r) for k, r in rows.items()}, {k: verdicts(r) for k, r in plain.items()})
        kinds = lambda r: collections.Counter((p["by"], p["says"]) for p in r["proofs"])  # noqa: E731
        lost = [(k[:8], *x) for k in plain for x in (kinds(plain[k]) - kinds(rows[k])).elements()]
        self.assertEqual([x for x in lost if x[1] != "dead_guard"], [])  # a search can find one more of these in a copy, whose nodes have another order
        self.assertIn("waves", said)
        print(f"\n  {len(jobs)} regions, {copies} copies that were not searched, {said.split(' waves')[0].split()[-1]} waves, {sum(len(r['proofs']) for r in rows.values())} claims, {len(lost)} that only a search of the copy finds")

    def test_each_with_its_own_summaries_and_nobodys_limits(self):
        """A job carries what is known about the regions below it, and the mode. Each member of a class is searched or proved with its own."""
        real, given, limits = census.discover_region, [], (verify.TIMEOUT_MS, hacks.BUDGET)
        cs = {"a": mixer(name="a"), "b": mixer(name="b", turned=True), "c": mixer(name="c")}

        def discover(c, children, seen=None, child_summaries=None, mode=None):
            given.append((c["metadata"]["module"], seen, child_summaries, mode))
            row = real(c, children, None, None, mode)
            self.assertEqual((verify.TIMEOUT_MS, hacks.BUDGET), limits)  # each search has put them back
            return row
        jobs = [(n, {}, ("x", n), f"seen {n}", {"below": n}, "census") for n in cs]
        with mock.patch.object(census, "read_one", cs.get), mock.patch.object(census, "read_nested", lambda *_: {}), \
                mock.patch.object(proof_cache, "current", NoCache), mock.patch.object(census, "discover_region", discover):
            rows = census.discover_class([(Named(n), *more) for n, *more in jobs])
        self.assertEqual([m for m, *_ in given], ["a", "b", "c"])
        self.assertEqual([(b, m) for _, _, b, m in given], [({"below": n}, "census") for n in cs])
        self.assertEqual([s for _, s, *_ in given], ["seen a", None, None])  # what pare-scan saw is for a search
        self.assertEqual(len({json.dumps(verdicts(r)) for _, r in rows}), 1)
        self.assertEqual((verify.TIMEOUT_MS, hacks.BUDGET), limits)


class Named(str):
    """An entry of a corpus that is only a name."""
    file = "f"


# -- solvers.py and verify.py ----------------------------------------------------------------------------------------

def hard(b, w, k=0):
    """True for all x and y, and hard to see for a solver. `k` makes another one of it."""
    on = lambda o, *a: b.apply(o, w, list(a))  # noqa: E731
    x, y = b.apply("add", w, [b.sym("x", w), b.const(w, k)]), b.sym("y", w)
    no = lambda t: on("xor", t, b.const(w, -1))  # noqa: E731
    return b.eq(b.add(b.mul(on("and", x, y), on("or", x, y)), b.mul(on("and", x, no(y)), on("and", no(x), y))), b.mul(x, y))


def searched(c, below, most):
    """Discovery with a solver that is replaced after so many unknowns: (the row, how many there were, CPU seconds)."""
    made, real = [], solvers.Kept.__init__

    def init(k, tm):
        made.append(1)
        real(k, tm)
    start = time.process_time()
    with mock.patch.object(solvers, "UNKNOWNS", most), mock.patch.object(solvers.Kept, "__init__", init), mock.patch.object(census, "BUDGET", 20):
        row = census.discover_region(c, below)
    return row, len(made), time.process_time() - start


class Tail(unittest.TestCase):
    def session(self, n=80):
        """n hard questions with little time for each, and easy ones in between: what is answered, and which solver was asked."""
        with verify.one_builder() as b, mock.patch.object(solvers, "FULL", 1 << 30):  # it is not replaced for its size
            s, out, seen = verify.session(b), [], []
            for i in range(n):
                p, q = b.sym("p", 8), b.sym("q", 8)
                easy = [b.ult(p, b.const(8, 100 + i)), b.ult(b.const(8, 200 - i), p) if i % 2 else b.eq(q, b.const(8, i))]
                for ts, limit in (([b.inv(hard(b, 20, i))], 3), (easy, 100)):
                    r = s.ask(solvers.InBitwuzla, ts, False, limit)
                    to = s.solvers[solvers.InBitwuzla][0]
                    if to.kept not in seen:
                        seen.append(to.kept)
                    out.append((r, seen.index(to.kept), to.kept.unknowns, to.few if r == "unsat" else None, solvers.CLOCK.ms))
                    if r == "sat":
                        values = s.values(ts)
                        self.assertTrue(all(verify.run_terms([t], lambda x: values[x.val], None)[0] for t in ts))
        return out, len(seen)

    def test_at_the_same_question_every_time(self):
        """What replaces a solver is counted: the same questions give the same answers, costs and solvers again."""
        (a, solvers_), (b, _) = self.session(), self.session()
        self.assertEqual([x[:4] for x in a], [x[:4] for x in b])
        cost = lambda run: [round(y[4] - x[4], 6) for x, y in zip(run, run[1:])]  # noqa: E731
        self.assertEqual(cost(a), cost(b))
        self.assertGreater(solvers_, 1)
        self.assertLessEqual(max(x[2] for x in a), solvers.UNKNOWNS)
        for x, y in zip(a, a[1:]):  # a new one exactly when the old one had no answer so many times
            self.assertEqual(y[1] > x[1], x[2] >= solvers.UNKNOWNS)
        for i in range(0, len(a), 2):  # true, so there is no counterexample. The easy ones are answered, whichever solver it is
            self.assertNotEqual(a[i][0], "sat")
            self.assertEqual(a[i + 1][0], "unsat" if i // 2 % 2 and 200 - i // 2 >= 99 + i // 2 else "sat")

    def test_what_was_not_asked_does_not_count(self):
        """A question that is too large for its limit never reaches the solver."""
        with verify.one_builder() as b:
            s = verify.session(b)
            t = b.eq(functools.reduce(b.mul, (b.sym(f"z{i}", 256) for i in range(12))), b.const(256, 7))
            self.assertEqual(s.ask(solvers.InBitwuzla, [t], False, 1), "unknown")
            self.assertEqual(s.solvers[solvers.InBitwuzla][0].kept.unknowns, 0)

    def test_no_claim_is_lost(self):
        """A region with many questions that no solver answers, as it is searched now and with one solver to the end. Of 631 regions of dev84, only the two copies of
        this one have 32 of them in one solver."""
        c, below = region_of("train", "scan_link_label_rest", "#L1")
        with multiprocessing.get_context("fork").Pool(2) as pool:
            (new, made, fast), (old, without, slow) = pool.starmap(searched, [(c, below, solvers.UNKNOWNS), (c, below, 1 << 30)], 1)
        self.assertGreater(made, without, "nothing was replaced, so this says nothing")
        self.assertEqual([x for x in claimed(old) if x not in claimed(new)], [])
        self.assertEqual(verdicts(new), verdicts(old))
        self.assertEqual((new["overdue"], old["overdue"]), (0, 0))
        print(f"\n  scan_link_label_rest: {slow:.1f} s with {without} solvers, {fast:.1f} s with {made}, {len(new['proofs'])} claims, none lost")

    def test_the_last_question_of_a_proof(self):
        """It was proposed not to ask it for a guess, nor after PURSE questions without an answer. Both would lose this proof: by then there are always that many.
        In a search it costs nothing (of 133 such questions about 631 regions none reached a solver), so there is nothing to save."""
        for guess in (None, verify.TIMEOUT_MS / 2):  # `_together` proves goals that are no guesses that way
            asked, real = [], verify._ask

            def ask(b, hyps, goal, stats, limit):
                r = real(b, hyps, goal, stats, limit)  # noqa: B023
                asked.append((limit, r))  # noqa: B023
                return r
            with verify.one_builder() as b, mock.patch.object(verify, "FIRST_MS", 3), mock.patch.object(verify, "_ask", ask):
                self.assertTrue(verify.prove(b, [], hard(b, 7), verify.Stats(), guess=guess))
            self.assertEqual(asked[-1], (verify.TIMEOUT_MS, "unsat"))
            if guess is None:
                self.assertGreaterEqual(sum(r == "unknown" for _, r in asked), verify.PURSE)


# -- undefined values ---------------------------------------------------------------------------------------------

def only(v):
    """assume(u == v); return u"""
    return function([undef(), const(v), op("eq", 1, 1, 2)], [1], assumes=[3])


def returns(v, w=32):
    return function([const(v, w)], [1])


LIKE_X = function([undef(), arg(0), op("eq", 1, 1, 2)], [1], [32], assumes=[3])  # assume(u == x); return u
NOT_42 = function([undef(), const(42), op("ne", 1, 1, 2)], [1], assumes=[3])
NO_CARRY = function([undef(), const(0xffffffff), op("add", 32, 1, 2, f=["nuw"])], [1], flags=[3])  # u + 0xffffffff has no carry, so u is 0
PANICS = function([undef(), const(0), op("eq", 1, 1, 2)], [1], panics=3)  # if u == 0 { panic } return u
G = {"name": "G", "size": 8, "bytes": None, "immutable": False}
WHERE = function([undef(w=64), {"op": "global", "w": 64, "x": 0}, op("eq", 1, 1, 2)], [1], assumes=[3], globals_=[G])  # assume(u == &G); return u
ANY_WHERE = function(WHERE["body"]["nodes"][1:], [1], [64], assumes=[3], globals_=[G])  # the same, with an argument that it does not use
X_WHERE = function([arg(0, 64), *WHERE["body"]["nodes"][2:]], [1], [64], assumes=[3], globals_=[G])  # assume(x == &G); return x
FROZEN = function([undef(), op("freeze", 32, 1), const(0), op("eq", 1, 2, 3)], [2], assumes=[4])  # f = freeze(undef); assume(f == 0); return f
FREE = function([undef()], [1])


def x_function(nodes, returned):
    return function([arg(0), *nodes], [returned], [32])


class Undefined(unittest.TestCase):
    REPLACES = (
        ("assume(u == 0); u -> 42", only(0), returns(42), False),
        ("assume(u == 0); u -> 0", only(0), returns(0), True),
        ("no carry in u + ~0; u -> 42", NO_CARRY, returns(42), False),
        ("no carry in u + ~0; u -> 0", NO_CARRY, returns(0), True),
        ("assume(u != 42); u -> 42", NOT_42, returns(42), False),
        ("assume(u != 42); u -> 7", NOT_42, returns(7), True),
        ("assume(u == x); u -> 42", LIKE_X, x_function([const(42)], 2), False),  # the facts can hold with 42 in place of u, but only for one x
        ("assume(u == x); u -> x", LIKE_X, x_function([], 1), True),
        ("assume(u == &G); u -> 42", WHERE, returns(42, 64), False),  # a fact that no question is told, see `left_out`
        ("assume(u == &G); u -> assume(x == &G); x", ANY_WHERE, X_WHERE, False),  # the replacement is undefined for another x, and nobody vouches for it
        ("assume(freeze == 0); freeze -> 42", FROZEN, returns(42), False),
        ("assume(freeze == 0); freeze -> 0", FROZEN, returns(0), True),
        ("u -> 42", FREE, returns(42), True),
        ("(u, u) -> (1, 2)", function([undef()], [1, 1]), function([const(1), const(2)], [1, 2]), False),
        ("(u, u) -> (1, 1)", function([undef()], [1, 1]), function([const(1)], [1, 1]), True),
        ("if u == 0 panic; u -> 0", PANICS, returns(0), False),
        ("if u == 0 panic; u -> 7", PANICS, returns(7), True))
    EQUIVALENT = (
        ("assume(u == 0); u == assume(u == 1); u", only(0), only(1), False),
        ("assume(u == 0); u == assume(u == 0); u", only(0), only(0), True),
        ("assume(u == 0); u == 0", only(0), returns(0), True),
        ("assume(u == x); u == u", LIKE_X, x_function([undef()], 2), False),
        ("u == assume(u == x); u", x_function([undef()], 2), LIKE_X, False),
        ("u == u", FREE, function([undef(), const(5)], [1]), True),
        ("no carry == no carry", NO_CARRY, NO_CARRY, True),
        ("&G == &G", WHERE, WHERE, True),
        ("&G == 42", WHERE, returns(42, 64), False),
        ("panics == panics", PANICS, PANICS, True))

    def judge(self, how, cases):
        for name, a, b, want in cases:
            with self.subTest(name):
                v = how(a, b)
                self.assertEqual(v.equivalent, want, v.reason)

    def test_what_may_stand_in(self):
        self.judge(verify.replaces, self.REPLACES)

    def test_what_is_the_same(self):
        self.judge(verify.equivalent, self.EQUIVALENT)

    def test_what_is_written(self):
        """What is stored is the same undefined value as what is returned."""
        def writes(value, returned, *nodes):  # *p = value; return returned
            return function([arg(0, 64), *nodes], [returned], [0], stores=(1, value))
        u = writes(2, 2, undef())
        self.judge(verify.replaces, (("both 5", u, writes(2, 2, const(5)), True), ("5 and 6", u, writes(2, 3, const(5), const(6)), False)))
        self.judge(verify.equivalent, (("the same", u, u, True), ("two values", u, writes(2, 3, undef(), undef(1)), False)))
        zero = function([arg(0, 64), undef(), const(0), op("eq", 1, 2, 3)], [3], [0], assumes=[4], stores=(1, 2))  # assume(u == 0); *p = u; return 0
        self.judge(verify.replaces, (("*p = 0", zero, writes(2, 2, const(0)), True), ("*p = 42", zero, writes(2, 3, const(42), const(0)), False)))

    def test_the_first_bug_is_seen(self):
        """These cases tell the old way from the new one: with the choice made in the returned values alone, seven of the wrong ones went through."""
        wrong = [name for how, cases in ((False, self.REPLACES), (True, self.EQUIVALENT)) for name, a, b, want in cases if not want and self.as_it_was(a, b, how)]
        self.assertGreaterEqual(len(wrong), 7, wrong)

    def as_it_was(self, ca, cb, vouched_for):
        with verify.one_builder() as b:
            stats, args = verify.Stats(), {i: b.sym(f"arg{i}", a["w"]) for i, a in enumerate(ca["args"])}
            regions = [verify.Region(c, b, tag, args) for c, tag in ((ca, "A."), (cb, "B."))]
            steps = [x.step([], None, verify.Memory(b, "M")) for x in regions]
            hyps = [f for x, s in list(zip(regions, steps))[:2 if vouched_for else 1] for f in x.entry_hypotheses() + s.facts]
            (does, values), out = (verify._returns(x, s) for x, s in zip(regions, steps))
            open_ = lambda v: [t for t in terms.closure([v]) if t.op == "sym" and t.val.startswith("undef")]  # noqa: E731
            chosen = {}
            for v, o in zip(values, out[1]):
                for t in open_(v):
                    twin = next(iter(open_(o)), None) if vouched_for else o
                    if twin is not None:
                        chosen.setdefault(t.id, twin)
            return verify._same_outcome(b, hyps, (does, [b.rebuild(v, chosen, {}) for v in values]), out, stats)


if __name__ == "__main__":
    unittest.main()
