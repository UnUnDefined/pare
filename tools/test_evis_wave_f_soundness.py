#!/usr/bin/env python3
"""The eight ways to a wrong program or a wrong proof that the review of Wave F found, F-01 to F-08, and those that were found while they were closed.

    python3 -B tools/test_evis_wave_f_soundness.py [Class ...]

Every test here fails with the code as it was at e3a43cd, but for those whose name begins with `test_still`: they say what must go on working.
Contracts, surveys and proofs are real ones: LLVM IR goes through target/evis/libevis.so, and questions go to both solvers.

    Provenance   F-01, P1-03   evis_vec_reduce.cpp, evis_vec_symbolic.cpp
    Payload      F-02          evis_contract/blackboard.py
    Promises     F-03          pare_alive2/noundef_gate.py
    Children     F-04          pare_alive2/noundef_gate.py
    Caches       F-05          pare_contract/{hacks,census,canonical_cache}.py
    Claims       F-06          evis_contract/summary_verify.py
    Endings      F-07          evis_contract/summary_verify.py
    Slots        F-08          evis_contract/summaries.py
    Wired        what Wave F.1 made the default: hacks.gate and summaries
"""
import copy
import dataclasses
import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import test_evis_summaries_lto as S  # noqa: E402  contracts of a module, families of regions, questions to one solver
import test_evis_vec_reduce as V  # noqa: E402  loops, and `opt` with the library
from evis_contract import blackboard, summaries, summary_verify  # noqa: E402
from evis_contract.types import Interval  # noqa: E402
from pare_alive2 import noundef_gate  # noqa: E402
from pare_contract import canonical_cache, census, hacks, laws, proof_cache, region, schema, verify  # noqa: E402
from test_evis_blackboard_router import arg, const, contract, leaf, node  # noqa: E402

WORK = ROOT / f"target/wf-f1-test/run-{os.getpid()}"


def folder():
    WORK.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(dir=WORK))


# -- F-01 ---------------------------------------------------------------------------------------------------------------------

NUMBER, INDEX = "a pointer made from a number", "an index that leads from one pointer to another"


def turns(name, address, reduces, attributes="#0"):
    """for i in 0..n: x = the i-th number at an address, q[i] = x ^ 90, and with `reduces` also acc += x. p and q are noalias, m is a number."""
    phis = [("acc", "i32", "%init", "%now")] if reduces else []
    body = address + "  %x = load i32, ptr %ax, align 1\n  %y = xor i32 %x, 90\n  %aq = getelementptr inbounds i32, ptr %q, i64 %i\n  store i32 %y, ptr %aq, align 1\n"
    text = V.shape(name, 32, phis, body + ("  %now = add i32 %acc, %x" if reduces else ""), "  ret i32 %now" if reduces else "  ret i32 0")
    return text.replace(") #0 {", f") {attributes} {{")


ADDRESSES = {  # name: (how the address of x is made, what the survey has to say: None if there is nothing wrong with it)
    "plain": ("  %ax = getelementptr inbounds i32, ptr %p, i64 %i\n", None),
    # It may point into q, whatever `noalias` says about p: the address of p went through a number.
    "number": ("  %pn = ptrtoint ptr %p to i64\n  %s = add i64 %pn, %m\n  %o = shl i64 %i, 2\n  %t = add i64 %s, %o\n  %ax = inttoptr i64 %t to ptr\n", NUMBER),
    # The address is that of q[i], and it is made from p.
    "index": ("  %pn = ptrtoint ptr %p to i64\n  %qn = ptrtoint ptr %q to i64\n  %d = sub i64 %qn, %pn\n  %r = getelementptr i8, ptr %p, i64 %d\n  %ax = getelementptr i32, ptr %r, i64 %i\n", INDEX),
    # Numbers that have no std::abs, or whose sum with anything runs over
    "stride": (f"  %o = mul i64 %i, {-1 << 63}\n  %ax = getelementptr i8, ptr %p, i64 %o\n", "elements with gaps between them"),
    "offset": (f"  %r = getelementptr i8, ptr %p, i64 {-1 << 63}\n  %ax = getelementptr i32, ptr %r, i64 %i\n", "an offset that is far from the start"),
}


@functools.cache
def surveyed():
    """{engine: the survey of all these loops}, from one run of the library"""
    d = folder()
    both = [turns(f"{name}_{engine}", address, engine == "reduce") for engine in ("reduce", "vec") for name, (address, _) in ADDRESSES.items()]
    two = [turns(f"{name}_features", ADDRESSES["plain"][0], True, attributes) for name, attributes in (("one", "#0"), ("two", "#0"), ("other", "#1"))]
    (d / "in.ll").write_text(V.module(*both, *two) + 'attributes #1 = { nounwind "target-cpu"="znver4" }\n')
    (d / "survey").mkdir()
    V.llvm("opt", f"-load-pass-plugin={V.evis()}", "-passes=evis-survey", "-disable-output", d / "in.ll", env={"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec"})
    out = {}
    for engine in ("reduce", "vec"):
        file = next((d / "survey" / engine).glob("*.json"), None)
        out[engine] = json.loads(file.read_text()) if file else {"loops": [], "turns": {}}
    return out


class Provenance(unittest.TestCase):
    """AAResults::isNoAlias is asked about the pointer that an address is made from. An address alone does not say which one that is."""

    def why(self, engine, name):
        x = [x for x in surveyed()[engine]["loops"] if x["function"] == f"{name}_{engine}"]
        self.assertEqual(len(x), 1, "the survey does not know this loop")
        return x[0].get("why")

    def test_still_understood(self):
        for engine in ("reduce", "vec"):
            self.assertIsNone(self.why(engine, "plain"), engine)

    def test_a_pointer_made_from_a_number(self):
        for engine in ("reduce", "vec"):
            with self.subTest(engine):
                self.assertIn(NUMBER, self.why(engine, "number") or "it was accepted")

    def test_an_index_that_changes_the_pointer(self):
        """Not in the review. Without inttoptr, but with the same end: the formula p + (q - p) is q, and AA would be asked about q."""
        for engine in ("reduce", "vec"):
            with self.subTest(engine):
                self.assertIn(INDEX, self.why(engine, "index") or "it was accepted")

    def test_the_smallest_number(self):
        """P1-03. The strides were turned down before as well, after an std::abs that has no result."""
        for name in ("stride", "offset"):
            with self.subTest(name):
                self.assertIn(ADDRESSES[name][1], self.why("reduce", name) or "it was accepted")

    def test_a_sample_for_each_processor(self):
        """P1-03. What is proved about the code for one processor says nothing about the code for another."""
        s = surveyed()["reduce"]
        one, two, other = (next(x for x in s["loops"] if x["function"] == f"{name}_features") for name in ("one", "two", "other"))
        self.assertEqual(one["turn"], other["turn"])
        key = lambda x: x.get("samples", x["turn"])  # noqa: E731
        self.assertEqual(key(one), key(two))
        self.assertNotEqual(key(one), key(other))
        named = [{b["name"] for b in s["turns"][key(x)]["blocks"] if isinstance(b, dict)} for x in (one, other)]
        self.assertTrue(named[0] and named[1])
        self.assertFalse(named[0] & named[1])


# -- F-02 ---------------------------------------------------------------------------------------------------------------------

class Payload(unittest.TestCase):
    """The lemmas that both solvers prove for one NaN are used only if nobody looks at which NaN it is."""
    # nodes: 0 is a number of 32 bits, 1 one of 64 bits, 2 a condition, 3 = 0 - 0 as f32, and 4 the same with 32 zeros in front
    START = [leaf("arg", 32, 0), leaf("arg", 64, 1), leaf("arg", 1, 2), node("fsub", 32, 0, 0, fmf=[]), node("zext", 64, 3)]
    ARGS = [arg(32), arg(64), arg(1)]

    def seen(self, *more, **parts):
        return blackboard.build_blackboard(contract([*self.START, *more], self.ARGS, **parts)).fp.nan_payload_observed

    def test_still_not_seen(self):
        self.assertFalse(self.seen(node("fadd", 32, 3, 0, fmf=[])))
        self.assertFalse(self.seen(node("fadd", 64, 1, 1, fmf=[]), node("fadd", 64, 5, 1, fmf=[])))
        self.assertFalse(self.seen(const(64, 32), node("shl", 64, 4, 5)))  # to the next lane
        self.assertFalse(self.seen(node("ite", 32, 2, 3, 0), node("fcmp", 1, 5, 0, pred="olt", fmf=[])))

    def test_zeros_in_front(self):
        """zext(x: f32) as an f64 is a tiny number, and its value is the payload of x."""
        for op in ("fadd", "fsub", "fmul", "fdiv"):
            self.assertTrue(self.seen(node(op, 64, 4, 1, fmf=[])), op)
        for op in (node("fcmp", 1, 4, 1, pred="olt", fmf=[]), node("fptosi", 64, 4, fmf=[]), node("sqrt", 64, 4, fmf=[]), node("fneg", 64, 4, fmf=[]), node("fabs", 64, 4, fmf=[])):
            self.assertTrue(self.seen(op), op["op"])

    def test_two_widths_in_one_place(self):
        wide = node("fadd", 64, 1, 1, fmf=[])  # node 5
        self.assertTrue(self.seen(wide, node("ite", 64, 2, 4, 5), node("fadd", 64, 6, 1, fmf=[])))
        self.assertTrue(self.seen(wide, node("or", 64, 4, 5)))
        phi = {"node": 5, "init": 4, "next": 6, "noundef": True, "affine": None}
        self.assertTrue(self.seen(leaf("phi", 64, 0), node("fadd", 64, 5, 1, fmf=[]), phis=[phi]))

    def test_shifted_out(self):
        for by in (64, 96, 128):
            for op in ("shl", "lshr"):
                self.assertTrue(self.seen(const(64, by), node(op, 64, 4, 5)), (op, by))

    def through_memory(self, stored, loaded, offsets=None):
        """Is a NaN seen that is stored as `stored` bits at one place, and read as an f64 at one that may be the same?"""
        nodes = [*self.START, const(1, 1), leaf("arg", 64, 3), leaf("arg", 64, 4), const(64, 0), node("fadd", 64, 1, 1, fmf=[]), leaf("load", loaded, 1), node("fadd", loaded, 10, 10, fmf=[]),
                 *(const(64, x) for x in offsets or ())]
        effect = lambda kind, at, value, k: {"kind": kind, "ord": k, "inst": k, "block": 0, "guard": 5, "addr": at, "value": value, "bytes": nodes[value]["w"] // 8, "object": 0 if offsets else -1,  # noqa: E731
                                             "object_offset": 12 + k if offsets else None, "global": -1, "noundef": True}
        plain = {"kind": "invariant", "is_affine": True, "extent_proved": True, "base": 0, "start": 8, "stride": 8}
        c = contract(nodes, [*self.ARGS, arg(64), arg(64)], effects=[effect("store", 6, {32: 3, 64: 9}[stored], 0), effect("load", 7, 10, 1)],
                     footprint={"ranges": [plain] * 2, "dependences": [{"stores": [0], "others": [1], "relation": "may_alias"}]})
        return blackboard.build_blackboard(c).fp.nan_payload_observed

    def test_through_memory(self):
        self.assertFalse(self.through_memory(64, 64))  # as it was before
        self.assertFalse(self.through_memory(32, 32))
        self.assertTrue(self.through_memory(32, 64))  # half of the f64 is an f32
        self.assertTrue(self.through_memory(64, 32))

    def test_half_of_a_number(self):
        """Not in the review. Two accesses can overlap by some bytes. That is seen only where the contract says where both of them are."""
        self.assertTrue(self.through_memory(64, 64, offsets=(0, 4)))
        self.assertFalse(self.through_memory(64, 64, offsets=(0, 8)))


# -- F-03 ---------------------------------------------------------------------------------------------------------------------

class Promises(unittest.TestCase):
    """What a live-in was computed from: good if all of that is promised, and no step makes poison of good numbers."""

    def promised(self, *nodes, args=2):
        """Is a live-in promised that was computed as the last of these nodes, from the arguments 0 and 1 and `opaque` 0?"""
        nodes = [leaf("arg", 32, 0), leaf("arg", 32, 1), {"op": "opaque", "w": 32, "x": 0}, *nodes]
        c = contract([*nodes, leaf("livein", nodes[-1]["w"], 0)], [arg(32)] * args, [])
        c["live_ins"] = [{"w": nodes[-1]["w"], "ptr": False, "noundef": False, "def": len(nodes) - 1}]
        c["body"]["opaque"] = [{"w": 32, "why": "test"}]
        return noundef_gate.promised(c, len(nodes))

    def test_every_shift(self):
        self.assertEqual(noundef_gate._SHIFT_OPS, schema.SHIFTS)
        for op in sorted(schema.SHIFTS):
            self.assertIs(self.promised(node(op, 32, 0, 1)), False, op)  # by 32 or more, that is poison
            self.assertIs(self.promised(const(32, 32), node(op, 32, 0, 3)), False, op)
            self.assertIs(self.promised(const(32, 31), node(op, 32, 0, 3)), True, op)

    def test_no_word_is_no_promise(self):
        self.assertIsNone(noundef_gate.promised(contract([{"op": "opaque", "w": 32, "x": 0}]), 0))
        self.assertIs(self.promised(node("add", 32, 0, 2)), False)
        self.assertIs(self.promised(node("xor", 32, 2, 2)), False)

    def test_arithmetic_with_fractions(self):
        """`sqrt`, `sitofp` and others do not begin with an f. Older contracts do not have their flags: then nobody knows."""
        self.assertLess({"sqrt", "sitofp", "uitofp", "copysign"}, set(schema.IEEE))
        for op in sorted(schema.IEEE):
            n = {"op": op, "w": 32, "a": [0, 1, 0][:3 if op in ("fma", "fmuladd") else 1 if op in ("sqrt", "sitofp", "uitofp", "fneg", "fabs") else 2]}
            self.assertIs(self.promised(n), False, op)

    def test_still_promised(self):
        for op in ("add", "xor", "umax"):
            self.assertIs(self.promised(node(op, 32, 0, 1)), True, op)

    def test_a_rotation(self):
        """`fshl` begins with an f and has nothing to do with fractions. It may be by any number, LLVM takes that modulo 32."""
        self.assertIs(self.promised({"op": "fshl", "w": 32, "a": [0, 0, 1]}), True)


# -- F-04 ---------------------------------------------------------------------------------------------------------------------

LEANS = S.HEAD + f"""
define internal noundef i32 @seven(i32 noundef %x) noinline nounwind memory(none) {{
{S.BODY}
  %q = and i32 {S.LAST}, 7
  ret i32 %q
}}
define i32 @caller(i32 noundef %x) nounwind {{
  %a = call i32 @seven(i32 %x)
  %y = or disjoint i32 %a, 8
  ret i32 %y
}}
"""


class Children(unittest.TestCase):
    """A blackboard that was told something about the regions below gives nothing away without a proof."""

    def test_a_lie_about_a_callee(self):
        cs = S.module(LEANS)
        r = S.family(cs, "caller#fn")
        true = r.child_summaries["seven#fn"]
        self.assertEqual(true.output_intervals[0].umax, 7)
        i = next(i for i, n in enumerate(r.contract["body"]["nodes"]) if n["op"] == "or")
        for top in (7, 3):  # the truth, which nobody has proved here either, and a lie
            told = dataclasses.replace(true, output_intervals=(Interval(32, 0, top, 0, top),))
            bb = blackboard.attach_blackboard(r, {"seven#fn": told})
            self.assertIn(i, bb.noundef.disjoint_or_discharged)  # it does believe that
            self.assertIs(blackboard.attached(r), bb)
            self.assertEqual(noundef_gate.discharged(r, bb), {})
        # so the flag comes up as something that a proof leans on
        c = copy.deepcopy(r.contract)
        c["body"]["nodes"][i]["op"] = "add"
        p = noundef_gate.gate(r, hacks.Candidate("test", hacks.SameAs(c)))
        self.assertTrue(not p.proved or p.requires, p)

    def test_still_discharged(self):
        """Without children nothing changes."""
        c, = S.module(S.HEAD + "define i32 @alone(i32 noundef %x) nounwind {\n  %a = and i32 %x, 7\n  %y = or disjoint i32 %a, 8\n  ret i32 %y\n}\n")
        i = next(i for i, n in enumerate(c["body"]["nodes"]) if n["op"] == "or")
        with verify.one_builder():
            self.assertEqual(noundef_gate.discharged(region.RegionContract(c), blackboard.build_blackboard(c)), {i: noundef_gate.DISJOINT})


# -- F-05 ---------------------------------------------------------------------------------------------------------------------

class Caches(unittest.TestCase):
    """What was found in another way, or by other code, is no answer."""

    @staticmethod
    def region():
        return S.by_id(S.module(S.PURE))["small#fn"]

    def test_the_order_of_a_folder(self):
        """The digest that goes into every key is made of files in the order in which they were registered, and a folder has none."""
        mine = [p for p in proof_cache.OUTSIDE if p.parent == Path(blackboard.__file__).resolve().parent]
        self.assertGreater(len(mine), 3)
        script = f"""
import pathlib, sys
sys.path.insert(0, {str(ROOT / "tools")!r})
real = pathlib.Path.glob
pathlib.Path.glob = lambda self, *a, **k: iter(sorted(real(self, *a, **k), key=str, reverse=sys.argv[1] == "back"))
from pare_contract import hacks, proof_cache
print([p.name for p in proof_cache.OUTSIDE], proof_cache.outside())
"""
        said = {subprocess.run([sys.executable, "-B", "-c", script, how], capture_output=True, text=True, check=True).stdout for how in ("forth", "back")}
        self.assertEqual(len(said), 1, said)

    def test_a_search_in_another_mode(self):
        """compile mode asks fewer plug-ins. If that is remembered as `everything`, the census misses what it would have found."""
        c = json.dumps(self.region())
        asked = []

        def answer(find, *question, **_):
            asked.append(question)
            return find()
        with mock.patch.object(proof_cache, "answer", answer), mock.patch.object(census, "discover_region", lambda *a, mode=None, **k: mode):
            for mode in ("compile", "census", None):
                with mock.patch.dict(os.environ, {"EVIS_DISCOVERY_MODE": mode} if mode else {}):
                    if not mode:
                        os.environ.pop("EVIS_DISCOVERY_MODE", None)
                    asked.append(census.prove_one(("k", c, "{}")))
        questions, found = asked[::2], asked[1::2]
        self.assertNotEqual(questions[0], questions[1])
        self.assertEqual(questions[1], questions[2])  # that is the default
        self.assertEqual([x for _, x in found], ["compile", "census", "census"])

    def test_a_real_cache(self):
        """The same with proofs: first in compile mode, then as the census does it, with one cache."""
        c, short = self.region(), 4
        with mock.patch.object(census, "BUDGET", short), mock.patch.object(proof_cache, "current", lambda cache=proof_cache.ProofCache(folder()): cache):
            found = {}
            for mode in ("compile", "census"):
                with mock.patch.dict(os.environ, {"EVIS_DISCOVERY_MODE": mode}):
                    found[mode] = census.prove_one(("k", json.dumps(c), "{}"))[1]
        self.assertLess(len(found["compile"]["proofs"]), len(found["census"]["proofs"]))

    def test_all_regions_of_a_corpus(self):
        """census.discover_all asks the same question under its own name."""
        class Asked(Exception):
            pass

        class Cache:
            def get(self, *question):
                raise Asked(question)
        entry = mock.Mock(line="line", key="key", crate="crate")
        all_ = mock.Mock(jobs=[entry], deep=lambda e: "deep", llvm=lambda e: {}, children=lambda e: [])
        questions = []
        for mode in ("compile", "census"):
            with mock.patch.dict(os.environ, {"EVIS_DISCOVERY_MODE": mode}), mock.patch.object(census, "distinct", lambda *_: all_), mock.patch.object(proof_cache, "current", Cache):
                with self.assertRaises(Asked) as e:
                    census.discover_all(["crate"], 1)
                questions.append(e.exception.args[0])
        self.assertEqual([q[0] for q in questions], ["everything"] * 2)
        self.assertNotEqual(*questions)

    def test_the_store_for_all_crates(self):
        """Not in the review: canonical_cache.py has the same question under a key of its own."""
        c, store = self.region(), canonical_cache.Store(folder() / "store.sqlite")
        row = {"sound": True, "proofs": [], "errors": [], "over": [], "as_extracted": True}
        how = {}
        for mode in ("compile", "census", "compile"):
            with mock.patch.dict(os.environ, {"EVIS_DISCOVERY_MODE": mode}):
                how.setdefault(mode, []).append(canonical_cache.discover(c, {}, store, search=lambda c, children: dict(row))[1])
        self.assertEqual(how, {"compile": ["miss", "hit"], "census": ["miss"]})

    def test_the_limits_of_a_search(self):
        """WF-T4: what is proved afterwards in this process had 2 s for each question, whatever was set before."""
        for broken in (False, True):
            inside = []

            def search(*_):
                inside.append((verify.TIMEOUT_MS, hacks.BUDGET))
                if broken:
                    raise RuntimeError("stop")
                return {}
            with mock.patch.object(census, "_discover_region", search), mock.patch.object(verify, "TIMEOUT_MS", 12345), mock.patch.object(hacks, "BUDGET", 67):
                try:
                    census.discover_region(self.region(), {})
                except RuntimeError:
                    self.assertTrue(broken)
                self.assertEqual((verify.TIMEOUT_MS, hacks.BUDGET), (12345, 67))
            self.assertEqual(inside, [(2000, census.BUDGET)])

    def test_the_limits_of_a_real_search(self):
        with mock.patch.object(verify, "TIMEOUT_MS", 12345), mock.patch.object(hacks, "BUDGET", 67), mock.patch.object(census, "BUDGET", 2):
            census.discover_region(self.region(), {})
            self.assertEqual((verify.TIMEOUT_MS, hacks.BUDGET), (12345, 67))


# -- F-06 ---------------------------------------------------------------------------------------------------------------------

FLAGGED = S.HEAD + f"""
define internal noundef i32 @joined(i32 noundef %x) noinline nounwind memory(none) {{
{S.BODY}
  %h = SHIFT i32 {S.LAST}, 1
  %y = or disjoint i32 %h, 1
  ret i32 %y
}}
define i32 @user(i32 noundef %x) nounwind {{
  %a = call i32 @joined(i32 %x)
  ret i32 %a
}}
"""


class Claims(unittest.TestCase):
    """`or disjoint x, 1` is `x + 1`, if the flag holds. A proof that needs the flag is no law for a caller."""

    def told(self, shift):
        """(the region of the caller, with the claim that the callee is the same with `add` in place of `or disjoint`; hacks.gate about it)"""
        cs = S.module(FLAGGED.replace("SHIFT", shift))
        c = S.by_id(cs)["joined#fn"]
        i, = (i for i, n in enumerate(c["body"]["nodes"]) if n["op"] == "or")
        self.assertIn("disjoint", c["body"]["nodes"][i]["f"])
        other = copy.deepcopy(c)
        other["body"]["nodes"][i] = {"op": "add", "w": 32, "a": c["body"]["nodes"][i]["a"]}
        claim = hacks.SameAs(other)
        r = S.family(cs, "user#fn")
        r.child_summaries["joined#fn"] = dataclasses.replace(r.child_summaries["joined#fn"], proved_claim_kind="SameAs", proved_claim_json=hacks.in_words(claim))
        return r, S.proved(region.RegionContract(c), claim)

    def test_a_flag_that_is_not_proved(self):
        r, p = self.told("lshr")  # the lowest bit can be anything
        self.assertTrue(p.proved, p.reason)  # hacks.gate has nothing against it: LLVM gave its word
        self.assertIsNone(summary_verify.vouch(r, "joined#fn").formula)
        with verify.one_builder():
            self.assertNotIn(1, {u.mode for u in S.stepped(r)[0].used})

    def test_still_a_formula(self):
        r, p = self.told("shl")  # the lowest bit is zero, whoever says it
        self.assertTrue(p.proved, p.reason)
        self.assertIsNotNone(summary_verify.vouch(r, "joined#fn").formula)
        with verify.one_builder():
            self.assertIn(1, {u.mode for u in S.stepped(r)[0].used})


# -- F-07 ---------------------------------------------------------------------------------------------------------------------

FOREVER = S.HEAD + f"""
; is there an x for which this comes back? LLVM does not say, and it is none of its business
define internal noundef i32 @maybe(i32 noundef %x) noinline nounwind memory(none) {{
{S.BODY}
  br label %loop
loop:
  %s = phi i32 [ {S.LAST}, %0 ], [ %t, %loop ]
  %a = mul i32 %s, 5
  %t = add i32 %a, 1
  %e = icmp eq i32 %t, 77
  br i1 %e, label %out, label %loop
out:
  %r = and i32 %s, 7
  ret i32 %r
}}
define i32 @asks(i32 noundef %x) nounwind {{
  %a = call i32 @maybe(i32 %x)
  %big = icmp ugt i32 %a, 7
  br i1 %big, label %dead, label %fine
dead:
  call void @panic()
  unreachable
fine:
  ret i32 %a
}}
; the way out is never taken: every run ends in the panic
define internal noundef i32 @stuck(i32 noundef %x) noinline {{
{S.BODY}
  %e = icmp ult i32 {S.LAST}, {S.LAST}
  br i1 %e, label %out, label %never
out:
  ret i32 {S.LAST}
never:
  call void @panic()
  unreachable
}}
define i32 @waits(i32 noundef %x) {{
  %a = call i32 @stuck(i32 %x)
  ret i32 %a
}}
; the same without a panic. To get to that `unreachable` is undefined, and every run does
define internal noundef i32 @senseless(i32 noundef %x) noinline nounwind memory(none) {{
{S.BODY}
  %e = icmp ult i32 {S.LAST}, {S.LAST}
  br i1 %e, label %out, label %never
out:
  ret i32 {S.LAST}
never:
  unreachable
}}
define i32 @trusts(i32 noundef %x) nounwind {{
  %a = call i32 @senseless(i32 %x)
  ret i32 %a
}}
declare void @panic() noreturn cold
"""


class Endings(unittest.TestCase):
    """Facts about a result are facts behind the call. If there is no "behind", or no such result, they are a contradiction, from which everything follows."""
    NOTHING = [Interval(32, 5, 3, 0, 7), Interval(32, 0, 7, 5, 3), Interval(32, 0, 7, -9, -1), Interval(32, 1 << 31, (1 << 32) - 1, 0, 7), Interval(32, 0, 1 << 32, 0, 7), Interval(32, -1, 7, 0, 7)]

    def told(self, text, caller, child, **lie):
        r = S.family(S.module(text), caller)
        r.child_summaries[child] = dataclasses.replace(r.child_summaries[child], **lie)
        return r

    def test_no_such_number(self):
        """Most of them nobody can prove of a region that is left at some time. But "at most 2^32" was believed of a number of 32 bits."""
        for x in self.NOTHING:
            with self.subTest(x):
                r = self.told(S.PURE, "never#fn", "small#fn", output_intervals=(x,), proved_claim_kind=None, proved_claim_json=None)
                self.assertEqual(summary_verify.vouch(r, "small#fn").intervals, (None,))

    def test_is_there_such_a_number(self):
        for x in self.NOTHING:
            self.assertFalse(summary_verify._possible(x), x)
        for x in (Interval(32, 0, 7, 0, 7), Interval(32, 0, (1 << 32) - 1, -(1 << 31), (1 << 31) - 1), Interval(32, 5, (1 << 32) - 1, -3, 2), Interval(1, 1, 1, -1, -1)):
            self.assertTrue(summary_verify._possible(x), x)

    def test_still_nothing_follows_from_it(self):
        """With believed bounds that no number is in, the guard of the call would be proved to be false, and with it that the panic behind it is dead."""
        r = self.told(S.PURE, "guarded#fn", "small#fn", output_intervals=(Interval(32, 5, 3, 5, 3),), proved_claim_kind=None, proved_claim_json=None)
        with verify.one_builder() as b:
            x, step = S.stepped(r)
            e = r.contract["effects"][S.the_call(r.contract)]
            self.assertEqual(S.both(b, step.facts, b.inv(x.value(e["guard"], step.memo, x.frame))), ("sat", "sat"))

    def test_a_callee_that_may_run_forever(self):
        r = self.told(FOREVER, "asks#fn", "maybe#fn")
        s = r.child_summaries["maybe#fn"]
        self.assertFalse(s.bounded)
        v = summary_verify.vouch(r, "maybe#fn")
        self.assertFalse(v and (any(v.noundef) or any(v.intervals)), v)
        self.assertEqual(summary_verify.strengthened(r).used, ())
        for bounds in (s.output_intervals, (Interval(32, 0, 7, 0, 7),), (Interval(32, 9, 9, 9, 9),)):
            r = self.told(FOREVER, "asks#fn", "maybe#fn", output_intervals=bounds)
            with verify.one_builder():
                self.assertFalse({u.mode for u in S.stepped(r)[0].used} & {1, 3})

    def test_a_region_that_is_never_left(self):
        """Any bounds hold for what comes out of it, so to have proved them means nothing."""
        r = self.told(FOREVER, "waits#fn", "stuck#fn")
        child = r.regions["stuck#fn"]
        with verify.one_builder():
            self.assertTrue(child.check().ok)
            self.assertFalse(summary_verify._bounds_hold(child, 0, Interval(32, 5, 5, 5, 5)))
            self.assertFalse(summary_verify._bounds_hold(child, 0, Interval(32, 6, 6, 6, 6)))
        self.assertEqual([x["target_kind"] for x in child.contract["exits"]], ["noreturn_panic", "return"])
        self.assertEqual(child.contract["body"]["assumes"], [])  # nothing is wrong with it but that it does not come back
        self.nothing_is_known("waits#fn", "stuck#fn")

    def test_a_region_whose_every_run_is_undefined(self):
        """Layer 1 takes for granted that nobody gets to a bare `unreachable` (TCB H1). Here everybody does: that is a contradiction, and all bounds follow from it. So the contract
        does not hold, whatever it says, and no word about the region is believed."""
        r = self.told(FOREVER, "trusts#fn", "senseless#fn")
        child = r.regions["senseless#fn"]
        self.assertTrue(child.contract["body"]["assumes"])
        with verify.one_builder():
            self.assertEqual((child.check().ok, child.check().problems), (False, ["hypotheses are contradictory"]))
            for n in (5, 6):
                self.assertFalse(summary_verify._bounds_hold(child, 0, Interval(32, n, n, n, n)))
        self.assertIsNone(summary_verify.vouch(r, "senseless#fn"))
        self.nothing_is_known("trusts#fn", "senseless#fn")

    def nothing_is_known(self, caller, child):
        """Of the result of this call, whatever its summary says"""
        for bounds in ((Interval(32, 5, 5, 5, 5),), (Interval(32, 6, 6, 6, 6),)):
            r = self.told(FOREVER, caller, child, output_intervals=bounds)
            v = summary_verify.vouch(r, child)
            self.assertFalse(v and (any(v.noundef) or any(v.intervals) or v.formula), v)
            self.assertEqual(summary_verify.strengthened(r).used, ())
            with verify.one_builder():
                self.assertFalse({u.mode for u in S.stepped(r)[0].used} & {1, 3})

    def test_still_bounded(self):
        r = S.family(S.module(S.PURE), "never#fn")
        self.assertEqual(summary_verify.vouch(r, "small#fn").intervals, (Interval(32, 0, 7, 0, 7),))
        with verify.one_builder():
            self.assertEqual({u.mode for u in S.stepped(r)[0].used}, {3})


# -- F-08 ---------------------------------------------------------------------------------------------------------------------

BUFFER = S.HEAD + """
; for each i: buf = [i; m], and what buf[0] was before and is after that
define i64 @fills(ptr noalias noundef nonnull %a, i64 noundef range(i64 1, 1000) %n, i64 noundef range(i64 1, 64) %m) nounwind {
entry:
  %buf = alloca [64 x i64], align 8
  store i64 7, ptr %buf
  br label %outer
outer:
  %i = phi i64 [ 0, %entry ], [ %i1, %latch ]
  %s = phi i64 [ 0, %entry ], [ %s1, %latch ]
  %x = load i64, ptr %buf
  br label %inner
inner:
  %j = phi i64 [ 0, %outer ], [ %j1, %inner ]
  %w = getelementptr inbounds i64, ptr %buf, i64 %j
  store i64 %i, ptr %w
  %j1 = add nuw nsw i64 %j, 1
  %ce = icmp eq i64 %j1, %m
  br i1 %ce, label %latch, label %inner
latch:
  %y = load i64, ptr %buf
  %d = sub i64 %y, %x
  %s1 = add i64 %s, %d
  %i1 = add nuw nsw i64 %i, 1
  %e = icmp eq i64 %i1, %n
  br i1 %e, label %out, label %outer
out:
  ret i64 %s1
}
"""


class Slots(unittest.TestCase):
    """The stack slots that a loop writes are those of the function around it."""

    def test_an_inner_loop_that_writes_a_slot(self):
        cs = S.module(BUFFER)
        inner = next(c for c in cs if c["kind"] == "loop" and not any(e["kind"] in schema.CALLS for e in c["effects"]))
        self.assertIn("alloca", {o["kind"] for o in inner["objects"]})
        self.assertIn(("unknown", None), summaries.touches(inner, True))
        s = summaries.build_region_summary(inner, blackboard.build_blackboard(inner))
        self.assertFalse(s.pure)
        self.assertIn(-1, s.writes_args)

    def test_an_inner_loop_that_reads_a_slot(self):
        text = BUFFER.replace("  store i64 %i, ptr %w\n", "  %r = load i64, ptr %w\n").replace("%j1, %m", "%r, %m").replace("range(i64 1, 64) %m", "%m")
        inner = next(c for c in S.module(text) if c["kind"] == "loop" and not any(e["kind"] in schema.CALLS for e in c["effects"]))
        self.assertIn(("unknown", None), summaries.touches(inner, False))
        self.assertIn(-1, summaries.build_region_summary(inner, blackboard.build_blackboard(inner)).reads_args)

    def test_still_the_loop_around_it(self):
        """buf[0] is another number afterwards, and both solvers find one."""
        cs = S.module(BUFFER)
        outer = next(c for c in cs if c["kind"] == "loop" and any(e["kind"] in schema.CALLS for e in c["effects"]))
        r = S.family(cs, outer["metadata"]["region_id"])
        self.assertTrue(r.child_summaries)
        first, last = (i for i, e in enumerate(outer["effects"]) if e["kind"] == "load")
        with verify.one_builder() as b:
            x, s = S.stepped(r)
            at = lambda i: x.value(outer["effects"][i]["value"], s.memo, x.frame)  # noqa: E731
            self.assertEqual(S.both(b, s.facts, b.eq(at(first), at(last))), ("sat", "sat"))
            self.assertNotIn(2, {u.mode for u in x.used})

    def test_still_nobodys_business(self):
        """A function's own slot is gone when it returns."""
        text = S.HEAD + f"""
define internal noundef i32 @own(i32 noundef %x) noinline nounwind {{
  %slot = alloca i32, align 4
{S.BODY}
  store volatile i32 0, ptr null
  ret i32 {S.LAST}
}}
""".replace("  store volatile i32 0, ptr null\n", "  store i32 %x, ptr %slot\n")
        c, = S.module(text)
        self.assertEqual(summaries.touches(c, True), set())


# -- the gate -----------------------------------------------------------------------------------------------------------------

class Wired(unittest.TestCase):
    """hacks.gate uses the summaries of a region that has some, and the answer is about the region that was asked about."""

    def test_the_answer_is_about_the_region(self):
        cs = S.module(S.PURE)
        r = S.family(cs, "never#fn")
        dead = laws.DeadGuard("exit", S.panic_exit(r.contract), 0)
        bare = region.RegionContract(r.contract, None, r.regions)
        self.assertFalse(S.proved(bare, dead).proved)
        p = S.proved(r, dead)
        self.assertTrue(p.proved, p.reason)
        self.assertEqual((p.region, p.digest), (r.id, r.digest))
        self.assertFalse(S.proved(bare, dead).proved)  # and it is not taken for the answer about the region without them

    def test_more_knowledge_loses_nothing(self):
        """`This value is what the call returned` is a short claim, and it is none any more where the formula of the callee stands for the call. So the
        gate asks without summaries first. This region was "composed" for its own search, and unknown for whoever ran it."""
        cs = S.module(S.PURE)
        r = S.family(cs, "crc_all#L0", [S.law_of(cs, "crc_word#fn")])
        phi = next(i for i, p in enumerate(r.contract["body"]["phis"]) if p["affine"] is None)
        claim = laws.Law(states=({"law": "lag", "states": (phi,)},))
        with summary_verify.wired(), summary_verify.about(r), verify.one_builder():
            self.assertIn("depends on the last", hacks._gate(r, hacks.Candidate("test", claim)).reason)
        self.assertTrue(S.proved(r, claim).proved)

    def test_still_a_lie_changes_nothing(self):
        cs = S.module(S.PURE)
        r = S.family(cs, "unsure#fn")  # which does not know that x is less than 1000
        s = r.child_summaries["small#fn"]
        dead = laws.DeadGuard("exit", S.panic_exit(r.contract), 0)
        for lie in ({}, {"output_intervals": (Interval(32, 0, 3, 0, 3),)}, {"output_intervals": (Interval(32, 5, 3, 5, 3),)}, {"proved_claim_kind": "Law", "proved_claim_json": {"claim": "Law"}}):
            r.child_summaries["small#fn"] = dataclasses.replace(s, **lie)
            self.assertFalse(S.proved(r, dead).proved, lie)


if __name__ == "__main__":
    os.environ["PATH"] = f"{Path.home() / '.cargo/bin'}:{os.environ['PATH']}"
    os.environ.setdefault("RUSTUP_TOOLCHAIN", "nightly-2026-08-15")
    if unittest.main(verbosity=2, exit=False).result.wasSuccessful():
        shutil.rmtree(WORK, ignore_errors=True)
        shutil.rmtree(S.RUN, ignore_errors=True)
    else:
        sys.exit(f"what was tried is in {WORK.relative_to(ROOT)}")
