#!/usr/bin/env python3
"""Tests of the arbiter, of evis.plan.v1 and of the command line. Run: python3 -B tools/test_evis_arbiter_cli.py [-v] [names]

Schema, Gates, Conflicts, Adapters and Command need no compiler and take seconds. Native runs rustc, cargo and clang. In EndToEnd the plugins of
Wave D really change a program, with evis in the place of rustc and of cc. It is skipped, and says so, where their kernels are not proved.
"""
import contextlib
import copy
import ctypes
import dataclasses
import hashlib
import io
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from evis_cli import cache_cmd, cc, driver, main as cli  # noqa: E402
from evis_opt import adapters, arbiter, plan_schema as ps  # noqa: E402
from evis_opt.types import CostVector, LoopFacts, OptCandidate  # noqa: E402

VEC, SEQ, IR = "a" * 64, "b" * 64, "c" * 64
FEATURES = "-mavx2 -mbmi -mbmi2 -mcrc32".split()


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


# -- candidates that pass everything, to be spoiled one number at a time -------------------------------------------------------------

GOOD = dict(scalar_uops_per_turn=8.0, kernel_uops_per_turn=1.0, entry_overhead_uops=8, peel_turns=8, min_turns=16, code_size_bytes=120, outlined=False)
FACTS = dict(data_dependent_exit=False, depth=1, function_loops=1, llvm_vectorized=False)
RUN = dict(loads=["7:0"], ways="0", fold=1, gate="turn", set="f" * 64, min=16, peel=8, again=8, long=16)
PARAMS = {"lanes": dict(lanes=16, turn_sha256=IR), "copy": dict(lanes=0, turn_sha256=IR), "pixel": dict(formula="f", asm="ret", min=16), "state_skip": RUN,
          "prefix_xor": dict(loads=["7:0"], peel=8, again=8, long=16, min=16)}


def cand(kind, function="f", header=7, engine=None, cost=None, loop=None, params=None, proof=None, hook="OptimizerEarly", module="m", ir=IR):
    engine = engine or ("evis_vec" if kind in ("lanes", "copy", "pixel", "apart_guard") else "evis_hints" if kind in ("edge", "bit", "table", "version", "anti_slp") else "evis_seq")
    hint = engine == "evis_hints"
    params = {**PARAMS.get(kind, {} if hint else dict(loads=["7:0"], min=16)), **(params or {})}
    if hint and kind != "anti_slp":
        params = {"id": f"h{kind}{header}", "kind": kind, "block": max(header, 0), "tests": "", "requires": ["guard"] if kind == "version" else [], "blocks": 30, **({"to": 1} if kind == "edge" else {}), **params}
    more = dict(idle_bytes=250) if kind == "state_skip" else dict(idle_bytes=250, states_replaced=2) if kind == "prefix_xor" else {}
    return OptCandidate(engine, kind, module, function, hook, ir, header, f"{function}#L{header}", "", params, None if hint else CostVector(**{**GOOD, **(cost or {})}),
                        proof or sha(json.dumps([kind, function, header, params], sort_keys=True)), {}, LoopFacts(**{**FACTS, **more, **(loop or {})}))


def verdicts(*cs):
    return [d.verdict for d in arbiter.arbitrate(cs).decisions]


def winners(*cs):
    return [d.candidate.kind for d in arbiter.arbitrate(cs).accepted]


def full_plan():
    """One entry or more in every section."""
    cs = [cand("lanes", "a", 5), cand("crc_fold", "b", 14, params=dict(loads=["15:0"], width=64, order="msb", poly="42f0e1eba9ea3693", min=64), hook="VectorizerStart"),
          cand("state_skip", "c", 22), cand("state_skip", "c", 22, params=dict(ways="1", nested={"deep": [1, {"x": "y"}]})), cand("edge", "d", 3), cand("version", "d", 9),
          cand("pixel", "", -1), cand("pixel", "p", 4),
          cand("apart_guard", "g", 2, params=dict(id="g#0", draft_sha256=VEC, noalias=[0, 1])), cand("anti_slp", "s", -1, params=dict(widths=[64], mode="suppress_64"), proof="semantics_preserving", ir="")]
    return arbiter.make_plan(arbiter.arbitrate(cs), VEC, SEQ)[0]


def leaves(x, at=()):
    if isinstance(x, (dict, list)):
        for k, y in x.items() if isinstance(x, dict) else enumerate(x):
            yield from leaves(y, (*at, k))
    else:
        yield at, x


def changed(plan, at, value):
    p = copy.deepcopy(plan)
    x = p
    for k in at[:-1]:
        x = x[k]
    x[at[-1]] = value
    return p


class Schema(unittest.TestCase):
    def test_canonical_text(self):
        """Written out by hand, for the C++ side to compare with as well."""
        value = {"b": [1, -2, True, None, [], {}], "a": {"sha256": "keep", "ü": "\x7f\n\t\"\\/é\U0001f600\x00"}, "sha256": "drop", "B": 18446744073709551615}
        want = r'{"B":18446744073709551615,"a":{"sha256":"keep","\u00fc":"\u007f\n\t\"\\/\u00e9\ud83d\ude00\u0000"},"b":[1,-2,true,null,[],{}]}'
        self.assertEqual(ps.canonical_json(value), want)
        self.assertEqual(ps.entry_sha256(value), sha(want))
        self.assertEqual(ps.canonical_json(value, skip_top_key=None), want[:-1] + ',"sha256":"drop"}')

    def test_what_two_printers_disagree_about(self):
        for bad in (0.5, 1.0, float("nan"), 2**64, -2**63 - 1, "\ud800", (1,), {1: 2}, b"x"):
            with self.subTest(repr(bad)), self.assertRaises(ps.PlanError):
                ps.canonical_json({"params": {"x": [bad]}})

    def test_formula_of_the_plan_digest(self):
        plan = full_plan()
        entries = [e for s in ("stage0_clang_guards", "stage1_hints", "pixel_kernels", "stage2_lowering", "stage3_anti_slp") for e in plan[s]]
        self.assertEqual(len(entries), 9)
        self.assertTrue(all(plan[s] for s in ps.SECTIONS))
        for e in entries:
            text = json.dumps({k: v for k, v in e.items() if k != "sha256"}, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            self.assertEqual(e["sha256"], sha(text))
        self.assertEqual(plan["digests"]["plan_sha256"], sha(VEC + "\n" + SEQ + "\n" + "".join(e["sha256"] + "\n" for e in entries)))

    def test_shape_is_the_frozen_one(self):
        plan = full_plan()
        self.assertEqual(list(plan), ["schema", "version", "digests", "arbiter", "stage0_clang_guards", "stage1_hints", "pixel_kernels", "stage2_lowering", "stage3_anti_slp"])
        self.assertEqual((plan["schema"], plan["version"], plan["arbiter"]["policy"]), ("evis.plan.v1", 1, "exclusive_per_loop"))
        self.assertEqual(plan["arbiter"]["tie_break"], ["seq_crc_fold", "seq_crc32c", "seq_limbs", "seq_adler4", "seq_hex_decode", "seq_hex_encode", "vec_pixel", "vec_lanes", "vec_copy",
                                                        "seq_parser_bits", "seq_parser_run", "seq_scan", "seq_vec_prefix"])
        for e in plan["stage2_lowering"]:
            self.assertEqual(set(e), {"id", "engine", "kind", "function", "region", "hook", "ir_sha256", "header", "priority", "params", "proof", "sha256"})
            self.assertTrue(e["proof"].startswith("bitwuzla+z3:"))
        self.assertEqual(set(plan["stage0_clang_guards"][0]), {"id", "module_sha256", "function", "header", "draft_sha256", "noalias", "proof", "sha256"})
        self.assertEqual(set(plan["stage1_hints"][0]), {"id", "module", "function", "hook", "ir_sha256", "blocks", "hints", "proof", "sha256"})
        self.assertEqual(set(plan["pixel_kernels"][0]), {"formula", "asm", "min", "proof", "sha256"})
        self.assertEqual(set(plan["stage3_anti_slp"][0]), {"id", "function", "hook", "ir_sha256", "header", "widths", "mode", "proof", "sha256"})
        self.assertEqual(plan["stage3_anti_slp"][0]["proof"], "semantics_preserving")

    def test_roundtrip(self):
        plan = full_plan()
        with tempfile.TemporaryDirectory() as d:
            ps.write_plan(f"{d}/p.json", plan)
            self.assertEqual(ps.read_plan(f"{d}/p.json"), plan)
            self.assertEqual([f.name for f in Path(d).iterdir()], ["p.json"])
        empty = ps.build_plan({}, VEC, SEQ)
        self.assertEqual(ps.verify_plan(empty), (True, []))

    def test_every_value_is_covered(self):
        plan, n = full_plan(), 0
        for at, x in leaves(plan):
            others = [x + 1, str(x)] if type(x) is int else [x[:-1] + chr(ord(x[-1]) ^ 1), x + " ", ""] if x else ["x"]
            for y in others:
                n += 1
                self.assertFalse(ps.verify_plan(changed(plan, at, y))[0], (at, x, y))
        self.assertGreater(n, 300)

    def test_every_character_of_the_file_is_covered(self):
        plan = full_plan()
        text, refused, same = json.dumps(plan, indent=1), 0, 0
        for i, c in enumerate(text):
            try:
                p = ps.parse_plan(text[:i] + chr(ord(c) ^ 1) + text[i + 1:])
            except ps.PlanError:
                refused += 1
                continue
            if p == plan and json.dumps(p) == json.dumps(plan):
                same += 1  # a line break became another white space
                continue
            refused += 1
            self.assertFalse(ps.verify_plan(p)[0], (i, text[max(0, i - 30):i + 10]))
        self.assertGreater(refused, 0.6 * len(text), same)

    def test_adversarial(self):
        plan = full_plan()

        def resealed(change, digest=False):
            """An entry changed by somebody who computes its digest anew, and with `digest` that of the plan too"""
            p = copy.deepcopy(plan)
            change(p)
            for _, _, e in ps.entries_of(p):
                e["sha256"] = ps.entry_sha256(e)
            if digest:
                p["digests"]["plan_sha256"] = ps.plan_sha256(p["digests"]["vec_source"], p["digests"]["seq_kernels"], [e["sha256"] for _, _, e in ps.entries_of(p)])
            return p
        low = "stage2_lowering"
        deep = next(i for i, e in enumerate(plan[low]) if "nested" in e["params"])
        self.assertTrue(ps.verify_plan(resealed(lambda p: None, True))[0])
        for name, p in {
            "nested params": changed(plan, (low, deep, "params", "nested", "deep", 1, "x"), "z"),
            "the digest of the entry alone": resealed(lambda p: p[low][0]["params"].update(lanes=8)),
            "no proof, digests right": resealed(lambda p: p[low][0].update(proof=""), True),
            "a proof of blanks": resealed(lambda p: p[low][0].update(proof="  "), True),
            "proof is no text": resealed(lambda p: p[low][0].update(proof=["x"]), True),
            "proof is gone": resealed(lambda p: p[low][0].pop("proof"), True),
            "another engine": resealed(lambda p: p[low][0].update(engine="seq"), True),
            "another hook": resealed(lambda p: p[low][0].update(hook="OptimizerEarly"), True),
            "header as text": resealed(lambda p: p[low][0].update(header="5"), True),
            "header true": resealed(lambda p: p[low][0].update(header=True), True),
            "an id twice": resealed(lambda p: p[low][1].update(id=p[low][0]["id"]), True),
            "a hint without a block": resealed(lambda p: p["stage1_hints"][0]["hints"][0].pop("block"), True),
            "swapped": {**plan, low: [plan[low][1], plan[low][0], *plan[low][2:]]},
            "an entry less": {**plan, low: plan[low][1:]},
            "an entry twice": {**plan, low: [*plan[low], plan[low][0]]},
            "moved over the border of two sections": {**plan, low: plan[low][:-1], "stage3_anti_slp": [plan[low][-1], *plan["stage3_anti_slp"]]},
            "a key that no digest covers": {**plan, "plan_hmac": "x"},
            "a section less": {k: v for k, v in plan.items() if k != "stage3_anti_slp"},
            "another order of ties": changed(plan, ("arbiter", "tie_break", 0), "vec_lanes"),
            "version true": {**plan, "version": True},
            "version 2": {**plan, "version": 2},
            "a digest less": {**plan, "digests": {k: v for k, v in plan["digests"].items() if k != "seq_kernels"}},
            "a section is null": {**plan, low: None},
            "an entry is a list": {**plan, low: [[]]},
            "no object": [],
        }.items():
            with self.subTest(name):
                ok, problems = ps.verify_plan(p)
                self.assertFalse(ok)
                self.assertTrue(problems)
        text = json.dumps(plan)
        for bad in (text.replace('"version": 1', '"version": 2, "version": 1'), text.replace('"version": 1', '"version": NaN'), text[:-1], ""):
            with self.assertRaises(ps.PlanError):
                ps.parse_plan(bad)
        self.assertFalse(ps.verify_plan(ps.parse_plan(text.replace('"version": 1', '"version": 1.0')))[0])
        for bad in (lambda: ps.build_plan({"stage2_lowering": [{"id": "x"}]}, VEC, SEQ), lambda: ps.build_plan({"other": []}, VEC, SEQ), lambda: ps.build_plan({}, "short", SEQ)):
            with self.assertRaises(ps.PlanError):
                bad()

    def test_signature(self):
        plan, key = full_plan(), b"k" * 32
        mac = ps.plan_hmac(plan, key)
        self.assertTrue(ps.check_hmac(plan, key, mac))
        for p, k, m in ((plan, b"l" * 32, mac), (plan, key, mac[:-1] + "x"), (plan, key, None), (changed(plan, ("arbiter", "policy"), "any"), key, mac)):
            self.assertFalse(ps.check_hmac(p, k, m))
        with tempfile.TemporaryDirectory() as d:
            f = Path(d, "key")
            self.assertIsNone(ps.read_key(f))
            f.write_bytes(key)
            f.chmod(0o644)
            self.assertRaises(ps.PlanError, ps.read_key, f)
            f.chmod(0o600)
            self.assertEqual(ps.read_key(f), key)
            f.write_bytes(b"short")
            self.assertRaises(ps.PlanError, ps.read_key, f)

    def test_crowded(self):
        e = lambda i, kind, **p: dict(id=str(i), engine="seq", kind=kind, function="f", region="r", hook="optimizer_early", ir_sha256=IR, header=1, priority=1, params=p, proof="x")  # noqa: E731
        runs = [e(i, "seq_parser_run", loads=["1:0"], ways=str(i)) for i in range(5)]
        for entries, n in ((runs[:4], 0), (runs, 5), ([runs[0], e(9, "seq_scan", loads=["1:0"])], 2), ([runs[0], e(9, "seq_parser_run", loads=["2:0"])], 2)):
            self.assertEqual([len(x) for x in ps.crowded(ps.build_plan({"stage2_lowering": entries}, VEC, SEQ)).values()], [n] if n else [])


class Gates(unittest.TestCase):
    def failed(self, c):
        (d,) = arbiter.arbitrate([c]).decisions
        self.assertEqual(d.verdict == "margin_rejected", bool([g for g in d.gates if not g.passed]))
        self.assertEqual(len(d.gates), 5)
        return [g.name for g in d.gates if not g.passed]

    def check(self, want, kind="lanes", loop=None, params=None, **cost):
        self.assertEqual(self.failed(cand(kind, cost=cost, loop=loop, params=params)), want, (kind, cost, loop))

    def test_the_good_one(self):
        self.check([])

    def test_steady_state(self):
        self.check([], scalar_uops_per_turn=3, kernel_uops_per_turn=2, entry_overhead_uops=1)
        self.check(["steady_state"], scalar_uops_per_turn=2.99, kernel_uops_per_turn=2, entry_overhead_uops=1)
        self.check([], scalar_uops_per_turn=2, kernel_uops_per_turn=2, entry_overhead_uops=1, beats_llvm_vec_measured=True)
        # In a loop within a loop it takes twice as much.
        self.check(["steady_state"], loop=dict(depth=2), scalar_uops_per_turn=3.9, kernel_uops_per_turn=2, entry_overhead_uops=1)
        self.check([], loop=dict(depth=2), scalar_uops_per_turn=4, kernel_uops_per_turn=2, entry_overhead_uops=1)

    def test_numbers_of_the_blueprint(self):
        c = CostVector(**{**GOOD, "scalar_uops_per_turn": 6, "kernel_uops_per_turn": 2, "entry_overhead_uops": 41, "min_turns": 8})
        self.assertEqual((c.steady, c.breakeven, arbiter.needed_turns(c)), (3.0, 11, 22))
        self.assertAlmostEqual(arbiter.score(c), 3 / (1 + 41 / 32))
        self.assertAlmostEqual(arbiter.score(dataclasses.replace(c, code_size_bytes=129)), 3 / (1 + 41 / 32) / (1 + 1 / 512))
        self.assertAlmostEqual(arbiter.score(dataclasses.replace(c, code_size_bytes=129, outlined=True, peel_turns=0)), 3 / (1 + 41 / 32))
        self.assertEqual(arbiter.score(dataclasses.replace(c, scalar_uops_per_turn=900, entry_overhead_uops=0)), 16)
        self.assertEqual(arbiter.needed_turns(dataclasses.replace(c, entry_overhead_uops=0)), 16)
        self.assertEqual(arbiter.needed_turns(dataclasses.replace(c, min_turns=99)), 99)
        self.assertEqual(dataclasses.replace(c, scalar_uops_per_turn=2).breakeven, 410)  # nothing gained: the 0.1 of the formula

    def test_short_loops(self):
        self.check(["breakeven"], loop=dict(max_turns=15))
        self.check([], loop=dict(max_turns=16))
        self.check(["breakeven"], loop=dict(max_turns=40), scalar_uops_per_turn=3, kernel_uops_per_turn=2, entry_overhead_uops=21)  # 42 turns needed

    def test_the_plan_asks_for_enough_turns(self):
        c = cand("scan", params=dict(min=4), cost=dict(min_turns=4, scalar_uops_per_turn=3, kernel_uops_per_turn=2, entry_overhead_uops=20))
        (e,) = arbiter.make_plan(arbiter.arbitrate([c]), VEC, SEQ)[0]["stage2_lowering"]
        self.assertEqual(e["params"]["min"], 40)
        for lanes, want in ((8, 16), (16, None)):  # vec_lanes has no threshold in the schema, so it only gets one where 16 turns are more than one block
            (e,) = arbiter.make_plan(arbiter.arbitrate([cand("lanes", params=dict(lanes=lanes), cost=dict(min_turns=lanes))]), VEC, SEQ)[0]["stage2_lowering"]
            self.assertEqual(e["params"].get("min"), want)

    def test_heavy_entry(self):
        heavy = dict(entry_overhead_uops=25)
        self.check(["breakeven"], **heavy, min_turns=16)
        self.check([], **heavy, min_turns=32)
        self.check([], entry_overhead_uops=24, min_turns=16)
        self.check(["breakeven", "short_runs"], loop=dict(depth=2), **heavy, min_turns=32, peel_turns=0)
        self.check([], loop=dict(depth=2), **heavy, min_turns=32, peel_turns=8, short_exit_uops=0)

    def test_short_runs(self):
        early = dict(data_dependent_exit=True)
        for kind in ("scan", "lanes", "state_skip", "prefix_xor"):
            more = dict(loop={**early, **({"idle_bytes": 250} if kind[0] in "sp" else {}), **({"states_replaced": 2} if kind[0] == "p" else {})})
            self.check([], kind, **more, peel_turns=8)
            self.check(["short_runs"], kind, **more, peel_turns=7)
        self.check(["short_runs"], loop=early, entry_overhead_uops=13)
        self.check([], loop=early, entry_overhead_uops=13, short_exit_uops=2)
        self.check(["short_runs"], loop=early, entry_overhead_uops=13, short_exit_uops=2, peel_turns=0)  # nothing peeled: then they pay it all
        self.check([], peel_turns=0)  # a fold that reads everything
        self.check(["short_runs"], loop=dict(depth=2), entry_overhead_uops=11)
        self.check([], loop=dict(depth=2), entry_overhead_uops=10)

    def test_parsers(self):
        for kind, more in (("state_skip", {}), ("prefix_xor", dict(states_replaced=2))):
            early = dict(data_dependent_exit=True, **more)
            self.check([], kind, loop=dict(early, idle_bytes=64))
            self.check(["short_runs"], kind, loop=dict(early, idle_bytes=63))
            self.check(["short_runs"], kind, loop=dict(early, idle_bytes=None))
            for name, least in (("again", 8), ("long", 16)):  # when a loop tries again, see evis_seq_parsers.cpp
                self.check([], kind, loop=dict(early, idle_bytes=250), params={name: least + 1})
                for value in (0, least - 1, None, str(least), True):
                    self.check(["short_runs"], kind, loop=dict(early, idle_bytes=250), params={name: value})
            self.check([], kind, loop=dict(early, idle_bytes=250), params=dict(pause=0))  # nobody writes or reads that one
        self.check(["short_runs"], "prefix_xor", loop=dict(data_dependent_exit=True, idle_bytes=250, states_replaced=1))

    def test_code_size(self):
        """No size is too much by itself: a kernel has to gain what its size costs. 8 times as fast with 2346 bytes is 1.5 times."""
        many, only = dict(function_loops=2), ["code_size"]
        for bytes_, ok in ((161, True), (1100, True), (2346, True), (2347, False), (9000, False)):
            self.check([] if ok else only, loop=many, code_size_bytes=bytes_, peel_turns=0)
            self.check([], code_size_bytes=bytes_)  # the only loop of its function
        self.check([], loop=many, code_size_bytes=9000, outlined=True, peel_turns=0)  # the size of a helper that nobody has weighed
        self.check(only, loop=many, code_size_bytes=9000, outlined=True, peel_turns=0, inline_bytes=24, helper_bytes=17750)
        self.check([], loop=many, code_size_bytes=9000, outlined=True, peel_turns=0, inline_bytes=24, helper_bytes=17700)
        # Big32x40::mul_pow2 has 162 bytes, two more than the old limit.
        c = CostVector(**{**GOOD, "code_size_bytes": 162})
        self.assertAlmostEqual(arbiter.size_factor(c), 0.9377, 4)
        self.check([], loop=many, code_size_bytes=162, scalar_uops_per_turn=3.3, kernel_uops_per_turn=2, entry_overhead_uops=1)
        self.check(only, loop=many, code_size_bytes=162, scalar_uops_per_turn=3.1, kernel_uops_per_turn=2, entry_overhead_uops=1)
        # A kernel that is too slow anyway is not called too large as well.
        self.check(["steady_state"], loop=many, code_size_bytes=9000, peel_turns=0, scalar_uops_per_turn=2.9, kernel_uops_per_turn=2, entry_overhead_uops=1)
        # And copies of turns have a limit of their own, however fast the kernel is.
        self.check([], loop=many, code_size_bytes=arbiter.COPIES_MAX, scalar_uops_per_turn=16)
        self.check(only, loop=many, code_size_bytes=arbiter.COPIES_MAX + 1, scalar_uops_per_turn=16)
        self.check(only, loop=many, code_size_bytes=24, outlined=True, inline_bytes=arbiter.COPIES_MAX + 1, scalar_uops_per_turn=16)

    def test_copies_behind_a_run(self):
        """csv_core, `Reader::read_field`: 8 copies in front of the gate and 8 behind a run. The limit is for the first ones, the second ones only cost score."""
        loop = dict(function_loops=2, depth=2, data_dependent_exit=True, idle_bytes=240, states_replaced=3)
        csv = dict(scalar_uops_per_turn=18.5, kernel_uops_per_turn=0.46875, entry_overhead_uops=21, short_exit_uops=0, min_turns=16, code_size_bytes=24, outlined=True)
        for kind in ("state_skip", "prefix_xor"):
            self.check([], kind, loop=loop, inline_bytes=1800, **csv)
            self.check([], kind, loop=loop, inline_bytes=2 * arbiter.COPIES_MAX, **csv)
            self.check(["code_size"], kind, loop=loop, inline_bytes=2 * arbiter.COPIES_MAX + 2, **csv)
        self.check(["code_size"], loop=dict(function_loops=2), code_size_bytes=24, outlined=True, inline_bytes=1800, scalar_uops_per_turn=16)

    def test_size_factor(self):
        c = CostVector(**GOOD)
        size = lambda **k: arbiter.size_factor(dataclasses.replace(c, **k))  # noqa: E731
        self.assertEqual([size(code_size_bytes=n) for n in (0, 128, 640, 1664)], [1, 1, 0.5, 0.25])
        self.assertEqual([size(helper_bytes=n) for n in (0, 4096, 12288)], [1, 0.5, 0.25])
        self.assertEqual(size(code_size_bytes=9999, inline_bytes=640, helper_bytes=4096), 0.25)
        self.assertEqual(size(code_size_bytes=9999, inline_bytes=0), 1)
        falls = [size(code_size_bytes=n, helper_bytes=n) for n in range(0, 5000, 7)]
        self.assertEqual(falls, sorted(falls, reverse=True))
        for bad in (dict(inline_bytes=-1), dict(helper_bytes=None), dict(helper_bytes=float("inf")), dict(spill_ops="1"), dict(slp_uops=-0.5), dict(has_runtime_backoff=1)):
            self.assertRaises(ValueError, size, **bad)
        old = CostVector(9, 2, 8, 0, 16, 100, True, False, 2)  # planners give these by position
        self.assertEqual((old.inline_bytes, old.helper_bytes, old.has_runtime_backoff, old.spill_ops, old.slp_uops, old.short_exit_uops), (None, 0, False, 0, None, 2))

    def test_backoff(self):
        """A parser that keeps count of its tries may come back at once and after any run, and data may choose what a kernel keeps if that one notices when it does not pay"""
        for kind, more in (("state_skip", {}), ("prefix_xor", dict(states_replaced=2))):
            loop = dict(data_dependent_exit=True, idle_bytes=250, **more)
            for params in (dict(again=1), dict(again=7, long=None), dict(again=1, long=0)):
                self.check(["short_runs"], kind, loop=loop, params=params)
                self.check([], kind, loop=loop, params=params, has_runtime_backoff=True)
            for again in (0, None, "1", True):
                self.check(["short_runs"], kind, loop=loop, params=dict(again=again), has_runtime_backoff=True)
        for params, evidence, ok in ((dict(dynout=dict(mode="compact")), {}, False), (dict(dynout=dict(mode="expand")), {}, True), (dict(dynout=dict(mode="copy")), {}, True),
                                     (dict(walker=1), dict(cursors=1), False), (dict(walker=1), dict(cursors=0), True), ({}, dict(cursors=1), True)):
            for backoff in (False, True):
                c = dataclasses.replace(cand("lanes", params=params, cost=dict(has_runtime_backoff=backoff)), evidence=evidence)
                self.assertEqual(self.failed(c), [] if ok or backoff else ["steady_state"], (params, evidence, backoff))

    def test_llvm_vectorized(self):
        v = dict(llvm_vectorized=True)
        for kind in ("pixel", "hex_decode", "hex_encode", "crc_fold", "crc32c", "adler4"):
            self.check([], kind, loop=v)
        for kind in ("lanes", "copy", "scan", "limbs"):
            self.check(["llvm_vectorized"], kind, loop=v)
        self.check([], loop=dict(v, tables=1))
        self.check(["llvm_vectorized"], "scan", loop=dict(v, tables=1))

    def test_regressions_of_wave_d(self):
        """The five losses that the blueprint names, each with the shape that lost."""
        self.check(["steady_state", "short_runs"], "scan", loop=dict(depth=2, data_dependent_exit=True), scalar_uops_per_turn=4, kernel_uops_per_turn=2.2, peel_turns=0)  # qoi_decode
        # yazi_decompress lost its hints to copy kernels. Their size alone does not refuse them any more, see `Conflicts.test_kernels_or_hints`.
        self.check([], "copy", loop=dict(function_loops=5), code_size_bytes=1100)
        self.check(["code_size"], "copy", loop=dict(function_loops=5), code_size_bytes=1100, scalar_uops_per_turn=4)
        self.check(["short_runs"], "state_skip", loop=dict(data_dependent_exit=True, idle_bytes=66), peel_turns=0)  # urlencoding, no peel
        self.check(["short_runs"], "prefix_xor", loop=dict(data_dependent_exit=True, idle_bytes=200, states_replaced=1))  # http
        self.check(["breakeven"], "vec_prefix", loop=dict(max_turns=32), scalar_uops_per_turn=3, kernel_uops_per_turn=1.5, entry_overhead_uops=26, min_turns=8)  # 8 to 32 elements

    def test_no_proof_no_candidate(self):
        for bad in (dict(proof=" "), dict(hook="Late"), dict(cost=dict(entry_overhead_uops=float("nan"))), dict(cost=dict(min_turns=-1)), dict(params=dict(x=0.5))):
            with self.assertRaises(ValueError):
                cand("lanes", **bad)
        with self.assertRaises(ValueError):
            cand("map_synth", engine="evis_vec")
        with self.assertRaises(ValueError):
            dataclasses.replace(cand("lanes"), cost=None)


class Conflicts(unittest.TestCase):
    def test_special_kernels_win(self):
        weak, strong = dict(scalar_uops_per_turn=3), dict(scalar_uops_per_turn=80)
        for kind in ("hex_decode", "hex_encode", "pixel"):
            for a, b in ((weak, strong), (strong, weak), ({}, {})):
                self.assertEqual(winners(cand("lanes", cost=b), cand(kind, cost=a)), [kind])
        for kind in ("lanes", "pixel", "hex_decode", "crc32c", "scan", "state_skip", "limbs"):
            self.assertEqual(winners(cand(kind, cost=strong), cand("crc_fold", cost=weak)), ["crc_fold"])
        # What was beaten that way does not come back through a third one.
        self.assertEqual(winners(cand("lanes", cost=strong), cand("hex_decode", cost=weak), cand("scan", cost=dict(scalar_uops_per_turn=5))), ["scan"])

    def test_a_loser_at_the_gates_beats_nobody(self):
        self.assertEqual(winners(cand("lanes"), cand("hex_decode", cost=dict(scalar_uops_per_turn=1))), ["lanes"])

    def test_score_then_tie(self):
        self.assertEqual(winners(cand("scan"), cand("state_skip", cost=dict(entry_overhead_uops=9))), ["scan"])
        self.assertEqual(winners(cand("scan", cost=dict(entry_overhead_uops=9)), cand("state_skip")), ["state_skip"])
        order = ["crc_fold", "crc32c", "crc32c_step", "limbs", "adler4", "hex_decode", "hex_encode", "pixel", "lanes", "copy", "prefix_xor", "state_skip", "scan", "vec_prefix"]
        for a, b in itertools.combinations(order, 2):
            self.assertEqual(winners(cand(b), cand(a)), [a])

    def test_loops_are_told_apart(self):
        self.assertEqual(len(winners(cand("lanes", header=1), cand("scan", header=2), cand("scan", "g", header=1), cand("scan", header=1, hook="VectorizerStart"))), 4)

    def test_parser_runs(self):
        run = lambda ways, uops=8.0, **p: cand("state_skip", params=dict(ways=ways, **p), cost=dict(scalar_uops_per_turn=uops))  # noqa: E731
        four = [run(str(i), 8 + i) for i in range(4)]
        self.assertEqual(verdicts(*four), ["accepted"] * 4)
        r = arbiter.arbitrate([*four, run("4", 20)])
        self.assertEqual([d.verdict for d in r.decisions], ["superseded", *["accepted"] * 4])
        self.assertIn("more than 4 runs", r.decisions[0].reason)
        plan, _ = arbiter.make_plan(r, VEC, SEQ)
        self.assertEqual((len(plan["stage2_lowering"]), ps.crowded(plan)), (4, {}))
        self.assertEqual(sorted(verdicts(run("0", 9), run("1", loads=["9:0"]), run("2"))), ["accepted", "accepted", "superseded"])
        self.assertEqual(verdicts(run("0", 9), run("0", set="e" * 64)), ["accepted", "superseded"])  # the same way twice
        self.assertEqual(winners(*four, cand("crc_fold")), ["crc_fold"])
        self.assertEqual(winners(*four, cand("prefix_xor", cost=dict(scalar_uops_per_turn=30))), ["prefix_xor"])

    def test_nested_loops(self):
        inner = dict(depth=3, parents=(1, 4))
        r = arbiter.arbitrate([cand("scan", header=9, loop=inner), cand("lanes", header=1)])
        self.assertEqual([d.verdict for d in r.decisions], ["superseded_by_outer", "accepted"])
        self.assertIn("evis_vec:lanes f#1", r.decisions[0].winner)
        self.assertEqual(verdicts(cand("scan", header=9, loop=inner), cand("lanes", header=1, cost=dict(scalar_uops_per_turn=1))), ["accepted", "margin_rejected"])
        self.assertEqual(verdicts(cand("scan", header=9, loop=inner), cand("lanes", "g", header=1)), ["accepted"] * 2)
        # Three deep: the one in the middle is dropped, and must not drop anybody itself.
        chain = [cand("scan", header=9, loop=inner), cand("scan", header=4, loop=dict(depth=2, parents=(1,))), cand("scan", header=1)]
        for cs in itertools.permutations(chain):
            self.assertEqual({d.candidate.header_block for d in arbiter.arbitrate(cs).accepted}, {1})

    def test_hints(self):
        edge = lambda header, name, parents=(), **p: cand("edge", header=header, loop=dict(parents=parents), params=dict(id=name, **p))  # noqa: E731
        r = arbiter.arbitrate([cand("lanes", header=7), edge(7, "a"), edge(9, "b", (7,)), edge(3, "c"), edge(-1, "d"), cand("bit", header=7, params=dict(id="e")), edge(3, "x", requires=["a"]), edge(3, "y", requires=["x"]),
                               edge(3, "z", requires=["c"]), cand("edge", "g", header=7), cand("edge", header=7, hook="VectorizerStart")])
        # The kernel in f has the fingerprint of f without hints, so there is no hint in f, wherever it would be. At another hook there is no such kernel.
        self.assertEqual([d.verdict for d in r.decisions], ["accepted", *["inside_replaced_loop"] * 8, "accepted", "accepted"])
        self.assertEqual({d.winner for d in r.decisions if d.verdict == "inside_replaced_loop"}, {"evis_vec:lanes f#7"})
        r = arbiter.arbitrate([edge(3, "c"), edge(-1, "d"), edge(3, "x", requires=["a"]), edge(3, "y", requires=["x"]), edge(3, "z", requires=["c"]), cand("edge", "g", header=7), cand("lanes", "h")])
        self.assertEqual([d.verdict for d in r.decisions], ["accepted", "accepted", "requires_dropped_hint", "requires_dropped_hint", "accepted", "accepted", "accepted"])
        plan, named = arbiter.make_plan(r, VEC, SEQ)
        self.assertEqual([[h["id"] for h in e["hints"]] for e in plan["stage1_hints"]], [["c", "d", "z"], ["hedge7"]])
        self.assertEqual([e["function"] for e in plan["stage1_hints"]], ["f", "g"])
        self.assertNotIn("blocks", plan["stage1_hints"][0]["hints"][0])
        self.assertEqual(named[0].entry_id, "hint_0001")

    def test_version(self):
        low = dict(scalar_uops_per_turn=2.4, kernel_uops_per_turn=1.2)  # score 1.6
        self.assertEqual(winners(cand("lanes"), cand("version")), ["lanes"])
        self.assertEqual(winners(cand("lanes", cost=low), cand("version")), ["version"])
        self.assertEqual(winners(cand("lanes", cost=low)), ["lanes"])
        self.assertEqual(winners(cand("lanes", cost=low), cand("version", header=8)), ["version"])  # it cannot have both, and 1.6 is not enough to do without hints
        self.assertEqual(winners(cand("lanes", cost=low), cand("version", "g", header=8)), ["lanes", "version"])
        self.assertEqual(winners(cand("lanes", cost=low), cand("version"), cand("edge")), ["version", "edge"])
        # A loop that gets a second version instead of a kernel does not count as replaced. The kernel inside it wins, and then there are no hints.
        self.assertEqual(winners(cand("lanes", cost=low), cand("version"), cand("edge"), cand("scan", header=9, loop=dict(parents=(7,)))), ["scan"])
        # With a kernel elsewhere in the function the second version is out of the question, and the weak kernel is better than nothing.
        self.assertEqual(winners(cand("lanes", cost=low), cand("version"), cand("scan", header=12)), ["lanes", "scan"])
        self.assertEqual(winners(cand("lanes", cost=low), cand("version"), cand("scan", header=12, hook="VectorizerStart")), ["version", "scan"])
        # An outer kernel takes both.
        self.assertEqual(winners(cand("lanes", header=1), cand("version", loop=dict(parents=(1,))), cand("scan", loop=dict(parents=(1,)))), ["lanes"])

    def test_kernels_or_hints(self):
        """A function has kernels or hints. Which of them is a sum over the function, and one weak kernel does not take the hints of a decompressor away."""
        edges = lambda n, header, **loop: [cand("edge", header=header, loop=loop, params=dict(id=f"e{header}.{i}", to=i)) for i in range(n)]  # noqa: E731
        seen = lambda freq, turns=32: dict(header_freq_milli=freq, backedge_ppm=round(1e6 * (1 - 1 / turns)))  # noqa: E731

        def outcome(*cs):
            said = arbiter.arbitrate(cs).decisions
            return [d.verdict for d in said if d.candidate.replaces], {d.verdict for d in said if not d.candidate.replaces}
        kept, gone = (["accepted"], {"inside_replaced_loop"}), (["superseded"], {"accepted"})
        # Nobody knows how often: the best score decides.
        for scalar, want in ((4.99, gone), (5.0, kept)):  # an entry of 8 uops takes a fifth of it
            self.assertEqual(outcome(cand("copy", cost=dict(scalar_uops_per_turn=scalar)), *edges(9, 3)), want)
        self.assertEqual(outcome(cand("copy", cost=dict(scalar_uops_per_turn=2)), cand("scan", header=12), *edges(1, 3)), (["accepted"] * 2, {"inside_replaced_loop"}))
        # Known: 32 turns, 7 uops saved in each, 8 for the entry. That is 216 uops in a call.
        k = cand("copy", loop=seen(32000))
        self.assertAlmostEqual(arbiter.kernel_gain(k), 216, 2)
        for n, want in ((6, kept), (7, gone)):
            self.assertEqual(outcome(k, *edges(n, 3, **seen(32000))), want, n)  # as hot as the kernel, one uop for each edge
        self.assertEqual(outcome(k, *edges(200, 3)), kept)  # in no loop: once in a call
        self.assertEqual(outcome(k, *edges(1, 3, **seen(1024000))), gone)  # one hint in a hotter loop
        self.assertEqual(outcome(cand("copy", loop=dict(seen(32000), has_pgo=True)), *edges(1, 3, **seen(1024000))), gone)
        self.assertEqual(outcome(cand("copy", loop=seen(32000, 1)), *edges(1, 3)), gone)  # entered again for every turn, it loses 1 uop
        # A large kernel gains less. Halved it is worth 104, and four hints 128.
        self.assertEqual(outcome(cand("copy", loop=seen(32000), cost=dict(code_size_bytes=640)), *edges(3, 3, **seen(32000))), kept)
        self.assertEqual(outcome(cand("copy", loop=seen(32000), cost=dict(code_size_bytes=640)), *edges(4, 3, **seen(32000))), gone)
        # Tables and second versions take out two uops, and the same hints in another module are the same hints.
        table = [cand("table", header=3, loop=seen(32000), params=dict(id=f"t{i}"), module=m) for i in range(3) for m in ("m", "n")]
        self.assertEqual(outcome(k, *table), kept)
        self.assertEqual(outcome(k, *table, cand("table", header=3, loop=seen(32000), params=dict(id="t3"))), gone)
        # One kernel of two without numbers: the score again. And another function, or another hook, has nothing to do with it.
        self.assertEqual(outcome(k, cand("scan", header=12), *edges(9, 3, **seen(32000))), (["accepted"] * 2, {"inside_replaced_loop"}))
        self.assertEqual(outcome(k, cand("edge", "g", header=3, loop=seen(10**9)), cand("edge", header=3, hook="VectorizerStart", loop=seen(10**9))), (["accepted"], {"accepted"}))

    def test_when_the_hints_win(self):
        """All kernels of the function go, also those that lost to one of them or lay inside of one, and the record says why. The other stages do not notice."""
        low = dict(scalar_uops_per_turn=3)
        cs = [cand("lanes", header=1, cost=low), cand("copy", header=1, cost=dict(scalar_uops_per_turn=2.5)), cand("scan", header=9, cost=low, loop=dict(parents=(1,))), cand("lanes", header=12, cost=low),
              cand("scan", header=14, cost=dict(scalar_uops_per_turn=1)), cand("edge", header=1), cand("bit", header=9, params=dict(requires=["hedge1"])), cand("anti_slp", header=1, params=dict(widths=[64], mode="suppress_64"))]
        r = arbiter.arbitrate(cs)
        self.assertEqual([d.verdict for d in r.decisions], ["superseded"] * 4 + ["margin_rejected"] + ["accepted"] * 3)
        for d in r.decisions[:4]:
            self.assertEqual(d.winner, "evis_hints:bit f#9")
            self.assertIn("the hints of this function are worth more: the best kernel scores 2.40, 4 needed to do without 2 hints", d.reason)
        plan, _ = arbiter.make_plan(r, VEC, SEQ)
        self.assertEqual((len(plan["stage2_lowering"]), len(plan["stage1_hints"][0]["hints"]), len(plan["stage3_anti_slp"])), (0, 2, 1))
        for _ in range(5):
            random.shuffle(cs)
            self.assertEqual(arbiter.make_plan(arbiter.arbitrate(cs), VEC, SEQ)[0], plan)

    def test_other_stages(self):
        slp = cand("anti_slp", header=-1, params=dict(widths=[64], mode="suppress_64"))
        guard = cand("apart_guard", params=dict(id="f#0", draft_sha256=VEC, noalias=[0]))
        self.assertEqual(verdicts(cand("lanes"), slp, guard), ["accepted"] * 3)
        self.assertEqual(verdicts(cand("pixel", "", -1), cand("pixel", "", -1, params=dict(asm="nop\nret")), cand("pixel", "", -1, params=dict(formula="g"))).count("accepted"), 2)

    def test_duplicates(self):
        r = arbiter.arbitrate([cand("lanes", module="cgu.1"), cand("lanes", module="cgu.0")])
        self.assertEqual([d.verdict for d in r.decisions], ["duplicate", "accepted"])
        self.assertEqual(verdicts(cand("edge", module="cgu.1"), cand("edge", module="cgu.0")), ["accepted"] * 2)  # the plan names the module of a hint

    def test_order_does_not_matter(self):
        rng, cs = random.Random(1), []
        for kind in ("lanes", "pixel", "scan", "hex_decode", "crc_fold", "state_skip", "edge", "version", "copy"):
            for header, parents in ((1, ()), (4, (1,)), (9, (1, 4)), (12, ())):
                cs.append(cand(kind, header=header, loop=dict(parents=parents), cost=dict(scalar_uops_per_turn=rng.choice((1.2, 2.2, 8, 8, 20))) if kind not in ("edge", "version") else None))
        first = arbiter.make_plan(arbiter.arbitrate(cs), VEC, SEQ)[0]
        self.assertEqual(ps.crowded(first), {})
        for _ in range(30):
            rng.shuffle(cs)
            r = arbiter.arbitrate(cs)
            self.assertEqual(len(r.decisions), len(cs))
            self.assertEqual(arbiter.make_plan(r, VEC, SEQ)[0], first)

    def test_both_files(self):
        with tempfile.TemporaryDirectory() as d:
            r = arbiter.arbitrate([cand("lanes"), cand("scan"), cand("copy", header=3, cost=dict(scalar_uops_per_turn=1)), cand("edge", "g", header=2)])
            plan = arbiter.write(f"{d}/evis_plan.json", r, VEC, SEQ, b"k" * 32)
            self.assertEqual(ps.read_plan(f"{d}/evis_plan.json"), plan)
            side = json.loads(Path(d, "evis_plan.proofs.json").read_text())
            self.assertEqual(side["plan_sha256"], plan["digests"]["plan_sha256"])
            self.assertTrue(ps.check_hmac(plan, b"k" * 32, side["plan_hmac"]))
            said = side["arbiter_decisions"]
            self.assertEqual([x["verdict"] for x in said], ["accepted", "superseded", "margin_rejected", "accepted"])
            self.assertEqual([x["entry"] for x in said], ["low_0001", None, None, "hint_0001"])
            self.assertEqual(said[1]["winner"], "evis_vec:lanes f#7")
            self.assertEqual([len(x.get("gates", ())) for x in said], [5, 5, 5, 0])
            self.assertEqual(said[2]["cost"]["steady_speedup"], 1.0)
            self.assertEqual(set(side["evidence"]), {x["proof"] for x in said})


class Adapters(unittest.TestCase):
    """Plans as the older planners write them: their own `write_plan` makes the files."""

    def setUp(self):
        self.d = Path(self.enterContext(tempfile.TemporaryDirectory()))

    BASE = dict(function="f", ir=IR, region="f#L7", header=7)
    SCAN = dict(BASE, hook="optimizer_early", kind="scan", **{"class": "eq1"}, tables="22" * 16, loads="7:0", every_turn=1, peel=8, min=32, proof="1" * 64)
    CRC = dict(BASE, header=9, hook="vectorizer_start", kind="crc_fold", loads="9:0", width=32, order="lsb", poly="edb88320", min=64, proof="2" * 64)
    HEX = dict(BASE, header=11, hook="optimizer_early", kind="hex_decode", loads="11:0,11:1", min=16, proof="3" * 64)

    def x86(self, *entries):
        from pare_opt_x86 import kernels
        kernels.write_plan(self.d / "x86.json", entries or [self.SCAN, self.CRC, self.HEX])
        return self.d / "x86.json"

    def lanes(self, **more):
        from pare_opt_x86_ext import kernels
        e = dict(self.BASE, header=11, kind="lanes", lanes=16, turn=VEC, proof="4" * 64, **more)
        kernels.write_plan(self.d / "ext.json", [e])
        (self.d / "ext.proofs.json").write_text(json.dumps({"entries": {e["proof"]: {"steps": 14, "cost": 1.4, "proofs": [{"name": "order"}]}}, "loops": []}))
        return self.d / "ext.json"

    def parsers(self):
        from pare_opt_parsers import kernels
        tuning = dict(peel=8, again=8, long=16, min=16)
        run = lambda ways, proof: dict(self.BASE, kind="run", **{"class": "nib"}, tables="00" * 16, set="f" * 60 + "0000", loads="7:0", ways=ways, fold=1, **tuning, proof=proof * 64)  # noqa: E731
        bits = dict(self.BASE, header=20, kind="bits", loads="20:0", phis="1,2", layers=2, codes="0,1", states="0,1;1,0", fold=1, **tuning, proof="7" * 64)
        kernels.write_plan(self.d / "par.json", [run("0", "5"), run("1", "6"), bits])
        (self.d / "par.proofs.json").write_text(json.dumps({"7" * 64: {"marks": {"0": "22 5b-5d", "1": "empty"}}}))
        return self.d / "par.json"

    def contracts(self):
        at = lambda header, depth, **m: {"kind": "loop", "metadata": dict(function="f", hook="optimizer_early", header_block=header, depth=depth, innermost=True, instructions=20, source=f"a.rs:{header}", module="m", **m),  # noqa: E731
                                         "trip": {"constant_max": None if header != 11 else "9"}, "footprint": {"ranges": [{"kind": "lut"}, {"kind": "affine"}]}}
        (self.d / "c").mkdir()
        lines = [at(2, 1), at(7, 2, parent_header=2), at(11, 1), {"schema": "pare.llvm_post_opt.v1", "function": "f", "vectorized_loops": 1, "loops": [{"kind": "vector", "source": "a.rs:11"}]}]
        (self.d / "c/m.jsonl").write_text("\n".join(map(json.dumps, lines)))
        return self.d / "c"

    def test_x86(self):
        scan, crc, hexd = adapters.from_x86(self.x86())
        self.assertEqual([c.plan_kind for c in (scan, crc, hexd)], ["seq_scan", "seq_crc_fold", "seq_hex_decode"])
        self.assertEqual((scan.params["loads"], scan.params["min"], scan.params["tables"]), (["7:0"], 32, "22" * 16))
        self.assertEqual({k: crc.params[k] for k in ("width", "order", "poly", "min", "loads")}, dict(width=32, order="lsb", poly="edb88320", min=64, loads=["9:0"]))
        self.assertEqual((crc.plan_hook, hexd.params["loads"], scan.ir_fingerprint), ("vectorizer_start", ["11:0", "11:1"], IR))
        self.assertTrue(scan.loop.data_dependent_exit)
        self.assertEqual((scan.loop.idle_bytes, crc.loop.idle_bytes, hexd.loop.idle_bytes), (255, None, None))  # what a search skips is counted from its tables

    def test_facts_of_the_contracts(self):
        loops = adapters.Loops(self.contracts())
        scan, _, hexd = adapters.from_x86(self.x86(), loops)
        self.assertEqual((scan.loop.depth, scan.loop.parents, scan.loop.function_loops, scan.loop.llvm_vectorized), (2, (2,), 3, False))
        self.assertEqual((hexd.loop.llvm_vectorized, hexd.loop.max_turns, hexd.loop.tables), (True, 10, 1))
        self.assertEqual(scan.cost.scalar_uops_per_turn, 10)

    def test_ext_and_conflict(self):
        r = arbiter.arbitrate(adapters.collect(x86=self.x86(self.HEX), x86_ext=self.lanes()))
        self.assertEqual([d.candidate.plan_kind for d in r.accepted], ["seq_hex_decode"])
        c, = adapters.from_x86_ext(self.lanes())
        self.assertEqual((c.params, c.cost.steady), (dict(lanes=16, turn_sha256=VEC), 10))
        (self.d / "ext.proofs.json").unlink()
        self.assertRaises(adapters.AdapterError, adapters.from_x86_ext, self.d / "ext.json")

    def test_parsers(self):
        a, b, bits = adapters.from_parsers(self.parsers())
        self.assertEqual((a.plan_kind, a.loop.idle_bytes, a.params["again"], a.params["long"], a.params["loads"], a.params["ways"], b.params["ways"]), ("seq_parser_run", 240, 8, 16, ["7:0"], "0", "1"))
        self.assertEqual((bits.plan_kind, bits.loop.idle_bytes, bits.loop.states_replaced), ("seq_parser_bits", 252, 2))
        # 189 bytes and nothing known about the function, so it counts as one with several loops. There the plugin makes a function of the kernel.
        self.assertEqual((a.cost.outlined, a.loop.function_loops > 1, winners(a, b)), (True, True, ["state_skip"] * 2))
        # Who stops in the copied turns pays nothing. In the function are the way out, 8 copies in front and 8 behind a run, of 8 uops each. The kernel is somewhere else.
        self.assertEqual((a.cost.short_exit_uops, a.cost.inline_bytes, a.cost.helper_bytes, a.cost.code_size_bytes), (0, 24 + 16 * 8 * 6, 189, 24))
        self.assertEqual((bits.cost.short_exit_uops, bits.cost.inline_bytes, bits.cost.helper_bytes), (0, 24 + adapters._copies(16, 9), 420))
        for size, copies in ((96, 16), (97, 0)):  # the plugin does not copy a turn of more than 96 instructions
            c = self.contracts().rename(self.d / f"c{size}")
            (c / "m.jsonl").write_text((c / "m.jsonl").read_text().replace('"instructions": 20', f'"instructions": {size}'))
            a = adapters.from_parsers(self.d / "par.json", adapters.Loops(c))[0]
            self.assertEqual(a.cost.inline_bytes, 24 + adapters._copies(copies, size / 2))

    def test_backoff_in_a_plan(self):
        """`first`, `ask` and `cap` go from an older plan into the new one as they are. Without them nothing changes"""
        from pare_opt_parsers import kernels as parsers
        from pare_opt_x86 import kernels
        for more in ({}, dict(first=8, ask=8, cap=64), dict(ask=0), dict(cap=64)):
            (scan,) = adapters.from_x86(self.x86(dict(self.SCAN, **more)))
            self.parsers()
            runs = [{k: x for k, x in e.items() if k != "digest"} for e in json.loads((self.d / "par.json").read_text())["entries"]]
            parsers.write_plan(self.d / "par.json", [{**e, **more} for e in runs])
            for c in (scan, *adapters.from_parsers(self.d / "par.json")):
                self.assertEqual(({k: c.params[k] for k in adapters.BACKOFF if k in c.params}, c.cost.has_runtime_backoff), (more, bool(more)), c.label)
        for bad in (True, "8", -1, 1.5):
            kernels.write_plan(self.d / "bad.json", [dict(self.SCAN, ask=bad)])
            with self.assertRaisesRegex(adapters.AdapterError, "ask is not a number"):
                adapters.from_x86(self.d / "bad.json")

    def test_pixel(self):
        asm = "vmovdqa ymm1, [rip + .Lk0]\n.p2align 6\n.Lround:\nvmovdqu ymm0, [rsi]\nadd rsi, 32\nsub rdx, 16\njne .Lround\nvzeroupper\nret\n.Lk0:\n.byte 1\n"
        self.assertEqual(adapters._asm_loop(asm), (4, 7))
        e = dict(formula="u8*1[0] -> u8*1[0] ; 0.0 = <3*u8:0.0>", asm=asm, proof="8" * 64, min=24)
        e["digest"] = sha(f"{e['formula']}\n{e['asm']}\n{e['proof']}\n{e['min']}")
        (self.d / "p.json").write_text(json.dumps({"version": 1, "kernels": [e]}))
        (self.d / "s.jsonl").write_text(json.dumps(dict(formula=e["formula"], module="m", function="f", header=7, ir=IR)) + "\n")
        table, = adapters.from_pixel(self.d / "p.json")
        bound, = adapters.from_pixel(self.d / "p.json", self.d / "s.jsonl")
        self.assertEqual((table.section, bound.section, bound.plan_kind, bound.header_block, table.params["min"]), ("pixel_kernels", "stage2_lowering", "vec_pixel", 7, 24))
        self.assertTrue(table.cost.outlined)
        (self.d / "p.json").write_text(json.dumps({"version": 1, "kernels": [{**e, "min": 8}]}))
        self.assertRaises(adapters.AdapterError, adapters.from_pixel, self.d / "p.json")

    def test_hints(self):
        hints = [dict(id="h1", kind="edge", block=4, to=9, tests="icmp ult i64", requires=[], loop=dict(header=3, depth=1), region="f#L3", contract="x", claims=["c"], solver_goals=2, rewritten=0),
                 dict(id="h2", kind="version", block=3, tests="loop of 5", loop=dict(header=3, depth=1), ways=[], guard=[], first=2, requires=["guard"], region="f#L3", contract="x", claims=["d"], solver_goals=1, rewritten=0)]
        text = json.dumps({"schema": "pare.opt_hints.v1", "sha256": "0" * 64, "functions": [dict(module="crate.cgu", function="f", fingerprint=IR, blocks=34, hints=hints)]}, indent=1) + "\n"
        (self.d / "h.json").write_text(text.replace("0" * 64, sha(text), 1))
        plan, _ = adapters.export(self.d / "out.json", hints=self.d / "h.json")
        e, = plan["stage1_hints"]
        self.assertEqual((e["module"], e["blocks"], e["ir_sha256"], [h["id"] for h in e["hints"]]), ("crate.cgu", 34, IR, ["h1", "h2"]))
        self.assertEqual(e["hints"][0], {k: v for k, v in hints[0].items() if k not in ("region", "contract", "claims", "solver_goals", "rewritten")})
        (self.d / "h.json").write_text((self.d / "h.json").read_text().replace('"to": 9', '"to": 8'))
        self.assertRaises(adapters.AdapterError, adapters.from_hints, self.d / "h.json")

    def test_guards(self):
        loops = [dict(id="foo#0", digest=VEC, noalias=[0, 1], proof="9" * 64)]
        text = SEQ + "\n" + f"foo#0 {VEC} {'9' * 64} 0 1\n"
        (self.d / "g.json").write_text(json.dumps(dict(version=1, module=SEQ, digest=sha(text), loops=loops)))
        (self.d / "draft.json").write_text(json.dumps(dict(loops=[dict(id="foo#0", function="foo", header_block=2, digest=VEC)])))
        plan, _ = adapters.export(self.d / "out.json", guard=self.d / "g.json", draft=self.d / "draft.json")
        e, = plan["stage0_clang_guards"]
        self.assertEqual({k: e[k] for k in e if k != "sha256"}, dict(id="foo#0", module_sha256=SEQ, function="foo", header=2, draft_sha256=VEC, noalias=[0, 1], proof="bitwuzla+z3:" + "9" * 64))

    def test_export_and_back(self):
        paths = dict(x86=self.x86(), x86_ext=self.lanes(), parsers=self.parsers())
        plan, r = adapters.export(self.d / "evis_plan.json", **paths)
        self.assertEqual(ps.read_plan(self.d / "evis_plan.json"), plan)
        self.assertEqual(ps.crowded(plan), {})
        self.assertEqual(len(r.decisions), 7)
        kept = adapters.survivors(paths["x86"], r)
        self.assertEqual({(e["header"], e["kind"]) for e in kept}, {(d.candidate.header_block, d.candidate.kind) for d in r.accepted if d.candidate.kind in ("scan", "crc_fold", "hex_decode")})
        self.assertEqual({e["header"] for e in kept if e["kind"] == "hex_decode"}, {11})
        from pare_opt_x86 import kernels
        kernels.write_plan(self.d / "back.json", kept)
        self.assertEqual(len(adapters.from_x86(self.d / "back.json")), len(kept))

    def test_changed_plans_are_refused(self):
        text = self.x86().read_text()
        for a, b in (('"min": 32', '"min": 31'), ('"peel": 8', '"peel": 0'), ('"digest": "', '"digest": "0'), ('"kernels": "', '"kernels": "0')):
            self.assertIn(a, text)
            (self.d / "x86.json").write_text(text.replace(a, b, 1))
            self.assertRaises(adapters.AdapterError, adapters.from_x86, self.d / "x86.json")


class Result:
    def __init__(self, returncode=0, stdout=b"", stderr=b""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def elf(kind=1):
    import struct
    return b"\x7fELF\x02\x01\x01" + bytes(9) + struct.pack("<HHIQQQIHHHHHH", kind, 62, 1, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0)


class FakeBackend:
    name, flags, plugins = "fake", ["-Zllvm-plugins=/fake.so"], []
    said = [dict(action="lowered", function="f", kind="vec_lanes", region="r")]

    def survey_env(self, work):
        return {"EVIS_SURVEY": work / "survey"}

    def apply_env(self, work, result):
        return {"EVIS_PLAN": work / "evis_plan.json"}

    def log(self, work):
        return self.said


class Command(unittest.TestCase):
    def setUp(self):
        self.d = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def call(self, *argv, env=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch.dict(os.environ, env or {}):
            try:
                code = cli.main([str(a) for a in argv])
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_who_calls(self):
        for argv in (["/x/bin/rustc", "-vV"], ["rustc"], ["rustc.exe", "--print=cfg"], ["/x/clippy-driver", "/x/rustc", "-vV"], ["my-wrapper", "--crate-name", "a"], ["x", "--emit=link"], ["x", "--emit", "link"]):
            self.assertTrue(cli.wraps(argv), argv)
        for argv in ([], ["build", "--release"], ["version"], ["cache", "status"], ["build", "--emit", "link"], ["audit", "rustc"], ["plan-verify", "x"], ["nonsense"]):
            self.assertFalse(cli.wraps(argv), argv)

    def test_plain_commands(self):
        code, out, _ = self.call("version", "--json")
        self.assertEqual((code, json.loads(out)["plan_schema"]), (0, "evis.plan.v1"))
        self.assertIn('version = "0.1.0"', (ROOT / "Cargo.toml").read_text())
        self.assertEqual([self.call(*a)[0] for a in ([], ["help"], ["nonsense"], ["cache"], ["bench", "--dev84", "--split", "val3"], ["bench", "--split=val4"])], [2, 0, 2, 2, 2, 2])

    def test_plan_verify(self):
        plan = full_plan()
        ps.write_plan(self.d / "p.json", plan)
        code, out, _ = self.call("plan-verify", self.d / "p.json")
        self.assertEqual(code, 0)
        self.assertIn("5 stage2_lowering", out)
        for bad in (json.dumps(changed(plan, ("stage2_lowering", 0, "header"), 6)), "{", '{"schema": 1, "schema": 1}'):
            (self.d / "p.json").write_text(bad)
            code, _, err = self.call("plan-verify", self.d / "p.json")
            self.assertEqual((code, "REFUSED" in err), (1, True))
        self.assertEqual(self.call("plan-verify", self.d / "none.json")[0], 1)
        # signed, and signed anew by somebody without the key
        (self.d / "key").write_bytes(b"k" * 32)
        (self.d / "key").chmod(0o600)
        env = {"EVIS_CACHE_KEY": str(self.d / "key")}
        arbiter.write(self.d / "s.json", arbiter.arbitrate([cand("lanes")]), VEC, SEQ, b"k" * 32)
        self.assertIn("signed with the key", self.call("plan-verify", self.d / "s.json", env=env)[1])
        ps.write_plan(self.d / "s.json", plan)
        self.assertIn("THE SIGNATURE IS WRONG", self.call("plan-verify", self.d / "s.json", env=env)[1])

    def test_cache(self):
        proofs, dev, outside = self.d / "proofs", self.d / "dev", self.d / "outside"
        for f, age in ((proofs / "blobs/ab/1.z", 9e5), (proofs / "artifacts/x/ab/2.json", 5), (proofs / "mine.txt", 9e5), (dev / "plain/train/k1/bin", 9e5), (dev / "plain/train/k1/more/x", 9e5),
                       (dev / "plugins/k2/bin", 5), (dev / "callgrind/seconds.json", 9e5), (dev / "locks/plain", 9e5), (outside / "x", 9e5), (outside / "k/x", 9e5)):
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"x" * 1000)
            os.utime(f, (os.path.getmtime(f) - age,) * 2)
        (proofs / "blobs/link").symlink_to(outside)
        (proofs / "contracts").symlink_to(outside)
        (dev / "arms").symlink_to(outside)
        (dev / "plugins/link").symlink_to(outside)
        env = {"EVIS_PROOF_CACHE": str(proofs), "EVIS_DEV_CACHE": str(dev), "EVIS_CACHE_KEY": str(self.d / "no-key")}
        code, out, _ = self.call("cache", "status", env=env)
        self.assertEqual(code, 0)
        self.assertIn(f"{proofs}: 2 entries, 2.0 KB", out)
        self.assertIn(f"{dev}: 2 entries, 3.0 KB", out)
        self.assertIn("none yet", out)
        self.assertEqual(self.call("cache", "clear", env=env)[0], 2)
        self.assertEqual(self.call("cache", "prune", "--max-gb", "0.000003", env=env)[0], 0)
        self.assertEqual([(proofs / "blobs/ab/1.z").exists(), (proofs / "artifacts/x/ab/2.json").exists(), (dev / "plain/train/k1").exists(), (dev / "plugins/k2").exists()], [False, True, False, True])
        self.call("cache", "prune", "--max-gb", "0", env=env)
        self.assertTrue((dev / "plugins/k2/bin").exists())  # may be in use
        self.call("cache", "clear", "--proofs", "--dev", env=env)
        self.assertEqual(sorted(str(p.relative_to(self.d)) for p in self.d.rglob("*") if p.is_file() and not p.is_symlink()), ["dev/callgrind/seconds.json", "dev/locks/plain", "outside/k/x", "outside/x", "proofs/mine.txt"])

    def test_cache_places(self):
        """The folders are those that the two caches really use, and the database goes with its log or not at all."""
        from evis_cache import config, smt_cache
        proofs = self.d / "proofs"
        env = {"EVIS_PROOF_CACHE": str(proofs), "EVIS_NO_PROOF_CACHE": "", "EVIS_DEV_CACHE": str(self.d / "dev"), "EVIS_CACHE_KEY": str(self.d / "key")}
        self.assertEqual(cache_cmd.DATABASE, smt_cache.FILE)
        with mock.patch.dict(os.environ, env):
            c = smt_cache.SmtCache()
            c.put_many([("(set-logic QF_BV)\n(assert false)\n(check-sat)\n", "unsat", "unsat", 1, 1)], "dual", "x")
            there = sorted(f.name for f in proofs.iterdir() if f.is_file())
            self.assertEqual([p.name for p, _, _ in cache_cmd.items("proofs")], [smt_cache.FILE])
            self.assertEqual(sum(n for _, n, _ in cache_cmd.items("proofs")), sum((proofs / f).stat().st_size for f in there))
            self.assertIn(f"{smt_cache.FILE}-wal", there)
            self.assertEqual(self.call("cache", "clear", "--proofs")[0], 0)
            # The repair lock is still held by c. The database and its sidecars are gone.
            self.assertEqual([f.name for f in proofs.iterdir() if f.is_file()], [f"{smt_cache.FILE}.lock"])
            c.close()
        with mock.patch.dict(os.environ, {**env, "EVIS_PROOF_CACHE": "off"}):
            self.assertEqual(cache_cmd.root("proofs"), config.cache_root())
        for name, (_, default, _) in cache_cmd.PLACES.items():
            self.assertIn(default, {"proofs": (ROOT / "tools/evis_cache/config.py").read_text(), "dev": (ROOT / "tools/evis_bench/dev84_cache.py").read_text()}[name])

    def test_which_compilations(self):
        lib = "--crate-name a --edition=2021 a.rs --crate-type lib --emit=dep-info,metadata,link -C opt-level=3 -C embed-bitcode=no --out-dir d"
        for args in (lib, lib.replace("lib ", "rlib "), lib.replace("3", "2"), lib.replace("--crate-type lib", "--crate-type bin"), "--crate-name a a.rs -O", lib + " --target " + driver.TARGET, "--crate-name=a a.rs -Copt-level=1 -Copt-level=3"):
            self.assertIsNone(driver.not_eligible(args.split()), args)
        for args in ("-vV", "- --crate-name ___ --print=file-names", lib + " --print cfg", lib.replace("lib ", "proc-macro "), lib.replace(" a ", " build_script_build "), lib.replace(",link", ""), lib.replace("=3", "=0"),
                     lib.replace("=3", "=s"), lib.replace("-C opt-level=3", ""), lib + " -C incremental=/x", lib + " -Clto=fat", lib + " -C linker-plugin-lto", lib + " --target wasm32-wasip1", lib.replace("lib ", "cdylib "),
                     lib.replace(",link", ",link=/x/y"), "@args", "a.rs -O"):
            self.assertIsNotNone(driver.not_eligible(args.split()), args)
        self.assertIsNotNone(driver.not_eligible(lib.split(), "b,c"))
        self.assertIsNone(driver.not_eligible(lib.split(), "b, a"))
        self.assertEqual(driver.moved("a.rs --out-dir d -O".split(), Path("/t")), (["a.rs", "--out-dir", "/t", "-O"], Path("d")))
        self.assertEqual(driver.moved("a.rs --out-dir=d".split(), Path("/t")), (["a.rs", "--out-dir", "/t"], Path("d")))
        self.assertEqual(driver.moved("a.rs -o d/x".split(), Path("/t")), (["a.rs", "-o", "/t/x"], Path("d")))
        self.assertEqual(driver.moved("a.rs -od/x".split(), Path("/t")), (["a.rs", "-o", "/t/x"], Path("d")))
        self.assertEqual(driver.moved(["a.rs"], Path("/t")), (["a.rs", "--out-dir", "/t"], Path()))

    def passes(self, count=1, first=0, second=0, meta=b"meta", said=None, out=None, plan=None, env=None):
        """`two_pass` with a compiler that writes a file. Returns (status, calls, content of the library, stderr)"""
        home, calls, back = self.d / "home", [], FakeBackend()
        home.mkdir(exist_ok=True)
        back.said = FakeBackend.said if said is None else said

        def run(command, env, **_):
            calls.append((command, env))
            folder = Path(command[command.index("--out-dir") + 1])
            applying = "EVIS_PLAN" in env
            if not (second if applying else first if "EVIS_SURVEY" in env else 0):
                (folder / "liba.rmeta").write_bytes(meta if applying else b"meta")
                (folder / "liba.rlib").write_bytes((out or elf() + b"new") if applying else elf() + b"old")
            return Result(second if applying else first if "EVIS_SURVEY" in env else 0, stderr=b"json\n")

        def make_plan(back, work):
            if isinstance(plan, BaseException):
                raise plan
            made = full_plan()
            ps.write_plan(work / "evis_plan.json", made)
            return count, made, None
        raw, err = io.BytesIO(), io.TextIOWrapper(io.BytesIO(), write_through=True)
        with contextlib.redirect_stdout(io.TextIOWrapper(raw, write_through=True)), contextlib.redirect_stderr(err), mock.patch.dict(os.environ, {"PARE_X86_PLAN": "stray", "EVIS_PLAN_FILE": "stray", "EVIS_ENGINES": "vec", "EVIS_FAULT_INJECT": "1", **(env or {})}):
            code = driver.two_pass("rustc", ["--crate-name", "a", "--out-dir", str(home)], back, run, make_plan)
        lib = home / "liba.rlib"
        return code, calls, lib.read_bytes()[64:] if lib.exists() else None, err.buffer.getvalue().decode()

    def test_two_passes(self):
        code, calls, lib, _ = self.passes()
        self.assertEqual((code, len(calls), lib), (0, 2, b"new"))
        self.assertEqual([a for a in calls[0][0] if a not in calls[1][0]], [str(self.d / "home")])  # the same command, but for the folder
        self.assertEqual([{k for k in e if k.startswith(("EVIS_", "PARE_"))} for _, e in calls], [{"EVIS_SURVEY"}, {"EVIS_PLAN"}])  # nothing stray
        lock, bad = driver.audit(self.d / "home/liba.rlib")
        self.assertEqual((bad, lock["applied"][0]["kind"], lock["plan"]), ([], "vec_lanes", full_plan()))
        self.assertEqual(sorted(p.name for p in (self.d / "home").iterdir()), ["liba.rlib", "liba.rlib.evis-lock.json", "liba.rmeta"])

    def test_no_hit_no_change(self):
        for name, more, calls in (("no entries", dict(count=0), 1), ("nothing carried out", dict(said=[dict(action="skipped", why="x")]), 2), ("pass 2 fails", dict(second=1), 2), ("other metadata", dict(meta=b"other"), 2),
                                  ("no ELF file", dict(out=b"x" * 99), 2), ("the planner fails", dict(plan=ValueError("x")), 1), ("the planner gives up", dict(plan=SystemExit("x")), 1)):
            with self.subTest(name):
                code, n, lib, _ = self.passes(**more)
                self.assertEqual((code, len(n), lib), (0, calls, b"old"))
                self.assertFalse(driver.lock_path(self.d / "home/liba.rlib").exists())
        self.assertEqual(self.passes(second=1, env={"EVIS_STRICT": "1"})[0], 1)

    def test_a_planner_that_breaks_down(self):
        """A mistake in evis is not "nothing to do": it is said loudly, with its place, and EVIS_STRICT=1 stops the build with the traceback. The file is what plain rustc makes either way"""
        for e in (TypeError("f() takes 1 positional argument but 2 were given"), AttributeError("x"), ImportError("x")):
            code, calls, lib, err = self.passes(plan=e)
            self.assertEqual((code, len(calls), lib), (0, 1, b"old"))
            self.assertIn(f"[evis ERROR] {type(e).__name__}: {e}", err)
            self.assertIn("The crate is what plain rustc makes of it", err)
            self.assertNotIn("Traceback", err)
            (row,) = [json.loads(x.removeprefix("[evis ERROR] ")) for x in err.splitlines() if x.startswith("[evis ERROR] {")]
            self.assertEqual((row["diagnostic"], row["crate"], row["mistake"], row["error"]), ("planner_error", "a", True, type(e).__name__))
            code, calls, lib, err = self.passes(plan=e, env={"EVIS_STRICT": "1"})
            self.assertEqual((code, len(calls), lib), (1, 1, b"old"))
            self.assertIn("[evis ERROR] Traceback", err)
        for env, code in (({}, 0), ({"EVIS_STRICT": "1"}, 1)):  # one that says why it has no plan made no mistake, but there is no plan all the same
            got, _, lib, err = self.passes(plan=SystemExit("a survey of another plugin"), env=env)
            self.assertEqual((got, lib), (code, b"old"))
            self.assertIn("a survey of another plugin", err)
            self.assertNotIn("This is a mistake in evis", err)
        self.assertNotIn("[evis ERROR]", self.passes()[3] + self.passes(count=0)[3] + self.passes(second=1)[3])

    def test_a_survey_that_fails(self):
        code, calls, lib, err = self.passes(first=1)
        self.assertEqual((code, len(calls), lib, calls[1][0][-1]), (0, 2, b"old", str(self.d / "home")))
        self.assertIn("the survey failed", err)

    def test_audit(self):
        self.passes()
        lib = self.d / "home/liba.rlib"
        self.assertEqual(self.call("audit", lib)[0], 0)
        for layout in ("old/deps", "new/build/app/0f1e/out"):  # Cargo makes app a link to the file there, and the lock stays behind
            shutil.copytree(self.d / "home", self.d / layout)
            app = self.d / layout.split("/")[0] / "app"
            self.assertEqual(shutil.copy(lib, app), app)
            self.assertEqual(self.call("audit", app)[0], 0, layout)
        lock = json.loads(driver.lock_path(lib).read_text())
        for name, text in (("no plan", {**lock, "plan": None}), ("changed plan", {**lock, "plan": changed(lock["plan"], ("stage2_lowering", 0, "header"), 1)}), ("nothing done", {**lock, "applied": []}), ("no lock", []), ("other kind", {**lock, "kind": "program"})):
            with self.subTest(name):
                driver.lock_path(lib).write_text(json.dumps(text))
                self.assertEqual(self.call("audit", lib)[0], 1)
        driver.lock_path(lib).write_text(json.dumps(lock))
        lib.write_bytes(lib.read_bytes() + b"x")
        self.assertIn("changed after it was built", self.call("audit", lib)[2])
        (self.d / "text").write_text("x")
        self.assertEqual([self.call("audit", self.d / x)[0] for x in ("text", "none")], [1, 1])

    def test_backends(self):
        none = {"EVIS_PLUGIN": str(self.d / "none.so"), "EVIS_BACKEND": "", "EVIS_STRICT": ""}
        with mock.patch.dict(os.environ, none):
            self.assertRaisesRegex(driver.Unavailable, "is not built", driver.backend)
            self.assertIsNone(driver.backend("off"))
            self.assertRaises(driver.Unavailable, driver.backend, "gcc")
            self.assertRaises(driver.Unavailable, driver.backend, "legacy")
        code, _, err = self.call("build", "--release", env=none)
        self.assertEqual((code, "is not built" in err), (1, True))
        (self.d / "e/gen").mkdir(parents=True)
        (self.d / "e/libevis.so").write_bytes(b"")
        with mock.patch.dict(os.environ, {"EVIS_PLUGIN": str(self.d / "e/libevis.so")}):
            back = driver.backend()
            self.assertRaises(driver.Failed, back.digests)
            (self.d / "e/gen/evis_digests.cpp").write_text(f'const char *evisVecSourceKey() {{\n  return "{VEC}";\n}}\nconst char *evisSeqKernelDigest() {{ return "{SEQ}"; }}\n')
            self.assertEqual(back.digests(), (VEC, SEQ))
            self.assertEqual(set(back.survey_env(self.d)), {"EVIS_SURVEY", "EVIS_SURVEY_ENGINES", "EVIS_CONTRACT_OUT", "EVIS_CONTRACT_MODE", "EVIS_CONTRACT_FLAGS", "EVIS_LEGACY_ENV", "EVIS_ENGINES"})
            for kind, more in (("scan", set()), ("apart_guard", {"EVIS_CLANG_GUARD"})):
                env = back.apply_env(self.d, arbiter.arbitrate([cand(kind)]))
                self.assertEqual((set(env), env["EVIS_ENGINES"]), ({"EVIS_PLAN", "EVIS_LOG", "EVIS_LEGACY_ENV", "EVIS_ENGINES", "EVIS_ANTI_SLP"} | more, "all"))
        with mock.patch.dict(os.environ, {"EVIS_ENGINES": "seq,anti_slp"}):
            self.assertEqual([c.kind for c in driver.wanted([cand("lanes"), cand("scan"), cand("edge"), cand("anti_slp", header=-1)])], ["scan", "anti_slp"])
        with mock.patch.dict(os.environ, {"EVIS_ENGINES": "sqe"}):
            self.assertRaises(driver.Failed, driver.wanted, [])

    def test_which_c_files(self):
        got, why = cc.job("-O3 -I inc -Iother -DX=1 -D Y -Wall -Wextra -fPIC -mavx2 -std=c11 -MD -MF x.d -MT t -c a/b.c -o c/d.o".split())
        self.assertEqual((got, why), ((Path("a/b.c"), Path("c/d.o"), "-I inc -Iother -DX=1 -D Y -Wall -Wextra -fPIC -mavx2 -std=c11".split(), "3"), None))
        self.assertEqual(cc.job("-c -O2 x.cpp".split())[0][1:], (Path("x.o"), [], "2"))
        self.assertEqual(cc.job("-O0 -c x.c -O2 -oy.o".split())[0][1], Path("y.o"))  # the last level counts
        for args in ("-O0 -c x.c", "-Os -c x.c", "-c x.c", "-O3 -O1 -c x.c", "-O2 x.c -o x", "-O2 -E x.c", "-O2 -M x.c", "-O2 -MM x.c", "-O2 -S x.c", "-O2 -c x.c y.c", "-O2 -c x.s", "-O2 -c", "-O2 -flto -c x.c", "-O2 -g -c x.c", "x.o -o x",
                     "-O2 -c -fsanitize=address x.c", "-O2 -c -x c x.c", "-Ofast -c x.c", "-O2 -c -target arm x.c", "-O2 -ffast-math -c x.c", "-O2 -c -Wl,-z,now x.c", "-O2 -fopenmp -c x.c", "--version", "@args"):
            self.assertIsNone(cc.job(args.split())[0], args)
        self.assertIsNone(cc.job("-O2 -c x.c".split(), cxx=True)[0])


HELLO = 'fn main() { println!("hello {}", std::env::args().count()); }\n'


def shell(*command, **more):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_", "CARGO", "RUSTFLAGS", "RUSTC"))}
    return subprocess.run([str(c) for c in command], capture_output=True, text=True, stdin=subprocess.DEVNULL, cwd=more.pop("cwd", None),
                          env={**env, "CARGO_BUILD_JOBS": "1", "EVIS_PYTHON": sys.executable, **{k: str(v) for k, v in more.items()}})


class Native(unittest.TestCase):
    """The programs in bin/, as others start them"""

    def setUp(self):
        self.d = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def ok(self, r):
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return r.stdout

    def test_modes(self):
        for f in ("evis", "evis-cc", "evis-c++"):
            self.assertTrue(os.access(ROOT / "bin" / f, os.X_OK), f)
        self.assertEqual(os.readlink(ROOT / "bin/evis-c++"), "evis-cc")
        self.assertIn("evis 0.1.0", self.ok(shell(ROOT / "bin/evis", "version")))
        os.symlink(ROOT / "bin/evis", self.d / "evis")
        self.assertIn("evis.plan.v1", self.ok(shell(self.d / "evis", "version")))
        self.assertIn("entries", self.ok(shell(ROOT / "bin/evis", "cache", "status")))
        ps.write_plan(self.d / "p.json", full_plan())
        self.assertIn("valid", self.ok(shell(ROOT / "bin/evis", "plan-verify", self.d / "p.json")))

    def test_rustc(self):
        (self.d / "a.rs").write_text(HELLO)
        self.assertEqual(self.ok(shell(ROOT / "bin/evis", "rustc", "-vV")), self.ok(shell("rustc", "-vV")))
        args = ["--crate-name", "a", "--edition=2021", self.d / "a.rs", "--crate-type", "bin", "--emit=dep-info,link", "-C", "opt-level=3", "-C", "codegen-units=1"]
        for name, command, more in (("plain", ["rustc"], {}), ("evis", [ROOT / "bin/evis", "rustc"], {"EVIS_PLUGIN": self.d / "none.so"})):
            (self.d / name).mkdir()
            r = shell(*command, *args, "--out-dir", self.d / name, **more)
            self.ok(r)
            self.assertEqual(r.stderr, "")
        self.assertEqual((self.d / "plain/a").read_bytes(), (self.d / "evis/a").read_bytes())
        self.assertEqual(self.ok(shell(self.d / "evis/a")), "hello 1\n")
        r = shell(ROOT / "bin/evis", "rustc", *args, "--out-dir", self.d / "evis", EVIS_PLUGIN=self.d / "none.so", EVIS_STRICT=1)
        self.assertEqual((r.returncode, "is not built" in r.stderr), (1, True))
        (self.d / "a.rs").write_text("fn main() { x }")
        bad = [shell(*c, *args, "--out-dir", self.d / "evis") for c in (["rustc"], [ROOT / "bin/evis", "rustc"])]
        self.assertEqual((bad[0].returncode, bad[0].stderr), (bad[1].returncode, bad[1].stderr))
        self.assertNotEqual(bad[0].returncode, 0)

    def test_cargo(self):
        package(self.d, {"src/main.rs": HELLO})
        r = shell("cargo", "build", "--release", "--offline", cwd=self.d, RUSTC_WRAPPER=ROOT / "bin/evis", EVIS_PLUGIN=self.d / "none.so")
        self.ok(r)
        self.assertEqual(r.stderr.count("compiled without optimizations of evis"), 1)
        self.assertEqual(self.ok(shell(self.d / "target/release/app")), "hello 1\n")

    def test_flags_of_the_user(self):
        package(self.d, {"src/main.rs": 'fn main() { println!("{} {} {}", cfg!(mine), cfg!(also), cfg!(evis_build = "off")); }\n', ".cargo/config.toml": '[build]\nrustflags = ["--cfg", "mine"]\n'})
        for more, want in (({}, "true false true\n"), ({"RUSTFLAGS": "--cfg also"}, "false true true\n"), ({"CARGO_ENCODED_RUSTFLAGS": "--cfg\x1falso"}, "false true true\n")):  # Cargo reads the file only without the variables
            self.ok(shell(ROOT / "bin/evis", "build", "--release", "--offline", cwd=self.d, EVIS_BACKEND="off", **more))
            self.assertEqual(self.ok(shell(self.d / "target/release/app")), want)

    def test_cc(self):
        (self.d / "a.c").write_text('#include <stdio.h>\nint main(void) { puts("hello"); return 0; }\n')
        clang = cc.clang(False)
        for args in (["-O0", "-c"], ["-Os", "-c"], ["-O2", "-S"], ["-O2", "-E"], ["-O2", "-MM"]):
            plain, evis = self.d / "plain", self.d / "evis"
            self.ok(shell(clang, *args, self.d / "a.c", "-o", plain))
            self.ok(shell(ROOT / "bin/evis-cc", *args, self.d / "a.c", "-o", evis))
            self.assertEqual(plain.read_bytes(), evis.read_bytes(), args)
        self.ok(shell(ROOT / "bin/evis-cc", self.d / "a.c", "-o", self.d / "a"))
        self.assertEqual(self.ok(shell(self.d / "a")), "hello\n")
        self.assertIn("clang version 23", self.ok(shell(ROOT / "bin/evis-cc", "--version")))
        (self.d / "b.cpp").write_text('#include <string>\nint main() { return std::string("abc").size() - 3; }\n')
        self.ok(shell(ROOT / "bin/evis-c++", "-O2", self.d / "b.cpp", "-o", self.d / "b"))
        self.ok(shell(self.d / "b"))
        r = shell(ROOT / "bin/evis-cc", "-O2", "-c", self.d / "none.c", "-o", self.d / "none.o")
        self.assertEqual((r.returncode, (self.d / "none.o").exists()), (1, False))
        off = shell(ROOT / "bin/evis-cc", "-O2", "-c", self.d / "a.c", "-o", self.d / "off.o", EVIS_BACKEND="off")
        self.ok(off)
        self.ok(shell(clang, "-O2", "-c", self.d / "a.c", "-o", self.d / "clang.o"))
        self.assertEqual((self.d / "off.o").read_bytes(), (self.d / "clang.o").read_bytes())


def package(folder, files, extra=""):
    for name, text in {"Cargo.toml": f'[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n[workspace]\n{extra}', **files}.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)


CRC_RS = """const fn table() -> [u32; 256] {
    let (mut t, mut i) = ([0u32; 256], 0);
    while i < 256 {
        let (mut c, mut k) = (i as u32, 0);
        while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ 0x82f63b78 } else { c >> 1 }; k += 1; }
        t[i] = c;
        i += 1;
    }
    t
}
static TABLE: [u32; 256] = table();
#[inline(never)]
pub fn crc(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data { c = TABLE[((c ^ b as u32) & 255) as usize] ^ (c >> 8); }
    !c
}
"""
CRC_MAIN = "fn main() { let d: Vec<u8> = (0..5000u32).map(|i| (i * 7 + i / 256) as u8).collect(); let mut h = 0u64; for n in 0..5000 { h = h.wrapping_mul(31) ^ sums::crc(&d[..n]) as u64; } println!(\"{} {h}\", sums::crc(b\"123456789\") == 0xe3069283); }\n"
CRC_C = """#include <stddef.h>
#include <stdint.h>
extern const uint32_t table[256];
const uint32_t table[256] = {%s};
uint32_t crc(uint32_t c, const uint8_t *p, size_t n) {
  for (size_t i = 0; i < n; i++) c = table[(c ^ p[i]) & 255] ^ (c >> 8);
  return c;
}
"""


def crc_table():
    out = []
    for c in range(256):
        for _ in range(8):
            c = c >> 1 ^ (0x82F63B78 if c & 1 else 0)
        out.append(c)
    return out


@unittest.skipUnless(driver.plugin_path().is_file(), "build libevis.so first")
class EndToEnd(unittest.TestCase):
    """The whole way, with the plugins that exist today: survey, proofs, arbiter, plan, second pass, lock"""

    def setUp(self):
        self.d = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_cargo(self):
        features = "-Ctarget-cpu=native"
        package(self.d, {"src/main.rs": CRC_MAIN, "sums/src/lib.rs": CRC_RS, "sums/Cargo.toml": '[package]\nname = "sums"\nversion = "0.1.0"\nedition = "2021"\n'}, '[dependencies]\nsums = { path = "sums" }\n')
        r = shell("cargo", "build", "--release", "--offline", cwd=self.d, CARGO_TARGET_DIR=self.d / "plain", RUSTFLAGS=features)
        self.assertEqual(r.returncode, 0, r.stderr)
        r = shell(ROOT / "bin/evis", "build", "--release", "--offline", "--report", cwd=self.d, RUSTFLAGS=features, EVIS_BACKEND="libevis", EVIS_ENGINES="seq", EVIS_STRICT=1, EVIS_KEEP=self.d / "keep")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("crc32c in ", r.stdout, r.stderr)
        self.assertNotIn("jobserver", r.stderr)
        lib, = (self.d / "target/release").rglob("libsums-*.rlib")
        lock, bad = driver.audit(lib)
        self.assertEqual((bad, [x["kind"] for x in lock["applied"]], lock["backend"]), ([], ["seq_crc32c"], "libevis"))
        e, = lock["plan"]["stage2_lowering"]
        self.assertEqual((e["kind"], e["params"]["min"], ps.verify_plan(lock["plan"])), ("seq_crc32c", 16, (True, [])))  # the planner says 8, the arbiter 16
        side, = (self.d / "keep").glob("evis-sums-*/evis_plan.proofs.json")
        said = json.loads(side.read_text())["arbiter_decisions"]
        self.assertEqual([x["verdict"] for x in said if x["plan_kind"] == "seq_crc32c"], ["accepted"])
        out = [shell(self.d / t / "release/app").stdout for t in ("plain", "target")]
        self.assertEqual(out[0], out[1])
        self.assertTrue(out[0].startswith("true "))
        codes = [shell("objdump", "-d", self.d / t / "release/app").stdout.count("crc32") for t in ("plain", "target")]
        self.assertEqual((codes[0], codes[1] > 0), (0, True))

    def test_cc(self):
        (self.d / "crc.c").write_text(CRC_C % ",".join(map(str, crc_table())))
        args = ["-O3", *FEATURES, "-fPIC", "-c", self.d / "crc.c", "-MD", "-MF", self.d / "crc.d", "-o"]
        r = shell(ROOT / "bin/evis-cc", *args, self.d / "crc.o", EVIS_STRICT=1, EVIS_VERBOSE=1, EVIS_BACKEND="libevis", EVIS_ENGINES="seq")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("crc32c lowered", r.stderr)
        lock, bad = driver.audit(self.d / "crc.o")
        self.assertEqual((bad, lock["kind"], [x["kind"] for x in lock["applied"]]), ([], "object", ["seq_crc32c"]))
        self.assertIn("crc.c", (self.d / "crc.d").read_text())
        self.assertEqual(shell(cc.clang(False), *args, self.d / "plain.o").returncode, 0)
        libs = []
        for name in ("plain", "crc"):
            self.assertEqual(shell(cc.clang(False), "-shared", self.d / f"{name}.o", "-o", self.d / f"{name}.so").returncode, 0)
            libs.append(ctypes.CDLL(str(self.d / f"{name}.so")).crc)
            libs[-1].argtypes, libs[-1].restype = [ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t], ctypes.c_uint32
        rng = random.Random(3)
        self.assertEqual(libs[1](0xFFFFFFFF, b"123456789", 9) ^ 0xFFFFFFFF, 0xE3069283)
        for n in [*range(200), *(rng.randrange(5000) for _ in range(200))]:
            data, start = rng.randbytes(n + 7), rng.getrandbits(32)
            self.assertEqual(libs[0](start, data[n % 7:], n), libs[1](start, data[n % 7:], n), n)
        # A file without such a loop stays what clang made of it.
        (self.d / "x.c").write_text("int f(int x) { return x + 1; }\n")
        for command, name in ((cc.clang(False), "a.o"), (ROOT / "bin/evis-cc", "b.o")):
            self.assertEqual(shell(command, "-O2", "-c", self.d / "x.c", "-o", self.d / name, EVIS_BACKEND="libevis", EVIS_ENGINES="seq", EVIS_STRICT=1).returncode, 0)
        self.assertEqual((self.d / "a.o").read_bytes(), (self.d / "b.o").read_bytes())


if __name__ == "__main__":
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    unittest.main()
