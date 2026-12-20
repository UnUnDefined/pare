#!/usr/bin/env python3
"""Unit and adversarial tests for Pare superoptimizer & abductive collapse guards."""

import tempfile
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pare_superopt as ps


class SuperoptTests(unittest.TestCase):
    def test_stock_reconciliation_eliminates_dst_read(self):
        expr = ["add", ["min", "src", "dst"], ["sat_sub", "src", "dst"]]
        res = ps.superoptimize(expr, ["dst", "src"])
        self.assertTrue(res["improved"])
        self.assertEqual(res["best"], "src")
        self.assertEqual(res["best_effect"], "copy_src")
        self.assertEqual(res["proof"]["status"], "unsat")

    def test_raise_floor_eliminates_saturating_ops(self):
        expr = ["min", ["sat_add", "dst", ["sat_sub", "src", "dst"]], "k"]
        res = ps.superoptimize(expr, ["dst", "src", "k"])
        self.assertTrue(res["improved"])
        self.assertEqual(res["best"], ["min", "k", ["max", "dst", "src"]])
        self.assertEqual(res["proof"]["status"], "unsat")
        guard_names = {g["name"]: g for g in res["guards"]}
        self.assertIn("k_zero", guard_names)
        self.assertEqual(guard_names["k_zero"]["effect"], "fill")
        self.assertEqual(guard_names["k_zero"]["expr"], 0)
        self.assertIn("k_all_ones", guard_names)

    def test_threshold_abduces_interval_noop_guard(self):
        expr = ["max", "dst", ["shr", ["sat_sub", "src", "k"], 3]]
        with tempfile.TemporaryDirectory() as tmp:
            res = ps.superoptimize(expr, ["dst", "src", "k"], out_dir=Path(tmp))
            self.assertEqual(res["proof"]["status"], "unsat")
            interval_guards = [g for g in res["guards"] if g["guard"]["kind"] == "ge"]
            self.assertTrue(interval_guards, f"expected >= interval guard, got {res['guards']}")
            g = interval_guards[0]
            self.assertEqual(g["guard"]["value"], 0xFFFF_FFF8)
            self.assertEqual(g["effect"], "noop")
            self.assertEqual(g["expr"], "dst")
            self.assertEqual(g["proof"]["status"], "unsat")
            self.assertTrue((Path(tmp) / g["proof"]["file"]).is_file())

    def test_distance_and_blend_collapse_guards(self):
        dist = ["min", ["sub", ["max", "dst", "src"], ["min", "dst", "src"]], "k"]
        res_d = ps.superoptimize(dist, ["dst", "src", "k"])
        by_name = {g["name"]: g for g in res_d["guards"]}
        self.assertEqual(by_name["k_zero"]["effect"], "fill")
        self.assertEqual(by_name["k_zero"]["expr"], 0)
        self.assertIn("k_all_ones", by_name)

        blend = ["or", ["and", "dst", ["xor", "k", ps.MASK32]], ["and", "src", "k"]]
        res_b = ps.superoptimize(blend, ["dst", "src", "k"])
        b_guards = {g["name"]: g for g in res_b["guards"]}
        self.assertEqual(b_guards["k_zero"]["effect"], "noop")
        self.assertEqual(b_guards["k_all_ones"]["effect"], "copy_src")

    def test_scaled_add_abduces_noop_one_and_pow2(self):
        expr = ["add", "dst", ["mul", "src", "k"]]
        res = ps.superoptimize(expr, ["dst", "src", "k"])
        by_name = {g["name"]: g for g in res["guards"]}
        self.assertEqual(by_name["k_zero"]["effect"], "noop")
        self.assertIn(by_name["k_one"]["expr"], (["add", "dst", "src"], ["add", "src", "dst"]))
        self.assertIn("k_pow2", by_name)
        self.assertEqual(by_name["k_pow2"]["proof"]["status"], "unsat")

    def test_distributive_factor_saves_multiply(self):
        expr = ["add", ["mul", "dst", "k"], ["mul", "src", "k"]]
        res = ps.superoptimize(expr, ["dst", "src", "k"])
        self.assertTrue(res["improved"])
        self.assertEqual(res["best"][0], "mul")
        self.assertEqual(res["proof"]["status"], "unsat")
        self.assertLess(res["best_cost"][0], res["original_cost"][0])

    def test_false_identity_counterexample_rejected(self):
        orig = ["sat_add", "dst", "src"]
        bad = ["add", "dst", "src"]
        ok, info = ps.prove_equiv(orig, bad)
        self.assertFalse(ok)
        self.assertEqual(info["status"], "sat")
        d, s, k = info["counterexample"]
        self.assertNotEqual(ps.eval_u32(orig, d, s, k), ps.eval_u32(bad, d, s, k))

    def test_guard_mutation_fails_proof(self):
        expr = ["max", "dst", ["shr", ["sat_sub", "src", "k"], 3]]
        ok, info = ps.prove_equiv(expr, "dst", guard={"kind": "ge", "value": 0xFFFF_FFF7})
        self.assertFalse(ok)
        self.assertEqual(info["status"], "sat")
        d, s, k = info["counterexample"]
        self.assertGreaterEqual(k, 0xFFFF_FFF7)
        self.assertNotEqual(ps.eval_u32(expr, d, s, k), d)


if __name__ == "__main__":
    unittest.main()
