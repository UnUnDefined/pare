"""Replay the SMT obligations and inject errors into vector plans."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import synth_codegen
import synth_smt

try:
    import z3
except ImportError:
    z3 = None


class OptionalSolver(unittest.TestCase):
    def test_missing_dependency_cannot_report_success(self):
        with (
            patch.dict(sys.modules, {"z3": None}),
            tempfile.TemporaryDirectory() as tmp,
        ):
            with self.assertRaisesRegex(ValueError, "z3-solver"):
                synth_smt.prove("dst", "dst", Path(tmp))


@unittest.skipIf(z3 is None, "install z3-solver to exercise the SMT checker")
class SMT(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)

    def test_nested_saturation_shift_and_replay(self):
        expr = ["sat_sub", ["sat_add", "dst", ["shr", "src", 7]], ["shl", "k", 3]]
        summary = synth_smt.prove(expr, synth_codegen.lower(expr), self.out)
        self.assertEqual(json.loads(json.dumps(summary)), summary)
        checks = summary["obligations"]
        self.assertEqual(
            [item["file"] for item in checks],
            [
                "lane.smt2",
                "bounds-4.smt2",
                "bounds-8.smt2",
                "bounds-16.smt2",
                "bounds-32.smt2",
            ],
        )
        for item in checks:
            self.assertEqual(item["status"], "unsat")
            path = self.out / item["file"]
            self.assertEqual(item["sha256"], sha256(path.read_bytes()).hexdigest())
            solver = z3.SolverFor("QF_BV")
            solver.set(timeout=10000)
            solver.from_file(str(path))
            self.assertEqual(solver.check(), z3.unsat, path.name)

    def test_all_lane_operators(self):
        inputs = {name: z3.BitVec(name, 32) for name in ("dst", "src", "k")}
        for op in [*synth_codegen.OPS, "sat_add", "sat_sub"]:
            rhs = 31 if op in ("shr", "shl") else "src"
            expr = [op, "k", rhs]
            plan = synth_codegen.lower(expr)
            for bits in (256, 512):
                with self.subTest(op=op, bits=bits):
                    wide = json.loads(json.dumps(plan).replace("si256", f"si{bits}"))
                    lhs = synth_smt._term(z3, expr, inputs, synth_smt._scalar)
                    rhs_lane = synth_smt._term(z3, wide, inputs, synth_smt._intrinsic)
                    synth_smt._check(z3, lhs != rhs_lane, self.out / "lane.smt2")

    def test_wrong_instructions_get_counterexamples(self):
        for expr, plan in [
            (["add", "dst", "k"], ["sub_epi32", "dst", "k"]),
            (["mul", "dst", "src"], ["mullo_epi32", "dst", "k"]),
            (["shr", "dst", 3], ["srli_epi32", "dst", 4]),
            (["min", "src", "dst"], ["max_epu32", "src", "dst"]),
            (["sat_add", "src", "dst"], ["add_epi32", "src", "dst"]),
            (["sat_sub", "src", "dst"], ["sub_epi32", "src", "dst"]),
        ]:
            with (
                self.subTest(plan=plan),
                self.assertRaisesRegex(ValueError, "counterexample"),
            ):
                synth_smt.prove(expr, plan, self.out)
        self.assertFalse((self.out / "bounds-8.smt2").exists())

    def test_invalid_ir_is_rejected(self):
        for expr, plan in [
            ("dst", ["min_epi32", "dst", "src"]),
            (["div", "dst", "k"], "dst"),
            (["shr", "k", 32], ["srli_epi32", "k", 32]),
            ("src", ["slli_epi32", "src", "k"]),
            ("dst", ["xor_si256", "dst"]),
            ("unbound", "src"),
            (1 << 32, 0),
            (True, 1),
        ]:
            with self.subTest(expr=expr, plan=plan), self.assertRaises(ValueError):
                synth_smt.prove(expr, plan, self.out)
        self.assertFalse(list(self.out.iterdir()))

    def test_unknown_stops_instead_of_claiming_a_proof(self):
        with patch.object(z3, "SolverFor") as construct:
            solver = construct.return_value
            solver.check.return_value = z3.unknown
            solver.reason_unknown.return_value = "timeout"
            with self.assertRaisesRegex(ValueError, "unknown: timeout"):
                synth_smt.prove("dst", "dst", self.out)
        self.assertFalse((self.out / "bounds-8.smt2").exists())


if __name__ == "__main__":
    unittest.main()
