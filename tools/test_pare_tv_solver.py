"""Differential tests for the final QF_BV proof boundary."""
import gc
import os
import signal
import subprocess
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import z3 as z

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.pare_tv import bv, solver
from tools.pare_tv.llvm import Reject


def fresh(width):
    return z.FreshConst(z.BitVecSort(width))


def prove(condition, mode, *, limit=1000, digest="", unroll=1):
    proof = bv.Proof(limit)
    proof.check(condition, "failed_condition")
    with patch.dict(os.environ, PARE_TV_SOLVER=mode):
        return proof.prove(digest, unroll)


class WorkerTests(unittest.TestCase):
    def test_bce_discards_partial_proof_on_native_crash(self):
        with patch.object(sys, "path", [str(Path(__file__).parent), *sys.path]):
            import pare_llvm_driver as driver
        crash = subprocess.CompletedProcess([], -signal.SIGSEGV, b'{"sites":[1]}')
        ok = subprocess.CompletedProcess([], 0, b'{"sites":[]}')
        with patch.object(subprocess, "run", side_effect=[crash, ok]) as run, patch("sys.stderr"):
            result = driver.isolated_bce("example.ll", timeout_ms=100, allow_version_loop=False)
            self.assertEqual(result, {"worker_retry": "SIGSEGV", "sites": []})
            self.assertEqual(run.call_args_list[0], run.call_args_list[1])
        with patch.object(subprocess, "run", return_value=crash) as run, patch("sys.stderr"):
            with self.assertRaises(subprocess.CalledProcessError):
                driver.isolated_bce("example.ll", timeout_ms=100, allow_version_loop=True)
            self.assertEqual(run.call_count, 2)


class CacheTests(unittest.TestCase):
    def setUp(self):
        bv._PROOFS.clear()
        self.addCleanup(bv._PROOFS.clear)

    def test_only_unsat_is_cached(self):
        p = z.FreshBool()
        for _ in range(2):
            with self.assertRaisesRegex(Reject, "^failed_condition$"):
                prove(p, "z3")
        with patch("z3.Solver.check", return_value=z.unknown):
            with self.assertRaisesRegex(Reject, "^solver_unknown_or_timeout$"):
                prove(p, "z3")
        self.assertFalse(bv._PROOFS)

    def test_digest_formula_and_collision(self):
        p, q = z.FreshBool(), z.FreshBool()
        valid = z.Or(p, z.Not(p))
        first = prove(valid, "z3")
        with patch.object(solver, "_z3", side_effect=AssertionError("cache miss")):
            self.assertEqual(first, prove(valid, "z3"))
            with self.assertRaisesRegex(Reject, "^solver_budget$"):
                prove(valid, "z3", limit=0)
        prove(valid, "z3", digest="1")
        prove(q == q, "z3")
        self.assertEqual(len(bv._PROOFS), 3)
        with patch.object(solver, "formula_sha256", return_value=b""):
            prove(valid, "z3")
            with self.assertRaisesRegex(Reject, "^failed_condition$"):
                prove(p, "z3")

    def test_missing_dependency_and_bad_mode(self):
        p = z.FreshBool()
        with patch.object(solver, "bw", None):
            self.assertEqual(prove(p == p, "portfolio")["solver"], "z3")
            for mode in ("auto", "bitwuzla", "both"):
                with self.assertRaisesRegex(Reject, "^unsupported_solver_op$"):
                    prove(p == p, mode)
        with self.assertRaisesRegex(Reject, "^unsupported_solver$"):
            prove(p == p, "")


@unittest.skipIf(solver.bw is None, "optional Bitwuzla backend unavailable")
class BackendTests(unittest.TestCase):
    def setUp(self):
        bv._PROOFS.clear()
        self.addCleanup(bv._PROOFS.clear)

    def test_default_metadata_and_cache_isolation(self):
        p = z.FreshBool()
        with patch.dict(os.environ):
            os.environ.pop("PARE_TV_SOLVER", None)
            proof = bv.Proof(500)
            proof.check(p == p, "")
            result = proof.prove("0", 7)
            self.assertEqual(result, dict(status="proved_unsat", z3_ms=round(proof.ms, 3),
                                          solver="bitwuzla+z3", unroll_factor=7, loop_sha256="0"))
        for name in ("z3", "bitwuzla", "both"):
            self.assertEqual(prove(p == p, name, digest="0")["solver"], name)
        self.assertEqual(len(bv._PROOFS), 4)

    def test_arithmetic_and_comparisons(self):
        # Leave the inputs symbolic. Z3 computes only the expected ground values.
        for width in (1, 8, 16, 32, 64, 128, 256):
            x, y = fresh(width), fresh(width)
            expressions = [
                x + y, x - y, x * y, -x, x & y, x | y, x ^ y, ~x,
                x << y, z.LShR(x, y), x >> y, z.URem(x, y),
                z.ULT(x, y), z.ULE(x, y), z.UGT(x, y), z.UGE(x, y),
                x < y, x <= y, x > y, x >= y, x == y, x != y,
                z.ZeroExt(width, x), z.SignExt(width, x),
                z.Concat(x, y), z.Extract(width, 1, z.Concat(x, y)),
                z.If(x < y, x, y), z.If(x == y, x < 0, y >= 0),
            ]
            high = 1 << (width - 1)
            for a, b in ((high, 1), (high + 1, 3), (3, high), (0, 0), (-1, -1), (1, 0)):
                with self.subTest(width=width, a=a, b=b):
                    inputs = (x, bv.bv(a, width)), (y, bv.bv(b, width))
                    expected = [e == z.simplify(z.substitute(e, *inputs)) for e in expressions]
                    fixed = z.And(*[v == value for v, value in inputs])
                    prove(z.Implies(fixed, z.And(*expected)), "both")

    def test_boolean_and_variadic(self):
        p, q, r = z.FreshBool(), z.FreshBool(), z.FreshBool()
        x, y, w = fresh(8), fresh(8), fresh(8)
        add = z.simplify(x + y + w)
        self.assertEqual(add.num_args(), 3)
        prove(z.And(
            z.And(), z.Not(z.Or()), z.And(p) == p, z.Or(q) == q,
            z.And(p, q, r) == z.Not(z.Or(z.Not(p), z.Not(q), z.Not(r))),
            z.Xor(p, q) == (p != q), z.Implies(p, q) == z.Or(z.Not(p), q),
            (p == q) == z.If(p, q, z.Not(q)),
            z.Distinct(x), z.Distinct(x, y, w) == z.And(x != y, y != w, x != w),
            z.Not(z.Distinct(p, q, r)), add == w + (y + x),
            z.BoolVal(True), z.Not(z.BoolVal(False)),
        ), "both")

    def test_wide_literal_and_independent_variables(self):
        for width in (1, 8, 2048):
            x, y = fresh(width), fresh(width)
            value = bv.bv(-1, width)
            prove(value == x | ~x, "both")
            with self.assertRaisesRegex(Reject, "^failed_condition$"):
                prove(x == y, "both")

    def test_shared_dag(self):
        x = fresh(8)
        expr = x
        for _ in range(1500):
            expr = expr + expr
        terms = solver.translate(solver.bw.TermManager(), expr)
        self.assertEqual(len(terms), 1501)
        prove(expr == 0, "both")

    def test_sat_diagnosis(self):
        x = fresh(16)
        for mode in ("z3", "bitwuzla", "both"):
            with patch.dict(os.environ, PARE_TV_SOLVER=mode):
                proof = bv.Proof(500)
                proof.check(x == x, "valid")
                proof.check(x != x, "first_failure")
                proof.check(z.BoolVal(False), "second_failure")
                with self.assertRaisesRegex(Reject, "^first_failure$"):
                    proof.prove("", 1)
        self.assertFalse(bv._PROOFS)

    def test_unsupported_even_in_dead_branches(self):
        x = fresh(8)
        n = z.FreshConst(z.IntSort())
        fn = z.FreshFunction(x.sort(), x.sort())
        for subexpr in (n == n, z.ForAll([x], x == x), fn(x) == x, z.RotateLeft(x, 1) == x):
            condition = z.Or(z.BoolVal(True), subexpr)
            for mode in ("auto", "bitwuzla", "both"):
                with self.subTest(mode=mode, subexpr=subexpr):
                    with self.assertRaisesRegex(Reject, "^unsupported_solver_op$"):
                        prove(condition, mode)
            self.assertEqual(prove(condition, "portfolio")["solver"], "z3")
        with self.assertRaisesRegex(Reject, "^unsupported_solver_op$"):
            prove(z.RotateLeft(x, 1) == x, "auto")
        with self.assertRaisesRegex(Reject, "^failed_condition$"):
            prove(z.RotateLeft(x, 1) == x, "portfolio")

    def test_later_disjunct_and_strict_backend(self):
        x, y = fresh(16), fresh(16)
        proof = bv.Proof(1000)
        proof.check(z.Implies(z.ULT(x, y), z.ULE(x, y)), "valid")
        proof.check(x != y, "equal_inputs")
        with patch.dict(os.environ, PARE_TV_SOLVER="bitwuzla"), patch.object(
                solver, "_z3", side_effect=AssertionError("unexpected fallback")):
            with self.assertRaisesRegex(Reject, "^equal_inputs$"):
                proof.prove("", 1)

    def test_early_unknown_fallback_respects_budget(self):
        p = z.FreshBool()
        with patch.object(solver, "_bitwuzla", return_value=solver.Result(z.unknown, 10)):
            with self.assertRaisesRegex(Reject, "^solver_unknown_or_timeout$"):
                prove(p == p, "auto")
            self.assertEqual(prove(p == p, "portfolio")["solver"], "z3")
            with self.assertRaisesRegex(Reject, "^failed_condition$"):
                prove(p, "portfolio")
            with self.assertRaisesRegex(Reject, "^solver_unknown_or_timeout$"):
                prove(p, "portfolio", limit=10)

    def test_disagreement_in_either_direction(self):
        for verdict in (z.sat, z.unsat):
            with patch.object(solver, "_bitwuzla", return_value=solver.Result(verdict, 1)):
                with self.assertRaisesRegex(Reject, "^solver_disagreement$"):
                    prove(z.BoolVal(verdict == z.sat), "both")
        self.assertFalse(bv._PROOFS)

    def test_native_and_monotonic_timeouts(self):
        # A wide unsigned subtraction needs bit-blasting. Neither clock
        # may yield a successful proof once the one millisecond budget expires.
        x, y = fresh(2048), fresh(2048)
        condition = z.Implies(z.And(z.UGT(y, 0), z.UGE(x, y)), z.ULT(x - y, x))
        for wsl in (False, True):
            with patch.object(solver, "_WSL", wsl):
                with self.assertRaisesRegex(Reject, "^solver_unknown_or_timeout$"):
                    prove(condition, "bitwuzla", limit=1)
        self.assertFalse(bv._PROOFS)

    def test_500_solver_lifetimes(self):
        # Reuse immutable expressions. Bypass the proof cache. Include
        # empty-check BCE proofs, split disjunctions, SAT models and aborts.
        x, n = fresh(64), fresh(64)
        bad = z.And(z.ULT(x, n), z.UGE(x + 1, n + 1), n != -1)
        a, b = fresh(2048), fresh(2048)
        hard = z.And(z.UGT(b, 0), z.UGE(a, b), z.UGE(a - b, a))
        cond = x != n
        with patch.object(solver, "_WSL", True):
            for i in range(500):
                if i % 25 == 0:
                    gc.collect()
                    with self.assertRaisesRegex(Reject, "^solver_unknown_or_timeout$"):
                        solver.solve("bitwuzla", hard, [], 1)
                elif i % 3 == 0:
                    with self.assertRaisesRegex(Reject, "^equal$"):
                        solver.solve("bitwuzla", z.Or(bad, z.Not(cond)), [(cond, "equal")], 500)
                else:
                    self.assertEqual(solver.solve("auto", bad, [], 500)[0], "bitwuzla+z3")

    def test_unknown_and_timeout(self):
        bw = solver.bw
        factory = bw.Bitwuzla

        def interrupted(tm, options):
            self.assertEqual(options.get(bw.Option.TIME_LIMIT_PER), 123)
            self.assertTrue(options.get(bw.Option.PRODUCE_MODELS))
            instance = factory(tm, options)
            instance.configure_terminator(lambda: True)
            return instance

        x, y = fresh(32), fresh(32)
        with patch.object(solver, "_WSL", False), patch.object(bw, "Bitwuzla", interrupted):
            for mode in ("bitwuzla", "both"):
                with self.assertRaisesRegex(Reject, "^solver_unknown_or_timeout$"):
                    prove(z.ULT(x, y), mode, limit=123)
        with patch.object(solver, "_bitwuzla", return_value=solver.Result(z.unsat, 124)):
            with self.assertRaisesRegex(Reject, "^solver_unknown_or_timeout$"):
                prove(x == x, "bitwuzla", limit=123)
        self.assertFalse(bv._PROOFS)


if __name__ == "__main__":
    unittest.main()
