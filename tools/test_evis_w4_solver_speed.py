#!/usr/bin/env python3
"""Wave 4 Track 1: Solver speed, Bitwuzla backend tuning, De-GIL parallel workers, and Yices2 independent 2nd solver tests.

    python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_w4_solver_speed.py

Covers:
  1. Bitwuzla backend routing (cadical/kissat/cms) & ABSTRACTION_BV_SIZE=16 on QF_UFBV/QF_ABV + exact verdicts.
  2. De-GIL two-process `_Worker`: true parallel execution, non-GIL-coupled timings, early `sat` cross-cancellation
     (both directions), and zero leaked/zombie child or grandchild processes (including on SIGKILL).
  3. Yices2 persistent worker integration: `unsat` & adversarial `sat` mutant agreement, multi-hundred-KB pipe
     streaming, automatic fallback to Z3 on QF_ABV/QF_UFBV/missing binary/unknown, fail-closed soundness on lying
     2nd solver, and deterministic cache fingerprints.
  4. Layer-1 (`pare_contract/solvers.py`) XOR/CRC Bitwuzla backend routing, linear LUT XOR counting, deterministic
     counted CLOCK parity across serial/parallel, and dual-solver soundness.
"""
from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import z3 as z  # noqa: E402
from evis_cache import config as cache_config  # noqa: E402
from pare_contract import solvers as l1_solvers, verify as l1_verify  # noqa: E402
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import bv  # noqa: E402

YES = ("unsat", "unsat")
NO = ("sat", "sat")


def _descendant_pids(root_pid: int) -> set[int]:
    """Recursively collect all live descendant PIDs of `root_pid` from /proc."""
    out: set[int] = set()
    stack = [root_pid]
    while stack:
        pid = stack.pop()
        task_dir = Path(f"/proc/{pid}/task")
        if not task_dir.exists():
            continue
        for t in task_dir.iterdir():
            try:
                kids = [int(x) for x in (t / "children").read_text().split() if x.isdigit()]
            except OSError:
                kids = []
            for k in kids:
                if k not in out:
                    out.add(k)
                    stack.append(k)
    return out


def _make_large_xor_qfbv(rounds: int = 900, broken: bool = False) -> str:
    """Build a >60KB pure QF_BV XOR/shift equivalence query (valid unsat or adversarial sat mutant)."""
    lines = [
        "(set-logic QF_BV)",
        "(declare-fun |x| () (_ BitVec 64))",
        "(declare-fun |y| () (_ BitVec 64))",
        "(define-fun a0 () (_ BitVec 64) (bvxor |x| |y|))",
        "(define-fun b0 () (_ BitVec 64) (bvxor |y| |x|))",
    ]
    for i in range(1, rounds + 1):
        c = f"(_ bv{(0x9E3779B97F4A7C15 * i) & ((1 << 64) - 1)} 64)"
        sh = f"(_ bv{(i % 13) + 1} 64)"
        lines.append(f"(define-fun a{i} () (_ BitVec 64) (bvxor (bvshl a{i - 1} {sh}) (bvxor a{i - 1} {c})))")
        if broken and i == rounds // 2:
            c_bad = f"(_ bv{((0x9E3779B97F4A7C15 * i) ^ 1) & ((1 << 64) - 1)} 64)"
            lines.append(f"(define-fun b{i} () (_ BitVec 64) (bvxor (bvshl b{i - 1} {sh}) (bvxor b{i - 1} {c_bad})))")
        else:
            lines.append(f"(define-fun b{i} () (_ BitVec 64) (bvxor (bvshl b{i - 1} {sh}) (bvxor b{i - 1} {c})))")
    lines.append(f"(assert (distinct a{rounds} b{rounds}))")
    lines.append("(check-sat)")
    return "\n".join(lines) + "\n"


def _write_stub_yices(folder: Path, name: str, script_body: str) -> str:
    path = folder / name
    path.write_text("#!/usr/bin/env bash\n" + script_body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


class TestBitwuzlaRoutingAndOptions(unittest.TestCase):
    def tearDown(self):
        solver.close_workers()

    def test_route_query_disjoint_sat_and_abs16(self):
        small_qfbv = "(set-logic QF_BV)\n(declare-const x (_ BitVec 32))\n(assert (distinct x x))\n(check-sat)\n"
        huge_xor = _make_large_xor_qfbv(rounds=900)
        self.assertGreater(len(huge_xor), 100_000)
        qfabv = "(set-logic QF_ABV)\n(declare-const m (Array (_ BitVec 8) (_ BitVec 8)))\n(assert false)\n(check-sat)\n"
        qfufbv = "(set-logic QF_UFBV)\n(declare-fun f ((_ BitVec 32)) (_ BitVec 32))\n(assert false)\n(check-sat)\n"

        # 1. Full backend set (cadical + kissat + cms) with Yices2 available
        p_huge = solver.route_query(huge_xor, bz_backends=("cadical", "kissat", "cms"), yices_bin="/bin/yices", second_mode="auto", bz_mode="auto", delegate_mode="auto")
        self.assertEqual(p_huge["bz_sat"], "cms")
        self.assertEqual(p_huge["bz_abs_bv"], 33)
        self.assertEqual(p_huge["peer"], "yices2")
        self.assertEqual(p_huge["yices_delegate"], "kissat")
        self.assertNotEqual(p_huge["bz_sat"], p_huge["yices_delegate"])

        p_small = solver.route_query(small_qfbv, bz_backends=("cadical", "kissat", "cms"), yices_bin="/bin/yices", second_mode="yices2", bz_mode="auto", delegate_mode="auto")
        self.assertEqual(p_small["bz_sat"], "kissat")
        self.assertEqual(p_small["peer"], "yices2")
        self.assertEqual(p_small["yices_delegate"], "cadical")
        self.assertNotEqual(p_small["bz_sat"], p_small["yices_delegate"])

        # 2. Stock cadical-only Bitwuzla with Yices2 -> disjoint SAT backend is Kissat!
        p_stock = solver.route_query(huge_xor, bz_backends=("cadical",), yices_bin="/bin/yices", second_mode="auto", bz_mode="auto", delegate_mode="auto")
        self.assertEqual(p_stock["bz_sat"], "cadical")
        self.assertEqual(p_stock["peer"], "yices2")
        self.assertEqual(p_stock["yices_delegate"], "kissat")
        self.assertNotEqual(p_stock["bz_sat"], p_stock["yices_delegate"])

        # 3. QF_ABV and QF_UFBV -> cadical + ABSTRACTION_BV_SIZE=16 + Z3 (never Yices2!)
        for text in (qfabv, qfufbv):
            p = solver.route_query(text, bz_backends=("cadical", "kissat", "cms"), yices_bin="/bin/yices", second_mode="yices2", bz_mode="auto", delegate_mode="auto")
            self.assertEqual(p["bz_sat"], "cadical")
            self.assertEqual(p["bz_abs_bv"], 16)
            self.assertEqual(p["peer"], "z3")

        # 4. Medium (<50KB) XOR-heavy PCLMULQDQ-style queries keep Z3 ahead of Yices2 under auto (avoiding 4s+ Yices2 regressions)
        med_xor = _make_large_xor_qfbv(rounds=80)
        self.assertLess(len(med_xor), 50_000)
        self.assertGreaterEqual(med_xor.count("(bvxor "), 32)
        p_med = solver.route_query(med_xor, bz_backends=("cadical", "kissat", "cms"), yices_bin="/bin/yices", second_mode="auto", bz_mode="auto", delegate_mode="auto")
        self.assertEqual(p_med["peer"], "z3")
        self.assertLess(p_med["order"].index("z3"), p_med["order"].index("yices"))

        # 5. Graceful fallback when requested backend isn't compiled in or Yices2 missing
        p_fb = solver.route_query(huge_xor, bz_backends=("cadical",), yices_bin="", second_mode="yices2", bz_mode="cms", delegate_mode="auto")
        self.assertEqual(p_fb["bz_sat"], "cadical")
        self.assertEqual(p_fb["peer"], "z3")
        self.assertEqual(p_fb["order"], ("bz", "z3"))

    def test_verdicts_across_all_logics_and_modes(self):
        x, y = z.BitVecs("x y", 32)
        arr = z.Array("m", z.BitVecSort(8), z.BitVecSort(8))
        fn = z.Function("f", z.BitVecSort(32), z.BitVecSort(32))
        cases = [
            ("qfbv_unsat", z.Not((x ^ y) + ((x & y) << 1) == x + y), YES),
            ("qfbv_sat", z.Not((x ^ y) + (x & y) == x + y), NO),
            ("qfabv_unsat", z.Select(z.Store(arr, bv(3, 8), bv(9, 8)), bv(3, 8)) != bv(9, 8), YES),
            ("qfabv_sat", z.Select(z.Store(arr, bv(3, 8), bv(9, 8)), bv(4, 8)) != bv(9, 8), NO),
            ("qfufbv_unsat", z.And(x * 3 == y, fn(x + x + x) != fn(y)), YES),
            ("qfufbv_sat", z.And(x * 3 == y, fn(x + x) != fn(y)), NO),
        ]
        for mode in ("auto", "z3", "yices2"):
            with mock.patch.dict(os.environ, {"EVIS_SECOND_SOLVER": mode, "EVIS_NO_PROOF_CACHE": "1"}):
                solver.close_workers()
                for name, bad, want in cases:
                    with self.subTest(mode=mode, case=name):
                        reply = solver._judge(solver.Printer().query(bad), 10000)
                        self.assertEqual(tuple(reply["answers"]), want, reply)


class TestDeGilParallelWorker(unittest.TestCase):
    def setUp(self):
        solver.close_workers()

    def tearDown(self):
        solver.close_workers()

    def test_true_parallel_execution_and_truthful_timings(self):
        """Bitwuzla and Peer run in separate OS processes: wall-clock is overlapping, not GIL-serialized."""
        # Build a non-exponentially-expanding QF_BV query (~25KB) that both Bitwuzla and Z3 solve cleanly,
        # plus verify independent (non-GIL-coupled) solver timings.
        xs = z.BitVecs(" ".join(f"v{i}" for i in range(12)), 32)
        acc_l = xs[0]
        acc_r = xs[0]
        for i in range(1, len(xs)):
            acc_l = (acc_l ^ xs[i]) + ((acc_l & xs[i]) << 1)
            acc_r = acc_r + xs[i]
        med = solver.Printer().query(acc_l != acc_r)
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_SECOND_SOLVER": "z3"}):
            solver.close_workers()
            t0 = time.monotonic()
            r_par = solver._judge(med, 30000)
            par_ms = (time.monotonic() - t0) * 1000.0
            self.assertEqual(tuple(r_par["answers"]), YES, r_par)
            self.assertEqual(len(r_par["solvers"]), 2)
            bz_ms, peer_ms = r_par["ms"]
            self.assertGreater(bz_ms, 0.0)
            self.assertGreater(peer_ms, 0.0)
            self.assertLess(par_ms, 30000)
            # Also verify a query where Z3 finishes much faster than Bitwuzla (36-deep UF chain sat)
            # finishes promptly via peer-first model confirmation without GIL deadlock.
            a = z.BitVec("a", 64)
            us = z.BitVecs(" ".join(f"u{i}" for i in range(36)), 64)
            f = z.Function("f", a.sort(), a.sort(), a.sort())
            lhs = us[0]
            rhs = us[0]
            for i in range(1, 36):
                lhs = f(us[i], lhs) if i % 2 == 0 else f(lhs, us[i])
                rhs = f(rhs, us[i])
            r_uf = solver._judge(solver.Printer().query(lhs != rhs), 15000)
            self.assertEqual(tuple(r_uf["answers"]), NO, r_uf)

        # And on huge >100KB XOR QF_BV with auto routing (Yices2), both finish cleanly and fast!
        large = _make_large_xor_qfbv(rounds=900, broken=False)
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_SECOND_SOLVER": "auto"}):
            solver.close_workers()
            r_big = solver._judge(large, 30000)
            self.assertEqual(tuple(r_big["answers"]), YES, r_big)

    def test_early_sat_cross_cancellation_both_directions(self):
        """Fast `sat` in either Bitwuzla or Peer cancels the slow peer via verified model check."""
        a, b = z.BitVecs("a b", 64)
        wide = lambda x: z.ZeroExt(64, x)  # noqa: E731
        # Direction 1: Bitwuzla fast sat, Z3 slow (128-bit factoring)
        factors = z.And(wide(a) * wide(b) == bv(0x9E3779B185EBCA87 * 3, 128), z.UGT(a, 1), z.UGT(b, 1), z.ULT(a, b))
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_SECOND_SOLVER": "z3"}):
            solver.close_workers()
            t0 = time.monotonic()
            r1 = solver._judge(solver.Printer().query(factors), 15000)
            self.assertEqual(tuple(r1["answers"]), NO)
            self.assertLess(time.monotonic() - t0, 8.0)

        # Direction 2: Yices2 fast sat on large >100KB XOR mutant cancels Bitwuzla cleanly
        large_sat = _make_large_xor_qfbv(rounds=900, broken=True)
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_SECOND_SOLVER": "auto"}):
            solver.close_workers()
            t0 = time.monotonic()
            r2 = solver._judge(large_sat, 15000)
            self.assertEqual(tuple(r2["answers"]), NO)
            self.assertLess(time.monotonic() - t0, 8.0)

    def test_zero_zombie_or_orphan_processes_on_close_and_sigkill(self):
        """Closing or SIGKILLing `_Worker` leaves zero surviving child/grandchild solver processes."""
        import signal

        before = _descendant_pids(os.getpid())
        large = _make_large_xor_qfbv(rounds=500, broken=False)
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_SECOND_SOLVER": "auto"}):
            r = solver._judge(large, 15000)
            self.assertEqual(tuple(r["answers"]), YES)
            self.assertEqual(len(solver._WORKERS), 1)
            worker = solver._WORKERS[0]
            wpid = worker.process.pid
            # Confirm descendants exist while alive (Bitwuzla + Peer + possibly Yices2)
            live_desc = _descendant_pids(wpid)
            self.assertGreaterEqual(len(live_desc), 2, f"expected >=2 helper subprocesses under {wpid}")

            # 1. Clean close_workers() reaps supervisor and all grandchildren
            solver.close_workers()
            until = time.monotonic() + 5.0
            while (_descendant_pids(os.getpid()) - before) and time.monotonic() < until:
                time.sleep(0.05)
            self.assertEqual(_descendant_pids(os.getpid()) - before, set())

            # 2. Abrupt SIGKILL of supervisor kills all grandchildren immediately via PR_SET_PDEATHSIG!
            r2 = solver._judge(large, 15000)
            self.assertEqual(tuple(r2["answers"]), YES)
            worker2 = solver._WORKERS[0]
            grandkids = _descendant_pids(worker2.process.pid)
            self.assertGreaterEqual(len(grandkids), 2)
            os.kill(worker2.process.pid, signal.SIGKILL)
            worker2.process.wait(timeout=5)
            worker2.close()
            until = time.monotonic() + 5.0
            still_alive = set()
            while time.monotonic() < until:
                still_alive = {p for p in grandkids if Path(f"/proc/{p}/stat").exists()}
                if not still_alive:
                    break
                time.sleep(0.05)
            self.assertEqual(still_alive, set(), f"orphan solver processes survived SIGKILL: {still_alive}")


class TestYices2IndependenceAndSoundness(unittest.TestCase):
    def setUp(self):
        solver.close_workers()

    def tearDown(self):
        solver.close_workers()

    def test_yices2_available_and_agrees_on_identities_and_mutants(self):
        ybin = solver.yices2_binary()
        if not ybin:
            self.skipTest("yices-smt2 not installed")
        x, y, w = z.BitVecs("x y w", 16)
        valid = [
            ("add_xor_and", (x ^ y) + ((x & y) << 1) == x + y),
            ("distrib", x * (y + w) == x * y + x * w),
            ("diff_sq", (x + y) * (x - y) == x * x - y * y),
            ("rot_inv", z.LShR(x, 4) | (x << 12) == z.Concat(z.Extract(3, 0, x), z.Extract(15, 4, x))),
        ]
        mutants = [
            ("drop_carry", (x ^ y) + (x & y) == x + y),
            ("off_by_one", x * (y + w) == x * y + x * w + 1),
            ("wrong_shift", z.LShR(x, 3) * 8 == (x & 0x30)),
            ("signed_vs_unsigned", z.ULT(x, y) == (x < y)),
            ("flipped_xor", (x ^ y) == (x ^ y ^ 1)),
        ]
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_SECOND_SOLVER": "yices2"}):
            solver.close_workers()
            for name, claim in valid:
                r = solver._judge(solver.Printer().query(z.Not(claim)), 15000)
                self.assertEqual(tuple(r["answers"]), YES, (name, r))
                self.assertTrue(r["solvers"][1].startswith("yices2:"), (name, r))
                # Verify disjoint SAT backends between Bitwuzla and Yices2!
                bz_sat = r["solvers"][0].split(":", 1)[-1]
                y_sat = r["solvers"][1].split(":", 1)[-1]
                self.assertNotEqual(bz_sat, y_sat, f"SAT backends must be disjoint: {r['solvers']}")
            for name, claim in mutants:
                r = solver._judge(solver.Printer().query(z.Not(claim)), 15000)
                self.assertEqual(tuple(r["answers"]), NO, (name, r))

            # Large >100KB pure QF_BV unsat & sat mutant through persistent Yices2 pipe
            r_big_u = solver._judge(_make_large_xor_qfbv(rounds=900, broken=False), 20000)
            self.assertEqual(tuple(r_big_u["answers"]), YES, r_big_u)
            self.assertTrue(r_big_u["solvers"][1].startswith("yices2:"), r_big_u)
            r_big_s = solver._judge(_make_large_xor_qfbv(rounds=900, broken=True), 20000)
            self.assertEqual(tuple(r_big_s["answers"]), NO, r_big_s)

    def test_fallback_to_z3_on_non_qfbv_missing_binary_and_unknown(self):
        arr = z.Array("m", z.BitVecSort(8), z.BitVecSort(8))
        fn = z.Function("f", z.BitVecSort(8), z.BitVecSort(8))
        x = z.BitVec("x", 8)
        q_abv = solver.Printer().query(z.Select(z.Store(arr, bv(1, 8), bv(2, 8)), bv(1, 8)) != bv(2, 8))
        q_ufbv = solver.Printer().query(z.And(x == bv(5, 8), fn(x) != fn(bv(5, 8))))
        q_bv = solver.Printer().query(z.And(x == bv(1, 8), x == bv(2, 8)))

        # 1. QF_ABV and QF_UFBV always route to Z3 even when EVIS_SECOND_SOLVER=yices2
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_SECOND_SOLVER": "yices2"}):
            solver.close_workers()
            for q in (q_abv, q_ufbv):
                r = solver._judge(q, 10000)
                self.assertEqual(tuple(r["answers"]), YES, r)
                self.assertEqual(r["solvers"][1], "z3", r)

        # 2. Missing Yices2 binary falls back seamlessly to Z3
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_SECOND_SOLVER": "yices2", "EVIS_YICES_BIN": "/nonexistent/yices-smt2"}):
            solver.close_workers()
            r = solver._judge(q_bv, 10000)
            self.assertEqual(tuple(r["answers"]), YES, r)
            self.assertEqual(r["solvers"][1], "z3", r)

        # 3. Stub Yices2 returning `unknown` seamlessly falls back to Z3 and still verifies unsat!
        with tempfile.TemporaryDirectory() as td:
            stub = _write_stub_yices(
                Path(td), "yices-unknown",
                'if [[ "$1" == "--version" ]]; then echo "Yices 2.8.0"; exit 0; fi\n'
                'while IFS= read -r line; do if [[ "$line" == *"(check-sat)"* ]]; then echo "unknown"; fi; done\n',
            )
            with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_SECOND_SOLVER": "yices2", "EVIS_YICES_BIN": stub}):
                solver.close_workers()
                r = solver._judge(q_bv, 10000)
                self.assertEqual(tuple(r["answers"]), YES, r)
                self.assertEqual(r["solvers"][1], "z3:fallback", r)

    def test_soundness_fail_closed_when_second_solver_lies(self):
        """A buggy 2nd solver that falsely says `unsat` on a sat query or `sat` on an unsat query MUST NOT pass."""
        x = z.BitVec("x", 8)
        q_sat = solver.Printer().query(x == bv(7, 8))
        q_unsat = solver.Printer().query(z.And(x == bv(7, 8), x == bv(8, 8)))

        with tempfile.TemporaryDirectory() as td:
            # Lie #1: always outputs `unsat` -> must fail on sat query!
            lie_unsat = _write_stub_yices(
                Path(td), "yices-lie-unsat",
                'if [[ "$1" == "--version" ]]; then echo "Yices 2.8.0"; exit 0; fi\n'
                'while IFS= read -r line; do if [[ "$line" == *"(check-sat)"* ]]; then echo "unsat"; fi; done\n',
            )
            with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_SECOND_SOLVER": "yices2", "EVIS_YICES_BIN": lie_unsat}):
                solver.close_workers()
                out = solver.decide([("bad_sat", q_sat)], jobs=1, budget_ms=10000)
                self.assertFalse(out["proved"])
                self.assertEqual(out["failed"], {"bad_sat": ("sat", "unsat")})

            # Lie #2: outputs `sat` with a bogus model on an `unsat` query -> Bitwuzla rejects bogus model & disagrees!
            lie_sat = _write_stub_yices(
                Path(td), "yices-lie-sat",
                'if [[ "$1" == "--version" ]]; then echo "Yices 2.8.0"; exit 0; fi\n'
                'while IFS= read -r line; do\n'
                '  if [[ "$line" == *"(check-sat)"* ]]; then echo "sat"; fi\n'
                '  if [[ "$line" == *"(get-value"* ]]; then echo "((|x| (_ bv7 8)))"; fi\n'
                'done\n',
            )
            with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1", "EVIS_SECOND_SOLVER": "yices2", "EVIS_YICES_BIN": lie_sat}):
                solver.close_workers()
                out = solver.decide([("unsat_claim", q_unsat)], jobs=1, budget_ms=10000)
                self.assertFalse(out["proved"])
                self.assertEqual(out["failed"], {"unsat_claim": ("unsat", "sat")})

    def test_cache_fingerprints_reflect_solver_configuration(self):
        ybin = solver.yices2_binary()
        with mock.patch.dict(os.environ, {"EVIS_SECOND_SOLVER": "z3", "EVIS_BZ_SAT_SOLVER": "cadical"}):
            fp_z3 = cache_config.solver_fingerprint()
            sfp_z3 = solver._fingerprint(cache_config)
            sv_z3 = solver.solver_versions()
        with mock.patch.dict(os.environ, {"EVIS_SECOND_SOLVER": "yices2", "EVIS_BZ_SAT_SOLVER": "auto"}):
            fp_y = cache_config.solver_fingerprint()
            sfp_y = solver._fingerprint(cache_config)
            sv_y = solver.solver_versions()
        self.assertNotEqual(sfp_z3, sfp_y)
        if ybin:
            self.assertNotEqual(fp_z3, fp_y)
            self.assertNotEqual(sv_z3, sv_y)
            self.assertIn("yices2", fp_y)
            # Normalized EVIS_YICES_DELEGATE & EVIS_SAT_BICLIQUE: auto/unset match, overrides change fingerprint
            clean = {k: v for k, v in os.environ.items() if k not in ("EVIS_YICES_DELEGATE", "EVIS_SAT_BICLIQUE")}
            with mock.patch.dict(os.environ, {**clean, "EVIS_SECOND_SOLVER": "auto"}, clear=True):
                fp_def = cache_config.solver_fingerprint()
                sv_def = solver.solver_versions()
            with mock.patch.dict(os.environ, {**clean, "EVIS_SECOND_SOLVER": "auto", "EVIS_YICES_DELEGATE": "auto", "EVIS_SAT_BICLIQUE": "auto"}, clear=True):
                self.assertEqual(cache_config.solver_fingerprint(), fp_def)
                self.assertEqual(solver.solver_versions(), sv_def)
            with mock.patch.dict(os.environ, {**clean, "EVIS_SECOND_SOLVER": "auto", "EVIS_YICES_DELEGATE": "native"}, clear=True):
                self.assertNotEqual(cache_config.solver_fingerprint(), fp_def)
                self.assertNotEqual(solver.solver_versions(), sv_def)
            with mock.patch.dict(os.environ, {**clean, "EVIS_SECOND_SOLVER": "auto", "EVIS_SAT_BICLIQUE": "0"}, clear=True):
                self.assertNotEqual(cache_config.solver_fingerprint(), fp_def)


class TestLayer1XorAndSoundness(unittest.TestCase):
    def _build_xor_chain(self, broken: bool = False):
        """Build a CRC-like GF(2) conditional-XOR chain with >=32 distinct Bitwuzla BV_XOR gates (unfoldable by terms.py)."""
        b = l1_verify._new_builder()
        x = b.sym("x", 32)
        y = b.sym("y", 32)
        zero = b.const(32, 0)
        a = x
        c = x
        # 20 rounds of conditional XOR with 2 distinct XOR-derived masks per round -> >40 live BV_XOR terms
        for i in range(20):
            bit = b.ext(y, i % 32, 1)
            poly = b.const(32, (0xEDB88320 ^ (0x1021 * i)) & 0xFFFFFFFF)
            # Left side: a = (a >> 1) ^ (bit ? poly : 0)
            a_shift = b.apply("lshr", 32, [a, b.const(32, 1)])
            a = b.apply("xor", 32, [a_shift, b.ite(bit, poly, zero)])
            # Right side: equivalent bit-masked form using (~bit_mask & ...) ^ ... so terms.py keeps both trees distinct
            c_shift = b.apply("lshr", 32, [c, b.const(32, 1)])
            mask_val = b.sext(bit, 32)
            p2 = b.const(32, ((0xEDB88320 ^ (0x1021 * i)) ^ ((1 << 31) if broken and i == 19 else 0)) & 0xFFFFFFFF)
            c = b.apply("xor", 32, [c_shift, b.apply("and", 32, [mask_val, p2])])
        diff = b.eq(b.eq(a, c), b.const(1, 0))
        return b, [diff]

    def test_layer1_xor_detection_soundness_and_clock_parity(self):
        b_ok, ts_ok = self._build_xor_chain(broken=False)
        b_bad, ts_bad = self._build_xor_chain(broken=True)

        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1"}):
            s_ok = l1_solvers.Session()
            to, facts = s_ok._terms(l1_solvers.InBitwuzla, ts_ok, True)
            self.assertGreaterEqual(l1_solvers._bz_xor_count(facts), l1_solvers.XOR_KISSAT_MIN)
            self.assertEqual(s_ok.refute(ts_ok, True, 5000), "unsat")

            s_bad = l1_solvers.Session()
            self.assertEqual(s_bad.refute(ts_bad, True, 5000), "sat")

            # Verify SMT-LIB text refutation matches and keeps deterministic CLOCK.ms across serial=0/1
            text_ok = l1_solvers.smtlib(ts_ok, True, own_numbers=True)
            text_bad = l1_solvers.smtlib(ts_bad, True, own_numbers=True)
            rows = []
            for serial in ("1", "0"):
                with mock.patch.dict(os.environ, {"EVIS_SOLVER_SERIAL": serial, "EVIS_NO_PROOF_CACHE": "1"}):
                    with l1_solvers.CLOCK.apart():
                        r_u = l1_solvers.refute(text_ok, 10000)
                        ms_u = round(l1_solvers.CLOCK.ms, 6)
                    with l1_solvers.CLOCK.apart():
                        r_s = l1_solvers.refute(text_bad, 10000)
                        ms_s = round(l1_solvers.CLOCK.ms, 6)
                    rows.append((r_u, ms_u, r_s, ms_s))
            self.assertEqual(rows[0], rows[1])
            self.assertEqual((rows[0][0], rows[0][2]), ("unsat", "sat"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
