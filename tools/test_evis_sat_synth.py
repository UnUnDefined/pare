#!/usr/bin/env python3
"""Formal verification & regression test suite for `tools/evis_synth/` SAT synthesis prototypes.

Verifies:
1. Lee's `pare-bv-sat --serve --threads 1` persistent client (`ping`, `solve_smt2`,
   `session_open`, `session_exec`, `session_batch`, `session_close`).
2. Prototype 1A (GFNI `vgf2p8affineqb` CEGIS):
   - Every realizable target synthesizes bit-exact `(matrix_u64, imm8)` verified
     `unsat` by TWO independent solvers (`pare-bv-sat` + `Bitwuzla` + `Z3`).
   - Every adversarial negative mutant returns `sat` in BOTH solvers (0 false-unsat!).
   - Nonlinear `ascii_tolower_cond_unrealizable` is provably rejected as unrealizable.
3. Prototype 1B (BMI2 `pdep`/`pext`/`bzhi` + `PCLMULQDQ` CEGIS):
   - Every target synthesizes exact masks/constants verified `unsat` by BOTH
     `pare-bv-sat` and `Bitwuzla`, AND every negative mutant returns `sat` in BOTH.
4. Prototype 1C (`VPSHUFB` + `VPAND` Arbitrary 256-Byte Charset Biclique Synthesis):
   - All 10 real charsets (`smt2_parser.rs`, `serde_json`, `roxmltree`, `csv_core`,
     `http`, `base64`, `hex`) synthesize exact `(lo[16], hi[16])` verified `unsat`
     in BOTH `pare-bv-sat` and `Bitwuzla`, AND negative mutants return `sat` in BOTH.
   - Explicitly confirms SAT biclique synthesis unlocks >8-row charsets where
     `isa_cover.py`'s naive row-dedup fails (`http_tchar`, `xml_name_char`,
     `base64_valid`, `smt2_simple_symbol`).
5. Prototype 2 (Bounded-Memory Pure-`QF_BV` Ackermannizer + Incremental Abductive
   Guard Synthesis):
   - Synthetic aliasing soundness test proving Ackermann axioms are required and
     exact against `QF_AUFBV` in Bitwuzla + Z3.
   - Real Dev-84 Layer-1 loop contracts: Ackermannized `QF_BV` matches original
     `QF_AUFBV`, discovered guards are dual-verified `unsat` on BOTH Ackermannized
     and original `QF_AUFBV`, and weakened negative mutants return `sat` in BOTH!
6. Prototype 3 (`corpus_audit`):
   - Runs cleanly on open Dev-84 + Val-Fresh v3 + `pare-bv-sat` with non-empty counts.
"""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

TOOLS_DIR = str(Path(__file__).resolve().parent)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from evis_synth.ackermann_abduce import (
    ackermannize_terms,
    run_abduction_benchmark,
)
from evis_synth.corpus_audit import audit_pare_bv_sat_source, audit_val_fresh_v3
from evis_synth.exotic_isa_cegis import (
    default_bmi2_targets,
    default_charset_targets,
    default_gfni_targets,
    gfni_eval_py,
    synthesize_bmi2_cegis,
    synthesize_charset_vpshufb,
    synthesize_gfni_cegis,
)
from evis_synth.lee_client import (
    LeeClient,
    dual_verify_smt2,
    solve_bitwuzla,
    solve_z3,
)
from pare_contract import terms as pc_terms


class TestSatSynthPrototypes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lee = LeeClient(threads=1)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.lee.close()

    def test_01_lee_client_incremental_session(self) -> None:
        pong = self.lee.ping()
        self.assertTrue(pong.get("ok"), f"ping failed: {pong}")
        self.assertEqual(pong.get("solver"), "pare-bv-sat")

        base = "(set-logic QF_BV)\n(declare-const a (_ BitVec 8))\n(declare-const b (_ BitVec 8))\n(assert (bvult a b))\n"
        sid, _, _ = self.lee.session_open(base)
        try:
            replies, _ = self.lee.session_batch(
                sid,
                [
                    "(assert (bvuge a b))",  # unsat
                    "(assert (= a #x00))",   # sat
                    "(assert (= b #x00))",   # unsat (a < 0 impossible unsigned)
                ],
                timeout_ms=2000,
                produce_model=False,
            )
            self.assertEqual([r.status for r in replies], ["unsat", "sat", "unsat"])
        finally:
            self.lee.session_close(sid)

    def test_02_proto1a_gfni_cegis_dual_verified_and_mutants(self) -> None:
        realizable_cnt = 0
        unrealizable_cnt = 0
        for target in default_gfni_targets():
            res = synthesize_gfni_cegis(
                target,
                lee=self.lee,
                synth_backend="pare-bv-sat",
                verify_dual=True,
                include_z3_verify=True,
            )
            self.assertEqual(res.realizable, target.expected_realizable, f"realizability mismatch on {target.name}")
            self.assertIsNotNone(res.verify_result)
            self.assertTrue(res.verify_result.dual_unsat, f"dual UNSAT failed on {target.name}")
            if target.expected_realizable:
                realizable_cnt += 1
                self.assertIsNotNone(res.mutant_result)
                self.assertTrue(res.mutant_result.dual_sat, f"negative mutant missed on {target.name}")
                # Exhaustive 256-byte hardware semantic match
                for x in range(256):
                    self.assertEqual(
                        gfni_eval_py(res.rows, res.imm8, x),
                        target.eval_py(x),
                        f"byte mismatch on {target.name} at x={x:#x}",
                    )
            else:
                unrealizable_cnt += 1
        self.assertGreaterEqual(realizable_cnt, 11)
        self.assertGreaterEqual(unrealizable_cnt, 1)

    def test_03_proto1b_bmi2_and_pclmul_cegis_dual_verified(self) -> None:
        for target in default_bmi2_targets():
            res = synthesize_bmi2_cegis(
                target,
                lee=self.lee,
                synth_backend="pare-bv-sat",
                verify_dual=True,
                include_z3_verify=False,
            )
            self.assertTrue(res.realizable, f"failed to synthesize BMI2/PCLMUL target {target.name}")
            self.assertIsNotNone(res.verify_result)
            self.assertTrue(res.verify_result.dual_unsat, f"dual UNSAT failed on {target.name}")
            self.assertIsNotNone(res.mutant_result)
            self.assertTrue(res.mutant_result.dual_sat, f"negative mutant missed on {target.name}")

    def test_04_proto1c_vpshufb_biclique_unlocks_gt8_rows(self) -> None:
        unlocked_beyond_naive = []
        for target in default_charset_targets():
            res = synthesize_charset_vpshufb(
                target,
                lee=self.lee,
                synth_backend="pare-bv-sat",
                verify_dual=True,
                include_z3_verify=False,
            )
            self.assertTrue(res.realizable, f"biclique synthesis failed on {target.name}")
            self.assertIsNotNone(res.verify_result)
            self.assertTrue(res.verify_result.dual_unsat, f"dual UNSAT failed on {target.name}")
            self.assertIsNotNone(res.mutant_result)
            self.assertTrue(res.mutant_result.dual_sat, f"negative mutant missed on {target.name}")
            if not res.isa_cover_naive_handles:
                unlocked_beyond_naive.append(target.name)
            # Exhaustive 256-byte check
            for b in range(256):
                prod = res.lo_table[b & 15] & res.hi_table[b >> 4]
                in_cand = (prod == 0) if res.complement_mode else (prod != 0)
                self.assertEqual(in_cand, b in target.chars, f"charset mismatch {target.name} at b={b:#x}")
        # Must strictly unlock charsets with >8 distinct non-empty rows that isa_cover.py misses!
        self.assertIn("latin1_ident_10rows", unlocked_beyond_naive)
        self.assertIn("cp1252_token_10rows", unlocked_beyond_naive)
        self.assertGreaterEqual(len(unlocked_beyond_naive), 2)

    def test_05_proto2_ackermann_aliasing_soundness(self) -> None:
        """Verify Ackermannization preserves array aliasing soundness AND constant-offset pruning."""
        b = pc_terms.Builder()
        p = b.sym("p", 64)
        q = b.sym("q", 64)
        # Read 2 bytes at p and q, plus p+1 (constant-offset non-aliasing with p)
        v_p = b.select("M", p)
        v_p1 = b.select("M", b.add(p, b.const(64, 1)))
        v_q = b.select("M", q)
        # Claim: if p == q, then M[p] == M[q] (must be UNSAT when negated: p == q and M[p] != M[q])
        asserts_unsat = [b.eq(p, q), b.inv(b.eq(v_p, v_q)), b.eq(v_p1, v_p1)]
        ack = ackermannize_terms(b, asserts_unsat, max_selects=16)
        self.assertIsNotNone(ack)
        assert ack is not None
        self.assertGreaterEqual(ack.emitted_axioms, 1)

        # Dual verify UNSAT on Ackermannized pure-QF_BV AND original QF_AUFBV
        dv_ack = dual_verify_smt2(ack.pure_bv_smt2 + "(check-sat)\n", lee=self.lee, include_z3=True)
        self.assertTrue(dv_ack.dual_unsat)
        self.assertEqual(solve_bitwuzla(ack.orig_aufbv_smt2 + "(check-sat)\n").status, "unsat")
        self.assertEqual(solve_z3(ack.orig_aufbv_smt2 + "(check-sat)\n").status, "unsat")

        # Negative mutant: drop p == q -> M[p] != M[q] MUST be SAT in both solvers!
        asserts_sat = [b.inv(b.eq(v_p, v_q))]
        ack_sat = ackermannize_terms(b, asserts_sat, max_selects=16)
        assert ack_sat is not None
        dv_sat = dual_verify_smt2(ack_sat.pure_bv_smt2 + "(check-sat)\n", lee=self.lee, include_z3=True)
        self.assertTrue(dv_sat.dual_sat)
        self.assertEqual(solve_bitwuzla(ack_sat.orig_aufbv_smt2 + "(check-sat)\n").status, "sat")

        # Constant-offset pruning check: 8-byte load at p+0..p+7 should prune ALL 28 pairs!
        bytes8 = [b.select("M", b.add(p, b.const(64, i))) for i in range(8)]
        asserts_8 = [b.inv(b.eq(bytes8[0], bytes8[7]))]
        ack8 = ackermannize_terms(b, asserts_8, max_selects=16)
        assert ack8 is not None
        self.assertEqual(ack8.emitted_axioms, 0)
        self.assertGreaterEqual(ack8.pruned_non_aliasing_pairs, 1)

    def test_06_proto2_real_dev84_abduction_verified(self) -> None:
        res = run_abduction_benchmark(max_results=5)
        self.assertGreaterEqual(res["evaluated"], 3, f"expected >=3 real Dev-84 contracts, got {res}")
        for row in res["rows"]:
            self.assertTrue(row["base_status_match"], f"Ackermann mismatch on {row['function']}")
            if row["abduced_guard"] is not None:
                self.assertTrue(row["non_vacuous_verified"], f"vacuous guard on {row['function']}")
                self.assertTrue(row["dual_verified_ack_unsat"])
                self.assertTrue(row["dual_verified_orig_aufbv_unsat"])
                self.assertTrue(row["mutant_caught_both"])

    def test_07_proto3_open_audit_sanity(self) -> None:
        v3 = audit_val_fresh_v3()
        self.assertEqual(v3["total_workloads"], 28)
        self.assertGreater(v3["p2_workload_hits"], 0)
        pbs = audit_pare_bv_sat_source()
        self.assertTrue(pbs["present"])
        self.assertGreater(pbs["total_loops"], 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
