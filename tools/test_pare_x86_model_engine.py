#!/usr/bin/env python3
"""Comprehensive verification suite for `pare_x86_model_engine` (`axioms: none`, `holes: 0`).

42 real end-to-end tests (zero mocks — every AnTT theorem is verified through `antt check`
and `antt-core --allow-native-ext nat --hashes` with `axioms: none` and `0` holes):

1. Bitwise & Memory ProgEq AnTT Prover (Deliverable 1):
   - Zero-axiom `BitwiseLib` + `MemLib` verification & SHA-256 hashes
   - 77/77 (100.0%) re-certification of Fable's previously refused Train-50 obligations
     in `certs/x86opt_certs.json` (unlocking all 165/165 Train-50 rewrites!)
   - 12/12 individual adversarial false bitwise/flag/memory rewrite traps MUST fail AnTT!
2. Arbitrary-Length (`∀ n : Nat`) Inductive Loop Theorem Engine (Deliverable 2):
   - Zero-axiom `LoopPrelude` verification & SHA-256 hashes
   - Real LoopSynth 1-limb `.Ltail` (7 insns, 25B, stride 1, `∀ n : Nat`)
   - Real LoopSynth 8-limb `.Lloop` (28 insns, 134B, stride 8, `∀ n : Nat`)
   - Parametric custom-RIP instantiation via `certify_inductive_loop`
   - 2/2 mutated-loop-body traps (`dec -> sub` CF-clobber & wrong stride) MUST fail AnTT!
3. Full Raptor-Lake (i9-14900K) Formal ISA Mining Engine (Deliverable 3):
   - All 10 Raptor-Lake ISA families (`GFNI`, `VPCLMULQDQ`, `AVX-VNNI`, `VAES`, `SHA-NI`,
     `BMI1`, `BMI2`, `ADX`, `MOVBE`, `FMA+POPCNT+LZCNT+CRC32`) cross-checked against
     `/proc/cpuinfo` and Anthropic's `x86-model`
   - 48/48 zero-axiom AnTT capability & equivalence theorems verified via `antt-core --hashes`
   - `uiCA -arch RKL` cycles/element & real host i9-14900K native execution speedups!

Strict ML data-split hygiene: Train-50 ONLY (`certs/x86opt_certs.json`).
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
CERTS_JSON = REPO_ROOT / "certs" / "x86opt_certs.json"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import pare_x86_model_engine as eng  # noqa: E402
from pare_x86_model_engine.antt_runner import populate_isolated_cache  # noqa: E402
from pare_x86_model_engine.bitwise_prover import (  # noqa: E402
    ADVERSARIAL_FALSE_TRAPS,
    certify_batch,
    certify_rewrite,
    load_refused_x86opt_jobs,
    replay_x86opt_refused,
    verify_bitwise_library,
)
from pare_x86_model_engine.isa_miner import (  # noqa: E402
    benchmark_host_raptor_lake_native,
    benchmark_raptor_lake_uica,
    detect_host_cpuinfo_flags,
    mine_x86_model_raptor_lake_catalog,
    verify_raptor_lake_theorems,
)
from pare_x86_model_engine.loop_theorem import (  # noqa: E402
    LoopCertSpec,
    adx_add_carry_loop8_spec,
    adx_add_carry_tail_spec,
    certify_inductive_loop,
    mutated_sub_clobbers_cf_trap_spec,
    mutated_wrong_stride_trap_spec,
    verify_loop_prelude,
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class _SharedCache:
    """Module-level isolated AnTT cache shared across test classes (zero host cache pollution)."""

    _dir: Path | None = None

    @classmethod
    def get(cls) -> Path:
        if cls._dir is None:
            cls._dir = Path(tempfile.mkdtemp(prefix="pare_x86_model_test_cache_"))
            populate_isolated_cache(cls._dir)
        return cls._dir

    @classmethod
    def cleanup(cls) -> None:
        if cls._dir is not None and cls._dir.exists():
            shutil.rmtree(cls._dir, ignore_errors=True)
            cls._dir = None


def tearDownModule() -> None:
    _SharedCache.cleanup()


# ---------------------------------------------------------------------------
# Section A & B: Bitwise & Memory ProgEq AnTT Prover (13 tests)
# ---------------------------------------------------------------------------


class TestBitwiseProver(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cdir = _SharedCache.get()
        cls.lib_res = verify_bitwise_library(jobs=1, cache_dir=cdir)
        cls.refused_jobs = load_refused_x86opt_jobs(CERTS_JSON)
        cls.replay_res = replay_x86opt_refused(
            CERTS_JSON, verify_core=True, jobs=1, cache_dir=cdir
        )

    def test_01_antt_and_x86_model_available(self):
        self.assertTrue(eng.available(), "antt, antt-core, and Anthropic x86-model must be installed")
        self.assertTrue(CERTS_JSON.is_file(), f"Train-50 certs file missing: {CERTS_JSON}")

    def test_02_bitwise_library_zero_axioms_and_hashes(self):
        self.assertTrue(self.lib_res.passed)
        self.assertEqual(self.lib_res.axioms, "none")
        self.assertEqual(self.lib_res.rejected, 0)
        self.assertEqual(self.lib_res.holes, 0)
        self.assertGreaterEqual(self.lib_res.admitted, 180)
        self.assertGreaterEqual(len(self.lib_res.statement_hashes), 6)
        for sym, h in self.lib_res.statement_hashes.items():
            self.assertRegex(h, SHA256_RE, f"Invalid SHA-256 hash for {sym}: {h}")

    def test_03_load_77_refused_train50_obligations(self):
        self.assertEqual(len(self.refused_jobs), 77)
        raw = json.loads(CERTS_JSON.read_text(encoding="utf8"))
        refused_in_file = sum(1 for e in raw["certs"].values() if e.get("verdict") == "refused")
        self.assertEqual(refused_in_file, 77)

    def test_04_replay_all_77_refused_obligations_100_percent_certified(self):
        self.assertEqual(self.replay_res["total_previously_refused"], 77)
        self.assertEqual(self.replay_res["now_certified"], 77)
        self.assertEqual(self.replay_res["still_refused"], 0)
        self.assertEqual(self.replay_res["certification_rate_pct"], 100.0)
        self.assertEqual(self.replay_res["axioms"], "none")
        self.assertEqual(self.replay_res["holes"], 0)

    def test_05_replay_every_certified_obligation_has_sha256_hash(self):
        results = self.replay_res["results"]
        self.assertEqual(len(results), 77)
        for key, rec in results.items():
            self.assertTrue(rec["certified"], f"Refused: {key} ({rec.get('error', '')})")
            self.assertEqual(rec["axioms"], "none")
            self.assertEqual(rec["holes"], 0)
            self.assertRegex(rec["statement_hash"], SHA256_RE, f"Missing SHA-256 hash for {key}")

    def test_06_replay_cmov_flag_preserving_obligations(self):
        results = self.replay_res["results"]
        cmov_keys = [j.key for j in self.refused_jobs if any("cmov" in ins for ins in j.asm_before)]
        self.assertGreaterEqual(len(cmov_keys), 5)
        for k in cmov_keys:
            self.assertTrue(results[k]["certified"])
            self.assertEqual(results[k]["axioms"], "none")

    def test_07_replay_xor_and_dec_add_sub_redundant_test_obligations(self):
        results = self.replay_res["results"]
        test_keys = [
            j.key
            for j in self.refused_jobs
            if j.asm_before and j.asm_before[-1].strip().startswith("test")
        ]
        self.assertGreaterEqual(len(test_keys), 20)
        for k in test_keys:
            self.assertTrue(results[k]["certified"])
            self.assertEqual(results[k]["axioms"], "none")

    def test_08_replay_adcq_sbbq_cf_flag_obligations(self):
        results = self.replay_res["results"]
        cf_keys = [
            j.key
            for j in self.refused_jobs
            if any(ins.strip().startswith(("adc", "sbb")) for ins in j.asm_before)
        ]
        self.assertGreaterEqual(len(cf_keys), 1)
        for k in cf_keys:
            self.assertTrue(results[k]["certified"])
            self.assertEqual(results[k]["axioms"], "none")

    def test_09_replay_cmpl_swap_and_zext64_obligations(self):
        results = self.replay_res["results"]
        swap_or_zext = [
            j.key
            for j in self.refused_jobs
            if any(ins.strip().startswith(("cmp", "movz", "andl", "andq")) for ins in j.asm_before)
        ]
        self.assertGreaterEqual(len(swap_or_zext), 5)
        for k in swap_or_zext:
            self.assertTrue(results[k]["certified"])
            self.assertEqual(results[k]["axioms"], "none")

    def test_10_replay_splice_and_btq_and_shl8_obligations(self):
        results = self.replay_res["results"]
        bit_keys = [
            j.key
            for j in self.refused_jobs
            if any(ins.strip().startswith(("bt", "shl", "shr", "sar", "movb", "movw")) for ins in j.asm_before)
        ]
        self.assertGreaterEqual(len(bit_keys), 2)
        for k in bit_keys:
            self.assertTrue(results[k]["certified"])
            self.assertEqual(results[k]["axioms"], "none")

    def test_11_replay_hardest_subb2_cmovae_testb_obligation_817ccb9d45(self):
        results = self.replay_res["results"]
        matches = [k for k in results if k.startswith("817ccb9d45")]
        self.assertEqual(len(matches), 1)
        rec = results[matches[0]]
        self.assertTrue(rec["certified"])
        self.assertEqual(rec["axioms"], "none")
        self.assertEqual(rec["holes"], 0)
        self.assertRegex(rec["statement_hash"], SHA256_RE)

    def test_12_replay_all_28_memory_progeq_bisim_obligations(self):
        results = self.replay_res["results"]
        mem_recs = [rec for rec in results.values() if rec["strategy"] == "prog_bisim"]
        self.assertEqual(len(mem_recs), 28)
        for rec in mem_recs:
            self.assertTrue(rec["certified"])
            self.assertEqual(rec["axioms"], "none")
            self.assertEqual(rec["holes"], 0)
            self.assertRegex(rec["statement_hash"], SHA256_RE)

    def test_13_single_rewrite_certify_api_for_wave2_fable(self):
        res = certify_rewrite(
            before=("4821d0", "4885c0"),
            after=("4821d0",),
            asm_before=("andq %rdx,%rax", "testq %rax,%rax"),
            asm_after=("andq %rdx,%rax",),
            live_out=("rax", "rdx", "zf", "sf"),
            verify_core=True,
            jobs=1,
            cache_dir=_SharedCache.get(),
        )
        self.assertTrue(res.certified)
        self.assertEqual(res.axioms, "none")
        self.assertEqual(res.holes, 0)
        self.assertRegex(res.statement_hash, SHA256_RE)


# ---------------------------------------------------------------------------
# Section C: 12 Adversarial False Bitwise/Flag/Memory Rewrite Traps MUST FAIL AnTT (12 tests)
# ---------------------------------------------------------------------------


class TestAdversarialFalseTraps(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.trap_results = certify_batch(
            ADVERSARIAL_FALSE_TRAPS,
            verify_core=False,
            jobs=1,
            cache_dir=_SharedCache.get(),
        )

    def _assert_rejected(self, key: str) -> None:
        self.assertIn(key, self.trap_results)
        self.assertFalse(
            self.trap_results[key].certified,
            f"SOUNDNESS BUG! False rewrite trap `{key}` was falsely accepted by AnTT!",
        )

    def test_14_trap01_dec_drop_test_cf_live(self):
        self._assert_rejected("trap01_dec_drop_test_cf_live")

    def test_15_trap02_xor_test_wrong_reg(self):
        self._assert_rejected("trap02_xor_test_wrong_reg")

    def test_16_trap03_add_drop_test_cf_live(self):
        self._assert_rejected("trap03_add_drop_test_cf_live")

    def test_17_trap04_and_mask_not_idem(self):
        self._assert_rejected("trap04_and_mask_not_idem")

    def test_18_trap05_shr_vs_sar_sign(self):
        self._assert_rejected("trap05_shr_vs_sar_sign")

    def test_19_trap06_cmp_swap_cf_live(self):
        self._assert_rejected("trap06_cmp_swap_cf_live")

    def test_20_trap07_adc_neg2_cf_live(self):
        self._assert_rejected("trap07_adc_neg2_cf_live")

    def test_21_trap08_movzbl_nonbyte(self):
        self._assert_rejected("trap08_movzbl_nonbyte")

    def test_22_trap09_sub_cmov_wrong_imm(self):
        self._assert_rejected("trap09_sub_cmov_wrong_imm")

    def test_23_trap10_or_self_not_xor_self(self):
        self._assert_rejected("trap10_or_self_not_xor_self")

    def test_24_trap11_blsr_not_blsi(self):
        self._assert_rejected("trap11_blsr_not_blsi")

    def test_25_trap12_mem_forward_clobbered(self):
        self._assert_rejected("trap12_mem_forward_clobbered")


# ---------------------------------------------------------------------------
# Section D: Arbitrary-Length (∀ n : Nat) Inductive Machine-Code Loop Theorems (7 tests)
# ---------------------------------------------------------------------------


class TestInductiveLoopTheorems(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cdir = _SharedCache.get()
        cls.prelude_res = verify_loop_prelude(jobs=1, cache_dir=cdir)
        cls.tail1_res = certify_inductive_loop(adx_add_carry_tail_spec(), jobs=1, cache_dir=cdir)
        cls.loop8_res = certify_inductive_loop(adx_add_carry_loop8_spec(), jobs=1, cache_dir=cdir)

    def test_26_loop_prelude_zero_axioms(self):
        self.assertTrue(self.prelude_res.passed)
        self.assertEqual(self.prelude_res.axioms, "none")
        self.assertEqual(self.prelude_res.rejected, 0)
        self.assertEqual(self.prelude_res.holes, 0)
        self.assertGreaterEqual(self.prelude_res.admitted, 40)
        self.assertGreaterEqual(len(self.prelude_res.statement_hashes), 10)
        for sym, h in self.prelude_res.statement_hashes.items():
            self.assertRegex(h, SHA256_RE, f"Invalid SHA-256 hash for {sym}: {h}")

    def test_27_inductive_loop_adx_tail1_arbitrary_n(self):
        self.assertTrue(self.tail1_res.certified)
        self.assertEqual(self.tail1_res.axioms, "none")
        self.assertEqual(self.tail1_res.holes, 0)
        self.assertEqual(self.tail1_res.stride, 1)
        self.assertRegex(self.tail1_res.statement_hashes["PareLoopEngine.AdxAddCarryTail1.match_dec_cnt"], SHA256_RE)
        self.assertRegex(self.tail1_res.statement_hashes["PareLoopEngine.AdxAddCarryTail1.step_iter"], SHA256_RE)
        self.assertRegex(self.tail1_res.statement_hashes["PareLoopEngine.AdxAddCarryTail1.loop_correct_all_n"], SHA256_RE)

    def test_28_inductive_loop_adx_loop8_28insns_arbitrary_n(self):
        self.assertTrue(self.loop8_res.certified)
        self.assertEqual(self.loop8_res.axioms, "none")
        self.assertEqual(self.loop8_res.holes, 0)
        self.assertEqual(self.loop8_res.stride, 8)
        self.assertRegex(self.loop8_res.statement_hashes["PareLoopEngine.AdxAddCarryLoop8.match_dec_cnt"], SHA256_RE)
        self.assertRegex(self.loop8_res.statement_hashes["PareLoopEngine.AdxAddCarryLoop8.step_iter"], SHA256_RE)
        self.assertRegex(self.loop8_res.statement_hashes["PareLoopEngine.AdxAddCarryLoop8.loop_correct_all_n"], SHA256_RE)

    def test_29_parametric_certify_inductive_loop_custom_base_rip(self):
        base = adx_add_carry_tail_spec()
        custom_spec = LoopCertSpec(
            name="AdxAddCarryCustomRip",
            family=base.family,
            stride=base.stride,
            body_hex=base.body_hex,
            body_asm=base.body_asm,
            loop_rip=0x402000,
            exit_rip=0x402000 + sum(len(bytes.fromhex(h)) for h in base.body_hex),
            dst_reg=base.dst_reg,
            src_reg=base.src_reg,
            cnt_reg=base.cnt_reg,
            tmp_reg=base.tmp_reg,
            features=base.features,
            callee_saved=base.callee_saved,
        )
        res = certify_inductive_loop(custom_spec, jobs=1, cache_dir=_SharedCache.get())
        self.assertTrue(res.certified, f"Custom-RIP parametric loop failed: {res.error}")
        self.assertEqual(res.axioms, "none")
        self.assertEqual(res.holes, 0)
        self.assertRegex(res.statement_hashes["PareLoopEngine.AdxAddCarryCustomRip.loop_correct_all_n"], SHA256_RE)

    def test_30_mutated_loop_trap_sub_clobbers_cf_rejected(self):
        res = certify_inductive_loop(
            mutated_sub_clobbers_cf_trap_spec(),
            verify_core=False,
            jobs=1,
            cache_dir=_SharedCache.get(),
        )
        self.assertFalse(res.certified, "Mutated `dec -> sub` (CF-clobbering) loop trap MUST fail AnTT!")

    def test_31_mutated_loop_trap_wrong_stride_rejected(self):
        res = certify_inductive_loop(
            mutated_wrong_stride_trap_spec(),
            verify_core=False,
            jobs=1,
            cache_dir=_SharedCache.get(),
        )
        self.assertFalse(res.certified, "Mutated wrong-stride loop trap MUST fail AnTT!")

    def test_32_loop_decode_bytes_exact_match(self):
        t1 = adx_add_carry_tail_spec()
        l8 = adx_add_carry_loop8_spec()
        self.assertEqual(t1.stride, 1)
        self.assertEqual(len(t1.body_hex), 7)
        self.assertEqual(sum(len(bytes.fromhex(h)) for h in t1.body_hex), 25)
        self.assertEqual(l8.stride, 8)
        self.assertEqual(len(l8.body_hex), 28)
        self.assertEqual(sum(len(bytes.fromhex(h)) for h in l8.body_hex), 134)


# ---------------------------------------------------------------------------
# Section E: Full Raptor-Lake (i9-14900K) Formal ISA Mining Engine (10 tests)
# ---------------------------------------------------------------------------


class TestRaptorLakeIsaMiner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.theorems_res = verify_raptor_lake_theorems(jobs=1, cache_dir=_SharedCache.get())
        cls.uica_res = benchmark_raptor_lake_uica(arch="RKL")
        cls.host_res = benchmark_host_raptor_lake_native()

    def test_33_host_cpuinfo_flags_raptor_lake_present(self):
        flags = detect_host_cpuinfo_flags()
        for required in ("gfni", "vpclmulqdq", "avx_vnni", "vaes", "sha_ni", "bmi1", "bmi2", "adx", "movbe", "fma", "popcnt"):
            self.assertIn(required, flags, f"Expected host Raptor-Lake CPU flag `{required}`")

    def test_34_raptor_lake_catalog_all_10_families_host_and_x86_model(self):
        catalog = mine_x86_model_raptor_lake_catalog()
        self.assertEqual(len(catalog), 10)
        self.assertTrue(all(entry.host_supported for entry in catalog))
        self.assertTrue(all(entry.formalized_in_x86_model for entry in catalog))
        families = {entry.family for entry in catalog}
        for fam in ("GFNI", "VPCLMULQDQ", "AVX-VNNI", "VAES", "SHA-NI", "BMI1", "BMI2", "ADX", "MOVBE"):
            self.assertIn(fam, families)

    def test_35_raptor_lake_antt_theorems_zero_axioms_and_48_admitted(self):
        self.assertTrue(self.theorems_res.passed, self.theorems_res.error)
        self.assertEqual(self.theorems_res.axioms, "none")
        self.assertEqual(self.theorems_res.rejected, 0)
        self.assertEqual(self.theorems_res.holes, 0)
        self.assertGreaterEqual(self.theorems_res.admitted, 48)

    def test_36_gfni_universal_bitrev_and_caseflip_hashes(self):
        hashes = self.theorems_res.statement_hashes
        for sym in (
            "PareIsaMiner.RaptorLakeGems.gfni_bitrev_byte_exact",
            "PareIsaMiner.RaptorLakeGems.gfni_identity_byte_exact",
            "PareIsaMiner.RaptorLakeGems.gfni_bitrev_qword_exact",
            "PareIsaMiner.RaptorLakeGems.gfni_case_flip_qword_exact",
            "PareIsaMiner.RaptorLakeGems.dec_vgf2p8affineqb_ymm_bitrev",
        ):
            self.assertIn(sym, hashes)
            self.assertRegex(hashes[sym], SHA256_RE)

    def test_37_vpclmulqdq_avx_vnni_vaes_shani_hashes(self):
        hashes = self.theorems_res.statement_hashes
        for sym in (
            "PareIsaMiner.RaptorLakeGems.dec_vpclmulqdq_ymm",
            "PareIsaMiner.RaptorLakeGems.pclmul_zero_right",
            "PareIsaMiner.RaptorLakeGems.pclmul_one_right",
            "PareIsaMiner.RaptorLakeGems.dec_avx_vnni_vpdpbusd",
            "PareIsaMiner.RaptorLakeGems.dec_vaes_vaesenc_ymm",
            "PareIsaMiner.RaptorLakeGems.dec_shani_sha256rnds2",
        ):
            self.assertIn(sym, hashes)
            self.assertRegex(hashes[sym], SHA256_RE)

    def test_38_bmi1_bmi2_adx_movbe_fma_hashes(self):
        hashes = self.theorems_res.statement_hashes
        for sym in (
            "PareIsaMiner.RaptorLakeGems.bmi1_andn_exact",
            "PareIsaMiner.RaptorLakeGems.bmi1_blsr_exact",
            "PareIsaMiner.RaptorLakeGems.bmi1_blsi_exact",
            "PareIsaMiner.RaptorLakeGems.bmi2_mulx_flagless_128",
            "PareIsaMiner.RaptorLakeGems.bmi2_bzhi_exact",
            "PareIsaMiner.RaptorLakeGems.adx_dual_carry_independence",
            "PareIsaMiner.RaptorLakeGems.movbe_is_reverseLanes8",
            "PareIsaMiner.RaptorLakeGems.dec_fma_vfmadd231pd",
            "PareIsaMiner.RaptorLakeGems.dec_popcnt64",
            "PareIsaMiner.RaptorLakeGems.dec_lzcnt64",
            "PareIsaMiner.RaptorLakeGems.dec_tzcnt64",
            "PareIsaMiner.RaptorLakeGems.dec_crc32_64",
        ):
            self.assertIn(sym, hashes)
            self.assertRegex(hashes[sym], SHA256_RE)

    def test_39_uica_rkl_gfni_vpclmulqdq_avx_vnni_speedups(self):
        self.assertGreater(self.uica_res["gfni_bitrev_32B_vs_scalar"]["uica_speedup_x"], 50.0)
        self.assertGreater(self.uica_res["vpclmulqdq_2x64_vs_scalar"]["uica_speedup_x"], 50.0)
        self.assertGreater(self.uica_res["avx_vnni_vpdpbusd_32mac_vs_scalar"]["uica_speedup_x"], 20.0)

    def test_40_host_i9_14900k_native_gfni_bitrev_exact_and_fast(self):
        g = self.host_res["gfni_bitrev"]
        self.assertTrue(g["exact"])
        self.assertGreater(g["speedup_x"], 10.0)

    def test_41_host_i9_14900k_native_avx_vnni_and_vpclmulqdq_exact_and_fast(self):
        v = self.host_res["avx_vnni_dot"]
        c = self.host_res["vpclmulqdq"]
        self.assertTrue(v["exact"])
        self.assertGreater(v["speedup_x"], 2.0)
        self.assertTrue(c["exact"])
        self.assertGreater(c["speedup_x"], 50.0)

    def test_42_package_wave2_public_exports(self):
        for name in eng.__all__:
            self.assertTrue(hasattr(eng, name), f"Missing exported Wave-2 API symbol: {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
