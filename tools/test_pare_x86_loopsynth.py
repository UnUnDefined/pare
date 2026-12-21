#!/usr/bin/env python3
"""Comprehensive verification & adversarial negative-control suite for pare_x86_loopsynth.

Covers:
  * General x86-64 disassembly & LLVM IR loop detection (zero crate/function hardcoding)
  * Target ISA feature gating (adx, bmi2, avx2, bmi1)
  * Dual-solver Bitwuzla + Z3 formal equivalence over decoded x86-64 machine code
    for all three families (adx_mul_acc u4/u8, adx_add_carry u8, avx2_ascii_mask both modes)
  * Edge lengths: 0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65
  * Carry-in 0/1 & full 64-bit carry-in, overflow, non-ASCII inverted predicates
  * Aliasing: disjoint (UNSAT), same-base acc==b (UNSAT), shifted overlap acc==b+1 (SAT!)
  * Adversarial mutation negative controls (12+ distinct bug injections rejected by
    BOTH Bitwuzla+Z3 and Anthropic's X86 AnTT model!)
  * Anthropic x86-model/x86/antt certification with antt + antt-core (`axioms: none`)
  * Microarchitectural uiCA throughput improvement checks
  * Real native x86-64 hardware execution + PROT_NONE guard-page safety tests
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import sys
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from pare_x86_loopsynth.antt_cert import (
    ADX_BMI2_CERT_SOURCE,
    AVX2_MASK_CERT_SOURCE,
    _run_antt_project,
    certify_adx_bmi2_kernel,
    certify_avx2_mask_kernel,
)
from pare_x86_loopsynth.bench import (
    ExecutableKernel,
    run_differential_adx_add_carry,
    run_differential_adx_mul_acc,
    run_guard_page_test_avx2,
)
from pare_x86_loopsynth.cli import LLVM_BASELINES
from pare_x86_loopsynth.detector import (
    AsciiPredicate,
    check_required_features,
    detect_loops_from_disasm,
    detect_loops_from_llvm_ir,
    detect_loops_from_rlib,
)
from pare_x86_loopsynth.smt_verify import (
    verify_adx_add_carry,
    verify_adx_mul_acc,
    verify_ascii_nibble_lut_universal,
    verify_avx2_ascii_mask,
    verify_no_carry_overflow_lemma,
)
from pare_x86_loopsynth.synth import (
    SynthesizedKernel,
    _assemble_text,
    compile_ascii_nibble_luts,
    synth_adx_add_carry,
    synth_adx_mul_acc,
    synth_avx2_ascii_mask,
)
from pare_x86_loopsynth.uica_eval import compare_baseline_vs_synth_uica

TRAIN50_NUM_BIGINT_RLIB = Path(
    "/home/micah/work/pare-ood/train50_extra_harvest/num-bigint/target-lib/release/libnum_bigint.rlib"
)
TRAIN50_ROXMLTREE_RLIB = Path(
    "/home/micah/work/pare-ood/train50_extra_harvest/roxmltree/target-lib/release/libroxmltree.rlib"
)


def _reassemble_mutated(orig: SynthesizedKernel, new_asm: str, tag: str) -> SynthesizedKernel:
    """Reassemble a mutated kernel variant for adversarial negative-control testing."""
    sym = f"{orig.symbol}_mut_{tag}"
    code, offsets = _assemble_text(sym, new_asm)
    meta = dict(orig.metadata)
    if "__pare_code_end" in offsets:
        meta["code_end"] = offsets["__pare_code_end"]
    else:
        meta["code_end"] = len(code)
    return replace(
        orig,
        symbol=sym,
        asm_source=new_asm,
        code_bytes=code,
        code_sha256=hashlib.sha256(code).hexdigest(),
        text_offset_map=offsets,
        metadata=meta,
    )


class TestDetectorAndFeatureGating(unittest.TestCase):
    """Tests 1-8: General loop detection (disasm + LLVM IR) & target feature gating."""

    def test_01_zero_hardcoding_in_optimizer_source(self) -> None:
        pkg_dir = TOOLS_DIR / "pare_x86_loopsynth"
        forbidden = [
            "num_bigint", "num-bigint", "mac_digit", "mac3",
            "roxmltree", "parse_start_tag", "fdeflate", "tiny_skia",
        ]
        for py in ("detector.py", "synth.py", "smt_verify.py", "uica_eval.py", "antt_cert.py"):
            src = (pkg_dir / py).read_text().lower()
            for word in forbidden:
                self.assertNotIn(word, src, f"hardcoded identifier {word!r} found in {py}")

    def test_02_detect_adx_mul_acc_from_disasm(self) -> None:
        disasm = """
0000000000000000 <anon_fn>:
    2d0: mov %r14,%rax
    2d3: add -0x18(%r10,%r14,8),%r9
    2d8: adc $0x0,%r12
    2dc: mulx (%r8,%r14,8),%r14,%rbp
    2e2: add %r9,%r14
    2e5: adc %r12,%rbp
    2e8: mov %r14,-0x18(%r10,%rax,8)
    2ed: inc %r14
    2f0: cmp %r14,%rsi
    2f3: jne 2d0 <anon_fn+0x2d0>
"""
        loops = detect_loops_from_disasm(disasm, available_features=("bmi2", "adx"))
        self.assertEqual(len(loops), 1)
        self.assertEqual(loops[0].family, "adx_mul_acc")

    def test_03_detect_adx_add_carry_from_disasm(self) -> None:
        disasm = """
0000000000000000 <anon_add>:
    14a0: mov (%rax,%rsi,8),%r15
    14a4: add $0xff,%dil
    14a8: adc %r15,(%rcx,%rsi,8)
    14ac: setb %dil
    14b0: inc %rsi
    14b3: cmp %rsi,%r14
    14b6: jne 14a0 <anon_add+0x14a0>
"""
        loops = detect_loops_from_disasm(disasm, available_features=("adx",))
        self.assertEqual(len(loops), 1)
        self.assertEqual(loops[0].family, "adx_add_carry")

    def test_04_detect_avx2_ascii_mask_all_match_and_skip_from_disasm(self) -> None:
        disasm = """
0000000000000000 <anon_scan>:
    520: movabs $0x100002600,%r8
    530: movzbl (%r10,%r11,1),%edx
    535: cmp $0x21,%dl
    538: setae %sil
    53c: shrx %rdx,%r8,%r9
    541: or %sil,%r9b
    544: test %dl,%dl
    546: setns %dl
    549: and %dl,%cl
    54b: and %r9b,%cl
    54e: inc %r11
    551: cmp %r11,%rax
    554: jne 530 <anon_scan+0x530>
"""
        loops = detect_loops_from_disasm(disasm, available_features=("avx2", "bmi1"))
        self.assertEqual(len(loops), 1)
        lp = loops[0]
        self.assertEqual(lp.family, "avx2_ascii_mask")
        self.assertIsNotNone(lp.ascii_predicate)
        self.assertEqual(lp.ascii_predicate.mode, "all_match")
        self.assertTrue(lp.ascii_predicate.eval_byte(ord(" ")))
        self.assertTrue(lp.ascii_predicate.eval_byte(ord("\n")))
        self.assertTrue(lp.ascii_predicate.eval_byte(ord("A")))
        self.assertFalse(lp.ascii_predicate.eval_byte(0x00))
        self.assertFalse(lp.ascii_predicate.eval_byte(0x80))

    def test_05_detect_from_llvm_ir_all_three_families(self) -> None:
        ir = """
mac_loop:
  %a = load i64, ptr %pa
  %b = load i64, ptr %pb
  %a128 = zext i64 %a to i128
  %b128 = zext i64 %b to i128
  %p = mul nuw i128 %b128, %c128
  %s = add nuw i128 %a128, %p
  %lo = trunc i128 %s to i64
  store i64 %lo, ptr %pa
  %hi = lshr i128 %s, 64
  br i1 %cond, label %mac_loop, label %exit

add_loop:
  %r = call {i64, i1} @llvm.uadd.with.overflow.i64(i64 %x, i64 %y)
  store i64 %v, ptr %pd
  br i1 %c2, label %add_loop, label %exit2

mask_loop:
  %ch = load i8, ptr %pstr
  %ge = icmp uge i8 %ch, 33
  %sh = lshr i64 4294977024, %ch64
  %asc = icmp sge i8 %ch, 0
  %ok = and i1 %acc, %asc
  br i1 %c3, label %mask_loop, label %exit3
"""
        loops = detect_loops_from_llvm_ir(ir, available_features=("adx", "bmi2", "avx2", "bmi1"))
        fams = {lp.family for lp in loops}
        self.assertEqual(fams, {"adx_mul_acc", "adx_add_carry", "avx2_ascii_mask"})

    def test_06_reject_when_target_features_missing(self) -> None:
        self.assertFalse(check_required_features(("bmi2", "adx"), ("avx2", "bmi2")))
        self.assertFalse(check_required_features(("bmi2", "adx"), ("adx",)))
        self.assertFalse(check_required_features(("avx2", "bmi1"), ("sse4.2", "bmi1")))
        self.assertFalse(check_required_features(("avx2", "bmi1"), ("avx2",)))
        self.assertTrue(check_required_features(("bmi2", "adx"), ("avx2", "bmi1", "bmi2", "adx")))

        disasm = """
0000000000000000 <f>:
    10: add (%r10,%r14,8),%r9
    14: adc $0x0,%r12
    18: mulx (%r8,%r14,8),%r14,%rbp
    1d: add %r9,%r14
    20: adc %r12,%rbp
    23: mov %r14,(%r10,%r14,8)
    27: jne 10 <f+0x10>
"""
        # Missing ADX -> detector must NOT propose adx_mul_acc!
        self.assertEqual(detect_loops_from_disasm(disasm, available_features=("bmi2",)), [])
        # Missing BMI2 -> detector must NOT propose adx_mul_acc!
        self.assertEqual(detect_loops_from_disasm(disasm, available_features=("adx",)), [])

    def test_07_already_dual_carry_adx_loop_not_redetected(self) -> None:
        disasm = """
0000000000000000 <already_opt>:
    30: mulx (%rsi),%r8,%r9
    35: adcx %r15,%r8
    3b: adox (%rdi),%r8
    41: mov %r8,(%rdi)
    44: dec %rcx
    47: jne 30 <already_opt+0x30>
"""
        self.assertEqual(detect_loops_from_disasm(disasm), [])

    def test_08_real_train50_rlib_detection(self) -> None:
        if TRAIN50_NUM_BIGINT_RLIB.exists():
            nb_loops = detect_loops_from_rlib(TRAIN50_NUM_BIGINT_RLIB)
            nb_fams = {lp.family for lp in nb_loops}
            self.assertIn("adx_mul_acc", nb_fams)
            self.assertIn("adx_add_carry", nb_fams)
        if TRAIN50_ROXMLTREE_RLIB.exists():
            rx_loops = detect_loops_from_rlib(TRAIN50_ROXMLTREE_RLIB)
            rx_fams = {lp.family for lp in rx_loops}
            self.assertIn("avx2_ascii_mask", rx_fams)


class TestDualSolverFormalVerification(unittest.TestCase):
    """Tests 9-18: Positive Bitwuzla + Z3 UNSAT proofs across all families & edge cases."""

    def test_09_no_carry_overflow_inductive_lemma(self) -> None:
        r = verify_no_carry_overflow_lemma(exact_64x64=False)
        self.assertTrue(r.verified, r)
        self.assertEqual(r.bitwuzla_status, "unsat")
        self.assertEqual(r.z3_status, "unsat")

    def test_10_adx_mul_acc_u8_disjoint_all_edge_lengths(self) -> None:
        k = synth_adx_mul_acc(8)
        r = verify_adx_mul_acc(k, lengths=(0, 1, 2, 3, 4, 7, 8, 9, 15, 16), aliasing="disjoint")
        self.assertTrue(r.verified, r)
        self.assertEqual(r.bitwuzla_status, "unsat")
        self.assertEqual(r.z3_status, "unsat")

    def test_11_adx_mul_acc_u4_disjoint_all_edge_lengths(self) -> None:
        k = synth_adx_mul_acc(4)
        r = verify_adx_mul_acc(k, lengths=(0, 1, 3, 4, 5, 8), aliasing="disjoint")
        self.assertTrue(r.verified, r)

    def test_12_adx_mul_acc_u8_same_base_aliasing_safe(self) -> None:
        k = synth_adx_mul_acc(8)
        r = verify_adx_mul_acc(k, lengths=(0, 1, 7, 8, 9), aliasing="same_base")
        self.assertTrue(r.verified, r)

    def test_13_adx_add_carry_u8_disjoint_and_same_base(self) -> None:
        k = synth_adx_add_carry(8)
        r1 = verify_adx_add_carry(k, lengths=(0, 1, 2, 7, 8, 9, 16), aliasing="disjoint")
        self.assertTrue(r1.verified, r1)
        r2 = verify_adx_add_carry(k, lengths=(0, 1, 7, 8, 9), aliasing="same_base")
        self.assertTrue(r2.verified, r2)

    def test_14_ascii_nibble_lut_universal_non_ascii_false(self) -> None:
        pred = AsciiPredicate.from_mask64_and_threshold(
            0x100002600, 0x21, ge_matches=True, ascii_only=True, mode="all_match"
        )
        r = verify_ascii_nibble_lut_universal(pred)
        self.assertTrue(r.verified, r)

    def test_15_ascii_nibble_lut_universal_non_ascii_true(self) -> None:
        # Predicate matching all bytes EXCEPT control chars < 0x20 and '<', '&', '"'
        pred = AsciiPredicate.from_callable(
            lambda b: (b >= 0x20) and (b not in (ord("<"), ord("&"), ord('"'))),
            mode="find_first_mismatch",
        )
        self.assertTrue(pred.non_ascii_match)
        r = verify_ascii_nibble_lut_universal(pred)
        self.assertTrue(r.verified, r)

    def test_16_avx2_ascii_all_match_page_safe(self) -> None:
        pred = AsciiPredicate.from_mask64_and_threshold(
            0x100002600, 0x21, ge_matches=True, ascii_only=True, mode="all_match"
        )
        k = synth_avx2_ascii_mask(pred)
        r = verify_avx2_ascii_mask(k, pred, lengths=(0, 1, 7, 31, 32, 33, 64, 65))
        self.assertTrue(r.verified, r)
        self.assertTrue(r.details["page_safe"])

    def test_17_avx2_ascii_find_first_mismatch_page_safe(self) -> None:
        pred = AsciiPredicate.from_mask64_and_threshold(
            0x100002600, 0x21, ge_matches=False, ascii_only=True, mode="find_first_mismatch"
        )
        k = synth_avx2_ascii_mask(pred)
        r = verify_avx2_ascii_mask(k, pred, lengths=(0, 1, 7, 31, 32, 33, 64, 65))
        self.assertTrue(r.verified, r)

    def test_18_avx2_ascii_inverted_non_ascii_true_machine_code(self) -> None:
        pred = AsciiPredicate.from_callable(
            lambda b: b not in (ord("<"), ord(">"), ord("&"), 0),
            mode="find_first_mismatch",
        )
        k = synth_avx2_ascii_mask(pred)
        r = verify_avx2_ascii_mask(k, pred, lengths=(0, 1, 31, 32, 33))
        self.assertTrue(r.verified, r)


class TestAdversarialNegativeControls(unittest.TestCase):
    """Tests 19-30: Adversarial mutations MUST be caught by Bitwuzla+Z3 and AnTT!"""

    def test_19_neg_adcx_mutated_to_adc_clobbers_of(self) -> None:
        k = synth_adx_mul_acc(8)
        bad_asm = k.asm_source.replace("adcx r12, r9", "adc r12, r9", 1)
        self.assertNotEqual(bad_asm, k.asm_source)
        km = _reassemble_mutated(k, bad_asm, "adcx_to_adc")
        r = verify_adx_mul_acc(km, lengths=(8,), aliasing="disjoint")
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_20_neg_adox_mutated_to_adcx_clobbers_cf(self) -> None:
        k = synth_adx_mul_acc(8)
        bad_asm = k.asm_source.replace("adox r8, [rdi]", "adcx r8, [rdi]", 1)
        km = _reassemble_mutated(k, bad_asm, "adox_to_adcx")
        r = verify_adx_mul_acc(km, lengths=(8,), aliasing="disjoint")
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_21_neg_missing_cf_flush_loses_carry(self) -> None:
        k = synth_adx_mul_acc(8)
        bad_asm = k.asm_source.replace("    adcx r15, r11\n", "", 1)
        km = _reassemble_mutated(k, bad_asm, "drop_cf_flush")
        r = verify_adx_mul_acc(km, lengths=(8,), aliasing="disjoint")
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_22_neg_missing_of_flush_loses_carry(self) -> None:
        k = synth_adx_mul_acc(8)
        bad_asm = k.asm_source.replace("    adox r15, r11\n", "", 1)
        km = _reassemble_mutated(k, bad_asm, "drop_of_flush")
        r = verify_adx_mul_acc(km, lengths=(8,), aliasing="disjoint")
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_23_neg_shifted_overlap_aliasing_rejected(self) -> None:
        k = synth_adx_mul_acc(8)
        r = verify_adx_mul_acc(k, lengths=(8,), aliasing="shifted_overlap_1")
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_24_neg_add_carry_dec_mutated_to_sub_clobbers_cf(self) -> None:
        k = synth_adx_add_carry(8)
        # Replacing `dec rdx` (CF-preserving!) with `sub rdx, 1` (CLOBBERS CF!)
        bad_asm = k.asm_source.replace("dec rdx", "sub rdx, 1", 1)
        km = _reassemble_mutated(k, bad_asm, "dec_to_sub")
        r = verify_adx_add_carry(km, lengths=(16,), aliasing="disjoint")
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_25_neg_avx2_corrupted_lut_byte_rejected(self) -> None:
        pred = AsciiPredicate.from_mask64_and_threshold(
            0x100002600, 0x21, ge_matches=False, ascii_only=True, mode="find_first_mismatch"
        )
        k = synth_avx2_ascii_mask(pred)
        # Flip 1 bit in __pare_lo_lut inside assembled bytes!
        lo_off = k.text_offset_map["__pare_lo_lut"]
        mut_bytes = bytearray(k.code_bytes)
        mut_bytes[lo_off] ^= 0x01
        km = replace(k, code_bytes=bytes(mut_bytes), code_sha256=hashlib.sha256(mut_bytes).hexdigest())
        r = verify_avx2_ascii_mask(km, pred, lengths=(1, 32))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_26_neg_avx2_guard_page_oob_read_rejected(self) -> None:
        pred = AsciiPredicate.from_mask64_and_threshold(
            0x100002600, 0x21, ge_matches=True, ascii_only=True, mode="all_match"
        )
        k = synth_avx2_ascii_mask(pred)
        # Off-by-one: enter 32-byte vector load when len == 31!
        bad_asm = k.asm_source.replace("cmp rsi, 32", "cmp rsi, 31", 1)
        km = _reassemble_mutated(k, bad_asm, "oob_guard_page")
        r = verify_avx2_ascii_mask(km, pred, lengths=(31,))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "error")
        self.assertEqual(r.z3_status, "error")
        self.assertIn("OUT-OF-BOUNDS READ", r.details.get("bitwuzla_len31_error", ""))

    def test_27_neg_avx2_missing_vzeroupper_rejected(self) -> None:
        pred = AsciiPredicate.from_mask64_and_threshold(
            0x100002600, 0x21, ge_matches=True, ascii_only=True, mode="all_match"
        )
        k = synth_avx2_ascii_mask(pred)
        bad_asm = k.asm_source.replace("    vzeroupper\n", "")
        km = _reassemble_mutated(k, bad_asm, "no_vzeroupper")
        r = verify_avx2_ascii_mask(km, pred, lengths=(32,))
        self.assertFalse(r.verified)
        self.assertIn("vzeroupper", r.details.get("bitwuzla_len32_error", ""))

    def test_28_neg_clobbered_callee_saved_register_rejected(self) -> None:
        k = synth_adx_mul_acc(8)
        # Corrupt callee-saved r12 after popping it!
        bad_asm = k.asm_source.replace("    pop rbx\n    ret", "    pop rbx\n    xor r12d, r12d\n    ret", 1)
        km = _reassemble_mutated(k, bad_asm, "clobber_r12")
        r = verify_adx_mul_acc(km, lengths=(1,), aliasing="disjoint")
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_29_neg_antt_rejects_corrupted_adcx_encoding_byte(self) -> None:
        # Mutate 0xC7 -> 0xC6 in adcx_r8_r15_encodes -> Anthropic's X86 AnTT MUST reject!
        bad_antt = ADX_BMI2_CERT_SOURCE.replace("0xF6 # 8, 0xC7 # 8", "0xF6 # 8, 0xC6 # 8", 1)
        with self.assertRaises(RuntimeError) as ctx:
            _run_antt_project("AdxBadByte", bad_antt, ("adcx_r8_r15_encodes",))
        self.assertIn("TypeMismatch", str(ctx.exception))

    def test_30_neg_antt_rejects_avx2_without_avx2_feature(self) -> None:
        # Try to prove vpshufb encodes on baseline Mode.long64 [] -> AnTT MUST reject!
        bad_antt = AVX2_MASK_CERT_SOURCE.replace("feats_avx2_bmi1 = [ avx2, bmi1 ]", "feats_avx2_bmi1 = []", 1)
        with self.assertRaises(RuntimeError) as ctx:
            _run_antt_project("Avx2NoFeat", bad_antt, ("vpshufb_ymm1_ymm4_ymm1_encodes",))
        self.assertIn("TypeMismatch", str(ctx.exception))


class TestAnTTCertificationUiCAAndNativeExecution(unittest.TestCase):
    """Tests 31-37: AnTT axioms:none certs, uiCA speedups, native & PROT_NONE execution."""

    def test_31_antt_certify_adx_bmi2_axioms_none(self) -> None:
        k_mac = synth_adx_mul_acc(8)
        cert = certify_adx_bmi2_kernel(k_mac, cert_dir=None)
        self.assertTrue(cert.passed)
        self.assertEqual(cert.axioms, "none")
        self.assertGreaterEqual(cert.declarations_admitted, 30)
        self.assertIn("LoopCert.AdxBmi2Cert.dual_carry_chain_independent", cert.statement_hashes)
        self.assertIn("LoopCert.AdxBmi2Cert.dec_preserves_cf", cert.statement_hashes)

    def test_32_antt_certify_avx2_mask_axioms_none(self) -> None:
        pred = AsciiPredicate.from_mask64_and_threshold(
            0x100002600, 0x21, ge_matches=False, ascii_only=True, mode="find_first_mismatch"
        )
        k_ws = synth_avx2_ascii_mask(pred)
        cert = certify_avx2_mask_kernel(k_ws, cert_dir=None)
        self.assertTrue(cert.passed)
        self.assertEqual(cert.axioms, "none")
        self.assertGreaterEqual(cert.declarations_admitted, 30)
        self.assertIn("LoopCert.Avx2MaskCert.vpshufb_ymm1_ymm4_ymm1_encodes", cert.statement_hashes)
        self.assertIn("LoopCert.Avx2MaskCert.vpmovmskb_edx_ymm1_encodes", cert.statement_hashes)

    def test_33_uica_verified_speedups_all_three_families(self) -> None:
        k_mac8 = synth_adx_mul_acc(8)
        k_add8 = synth_adx_add_carry(8)
        pred = AsciiPredicate.from_mask64_and_threshold(
            0x100002600, 0x21, ge_matches=True, ascii_only=True, mode="all_match"
        )
        k_xml = synth_avx2_ascii_mask(pred)

        u_mac = compare_baseline_vs_synth_uica(*LLVM_BASELINES["adx_mul_acc"], k_mac8.hot_loop_asm, 8, arch="RKL")
        u_add = compare_baseline_vs_synth_uica(*LLVM_BASELINES["adx_add_carry"], k_add8.hot_loop_asm, 8, arch="RKL")
        u_xml = compare_baseline_vs_synth_uica(*LLVM_BASELINES["avx2_ascii_mask"], k_xml.hot_loop_asm, 32, arch="RKL")

        self.assertTrue(u_mac["accepted"])
        self.assertGreater(u_mac["speedup_x"], 1.8)
        self.assertTrue(u_add["accepted"])
        self.assertGreater(u_add["speedup_x"], 2.0)
        self.assertTrue(u_xml["accepted"])
        self.assertGreater(u_xml["speedup_x"], 25.0)

    def test_34_native_differential_adx_mul_acc_u8_and_u4(self) -> None:
        r8 = run_differential_adx_mul_acc(synth_adx_mul_acc(8))
        r4 = run_differential_adx_mul_acc(synth_adx_mul_acc(4))
        self.assertGreaterEqual(r8["checks"], 90)
        self.assertGreaterEqual(r4["checks"], 90)

    def test_35_native_differential_adx_add_carry_u8(self) -> None:
        r = run_differential_adx_add_carry(synth_adx_add_carry(8))
        self.assertGreaterEqual(r["checks"], 100)

    def test_36_native_prot_none_guard_page_avx2_both_modes(self) -> None:
        xml_pred = AsciiPredicate.from_mask64_and_threshold(
            0x100002600, 0x21, ge_matches=True, ascii_only=True, mode="all_match"
        )
        ws_pred = AsciiPredicate.from_mask64_and_threshold(
            0x100002600, 0x21, ge_matches=False, ascii_only=True, mode="find_first_mismatch"
        )
        inv_pred = AsciiPredicate.from_callable(
            lambda b: b not in (ord("<"), ord("&"), 0), mode="find_first_mismatch"
        )
        for pred in (xml_pred, ws_pred, inv_pred):
            k = synth_avx2_ascii_mask(pred)
            r = run_guard_page_test_avx2(k, pred, max_len=130)
            self.assertGreaterEqual(r["guard_page_checks"], 390)

    def test_37_ascii_predicate_rejects_non_uniform_high_bytes(self) -> None:
        with self.assertRaises(ValueError):
            AsciiPredicate.from_callable(lambda b: b == 0x80)


class TestIRTranslation(unittest.TestCase):
    def ir(self, body, constants="", *, raw=False):
        from pare_x86_loopsynth.ir_tv import rewrite

        text = (
            'target triple = "x86_64-unknown-linux-gnu"\n'
            + constants
            + body
            + '\nattributes #0 = { "target-features"="+adx,+bmi2,+avx2,+bmi" }\n'
        )

        return text if raw else rewrite(text)

    def scan(self, predicate, constants="", *, raw=False):
        return self.ir(
            """define i64 @probe(ptr %p, i64 %n) #0 {
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %end, label %head
head:
  %i = phi i64 [ 0, %entry ], [ %j, %step ]
  %ptr = getelementptr inbounds i8, ptr %p, i64 %i
  %b = load i8, ptr %ptr, align 1
"""
            + predicate
            + """
  br i1 %yes, label %step, label %end
step:
  %j = add i64 %i, 1
  %done = icmp eq i64 %j, %n
  br i1 %done, label %end, label %head
end:
  %ret = phi i64 [ 0, %entry ], [ %i, %head ], [ %n, %step ]
  ret i64 %ret
}""",
            constants,
            raw=raw,
        )

    def test_inline_guard_and_switch(self):
        from pare_x86_loopsynth.ir_tv import rewrite

        text, sites, _, _ = self.scan("  %yes = icmp ne i8 %b, 34")
        self.assertEqual(sites[0]["inline_widths"], [8, 16])
        self.assertEqual(sites[0]["threshold"], 8)
        guard = text.split("ls.0.entry:", 1)[1].split("ls.0.setup:", 1)[0]
        self.assertIn("icmp ult i64", guard)
        self.assertNotIn("ptrtoint", guard)
        self.assertNotIn("call ", guard)
        self.assertEqual(rewrite(text)[1], [])
        # No AVX, no BMI and no target-features string are required for
        # word operations and simple SSE2 byte compares.
        src = self.scan("  %yes = icmp ne i8 %b, 34", raw=True)
        src = src.replace('"target-features"="+adx,+bmi2,+avx2,+bmi"', "nounwind")
        src = src.replace(
            "  %yes = icmp ne i8 %b, 34\n  br i1 %yes, label %step, label %end",
            "  switch i8 %b, label %step [\n    i8 34, label %end\n    i8 10, label %end\n  ]",
        )
        out, sites, kernels, _ = rewrite(src)
        self.assertEqual(sites[0]["inline_widths"], [8, 16])
        self.assertFalse(kernels)
        self.assertNotIn("@__pare_ls_", out)
        self.assertIn("llvm.cttz.i64", out)
        self.assertIn("pmovmskb.128", out)
        self.assertFalse(rewrite(src.replace("i8 10, label %end", "i8 10, label %other"))[1])

    def test_query_worker_failure_is_not_a_verdict(self):
        from unittest.mock import patch
        from pare_x86_loopsynth import proof
        import subprocess

        query = "(set-logic QF_BV)\n(assert false)\n; isolated failure\n"
        with patch.object(
            proof.subprocess, "run", return_value=subprocess.CompletedProcess([], -11, "", "signal")
        ):
            with self.assertRaises(ValueError):
                proof.dual(query, True)
        self.assertEqual(proof.dual(query, True)["bitwuzla"], "unsat")

    def test_constant_tables(self):
        for width, size in ((1, 256), (8, 256), (8, 128)):
            entries = ", ".join(
                f"i{width} {int(i in (9,10,13,32))}" for i in range(size)
            )
            decl = f"@lut = private constant [{size} x i{width}] [{entries}]\n"
            lookup = f"""  %idx = zext i8 %b to i64
  %addr = getelementptr inbounds i{width}, ptr @lut, i64 %idx
  %v = load i{width}, ptr %addr, align 1
  %yes = icmp ne i{width} %v, 0"""
            _, sites, specs, _ = self.scan(lookup, decl)
            if size == 128:
                self.assertFalse(sites)
                lookup = lookup.replace(
                    "%idx = zext i8 %b",
                    "%ascii = icmp ult i8 %b, 128\n  %safe = select i1 %ascii, i8 %b, i8 0\n  %idx = zext i8 %safe",
                )
                _, sites, specs, _ = self.scan(lookup, decl)
            self.assertEqual(len(sites), 1)
            for b in range(256):
                self.assertEqual(
                    next(iter(specs.values())).eval_byte(b), b in (9, 10, 13, 32)
                )

    def test_masks_and_short_circuit(self):
        _, sites, specs, _ = self.scan("""  %small = icmp ult i8 %b, 64
  %shift = zext i8 %b to i64
  %one = shl i64 1, %shift
  %mask = and i64 %one, 4294967808
  %bit = icmp ne i64 %mask, 0
  %yes = select i1 %small, i1 %bit, i1 false""")
        self.assertEqual(len(sites), 1)
        self.assertEqual(next(iter(specs.values())).ascii_bits, 4294967808)

    def test_two_overflow_forms(self):
        add = """  %r = call { i64, i1 } @llvm.uadd.with.overflow.i64(i64 %x, i64 %y)
  %s = extractvalue { i64, i1 } %r, 0
  %c1 = extractvalue { i64, i1 } %r, 1
  %u = call { i64, i1 } @llvm.uadd.with.overflow.i64(i64 %s, i64 %k)
  %v = extractvalue { i64, i1 } %u, 0
  %c2 = extractvalue { i64, i1 } %u, 1
  %bit = or i1 %c1, %c2
  %out = zext i1 %bit to i64"""
        mac = """  %a = zext i64 %x to i128
  %b = zext i64 %y to i128
  %f = zext i64 %factor to i128
  %ci = zext i64 %k to i128
  %r = call { i128, i1 } @llvm.umul.with.overflow.i128(i128 %b, i128 %f)
  %m = extractvalue { i128, i1 } %r, 0
  %s = add i128 %m, %a
  %t = add i128 %s, %ci
  %v = trunc i128 %t to i64
  %hi = lshr i128 %t, 64
  %out = trunc i128 %hi to i64"""
        for arithmetic in (add, mac):
            body = (
                """define i64 @loop(ptr %dst, ptr %src, i64 %n, i64 %factor) #0 {
entry:
  br label %head
head:
  %i = phi i64 [ 0, %entry ], [ %j, %head ]
  %k = phi i64 [ 0, %entry ], [ %out, %head ]
  %d = getelementptr inbounds i64, ptr %dst, i64 %i
  %p = getelementptr inbounds i64, ptr %src, i64 %i
  %x = load i64, ptr %d, align 8
  %y = load i64, ptr %p, align 8
"""
                + arithmetic
                + """
  store i64 %v, ptr %d, align 8
  %j = add i64 %i, 1
  %done = icmp eq i64 %j, %n
  br i1 %done, label %exit, label %head
exit:
  ret i64 %out
}"""
            )
            self.assertEqual(len(self.ir(body)[1]), 1)
            for broken in (
                body.replace("add i64 %i, 1", "add i64 %i, 2"),
                body.replace("load i64", "load volatile i64"),
                body.replace("store i64 %v", "store i64 %x"),
                body.replace("  store", "  call void @side_effect()\n  store"),
            ):
                self.assertFalse(self.ir(broken)[1])

    def test_s1l_reject_latch_byte_load_constant_false_header(self):
        """S1L regression (Fable b20): byte load in latch behind header exit MUST be rejected."""
        lut = "@lut = private constant [128 x i8] [" + ", ".join("i8 0" for _ in range(128)) + "]\n"
        ir_i64 = """define i64 @probe(ptr %p, i64 %n) #0 {
entry:
  br label %head
head:
  %i = phi i64 [ 0, %entry ], [ %j, %step ]
  %z = zext i8 0 to i64
  %ta = getelementptr inbounds i8, ptr @lut, i64 %z
  %tv = load i8, ptr %ta, align 1
  %yes = icmp ne i8 %tv, 0
  br i1 %yes, label %step, label %end
step:
  %ptr = getelementptr inbounds i8, ptr %p, i64 %i
  %b = load i8, ptr %ptr, align 1
  %j = add i64 %i, 1
  %done = icmp eq i64 %j, %n
  br i1 %done, label %end, label %head
end:
  ret i64 0
}"""
        out, sites, _, _ = self.ir(ir_i64, lut)
        self.assertEqual(sites, [], "S1L bug: accepted byte load in loop latch (i64 IV)")

        # Pointer-IV variant where %ptr is a header phi, but the byte load is still in the latch!
        ir_ptr = """define i64 @probe_ptr(ptr %p, i64 %n) #0 {
entry:
  %endp = getelementptr inbounds i8, ptr %p, i64 %n
  br label %head
head:
  %cur = phi ptr [ %p, %entry ], [ %nxt, %step ]
  %z = zext i8 0 to i64
  %ta = getelementptr inbounds i8, ptr @lut, i64 %z
  %tv = load i8, ptr %ta, align 1
  %yes = icmp ne i8 %tv, 0
  br i1 %yes, label %step, label %end
step:
  %b = load i8, ptr %cur, align 1
  %nxt = getelementptr inbounds i8, ptr %cur, i64 1
  %done = icmp eq ptr %nxt, %endp
  br i1 %done, label %end, label %head
end:
  ret i64 0
}"""
        _, sites_ptr, _, _ = self.ir(ir_ptr, lut)
        self.assertEqual(sites_ptr, [], "S1L bug: accepted byte load in loop latch (ptr IV)")


class TestWave3SoundnessHardening(unittest.TestCase):
    """Permanent regression tests for S2L and S3L proof-gate defects."""

    def test_s2l_3_group_tail_drop_caught_by_both_solvers(self) -> None:
        from pare_x86_loopsynth.proof import ADX_CHECKED_LENGTHS

        self.assertIn(24, ADX_CHECKED_LENGTHS)
        self.assertIn(25, ADX_CHECKED_LENGTHS)
        drop_add = "    shr rdx, 3\n    cmp rdx, 3\n    jb .Lfine\n    xor r9d, r9d\n.Lfine:\n"
        k_add = synth_adx_add_carry(8)
        bad_add = _reassemble_mutated(
            k_add, k_add.asm_source.replace("    shr rdx, 3\n", drop_add, 1), "s2l_drop_tail"
        )
        for alias in ("same_base", "disjoint"):
            r = verify_adx_add_carry(bad_add, lengths=ADX_CHECKED_LENGTHS, aliasing=alias)
            self.assertFalse(r.verified, r)
            self.assertEqual(r.bitwuzla_status, "sat")
            self.assertEqual(r.z3_status, "sat")
            self.assertEqual(r.details.get("failing_len"), 25)

        drop_mac = "    shr rcx, 3\n    cmp rcx, 3\n    jb .Lfine\n    xor ebx, ebx\n.Lfine:\n"
        k_mac = synth_adx_mul_acc(8)
        bad_mac = _reassemble_mutated(
            k_mac, k_mac.asm_source.replace("    shr rcx, 3\n", drop_mac, 1), "s2l_mac_drop_tail"
        )
        r_mac = verify_adx_mul_acc(bad_mac, lengths=ADX_CHECKED_LENGTHS, aliasing="disjoint")
        self.assertFalse(r_mac.verified, r_mac)
        self.assertEqual(r_mac.bitwuzla_status, "sat")
        self.assertEqual(r_mac.z3_status, "sat")
        self.assertEqual(r_mac.details.get("failing_len"), 25)

    def test_s2l_empty_lengths_rejected(self) -> None:
        k_add = synth_adx_add_carry(8)
        k_mac = synth_adx_mul_acc(8)
        pred = AsciiPredicate.from_callable(lambda b: b < 33, mode="find_first_mismatch")
        k_avx = synth_avx2_ascii_mask(pred)
        self.assertFalse(verify_adx_add_carry(k_add, lengths=()).verified)
        self.assertFalse(verify_adx_mul_acc(k_mac, lengths=()).verified)
        self.assertFalse(verify_avx2_ascii_mask(k_avx, pred, lengths=()).verified)

    def test_s3l_lea_scaled_index_caught_oob_and_sat(self) -> None:
        k_add = synth_adx_add_carry(8)
        # Fable b22 exact reproducer: lea rsi, [rsi + r9*8 + 64] reads out-of-bounds at n=9!
        bad_oob = _reassemble_mutated(
            k_add,
            k_add.asm_source.replace("    lea rsi, [rsi + 64]\n", "    lea rsi, [rsi + r9*8 + 64]\n", 1),
            "s3l_lea_oob",
        )
        for alias in ("disjoint", "same_base"):
            r = verify_adx_add_carry(bad_oob, lengths=(0, 1, 7, 8, 9), aliasing=alias)
            self.assertFalse(r.verified, r)
            self.assertEqual(r.details.get("failing_len"), 9)
            self.assertIn("OUT-OF-BOUNDS READ", r.details.get("bitwuzla_len9_error", ""))
            self.assertIn("OUT-OF-BOUNDS READ", r.details.get("z3_len9_error", ""))

        # In-bounds wrong scaled index: lea rsi, [rsi + r9*8 + 48] reads src[7] instead of src[8] at n=9!
        bad_sat = _reassemble_mutated(
            k_add,
            k_add.asm_source.replace("    lea rsi, [rsi + 64]\n", "    lea rsi, [rsi + r9*8 + 48]\n", 1),
            "s3l_lea_sat",
        )
        r_sat = verify_adx_add_carry(bad_sat, lengths=(9,), aliasing="disjoint")
        self.assertFalse(r_sat.verified, r_sat)
        self.assertEqual(r_sat.bitwuzla_status, "sat")
        self.assertEqual(r_sat.z3_status, "sat")


if __name__ == "__main__":
    unittest.main(verbosity=2)
