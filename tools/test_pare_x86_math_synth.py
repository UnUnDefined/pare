"""Comprehensive test & adversarial trap suite for `pare_x86_math_synth`.

Coverage includes:
  * General GF(2)[x] algebra & zero-hardcoding symbolic CRC polynomial extraction
  * LLVM-23 IR lifters for multi-limb wide-math, CRC tables/bitloops, and integer dot/MAC
  * Native execution + PROT_NONE guard-page safety for all 11 synthesized kernel families
  * Dual-solver (Bitwuzla + Z3, both UNSAT) formal verification over decoded x86-64 machine code
  * Direct Anthropic `x86-model/x86/antt` (`axioms: none`, `0 with holes`) certification
  * `uiCA` RKL throughput bounds
  * Adversarial traps (table corruption, non-GF(2) hash tables, `sub $1` CF clobber,
    `vpmaddubsw` silent saturation, `(-32768)*(-32768)` wraparound, corrupted fold constants,
    OOB reads, missing `vzeroupper`, callee-saved clobber, missing CPU features,
    AnTT mutated-encoding rejection, and ML data-split hygiene guardrails!)
"""

from __future__ import annotations

import ctypes
from dataclasses import replace
from pathlib import Path
import random
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pare_x86_math_synth import proof
from pare_x86_math_synth import (
    ExecutableKernel,
    bit_reverse,
    build_crc32_table,
    build_crc64_table,
    certify_pclmul_kernel,
    certify_sbb_borrow_kernel,
    certify_vpmadd_kernel,
    check_required_features,
    clmul,
    compute_crc32_fold_constants,
    compute_crc64_fold_constants,
    crc32_normal_reference,
    crc32_reflected_reference,
    crc64_reflected_reference,
    detect_all_math_loops_from_llvm_ir,
    detect_crc_loops_from_llvm_ir,
    detect_int_dot_loops_from_llvm_ir,
    detect_wide_math_loops_from_llvm_ir,
    evaluate_loop_uica,
    extract_crc_tables_from_llvm_ir,
    parse_llvm_cstr,
    poly_divmod,
    run_guard_page_test_crc,
    run_guard_page_test_dot,
    run_guard_page_test_wide_math,
    run_train50_census,
    synth_adx_3slice_carry_op,
    synth_adx_add_carry_u32,
    synth_adx_mul_acc_u32,
    synth_adx_sub_borrow_u32,
    synth_adx_sub_borrow_u64,
    synth_avx2_dot_i16_i32,
    synth_avx2_dot_i8_i32,
    synth_comba_2x_mul_acc_u64,
    synth_pclmul_crc32_normal,
    synth_pclmul_crc32_reflected,
    synth_pclmul_crc64_reflected,
    verify_avx2_dot_kernel,
    verify_comba_2x_step_lemma,
    verify_crc_table_gf2,
    verify_crc_table_entries,
    verify_dual_carry_mul_acc_u32_lemma,
    verify_pclmul_crc32_kernel,
    verify_pclmul_crc64_kernel,
    verify_wide_math_kernel,
    x_pow_mod,
)
from pare_x86_math_synth.gf2_math import (
    simulate_pclmul_crc32_normal,
    simulate_pclmul_crc32_reflected,
    simulate_pclmul_crc64_reflected,
)
from pare_x86_math_synth.synth import _assemble_text, _mk_kernel


def _encode_llvm_cstr(raw: bytes) -> str:
    out = []
    for b in raw:
        if b == 0x5C:
            out.append("\\\\")
        elif 32 <= b <= 126 and b != 34:
            out.append(chr(b))
        else:
            out.append(f"\\{b:02X}")
    return "".join(out)


class TestGroupAGf2AndSymbolicExtraction(unittest.TestCase):
    """Group A: Exact GF(2)[x] math & zero-hardcoding symbolic polynomial extraction."""

    def test_01_gf2_clmul_divmod_identities(self) -> None:
        self.assertEqual(clmul(0x5, 0xB), 0x27)
        q, r = poly_divmod(clmul(0x12345, 0x104C11DB7) ^ 0xBEEF, 0x104C11DB7)
        self.assertEqual(q, 0x12345)
        self.assertEqual(r, 0xBEEF)
        self.assertEqual(bit_reverse(0xEDB88320, 32), 0x04C11DB7)
        self.assertEqual(x_pow_mod(0, 0x104C11DB7), 1)
        self.assertEqual(x_pow_mod(32, 0x104C11DB7), 0x04C11DB7)

    def test_02_crc32_reflected_arbitrary_polys_fold_constants(self) -> None:
        rng = random.Random(101)
        polys = [0xEDB88320, 0x82F63B78, 0xEB31D82E, 0xD5828281] + [
            rng.getrandbits(32) | 0x80000001 for _ in range(4)
        ]
        lens = [0, 1, 15, 16, 31, 63, 64, 65, 127, 128, 129, 256]
        for p in polys:
            c = compute_crc32_fold_constants(p, reflected=True)
            for n in lens:
                d = rng.randbytes(n)
                init = rng.getrandbits(32)
                self.assertEqual(
                    simulate_pclmul_crc32_reflected(init, d, c),
                    crc32_reflected_reference(init, d, p),
                )

    def test_03_crc32_normal_arbitrary_polys_fold_constants(self) -> None:
        rng = random.Random(102)
        polys = [0x04C11DB7, 0x1EDC6F41, 0x741B8CD7, 0xA833982B] + [
            rng.getrandbits(32) | 1 for _ in range(4)
        ]
        lens = [0, 1, 15, 16, 31, 63, 64, 65, 127, 128, 129, 256]
        for p in polys:
            c = compute_crc32_fold_constants(p, reflected=False)
            for n in lens:
                d = rng.randbytes(n)
                init = rng.getrandbits(32)
                self.assertEqual(
                    simulate_pclmul_crc32_normal(init, d, c),
                    crc32_normal_reference(init, d, p),
                )

    def test_04_crc64_reflected_arbitrary_polys_fold_constants(self) -> None:
        rng = random.Random(103)
        polys = [0xC96C5795D7870F42, 0xD800000000000000] + [
            rng.getrandbits(64) | 1 for _ in range(4)
        ]
        lens = [0, 1, 15, 16, 63, 64, 65, 128, 256]
        for p in polys:
            c = compute_crc64_fold_constants(p, reflected=True)
            for n in lens:
                d = rng.randbytes(n)
                init = rng.getrandbits(64)
                self.assertEqual(
                    simulate_pclmul_crc64_reflected(init, d, c),
                    crc64_reflected_reference(init, d, p),
                )

    def test_05_llvm_cstr_escape_parser_backslashes(self) -> None:
        # `\\5A` must decode to 0x5C, '5', 'A' (NOT 0x5A!)
        raw = bytes([0x00, 0x5C, ord("5"), ord("A"), 0xFF, 0x5C, 0x5C, 0x22, 0x41])
        enc = _encode_llvm_cstr(raw)
        self.assertEqual(parse_llvm_cstr(enc), raw)

    def test_06_symbolic_table_extraction_zero_hardcoding_cstr(self) -> None:
        # Completely novel non-standard polynomials (not IEEE, not Castagnoli, not BZIP2!)
        p_ref = 0x9960034C
        p_norm = 0x741B8CD7
        p_64 = 0x95AC9329AC4BC9B5
        raw_ref = struct.pack("<256I", *build_crc32_table(p_ref, reflected=True))
        raw_norm = struct.pack("<256I", *build_crc32_table(p_norm, reflected=False))
        raw_64 = struct.pack("<256Q", *build_crc64_table(p_64, reflected=True))
        ir = (
            f'@tbl_a = internal constant [1024 x i8] c"{_encode_llvm_cstr(raw_ref)}"\n'
            f'@tbl_b = internal constant [1024 x i8] c"{_encode_llvm_cstr(raw_norm)}"\n'
            f'@tbl_c = internal constant [2048 x i8] c"{_encode_llvm_cstr(raw_64)}"\n'
        )
        tabs = extract_crc_tables_from_llvm_ir(ir)
        by_sym = {t.global_symbol: t for t in tabs}
        self.assertEqual(len(tabs), 3)
        self.assertEqual((by_sym["@tbl_a"].poly, by_sym["@tbl_a"].reflected, by_sym["@tbl_a"].bits), (p_ref, True, 32))
        self.assertEqual((by_sym["@tbl_b"].poly, by_sym["@tbl_b"].reflected, by_sym["@tbl_b"].bits), (p_norm, False, 32))
        self.assertEqual((by_sym["@tbl_c"].poly, by_sym["@tbl_c"].reflected, by_sym["@tbl_c"].bits), (p_64, True, 64))

    def test_07_symbolic_table_extraction_typed_i32_and_slice_by_4(self) -> None:
        poly = 0xEB31D82E  # Koopman reflected
        t0 = list(build_crc32_table(poly, reflected=True))
        t1 = [((v >> 8) ^ t0[v & 0xFF]) for v in t0]
        t2 = [((v >> 8) ^ t0[v & 0xFF]) for v in t1]
        t3 = [((v >> 8) ^ t0[v & 0xFF]) for v in t2]
        raw_s4 = b"".join(struct.pack("<256I", *sl) for sl in (t0, t1, t2, t3))
        arr_str = ", ".join(f"i32 {x if x < (1 << 31) else x - (1 << 32)}" for x in t0)
        ir = (
            f'@typed_tbl = private constant [256 x i32] [{arr_str}]\n'
            f'@slice4_tbl = private constant [4096 x i8] c"{_encode_llvm_cstr(raw_s4)}"\n'
            'define i32 @f(i32 %c, ptr %p, i64 %n) {\n'
            'entry:\n  br label %loop\nloop:\n'
            '  %crc = phi i32 [ %c, %entry ], [ %next, %loop ]\n'
            '  %b = load i8, ptr %p\n  %zb = zext i8 %b to i32\n'
            '  %x = xor i32 %crc, %zb\n  %idx = and i32 %x, 255\n'
            '  %gep = getelementptr [4096 x i8], ptr @slice4_tbl, i64 0, i32 %idx\n'
            '  %tv = load i32, ptr %gep\n  %sh = lshr i32 %crc, 8\n'
            '  %next = xor i32 %tv, %sh\n  br i1 true, label %loop, label %exit\n'
            'exit:\n  ret i32 %next\n}\n'
        )
        tabs, loops = detect_crc_loops_from_llvm_ir(ir)
        self.assertEqual(len(tabs), 2)
        s4 = [t for t in tabs if t.global_symbol == "@slice4_tbl"][0]
        self.assertEqual(s4.poly, poly)
        self.assertEqual(s4.slice_by, 4)
        self.assertEqual(len(loops), 1)
        self.assertEqual(loops[0].family, "pclmul_crc32_reflected")
        self.assertEqual(loops[0].metadata["poly"], poly)

    def test_08_symbolic_bitloop_crc_extraction_reflected_and_normal(self) -> None:
        # Reflected bit-by-bit loop with novel poly 0xA833982B (signed i32 = -1473013717)
        # Normal bit-by-bit loop with novel poly 0x741B8CD7
        ir = """
define i32 @bit_ref(i32 %c0) {
entry:
  br label %bitloop
bitloop:
  %c = phi i32 [ %c0, %entry ], [ %next, %bitloop ]
  %i = phi i32 [ 0, %entry ], [ %ni, %bitloop ]
  %lsb = trunc i32 %c to i1
  %sh = lshr i32 %c, 1
  %x = xor i32 %sh, -1473013717
  %next = select i1 %lsb, i32 %x, i32 %sh
  %ni = add i32 %i, 1
  %cmp = icmp ult i32 %ni, 8
  br i1 %cmp, label %bitloop, label %done
done:
  ret i32 %next
}

define i32 @bit_norm(i32 %c0) {
entry:
  br label %bitloop
bitloop:
  %c = phi i32 [ %c0, %entry ], [ %next, %bitloop ]
  %i = phi i32 [ 0, %entry ], [ %ni, %bitloop ]
  %msb = icmp slt i32 %c, 0
  %sh = shl i32 %c, 1
  %x = xor i32 %sh, 1947962583
  %next = select i1 %msb, i32 %x, i32 %sh
  %ni = add i32 %i, 1
  %cmp = icmp ult i32 %ni, 8
  br i1 %cmp, label %bitloop, label %done
done:
  ret i32 %next
}
"""
        _, loops = detect_crc_loops_from_llvm_ir(ir)
        self.assertEqual(len(loops), 2)
        by_fam = {lp.family: lp for lp in loops}
        self.assertEqual(by_fam["pclmul_crc32_reflected"].metadata["poly"], 0xA833982B)
        self.assertEqual(by_fam["pclmul_crc32_normal"].metadata["poly"], 0x741B8CD7)


class TestGroupBIrLifters(unittest.TestCase):
    """Group B: General LLVM-23 IR lifters for wide-math and integer dot loops."""

    def test_09_lifter_sub_borrow_u64_and_u32_in_place(self) -> None:
        ir = """
define i8 @sub64(ptr %a, ptr %b, i64 %n) {
entry:
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %ni, %lp ]
  %bw = phi i8 [ 0, %entry ], [ %nbw, %lp ]
  %pa = getelementptr [8 x i8], ptr %a, i64 %i
  %pb = getelementptr [8 x i8], ptr %b, i64 %i
  %va = load i64, ptr %pa
  %vb = load i64, ptr %pb
  %r = call { i8, i64 } @llvm.x86.subborrow.64(i8 %bw, i64 %va, i64 %vb)
  %nbw = extractvalue { i8, i64 } %r, 0
  %res = extractvalue { i8, i64 } %r, 1
  store i64 %res, ptr %pa
  %ni = add i64 %i, 1
  %c = icmp ult i64 %ni, %n
  br i1 %c, label %lp, label %done
done:
  ret i8 %nbw
}
define i8 @sub32(ptr %a, ptr %b, i64 %n) {
entry:
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %ni, %lp ]
  %bw = phi i8 [ 0, %entry ], [ %nbw, %lp ]
  %pa = getelementptr [4 x i8], ptr %a, i64 %i
  %pb = getelementptr [4 x i8], ptr %b, i64 %i
  %va = load i32, ptr %pa
  %vb = load i32, ptr %pb
  %r = call { i8, i32 } @llvm.x86.subborrow.32(i8 %bw, i32 %va, i32 %vb)
  %nbw = extractvalue { i8, i32 } %r, 0
  %res = extractvalue { i8, i32 } %r, 1
  store i32 %res, ptr %pa
  %ni = add i64 %i, 1
  %c = icmp ult i64 %ni, %n
  br i1 %c, label %lp, label %done
done:
  ret i8 %nbw
}
"""
        loops = detect_wide_math_loops_from_llvm_ir(ir)
        fams = {lp.family for lp in loops}
        self.assertEqual(fams, {"adx_sub_borrow_u64", "adx_sub_borrow_u32"})

    def test_10_lifter_add_carry_and_sub_borrow_3slice_out_of_place(self) -> None:
        ir = """
define i8 @add3(ptr %out, ptr %a, ptr %b, i64 %n) {
entry:
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %ni, %lp ]
  %cy = phi i8 [ 0, %entry ], [ %ncy, %lp ]
  %po = getelementptr [8 x i8], ptr %out, i64 %i
  %pa = getelementptr [8 x i8], ptr %a, i64 %i
  %pb = getelementptr [8 x i8], ptr %b, i64 %i
  %va = load i64, ptr %pa
  %vb = load i64, ptr %pb
  %r = call { i8, i64 } @llvm.x86.addcarry.64(i8 %cy, i64 %va, i64 %vb)
  %ncy = extractvalue { i8, i64 } %r, 0
  %res = extractvalue { i8, i64 } %r, 1
  store i64 %res, ptr %po
  %ni = add i64 %i, 1
  %c = icmp ult i64 %ni, %n
  br i1 %c, label %lp, label %done
done:
  ret i8 %ncy
}
define i8 @sub3(ptr %out, ptr %a, ptr %b, i64 %n) {
entry:
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %ni, %lp ]
  %bw = phi i8 [ 0, %entry ], [ %nbw, %lp ]
  %po = getelementptr [4 x i8], ptr %out, i64 %i
  %pa = getelementptr [4 x i8], ptr %a, i64 %i
  %pb = getelementptr [4 x i8], ptr %b, i64 %i
  %va = load i32, ptr %pa
  %vb = load i32, ptr %pb
  %r = call { i8, i32 } @llvm.x86.subborrow.32(i8 %bw, i32 %va, i32 %vb)
  %nbw = extractvalue { i8, i32 } %r, 0
  %res = extractvalue { i8, i32 } %r, 1
  store i32 %res, ptr %po
  %ni = add i64 %i, 1
  %c = icmp ult i64 %ni, %n
  br i1 %c, label %lp, label %done
done:
  ret i8 %nbw
}
"""
        loops = detect_wide_math_loops_from_llvm_ir(ir)
        fams = {lp.family for lp in loops}
        self.assertEqual(fams, {"adx_add_carry_3slice_u64", "adx_sub_borrow_3slice_u32"})
        self.assertTrue(all(lp.metadata["out_of_place"] for lp in loops))

    def test_11_lifter_mul_acc_u32_and_u64(self) -> None:
        ir = """
define i32 @mac32(ptr %acc, ptr %b, i32 %c, i64 %n) {
entry:
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %ni, %lp ]
  %cy = phi i64 [ 0, %entry ], [ %ncy, %lp ]
  %pa = getelementptr [4 x i8], ptr %acc, i64 %i
  %pb = getelementptr [4 x i8], ptr %b, i64 %i
  %va = load i32, ptr %pa
  %vb = load i32, ptr %pb
  %za = zext i32 %va to i64
  %zb = zext i32 %vb to i64
  %zc = zext i32 %c to i64
  %p = mul nuw i64 %zb, %zc
  %s1 = add i64 %p, %za
  %s2 = add i64 %s1, %cy
  %lo = trunc i64 %s2 to i32
  store i32 %lo, ptr %pa
  %ncy = lshr i64 %s2, 32
  %ni = add i64 %i, 1
  %cmp = icmp ult i64 %ni, %n
  br i1 %cmp, label %lp, label %done
done:
  %ret = trunc i64 %ncy to i32
  ret i32 %ret
}
"""
        loops = detect_wide_math_loops_from_llvm_ir(ir)
        self.assertEqual([lp.family for lp in loops], ["adx_mul_acc_u32"])

    def test_12_lifter_int_dot_i16_i32_scalar(self) -> None:
        ir = """
define i32 @dot16(ptr %a, ptr %b, i64 %n) {
entry:
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %ni, %lp ]
  %sum = phi i32 [ 0, %entry ], [ %nsum, %lp ]
  %pa = getelementptr [2 x i8], ptr %a, i64 %i
  %pb = getelementptr [2 x i8], ptr %b, i64 %i
  %va = load i16, ptr %pa
  %vb = load i16, ptr %pb
  %ea = sext i16 %va to i32
  %eb = sext i16 %vb to i32
  %prod = mul nsw i32 %ea, %eb
  %nsum = add i32 %sum, %prod
  %ni = add i64 %i, 1
  %cmp = icmp ult i64 %ni, %n
  br i1 %cmp, label %lp, label %done
done:
  ret i32 %nsum
}
"""
        loops = detect_int_dot_loops_from_llvm_ir(ir)
        self.assertEqual([lp.family for lp in loops], ["avx2_dot_i16_i32"])

    def test_13_lifter_int_dot_u8_i8_i32_scalar(self) -> None:
        ir = """
define i32 @dot_u8_i8(ptr %a, ptr %b, i64 %n) {
entry:
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %ni, %lp ]
  %sum = phi i32 [ 0, %entry ], [ %nsum, %lp ]
  %pa = getelementptr i8, ptr %a, i64 %i
  %pb = getelementptr i8, ptr %b, i64 %i
  %va = load i8, ptr %pa
  %vb = load i8, ptr %pb
  %ea = zext i8 %va to i32
  %eb = sext i8 %vb to i32
  %prod = mul nsw i32 %ea, %eb
  %nsum = add i32 %sum, %prod
  %ni = add i64 %i, 1
  %cmp = icmp ult i64 %ni, %n
  br i1 %cmp, label %lp, label %done
done:
  ret i32 %nsum
}
"""
        loops = detect_int_dot_loops_from_llvm_ir(ir)
        self.assertEqual([lp.family for lp in loops], ["avx2_dot_u8_i8_i32"])

    def test_14_lifter_int_dot_vectorized_lpc(self) -> None:
        ir = """
define i64 @vec_lpc(ptr %coeff, ptr %buf, i64 %n) {
entry:
  br label %vector.body
vector.body:
  %idx = phi i64 [ 0, %entry ], [ %nidx, %vector.body ]
  %vphi = phi <4 x i64> [ zeroinitializer, %entry ], [ %nv, %vector.body ]
  %p1 = getelementptr [2 x i8], ptr %coeff, i64 %idx
  %p2 = getelementptr [4 x i8], ptr %buf, i64 %idx
  %w1 = load <4 x i16>, ptr %p1
  %w2 = load <4 x i32>, ptr %p2
  %e1 = sext <4 x i16> %w1 to <4 x i64>
  %e2 = sext <4 x i32> %w2 to <4 x i64>
  %p = mul nsw <4 x i64> %e1, %e2
  %nv = add <4 x i64> %vphi, %p
  %nidx = add i64 %idx, 4
  %cmp = icmp ult i64 %nidx, %n
  br i1 %cmp, label %vector.body, label %exit
exit:
  ret i64 0
}
"""
        loops = detect_int_dot_loops_from_llvm_ir(ir)
        self.assertEqual(len(loops), 1)
        self.assertTrue(loops[0].metadata["vectorized_ir"])

    def test_15_train50_real_harvest_spot_check(self) -> None:
        nb_ll = Path("/home/micah/work/pare-ood/train50_extra_harvest/num-bigint/target-lib/release/build/num-bigint/c01a30358b235114/out/num_bigint-c01a30358b235114.ll")
        bz2_ll = Path("/home/micah/work/pare-ood/train50_extra_harvest/fastq-rs/target-test/release/build/libbz2-rs-sys/df505d6c8c049576/out/libbz2_rs_sys-df505d6c8c049576.ll")
        if nb_ll.is_file():
            _, loops = detect_all_math_loops_from_llvm_ir(nb_ll.read_text(errors="ignore"))
            fams = {lp.family for lp in loops}
            self.assertIn("adx_sub_borrow_u64", fams)
            self.assertIn("adx_add_carry_u64", fams)
            self.assertIn("adx_mul_acc_u64", fams)
        if bz2_ll.is_file():
            tabs, loops = detect_crc_loops_from_llvm_ir(bz2_ll.read_text(errors="ignore"))
            self.assertTrue(any(t.poly == 0x04C11DB7 and not t.reflected for t in tabs))
            self.assertTrue(any(lp.family == "pclmul_crc32_normal" for lp in loops))


class TestGroupCGuardPageNative(unittest.TestCase):
    """Group C: Native execution + PROT_NONE guard-page safety across all families."""

    def test_16_native_guard_page_pclmul64_crc32_reflected_custom_poly(self) -> None:
        poly = 0x9960034C  # Custom non-standard reflected polynomial
        k = synth_pclmul_crc32_reflected(poly, use_vpclmul=False)
        res = run_guard_page_test_crc(k, poly, reflected=True, max_len=260)
        self.assertEqual(res["guard_page_faults"], 0)
        self.assertEqual(res["checks"], 261)

    def test_17_native_guard_page_vpclmul128_crc32_reflected_castagnoli(self) -> None:
        poly = 0x82F63B78
        k = synth_pclmul_crc32_reflected(poly, use_vpclmul=True)
        res = run_guard_page_test_crc(k, poly, reflected=True, max_len=260)
        self.assertEqual(res["guard_page_faults"], 0)

    def test_18_native_guard_page_pclmul64_crc32_normal_bzip2(self) -> None:
        poly = 0x04C11DB7
        k = synth_pclmul_crc32_normal(poly, use_vpclmul=False)
        res = run_guard_page_test_crc(k, poly, reflected=False, max_len=260)
        self.assertEqual(res["guard_page_faults"], 0)

    def test_19_native_guard_page_vpclmul128_crc32_normal_custom_poly(self) -> None:
        poly = 0x741B8CD7
        k = synth_pclmul_crc32_normal(poly, use_vpclmul=True)
        res = run_guard_page_test_crc(k, poly, reflected=False, max_len=260)
        self.assertEqual(res["guard_page_faults"], 0)

    def test_20_native_guard_page_pclmul64_crc64_reflected(self) -> None:
        poly = 0xC96C5795D7870F42
        k = synth_pclmul_crc64_reflected(poly)
        res = run_guard_page_test_crc(k, poly, reflected=True, bits=64, max_len=260)
        self.assertEqual(res["guard_page_faults"], 0)

    def test_21_native_guard_page_wide_math_all_variants(self) -> None:
        for k in (
            synth_adx_sub_borrow_u64(8),
            synth_adx_sub_borrow_u32(8),
            synth_adx_add_carry_u32(8),
            synth_adx_mul_acc_u32(8),
            synth_comba_2x_mul_acc_u64(4),
        ):
            res = run_guard_page_test_wide_math(k, max_len=35)
            self.assertEqual(res["guard_page_faults"], 0)

    def test_22_native_guard_page_avx2_dot_i16_i32_and_min_i16_wraparound(self) -> None:
        k = synth_avx2_dot_i16_i32(4)
        res = run_guard_page_test_dot(k, max_len=140)
        self.assertEqual(res["guard_page_faults"], 0)
        # Edge case: ALL (-32768) * (-32768) -> every vpmaddwd lane wraps 2^31 -> -2^31!
        with ExecutableKernel(k) as ek:
            a = (ctypes.c_int16 * 66)(*([-32768] * 66))
            b = (ctypes.c_int16 * 66)(*([-32768] * 66))
            got = ek.fn(a, b, 66) & 0xFFFFFFFF
            exp = (66 * 32768 * 32768) & 0xFFFFFFFF
            self.assertEqual(got, exp)

    def test_23_native_guard_page_avx2_dot_i8_u8_all_signedness_combos(self) -> None:
        for sa in (True, False):
            for sb in (True, False):
                k = synth_avx2_dot_i8_i32(a_signed=sa, b_signed=sb, unroll=4)
                res = run_guard_page_test_dot(k, max_len=140)
                self.assertEqual(res["guard_page_faults"], 0)
        # Explicit non-saturation edge case on u8 * i8: 255 * (-128) * 64 = -2,088,960
        k_u8i8 = synth_avx2_dot_i8_i32(a_signed=False, b_signed=True, unroll=4)
        with ExecutableKernel(k_u8i8) as ek:
            ca = (ctypes.c_uint8 * 64)(*([255] * 64))
            cb = (ctypes.c_int8 * 64)(*([-128] * 64))
            self.assertEqual(ek.fn(ca, cb, 64), 64 * 255 * (-128))


class TestGroupDDualSmtProofs(unittest.TestCase):
    """Group D: Dual-solver (Bitwuzla + Z3, both UNSAT) formal machine-code verification."""

    def test_24_smt_crc_table_gf2_valid_reflected_and_normal(self) -> None:
        r1 = verify_crc_table_gf2(build_crc32_table(0xEDB88320, reflected=True), 0xEDB88320, reflected=True)
        r2 = verify_crc_table_gf2(build_crc32_table(0x04C11DB7, reflected=False), 0x04C11DB7, reflected=False)
        self.assertTrue(r1.verified, r1)
        self.assertTrue(r2.verified, r2)

    def test_25_smt_dual_carry_mul_acc_u32_and_comba_2x_lemmas(self) -> None:
        r1 = verify_dual_carry_mul_acc_u32_lemma()
        r2 = verify_comba_2x_step_lemma()
        self.assertTrue(r1.verified, r1)
        self.assertTrue(r2.verified, r2)

    def test_26_smt_wide_math_sub_borrow_u64_and_u32(self) -> None:
        for k in (synth_adx_sub_borrow_u64(8), synth_adx_sub_borrow_u32(8)):
            r = verify_wide_math_kernel(k, lengths=(0, 1, 7, 8, 9, 17))
            self.assertTrue(r.verified, r)

    def test_27_smt_wide_math_add_carry_u32_and_mul_acc_u32(self) -> None:
        for k in (synth_adx_add_carry_u32(8), synth_adx_mul_acc_u32(8)):
            r = verify_wide_math_kernel(k, lengths=(0, 1, 7, 8, 9))
            self.assertTrue(r.verified, r)

    def test_28_smt_wide_math_3slice_add_and_sub_u64_u32(self) -> None:
        for op in ("add", "sub"):
            for w in (64, 32):
                k = synth_adx_3slice_carry_op(op, w, 8)
                r = verify_wide_math_kernel(k, lengths=(0, 1, 8, 9))
                self.assertTrue(r.verified, r)

    def test_29_smt_wide_math_comba_2x_mul_acc_u64(self) -> None:
        k = synth_comba_2x_mul_acc_u64(4)
        r = verify_wide_math_kernel(k, lengths=(0, 1, 4, 5))
        self.assertTrue(r.verified, r)

    def test_30_smt_pclmul64_and_vpclmul128_crc32_reflected(self) -> None:
        lens = (0, 1, 15, 16, 63, 64, 65, 127, 128, 129, 256)
        r1 = verify_pclmul_crc32_kernel(
            synth_pclmul_crc32_reflected(0xEDB88320, use_vpclmul=False), 0xEDB88320, reflected=True, lengths=lens
        )
        r2 = verify_pclmul_crc32_kernel(
            synth_pclmul_crc32_reflected(0x82F63B78, use_vpclmul=True), 0x82F63B78, reflected=True, lengths=lens
        )
        self.assertTrue(r1.verified, r1)
        self.assertTrue(r2.verified, r2)

    def test_31_smt_pclmul64_and_vpclmul128_crc32_normal(self) -> None:
        lens = (0, 1, 15, 16, 63, 64, 65, 127, 128, 129)
        r1 = verify_pclmul_crc32_kernel(
            synth_pclmul_crc32_normal(0x04C11DB7, use_vpclmul=False), 0x04C11DB7, reflected=False, lengths=lens
        )
        r2 = verify_pclmul_crc32_kernel(
            synth_pclmul_crc32_normal(0x04C11DB7, use_vpclmul=True), 0x04C11DB7, reflected=False, lengths=lens
        )
        self.assertTrue(r1.verified, r1)
        self.assertTrue(r2.verified, r2)

    def test_32_smt_pclmul64_crc64_reflected(self) -> None:
        k64 = synth_pclmul_crc64_reflected(0xC96C5795D7870F42)
        r = verify_pclmul_crc64_kernel(k64, 0xC96C5795D7870F42, reflected=True, lengths=(0, 1, 15, 16, 63, 64, 65))
        self.assertTrue(r.verified, r)

    def test_33_smt_avx2_dot_i16_and_i8_u8_bit_exact(self) -> None:
        for k in (
            synth_avx2_dot_i16_i32(4),
            synth_avx2_dot_i8_i32(a_signed=True, b_signed=True, unroll=4),
            synth_avx2_dot_i8_i32(a_signed=False, b_signed=True, unroll=4),
        ):
            r = verify_avx2_dot_kernel(k, lengths=(0, 1, 15, 16, 17, 63, 64, 65))
            self.assertTrue(r.verified, r)


class TestGroupEAnTTAndUiCA(unittest.TestCase):
    """Group E: Direct Anthropic x86-model/x86/antt (axioms: none) & uiCA RKL verification."""

    def test_34_antt_pclmul_and_vpclmul_axioms_none(self) -> None:
        r1 = certify_pclmul_kernel(synth_pclmul_crc32_reflected(0xEDB88320, use_vpclmul=False), cert_dir=None)
        r2 = certify_pclmul_kernel(synth_pclmul_crc32_reflected(0x82F63B78, use_vpclmul=True), cert_dir=None)
        for r in (r1, r2):
            self.assertTrue(r.passed, r)
            self.assertEqual(r.axioms, "none")
            self.assertEqual(len(r.statement_hashes), 14)

    def test_35_antt_sbb_borrow_and_adx32_axioms_none(self) -> None:
        r1 = certify_sbb_borrow_kernel(synth_adx_sub_borrow_u64(8), cert_dir=None)
        r2 = certify_sbb_borrow_kernel(synth_adx_mul_acc_u32(8), cert_dir=None)
        for r in (r1, r2):
            self.assertTrue(r.passed, r)
            self.assertEqual(r.axioms, "none")
            self.assertEqual(len(r.statement_hashes), 17)

    def test_36_antt_vpmaddwd_and_vpaddd_axioms_none(self) -> None:
        r1 = certify_vpmadd_kernel(synth_avx2_dot_i16_i32(4), cert_dir=None)
        r2 = certify_vpmadd_kernel(synth_avx2_dot_i8_i32(a_signed=True, b_signed=True, unroll=4), cert_dir=None)
        for r in (r1, r2):
            self.assertTrue(r.passed, r)
            self.assertEqual(r.axioms, "none")
            self.assertEqual(len(r.statement_hashes), 9)

    def test_37_uica_rkl_throughput_bounds(self) -> None:
        u_pcl = evaluate_loop_uica(synth_pclmul_crc32_reflected(0xEDB88320).hot_loop_asm, elements_per_iter=64)
        u_vpcl = evaluate_loop_uica(synth_pclmul_crc32_reflected(0xEDB88320, use_vpclmul=True).hot_loop_asm, elements_per_iter=128)
        u_sbb = evaluate_loop_uica(synth_adx_sub_borrow_u64(8).hot_loop_asm, elements_per_iter=8)
        u_dot = evaluate_loop_uica(synth_avx2_dot_i16_i32(4).hot_loop_asm, elements_per_iter=64)
        self.assertLessEqual(u_pcl.cycles_per_element, 0.16)
        self.assertLessEqual(u_vpcl.cycles_per_element, 0.13)
        self.assertLessEqual(u_sbb.cycles_per_element, 1.05)
        self.assertLessEqual(u_dot.cycles_per_element, 0.08)


class TestGroupFAdversarialTraps(unittest.TestCase):
    """Group F: Adversarial Traps — EVERY unsound mutation or false match MUST be rejected!"""

    def test_38_trap_corrupted_1bit_in_crc32_table_rejected_by_lifter_and_smt(self) -> None:
        tbl = list(build_crc32_table(0xEDB88320, reflected=True))
        tbl[173] ^= 1  # Flip 1 single bit in 1 of 256 entries!
        self.assertIsNone(verify_crc_table_entries(tbl, 32))
        smt = verify_crc_table_gf2(tbl, 0xEDB88320, reflected=True)
        self.assertFalse(smt.verified)
        self.assertEqual(smt.bitwuzla_status, "sat")
        self.assertEqual(smt.z3_status, "sat")

    def test_39_trap_corrupted_entry_0_nonzero_in_crc_table_rejected(self) -> None:
        tbl = list(build_crc32_table(0x04C11DB7, reflected=False))
        tbl[0] = 1
        self.assertIsNone(verify_crc_table_entries(tbl, 32))
        smt = verify_crc_table_gf2(tbl, 0x04C11DB7, reflected=False)
        self.assertFalse(smt.verified)
        self.assertEqual(smt.bitwuzla_status, "sat")
        self.assertEqual(smt.z3_status, "sat")

    def test_40_trap_non_gf2_random_hash_table_rejected_by_lifter_and_smt(self) -> None:
        rng = random.Random(999)
        fake_tbl = [0] + [rng.getrandbits(32) for _ in range(255)]
        self.assertIsNone(verify_crc_table_entries(fake_tbl, 32))
        smt = verify_crc_table_gf2(fake_tbl, fake_tbl[128], reflected=True)
        self.assertFalse(smt.verified)
        self.assertEqual(smt.bitwuzla_status, "sat")
        self.assertEqual(smt.z3_status, "sat")

    def test_41_trap_corrupted_slice2_in_slice_by_4_table_downgraded(self) -> None:
        t0 = list(build_crc32_table(0xEDB88320, reflected=True))
        t1 = [((v >> 8) ^ t0[v & 0xFF]) for v in t0]
        t1[42] ^= 0x80000000  # Corrupt slice 1!
        raw = struct.pack("<256I", *t0) + struct.pack("<256I", *t1)
        ir = f'@bad_s2 = private constant [2048 x i8] c"{_encode_llvm_cstr(raw)}"\n'
        tabs = extract_crc_tables_from_llvm_ir(ir)
        self.assertEqual(len(tabs), 1)
        self.assertEqual(tabs[0].slice_by, 1)  # Must NOT claim slice_by == 2!

    def test_42_trap_bitloop_protobuf_zigzag_not_misclassified_as_crc(self) -> None:
        # Protobuf sint32 zigzag encoding: (x << 1) ^ (x >> 31) inside a loop
        ir = """
define void @zigzag_pack(ptr %in, ptr %out, i64 %n) {
entry:
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %ni, %lp ]
  %p = getelementptr [4 x i8], ptr %in, i64 %i
  %v = load i32, ptr %p
  %sh = shl i32 %v, 1
  %sg = ashr i32 %v, 31
  %zz = xor i32 %sh, %sg
  %m = and i32 %zz, 31
  %ni = add i64 %i, 1
  %c = icmp ult i64 %ni, %n
  br i1 %c, label %lp, label %done
done:
  ret void
}
"""
        _, loops = detect_crc_loops_from_llvm_ir(ir)
        self.assertEqual(loops, [])

    def test_43_trap_crc_already_using_pclmulqdq_intrinsic_skipped(self) -> None:
        raw = struct.pack("<256I", *build_crc32_table(0xEDB88320, reflected=True))
        ir = (
            f'@t = private constant [1024 x i8] c"{_encode_llvm_cstr(raw)}"\n'
            'define i32 @already_hw(i32 %c, ptr %p) {\n'
            'entry:\n  br label %lp\nlp:\n'
            '  %v = call <2 x i64> @llvm.x86.pclmulqdq(<2 x i64> zeroinitializer, <2 x i64> zeroinitializer, i8 0)\n'
            '  %lv = load i32, ptr @t\n  %s = lshr i32 %c, 8\n  %x = xor i32 %lv, %s\n'
            '  br i1 false, label %lp, label %exit\nexit:\n  ret i32 %x\n}\n'
        )
        _, loops = detect_crc_loops_from_llvm_ir(ir)
        self.assertEqual(loops, [])

    def test_44_trap_sbb_with_sub_1_instead_of_dec_clobbers_cf_rejected_by_smt(self) -> None:
        # Adversarial bug: replace `dec r8` with `sub r8, 1` in 8x sbb loop -> clobbers CF!
        k_good = synth_adx_sub_borrow_u64(8)
        bad_asm = k_good.asm_source.replace("dec r8", "sub r8, 1")
        self.assertNotEqual(bad_asm, k_good.asm_source)
        k_bad = _mk_kernel(
            "adx_sub_borrow_u64", "bad_sub_clobber_cf", (), 8, 8, bad_asm, "", k_good.metadata
        )
        # Fails across 2 unrolled iterations (length 16)!
        r = verify_wide_math_kernel(k_bad, lengths=(16,))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_45_trap_adx_add_carry_u32_with_sub_1_clobbers_cf_rejected_by_smt(self) -> None:
        k_good = synth_adx_add_carry_u32(8)
        bad_asm = k_good.asm_source.replace("dec r8", "sub r8, 1")
        k_bad = _mk_kernel(
            "adx_add_carry_u32", "bad_adcx_clobber_cf", ("adx",), 8, 8, bad_asm, "", k_good.metadata
        )
        r = verify_wide_math_kernel(k_bad, lengths=(16,))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_46_trap_pclmul_corrupted_folding_constant_rejected_by_smt(self) -> None:
        k_good = synth_pclmul_crc32_reflected(0xEDB88320, use_vpclmul=False)
        # Flip 1 bit in rk128_lo constant inside assembly!
        rk128_lo = k_good.metadata["constants"]["rk128_lo"]
        bad_asm = k_good.asm_source.replace(
            f"0x{rk128_lo:016x}", f"0x{(rk128_lo ^ 1):016x}", 1
        )
        k_bad = _mk_kernel(
            k_good.family, "bad_pclmul_const", k_good.required_features, 4, 64, bad_asm, "", k_good.metadata
        )
        r = verify_pclmul_crc32_kernel(k_bad, 0xEDB88320, reflected=True, lengths=(32,))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_47_trap_pclmul_wrong_poly_in_scalar_tail_rejected_by_smt(self) -> None:
        k_good = synth_pclmul_crc32_reflected(0xEDB88320, use_vpclmul=False)
        bad_asm = k_good.asm_source.replace("0xedb88320", "0x82f63b78", 1)
        k_bad = _mk_kernel(
            k_good.family, "bad_tail_poly", k_good.required_features, 4, 64, bad_asm, "", k_good.metadata
        )
        r = verify_pclmul_crc32_kernel(k_bad, 0xEDB88320, reflected=True, lengths=(1,))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_48_trap_pclmul_nonlinear_add_rejected_by_linearity_audit(self) -> None:
        # Adversarial kernel adding crc + byte instead of XORing -> MUST fail GF(2) linearity!
        bad_asm = """    mov eax, edi
    test rdx, rdx
    je .Lret
    movzx ecx, byte ptr [rsi]
    add eax, ecx
.Lret:
    ret"""
        k_bad = _mk_kernel("pclmul_crc32_reflected", "bad_nonlin", (), 1, 1, bad_asm, "")
        r = verify_pclmul_crc32_kernel(k_bad, 0xEDB88320, reflected=True, lengths=(1,))
        self.assertFalse(r.verified)
        self.assertIn("non-GF(2)-linear", r.bitwuzla_status)

    def test_49_trap_pclmul_oob_1byte_overread_rejected_by_smt(self) -> None:
        # Adversarial kernel reading 16 bytes even when len == 15!
        bad_asm = """    movdqu xmm0, [rsi]
    movd eax, xmm0
    ret"""
        k_bad = _mk_kernel("pclmul_crc32_reflected", "bad_oob_crc", (), 1, 16, bad_asm, "")
        r = verify_pclmul_crc32_kernel(k_bad, 0xEDB88320, reflected=True, lengths=(15,))
        self.assertFalse(r.verified)
        self.assertIn("OUT OF BOUNDS", r.bitwuzla_status)

    def test_50_trap_vpclmul_missing_vzeroupper_rejected_by_smt(self) -> None:
        k_good = synth_pclmul_crc32_reflected(0x82F63B78, use_vpclmul=True)
        bad_asm = k_good.asm_source.replace("vzeroupper", "nop")
        k_bad = _mk_kernel(
            k_good.family, "bad_no_vzeroupper", k_good.required_features, 4, 128, bad_asm, "", k_good.metadata
        )
        r = verify_pclmul_crc32_kernel(k_bad, 0x82F63B78, reflected=True, lengths=(128,))
        self.assertFalse(r.verified)
        self.assertIn("vzeroupper", r.bitwuzla_status)

    def test_51_trap_vpmaddubsw_saturation_edge_caught_by_smt(self) -> None:
        # Adversarial u8 * i8 -> i32 dot kernel naively using `vpmaddubsw` + `vpmaddwd(1)`:
        # Saturates at -32768 when a=[255, 255], b=[-128, -128] (true sum = -65280)!
        bad_asm = """    xor eax, eax
    cmp rdx, 32
    jb .Lret
    vmovdqu ymm0, [rdi]
    vpmaddubsw ymm0, ymm0, [rsi]
    vpmaddwd ymm0, ymm0, [rip + .Lones]
    vextracti128 xmm1, ymm0, 1
    vpaddd xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4E
    vpaddd xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x11
    vpaddd xmm0, xmm0, xmm1
    vmovd eax, xmm0
    vzeroupper
.Lret:
    ret
    .p2align 5
.Lones:
    .word 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1"""
        k_bad = _mk_kernel(
            "avx2_dot_u8_i8_i32",
            "bad_vpmaddubsw_sat",
            ("avx2",),
            1,
            32,
            bad_asm,
            "",
            {"a_bits": 8, "b_bits": 8, "a_signed": False, "b_signed": True, "acc_bits": 32},
        )
        r = verify_avx2_dot_kernel(k_bad, lengths=(32,))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_52_trap_vpmaddwd_wrong_accumulation_caught_by_smt(self) -> None:
        # Adversarial dot_i16_i32 dropping upper 128-bit lane in horizontal sum!
        k_good = synth_avx2_dot_i16_i32(4)
        bad_asm = k_good.asm_source.replace("vpaddd xmm0, xmm0, xmm1", "nop", 1)
        k_bad = _mk_kernel(
            k_good.family, "bad_dot_hsum", k_good.required_features, 4, 64, bad_asm, "", k_good.metadata
        )
        r = verify_avx2_dot_kernel(k_bad, lengths=(16,))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_53_trap_dot_missing_vzeroupper_rejected_by_smt(self) -> None:
        k_good = synth_avx2_dot_i16_i32(4)
        bad_asm = k_good.asm_source.replace("vzeroupper", "nop")
        k_bad = _mk_kernel(
            k_good.family, "bad_dot_no_vzu", k_good.required_features, 4, 64, bad_asm, "", k_good.metadata
        )
        r = verify_avx2_dot_kernel(k_bad, lengths=(16,))
        self.assertFalse(r.verified)
        self.assertIn("vzeroupper", r.bitwuzla_status)

    def test_54_trap_dot_oob_read_rejected_by_smt(self) -> None:
        # Reads 32 bytes (16 i16s) when len == 15 (30 bytes)!
        bad_asm = """    vmovdqu ymm0, [rdi]
    vpmaddwd ymm0, ymm0, [rsi]
    vmovd eax, xmm0
    vzeroupper
    ret"""
        k_bad = _mk_kernel(
            "avx2_dot_i16_i32",
            "bad_dot_oob",
            ("avx2",),
            1,
            16,
            bad_asm,
            "",
            {"a_bits": 16, "b_bits": 16, "a_signed": True, "b_signed": True, "acc_bits": 32},
        )
        r = verify_avx2_dot_kernel(k_bad, lengths=(15,))
        self.assertFalse(r.verified)
        self.assertIn("OUT OF BOUNDS", r.bitwuzla_status)

    def test_55_trap_callee_saved_clobber_rejected_by_smt(self) -> None:
        k_good = synth_adx_sub_borrow_u64(8)
        bad_asm = "    mov rbx, 0x1234\n" + k_good.asm_source
        k_bad = _mk_kernel(
            k_good.family, "bad_clobber_rbx", (), 8, 8, bad_asm, "", k_good.metadata
        )
        r = verify_wide_math_kernel(k_bad, lengths=(1,))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_56_trap_missing_cpu_features_gates_all_families(self) -> None:
        self.assertFalse(check_required_features(("sse4.1", "pclmulqdq"), ("sse4.1", "avx2")))
        self.assertFalse(check_required_features(("avx2", "vpclmulqdq"), ("avx2", "pclmulqdq")))
        self.assertFalse(check_required_features(("bmi2", "adx"), ("bmi2",)))
        self.assertFalse(check_required_features(("avx2",), ("sse4.2",)))
        # Lifter refuses to emit pclmul_crc32_reflected when pclmulqdq is unavailable!
        raw = struct.pack("<256I", *build_crc32_table(0xEDB88320, reflected=True))
        ir = (
            f'@t = private constant [1024 x i8] c"{_encode_llvm_cstr(raw)}"\n'
            'define i32 @c(i32 %x, ptr %p) {\nentry:\n  br label %lp\nlp:\n'
            '  %lv = load i32, ptr @t\n  %s = lshr i32 %x, 8\n  %r = xor i32 %lv, %s\n'
            '  br i1 false, label %lp, label %e\ne:\n  ret i32 %r\n}\n'
        )
        _, loops_no_pcl = detect_crc_loops_from_llvm_ir(ir, available_features=("sse4.1", "avx2"))
        self.assertEqual(loops_no_pcl, [])

    def test_57_trap_antt_mutated_pclmul_encoding_rejected(self) -> None:
        k = synth_pclmul_crc32_reflected(0xEDB88320, use_vpclmul=False)
        # Corrupt all occurrences of `66 0f 3a 44 c4 00` (pclmulqdq xmm0, xmm4, 0x00)
        mutated = k.code_bytes.replace(bytes.fromhex("660f3a44c400"), bytes.fromhex("660f3a44c401"))
        self.assertNotEqual(mutated, k.code_bytes)
        k_mut = replace(k, code_bytes=mutated)
        with self.assertRaises(AssertionError):
            certify_pclmul_kernel(k_mut, cert_dir=None)

    def test_58_trap_antt_mutated_dec_encoding_rejected(self) -> None:
        k = synth_adx_sub_borrow_u64(8)
        # Replace `dec r8` (`49 ff c8`) with `nop; nop; nop` (`90 90 90`)
        mutated = k.code_bytes.replace(bytes.fromhex("49ffc8"), bytes.fromhex("909090"))
        self.assertNotEqual(mutated, k.code_bytes)
        k_mut = replace(k, code_bytes=mutated)
        with self.assertRaises(AssertionError):
            certify_sbb_borrow_kernel(k_mut, cert_dir=None)

    def test_59_trap_antt_mutated_vpmaddwd_encoding_rejected(self) -> None:
        k = synth_avx2_dot_i8_i32(a_signed=True, b_signed=True, unroll=4)
        # Corrupt `vpmaddwd ymm4, ymm4, ymm5` (`c5 dd f5 e5`)
        mutated = k.code_bytes.replace(bytes.fromhex("c5ddf5e5"), bytes.fromhex("c5ddf5e4"))
        self.assertNotEqual(mutated, k.code_bytes)
        k_mut = replace(k, code_bytes=mutated)
        with self.assertRaises(AssertionError):
            certify_vpmadd_kernel(k_mut, cert_dir=None)

    def test_crc_table_must_be_immutable_local_and_at_offset_zero(self):
        table = build_crc32_table(0xEDB88320, reflected=True)
        raw = _encode_llvm_cstr(struct.pack("<256I", *table))
        arrays = (f'[1024 x i8] c"{raw}"', "[256 x i32] [" + ", ".join(f"i32 {x}" for x in table) + "]")
        for array in arrays:
            for qualifier in ("private", "internal unnamed_addr", "dso_local"):
                self.assertEqual(len(extract_crc_tables_from_llvm_ir(f"@t = {qualifier} constant {array}")), 1)
            for qualifier in ("global", "internal global", "constant", "weak constant", "weak_odr constant",
                              "linkonce constant", "linkonce_odr constant", "common global",
                              "extern_weak constant", "available_externally constant", "weak dso_local constant"):
                self.assertFalse(extract_crc_tables_from_llvm_ir(f"@t = {qualifier} {array}"), qualifier)
        embedded = f"@t = internal constant <{{i32, [1024 x i8]}}> <{{i32 0, {arrays[0]}}}>"
        self.assertFalse(extract_crc_tables_from_llvm_ir(embedded))
        # Neither a missing first row nor an unrelated later definition can fill a slice.
        nested = f"@t = private constant [2 x [256 x i32]] [[256 x i32] zeroinitializer, {arrays[1]}]"
        self.assertFalse(extract_crc_tables_from_llvm_ir(nested))

    def test_main_fold_constant_must_reach_both_solvers(self):
        for width in (64, 128):
            spec = proof.Crc32Spec(0xEDB88320, True, width)
            good = proof.synth(spec)
            lens = proof._decoded_lengths(spec)
            self.assertTrue({2 * width, 2 * width + 1} <= set(lens))
            value = good.metadata["constants"][f"rk{width * 8}_lo"]
            asm = good.asm_source.replace(f"0x{value:016x}", f"0x{value ^ 1:016x}", 1)
            bad = _mk_kernel(good.family, good.symbol, good.required_features, 4, width, asm, "", good.metadata)
            r = verify_pclmul_crc32_kernel(bad, spec.poly, reflected=True, lengths=(2 * width,))
            self.assertEqual((r.bitwuzla_status, r.z3_status), ("sat", "sat"), r)
            self.assertFalse(r.verified)

    def test_crc_linearity_is_closed_under_reviewed_instructions_only(self):
        good = synth_pclmul_crc32_reflected(0xEDB88320)
        # The product vanishes on every byte coordinate subspace.
        mutants = (
            "mov ecx, edi; and ecx, 1; mov r8d, edi; shr r8d, 8; and r8d, 1; "
            "imul ecx, r8d; shl ecx, 5; xor eax, ecx",
            "mulx ecx, r8d, edi", "adc eax, edi", "sbb eax, edi", "adcx eax, edi", "adox eax, edi",
            "inc eax", "dec eax", "setb al", "vpaddd xmm0, xmm0, xmm1", "vpmaddwd xmm0, xmm0, xmm1",
            "vpmaddubsw xmm0, xmm0, xmm1", "movd xmm0, edi; pshufb xmm0, xmm0",
            "vmovd xmm0, edi; vpshufb xmm0, xmm0, xmm0", "movd xmm0, edi; pand xmm0, xmm0", "bswap eax",
        )
        for extra in mutants:
            with self.subTest(extra=extra):
                asm = good.asm_source.replace(".Lret:\n    ret", f".Lret:\n    {extra}\n    ret")
                self.assertNotEqual(asm, good.asm_source)
                bad = _mk_kernel(good.family, good.symbol, good.required_features, 4, 64, asm, "")
                r = verify_pclmul_crc32_kernel(bad, 0xEDB88320, reflected=True, lengths=(0,))
                self.assertFalse(r.verified)
                for status in (r.bitwuzla_status, r.z3_status):
                    self.assertIn("non-GF(2)-linear", status)

    def test_mulx_reads_the_specified_limb_and_implicit_multiplier(self):
        good = synth_adx_mul_acc_u32(8)
        for old, new in (("mulx r10d, r12d, [rsi + 4]", "mulx r10d, r12d, [rsi]"),
                         ("mov r15d, r8d", "mov r15d, r8d; xor edx, edx")):
            with self.subTest(new=new):
                asm = good.asm_source.replace(old, new, 1)
                bad = _mk_kernel(good.family, good.symbol, good.required_features, 8, 8, asm, "")
                r = verify_wide_math_kernel(bad, lengths=(8,))
                self.assertEqual((r.bitwuzla_status, r.z3_status), ("sat", "sat"), r)
                self.assertFalse(r.verified)

    def test_60_trap_ml_data_split_hygiene_forbids_val_and_sealed(self) -> None:
        for bad in (
            Path("/home/micah/work/pare-ood/val_targets"),
            Path("/home/micah/work/pare-ood/val16_harvest"),
            Path("/home/micah/work/pare-ood/sealed_test"),
            Path("/home/micah/work/pare-ood/sealed_test_v2"),
        ):
            with self.assertRaises(PermissionError):
                run_train50_census([bad])


if __name__ == "__main__":
    unittest.main(verbosity=2)
