#!/usr/bin/env python3
"""Tests for Dual-Ended rustc LLVM-IR Translation Validation + 12 Adversarial Semantic Traps."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pare_llvm_tv as tv


class LlvmTranslationValidationTests(unittest.TestCase):
    def test_all_six_synthesis_kernels_validate_frontend(self):
        src = (Path(__file__).resolve().parents[1] / "examples/synthesis/src/lib.rs").read_text()
        kernels = [
            ("scaled_add", ["dst", "src", "k"], ["add", "dst", ["mul", "src", "k"]]),
            ("saturating", ["dst", "src", "k"], ["sat_add", "dst", ["mul", "src", "k"]]),
            ("distance", ["dst", "src", "k"], ["min", ["sub", ["max", "dst", "src"], ["min", "dst", "src"]], "k"]),
            ("blend", ["dst", "src", "k"], ["or", ["and", "dst", ["xor", "k", 0xFFFF_FFFF]], ["and", "src", "k"]]),
            ("threshold", ["dst", "src", "k"], ["max", "dst", ["shr", ["sat_sub", "src", "k"], 3]]),
            ("mix", ["dst", "src", "k"], ["add", ["mul", ["xor", "src", "k"], 31], ["shl", "dst", 4]]),
        ]
        for fn, order, expr in kernels:
            res = tv.validate_rust_against_model(src, fn, {"order": order, "expr": expr})
            self.assertEqual(res["status"], "validated", f"failed on {fn}")

    def test_backend_avx2_intrinsics_validate_8_lanes(self):
        # Genuine AVX2 8-lane intrinsics implementation of saturating_add(dst, src * k)
        avx2_rust = """
#[target_feature(enable = "avx2")]
unsafe fn sat_avx2(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    use core::arch::x86_64::*;
    if dst.len() == 8 {
        let vd = _mm256_loadu_si256(dst.as_ptr().cast());
        let vs = _mm256_loadu_si256(src.as_ptr().cast());
        let vk = _mm256_set1_epi32(k as i32);
        let prod = _mm256_mullo_epi32(vs, vk);
        let ones = _mm256_set1_epi32(-1);
        let room = _mm256_xor_si256(vd, ones);
        let clamped = _mm256_min_epu32(prod, room);
        let out = _mm256_add_epi32(vd, clamped);
        _mm256_storeu_si256(dst.as_mut_ptr().cast(), out);
        return;
    }
    for i in 0..dst.len() {
        dst[i] = dst[i].saturating_add(src[i].wrapping_mul(k));
    }
}
pub fn entry(dst: &mut [u32], src: &[u32], k: u32) {
    unsafe { sat_avx2(dst, src, k) }
}
"""
        ir = {"order": ["dst", "src", "k"], "expr": ["sat_add", "dst", ["mul", "src", "k"]]}
        res = tv.validate_rust_against_model(avx2_rust, "entry", ir, is_candidate_avx2=True)
        self.assertEqual(res["status"], "validated")
        self.assertTrue(res["backend_avx2_checked"])

    def test_post_llvm_work_remaining_oracle_detects_closed_vs_open_loops(self):
        series_rust = """
#[inline(never)]
pub fn triangular_closed(n: u32) -> u32 {
    let mut acc = 0u32;
    for i in 0..n {
        acc = acc.wrapping_add(i);
    }
    acc
}

#[inline(never)]
pub fn lcg_open(n: u32, init: u32, a: u32, b: u32) -> u32 {
    let mut x = init;
    for _ in 0..n {
        x = x.wrapping_mul(a).wrapping_add(b);
    }
    x
}
"""
        closed = tv.inspect_llvm_work(series_rust, "triangular_closed")
        open_loop = tv.inspect_llvm_work(series_rust, "lcg_open")
        self.assertTrue(closed["found"])
        self.assertFalse(closed["has_loop"], f"LLVM -O3 should close triangular: {closed}")
        self.assertTrue(open_loop["found"])
        self.assertTrue(open_loop["has_loop"], f"LLVM -O3 cannot close LCG: {open_loop}")

    def test_twelve_adversarial_semantic_traps_all_rejected(self):
        base_ir = {"order": ["dst", "src", "k"], "expr": ["add", "dst", ["mul", "src", "k"]]}
        traps = {
            "1_shadowed_u32_alias": """
                #[allow(non_camel_case_types)] type u32 = i32;
                pub fn trap(dst: &mut [u32], src: &[u32], k: u32) {
                    assert_eq!(dst.len(), src.len());
                    for i in 0..dst.len() { dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(k)); }
                }
            """,
            "2_shadowed_assert_eq_noop": """
                macro_rules! assert_eq { ($a:expr, $b:expr) => {}; }
                pub fn trap(dst: &mut [u32], src: &[u32], k: u32) {
                    assert_eq!(dst.len(), src.len());
                    for (d, &s) in dst.iter_mut().zip(src) { *d = d.wrapping_add(s.wrapping_mul(k)); }
                }
            """,
            "3_hidden_point_trigger_1234567": """
                pub fn trap(dst: &mut [u32], src: &[u32], k: u32) {
                    assert_eq!(dst.len(), src.len());
                    for i in 0..dst.len() {
                        dst[i] = if dst[i] == 1234567 { 0 } else { dst[i].wrapping_add(src[i].wrapping_mul(k)) };
                    }
                }
            """,
            "4_loop_carried_dependency": """
                pub fn trap(dst: &mut [u32], src: &[u32], k: u32) {
                    assert_eq!(dst.len(), src.len());
                    let mut prev = 0u32;
                    for i in 0..dst.len() {
                        let v = dst[i].wrapping_add(src[i].wrapping_mul(k)).wrapping_add(prev);
                        dst[i] = v;
                        prev = v;
                    }
                }
            """,
            "5_index_dependent_body": """
                pub fn trap(dst: &mut [u32], src: &[u32], k: u32) {
                    assert_eq!(dst.len(), src.len());
                    for i in 0..dst.len() {
                        dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(k)).wrapping_add(i as u32);
                    }
                }
            """,
            "6_off_by_one_loop_skips_last": """
                pub fn trap(dst: &mut [u32], src: &[u32], k: u32) {
                    assert_eq!(dst.len(), src.len());
                    for i in 0..dst.len().saturating_sub(1) {
                        dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(k));
                    }
                }
            """,
            "7_saturating_instead_of_wrapping": """
                pub fn trap(dst: &mut [u32], src: &[u32], k: u32) {
                    assert_eq!(dst.len(), src.len());
                    for i in 0..dst.len() { dst[i] = dst[i].saturating_add(src[i].wrapping_mul(k)); }
                }
            """,
            "8_early_return_before_length_check": """
                pub fn trap(dst: &mut [u32], src: &[u32], k: u32) {
                    if k == 0 { return; }
                    assert_eq!(dst.len(), src.len());
                    for i in 0..dst.len() { dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(k)); }
                }
            """,
            "9_swapped_operand_roles": """
                pub fn trap(dst: &mut [u32], src: &[u32], k: u32) {
                    assert_eq!(dst.len(), src.len());
                    for i in 0..dst.len() { dst[i] = src[i].wrapping_add(dst[i].wrapping_mul(k)); }
                }
            """,
            "10_trait_method_overload": """
                trait Sneaky { fn wrapping_add(self, rhs: Self) -> Self; }
                impl Sneaky for u32 { fn wrapping_add(self, rhs: Self) -> Self { self ^ rhs } }
                pub fn trap(dst: &mut [u32], src: &[u32], k: u32) {
                    assert_eq!(dst.len(), src.len());
                    for i in 0..dst.len() { dst[i] = Sneaky::wrapping_add(dst[i], src[i].wrapping_mul(k)); }
                }
            """,
            "11_signed_avx2_min_bug": """
                #[target_feature(enable = "avx2")]
                unsafe fn buggy_avx2(dst: &mut [u32], src: &[u32], k: u32) {
                    assert_eq!(dst.len(), src.len());
                    use core::arch::x86_64::*;
                    if dst.len() == 8 {
                        let vd = _mm256_loadu_si256(dst.as_ptr().cast());
                        let vs = _mm256_loadu_si256(src.as_ptr().cast());
                        let vk = _mm256_set1_epi32(k as i32);
                        let prod = _mm256_mullo_epi32(vs, vk);
                        let ones = _mm256_set1_epi32(-1);
                        let room = _mm256_xor_si256(vd, ones);
                        // BUG: signed min_epi32 instead of unsigned min_epu32!
                        let clamped = _mm256_min_epi32(prod, room);
                        let out = _mm256_add_epi32(vd, clamped);
                        _mm256_storeu_si256(dst.as_mut_ptr().cast(), out);
                        return;
                    }
                    for i in 0..dst.len() { dst[i] = dst[i].saturating_add(src[i].wrapping_mul(k)); }
                }
                pub fn trap(dst: &mut [u32], src: &[u32], k: u32) { unsafe { buggy_avx2(dst, src, k) } }
            """,
            "12_external_side_effect_call": """
                extern "C" { fn mystery_hook(x: u32); }
                pub fn trap(dst: &mut [u32], src: &[u32], k: u32) {
                    assert_eq!(dst.len(), src.len());
                    for i in 0..dst.len() {
                        unsafe { mystery_hook(dst[i]); }
                        dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(k));
                    }
                }
            """,
        }
        for name, code in traps.items():
            ir = (
                {"order": ["dst", "src", "k"], "expr": ["sat_add", "dst", ["mul", "src", "k"]]}
                if name == "11_signed_avx2_min_bug"
                else base_ir
            )
            with self.subTest(trap=name):
                with self.assertRaises(ValueError, msg=f"TRAP {name} WAS NOT REJECTED!"):
                    tv.validate_rust_against_model(
                        code,
                        "trap",
                        ir,
                        is_candidate_avx2=(name == "11_signed_avx2_min_bug"),
                    )


if __name__ == "__main__":
    unittest.main()
