"""Comprehensive test suite for Iter 15 Track 3 (`tools/pare_x86_pixel_math/`).

Covers:
  * Family A: General multi-channel fixed-point affine pixel transforms (planar & interleaved)
  * Family B: 4-channel swizzle, alpha premultiply (`exact_div255` & `shift8`), scanline filters
  * Family C: 8x8 separable 2D & 8-point 1D fixed-point linear transforms
  * Direct Anthropic `x86-model/x86/antt` certification (`axioms: none`, `0` holes, `cert_dir=None`)
  * Hardened dual-solver (`Bitwuzla` + `Z3`) decoded machine-code verification
  * Strict `PROT_NONE` guard-page native execution tests across ALL edge lengths (incl. 3B RGB!)
  * End-to-End Rust -> LLVM-23 IR -> `ir_rewrite` -> `pare-llvm compile-ll --verify` ->
    `proof.embed()` -> ELF link -> `proof.linked()` -> native execution (incl. alias `dst=src+1`!)
  * 20 Fable-grade adversarial traps (EVERY ONE MUST BE REJECTED!)
"""

from __future__ import annotations

import ctypes
import json
import mmap
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from pare_x86_pixel_math import (
    AffinePixelSpec,
    AlphaPremulSpec,
    LinearTransform8Spec,
    ScanlineFilterSpec,
    Swizzle4Spec,
    eval_affine_pixel_ref,
    eval_alpha_premul_ref,
    eval_linear_transform_8_ref,
    eval_scanline_filter_ref,
    eval_swizzle4_ref,
    synth_pixel_kernel,
)
from pare_x86_pixel_math import antt_cert, ir_rewrite, proof, smt_verify
from pare_x86_pixel_math.synth import _mk_kernel

PARE_LLVM = REPO_ROOT / "target" / "release" / "pare-llvm"
PAGE_SIZE = mmap.PAGESIZE


# ===========================================================================
# Native Execution & PROT_NONE Guard-Page Helpers
# ===========================================================================

_LIBC = ctypes.CDLL("libc.so.6")
_LIBC.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_LIBC.mmap.restype = ctypes.c_void_p
_LIBC.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_LIBC.munmap.restype = ctypes.c_int
_LIBC.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_LIBC.mprotect.restype = ctypes.c_int

_PROT_NONE = 0
_PROT_READ = 1
_PROT_WRITE = 2
_PROT_EXEC = 4
_MAP_PRIVATE = 0x02
_MAP_ANON = 0x20


class _GuardBuf:
    """2-page mapping with page 1 RW and page 2 `PROT_NONE`, placing `size` bytes flush at end of page 1."""

    def __init__(self, size: int, init: bytes = b"") -> None:
        self.size = size
        self.npages = max(1, (size + PAGE_SIZE - 1) // PAGE_SIZE)
        self.total = (self.npages + 1) * PAGE_SIZE
        raw = _LIBC.mmap(None, self.total, _PROT_READ | _PROT_WRITE, _MAP_PRIVATE | _MAP_ANON, -1, 0)
        assert raw and raw != ctypes.c_void_p(-1).value, "mmap failed"
        self.base = raw
        guard_addr = self.base + self.npages * PAGE_SIZE
        rc = _LIBC.mprotect(guard_addr, PAGE_SIZE, _PROT_NONE)
        assert rc == 0, "mprotect PROT_NONE failed"
        self.ptr = guard_addr - size
        if init:
            assert len(init) == size
            ctypes.memmove(self.ptr, init, size)

    def read(self) -> bytes:
        if self.size == 0:
            return b""
        return ctypes.string_at(self.ptr, self.size)

    def close(self) -> None:
        if self.base:
            _LIBC.munmap(self.base, self.total)
            self.base = 0

    def __enter__(self) -> "_GuardBuf":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def _make_callable(code: bytes, argtypes):
    buf = mmap.mmap(-1, max(PAGE_SIZE, len(code)), prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
    buf.write(code)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    fn = ctypes.CFUNCTYPE(None, *argtypes)(addr)
    fn._buf = buf
    return fn


def _rust_env() -> dict:
    env = dict(os.environ)
    env["PATH"] = "/home/micah/envs/simd-bridge/bin:/home/micah/.cargo/bin:/usr/local/bin:/usr/bin:/bin"
    env["RUSTUP_TOOLCHAIN"] = "nightly-2026-08-15"
    return env


# ===========================================================================
# Test Suite
# ===========================================================================


class TestPixelMathAnTT(unittest.TestCase):
    """Direct Anthropic x86-model/x86/antt certification (`axioms: none`, `0` holes, `cert_dir=None`)."""

    def test_01_committed_seal_integrity(self) -> None:
        cert_path = antt_cert.DEFAULT_CERT_DIR / f"{proof.MASTER_CERT_STEM}.antt_cert.json"
        self.assertTrue(cert_path.exists(), f"missing committed seal {cert_path}")
        raw = cert_path.read_bytes()
        self.assertEqual(proof.digest(raw), proof.MASTER_CERT_SEAL)
        payload = json.loads(raw)
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["axioms"], "none")
        self.assertEqual(payload["declarations_admitted"], 69)
        self.assertEqual(len(payload["statement_hashes"]), len(antt_cert.SHOW_SYMBOLS))

    def test_02_live_antt_and_antt_core_replay_no_dirty_seals(self) -> None:
        spec = AffinePixelSpec(
            3, 3, True,
            ((298, 0, 409), (298, -100, -208), (298, 516, 0)),
            (-56992, 34784, -70688),
            (8, 8, 8),
        )
        k = synth_pixel_kernel(spec)
        # cert_dir=None guarantees unit tests NEVER dirty committed seals!
        res = antt_cert.certify_pixel_kernel(k, cert_dir=None)
        self.assertTrue(res.passed)
        self.assertEqual(res.axioms, "none")
        self.assertEqual(res.declarations_admitted, 69)
        self.assertEqual(len(res.statement_hashes), len(antt_cert.SHOW_SYMBOLS))
        self.assertIsNone(res.cert_json_path)

    def test_03_strict_verdict_parser_rejects_axioms_and_truncation(self) -> None:
        # Audit S1/S2 traps
        with self.assertRaises(RuntimeError):
            antt_cert._parse_strict_antt_verdict(
                "Avx2Pixel",
                "PixelMathCert/Avx2Pixel.antt: 10 declaration(s) admitted, 0 rejected, 0 with holes; stopped before the end of the file\n",
            )
        with self.assertRaises(RuntimeError):
            antt_cert._parse_strict_antt_verdict(
                "Avx2Pixel",
                "PixelMathCert/Avx2Pixel.antt: 10 declaration(s) admitted, 0 rejected, 0 with holes\nantt-project.json: AxiomNotAccepted\n",
            )


class TestPixelMathHardenedSMT(unittest.TestCase):
    """Hardened dual-solver Bitwuzla + Z3 verification over decoded iced-x86 bytes."""

    def test_01_universal_identities(self) -> None:
        r1 = smt_verify.verify_div255_exact_identity()
        self.assertTrue(r1.verified, r1)
        r2 = smt_verify.verify_vpack_clamp_u8_identity()
        self.assertTrue(r2.verified, r2)

    def test_02_family_a_affine_all_variants(self) -> None:
        # Non-standard arbitrary coefficients + standard YCbCr + grayscale + studio clamp [16, 235]
        specs = [
            AffinePixelSpec(3, 3, True, ((298, 0, 409), (298, -100, -208), (298, 516, 0)), (-56992, 34784, -70688), (8, 8, 8)),
            AffinePixelSpec(3, 4, True, ((298, 0, 409), (298, -100, -208), (298, 516, 0), (0, 0, 0)), (-56992, 34784, -70688, 255), (8, 8, 8, 0)),
            AffinePixelSpec(3, 1, False, ((77, 150, 29),), (128,), (8,)),
            AffinePixelSpec(3, 3, False, ((19, -7, 31), (-11, 43, 5), (23, 13, -17)), (512, -120, 64), (5, 5, 5), clamp_lo=16, clamp_hi=235),
            AffinePixelSpec(4, 1, False, ((54, 183, 19, 0),), (128,), (8,)),
            AffinePixelSpec(1, 1, True, ((-1,),), (255,), (0,)),
        ]
        for sp in specs:
            k = synth_pixel_kernel(sp)
            inplace = (sp.c_in == 1 and sp.c_out == 1)
            r = smt_verify.verify_pixel_kernel(k, sp, lengths=(0, 1, 7, 8, 9, 15, 16, 17), check_inplace=inplace)
            self.assertTrue(r.verified, f"{sp}: {r}")

    def test_03_family_b_swizzle_premul_scanline(self) -> None:
        for sp, inplace, lens in [
            (Swizzle4Spec((2, 1, 0, 3)), True, (0, 1, 7, 8, 9, 15, 16, 17)),
            (Swizzle4Spec((1, 2, 3, 0)), True, (0, 1, 7, 8, 9)),
            (Swizzle4Spec((0, 1, 2, -1), (0, 0, 0, 255)), True, (0, 1, 7, 8, 9)),
            (AlphaPremulSpec(3, "exact_div255"), True, (0, 1, 7, 8, 9, 15, 16, 17)),
            (AlphaPremulSpec(0, "shift8", bias=255), True, (0, 1, 7, 8, 9)),
            (ScanlineFilterSpec("sub_wrap"), False, (0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33)),
            (ScanlineFilterSpec("add_wrap"), False, (0, 1, 7, 8, 9, 31, 32, 33)),
            (ScanlineFilterSpec("avg_floor_sub"), False, (0, 1, 7, 8, 9, 31, 32, 33)),
            (ScanlineFilterSpec("avg_floor_add"), False, (0, 1, 31, 32, 33)),
            (ScanlineFilterSpec("fir2", coeff0=3, coeff1=1, bias=2, shift=2, step=1, wrap_u8=False), False, (0, 1, 7, 8, 9, 16, 17)),
            (ScanlineFilterSpec("fir2", coeff0=1, coeff1=-1, bias=0, shift=0, step=4, wrap_u8=True), False, (0, 1, 7, 8, 9)),
        ]:
            k = synth_pixel_kernel(sp)
            r = smt_verify.verify_pixel_kernel(k, sp, lengths=lens, check_inplace=inplace)
            self.assertTrue(r.verified, f"{sp}: {r}")

    def test_04_family_c_8x8_and_1d_8_linear_transforms(self) -> None:
        hadamard8 = (
            (1, 1, 1, 1, 1, 1, 1, 1),
            (1, -1, 1, -1, 1, -1, 1, -1),
            (1, 1, -1, -1, 1, 1, -1, -1),
            (1, -1, -1, 1, 1, -1, -1, 1),
            (1, 1, 1, 1, -1, -1, -1, -1),
            (1, -1, 1, -1, -1, 1, -1, 1),
            (1, 1, -1, -1, -1, -1, 1, 1),
            (1, -1, -1, 1, -1, 1, 1, -1),
        )
        rng = random.Random(1234)
        arb8 = tuple(tuple(rng.randint(-300, 300) for _ in range(8)) for _ in range(8))
        for sp in [
            LinearTransform8Spec(hadamard8, row_shift=2, col_bias=(128,) * 8, col_shift=2, separable_2d=True, in_bits=16, out_bits=8),
            LinearTransform8Spec(arb8, row_bias=(1024,) * 8, row_shift=11, col_bias=(131072,) * 8, col_shift=11, separable_2d=True, in_bits=16, out_bits=8),
            LinearTransform8Spec(arb8, row_shift=8, col_shift=8, separable_2d=True, in_bits=32, out_bits=16, clamp_out=False),
            LinearTransform8Spec(arb8, row_bias=(512,) * 8, row_shift=10, separable_2d=False, in_bits=16, out_bits=16, clamp_out=True),
        ]:
            k = synth_pixel_kernel(sp)
            r = smt_verify.verify_pixel_kernel(k, sp, lengths=(0, 1, 2))
            self.assertTrue(r.verified, f"{sp}: {r}")


class TestGuardPagePROTNONE(unittest.TestCase):
    """Strict PROT_NONE guard-page tests: ZERO 1-byte over-read or over-write at every edge length."""

    def test_01_rgb_3byte_and_planar_guard_pages(self) -> None:
        rng = random.Random(99)
        edge_lens = (0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33)

        # Planar YCbCr -> 3-byte RGB (exact 24-byte vector stores, 3-byte tails!)
        sp_p3 = AffinePixelSpec(
            3, 3, True,
            ((298, 0, 409), (298, -100, -208), (298, 516, 0)),
            (-56992, 34784, -70688), (8, 8, 8),
        )
        k_p3 = synth_pixel_kernel(sp_p3)
        fn_p3 = _make_callable(k_p3.code_bytes, [ctypes.c_void_p] * 4 + [ctypes.c_size_t])
        for n in edge_lens:
            ins = [bytes(rng.getrandbits(8) for _ in range(n)) for _ in range(3)]
            ref = eval_affine_pixel_ref(sp_p3, ins, n)
            with _GuardBuf(n * 3) as dst, _GuardBuf(n, ins[0]) as b0, _GuardBuf(n, ins[1]) as b1, _GuardBuf(n, ins[2]) as b2:
                fn_p3(dst.ptr, b0.ptr, b1.ptr, b2.ptr, n)
                self.assertEqual(dst.read(), ref, f"planar 3->3 mismatch at n={n}")

        # Interleaved 3-byte RGB -> 1-byte Grayscale (exact 24-byte vector loads!)
        sp_i3 = AffinePixelSpec(3, 1, False, ((77, 150, 29),), (128,), (8,))
        k_i3 = synth_pixel_kernel(sp_i3)
        fn_i3 = _make_callable(k_i3.code_bytes, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t])
        for n in edge_lens:
            src_b = bytes(rng.getrandbits(8) for _ in range(n * 3))
            ref = eval_affine_pixel_ref(sp_i3, [src_b], n)
            with _GuardBuf(n) as dst, _GuardBuf(n * 3, src_b) as src:
                fn_i3(dst.ptr, src.ptr, n)
                self.assertEqual(dst.read(), ref, f"interleaved 3->1 mismatch at n={n}")

    def test_02_family_b_and_c_guard_pages(self) -> None:
        rng = random.Random(101)
        edge_lens = (0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33)

        # Swizzle4 & AlphaPremul (out-of-place and in-place flush against PROT_NONE!)
        for sp, ref_fn in (
            (Swizzle4Spec((2, 1, 0, 3)), eval_swizzle4_ref),
            (AlphaPremulSpec(3, "exact_div255"), eval_alpha_premul_ref),
        ):
            k = synth_pixel_kernel(sp)
            fn = _make_callable(k.code_bytes, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t])
            for n in edge_lens:
                src_b = bytes(rng.getrandbits(8) for _ in range(n * 4))
                ref = ref_fn(sp, src_b, n)
                with _GuardBuf(n * 4) as dst, _GuardBuf(n * 4, src_b) as src:
                    fn(dst.ptr, src.ptr, n)
                    self.assertEqual(dst.read(), ref)
                    fn(src.ptr, src.ptr, n)
                    self.assertEqual(src.read(), ref)

        # FIR2 (reads exact n + step bytes!)
        sp_fir = ScanlineFilterSpec("fir2", coeff0=3, coeff1=1, bias=2, shift=2, step=3, wrap_u8=False)
        k_fir = synth_pixel_kernel(sp_fir)
        fn_fir = _make_callable(k_fir.code_bytes, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t])
        for n in edge_lens:
            src_b = bytes(rng.getrandbits(8) for _ in range(n + 3))
            ref = eval_scanline_filter_ref(sp_fir, [src_b], n)
            with _GuardBuf(n) as dst, _GuardBuf(n + 3, src_b) as src:
                fn_fir(dst.ptr, src.ptr, n)
                self.assertEqual(dst.read(), ref)

        # Family C: 8x8 2D transform flush against PROT_NONE
        arb8 = tuple(tuple(rng.randint(-200, 200) for _ in range(8)) for _ in range(8))
        sp_c = LinearTransform8Spec(arb8, row_shift=8, col_bias=(128,) * 8, col_shift=8, separable_2d=True, in_bits=16, out_bits=8)
        k_c = synth_pixel_kernel(sp_c)
        fn_c = _make_callable(k_c.code_bytes, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t])
        for nb in (0, 1, 2, 5):
            vals = [rng.randint(-500, 500) for _ in range(nb * 64)]
            in_b = struct.pack(f"<{len(vals)}h", *vals) if vals else b""
            ref_b = bytes(eval_linear_transform_8_ref(sp_c, vals, nb))
            with _GuardBuf(nb * 64) as dst, _GuardBuf(nb * 128, in_b) as src:
                fn_c(dst.ptr, src.ptr, nb)
                self.assertEqual(dst.read(), ref_b)


class TestEndToEndRustToELF(unittest.TestCase):
    """Full Rust -> LLVM-23 IR -> ir_rewrite -> pare-llvm --verify -> embed -> link -> proof.linked() -> run!"""

    def test_e2e_rust_kernels_certified_linked_and_alias_safe(self) -> None:
        rust_src = r"""
#[inline(never)]
#[no_mangle]
pub unsafe extern "C" fn rust_ycbcr_to_rgb(
    dst: *mut u8, y: *const u8, cb: *const u8, cr: *const u8, n: usize
) {
    let mut i = 0usize;
    while i < n {
        let yv = *y.add(i) as i32;
        let ub = *cb.add(i) as i32;
        let vr = *cr.add(i) as i32;
        let r = ((298 * yv + 409 * vr - 56992) >> 8).clamp(0, 255) as u8;
        let g = ((298 * yv - 100 * ub - 208 * vr + 34784) >> 8).clamp(0, 255) as u8;
        let b = ((298 * yv + 516 * ub - 70688) >> 8).clamp(0, 255) as u8;
        *dst.add(3 * i) = r;
        *dst.add(3 * i + 1) = g;
        *dst.add(3 * i + 2) = b;
        i += 1;
    }
}

#[inline(never)]
#[no_mangle]
pub unsafe extern "C" fn rust_rgb_to_gray(dst: *mut u8, src: *const u8, n: usize) {
    let mut i = 0usize;
    while i < n {
        let r = *src.add(3 * i) as i32;
        let g = *src.add(3 * i + 1) as i32;
        let b = *src.add(3 * i + 2) as i32;
        *dst.add(i) = ((77 * r + 150 * g + 29 * b + 128) >> 8).clamp(0, 255) as u8;
        i += 1;
    }
}

#[inline(never)]
#[no_mangle]
pub unsafe extern "C" fn rust_rgba_to_bgra(dst: *mut u8, src: *const u8, n: usize) {
    let mut i = 0usize;
    while i < n {
        let r = *src.add(4 * i);
        let g = *src.add(4 * i + 1);
        let b = *src.add(4 * i + 2);
        let a = *src.add(4 * i + 3);
        *dst.add(4 * i) = b;
        *dst.add(4 * i + 1) = g;
        *dst.add(4 * i + 2) = r;
        *dst.add(4 * i + 3) = a;
        i += 1;
    }
}

#[inline(never)]
#[no_mangle]
pub unsafe extern "C" fn rust_alpha_premul_div255(dst: *mut u8, src: *const u8, n: usize) {
    let mut i = 0usize;
    while i < n {
        let r = *src.add(4 * i) as u16;
        let g = *src.add(4 * i + 1) as u16;
        let b = *src.add(4 * i + 2) as u16;
        let a = *src.add(4 * i + 3) as u16;
        let tr = r * a + 128;
        let tg = g * a + 128;
        let tb = b * a + 128;
        *dst.add(4 * i) = ((tr + (tr >> 8)) >> 8) as u8;
        *dst.add(4 * i + 1) = ((tg + (tg >> 8)) >> 8) as u8;
        *dst.add(4 * i + 2) = ((tb + (tb >> 8)) >> 8) as u8;
        *dst.add(4 * i + 3) = a as u8;
        i += 1;
    }
}

#[inline(never)]
#[no_mangle]
pub unsafe extern "C" fn rust_png_avg_sub(
    dst: *mut u8, cur: *const u8, left: *const u8, up: *const u8, n: usize
) {
    let mut i = 0usize;
    while i < n {
        let c = *cur.add(i);
        let l = *left.add(i) as u16;
        let u = *up.add(i) as u16;
        let avg = ((l + u) >> 1) as u8;
        *dst.add(i) = c.wrapping_sub(avg);
        i += 1;
    }
}
"""
        c_harness = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

extern void rust_ycbcr_to_rgb(uint8_t *dst, const uint8_t *y, const uint8_t *cb, const uint8_t *cr, size_t n);
extern void rust_rgb_to_gray(uint8_t *dst, const uint8_t *src, size_t n);
extern void rust_rgba_to_bgra(uint8_t *dst, const uint8_t *src, size_t n);
extern void rust_alpha_premul_div255(uint8_t *dst, const uint8_t *src, size_t n);
extern void rust_png_avg_sub(uint8_t *dst, const uint8_t *cur, const uint8_t *left, const uint8_t *up, size_t n);

static uint8_t clamp_u8(int32_t v) { return v < 0 ? 0 : (v > 255 ? 255 : (uint8_t)v); }

int main(void) {
    uint8_t y[80], cb[80], cr[80], rgb[240], ref[240], gray[80], rgba[320], rgba2[320], out[320];
    for (int i = 0; i < 80; i++) {
        y[i] = (uint8_t)(i * 17 + 13);
        cb[i] = (uint8_t)(i * 31 + 5);
        cr[i] = (uint8_t)(i * 47 + 99);
    }
    for (int i = 0; i < 320; i++) rgba[i] = (uint8_t)(i * 29 + 7);

    size_t lens[] = {0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65};
    for (size_t li = 0; li < sizeof(lens)/sizeof(lens[0]); li++) {
        size_t n = lens[li];
        rust_ycbcr_to_rgb(rgb, y, cb, cr, n);
        for (size_t i = 0; i < n; i++) {
            int32_t yv = y[i], ub = cb[i], vr = cr[i];
            ref[3*i]   = clamp_u8((298*yv + 409*vr - 56992) >> 8);
            ref[3*i+1] = clamp_u8((298*yv - 100*ub - 208*vr + 34784) >> 8);
            ref[3*i+2] = clamp_u8((298*yv + 516*ub - 70688) >> 8);
        }
        if (n && memcmp(rgb, ref, 3*n) != 0) { fprintf(stderr, "ycbcr fail n=%zu\n", n); return 1; }

        rust_rgb_to_gray(gray, rgb, n);
        for (size_t i = 0; i < n; i++) {
            uint8_t e = clamp_u8((77*(int32_t)rgb[3*i] + 150*(int32_t)rgb[3*i+1] + 29*(int32_t)rgb[3*i+2] + 128) >> 8);
            if (gray[i] != e) { fprintf(stderr, "gray fail n=%zu\n", n); return 2; }
        }

        rust_rgba_to_bgra(out, rgba, n);
        for (size_t i = 0; i < n; i++) {
            if (out[4*i] != rgba[4*i+2] || out[4*i+1] != rgba[4*i+1] ||
                out[4*i+2] != rgba[4*i] || out[4*i+3] != rgba[4*i+3]) {
                fprintf(stderr, "swizzle fail n=%zu\n", n); return 3;
            }
        }

        rust_alpha_premul_div255(out, rgba, n);
        for (size_t i = 0; i < n; i++) {
            uint16_t a = rgba[4*i+3];
            for (int c = 0; c < 3; c++) {
                uint16_t t = (uint16_t)rgba[4*i+c] * a + 128;
                uint8_t e = (uint8_t)((t + (t >> 8)) >> 8);
                if (out[4*i+c] != e) { fprintf(stderr, "premul fail n=%zu\n", n); return 4; }
            }
            if (out[4*i+3] != a) { fprintf(stderr, "premul alpha fail\n"); return 5; }
        }

        rust_png_avg_sub(out, y, cb, cr, n);
        for (size_t i = 0; i < n; i++) {
            uint8_t e = (uint8_t)(y[i] - (uint8_t)(((uint16_t)cb[i] + (uint16_t)cr[i]) >> 1));
            if (out[i] != e) { fprintf(stderr, "png avg fail n=%zu\n", n); return 6; }
        }
    }

    /* TRAP 14 (Audit M4): Aliased overlapping buffer dst = src + 1 MUST fall back to scalar sequential semantics! */
    memcpy(rgba2, rgba, 160);
    uint8_t seq[160];
    memcpy(seq, rgba, 160);
    for (size_t i = 0; i < 32; i++) {
        uint8_t r = seq[4*i], g = seq[4*i+1], b = seq[4*i+2], a = seq[4*i+3];
        seq[1 + 4*i] = b; seq[1 + 4*i + 1] = g; seq[1 + 4*i + 2] = r; seq[1 + 4*i + 3] = a;
    }
    rust_rgba_to_bgra(rgba2 + 1, rgba2, 32);
    if (memcmp(rgba2, seq, 160) != 0) {
        fprintf(stderr, "ALIAS OVERLAP M4 TRAP FAILED!\n");
        return 7;
    }

    printf("E2E_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            old_cache = os.environ.get("PARE_CACHE")
            os.environ["PARE_CACHE"] = str(tdp / "cache")
            try:
                rs = tdp / "kernels.rs"
                ll_orig = tdp / "kernels.ll"
                ll_rew = tdp / "kernels_rew.ll"
                obj_rust = tdp / "kernels.o"
                obj_pm = tdp / "pm_leaves.o"
                c_path = tdp / "harness.c"
                elf_path = tdp / "test_elf"
                rs.write_text(rust_src)
                c_path.write_text(c_harness)

                # Compile Rust -> LLVM-23 IR (no auto-vec so we get clean scalar loops to test lifting)
                subprocess.run(
                    [
                        "rustc", "--crate-type=lib", "--emit=llvm-ir",
                        "-C", "opt-level=3", "-C", "target-cpu=native",
                        "-C", "llvm-args=-vectorize-loops=false",
                        "-C", "llvm-args=-vectorize-slp=false",
                        "-o", str(ll_orig), str(rs),
                    ],
                    env=_rust_env(), check=True,
                )

                orig_ir = ll_orig.read_text()
                rew_ir, sites, kernels, _rej = ir_rewrite.rewrite(orig_ir, certify_kernels=True)
                matched_fns = {s["function"] for s in sites}
                for expected_fn in (
                    "rust_ycbcr_to_rgb",
                    "rust_rgb_to_gray",
                    "rust_rgba_to_bgra",
                    "rust_alpha_premul_div255",
                    "rust_png_avg_sub",
                ):
                    self.assertIn(expected_fn, matched_fns, f"missed {expected_fn}; got {matched_fns}")

                ll_rew.write_text(rew_ir)
                subprocess.run(
                    [str(PARE_LLVM), "compile-ll", str(ll_rew), "-o", str(obj_rust), "--verify"],
                    env=_rust_env(), check=True,
                )
                proof.embed(kernels, obj_pm)
                subprocess.run(
                    ["cc", "-O2", str(c_path), str(obj_rust), str(obj_pm), "-o", str(elf_path)],
                    check=True,
                )

                # Audit linked ELF binary via `proof.linked()`!
                audited = list(proof.linked(elf_path))
                self.assertEqual(len(audited), len(kernels))
                for entry in audited:
                    self.assertEqual(entry["proof"]["antt"]["axioms"], "none")
                    self.assertEqual(entry["proof"]["machine"], {"bitwuzla": "unsat", "z3": "unsat"})

                # Execute linked ELF binary (including aliased dst == src + 1 check!)
                run = subprocess.run([str(elf_path)], capture_output=True, text=True, check=True)
                self.assertIn("E2E_OK", run.stdout)
            finally:
                if old_cache is None:
                    os.environ.pop("PARE_CACHE", None)
                else:
                    os.environ["PARE_CACHE"] = old_cache


class TestAdversarialTraps(unittest.TestCase):
    """20 Fable-grade adversarial negative controls — EVERY SINGLE ONE MUST BE REJECTED!"""

    def _base_rgb_gray_ir(self, *, features: str = "+avx2,+avx,+sse4.2,+sse4.1,+ssse3,+sse3,+sse2",
                          triple: str = "x86_64-unknown-linux-gnu",
                          body_override: str = None) -> str:
        default_body = """entry:
  %cmp0 = icmp eq i64 %n, 0
  br i1 %cmp0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %off3 = mul i64 %i, 3
  %p0 = getelementptr inbounds i8, ptr %src, i64 %off3
  %p1 = getelementptr inbounds i8, ptr %p0, i64 1
  %p2 = getelementptr inbounds i8, ptr %p0, i64 2
  %r8 = load i8, ptr %p0, align 1
  %g8 = load i8, ptr %p1, align 1
  %b8 = load i8, ptr %p2, align 1
  %r = zext i8 %r8 to i32
  %g = zext i8 %g8 to i32
  %b = zext i8 %b8 to i32
  %mr = mul nsw i32 %r, 77
  %mg = mul nsw i32 %g, 150
  %mb = mul nsw i32 %b, 29
  %s1 = add nsw i32 %mr, %mg
  %s2 = add nsw i32 %s1, %mb
  %s3 = add nsw i32 %s2, 128
  %sh = ashr i32 %s3, 8
  %c1 = tail call i32 @llvm.smax.i32(i32 %sh, i32 0)
  %c2 = tail call i32 @llvm.umin.i32(i32 %c1, i32 255)
  %out8 = trunc i32 %c2 to i8
  %pd = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %out8, ptr %pd, align 1
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
"""
        return (
            f'target triple = "{triple}"\n'
            f'define void @test_fn(ptr %dst, ptr %src, i64 %n) #0 {{\n'
            + (body_override or default_body)
            + '}\n'
            + f'attributes #0 = {{ "target-features"="{features}" }}\n'
        )

    def test_trap_01_off_by_one_rounding_bias(self) -> None:
        sp = AffinePixelSpec(3, 1, False, ((77, 150, 29),), (128,), (8,))
        sp_wrong = AffinePixelSpec(3, 1, False, ((77, 150, 29),), (129,), (8,))
        k_wrong = synth_pixel_kernel(sp_wrong)
        r = smt_verify.verify_pixel_kernel(k_wrong, sp, lengths=(1, 8))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_trap_02_wrong_shift(self) -> None:
        sp = AffinePixelSpec(3, 1, False, ((77, 150, 29),), (128,), (8,))
        sp_wrong = AffinePixelSpec(3, 1, False, ((77, 150, 29),), (128,), (7,))
        k_wrong = synth_pixel_kernel(sp_wrong)
        r = smt_verify.verify_pixel_kernel(k_wrong, sp, lengths=(1, 8))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_trap_03_missing_clamp_wrapping_u8(self) -> None:
        sp_clamp = AffinePixelSpec(3, 3, True, ((298, 0, 409), (298, -100, -208), (298, 516, 0)), (-56992, 34784, -70688), (8, 8, 8), wrap_u8=False)
        sp_wrap = AffinePixelSpec(3, 3, True, ((298, 0, 409), (298, -100, -208), (298, 516, 0)), (-56992, 34784, -70688), (8, 8, 8), wrap_u8=True)
        k_wrap = synth_pixel_kernel(sp_wrap)
        r = smt_verify.verify_pixel_kernel(k_wrap, sp_clamp, lengths=(1, 8))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_trap_04_unsigned_lshr_vs_arithmetic_ashr(self) -> None:
        # IR uses `lshr` on a potentially negative affine value -> MUST be rejected (NOT rewritten as ashr!)
        ir_bad = self._base_rgb_gray_ir(body_override="""entry:
  %cmp0 = icmp eq i64 %n, 0
  br i1 %cmp0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %off3 = mul i64 %i, 3
  %p0 = getelementptr inbounds i8, ptr %src, i64 %off3
  %p1 = getelementptr inbounds i8, ptr %p0, i64 1
  %p2 = getelementptr inbounds i8, ptr %p0, i64 2
  %r8 = load i8, ptr %p0, align 1
  %g8 = load i8, ptr %p1, align 1
  %b8 = load i8, ptr %p2, align 1
  %r = zext i8 %r8 to i32
  %g = zext i8 %g8 to i32
  %b = zext i8 %b8 to i32
  %mr = mul nsw i32 %r, 298
  %mb = mul nsw i32 %b, 409
  %s1 = add nsw i32 %mr, %mb
  %s2 = add nsw i32 %s1, -56992
  %sh = lshr i32 %s2, 8
  %c1 = tail call i32 @llvm.smax.i32(i32 %sh, i32 0)
  %c2 = tail call i32 @llvm.umin.i32(i32 %c1, i32 255)
  %out8 = trunc i32 %c2 to i8
  %pd = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %out8, ptr %pd, align 1
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
""")
        _new, sites, _k, _rej = ir_rewrite.rewrite(ir_bad)
        self.assertEqual(sites, [], "lshr on negative affine expression must be rejected!")
        # Also test machine code using vpsrld instead of vpsrad on negative affine spec!
        sp = AffinePixelSpec(3, 3, True, ((298, 0, 409), (298, -100, -208), (298, 516, 0)), (-56992, 34784, -70688), (8, 8, 8))
        k = synth_pixel_kernel(sp)
        k_lshr = _mk_kernel(k.family, "bad_lshr", ("avx2",), 8, k.asm_source.replace("vpsrad", "vpsrld"), "")
        r = smt_verify.verify_pixel_kernel(k_lshr, sp, lengths=(8,))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_trap_05_wrong_gep_stride_audit_m1(self) -> None:
        # Stride-2 output `[2 x i8]` storing only byte 0 -> M1 trap MUST be rejected!
        ir_m1 = self._base_rgb_gray_ir(body_override="""entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %p0 = getelementptr inbounds [2 x i8], ptr %src, i64 %i
  %v0 = load i8, ptr %p0, align 1
  %v1 = sub i8 255, %v0
  %pd = getelementptr inbounds [2 x i8], ptr %dst, i64 %i
  store i8 %v1, ptr %pd, align 1
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
""")
        _new, sites, _k, _rej = ir_rewrite.rewrite(ir_m1)
        self.assertEqual(sites, [], "M1 stride-2 GEP trap must be rejected!")

    def test_trap_06_unrelated_counter_step2_audit_m2(self) -> None:
        # Secondary counter `j += 2` indexing arrays while trip counter is `i += 1` -> M2 trap MUST be rejected!
        ir_m2 = self._base_rgb_gray_ir(body_override="""entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %j = phi i64 [ 0, %entry ], [ %j.next, %loop ]
  %p0 = getelementptr inbounds i8, ptr %src, i64 %j
  %v0 = load i8, ptr %p0, align 1
  %v1 = sub i8 255, %v0
  %pd = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %v1, ptr %pd, align 1
  %i.next = add nuw i64 %i, 1
  %j.next = add nuw i64 %j, 2
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
""")
        _new, sites, _k, _rej = ir_rewrite.rewrite(ir_m2)
        self.assertEqual(sites, [], "M2 j+=2 counter mismatch must be rejected!")

    def test_trap_07_wrong_channel_permutation(self) -> None:
        sp = Swizzle4Spec((2, 1, 0, 3))
        k_wrong = synth_pixel_kernel(Swizzle4Spec((2, 0, 1, 3)))
        r = smt_verify.verify_pixel_kernel(k_wrong, sp, lengths=(1, 8))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_trap_08_one_byte_oob_read_rgb3(self) -> None:
        # Mutate 24-byte RGB load into 32-byte vmovdqu -> 8-byte OOB read at n=8!
        sp = AffinePixelSpec(3, 1, False, ((77, 150, 29),), (128,), (8,))
        k = synth_pixel_kernel(sp)
        bad_asm = k.asm_source.replace("vmovdqu xmm8, [rsi]", "vmovdqu ymm8, [rsi]")
        k_oob = _mk_kernel(k.family, "bad_oob_read", ("avx2",), 8, bad_asm, "")
        r = smt_verify.verify_pixel_kernel(k_oob, sp, lengths=(8,))
        self.assertFalse(r.verified)
        self.assertIn("OUT OF BOUNDS", r.bitwuzla_status)

    def test_trap_09_one_byte_oob_write_rgb3(self) -> None:
        # Mutate 24-byte RGB store into 32-byte vmovdqu -> 8-byte OOB write at n=8!
        sp = AffinePixelSpec(3, 3, True, ((298, 0, 409), (298, -100, -208), (298, 516, 0)), (-56992, 34784, -70688), (8, 8, 8))
        k = synth_pixel_kernel(sp)
        bad_asm = k.asm_source.replace("vmovq [rdi], xmm4", "vmovdqu [rdi], ymm4")
        k_oob = _mk_kernel(k.family, "bad_oob_write", ("avx2",), 8, bad_asm, "")
        r = smt_verify.verify_pixel_kernel(k_oob, sp, lengths=(8,))
        self.assertFalse(r.verified)
        self.assertIn("OUT OF BOUNDS", r.bitwuzla_status)

    def test_trap_10_vmovdqa_unaligned_audit_c4(self) -> None:
        sp = Swizzle4Spec((2, 1, 0, 3))
        k = synth_pixel_kernel(sp)
        k_al = _mk_kernel(k.family, "bad_vmovdqa", ("avx2",), 8, k.asm_source.replace("vmovdqu ymm0, [rsi]", "vmovdqa ymm0, [rsi]"), "")
        r = smt_verify.verify_pixel_kernel(k_al, sp, lengths=(8,))
        self.assertFalse(r.verified)
        self.assertIn("ALIGNMENT FAULT", r.bitwuzla_status)

    def test_trap_11_uninitialized_ymm_read_audit_c1(self) -> None:
        sp = Swizzle4Spec((2, 1, 0, 3))
        k = synth_pixel_kernel(sp)
        k_un = _mk_kernel(
            k.family, "bad_uninit_ymm", ("avx2",), 8,
            k.asm_source.replace("vpshufb ymm0, ymm0, ymm1", "vpxor ymm0, ymm0, ymm7\n    vpshufb ymm0, ymm0, ymm1"),
            "",
        )
        r = smt_verify.verify_pixel_kernel(k_un, sp, lengths=(8,))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_trap_12_uninitialized_gpr_read_audit_c1(self) -> None:
        sp = Swizzle4Spec((2, 1, 0, 3))
        k = synth_pixel_kernel(sp)
        # Drop `mov eax, ...` in tail -> reads uninitialized caller-saved RAX!
        k_un = _mk_kernel(
            k.family, "bad_uninit_gpr", ("avx2",), 8,
            k.asm_source.replace("movzx eax, byte ptr [rsi + 2]", "add eax, 0"),
            "",
        )
        r = smt_verify.verify_pixel_kernel(k_un, sp, lengths=(1,))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")

    def test_trap_13_missing_vzeroupper(self) -> None:
        sp = Swizzle4Spec((2, 1, 0, 3))
        k = synth_pixel_kernel(sp)
        k_vzu = _mk_kernel(k.family, "bad_vzu", ("avx2",), 8, k.asm_source.replace("    vzeroupper\n", ""), "")
        r = smt_verify.verify_pixel_kernel(k_vzu, sp, lengths=(8,))
        self.assertFalse(r.verified)
        self.assertIn("VZEROUPPER", r.bitwuzla_status)

    def test_trap_14_feature_gate_missing_avx2_and_transitive_disable_audit_m12(self) -> None:
        # Control: valid features MUST match
        ir_ok = self._base_rgb_gray_ir(features="+avx2,+avx,+sse4.2,+sse4.1,+ssse3,+sse3,+sse2")
        _, sites_ok, _, _ = ir_rewrite.rewrite(ir_ok)
        self.assertEqual(len(sites_ok), 1)
        # Missing +avx2
        ir_no = self._base_rgb_gray_ir(features="+avx,+sse4.2,+sse4.1,+ssse3,+sse3,+sse2")
        _, sites_no, _, _ = ir_rewrite.rewrite(ir_no)
        self.assertEqual(sites_no, [])
        # Audit M12: +avx2 present BUT -avx disables transitive prerequisite!
        ir_m12 = self._base_rgb_gray_ir(features="+avx2,-avx,+sse4.2,+sse4.1,+ssse3,+sse3,+sse2")
        _, sites_m12, _, _ = ir_rewrite.rewrite(ir_m12)
        self.assertEqual(sites_m12, [], "M12: +avx2 with -avx must NOT enable AVX2!")
        self.assertFalse(ir_rewrite.has_avx2_features("+avx2,-sse2"))

    def test_trap_15_non_x86_triple_rejected(self) -> None:
        ir_arm = self._base_rgb_gray_ir(triple="aarch64-unknown-linux-gnu")
        _, sites, _, _ = ir_rewrite.rewrite(ir_arm)
        self.assertEqual(sites, [])

    def test_trap_16_volatile_load_rejected(self) -> None:
        ir_vol = self._base_rgb_gray_ir().replace("load i8, ptr %p0", "load volatile i8, ptr %p0")
        _, sites, _, _ = ir_rewrite.rewrite(ir_vol)
        self.assertEqual(sites, [])

    def test_trap_17_partial_channel_overread_rejected(self) -> None:
        # Interleaved stride-4 reading ONLY byte 1 (not byte 0 and byte 3) -> MUST be rejected!
        ir_part = self._base_rgb_gray_ir(body_override="""entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %off4 = shl i64 %i, 2
  %p0 = getelementptr inbounds i8, ptr %src, i64 %off4
  %p1 = getelementptr inbounds i8, ptr %p0, i64 1
  %g8 = load i8, ptr %p1, align 1
  %pd = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %g8, ptr %pd, align 1
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
""")
        _, sites, _, _ = ir_rewrite.rewrite(ir_part)
        self.assertEqual(sites, [], "partial-channel stride-4 load must be rejected (zero over-read)!")

    def test_trap_18_exact_lea_index_scale_audit_s3l(self) -> None:
        # Mutate pointer bump in scalar tail to `lea rsi, [rsi + r9*4 + 4]` -> OOB read!
        sp = Swizzle4Spec((2, 1, 0, 3))
        k = synth_pixel_kernel(sp)
        bad_asm = k.asm_source.replace("add rsi, 4", "lea rsi, [rsi + r9*4 + 4]")
        k_lea = _mk_kernel(k.family, "bad_lea_s3l", ("avx2",), 8, bad_asm, "")
        r = smt_verify.verify_pixel_kernel(k_lea, sp, lengths=(2,))
        self.assertFalse(r.verified)
        self.assertIn("OUT OF BOUNDS", r.bitwuzla_status)

    def test_trap_19_tampered_proof_cache_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            old_cache = os.environ.get("PARE_CACHE")
            os.environ["PARE_CACHE"] = td
            try:
                sp = Swizzle4Spec((2, 1, 0, 3))
                proof.certify(sp)
                root = Path(td) / "pixel_math"
                cache_files = list(root.glob("*.json"))
                self.assertEqual(len(cache_files), 1)
                cache_files[0].write_text('{"tampered": true}')
                with self.assertRaises(ValueError):
                    proof.certify(sp)
            finally:
                if old_cache is None:
                    os.environ.pop("PARE_CACHE", None)
                else:
                    os.environ["PARE_CACHE"] = old_cache

    def test_trap_20_family_c_8x8_single_matrix_entry_flip(self) -> None:
        H = (
            (1, 1, 1, 1, 1, 1, 1, 1),
            (1, -1, 1, -1, 1, -1, 1, -1),
            (1, 1, -1, -1, 1, 1, -1, -1),
            (1, -1, -1, 1, 1, -1, -1, 1),
            (1, 1, 1, 1, -1, -1, -1, -1),
            (1, -1, 1, -1, -1, 1, -1, 1),
            (1, 1, -1, -1, -1, -1, 1, 1),
            (1, -1, -1, 1, -1, 1, 1, -1),
        )
        H_bad = list(list(r) for r in H)
        H_bad[7][7] = 1  # flipped single entry out of 64!
        sp_good = LinearTransform8Spec(H, row_shift=2, col_bias=(128,) * 8, col_shift=2, separable_2d=True, in_bits=16, out_bits=8)
        sp_bad = LinearTransform8Spec(tuple(tuple(r) for r in H_bad), row_shift=2, col_bias=(128,) * 8, col_shift=2, separable_2d=True, in_bits=16, out_bits=8)
        k_bad = synth_pixel_kernel(sp_bad)
        r = smt_verify.verify_pixel_kernel(k_bad, sp_good, lengths=(1,))
        self.assertFalse(r.verified)
        self.assertEqual(r.bitwuzla_status, "sat")
        self.assertEqual(r.z3_status, "sat")


class TestIter15SoundnessRegressions(unittest.TestCase):
    """Permanent regression tests for Iter 15 Fable red-team defects P1-P6 and 64B loop coverage."""

    _HDR = (
        'target triple = "x86_64-unknown-linux-gnu"\n'
    )
    _ATTR = (
        'attributes #0 = { nounwind "target-features"="+avx2,+avx,+sse4.2,+sse4.1,+ssse3,+sse3,+sse2" }\n'
    )

    def test_p1_store_before_load_disables_inplace_exemption(self) -> None:
        # Store to q+0 precedes load from p+0 -> MUST NOT emit `icmp eq` in-place exemption!
        ir_interleaved = self._HDR + """
define void @swap_rb_interleaved(ptr %dst, ptr %src, i64 %n) #0 {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %off = shl i64 %i, 2
  %p0 = getelementptr inbounds i8, ptr %src, i64 %off
  %p1 = getelementptr inbounds i8, ptr %p0, i64 1
  %p2 = getelementptr inbounds i8, ptr %p0, i64 2
  %p3 = getelementptr inbounds i8, ptr %p0, i64 3
  %q0 = getelementptr inbounds i8, ptr %dst, i64 %off
  %q1 = getelementptr inbounds i8, ptr %q0, i64 1
  %q2 = getelementptr inbounds i8, ptr %q0, i64 2
  %q3 = getelementptr inbounds i8, ptr %q0, i64 3
  %b = load i8, ptr %p2, align 1
  store i8 %b, ptr %q0, align 1
  %g = load i8, ptr %p1, align 1
  store i8 %g, ptr %q1, align 1
  %r = load i8, ptr %p0, align 1
  store i8 %r, ptr %q2, align 1
  %a = load i8, ptr %p3, align 1
  store i8 %a, ptr %q3, align 1
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
""" + self._ATTR
        rew, sites, _, _ = ir_rewrite.rewrite(ir_interleaved)
        self.assertEqual(len(sites), 1, "disjoint fast path should still be emitted")
        self.assertNotIn("_same0 = icmp eq i64", rew, "P1: store-before-load MUST NOT grant dst==src exemption!")

        # Control: all 4 loads strictly precede all 4 stores -> in-place exemption IS allowed.
        ir_clean = self._HDR + """
define void @swap_rb_clean(ptr %dst, ptr %src, i64 %n) #0 {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %off = shl i64 %i, 2
  %p0 = getelementptr inbounds i8, ptr %src, i64 %off
  %p1 = getelementptr inbounds i8, ptr %p0, i64 1
  %p2 = getelementptr inbounds i8, ptr %p0, i64 2
  %p3 = getelementptr inbounds i8, ptr %p0, i64 3
  %q0 = getelementptr inbounds i8, ptr %dst, i64 %off
  %q1 = getelementptr inbounds i8, ptr %q0, i64 1
  %q2 = getelementptr inbounds i8, ptr %q0, i64 2
  %q3 = getelementptr inbounds i8, ptr %q0, i64 3
  %r = load i8, ptr %p0, align 1
  %g = load i8, ptr %p1, align 1
  %b = load i8, ptr %p2, align 1
  %a = load i8, ptr %p3, align 1
  store i8 %b, ptr %q0, align 1
  store i8 %g, ptr %q1, align 1
  store i8 %r, ptr %q2, align 1
  store i8 %a, ptr %q3, align 1
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
""" + self._ATTR
        rew_clean, sites_clean, _, _ = ir_rewrite.rewrite(ir_clean)
        self.assertEqual(len(sites_clean), 1)
        self.assertIn("_same0 = icmp eq i64", rew_clean)

        # Same-SSA base pointer with load-after-store -> MUST be rejected outright!
        ir_same_ssa = ir_interleaved.replace("ptr %dst, ptr %src", "ptr %dst").replace("ptr %src", "ptr %dst")
        _, sites_same, _, _ = ir_rewrite.rewrite(ir_same_ssa)
        self.assertEqual(sites_same, [], "P1: same-SSA in-place loop with load after store must be rejected!")

        # Unrolled 2x add_wrap where lane 1 loads occur AFTER lane 0 store -> NO in-place exemption!
        ir_add_unroll = self._HDR + """
define void @add_unroll2(ptr %dst, ptr %a, ptr %b, i64 %n) #0 {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %a0p = getelementptr inbounds i8, ptr %a, i64 %i
  %b0p = getelementptr inbounds i8, ptr %b, i64 %i
  %d0p = getelementptr inbounds i8, ptr %dst, i64 %i
  %a0 = load i8, ptr %a0p, align 1
  %b0 = load i8, ptr %b0p, align 1
  %s0 = add i8 %a0, %b0
  store i8 %s0, ptr %d0p, align 1
  %i1 = or disjoint i64 %i, 1
  %a1p = getelementptr inbounds i8, ptr %a, i64 %i1
  %b1p = getelementptr inbounds i8, ptr %b, i64 %i1
  %d1p = getelementptr inbounds i8, ptr %dst, i64 %i1
  %a1 = load i8, ptr %a1p, align 1
  %b1 = load i8, ptr %b1p, align 1
  %s1 = add i8 %a1, %b1
  store i8 %s1, ptr %d1p, align 1
  %i.next = add nuw i64 %i, 2
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
""" + self._ATTR
        rew_au, sites_au, _, _ = ir_rewrite.rewrite(ir_add_unroll)
        self.assertEqual(len(sites_au), 1)
        self.assertNotIn("_same0 = icmp eq i64", rew_au, "P1 (add_wrap): load after store must not grant inplace!")

    def test_p2_nonzero_start_only_shifts_buffers_indexed_by_primary_counter(self) -> None:
        # %dst is walked by its own pointer PHI (starting at %dst); %src is indexed by %i starting at %start.
        ir_d2 = self._HDR + """
define void @gray_from_p2(ptr %dst, ptr %src, i64 %start, i64 %end) #0 {
entry:
  br label %loop
loop:
  %i = phi i64 [ %start, %entry ], [ %i.next, %loop ]
  %q = phi ptr [ %dst, %entry ], [ %q.next, %loop ]
  %off3 = mul i64 %i, 3
  %p0 = getelementptr inbounds i8, ptr %src, i64 %off3
  %p1 = getelementptr inbounds i8, ptr %p0, i64 1
  %p2 = getelementptr inbounds i8, ptr %p0, i64 2
  %r8 = load i8, ptr %p0, align 1
  %g8 = load i8, ptr %p1, align 1
  %b8 = load i8, ptr %p2, align 1
  %r = zext i8 %r8 to i32
  %g = zext i8 %g8 to i32
  %b = zext i8 %b8 to i32
  %mr = mul nsw i32 %r, 77
  %mg = mul nsw i32 %g, 150
  %mb = mul nsw i32 %b, 29
  %s1 = add nsw i32 %mr, %mg
  %s2 = add nsw i32 %s1, %mb
  %s3 = add nsw i32 %s2, 128
  %sh = ashr i32 %s3, 8
  %c1 = tail call i32 @llvm.smax.i32(i32 %sh, i32 0)
  %c2 = tail call i32 @llvm.umin.i32(i32 %c1, i32 255)
  %out8 = trunc i32 %c2 to i8
  store i8 %out8, ptr %q, align 1
  %q.next = getelementptr inbounds i8, ptr %q, i64 1
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i.next, %end
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
""" + self._ATTR
        rew, sites, _, _ = ir_rewrite.rewrite(ir_d2)
        self.assertEqual(len(sites), 1)
        self.assertIn("getelementptr i8, ptr %src, i64 %__pare_pm_1_ioff0", rew)
        self.assertNotIn("getelementptr i8, ptr %dst", rew, "P2: pointer-PHI buffer %dst must NOT be shifted by %start!")
        self.assertIn("icmp ult i64 %start, %end", rew)
        self.assertIn("(ptr %dst, ptr %__pare_pm_1_in0, i64 %__pare_pm_1_n)", rew)

        # Reverse: %src is walked by pointer PHI, %dst is indexed by %i starting at %start.
        ir_inv = self._HDR + """
define void @inv_ptr_p2(ptr %dst, ptr %src, i64 %start, i64 %end) #0 {
entry:
  br label %loop
loop:
  %i = phi i64 [ %start, %entry ], [ %i.next, %loop ]
  %p = phi ptr [ %src, %entry ], [ %p.next, %loop ]
  %v = load i8, ptr %p, align 1
  %nv = xor i8 %v, -1
  %q = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %nv, ptr %q, align 1
  %p.next = getelementptr inbounds i8, ptr %p, i64 1
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i.next, %end
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
""" + self._ATTR
        rew2, sites2, _, _ = ir_rewrite.rewrite(ir_inv)
        self.assertEqual(len(sites2), 1)
        self.assertIn("getelementptr i8, ptr %dst, i64 %start", rew2)
        self.assertNotIn("getelementptr i8, ptr %src", rew2, "P2: pointer-PHI buffer %src must NOT be shifted by %start!")
        self.assertIn("(ptr %__pare_pm_1_dst, ptr %src, i64 %__pare_pm_1_n)", rew2)

    def test_p3_lin8_store_to_input_rejected(self) -> None:
        # Straight-line 8-point linear transform that also mutates %in[0] -> MUST be rejected!
        lines = [self._HDR, "define void @row_mut_in(ptr %out, ptr %in) #0 {", "start:"]
        for j in range(8):
            if j == 0:
                lines.append("  %x0 = load i32, ptr %in, align 4")
            else:
                lines.append(f"  %p{j} = getelementptr inbounds i32, ptr %in, i64 {j}")
                lines.append(f"  %x{j} = load i32, ptr %p{j}, align 4")
        for k in range(8):
            lines.append(f"  %y{k} = add i32 %x{k}, %x{(k + 1) % 8}")
            if k == 0:
                lines.append("  store i32 %y0, ptr %out, align 4")
            else:
                lines.append(f"  %o{k} = getelementptr inbounds i32, ptr %out, i64 {k}")
                lines.append(f"  store i32 %y{k}, ptr %o{k}, align 4")
        lines.append("  store i32 0, ptr %in, align 4")
        lines.extend(["  ret void", "}", self._ATTR])
        _, sites, _, _ = ir_rewrite.rewrite("\n".join(lines))
        self.assertEqual(sites, [], "P3: 8-point transform writing to input pointer must be rejected!")

    def test_p4_lin8_alloca_narrow_overwrite_modeled_by_byte(self) -> None:
        # Exact H1 shape: store i32 %x0 to %tmp, overwrite upper 16 bits with store i16 0, load i32 %tmp.
        ir_h1 = self._HDR + """
define void @row_narrow_spill(ptr %out, ptr %in) #0 {
start:
  %tmp = alloca [8 x i32], align 4
  %x0 = load i32, ptr %in, align 4
  %p1 = getelementptr inbounds i32, ptr %in, i64 1
  %x1 = load i32, ptr %p1, align 4
  %p2 = getelementptr inbounds i32, ptr %in, i64 2
  %x2 = load i32, ptr %p2, align 4
  %p3 = getelementptr inbounds i32, ptr %in, i64 3
  %x3 = load i32, ptr %p3, align 4
  %p4 = getelementptr inbounds i32, ptr %in, i64 4
  %x4 = load i32, ptr %p4, align 4
  %p5 = getelementptr inbounds i32, ptr %in, i64 5
  %x5 = load i32, ptr %p5, align 4
  %p6 = getelementptr inbounds i32, ptr %in, i64 6
  %x6 = load i32, ptr %p6, align 4
  %p7 = getelementptr inbounds i32, ptr %in, i64 7
  %x7 = load i32, ptr %p7, align 4
  store i32 %x0, ptr %tmp, align 4
  %th = getelementptr inbounds i8, ptr %tmp, i64 2
  store i16 0, ptr %th, align 2
  %t0 = load i32, ptr %tmp, align 4
  store i32 %t0, ptr %out, align 4
  %s1 = add i32 %t0, %x1
  %o1 = getelementptr inbounds i32, ptr %out, i64 1
  store i32 %s1, ptr %o1, align 4
  %s2 = add i32 %t0, %x2
  %o2 = getelementptr inbounds i32, ptr %out, i64 2
  store i32 %s2, ptr %o2, align 4
  %s3 = add i32 %t0, %x3
  %o3 = getelementptr inbounds i32, ptr %out, i64 3
  store i32 %s3, ptr %o3, align 4
  %s4 = add i32 %t0, %x4
  %o4 = getelementptr inbounds i32, ptr %out, i64 4
  store i32 %s4, ptr %o4, align 4
  %s5 = add i32 %t0, %x5
  %o5 = getelementptr inbounds i32, ptr %out, i64 5
  store i32 %s5, ptr %o5, align 4
  %s6 = add i32 %t0, %x6
  %o6 = getelementptr inbounds i32, ptr %out, i64 6
  store i32 %s6, ptr %o6, align 4
  %s7 = add i32 %t0, %x7
  %o7 = getelementptr inbounds i32, ptr %out, i64 7
  store i32 %s7, ptr %o7, align 4
  ret void
}
""" + self._ATTR
        _, sites, _, _ = ir_rewrite.rewrite(ir_h1)
        self.assertEqual(sites, [], "P4: narrow alloca overwrite must not be masked by stale wide slot!")

        # Control: clean full-width alloca spill (without narrow overwrite) is still proved & accepted!
        ir_clean_spill = ir_h1.replace("  store i16 0, ptr %th, align 2\n", "")
        _, sites_ok, _, _ = ir_rewrite.rewrite(ir_clean_spill)
        self.assertEqual(len(sites_ok), 1, "clean full-width alloca spill should remain accepted")

    def test_p5_lin8_shift_31_clean_reject_not_exception(self) -> None:
        # Shift 31 must return a clean rejection, never raise ValueError, and must not abort other functions!
        lines = [self._HDR, "define void @sign_rows_s31(ptr %out, ptr %in) #0 {", "start:"]
        for j in range(8):
            if j == 0:
                lines.append("  %x0 = load i32, ptr %in, align 4")
            else:
                lines.append(f"  %p{j} = getelementptr inbounds i32, ptr %in, i64 {j}")
                lines.append(f"  %x{j} = load i32, ptr %p{j}, align 4")
        for k in range(8):
            lines.append(f"  %s{k} = add i32 %x{k}, %x{(k + 1) % 8}")
            lines.append(f"  %y{k} = ashr i32 %s{k}, 31")
            if k == 0:
                lines.append("  store i32 %y0, ptr %out, align 4")
            else:
                lines.append(f"  %o{k} = getelementptr inbounds i32, ptr %out, i64 {k}")
                lines.append(f"  store i32 %y{k}, ptr %o{k}, align 4")
        lines.extend(["  ret void", "}"])
        lines.append("""
define void @good_invert(ptr %dst, ptr %src, i64 %n) #0 {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %p = getelementptr inbounds i8, ptr %src, i64 %i
  %v = load i8, ptr %p, align 1
  %nv = xor i8 %v, -1
  %q = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %nv, ptr %q, align 1
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
""")
        lines.append(self._ATTR)
        _, sites, _, _ = ir_rewrite.rewrite("\n".join(lines))
        self.assertEqual([s["function"] for s in sites], ["good_invert"])

    def test_p6_loop_variant_exit_bound_rejected(self) -> None:
        ir_m2 = self._HDR + """
define void @invert_until_m2(ptr %dst, ptr %src) #0 {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %p = getelementptr inbounds i8, ptr %src, i64 %i
  %x = load i8, ptr %p, align 1
  %nx = xor i8 %x, -1
  %q = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %nx, ptr %q, align 1
  %i.next = add nuw i64 %i, 1
  %bound = zext i8 %x to i64
  %done = icmp eq i64 %i.next, %bound
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
""" + self._ATTR
        _, sites, _, rejected = ir_rewrite.rewrite(ir_m2)
        self.assertEqual(sites, [], "P6: loop-variant exit bound must be rejected!")
        self.assertTrue(any("not loop-invariant" in str(r.get("reason", "")) for r in rejected), rejected)

    def test_audit_lead_64b_unrolled_scanline_body_and_backedge_coverage(self) -> None:
        for mode in ("add_wrap", "sub_wrap", "avg_floor_sub", "avg_floor_add"):
            sp = ScanlineFilterSpec(mode)
            lens = proof._decoded_lengths(sp)
            for required_len in (64, 65, 128, 129):
                self.assertIn(required_len, lens, f"{mode} must cover 64B loop body & backedge")
            expected_inplace = mode in ("add_wrap", "sub_wrap")
            self.assertEqual(proof._check_inplace(sp), expected_inplace)

        # Verify default lengths catch bugs BOTH inside .Lvec64 body AND on .Lvec64 backedge!
        sp_add = ScanlineFilterSpec("add_wrap")
        k_add = synth_pixel_kernel(sp_add)
        r_ok = smt_verify.verify_pixel_kernel(k_add, sp_add, check_inplace=True)
        self.assertTrue(r_ok.verified, r_ok)

        bad_body = k_add.asm_source.replace("vpaddb ymm2, ymm2, ymm3", "vpsubb ymm2, ymm2, ymm3")
        self.assertNotEqual(bad_body, k_add.asm_source)
        k_bad_body = _mk_kernel(k_add.family, "bad_64b_body", ("avx2",), 64, bad_body, "")
        r_body = smt_verify.verify_pixel_kernel(k_bad_body, sp_add)
        self.assertFalse(r_body.verified)
        self.assertEqual(r_body.bitwuzla_status, "sat")
        self.assertEqual(r_body.z3_status, "sat")

        bad_back = k_add.asm_source.replace("add rsi, 64", "add rsi, 32")
        self.assertNotEqual(bad_back, k_add.asm_source)
        k_bad_back = _mk_kernel(k_add.family, "bad_64b_backedge", ("avx2",), 64, bad_back, "")
        r_back = smt_verify.verify_pixel_kernel(k_bad_back, sp_add)
        self.assertFalse(r_back.verified)
        self.assertEqual(r_back.bitwuzla_status, "sat")
        self.assertEqual(r_back.z3_status, "sat")


if __name__ == "__main__":
    unittest.main(verbosity=2)
