#!/usr/bin/env python3
"""End-to-End Compiled Rust -> LLVM-23 IR -> `pare_x86_math_synth` -> Linked ELF Verification Suite.

Covers:
  * 17 end-to-end Rust -> `.ll` -> `ir_rewrite.rewrite` -> `pare-llvm compile-ll --verify` ->
    `proof.embed` -> linked native ELF -> native execution + `PROT_NONE` guard-page +
    `proof.linked` audit tests across ALL 4 families (arbitrary CRC32 reflected & normal BE,
    slice-by-4, bit-by-bit, PCLMUL64 fallback, `adx_sub_borrow_u64` + aliasing traps,
    `adx_mul_acc_u32`, `adx_add_carry_u32`, `avx2_dot_i16_i32` overflow trap,
    `avx2_dot_u8_i8_i32` anti-saturation trap, `i8*i8`, `u8*u8`, scalar dot).
  * 7 strict per-function ISA feature-gate traps (`-vpclmulqdq`, `-pclmulqdq`, `-sse4.1`,
    `-avx2`, `-adx`, `-bmi2`, mixed ThinLTO module, inline signature attribute).
  * 10 adversarial semantic & proof-boundary traps (corrupted CRC table single-bit flip,
    corrupted slice-by-4 higher slice, non-CRC hash loop, saturating dot, wrong borrow,
    tampered AnTT cert seal, tampered disk cache, tampered ELF bytes, parallel cache safety,
    idempotency & non-x86 triple).
  * 2 real Train-50 harvested `.ll` regression tests (`crc32fast`, `rust-snappy`, `claxon`,
    `num-bigint`, Train-50 ONLY!).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from pare_x86_core import features, llvm_cstr  # noqa: E402
from pare_x86_math_synth import build_crc32_table, ir_rewrite, proof  # noqa: E402
from pare_x86_math_synth.proof import (  # noqa: E402
    Crc32Spec,
    DotSpec,
    WideMathSpec,
    attestation,
    certify,
    embed,
    linked,
    synth,
)

# Locate `pare-llvm` binary (worktree target or sibling pare repo target)
_CANDIDATE_PARE_LLVM = (
    TOOLS_DIR.parent / "target" / "release" / "pare-llvm",
    TOOLS_DIR.parent / "target" / "debug" / "pare-llvm",
    Path("/home/micah/work/pare-ood/pare/target/release/pare-llvm"),
    Path("/home/micah/work/pare-ood/pare/target/debug/pare-llvm"),
)
PARE_LLVM = next((p for p in _CANDIDATE_PARE_LLVM if p.is_file()), None)
assert PARE_LLVM is not None, f"pare-llvm binary not found in {_CANDIDATE_PARE_LLVM}"

TRAIN25_DIR = Path("/home/micah/work/pare-ood/train25_harvest")
TRAIN50_EXTRA_DIR = Path("/home/micah/work/pare-ood/train50_extra_harvest")

LENGTHS = (0, 1, 15, 16, 63, 64, 65, 127, 128, 129, 4096, 16384)


# ===========================================================================
# Pure Safe Rust Kernel Library Source (Compiled with rustc -O3 -C target-cpu=native)
# ===========================================================================

RUST_KERNELS_NATIVE = r"""
const fn make_ref_table(poly: u32) -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            c = if (c & 1) != 0 { (c >> 1) ^ poly } else { c >> 1 };
            j += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

const fn make_norm_table(poly: u32) -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u32) << 24;
        let mut j = 0;
        while j < 8 {
            c = if (c & 0x8000_0000) != 0 { (c << 1) ^ poly } else { c << 1 };
            j += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

const fn make_slice4_ref_table(poly: u32) -> [[u32; 256]; 4] {
    let t0 = make_ref_table(poly);
    let mut ts = [[0u32; 256]; 4];
    ts[0] = t0;
    let mut s = 1;
    while s < 4 {
        let mut i = 0;
        while i < 256 {
            let prev = ts[s - 1][i];
            ts[s][i] = (prev >> 8) ^ t0[(prev & 0xff) as usize];
            i += 1;
        }
        s += 1;
    }
    ts
}

static IEEE_T: [u32; 256] = make_ref_table(0xedb8_8320);
static CRC32C_T: [u32; 256] = make_ref_table(0x82f6_3b78);
static BZIP2_T: [u32; 256] = make_norm_table(0x04c1_1db7);
static CUSTOM_T: [u32; 256] = make_ref_table(0x1edc_6f41);
static SLICE4_IEEE_T: [[u32; 256]; 4] = make_slice4_ref_table(0xedb8_8320);

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_crc32_ieee(mut crc: u32, ptr: *const u8, len: usize) -> u32 {
    let data = core::slice::from_raw_parts(ptr, len);
    crc = !crc;
    for &b in data {
        crc = (crc >> 8) ^ IEEE_T[((crc ^ (b as u32)) & 0xff) as usize];
    }
    !crc
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_crc32c(mut crc: u32, ptr: *const u8, len: usize) -> u32 {
    let data = core::slice::from_raw_parts(ptr, len);
    crc = !crc;
    for &b in data {
        crc = (crc >> 8) ^ CRC32C_T[((crc ^ (b as u32)) & 0xff) as usize];
    }
    !crc
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_crc32_bzip2(mut crc: u32, ptr: *const u8, len: usize) -> u32 {
    let data = core::slice::from_raw_parts(ptr, len);
    crc = !crc;
    for &b in data {
        crc = (crc << 8) ^ BZIP2_T[(((crc >> 24) ^ (b as u32)) & 0xff) as usize];
    }
    !crc
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_crc32_custom_poly(mut crc: u32, ptr: *const u8, len: usize) -> u32 {
    let data = core::slice::from_raw_parts(ptr, len);
    for &b in data {
        crc = (crc >> 8) ^ CUSTOM_T[((crc ^ (b as u32)) & 0xff) as usize];
    }
    crc
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_crc32_bit_random(mut crc: u32, ptr: *const u8, len: usize) -> u32 {
    let data = core::slice::from_raw_parts(ptr, len);
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xa833_982b } else { crc >> 1 };
        }
    }
    crc
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_crc32_slice4(mut crc: u32, ptr: *const u8, len: usize) -> u32 {
    let mut data = core::slice::from_raw_parts(ptr, len);
    crc = !crc;
    while data.len() >= 4 {
        let w = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) ^ crc;
        crc = SLICE4_IEEE_T[3][(w & 0xff) as usize]
            ^ SLICE4_IEEE_T[2][((w >> 8) & 0xff) as usize]
            ^ SLICE4_IEEE_T[1][((w >> 16) & 0xff) as usize]
            ^ SLICE4_IEEE_T[0][(w >> 24) as usize];
        data = &data[4..];
    }
    for &b in data {
        crc = (crc >> 8) ^ SLICE4_IEEE_T[0][((crc ^ (b as u32)) & 0xff) as usize];
    }
    !crc
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_sub_borrow_u64(
    dst: *mut u64,
    src: *const u64,
    len: usize,
    mut borrow: u8,
) -> u8 {
    let a = core::slice::from_raw_parts_mut(dst, len);
    let b = core::slice::from_raw_parts(src, len);
    let mut br = borrow != 0;
    for (x, y) in a.iter_mut().zip(b) {
        let (d1, b1) = x.overflowing_sub(*y);
        let (d2, b2) = d1.overflowing_sub(br as u64);
        *x = d2;
        br = b1 | b2;
    }
    borrow = br as u8;
    borrow
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_sub_borrow_u64_raw(
    dst: *mut u64,
    src: *const u64,
    len: usize,
    borrow_in: u8,
) -> u8 {
    let mut br = borrow_in != 0;
    for i in 0..len {
        let (d1, b1) = (*dst.add(i)).overflowing_sub(*src.add(i));
        let (d2, b2) = d1.overflowing_sub(br as u64);
        *dst.add(i) = d2;
        br = b1 | b2;
    }
    br as u8
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_add_carry_u32_raw(
    dst: *mut u32,
    src: *const u32,
    len: usize,
    carry_in: u8,
) -> u8 {
    let mut c = carry_in != 0;
    for i in 0..len {
        let (s1, c1) = (*dst.add(i)).overflowing_add(*src.add(i));
        let (s2, c2) = s1.overflowing_add(c as u32);
        *dst.add(i) = s2;
        c = c1 | c2;
    }
    c as u8
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_mul_acc_u32_raw(
    dst: *mut u32,
    src: *const u32,
    factor: u32,
    len: usize,
    mut carry: u32,
) -> u32 {
    for i in 0..len {
        let wide = (*dst.add(i) as u64) + (*src.add(i) as u64) * (factor as u64) + (carry as u64);
        *dst.add(i) = wide as u32;
        carry = (wide >> 32) as u32;
    }
    carry
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_dot_i16_i32(a: *const i16, b: *const i16, len: usize) -> i32 {
    let sa = core::slice::from_raw_parts(a, len);
    let sb = core::slice::from_raw_parts(b, len);
    let mut acc = 0i32;
    for (&x, &y) in sa.iter().zip(sb) {
        acc = acc.wrapping_add((x as i32).wrapping_mul(y as i32));
    }
    acc
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_dot_u8_i8_i32(a: *const u8, b: *const i8, len: usize) -> i32 {
    let sa = core::slice::from_raw_parts(a, len);
    let sb = core::slice::from_raw_parts(b, len);
    let mut acc = 0i32;
    for (&x, &y) in sa.iter().zip(sb) {
        acc = acc.wrapping_add((x as i32).wrapping_mul(y as i32));
    }
    acc
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_dot_i8_i8_i32(a: *const i8, b: *const i8, len: usize) -> i32 {
    let sa = core::slice::from_raw_parts(a, len);
    let sb = core::slice::from_raw_parts(b, len);
    let mut acc = 0i32;
    for (&x, &y) in sa.iter().zip(sb) {
        acc = acc.wrapping_add((x as i32).wrapping_mul(y as i32));
    }
    acc
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_dot_u8_u8_i32(a: *const u8, b: *const u8, len: usize) -> i32 {
    let sa = core::slice::from_raw_parts(a, len);
    let sb = core::slice::from_raw_parts(b, len);
    let mut acc = 0i32;
    for (&x, &y) in sa.iter().zip(sb) {
        acc = acc.wrapping_add((x as i32).wrapping_mul(y as i32));
    }
    acc
}
"""

RUST_KERNELS_PCLMUL64 = r"""
const fn make_ref_table(poly: u32) -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 { c = if (c & 1) != 0 { (c >> 1) ^ poly } else { c >> 1 }; j += 1; }
        t[i] = c; i += 1;
    }
    t
}
const fn make_norm_table(poly: u32) -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u32) << 24;
        let mut j = 0;
        while j < 8 { c = if (c & 0x8000_0000) != 0 { (c << 1) ^ poly } else { c << 1 }; j += 1; }
        t[i] = c; i += 1;
    }
    t
}
static T_IEEE: [u32; 256] = make_ref_table(0xedb8_8320);
static T_BZIP2: [u32; 256] = make_norm_table(0x04c1_1db7);

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_crc32_ieee_p64(mut crc: u32, ptr: *const u8, len: usize) -> u32 {
    let data = core::slice::from_raw_parts(ptr, len);
    crc = !crc;
    for &b in data { crc = (crc >> 8) ^ T_IEEE[((crc ^ (b as u32)) & 0xff) as usize]; }
    !crc
}

#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn krn_crc32_bzip2_p64(mut crc: u32, ptr: *const u8, len: usize) -> u32 {
    let data = core::slice::from_raw_parts(ptr, len);
    crc = !crc;
    for &b in data { crc = (crc << 8) ^ T_BZIP2[(((crc >> 24) ^ (b as u32)) & 0xff) as usize]; }
    !crc
}
"""

RUST_DRIVER_MAIN = r"""
use std::hint::black_box as bb;

extern "C" {
    fn krn_crc32_ieee(crc: u32, ptr: *const u8, len: usize) -> u32;
    fn krn_crc32c(crc: u32, ptr: *const u8, len: usize) -> u32;
    fn krn_crc32_bzip2(crc: u32, ptr: *const u8, len: usize) -> u32;
    fn krn_crc32_custom_poly(crc: u32, ptr: *const u8, len: usize) -> u32;
    fn krn_crc32_bit_random(crc: u32, ptr: *const u8, len: usize) -> u32;
    fn krn_crc32_slice4(crc: u32, ptr: *const u8, len: usize) -> u32;
    fn krn_crc32_ieee_p64(crc: u32, ptr: *const u8, len: usize) -> u32;
    fn krn_crc32_bzip2_p64(crc: u32, ptr: *const u8, len: usize) -> u32;
    fn krn_sub_borrow_u64(dst: *mut u64, src: *const u64, len: usize, borrow: u8) -> u8;
    fn krn_sub_borrow_u64_raw(dst: *mut u64, src: *const u64, len: usize, borrow: u8) -> u8;
    fn krn_add_carry_u32_raw(dst: *mut u32, src: *const u32, len: usize, carry: u8) -> u8;
    fn krn_mul_acc_u32_raw(dst: *mut u32, src: *const u32, factor: u32, len: usize, carry: u32) -> u32;
    fn krn_dot_i16_i32(a: *const i16, b: *const i16, len: usize) -> i32;
    fn krn_dot_u8_i8_i32(a: *const u8, b: *const i8, len: usize) -> i32;
    fn krn_dot_i8_i8_i32(a: *const i8, b: *const i8, len: usize) -> i32;
    fn krn_dot_u8_u8_i32(a: *const u8, b: *const u8, len: usize) -> i32;
    fn mmap(p: usize, n: usize, prot: i32, flags: i32, fd: i32, offset: usize) -> *mut u8;
    fn mprotect(p: *mut u8, n: usize, prot: i32) -> i32;
    fn munmap(p: *mut u8, n: usize) -> i32;
}

fn ref_crc32_ref(mut crc: u32, data: &[u8], poly: u32, invert: bool) -> u32 {
    if invert { crc = !crc; }
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 { (crc >> 1) ^ poly } else { crc >> 1 };
        }
    }
    if invert { !crc } else { crc }
}

fn ref_crc32_norm(mut crc: u32, data: &[u8], poly: u32, invert: bool) -> u32 {
    if invert { crc = !crc; }
    for &b in data {
        crc ^= (b as u32) << 24;
        for _ in 0..8 {
            crc = if (crc & 0x8000_0000) != 0 { (crc << 1) ^ poly } else { crc << 1 };
        }
    }
    if invert { !crc } else { crc }
}

fn make_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    (0..len).map(|_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x & 0xff) as u8
    }).collect()
}

fn test_crc_suite(mode: &str) {
    let lens = [0usize, 1, 15, 16, 63, 64, 65, 127, 128, 129, 4096, 16384];
    for &n in &lens {
        let data = make_bytes(n, (n as u64).wrapping_mul(1315423911));
        for &init in &[0u32, 0xffff_ffff, 0x1234_5678, 0xdead_beef] {
            let p = bb(data.as_ptr());
            let l = bb(data.len());
            unsafe {
                match mode {
                    "crc_ieee" => assert_eq!(krn_crc32_ieee(init, p, l), ref_crc32_ref(init, &data, 0xedb8_8320, true), "ieee n={n}"),
                    "crc_c" => assert_eq!(krn_crc32c(init, p, l), ref_crc32_ref(init, &data, 0x82f6_3b78, true), "crc32c n={n}"),
                    "crc_bzip2" => assert_eq!(krn_crc32_bzip2(init, p, l), ref_crc32_norm(init, &data, 0x04c1_1db7, true), "bzip2 n={n}"),
                    "crc_custom" => assert_eq!(krn_crc32_custom_poly(init, p, l), ref_crc32_ref(init, &data, 0x1edc_6f41, false), "custom n={n}"),
                    "crc_bit" => assert_eq!(krn_crc32_bit_random(init, p, l), ref_crc32_ref(init, &data, 0xa833_982b, false), "bit n={n}"),
                    "crc_slice4" => assert_eq!(krn_crc32_slice4(init, p, l), ref_crc32_ref(init, &data, 0xedb8_8320, true), "slice4 n={n}"),
                    "crc_p64" => {
                        assert_eq!(krn_crc32_ieee_p64(init, p, l), ref_crc32_ref(init, &data, 0xedb8_8320, true), "ieee_p64 n={n}");
                        assert_eq!(krn_crc32_bzip2_p64(init, p, l), ref_crc32_norm(init, &data, 0x04c1_1db7, true), "bzip2_p64 n={n}");
                    }
                    _ => panic!("unknown crc mode {}", mode),
                }
            }
        }
    }
}

unsafe fn test_crc_guard_pages() {
    // Allocate 3 pages: [PROT_NONE][RW][PROT_NONE]
    let p = mmap(0, 12288, 3, 0x22, -1, 0);
    assert_ne!(p as isize, -1);
    assert_eq!(mprotect(p, 4096, 0), 0);
    assert_eq!(mprotect(p.add(8192), 4096, 0), 0);
    let mid = p.add(4096);
    for i in 0..4096 { *mid.add(i) = ((i * 73 + 19) & 0xff) as u8; }
    // Test trailing page boundary for every length 0..300 AND leading page boundary!
    for len in 0..=300usize {
        let start = mid.add(4096 - len);
        let slice = std::slice::from_raw_parts(start, len);
        assert_eq!(krn_crc32_ieee(0x55aa_1234, bb(start), bb(len)), ref_crc32_ref(0x55aa_1234, slice, 0xedb8_8320, true));
        assert_eq!(krn_crc32c(0x55aa_1234, bb(start), bb(len)), ref_crc32_ref(0x55aa_1234, slice, 0x82f6_3b78, true));
        assert_eq!(krn_crc32_bzip2(0x55aa_1234, bb(start), bb(len)), ref_crc32_norm(0x55aa_1234, slice, 0x04c1_1db7, true));
        assert_eq!(krn_crc32_custom_poly(0x55aa_1234, bb(start), bb(len)), ref_crc32_ref(0x55aa_1234, slice, 0x1edc_6f41, false));
        assert_eq!(krn_crc32_ieee_p64(0x55aa_1234, bb(start), bb(len)), ref_crc32_ref(0x55aa_1234, slice, 0xedb8_8320, true));
        assert_eq!(krn_crc32_bzip2_p64(0x55aa_1234, bb(start), bb(len)), ref_crc32_norm(0x55aa_1234, slice, 0x04c1_1db7, true));
        // Also leading edge right after first PROT_NONE page:
        let lslice = std::slice::from_raw_parts(mid, len);
        assert_eq!(krn_crc32_ieee(0, bb(mid), bb(len)), ref_crc32_ref(0, lslice, 0xedb8_8320, true));
    }
    assert_eq!(munmap(p, 12288), 0);
}

fn test_sub_borrow_u64() {
    for &n in &[0usize, 1, 7, 8, 9, 15, 16, 63, 64, 65, 128, 1024] {
        for &bin in &[0u8, 1u8] {
            for &pat in &[0u64, u64::MAX, 0x0123_4567_89ab_cdef] {
                let mut a: Vec<u64> = (0..n).map(|i| pat.wrapping_add(i as u64 * 17)).collect();
                let b: Vec<u64> = (0..n).map(|i| (!pat).wrapping_add(i as u64 * 31)).collect();
                let mut ref_a = a.clone();
                let mut ref_b = bin != 0;
                for i in 0..n {
                    let (d1, b1) = ref_a[i].overflowing_sub(b[i]);
                    let (d2, b2) = d1.overflowing_sub(ref_b as u64);
                    ref_a[i] = d2;
                    ref_b = b1 | b2;
                }
                let got = unsafe { krn_sub_borrow_u64(bb(a.as_mut_ptr()), bb(b.as_ptr()), bb(n), bb(bin)) };
                assert_eq!((got, a), (ref_b as u8, ref_a), "sub_borrow n={n} bin={bin}");
            }
        }
    }
}

fn test_sub_borrow_u64_aliasing() {
    for &n in &[8usize, 9, 16, 33, 64] {
        for &(d, s) in &[(0usize, 0usize), (1, 0), (0, 1), (3, 0), (0, 3), (n, 0)] {
            for &bin in &[0u8, 1u8] {
                let mut buf: Vec<u64> = (0..n * 2 + 8).map(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 1).collect();
                let mut r = buf.clone();
                let mut br = bin != 0;
                for i in 0..n {
                    let (d1, b1) = r[i + d].overflowing_sub(r[i + s]);
                    let (d2, b2) = d1.overflowing_sub(br as u64);
                    r[i + d] = d2;
                    br = b1 | b2;
                }
                let p = buf.as_mut_ptr();
                let got = unsafe { krn_sub_borrow_u64_raw(bb(p.add(d)), bb(p.add(s)), bb(n), bb(bin)) };
                assert_eq!((got, buf), (br as u8, r), "sub_borrow alias n={n} d={d} s={s}");
            }
        }
    }
}

fn test_mul_acc_u32() {
    for &n in &[0usize, 1, 7, 8, 9, 16, 63, 64, 129] {
        for &(d, s) in &[(0usize, 0usize), (1, 0), (0, 1), (n, 0)] {
            for &(factor, cin) in &[(0u32, 0u32), (1, 1), (u32::MAX, u32::MAX), (0x9e37_79b9, 0xdead_beef)] {
                let mut buf: Vec<u32> = (0..n * 2 + 4).map(|i| u32::MAX.wrapping_sub(i as u32 * 3359)).collect();
                let mut r = buf.clone();
                let mut c = cin;
                for i in 0..n {
                    let w = (r[i + d] as u64) + (r[i + s] as u64) * (factor as u64) + (c as u64);
                    r[i + d] = w as u32;
                    c = (w >> 32) as u32;
                }
                let p = buf.as_mut_ptr();
                let got = unsafe { krn_mul_acc_u32_raw(bb(p.add(d)), bb(p.add(s)), bb(factor), bb(n), bb(cin)) };
                assert_eq!((got, buf), (c, r), "mul_acc_u32 n={n} d={d} s={s}");
            }
        }
    }
}

fn test_add_carry_u32() {
    for &n in &[0usize, 1, 7, 8, 9, 16, 64, 129] {
        for &(d, s) in &[(0usize, 0usize), (1, 0), (0, 1), (n, 0)] {
            for &cin in &[0u8, 1u8] {
                let mut buf: Vec<u32> = (0..n * 2 + 4).map(|i| u32::MAX.wrapping_sub(i as u32 * 7)).collect();
                let mut r = buf.clone();
                let mut c = cin != 0;
                for i in 0..n {
                    let (s1, c1) = r[i + d].overflowing_add(r[i + s]);
                    let (s2, c2) = s1.overflowing_add(c as u32);
                    r[i + d] = s2;
                    c = c1 | c2;
                }
                let p = buf.as_mut_ptr();
                let got = unsafe { krn_add_carry_u32_raw(bb(p.add(d)), bb(p.add(s)), bb(n), bb(cin)) };
                assert_eq!((got, buf), (c as u8, r), "add_carry_u32 n={n} d={d} s={s}");
            }
        }
    }
}

unsafe fn test_dot_i16() {
    for &n in &[0usize, 1, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1024] {
        // Adversarial -32768 * -32768 overflow trap!
        let a_min = vec![i16::MIN; n];
        let b_min = vec![i16::MIN; n];
        let mut ref_sum = 0i32;
        for i in 0..n { ref_sum = ref_sum.wrapping_add((a_min[i] as i32).wrapping_mul(b_min[i] as i32)); }
        assert_eq!(krn_dot_i16_i32(bb(a_min.as_ptr()), bb(b_min.as_ptr()), bb(n)), ref_sum, "i16 MIN*MIN n={n}");

        // Pseudo-random signed values
        let a: Vec<i16> = (0..n).map(|i| (i as i32 * 25173 + 13849) as i16).collect();
        let b: Vec<i16> = (0..n).map(|i| (i as i32 * -17321 - 777) as i16).collect();
        let mut r2 = 0i32;
        for i in 0..n { r2 = r2.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32)); }
        assert_eq!(krn_dot_i16_i32(bb(a.as_ptr()), bb(b.as_ptr()), bb(n)), r2, "i16 rand n={n}");
    }
    // PROT_NONE guard page check for i16 dot
    let p = mmap(0, 8192, 3, 0x22, -1, 0);
    assert_ne!(p as isize, -1);
    assert_eq!(mprotect(p.add(4096), 4096, 0), 0);
    for len in 0..=150usize {
        let ptr = p.add(4096 - len * 2) as *mut i16;
        for i in 0..len { *ptr.add(i) = i16::MIN; }
        let mut r = 0i32;
        for _ in 0..len { r = r.wrapping_add((-32768i32).wrapping_mul(-32768i32)); }
        assert_eq!(krn_dot_i16_i32(bb(ptr), bb(ptr), bb(len)), r);
    }
    assert_eq!(munmap(p, 8192), 0);
}

unsafe fn test_dot_u8_i8() {
    for &n in &[0usize, 1, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1024] {
        // Adversarial 255 * -128 anti-saturation trap (vpmaddubsw would saturate to -32768!)
        let a_max = vec![255u8; n];
        let b_min = vec![-128i8; n];
        let mut ref_sum = 0i32;
        for i in 0..n { ref_sum = ref_sum.wrapping_add((a_max[i] as i32).wrapping_mul(b_min[i] as i32)); }
        assert_eq!(krn_dot_u8_i8_i32(bb(a_max.as_ptr()), bb(b_min.as_ptr()), bb(n)), ref_sum, "u8*i8 trap n={n}");

        // Random mix
        let a = make_bytes(n, 42);
        let b: Vec<i8> = make_bytes(n, 99).into_iter().map(|x| x as i8).collect();
        let mut r2 = 0i32;
        for i in 0..n { r2 = r2.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32)); }
        assert_eq!(krn_dot_u8_i8_i32(bb(a.as_ptr()), bb(b.as_ptr()), bb(n)), r2, "u8*i8 rand n={n}");
    }
    // PROT_NONE guard page check for u8*i8 dot
    let p = mmap(0, 8192, 3, 0x22, -1, 0);
    assert_ne!(p as isize, -1);
    assert_eq!(mprotect(p.add(4096), 4096, 0), 0);
    for len in 0..=150usize {
        let pa = p.add(4096 - len);
        for i in 0..len { *pa.add(i) = 255u8; }
        let b = vec![-128i8; len];
        assert_eq!(krn_dot_u8_i8_i32(bb(pa), bb(b.as_ptr()), bb(len)), (len as i32).wrapping_mul(-32640));
    }
    assert_eq!(munmap(p, 8192), 0);
}

unsafe fn test_dot_i8_u8_variants() {
    for &n in &[0usize, 1, 31, 32, 33, 64, 65, 257] {
        let a_i8 = vec![-128i8; n];
        let b_i8 = vec![-128i8; n];
        assert_eq!(krn_dot_i8_i8_i32(bb(a_i8.as_ptr()), bb(b_i8.as_ptr()), bb(n)), (n as i32).wrapping_mul(16384));
        let a_u8 = vec![255u8; n];
        let b_u8 = vec![255u8; n];
        assert_eq!(krn_dot_u8_u8_i32(bb(a_u8.as_ptr()), bb(b_u8.as_ptr()), bb(n)), (n as i32).wrapping_mul(65025));
    }
}

fn main() {
    let mode = std::env::args().nth(1).expect("mode");
    match mode.as_str() {
        "crc_ieee" | "crc_c" | "crc_bzip2" | "crc_custom" | "crc_bit" | "crc_slice4" | "crc_p64" => test_crc_suite(&mode),
        "crc_pages" => unsafe { test_crc_guard_pages() },
        "sub_borrow_u64" => test_sub_borrow_u64(),
        "sub_borrow_alias" => test_sub_borrow_u64_aliasing(),
        "mul_acc_u32" => test_mul_acc_u32(),
        "add_carry_u32" => test_add_carry_u32(),
        "dot_i16" => unsafe { test_dot_i16() },
        "dot_u8_i8" => unsafe { test_dot_u8_i8() },
        "dot_variants" => unsafe { test_dot_i8_u8_variants() },
        other => panic!("unknown mode {}", other),
    }
}
"""


def _compile_rust_to_ll(src: str, out_ll: Path, target_flags: Sequence[str]) -> str:
    rs_path = out_ll.with_suffix(".rs")
    rs_path.write_text(src)
    cmd = [
        "rustc",
        "--crate-type=lib",
        "-C",
        "opt-level=3",
        *target_flags,
        "--emit=llvm-ir",
        "-o",
        str(out_ll),
        str(rs_path),
    ]
    subprocess.run(cmd, check=True)
    return out_ll.read_text()


def _verify_and_compile_ll(ll_text: str, out_obj: Path) -> None:
    ll_path = out_obj.with_suffix(".ll")
    ll_path.write_text(ll_text)
    r = subprocess.run(
        [str(PARE_LLVM), "compile-ll", str(ll_path), "--verify", "-o", str(out_obj)],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise AssertionError(f"pare-llvm compile-ll --verify failed:\n{r.stderr}")


def _strip_feature(ll_text: str, feat: str) -> str:
    """Remove `+feat` (and add `-feat`) in every function attribute group."""
    def repl(m: re.Match) -> str:
        feats = [f for f in m.group(1).split(",") if f and f != f"+{feat}"]
        if f"-{feat}" not in feats:
            feats.append(f"-{feat}")
        return '"target-features"="' + ",".join(feats) + '"'

    return re.sub(r'"target-features"="([^"]*)"', repl, ll_text)


class MathIrSoundness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        table = build_crc32_table(0xEDB88320, reflected=True)
        row = ", ".join(f"i32 {v}" for v in table)
        cls.crc = f"""target triple = "x86_64-unknown-linux-gnu"
@t = internal constant [256 x i32] [{row}], align 4
define i32 @update(i32 %init, ptr %p, i64 %n, ptr %other) #0 {{
entry:
  %end = getelementptr i8, ptr %p, i64 %n
  br label %loop
loop:
  %crc = phi i32 [ %init, %entry ], [ %next, %loop ]
  %ptr = phi ptr [ %p, %entry ], [ %inc, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %inext = add i64 %i, 1
  %inc = getelementptr i8, ptr %ptr, i64 1
  %bp = getelementptr i8, ptr %p, i64 %i
  %byte = load i8, ptr %bp, align 1
  %low = trunc i32 %crc to i8
  %x = xor i8 %low, %byte
  %idx = zext i8 %x to i64
  %tp = getelementptr i32, ptr @t, i64 %idx
  %word = load i32, ptr %tp, align 4
  %shr = lshr i32 %crc, 8
  %next = xor i32 %word, %shr
  %done = icmp eq ptr %inc, %end
  br i1 %done, label %exit, label %loop
exit:
  %out = phi i32 [ %next, %loop ]
  ret i32 %out
}}
attributes #0 = {{ "target-features"="+avx2,+pclmul,+sse4.1,+vpclmulqdq" }}
"""

    def assert_rejected(self, text, reason):
        rw, sites, kernels, rejected = ir_rewrite.rewrite(text)
        self.assertEqual(rw, text)
        self.assertFalse(sites or kernels)
        self.assertIn(reason, str(rejected))

    def test_crc_immutable_table_and_exact_pointer_iv(self):
        self.assertTrue(ir_rewrite.rewrite(self.crc)[1])
        for storage in ("internal global", "weak constant", "linkonce_odr constant", "available_externally constant"):
            self.assert_rejected(self.crc.replace("internal constant", storage), "unknown CRC table")
        for offset in (4, 1024):
            self.assert_rejected(self.crc.replace("ptr @t,", f"ptr getelementptr (i8, ptr @t, i64 {offset}),"),
                                 "CRC table")
        for old, new in (("ptr %p, i64 %i", "ptr %other, i64 %i"), ("[ 0, %entry ]", "[ 1, %entry ]"),
                         ("add i64 %i, 1", "add i64 %i, 2")):
            self.assert_rejected(self.crc.replace(old, new), "differs from pointer IV")

    def test_crc_non_linear_cross_byte_terms(self):
        # This term is zero on every coordinate but changes a state
        # containing both bit 0 and bit 8.
        mutant = self.crc.replace("  %next = xor i32 %word, %shr", """  %step = xor i32 %word, %shr
  %a = and i32 %crc, 1
  %b = and i32 %crc, 256
  %pair = xor i32 %a, %b
  %any = icmp ne i32 %pair, 0
  %first = icmp ne i32 %a, 0
  %second = icmp ne i32 %b, 0
  %either = xor i1 %first, %second
  %both = xor i1 %any, %either
  %delta = select i1 %both, i32 305419896, i32 0
  %next = xor i32 %step, %delta""")
        self.assert_rejected(mutant, "non-GF(2)-linear")
        for op in ("or", "and", "mul", "add"):
            self.assert_rejected(mutant.replace("xor i32 %a, %b", f"{op} i32 %a, %b"), "non-GF(2)-linear")
        for pred in ("ne", "slt"):
            self.assert_rejected(mutant.replace("ne i32 %pair", f"{pred} i32 %crc"), "non-GF(2)-linear")

    def test_dot_addresses_advance_in_lockstep(self):
        dot = """target triple = "x86_64-unknown-linux-gnu"
define i32 @dot(ptr %a, ptr %b, i64 %n) #0 {
entry:
  br label %loop
loop:
  %sum = phi i32 [ 0, %entry ], [ %next, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %j = phi i64 [ 0, %entry ], [ %jnext, %loop ]
  %inext = add i64 %i, 1
  %jnext = add i64 %j, 1
  %pa = getelementptr i16, ptr %a, i64 %j
  %pb = getelementptr [2 x i8], ptr %b, i64 %j
  %x = load i16, ptr %pa, align 1
  %y = load i16, ptr %pb, align 1
  %xx = sext i16 %x to i32
  %yy = sext i16 %y to i32
  %prod = mul i32 %xx, %yy
  %next = add i32 %sum, %prod
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  %out = phi i32 [ %next, %loop ]
  ret i32 %out
}
attributes #0 = { "target-features"="+avx2" }
"""
        self.assertTrue(ir_rewrite.rewrite(dot)[1])
        for layout in ("e-i16:32", "e-p:64:64:64:32"):
            padded = f'target datalayout = "{layout}"\n' + dot
            self.assertEqual(ir_rewrite.rewrite(padded)[:3], (padded, [], {}))
        self.assert_rejected(dot.replace("getelementptr i16", "getelementptr i8"), "GEP stride")
        self.assert_rejected(dot.replace("add i64 %j, 1", "add i64 %j, 2"), "differs from trip")
        self.assert_rejected(dot.replace("%j = phi i64 [ 0", "%j = phi i64 [ 1"), "differs from trip")
        self.assert_rejected(dot.replace("i16", "i8"), "GEP stride")

    def test_feature_disables_are_transitive(self):
        for disabled in ("sse2", "ssse3", "sse4.1", "sse4.2", "avx", "avx2", "pclmul", "pclmulqdq"):
            with self.subTest(disabled=disabled):
                ir = self.crc.replace('+vpclmulqdq"', f'+vpclmulqdq,-{disabled}"')
                sites = ir_rewrite.rewrite(ir)[1]
                if disabled in {"sse4.2", "avx", "avx2"}:
                    self.assertEqual([site["width"] for site in sites], [64])
                else:
                    self.assertFalse(sites)
                if not disabled.startswith("pclmul"):
                    self.assertNotIn("avx2", features.enabled(f"+avx2,-{disabled}"))


class MathIrRewriteE2ETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(prefix="pare_ms_e2e_")
        cls.td = Path(cls._td.name)

        # 1. Compile native Rust kernels -> LLVM-23 IR -> rewrite -> pare-llvm compile-ll --verify
        cls.native_ll_raw = _compile_rust_to_ll(
            RUST_KERNELS_NATIVE, cls.td / "krn_native.ll", ["-C", "target-cpu=native"]
        )
        cls.native_ll_rw, cls.native_sites, cls.native_kernels, cls.native_rej = (
            ir_rewrite.rewrite(cls.native_ll_raw)
        )
        cls.native_obj = cls.td / "krn_native.o"
        _verify_and_compile_ll(cls.native_ll_rw, cls.native_obj)

        # 2. Compile SSE4.1+PCLMULQDQ (no AVX2 / no VPCLMULQDQ) fallback Rust kernels -> rewrite -> compile-ll
        cls.p64_ll_raw = _compile_rust_to_ll(
            RUST_KERNELS_PCLMUL64,
            cls.td / "krn_p64.ll",
            ["-C", "target-feature=+sse4.1,+pclmulqdq,-avx2,-vpclmulqdq"],
        )
        cls.p64_ll_rw, cls.p64_sites, cls.p64_kernels, cls.p64_rej = ir_rewrite.rewrite(
            cls.p64_ll_raw
        )
        cls.p64_obj = cls.td / "krn_p64.o"
        _verify_and_compile_ll(cls.p64_ll_rw, cls.p64_obj)

        # 3. Embed ALL rewritten certified hidden COMDAT kernels into leaves.o
        cls.all_kernels = {**cls.native_kernels, **cls.p64_kernels}
        cls.leaves_obj = cls.td / "pare_math_embedded.o"
        embed({sym: synth(spec) for sym, spec in cls.all_kernels.items()}, cls.leaves_obj)

        # 4. Link standalone native ELF driver binary with rewritten .o + leaves.o!
        driver_rs = cls.td / "driver.rs"
        driver_rs.write_text(RUST_DRIVER_MAIN)
        cls.driver_bin = cls.td / "driver_elf"
        subprocess.run(
            [
                "rustc",
                "-C",
                "opt-level=2",
                "-C",
                f"link-arg={cls.native_obj}",
                "-C",
                f"link-arg={cls.p64_obj}",
                "-C",
                f"link-arg={cls.leaves_obj}",
                "-o",
                str(cls.driver_bin),
                str(driver_rs),
            ],
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _run_driver(self, mode: str) -> None:
        r = subprocess.run([str(self.driver_bin), mode], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"driver mode={mode} failed:\n{r.stderr}\n{r.stdout}")

    def _site_for(self, fn_name: str, sites=None) -> dict:
        pool = self.native_sites if sites is None else sites
        matches = [s for s in pool if s["function"] == fn_name]
        self.assertTrue(matches, f"expected rewritten site for {fn_name}, got {[s['function'] for s in pool]}")
        return matches[0]

    # -----------------------------------------------------------------------
    # Group A: End-to-End Compiled Rust -> Linked ELF -> Native Execution
    # -----------------------------------------------------------------------

    def test_01_e2e_crc32_ieee_vpclmul128(self) -> None:
        s = self._site_for("krn_crc32_ieee")
        self.assertEqual(s["symbol"], "__pare_ms_crc32_ref_edb88320_128")
        self._run_driver("crc_ieee")

    def test_02_e2e_crc32c_castagnoli_vpclmul128(self) -> None:
        s = self._site_for("krn_crc32c")
        self.assertEqual(s["symbol"], "__pare_ms_crc32_ref_82f63b78_128")
        self._run_driver("crc_c")

    def test_03_e2e_crc32_bzip2_normal_be_vpclmul128(self) -> None:
        s = self._site_for("krn_crc32_bzip2")
        self.assertEqual(s["symbol"], "__pare_ms_crc32_norm_04c11db7_128")
        self._run_driver("crc_bzip2")

    def test_04_e2e_crc32_custom_poly_table_vpclmul128(self) -> None:
        s = self._site_for("krn_crc32_custom_poly")
        self.assertEqual(s["symbol"], "__pare_ms_crc32_ref_1edc6f41_128")
        self._run_driver("crc_custom")

    def test_05_e2e_crc32_random_poly_bit_loop_vpclmul128(self) -> None:
        s = self._site_for("krn_crc32_bit_random")
        self.assertEqual(s["symbol"], "__pare_ms_crc32_ref_a833982b_128")
        self._run_driver("crc_bit")
        # Also verify pure un-tabled bit-by-bit loop extraction directly (source_kind == "bit_loop")
        src = r"""
#[no_mangle] #[inline(never)]
pub fn pure_bit_crc(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 { (crc >> 1) ^ 0x992c_1a4c } else { crc >> 1 };
        }
    }
    crc
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ll = _compile_rust_to_ll(
                src, tdp / "bit.ll", ["-C", "target-cpu=native", "-C", "llvm-args=-disable-loop-idiom-all"]
            )
            rw, sites, _, _ = ir_rewrite.rewrite(ll)
            self.assertEqual(len(sites), 1)
            self.assertEqual(sites[0]["symbol"], "__pare_ms_crc32_ref_992c1a4c_128")
            self.assertEqual(sites[0]["source_kind"], "bit_loop")
            _verify_and_compile_ll(rw, tdp / "bit.o")

    def test_06_e2e_crc32_slice_by_4_vpclmul128(self) -> None:
        s = self._site_for("krn_crc32_slice4")
        self.assertEqual(s["symbol"], "__pare_ms_crc32_ref_edb88320_128")
        self._run_driver("crc_slice4")

    def test_07_e2e_crc32_pclmul64_fallback_native(self) -> None:
        s1 = self._site_for("krn_crc32_ieee_p64", self.p64_sites)
        s2 = self._site_for("krn_crc32_bzip2_p64", self.p64_sites)
        self.assertEqual(s1["symbol"], "__pare_ms_crc32_ref_edb88320_64")
        self.assertEqual(s2["symbol"], "__pare_ms_crc32_norm_04c11db7_64")
        self._run_driver("crc_p64")

    def test_08_e2e_crc32_prot_none_guard_pages(self) -> None:
        self._run_driver("crc_pages")

    def test_09_e2e_sub_borrow_u64_disjoint_and_lengths(self) -> None:
        s = self._site_for("krn_sub_borrow_u64")
        self.assertEqual(s["symbol"], "__pare_ms_adx_sub_borrow_u64")
        self._run_driver("sub_borrow_u64")

    def test_10_e2e_sub_borrow_u64_aliasing_traps(self) -> None:
        s = self._site_for("krn_sub_borrow_u64_raw")
        self.assertEqual(s["symbol"], "__pare_ms_adx_sub_borrow_u64")
        self._run_driver("sub_borrow_alias")

    def test_11_e2e_mul_acc_u32_and_aliasing(self) -> None:
        s = self._site_for("krn_mul_acc_u32_raw")
        self.assertEqual(s["symbol"], "__pare_ms_adx_mul_acc_u32")
        self._run_driver("mul_acc_u32")

    def test_12_e2e_add_carry_u32_and_aliasing(self) -> None:
        s = self._site_for("krn_add_carry_u32_raw")
        self.assertEqual(s["symbol"], "__pare_ms_adx_add_carry_u32")
        self._run_driver("add_carry_u32")

    def test_13_e2e_dot_i16_i32_overflow_trap(self) -> None:
        s = self._site_for("krn_dot_i16_i32")
        self.assertEqual(s["symbol"], "__pare_ms_avx2_dot_i16_i32")
        self._run_driver("dot_i16")

    def test_14_e2e_dot_u8_i8_i32_antisaturation_trap(self) -> None:
        s = self._site_for("krn_dot_u8_i8_i32")
        self.assertEqual(s["symbol"], "__pare_ms_avx2_dot_u8_i8_i32")
        self._run_driver("dot_u8_i8")

    def test_15_e2e_dot_i8_i8_and_u8_u8_i32(self) -> None:
        s1 = self._site_for("krn_dot_i8_i8_i32")
        s2 = self._site_for("krn_dot_u8_u8_i32")
        self.assertEqual(s1["symbol"], "__pare_ms_avx2_dot_i8_i8_i32")
        self.assertEqual(s2["symbol"], "__pare_ms_avx2_dot_u8_u8_i32")
        self._run_driver("dot_variants")

    def test_16_e2e_dot_scalar_unvectorized_and_nonzero_init(self) -> None:
        # Compile a scalar (non-auto-vectorized) i16 dot loop with non-zero initial accumulator!
        src = r"""
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn scalar_dot_i16(a: *const i16, b: *const i16, n: usize, mut acc: i32) -> i32 {
    for i in 0..n {
        acc = acc.wrapping_add((*a.add(i) as i32).wrapping_mul(*b.add(i) as i32));
    }
    acc
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ll = _compile_rust_to_ll(
                src, tdp / "sdot.ll", ["-C", "target-cpu=native", "-C", "llvm-args=-vectorize-loops=false"]
            )
            rw, sites, kernels, _ = ir_rewrite.rewrite(ll)
            self.assertEqual(len(sites), 1)
            self.assertEqual(sites[0]["symbol"], "__pare_ms_avx2_dot_i16_i32")
            self.assertFalse(sites[0].get("vectorized_source", False))
            _verify_and_compile_ll(rw, tdp / "sdot.o")

    def test_17_e2e_linked_elf_audit(self) -> None:
        audited = list(linked(self.driver_bin))
        syms = {row["symbol"] for row in audited}
        self.assertEqual(syms, set(self.all_kernels.keys()))
        for row in audited:
            self.assertEqual(row["proof"]["antt"]["axioms"], "none")
            self.assertEqual(row["proof"]["machine"], {"bitwuzla": "unsat", "z3": "unsat"})

    # -----------------------------------------------------------------------
    # Group B: Strict Per-Function ISA Feature-Gate Traps
    # -----------------------------------------------------------------------

    def test_18_feature_gate_no_vpclmul_falls_back_to_pclmul64(self) -> None:
        ir = _strip_feature(self.native_ll_raw, "vpclmulqdq")
        rw, sites, _, _ = ir_rewrite.rewrite(ir)
        crc_sites = [s for s in sites if "crc32" in s["symbol"]]
        self.assertGreaterEqual(len(crc_sites), 5)
        self.assertTrue(all(s["symbol"].endswith("_64") for s in crc_sites))
        with tempfile.TemporaryDirectory() as td:
            _verify_and_compile_ll(rw, Path(td) / "f18.o")

    def test_19_feature_gate_no_pclmul_skips_crc32(self) -> None:
        ir = _strip_feature(
            _strip_feature(_strip_feature(self.native_ll_raw, "vpclmulqdq"), "pclmulqdq"),
            "pclmul",
        )
        _, sites, _, _ = ir_rewrite.rewrite(ir)
        self.assertEqual([s for s in sites if "crc32" in s["symbol"]], [])

    def test_20_feature_gate_no_sse41_skips_pclmul64(self) -> None:
        ir = _strip_feature(_strip_feature(self.native_ll_raw, "vpclmulqdq"), "sse4.1")
        _, sites, _, _ = ir_rewrite.rewrite(ir)
        self.assertEqual([s for s in sites if "crc32" in s["symbol"]], [])

    def test_21_feature_gate_no_avx2_skips_vpclmul_and_dot(self) -> None:
        ir = _strip_feature(self.native_ll_raw, "avx2")
        _, sites, _, _ = ir_rewrite.rewrite(ir)
        self.assertEqual([s for s in sites if "avx2_dot" in s["symbol"]], [])
        crc_sites = [s for s in sites if "crc32" in s["symbol"]]
        self.assertTrue(all(s["symbol"].endswith("_64") for s in crc_sites))

    def test_22_feature_gate_no_adx_or_no_bmi2_skips_wide_math(self) -> None:
        for feat in ("adx", "bmi2"):
            ir = _strip_feature(self.native_ll_raw, feat)
            _, sites, _, _ = ir_rewrite.rewrite(ir)
            self.assertEqual(
                [s for s in sites if s["family"].startswith("adx_")],
                [],
                f"expected 0 adx sites without +{feat}",
            )

    def test_23_feature_gate_mixed_lto_per_function_isolation(self) -> None:
        # Two functions in the same module: one has +vpclmulqdq,+avx2, the other lacks both!
        src = r"""
static T: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 { c = if (c & 1) != 0 { (c >> 1) ^ 0xedb8_8320 } else { c >> 1 }; j += 1; }
        t[i] = c; i += 1;
    }
    t
};
#[no_mangle] #[inline(never)]
pub fn fn_fast(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data { crc = (crc >> 8) ^ T[((crc ^ (b as u32)) & 0xff) as usize]; }
    crc
}
#[no_mangle] #[inline(never)]
#[target_feature(enable = "sse2")]
pub unsafe fn fn_slow(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data { crc = (crc >> 8) ^ T[((crc ^ (b as u32)) & 0xff) as usize]; }
    crc
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ll = _compile_rust_to_ll(src, tdp / "mixed.ll", ["-C", "target-cpu=native"])
            # Force fn_slow's attribute group (or duplicate #0 -> #999 without pclmul/vpclmul)
            m_slow = re.search(r"(define [^\n]*@fn_slow\([^\n]*\) [^\n]*#)(\d+)", ll)
            self.assertIsNotNone(m_slow)
            assert m_slow is not None
            orig_grp = m_slow.group(2)
            orig_attr = re.search(rf"^attributes #{orig_grp} = \{{ (.*) \}}$", ll, re.M)
            assert orig_attr is not None
            stripped = _strip_feature(
                _strip_feature(_strip_feature(orig_attr.group(1), "vpclmulqdq"), "pclmulqdq"),
                "pclmul",
            )
            ll_mixed = ll[: m_slow.start(2)] + "999" + ll[m_slow.end(2) :] + f"\nattributes #999 = {{ {stripped} }}\n"
            rw, sites, _, _ = ir_rewrite.rewrite(ll_mixed)
            self.assertEqual([s["function"] for s in sites], ["fn_fast"])
            _verify_and_compile_ll(rw, tdp / "mixed.o")

    def test_24_feature_gate_inline_signature_attr_rejected(self) -> None:
        # Inject inline "target-features" directly onto a function signature -> fail-closed skip
        ll_bad = re.sub(
            r"(define [^\n]*@krn_crc32_ieee\([^\n]*\))",
            r'\1 "target-features"="+avx2,+vpclmulqdq"',
            self.native_ll_raw,
            count=1,
        )
        _, sites, _, _ = ir_rewrite.rewrite(ll_bad)
        self.assertEqual([s for s in sites if s["function"] == "krn_crc32_ieee"], [])

    # -----------------------------------------------------------------------
    # Group C: Adversarial Semantic & Proof-Boundary Traps
    # -----------------------------------------------------------------------

    def test_25_adversarial_corrupted_crc_table_single_bit_flip(self) -> None:
        # Corrupt 1 single bit in IEEE_T's constant byte string!
        m = re.search(r'(@[^\s=]*IEEE_T[^\s=]* = [^\n]*\[1024 x i8\] c")([^"]+)(")', self.native_ll_raw)
        if m is None:
            # Fallback: find any 1024-byte CRC table in native_ll_raw
            m = re.search(r'(@[^\s=]+ = [^\n]*\[1024 x i8\] c")([^"]+)(")', self.native_ll_raw)
        self.assertIsNotNone(m)
        assert m is not None
        raw_bytes = bytearray(llvm_cstr.decode(m.group(2)))
        raw_bytes[137] ^= 0x01  # flip 1 bit in entry 34!
        corrupted_cstr = "".join(f"\\{b:02X}" for b in raw_bytes)
        bad_ll = self.native_ll_raw[: m.start(2)] + corrupted_cstr + self.native_ll_raw[m.end(2) :]
        _, sites, _, _ = ir_rewrite.rewrite(bad_ll)
        # The corrupted table MUST be rejected!
        self.assertLess(
            len([s for s in sites if "crc32" in s["symbol"]]),
            len([s for s in self.native_sites if "crc32" in s["symbol"]]),
        )

    def test_26_adversarial_corrupted_slice_by_4_higher_slice(self) -> None:
        # Keep slice 0 intact, flip 1 bit in slice 2 of SLICE4_IEEE_T (offset 2048+55)!
        # The slice-by-4 main loop (which reads slice 2 & 3) MUST be rejected; only the
        # uncorrupted slice-0 tail loop (if any) can remain valid.
        orig_slice4_sites = [s for s in self.native_sites if s["function"] == "krn_crc32_slice4"]
        self.assertGreaterEqual(len(orig_slice4_sites), 1)
        m = re.search(r'(@[^\s=]+ = [^\n]*\[4096 x i8\] c")([^"]+)(")', self.native_ll_raw)
        self.assertIsNotNone(m)
        assert m is not None
        raw_bytes = bytearray(llvm_cstr.decode(m.group(2)))
        raw_bytes[2048 + 55] ^= 0x80
        corrupted_cstr = "".join(f"\\{b:02X}" for b in raw_bytes)
        bad_ll = self.native_ll_raw[: m.start(2)] + corrupted_cstr + self.native_ll_raw[m.end(2) :]
        _, sites, _, _ = ir_rewrite.rewrite(bad_ll)
        bad_slice4_sites = [s for s in sites if s["function"] == "krn_crc32_slice4"]
        # None of the remaining sites may claim slice-by-4 (slices=4) or rewrite the corrupted loop!
        for s in bad_slice4_sites:
            for pf in s["proofs"]:
                if isinstance(pf, dict) and "crc32_table_gf2" in str(pf.get("property", "")):
                    self.assertNotIn("slices=4", str(pf["property"]))
        self.assertLess(len(bad_slice4_sites), len(orig_slice4_sites))

    def test_27_adversarial_non_crc_xor_loop_rejected(self) -> None:
        src = r"""
#[no_mangle] #[inline(never)]
pub fn not_a_crc(mut h: u32, data: &[u8]) -> u32 {
    for &b in data {
        h = (h ^ (b as u32)).wrapping_mul(0x0100_0193);
    }
    h
}
"""
        with tempfile.TemporaryDirectory() as td:
            ll = _compile_rust_to_ll(src, Path(td) / "fnv.ll", ["-C", "target-cpu=native"])
            _, sites, _, _ = ir_rewrite.rewrite(ll)
            self.assertEqual(sites, [])

    def test_28_adversarial_saturating_or_wrong_dot_rejected(self) -> None:
        src = r"""
#[no_mangle] #[inline(never)]
pub fn sat_dot_i16(a: &[i16], b: &[i16]) -> i32 {
    let mut acc = 0i32;
    for (&x, &y) in a.iter().zip(b) {
        acc = acc.saturating_add((x as i32) * (y as i32));
    }
    acc
}
#[no_mangle] #[inline(never)]
pub fn unsigned_dot_u16(a: &[u16], b: &[u16]) -> i32 {
    let mut acc = 0i32;
    for (&x, &y) in a.iter().zip(b) {
        acc = acc.wrapping_add((x as i32).wrapping_mul(y as i32));
    }
    acc
}
"""
        with tempfile.TemporaryDirectory() as td:
            ll = _compile_rust_to_ll(src, Path(td) / "baddot.ll", ["-C", "target-cpu=native"])
            _, sites, _, _ = ir_rewrite.rewrite(ll)
            self.assertEqual(sites, [])

    def test_vector_dot_index_width_and_parameter_noalias(self):
        self.assertTrue(self._site_for("krn_dot_i16_i32").get("vectorized_source"))
        # Change only the indexed GEPs. Constant byte offsets used for
        # additional chunks retain the original vector width.
        ir, count = re.subn(r"(getelementptr (?:inbounds )?(?:nuw )?)\[2 x i8\](, ptr %[ab], i64 %index)",
                            r"\1i8\2", self.native_ll_raw)
        self.assertGreater(count, 0)
        self.assertFalse(any(s["function"] == "krn_dot_i16_i32" and s.get("vectorized_source")
                             for s in ir_rewrite.rewrite(ir)[1]))
        mac = self._site_for("krn_mul_acc_u32_raw")
        self.assertFalse(mac["noalias_parameters"])
        ir = re.sub(r"(ptr )(?=[^,()]*captures\(none\) %(?:dst|src),)", r"\1noalias ", self.native_ll_raw)
        self.assertTrue(self._site_for("krn_mul_acc_u32_raw", ir_rewrite.rewrite(ir)[1])["noalias_parameters"])

    def test_29_adversarial_wrong_borrow_semantics_rejected(self) -> None:
        src = r"""
#[no_mangle] #[inline(never)]
pub fn bad_borrow_drops_in(a: &mut [u64], b: &[u64]) -> bool {
    let mut br = false;
    for (x, y) in a.iter_mut().zip(b) {
        let (d, b1) = x.overflowing_sub(*y);
        *x = d;
        br ^= b1; // NOT carry-propagating borrow!
    }
    br
}
"""
        with tempfile.TemporaryDirectory() as td:
            ll = _compile_rust_to_ll(src, Path(td) / "badbr.ll", ["-C", "target-cpu=native"])
            _, sites, _, _ = ir_rewrite.rewrite(ll)
            self.assertEqual(sites, [])

    def test_30_adversarial_tampered_antt_cert_seal_fails_closed(self) -> None:
        spec = WideMathSpec("adx_sub_borrow_u64")
        k = synth(spec)
        orig_certs = dict(proof.CERTS)
        try:
            proof.CERTS["adx_sub_borrow_u64"] = (
                orig_certs["adx_sub_borrow_u64"][0],
                "0" * 64,
            )
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                attestation(k, spec)
        finally:
            proof.CERTS.update(orig_certs)

    def test_31_adversarial_tampered_disk_cache_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            old = os.environ.get("PARE_CACHE")
            os.environ["PARE_CACHE"] = td
            try:
                spec = DotSpec(16, 16, True, True)
                info = certify(spec)
                self.assertFalse(info["cache_hit"])
                cache_files = list((Path(td) / "math_synth").glob("*.json"))
                self.assertEqual(len(cache_files), 1)
                # Tamper 1 byte in cached JSON -> MUST raise ValueError!
                raw = cache_files[0].read_bytes()
                cache_files[0].write_bytes(raw.replace(b'"none"', b'"fake"'))
                with self.assertRaisesRegex(ValueError, "invalid MathSynth proof cache"):
                    certify(spec)
            finally:
                if old is None:
                    os.environ.pop("PARE_CACHE", None)
                else:
                    os.environ["PARE_CACHE"] = old

    def test_32_adversarial_tampered_linked_elf_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tampered = Path(td) / "driver_tampered"
            data = bytearray(self.driver_bin.read_bytes())
            k = synth(WideMathSpec("adx_sub_borrow_u64"))
            pos = data.find(k.code_bytes)
            self.assertNotEqual(pos, -1)
            data[pos + 4] ^= 0xFF
            tampered.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "unexpected linked math kernel bytes"):
                list(linked(tampered))

    def test_33_proof_certify_warm_cache_sub_millisecond_and_parallel_safe(self) -> None:
        spec = WideMathSpec("adx_sub_borrow_u64")
        # Ensure warm
        certify(spec)
        t0 = time.perf_counter()
        info = certify(spec)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(info["cache_hit"])
        self.assertEqual(info["antt"]["axioms"], "none")
        self.assertLess(elapsed_ms, 5.0, f"warm certify too slow: {elapsed_ms:.2f} ms")
        # Concurrent parallel certifies (simulating parallel Cargo builds!)
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(certify, [spec] * 12))
        self.assertTrue(all(r["cache_hit"] and r["antt"]["axioms"] == "none" for r in results))

    def test_34_idempotency_and_non_x86_triple_skip(self) -> None:
        rw2, sites2, kernels2, _ = ir_rewrite.rewrite(self.native_ll_rw)
        self.assertEqual(sites2, [])
        self.assertEqual(kernels2, {})
        self.assertEqual(rw2, self.native_ll_rw)
        arm_ir = self.native_ll_raw.replace("x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu")
        rw3, sites3, _, _ = ir_rewrite.rewrite(arm_ir)
        self.assertEqual(sites3, [])
        self.assertEqual(rw3, arm_ir)

    # -----------------------------------------------------------------------
    # Group D: Real Train-50 Harvested `.ll` Regression Tests (Train-50 ONLY!)
    # -----------------------------------------------------------------------

    def test_35_train50_crc32fast_snappy_claxon_rewrite_and_verify(self) -> None:
        targets = [
            (TRAIN25_DIR / "crc32fast", "__pare_ms_crc32_ref_edb88320_128"),
            (TRAIN25_DIR / "rust-snappy", "__pare_ms_crc32_ref_82f63b78_128"),
            (TRAIN50_EXTRA_DIR / "claxon", "__pare_ms_crc32_norm_04c11db7_128"),
        ]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            for crate_dir, expected_sym in targets:
                if not crate_dir.is_dir():
                    self.skipTest(f"Train-50 harvest dir missing: {crate_dir}")
                found_sym = False
                for ll_path in sorted(crate_dir.rglob("*.ll")):
                    txt = ll_path.read_text(errors="ignore")
                    rw, sites, _, _ = ir_rewrite.rewrite(txt)
                    if any(s["symbol"] == expected_sym for s in sites):
                        _verify_and_compile_ll(rw, tdp / f"{crate_dir.name}_{ll_path.stem}.o")
                        found_sym = True
                        break
                self.assertTrue(found_sym, f"expected {expected_sym} in Train-50 {crate_dir.name}")

    def test_36_train50_num_bigint_sub_borrow_u64_rewrite_and_verify(self) -> None:
        crate_dir = TRAIN50_EXTRA_DIR / "num-bigint"
        if not crate_dir.is_dir():
            self.skipTest(f"Train-50 harvest dir missing: {crate_dir}")
        found = 0
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            for ll_path in sorted(crate_dir.rglob("*.ll")):
                txt = ll_path.read_text(errors="ignore")
                rw, sites, _, _ = ir_rewrite.rewrite(txt)
                sub_sites = [s for s in sites if s["symbol"] == "__pare_ms_adx_sub_borrow_u64"]
                if sub_sites:
                    _verify_and_compile_ll(rw, tdp / f"{ll_path.stem}.o")
                    found += len(sub_sites)
                    break
        self.assertGreater(found, 0, "expected adx_sub_borrow_u64 sites in Train-50 num-bigint")


if __name__ == "__main__":
    unittest.main(verbosity=2)
