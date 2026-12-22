"""Native execution, PROT_NONE guard-page verification, uiCA RKL, callgrind Ir, and paired CPU-0 benchmarks."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import mmap
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

from pare_x86_core.elf import rust_global_asm

from .gf2_math import (
    build_crc32_table,
    crc32_normal_reference,
    crc32_reflected_reference,
    crc64_reflected_reference,
)
from .synth import (
    MathKernel,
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
)

UICA_PY = Path("/home/micah/work/pare-ood/ext_tools/uiCA/uiCA.py")

_LIBC = ctypes.CDLL("libc.so.6")
_LIBC.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_LIBC.mprotect.restype = ctypes.c_int
_PROT_NONE = 0
_PROT_READ = 1
_PROT_WRITE = 2
_PROT_EXEC = 4


class _U128Ret(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint64), ("hi", ctypes.c_uint64)]


class ExecutableKernel:
    """Maps a MathKernel's exact raw machine-code bytes into an executable page."""

    def __init__(self, kernel: MathKernel) -> None:
        self.kernel = kernel
        ps = mmap.PAGESIZE
        alloc = ((len(kernel.code_bytes) + ps - 1) // ps) * ps
        self._buf = mmap.mmap(-1, alloc, prot=_PROT_READ | _PROT_WRITE | _PROT_EXEC)
        self._buf.write(kernel.code_bytes)
        self._addr = ctypes.addressof(ctypes.c_char.from_buffer(self._buf))
        fam = kernel.family
        if fam in ("adx_sub_borrow_u64",):
            self.fn = ctypes.CFUNCTYPE(
                ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64
            )(self._addr)
        elif fam in ("adx_sub_borrow_u32", "adx_add_carry_u32"):
            self.fn = ctypes.CFUNCTYPE(
                ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32
            )(self._addr)
        elif fam == "adx_mul_acc_u32":
            self.fn = ctypes.CFUNCTYPE(
                ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_uint32
            )(self._addr)
        elif fam in ("adx_add_carry_3slice_u64", "adx_sub_borrow_3slice_u64"):
            self.fn = ctypes.CFUNCTYPE(
                ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64
            )(self._addr)
        elif fam in ("adx_add_carry_3slice_u32", "adx_sub_borrow_3slice_u32"):
            self.fn = ctypes.CFUNCTYPE(
                ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32
            )(self._addr)
        elif fam == "comba_2x_mul_acc_u64":
            self.fn = ctypes.CFUNCTYPE(
                _U128Ret, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t
            )(self._addr)
        elif fam in (
            "pclmul_crc32_reflected", "vpclmul_crc32_reflected",
            "pclmul_crc32_normal", "vpclmul_crc32_normal",
        ):
            self.fn = ctypes.CFUNCTYPE(
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t
            )(self._addr)
        elif fam == "pclmul_crc64_reflected":
            self.fn = ctypes.CFUNCTYPE(
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t
            )(self._addr)
        elif fam.startswith("avx2_dot_"):
            self.fn = ctypes.CFUNCTYPE(
                ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t
            )(self._addr)
        else:
            raise ValueError(f"unsupported kernel family: {fam}")

    def close(self) -> None:
        self._buf.close()

    def __enter__(self) -> "ExecutableKernel":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def _alloc_guarded_page() -> Tuple[mmap.mmap, int]:
    """Allocate 2 pages: page 0 is RW, page 1 is PROT_NONE guard page."""
    ps = mmap.PAGESIZE
    buf = mmap.mmap(-1, 2 * ps, prot=_PROT_READ | _PROT_WRITE)
    base = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    rc = _LIBC.mprotect(ctypes.c_void_p(base + ps), ps, _PROT_NONE)
    if rc != 0:
        buf.close()
        raise OSError(f"mprotect PROT_NONE failed: {rc}")
    return buf, base


def run_guard_page_test_crc(
    kernel: MathKernel,
    poly: int,
    *,
    reflected: bool,
    bits: int = 32,
    max_len: int = 260,
) -> Dict[str, int]:
    """Place every input buffer flush against a PROT_NONE guard page and run natively."""
    ps = mmap.PAGESIZE
    buf, base = _alloc_guarded_page()
    rng = random.Random(2026)
    checks = 0
    try:
        with ExecutableKernel(kernel) as ek:
            for n in range(max_len + 1):
                start_off = ps - n
                data = rng.randbytes(n)
                if n > 0:
                    buf[start_off : ps] = data
                init = rng.getrandbits(bits)
                got = ek.fn(init, base + start_off, n)
                if bits == 32:
                    exp = (
                        crc32_reflected_reference(init, data, poly)
                        if reflected
                        else crc32_normal_reference(init, data, poly)
                    )
                else:
                    exp = crc64_reflected_reference(init, data, poly)
                if got != exp:
                    raise AssertionError(
                        f"guard-page CRC mismatch for {kernel.symbol} n={n}: got={hex(got)} exp={hex(exp)}"
                    )
                checks += 1
    finally:
        buf.close()
    return {"checks": checks, "max_len": max_len, "guard_page_faults": 0}


def run_guard_page_test_dot(
    kernel: MathKernel,
    max_len: int = 140,
) -> Dict[str, int]:
    """Place BOTH input slices flush against PROT_NONE guard pages and run natively."""
    ps = mmap.PAGESIZE
    buf_a, base_a = _alloc_guarded_page()
    buf_b, base_b = _alloc_guarded_page()
    a_bits = int(kernel.metadata["a_bits"])
    a_signed = bool(kernel.metadata["a_signed"])
    b_signed = bool(kernel.metadata["b_signed"])
    elem_bytes = a_bits // 8
    rng = random.Random(2027)
    checks = 0
    try:
        with ExecutableKernel(kernel) as ek:
            for n in range(max_len + 1):
                nbytes = n * elem_bytes
                off = ps - nbytes
                if a_bits == 16:
                    vals_a = [rng.randint(-32768, 32767) for _ in range(n)]
                    vals_b = [rng.randint(-32768, 32767) for _ in range(n)]
                    raw_a = b"".join(int(v & 0xFFFF).to_bytes(2, "little") for v in vals_a)
                    raw_b = b"".join(int(v & 0xFFFF).to_bytes(2, "little") for v in vals_b)
                else:
                    vals_a = [rng.randint(-128, 127) if a_signed else rng.randint(0, 255) for _ in range(n)]
                    vals_b = [rng.randint(-128, 127) if b_signed else rng.randint(0, 255) for _ in range(n)]
                    raw_a = bytes(v & 0xFF for v in vals_a)
                    raw_b = bytes(v & 0xFF for v in vals_b)
                if nbytes > 0:
                    buf_a[off : ps] = raw_a
                    buf_b[off : ps] = raw_b
                got = ek.fn(base_a + off, base_b + off, n) & 0xFFFFFFFF
                exp = sum(x * y for x, y in zip(vals_a, vals_b)) & 0xFFFFFFFF
                if got != exp:
                    raise AssertionError(
                        f"guard-page dot mismatch for {kernel.symbol} n={n}: got={hex(got)} exp={hex(exp)}"
                    )
                checks += 1
    finally:
        buf_a.close()
        buf_b.close()
    return {"checks": checks, "max_len": max_len, "guard_page_faults": 0}


def run_guard_page_test_wide_math(
    kernel: MathKernel,
    max_len: int = 35,
) -> Dict[str, int]:
    """Place ALL limb buffers flush against PROT_NONE guard pages and run natively."""
    ps = mmap.PAGESIZE
    buf_dst, base_dst = _alloc_guarded_page()
    buf_src, base_src = _alloc_guarded_page()
    w = int(kernel.metadata["limb_bits"])
    stride = w // 8
    mask = (1 << w) - 1
    fam = kernel.family
    rng = random.Random(2028)
    checks = 0
    try:
        with ExecutableKernel(kernel) as ek:
            for n in range(max_len + 1):
                nbytes = n * stride
                off = ps - nbytes
                a = [rng.getrandbits(w) for _ in range(n)]
                b = [rng.getrandbits(w) for _ in range(n)]
                raw_a = b"".join(v.to_bytes(stride, "little") for v in a)
                raw_b = b"".join(v.to_bytes(stride, "little") for v in b)
                if nbytes > 0:
                    buf_dst[off : ps] = raw_a
                    buf_src[off : ps] = raw_b
                if fam in ("adx_sub_borrow_u64", "adx_sub_borrow_u32", "adx_add_carry_u32"):
                    cin = rng.randint(0, 1)
                    got_c = ek.fn(base_dst + off, base_src + off, n, cin)
                    c = cin
                    exp_a = []
                    for i in range(n):
                        if "sub" in fam:
                            d = a[i] - b[i] - c
                            c = 1 if d < 0 else 0
                            exp_a.append(d & mask)
                        else:
                            s = a[i] + b[i] + c
                            c = s >> w
                            exp_a.append(s & mask)
                    got_bytes = bytes(buf_dst[off : ps]) if nbytes else b""
                    got_a = [int.from_bytes(got_bytes[i * stride : (i + 1) * stride], "little") for i in range(n)]
                    assert got_c == c and got_a == exp_a
                elif fam == "adx_mul_acc_u32":
                    cmul = rng.getrandbits(32)
                    cin = rng.getrandbits(32)
                    got_c = ek.fn(base_dst + off, base_src + off, cmul, n, cin)
                    c = cin
                    exp_a = []
                    for i in range(n):
                        t = a[i] + b[i] * cmul + c
                        exp_a.append(t & 0xFFFFFFFF)
                        c = t >> 32
                    got_bytes = bytes(buf_dst[off : ps]) if nbytes else b""
                    got_a = [int.from_bytes(got_bytes[i * 4 : (i + 1) * 4], "little") for i in range(n)]
                    assert got_c == c and got_a == exp_a
                elif fam == "comba_2x_mul_acc_u64":
                    c0 = rng.getrandbits(64)
                    c1 = rng.getrandbits(64)
                    got = ek.fn(base_dst + off, base_src + off, c0, c1, n)
                    got_bytes = bytes(buf_dst[off : ps]) if nbytes else b""
                    got_a = [int.from_bytes(got_bytes[i * 8 : (i + 1) * 8], "little") for i in range(n)]
                    a_int = sum(v << (64 * i) for i, v in enumerate(a))
                    b_int = sum(v << (64 * i) for i, v in enumerate(b))
                    exp_int = a_int + b_int * (c0 + (c1 << 64))
                    got_int = sum(v << (64 * i) for i, v in enumerate(got_a)) + ((got.lo + (got.hi << 64)) << (64 * n))
                    assert got_int == exp_int
                checks += 1
    finally:
        buf_dst.close()
        buf_src.close()
    return {"checks": checks, "max_len": max_len, "guard_page_faults": 0}


# ===========================================================================
# uiCA RKL Microarchitectural Cost Analysis
# ===========================================================================

@dataclass(frozen=True)
class UiCAResult:
    arch: str
    elements_per_iter: int
    cycles_per_iter: float
    cycles_per_element: float
    bottleneck: str


def evaluate_loop_uica(
    asm_body: str,
    *,
    elements_per_iter: int,
    arch: str = "RKL",
    uica_py: Path = UICA_PY,
) -> UiCAResult:
    with tempfile.TemporaryDirectory() as td:
        s_path = os.path.join(td, "loop.s")
        o_path = os.path.join(td, "loop.o")
        src = (
            ".intel_syntax noprefix\n"
            ".text\n"
            ".globl pare_uica_loop\n"
            "pare_uica_loop:\n"
            + asm_body
            + "\n"
        )
        with open(s_path, "w") as f:
            f.write(src)
        subprocess.check_call(["as", "--64", s_path, "-o", o_path])
        out = subprocess.check_output(["python3", str(uica_py), o_path, "-arch", arch], text=True)
    m_tp = re.search(r"Throughput \(in cycles per iteration\):\s*([0-9.]+)", out)
    if not m_tp:
        raise RuntimeError(f"failed to parse uiCA throughput:\n{out}")
    cpi = float(m_tp.group(1))
    m_bn = re.search(r"Bottleneck:\s*(.+)", out)
    bn = m_bn.group(1).strip() if m_bn else "unknown"
    return UiCAResult(
        arch=arch,
        elements_per_iter=elements_per_iter,
        cycles_per_iter=cpi,
        cycles_per_element=round(cpi / elements_per_iter, 4),
        bottleneck=bn,
    )


# ===========================================================================
# Full Rust (LLVM 23 -O3 -C target-cpu=native) vs Synthesized Benchmarks
# ===========================================================================

def _build_rust_benchmark_source() -> str:
    k_crc_ref_64 = synth_pclmul_crc32_reflected(0xedb88320, use_vpclmul=False)
    k_crc_ref_128 = synth_pclmul_crc32_reflected(0xedb88320, use_vpclmul=True)
    k_crc_norm_64 = synth_pclmul_crc32_normal(0x04c11db7, use_vpclmul=False)
    k_crc_norm_128 = synth_pclmul_crc32_normal(0x04c11db7, use_vpclmul=True)
    k_sub64 = synth_adx_sub_borrow_u64(8)
    k_mac32 = synth_adx_mul_acc_u32(8)
    k_dot16 = synth_avx2_dot_i16_i32(4)
    k_dot_u8i8 = synth_avx2_dot_i8_i32(a_signed=False, b_signed=True, unroll=4)

    tbl_ieee = build_crc32_table(0xedb88320, reflected=True)
    tbl_bzip2 = build_crc32_table(0x04c11db7, reflected=False)

    # Build slice-by-4 IEEE table
    t0 = list(tbl_ieee)
    t1 = [((v >> 8) ^ t0[v & 0xFF]) for v in t0]
    t2 = [((v >> 8) ^ t0[v & 0xFF]) for v in t1]
    t3 = [((v >> 8) ^ t0[v & 0xFF]) for v in t2]

    def fmt_arr(arr):
        return "[" + ", ".join(f"0x{x:08x}u32" for x in arr) + "]"

    asms = "\n".join(
        rust_global_asm(k)
        for k in (
            k_crc_ref_64, k_crc_ref_128, k_crc_norm_64, k_crc_norm_128,
            k_sub64, k_mac32, k_dot16, k_dot_u8i8,
        )
    )

    return f"""
use std::hint::black_box;
use std::time::Instant;

{asms}

extern "C" {{
    fn {k_crc_ref_64.symbol}(crc: u32, buf: *const u8, len: usize) -> u32;
    fn {k_crc_ref_128.symbol}(crc: u32, buf: *const u8, len: usize) -> u32;
    fn {k_crc_norm_64.symbol}(crc: u32, buf: *const u8, len: usize) -> u32;
    fn {k_crc_norm_128.symbol}(crc: u32, buf: *const u8, len: usize) -> u32;
    fn {k_sub64.symbol}(dst: *mut u64, src: *const u64, len: usize, borrow_in: u64) -> u64;
    fn {k_mac32.symbol}(acc: *mut u32, b: *const u32, c: u32, len: usize, carry_in: u32) -> u32;
    fn {k_dot16.symbol}(a: *const i16, b: *const i16, len: usize) -> i32;
    fn {k_dot_u8i8.symbol}(a: *const u8, b: *const i8, len: usize) -> i32;
}}

static T_IEEE: [u32; 256] = {fmt_arr(tbl_ieee)};
static T_IEEE_S4: [[u32; 256]; 4] = [
    {fmt_arr(t0)},
    {fmt_arr(t1)},
    {fmt_arr(t2)},
    {fmt_arr(t3)},
];
static T_BZIP2: [u32; 256] = {fmt_arr(tbl_bzip2)};

#[inline(never)]
fn llvm23_crc32_ieee_tbl(mut crc: u32, data: &[u8]) -> u32 {{
    for &b in data {{
        crc = T_IEEE[((crc ^ (b as u32)) & 0xff) as usize] ^ (crc >> 8);
    }}
    crc
}}

#[inline(never)]
fn llvm23_crc32_ieee_slice4(mut crc: u32, data: &[u8]) -> u32 {{
    let mut chunks = data.chunks_exact(4);
    for ch in &mut chunks {{
        let w = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) ^ crc;
        crc = T_IEEE_S4[3][(w & 0xff) as usize]
            ^ T_IEEE_S4[2][((w >> 8) & 0xff) as usize]
            ^ T_IEEE_S4[1][((w >> 16) & 0xff) as usize]
            ^ T_IEEE_S4[0][((w >> 24) & 0xff) as usize];
    }}
    for &b in chunks.remainder() {{
        crc = T_IEEE[((crc ^ (b as u32)) & 0xff) as usize] ^ (crc >> 8);
    }}
    crc
}}

#[inline(never)]
fn llvm23_crc32_bzip2_tbl(mut crc: u32, data: &[u8]) -> u32 {{
    for &b in data {{
        crc = T_BZIP2[(((crc >> 24) ^ (b as u32)) & 0xff) as usize] ^ (crc << 8);
    }}
    crc
}}

#[inline(never)]
fn llvm23_sub_borrow_u64(dst: &mut [u64], src: &[u64], mut borrow: u8) -> u64 {{
    let n = dst.len().min(src.len());
    for i in 0..n {{
        unsafe {{
            borrow = core::arch::x86_64::_subborrow_u64(borrow, dst[i], src[i], &mut dst[i]);
        }}
    }}
    borrow as u64
}}

#[inline(never)]
fn llvm23_mul_acc_u32(acc: &mut [u32], b: &[u32], c: u32, mut carry: u32) -> u32 {{
    let n = acc.len().min(b.len());
    for i in 0..n {{
        let t = (acc[i] as u64) + (b[i] as u64) * (c as u64) + (carry as u64);
        acc[i] = t as u32;
        carry = (t >> 32) as u32;
    }}
    carry
}}

#[inline(never)]
fn llvm23_dot_i16_i32(a: &[i16], b: &[i16]) -> i32 {{
    let n = a.len().min(b.len());
    let mut sum: i32 = 0;
    for i in 0..n {{
        sum = sum.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32));
    }}
    sum
}}

#[inline(never)]
fn llvm23_dot_u8_i8_i32(a: &[u8], b: &[i8]) -> i32 {{
    let n = a.len().min(b.len());
    let mut sum: i32 = 0;
    for i in 0..n {{
        sum = sum.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32));
    }}
    sum
}}

fn main() {{
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("wall");
    let bench_name = args.get(2).map(|s| s.as_str()).unwrap_or("all");

    let n_bytes = 65536usize;
    let buf: Vec<u8> = (0..n_bytes).map(|i| ((i.wrapping_mul(131) ^ (i >> 3)) & 0xff) as u8).collect();
    let n_u64 = 4096usize;
    let src_u64: Vec<u64> = (0..n_u64).map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ 0xdeadbeef).collect();
    let dst_u64_init: Vec<u64> = (0..n_u64).map(|i| (i as u64).wrapping_mul(0xbf58476d1ce4e5b9) ^ 0x12345678).collect();
    let n_u32 = 4096usize;
    let b_u32: Vec<u32> = (0..n_u32).map(|i| (i as u32).wrapping_mul(2654435761) ^ 0x55aa55aa).collect();
    let acc_u32_init: Vec<u32> = (0..n_u32).map(|i| (i as u32).wrapping_mul(2246822519) ^ 0x11223344).collect();
    let n_dot = 16384usize;
    let a_i16: Vec<i16> = (0..n_dot).map(|i| ((i.wrapping_mul(37) % 65536) as i32 - 32768) as i16).collect();
    let b_i16: Vec<i16> = (0..n_dot).map(|i| ((i.wrapping_mul(53) % 65536) as i32 - 32768) as i16).collect();
    let a_u8: Vec<u8> = (0..n_dot).map(|i| (i.wrapping_mul(29) & 0xff) as u8).collect();
    let b_i8: Vec<i8> = (0..n_dot).map(|i| ((i.wrapping_mul(43) & 0xff) as i32 - 128) as i8).collect();

    // Bit-exactness self-check on every single kernel!
    let c_ref_tbl = llvm23_crc32_ieee_tbl(0xffffffff, &buf);
    let c_ref_s4 = llvm23_crc32_ieee_slice4(0xffffffff, &buf);
    let c_ref_64 = unsafe {{ {k_crc_ref_64.symbol}(0xffffffff, buf.as_ptr(), buf.len()) }};
    assert_eq!(c_ref_tbl, c_ref_s4);
    assert_eq!(c_ref_tbl, c_ref_64);
    if mode != "ir" {{
        let c_ref_128 = unsafe {{ {k_crc_ref_128.symbol}(0xffffffff, buf.as_ptr(), buf.len()) }};
        assert_eq!(c_ref_tbl, c_ref_128);
    }}

    let c_bz_tbl = llvm23_crc32_bzip2_tbl(0xffffffff, &buf);
    let c_bz_64 = unsafe {{ {k_crc_norm_64.symbol}(0xffffffff, buf.as_ptr(), buf.len()) }};
    assert_eq!(c_bz_tbl, c_bz_64);
    if mode != "ir" {{
        let c_bz_128 = unsafe {{ {k_crc_norm_128.symbol}(0xffffffff, buf.as_ptr(), buf.len()) }};
        assert_eq!(c_bz_tbl, c_bz_128);
    }}

    let mut d1 = dst_u64_init.clone();
    let mut d2 = dst_u64_init.clone();
    let b1 = llvm23_sub_borrow_u64(&mut d1, &src_u64, 1);
    let b2 = unsafe {{ {k_sub64.symbol}(d2.as_mut_ptr(), src_u64.as_ptr(), n_u64, 1) }};
    assert_eq!(b1, b2);
    assert_eq!(d1, d2);

    let mut m1 = acc_u32_init.clone();
    let mut m2 = acc_u32_init.clone();
    let mc1 = llvm23_mul_acc_u32(&mut m1, &b_u32, 0x9e3779b9, 7);
    let mc2 = unsafe {{ {k_mac32.symbol}(m2.as_mut_ptr(), b_u32.as_ptr(), 0x9e3779b9, n_u32, 7) }};
    assert_eq!(mc1, mc2);
    assert_eq!(m1, m2);

    let di1 = llvm23_dot_i16_i32(&a_i16, &b_i16);
    let di2 = unsafe {{ {k_dot16.symbol}(a_i16.as_ptr(), b_i16.as_ptr(), n_dot) }};
    assert_eq!(di1, di2);

    let du1 = llvm23_dot_u8_i8_i32(&a_u8, &b_i8);
    let du2 = unsafe {{ {k_dot_u8i8.symbol}(a_u8.as_ptr(), b_i8.as_ptr(), n_dot) }};
    assert_eq!(du1, du2);

    if mode == "ir" {{
        let iters = 20usize;
        match bench_name {{
            "crc32_ieee_tbl_base" => {{ let mut s = 0u32; for _ in 0..iters {{ s ^= llvm23_crc32_ieee_tbl(s, black_box(&buf)); }} println!("ck={{:08x}}", s); }}
            "crc32_ieee_slice4_base" => {{ let mut s = 0u32; for _ in 0..iters {{ s ^= llvm23_crc32_ieee_slice4(s, black_box(&buf)); }} println!("ck={{:08x}}", s); }}
            "crc32_ieee_pclmul64" => {{ let mut s = 0u32; for _ in 0..iters {{ s ^= unsafe {{ {k_crc_ref_64.symbol}(s, black_box(buf.as_ptr()), buf.len()) }}; }} println!("ck={{:08x}}", s); }}
            "crc32_ieee_vpclmul128" => {{ let mut s = 0u32; for _ in 0..iters {{ s ^= unsafe {{ {k_crc_ref_128.symbol}(s, black_box(buf.as_ptr()), buf.len()) }}; }} println!("ck={{:08x}}", s); }}
            "crc32_bzip2_tbl_base" => {{ let mut s = 0u32; for _ in 0..iters {{ s ^= llvm23_crc32_bzip2_tbl(s, black_box(&buf)); }} println!("ck={{:08x}}", s); }}
            "crc32_bzip2_pclmul64" => {{ let mut s = 0u32; for _ in 0..iters {{ s ^= unsafe {{ {k_crc_norm_64.symbol}(s, black_box(buf.as_ptr()), buf.len()) }}; }} println!("ck={{:08x}}", s); }}
            "crc32_bzip2_vpclmul128" => {{ let mut s = 0u32; for _ in 0..iters {{ s ^= unsafe {{ {k_crc_norm_128.symbol}(s, black_box(buf.as_ptr()), buf.len()) }}; }} println!("ck={{:08x}}", s); }}
            "sub_borrow_u64_base" => {{ let mut d = dst_u64_init.clone(); let mut s = 0u64; for _ in 0..200 {{ s ^= llvm23_sub_borrow_u64(black_box(&mut d), black_box(&src_u64), 1); }} println!("ck={{:016x}}", s ^ d[0]); }}
            "sub_borrow_u64_synth" => {{ let mut d = dst_u64_init.clone(); let mut s = 0u64; for _ in 0..200 {{ s ^= unsafe {{ {k_sub64.symbol}(black_box(d.as_mut_ptr()), black_box(src_u64.as_ptr()), n_u64, 1) }}; }} println!("ck={{:016x}}", s ^ d[0]); }}
            "mul_acc_u32_base" => {{ let mut m = acc_u32_init.clone(); let mut s = 0u32; for _ in 0..200 {{ s ^= llvm23_mul_acc_u32(black_box(&mut m), black_box(&b_u32), 0x9e3779b9, 7); }} println!("ck={{:08x}}", s ^ m[0]); }}
            "mul_acc_u32_synth" => {{ let mut m = acc_u32_init.clone(); let mut s = 0u32; for _ in 0..200 {{ s ^= unsafe {{ {k_mac32.symbol}(black_box(m.as_mut_ptr()), black_box(b_u32.as_ptr()), 0x9e3779b9, n_u32, 7) }}; }} println!("ck={{:08x}}", s ^ m[0]); }}
            "dot_i16_i32_base" => {{ let mut s = 0i32; for _ in 0..200 {{ s = s.wrapping_add(llvm23_dot_i16_i32(black_box(&a_i16), black_box(&b_i16))); }} println!("ck={{:08x}}", s as u32); }}
            "dot_i16_i32_synth" => {{ let mut s = 0i32; for _ in 0..200 {{ s = s.wrapping_add(unsafe {{ {k_dot16.symbol}(black_box(a_i16.as_ptr()), black_box(b_i16.as_ptr()), n_dot) }}); }} println!("ck={{:08x}}", s as u32); }}
            "dot_u8_i8_i32_base" => {{ let mut s = 0i32; for _ in 0..200 {{ s = s.wrapping_add(llvm23_dot_u8_i8_i32(black_box(&a_u8), black_box(&b_i8))); }} println!("ck={{:08x}}", s as u32); }}
            "dot_u8_i8_i32_synth" => {{ let mut s = 0i32; for _ in 0..200 {{ s = s.wrapping_add(unsafe {{ {k_dot_u8i8.symbol}(black_box(a_u8.as_ptr()), black_box(b_i8.as_ptr()), n_dot) }}); }} println!("ck={{:08x}}", s as u32); }}
            _ => panic!("unknown bench {{}}", bench_name),
        }}
        return;
    }}

    // Paired interleaved wallclock mode (15 rounds, print median us per op)
    let rounds = 15usize;
    let mut run_pair = |name: &str, iters: usize, mut f_base: Box<dyn FnMut() -> u64>, mut f_new: Box<dyn FnMut() -> u64>| {{
        // Warmup
        let c0 = f_base();
        let c1 = f_new();
        assert_eq!(c0, c1, "checksum mismatch in {{}}", name);
        let mut t_base = Vec::with_capacity(rounds);
        let mut t_new = Vec::with_capacity(rounds);
        for r in 0..rounds {{
            if r % 2 == 0 {{
                let t0 = Instant::now();
                let mut acc = 0u64;
                for _ in 0..iters {{ acc ^= black_box(f_base()); }}
                black_box(acc);
                t_base.push(t0.elapsed().as_nanos() as f64 / iters as f64);

                let t1 = Instant::now();
                let mut acc2 = 0u64;
                for _ in 0..iters {{ acc2 ^= black_box(f_new()); }}
                black_box(acc2);
                t_new.push(t1.elapsed().as_nanos() as f64 / iters as f64);
            }} else {{
                let t1 = Instant::now();
                let mut acc2 = 0u64;
                for _ in 0..iters {{ acc2 ^= black_box(f_new()); }}
                black_box(acc2);
                t_new.push(t1.elapsed().as_nanos() as f64 / iters as f64);

                let t0 = Instant::now();
                let mut acc = 0u64;
                for _ in 0..iters {{ acc ^= black_box(f_base()); }}
                black_box(acc);
                t_base.push(t0.elapsed().as_nanos() as f64 / iters as f64);
            }}
        }}
        t_base.sort_by(|a, b| a.partial_cmp(b).unwrap());
        t_new.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mb = t_base[rounds / 2] / 1000.0;
        let mn = t_new[rounds / 2] / 1000.0;
        println!("WALL {{}} base_us={{:.3}} synth_us={{:.3}} speedup={{:.2}}x ck={{:016x}}", name, mb, mn, mb / mn, c0);
    }};

    run_pair(
        "crc32_ieee_tbl_vs_pclmul64", 80,
        Box::new(|| llvm23_crc32_ieee_tbl(0xffffffff, black_box(&buf)) as u64),
        Box::new(|| unsafe {{ {k_crc_ref_64.symbol}(0xffffffff, black_box(buf.as_ptr()), buf.len()) as u64 }}),
    );
    run_pair(
        "crc32_ieee_tbl_vs_vpclmul128", 80,
        Box::new(|| llvm23_crc32_ieee_tbl(0xffffffff, black_box(&buf)) as u64),
        Box::new(|| unsafe {{ {k_crc_ref_128.symbol}(0xffffffff, black_box(buf.as_ptr()), buf.len()) as u64 }}),
    );
    run_pair(
        "crc32_ieee_slice4_vs_vpclmul128", 120,
        Box::new(|| llvm23_crc32_ieee_slice4(0xffffffff, black_box(&buf)) as u64),
        Box::new(|| unsafe {{ {k_crc_ref_128.symbol}(0xffffffff, black_box(buf.as_ptr()), buf.len()) as u64 }}),
    );
    run_pair(
        "crc32_bzip2_tbl_vs_pclmul64", 80,
        Box::new(|| llvm23_crc32_bzip2_tbl(0xffffffff, black_box(&buf)) as u64),
        Box::new(|| unsafe {{ {k_crc_norm_64.symbol}(0xffffffff, black_box(buf.as_ptr()), buf.len()) as u64 }}),
    );
    run_pair(
        "crc32_bzip2_tbl_vs_vpclmul128", 80,
        Box::new(|| llvm23_crc32_bzip2_tbl(0xffffffff, black_box(&buf)) as u64),
        Box::new(|| unsafe {{ {k_crc_norm_128.symbol}(0xffffffff, black_box(buf.as_ptr()), buf.len()) as u64 }}),
    );

    let mut d_base = dst_u64_init.clone();
    let mut d_syn = dst_u64_init.clone();
    let dst_u64_init_2 = dst_u64_init.clone();
    let src_u64_2 = src_u64.clone();
    run_pair(
        "sub_borrow_u64", 800,
        Box::new(move || {{
            d_base.copy_from_slice(&dst_u64_init);
            let b = llvm23_sub_borrow_u64(black_box(&mut d_base), black_box(&src_u64), 1);
            b ^ d_base[0] ^ d_base[n_u64 - 1]
        }}),
        Box::new(move || {{
            d_syn.copy_from_slice(&dst_u64_init_2);
            let b = unsafe {{ {k_sub64.symbol}(black_box(d_syn.as_mut_ptr()), black_box(src_u64_2.as_ptr()), n_u64, 1) }};
            b ^ d_syn[0] ^ d_syn[n_u64 - 1]
        }}),
    );

    let mut m_base = acc_u32_init.clone();
    let mut m_syn = acc_u32_init.clone();
    let acc_init_2 = acc_u32_init.clone();
    let b_u32_2 = b_u32.clone();
    run_pair(
        "mul_acc_u32", 800,
        Box::new(move || {{
            m_base.copy_from_slice(&acc_u32_init);
            let c = llvm23_mul_acc_u32(black_box(&mut m_base), black_box(&b_u32), 0x9e3779b9, 7);
            ((c as u64) << 32) ^ (m_base[0] as u64) ^ (m_base[n_u32 - 1] as u64)
        }}),
        Box::new(move || {{
            m_syn.copy_from_slice(&acc_init_2);
            let c = unsafe {{ {k_mac32.symbol}(black_box(m_syn.as_mut_ptr()), black_box(b_u32_2.as_ptr()), 0x9e3779b9, n_u32, 7) }};
            ((c as u64) << 32) ^ (m_syn[0] as u64) ^ (m_syn[n_u32 - 1] as u64)
        }}),
    );

    run_pair(
        "dot_i16_i32", 1000,
        Box::new(|| llvm23_dot_i16_i32(black_box(&a_i16), black_box(&b_i16)) as u32 as u64),
        Box::new(|| unsafe {{ {k_dot16.symbol}(black_box(a_i16.as_ptr()), black_box(b_i16.as_ptr()), n_dot) as u32 as u64 }}),
    );

    run_pair(
        "dot_u8_i8_i32", 1000,
        Box::new(|| llvm23_dot_u8_i8_i32(black_box(&a_u8), black_box(&b_i8)) as u32 as u64),
        Box::new(|| unsafe {{ {k_dot_u8i8.symbol}(black_box(a_u8.as_ptr()), black_box(b_i8.as_ptr()), n_dot) as u32 as u64 }}),
    );
}}
"""


def run_callgrind_and_wallclock(run_wallclock: bool = True) -> Dict[str, object]:
    """Compile the LLVM-23 Rust benchmark and measure callgrind Ir + optional pinned CPU-0 wallclock."""
    src = _build_rust_benchmark_source()
    with tempfile.TemporaryDirectory() as td:
        rs_path = os.path.join(td, "math_bench.rs")
        bin_path = os.path.join(td, "math_bench")
        with open(rs_path, "w") as f:
            f.write(src)
        subprocess.check_call(
            ["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", rs_path, "-o", bin_path]
        )
        # Valgrind does not emulate 256-bit VPCLMULQDQ or AVX-VNNI/GFNI; build a Haswell/Broadwell
        # binary (AVX2 + BMI2 + ADX + PCLMULQDQ) for deterministic callgrind Ir measurement,
        # while running native CPU-0 wallclock on the full -C target-cpu=native binary!
        cg_bin_path = os.path.join(td, "math_bench_cg")
        subprocess.check_call(
            ["rustc", "-C", "opt-level=3", "-C", "target-cpu=broadwell", rs_path, "-o", cg_bin_path]
        )

        # Callgrind Ir pairs (deterministic instruction counts, zero CPU-0 interference!)
        ir_pairs = [
            ("crc32_ieee_tbl_vs_pclmul64", "crc32_ieee_tbl_base", "crc32_ieee_pclmul64"),
            ("crc32_ieee_slice4_vs_pclmul64", "crc32_ieee_slice4_base", "crc32_ieee_pclmul64"),
            ("crc32_bzip2_tbl_vs_pclmul64", "crc32_bzip2_tbl_base", "crc32_bzip2_pclmul64"),
            ("sub_borrow_u64", "sub_borrow_u64_base", "sub_borrow_u64_synth"),
            ("mul_acc_u32", "mul_acc_u32_base", "mul_acc_u32_synth"),
            ("dot_i16_i32", "dot_i16_i32_base", "dot_i16_i32_synth"),
            ("dot_u8_i8_i32", "dot_u8_i8_i32_base", "dot_u8_i8_i32_synth"),
        ]
        ir_cache: Dict[str, Tuple[int, str]] = {}

        def measure_ir(tag: str) -> Tuple[int, str]:
            if tag in ir_cache:
                return ir_cache[tag]
            out_file = os.path.join(td, f"cg_{tag}.out")
            p = subprocess.run(
                ["valgrind", "--tool=callgrind", f"--callgrind-out-file={out_file}", cg_bin_path, "ir", tag],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
            )
            m_ir = re.search(r"I\s+refs:\s*([0-9,]+)", p.stderr)
            if not m_ir:
                raise RuntimeError(f"failed to parse callgrind Ir:\n{p.stderr}")
            ir_val = int(m_ir.group(1).replace(",", ""))
            ck = p.stdout.strip()
            ir_cache[tag] = (ir_val, ck)
            return ir_val, ck

        callgrind_results = {}
        for name, b_tag, s_tag in ir_pairs:
            b_ir, b_ck = measure_ir(b_tag)
            s_ir, s_ck = measure_ir(s_tag)
            assert b_ck == s_ck, f"callgrind checksum mismatch {name}: {b_ck} != {s_ck}"
            callgrind_results[name] = {
                "base_ir": b_ir,
                "synth_ir": s_ir,
                "ratio": round(b_ir / s_ir, 2),
                "checksum": b_ck,
            }

        wall_results = {}
        if run_wallclock:
            out = subprocess.check_output(["taskset", "-c", "0", bin_path, "wall"], text=True)
            for ln in out.splitlines():
                m = re.match(
                    r"^WALL (\S+) base_us=([0-9.]+) synth_us=([0-9.]+) speedup=([0-9.]+)x ck=([0-9a-f]+)$",
                    ln.strip(),
                )
                if m:
                    wall_results[m.group(1)] = {
                        "base_us": float(m.group(2)),
                        "synth_us": float(m.group(3)),
                        "speedup": float(m.group(4)),
                        "checksum": m.group(5),
                    }

        return {"callgrind": callgrind_results, "wallclock": wall_results}
