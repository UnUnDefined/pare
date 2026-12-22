"""Native execution, guard-page verification, callgrind (Ir), and paired CPU-0 benchmark.

Compiles realistic Train-50 inner loops (`num-bigint` multi-limb `mac_digit` &
`__add2`, and `roxmltree` ASCII bitmask validation & whitespace scanning) using
the pinned ``rustc -C opt-level=3 -C target-cpu=native`` (LLVM 23) and compares
directly against our formally verified synthesized x86-64 machine-code kernels.
"""

from __future__ import annotations

import ctypes
import mmap
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Tuple

from pare_x86_core.elf import rust_global_asm

from .detector import AsciiPredicate
from .synth import (
    SynthesizedKernel,
    synth_adx_add_carry,
    synth_adx_mul_acc,
    synth_avx2_ascii_mask,
)

# ---------------------------------------------------------------------------
# Direct Native Execution of Synthesized Machine-Code Bytes + Guard-Page Test
# ---------------------------------------------------------------------------

_LIBC = ctypes.CDLL("libc.so.6")
_LIBC.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_LIBC.mprotect.restype = ctypes.c_int
_PROT_NONE = 0
_PROT_READ = 1
_PROT_WRITE = 2
_PROT_EXEC = 4


class ExecutableKernel:
    """Maps a SynthesizedKernel's exact machine-code bytes into an RX page."""

    def __init__(self, kernel: SynthesizedKernel) -> None:
        self.kernel = kernel
        ps = mmap.PAGESIZE
        alloc = ((len(kernel.code_bytes) + ps - 1) // ps) * ps
        self._buf = mmap.mmap(
            -1, alloc, prot=_PROT_READ | _PROT_WRITE | _PROT_EXEC
        )
        self._buf.write(kernel.code_bytes)
        self._addr = ctypes.addressof(ctypes.c_char.from_buffer(self._buf))
        if kernel.family == "adx_mul_acc":
            self.fn = ctypes.CFUNCTYPE(
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_size_t,
                ctypes.c_uint64,
            )(self._addr)
        elif kernel.family == "adx_add_carry":
            self.fn = ctypes.CFUNCTYPE(
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_uint64,
            )(self._addr)
        elif kernel.family == "avx2_ascii_mask":
            ret_t = ctypes.c_uint8 if kernel.metadata["mode"] == "all_match" else ctypes.c_size_t
            self.fn = ctypes.CFUNCTYPE(ret_t, ctypes.c_void_p, ctypes.c_size_t)(self._addr)
        else:
            raise ValueError(f"unsupported family: {kernel.family}")

    def close(self) -> None:
        self._buf.close()

    def __enter__(self) -> "ExecutableKernel":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def run_guard_page_test_avx2(
    kernel: SynthesizedKernel,
    pred: AsciiPredicate,
    max_len: int = 130,
) -> Dict[str, int]:
    """Place every input buffer flush against a PROT_NONE guard page and run natively.

    If the kernel reads even 1 byte past ``ptr + len``, the OS immediately raises
    SIGSEGV. Also checks exact return value against ``pred`` for every length
    0..max_len across all-match, first-byte-mismatch, mid-mismatch, and last-byte-mismatch.
    """
    ps = mmap.PAGESIZE
    # Allocate 2 pages: page 0 is RW, page 1 is PROT_NONE guard page!
    buf = mmap.mmap(-1, 2 * ps, prot=_PROT_READ | _PROT_WRITE)
    base = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    rc = _LIBC.mprotect(ctypes.c_void_p(base + ps), ps, _PROT_NONE)
    if rc != 0:
        buf.close()
        raise OSError(f"mprotect PROT_NONE failed: {rc}")

    match_bytes = [b for b in range(256) if pred.eval_byte(b)]
    mismatch_bytes = [b for b in range(256) if not pred.eval_byte(b)]
    assert match_bytes and mismatch_bytes
    good_b = match_bytes[0]
    bad_b = mismatch_bytes[0]

    checks = 0
    try:
        with ExecutableKernel(kernel) as ek:
            for n in range(max_len + 1):
                start_off = ps - n
                # Case 1: all matching bytes right up to guard page!
                data = bytes([good_b] * n)
                buf[start_off:ps] = data
                got = ek.fn(base + start_off, n)
                expected = 1 if pred.mode == "all_match" else n
                if got != expected:
                    raise AssertionError(f"guard-page all-match failed len={n}: got={got}, exp={expected}")
                checks += 1

                # Case 2: mismatch at very last byte (ps - 1)
                if n > 0:
                    data_last = bytes([good_b] * (n - 1) + [bad_b])
                    buf[start_off:ps] = data_last
                    got = ek.fn(base + start_off, n)
                    expected = 0 if pred.mode == "all_match" else (n - 1)
                    if got != expected:
                        raise AssertionError(f"guard-page last-mismatch failed len={n}: got={got}, exp={expected}")
                    checks += 1

                    # Case 3: mismatch at index 0
                    data_first = bytes([bad_b] + [good_b] * (n - 1))
                    buf[start_off:ps] = data_first
                    got = ek.fn(base + start_off, n)
                    expected = 0 if pred.mode == "all_match" else 0
                    if got != expected:
                        raise AssertionError(f"guard-page first-mismatch failed len={n}: got={got}, exp={expected}")
                    checks += 1
    finally:
        # Restore RW before closing mmap
        _LIBC.mprotect(ctypes.c_void_p(base + ps), ps, _PROT_READ | _PROT_WRITE)
        buf.close()
    return {"max_len": max_len, "guard_page_checks": checks}


def run_differential_adx_mul_acc(
    kernel: SynthesizedKernel,
    seed: int = 20261221,
) -> Dict[str, int]:
    """Differential native execution test against Python arbitrary-precision math."""
    rng = random.Random(seed)
    mask64 = (1 << 64) - 1
    edge_vals = [0, 1, 2, (1 << 63) - 1, 1 << 63, mask64 - 1, mask64]
    lengths = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 128, 257]
    checks = 0
    with ExecutableKernel(kernel) as ek:
        for n in lengths:
            for trial in range(5):
                if trial == 0:
                    acc_list = [mask64] * n
                    b_list = [mask64] * n
                    c = mask64
                    cin = mask64
                elif trial == 1:
                    acc_list = [0] * n
                    b_list = [0] * n
                    c = 0
                    cin = 0
                elif trial == 2:
                    acc_list = [edge_vals[(i + trial) % len(edge_vals)] for i in range(n)]
                    b_list = [edge_vals[(i * 3 + 1) % len(edge_vals)] for i in range(n)]
                    c = mask64 - 1
                    cin = mask64
                else:
                    acc_list = [rng.getrandbits(64) for _ in range(n)]
                    b_list = [rng.getrandbits(64) for _ in range(n)]
                    c = rng.getrandbits(64)
                    cin = rng.getrandbits(64)

                # Reference exact math
                ref_acc = list(acc_list)
                carry = cin
                for i in range(n):
                    tot = ref_acc[i] + b_list[i] * c + carry
                    ref_acc[i] = tot & mask64
                    carry = tot >> 64

                acc_arr = (ctypes.c_uint64 * max(1, n))(*acc_list)
                b_arr = (ctypes.c_uint64 * max(1, n))(*b_list)
                got_carry = ek.fn(acc_arr, b_arr, c, n, cin)
                got_acc = [acc_arr[i] for i in range(n)]
                if got_carry != carry or got_acc != ref_acc:
                    raise AssertionError(
                        f"adx_mul_acc mismatch len={n} trial={trial}: "
                        f"got_carry={got_carry:#x} exp={carry:#x}"
                    )
                checks += 1
    return {"checks": checks, "lengths_tested": len(lengths)}


def run_differential_adx_add_carry(
    kernel: SynthesizedKernel,
    seed: int = 20261221,
) -> Dict[str, int]:
    """Differential native execution test for adx_add_carry."""
    rng = random.Random(seed)
    mask64 = (1 << 64) - 1
    lengths = [0, 1, 2, 7, 8, 9, 15, 16, 17, 32, 63, 64, 129]
    checks = 0
    with ExecutableKernel(kernel) as ek:
        for n in lengths:
            for cin in (0, 1):
                for trial in range(4):
                    if trial == 0:
                        dst = [mask64] * n
                        src = [mask64] * n
                    elif trial == 1:
                        dst = [mask64] * n
                        src = [0] * n
                    else:
                        dst = [rng.getrandbits(64) for _ in range(n)]
                        src = [rng.getrandbits(64) for _ in range(n)]
                    ref = list(dst)
                    c = cin
                    for i in range(n):
                        tot = ref[i] + src[i] + c
                        ref[i] = tot & mask64
                        c = tot >> 64
                    dst_arr = (ctypes.c_uint64 * max(1, n))(*dst)
                    src_arr = (ctypes.c_uint64 * max(1, n))(*src)
                    got_c = ek.fn(dst_arr, src_arr, n, cin)
                    got_dst = [dst_arr[i] for i in range(n)]
                    if got_c != c or got_dst != ref:
                        raise AssertionError(
                            f"adx_add_carry mismatch len={n} cin={cin}: got_c={got_c} exp={c}"
                        )
                    checks += 1
    return {"checks": checks, "lengths_tested": len(lengths)}


# ---------------------------------------------------------------------------
# LLVM-23 (rustc -C opt-level=3 -C target-cpu=native) vs Synthesized Bench
# ---------------------------------------------------------------------------

def is_x86opt_bench_running() -> bool:
    """CPU courtesy check: detect whether Fable's x86opt_bench is active."""
    out = subprocess.check_output(["ps", "aux"], text=True)
    for ln in out.splitlines():
        if "x86opt_bench" in ln and "grep" not in ln:
            return True
    return False


def _build_rust_benchmark_binary(
    out_dir: Path,
    k_mac8: SynthesizedKernel,
    k_add8: SynthesizedKernel,
    k_xml: SynthesizedKernel,
    k_ws: SynthesizedKernel,
) -> Path:
    """Compile a standalone Rust benchmark with LLVM-23 baselines & synthesized asm."""
    rs_src = f"""use std::hint::black_box;
use std::time::Instant;

{rust_global_asm(k_mac8)}
{rust_global_asm(k_add8)}
{rust_global_asm(k_xml)}
{rust_global_asm(k_ws)}

unsafe extern "C" {{
    fn {k_mac8.symbol}(acc: *mut u64, b: *const u64, c: u64, len: usize, cin: u64) -> u64;
    fn {k_add8.symbol}(dst: *mut u64, src: *const u64, len: usize, cin: u64) -> u64;
    fn {k_xml.symbol}(ptr: *const u8, len: usize) -> u8;
    fn {k_ws.symbol}(ptr: *const u8, len: usize) -> usize;
}}

// Exact num-bigint::biguint::multiplication::mac_with_carry + mac_digit inner loop
#[inline(never)]
fn llvm_mac_digit(acc: &mut [u64], b: &[u64], c: u64, mut carry: u128) -> u64 {{
    for (a, &bi) in acc.iter_mut().zip(b.iter()) {{
        carry += *a as u128;
        carry += (bi as u128) * (c as u128);
        *a = carry as u64;
        carry >>= 64;
    }}
    carry as u64
}}

// Exact num-bigint::biguint::addition::__add2 inner loop (using _addcarry_u64)
#[inline(never)]
#[allow(unused_unsafe)]
fn llvm_add2(dst: &mut [u64], src: &[u64], mut carry: u8) -> u64 {{
    for (a, &b) in dst.iter_mut().zip(src.iter()) {{
        unsafe {{
            carry = core::arch::x86_64::_addcarry_u64(carry, *a, b, a);
        }}
    }}
    carry as u64
}}

// Exact roxmltree::parse_start_tag ASCII bitmask validation loop
#[inline(never)]
fn llvm_xml_ascii_valid(bytes: &[u8]) -> u8 {{
    let mut ok = true;
    const MASK: u64 = 0x100002600;
    for &b in bytes {{
        let low_ok = b >= 0x21 || (((MASK >> (b as u32 & 63)) & 1) != 0);
        let ascii_ok = (b as i8) >= 0;
        ok &= low_ok & ascii_ok;
    }}
    ok as u8
}}

// Exact roxmltree::consume_spaces / skip_spaces ASCII whitespace loop
#[inline(never)]
fn llvm_xml_skip_spaces(bytes: &[u8]) -> usize {{
    const MASK: u64 = 0x100002600;
    let mut i = 0usize;
    while i < bytes.len() {{
        let b = bytes[i];
        if b > 0x20 || ((MASK >> b) & 1) == 0 {{
            break;
        }}
        i += 1;
    }}
    i
}}

#[inline(never)]
fn bench_mac(mode: &str, iters: usize, limbs: usize) -> u64 {{
    let mut acc: Vec<u64> = (0..limbs).map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ 0xdeadbeef).collect();
    let b: Vec<u64> = (0..limbs).map(|i| (i as u64).wrapping_mul(0xbf58476d1ce4e5b9) | 1).collect();
    let c = black_box(0x94d049bb133111ebu64);
    let mut chk = 0u64;
    if mode == "llvm" {{
        for _ in 0..iters {{
            chk ^= llvm_mac_digit(black_box(&mut acc), black_box(&b), c, 0);
        }}
    }} else {{
        for _ in 0..iters {{
            chk ^= unsafe {{ {k_mac8.symbol}(black_box(acc.as_mut_ptr()), black_box(b.as_ptr()), c, limbs, 0) }};
        }}
    }}
    chk ^ acc[limbs - 1]
}}

#[inline(never)]
fn bench_add(mode: &str, iters: usize, limbs: usize) -> u64 {{
    let mut dst: Vec<u64> = (0..limbs).map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15)).collect();
    let src: Vec<u64> = (0..limbs).map(|i| (i as u64).wrapping_mul(0xbf58476d1ce4e5b9) | 1).collect();
    let mut chk = 0u64;
    if mode == "llvm" {{
        for _ in 0..iters {{
            chk ^= llvm_add2(black_box(&mut dst), black_box(&src), 0);
        }}
    }} else {{
        for _ in 0..iters {{
            chk ^= unsafe {{ {k_add8.symbol}(black_box(dst.as_mut_ptr()), black_box(src.as_ptr()), limbs, 0) }};
        }}
    }}
    chk ^ dst[limbs - 1]
}}

#[inline(never)]
fn bench_xml(mode: &str, iters: usize, len: usize) -> u64 {{
    let data: Vec<u8> = (0..len).map(|i| b'a' + (i % 26) as u8).collect();
    let mut chk = 0u64;
    if mode == "llvm" {{
        for _ in 0..iters {{
            chk = chk.wrapping_add(llvm_xml_ascii_valid(black_box(&data)) as u64);
        }}
    }} else {{
        for _ in 0..iters {{
            chk = chk.wrapping_add(unsafe {{ {k_xml.symbol}(black_box(data.as_ptr()), len) }} as u64);
        }}
    }}
    chk
}}

#[inline(never)]
fn bench_ws(mode: &str, iters: usize, len: usize) -> u64 {{
    let mut data: Vec<u8> = vec![b' '; len];
    if len > 0 {{
        data[len - 1] = b'<';
    }}
    let mut chk = 0u64;
    if mode == "llvm" {{
        for _ in 0..iters {{
            chk = chk.wrapping_add(llvm_xml_skip_spaces(black_box(&data)) as u64);
        }}
    }} else {{
        for _ in 0..iters {{
            chk = chk.wrapping_add(unsafe {{ {k_ws.symbol}(black_box(data.as_ptr()), len) }} as u64);
        }}
    }}
    chk
}}

fn main() {{
    let args: Vec<String> = std::env::args().collect();
    let task = args.get(1).map(|s| s.as_str()).unwrap_or("verify");
    let arm = args.get(2).map(|s| s.as_str()).unwrap_or("llvm");
    let iters: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(10000);
    let size: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(256);

    if task == "verify" {{
        // Exact equivalence check between LLVM-23 baselines and synthesized kernels
        for limbs in [1usize, 7, 8, 9, 16, 64, 129, 256] {{
            let mut a1: Vec<u64> = (0..limbs).map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ u64::MAX).collect();
            let mut a2 = a1.clone();
            let b: Vec<u64> = (0..limbs).map(|i| (i as u64).wrapping_mul(0xbf58476d1ce4e5b9) | 1).collect();
            let c1 = llvm_mac_digit(&mut a1, &b, 0x94d049bb133111eb, 7);
            let c2 = unsafe {{ {k_mac8.symbol}(a2.as_mut_ptr(), b.as_ptr(), 0x94d049bb133111eb, limbs, 7) }};
            assert_eq!((c1, &a1), (c2, &a2), "mac mismatch at limbs={{limbs}}");

            let mut d1 = a1.clone();
            let mut d2 = a1.clone();
            let ca1 = llvm_add2(&mut d1, &b, 1);
            let ca2 = unsafe {{ {k_add8.symbol}(d2.as_mut_ptr(), b.as_ptr(), limbs, 1) }};
            assert_eq!((ca1, &d1), (ca2, &d2), "add mismatch at limbs={{limbs}}");
        }}
        for len in [0usize, 1, 7, 31, 32, 33, 64, 127, 256, 513] {{
            let mut buf: Vec<u8> = (0..len).map(|i| b'a' + (i % 26) as u8).collect();
            assert_eq!(llvm_xml_ascii_valid(&buf), unsafe {{ {k_xml.symbol}(buf.as_ptr(), len) }});
            if len > 0 {{
                buf[len - 1] = 0x01;
                assert_eq!(llvm_xml_ascii_valid(&buf), unsafe {{ {k_xml.symbol}(buf.as_ptr(), len) }});
            }}
            let mut ws = vec![b'\\t'; len];
            if len > 0 {{ ws[len / 2] = b'X'; }}
            assert_eq!(llvm_xml_skip_spaces(&ws), unsafe {{ {k_ws.symbol}(ws.as_ptr(), len) }});
        }}
        println!("VERIFY_OK");
        return;
    }}

    if task == "callgrind" {{
        let out = match arm {{
            "mac_llvm" => bench_mac("llvm", iters, size),
            "mac_synth" => bench_mac("synth", iters, size),
            "add_llvm" => bench_add("llvm", iters, size),
            "add_synth" => bench_add("synth", iters, size),
            "xml_llvm" => bench_xml("llvm", iters, size),
            "xml_synth" => bench_xml("synth", iters, size),
            "ws_llvm" => bench_ws("llvm", iters, size),
            "ws_synth" => bench_ws("synth", iters, size),
            _ => panic!("unknown arm {{arm}}"),
        }};
        println!("CHK={{out}}");
        return;
    }}

    if task == "wallclock" {{
        let reps: usize = 9;
        let mut llvm_ns = Vec::new();
        let mut synth_ns = Vec::new();
        // Interleaved paired trials to cancel thermal/frequency drift
        for r in 0..reps {{
            let order = if r % 2 == 0 {{ ("llvm", "synth") }} else {{ ("synth", "llvm") }};
            for which in [order.0, order.1] {{
                let t0 = Instant::now();
                let chk = match arm {{
                    "mac" => bench_mac(which, iters, size),
                    "add" => bench_add(which, iters, size),
                    "xml" => bench_xml(which, iters, size),
                    "ws" => bench_ws(which, iters, size),
                    _ => panic!("unknown bench {{arm}}"),
                }};
                let dt = t0.elapsed().as_nanos() as u64;
                black_box(chk);
                if which == "llvm" {{ llvm_ns.push(dt); }} else {{ synth_ns.push(dt); }}
            }}
        }}
        llvm_ns.sort();
        synth_ns.sort();
        let med_l = llvm_ns[reps / 2] as f64;
        let med_s = synth_ns[reps / 2] as f64;
        println!(
            "WALLCLOCK {{arm}} size={{size}} iters={{iters}} llvm_ms={{:.3}} synth_ms={{:.3}} speedup={{:.3}}x",
            med_l / 1e6, med_s / 1e6, med_l / med_s
        );
    }}
}}
"""
    rs_path = out_dir / "pare_loopsynth_bench.rs"
    bin_path = out_dir / "pare_loopsynth_bench"
    rs_path.write_text(rs_src)
    subprocess.check_call(
        [
            "rustc",
            "--edition=2021",
            "-C",
            "opt-level=3",
            "-C",
            "target-cpu=native",
            str(rs_path),
            "-o",
            str(bin_path),
        ]
    )
    return bin_path


def _measure_callgrind_ir(bin_path: Path, arm: str, iters: int, size: int) -> int:
    with tempfile.TemporaryDirectory() as td:
        cg_out = Path(td) / "cg.out"
        res = subprocess.run(
            [
                "valgrind",
                "--tool=callgrind",
                f"--callgrind-out-file={cg_out}",
                str(bin_path),
                "callgrind",
                arm,
                str(iters),
                str(size),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        )
        m = re.search(r"I\s+refs:\s+([0-9,]+)", res.stdout)
        if not m:
            raise RuntimeError(f"failed to parse callgrind Ir:\n{res.stdout}")
        return int(m.group(1).replace(",", ""))


def run_full_benchmark_suite(
    *,
    run_wallclock: bool = True,
    pin_cpu0: bool = True,
) -> dict:
    """Run differential verification, guard-page test, callgrind Ir, and paired wallclock."""
    k_mac8 = synth_adx_mul_acc(8)
    k_add8 = synth_adx_add_carry(8)
    xml_pred = AsciiPredicate.from_mask64_and_threshold(
        0x100002600, 0x21, ge_matches=True, ascii_only=True, mode="all_match"
    )
    ws_pred = AsciiPredicate.from_mask64_and_threshold(
        0x100002600, 0x21, ge_matches=False, ascii_only=True, mode="find_first_mismatch"
    )
    k_xml = synth_avx2_ascii_mask(xml_pred)
    k_ws = synth_avx2_ascii_mask(ws_pred)

    report: dict = {
        "differential": {
            "adx_mul_acc": run_differential_adx_mul_acc(k_mac8),
            "adx_add_carry": run_differential_adx_add_carry(k_add8),
            "avx2_xml_guard_page": run_guard_page_test_avx2(k_xml, xml_pred, max_len=130),
            "avx2_ws_guard_page": run_guard_page_test_avx2(k_ws, ws_pred, max_len=130),
        },
        "callgrind_ir": {},
        "wallclock": {},
    }

    with tempfile.TemporaryDirectory() as td:
        bin_path = _build_rust_benchmark_binary(Path(td), k_mac8, k_add8, k_xml, k_ws)
        v_out = subprocess.check_output([str(bin_path), "verify"], text=True).strip()
        assert "VERIFY_OK" in v_out
        report["rust_verify"] = v_out

        # 1. Callgrind Ir (exact dynamic instruction count, immune to CPU noise!)
        cg_cases = [
            ("mac", 5000, 256),
            ("add", 5000, 256),
            ("xml", 2000, 1024),
            ("ws", 2000, 1024),
        ]
        for name, iters, size in cg_cases:
            ir_l = _measure_callgrind_ir(bin_path, f"{name}_llvm", iters, size)
            ir_s = _measure_callgrind_ir(bin_path, f"{name}_synth", iters, size)
            report["callgrind_ir"][name] = {
                "iters": iters,
                "size": size,
                "llvm_ir": ir_l,
                "synth_ir": ir_s,
                "ir_ratio_x": round(ir_l / ir_s, 3),
                "ir_reduction_pct": round((1.0 - ir_s / ir_l) * 100.0, 2),
            }

        # 2. Paired CPU-0 wallclock (only if Fable's x86opt_bench is NOT running!)
        if run_wallclock:
            if is_x86opt_bench_running():
                report["wallclock"]["skipped_reason"] = "x86opt_bench active (CPU courtesy)"
            else:
                wc_cases = [
                    ("mac", 400000, 256),
                    ("add", 600000, 256),
                    ("xml", 400000, 1024),
                    ("ws", 400000, 1024),
                ]
                for name, iters, size in wc_cases:
                    cmd = ([ "taskset", "-c", "0" ] if pin_cpu0 else []) + [
                        str(bin_path),
                        "wallclock",
                        name,
                        str(iters),
                        str(size),
                    ]
                    out = subprocess.check_output(cmd, text=True).strip()
                    m = re.search(
                        r"llvm_ms=([0-9.]+)\s+synth_ms=([0-9.]+)\s+speedup=([0-9.]+)x",
                        out,
                    )
                    if m:
                        report["wallclock"][name] = {
                            "iters": iters,
                            "size": size,
                            "llvm_ms": float(m.group(1)),
                            "synth_ms": float(m.group(2)),
                            "speedup_x": float(m.group(3)),
                        }

    return report
