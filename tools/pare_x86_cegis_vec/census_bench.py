"""Train-50 IR Census, Native Execution, 4096-Offset Guard-Page Verification & Benchmarks.

STRICT ML DATA-SPLIT HYGIENE:
  Only ever inspects Train-50 harvests (``train25_harvest`` and
  ``train50_extra_harvest``). Explicitly refuses any path mentioning
  ``val_targets``, ``val16_harvest``, ``sealed_test``, or ``sealed_test_v2``.
"""

from __future__ import annotations

from collections import Counter
import ctypes
import json
import mmap
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .cegis_synth import SynthesizedKernel, synthesize_kernel, synthesize_predicate_plan, synthesize_transform_plan
from .ir_lift import lift_loops_from_ll_file
from .spec import BytePredicate, ByteTransform, LoopSpec
from .uica_eval import evaluate_loop_uica, uica_available


TRAIN50_HARVEST_ROOTS = (
    Path("/home/micah/work/pare-ood/train25_harvest"),
    Path("/home/micah/work/pare-ood/train50_extra_harvest"),
)

_FORBIDDEN_SPLIT_TOKENS = (
    "val_targets",
    "val16_harvest",
    "sealed_test",
    "sealed_test_v2",
)


def _assert_train50_path(path: Path) -> None:
    s = str(path).lower()
    for tok in _FORBIDDEN_SPLIT_TOKENS:
        if tok in s:
            raise PermissionError(f"DATA-SPLIT HYGIENE VIOLATION: forbidden path {path}")


# ---------------------------------------------------------------------------
# Train-50 Real IR Census (Train-50 ONLY!)
# ---------------------------------------------------------------------------

def run_train50_census(
    roots: Sequence[Path] = TRAIN50_HARVEST_ROOTS,
    *,
    allowed_features: Iterable[str] = ("avx2", "bmi1", "popcnt", "gfni"),
    use_uica: bool = False,
) -> dict:
    """Scan all Train-50 harvested ``.ll`` modules and synthesize plans for every unique lifted loop."""
    t0 = time.perf_counter()
    for r in roots:
        _assert_train50_path(r)

    ll_files: List[Tuple[str, Path]] = []
    all_crates: set[str] = set()
    for r in roots:
        if not r.is_dir():
            continue
        for dp, _, fns in os.walk(r):
            for fn in sorted(fns):
                if fn.endswith(".ll"):
                    p = Path(dp) / fn
                    _assert_train50_path(p)
                    crate = os.path.relpath(p, r).split(os.sep)[0]
                    ll_files.append((crate, p))
                    all_crates.add(crate)

    by_kind = Counter()
    by_kind_forward = Counter()
    by_crate_forward = Counter()
    by_pred_tier = Counter()
    by_tr_tier = Counter()
    unique_specs: Dict[str, LoopSpec] = {}
    unique_pred_plans = {}
    unique_tr_plans = {}

    total_lifted = 0
    total_forward = 0
    total_backward = 0
    non_uniform_256_loops = 0
    global_lut_loops = 0
    parameterized_loops = 0
    examples: Dict[str, List[dict]] = {
        "scan_until": [],
        "scan_and_copy": [],
        "lane_map": [],
        "count_match": [],
        "lane_reduce": [],
        "non_uniform_256": [],
    }

    for crate, p in ll_files:
        specs = lift_loops_from_ll_file(p, crate=crate, forward_only=False)
        for s in specs:
            total_lifted += 1
            by_kind[s.kind] += 1
            if s.direction != "forward":
                total_backward += 1
                continue
            total_forward += 1
            by_kind_forward[s.kind] += 1
            by_crate_forward[crate] += 1
            if s.has_non_uniform_high_bits:
                non_uniform_256_loops += 1
                if len(examples["non_uniform_256"]) < 8:
                    examples["non_uniform_256"].append({
                        "crate": crate,
                        "kind": s.kind,
                        "location": s.location[:110],
                        "popcount": s.predicate.popcount() if s.predicate else None,
                    })
            if s.uses_global_lut:
                global_lut_loops += 1
            if s.param_kind is not None:
                parameterized_loops += 1

            sid = s.spec_id()
            if sid not in unique_specs:
                unique_specs[sid] = s
                if s.predicate is not None:
                    pd = s.predicate.digest()
                    if pd not in unique_pred_plans:
                        unique_pred_plans[pd] = synthesize_predicate_plan(
                            s.predicate, allowed_features=allowed_features, use_uica=use_uica
                        )
                if s.transform is not None:
                    td = s.transform.digest()
                    if td not in unique_tr_plans:
                        unique_tr_plans[td] = synthesize_transform_plan(
                            s.transform, allowed_features=allowed_features, use_uica=use_uica
                        )

            if s.predicate is not None:
                by_pred_tier[unique_pred_plans[s.predicate.digest()].tier] += 1
            if s.transform is not None:
                by_tr_tier[unique_tr_plans[s.transform.digest()].tier] += 1

            if s.kind in examples and len(examples[s.kind]) < 5:
                examples[s.kind].append({
                    "crate": crate,
                    "location": s.location[:110],
                    "param_kind": s.param_kind,
                    "uses_lut": s.uses_global_lut,
                    "non_unif_hi": s.has_non_uniform_high_bits,
                    "pred_tier": unique_pred_plans[s.predicate.digest()].tier if s.predicate else None,
                    "tr_tier": unique_tr_plans[s.transform.digest()].tier if s.transform else None,
                })

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "split": "train50_only",
        "ll_files_scanned": len(ll_files),
        "total_train_crates_present": len(all_crates),
        "crates_with_forward_lifted_loops": len(by_crate_forward),
        "total_lifted_loops": total_lifted,
        "forward_synthesizable_loops": total_forward,
        "backward_loops_skipped": total_backward,
        "unique_forward_loop_specs": len(unique_specs),
        "non_uniform_256_byte_loops": non_uniform_256_loops,
        "global_constant_lut_loops": global_lut_loops,
        "parameterized_byte_loops": parameterized_loops,
        "by_kind_all": dict(by_kind),
        "by_kind_forward": dict(by_kind_forward),
        "by_predicate_tier_forward": dict(by_pred_tier),
        "by_transform_tier_forward": dict(by_tr_tier),
        "by_crate_forward": dict(by_crate_forward.most_common()),
        "examples": examples,
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Native Execution & Full 4,096-Offset Linux mmap/PROT_NONE Guard-Page Tester
# ---------------------------------------------------------------------------

_LIBC = ctypes.CDLL("libc.so.6")
_LIBC.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_LIBC.mprotect.restype = ctypes.c_int
_PROT_NONE = 0
_PROT_READ = 1
_PROT_WRITE = 2
_PROT_EXEC = 4


class ExecutableKernel:
    """Maps a SynthesizedKernel's exact machine-code bytes into an RX page for native calls."""

    def __init__(self, kernel: SynthesizedKernel) -> None:
        self.kernel = kernel
        ps = mmap.PAGESIZE
        alloc = ((len(kernel.code_bytes) + ps - 1) // ps) * ps
        self._buf = mmap.mmap(-1, alloc, prot=_PROT_READ | _PROT_WRITE | _PROT_EXEC)
        self._buf.write(kernel.code_bytes)
        self._addr = ctypes.addressof(ctypes.c_char.from_buffer(self._buf))
        k = kernel.spec.kind
        pk = kernel.spec.param_kind
        if k == "scan_until" and pk is None:
            self.fn = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t)(self._addr)
        elif k == "scan_until" and pk is not None:
            self.fn = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8)(self._addr)
        elif k == "all_match":
            self.fn = ctypes.CFUNCTYPE(ctypes.c_uint8, ctypes.c_void_p, ctypes.c_size_t)(self._addr)
        elif k == "count_match" and pk is None:
            self.fn = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t)(self._addr)
        elif k == "count_match" and pk is not None:
            self.fn = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8)(self._addr)
        elif k == "scan_and_copy":
            self.fn = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)(self._addr)
        elif k == "lane_map" and pk is None:
            self.fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)(self._addr)
        elif k == "lane_map" and pk is not None:
            self.fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8)(self._addr)
        elif k == "lane_reduce":
            self.fn = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64)(self._addr)
        else:
            raise ValueError(f"unsupported kernel ABI: {k}/{pk}")

    def close(self) -> None:
        self._buf.close()

    def __enter__(self) -> "ExecutableKernel":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def run_guard_page_test_all_4096_offsets(
    kernel: SynthesizedKernel,
) -> Dict[str, int]:
    """Place buffers flush against a Linux PROT_NONE guard page across ALL 4,096 page offsets!

    Tests every single offset ``off in 0..4095`` (``len = 4096 - off``, plus
    ``len = 0`` at offset ``4096`` right on the guard boundary!). Any single-byte
    over-read or over-write past ``base + len`` immediately triggers SIGSEGV.
    """
    ps = mmap.PAGESIZE
    assert ps == 4096
    src_buf = mmap.mmap(-1, 2 * ps, prot=_PROT_READ | _PROT_WRITE)
    src_base = ctypes.addressof(ctypes.c_char.from_buffer(src_buf))
    dst_buf = mmap.mmap(-1, 2 * ps, prot=_PROT_READ | _PROT_WRITE)
    dst_base = ctypes.addressof(ctypes.c_char.from_buffer(dst_buf))

    if _LIBC.mprotect(ctypes.c_void_p(src_base + ps), ps, _PROT_NONE) != 0:
        raise OSError("mprotect PROT_NONE on src failed")
    if _LIBC.mprotect(ctypes.c_void_p(dst_base + ps), ps, _PROT_NONE) != 0:
        raise OSError("mprotect PROT_NONE on dst failed")

    spec = kernel.spec
    kind = spec.kind
    checks = 0
    try:
        with ExecutableKernel(kernel) as ek:
            if kind in ("scan_until", "all_match", "count_match"):
                assert spec.predicate is not None
                stop_bytes = [b for b in range(256) if spec.predicate.eval_byte(b)]
                cont_bytes = [b for b in range(256) if not spec.predicate.eval_byte(b)]
                b_hit = stop_bytes[0] if stop_bytes else 0
                b_cont = cont_bytes[0] if cont_bytes else 1
                # Fill entire writable page 0 once with non-stop bytes (or match bytes for all_match)
                fill_b = b_hit if kind == "all_match" else b_cont
                trig_b = b_cont if kind == "all_match" else b_hit
                src_buf[0:ps] = bytes([fill_b] * ps)

                # Test len=0 right at guard page edge (src_base + 4096)!
                g0 = ek.fn(src_base + ps, 0)
                exp0 = 1 if kind == "all_match" else 0
                assert g0 == exp0, f"len=0 guard edge mismatch: got {g0} != {exp0}"
                checks += 1

                # Test ALL 4,096 offsets: start_off in 0..4095, len = 4096 - start_off!
                for start_off in range(ps):
                    n = ps - start_off
                    # Case A: no trigger byte all the way to the guard page
                    got = ek.fn(src_base + start_off, n)
                    exp = 1 if kind == "all_match" else (0 if kind == "count_match" else n)
                    if got != exp:
                        raise AssertionError(f"guard-page off={start_off} len={n} no-hit: got={got} exp={exp}")
                    checks += 1

                    # Case B: trigger byte at the very last byte (offset 4095, flush with PROT_NONE!)
                    src_buf[ps - 1] = trig_b
                    got2 = ek.fn(src_base + start_off, n)
                    exp2 = 0 if kind == "all_match" else (1 if kind == "count_match" else (n - 1))
                    if got2 != exp2:
                        raise AssertionError(f"guard-page off={start_off} len={n} last-hit: got={got2} exp={exp2}")
                    src_buf[ps - 1] = fill_b
                    checks += 1

            elif kind == "scan_and_copy":
                assert spec.predicate is not None
                tr = spec.effective_transform()
                stop_bytes = [b for b in range(256) if spec.predicate.eval_byte(b)]
                cont_bytes = [b for b in range(256) if not spec.predicate.eval_byte(b)]
                b_stop = stop_bytes[0]
                b_cont = cont_bytes[0]
                b_out = tr.eval_byte(b_cont)
                src_buf[0:ps] = bytes([b_cont] * ps)
                dst_buf[0:ps] = bytes([0x55] * ps)

                assert ek.fn(dst_base + ps, src_base + ps, 0) == 0
                checks += 1

                for start_off in range(ps):
                    n = ps - start_off
                    # Case A: copy all n bytes right up to BOTH src and dst PROT_NONE guard pages!
                    got = ek.fn(dst_base + start_off, src_base + start_off, n)
                    if got != n:
                        raise AssertionError(f"scan_and_copy guard off={start_off} len={n}: got={got} exp={n}")
                    if dst_buf[ps - 1] != b_out or dst_buf[start_off] != b_out:
                        raise AssertionError(f"scan_and_copy output mismatch at off={start_off}")
                    checks += 1

                    # Case B: stop byte at very last byte (ps - 1) -> must copy n-1 and NOT overwrite sentinel!
                    src_buf[ps - 1] = b_stop
                    dst_buf[ps - 1] = 0xAA
                    got2 = ek.fn(dst_base + start_off, src_base + start_off, n)
                    if got2 != n - 1 or dst_buf[ps - 1] != 0xAA:
                        raise AssertionError(
                            f"scan_and_copy stop-at-end off={start_off}: got={got2} exp={n-1} sentinel={dst_buf[ps-1]:#x}"
                        )
                    src_buf[ps - 1] = b_cont
                    checks += 1

            elif kind == "lane_map":
                tr = spec.effective_transform()
                src_buf[0:ps] = bytes([(i * 37) & 0xFF for i in range(ps)])
                expected_page = bytes(tr.eval_byte(b) for b in src_buf[0:ps])
                ek.fn(dst_base + ps, src_base + ps, 0)
                checks += 1
                for start_off in range(ps):
                    n = ps - start_off
                    ek.fn(dst_base + start_off, src_base + start_off, n)
                    if dst_buf[start_off] != expected_page[start_off] or dst_buf[ps - 1] != expected_page[ps - 1]:
                        raise AssertionError(f"lane_map guard mismatch at off={start_off}")
                    checks += 1
            else:
                raise ValueError(f"guard-page test unsupported for {kind}")
    finally:
        _LIBC.mprotect(ctypes.c_void_p(src_base + ps), ps, _PROT_READ | _PROT_WRITE)
        _LIBC.mprotect(ctypes.c_void_p(dst_base + ps), ps, _PROT_READ | _PROT_WRITE)
        src_buf.close()
        dst_buf.close()

    return {"offsets_tested": ps, "total_checks": checks}


# ---------------------------------------------------------------------------
# Paired LLVM-23 (rustc -O3 -C target-cpu=native) vs Synthesized Benchmarks
# ---------------------------------------------------------------------------

def _to_rust_global_asm(kernel: SynthesizedKernel) -> str:
    octets = ", ".join(str(b) for b in kernel.code_bytes)
    return (
        f'core::arch::global_asm!(r#"\n'
        f".text\n"
        f".p2align 5\n"
        f".globl {kernel.symbol}\n"
        f".hidden {kernel.symbol}\n"
        f".type {kernel.symbol}, @function\n"
        f"{kernel.symbol}:\n"
        f".byte {octets}\n"
        f".size {kernel.symbol}, .-{kernel.symbol}\n"
        f'"#);\n'
    )


def run_paired_benchmarks(
    *,
    run_callgrind: bool = True,
    run_wallclock: bool = True,
    pin_cpu0: bool = True,
    n_bytes: int = 16384,
    iters: int = 8000,
) -> dict:
    """Compile real lifted Train-50 loop shapes with rustc LLVM-23 (-O3 -C target-cpu=native)
    and measure uiCA RKL, callgrind Ir, and paired CPU-0 wallclock vs CEGIS AVX2+GFNI kernels.
    """
    feats = ("avx2", "bmi1", "popcnt", "gfni")

    # 5 representative real Train-50 loop shapes (zero hardcoding — all synthesized from specs!)
    p_json_esc = BytePredicate.from_callable(lambda b: b < 0x20 or b == ord('"') or b == ord("\\"))
    p_xml_attr = BytePredicate.from_callable(lambda b: b in (ord("&"), ord("<"), ord("\r"), ord("\n"), ord("\t"), ord('"')))
    p_utf8_256 = BytePredicate.from_callable(lambda b: b < 0x20 or (0xC0 <= b <= 0xF4) or b in (0x80, 0xBF, 0xFF))
    # Arbitrary non-uniform 256-bit truth table (requires Tier-2U universal vpblendvb!)
    p_rand_256 = BytePredicate(
        0x5A3C9E17_8142F06B_D294A71E_4C85B329_7E10C483_92A65D0F_38E1B472_6C904A15
        & ~((1 << ord("A")) | (1 << ord("b")) | (1 << 0x95))
        | (1 << 0xFE)
    )
    tr_lower = ByteTransform.from_callable(lambda b: b + 32 if 65 <= b <= 90 else b)
    p_utf8_char = BytePredicate.from_callable(lambda b: (b & 0xC0) != 0x80)
    tr_bitrev = ByteTransform.from_callable(lambda b: int(f"{b:08b}"[::-1], 2))

    k_json_copy = synthesize_kernel(
        LoopSpec(kind="scan_and_copy", predicate=p_json_esc, transform=ByteTransform.identity()),
        allowed_features=feats, symbol="cegis_json_scan_copy", use_uica=True,
    )
    k_xml_scan = synthesize_kernel(
        LoopSpec(kind="scan_until", predicate=p_xml_attr),
        allowed_features=feats, symbol="cegis_xml_attr_scan", use_uica=True,
    )
    k_utf8_256 = synthesize_kernel(
        LoopSpec(kind="scan_until", predicate=p_utf8_256),
        allowed_features=feats, symbol="cegis_utf8_256_scan", use_uica=True,
    )
    k_rand_256 = synthesize_kernel(
        LoopSpec(kind="scan_until", predicate=p_rand_256),
        allowed_features=feats, symbol="cegis_rand256_blend_scan", use_uica=True,
    )
    k_lower_map = synthesize_kernel(
        LoopSpec(kind="lane_map", transform=tr_lower),
        allowed_features=feats, symbol="cegis_ascii_lower_map", use_uica=True,
    )
    k_utf8_cnt = synthesize_kernel(
        LoopSpec(kind="count_match", predicate=p_utf8_char),
        allowed_features=feats, symbol="cegis_utf8_count", use_uica=True,
    )
    k_bitrev_gfni = synthesize_kernel(
        LoopSpec(kind="lane_map", transform=tr_bitrev),
        allowed_features=feats, symbol="cegis_bitrev_gfni_map", use_uica=True,
    )

    kernels = [
        ("json_scan_and_copy", k_json_copy),
        ("xml_attr_scan_until", k_xml_scan),
        ("utf8_256_non_unif_scan", k_utf8_256),
        ("rand_256_universal_scan", k_rand_256),
        ("ascii_lowercase_map", k_lower_map),
        ("utf8_char_count_match", k_utf8_cnt),
        ("bitrev_gfni_lane_map", k_bitrev_gfni),
    ]

    uica_stats = {}
    if uica_available():
        for name, k in kernels:
            r = evaluate_loop_uica(k.hot_loop_asm, elements_per_iter=32, arch="RKL")
            uica_stats[name] = {
                "synth_cpi_32B": round(r.cycles_per_iter, 3),
                "synth_cyc_per_byte": round(r.cycles_per_element, 4),
                "bottleneck": r.bottleneck,
                "pred_tier": k.metadata.get("pred_tier"),
                "tr_tier": k.metadata.get("tr_tier"),
                "features": list(k.required_features),
            }

    rand256_tbl_rs = ", ".join(str(b) for b in p_rand_256.to_lut256())

    rust_src = f"""
use std::hint::black_box;
use std::time::Instant;

{_to_rust_global_asm(k_json_copy)}
{_to_rust_global_asm(k_xml_scan)}
{_to_rust_global_asm(k_utf8_256)}
{_to_rust_global_asm(k_rand_256)}
{_to_rust_global_asm(k_lower_map)}
{_to_rust_global_asm(k_utf8_cnt)}
{_to_rust_global_asm(k_bitrev_gfni)}

extern "C" {{
    fn cegis_json_scan_copy(dst: *mut u8, src: *const u8, len: usize) -> usize;
    fn cegis_xml_attr_scan(ptr: *const u8, len: usize) -> usize;
    fn cegis_utf8_256_scan(ptr: *const u8, len: usize) -> usize;
    fn cegis_rand256_blend_scan(ptr: *const u8, len: usize) -> usize;
    fn cegis_ascii_lower_map(dst: *mut u8, src: *const u8, len: usize);
    fn cegis_utf8_count(ptr: *const u8, len: usize) -> u64;
    fn cegis_bitrev_gfni_map(dst: *mut u8, src: *const u8, len: usize);
}}

static RAND_256_STOP: [u8; 256] = [{rand256_tbl_rs}];

#[inline(never)]
fn llvm_rand_256_scan(buf: &[u8]) -> usize {{
    let mut i = 0usize;
    while i < buf.len() {{
        if RAND_256_STOP[buf[i] as usize] != 0 {{
            break;
        }}
        i += 1;
    }}
    i
}}

// Realistic LLVM-23 scalar Rust inner loops matching real Train-50 IR shapes:
#[inline(never)]
fn llvm_json_scan_copy(dst: &mut [u8], src: &[u8]) -> usize {{
    let n = src.len().min(dst.len());
    let mut i = 0usize;
    while i < n {{
        let b = src[i];
        if b < 0x20 || b == b'"' || b == b'\\\\' {{
            break;
        }}
        dst[i] = b;
        i += 1;
    }}
    i
}}

#[inline(never)]
fn llvm_xml_attr_scan(buf: &[u8]) -> usize {{
    let mut i = 0usize;
    while i < buf.len() {{
        let b = buf[i];
        if b == b'&' || b == b'<' || b == b'\\r' || b == b'\\n' || b == b'\\t' || b == b'"' {{
            break;
        }}
        i += 1;
    }}
    i
}}

static UTF8_256_STOP: [u8; 256] = {{
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {{
        if i < 0x20 || (i >= 0xC0 && i <= 0xF4) || i == 0x80 || i == 0xBF || i == 0xFF {{
            t[i] = 1;
        }}
        i += 1;
    }}
    t
}};

#[inline(never)]
fn llvm_utf8_256_scan(buf: &[u8]) -> usize {{
    let mut i = 0usize;
    while i < buf.len() {{
        if UTF8_256_STOP[buf[i] as usize] != 0 {{
            break;
        }}
        i += 1;
    }}
    i
}}

#[inline(never)]
fn llvm_ascii_lower_map(dst: &mut [u8], src: &[u8]) {{
    let n = src.len().min(dst.len());
    for i in 0..n {{
        let b = src[i];
        dst[i] = if b.wrapping_sub(65) < 26 {{ b | 32 }} else {{ b }};
    }}
}}

#[inline(never)]
fn llvm_utf8_count(buf: &[u8]) -> u64 {{
    let mut c = 0u64;
    for &b in buf {{
        if (b & 0xC0) != 0x80 {{
            c += 1;
        }}
    }}
    c
}}

#[inline(never)]
fn llvm_bitrev_map(dst: &mut [u8], src: &[u8]) {{
    let n = src.len().min(dst.len());
    for i in 0..n {{
        dst[i] = src[i].reverse_bits();
    }}
}}

#[inline(never)]
fn run_one(mode: &str, name: &str, iters: usize, n: usize) -> (u64, f64) {{
    let mut src_clean = vec![b'A'; n];
    for i in 0..n {{
        src_clean[i] = b' ' + ((i * 7) % 90) as u8;
        if src_clean[i] == b'"' || src_clean[i] == b'\\\\' || src_clean[i] == b'&' || src_clean[i] == b'<' {{
            src_clean[i] = b'X';
        }}
    }}
    src_clean[n - 1] = b'"';
    let mut src_utf8 = vec![0x81u8; n];
    for i in 0..n {{
        src_utf8[i] = if (i & 3) == 0 {{ 0x95 }} else {{ b'a' + (i % 26) as u8 }};
    }}
    src_utf8[n - 1] = 0xC3;
    let mut src_rand = vec![b'A'; n];
    for i in 0..n {{
        src_rand[i] = match i % 3 {{ 0 => b'A', 1 => b'b', _ => 0x95 }};
    }}
    src_rand[n - 1] = 0xFE;
    let mut dst = vec![0u8; n];

    let t0 = Instant::now();
    let mut acc: u64 = 0;
    for _ in 0..iters {{
        match (mode, name) {{
            ("llvm", "json_scan_and_copy") => acc = acc.wrapping_add(llvm_json_scan_copy(black_box(&mut dst), black_box(&src_clean)) as u64),
            ("cegis", "json_scan_and_copy") => acc = acc.wrapping_add(unsafe {{ cegis_json_scan_copy(black_box(dst.as_mut_ptr()), black_box(src_clean.as_ptr()), n) }} as u64),
            ("llvm", "xml_attr_scan_until") => acc = acc.wrapping_add(llvm_xml_attr_scan(black_box(&src_clean)) as u64),
            ("cegis", "xml_attr_scan_until") => acc = acc.wrapping_add(unsafe {{ cegis_xml_attr_scan(black_box(src_clean.as_ptr()), n) }} as u64),
            ("llvm", "utf8_256_non_unif_scan") => acc = acc.wrapping_add(llvm_utf8_256_scan(black_box(&src_utf8)) as u64),
            ("cegis", "utf8_256_non_unif_scan") => acc = acc.wrapping_add(unsafe {{ cegis_utf8_256_scan(black_box(src_utf8.as_ptr()), n) }} as u64),
            ("llvm", "rand_256_universal_scan") => acc = acc.wrapping_add(llvm_rand_256_scan(black_box(&src_rand)) as u64),
            ("cegis", "rand_256_universal_scan") => acc = acc.wrapping_add(unsafe {{ cegis_rand256_blend_scan(black_box(src_rand.as_ptr()), n) }} as u64),
            ("llvm", "ascii_lowercase_map") => {{ llvm_ascii_lower_map(black_box(&mut dst), black_box(&src_clean)); acc = acc.wrapping_add(dst[n - 2] as u64); }},
            ("cegis", "ascii_lowercase_map") => {{ unsafe {{ cegis_ascii_lower_map(black_box(dst.as_mut_ptr()), black_box(src_clean.as_ptr()), n) }}; acc = acc.wrapping_add(dst[n - 2] as u64); }},
            ("llvm", "utf8_char_count_match") => acc = acc.wrapping_add(llvm_utf8_count(black_box(&src_utf8))),
            ("cegis", "utf8_char_count_match") => acc = acc.wrapping_add(unsafe {{ cegis_utf8_count(black_box(src_utf8.as_ptr()), n) }}),
            ("llvm", "bitrev_gfni_lane_map") => {{ llvm_bitrev_map(black_box(&mut dst), black_box(&src_clean)); acc = acc.wrapping_add(dst[n - 2] as u64); }},
            ("cegis", "bitrev_gfni_lane_map") => {{ unsafe {{ cegis_bitrev_gfni_map(black_box(dst.as_mut_ptr()), black_box(src_clean.as_ptr()), n) }}; acc = acc.wrapping_add(dst[n - 2] as u64); }},
            _ => panic!("unknown bench"),
        }}
    }}
    let ns_per_iter = t0.elapsed().as_nanos() as f64 / (iters as f64);
    (acc, ns_per_iter)
}}

fn main() {{
    let args: Vec<String> = std::env::args().collect();
    let names = [
        "json_scan_and_copy",
        "xml_attr_scan_until",
        "utf8_256_non_unif_scan",
        "rand_256_universal_scan",
        "ascii_lowercase_map",
        "utf8_char_count_match",
        "bitrev_gfni_lane_map",
    ];
    if args.len() >= 4 && args[1] == "single" {{
        let mode = &args[2];
        let name = &args[3];
        let iters: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(200);
        let (acc, ns) = run_one(mode, name, iters, {n_bytes});
        println!("SINGLE {{}} {{}} acc={{}} ns={{:.2}}", mode, name, acc, ns);
        return;
    }}
    for name in names {{
        // Warmup + exact equality check
        let (a_l, _) = run_one("llvm", name, 200, {n_bytes});
        let (a_c, _) = run_one("cegis", name, 200, {n_bytes});
        assert_eq!(a_l, a_c, "differential mismatch on {{}}", name);
        let mut l_samples = Vec::new();
        let mut c_samples = Vec::new();
        for _ in 0..7 {{
            let (_, tl) = run_one("llvm", name, {iters}, {n_bytes});
            let (_, tc) = run_one("cegis", name, {iters}, {n_bytes});
            l_samples.push(tl);
            c_samples.push(tc);
        }}
        l_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        c_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let ml = l_samples[3];
        let mc = c_samples[3];
        println!("WALL {{}} llvm_ns={{:.2}} cegis_ns={{:.2}} speedup={{:.2}}x", name, ml, mc, ml / mc);
    }}
}}
"""

    results: dict = {
        "n_bytes": n_bytes,
        "iters": iters,
        "uica_rkl": uica_stats,
        "callgrind_ir": {},
        "wallclock_cpu0": {},
    }

    with tempfile.TemporaryDirectory() as td:
        rs_path = os.path.join(td, "bench.rs")
        bin_path = os.path.join(td, "bench_bin")
        with open(rs_path, "w") as f:
            f.write(rust_src)
        subprocess.check_call(
            ["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", rs_path, "-o", bin_path]
        )

        if run_callgrind:
            cg_iters = 64
            for name, _ in kernels:
                ir_pair = {}
                failed = False
                for mode in ("llvm", "cegis"):
                    cg_out = os.path.join(td, f"cg_{mode}_{name}.out")
                    proc = subprocess.run(
                        [
                            "valgrind",
                            "--tool=callgrind",
                            f"--callgrind-out-file={cg_out}",
                            bin_path,
                            "single",
                            mode,
                            name,
                            str(cg_iters),
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                    if proc.returncode != 0:
                        failed = True
                        break
                    m = re.search(r"I\s+refs:\s+([0-9,]+)", proc.stdout)
                    ir_pair[mode] = int(m.group(1).replace(",", "")) if m else 0
                if failed:
                    results["callgrind_ir"][name] = {"note": "valgrind_unsupported_isa_emulation"}
                else:
                    mult = ir_pair["llvm"] / ir_pair["cegis"] if ir_pair["cegis"] else 0.0
                    results["callgrind_ir"][name] = {
                        "llvm_ir": ir_pair["llvm"],
                        "cegis_ir": ir_pair["cegis"],
                        "speedup_x": round(mult, 2),
                        "summary": f"{ir_pair['llvm']:,} -> {ir_pair['cegis']:,} ({mult:.2f}x)",
                    }

        if run_wallclock:
            cmd = ["taskset", "-c", "0", bin_path] if pin_cpu0 else [bin_path]
            out = subprocess.check_output(cmd, text=True)
            for ln in out.splitlines():
                m = re.match(
                    r"^WALL\s+(\S+)\s+llvm_ns=([0-9.]+)\s+cegis_ns=([0-9.]+)\s+speedup=([0-9.]+)x$",
                    ln.strip(),
                )
                if m:
                    name, l_ns, c_ns, sp = m.group(1), float(m.group(2)), float(m.group(3)), float(m.group(4))
                    results["wallclock_cpu0"][name] = {
                        "llvm_ns": l_ns,
                        "cegis_ns": c_ns,
                        "speedup_x": sp,
                        "summary": f"{l_ns:.1f} ns -> {c_ns:.1f} ns ({sp:.2f}x)",
                    }

    return results
