#!/usr/bin/env python3
"""End-to-end verification, 10-family execution (Rust 2024!), trap & tamper tests for `pare-fast`.

Proves:
  1. Sub-10ms true OS end-to-end compile wall-clock across all embedded dual-AnTT (`axioms: none`) certs.
  2. 6/6 hits on `pare_work_elim`, 6/6 hits on `synthesis`, and 32/32 hits across ALL 10 families
     on `examples/pare_showcase/src/lib.rs` (zero misses, `< 10 ms` OS wall-clock!).
  3. Built-in LLVM Work-Remaining Gate keeps `sum_sq`/`sum_cube`/`affine_sum` zero-overhead native
     by default, and promotes all 32 verified Rattle leaves under `--force-rattle`.
  4. Bit-for-bit runtime equivalence of ALL 44 emitted modules (32 showcase + 12 map) compiled
     under **Rust 2024 edition** (`rustc --edition=2024 -C opt-level=3 -C target-cpu=native`).
  5. ZERO false positives on 14 adversarial decoy traps (including u7/u8 soundness, IUPAC LUT,
     IEEE-754 ReLU NaN semantics, Stage-1 duplicates, and Astra #3's `count_ones` & `add_one`).
  6. Fail-closed negative tamper controls exit non-zero and emit ZERO files.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

# Shared CI runners are slower than a workstation, so CI raises this limit.
LIMIT_MS = float(os.getenv("PARE_FAST_LIMIT_MS", "10"))

ROOT = Path(__file__).resolve().parent.parent
PARE_FAST = ROOT / "target/release/pare-fast"
CARGO_PARE = ROOT / "target/release/cargo-pare"
CERTS_TSV = ROOT / "certs/pare_certs.tsv"


def ensure_built() -> None:
    if (not PARE_FAST.is_file() or not CARGO_PARE.is_file()
            or CERTS_TSV.stat().st_mtime_ns > PARE_FAST.stat().st_mtime_ns):
        subprocess.run(
            ["cargo", "build", "--release", "--bin", "pare-fast", "--bin", "cargo-pare"],
            cwd=ROOT,
            check=True,
        )


def test_verify_all() -> None:
    t0 = time.perf_counter()
    res = subprocess.run([str(PARE_FAST), "--verify-all"], capture_output=True, text=True, check=True)
    ms = (time.perf_counter() - t0) * 1000.0
    count = len(CERTS_TSV.read_text().splitlines())
    assert count >= 43 and f"verified ALL {count} dual-AnTT" in res.stdout, res.stdout
    assert ms < 50.0, f"--verify-all took {ms:.2f} ms"
    print(f"  [PASS] --verify-all    : {res.stdout.strip()} (OS wall {ms:.3f} ms)")


def _time_fast_run(cmd: list[str], out_dir: Path, runs: int = 15) -> tuple[float, dict]:
    times_ms = []
    last_lock = None
    for _ in range(runs):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        last_lock = json.loads((out_dir / "pare.lock.json").read_text(encoding="utf-8"))
        assert "pare-fast:" in res.stdout, res.stdout
    return statistics.median(times_ms), last_lock


def test_sub10ms_and_hits() -> None:
    with tempfile.TemporaryDirectory(prefix="pare_fast_test_") as td:
        tmp = Path(td)
        for label, src, expected_hits in (
            ("pare_work_elim", ROOT / "examples/pare_work_elim/src/lib.rs", 6),
            ("synthesis", ROOT / "examples/synthesis/src/lib.rs", 6),
            ("pare_showcase", ROOT / "examples/pare_showcase/src/lib.rs", 32),
        ):
            od = tmp / label
            med_ms, lock = _time_fast_run([str(PARE_FAST), str(src), "--out", str(od)], od, runs=15)
            assert lock["verified_hits"] == expected_hits, f"{label}: got {lock['verified_hits']} != {expected_hits}\n{lock}"
            assert lock["cache_misses"] == 0, f"{label}: {lock}"
            assert med_ms < LIMIT_MS, f"{label}: median OS wall-clock {med_ms:.3f} ms >= {LIMIT_MS:g} ms!"
            for k in lock["kernels"]:
                assert k["axioms"] == [], k
                assert (od / f"{k['function']}.rs").is_file()
            if label == "pare_showcase":
                by_fn = {k["function"]: k for k in lock["kernels"]}
                assert by_fn["pare_showcase_dot_u8_i8"]["canonical_ir"] == "ai:dot_u8_i8_i32"
                assert by_fn["pare_showcase_dot_u7_i8"]["canonical_ir"] == "ai:dot_u7_i8_vpmaddubsw"
                assert by_fn["pare_showcase_sum_sq"]["gate"] == "kept_native_llvm_o1"
                assert by_fn["pare_showcase_split_add"]["gate"] == "promoted_rattle"
            print(
                f"  [PASS] {label:16s}: {lock['verified_hits']:2d}/{expected_hits:2d} dual-AnTT hits, "
                f"0 misses | OS median = {med_ms:.3f} ms (< {LIMIT_MS:g} ms target!)"
            )

        od_cp = tmp / "cargo_pare_fast"
        med_cp, lock_cp = _time_fast_run(
            [str(CARGO_PARE), "fast", str(ROOT / "examples/pare_showcase/src/lib.rs"), "--out", str(od_cp)],
            od_cp,
            runs=15,
        )
        assert lock_cp["verified_hits"] == 32 and lock_cp["cache_misses"] == 0
        assert med_cp < LIMIT_MS, f"cargo-pare fast took {med_cp:.3f} ms >= {LIMIT_MS:g} ms!"
        print(f"  [PASS] cargo-pare fast : 32/32 dual-AnTT hits (all 10 families) | OS median = {med_cp:.3f} ms (< {LIMIT_MS:g} ms target!)")


def test_negative_misclassification_traps() -> None:
    """14 adversarial decoy functions that MUST NEVER be misclassified by pare-fast!"""
    traps_src = r"""
pub fn trap_count_ones(n: u32) -> u32 {
    let mut acc = 0u32;
    for _ in 0..n { acc = acc.wrapping_add(1); }
    acc
}
pub fn trap_add_one(dst: &mut [u32]) {
    for x in dst.iter_mut() { *x = x.wrapping_add(1); }
}
pub fn trap_wrong_init_fib(n: u32) -> u32 {
    let (mut a, mut b) = (1u32, 1u32);
    for _ in 0..n { let next = a.wrapping_add(b); a = b; b = next; }
    a
}
pub fn trap_wrapping_sum(src: &[u32], init: u32) -> u32 {
    let mut acc = init;
    for &x in src { acc = acc.wrapping_add(x); }
    acc
}
pub fn trap_find_first_gt(src: &[u32], thr: u32) -> usize {
    src.iter().position(|&x| x > thr).unwrap_or(src.len())
}
pub fn trap_count_neq_byte(src: &[u8], needle: u8) -> usize {
    src.iter().filter(|&&b| b != needle).count()
}
pub fn trap_delim_missing_d3(src: &[u8], d0: u8, d1: u8, d2: u8, d3: u8) -> usize {
    src.iter().position(|&b| b == d0 || b == d1 || b == d2 || b == d2).unwrap_or(src.len())
}
pub fn trap_wrong_shift_fusion(src: &[u32], init: u32, cap: u32, a: u32, b: u32) -> u32 {
    let mut tmp = vec![0u32; src.len()];
    for i in 0..src.len() { tmp[i] = (src[i].wrapping_mul(a).wrapping_add(b)) >> 2; }
    let mut acc = init;
    for &x in &tmp { acc = acc.saturating_add(x).min(cap); }
    acc
}
pub fn trap_wrong_const_3pass(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() { dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(k)); }
    for i in 0..dst.len() { dst[i] = dst[i].min(0xbfff_fffe); }
    for i in 0..dst.len() { dst[i] = dst[i] ^ 0xa5a5_5a5a; }
}
pub fn trap_swapped_3pass(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() { dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(k)); }
    for i in 0..dst.len() { dst[i] = dst[i] ^ 0xa5a5_5a5a; }
    for i in 0..dst.len() { dst[i] = dst[i].min(0xbfff_ffff); }
}
pub fn trap_stage1_dup_delim(src: &[u8], d0: u8, d1: u8, out: &mut [u32]) -> usize {
    assert!(out.len() >= src.len());
    let mut count = 0usize;
    for i in 0..src.len() {
        let b = src[i];
        if b == d0 || b == d0 { out[count] = i as u32; count += 1; }
    }
    count
}
pub fn trap_dna_wrong_table(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    let table: [u8; 256] = {
        let mut t = [0u8; 256];
        let mut i = 0; while i < 256 { t[i] = i as u8; i += 1; }
        let mut j = 0;
        while j < 16 {
            let b = b"ACGTUMRWSYKVHDBN"[j];
            let c = b"TGCAAKYWSRMBDHVX"[j];
            t[b as usize] = c; t[b.to_ascii_lowercase() as usize] = c; j += 1;
        }
        t
    };
    let n = src.len();
    for i in 0..n { dst[i] = table[src[n - 1 - i] as usize]; }
}
pub fn trap_fma_relu_f32_max(dst: &mut [f32], src: &[f32], scale: f32, bias: f32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        let y = src[i].mul_add(scale, bias);
        dst[i] = y.max(0.0);
    }
}
pub fn trap_ascii_to_lower(dst: &mut [u8]) {
    for b in dst.iter_mut() {
        if *b >= b'A' && *b <= b'Z' { *b += 32; }
    }
}
"""
    with tempfile.TemporaryDirectory(prefix="pare_fast_traps_") as td:
        tmp = Path(td)
        src = tmp / "traps.rs"
        src.write_text(traps_src, encoding="utf-8")
        od = tmp / "out"
        subprocess.run([str(PARE_FAST), str(src), "--out", str(od)], check=True, capture_output=True)
        lock = json.loads((od / "pare.lock.json").read_text(encoding="utf-8"))
        assert lock["verified_hits"] == 0, f"SOUNDNESS FAILURE! Misclassified trap(s): {lock}"
        assert lock["cache_misses"] == 0, f"Unexpected trap lift: {lock}"
        assert list(od.glob("*.rs")) == []
        print("  [PASS] decoy traps     : 14/14 adversarial decoy loops rejected cleanly (0 false positives!)")


def test_compile_and_execute_all_families_ed2024() -> None:
    """Compile and execute ALL 44 emitted modules under Rust 2024 edition (`--force-rattle`)!"""
    with tempfile.TemporaryDirectory(prefix="pare_fast_exec_") as td:
        tmp = Path(td)
        od_w = tmp / "work_elim"
        od_s = tmp / "synthesis"
        od_sh = tmp / "showcase"
        subprocess.run([str(PARE_FAST), str(ROOT / "examples/pare_work_elim/src/lib.rs"), "--out", str(od_w)], check=True, capture_output=True)
        subprocess.run([str(PARE_FAST), str(ROOT / "examples/synthesis/src/lib.rs"), "--out", str(od_s)], check=True, capture_output=True)
        subprocess.run([str(PARE_FAST), str(ROOT / "examples/pare_showcase/src/lib.rs"), "--force-rattle", "--out", str(od_sh)], check=True, capture_output=True)

        ref_w = tmp / "ref_w.rs"
        ref_s = tmp / "ref_s.rs"
        ref_sh = tmp / "ref_sh.rs"
        ref_w.write_text((ROOT / "examples/pare_work_elim/src/lib.rs").read_text(encoding="utf-8"), encoding="utf-8")
        ref_s.write_text((ROOT / "examples/synthesis/src/lib.rs").read_text(encoding="utf-8"), encoding="utf-8")
        ref_sh.write_text((ROOT / "examples/pare_showcase/src/lib.rs").read_text(encoding="utf-8"), encoding="utf-8")

        showcase_fns = [
            "pare_showcase_reconcile", "pare_showcase_blend",
            "pare_showcase_sat_add", "pare_showcase_clamped_sat_add", "pare_showcase_min",
            "pare_showcase_and", "pare_showcase_or", "pare_showcase_sat_add_shr3",
            "pare_showcase_find_ge",
            "pare_showcase_json_delim4", "pare_showcase_non_ascii", "pare_showcase_count_newlines",
            "pare_showcase_fused_scaled_sum", "pare_showcase_fused_transform_sum", "pare_showcase_fused_3pass",
            "pare_showcase_prefix_sum", "pare_showcase_fib",
            "pare_showcase_affine_rec", "pare_showcase_affine_sum",
            "pare_showcase_sum_sq", "pare_showcase_sum_cube", "pare_showcase_split_add",
            "pare_showcase_index_delim4", "pare_showcase_index_delim2",
            "pare_showcase_count_bytes4", "pare_showcase_ascii_upper", "pare_showcase_dna_revcomp",
            "pare_showcase_dot_i16", "pare_showcase_dot_u8_i8", "pare_showcase_dot_u7_i8",
            "pare_showcase_fma_saxpy", "pare_showcase_fma_relu",
        ]
        work_fns = [
            "stock_reconciliation", "raise_floor", "sat_min_collapse",
            "bounded_gap", "double_xor_mask", "distributive_scale",
        ]
        synth_fns = ["scaled_add", "saturating", "distance", "blend", "threshold", "mix"]

        decls = [
            f'#[path = "{ref_w}"] mod ref_w;',
            f'#[path = "{ref_s}"] mod ref_s;',
            f'#[path = "{ref_sh}"] mod ref_sh;',
        ]
        for fn in work_fns:
            decls.append(f'#[path = "{od_w / (fn + ".rs")}"] mod ew_{fn};')
        for fn in synth_fns:
            decls.append(f'#[path = "{od_s / (fn + ".rs")}"] mod es_{fn};')
        for fn in showcase_fns:
            decls.append(f'#[path = "{od_sh / (fn + ".rs")}"] mod e_{fn};')

        harness = "\n".join(decls) + r"""

fn lcg(st: &mut u64) -> u32 {
    *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*st >> 32) as u32
}

fn check_map3<F1: Fn(&mut [u32], &[u32], u32), F2: Fn(&mut [u32], &[u32], u32)>(name: &str, f1: F1, f2: F2) {
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    for &n in &[0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 131] {
        for &k in &[0u32, 1, 7, 31, 0x7FFF_FFFF, 0xFFFF_FFF8, u32::MAX, 0x1234_ABCD] {
            let mut d1: Vec<u32> = (0..n).map(|i| match i % 7 { 0 => 0, 1 => u32::MAX, _ => lcg(&mut rng) }).collect();
            let s: Vec<u32> = (0..n).map(|i| match i % 5 { 0 => 0, 1 => u32::MAX, _ => lcg(&mut rng) }).collect();
            let mut d2 = d1.clone();
            f1(&mut d1, &s, k);
            f2(&mut d2, &s, k);
            assert_eq!(d1, d2, "MISMATCH {name} n={n} k={k:#x}");
        }
    }
}

fn main() {
    check_map3("w::stock_reconciliation", |d, s, _| ref_w::stock_reconciliation(d, s), |d, s, _| ew_stock_reconciliation::stock_reconciliation(d, s));
    check_map3("w::raise_floor", ref_w::raise_floor, ew_raise_floor::raise_floor);
    check_map3("w::sat_min_collapse", |d, s, _| ref_w::sat_min_collapse(d, s), |d, s, _| ew_sat_min_collapse::sat_min_collapse(d, s));
    check_map3("w::bounded_gap", ref_w::bounded_gap, ew_bounded_gap::bounded_gap);
    check_map3("w::double_xor_mask", ref_w::double_xor_mask, ew_double_xor_mask::double_xor_mask);
    check_map3("w::distributive_scale", ref_w::distributive_scale, ew_distributive_scale::distributive_scale);
    check_map3("s::scaled_add", ref_s::scaled_add, es_scaled_add::scaled_add);
    check_map3("s::saturating", ref_s::saturating, es_saturating::saturating);
    check_map3("s::distance", ref_s::distance, es_distance::distance);
    check_map3("s::blend", ref_s::blend, es_blend::blend);
    check_map3("s::threshold", ref_s::threshold, es_threshold::threshold);
    check_map3("s::mix", ref_s::mix, es_mix::mix);
    check_map3("sh::reconcile", |d, s, _| ref_sh::pare_showcase_reconcile(d, s), |d, s, _| e_pare_showcase_reconcile::pare_showcase_reconcile(d, s));
    check_map3("sh::blend", ref_sh::pare_showcase_blend, e_pare_showcase_blend::pare_showcase_blend);
    check_map3("sh::fused_3pass", ref_sh::pare_showcase_fused_3pass, e_pare_showcase_fused_3pass::pare_showcase_fused_3pass);

    let mut rng = 0xDEAD_BEEF_9988_7766u64;
    let lens = [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 127, 128, 129, 257];

    for &n in &lens {
        let v: Vec<u32> = (0..n).map(|i| match i % 11 { 0 => 0, 1 => u32::MAX, _ => lcg(&mut rng) % 5000 }).collect();
        for &init in &[0u32, 17, 1000, u32::MAX] {
            assert_eq!(ref_sh::pare_showcase_sat_add(&v, init), e_pare_showcase_sat_add::pare_showcase_sat_add(&v, init));
            assert_eq!(ref_sh::pare_showcase_min(&v, init), e_pare_showcase_min::pare_showcase_min(&v, init));
            assert_eq!(ref_sh::pare_showcase_and(&v, init), e_pare_showcase_and::pare_showcase_and(&v, init));
            assert_eq!(ref_sh::pare_showcase_or(&v, init), e_pare_showcase_or::pare_showcase_or(&v, init));
            assert_eq!(ref_sh::pare_showcase_sat_add_shr3(&v, init), e_pare_showcase_sat_add_shr3::pare_showcase_sat_add_shr3(&v, init));
            for &cap in &[0u32, 17, 500, 50_000, u32::MAX] {
                assert_eq!(ref_sh::pare_showcase_clamped_sat_add(&v, init, cap), e_pare_showcase_clamped_sat_add::pare_showcase_clamped_sat_add(&v, init, cap));
                assert_eq!(ref_sh::pare_showcase_fused_scaled_sum(&v, 3, 11, init, cap), e_pare_showcase_fused_scaled_sum::pare_showcase_fused_scaled_sum(&v, 3, 11, init, cap));
                assert_eq!(ref_sh::pare_showcase_fused_transform_sum(&v, init, cap, 3, 11), e_pare_showcase_fused_transform_sum::pare_showcase_fused_transform_sum(&v, init, cap, 3, 11));
            }
        }
        for &thr in &[0u32, 100, 4999, 5000, u32::MAX] {
            assert_eq!(ref_sh::pare_showcase_find_ge(&v, thr), e_pare_showcase_find_ge::pare_showcase_find_ge(&v, thr));
        }
        let mut p1 = v.clone(); let mut p2 = v.clone();
        ref_sh::pare_showcase_prefix_sum(&mut p1);
        e_pare_showcase_prefix_sum::pare_showcase_prefix_sum(&mut p2);
        assert_eq!(p1, p2);

        // Byte scanners + Stage-1 bitmask + LUT/DNA/uppercase
        let raw_b: Vec<u8> = (0..n).map(|i| (i * 13 + 37) as u8).collect();
        assert_eq!(ref_sh::pare_showcase_json_delim4(&raw_b, b',', b':', b'"', b'\n'), e_pare_showcase_json_delim4::pare_showcase_json_delim4(&raw_b, b',', b':', b'"', b'\n'));
        assert_eq!(ref_sh::pare_showcase_non_ascii(&raw_b), e_pare_showcase_non_ascii::pare_showcase_non_ascii(&raw_b));
        assert_eq!(ref_sh::pare_showcase_count_newlines(&raw_b, b'\n'), e_pare_showcase_count_newlines::pare_showcase_count_newlines(&raw_b, b'\n'));
        let mut out1 = vec![0u32; n]; let mut out2 = vec![0u32; n];
        let c1 = ref_sh::pare_showcase_index_delim4(&raw_b, b',', b':', b'"', b'\n', &mut out1);
        let c2 = e_pare_showcase_index_delim4::pare_showcase_index_delim4(&raw_b, b',', b':', b'"', b'\n', &mut out2);
        assert_eq!((c1, &out1[..c1]), (c2, &out2[..c2]));
        let c3 = ref_sh::pare_showcase_index_delim2(&raw_b, b';', b'\n', &mut out1);
        let c4 = e_pare_showcase_index_delim2::pare_showcase_index_delim2(&raw_b, b';', b'\n', &mut out2);
        assert_eq!((c3, &out1[..c3]), (c4, &out2[..c4]));

        let mut h1 = [0usize; 4]; let mut h2 = [0usize; 4];
        ref_sh::pare_showcase_count_bytes4(&raw_b, b'A', b'C', b'G', b'T', &mut h1);
        e_pare_showcase_count_bytes4::pare_showcase_count_bytes4(&raw_b, b'A', b'C', b'G', b'T', &mut h2);
        assert_eq!(h1, h2);

        let mut u1 = raw_b.clone(); let mut u2 = raw_b.clone();
        ref_sh::pare_showcase_ascii_upper(&mut u1);
        e_pare_showcase_ascii_upper::pare_showcase_ascii_upper(&mut u2);
        assert_eq!(u1, u2);

        let mut rc1 = vec![0u8; n]; let mut rc2 = vec![0u8; n];
        ref_sh::pare_showcase_dna_revcomp(&mut rc1, &raw_b);
        e_pare_showcase_dna_revcomp::pare_showcase_dna_revcomp(&mut rc2, &raw_b);
        assert_eq!(rc1, rc2);

        // Quantized AI dot products
        let a16: Vec<i16> = (0..n).map(|i| match i % 9 { 0 => i16::MIN, 1 => i16::MAX, _ => lcg(&mut rng) as i16 }).collect();
        let b16: Vec<i16> = (0..n).map(|i| match i % 7 { 0 => i16::MIN, 1 => i16::MAX, _ => lcg(&mut rng) as i16 }).collect();
        assert_eq!(ref_sh::pare_showcase_dot_i16(&a16, &b16), e_pare_showcase_dot_i16::pare_showcase_dot_i16(&a16, &b16));

        let au8: Vec<u8> = (0..n).map(|i| match i % 7 { 0 => 255, 1 => 0, _ => lcg(&mut rng) as u8 }).collect();
        let au7: Vec<u8> = au8.iter().map(|&x| x & 0x7f).collect();
        let bi8: Vec<i8> = (0..n).map(|i| match i % 5 { 0 => -128, 1 => 127, _ => lcg(&mut rng) as i8 }).collect();
        assert_eq!(ref_sh::pare_showcase_dot_u8_i8(&au8, &bi8), e_pare_showcase_dot_u8_i8::pare_showcase_dot_u8_i8(&au8, &bi8));
        assert_eq!(ref_sh::pare_showcase_dot_u7_i8(&au7, &bi8), e_pare_showcase_dot_u7_i8::pare_showcase_dot_u7_i8(&au7, &bi8));

        // IEEE-754 f32 FMA3 (non-NaN bit-exact including -0.0, subnormals, +/-Inf)
        let fsrc: Vec<f32> = (0..n).map(|i| match i % 8 { 0 => -0.0, 1 => 0.0, 2 => f32::from_bits(1), 3 => -3.25, _ => ((lcg(&mut rng) as i32) % 1000) as f32 * 0.125 }).collect();
        let mut fd1: Vec<f32> = (0..n).map(|i| ((i as i32) - 50) as f32 * 0.25).collect();
        let mut fd2 = fd1.clone();
        ref_sh::pare_showcase_fma_saxpy(&mut fd1, &fsrc, -1.75);
        e_pare_showcase_fma_saxpy::pare_showcase_fma_saxpy(&mut fd2, &fsrc, -1.75);
        for (x, y) in fd1.iter().zip(&fd2) { assert_eq!(x.to_bits(), y.to_bits()); }

        let mut fr1 = vec![0.0f32; n]; let mut fr2 = vec![0.0f32; n];
        ref_sh::pare_showcase_fma_relu(&mut fr1, &fsrc, 2.5, -1.25);
        e_pare_showcase_fma_relu::pare_showcase_fma_relu(&mut fr2, &fsrc, 2.5, -1.25);
        for (x, y) in fr1.iter().zip(&fr2) { assert_eq!(x.to_bits(), y.to_bits()); }
    }

    for &n in &[0u32, 1, 2, 3, 7, 10, 63, 64, 1000, 65535, 65536, 65537] {
        assert_eq!(ref_sh::pare_showcase_fib(n), e_pare_showcase_fib::pare_showcase_fib(n));
        assert_eq!(ref_sh::pare_showcase_affine_rec(n, 7, 1664525, 1013904223), e_pare_showcase_affine_rec::pare_showcase_affine_rec(n, 7, 1664525, 1013904223));
        assert_eq!(ref_sh::pare_showcase_affine_sum(n, 13, 19, 23), e_pare_showcase_affine_sum::pare_showcase_affine_sum(n, 13, 19, 23));
        assert_eq!(ref_sh::pare_showcase_sum_sq(n), e_pare_showcase_sum_sq::pare_showcase_sum_sq(n));
        assert_eq!(ref_sh::pare_showcase_sum_cube(n), e_pare_showcase_sum_cube::pare_showcase_sum_cube(n));
        assert_eq!(ref_sh::pare_showcase_split_add(n, 13, 19, 23), e_pare_showcase_split_add::pare_showcase_split_add(n, 13, 19, 23));
    }

    println!("ALL 44 EMITTED DUAL-ANTT KERNELS (RUST 2024, ALL 10 FAMILIES) MATCH BIT-FOR-BIT!");
}
"""
        main_rs = tmp / "harness.rs"
        main_rs.write_text(harness, encoding="utf-8")
        exe = tmp / "harness"
        subprocess.run(
            ["rustc", "--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native", str(main_rs), "-o", str(exe)],
            check=True,
        )
        res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "ALL 44 EMITTED DUAL-ANTT KERNELS (RUST 2024, ALL 10 FAMILIES) MATCH BIT-FOR-BIT!" in res.stdout
        print(f"  [PASS] runtime exec    : {res.stdout.strip()}")


def test_negative_tamper_controls() -> None:
    orig_lines = CERTS_TSV.read_text(encoding="utf-8").splitlines()
    with tempfile.TemporaryDirectory(prefix="pare_fast_tamper_") as td:
        tmp = Path(td)
        tampered1 = []
        for line in orig_lines:
            cols = line.split("\t")
            if cols[0] == "map:src":
                hx = cols[9]
                cols[9] = ("0" if hx[0] != "0" else "1") + hx[1:]
            tampered1.append("\t".join(cols))
        t1_tsv = tmp / "tamper_code.tsv"
        t1_tsv.write_text("\n".join(tampered1) + "\n", encoding="utf-8")
        od1 = tmp / "out1"
        r1 = subprocess.run(
            [str(PARE_FAST), str(ROOT / "examples/pare_work_elim/src/lib.rs"), "--certs", str(t1_tsv), "--out", str(od1)],
            capture_output=True, text=True,
        )
        assert r1.returncode != 0 and "TAMPERED" in r1.stderr
        assert not od1.exists() or list(od1.iterdir()) == []
        print("  [PASS] negative ctrl 1 : flipped code nibble rejected fail-closed (0 files written)")

        cols0 = orig_lines[0].split("\t")
        cols0[5] = ("0" if cols0[5][0] != "0" else "1") + cols0[5][1:]
        t2_tsv = tmp / "tamper_sha.tsv"
        t2_tsv.write_text("\n".join(["\t".join(cols0)] + orig_lines[1:]) + "\n", encoding="utf-8")
        r2 = subprocess.run([str(PARE_FAST), "--certs", str(t2_tsv), "--verify-all"], capture_output=True, text=True)
        assert r2.returncode != 0 and "TAMPERED" in r2.stderr
        print("  [PASS] negative ctrl 2 : flipped SHA-256 digest rejected by --verify-all")

        cols0 = orig_lines[0].split("\t")
        cols0[9] = cols0[9][:-2]
        t3_tsv = tmp / "tamper_len.tsv"
        t3_tsv.write_text("\n".join(["\t".join(cols0)] + orig_lines[1:]) + "\n", encoding="utf-8")
        r3 = subprocess.run([str(PARE_FAST), "--certs", str(t3_tsv), "--verify-all"], capture_output=True, text=True)
        assert r3.returncode != 0 and "length mismatch" in r3.stderr
        print("  [PASS] negative ctrl 3 : truncated machine-code bytes rejected fail-closed")


def test_byte_dispatch() -> None:
    """Check three distinct keys, both width options, fallback and fail-closed emission."""
    with tempfile.TemporaryDirectory(prefix="pare_bytes_") as td:
        work = Path(td)
        src = work / "cases.rs"
        src.write_text("""
pub fn first(a:u8, s:&[u8], b:u8, c:u8) -> usize {
    s.iter().position(|x| c == *x || *x == a || *x == b).unwrap_or(s.len())
}
pub fn repeated(s:&[u8], a:u8, b:u8, c:u8) -> usize {
    s.iter().position(|&x| x == a || x == b || x == a).unwrap_or(s.len())
}
pub fn shadow(s:&[u8], a:u8, b:u8, c:u8) -> usize {
    s.iter().position(|&a| a == a || a == b || a == c).unwrap_or(s.len())
}
pub fn offsets(s:&[u8], a:u8, b:u8, out:&mut [u32]) -> usize {
    assert!(out.len() >= s.len());
    let mut n = 0usize;
    for i in 0..s.len() {
        let x = s[i];
        if x == a || x == b { out[n] = i as u32; n += 1; }
    }
    n
}
""")
        key = "stage1:index_delim2_u32"
        records = CERTS_TSV.read_text().splitlines()
        old = work / "old.tsv"
        old.write_text("\n".join(r for r in records if not r.startswith(key + "_wide\t")) + "\n")
        for mode in ("auto", "32", "64", "legacy"):
            args = ["--certs", old] if mode == "legacy" else ["--index-width", mode]
            subprocess.run([PARE_FAST, src, "--out", work, *args], capture_output=True, check=True)
            lock = json.loads((work / "pare.lock.json").read_text())
            got = {k["function"]: k for k in lock["kernels"]}
            assert set(got) == {"first", "offsets"}, got
            assert got["first"]["canonical_ir"] == "bytes:find_first_delim3"
            assert got["offsets"]["canonical_ir"] == key + ("_wide" if mode == "64" else "")
            assert ("large_input" in got["offsets"]) == (mode == "auto")
            if mode == "auto":
                assert got["offsets"]["large_input"]["canonical_ir"] == key + "_wide"
                assert got["offsets"]["large_input"]["min_len"] == 16384
            (work / "check.rs").write_text("""
mod first;
mod offsets;
fn main() {
    for n in (0..=257).chain([16383, 16384, 16385, 32767, 32768, 65537]) {
        let data: Vec<u8> = (0..n).map(|i| (i * 37) as u8).collect();
        for (a,b,c) in [(128, 254, 9), (1, 1, 1), (0, 9, 0)] {
            let gold = data.iter().position(|x| [a,b,c].contains(x)).unwrap_or(n);
            assert_eq!(first::first(a, &data, b, c), gold);
            let mut out = vec![u32::MAX; n+1];
            let count = offsets::offsets(&data, a, b, &mut out);
            let want: Vec<_> = data.iter().enumerate()
                .filter_map(|(i,&x)| (x==a || x==b).then_some(i as u32)).collect();
            assert_eq!(&out[..count], &want);
            assert!(out[count..].iter().all(|&x| x == u32::MAX));
        }
    }
}
""")
            for cpu in (["native", "x86-64"] if mode == "auto" else ["native"]):
                subprocess.run(["rustc", "--edition=2024", "-O", "-C", f"target-cpu={cpu}",
                                "check.rs", "-o", "check"], cwd=work, check=True)
                subprocess.run([work / "check"], check=True)
        bad = work / "bad.tsv"
        bad.write_text("\n".join(r + "ff" if r.startswith(key + "_wide\t") else r for r in records))
        for args in (["--certs", bad], ["--index-width", "128"]):
            output = work / "rejected"
            res = subprocess.run([PARE_FAST, src, "--out", output, *args], capture_output=True)
            assert res.returncode != 0 and not output.exists()
        print("  [PASS] three-key search, width selection, fallback, tampered wide record")


def main() -> None:
    print("Running hardened pare-fast verification (Rust 2024, 10 families, 14 traps, 3 tampers)...")
    ensure_built()
    test_verify_all()
    test_byte_dispatch()
    test_sub10ms_and_hits()
    test_negative_misclassification_traps()
    test_compile_and_execute_all_families_ed2024()
    test_negative_tamper_controls()
    print("ALL pare-fast tests passed!")


if __name__ == "__main__":
    main()
