# Pare Official Language-Speed Benchmark Baseline (v1.0)

> [!NOTE]
> **Reproducible Baseline for Progress Tracking:** Every single Pare number below was produced by compiling **unmodified, 100% safe Rust** through `./target/release/pare-fast` (`0.23–0.59 ms` compile time, **31 dual-AnTT `axioms: none` certificates**), executed sequentially on a **100% quiet pinned Intel Core i9-14900K (`BENCH_CPU=0`)** against `rustc 1.99.0-nightly` (LLVM 23.1.0, `-C opt-level=3 -C target-cpu=native`), with **100% bit-for-bit output verification** across all 61 cases.
>
> **Re-run command:** `BENCH_CPU=0 bash benchmarks/run_all.sh` (git base `44a49a1`).

---

## Executive Summary (Plain English)

| Official Benchmark Track | Pare Compile Time | Headline Speedups vs `-O3` Rust | Honest Bottlenecks Exposed (Next Targets!) |
|---|---:|---|---|
| **Track 1: 1BRC & JSON/CSV** *(140 MB 1BRC + 32 MiB JSON/CSV)* | **0.23 ms** *(0.94 ms OS)* | **18.55×** long JSON string (`63.4 GB/s`), **4.58×** 140 MB ASCII check (`25.0 GB/s`, beating stdlib `is_ascii()`!), **1.88×** 140 MB row count | Full 1BRC E2E **1.00×** & CSV **0.82×** because delimiters are only 7–8 bytes apart — needs a **multi-hit bitmask scanner** (`simdjson` Stage-1 style)! |
| **Track 2: TSVC Integer Loops** *(41 cases: L2 128 KiB, L3 4 MiB, RAM 32 MiB)* | **0.48 ms** | **5.68× geomean** overall (**2.04×** full-scan geomean, **33.45×** early-exit geomean); **566×** fused map-reduce, **8.7×** full clamped sum, **2.30×** prefix sum | Simple single-pass maps (`SAXPY`, `blend`, `double_xor`) stay **~1.00×** because LLVM 23 already hits cache bandwidth (and `wrapping_sum` is cleanly left native). |
| **Track 3: CLBG Benchmarks Game** *(25M DNA bases = 25.4 MB FASTA)* | **0.59 ms** | **634,697×** 32-bit LCG chunk seeks, **54,751×** Fib (`7,073×` odd), **7.08×** revcomp record/line scan, **5.12×** `k-nucleotide` 1-mers, **1.37×** full end-to-end `revcomp` | Simple scalar sums (`sum_sq`, `sum_cube`, `affine_sum`) are **0.63×–0.88×** because LLVM 23 already folds them to ~1 ns — gate them on the LLVM Oracle! |

---

## Track 1: 1BRC (One Billion Row Challenge) & JSON/CSV Structural Scanning
*All 10 benchmarks passed bit-for-bit (`fnv1a64=cb46f633db279ad0`, 10,000,000 rows, 152 weather stations, 140.7 MB).*

| Benchmark | Data Size | Native Rust | Pare-Fast | Speedup | Pare Throughput | Takeaway |
|---|---:|---:|---:|---:|---:|---|
| `json_long_payload_scan_4MB` | 4.0 MiB | 1.227 ms | 0.066 ms | **18.55×** | **63.4 GB/s** | Huge AVX2 win on long strings |
| `stride_256B_control` *(diagnostic)* | 32.0 MiB | 13.145 ms | 1.797 ms | **7.31×** | **18.7 GB/s** | Strong win at 256 B spacing |
| `1brc_ascii_check_140MB` | 140.7 MB | 25.816 ms | 5.634 ms | **4.58×** | **25.0 GB/s** | **1.04× faster than Rust `is_ascii()`** while returning exact index! |
| `1brc_row_count_140MB` | 140.7 MB | 10.930 ms | 5.828 ms | **1.88×** | **24.1 GB/s** | Near DDR5 single-core read roofline |
| `1brc_delimiters_only_10M_rows` | 140.7 MB | 148.287 ms | 114.938 ms | **1.29×** | 1.22 GB/s | Short 7 B average spacing limits 1-hit calls |
| `json_structural_scan_32MB` | 32.0 MiB | 22.636 ms | 20.242 ms | **1.12×** | 1.66 GB/s | Mixed short/long JSON tokens |
| `1brc_full_e2e_10M_rows` | 140.7 MB | 209.094 ms | 208.625 ms | **1.00×** | 0.67 GB/s | Projected 1B rows: **20.91s → 20.86s** (needs batch bitmask!) |
| `json_regular_records_only` | 29.4 MB | 19.335 ms | 20.135 ms | 0.96× | 1.46 GB/s | 8.5 B average token spacing |
| `csv_row_and_delim_scan_32MB` | 32.0 MiB | 23.904 ms | 28.980 ms | 0.82× | 1.16 GB/s | 7.3 B spacing pays per-call setup |
| `stride_8B_control` *(diagnostic)* | 32.0 MiB | 13.671 ms | 23.232 ms | 0.59× | 1.44 GB/s | **Smoking gun:** 1-hit API re-broadcasts every 8 bytes! |

---

## Track 2: TSVC (Argonne/UIUC Test Suite for Vectorizing Compilers — Integer Subset)
*41 cases across classic TSVC `LEN_1D = 32,000` (128 KiB L2), `1,048,576` (4 MiB L3), and `8,388,608` (32 MiB DDR5). **2,788/2,788 paired bit-exact checks passed.***

- **Overall Geometric Mean (all 41 cases):** **5.68×**
- **Full-Scan Geometric Mean (26 cases, zero early exit):** **2.04×**
- **Early-Exit Geometric Mean (15 cases):** **33.45×**

| TSVC Kernel | Size | LLVM Native | Native (µs) | Pare (µs) | Speedup | Pare GB/s |
|---|---:|---|---:|---:|---:|---:|
| `s_fusion_map_reduce` (1% absorb) | 32 MiB | avx2+scalar | 9,783.7 | 17.3 | **566.30×** | 1,942 |
| `s_fusion_map_reduce` (1% absorb) | 4 MiB | avx2+scalar | 423.1 | 0.87 | **484.35×** | 4,802 |
| `s_fusion_map_reduce` (10% absorb) | 32 MiB | avx2+scalar | 9,798.6 | 156.5 | **62.62×** | 214 |
| `s_fusion_map_reduce` (50% absorb) | 32 MiB | avx2+scalar | 10,330.2 | 806.1 | **12.82×** | 41.6 |
| `s_fusion_map_reduce` (**100% full**) | 32 MiB | avx2+scalar | 10,982.5 | 1,778.8 | **6.17×** | 18.9 |
| `s311_clamped_reduction` (10% absorb) | 128 KiB / 4 MiB | scalar | 6.6 / 213.5 | 0.12 / 6.0 | **57.01× / 35.56×** | 1,103 / 698 |
| `s311_clamped_reduction` (**100% full**) | 128 KiB / 4 MiB | scalar | 10.2 / 348.1 | 1.18 / 72.3 | **8.70× / 4.82×** | 109 / 58 |
| `s315_min_reduction` (10% zero-hit) | 128 KiB / 4 MiB | avx2 | 0.58 / 64.4 | 0.09 / 6.5 | **6.68× / 9.88×** | 1,471 / 644 |
| `s3110_find_first_ge` (10% hit) | 128 KiB / 4 MiB | scalar | 0.59 / 18.3 | 0.10 / 2.7 | **6.19× / 6.78×** | 1,333 / 1,556 |
| `s3110_find_first_ge` (**100% full**) | 128 KiB / 4 MiB | scalar | 5.84 / 184.1 | 0.94 / 64.9 | **6.25× / 2.84×** | 137 / 64.6 |
| `s311_sat_add_reduction` (**100% full**) | 128 KiB / 4 MiB | scalar | 5.60 / 182.9 | 0.87 / 61.6 | **6.41× / 2.97×** | 147 / 68.1 |
| `s111_prefix_sum` (**100% full**) | 128 KiB / 4 MiB | scalar | 5.62 / 188.0 | 2.44 / 83.1 | **2.30× / 2.26×** | 105 / 101 |
| `s_fusion_3pass_pipeline` (**100% full**) | 128 KiB / 4 MiB / 32 MiB | avx2 | 4.36 / 310.8 / 6,023 | 1.80 / 169.3 / 2,837 | **2.43× / 1.84× / 2.12×** | 214 / 74 / 35 |
| `s_work_elim_reconcile` / `double_xor` / `blend` | 128 KiB / 4 MiB | avx2 | — | — | 0.98× – 1.08× | Parity at L2/L3 |
| `s000_control_saxpy` *(honest control)* | 128 KiB / 4 MiB | avx2 | 1.84 / 140.7 | 1.95 / 140.2 | 0.95× / 1.00× | Parity control |
| `s311_control_wrapping_sum` *(untouched)* | 128 KiB / 4 MiB | avx2 | 0.61 / 63.7 | 0.61 / 63.8 | **1.00× / 1.00×** | Cleanly skipped |

---

## Track 3: CLBG (Computer Language Benchmarks Game — 25M DNA Bases)
*25,000,000 DNA bases (`25,416,745` byte FASTA corpus). All 10 benchmarks bit-exact across 10 paired rounds.*

| CLBG Benchmark | Native Rust | Pare-Fast | Speedup | Notes |
|---|---:|---:|---:|---|
| `clbg_fasta_lcg_seek8` *(8 parallel chunk seeks, 25M)* | 79.52 ms | **125.3 ns** | **634,697×** | 32-bit wrapping LCG (`mod 2^32`; official CLBG uses mod `139968`) |
| `clbg_fib_mod32` (`n = 1,048,576`) | 202.21 µs | **3.69 ns** | **54,751×** | Low-16-zero fast path |
| `clbg_fib_mod32` (`n = 1,048,575`, odd) | 189.35 µs | **26.77 ns** | **7,073×** | General odd `O(log n)` path |
| `clbg_revcomp_record_and_line_scan` (25.4 MB) | 11.08 ms | **1.56 ms** | **7.08×** | Headers + ASCII + line counts (`16.25 GB/s`) |
| `clbg_knucleotide_three_1mer` (25.4 MB) | 8.73 ms | **1.71 ms** | **5.12×** | Index `>THREE` + lines + sorted `A/C/G/T` counts (`14.90 GB/s`) |
| `clbg_revcomp_in_memory` (**Full E2E transform**) | 21.69 ms | **15.87 ms** | **1.37×** | Full IUPAC complement + line re-wrap, in memory |
| `clbg_revcomp_full_e2e` (**Full E2E + disk I/O**) | 40.11 ms | **34.10 ms** | **1.18×** | Complete warm file read → transform → file write |
| `clbg_sum_sq` / `sum_cube` / `affine_sum` (`n=10M`) | 0.73–1.02 ns | 1.16–1.18 ns | 0.63×–0.88× | **Honest loss:** LLVM 23 already collapses to closed form; out-of-line call adds ~0.4 ns |

---

## What This Baseline Tells Us to Build Next (Clear Progress Targets!)

This baseline immediately pinpoints **4 high-leverage wins** we can measure directly against v1.0:

1. **Multi-Hit Bitmask Byte Scanner (`scan_delim4_mask` — `simdjson` Stage-1 style):** Consuming all delimiter bits inside each 32B/64B AVX2 register (`vpmovmskb` + `tzcnt` + `blsr`) instead of returning 1 hit per call will flip **1BRC Full E2E (`1.00×`)**, **JSON Structural (`1.12×`)**, and **CSV (`0.82×`)** into **3×–10×+ end-to-end wins**!
2. **Fused AVX2 Byte-Lookup & Reverse-Complement Kernel (`vpshufb` LUT):** Turning CLBG `reverse-complement` end-to-end from **1.37×** into **4×–8×** by fusing byte-reversal + IUPAC table complement into one verified AVX2 loop.
3. **LLVM Work-Remaining Gate on Scalar Polynomials + Rust 2024 `#[unsafe(link_section)]`:** Eliminates the `0.63×–0.88×` call-overhead losses on `sum_sq`/`sum_cube`/`affine_sum` (keeping LLVM's inline 0.7 ns code whenever LLVM already deleted the loop!) and makes emitted modules 100% native Rust 2024 edition.
4. **Full Rust Port + "Pare Pare" Self-Hosting:** Port Pare v2 IR + Z3/e-graph discovery to Rust and run `pare-fast` on `antt`'s own lexer (using our verified byte scanners!).
