# Pare · Official Language-Speed Benchmark Baseline
## Track 3 — CLBG DNA and scalar recurrences

**File-to-file reverse complement took 42.84 ms in native Rust and 35.78 ms with Pare.** That is a **1.197× speedup** and **16.46% less elapsed time** for a 25,416,745-byte FASTA file. Pare won all ten file pairs. The isolated scan improved 5.77×. Reading, copying, reversing, complementing, wrapping and writing the records still account for most of the full operation.

Pare led on seven of ten median comparisons. Native Rust led on all three sums. Several rows measure parts of the same program, so an aggregate speedup would double-count work.

### DNA results

| Operation | Native ms | Pare ms | Speedup | Paired range | Pare wins | Native GB/s | Pare GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full reverse complement with file I/O | 42.837 | 35.785 | **1.197×** | 1.17–1.23× | 10/10 | 0.593 | 0.710 |
| Full transform in memory | 24.313 | 17.477 | **1.391×** | 1.34–1.53× | 10/10 | 1.045 | 1.454 |
| Record boundaries, ASCII and line counts | 12.292 | 2.131 | **5.770×** | 4.30–6.60× | 10/10 | 2.068 | 11.930 |
| THREE indexing, line counts and sorted 1-mers | 9.415 | 1.838 | **5.121×** | 4.69–5.57× | 10/10 | 2.700 | 13.826 |

**Input size.** The [CLBG generator](https://benchmarksgame-team.pages.debian.net/benchmarksgame/program/fasta-rust-1.html) emits 2N, 3N and 5N bases. I chose `N = 2,500,000` for exactly **25 million bases**. The upstream performance argument `N = 25,000,000` yields 250 million bases. This local Pare baseline uses the smaller file requested for Track 3. ONE repeats the 287-base ALU sequence. TWO and THREE draw continuously from the [official generator](https://benchmarksgame-team.pages.debian.net/benchmarksgame/description/fasta.html) with seed 42, multiplier 3,877, increment 29,573 and modulus **139,968**.

**File boundary.** The timed file test opens the input, reads it line by line into a growing buffer, validates ASCII, indexes all records, counts line feeds, strips the lines, applies the [full complement table](https://benchmarksgame-team.pages.debian.net/benchmarksgame/description/revcomp.html) in reverse order, rewraps at 60 bases, writes the file and closes it. The page cache is warm. Process startup, FASTA generation, durable sync, output readback and verification are excluded. GB/s counts one logical input file, irrespective of passes. The in-memory row includes output allocation. The scan row measures just the three lifted byte operations used in that transform. Timings from separate rows are not additive.

**k-nucleotide scope.** The measured subset locates `>THREE`, counts its 208,334 sequence lines, counts all 12,500,000 bases with four byte counts, then sorts and formats the frequencies. The [full CLBG program](https://benchmarksgame-team.pages.debian.net/benchmarksgame/description/knucleotide.html) also requires hash-table updates and longer k-mers. Both sides returned A 3,787,075 (30.297%), T 3,768,827 (30.151%), C 2,474,784 (19.798%) and G 2,469,314 (19.755%).

### Arithmetic results

| Operation | Native time | Pare time | Speedup | Paired range | Pare wins |
|---|---:|---:|---:|---:|---:|
| Eight independent wrapping LCG seeks | 87.086 ms | 137.003 ns | **635,650×** | 603,806–649,500× | 10/10 |
| Fibonacci 1,048,575 | 204.809 µs | 29.401 ns | **6,966×** | 6,819–7,059× | 10/10 |
| Fibonacci 1,048,576 | 203.863 µs | 3.771 ns | **54,065×** | 52,648–56,366× | 10/10 |
| Sum of squares, 10M terms | 0.742 ns | 1.178 ns | 0.630× | 0.618–0.857× | 0/10 |
| Sum of cubes, 10M terms | 1.054 ns | 1.202 ns | 0.877× | 0.739–1.024× | 1/10 |
| Affine sum, 10M terms | 1.121 ns | 1.412 ns | 0.794× | 0.705–0.826× | 0/10 |

**The large LCG ratio measures only seeking.** Pare's `series:affine_recurrence` uses arithmetic **modulo 2³²**, with `a = 1664525` and `c = 1013904223` here. Eight serial calls model worker offsets `k × 3,125,000` for `k = 1..8`. Each restarts at 42. That means 112,500,000 sequential native updates versus eight logarithmic jumps. A streaming generator could share work across positions. This test neither launches worker threads nor generates FASTA output. Its ratio does not apply to CLBG's modulus-139,968 generator.

**Fibonacci.** Native code retains a linear loop. Pare uses logarithmic matrix powering. The odd input takes the general path. When the low 16 bits are zero, Pare starts from the precomputed 65,536-step matrix. This explains why the adjacent power of two is much faster. The respective outputs modulo 2³² were `3343582946` and `2483679803`.

**Sums.** LLVM 23 already reduced all three ordinary loops to fixed-size arithmetic, confirmed in `.build/clbg.s`. Native code can inline those expressions. Pare calls a separate generated function. At this scale, call and result-store costs matter. The sums over `0..10_000_000` returned `3255935936` for squares, `416190464` for cubes and `3791790161` for the affine sum starting at 17 with terms `37i + 101`.

### Verification and measurement

- **Build.** On 2026-12-20 at 19:14:26 UTC, `pare/ultimate-compiler` was at `44a49a14ec8679b49cd4df6fa5b6080deeffe126`. The existing `target/release/pare-fast` checked all 31 dual-AnTT store entries in 481 µs. The separate `kernels.rs` pass recorded **590 µs (0.590 ms), eight hits, zero misses and empty axiom lists** in the lock. The pass time includes generated module writes and excludes process startup, lock serialization and rustc. The store check verifies byte integrity against preverified certificates. No proof replay was timed.
- **Compilation.** Both sides used the same eight safe functions and `-C opt-level=3 -C target-cpu=native`. The shared harness and native kernels use edition 2024. Pare's emitted modules use bare `#[link_section]`, so an edition-2021 library imports them unchanged. Rustc took 39 ms for the generated library and 875 ms for the shared executable including the native code and link. All eight linked machine-code hashes and sizes matched the lock. There is no hand-written assembly.
- **Host.** WSL `ml-workstation`, Ubuntu 24.04.5, kernel `6.18.58.1-microsoft-standard-WSL2`, Intel Core i9-14900K, rustc `1.99.0-nightly (d453bdd8f 2026-08-14)`, LLVM 23.1.0. CPU affinity was logical **8**. WSL reports sibling 9. Host activity, frequency and sibling use were uncontrolled.
- **Sampling.** After warm-up and separate calibration to about 100 ms per side, ten pairs alternated native-first and Pare-first. Counts were fixed for each side across all rounds. Times are medians of elapsed time per operation. Speedup is the ratio of medians. Ranges are the smallest and largest within-pair ratios. No rounds were discarded. Tiny rows report amortized time including opaque inputs, result stores and any wrapper calls. No harness overhead was subtracted.
- **Checks.** Every invocation was checked after timing. Both full outputs were compared byte for byte with a fixed-hash reference. The scan compared all offsets, ASCII prefix length and line counts. Frequencies included exact counts and output text. Arithmetic checked all eight states and every scalar. A separate exact-decimal Python generator and translation-based reverse complement matched the full files byte for byte after checking the official [FASTA](https://benchmarksgame-team.pages.debian.net/benchmarksgame/download/fasta-output.txt), [reverse-complement](https://benchmarksgame-team.pages.debian.net/benchmarksgame/download/revcomp-output.txt) and [1-mer](https://benchmarksgame-team.pages.debian.net/benchmarksgame/download/knucleotide-output.txt) examples at N=1,000. Independent arithmetic checks used sequential LCG checkpoints, Fibonacci fast doubling and integer series formulas.

| File | FNV-1a64 | SHA-256 |
|---|---|---|
| FASTA input | `c346f424e35181e7` | `e3600e481ef68b6cd9ac155f93f40ff06a4094128f62895eb37b28ebad7cab72` |
| Reverse complement | `8fee727d6800cb72` | `20e415fd7728fc8f1bf18fa27513f31b408f937c0e044d50e8bc97e235b9d204` |

**Repeatability.** A second CPU 8 build produced the identical executable and the same seven median wins. Its file-to-file ratio was 1.179×, in-memory 1.404×, scan 5.780× and 1-mers 4.693×. The tables retain the first complete run. The initial executable SHA-256 was `18306e98eabd1b6264d606d0b9955286723c6d9f34ba0ae87af5e04a2fac1571`.

### Next optimization targets

1. Reduce full-program copying by combining line removal, reverse traversal, IUPAC translation and wrapping. Recheck both file and memory rows against the same hashes.
2. Count all four bases and line feeds in one certified pass through THREE. Compare against the existing five counts on the same bytes.
3. Let the compiler retain LLVM's inlined formulas when a verified out-of-line call costs more. A separate modulus-139,968 certificate would allow a direct CLBG random-state comparison.

### Reproduce

```bash
# Start in the repository root
BENCH_CPU=8 ./benchmarks/official_clbg/run.sh
cd benchmarks/official_clbg
python3 -IB audit.py --initial
python3 -IB audit.py
```

The runner defaults to logical CPU 0 when `BENCH_CPU` is unset. In `benchmarks/official_clbg/`, `initial_results.tsv` contains all ten machine-readable rows, `initial_samples.tsv` contains the 100 raw pairs and `initial_pare.lock.json` records the exact lift and digests. The runner writes new evidence under `.build/`.
