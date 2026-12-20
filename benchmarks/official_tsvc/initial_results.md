# Pare official language-speed baseline · Track 2
## TSVC integer adaptations on WSL CPU 4

**Pare was 2.103× faster on the 26 full-scan rows and 5.802× faster across all 41 rows** by geometric mean. The 15 early cases contribute heavily. Giving each of the 12 kernels equal weight after averaging its rows geometrically gives **2.807×**. All three figures include the native controls. These are measurements of a selected u32 workload on one machine.

| Input elements | All rows | All GM | Full scans | Full GM | Early cases | Early GM |
|---|---:|---:|---:|---:|---:|---:|
| 32,000 | 18 | 4.921× | 12 | 2.204× | 6 | 24.524× |
| 1,048,576 | 18 | 4.690× | 12 | 1.837× | 6 | 30.574× |
| 8,388,608 | 5 | 22.574× | 2 | 3.563× | 3 | 77.292× |
| **Combined** | 41 | 5.802× | 26 | 2.103× | 15 | 33.698× |

Only the fusion kernels run at 8,388,608 elements. That row has a different workload mix.

### Findings

- **Full scans.** Inclusive prefix gained 2.30–2.32×, saturating addition 3.32–6.44×, clamped addition 5.52–10.66× and no-hit search 2.83–6.86×. LLVM left these loops scalar. Full-scan minimum was already AVX2 and measured 0.994× and 1.121×.
- **Fusion.** The three-pass pipeline gained 1.96–2.53× even though LLVM vectorized each pass. Full-scan map-reduce gained 4.75–6.48×. At 32 MiB, map-reduce took 11.148 ms versus 1.719 ms for a full scan. At 1% it took 10.330 ms versus 17.613 µs, a 586.5× ratio. The original function allocates and populates a full temporary and reduces it. Pare avoids that allocation and can stop after the decisive block. The larger ratio includes this avoided work and allocator cost.
- **Early cases.** A 10% clamping sentinel gave 36.75–57.50× and a 10% zero gave minimum 7.16–10.55×. Both search implementations can stop at the first match. At 10% Pare gained 6.14–6.65× there.
- **Algebraic maps.** Reconcile measured 0.997× and 1.084×. LLVM already canceled the two XORs. Double XOR and blend stayed close to parity, including a 0.978× blend result at 4 MiB. Six of 41 medians fell below 1×, with five in lifted rows and one in a same-code control. No deficit exceeded the 3.1% deviation observed in that control.
- **Controls.** Named-bound SAXPY measured 1.004× at both sizes. Wrapping sum measured 1.001× and 0.969×. Both controls execute identical native functions on the two sides, so any deviation measures run variation. The separately certified direct-bound SAXPY measured 1.004× and 0.987×. These results give no evidence of a meaningful SAXPY improvement.

### Scope

This is Pare’s Track 2, inspired by the [Callahan–Dongarra–Levine suite](https://netlib.org/benchmark/vectors) and [Maleki et al., PACT 2011](https://doi.org/10.1109/PACT.2011.68). The [floating-point suite’s provenance](https://github.com/llvm/llvm-test-suite/blob/main/MultiSource/Benchmarks/TSVC/README) and [TSVC_2 source](https://github.com/UoB-HPC/TSVC_2/blob/911fc639b933df38a7728477ce4b2e68e9c8eeff/src/tsvc.c) distinguish the upstream loops from these local IDs. The nearest upstream patterns are s3112 for prefix, s311 for sums, s316 for minimum, s332 for threshold search and vpvts for SAXPY. Saturation, clamping, the five fusion and algebraic functions and the larger lengths are track adaptations. These figures cannot be cited as a score for the original TSVC suite.

### What ran

- WSL2 `ml-workstation`, Linux `6.18.58.1-microsoft-standard-WSL2`, Intel Core i9-14900K, AVX2. Started 2026-12-20 19:15:42 UTC. `taskset -c 4` pinned the single benchmark thread to guest CPU 4. CPU 5 is its reported SMT sibling. Host scheduling, competing work, frequency and cache residency were uncontrolled.
- Repository `$HOME/work/simd-bridge`, `pare/ultimate-compiler` at `44a49a14ec8679b49cd4df6fa5b6080deeffe126` plus this isolated benchmark directory. Rust `1.99.0-nightly d453bdd8f`, `nightly-2026-08-15`, LLVM 23.1.0, GNU objdump 2.42, Python 3.12.16.
- Native and Pare took the same `kernels.rs`. The safe Rust functions and driver used `rustc --edition=2024 -C opt-level=3 -C target-cpu=native`. Unchanged Pare wrappers used a separate Rust 2021 rlib with identical optimization and CPU flags because the emitter uses the older `#[link_section]` syntax. There is no hand-written assembly in the benchmark.
- Main `pare.lock.json` recorded **483 µs (0.483 ms), 10 verified hits, 0 cache misses and 2 unclassified functions**. The two absences are checked explicitly. The diagnostic lock recorded one hit in 141 µs. `--verify-all` checked all 31 stored byte sequences in 130 µs. Pare’s internal time includes module writes and excludes process launch and the lock write. Building all Rust crates and linking took a separate 0.556 s.
- Store metadata identifies both AnTT checkers and empty axiom lists. The audit checked source hashes, expected keys, generated module hashes, checker identifiers, linked symbol bytes and transfers from all 11 wrappers. This run reused certificates and did not rerun proof checking. Bitwise comparisons covered all **2,788 primary pairs** (328 warmup and 2,460 measured) plus **136 diagnostic pairs**. The untimed preflight passed on 20 lengths, including empty, offset and non-vector multiples.

### LLVM 23.1.0 and Pare selection

The table records the native hot loops from `objdump -d -C -M intel --no-show-raw-insn .build/tsvc`. The runner also saves extracted functions to `.build/native.asm`. Packed operations here use YMM registers. Scalar tails may coexist with vector loops.

| Local kernel | Native loop evidence | Pare lock or fallback |
|---|---|---|
| `s111_prefix_sum` | Scalar, unrolled dependent adds and stores | `scan:prefix_sum_u32` |
| `s311_sat_add_reduction` | Scalar add with carry handling | `reduce:sat_add` |
| `s311_clamped_reduction` | Scalar add, carry and cap comparisons | `reduce:clamped_sat_add` |
| `s315_min_reduction` | AVX2 `vpminud` with horizontal reduction | `reduce:min` |
| `s3110_find_first_ge` | Scalar `cmp` and `jae` per word | `search:find_first_ge` |
| `s_fusion_map_reduce` | AVX2 `vpmulld`, `vpaddd`, `vpsrld` producer, scalar clamped consumer | `fusion:fused_scaled_clamped_sum` |
| `s_fusion_3pass_pipeline` | Three AVX2 loops with multiply-add, `vpminud` and `vpxor` | `fusion:fused_3pass_pipeline` |
| `s_work_elim_reconcile` | AVX2 `vpminud`, `vpmaxud`, `vpsubd`, `vpaddd` | `map:src` |
| `s_work_elim_double_xor` | AVX2 `vpand` with the original destination read already eliminated | `map:and(src,k)` |
| `s_work_elim_blend` | AVX2 `vpand` and `vpor` | `map:xor(dst,and(k,xor(dst,src)))` |
| `s000_control_saxpy` | AVX2 `vpmulld` and `vpaddd` | Native, named loop bound |
| `s311_control_wrapping_sum` | AVX2 `vpaddd` with horizontal reduction | Native, wrapping reduction unclassified |
| `saxpy_direct` (diagnostic) | AVX2 `vpmulld` and `vpaddd` | `map:add(dst,mul(src,k))` |

### Reading the tables

Each row has eight warmup and 60 measured pairs in alternating order. Two independent, identical 64-byte-aligned inputs change assignment every two pairs. Destinations reset immediately before each timed call. Input creation, reset and verification are untimed. Each side uses a function pointer behind `black_box`. One call is timed with `Instant`. No samples or clock overhead were subtracted. The 43 ns minimum median is especially sensitive to timer overhead. Scalar returns were checked against independent expected values and every mutable output word was compared.

The percentage specifies the first decisive element, counting from one and rounding up. With 100% there is no early sentinel. Saturating sum reaches its maximum on the final word. Clamped sum uses one cap-sized word at 10%. Minimum uses a zero and search uses an exact threshold match. Map-reduce sets the cap to the positive transformed prefix total plus seed 17, or one above the final seeded total for 100%. Pare can finish at a block boundary after the decisive element.

Times are median nanoseconds. Speedup divides the two medians. The paired interval shows the middle 50% of individual native/Pare ratios, a measure of dispersion. Effective GB/s counts 4N logical bytes for reductions, search and map-reduce, 8N for prefix, reconcile and double XOR, and 12N for SAXPY, blend and the three-pass pipeline. It counts the full logical input even for early stops and excludes intermediate traffic. **These rates include skipped work. Physical DRAM bandwidth was not measured.**

[TSVC_2’s 32,000-element length](https://github.com/UoB-HPC/TSVC_2/blob/911fc639b933df38a7728477ce4b2e68e9c8eeff/src/common.h#L5) uses 128,000 bytes (125 KiB) per slice. WSL reported 2 MiB L2 and 36 MiB L3 for CPU 4. The larger inputs stress the cache and memory system. A single 32 MiB slice can fit in L3 while the multi-buffer working set exceeds it. Memory technology and residency were not measured.

### 32,000 elements · 125 KiB per slice

| Benchmark | Native ns | Pare ns | Speedup | Paired Q1–Q3 | Native GB/s | Pare GB/s |
|---|---:|---:|---:|---:|---:|---:|
| `s111_prefix_sum` | 6,125.0 | 2,645.5 | 2.3153× | 2.301–2.328 | 41.80 | 96.77 |
| `s311_sat_add_reduction` | 6,102.0 | 948.0 | 6.4367× | 6.405–6.466 | 20.98 | 135.02 |
| `s311_clamped_reduction_10pct` | 6,957.0 | 121.0 | 57.4959× | 56.565–58.019 | 18.40 | 1,057.85 |
| `s311_clamped_reduction_100pct` | 11,094.0 | 1,041.0 | 10.6571× | 10.537–10.690 | 11.54 | 122.96 |
| `s315_min_reduction_10pct` | 615.5 | 86.0 | 7.1570× | 6.482–7.360 | 207.96 | 1,488.37 |
| `s315_min_reduction_100pct` | 621.0 | 625.0 | 0.9936× | 0.986–1.006 | 206.12 | 204.80 |
| `s3110_find_first_ge_10pct` | 626.0 | 102.0 | 6.1373× | 5.906–6.198 | 204.47 | 1,254.90 |
| `s3110_find_first_ge_100pct` | 6,109.5 | 890.0 | 6.8646× | 6.828–6.895 | 20.95 | 143.82 |
| `s_fusion_map_reduce_1pct` | 9,839.5 | 43.0 | 228.8256× | 223.989–233.792 | 13.01 | 2,976.74 |
| `s_fusion_map_reduce_10pct` | 9,862.5 | 239.5 | 41.1795× | 41.006–41.383 | 12.98 | 534.45 |
| `s_fusion_map_reduce_50pct` | 10,029.0 | 1,097.0 | 9.1422× | 9.105–9.166 | 12.76 | 116.68 |
| `s_fusion_map_reduce_100pct` | 10,217.5 | 2,149.0 | 4.7545× | 4.734–4.766 | 12.53 | 59.56 |
| `s_fusion_3pass_pipeline` | 4,551.0 | 1,801.0 | 2.5269× | 2.507–2.539 | 84.38 | 213.21 |
| `s_work_elim_reconcile` | 1,886.5 | 1,891.5 | 0.9974× | 0.990–1.011 | 135.70 | 135.34 |
| `s_work_elim_double_xor` | 1,904.0 | 1,906.0 | 0.9990× | 0.984–1.007 | 134.45 | 134.31 |
| `s_work_elim_blend` | 1,879.0 | 1,862.0 | 1.0091× | 0.980–1.034 | 204.36 | 206.23 |
| `s000_control_saxpy` | 1,800.5 | 1,794.0 | 1.0036× | 0.995–1.008 | 213.27 | 214.05 |
| `s311_control_wrapping_sum` | 646.0 | 645.5 | 1.0008× | 0.991–1.007 | 198.14 | 198.30 |

### 1,048,576 elements · 4 MiB per slice

| Benchmark | Native ns | Pare ns | Speedup | Paired Q1–Q3 | Native GB/s | Pare GB/s |
|---|---:|---:|---:|---:|---:|---:|
| `s111_prefix_sum` | 199,467.5 | 86,656.5 | 2.3018× | 2.285–2.319 | 42.06 | 96.80 |
| `s311_sat_add_reduction` | 199,462.0 | 60,022.5 | 3.3231× | 3.175–3.794 | 21.03 | 69.88 |
| `s311_clamped_reduction_10pct` | 228,710.5 | 6,223.5 | 36.7495× | 35.383–40.961 | 18.34 | 673.95 |
| `s311_clamped_reduction_100pct` | 363,268.5 | 65,845.0 | 5.5170× | 5.078–6.081 | 11.55 | 63.70 |
| `s315_min_reduction_10pct` | 44,025.0 | 4,173.5 | 10.5487× | 10.180–10.633 | 95.27 | 1,004.98 |
| `s315_min_reduction_100pct` | 44,390.5 | 39,589.5 | 1.1213× | 1.084–1.126 | 94.49 | 105.94 |
| `s3110_find_first_ge_10pct` | 19,957.5 | 2,999.5 | 6.6536× | 6.597–6.691 | 210.16 | 1,398.33 |
| `s3110_find_first_ge_100pct` | 199,392.0 | 70,534.5 | 2.8269× | 2.780–3.007 | 21.04 | 59.46 |
| `s_fusion_map_reduce_1pct` | 451,421.0 | 976.0 | 462.5215× | 432.412–481.364 | 9.29 | 4,297.44 |
| `s_fusion_map_reduce_10pct` | 470,212.5 | 8,369.5 | 56.1817× | 50.224–58.704 | 8.92 | 501.14 |
| `s_fusion_map_reduce_50pct` | 504,795.0 | 41,420.5 | 12.1871× | 10.726–12.937 | 8.31 | 101.26 |
| `s_fusion_map_reduce_100pct` | 492,692.0 | 95,489.0 | 5.1597× | 4.804–6.242 | 8.51 | 43.92 |
| `s_fusion_3pass_pipeline` | 307,622.0 | 148,042.5 | 2.0779× | 1.978–2.186 | 40.90 | 85.00 |
| `s_work_elim_reconcile` | 161,077.0 | 148,621.0 | 1.0838× | 1.008–1.141 | 52.08 | 56.44 |
| `s_work_elim_double_xor` | 146,880.5 | 146,907.0 | 0.9998× | 0.945–1.027 | 57.11 | 57.10 |
| `s_work_elim_blend` | 154,126.5 | 157,627.5 | 0.9778× | 0.934–1.028 | 81.64 | 79.83 |
| `s000_control_saxpy` | 154,232.5 | 153,614.0 | 1.0040× | 0.952–1.044 | 81.58 | 81.91 |
| `s311_control_wrapping_sum` | 66,625.0 | 68,770.5 | 0.9688× | 0.959–1.014 | 62.95 | 60.99 |

### 8,388,608 elements · 32 MiB per slice

| Benchmark | Native ns | Pare ns | Speedup | Paired Q1–Q3 | Native GB/s | Pare GB/s |
|---|---:|---:|---:|---:|---:|---:|
| `s_fusion_map_reduce_1pct` | 10,329,694.0 | 17,612.5 | 586.4979× | 562.900–626.723 | 3.25 | 1,905.15 |
| `s_fusion_map_reduce_10pct` | 10,458,461.5 | 167,825.0 | 62.3177× | 58.054–66.130 | 3.21 | 199.94 |
| `s_fusion_map_reduce_50pct` | 10,939,331.0 | 865,888.5 | 12.6336× | 11.990–13.453 | 3.07 | 38.75 |
| `s_fusion_map_reduce_100pct` | 11,148,334.5 | 1,719,308.0 | 6.4842× | 6.129–6.780 | 3.01 | 19.52 |
| `s_fusion_3pass_pipeline` | 5,563,385.0 | 2,841,357.0 | 1.9580× | 1.860–2.055 | 18.09 | 35.43 |

### Supplemental direct-bound SAXPY

At this revision, `let n = dst.len()` followed by `0..n` keeps SAXPY native. Writing `0..dst.len()` directly produces a certified hit. The two functions implement the same expression. Each comparison uses its own identical source on both sides. This diagnostic is excluded from the 41-row mean and the primary TSV.

| Benchmark | Native ns | Pare ns | Speedup | Paired Q1–Q3 | Native GB/s | Pare GB/s |
|---|---:|---:|---:|---:|---:|---:|
| `saxpy_direct (32,000)` | 1,801.0 | 1,793.0 | 1.0045× | 0.996–1.010 | 213.21 | 214.17 |
| `saxpy_direct (1,048,576)` | 150,337.0 | 152,298.5 | 0.9871× | 0.921–1.062 | 83.70 | 82.62 |

### Sensitivity and next steps

The first CPU 4 pilot used allocator-chosen alignment and tied buffer slot to call position. It measured 5.688× overall and 2.101× for full scans. At 32,000 elements the same-code SAXPY median paired ratios were 1.242× when native ran first and 0.807× when Pare ran first. The reported run matched alignment and balanced slot and order independently, bringing these to 1.007× and 0.998×. Both sets of raw data are archived. At 4 MiB the controls still show several percent of variation. Interpret small differences cautiously.

1. Repeat all tracks sequentially on the coordinator’s quiet CPU 0 and compare full scans separately. Multiple independent processes would quantify run-to-run variation.
2. Separate allocation savings from fusion with an additional preallocated native producer and a single-pass safe Rust reference. Keep the original comparison intact.
3. Test distributed small contributions to a cap alongside the single large sentinel. Measure whether less frequent horizontal checks improve full scans without sacrificing early exits.
4. Investigate a size-sensitive choice for blend and simple maps only after repeated measurements. LLVM already removes the redundant double XOR, and the current data show little room for SAXPY.

### Reproduction and retained evidence

From `$HOME/work/simd-bridge` in `ml-workstation` run `BENCH_CPU=4 benchmarks/official_tsvc/run.sh`. Omit the environment override for CPU 0. The runner sets PATH and the requested nightly. Only the 41 tab-separated `RESULT` rows go to stdout. The summary, separate probe and timings go to stderr.

Within `benchmarks/official_tsvc/initial/`, `pairs.tsv` and `pilot_pairs.tsv` retain all samples, `results.tsv` and `pilot_results.tsv` hold the scored rows, `vec.json` records native classifications, `pare.lock.json` and `probe.lock.json` retain the two locks, and `run.log` records the measured build. From `benchmarks/official_tsvc`, `python3 -B results.py --replay initial` regenerates the primary TSV without timing. Use `--replay pilot` for the first run.

| Artifact | SHA-256 |
|---|---|
| `../../target/release/pare-fast` | `6777b9b109666bebdde1074ad6ca52533085362e5c49727aa6f318604b1709ac` |
| `../../certs/pare_certs.tsv` | `10f309e43714698c92c991501af8d56e5fd58f10ca2cb0c654581faa0ae393e1` |
| `kernels.rs` | `ce8cbf585166794256f5b3045049acb6edf80b40da525576bdfc11ce48ddadab` |
| `main.rs` | `39d1caebc8a56718df605af994343d8a1021a1c45c5c6be9d0dbe39dd6fefd00` |
| `preflight.rs` | `024497d7d1d95cb6977f0f75b6d0af8463cc5275f56a888937362b21a90e4a96` |
| `saxpy_probe.rs` | `8dbf126ac5a1f70ac97359d53377b401ed51106e83e959897f05dfca1682005a` |
| `.build/tsvc` | `857d6b84b902c4a21041f650d01a16dca94ff0df004afb7236b8e6029d87cb8f` |
| `initial/pairs.tsv` | `9e87d3762738c81ec31175d8071ee33830130102f177492ad6e13cbfce36309c` |
| `initial/results.tsv` | `e47fd7d1ac64a39a775ee5b4965439fb8e9344b9e37154e93cfc663161552df0` |
