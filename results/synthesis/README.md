# SIMD synthesis on AMD EPYC 9V74

[Download the standalone interactive report](performance.html) to filter results by kernel, operation, size and alignment. Open the downloaded file locally and select a cell to see all four layouts. The [CSV](summary.csv) contains every held-out result, including regressions.

![Speedups by function and length over native optimized Rust](performance.svg)

## Reading the results

Each case is one function, one length and one pair of address offsets. The six functions, eleven lengths and four layouts give 264 cases per mode. A speedup of 2× means half the original time. The chart displays the median of the four layout ratios. Each summary statistic below gives the same weight to all 264 cases. These medians do not predict whole-application speedup.

| Mode | Median | Best | Worst | Below 1× | Wins | Rust fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| Automatic dispatch | 1.010× | 2.24× | 0.75× | 112 | 78 | 171 |
| Cached dispatch | 1.031× | 2.38× | 0.77× | 76 | 108 | 143 |
| Training leader | 1.084× | 2.45× | 0.63× | 72 | 123 | 0 |
| Rattle assembly | 0.867× | 1.76× | 0.50× | 220 | 18 | 0 |

A win requires a median ratio of at least 1.10× and a faster time in at least 10 out of 12 paired batches. Fallback calls pay their measured cost and cannot count as wins. `--require-all` returned 2 because the dispatcher missed the target on some cases. Benchmark and correctness checks completed.

**The biggest improvement from caching appeared on short inputs.** At seven words, cached selection won 24 of 24 cases with a median speedup of 1.57×. Per-call dispatch won nine and had a median of 0.90×. For 64 words, cached selection reached a median of 2.05× and peaked at 2.38× for `threshold`. At 1,048,576 words, the two policy medians were both within 1% of native Rust.

The AVX2 kernel with four-word cleanup accounted for 74 of 108 cached wins. All 18 direct Rattle wins occurred at 64 words. The worst automatic result was 0.75× for a seven-word `scaled_add` fallback. Overall, 15 non-fallback selections in automatic mode and 13 in cached mode missed the holdout threshold.

- **Automatic dispatch** includes the lookup inside each call to `apply`. Review `unconfirmed` choices before using a generated module. These passed confirmation and validation but missed the holdout threshold.
- **Cached dispatch** measures calls through the function pointer captured by `select`. Selection happens before timing. It has its own validation table because the benefit of a fast kernel can be smaller than the lookup cost. Both tables fall back on unknown keys.
- **Training leader** directly invokes the fastest training candidate for each case, even when every candidate was slower than Rust. The reported time comes from new batches with that choice frozen. A candidate can use scalar instructions for very short inputs.
- **Rattle assembly** measures the checked AVX2 code directly. These are separate from the Rust intrinsic implementations, whose arithmetic and index plans were checked with Z3. The evidence column identifies the actual path.

## Reproduce

Follow the [checker setup](../../README.md#replay-the-proof) and install `z3-solver==4.16.0.0`. Choose an allowed CPU if logical CPU 2 is unavailable. The run used rustc 1.100.1, LLVM 23.1.5, Linux x86-64, AVX2 and AVX-512F. [Run metadata](run.json) records the host, affinity and flags.

```sh
taskset -c 2 cargo simd-synthesize examples/synthesis --llvm lib --prove \
  --rattle "$upstream" --against-source --tune \
  --sizes 1,7,8,15,31,64,257,1024,8192,65536,1048576 \
  --layouts 0:0,0:16,4:4,32:48 --keep-elf --require-all \
  --out target/synthesis-bench --json > synthesis-bench.json
```

The native baseline consists of the [original Rust loops](../../examples/synthesis/src/lib.rs) compiled into the same worker as the candidates using `-C opt-level=3 -C target-cpu=native`. Both sides call through opaque function pointers. Each pair has equal repetitions, addresses and starting contents. The worker alternates order within a pair and rotates the candidate order. The scalar oracle checks every batch outside the timer. Source-level LLVM remarks were attributable to `threshold` only. Absence of a remark leaves vectorization unknown.

Training used six pairs per choice. Two separate 12-pair checks pruned qualifying choices independently for each policy. Another 12 pairs per reported implementation on new inputs evaluated the frozen choices. The original host was a shared VM. The benchmark repeatedly applies a fixed transform to the same buffers. Application inlining, mixed workloads, cache state, code layout and other CPUs may change the outcome. See the [methods and limits](../../SPEC.md#automatic-simd-synthesis).

## Check the evidence

Final executables passed 8,709,120 differential comparisons, 20,952 protected-page placements and 432 tests requiring unequal slice lengths to panic before writing. The same checks ran before tuning. Each generated Rattle symbol matched the checked encoding after linking. These tests and proofs leave source recognition, Rust compilation, the calling environment and real hardware in the [trust boundary](../../SPEC.md#what-remains-trusted).

```sh
python3 tools/audit_synthesis.py results/synthesis
python3 tools/audit_synthesis.py results/synthesis --prove --rattle "$upstream"
```

Each `kernel-*` directory contains the generated Rust module, its metadata, the four raw timing CSVs, Z3 queries, AnTT sources and a short checker transcript. Timing columns record whole batches in nanoseconds. The archive omits executable files. The offline audit reconstructs decisions and timing ratios from the CSVs and checks hashes. The second command regenerates the obligations and replays Z3 and both AnTT checkers. To include final native symbol checks, run that command on your own output directory with `--keep-elf` used during synthesis.
