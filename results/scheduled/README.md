# Scheduled AVX2 and short arrays

**For 1, 7, 8 and 15 words, the hybrid improved on compact Rattle by a median 28.4% across 96 matching cases.** At 15 words it reached 1.958× the throughput of the original Rust. At one word it brought performance back to about parity. The assembly changes alone helped at 31 and 64 words but lost ground at 257 and 1,024.

[Interactive chart](comparison.html) · [By length](comparison.csv) · [Each case](summary.csv) · [Tuned policies](performance.html) · [Additional lengths](sweep/comparison.html)

![Median speedup over optimized Rust for four implementations, plus changes from the earlier verified assembly](comparison.svg)

| Direct implementation | Median speedup over optimized Rust | Cases below 1× | Confirmed wins out of 264 |
|---|---:|---:|---:|
| Previous compact Rattle | 1.003× | 127 | 93 |
| Scheduled Rattle | 1.009× | 124 | 94 |
| Hybrid | 1.041× | 98 | 105 |
| Rust compact intrinsics | 1.050× | 86 | 109 |

The strongest case for the hybrid was `mix` at 15 words, 2.449×. Across the 48 cases at 31 and 64 words, scheduled Rattle improved on compact Rattle by a median 11.4%. At 257 and 1,024 it trailed by 3.3%. From 8,192 words up, all four medians were within 3% of the original Rust. The same-run controls above can differ from earlier runs of identical code.

Per-call dispatch recorded 88 wins and the separately tuned cached policy recorded 111. The training leader recorded 134 when timed directly without the policy lookup. **The all-sizes gate failed.** The new modes are opt-in, so the existing default remains available.

## How well does this generalize?

The [separate sweep](sweep/comparison.html) used both buffers aligned to 64 bytes. It covers every length from 1 through 65 and the lengths just below, at and just above 96, 128, 192, 256, 512 and 1,024. It contains 498 cases per mode. These timings remain separate from the four-layout results above.

| Direct path | Lengths | Cases | Median vs. original Rust | Median change vs. compact Rattle |
|---|---:|---:|---:|---:|
| Hybrid | 1–15 | 90 | 1.385× | +23.6% |
| Scheduled Rattle | 16–65 | 300 | 1.216× | +10.9% |

The hybrid improved on the previous assembly in 75 of 90 tiny cases, though one- and two-word aligned calls still trailed native Rust at the median. Scheduled Rattle improved in 260 of 300 cases at lengths 16–65. These counts compare ratios directly, without the 10% win threshold.

Alignment mattered. For 64 words, scheduled Rattle measured 1.032× over Rust when both arrays were aligned in the primary run, versus 2.150× when the destination began 16 bytes into a cache line. The aligned sweep gave about 1.02×. Use your workload's actual offsets when tuning.

## What ran

The [generated Rust modules](kernel-01/generated.rs) expose the optional `apply_hybrid` entry point and the existing `apply` and `select` interfaces. The hybrid checks equal lengths before making any writes. Below 16 words it switches to safe Rust with a fixed trip count. LLVM can unroll and vectorize each length. For larger inputs on this host the wrapper reaches the same assembly symbol as the scheduled direct call. The harness calls through a function pointer for all candidates. The tiny path removes the additional transfer into assembly. It still pays the test harness call and a length branch. An inlined application can behave differently.

The [scheduled generator](../../tools/synth_wide.py) starts independent vector operations in batches, rotates the wide loop, exits early for exact multiples and processes medium tails in 16-word groups. A complement-and-load expression such as `dst[i] & !k` can use a single `vandn`. The comparison measures these changes together. Shorter inner loops come with larger functions because of the additional cleanup code.

| Source loop | Instructions per 64 words, compact → scheduled | Assembly bytes, compact → scheduled |
|---|---:|---:|
| [Scaled addition](kernel-01/disassembly.txt) | 29 → 27 | 381 → 443 |
| [Saturating addition](kernel-02/disassembly.txt) | 53 → 51 | 554 → 648 |
| [Distance](kernel-03/disassembly.txt) | 61 → 59 | 639 → 744 |
| [Blend](kernel-04/disassembly.txt) | 45 → 35 | 509 → 525 |
| [Mix](kernel-05/disassembly.txt) | 53 → 51 | 563 → 659 |
| [Threshold](kernel-06/disassembly.txt) | 53 → 51 | 575 → 668 |

The instruction counts run from the target of the first backward branch through that branch in each linked symbol. They exclude setup and cleanup. Byte counts include the entire assembly routine. For example, the new scaled addition issues eight multiplies into separate registers, eight adds and eight stores. An increment, comparison and conditional jump finish each iteration. Fewer instructions alone cannot predict the time on an out-of-order CPU.

## Method and verification

This run used an AMD EPYC 9V74 Linux x86-64 VM, pinned to logical CPU 2. Rust 1.100.1 and LLVM 23.1.5 compiled the original source and all Rust candidates with `-C opt-level=3 -C target-cpu=native`. Rust could use AVX-512 on this CPU. The generated assembly used AVX2. The same function, length and address offsets form one case. The worker alternated timing order, rotated candidates and checked the iterated output against a widened oracle. The tuner froze its policy before the final measurements.

- Every speedup is the median of 12 paired ratios of original Rust time divided by candidate time. A confirmed win requires at least 1.10× and a faster result in at least 10 of the 12 pairs. A median above 1× can miss that threshold. Each case has equal weight.
- The rightmost chart columns divide the two normalized speedups **within each case** before taking the median. The two candidates have separate Rust timing pairs. These relative changes are descriptive. The win test always compares with the original Rust.
- The compact symbols match the [prior run](../compact/README.md) byte for byte. The two variants share identical `IsMap` specifications for all six loops. Both AnTT checkers accepted all 12 bodies before execution and each rebuilt worker retained the checked bytes. Z3 checked lane plans and generic bounds for the intrinsics. The final workers passed 10,644,480 differential checks, 25,608 guarded memory placements and 528 checks for panics before writes with unequal slice lengths.
- The [theorems](../../proof/synthesis/README.md) cover the Rattle assembly model and its encoding under the entry assumptions. The Rust shortcut, wrapper, source extraction, compiler, runtime and physical hardware remain outside those proofs. Timings depend on CPU, code layout, caches and load. Each worker times repeated calls of one length, so changing lengths unpredictably in a real application can cost more.
- The archive contains raw timings, module sources, disassemblies, proof sources, checker summaries and metadata. The large worker executables are omitted. The length sweep reuses the same checked binaries, with no retuning.

## Reproduce

Use the [pinned Rattle revision and checker build](../../README.md#replay-the-proof) and `z3-solver==4.16.0.0`. Substitute an allowed CPU for 2 in both commands as needed. Use only trusted source files and your own local executables.

```sh
taskset -c 2 cargo simd-synthesize examples/synthesis --llvm lib --prove \
  --rattle "$upstream" --rattle-variant compare --against-source --tune \
  --sizes 1,7,8,15,31,64,257,1024,8192,65536,1048576 \
  --layouts 0:0,0:16,4:4,32:48 --keep-elf --require-all \
  --out target/schedule-bench --json > schedule-bench.json
```

The command returns 2 if the dispatcher fails to win every case. Check the completed output before measuring the extra lengths.

```sh
python3 tools/audit_synthesis.py target/schedule-bench --prove --rattle "$upstream"
taskset -c 2 python3 tools/sweep_lengths.py target/schedule-bench target/schedule-sweep --measure
```

To recompute results from saved timings without executing the benchmark binaries, run

```sh
python3 tools/audit_synthesis.py results/scheduled
python3 tools/sweep_lengths.py results/scheduled results/scheduled/sweep
```
