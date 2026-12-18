# Verified compact AVX2 vs. Rust intrinsics

**Compact Rattle won 92 of 264 comparisons against the original optimized Rust.** The previous Rattle loop won 18. The native Rust compact implementation won 104. All three ran in the same executable for each source function. The original Rattle bytes match the [earlier experiment](../synthesis/README.md) for every function. These numbers come from the fresh run.

[Interactive chart](comparison.html) · [All individual ratios](summary.csv) · [Dispatcher and cached results](performance.html) · [Instruction analysis](../../docs/compact-analysis.md)

![Direct calls compared with optimized Rust across eleven lengths](comparison.svg)

| Direct call | Median speedup | Below 1× | Confirmed wins |
|---|---:|---:|---:|
| Original Rattle | 0.859× | 221 | 18 |
| Compact Rattle | 1.017× | 117 | 92 |
| Compact Rust intrinsics | 1.069× | 75 | 104 |

The compact implementations won all 48 cases at lengths seven and fifteen. The old assembly won none there. Those inputs cannot reach a 64-word loop, so the shorter cleanup and instruction selection matter even without unrolling. At 64 words, the two compact medians were within 0.1% of one another. At one word, compact Rattle regressed to 0.68× from 0.74× for the old implementation. At 1,048,576 words all three medians were within 3% of native Rust.

The chart compares **direct calls**, using each implementation's normal checks. The automatic per-call dispatcher recorded 68 wins. Its separately tuned cached policy recorded 103. The original all-sizes goal still fails. The command exits 2 and leaves the results available. Case counts do not predict a real application's speedup.

## What changed

The [wide pass](../../tools/synth_wide.py) generates eight AVX2 groups on all six functions. [Cleanup](../../tools/synth_four.py) handles eight at a time, then four and finally zero to three individual words. Folding memory operands, sharing repeated loads and reordering independent work help close the gap. For `scaled_add` the main loop now takes 29 instructions per 64 words, compared with 80 across eight iterations of the old loop and 27 in the compact Rust loop. [Disassembly](kernel-01/disassembly.txt) includes all three paths.

This is an independently generated program with the same block structure. Native LLVM also uses AVX-512VL in its 256-bit code on this CPU. Rattle uses VEX encodings and an external assembly call through a Rust wrapper. These timings measure the combined effects of instruction selection, cleanup, code layout and call overhead. The proof checkers run outside the timed program.

## AVX2 control

In a second run the baseline was the Rust compact function built in a separate crate with `-C target-cpu=native -C target-feature=-avx512f`. The six resulting baseline functions use XMM and YMM instructions without EVEX encodings. Both AnTT checkers verified the compact Rattle symbol in each new executable against the original benchmark's bytes. The table reports median baseline time divided by candidate time across all 264 matching cases.

| Compared to AVX2-only Rust compact | Median ratio | Cases faster | Wins at 1.10× and 10/12 |
|---|---:|---:|---:|
| Verified compact Rattle | 0.938× | 57 | 4 |
| Native Rust compact | 1.000× | 132 | 13 |

Native Rust compact had nearly the same median throughput as its AVX2-only build. AVX-512 availability alone therefore cannot account for the gap to Rattle in this comparison. Short calls still pay for the assembly wrapper, extra length branches and broadcasts. The relative importance of each remains unmeasured. The primary and control runs used different binaries, so compare candidates within each run. [Control ratios](avx2-control/summary.csv) and [linked code example](avx2-control/kernel-01/disassembly.txt) are included.

## Method and reproduction

AMD EPYC 9V74, logical CPU 2, Linux x86-64 VM, rustc 1.100.1, LLVM 23.1.5. Both the baseline and generated functions use `-C opt-level=3 -C target-cpu=native` in the main comparison. The worker alternates pair order and rotates candidate order. Each case reports the median of 12 original-time / candidate-time ratios on fresh batches. A win requires at least 1.10× and 10 faster batches out of 12. A case is one of six functions at one of eleven lengths with one of four source/destination byte-offset pairs modulo 64. Each top-panel cell pools the 24 case ratios at that length. The per-function cells show medians across the four layouts. Address placement, CPU load and cache state can change results.

Use the [pinned checkout and checker build](../../README.md#replay-the-proof) with `z3-solver==4.16.0.0`. Run from the repository root, substituting an allowed CPU if needed.

```sh
taskset -c 2 cargo simd-synthesize examples/synthesis --llvm lib --prove \
  --rattle "$upstream" --rattle-variant both --against-source --tune \
  --sizes 1,7,8,15,31,64,257,1024,8192,65536,1048576 \
  --layouts 0:0,0:16,4:4,32:48 --keep-elf --require-all \
  --out target/compact-bench --json > compact-bench.json
```

To check an existing run and reproduce the secondary comparison, use the following commands. Use your output directory instead of `results/compact` to include checks of retained timing executables.

```sh
python3 tools/audit_synthesis.py results/compact
python3 tools/audit_synthesis.py results/compact --prove --rattle "$upstream"
taskset -c 2 python3 tools/compact_control.py results/compact \
  --rattle "$upstream" --out target/compact-control
```

## Evidence and limits

For each function, `antt/` contains the original proof and `compact/antt/` contains the new one. Their `IsMap` specifications are identical. Both AnTT checkers accepted all 12 assembly bodies before execution. Every rebuild checked the linked symbol bytes. The final workers passed 9,676,800 comparisons to a widened oracle, 23,280 protected-page placements and 480 unequal-length rejection checks. Z3 checked the intrinsic lane plans and generic bounds. The [negative tests](../../proof/synthesis/check.py) include an incorrect last vector address, incorrect XMM arithmetic and a wrong final scalar instruction.

The Rattle theorem covers the mathematical contract and encodings under the assembly model's entry assumptions. It leaves Rust parsing, compiler behavior, application call sites, the loader and physical hardware outside the proof. See [verification boundaries](../../SPEC.md#what-remains-trusted). The archive includes raw timings, metadata, generated Rust, assembly proofs, short checker transcripts and disassembly. It omits binaries.
