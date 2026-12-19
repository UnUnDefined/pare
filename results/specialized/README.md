# Workload specialization and four-update fusion

**One update.** Direct specialization reached 1.156× at the median of 264 measurements. Its median exceeded parity at all 11 lengths in this matrix. There were still 30 individual losses and 151 wins meeting both thresholds. The automatic dispatcher reached 1.040× and passed 112 cases. The strict single-call goal remains open.

**Four updates.** Generated fusion reached 3.547× against four calls to the original Rust function, clearing the gate in all 264 cases. A simple Rust loop that combines those same four updates already reached 2.730×. Comparing those two one-pass implementations directly, generated fusion was faster in 166 cases, met the gate in 133 and had a median advantage of 1.115×. The original four-call workload is a useful target only when intermediate results are unobserved and the source stays fixed.

[Interactive chart](comparison.html) · [Length medians](comparison.csv) · [Automatic policies](performance.html) · [Single calls](summary.csv) · [Four calls](four/summary.csv) · [Head-to-head pairs](head_to_head.csv) · [Extra lengths](sweep/comparison.html) · [Factoring experiment](factored/comparison.html)

![Speedup and win counts for one update, four updates, and two one-pass implementations](comparison.svg)

## Results on the main matrix

| Implementation | Baseline | Median speedup | Wins out of 264 | Below parity |
|---|---|---:|---:|---:|
| Scheduled Rattle | One original call | 1.008× | 99 | 122 |
| Compact Rust intrinsics | One original call | 1.075× | 114 | 76 |
| Rust prefix and scheduled Rattle | One original call | 1.080× | 114 | 99 |
| Direct specialization | One original call | 1.156× | 151 | 30 |
| Per-call dispatch | One original call | 1.040× | 112 | 97 |
| Cached choice | One original call | 1.083× | 121 | 72 |
| Four scheduled Rattle calls | Four original calls | 1.029× | 95 | 102 |
| Fused Rust | Four original calls | 2.730× | 261 | 0 |
| Generated fusion | Four original calls | 3.547× | 264 | 0 |
| Generated fusion | Already-fused Rust | 1.115× | 133 | 98 |

Short fixed loops avoid dynamic tails. For example, direct specialization reached a median 1.883× at 31 words and 2.012× at 64. With one element, call overhead dominates. At 1,048,576 elements, both sides still need to stream the same buffers for a single update. Direct specialization had a median 1.060× there, with only 4 of 24 confirmed wins. Its worst result in the matrix was 0.875× for aligned saturating arithmetic at 1,024 words. Dispatch also has a cost, especially when the selected function falls back to Rust. The direct specialization is a separate API and never inherits the assembly proof.

## Additional lengths

The [sweep](sweep/comparison.html) tests 83 lengths at byte offsets 0 and 0, or 498 cases for each mode. It includes every length from 1 to 65 and six more groups around boundaries. Some lengths overlap the main experiment. Keep the counts separate. The original workers were reused for this measurement without rebuilding. A separate [retuning run](sweep/retuned/performance.html) requested the entire sweep and added 63 fixed-length arms. It used the Rust candidates without Rattle.

| Sweep implementation | Median | Wins out of 498 | Below parity |
|---|---:|---:|---:|
| Scheduled Rattle | 1.161× | 262 | 170 |
| Compact Rust intrinsics in original build | 1.208× | 314 | 77 |
| Original specialization | 1.104× | 234 | 180 |
| Retuned specialization | 1.225× | 321 | 85 |
| Retuned dispatch | 1.094× | 236 | 220 |
| Generated fusion vs. four calls | 3.155× | 498 | 0 |
| Generated fusion vs. fused Rust | 1.204× | 282 | 140 |

## Repeat with factoring

The optional `--factor` pass changed only `mix`. The other five timing executables had identical SHA-256 hashes across builds. We measured every function again and kept both complete runs. The single-call columns are the same in both reports.

| Factored experiment | Median | Confirmed wins | Below parity |
|---|---:|---:|---:|
| Main matrix vs. four calls | 3.512× | 263/264 | 0 |
| Main matrix vs. fused Rust | 1.139× | 140/264 | 75 |
| [Length sweep](sweep/factored/comparison.html) vs. four calls | 3.234× | 493/498 | 0 |
| Length sweep vs. fused Rust | 1.245× | 295/498 | 113 |

For `mix` against fused Rust, factoring raised the main median from 0.871× to 1.001× and cut cases below parity from 41 to 21 of 44. The sweep median for this function improved from 0.928× to 0.980×. The rule remains optional.

The first run's perfect four-call result did not fully repeat. Aligned `distance` at 257 elements reached 1.094× with 11 faster pairs, just short of 1.10×. In the sweep, `distance` at 62, 95, 96 and 513 and `mix` at 192 all had median speedups but fewer than ten faster pairs. This variation also affects unchanged binaries. Use application measurements on your deployment host before enabling a fast path.

## What was checked

The machine was an AMD EPYC 9V74 virtual CPU with AVX2 and AVX-512F. Workers ran on logical CPU 2 with rustc 1.100.1, LLVM 23.1.5, `-C opt-level=3 -C target-cpu=native`. Each case is one [original function](../../examples/synthesis/src/lib.rs), one length and one source/destination byte offset pair modulo 64. The reference uses the original public, non-inlined Rust loops. The two fused modes receive the same four runtime keys as the four-call baseline. The driver checks a single application and every repeated batch against an iterated widened oracle.

The driver alternates baseline order and rotates candidate order. A speedup is the median of 12 baseline-time / candidate-time ratios. Each win needs at least 1.10× and a faster result in at least 10 of those pairs. An automatic fallback never counts as a win. The one-pass comparison pairs the two raw candidate times by case and round after checking equal repetitions, independently of the original-call timings. These controls are interleaved. All tables pool cases by median and count every outcome. Repeated calls on the same arrays favor hot branches. Timings vary with the host and build. The gate is a performance screen, with no formal confidence guarantee.

The scheduled symbol bytes and map theorem match the [previous scheduled run](../scheduled/README.md) for all six functions. Two AnTT checkers verified the symbol used by each worker. Z3 checked lane lowering and generic bounds, plus the algebraic obligations in `reduce.smt2` where applicable. The final primary workers ran 11,612,160 differential checks and 27,936 guard placements. The first four-update workers ran another 3,870,720 and 9,312 respectively. See [the specification](../../SPEC.md#four-update-fusion) for the trust boundary.

| Function | Four-update strategy |
|---|---|
| `scaled_add` | Combine parameters by wrapping addition. |
| `blend` | Combine masks by bitwise OR. |
| `threshold` | Take the minimum threshold. |
| `saturating` | Prove prefix and no-carry identities, then use masked AVX-512F where supported. |
| `distance` | Perform the four operations on each vector before storing. |
| `mix` | Perform the four operations on each vector, or factor the recurrence in the optional second build. |

The first three reductions call the scheduled symbol once for 16 or more words on this machine. The small-input shortcut and the other fused implementations use Rust. AnTT covers the scheduled assembly under its preconditions. Z3 works on mathematical expressions. The correspondence of Rust source, glue and compiler output to the models still needs review.

## Reproduce

Use the [pinned checker setup](../../README.md#replay-the-proof) and install `z3-solver==4.16.0.0` in the active Python environment. Use a trusted checkout and new output directories. Set `cpu` to a usable logical CPU. All timing commands must use the same affinity. The single-call commands below omit `--require-all` so the script can continue. Both recorded single-call runs returned 2 with that flag because dispatch did not win every case.

```sh
cpu=2
a=target/single
b=target/four
e=target/extra
n=1,7,8,15,31,64,257,1024,8192,65536,1048576
extra=1..65,95..97,127..129,191..193,255..257,511..513,1023..1025
taskset -c "$cpu" cargo simd-synthesize examples/synthesis --llvm lib --prove \
  --rattle "$upstream" --rattle-variant scheduled --specialize --against-source \
  --tune --sizes "$n" --layouts 0:0,0:16,4:4,32:48 --keep-elf --out "$a"
taskset -c "$cpu" python3 tools/fuse.py "$a" "$b" --measure --keep-elf \
  --source examples/synthesis/src/lib.rs --rattle "$upstream"
taskset -c "$cpu" python3 tools/sweep_lengths.py "$a" "$e" --measure
taskset -c "$cpu" python3 tools/sweep_lengths.py "$a" "$e/four" --four "$b" --measure
taskset -c "$cpu" cargo simd-synthesize examples/synthesis --llvm lib --prove \
  --specialize --against-source --tune --sizes "$extra" --layouts 0:0 --keep-elf --out "$e/retuned"
python3 tools/update_chart.py "$a" "$b"
python3 tools/update_chart.py "$e" "$e/four" --dense "$e/retuned"
taskset -c "$cpu" python3 tools/fuse.py "$a" target/factored --measure --factor \
  --keep-elf --source examples/synthesis/src/lib.rs --rattle "$upstream"
taskset -c "$cpu" python3 tools/sweep_lengths.py "$a" "$e/factored" --four target/factored --measure
python3 tools/update_chart.py "$a" target/factored --out target/factored
python3 tools/update_chart.py "$e" "$e/factored" --dense "$e/retuned" --out "$e/factored"
```

## Audit saved data

No benchmark executables are distributed. These commands validate the archived records and recompute scores without executing worker code. Add `--prove` to the synthesis and fusion audits for fresh Z3 checks. Add `--rattle "$upstream"` on the primary synthesis or fusion audits for fresh AnTT checks. Use the parent synthesis archive to [verify a deployed application](../../README.md#call-a-generated-module) retaining the scheduled symbol.

```sh
r=results/specialized
python3 tools/audit_synthesis.py "$r"
python3 tools/audit_synthesis.py "$r/sweep/retuned"
python3 tools/sweep_lengths.py "$r" "$r/sweep"
for variant in four factored
do
  python3 tools/fuse.py "$r" "$r/$variant"
  python3 tools/sweep_lengths.py "$r" "$r/sweep/$variant" --four "$r/$variant"
done
```
