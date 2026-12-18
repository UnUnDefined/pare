# Results · one AVX2 leaf in two Rust executables

These measurements describe the original kernel at commit `b75edc8`. See the [autotuner results](optimizer/README.md) for the expanded search.

**Keep ordinary Rust for general use.** The exported bytes survived linking and passed the model checks. Performance depended on the compiler target, input length and memory layout.

## Verification

| Check | Evidence |
|---|---|
| Export | Rattle's AnTT encoder reproduced all 86 bytes in the checked-in assembly |
| Default target | [ELF identity](generic-proof.json) and [checker summary](generic-proof-summary.log) |
| Native target | [ELF identity](native-proof.json) and [checker summary](native-proof-summary.log) |
| AnTT | 21 local declarations across 6 modules, 72 dependency modules, no rejected declarations or holes |
| Second checker | `antt-core` passed `Rattle.Bridge.bridge` with no reported axioms. It reported 524 other items using native computation |
| Rust | [Test log](check.log) for debug, release and portable variants, plus ELF checks |
| Negative controls | One low bit flipped separately at each of 86 byte positions failed identity. [Changing the loop index from 0 to 1](rejected.log) failed the AnTT proof even with the identity gate bypassed |

The mathematical claim concerns the Rattle assembly model, the encoder and the argument mapping. See [the trust boundary](../SPEC.md#what-remains-trusted) before interpreting these results. The two checker summaries contain the beginning and end of each log. Recheck your executable for a fresh verdict.

## Speed

Three consecutive paired benchmark runs pinned to logical CPU 2 of an [AMD EPYC cloud VM](environment.txt). Rust 1.100.1, LLVM 23.1.5. The [generic build](generic.asm) uses SSE2 in the reference. The [native build](native.asm) includes an AVX-512 main loop, an AVX2 remainder loop and scalar handling. The candidate uses AVX2 in both. This is a test of reusing a kernel for an already vectorized operation.

Each number below is the median of three per-run speedup ratios. Each run uses 12 alternating pairs at the same input and destination addresses. A ratio above 1 favors the candidate. The last column counts faster candidate batches out of 36 against native Rust.

| Elements | vs default Rust | vs native Rust | Candidate wins vs native |
| ---: | ---: | ---: | ---: |
| 7 | 0.63× | 0.69× | 0/36 |
| 32 | 1.32× | 1.11× | 28/36 |
| 64 | 1.57× | 1.60× | 36/36 |
| 257 | 1.98× | 0.72× | 1/36 |
| 1,024 | 2.12× | 0.75× | 2/36 |
| 8,192 | 1.99× | 0.96× | 12/36 |
| 65,536 | 1.81× | 1.04× | 25/36 |
| 262,144 | 1.59× | 0.95× | 6/36 |
| 1,048,576 | 1.54× | 0.94× | 9/36 |
| 8,388,608 | 1.00× | 1.11× | 29/36 |

Only 64 elements met the [screen](../SPEC.md#measurement-and-admission) in all three runs. The same size with both arrays aligned to 64 bytes gave **0.63×** against native Rust in the additional layout sweep. The sweep used separate allocations, so address alignment alone cannot explain the difference. A dispatch rule based only on length would be risky.

These are repeated in-place updates of the same arrays, with the preceding result feeding the next iteration. This can magnify memory dependencies and does not represent every workload. An early pilot used separate destination buffers and showed a strong order effect. We discarded that design, reused identical addresses in both paths and collected all reported runs with the revised benchmark. There is no evidence here of a general speedup over tuned LLVM.

| Run | Default pairs | Native pairs | Timing summaries | Native 64-word layout sweep |
| --- | --- | --- | --- | --- |
| 1 | [CSV](run-1/generic-pairs.csv) | [CSV](run-1/native-pairs.csv) | [Default](run-1/generic.csv) · [Native](run-1/native.csv) | [CSV](run-1/layout.csv) |
| 2 | [CSV](run-2/generic-pairs.csv) | [CSV](run-2/native-pairs.csv) | [Default](run-2/generic.csv) · [Native](run-2/native.csv) | [CSV](run-2/layout.csv) |
| 3 | [CSV](run-3/generic-pairs.csv) | [CSV](run-3/native-pairs.csv) | [Default](run-3/generic.csv) · [Native](run-3/native.csv) | [CSV](run-3/layout.csv) |

Run `python3 tools/screen.py results/run-1` from the repository root to recompute the screen from unrounded batch counts. Layout CSVs record medians and wins only. The helper scripts never change an application's Rust code.
