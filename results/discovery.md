# Loop discovery checks

Tests ran on Linux x86-64 with rustc 1.100.1 and LLVM 23.1.5. These results describe source coverage and diagnostic attribution. They do not estimate runtime savings.

## Standalone Cargo project

Run `cargo simd-discover examples/discovery --llvm lib` from the repository root. The [fixture](../examples/discovery/src/lib.rs) has four explicit loops and one likely iterator consumer.

| Function | Site | Observed LLVM status | Tuner route |
|---|---|---|---|
| `accumulate` | Indexed `for` | Unknown | Matched `add_scaled(output, input, weight)` |
| `saturating` | Indexed `for` | Unknown | Rejected different overflow behavior |
| `checksum` | `while` | Vectorized, width 16, interleave 4 | No reduction kernel |
| `lookup` | Zipped `for` | Missed, early exit with a store | No lookup kernel |
| `positive_sum` | Iterator `sum` | Unknown | No floating-point kernel |

Two additional remarks pointed to standard library files. The scanner retained them as unmatched. Decisions may change with the target and compiler.

The following smoke test exercised the path from discovery through policy generation and the proof checkers. Prepare the [pinned upstream checkout](../README.md#replay-the-proof) and set `upstream` first. Both checkers passed for each of the five assembly routines in the timing driver. The strict performance gate returned 2. The saved report and JSON stdout matched, and the auditor reproduced the decisions. The short timings were for integration testing only.

```sh
cargo simd-optimize --discover examples/discovery/Cargo.toml --llvm lib \
    --tune --quick --sizes 0,7,64,1024 --layouts 0:0,4:4 --keep-elf \
    --rattle "$upstream" --require-all --out target/verified-scan --json > target/verified-scan.json
cmp target/verified-scan.json target/verified-scan/discovery.json
python3 tools/audit.py target/verified-scan/tuning
```

## Larger source tree

A static scan of [AnTT at the pinned Rattle revision](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/antt) parsed 1,604 regular Rust files with zero file errors. It skipped 14 symlink entries. Debug and release builds of the scanner returned identical loop records. The scan includes test code and inactive branches.

| Source construct | Sites |
|---|---:|
| `for` | 15,924 |
| `while` | 1,112 |
| `while let` | 1,843 |
| `loop` | 572 |
| **Explicit loops** | **19,451** |
| Possible iterator consumers by method name and arity | 23,629 |
| Matches for the existing wrapping contract | 0 |

```sh
cargo simd-discover "$upstream/antt" --json > antt-loops.json
```

No target build was requested in this scan. The iterator count can include unrelated methods such as string searches. No inference about LLVM decisions or performance follows from source counts alone.

## Regression coverage

Run `tools/check-discovery.sh` for six Rust tests and twelve Python tests. These cover nested loops, closure and method context, plausible iterator calls, supported and rejected arithmetic, inactive macro bodies, partial parse failures, ambiguous locations, conflicting diagnostics, saved logs, live compiler output and the strict tuning gate. The native tuning integration test runs on Linux x86-64 with AVX2. Run `tools/check.sh` for the original optimizer, Rust and binary checks.
