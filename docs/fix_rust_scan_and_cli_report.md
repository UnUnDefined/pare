# Rust scanner and CLI hardening

Local work on `feat/fix-rust-scan-and-cli` started at `6cdf870d2636846b45d0099d89f506ddff37bbeb`. The initial 37 tests passed. The final 63 tests passed in both profiles. The release build and Clippy finished with zero warnings.

## Scanner findings

| Finding | Change and regression evidence |
| --- | --- |
| Shared Boolean guards could expand once per path even with a depth cutoff. | Guard planning now uses a worklist keyed by node, polarity and remaining branch choice. A 40-level diamond generates one repair per requested polarity. A single JSONL record over 328 KiB with 10,000 shared levels completes in the scanner worker. |
| Loop dependency search used the thread stack. | Iterative Tarjan search tracks active states explicitly. A 1,024-state cycle passes on a 128 KiB thread stack. Atom indexing and fact lookup also avoid repeated linear searches. |
| An invalid second UTF-16 surrogate could overflow in debug builds or decode incorrectly in release. | The reader checks the low surrogate before subtraction. Tests cover malformed pairs, invalid UTF-8, escaped and repeated keys, DEL encoding, signed integer limits and the existing 200-level JSON limit. |
| Bad array shapes, extra pair elements, oversized decimal magnitudes and inconsistent node references could pass validation. | The contract reader checks types, indices, pair lengths and live-in and phi widths. Failed digests preserve an error for each copy and cannot register as children. Valid neighboring lines still produce results. |
| A short trace row or atom descriptor could panic. | Row files require a digest, a tab and JSON with atom triples and matching row lengths. Duplicate keys, unknown atoms for a selected region, malformed values and more than 64 lanes are errors. Atom lookup uses kind, index and width. |
| Some generated narrow values exceeded their widths, partial bytes could underflow swap detection, and wide table offsets could alias low addresses. | Mask generated globals and padding lanes, check whole bytes before recognizing swaps and return zero for out-of-range high offsets. Tests include i2 count-leading-zeros, i9 matrix recognition, i24 globals, full-range facts, non-null live-ins and whole-limb shifts up to i256. |
| Empty and unreachable regions and multi-match summaries needed checks. | Tests cover zero nodes and no legal lanes. A single i4 piece with two matching instructions previously reported −100% refuted. It now reports one match and 0% refuted while retaining both JSON candidates. Empty scans also report 0%. |

The evaluator's existing whole-limb shift implementation passed the boundary checks. Internal operator dispatch relies on checked arity. The remaining instruction lookup and state iterator assertions rely on the same candidate list and state order used to build their inputs.

## CLI and LLVM

- Scanner help succeeds, `--` ends option processing and filesystem arguments retain their OS representation. Output aliases, conflicting trace options and broken stdout produce errors. Directory traversal tracks visited directories. Post-optimization notes follow file offsets even when workers finish out of order.
- The scanner returns 1 for malformed contract lines while emitting valid results. It returns 2 for usage, row-file parsing or I/O errors. Worker creation and joining propagate errors.
- The LLVM wrapper accepts non-UTF-8 paths, validates output separation and rejects duplicate optimization levels. The fallback constant traversal visits each handle once per initializer. Verified leaf checks reject indirect uses and passing a leaf as data. Tests cover enabled and disabled callers, invalid IR and shared constants.
- Both Python launchers preserve the argument vector through interpreter selection, honor virtual-environment paths and search PATH for bare interpreter names. Missing or non-executable interpreters return 127 or 126. Negative subprocess statuses map to 128 plus the signal number. The executable modes and `bin/evis-c++ -> evis-cc` symlink are intact.
- The four requested deleted package names had no matches in the owned code or manifest. Baseline Clippy was already clean. The existing SHA-256 known-answer tests passed. No dependency or manifest changes were needed.

## Local validation

The environment used Python 3.12.16 and rustc 1.99.0-nightly (`d453bdd8f`) with LLVM 23.1.0 on x86_64 Linux. Every Cargo invocation and standalone test ran through the two-slot gate, one job at a time.

```sh
export RUSTUP_TOOLCHAIN=nightly-2026-08-15-x86_64-unknown-linux-gnu
export PATH=/home/micah/envs/simd-bridge/bin:/home/micah/.cargo/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1
gate() {
    /home/micah/envs/simd-bridge/bin/python3 -B tools/evis_slot.py --slots 2 -- "$@"
}
gate cargo fmt --all -- --check
gate cargo clippy --all-targets -- -D warnings
gate cargo test
gate cargo build --release
gate cargo test --release
```

| Run | LLVM tests | Scanner tests | Failures | Warnings |
| --- | ---: | ---: | ---: | ---: |
| Baseline debug | 2 | 35 | 0 | 0 |
| Final debug | 7 | 56 | 0 | 0 |
| Final release | 7 | 56 | 0 | 0 |

Additional gated release checks used synthetic local fixtures.

- A Python integer oracle with seed 154 compared 32 rows at every width from 1 through 256. All 90,112 results matched for left shift, logical and arithmetic right shifts, both funnel shifts, addition, subtraction, multiplication, leading and trailing zero counts and bit reversal. Shift counts included zero, limb boundaries, the width, larger values and random full-width inputs.
- CLI checks verified mixed valid and malformed JSONL, duplicate counts, Python-compatible digest output, i24 byte swapping, malformed trace input, closed stdout, an empty file and the two-candidate summary. LLVM produced an ELF object and printed IR. Invalid options and malformed IR left the previous object intact.
- The launcher test runs copies of the real scripts and symlink with temporary stand-in Python entry points. It verifies spaces, quotes, empty arguments, shell metacharacters, newlines, Unicode, C++ mode, actual interpreter re-exec and exit codes. It does not exercise the planner or downstream compiler driver.

Only owned sources, launchers and this report changed. Validation used local synthetic inputs and existing unit tests. No held-out data, benchmark suite or hosted CI was used. The scanner still reads whole input files into memory, and SHA-256 deduplication does not provide a resource limit. Candidate matches still require downstream proof.
