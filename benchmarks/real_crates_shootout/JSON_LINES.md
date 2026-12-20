# Typed JSON lines experiment

Run from the repository root on x86-64 Linux with AVX2, BMI1 and the Rust nightly used by the original library suite.

```sh
cargo build --locked --release --bin pare-fast
BENCH_CPU=14 benchmarks/real_crates_shootout/run_json_lines.sh --check
BENCH_CPU=14 benchmarks/real_crates_shootout/run_json_lines.sh
```

Pick an available logical CPU. For a longer trial, set `ROUNDS` to a positive multiple of eight. The default is 24. The script uses the existing locked dependencies and the original runner's Cargo cache. It stores generated modules, the build and check logs, raw samples and the summary under `target/json-lines/`. The summary divides each median time by the median time of `fast_pare`.

## Results

[24 balanced rounds](json-lines.csv) on CPU 14 gave medians of 28.64 ms for streaming serde_json and 28.11 ms with Pare indexing. The guarded parser took 9.97 ms streaming and 9.75 ms with Pare. Pare beat the guarded streaming version in 13 of 24 rounds. Treat this as a tie. With both sides writing offsets, the guarded memchr batch took 12.15 ms.

## Measurement

All eight paths read the original 32 MiB generated JSON fixture in memory. Every row must end with LF and deserialize to a borrowed station string and an f64 temperature. The original source defines the acceptance rules, including how it handles unknown fields and alternate layouts. The benchmark consumes every observation through `black_box`. Checks outside timing compare every station and every temperature bit pattern to typed serde_json, including the sign of zero. Before decoding, each indexer is checked against direct byte enumeration of every LF, including offsets after a malformed row. For malformed input the harness compares the first rejected row and the entire preceding sequence. It fills the expected output prefix and one guard word with a sentinel before each index check. The guard and all returned offsets are checked again after each timed batch.

| Variant | Find line endings | Read observations |
|---|---|---|
| serde_stream | Streaming memchr | Original `parsers::typed_lines` with serde_json |
| serde_pare | Pare into a reusable u32 buffer | Original `parsers::typed_lines` with serde_json |
| serde_pare32 | Previous 32-byte Pare indexer | Original typed serde_json |
| fast_pare32 | Previous 32-byte Pare indexer | Guarded parser |
| fast_stream | Streaming memchr | Guarded parser with typed serde_json fallback |
| fast_batch | memchr into a reusable u32 buffer | Same guarded parser |
| fast_native | Original Rust `src/kernels.rs` index loop | Same guarded parser |
| fast_pare | Pare into a reusable u32 buffer | Same guarded parser |

Each method receives one warmup. Every eight rounds, each arm runs once in each position and each ordered pair appears once in adjacent positions. Allocation of reusable scratch, input generation, independent output verification and output poisoning are outside timing. The six batch variants reuse a buffer holding one u32 per input byte (128 MiB) plus a sentinel. The streaming methods need no such index. Every timed batch invocation writes its offsets anew.

## Attribution

The guarded parser is a handwritten application optimization. It checks UTF-8 with simdutf8, validates exact key syntax and string contents, and supports short signed decimals with exact integer significands and powers of ten. It searches for the last colon with memchr. Anything outside this grammar goes through the original typed serde_json conversion for that line. Invalid whole-buffer UTF-8 disables the fast path entirely. The check log reports how many lines take each path. In the original 421,235-row fixture, 421,234 use the compact path. One padded line takes the fallback.

Pare supplies only the LF indexer. The runner checks IR selections, source and module digests, checker identifiers, empty axiom lists and bridge hashes against both certificate stores. It extracts the linked indexer and compares every byte with the selected record. That check does not prove the parser. Compare `fast_native` to `fast_pare` to isolate Pare replacing its original Rust loop. Compare `fast_batch` to `fast_pare` for the same output layout with a tuned library. Compare `serde_pare` to `fast_pare` to isolate parser changes. Compare `fast_stream` to `fast_pare` to account for the cost of materializing offsets. The comparison against `serde_stream` combines changes to the parser and indexer. The generated data has regular field order and short numbers, so gains may shrink for inputs requiring more fallbacks.
