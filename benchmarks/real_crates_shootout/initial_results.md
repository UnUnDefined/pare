# Pare-Fast against production Rust crates

20 December 2026 · WSL `ml-workstation` · Core i9-14900K · logical CPU 4 · one thread

**The largest useful win came from collecting many offsets in one pass.** On 32 MiB of weather records, Pare wrote the same 3,413,614 semicolon and newline offsets as `memchr2_iter` in 4.92 ms versus 14.59 ms. Four-delimiter NDJSON indexing took 4.27 ms versus 15.08 ms for a complete `memchr` implementation. Pare won all 15 rounds of both comparisons.

**The full reader told a different story.** When a real application used those libraries to find line endings and deserialize each object, Pare and streaming `memchr` both delivered about 1.09 GB/s. Calling the unmodified typed `serde_json` stream directly was fastest at 1.22 GB/s. The indexing result gives no basis for claiming a 3.53× parser speedup.

| What changed | Observed result |
|---|---|
| Collect many offsets | Pare won all 12 two- and four-delimiter comparisons with matching output. Speedups ranged from 1.35× on sparse data to 13.22× on an artificial regular stride. The variable-length weather rows gave 2.96–3.04×. |
| Fuse four counts | Pare beat the faster of four `bytecount` or four `memchr` calls by 1.81× on 4 MiB and 2.42× on 25.4 MiB. Both baselines read the input four times. |
| Count just one byte | Pare tied `memchr` at both sizes and `bytecount` at 4 MiB. On 32 MiB, `bytecount` won both fixtures, with Pare 6.8–8.2% behind in throughput. |
| Return only the first match | `memchr3` won 12 of 15 rounds. Pare delivered 56.88 versus 61.13 GB/s, a 7.0% deficit. |
| Validate UTF-8 | Pare with a full fallback tied `simdutf8` on ASCII. A single early accented character put Pare with fallback 15–22% behind. |
| Reverse complement | Pare beat Rust-Bio by 4.98× and 2.51× including allocation, on uppercase A/C/G/T. Rust-Bio uses table lookup and preserves case. |
| Transform ASCII | Pare tied the optimized standard slice method at both sizes. Its much larger speedup over the source loop exaggerates the gain a user of the standard library would see. |

## What the real parsers spent time doing

The production runs used 32 MiB of complete, deterministic synthetic records. The CSV contained 394,518 rows and 2,761,626 fields. The NDJSON contained 421,235 objects. All implementations returned the generator's exact counts.

**CSV.** The unmodified `csv::ReaderBuilder` reused a record, disabled headers and read every field. Reading strings took 35.44 ms, reading bytes took 30.02 ms and using `csv-core` directly took 26.24 ms. In a separate sample of the string reader, 422/560 samples (75.4%) landed in `csv_core::Reader::read_record` and 66/560 (11.8%) in `ByteRecord::validate`. The core loop combines CSV state transitions, copying, quote handling, unescaping and field-end production. That combined work dominated. The profile cannot isolate the cost of finding delimiters alone. Skipping string validation and its surrounding wrapper reduced median time by 15.3% on this ASCII CSV.

**NDJSON.** The unmodified `serde_json::Deserializer::from_slice` streamed three different result types. `IgnoredAny` skips value materialization and some validation, so its 14.66 ms is a lower-work reference. A borrowed station string and an `f64` took 27.43 ms. String parsing, searching for escapes and UTF-8 checking accounted for 363/603 samples (60.2%) in that typed path. Constructing and dropping a `Value` per object took 56.41 ms, 2.06× the typed time. The same string operations accounted for 182/518 samples (35.1%) in that run. Map visiting and B-tree insertion accounted for another 142/518 (27.4%). DOM construction materially changed the cost profile. These differences also include different deserialization paths.

**End-to-end test.** Each line was deserialized with the same `serde_json::from_slice` call into the same borrowed structure. All lines ended in LF. The batch paths also checked their complete LF offset vectors outside timing.

| Way to supply lines or objects | Median ms | GB/s |
|---|---:|---:|
| `memchr_iter` writing LF offsets, then deserialize lines | 32.639 | 1.028 |
| Pare `index_delim2` with LF twice, then deserialize lines | 30.671 | 1.094 |
| `memchr_iter` streaming lines straight into deserialization | 30.818 | 1.089 |
| Direct typed deserializer stream, without line splitting | 27.428 | 1.223 |

Pare gained 6.4% over materializing the same offsets with `memchr`. Streaming them removed almost all of that advantage. The direct stream accepts whitespace-separated values and does not enforce one object per line. It is a useful alternative when that distinction is acceptable.

The optional profile uses a separate release link with GNU `-pg`, roughly six seconds per parser and 100 Hz sampling. The percentages cover samples inside the executable, including a small amount of fixture setup. Shared-library work such as libc allocation can be absent. Inlining also groups operations. The timing binary was rebuilt without profiling and checked for the absence of the profiling entry point.

## Throughput by workload

All speeds are decimal GB/s of original input. Parentheses give Pare speed divided by the listed speed. Wins and losses are from Pare’s perspective. A tie means within 5%. A larger gap needs 11 of 15 rounds in the same direction, otherwise it is mixed. These are descriptive labels.

| Task | Input | MiB | B/hit | Pare | Other implementations |
|---|---|---:|---:|---:|---|
| lines | csv | 4 | — | 60.08 | bytecount 60.86 (0.99× tie) · memchr 59.39 (1.01× tie) · rust 15.63 (3.84× win) |
| lines | csv | 32 | — | 14.36 | bytecount 15.65 (0.92× loss) · memchr 14.72 (0.98× tie) · rust 9.15 (1.57× win) |
| lines | weather | 4 | — | 59.66 | bytecount 60.18 (0.99× tie) · memchr 59.95 (1.00× tie) · rust 15.49 (3.85× win) |
| lines | weather | 32 | — | 16.11 | bytecount 17.28 (0.93× loss) · memchr 16.28 (0.99× tie) · rust 9.63 (1.67× win) |
| histogram | fasta | 4 | — | 32.23 | bytecount4 17.83 (1.81× win) · memchr4 17.43 (1.85× win) · rust 3.71 (8.69× win) |
| histogram | fasta | 25.4 | — | 11.46 | bytecount4 4.45 (2.58× win) · memchr4 4.74 (2.42× win) · rust 3.66 (3.13× win) |
| first | long_string | 4 | — | 56.88 | memchr3 61.13 (0.93× loss) · rust 5.16 (11.03× win) |
| index2 | stride256 | 4 | 256.00 | 60.76 | memchr2 38.14 (1.59× win) · rust 3.08 (19.73× win) |
| index2 | stride256 | 32 | 256.00 | 14.18 | memchr2 10.48 (1.35× win) · rust 2.89 (4.91× win) |
| index2 | stride8 | 4 | 8.00 | 26.13 | memchr2 1.98 (13.22× win) · rust 3.34 (7.82× win) |
| index2 | stride8 | 32 | 8.00 | 13.32 | memchr2 1.96 (6.80× win) · rust 3.25 (4.10× win) |
| index2 | weather | 4 | 9.83 | 7.23 | memchr2 2.37 (3.04× win) · rust 1.20 (6.04× win) |
| index2 | weather | 32 | 9.83 | 6.82 | memchr2 2.30 (2.96× win) · rust 1.14 (5.97× win) |
| index4 | csv | 4 | 6.94 | 5.33 | memchr3+lf 1.72 (3.10× win) · memchr3_only 1.83 (context) · rust 0.75 (7.14× win) |
| index4 | csv | 32 | 6.94 | 5.06 | memchr3+lf 1.63 (3.10× win) · memchr3_only 1.75 (context) · rust 0.72 (6.98× win) |
| index4 | ndjson | 4 | 7.97 | 9.12 | memchr3+lf 2.32 (3.93× win) · memchr3_only 1.96 (context) · rust 1.01 (9.01× win) |
| index4 | ndjson | 32 | 7.97 | 7.86 | memchr3+lf 2.23 (3.53× win) · memchr3_only 1.89 (context) · rust 1.00 (7.82× win) |
| index4 | sparse_json | 4 | 256.06 | 42.28 | memchr3+lf 27.36 (1.55× win) · memchr3_only 33.34 (context) · rust 2.44 (17.32× win) |
| index4 | sparse_json | 32 | 255.93 | 14.98 | memchr3+lf 10.78 (1.39× win) · memchr3_only 11.30 (context) · rust 2.43 (6.17× win) |
| ascii | ascii | 4 | — | 60.83 | rust 5.05 (12.04× win) |
| ascii | ascii | 64 | — | 14.95 | rust 4.73 (3.16× win) |
| is_ascii | ascii | 4 | — | 65.37 | std 66.55 (0.98× tie) |
| is_ascii | ascii | 64 | — | 14.81 | std 14.29 (1.04× tie) |
| utf8 | ascii | 4 | — | 66.99 | simdutf8 65.99 (1.02× tie) · std 53.54 (1.25× win) |
| utf8 | ascii | 64 | — | 15.43 | simdutf8 15.45 (1.00× tie) · std 13.08 (1.18× win) |
| utf8 | utf8 | 4 | — | 55.27 | simdutf8 70.92 (0.78× loss) · std 54.82 (1.01× tie) |
| utf8 | utf8 | 64 | — | 12.38 | simdutf8 14.60 (0.85× loss) · std 12.70 (0.98× tie) |
| upper | weather | 4 | — | 48.21 | rust 0.88 (54.79× win) · std 50.70 (0.95× tie) |
| upper | weather | 32 | — | 15.82 | rust 0.82 (19.24× win) · std 15.14 (1.04× tie) |
| revcomp | bases | 3.93441 | — | 10.48 | bio 2.10 (4.98× win) · pare_reuse 13.61 (context) |
| revcomp | bases | 24.9836 | — | 5.26 | bio 2.10 (2.51× win) · pare_reuse 8.00 (context) |
| json_lines | ndjson | 32 | — | 1.09 | memchr_batch 1.03 (1.06× win) · memchr_stream 1.09 (1.00× tie) |

The UTF-8 column uses Pare with a standard-library fallback. Reverse complement includes allocation. The three-byte reference omits LF. The buffer-reuse reference excludes allocation.

## Production parser controls

| Input | Implementation | Result | Median ms | GB/s |
|---|---|---|---:|---:|
| csv | csv_bytes | [394518, 2761626] | 30.020 | 1.118 |
| csv | csv_core | [394518, 2761626] | 26.240 | 1.279 |
| csv | csv_strings | [394518, 2761626] | 35.443 | 0.947 |
| ndjson | dom | 421235 | 56.411 | 0.595 |
| ndjson | ignored | 421235 | 14.662 | 2.288 |
| ndjson | typed | 421235 | 27.428 | 1.223 |

## How to interpret the comparisons

- **Inputs.** All crates are real, unmodified releases. The data is generated in memory. Weather records use 24 ASCII station names and signed tenths in 1BRC format. The CSV log includes seven fields, quoted commas and doubled quotes. NDJSON objects contain station identifiers and temperatures. The sparse version pads the station string. Regular 8- and 256-byte controls alternate semicolons and line feeds. They have more predictable hit patterns than weather data. B/hit counts input bytes per returned offset.
- **Counting.** Lines count LF. FASTA includes a lowercase header and 60-column wrapping. Histograms count uppercase A/C/G/T in the entire file. The input size enters the throughput calculation once for all methods. Reverse complement uses only the extracted 4,125,530 or 26,197,195 uppercase bases. Pare normalizes supported lowercase bases and handles U differently from Rust-Bio. Their general APIs are therefore not interchangeable. Both timed allocating paths returned a fresh vector, with destruction after the timer. The reused Pare buffer is separate.
- **Search and indexing.** The only match in the 4 MiB long string is a quote at the last byte. Pare duplicates the quote in its fourth slot. Two-byte indexers emit all semicolon and LF offsets. Four-byte indexers emit every comma, colon, double quote and LF, including punctuation inside quoted strings. The equivalent `memchr3+lf` baseline iterates LFs, then uses `memchr3_iter` on each disjoint line interior, appending offsets in order. The three-only reference is checked against its own oracle. It returned 3,791,115 offsets versus 4,212,350 on 32 MiB NDJSON. It was actually slower than the line-based four-byte baseline there, so it provides no strict performance bound. These scans do not interpret CSV quotes or JSON escaping.
- **ASCII and UTF-8.** The `ascii` row returns the exact first non-ASCII index or the length. The `is_ascii` row compares the index with the length to match the standard boolean predicate. The `utf8` rows compare complete boolean validators. Pare accepts ASCII immediately and otherwise calls `std::str::from_utf8` on the whole input. The second input replaces bytes 64–65 with a single valid é. The raw Pare search alone cannot validate UTF-8. The three tasks run in separate timing groups, so compare speeds within a row.
- **Checks.** The safe source functions also run through native Rust as baselines or oracles. Every timed return value is checked after stopping the clock. Index comparisons include the count, every ordered `u32` and a sentinel. Transform comparisons cover every byte. Parser outputs are the requested counts. Additional checks cover empty inputs, unaligned slices, repeated delimiters, all and no matches, SIMD boundaries, guards, tails and valid and invalid UTF-8. All checks passed.
- **Timing.** A warm-up and 15 single-call rounds per implementation used deterministic shuffled order within each group. The full run contains 1,650 timed samples across 110 variants. Inputs and results pass through `black_box`. Generation, output poisoning, input restoration and equality checks are untimed. Indexing uses reusable full-capacity buffers. Rates use input bytes divided by median nanoseconds, excluding output traffic from the numerator. The ratios use unrounded medians.
- **Noise.** These are CPU-pinned measurements on a shared WSL host. CPU affinity does not reserve a core. The guest reports 36 MiB of shared L3. The input sizes are working sets, with no cache flushing or measured DRAM residency. Calling 32 MiB a guaranteed DDR5 test would overstate the evidence. On 32 MiB weather counts the interquartile ranges were 21.5% and 14.8% of the medians for `bytecount` and Pare respectively. Both 32 MiB losses to `bytecount` were 11 rounds to 4. Recheck small margins on an idle system.

## Pare-Fast and compiler evidence

The run used branch `pare/ultimate-compiler` at `4750cf816fae8ba77989052d857d195691ec6506` plus the supplied uncommitted compiler and certificate work. The prebuilt Pare-Fast SHA-256 was `ea6de47e6b757f1ea3eb1b7a598db7229948fbd480e12058f628abaa9ca092fe`. The commit alone does not reproduce that binary.

`--verify-all` checked 41 embedded certificates in 0.171 ms. The benchmark audited both on-disk stores, the eight expected function-to-IR mappings, emitted file hashes, the promotion gates and the presence of each exact certificate byte sequence once in the linked executable. All eight inputs were ordinary safe Rust. The emitted wrappers call certified machine code on Linux x86-64 with the required native features.

| Source function | Canonical IR | Machine-code bytes |
|---|---|---:|
| `pare_find_delim4` | `bytes:find_first_delim4` | 384 |
| `pare_find_non_ascii` | `bytes:find_first_non_ascii` | 195 |
| `pare_count_byte` | `bytes:count_byte` | 163 |
| `pare_count_bytes4` | `lut:count_bytes4` | 342 |
| `pare_index_delim2` | `stage1:index_delim2_u32` | 189 |
| `pare_index_delim4` | `stage1:index_delim4_u32` | 260 |
| `pare_ascii_to_upper` | `lut:ascii_to_upper` | 247 |
| `pare_dna_revcomp` | `lut:dna_revcomp` | 355 |

**All 15 compiler invocations reported 8 verified hits, 0 certificate cache misses and `axioms: []` for every kernel.** Internal time was 0.455 ms on the first invocation, 0.365 ms median and 0.383 ms on the linked invocation. The subprocess wall median was 0.877 ms and the first subprocess took 1.316 ms. The internal timer includes module emission and ends before lock-file writing. These are cached recognition, integrity-check and emission times. Cargo compilation and linking take seconds. This run relied on the stored dual-AnTT certificates and did not replay the proofs or verify the surrounding parser, Rust lifter or application.

## Reproduction and evidence

From the repository root in WSL, with the corresponding prebuilt Pare-Fast and stores, use the following commands. The first runs the ordinary benchmark on logical CPU 0. The second reproduces the CPU 4 run including the separate parser profiles.

```bash
cd benchmarks/real_crates_shootout
./run.sh
BENCH_CPU=4 PROFILE=1 ./run.sh
```

The runner sets the requested PATH and nightly-2026-08-15. This run used rustc 1.99.0-nightly `d453bdd8f`, LLVM 23.1.0, Cargo 1.99.0-nightly, `-C target-cpu=native`, release optimization level 3 and thin LTO. Dependencies are locked to `memchr 2.8.4`, `bytecount 0.6.9` with `runtime-dispatch-simd`, `simdutf8 0.1.5`, `csv 1.4.0`, `csv-core 0.1.13`, `serde 1.0.230`, `serde_json 1.0.157` and `bio 2.3.0`. The separate Rust-Bio probe built in 14.02 seconds without extra native libraries. The release binary contains the AVX2 search, count and validation routines. Disassembly of `bytecount::count` shows YMM byte compares and subtracts.

The runner uses Python 3.10+, `taskset`, `flock` and an isolated Cargo home under `target/`. The optional profile needs GNU libc and `addr2line`. Standard output is TSV. Diagnostics and summary tables go to standard error. Reruns replace files under ignored `target/` and leave the initial evidence intact.

The benchmark directory contains `initial/results.tsv` with every sample in round order, `initial/profile.tsv` with function samples, `initial/compile.tsv` with both compiler clocks, `initial/pare.lock.json` with emitted hashes and `initial/environment.txt` with source hashes and host details. These are the initial CPU 4 results.
