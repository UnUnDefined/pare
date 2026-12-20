# Pare Track 1 · 1BRC and structural scanning

[Initial results](initial_results.md) · [TSV](initial/results.tsv) · [Raw samples](initial/samples.tsv) · [Lockfile](initial/pare.lock.json) · [Build and machine](initial/environment.txt)

## Run

Use the existing release build of `./target/release/pare-fast` on Linux x86-64 with AVX2, BMI1 and POPCNT. The runner uses the specified nightly Rust toolchain, Bash, Python 3 standard library, Git, coreutils and util-linux. The Rust benchmark uses only `std`. No Cargo build or network access is needed.

```bash
# Start in the repository root
BENCH_CPU=0 benchmarks/official_1brc_json/run.sh
```

`BENCH_CPU` defaults to logical CPU 0 and accepts one CPU number. Use one run at a time on a quiet core. The runner pins compilation and execution, records the environment, and serializes access to its local build directory. Pinning a WSL virtual CPU cannot guarantee exclusive physical core use.

Standard output contains a ten-column TSV header and `RESULT` rows with track `1`. Standard error carries the compiler audit and human summary. Look under `benchmarks/official_1brc_json/.build/` for `results.tsv`, `samples.tsv`, `environment.txt` and `pare.lock.json`. The runner replaces those local build outputs and leaves the archived `initial/` evidence untouched.

To validate the actual input formats independently, run the following from this directory. This mode writes about 208 MB of inputs under `.build/` outside timed regions. Use the default mode for performance reporting.

```bash
DUMP_CORPORA=1 BENCH_CPU=0 ./run.sh
taskset -c 0 python3 -B check_corpora.py
```

The check reads all ten million rows into an independent aggregation, compares the entire sorted text, parses every line with `json.loads` and checks each eight-field record with `csv.reader`. Compare the resulting SHA-256 digests with [the input checks](initial/corpus-check.txt).

## What is compared

1. Rustc compiles `main.rs` and the original `mod kernels` with `--edition=2024 -C opt-level=3 -C target-cpu=native`. The harness forbids unsafe code. No annotations suppress native inlining or auto-vectorization.
2. Pare-Fast reads that exact `kernels.rs` and the repository's 31-certificate TSV. The runner also executes `--verify-all`. The audit checks agreement with the JSON manifest, empty axiom lists, raw byte digests, the three expected names and IR keys, hit and miss counts, and source, bridge and emitted-module digests. It fails if a function was silently skipped. These are checks against the existing proof store. The proof checkers are not rerun.
3. At `44a49a1` the generated modules spell the section attribute `#[link_section]`. Rust 2024 rejects that spelling. `pare_lib.rs` re-exports those unchanged files as a Rust 2021 rlib with the same optimization and CPU flags. The runner checks for the three exact certified byte sequences in the linked program. All machine code specific to Pare comes from the compiler.
4. Each common workload selects native or Pare at compile time via a const generic. Both run in one process on the same input. Dispatch and `black_box` apply to whole passes, never individual tokens. The generated wrappers retain their original call boundaries.

The lockfile's `elapsed_us / 1000` measures Pare-Fast from internal startup through module writes, before lock serialization. A second measurement covers the full compiler subprocess, including launch, writing the lock and collecting stdout. Neither time includes the separate store audit, rustc compilation or benchmarking.

## Inputs and work

All inputs are generated in memory with fixed SplitMix64 streams. Seeds are `0x1bc0ffee` for weather, `0x74776974` for NDJSON and `0x6373766c` for CSV.

* **Weather.** The [1BRC challenge](https://github.com/gunnarmorling/1brc) and its [station generator](https://github.com/gunnarmorling/1brc/blob/main/src/main/java/dev/morling/onebrc/CreateMeasurements.java) inform this scaled synthetic workload. `stations.txt` pairs 152 ASCII names with approximate whole-degree centers. Uniform station selection and twelve centered uniform draws give roughly 10 °C standard deviation. Temperatures are signed integer tenths clamped to ±99.9 °C with both endpoints forced once. Each row contains a station name, a semicolon, a decimal reading and LF. The ASCII subset exercises the entire buffer. A multilingual input could return early.
* **Full aggregation.** Two suffix searches per row locate the semicolon and LF. The search set also contains CR and NUL, absent here. Parsing, FNV-1a hashing, linear probing in 1,024 slots with exact borrowed key bytes, min/max/sum/count, bytewise sorting, decimal rendering and the FNV-1a hash of the final string are timed. Mean rounding uses integer arithmetic with ties toward positive infinity. The timed scope starts at the resident bytes and ends at the sorted result and hash. Input generation, disk access and terminal output are excluded.
* **NDJSON.** A 32 MiB synthetic stream contains 48,406 social posts with 40–180 byte messages, nested users and entities, numbers, arrays, URLs and punctuation. The final record contains a 4 MiB Base64-alphabet string. One line has trailing JSON whitespace for exact sizing. The raw scan visits every comma, colon, double quote and LF, including punctuation inside strings. It does no JSON parsing or unescaping. The payload scan starts after the opening quote and searches for a quote, backslash, LF or CR. Its 4,194,305 bytes include the real closing quote at offset 4,194,304.
* **CSV.** A 32 MiB ASCII log has 337,210 LF-terminated rows with eight fields, embedded commas and doubled quotes. There are no embedded line breaks. One pass counts LF, one scans commas, quotes, LF and CR while tracking quoting, and one checks the ASCII offset. The last quoted field has space padding for exact sizing.
* **Diagnostics.** Extra rows isolate the weather delimiters, ordinary NDJSON without the attachment record, and two 32 MiB buffers of `x` bytes with a comma every 8 or 256 bytes. Both controls use the same JSON search and fixed, predictable spacing.

## Measurement and checks

Each variant gets one warm-up, then 12 wall-clock samples via `Instant`. Pairs alternate native-first and Pare-first. ASCII includes `is_ascii()` in all six orderings twice. The long scan batches 32 calls per sample on the same cache-resident input. Other samples are single passes. Raw nanoseconds cover the complete batch. The reported time is the median per pass, speedup is native median divided by Pare median, and decimal GB/s uses input bytes once per logical operation, even for CSV. No samples are dropped.

Before timing, the harness compares every delimiter position with a byte-by-byte enumeration, exercises unaligned slices, empty input, high bytes, vector boundaries and rounding ties. Each timed result is checked afterward. Sorted station bytes and exact stats are checked against a generator-side oracle indexed by station ID. Text and hashes are also compared. Scans check counts and sums of offsets, CSV additionally checks seven separators per row in aggregate, LF count and ASCII offset. Any mismatch aborts before printing the results table.
