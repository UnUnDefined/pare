# Pare weather aggregation check

I tested the v1.1 indexer with v1.0's 10 million generated rows, 152 distinct stations, temperature parser, collision handling, sorting, rounding and rendering. Each call matched every station's counts, totals, extrema and final text against the generator's independent records. The rendered result hash matched the original v1.0 value `cb46f633db279ad0`.

## Why repeat this test?

In `benchmarks/official_v1_1_leap/main.rs`, line 150 groups stations by a six-bit hash without comparing names. Its 36 station names map to 28 buckets. Nairobi, Lisbon and London all map to bucket 28. Line 160 returns a global row count, total, minimum and maximum. Those values can be correct while station-level results are lost. The [challenge description](https://github.com/gunnarmorling/1brc) requires each station's minimum, mean and maximum. A projection from the simplified test cannot establish the time needed for the full task.

## Current twelve-way comparison

The benchmark retains all six original methods. The [24-round results](twelve-way.tsv) include two direct comparisons of the previous 32-byte indexer against automatic width selection. With the original parser, `pare_batch` took 189.07 ms and `auto_batch` took 178.17 ms. With the new parser, `fast_pare32_batch` took 63.31 ms and `fast_pare_batch` took 57.73 ms. Streaming `memchr` with the new parser took 88.36 ms.

Five methods share [the same station table and temperature parser](fast.rs). They consume the original generator's rows without precomputing station identities. The fast table stores the first 16 bytes in a 128-bit key. For names shorter than 16 bytes the key includes the semicolon and zeroes the rest. Longer names and collisions require full slice equality. The table doubles at half occupancy.

The parser decodes the last four bytes before LF together and checks the sign after the semicolon. It assumes valid temperatures with one or two integer digits and one fractional digit. The four fast batched variants process at most 32 KiB at a time and stop each chunk at a complete row. They allocate their scratch space per call and use the same report renderer as the streaming variant.

| Compare | What the comparison measures |
|---|---|
| `fast_pare_batch` and `fast_native_batch` | Pare versus native Rust for the same indexing source |
| `fast_pare_batch` and `fast_memchr_batch` | Indexing via Pare versus collecting positions from memchr2_iter |
| `fast_pare_batch` and `fast_memchr_stream` | Pare versus the library consuming matches directly |
| `fast_pare_batch` and `pare_batch` | Manual changes to the parser, table and chunk size with the same Pare kernel |

Each method gets one warmup followed by 24 measured calls. An order-balanced schedule puts each method in every slot twice and balances immediately preceding methods within rounds. Every call must match the generator's independent station records and complete rendered report. The final output must also match [the archived report](stations-output.txt). Additional checks outside timing cover all 1,999 temperatures, negative zero, shared prefixes, UTF-8, names of lengths 1–100, chunk boundaries and table growth to 2,500 distinct keys.

## Archived six-way comparison, 12 measured calls per implementation

| Implementation | Time | Time divided by Pare batch |
|---|---:|---:|
| Original Rust single-hit search | 210.136 ms | 1.259 |
| Original Pare single-hit search | 214.393 ms | 1.284 |
| Rust two-delimiter batch | 265.885 ms | 1.593 |
| memchr two-delimiter batch | 224.781 ms | 1.347 |
| memchr streaming | 183.369 ms | 1.099 |
| Pare two-delimiter batch | 166.921 ms | 1.000 |

The batching strategy was introduced manually. Only the native batch versus Pare batch comparison holds the source of the indexer constant. The streaming library comparison uses the same aggregation and consumes matches directly. Each batch variant allocates one 65,536-entry scratch buffer per timed call. Each method gets one warmup and balanced positions across rounds. See `samples.tsv` for nanoseconds and [the recorded output](stations-output.txt) for the reference report.

This is a single-threaded in-memory test on CPU 14 of a shared i9-14900K WSL host. It excludes file reads, startup, input generation and proof replay. It makes no claim about a billion-row run. Workload assumptions include finite valid generated station names, complete newline-terminated rows and names within this fixture's capacity.

## Reproduction

Use x86-64 Linux with AVX2 and BMI1, Python 3, and the Rust nightly used by the crate comparison. Run from the repository root. Set BENCH_CPU to an allowed logical CPU. Both measurements used CPU 14.

```sh
cargo build --release --locked --bin pare-fast
CARGO_HOME="$PWD/benchmarks/real_crates_shootout/target/cargo-home" cargo fetch --locked --manifest-path benchmarks/real_crates_shootout/Cargo.toml
BENCH_CPU=0 python3 -B benchmarks/weather_check/build.py
```

The script reuses the existing v1.0 generator and aggregation code and the v1.1 indexer. It writes a fresh set of timings and station results in the ignored .build directory. Compare the station output to the archived file in this directory. The script expects memchr 2.8.4 in the local Cargo cache populated by the fetch command.
