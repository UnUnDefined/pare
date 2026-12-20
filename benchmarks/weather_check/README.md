# Pare weather aggregation check

I tested the v1.1 indexer with v1.0's 10 million generated rows, 152 distinct stations, temperature parser, collision handling, sorting, rounding and rendering. Each call matched every station's counts, totals, extrema and final text against the generator's independent records. The rendered result hash matched the original v1.0 value `cb46f633db279ad0`.

## Why repeat this test?

In `benchmarks/official_v1_1_leap/main.rs`, line 150 groups stations by a six-bit hash without comparing names. Its 36 station names map to 28 buckets. Nairobi, Lisbon and London all map to bucket 28. Line 160 returns a global row count, total, minimum and maximum. Those values can be correct while station-level results are lost. The [challenge description](https://github.com/gunnarmorling/1brc) requires each station's minimum, mean and maximum. A projection from the simplified test cannot establish the time needed for the full task.

## Medians from 12 measured calls per implementation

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

Use x86-64 Linux with AVX2 and BMI1, Python 3, and the Rust nightly used by the crate comparison. Run from the repository root. Set BENCH_CPU to an allowed logical CPU. The original check used CPU 14.

```sh
cargo build --release --locked --bin pare-fast
CARGO_HOME="$PWD/benchmarks/real_crates_shootout/target/cargo-home" cargo fetch --locked --manifest-path benchmarks/real_crates_shootout/Cargo.toml
BENCH_CPU=0 python3 -B benchmarks/weather_check/build.py
```

The script reuses the existing v1.0 generator and aggregation code and the v1.1 indexer. It writes a fresh set of timings and station results in the ignored .build directory. Compare the station output to the archived file in this directory. The script expects memchr 2.8.4 in the local Cargo cache populated by the fetch command.
