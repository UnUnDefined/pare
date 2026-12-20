# Byte search and delimiter indexing

Run on Linux x86-64 with AVX2 and BMI1 using Rust nightly-2026-08-15. From the repository root, choose an allowed logical CPU.

```sh
cargo build --locked --release --bin pare-fast
CARGO_HOME="$PWD/benchmarks/real_crates_shootout/target/cargo-home" cargo fetch --locked --manifest-path benchmarks/real_crates_shootout/Cargo.toml
BENCH_CPU=14 python3 -B benchmarks/byte_search/run.py
```

[Run 1](samples-1.csv) and [run 2](samples-2.csv) each contain 20 timed rounds per case after warmup. The README pools the 40 per-call samples (ns divided by calls) before taking medians. Slots rotate in balanced order. Rust and memchr 2.8.4 use opt-level 3 and target-cpu native. The runner checks the source, wrapper and linked machine bytes. The index test compares every offset with direct enumeration and checks a sentinel outside timing. The first-hit case searches for comma, colon or quote in 4 MiB of x bytes with a quote at the end. The old four-key comparison repeats quote. The three-key source is [search.rs](search.rs).

Automatic two-key indexing uses the original 32-byte loop below 16 KiB and combines two AVX2 match masks above or at that size. `pare-fast --index-width 32` and `--index-width 64` force a width. The threshold is a heuristic. Both runs improved on 32 MiB weather data and irregular matches. With zero matches in 1 MiB, memchr remained about 7% faster. The 4 MiB first-hit test improved from 65.97 to 63.16 µs and still trailed memchr3 at 62.14 µs.

## Recheck the two additions

Follow the [checker setup](../../README.md#replay-the-proof) and install the project Z3 dependency. Use an allowed CPU for the wide replay.

```sh
out=$(mktemp -d)
python3 -B tools/pare_delim3_rattle.py --rattle "$upstream" --out "$out/three"
python3 -B tools/pare_index2_wide.py --rattle "$upstream" --out "$out/wide" --cpu 14
```

Each script writes a candidate store under its output directory. It rechecks the specified new record only. The three-key routine is 329 bytes and the paired-mask routine is 218 bytes. Both passed dual-kernel replay with no axioms and rejected six and ten mutations respectively. The wrapper, dispatch policy and parsers are tested separately.
