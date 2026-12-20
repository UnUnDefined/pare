# Pare Track 3 · CLBG DNA and integer recurrences

[Initial measurements](initial_results.md) · [TSV](initial_results.tsv) · [100 paired observations](initial_samples.tsv) · [Pare lock](initial_pare.lock.json)

This is a single-core Rust comparison for Pare. Both sides use [kernels.rs](kernels.rs) as their only kernel source. The DNA tasks share one CLBG-format input with **25,000,000 bases**. Only the file-to-file reverse complement includes input and output. The other workloads measure individual operations. These are local measurements, separate from the CLBG leaderboard.

## Run

From the repository root in WSL `ml-workstation`, with `target/release/pare-fast` already built for this checkout, run one instance at a time.

```bash
export PATH="$HOME/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
BENCH_CPU=8 ./benchmarks/official_clbg/run.sh
# Coordinator run defaults to logical CPU 0
./benchmarks/official_clbg/run.sh
```

The script accepts a single logical CPU. It needs Linux x86-64 with AVX2, BMI1 and POPCNT, Bash, taskset, GNU binutils, Git, Python 3 and rustc. It uses zero external Rust crates and only Python's standard library. No network or Cargo build is needed. Generated code, temporary compiler files, FASTA files, executable, assembly listing and fresh results stay under `benchmarks/official_clbg/.build/`. A rerun leaves the `initial_*` files untouched.

Stdout contains only the following ten tab-separated fields per row, without a header. Stderr carries build timings, verification status and the human-readable table.

```text
RESULT	track	bench	bytes	native_ms	pare_ms	speedup	native_gbs	pare_gbs	notes
```

`track` is `clbg`. Milliseconds are per operation. Speedup divides the native median by the Pare median. Decimal GB/s counts the input file once per operation, even for multi-pass algorithms. Byte and throughput fields are zero for arithmetic. `.build/samples.tsv` records total elapsed nanoseconds and call counts for each side of each pair. `.build/results.tsv` mirrors stdout.

To check the arithmetic behind the table independently, run these commands from this directory.

```bash
python3 -IB audit.py --initial
python3 -IB audit.py
```

The first command reads the archived TSV files. The second checks the latest run and the SHA-256 of both generated files. Both report the minimum and maximum within-pair ratios and Pare wins.

## What gets measured

- **Reverse complement.** The file test opens the generated FASTA, grows a buffer using line-by-line buffered reads, transforms all records, writes the complete output and closes both files. It uses a warm filesystem cache without `fsync`. The in-memory test measures the same transform from a resident slice to an allocated output. Headers stay intact, sequence lines are stripped and each reverse complement is uppercased and wrapped at 60 bases. The [CLBG complement table](https://benchmarksgame-team.pages.debian.net/benchmarksgame/description/revcomp.html) includes ambiguity codes and U.
- **Scan.** Find the three headers and the end of the last record, find each header LF, count sequence LFs and validate the entire ASCII prefix. A single-character search passes the same character in all four delimiter slots. The native optimizer can simplify these comparisons. The full transform uses the resulting line counts to size the temporary base buffers.
- **k-nucleotide subset.** Locate `>THREE`, count lines and count each of the four lowercase bases over the wrapped sequence. Sort by count and then by letter and format uppercase keys with three decimal places. The [full CLBG task](https://benchmarksgame-team.pages.debian.net/benchmarksgame/description/knucleotide.html) also requires longer k-mers and a hash table.
- **LCG seek.** Eight independent seeks from seed 42 use `a = 1664525` and `c = 1013904223` modulo 2³². The offset for worker `k` is `3,125,000 × k` for `k = 1..8`. One operation does all eight seeks serially, spanning 25M positions and requiring 112.5M native loop iterations. No threads run and no bases are emitted. The actual [CLBG FASTA generator](https://benchmarksgame-team.pages.debian.net/benchmarksgame/description/fasta.html) uses a separate modulus of 139,968.
- **Scalar controls.** Fibonacci modulo 2³² exercises both the general path and Pare's shortcut for multiples of 65,536. Squares, cubes and the affine series sum `0..10_000_000` using wrapping arithmetic. The affine accumulator starts at 17 and adds `37i + 101`. LLVM may also derive closed forms.

The [FASTA record sizes](https://benchmarksgame-team.pages.debian.net/benchmarksgame/program/fasta-rust-1.html) are 2N, 3N and 5N. Setting `N = 2,500,000` gives 25M bases and 25,416,745 bytes with headers and LF. The upstream performance argument of 25M would produce 250M bases. Generation uses the 287-base ALU repeat and one continuous random stream for TWO and THREE.

## Build and verification

1. `run.sh` pins the store check, Pare pass and measurement process with `taskset`. It checks the features selected by `-C target-cpu=native` before accepting any result.
2. `pare-fast --verify-all` checks the integrity of all 31 stored machine-code digests. A separate pass on `kernels.rs` emits the eight modules and `.build/pare/pare.lock.json`. Its `elapsed_us` includes lifting, checking matched entries and writing generated modules. Process startup, lock serialization and rustc are outside that timer. This consumes preverified certificates without rerunning the proof checkers.
3. `verify.py` checks all eight function names, canonical keys, proof metadata, empty axiom lists and source and module hashes. The emitted modules use the older bare `#[link_section]` syntax, so an edition-2021 library re-exports them unchanged. The native source and shared harness use `rustc --edition=2024 -C opt-level=3 -C target-cpu=native`. Both builds use the same optimization and CPU flags. The final executable's eight linked symbols are checked by size and SHA-256 against the lock. The hand-written Rust forbids unsafe code. Only Pare emits assembly.
4. `main.rs` checks scanner tails and alignment, arithmetic edge cases and the official small examples for [FASTA](https://benchmarksgame-team.pages.debian.net/benchmarksgame/download/fasta-output.txt), [reverse complement](https://benchmarksgame-team.pages.debian.net/benchmarksgame/download/revcomp-output.txt) and [1-mers](https://benchmarksgame-team.pages.debian.net/benchmarksgame/download/knucleotide-output.txt). Every invocation, including warm-ups, is checked against fixed results or a byte-exact reference with a fixed FNV-1a64. Hashing, readback and comparisons occur outside timing.
5. `timing.rs` calibrates each side independently to approximately 100 ms per round, then fixes the repetition counts. Ten pairs alternate native-first and Pare-first. DNA calls are timed individually. Arithmetic calls use bounded batches with opaque inputs and observable result stores, followed by per-value checks. No overhead is subtracted. Nanosecond numbers are amortized costs including the harness and any wrapper calls. All pairs are retained.
