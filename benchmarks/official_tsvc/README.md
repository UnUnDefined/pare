# Pare Track 2 · TSVC integer loop adaptations

This track compares ordinary safe Rust and Pare on the **same source** in
[`kernels.rs`](kernels.rs). It contains ten targeted functions and two
native controls. See the [CPU 4 report](initial_results.md) and
[41-row TSV](initial/results.tsv).

## Run

From the repository root on Linux x86-64 with AVX2, use the existing release
build of `pare-fast`, the repository certificate store, Rust nightly
`2026-08-15`, Python 3.12, GNU objdump, Bash and taskset. No crates or
Python packages need downloading.

```bash
benchmarks/official_tsvc/run.sh
BENCH_CPU=4 benchmarks/official_tsvc/run.sh
```

The first command uses logical CPU 0. The second reproduces the initial
affinity. The script sets the requested toolchain and PATH, pins Pare and
the single-threaded benchmark, and rebuilds the Rust crates each time.
It writes scratch files under `benchmarks/official_tsvc/.build/`. Run one
instance at a time. Each run replaces the scratch results and preserves
the archived CPU 4 results.

Only tab-separated data goes to stdout, with no header. The first two
fields are the literals `RESULT` and `TSVC`. The remaining fields are
`bench`, `size` (elements), `native_us`, `pare_us`, `speedup`,
`native_gbs`, `pare_gbs` and `llvm_vec`. The summary, compiler version,
lock timings, classifications and separate SAXPY diagnostic go to stderr.

- `.build/results.tsv` mirrors stdout. `.build/pairs.tsv` includes every
  warmup and measured pair in integer nanoseconds. `.build/summary.json`
  includes both the primary rows and the two diagnostic rows.
- `.build/pare/pare.lock.json` and `.build/probe/pare.lock.json` identify
  the lifted functions. `.build/native.asm` extracts just the baseline
  functions from `.build/binary.asm`, the disassembly of the timed ELF.
- To recompute the published numbers without timing anything, run the
  following from this directory. Both comparisons should produce no diff.

```bash
python3 -B results.py --replay initial | diff -u initial/results.tsv -
python3 -B results.py --replay pilot | diff -u initial/pilot_results.tsv -
```

## Scope and lineage

The Callahan–Dongarra–Levine [original suite](https://netlib.org/benchmark/vectors)
and [Maleki et al., PACT 2011](https://doi.org/10.1109/PACT.2011.68)
motivate the loop families. [LLVM’s provenance notes](https://github.com/llvm/llvm-test-suite/blob/main/MultiSource/Benchmarks/TSVC/README)
describe the floating-point suite and later type adaptations. Here the
IDs are Pare track names. The table maps them to the [TSVC_2 C source](https://github.com/UoB-HPC/TSVC_2/blob/911fc639b933df38a7728477ce4b2e68e9c8eeff/src/tsvc.c)
at `911fc63`. This is a selected integer workload with Pare extensions.
Its geometric mean applies only to this selection.

| Track function | Nearest TSVC_2 loop | Change |
|---|---|---|
| `s111_prefix_sum` | [s3112](https://github.com/UoB-HPC/TSVC_2/blob/911fc639b933df38a7728477ce4b2e68e9c8eeff/src/tsvc.c#L2626-L2649) | In-place inclusive wrapping scan. Upstream s111 has stride two. |
| `s311_control_wrapping_sum`, `s311_sat_add_reduction`, `s311_clamped_reduction` | [s311](https://github.com/UoB-HPC/TSVC_2/blob/911fc639b933df38a7728477ce4b2e68e9c8eeff/src/tsvc.c#L2253-L2275) | Seeded wrapping, saturating and capped u32 sums. |
| `s315_min_reduction` | [s316](https://github.com/UoB-HPC/TSVC_2/blob/911fc639b933df38a7728477ce4b2e68e9c8eeff/src/tsvc.c#L2384-L2440) | Unsigned minimum. Upstream s315 finds an indexed maximum. |
| `s3110_find_first_ge` | [s332](https://github.com/UoB-HPC/TSVC_2/blob/911fc639b933df38a7728477ce4b2e68e9c8eeff/src/tsvc.c#L2772-L2805) | First index with `x >= threshold`, or length. Upstream s3110 finds a 2D indexed maximum. |
| `s000_control_saxpy` | [vpvts](https://github.com/UoB-HPC/TSVC_2/blob/911fc639b933df38a7728477ce4b2e68e9c8eeff/src/tsvc.c#L3793-L3815) | Wrapping u32 scale and add. Upstream s000 adds one. |
| `s_fusion_*` and `s_work_elim_*` | Pare extensions | Two fusion cases and three algebraic simplifications. |

[TSVC_2’s header](https://github.com/UoB-HPC/TSVC_2/blob/911fc639b933df38a7728477ce4b2e68e9c8eeff/src/common.h#L4-L20)
sets `LEN_1D = 32000`. That is 128,000 bytes or 125 KiB per u32 slice.
The 4 MiB and 32 MiB lengths are additional stress tests. Multiple
buffers and a temporary can exceed a cache even when one slice fits.

## Build and audit

1. `run.sh` checks the embedded store with `./target/release/pare-fast --verify-all`,
   then passes the same `kernels.rs` file to Pare and the native Rust compiler.
   `elapsed_us` measures Pare from the start of its main function through
   module writes. Process launch, writing the lock, rustc and linking are
   outside that timer. A separate wall time covers the Rust build.
2. [`audit.py`](audit.py) checks all ten expected canonical IR keys, the
   two absences, source and module hashes, empty axiom lists, certificate
   and checker identifiers, and the 31-entry store metadata. Pare skips
   unrecognized shapes before counting cache misses.
3. The native kernels, diagnostic and harness use `rustc --edition=2024 -C opt-level=3 -C target-cpu=native`.
   Only the unmodified Pare-generated modules use `--edition=2021` with
   the same optimization and CPU flags. Their generated `#[link_section]`
   spelling fails in the 2024 edition at this revision. The wrappers are
   linked as an rlib. There are no hand-written SIMD instructions in this track.
4. The audit reuses [`tools/kernel.py`](../../tools/kernel.py) to hash
   each linked certified symbol, checks the wrapper transfers control
   to its address, and inspects native packed arithmetic in `objdump -d`.
   This checks cached certificate integrity and actual code selection.
   It does not rerun the two theorem checkers or prove the source matcher.
5. The SAXPY control names the bound `let n = dst.len()` and loops over
   `0..n`. The matcher at `44a49a1` skips that shape and the wrapping
   reduction. Both sides call the same native symbol for each control.
   The [direct-bound SAXPY](saxpy_probe.rs) uses `0..dst.len()`, which
   matches `map:add(dst,mul(src,k))`. A separate lock and two timed
   comparisons expose its performance without counting SAXPY twice.

## Timing and inputs

- [`preflight.rs`](preflight.rs) compares empty and offset slices, SIMD
  boundaries, scalar tails and extreme seeds on 20 lengths. Each timed
  case has eight warmup and 60 measured pairs. Rust and Pare alternate
  first position. Buffer assignment alternates every two pairs. In every
  four pairs each side uses each slot once first and once second.
- Inputs and destinations use separate 64-byte-aligned slices with
  identical words. Each destination is reset immediately before its
  timed call. SplitMix64 seeds `0x51a7` and `0xbee5` generate source
  and original destination words. Masks, gain and seeds are in [`main.rs`](main.rs).
- `black_box` keeps both calls indirect. Timing covers one invocation,
  including allocation and destruction of the source-level temporary
  in map-reduce. Setup, reset, comparisons and printing are outside the
  timer. Every scalar result must equal an independent expected value.
  Every pair of mutated slices must match word for word, including warmup.
  No observations are trimmed and no timer cost is subtracted.
- For early cases the decisive element is at zero-based index
  `ceil(N × pct / 100) - 1`. The clamped sum inserts `2^30` among
  positive words in `1..=256`. A single SIMD lane can then establish
  saturation. The minimum inserts zero among odd words and search
  inserts exactly `2^31` among smaller words. Full scans omit those
  sentinels. The uncapped saturating sum first saturates on the last word.
- Map-reduce uses `(5*x + 11) >> 3` on the same small positive words.
  For 1%, 10% and 50% the cap is 17 plus the exact transformed prefix
  sum computed with u64 arithmetic. All terms are positive. For 100%
  the cap exceeds the seeded total by one. SIMD checks occur at block
  boundaries, so the decisive index describes the input, not an exact
  count of retired loads.

## Metrics

The speedup is median native ns divided by median Pare ns. The bracketed
interval is the inclusive 25th–75th percentile of individual paired
ratios. It describes dispersion. The geometric mean weights each of the
41 size/regime rows equally, including both controls. The full-scan mean
uses the 26 rows without early hits. The two extra SAXPY rows are outside
both means.

Effective GB/s equals logical bytes divided by median ns. Both paths
use the same numerator, even when an early exit skips input. Use 4N for
reductions, search and map-reduce, 8N for prefix, reconcile and double
XOR, and 12N for SAXPY, blend and the three-pass pipeline. This counts
the mathematical inputs and final writes once, excluding dead reads,
intermediate passes and temporaries. A high early-exit rate measures
avoided work. No hardware memory traffic counters are used.
