# Autotuning against native Rust

**No policy beat the native loop across all sizes.** The best opportunity for a checked assembly routine on this host was a misaligned pair of 1,024-element arrays. Both pointers were four bytes past a 64-byte boundary. The version that aligns the destination before the wide loop reached **1.43×** with dispatch included and won 12 of 12 paired batches. At length one, that same dispatch policy chose the Rust fallback and achieved only 0.59–0.63× across the four layouts.

The test used an AMD EPYC 9V74 on Linux x86-64, pinned to logical CPU 2, rustc 1.100.1 and LLVM 23.1.5. Both sides used release builds with `-C target-cpu=native -C opt-level=3`. The reference is a no-inline wrapping Rust loop over equal-length slices. The tests model repeated calls through opaque function pointers. They do not measure an inlined caller, an arbitrary mix of sizes or a different CPU.

## Holdout results

Each row includes all requested keys, including zero-length controls. A win requires a non-reference choice, a median of at least 1.10× and at least 10 of 12 faster batches. **Selected** resolves the function before timing. **Dispatch** pays for the lookup on every call. The two modes can choose different functions or fall back independently.

| Search | Mode | Cases | Wins | Unconfirmed | Rust fallback |
|---|---|---:|---:|---:|---:|
| [Rattle](checked/summary.csv) | Selected | 68 | 3 | 5 | 60 |
| Rattle | Dispatch | 68 | 7 | 4 | 57 |
| [Rattle + experimental Rust](experimental/summary.csv) | Selected | 68 | 20 | 1 | 47 |
| Rattle + experimental Rust | Dispatch | 68 | 17 | 3 | 48 |
| [Every length 0–128, both families](dense/summary.csv) | Selected | 258 | 141 | 7 | 110 |
| Every length 0–128, both families | Dispatch | 258 | 105 | 11 | 142 |

On the main sweep, excluding empty controls leaves **7 of 64** nonempty dispatch wins with Rattle alone. Adding experimental Rust gives **17 of 64**. Four of those 17 used Rattle and 13 used unproved Rust. The fastest expanded dispatch result on that sweep was 1.53× at 1,024 elements with offsets 4 and 4, using the Rust alignment implementation. The searches ran independently, so a candidate that won in one can disappear in another.

The dense sweep measured both `0:0` and `0:16` for every length from 0 through 128. Of 128 nonempty lengths, 21 won on both layouts, 63 won on one, and 44 won on neither with dispatch included. Of the 105 individual wins, 62 came from fixed-size Rust specializations and four from Rattle assembly. This many comparisons and repeated hot calls can overstate the gains in a real application. The two sweeps overlap and use different generated matches. Do not add the counts.

## Dispatch by size

Each number is the median of 12 paired ratios of native Rust time to policy time. Bold marks a holdout win. A plain value includes the measured cost of a fallback or an unconfirmed choice. Columns give the source and destination byte offsets modulo 64. The same four layouts are repeated for each search.

### Rattle only

| Elements | 0:0 | 0:16 | 4:4 | 32:48 |
|---:|---:|---:|---:|---:|
| 0 | 1.17× | 0.62× | 0.64× | 0.71× |
| 1 | 0.63× | 0.59× | 0.60× | 0.59× |
| 7 | 1.11× | 1.15× | 1.06× | 0.79× |
| 8 | 1.03× | 1.02× | 1.02× | 1.03× |
| 9 | 1.07× | 1.10× | 1.07× | 1.00× |
| 11 | 1.07× | 1.07× | 1.08× | 1.00× |
| 31 | 1.04× | 1.05× | 0.97× | 0.93× |
| 32 | 0.96× | 0.94× | 0.96× | 1.00× |
| 33 | 0.94× | 0.83× | 0.86× | 0.82× |
| 64 | 0.89× | 0.99× | 1.04× | 1.07× |
| 257 | 1.01× | 1.06× | 0.98× | 1.00× |
| 1,024 | 1.00× | 0.97× | **1.43×** | 0.99× |
| 8,192 | 1.00× | **1.16×** | **1.17×** | **1.14×** |
| 65,536 | 0.99× | 1.02× | 0.99× | **1.15×** |
| 262,144 | 0.98× | 0.86× | 1.07× | 0.97× |
| 1,048,576 | 0.99× | 1.02× | **1.21×** | 1.00× |
| 8,388,608 | **1.13×** | 0.92× | 1.04× | 0.96× |

### Rattle and experimental Rust

| Elements | 0:0 | 0:16 | 4:4 | 32:48 |
|---:|---:|---:|---:|---:|
| 0 | 0.56× | 0.52× | 0.95× | 0.66× |
| 1 | 0.67× | 0.68× | 0.65× | 0.66× |
| 7 | 0.73× | **1.43×** | **1.31×** | **1.33×** |
| 8 | 0.99× | 1.02× | 0.91× | 1.02× |
| 9 | 0.87× | 0.92× | 0.92× | 0.83× |
| 11 | 1.08× | 1.07× | **1.26×** | **1.33×** |
| 31 | **1.19×** | **1.29×** | **1.32×** | 0.81× |
| 32 | 0.72× | 0.66× | 0.61× | 0.58× |
| 33 | 0.66× | 0.55× | 0.54× | 0.61× |
| 64 | 0.54× | **1.43×** | **1.41×** | 0.98× |
| 257 | 0.99× | 0.97× | 0.98× | 0.99× |
| 1,024 | 1.01× | 0.95× | **1.53×** | **1.14×** |
| 8,192 | 1.00× | **1.12×** | **1.17×** | 1.01× |
| 65,536 | 1.00× | 0.97× | **1.15×** | **1.12×** |
| 262,144 | 1.00× | 0.99× | **1.16×** | 1.01× |
| 1,048,576 | 0.99× | 1.02× | 0.99× | 1.01× |
| 8,388,608 | 1.03× | 1.03× | 1.02× | 1.00× |

## Verification and reproduction

The archived [base search](checked/), [expanded search](experimental/) and [dense search](dense/) each include the four raw measurement files, policy, summary, run metadata, per-symbol verification reports and final checker messages. Each final benchmark executable contained five pinned assembly routines. Both checkers passed on all five in each executable. The Rust wrapper, dispatch and experimental choices remain outside the theorem. The archived [example application reports](application/) also cover all four assembly bodies selected by the Rattle-only policy in the [tuned example](../../examples/tuned.rs). They were generated with native release flags. Executable files are omitted.

The Rust differential test ran 138,240 length/offset/scale cases per implementation against a separate widened arithmetic oracle. The guard-page suite ran 324 placements per assembly or intrinsic wrapper, with a read-only source. Both passed. Changing the linked bytes in memory was rejected, as was an altered encoding fed directly to the proof checker.

From the repository root, build the [checkers](../../README.md#replay-the-proof) and set `upstream` accordingly. Substitute an allowed CPU for 2. Every strict command below returned exit code 2 because it failed the all-cases performance goal. Exit 1 indicates an error. Each run needs a fresh directory.

```sh
taskset -c 2 cargo simd-optimize --rattle "$upstream" --keep-elf --require-all --out target/checked
taskset -c 2 cargo simd-optimize --rattle "$upstream" --keep-elf --require-all --experimental --out target/experimental
taskset -c 2 cargo simd-optimize --rattle "$upstream" --keep-elf --require-all --experimental --sizes 0..128 --layouts 0:0,0:16 --out target/dense
```

To recompute the archived decisions from the raw timings and then check the example application, use

```sh
for trial in checked experimental dense; do
    python3 tools/audit.py "results/optimizer/$trial"
done
RUSTFLAGS="-C target-cpu=native -C opt-level=3" cargo run --locked --release --example tuned
python3 tools/audit.py results/optimizer/checked --elf target/release/examples/tuned --rattle "$upstream"
```

A fresh build can change executable digests and a new timing run can change the choices. The per-symbol assembly digests must still match. See the [selection criteria](../../SPEC.md#decision-process) for details.
