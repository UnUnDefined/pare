# Pare

Pare is an experimental optimizer for selected Rust loops on x86-64 Linux. It recognizes a supported computation in ordinary Rust and emits a standalone Rust module that can call a machine routine checked with [Rattle and AnTT](https://github.com/anthropics/rattle). You can inspect the module and decide whether to use it. The original source stays unchanged.

For example, [this two-pass function](benchmarks/official_tsvc/kernels.rs) called `s_fusion_map_reduce` builds a temporary array and then adds up its values subject to a cap. Pare matches it to a routine that processes 32 elements at a time without allocating that array. Once the sum reaches the cap, further unsigned inputs cannot change the answer. [Read the specification](proof/synthesis/Fusion.antt) or [inspect the generator](tools/pare_fusion_rattle.py).

## Benchmarks

Pare indexed **3,413,614 delimiters in 3.41 ms**, **3.97×** as fast as `memchr2_iter`. On 10 million weather rows, Pare finished the full station report in **57.73 ms**, **1.53×** as fast as streaming `memchr` using the same optimized parser and table.

| Workload | Rust¹ | Library² | Pare | vs library |
|---|---:|---:|---:|---:|
| [All offsets · 32 MiB](benchmarks/byte_search) | 26.16 ms | 13.50 ms | **3.41 ms** | **3.97×** |
| [Weather · 10M rows](benchmarks/weather_check) | 163.02 ms | 88.36 ms | **57.73 ms** | **1.53×** |
| [JSON · 421,235 rows](benchmarks/real_crates_shootout/JSON_LINES.md) | 17.50 ms | 9.97 ms | 9.75 ms | 1.02× |
| [First match · 4 MiB](benchmarks/byte_search) | 743.10 µs | **62.14 µs** | 63.16 µs | 0.98× |

¹ Rust compiles the same indexing or search loop with native CPU optimizations. ² Library uses `memchr` 2.8.4, streaming matches directly in the two applications. The last two comparisons show no clear Pare advantage.

**What changed in the compiler?** Pare now combines two 32-byte match masks for large buffers. That alone cut indexing from 4.39 to 3.41 ms and weather aggregation from 63.31 to 57.73 ms with the faster application code held fixed. Three-key searches can skip a redundant fourth comparison.

**What changed by hand?** The weather table and temperature parser were redesigned. The JSON reader uses a schema-specific parser with `serde_json` fallback. It took 9.75 ms versus 28.11 ms for the same Pare indexer with `serde_json` on every line. Only one row needed the fallback. These application changes are outside Pare's automatic optimizations and proofs.

Single-threaded medians on an i9-14900K under WSL, CPU 14, generated inputs in memory. Ratios use unrounded times. [Two](benchmarks/byte_search/samples-1.csv) [20-round runs](benchmarks/byte_search/samples-2.csv) are pooled for byte operations. [Weather](benchmarks/weather_check/twelve-way.tsv) and [JSON](benchmarks/real_crates_shootout/json-lines.csv) each use 24 rounds. Timings exclude compilation, proof replay and file I/O. [Earlier library comparisons](benchmarks/real_crates_shootout/initial_results.md) remain available.

### Automatic loop discovery

The experimental `cargo pare discover` command found ways to combine inputs in loops that the cached matcher skipped. Three selected examples ran about as fast as hand-optimized Rust. Each test forced a full scan of 65,539 unsigned integers.

| Loop | Original Rust | Hand-optimized Rust | Pare | Speedup over original |
|---|---:|---:|---:|---:|
| Deduct charges down to a reserve | 13.71–20.99 µs | 2.90–2.98 µs | 2.92–2.95 µs | 4.65–7.20× |
| Subtract requests from inventory | 11.49–11.50 µs | 2.89–3.00 µs | 2.91–3.06 µs | 3.75–3.94× |
| Keep required flags set | 12.93–12.97 µs | 1.97–1.98 µs | 1.90–1.91 µs | 6.80–6.82× |

Ranges span the medians of five runs with 30 rounds each. The balance example was developed with the optimizer. Two of nine separately written test functions consistently passed selection. These are synthetic loops on the same i9-14900K. [Inspect the methods, unsuccessful cases and raw timings](benchmarks/fold_discovery/README.md).

## Try Pare

Run these commands in the repository root on x86-64 Linux with recent Rust and Cargo. The cached path uses the [bundled store](certs/pare_certs.json) of 43 routines. It needs no solver or separate Rattle installation.

```sh
cargo build --locked --release --bin pare-fast --bin cargo-pare
./target/release/pare-fast --verify-all
out=$(mktemp -d)
./target/release/pare-fast benchmarks/official_tsvc/kernels.rs --out "$out"
cat "$out/pare.lock.json"
cat "$out/s_fusion_map_reduce.rs"
```

On the supplied fixture, expect 10 matches across 12 functions. The other two functions are unclassified. The miss count covers recognized keys missing from the store, so zero misses can coexist with skipped functions. For more examples see the [showcase](examples/pare_showcase/src/lib.rs).

### Discover a new rewrite

Start with [two loops](examples/fold_discovery/balance.rs) that differ only in how they handle subtraction underflow. On the saturating version, Pare can combine charges with saturating addition and stop at the reserve. The wrapping version stays native because underflow can raise the balance again.

Use trusted standalone Rust files. This opt-in command compiles and runs the accepted functions. It needs Python 3.10+ with Z3 and a recent Rust toolchain on Linux.

```sh
python3 -m venv .deps/folds
.deps/folds/bin/python -m pip install z3-solver==4.16.0.0
export PARE_PYTHON="$PWD/.deps/folds/bin/python"
out=$(mktemp -d)
cargo pare discover examples/fold_discovery/balance.rs --measure --out "$out/run"
cat "$out/run/selected/remaining.rs"
```

Inspect `discovery.json` for the laws, counterexamples, rejected inputs and timing decisions. Without `--measure`, new candidates are tested and the original implementation stays selected. [Learn how selection and plan reuse work](benchmarks/fold_discovery/README.md#how-selection-works).

### Scan optimized LLVM IR

Use the dependency-free scanner on textual IR, or use the Python and Z3 setup above to search for fold laws.

```sh
cargo build --locked --release --bin pare-ir
target/release/pare-ir input.ll --json --out target/loops.json
target/release/pare-ir input.ll --only-actionable
cargo pare scan input.ll  # or a directory of .ll files
cargo pare scan path/to/trusted-project --out target/ood_discovery.json
```

The [scanner](src/bin/pare-ir.rs) counts natural loops, including nested loops. It recognizes innermost loop patterns from SSA. Each finding names a function and header, so unrolled bodies and cleanup loops can have separate entries. Width is inferred from IR types and intrinsics. The cost gate skips wide loops and likely remainders that resume from a wide loop. An accumulated overflow flag is reported separately from an immediate overflow exit.

The [driver](tools/pare_ood_discover.py) builds a copy of a Cargo workspace in a temporary directory. Use trusted projects because Cargo runs build scripts and macros. Projects that require files outside the workspace may need pre-emitted IR. The default report is `ood_discovery.json`. Each fold's `law_id` references one set of solver queries in `laws`. A `pre_map` expression transforms each item before merging. Completed searches are cached in `target/pare-fold-cache.json`.

An actionable finding is a candidate for measurement. A recommended certificate names the operation to check or synthesize. Neither implies certificate availability, safe substitution, FP reassociation, or a speedup. Solver evidence covers the extracted bit-vector step only. Run `python3 tools/test_pare_ir.py` for generated controls and set `PARE_IR_HARVEST` to the LLVM 23 fixture directory to include the cold scans.

### Rewrite guarded loop regions

[LLVM integration](docs/llvm-rewrite.md) describes how to use `PARE_MODE=ir` to replace matched loops inside private and public functions, recompile the affected codegen units with rustc’s LLVM and audit the linked leaves.

## What the checks establish

- **During synthesis**, the project builds routines against formal specifications, checks the proof with AnTT and its core checker, and compares the assembled bytes with the linked symbol in a test executable. See the [pinned checker setup](#replay-the-proof). To replay the example after setup, install `z3-solver==4.16.0.0` in your Python environment and run `python3 tools/pare_fusion_rattle.py fused_scaled_clamped_sum --rattle "$upstream"`.
- **During a cached build**, `pare-fast` checks lengths and SHA-256 digests and emits Rust with a target-specific assembly routine and a fallback. `--verify-all` checks stored bytes. It does not replay the proofs or authenticate the store. Only use trusted certificate files.
- **At integration**, the source matcher and generated wrapper remain trusted. Proofs for individual routines do not cover arbitrary Rust source, the whole compiler or your application. The matcher can accept incorrect substitutions. Known examples include a loop that increments its index twice and a zipped map that permits unequal lengths. Review the generated code and compare results against your original function before use.

## Measurements and scope

[Benchmark notes](docs/pare-real-world-verdict.md) cover comparisons with optimized Rust libraries, the stories15M model and limitations of the weather benchmark. The experiments include regressions. Timings for cached module generation exclude the Rust build and link.

The [fast path](src/bin/pare-fast.rs) selects from the existing store. The [discovery path](tools/pare_folds.py) searches a bounded set of algebraic laws for single-state unsigned reductions. Z3 checks those laws, and differential tests check the generated Rust. Only the reused machine routines have AnTT proofs.

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the Apache 2.0 license and upstream attribution. Pare is unaffiliated with Anthropic.

## SIMD tools

Discover Rust loops, generate SIMD implementations for elementwise `u32` transforms and measure them against Rust optimized for the same CPU. The tool emits standalone Rust modules for review. Your source stays unchanged.

[**Specialization and fusion**](results/specialized/README.md) · [Performance chart](results/specialized/comparison.html) · [Scheduled AVX2 and short arrays](results/scheduled/README.md) · [Interactive comparison](results/scheduled/comparison.html) · [Compact SIMD](results/compact/README.md) · [Original synthesis benchmark](results/synthesis/README.md) · [Specification](SPEC.md) · [Proof scope](proof/synthesis/README.md)

## Synthesize SIMD for a Rust loop

Run these commands in this repository with x86-64 Linux, AVX2, Rust 1.89+ including Cargo, a linker and Python 3.10+. The scanner's first build may fetch locked dependencies. Use a new output directory each time.

```sh
cargo simd-synthesize examples/synthesis --only blend --against-source \
    --tune --sizes 1,7,8,15,31,64,257,1024,8192 --layouts 0:0,4:4 --out target/blend
python3 tools/audit_synthesis.py target/blend
```

**Only use `--against-source` on trusted files.** It compiles and runs the original public top-level function in a standalone Rust module. `--llvm lib` separately builds the trusted project to capture compiler remarks. With neither option the tool parses the project and compiles only generated code. In that case the benchmark baseline is reconstructed Rust. Source equivalence needs review in both modes.

- Omit `--only` to try every supported loop. You can also pass a single `.rs` file, a manifest or a project directory. `discovery.json` lists unsupported sites and the reason for each rejection.
- The [six examples](examples/synthesis/src/lib.rs) include wrapping and saturating arithmetic, shifts, bitwise operations, unsigned min/max and immutable local bindings. Constant rotations and in-place updates are supported too. See the [accepted grammar](SPEC.md#automatic-simd-synthesis). The tool skips reductions, loop-carried dependencies, floating point and arbitrary function calls.
- Without `--tune`, synthesis generates and tests a fixed implementation. With `--tune`, inspect `performance.html`, `performance.svg` and `summary.csv` for held-out comparisons. `--require-all` exits 2 unless automatic dispatch wins every requested case. Even a Rust fallback can have overhead.
- `--prove` requires Z3. Install it in the Python environment used by Cargo with `python3 -m pip install z3-solver==4.16.0.0`. It checks the per-lane arithmetic and generic index bounds.
- `--rattle "$upstream"` adds assembly for supported two-slice expressions and requires both AnTT checkers for each generated body. Follow [checker setup](#replay-the-proof) first. Add `--require-rattle` to reject unsupported expressions and restrict the policy to checked assembly or Rust fallback. See the [verification limits](SPEC.md#what-remains-trusted).

### Compare verified assembly and the inline Rust path

Build the [pinned Rattle checkers](#replay-the-proof) first. This command generates compact and scheduled assembly for the same Rust loop, verifies both and measures them alongside Rust intrinsics and a hybrid implementation.

```sh
cargo simd-synthesize examples/synthesis --only scaled_add --against-source \
  --rattle "$upstream" --rattle-variant compare --tune --keep-elf \
  --sizes 1,7,8,15,16,31,64,257,1024 --layouts 0:0,4:4 --out target/compare
python3 tools/audit_synthesis.py target/compare --rattle "$upstream"
```

Open `target/compare/comparison.html` to compare the four direct calls or `performance.html` for the tuned policies.

| `--rattle-variant` | Included assembly |
|---|---|
| `original` | Original eight-word loop |
| `compact` | Unrolled main loop with four-word cleanup. Default without tuning |
| `both` | Original and compact. Default with tuning |
| `scheduled` | Interleaved AVX2 work, a shorter loop guard and paired vectors for medium lengths |
| `compare` | Compact and scheduled |

Whenever scheduled assembly is generated, the module also exposes `apply_hybrid` with the same arguments as `apply`. For 0–15 words it checks equal lengths and runs a fixed-length safe Rust loop inline. For 16 or more it enters the scheduled body on supported CPUs and falls back to Rust elsewhere. The Rust path is tested separately and lies outside the AnTT theorem. The tuner can choose this hybrid unless `--require-rattle` restricts training. The strict run still times it as a control. Untuned `apply` uses the newest requested assembly form when available.

See the [proof strategy](proof/synthesis/README.md), [benchmark methods](results/scheduled/README.md) and [earlier instruction comparison](docs/compact-analysis.md).

### Specialize for a workload

Pass `--specialize --tune` and the lengths and alignments you actually use. This adds a direct `apply_specialized` entry point, a candidate for combining a Rust alignment prefix with scheduled assembly, and a cheaper per-length dispatch policy for short calls. The direct specialization uses Rust and intrinsics. The independently tuned `apply` can still choose other kernels or fall back. Application source and default builds stay unchanged.

```sh
cargo simd-synthesize examples/synthesis --only mix --against-source --prove \
  --tune --specialize --sizes 1..65,127,128,129,257,512,1024 \
  --layouts 0:0,4:4 --out target/special
python3 tools/audit_synthesis.py target/special --prove
```

### Combine four calls

If four updates read the same immutable source and the intermediate destination is unobserved, generate `apply_four(dst, src, [a, b, c, d])`. This requires a trusted standalone source file, a full original-source timing run with scheduled Rattle and the pinned checkers. For example, use the [benchmark commands](results/specialized/README.md#reproduce) or a single supported function.

```sh
cargo simd-synthesize examples/synthesis --only scaled_add --against-source --prove \
  --rattle "$upstream" --rattle-variant scheduled --specialize --tune \
  --sizes 1,7,8,15,31,64,257,1024 --layouts 0:0,4:4 --out target/single
python3 tools/fuse.py target/single target/four --measure --rattle "$upstream" \
  --source examples/synthesis/src/lib.rs
python3 tools/fuse.py target/single target/four --prove
python3 tools/update_chart.py target/single target/four
```

Review `target/four/kernel-01/generated.rs` and `target/single/comparison.html`. Use the four-update module on its own. Including both versions of the same assembly symbol in one executable can cause a duplicate definition. The tool tries to prove a way to combine the parameters, then generates a single pass. `--factor` also tests an algebraic shortcut for eligible shift recurrences. Rust fusion and glue code remain outside the assembly proof. See [contracts and verification](SPEC.md#four-update-fusion).

### Call a generated module

Copy `target/blend/kernel-01/generated.rs` into your application's `src` directory after reviewing the source contract and timings. `apply` preserves the original parameter order. For repeated calls the tuner separately measures which kernels win when the lookup cost is paid once. Use `select` with the destination buffer first and the source buffer second, omitting the source for in-place transforms.

```rust
mod generated;

fn blend_repeatedly(dst: &mut [u32], src: &[u32], masks: &[u32]) {
    let blend = generated::select(dst, src);
    for &mask in masks {
        blend(dst, src, mask);
    }
}
```

Check the actual application on its deployment CPU. A cached choice remains safe with other valid slices, but its timings apply only to the tested length and alignment. If your application uses generated Rattle assembly, check its unstripped ELF against the matching kernel with `python3 tools/audit_synthesis.py target/my-run --kernel kernel-01 --elf "$app" --rattle "$upstream"`. The default checks all generated variants. If the linker removed an unused body, specify the retained symbol with `--variant rattle_scheduled`, `--variant rattle_compact` or `--variant rattle`.

## Use the built-in scaled addition

The library also works without the synthesizer. With `add_scaled` imported, you can call it directly.

```rust
let mut dst = [1, u32::MAX];
add_scaled(&mut dst, &[3, 1], 2);
assert_eq!(dst, [7, 1]); // dst[i] += 2 * src[i], wrapping at 32 bits
```

`cargo simd-optimize` benchmarks five Rattle implementations against an ordinary Rust loop compiled with `-C target-cpu=native -C opt-level=3`. It generates a Rust module that picks an implementation by length and alignment. Unknown or rejected cases fall back to the Rust loop. You opt into using that module. The tuner leaves your source and the library's default function unchanged.

**No universal speedup.** Some sizes and alignments got faster on the test machine. Others lost speed, including cases where a dispatch decision took longer than the work it saved. The native compiler already vectorized this loop. See the [full results](results/optimizer/README.md), [spec](SPEC.md), [assembly variants](proof/variants/README.md) and [original single-kernel experiment](results/README.md).

## Discover loops in a Rust project

From this checkout, pass a directory, a `Cargo.toml` or a single `.rs` file. The default scan parses Rust syntax without running Cargo in the scanned project. The first use builds the [separate parser](tools/discover/Cargo.toml) and may fetch its locked dependencies from crates.io. Rust, a linker and Python 3.10+ are required. Scanning works without AVX2 or Rattle.

```sh
cargo simd-discover /path/to/project
cargo simd-discover examples/discovery --json
cargo simd-optimize --discover examples/discovery --out target/scan
```

The two command forms use the same scanner. It lists source locations, containing functions, nesting, arithmetic, indexing, control flow and other features. It includes explicit `for`, `while`, `while let` and `loop` expressions, plus likely iterator consumers such as `fold`, `for_each`, `sum` and `collect`. It does not expand macros or resolve types. It includes inactive `cfg` branches. Use `--limit 0` for all text rows or `--json` for every entry, diagnostic and file error. `--out` writes `discovery.json` in a new directory.

### Find LLVM misses

**Only use `--llvm` with trusted projects.** This option builds a release target with native CPU flags and vectorization remarks. Cargo can execute build scripts and procedural macros. For a workspace, add `--package NAME`. Targets are `lib`, `bin:NAME` or `example:NAME`. To analyze existing diagnostics without building the project, use `--remarks FILE`.

```sh
cargo simd-discover examples/discovery --llvm lib
cargo simd-discover /path/to/project --remarks /path/to/remarks.log
```

The [demo](examples/discovery/src/lib.rs) has five sites. On the test machine LLVM vectorized `checksum` and reported a missed loop in `lookup`. The scanner left three sites unknown. Some diagnostics point into the standard library. A missing remark gives no evidence either way, and a missed vectorization can have a good reason.

### Tune built-in scaled additions

```sh
cargo simd-discover examples/discovery --llvm lib --tune --sizes 1..32,64,1024 --out target/demo
python3 tools/audit.py target/demo/tuning
```

This command finds the wrapping operation in `accumulate` and leaves the saturating version alone. It benchmarks the built-in `add_scaled` implementations once for all matches. The report suggests a call with the original argument names. Check the contract, inspect `tuning/summary.csv`, and benchmark the application before using `tuning/policy.rs`. The scanner never edits the project or executes extracted loop bodies. Matching syntax does not prove source equivalence. All other loops remain visible for profiling. See the [discovery rules](SPEC.md#source-discovery) and [test results](results/discovery.md).

## Benchmark the built-in operation

Use Linux x86-64 with AVX2, Rust 1.89 or newer, a C linker and Python 3.10+. These commands run at the repository root. The core library and tuner have no external Cargo dependencies. The Cargo aliases live in this checkout.

```sh
cargo simd-optimize --quick --sizes 0..32,64,257 --layouts 0:0,4:4
cargo simd-optimize --keep-elf --out target/my-run
python3 tools/audit.py target/my-run
```

Use a new output directory each time. For proper timing, leave off `--quick`, avoid competing work and optionally pin to an allowed CPU with `taskset -c N`. The default sweep covers 17 lengths up to 8,388,608 elements and four layouts. Each `source:destination` pair specifies byte offsets modulo 64. `--sizes` takes individual counts or inclusive ranges with up to 4,096 total length/layout combinations. Add any of the following options.

| Option | Effect |
|---|---|
| `--rattle PATH` | Require both AnTT checkers to verify all five linked assembly routines in the final timing executable. Without this flag the run checks pinned bytes only. |
| `--experimental` | Also try Rust AVX2 intrinsics, AVX-512F masks when supported and fixed-size Rust for lengths 1–128. These alternatives have no Rattle proof. |
| `--require-all` | Exit 2 unless both modes beat native Rust by the required margin on every requested case. A zero-length control always fails this strict goal. |
| `--keep-elf` | Save the unstripped native timing executable as `bridge-trial` for inspection. Run it only on a compatible CPU. |

### Read the output

Check `summary.csv` before using `policy.rs`. A win requires a median speedup of at least 1.10× and at least 10 wins in 12 paired batches on fresh data. The holdout measures the frozen module. An **unconfirmed** choice passed both earlier validation rounds but missed that target in the holdout. It stays in the measured module so the result is reproducible. A **fallback** also has measured timing, and may pay dispatch overhead. No fallback counts as a win. The strict gate leaves all evidence available on failure.

The four timing CSVs contain whole-batch nanoseconds and repetition counts. `run.json` records the compiler, CPU, flags, ELF and policy digests. `tools/audit.py` reconstructs the decisions and summary from those CSVs, checks the report hashes for consistency and compares the saved executable if present. It assumes trusted files. Rerun the checkers to establish a fresh proof result.

### Use the generated module

From your application, run `cargo add --path /path/to/pare` with the path to this checkout. Keep the default dependency name so the generated imports resolve. Review the results and copy the chosen `policy.rs` into your application's `src/` directory. Pick one calling pattern.

```rust
mod policy;

fn update_once(dst: &mut [u32], src: &[u32], k: u32) {
    policy::add_scaled(dst, src, k); // "dispatch" includes lookup on every call
}

fn update_many(dst: &mut [u32], src: &[u32], scales: &[u32]) {
    let update = policy::select(dst, src); // "selected" times calls after lookup
    for &k in scales {
        update(dst, src, k);
    }
}
```

Every choice checks lengths before writing. Reusing a function pointer on another shape remains safe but loses the basis for the performance prediction. Retune for a different host or workload. Benchmark your real application with its own inlining, cache state and mix of shapes.

## Replay the proof

Use a trusted upstream checkout with symlinks intact. The initial build requires rustup, network access and a C compiler. The pinned upstream nightly lives in `antt/rust-toolchain.toml`. Only AnTT and its second checker are built.

```sh
upstream="$PWD/.deps/rattle"
git clone --filter=blob:none --sparse https://github.com/anthropics/rattle.git "$upstream"
git -C "$upstream" checkout --detach 3237c1496bb7566637d2bacf51c67d8c984d4e56
git -C "$upstream" sparse-checkout set antt rattle/logic rattle/antt \
    rattle/third_party/lean4 rattle/tests/programs/assembly
tools/build-checkers.sh "$upstream"
tools/check.sh "$upstream"
cargo simd-optimize --rattle "$upstream" --keep-elf --out target/checked
```

To check a **different executable** built with that policy, retain its ELF symbol table and point the auditor at the final application binary. Set `--mode selected` or `--mode dispatch` if only one path is used. The default requires the union of both sets of assembly symbols.

```sh
python3 tools/audit.py target/checked --elf "$app" --rattle "$upstream"
```

For a complete example using the archived Rattle-only module, run

```sh
cargo run --locked --release --example tuned
python3 tools/audit.py results/optimizer/checked --elf target/release/examples/tuned --rattle "$upstream"
```

Missing or modified symbols fail verification. If the policy uses only Rust, there is no Rattle assembly to check. The auditor checks the required symbol bodies, without certifying control flow or that the application calls them.

[The theorem](proof/Bridge.antt) checks encoding equality, argument layout under stated assumptions and the behavior of each assembly routine in Rattle's model. The proof excludes Rust, runtime dispatch, the loader and actual x86 execution. Read the [trust boundary](SPEC.md#what-remains-trusted) and upstream [known limitations](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56#security-considerations) before drawing conclusions about safety.

## Development

Run `tools/check-synthesis.sh` for parser, solver, generated-code and audit tests. Install the Z3 package above to exercise the solver. Pass a pinned upstream path to also check the synthesized proofs and negative controls.

Run `tools/check-discovery.sh` for scanner tests, saved diagnostic formats, a live Cargo example and the optimizer handoff. Run `tools/check.sh` with Bash, rustfmt and Clippy for offline Rust tests, protected-page tests on glibc Linux, ELF mutation tests and a tuner smoke test on AVX2 machines. Providing the upstream path also regenerates all five assembly files for comparison, checks the upstream leaf and exercises a deliberately incorrect encoding. The full tuner command above checks all five proofs. Outside Linux x86-64, run `cargo test --features portable` for Rust only. `tools/measure.sh` reproduces the original single-kernel comparison with GNU binutils.

This project is independent of Anthropic. Licensed under Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
