# Pare on unmodified Rust projects

The [measured run](snapshot/RESULTS.md) failed the regression gate on four tiny bstr cases. All six large ASCII cases improved. PNG, bio and Candle have upstream baselines only in this checkout.

## Use the wrapper

Build from Pare with a Linux x86-64 GNU toolchain, Python 3.10+ and binutils on PATH. No added Cargo or Python packages are required.

```sh
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
cargo build --locked --release --bin pare-rustc
export PARE_ENABLE=1 RUSTC_WRAPPER="$PWD/target/release/pare-rustc"
export CARGO_TARGET_DIR="$PWD/target/pare-consumer"
cd /path/to/project
cargo test --release
cargo bench
```

Alternatively run `python3 /path/to/pare/tools/pare_cargo_wrap.py test --release` or substitute `bench`. The launcher builds the wrapper and defaults to `target/pare-build`. Set an absolute `CARGO_TARGET_DIR` outside the project for fully isolated build products. Cargo does not fingerprint changes to a wrapper or its plan. Use a fresh target directory when switching configurations. An already cached dependency can lack its discovery sidecar.

* The Rust front end uses `exec` for probes, build scripts, macros, non-linking builds, other targets and unrelated crates. `PARE_CRATES` is an optional comma-separated allowlist of rustc crate names, including the library and its consumers. When unset, discovery looks at known libraries and their final consumers, including harness-free benches. An explicit `PARE_PLAN` selects named consumers. Set `PARE_ROOT` if the Pare source tree moved.
* The generator asks rustc for LLVM IR alongside the release library. It checks the target triple, pinned upstream source hashes, symbol, external linkage and lowered signature, then writes `lib<crate>-<hash>.pare.json` next to the rlib. The pins and adapter table are the reviewed semantic boundary. An arbitrary Cargo project can pass through. Only recognized versions and APIs can be accelerated. There is no separate `pare-ir` executable in this base revision.
* `PARE_PLAN` can point to a trusted `pare.wrap.v1` JSON plan like `target/ood/bstr/run-default/pare_plan.json`. It carries `crates`, `rlib_sha256` (or `rlibs` keyed by library name) and `entries`. Each entry has an exact v0 `symbol`, an allowlisted `adapter`, a byte `threshold` and a `certificates` map of key to machine-byte SHA-256. Missing or stale explicit bindings fail. Avoid LTO, stripped executables, custom linker flavors and non-GNU cross targets.
* The generator verifies the store count, empty axioms, checker and bridge digest formats, and every machine-byte digest. It emits naked leaves and ABI adapters, caches objects by compiler, flags, code and dependencies, and checks cached file contents. `PARE_CACHE` selects the cache. Use a trusted local cache and certificate store. This verifies byte identity against the store. It does not rerun proof checkers or prove the Rust adapters.
* The linker gets a plain object and one `-Wl,--wrap=...` per entry. The post-link check extracts each named, hidden leaf from its executable ELF mapping using `tools/kernel.py`. Failed checks remove the rejected output. The per-binary `.pare-lock.json` records hashes, links retained by the linker, timings and the integration method. Automatic plans list garbage-collected wrappers as `unreached`. Explicit plans require every selected wrapper to survive. Presence alone cannot establish execution frequency.
* Rustdoc runs its own rustc. The suite adds nightly `-Zunstable-options --test-builder-wrapper=...` for bstr doctests. Its local unit harness has no external self-call to redirect. The upstream Criterion executable and separate consumers are checked independently.
* For an internal, slice-specialized bio caller only, `PARE_SHADOW=1` opts into the reviewed `shadow_overlay` plan when `lut:iupac_revcomp_u8` is available. The plan pins the caller source, caller IR, exact call count and certificate. Only a single crate root containing fully qualified slice calls and adjacent module files is supported. A temporary root under `$CARGO_TARGET_DIR/pare-shadow` redirects those calls, with allocation and short-input behavior retained. No upstream file is written. The full-IUPAC certificate was unavailable for this run. The narrower DNA certificate is ineligible.

## Reproduce the suite

Set `PARE_TARGETS` to a directory containing the six clean checkouts listed in [evidence.json](snapshot/evidence.json). The default is the Pare worktree's sibling `targets` directory. Use the recorded revisions and existing Cargo.lock files. The harness uses `--locked`. It requires Linux `taskset` and defaults to CPU 0, overridable with `BENCH_CPU` or `--cpu`.

```sh
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
cd benchmarks/ood_real_projects
python3 run_ood.py --rounds 20
python3 check_abi.py
python3 overhead.py
python3 audit_ood.py
```

Select any subset by name, for example `python3 run_ood.py bstr --rounds 20` and `python3 audit_ood.py bstr`. The command `python3 export_snapshot.py` writes the portable tables from local evidence after a full run and overhead measurement. It retains failing rows. The audit exits nonzero on a dirty checkout, missing gate, wrong ELF, mismatched output or any paired median below 0.97×. `--require-paired` also fails baseline-only projects. The local snapshot's expected audit exit code is 1.

1. Compile upstream with `cargo test --release --locked` under the wrapper. Cargo runs binaries and doctests via a fixture runner in a separate working directory, because several tests write relative paths. All enabled tests must pass. Upstream ignores are counted separately.
2. Build once per feature set with `cargo rustc --release --lib` and `-C opt-level=3 -C target-cpu=native`. Link both consumers to exactly the same rlib. The only change for B is the wrapper. Benchmarks use the upstream APIs from small external Rust drivers. Neither source nor manifests in the checkouts are edited.
3. Calibrate bstr on separate synthetic lengths with eight balanced pairs. Select the first size at or above 256 bytes with at least 1.03× median gain through all larger probes, pooling the two validation methods by median. If no size qualifies, disable that leaf path. The ordinary Cargo wrapper defaults to 256 bytes. Calibration never drops rows from the measured corpora.
4. Warm each process, then time 15–20 rounds in alternating AB/BA order. Each case also calibrates a batch to roughly 8 ms after at least 200 µs of warmup. Inputs, allocations for setup, output hashing, and printing stay outside the timer. Allocations made by the API itself remain timed. Each case hashes a complete representative result with Rust's fixed `DefaultHasher` on this toolchain. The audit checks sizes and hashes across every sample. The output hash is a differential test, separate from the SHA-256 certificate checks.
5. The table reports medians, inclusive IQR widths, minima and maxima for each leg and for paired A/B ratios. Win rate counts strictly faster B samples. CPU affinity does not fix clocks or isolate a virtual CPU from host scheduling. Tiny absolute deltas are especially sensitive to layout and scheduling.

## Workloads and limits

* **bstr** uses `ByteSlice::is_ascii` explicitly. The inherent `[u8]::is_ascii` in the upstream benchmark bypasses that trait. The bstr bench IR still contains an ASCII call from UTF-8 processing. The library inlines its scan inside `utf8::validate`, so both string methods need a separate Rust return adapter. A complete ASCII scan can return `Ok(())`. Every mixed input goes back to the original validator with its entire slice. Empty inputs and a high first byte can settle the ASCII query immediately. Other short inputs tail-jump to the original. Above the cutoff, the adapter uses overlapping in-bounds 128-byte windows of the same certified leaf, aligning the bulk for inputs of at least 2 KiB. This avoids a scalar remainder of up to 127 bytes. Error offsets and lossy text are tested on unaligned invalid inputs.
* **PNG** uses the upstream `benchmarks` API feature alone, with `unstable`, and with `zlib-rs`. The default feature set also runs the full test gate. Each configuration includes four filters × six pixel widths on seeded 4,096-pixel rows plus all 15 upstream PNG files with EXPAND and next_frame. Only the public benchmark boundary is eligible for wrapping. Private decoder calls stay local. Future certificates must support in-place `(*mut u8, usize)`. Sub requires tag 1, a certified stride and a complete row. All other cases fall back.
* **Rust-bio** reads the two 5,000-base literals directly from `benches/distance.rs`. It uses the first 25 million bases of each of chr3L and chr3R from the [UCSC dm6 soft-masked FASTA](https://hgdownload.soe.ucsc.edu/goldenPath/dm6/bigZips/), downloaded once with pinned SHA-256. Parsing occurs before timing. The runner covers identical and different strings, scalar and runtime-dispatched Hamming, and case-preserving reverse complement. It also checks the mixed-case IUPAC mapping. The optional `generic-simd` build on the locked bytecount 0.6.9 fails with E0599 on `Mask::to_int`. The default and `runtime-dispatch-simd` builds pass. Future Hamming leaves must take two pointers and a length and return usize or u64.
* **Candle** uses `VecOps` with f32, f16 and bf16 at the four upstream sizes, then `BlockQ8_0::vec_dot` with the same inputs quantized before timing. The runner requires AVX2 and FMA. The f16 output can overflow at the upstream scales. Comparison uses the returned bits. The Q8 adapter would need to preserve scales, packing and reduction order. A plain byte dot product would change the computation.
* `check_abi.py` is an untimed routing test. Counted scalar test doubles exercise PNG Sub arms, unsupported arms, short rows, both Hamming symbols and the original unequal-length panic. They cannot produce audited benchmark results.
