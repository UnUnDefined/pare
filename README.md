# Pare

**Pare** is a proof-carrying optimizing compiler wrapper for Rust on x86-64 Linux. It sits transparently behind Cargo via `RUSTC_WRAPPER=pare-rustc`, discovers general loop-level and machine-code optimization opportunities in ordinary Rust without changing your source code, synthesizes hardware-accelerated kernels (`AVX2`, `GFNI`, `VPCLMULQDQ`/`PCLMULQDQ`, `ADX`/`BMI2`), verifies them with dual SMT solvers (`Bitwuzla` + `Z3`) and [Anthropic's formal x86-64 ISA specification (`x86-model/x86/antt`)](https://github.com/anthropics/rattle), and audits the exact linked machine-code bytes in the final ELF executable.

## Quick Start

```sh
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
cargo build --release --locked --bins

# Compile any Cargo project with Pare's general auto pipeline:
export RUSTC_WRAPPER="$PWD/target/release/pare-rustc"
PARE_AUTO=1 RUSTFLAGS="-C target-cpu=native" cargo build --release
```

Every build writes a `.pare-lock.json` attestation alongside each linked binary, recording the SHA-256 of the executable, every linked synthesized leaf's address/file-offset/bytes, CPU feature gates, and verification evidence. Under `PARE_STRICT=1`, any verification or ELF audit failure removes the output binary and fails the build.

---

## Benchmarks

All timings below are single-threaded medians on an **Intel Core i9-14900K** (WSL2 Linux, pinned to CPU 0, 22 interleaved rounds alternating arm order after 2 warm-ups, `rustc 1.99.0-nightly` / LLVM 23.1.0, `-C opt-level=3 -C target-cpu=native -C codegen-units=1`), comparing unmodified upstream Rust crates across three arms: stock `native`, `roundtrip` (IR roundtrip with discovery off; byte-identical to `native`), and `pare-auto` (`PARE_AUTO=1 PARE_STRICT=1`). Every workload verifies bit-exact output checksums across all three arms. Deterministic instruction counts (`callgrind Ir`) use a Valgrind-compatible profile build (`-C target-feature=-gfni,-avxvnni,-vpclmulqdq`).

Pare follows strict ML-style split discipline: all pass development and testing uses a **50-crate training split (`Train-50`)**, while **16 held-out crates (`Validation-16`)** are reserved strictly for unmodified out-of-distribution evaluation.

### Unseen Out-of-Distribution Crates (`Validation-16`)

Zero tuning, zero allowlists, zero source modifications. Across the 13 directly runnable unseen crates, **2,376 / 2,376** release-passing upstream tests match native (`0` Pare-induced failures, `0` dirty files across all 16 repos), and **11 / 13 crates (85%)** link live audited formal-x86 leaves. Warm build time across the unified 12-crate benchmark binary is `11.35 s` (`native`) → `20.54 s` (`pare-auto`, `+9.19 s` total for 20 verified ELF leaves).

| Unseen Crate | Workload (Public API) | Native → Pare-Auto (Multiplier) | IQR `[Q1, Q3]` | `callgrind Ir` Δ | Notes |
|---|---|---:|---:|---:|---|
| **`fst`** | `Set::new` + `verify()` (10k keys) | **`77.58 µs → 1.91 µs (40.53×)`** | `[39.86×, 41.14×]` | **`-83.66%`** (`6.12×`) | Symbolic GF(2) `VPCLMULQDQ` CRC32C (`0x82f63b78`) |
| **`toml`** | `from_str` (`Cargo.lock`, ~32 KiB) | **`294.55 µs → 269.32 µs (1.105×)`** | `[1.086×, 1.118×]` | `-0.48%` | CEGIS + LoopSynth byte scans |
| **`serde_json`** | `to_string` (~48 KiB JSON) | `89.64 µs → 83.49 µs (1.079×)` | `[1.072×, 1.085×]` | `+0.01%` | Flat `Ir` (code-layout effect) |
| **`libbzip2-rs`** | `BZ2_bzBuffToBuffDecompress` (64 KiB) | `460.57 µs → 436.55 µs (1.053×)` | `[1.020×, 1.076×]` | `0.00%` | Flat `Ir` (layout); `prefix_sum_u32` linked |
| **`bio-seq`** | `Seq::<Dna>::from_str` + `revcomp` (32 KiB) | `1,291.3 µs → 1,250.4 µs (1.040×)` | `[1.023×, 1.048×]` | `0.00%` | Flat `Ir` (layout) |
| **`toml`** | `from_str` (comments + literals, ~16 KiB) | `229.53 µs → 223.96 µs (1.025×)` | `[1.011×, 1.044×]` | `-2.40%` | Real `Ir` reduction via CEGIS + LoopSynth |
| **`xxhash-rust`** | `xxh3_64` (64 KiB) | `865.0 ns → 843.9 ns (1.025×)` | `[1.004×, 1.059×]` | `0.00%` | Already hand-SIMD'd control |
| **`serde_json`** | `from_str::<Value>` (~48 KiB JSON) | `152.03 µs → 150.00 µs (1.011×)` | `[0.997×, 1.036×]` | `-0.31%` | 21 leaves linked; dominated by alloc/dispatch |
| **`ruzstd`** | `StreamingDecoder` (`z000091.zst`) | `2,065.7 µs → 2,066.9 µs (1.009×)` | `[0.983×, 1.023×]` | `0.00%` | Neutral |
| **`itoa`** | `Buffer::format` (4,096 `i64`s) | `41.48 µs → 41.57 µs (1.008×)` | `[0.987×, 1.018×]` | `0.00%` | No-hit control |
| **`libbzip2-rs`** | `BZ2_bzBuffToBuffCompress` (64 KiB) | `3,529.2 µs → 3,508.2 µs (1.005×)` | `[0.995×, 1.026×]` | `-0.18%` | BWT/Huffman dominated |
| **`seq_io`** | FASTQ reader (64 KiB) | `7.01 µs → 7.09 µs (0.997×)` | `[0.978×, 1.025×]` | `+0.03%` | Already uses `memchr` |
| **`jpeg-decoder`** | `Decoder::decode` (`tower.jpg`) | `1,732.3 µs → 1,732.3 µs (0.995×)` | `[0.979×, 1.007×]` | `+0.05%` | IDCT/Huffman dominated |
| **`rkyv`** | `access` + `bytecheck` validation | `683.0 ns → 686.2 ns (0.993×)` | `[0.981×, 1.003×]` | `-0.05%` | Already uses `simdutf8` |
| **`fst`** | `SetBuilder::memory` (4k keys) | `3,176.7 µs → 3,240.3 µs (0.975×)` | `[0.960×, 0.995×]` | `+1.39%` | Short-key length-guard overhead |
| **`rust-url`** | `Url::parse` (256 URLs) | `95.65 µs → 101.33 µs (0.946×)` | `[0.932×, 0.970×]` | `+1.72%` | Short-component guard overhead (regression) |

### Development Split (`Train-50` + Unmodified Crates.io Dependencies)

Across the 10-crate Train MathSynth/Auto sweep, **1,183 / 1,183** upstream tests and **87 / 87** ELF audits pass (`0` dirty checkouts). Warm build across the 12-crate unified workspace is `62.94 s` (`native`) → `79.83 s` (`pare-auto`, `+16.89 s` total for 23 verified leaves).

| Crate | Workload (Public API) | Native → Pare-Auto (Multiplier) | `callgrind Ir` Δ | Notes |
|---|---|---:|---:|---|
| **`ogg` 0.5.1** | 64 KiB packet read (dep of `claxon`) | **`134.58 µs → 5.46 µs (24.53×)`** | **`-61.79%`** (`2.62×`) | Symbolic GF(2) `VPCLMULQDQ` normal-order `0x04c11db7` CRC32 |
| **`rust-bio`** | GFF3 serialization (4,096 B fields) | **`7,172 ns → 3,140 ns (2.33×)`** | **`-63.58%`** (`2.75×`) | SIMD nibble-LUT scan |
| **`http`** | `HeaderName` parse (92 B) | **`78.3 ns → 42.0 ns (1.92×)`** | **`-39.19%`** (`1.64×`) | CEGIS AVX2 byte scan (`1024 B`: `472.3 ns → 54.2 ns`, `8.62×`) |
| **`num-bigint`** | `BigUint::sub` (16,384 bits) | **`145.8 ns → 87.0 ns (1.67×)`** | `+18.66%` | `sbb` + `dec` borrow chain (higher IPC; `4096b`: `37.8 ns → 28.5 ns`, `1.34×`) |
| **`num-bigint`** | `BigUint::mul` (4,096 bits) | **`2,312 ns → 1,381 ns (1.67×)`** | **`-16.79%`** (`1.20×`) | Dual-carry `adcx`/`adox`/`mulx` |
| **`num-bigint`** | `BigUint::div_rem` (16,384 / 8,192 bits) | `15.46 µs → 15.29 µs (1.078×)` | `-4.59%` | Combined `mul_acc` + `add_carry` + `sub_borrow` |
| **`calamine`** | XLSX full workbook load | `110.17 µs → 96.63 µs (1.020×)` | varies | 2 CEGIS leaves hit |
| **`crc32fast`** | Default 64 KiB (`Hasher`) | `1,051.3 ns → 1,030.7 ns (1.000×)` | `0.00%` | Already runtime-dispatches hand-written `VPCLMULQDQ` |
| **`exrs`** | ZIP-compressed float decode | `304.60 µs → 293.70 µs (1.002×)` | `0.00%` | No Pare leaf in hot path |
| **`claxon`** | FLAC decode (65,536 samples) | `1,076.2 µs → 1,115.9 µs (0.986×)` | `0.00%` | Uses CRC-8 / CRC-16, not CRC-32 |
| **`image-png`** | PNG decode (256 × 256) | `145.27 µs → 149.78 µs (0.979×)` | `-1.64%` | Prefix-add SIMD leaf hit |
| **`rust-snappy`** | Frame decode (64 KiB) | `15.85 µs → 16.03 µs (0.976×)` | `0.00%` | Already uses hardware `crc32q` |
| **`flate2`** | Gzip decode (64 KiB) | `91.64 µs → 97.72 µs (0.964×)` | `0.00%` | No Pare leaf hit |

See [`docs/iter14_math_auto_e2e_report.md`](docs/iter14_math_auto_e2e_report.md) for raw paired distributions, GDB leaf traces, and cold/warm build timings.

---

## Architecture & Passes

`pare-rustc` intercepts Cargo's `rustc` invocations, preserves bit-identical objects on untouched CGUs, and routes eligible LLVM IR through a composable pass pipeline in [`tools/pare_llvm_driver.py`](tools/pare_llvm_driver.py) compiled via `pare-llvm compile-ll --verify`:

### Active under `PARE_AUTO=1`
1. **CEGIS Byte-Loop Vectorizer (`tools/pare_x86_cegis_vec/`)** — Lifts arbitrary LLVM-IR byte loops (`scan_until`, `scan_and_copy`, `count_match`, `lane_map`) into 256-bit symbolic predicates/maps (including constant `[256 x i8]` LUTs), synthesizes AVX2 + GFNI (`vgf2p8affineqb`) kernels, and checks equivalence with Bitwuzla + Z3 in isolated worker subprocesses. Matches 41/50 Train crates.
2. **Formal Loop Synthesizer (`tools/pare_x86_loopsynth/`)** — Discovers scalar multi-limb carry chains and ASCII scans, synthesizing dual-carry `ADX`/`BMI2` (`adcx`/`adox`/`mulx`) and `AVX2` mask kernels with runtime overlap guards.
3. **Symbolic Wide-Math & GF(2) Synthesizer (`tools/pare_x86_math_synth/`)** — Symbolically extracts GF(2) CRC-32 polynomials from arbitrary immutable lookup tables (including slice-by-4) or bit loops—zero hardcoded polynomials—derives Barrett/folding constants algebraically, and synthesizes 128-byte `VPCLMULQDQ` / 64-byte `PCLMULQDQ` kernels (both reflected and MSB-first normal order), `sbb`/`dec` borrow chains, 32-bit `ADX`, and bit-exact wrapping `vpmaddwd` dot products.
4. **SIMD Planner (`src/bin/llvm/`, `tools/pare_llvm_rewrite.py`)** — Guarded IR replacement for delimiter scans, nibble-LUT scans, and prefix sums.

### Opt-In & Research Modules
- **`pare-x86opt` (`PARE_X86OPT=1`, `tools/pare_x86opt/`)** — Direct machine-code peephole optimizer backed by Anthropic's `x86-model/x86/antt` (`axioms: none`, confirmed by the independent `antt-core` kernel via `tools/pare_x86opt/trees.py`). Applies **550** certified register and memory rewrites across 6 Train crates (`-0.701% Ir`, `0/12` regressions, `2,125/2,125` upstream tests, `23.3 s` warm build) and **385** live rewrites on unseen Val-16 (`56/56` byte-identical CGUs, `344/344` tests). See [`docs/fable_iter14_redteam_audit.md`](docs/fable_iter14_redteam_audit.md).
- **`pare_x86_model_engine` (`tools/pare_x86_model_engine/`)** — Reflective zero-axiom bitwise/effect-tree AnTT prover, arbitrary-length (`∀ n : Nat`) inductive machine-code loop theorems (`AdxAddCarryTail1` and `AdxAddCarryLoop8`, holding under Linux `CR0.AM = 1`, `axioms: none`), and host ISA capability miner.
- **`pare_inline_vec` (`PARE_INLINE_VEC=1`, `tools/pare_inline_vec.py`)** — Emits digest-bound `llvm.assume [ "dereferenceable" ]` facts grounded in Rust slice validity invariants + DWARF/MIR corroboration (`rust-bio` GFF3 `5,399 ns → 2,628 ns (2.06×)`).
- **`pare_x86_egraph` (`tools/pare_x86_egraph/`)** — `x86-model` semantic oracle (`137/137` corner cases) + `egglog` e-graph instruction superoptimizer (`uiCA` Rocket Lake cost model).
- **`pare_sail_opt` (`tools/pare_sail_opt/`)** — Multi-ISA Sail-grounded AArch64 and RV64IM+Zba/Zbb/Zbs machine-code optimizer via in-process `libLLVM` MC.

### Environment Controls

| Flag | Default | Effect |
|---|---|---|
| `PARE_AUTO=1` | off | Enable `SIMD` + `CEGIS_VEC` + `LOOPSYNTH` + `MATHSYNTH` directly in `pare-rustc` |
| `PARE_STRICT=1` | off | Fail the build and delete output if any pass or ELF audit fails |
| `PARE_CEGIS_VEC` / `PARE_LOOPSYNTH` / `PARE_MATHSYNTH` / `PARE_SIMD` | `1` in auto | Toggle individual synthesis passes |
| `PARE_X86OPT=1` | off | Enable direct AnTT-certified machine-code optimization |
| `PARE_INLINE_VEC=1` | off | Enable MIR-corroborated slice `dereferenceable` assumes |
| `PARE_BCE=1` | off in auto | Enable bounds-check elimination pass |
| `PARE_CACHE=<dir>` | temp/local | Persistent `fcntl`-locked proof cache across builds |

---

## Trusted Computing Base & Verification Scope

We maintain an explicit, red-teamed separation between **what is formally proved in AnTT** and **what rests on SMT solvers or trusted plumbing** (documented in full in [`docs/fable_iter14_redteam_audit.md`](docs/fable_iter14_redteam_audit.md)):

1. **Direct `x86-model` semantic equivalence (`pare-x86opt` & `loop_theorem.py`):**
   - Every applied `pare-x86opt` rewrite has a machine-checked theorem quantifying over every `CpuModel`, every register state, exact `decodeBytes`, `rest`, and (for memory windows) effect-tree bisimulation (`ProgEq`) or all memories/fault patterns, checked with `axioms: none` and `0` holes (`trees.py` re-checks every certificate with the independent `antt-core` kernel).
   - `loop_theorem.py` proves `∀ n : Nat` induction directly over `x86-model` `decodeBytes`/`dispatch` for the 25-byte tail and 134-byte 8-limb unrolled body of `adx_add_carry` (159 of 250 kernel bytes; the 91-byte prologue/epilogue glue, dynamic code fetch, and faulting memory worlds remain outside that theorem).
2. **Loop synthesizers (`pare_x86_cegis_vec`, `pare_x86_loopsynth`, `pare_x86_math_synth`):**
   - Their AnTT certificates prove **machine-code encode/decode round trips, CPUID feature gates, and key flag-preservation lemmas** (`axioms: none`), **not** end-to-end whole-kernel semantics in AnTT.
   - Functional correctness, register/YMM hygiene, memory bounds, alignment, and GF(2) linearity are verified by **both `Bitwuzla` and `Z3` (`QF_BV`, both required `UNSAT`)** over decoded `iced-x86` machine code at finite boundary lengths—including lengths entering the main 64-byte/128-byte CRC fold loops (`rk512`/`rk1024`) and 3+ ADX unroll groups—plus guard-page (`PROT_NONE`) native execution tests.
   - The Python LLVM-IR lifters/rewriters, emitted loop wrappers, and x86 SMT symbolic executors remain part of the trusted computing base.
3. **Shared TCB:**
   - AnTT's elaborator and `--allow-native-ext nat` bignum extension, Rust's slice validity invariant (for `PARE_INLINE_VEC`), and write integrity of `$PARE_CACHE` (warm hits trust the local cache; clear `$PARE_CACHE` or run the test suites for cold replay).
   - CEGIS scan loops may read up to 31 bytes past a match byte while staying strictly within the same 4 KiB hardware page (fault-safe; flagged by ASan/Valgrind memcheck).

---

## Building, Testing & Replaying Proofs

Requirements: x86-64 Linux, Rust nightly (`nightly-2026-08-15` matching LLVM 23.1), Python 3.12+ with `bitwuzla`, `z3-solver`, `iced-x86`, and `egglog`, plus a local checkout of [`anthropics/rattle`](https://github.com/anthropics/rattle) (`3237c14`) with `antt` and `antt-core` built for full AnTT replay.

```sh
# Rust formatting, lints, unit/contract/guard tests, and bundled cert verification
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo build --release --locked --bins
cargo test --locked
./target/release/pare-fast --verify-all

# Core Python verification & adversarial trap suites
python3 -B tools/test_pare_x86opt.py
python3 -B tools/test_pare_x86_cegis_vec.py
python3 -B tools/test_pare_cegis_vec_e2e.py
python3 -B tools/test_pare_x86_loopsynth.py
python3 -B tools/test_pare_loopsynth_e2e.py
python3 -B tools/test_pare_x86_math_synth.py
python3 -B tools/test_pare_math_ir_rewrite.py
python3 -B tools/test_pare_mathsynth_driver_e2e.py
python3 -B tools/test_pare_x86_model_engine.py
python3 -B tools/test_pare_inline_vec.py
python3 -B tools/test_pare_inline_vec_e2e.py
python3 -B tools/test_pare_sail_opt.py
python3 -B tools/test_pare_x86_egraph.py
```

## License & Attribution

Licensed under Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Pare is an independent project unaffiliated with Anthropic.
