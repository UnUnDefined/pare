# Pare

Pare is a compiler wrapper for Rust on x86-64 Linux. It finds slow loops in ordinary crates, including your dependencies, and replaces them with faster machine code that has been checked by a theorem prover or by two SMT solvers. You do not change any source code.

It runs behind Cargo as `RUSTC_WRAPPER`. After linking, it reads the finished executable back and confirms that every replacement kernel in it is byte for byte the one that was checked.

**What to expect:** a few loops get much faster, and most crates barely move.

| Benchmark set | Rows | Median | Geomean | Geomean without the CRC row | Best row |
|---|---:|---:|---:|---:|---|
| Validation-16 (crates never used for tuning) | 16 | **1.01×** | 1.28× | **1.017×** | `fst` checksum, 40.53× |
| Train-50 (crates used during development) | 13 | **1.02×** | 1.55× | 1.23× | `ogg` checksum, 24.53× |

"Checked" means different things for different kernels. The [proof tiers](#proof-tiers) say exactly what, and every benchmark row names its tier.

## Quick start

You need x86-64 Linux, `rustup`, `binutils`, a C compiler and Python 3.12.

```sh
pip install bitwuzla==0.11.1 z3-solver==4.16.0.0 iced-x86==1.22.0 egglog==14.0.0
rustup toolchain install nightly-2026-08-15 --component rustfmt,clippy
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
cargo build --release --locked --bins

# In any Cargo project
export RUSTC_WRAPPER=/path/to/pare/target/release/pare-rustc
PARE_AUTO=1 RUSTFLAGS="-C target-cpu=native" cargo build --release
```

**You also need the [AnTT proof checker](#replaying-the-proofs), at a path that is currently hard-coded.** The first build that needs a new kernel proves it on the spot, then caches the result. Without the checker, `cegis_vec` and `loopsynth` print a warning and keep your original code, while `math_synth` and `codec_opt` stop the build.

Each executable gets a `.pare-lock.json` next to it with the hash of the binary and, for every linked kernel, its address, bytes, required CPU features and evidence. With `PARE_STRICT=1`, any failed pass or audit deletes the output and fails the build.

## Proof tiers

| Tier | What is established | Input lengths | Rests on | Used by |
|---|---|---|---|---|
| **A** | Kernel-checked theorem over Anthropic's full [`x86-model`](https://github.com/anthropics/rattle): the exact old and new bytes behave the same for every CPU model and register state | n/a (instruction windows) | `x86-model`, AnTT | `pare-x86opt` (opt-in) |
| **B** | Kernel-checked theorem about a **whole function**: result and memory match the written specification | **all** | Rattle's assembly model, AnTT | the 85-leaf store, used by the SIMD planner |
| **C** | SMT proof by loop induction, `unsat` in both Bitwuzla and Z3 | **all** | a hand-written Python x86 model, tested against the CPU | `codec_opt` match-copy kernels |
| **D** | SMT proof of the decoded machine code, `unsat` in both solvers | **a fixed list** | a hand-written Python x86 model | `cegis_vec`, `loopsynth`, `math_synth` |

Tiers cover the kernel itself. In every tier, recognizing the source loop and calling the kernel correctly is done by code that is solver-checked in part and otherwise trusted.

### Tier B: 85 whole-function theorems

`certs/pare_certs.json` holds 85 kernels. Each one has a theorem covering the entire function, for every input length its calling contract allows, accepted by both `antt` and the independent `antt-core` checker with no axioms. For example, the byte scanner's theorem says the returned index is the first match for any input shorter than 2^63 bytes. The theorem also states that Rattle's assembler produces exactly the stored bytes.

| Family | Kernels | Examples |
|---|---:|---|
| `fp` | 15 | sums, dot products, fused multiply-add maps |
| `map` | 11 | elementwise `u32` expressions |
| `bytes` | 10 | delimiter, byte-class and nibble-table scans, Hamming distance |
| `reduce` | 9 | min, max, saturating and wrapping sums |
| `checked` | 8 | overflow-checked add and subtract |
| `scan` | 7 | prefix sums, PNG prefix-add filters |
| `bitset` | 5 | popcounts of `and`, `or`, `xor`, `andnot` |
| `ai`, `lut` | 4 each | integer dot products, DNA reverse complement |
| `fusion`, `poly`, `stage1` | 3 each | fused loops, closed-form sums, delimiter indexing |
| `series`, `search` | 2, 1 | affine recurrences, sorted search |

These are stronger proofs than anything in Tier D. `pare-fast --verify-all` checks the stored digests in under a millisecond. It does not replay the theorems. The `tools/pare_*_rattle.py` generators do that.

### Tier A: exact bytes over the full machine model

`pare-x86opt` swaps short instruction sequences for cheaper ones. Each applied rewrite has an equivalence theorem for its exact bytes, rechecked by `antt-core`. Across six Train crates, 550 rewrites cut executed instructions by 0.70%, and all 2,125 upstream tests passed.

`tools/pare_x86_model_engine/loop_theorem.py` proves the two loop bodies of the `adx_add_carry` kernel for every iteration count over the same model. That is 159 of the kernel's 250 bytes. The entry and exit code is not covered yet, so the kernel still counts as Tier D.

### Tier C: every length, hand-written model

The two LZ77 match-copy kernels in `codec_opt` are proved by induction for every length and distance: 13,315 obligations for AVX2 and 7,397 for SSSE3. The Python model behind them agreed with the CPU on all 147 instruction encodings the kernels use, over 21,018 runs.

### Tier D: which lengths are checked

| Kernels | Checked lengths | Unit |
|---|---|---|
| CRC-32, 128-byte loop | 0, 1, 15, 16, 63, 64, 65, 127, 128, 129, 256, 257 | bytes |
| CRC-32, 64-byte loop | 0, 1, 15, 16, 63, 64, 65, 128, 129, 192 | bytes |
| `loopsynth` carry chains | 0, 1, 7, 8, 9, 16, 24, 25 | limbs |
| `loopsynth` byte scans | 0, 1, 31, 32, 33, 64, 65 | bytes |
| `math_synth` carry chains | 0, 1, 7, 8, 9, 17 (no 17 for 32-bit multiply) | limbs |
| `math_synth` dot products | 0, 1, 15, 16, 17, 63, 64, 65 | elements |
| `cegis_vec` | 32, called once per 32-byte group | bytes |

These lengths do enter the main loops, but nothing proves the lengths in between. The AnTT certificates attached to Tier C and D kernels cover instruction decoding, CPU feature checks and flag facts. When one prints `axioms: none`, that is not a claim about what the kernel computes.

## Benchmarks

Measured on an Intel Core i9-14900K under WSL2, pinned to one CPU, with `-C opt-level=3 -C target-cpu=native -C codegen-units=1`. Times are medians of 22 rounds that alternate the native and Pare builds. The multiplier is the median of the per-round ratios, so it can differ slightly from dividing the two times. Every run checks that outputs match native. `Ir` is the change in executed instructions under Callgrind, in a build without GFNI, AVX-VNNI and VPCLMULQDQ.

The two main tables were measured without `shortstr` and `codec_opt`, which have [their own section](#shortstr-and-codec_opt).

In the tier column, "none" means no Pare kernel did measurable work, so any difference is code layout or noise.

### Validation-16: crates never used for tuning

These crates are only ever used to evaluate, never to develop. 13 of the 16 can be run directly: all 2,376 upstream tests that pass natively also pass with Pare, and 11 of the 13 link at least one Pare kernel. Warm build of the benchmark binary: `11.35 s → 20.54 s (1.81× slower)`.

| Crate | Workload | Native → Pare (multiplier) | Quartiles | `Ir` | Tier | Notes |
|---|---|---:|---:|---:|---|---|
| **`fst`** | `Set::new` + `verify`, 10k keys | **`77.58 µs → 1.91 µs (40.53×)`** | 39.86 to 41.14 | -83.66% | **D** | table-driven CRC32C replaced by `VPCLMULQDQ` folding |
| **`toml`** | parse `Cargo.lock`, 32 KiB | **`294.55 µs → 269.32 µs (1.105×)`** | 1.086 to 1.118 | -0.48% | **D** | byte scans |
| `serde_json` | `to_string`, 48 KiB | `89.64 µs → 83.49 µs (1.079×)` | 1.072 to 1.085 | +0.01% | none | code layout |
| `libbzip2-rs` | decompress, 64 KiB | `460.57 µs → 436.55 µs (1.053×)` | 1.020 to 1.076 | 0.00% | none | Tier B `prefix_sum_u32` linked, no change in work |
| `bio-seq` | parse + reverse complement, 32 KiB | `1,291.3 µs → 1,250.4 µs (1.040×)` | 1.023 to 1.048 | 0.00% | none | code layout |
| `toml` | parse comments and literals, 16 KiB | `229.53 µs → 223.96 µs (1.025×)` | 1.011 to 1.044 | -2.40% | **D** | byte scans |
| `xxhash-rust` | `xxh3_64`, 64 KiB | `865.0 ns → 843.9 ns (1.025×)` | 1.004 to 1.059 | 0.00% | none | already hand-vectorized |
| `serde_json` | `from_str`, 48 KiB | `152.03 µs → 150.00 µs (1.011×)` | 0.997 to 1.036 | -0.31% | **D** | dominated by allocation |
| `ruzstd` | decode `z000091.zst` | `2,065.7 µs → 2,066.9 µs (1.009×)` | 0.983 to 1.023 | 0.00% | none | |
| `itoa` | format 4,096 `i64` | `41.48 µs → 41.57 µs (1.008×)` | 0.987 to 1.018 | 0.00% | none | |
| `libbzip2-rs` | compress, 64 KiB | `3,529.2 µs → 3,508.2 µs (1.005×)` | 0.995 to 1.026 | -0.18% | not attributed | sorting and Huffman dominate |
| `seq_io` | read FASTQ, 64 KiB | `7.01 µs → 7.09 µs (0.997×)` | 0.978 to 1.025 | +0.03% | none | already uses `memchr` |
| `jpeg-decoder` | decode `tower.jpg` | `1,732.3 µs → 1,732.3 µs (0.995×)` | 0.979 to 1.007 | +0.05% | none | |
| `rkyv` | validate archive | `683.0 ns → 686.2 ns (0.993×)` | 0.981 to 1.003 | -0.05% | none | already uses `simdutf8` |
| `fst` | build set, 4k keys | `3,176.7 µs → 3,240.3 µs (0.975×)` | 0.960 to 0.995 | +1.39% | **D** | slower: length checks on short keys |
| `rust-url` | parse 256 URLs | `95.65 µs → 101.33 µs (0.946×)` | 0.932 to 0.970 | +1.72% | **D** | slower: length checks on short parts |

### Train-50: crates used during development

Ten crates from this set pass all 1,183 upstream tests, and all 87 linked executables pass the audit. Warm build of the benchmark workspace: `62.94 s → 79.83 s (1.27× slower)`.

| Crate | Workload | Native → Pare (multiplier) | `Ir` | Tier | Notes |
|---|---|---:|---:|---|---|
| **`ogg`** | read a 64 KiB packet | **`134.58 µs → 5.46 µs (24.53×)`** | -61.79% | **D** | table-driven CRC-32 replaced by `VPCLMULQDQ` folding |
| **`rust-bio`** | write GFF3, 4 KiB fields | **`7,172 ns → 3,140 ns (2.33×)`** | -63.58% | **B** | nibble-table scan from the 85-leaf store |
| **`http`** | parse a 92 B header name | **`78.3 ns → 42.0 ns (1.92×)`** | -39.19% | **D** | AVX2 byte scan |
| **`num-bigint`** | subtract, 16,384 bits | **`145.8 ns → 87.0 ns (1.67×)`** | +18.66% | **D** | borrow chain: more instructions, less time |
| **`num-bigint`** | multiply, 4,096 bits | **`2,312 ns → 1,381 ns (1.67×)`** | -16.79% | **D** | `adcx`/`adox`/`mulx` carry chains |
| `num-bigint` | divide, 16,384 by 8,192 bits | `15.46 µs → 15.29 µs (1.078×)` | -4.59% | **D** | quartiles cross 1.0 |
| `calamine` | load an XLSX workbook | `110.17 µs → 96.63 µs (1.020×)` | varies | **D** | two byte scans reached |
| `exrs` | decode ZIP-compressed floats | `304.60 µs → 293.70 µs (1.002×)` | 0.00% | none | |
| `crc32fast` | checksum, 64 KiB | `1,051.3 ns → 1,030.7 ns (1.000×)` | 0.00% | none | already uses `VPCLMULQDQ` |
| `claxon` | decode FLAC, 65,536 samples | `1,076.2 µs → 1,115.9 µs (0.986×)` | 0.00% | none | |
| `image-png` | decode 256 × 256 | `145.27 µs → 149.78 µs (0.979×)` | -1.64% | **B** | prefix-add filter reached |
| `rust-snappy` | decode a frame, 64 KiB | `15.85 µs → 16.03 µs (0.976×)` | 0.00% | none | already uses hardware CRC |
| `flate2` | decode gzip, 64 KiB | `91.64 µs → 97.72 µs (0.964×)` | 0.00% | none | |

### `shortstr` and `codec_opt`

Both run under `PARE_AUTO=1`.

**`shortstr`** gives `cegis_vec` and `loopsynth` a fast path for short inputs: 8-byte and 16-byte steps written straight into the caller, before any call to an AVX2 kernel. It is Tier D. The solvers check each step on symbolic words, and LLVM generates the final instructions. Large gains on an isolated scan mostly fade inside real parsers:

| Workload | Native → Pare (multiplier) | Tier |
|---|---:|---|
| byte scan alone, 8 B | `1.961 ns → 1.071 ns (1.831×)` | D |
| byte scan alone, 16 B | `3.486 ns → 1.154 ns (3.030×)` | D |
| byte scan alone, 31 B | `6.714 ns → 1.494 ns (4.476×)` | D |
| `http` header name, 92 B | `76.063 ns → 53.966 ns (1.406×)` | D |
| `http` header name, 31 B | `22.931 ns → 23.549 ns (0.977×)` | D |
| `roxmltree`, large document | `2,163 µs → 2,232 µs (0.970×)` | D |

These builds disable GFNI and AVX-VNNI, so the `http` row is not comparable with the Train table.

**`codec_opt`** handles two loops found in decompressors: overlapping LZ77 copies, and loops that copy or fill memory while updating a CRC. The copy kernels are Tier C. The CRC half calls a `math_synth` kernel, so it is Tier D.

| Workload | Native → Pare (multiplier) | Tier |
|---|---:|---|
| `libbz2-rs-sys`, decode 1 MiB of long runs | `3.949 ms → 3.530 ms (1.126×)` | D (CRC), B (prefix sum) |
| match copy alone, distance 1, 256 B | `196.057 ns → 4.121 ns (47.43×)` | C |
| match copy alone, distance 8, 256 B | `33.945 ns → 3.791 ns (8.99×)` | C |
| match copy alone, distance 32, 4 KiB | `370.498 ns → 141.292 ns (2.62×)` | C |
| fill and CRC alone, 4 KiB | `5,838.8 ns → 68.95 ns (85.12×)` | D |

The bzip2 row used `codegen-units=1`. With default settings the CRC table lands in another compilation unit and that loop is left alone. No real crate has shown a measurable gain from the copy kernels yet.

## How it works

`pare-rustc` hands each compilation to [`tools/pare_llvm_driver.py`](tools/pare_llvm_driver.py), which reads the optimized LLVM IR, runs the passes below in order, compiles the result with `pare-llvm` and swaps the object file in. If no pass changes a compilation unit, its original object file is kept.

| # | Pass | Under `PARE_AUTO=1` | What it replaces |
|---:|---|---|---|
| 1 | SIMD planner ([`src/bin/llvm/`](src/bin/llvm), [`tools/pare_tv/`](tools/pare_tv)) | on | loops that match one of the 85 stored kernels |
| 2 | Bounds-check removal ([`tools/pare_bce.py`](tools/pare_bce.py)) | off | panics proved unreachable |
| 3 | Slice facts for LLVM ([`tools/pare_inline_vec.py`](tools/pare_inline_vec.py)) | off | nothing: tells LLVM which memory is readable so it can vectorize by itself |
| 4 | [`cegis_vec`](tools/pare_x86_cegis_vec) with `shortstr` | on | byte scans, counts, copies and maps |
| 5 | [`loopsynth`](tools/pare_x86_loopsynth) | on | 64-bit carry chains, ASCII scans |
| 6 | [`math_synth`](tools/pare_x86_math_synth) | on | CRC-32 with any polynomial, borrow chains, 32-bit limbs, dot products |
| 7 | [`codec_opt`](tools/pare_x86_codec_opt) | on | LZ77 match copies, copy or fill with CRC |
| 8 | [`pare_x86opt`](tools/pare_x86opt) | off | short instruction sequences in the final object |

The five passes that are on form the default pipeline. Each later pass skips loops that an earlier one has taken.

| Setting | Effect |
|---|---|
| `PARE_AUTO=1` | turn on the default pipeline |
| `PARE_STRICT=1` | fail the build on any pass or audit failure |
| `PARE_SIMD=0`, `PARE_CEGIS_VEC=0`, `PARE_LOOPSYNTH=0`, `PARE_MATHSYNTH=0`, `PARE_CODEC_OPT=0` | turn off one default pass |
| `PARE_BCE=1`, `PARE_INLINE_VEC=1`, `PARE_X86OPT=1` | turn on one optional pass |
| `PARE_CRATES=a,b` | only optimize these crates |
| `PARE_CACHE=<dir>` | keep proofs between builds |
| `PARE_PYTHON=<path>` | Python interpreter to use |
| `PARE_ENABLE=0` | bypass Pare entirely |

## Repository map

| Path | What is there |
|---|---|
| `src/bin/pare-rustc.rs` | the Cargo wrapper: decides whether a compilation goes through Pare |
| `src/bin/pare-llvm.rs`, `src/bin/llvm/` | LLVM IR rewriting, checking and code generation through rustc's own `libLLVM` |
| `src/bin/pare-ir.rs` | loop discovery in LLVM IR |
| `src/bin/pare-fast.rs` | standalone matcher and digest checker for the 85-leaf store |
| `src/bin/cargo-pare.rs`, `src/bin/cargo-simd-optimize.rs` | older source-level commands, backed by `tools/pare_cli.py` and `tools/optimize.py` |
| `src/lib.rs`, `kernels/`, `examples/`, `tests/` | the original Rattle-proved `add_scaled` kernels, with guard-page tests |
| `tools/pare_llvm_driver.py` | **start here:** the pipeline, from IR to audited executable |
| `tools/pare_x86_cegis_vec/`, `pare_x86_loopsynth/`, `pare_x86_math_synth/`, `pare_x86_codec_opt/` | one folder per synthesis pass, usually `ir_rewrite.py` (find the loop), `synth.py` (write the kernel), `smt_verify.py` (check it), `proof.py` (certify, embed, audit) |
| `tools/pare_tv/`, `pare_loop_tv.py`, `pare_llvm_plan.py` | prove that a loop matches a stored kernel |
| `tools/pare_x86opt/`, `tools/pare_x86_model_engine/` | Tier A work over `x86-model` |
| `tools/pare_*_rattle.py`, `tools/synth_*.py`, `proof/` | generators and AnTT libraries for the Tier B theorems |
| `certs/` | the 85-leaf store (`pare_certs.json`, `.tsv`) and `x86opt` certificates |
| `benchmarks/` | benchmark harnesses |
| `docs/` | dated design notes, reports and audits |
| `tools/test_*.py` | Python tests, named after what they test |

Reports in `docs/` describe the tree on the day they were written. Code and raw results they mention that are no longer here can be found at the Git tag `archive/pre-cleanup-iter15`.

## What you have to trust

- **The machine models.** Tier A trusts `x86-model`, and Tier B trusts Rattle's assembly model. Tiers C and D trust Python models written for this project.
- **The loop finders.** The passes read printed LLVM IR and decide which loops to replace. Solvers check many of those decisions, but not all. Adversarial audits have found wrong-code bugs here. See the audits of [passes 4 to 6](docs/fable_iter14_redteam_audit.md) and [`shortstr`](docs/fable_iter15_redteam_audit.md).
- **The tools.** AnTT with its native number extension, Bitwuzla, Z3, the `iced-x86` decoder, LLVM and the linker.
- **The proof cache.** Anyone who can write to `$PARE_CACHE` can forge a result. Delete it to force fresh proofs.
- **The hardware.** The audits recorded intermittent CPU errors on the development machine. Replay proofs on a healthy one before relying on them.

Vector scans can read up to 31 bytes past a match, always within the same 4 KiB page. That cannot fault, but AddressSanitizer and Valgrind may report it.

## Testing

[CI](.github/workflows/ci.yml) runs the following on a stock machine, plus the Python suites that need no proof checkout:

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo build --release --locked --bins
cargo test --locked
./target/release/pare-fast --verify-all
python3 -B tools/test_imports.py
```

### Replaying the proofs

Kernel proofs and the live wrapper tests need a CPU with AVX2, ADX and VPCLMULQDQ, and [`anthropics/rattle`](https://github.com/anthropics/rattle) at commit `3237c14` with both checkers built:

```sh
tools/build-checkers.sh /path/to/rattle
```

`cegis_vec`, `loopsynth` and `math_synth` look for that checkout only at `/home/micah/rattle-lab/rattle`. Anywhere else, put a symlink there. `codec_opt` looks in `~/rattle-lab/rattle` and accepts `PARE_RATTLE_ROOT`. Set `PARE_CACHE` to reuse proofs between runs.

```sh
# The whole pipeline: real builds, audited executables, tampering tests
python3 -B tools/test_pare_iter15_driver_e2e.py
python3 -B tools/test_pare_mathsynth_driver_e2e.py
python3 -B tools/test_pare_cegis_vec_e2e.py
python3 -B tools/test_pare_loopsynth_e2e.py

# One pass at a time
python3 -B tools/test_pare_x86_cegis_vec.py
python3 -B tools/test_pare_x86_loopsynth.py
python3 -B tools/test_pare_x86_math_synth.py
python3 -B tools/test_pare_x86_codec_opt.py
python3 -B tools/test_pare_x86opt.py
python3 -B tools/test_pare_x86_model_engine.py
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Pare is an independent project, not affiliated with Anthropic.
