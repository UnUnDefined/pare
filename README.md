# Pare

Pare is a compiler wrapper for Rust on x86-64 Linux. It finds slow loops in ordinary crates, including your dependencies, and replaces them with faster machine code that has been checked by a theorem prover or by two SMT solvers. You do not change any source code.

It runs behind Cargo as `RUSTC_WRAPPER`. After linking, it reads the finished executable back and confirms that every replacement kernel in it is byte for byte the one that was checked. A few loops get much faster, and most crates barely move.

This is a research prototype. For how it fits together and where it is going, read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

You need x86-64 Linux, `rustup`, `binutils`, a C compiler and Python 3.12.

```sh
pip install bitwuzla==0.11.1 z3-solver==4.16.0.0 iced-x86==1.22.0
rustup toolchain install nightly-2026-08-15 --component rustfmt,clippy,llvm-tools
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
cargo build --release --locked --bins

# In any Cargo project
export RUSTC_WRAPPER=/path/to/pare/target/release/pare-rustc
PARE_AUTO=1 RUSTFLAGS="-C target-cpu=native" cargo build --release
```

**You also need the [AnTT proof checker](#the-proof-checker), at a path that is currently hard-coded.** The first build that needs a new kernel proves it on the spot, then caches the result. Without the checker, `cegis_vec` and `loopsynth` print a warning and keep your original code, while `math_synth` and `codec_opt` stop the build.

Each executable gets a `.pare-lock.json` beside the file rustc wrote (under Cargo's `target/release/build/` or `deps/`), with the hash of the binary and, for every linked kernel, its address, size, hash and evidence. With `PARE_STRICT=1`, any failed pass fails the build. A failed audit always deletes the executable and fails the build.

| Setting | Effect |
|---|---|
| `PARE_AUTO=1` | run the four synthesis passes: `cegis_vec`, `loopsynth`, `math_synth`, `codec_opt` |
| `PARE_CEGIS_VEC`, `PARE_LOOPSYNTH`, `PARE_MATHSYNTH`, `PARE_CODEC_OPT` | `1` or `0` turns one of them on or off |
| `PARE_X86OPT=1` | also optimize short instruction sequences in the final object |
| `PARE_INLINE_VEC=1` | also tell LLVM which slice memory is readable, so it can vectorize by itself |
| `PARE_STRICT=1` | fail the build on any pass failure |
| `PARE_CRATES=a,b` | only optimize these crates |
| `PARE_CACHE=<dir>` | where proofs are kept between builds |
| `PARE_PYTHON=<path>` | Python interpreter to use |
| `PARE_ENABLE=0` | bypass Pare entirely |

## Proof tiers

"Checked" means different things for different kernels.

| Tier | What is proved | Input lengths | Used by |
|---|---|---|---|
| **A** | Kernel-checked theorem over Anthropic's full [`x86-model`](https://github.com/anthropics/rattle), about the exact bytes | **all** | `pare-x86opt` rewrites, and the `adx_add_carry` kernel |
| **C** | SMT proof by loop induction, `unsat` in both Bitwuzla and Z3 | **all** | the match-copy kernels of `codec_opt` |
| **D** | SMT proof of the decoded machine code, `unsat` in both solvers | **a fixed list** | `cegis_vec`, `loopsynth`, `math_synth` |

Tier B was a store of 85 kernels with whole-function theorems from an earlier design. It is no longer part of the pipeline and lives on the Git tag `archive/pre-cleanup-iter15`.

**Tier A.** Each `pare-x86opt` rewrite has an equivalence theorem for its old and new bytes. For whole kernels there is one theorem so far: [`adx_add_carry_full_correct`](docs/tierA_adx_add_carry_theorem.md) covers all 250 of 250 bytes of the 64-bit carry-add kernel that `loopsynth` links, for every length and load address, with `axioms: none`. It is not wired into the build yet. The build still records the Tier D evidence for that kernel, and nothing proves that its call sites meet the theorem's hypotheses.

**Tier C.** Two LZ77 match-copy kernels are proved by induction for every length and distance. The model is written by hand in Python and was tested against the CPU.

**Tier D.** These lengths enter the main loops, but nothing proves the lengths in between:

| Kernels | Checked lengths | Unit |
|---|---|---|
| CRC-32, 128-byte loop | 0, 1, 15, 16, 63, 64, 65, 127, 128, 129, 256, 257 | bytes |
| CRC-32, 64-byte loop | 0, 1, 15, 16, 63, 64, 65, 128, 129, 192 | bytes |
| `loopsynth` carry chains | 0, 1, 7, 8, 9, 16, 24, 25 | limbs |
| `loopsynth` byte scans | 0, 1, 31, 32, 33, 64, 65 | bytes |
| `math_synth` carry chains | 0, 1, 7, 8, 9, 17 (no 17 for 32-bit multiply) | limbs |
| `math_synth` dot products | 0, 1, 15, 16, 17, 63, 64, 65 | elements |
| `cegis_vec` | 32, called once per 32-byte group | bytes |

`shortstr`, the short-input path of `cegis_vec` and `loopsynth`, works in 8-byte and 16-byte steps written into the caller. The solvers check each step as LLVM IR, and LLVM generates the final instructions.

The AnTT certificates attached to Tier C and D kernels cover instruction decoding, CPU feature checks and flag facts. When one prints `axioms: none`, that is not a claim about what the kernel computes.

### What you have to trust

- **The machine models.** Tier A trusts `x86-model`. Tiers C and D trust Python models written for this project.
- **The loop finders.** In every tier, recognizing the source loop and calling the kernel correctly is done by code that is solver-checked in part and otherwise trusted. Adversarial audits have found wrong-code bugs there: see [the first](docs/fable_iter14_redteam_audit.md) and [the second](docs/fable_iter15_redteam_audit.md).
- **The tools.** AnTT with its native number extension, Bitwuzla, Z3, the `iced-x86` decoder, LLVM and the linker.
- **The proof cache.** Anyone who can write to `$PARE_CACHE` can forge a result. Delete it to force fresh proofs.
- **The hardware.** The audits recorded intermittent CPU errors on the development machine. Replay proofs on a healthy one before relying on them.

Vector scans can read up to 31 bytes past a match, always within the same 4 KiB page. That cannot fault, but AddressSanitizer and Valgrind may report it.

## Benchmarks

The median crate does not change: `1.01×` on Validation-16 (crates never used for tuning) and `1.02×` on Train-50 (crates used during development). The gains are in a few loops:

| Crate | Set | Workload | Native → Pare (multiplier) | Tier |
|---|---|---|---:|---|
| **`fst`** | Validation | `Set::new` and `verify`, 10k keys | **`77.58 µs → 1.91 µs (40.53×)`** | D |
| **`ogg`** | Train | read a 64 KiB packet | **`134.58 µs → 5.46 µs (24.53×)`** | D |
| **`http`** | Train | parse a 92 B header name | **`78.3 ns → 42.0 ns (1.92×)`** | D |
| **`num-bigint`** | Train | subtract, 16,384 bits | **`145.8 ns → 87.0 ns (1.67×)`** | D |
| **`num-bigint`** | Train | multiply, 4,096 bits | **`2,312 ns → 1,381 ns (1.67×)`** | D |
| `toml` | Validation | parse `Cargo.lock`, 32 KiB | `294.55 µs → 269.32 µs (1.105×)` | D |
| `fst` | Validation | build a set, 4k keys | `3,176.7 µs → 3,240.3 µs (0.975×)` | D |
| `rust-url` | Validation | parse 256 URLs | `95.65 µs → 101.33 µs (0.946×)` | D |

The last two are slower because short inputs pay for a length check. Warm builds take longer too: `11.35 s → 20.54 s (1.81× slower)` for the Validation-16 benchmark binary.

Measured on an Intel Core i9-14900K under WSL2, pinned to one CPU, with `-C opt-level=3 -C target-cpu=native -C codegen-units=1`. Times are medians of 22 rounds that alternate both builds, and the multiplier is the median of the per-round ratios. **These numbers are from the tree at `archive/pre-cleanup-iter15`, with the Tier B passes still on and before `shortstr` and `codec_opt` were added. They have not been measured again on this tree.**

## Repository map

| Path | What is there |
|---|---|
| `src/bin/pare-rustc.rs` | the Cargo wrapper: decides whether a compilation goes through Pare |
| `src/bin/pare-llvm.rs`, `src/bin/llvm/`, `src/bin/common/` | check, print and compile LLVM IR with rustc's own `libLLVM` |
| `tools/pare_llvm_driver.py` | **start here:** the pipeline, from IR to audited executable |
| `tools/pare_x86_cegis_vec/` | byte scans, counts, copies and maps, with `shortstr` for short inputs |
| `tools/pare_x86_loopsynth/` | 64-bit carry chains and ASCII scans |
| `tools/pare_x86_math_synth/` | CRC-32 with any polynomial, borrow chains, 32-bit limbs, dot products |
| `tools/pare_x86_codec_opt/` | LZ77 match copies, and copy or fill loops with a CRC |
| `tools/pare_x86opt/`, `tools/pare_x86opt_certs.py` | the machine-code optimizer and the tool that maintains its certificates |
| `tools/pare_x86_model_engine/` | Tier A theorems over `x86-model` |
| `tools/pare_inline_vec.py` | slice facts for LLVM's own vectorizer |
| `tools/pare_tv/` | structural view of LLVM IR through `libLLVM`: values, control flow, loops, bit-vectors |
| `tools/kernel.py` | reads a linked kernel's bytes out of an ELF file |
| `tools/test_*.py` | tests, named after what they test. `*_e2e` suites build and run real Rust |
| `certs/` | the certificates that ship with `pare-x86opt` |
| `docs/` | the architecture page, the Tier A theorem and two audits |
| `.github/` | CI |

## Testing

[CI](.github/workflows/ci.yml) runs what a stock machine can: formatting, Clippy, the Rust tests, `tools/test_imports.py` and the Python suites that need no proof checker.

The other suites need a CPU with AVX2, ADX and VPCLMULQDQ and the proof checker below. Each one is a script, for example the whole pipeline with real builds, audited executables and tampering tests:

```sh
python3 -B tools/test_pare_iter15_driver_e2e.py
```

### The proof checker

Build both AnTT checkers from [`anthropics/rattle`](https://github.com/anthropics/rattle):

```sh
git clone https://github.com/anthropics/rattle && cd rattle
git checkout 3237c1496bb7566637d2bacf51c67d8c984d4e56
cd antt && env -u RUSTC_WRAPPER -u RUSTFLAGS cargo build --locked --release -p antt -p antt-core
```

`cegis_vec`, `loopsynth` and `math_synth` look for the checkout only at `/home/micah/rattle-lab/rattle`. Anywhere else, put a symlink there. `codec_opt` looks in `~/rattle-lab/rattle` and accepts `PARE_RATTLE_ROOT`.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Pare is an independent project, not affiliated with Anthropic.
