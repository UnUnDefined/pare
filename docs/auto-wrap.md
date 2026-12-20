# Whole-function discovery on Linux x86-64

Build both tools with the same rustc that emits the IR. For a new Cargo project, use a fresh target directory so a previously cached dependency cannot suppress discovery.

```sh
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
cargo build --release --locked --bin pare-ir --bin pare-rustc
export PARE_ROOT=$PWD
export CARGO_TARGET_DIR=$PWD/target/auto-example
export RUSTFLAGS="-Ctarget-cpu=native"
python3 tools/pare_cargo_wrap.py --auto test --release --manifest-path /path/to/Cargo.toml
python3 tools/pare_wrap_gen.py --auto /path/to/library.ll -Ctarget-cpu=native --out target/plan.json
```

The launcher sets `PARE_ENABLE=1`, `PARE_AUTO=1` and `RUSTC_WRAPPER`. Without `-C`, the standalone command tries both default and native code generation. For inspection it needs only IR. A trusted explicit link plan also needs `--rlib FILE --consumer CRATE` from the same build. The Cargo path automatically binds the plan to the rlib digest. Keep build artifacts and plans under local control. Cargo does not track changes to wrapper configuration.

## Decision rule

1. `pare-ir` identifies candidate loops, including vectorized loops, scalar tails and memory-carried byte prefix sums. Several findings may map to one symbol.
2. `pare_auto.py` requests semantic reference functions from the same compiler. It compares the external definition's lowered signature, control flow, operations, operands and return values after renaming locals and removing comments and metadata. For reverse lookups it requires a private or internal constant matching all 256 bytes of a certified table. No target source or function name enters the matching rule.
3. The generated adapter checks instruction support, length and applicable shape conditions. Zip Hamming uses the shorter length. Reverse zip requires equal lengths and disjoint ranges. Incomplete exact chunks delegate to the original. The minimum length is 32 for ASCII and 128 for the remaining automatic adapters.
4. Link with GNU `--wrap` on external calls and extract the live leaves from the final ELF. Inspect `*.pare.json` and `*.pare-lock.json` for discovery and retention separately. Inlining, same-object calls and dead code can leave a recognized entry unreachable.

This is deliberately incomplete. Different optimizations, caller preconditions, initial accumulators, table layouts, side effects or additional branches can prevent promotion. Matching uses trusted rustc output and a local certificate store. The proofs cover the leaves. The matcher, CPU dispatch, ABI adaptation and linker remain trusted. Aliases, unrelated LUTs, arbitrary LLVM producers, LTO, stripped executables and non-GNU targets are outside this mode.

The default Cargo mode retains the reviewed version-specific adapters for composite APIs. Use `python3 tools/pare_wrap_gen.py --strict-pins FILE.ll --crate NAME --src DIR` to require these source checks explicitly. The development suite relies on this path for the UTF-8 result ABI, PNG dispatch and Rust-bio assertions. Its optional, separately identified shadow caller implements allocation for the monomorphized reverse complement.

## Validation

```sh
export BENCH_CPU=0 PARE_BYTES_CPU=0
python3 tools/test_pare_wrap.py
python3 tools/test_pare_ir.py
taskset -c 0 python3 tools/test_pare_folds.py
python3 tools/pare_bytes_rattle.py --out target/fresh-bytes --report target/bytes.md
```

Run each command to completion in sequence. The byte generator uses the pinned checkout in `~/rattle-lab/rattle`. The ASCII kernel processes 128-byte blocks, then individual 32-byte windows. Its last unaligned window may revisit a prefix proved free of matches. Fewer than 32 remaining bytes before the window loop use scalar cleanup. Rattle encodes the unaligned load as `vmovups`, with the same lane bits consumed by `vpmovmskb`. [Verification evidence](../certs/bytes_verification.json) includes the linked offsets, checker and bridge digests, independent Z3 checks and all negative controls.
