# SIMD Bridge

Can Rust reuse a Rattle assembly routine and keep a machine-checkable link to its proof? For one AVX2 leaf, **yes, under explicit assumptions**. The Rust executable contains the same 86 bytes as Rattle's assembler produces. AnTT checks that equality and the routine's behavior in Rattle's assembly model. The Rust caller and the running process remain outside the theorem.

This is a small, independent research prototype. It does one operation on equal-length arrays of unsigned 32-bit integers.

```rust
let mut dst = [1, u32::MAX];
simd_bridge::add_scaled(&mut dst, &[3, 1], 2);
assert_eq!(dst, [7, 1]); // wrapping addition of twice the source
```

[Read the spec](SPEC.md) · [Inspect the theorem](proof/Bridge.antt) · [See the measurements](results/README.md)

## What worked

- The upstream instruction list and proof are unchanged. We added an AnTT theorem that connects the post-link bytes, register assumptions and upstream contract. Both AnTT checkers accepted it. Changing the starting index by one broke the proof.
- The Rust wrapper passed 34,560 differential cases and 260 protected-page placements on x86-64 Linux.
- Performance varied. At 1,024 elements the kernel was 2.12× as fast as default-target Rust and 0.75× as fast as native-target Rust. The native loop already used AVX-512. Keep the ordinary Rust implementation as the general default.

## Run the experiment

Use Linux x86-64, stable Rust with rustfmt and Clippy, a C linker, Python 3.10+, Bash and GNU binutils. The crate has no external Cargo dependencies. The commands below run from the project root.

```sh
tools/check.sh
tools/measure.sh
```

The first command runs the Rust tests, the forced portable fallback and six ELF checks. Its default report says `"antt": "not run"`. The second builds both target configurations, checks their kernel identities and writes disassembly, CSV pairs, a screen by input size and a layout sweep to `target/measurement/`. It requires AVX2. For consistent measurements run on an idle machine and optionally pin the process to a permitted CPU with `taskset -c N`.

Outside the supported target, use `cargo test --features portable` for the Rust code only. The guard-page test requires glibc Linux and skips its body on unsupported processors. The benchmark refuses to time a fallback as though it were the kernel.

## Replay the proof

Use a trusted upstream checkout with symlinks intact. This needs rustup, network access for the initial build, and a C compiler. The pinned upstream nightly lives in the checkout's `antt/rust-toolchain.toml`. Only AnTT and its second checker are built. This experiment avoids bootstrapping the full Rattle compiler.

```sh
upstream="$PWD/.deps/rattle"
git clone --filter=blob:none --sparse https://github.com/anthropics/rattle.git "$upstream"
git -C "$upstream" checkout --detach 3237c1496bb7566637d2bacf51c67d8c984d4e56
git -C "$upstream" sparse-checkout set antt rattle/logic rattle/antt \
    rattle/third_party/lean4 rattle/tests/programs/assembly
tools/build-checkers.sh "$upstream"
tools/check.sh "$upstream"
```

The full check recomputes the bytes with `antt nf`, checks the resulting assembly file against the vendored copy, runs the local suite, reads the linked executable and verifies [the theorem](proof/Bridge.antt). It starts with an empty cache and asks `antt-core` to recheck the named theorem. The last test deliberately changes an operand without executing it. A type mismatch **in encoding** is the expected result of this negative control. The full checker log is in `target/antt.log`.

To inspect or verify each benchmark executable after measuring, use

```sh
for variant in generic native; do
  elf="target/$variant/release/examples/bench"
  objdump -Mintel -d --disassemble=simd_bridge_add_scaled_avx2_v1 "$elf"
  python3 tools/verify.py "$elf" --rattle "$upstream" --core 2>"target/$variant-check.log" || exit 1
done
```

Omit `--core` for a fresh `antt check --no-cache`. Omit both `--core` and `--rattle PATH` for a file identity check only. The final binary must retain its symbol table. To get the raw instruction stream use `python3 tools/export.py "$upstream" --raw > target/kernel.bin`. The exporter reads the pinned model. It has no support for arbitrary assembly or Rust functions.

## What to review next

The most consequential missing link is establishing that a Rust call supplies the complete machine state assumed by Rattle and that real x86 execution refines the abstract machine in this setting. Do not rely on this as a production assurance mechanism. The upstream project documents [known soundness and deployment limitations](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56#security-considerations).

The [spec](SPEC.md#automatic-discovery) outlines the next experiment for finding an actual missed vectorization opportunity. This repository has no automatic rewriter for Cargo projects.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for upstream attribution. This project is independent of Anthropic.
