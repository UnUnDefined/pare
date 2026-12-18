# SIMD Bridge

Tune a Rust slice operation on your CPU and check the Rattle assembly in your linked executable. This independent research project handles **one operation** on equal-length `u32` slices.

```rust
let mut dst = [1, u32::MAX];
simd_bridge::add_scaled(&mut dst, &[3, 1], 2);
assert_eq!(dst, [7, 1]); // dst[i] += 2 * src[i], wrapping at 32 bits
```

`cargo simd-optimize` benchmarks five Rattle implementations against an ordinary Rust loop compiled with `-C target-cpu=native -C opt-level=3`. It generates a Rust module that picks an implementation by length and alignment. Unknown or rejected cases fall back to the Rust loop. You opt into using that module. The tuner leaves your source and the library's default function unchanged.

**No universal speedup.** Some sizes and alignments got faster on the test machine. Others lost speed, including cases where a dispatch decision took longer than the work it saved. The native compiler already vectorized this loop. See the [full results](results/optimizer/README.md), [spec](SPEC.md), [assembly variants](proof/variants/README.md) and [original single-kernel experiment](results/README.md).

## Try it

Use Linux x86-64 with AVX2, Rust 1.89 or newer, a C linker and Python 3.10+. These commands run at the repository root. The crate has no external Cargo dependencies. The Cargo alias lives in this checkout.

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

Add this checkout as a path dependency named `simd-bridge` in an application, review the results and copy the chosen `policy.rs` into its `src/` directory. Pick one calling pattern.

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

Run `tools/check.sh` with Bash, rustfmt and Clippy for offline Rust tests, protected-page tests on glibc Linux, ELF mutation tests and a tuner smoke test on AVX2 machines. Providing the upstream path also regenerates all five assembly files for comparison, checks the upstream leaf and exercises a deliberately incorrect encoding. The full tuner command above checks all five proofs. Outside Linux x86-64, run `cargo test --features portable` for Rust only. `tools/measure.sh` reproduces the original single-kernel comparison with GNU binutils.

This project is independent of Anthropic. Licensed under Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
