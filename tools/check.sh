#!/usr/bin/env bash
# Offline Rust tests and identity checks. Optional upstream path enables AnTT.
set -euo pipefail
if [[ $# -gt 0 ]]; then upstream=$(realpath "$1"); fi
cd "$(dirname "$0")/.."
mkdir -p target
if [[ $# -gt 0 ]]; then
    python3 tools/export.py "$upstream" > target/from-rattle.s
    cmp kernels/add_scaled.s target/from-rattle.s
    for version in 1 2 3 4; do
        suffix=$version
        if [[ $version = 1 ]]; then suffix=""; fi
        python3 proof/variants/check.py "$upstream" --version "$version" --emit > "target/from-rattle-$version.s"
        cmp "kernels/variant$suffix.s" "target/from-rattle-$version.s"
    done
fi
unset CARGO_TARGET_DIR RUSTFLAGS CARGO_ENCODED_RUSTFLAGS BRIDGE_ELF
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo test --locked --release
cargo test --locked --release --features portable --target-dir target/portable
cargo build --locked --release --example bench
elf=target/release/examples/bench
python3 tools/test_kernel.py -v
python3 tools/test_optimize.py -v
for archive in results/optimizer/*/run.json; do
    python3 tools/audit.py "$(dirname "$archive")"
done
cargo run --locked --release --example tuned
python3 tools/audit.py results/optimizer/checked --elf target/release/examples/tuned
if [[ $# -gt 0 ]]; then
    python3 tools/verify.py "$elf" --rattle "$upstream" --core 2>target/antt.log || {
        tail -n 30 target/antt.log >&2
        exit 1
    }
    tail -n 3 target/antt.log
    python3 tools/test_proof.py "$elf" "$upstream"
else
    python3 tools/verify.py "$elf"
fi
