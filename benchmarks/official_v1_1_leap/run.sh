#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-nightly-2026-08-15}"
export BENCH_CPU="${BENCH_CPU:-0}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIR="$ROOT/benchmarks/official_v1_1_leap"
OUT="$DIR/pare_emitted"
rm -rf "$OUT"
mkdir -p "$OUT"

"$ROOT/target/release/pare-fast" --verify-all
"$ROOT/target/release/pare-fast" "$DIR/kernels.rs" --out "$OUT"

rustc --edition=2024 -C opt-level=3 -C target-cpu=native "$DIR/main.rs" -o "$DIR/bench_v11"
taskset -c "$BENCH_CPU" "$DIR/bench_v11"
