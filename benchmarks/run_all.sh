#!/usr/bin/env bash
# Run all 3 Official Language-Speed Benchmark Tracks sequentially on one pinned CPU
# to track Pare's progress over time with zero CPU contention.
set -euo pipefail
export PATH="$HOME/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-nightly-2026-08-15}"
export BENCH_CPU="${BENCH_CPU:-0}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== Pare Official Baseline Sweep (CPU ${BENCH_CPU}, git $(git rev-parse --short HEAD)) ==="
echo "--- Track 1: 1BRC & JSON/CSV ---"
bash benchmarks/official_1brc_json/run.sh
echo "--- Track 2: TSVC Integer Loops ---"
bash benchmarks/official_tsvc/run.sh
echo "--- Track 3: CLBG (fasta, reverse-complement, k-nucleotide) ---"
bash benchmarks/official_clbg/run.sh
