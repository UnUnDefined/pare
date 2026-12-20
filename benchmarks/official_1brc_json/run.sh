#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
export BENCH_CPU=${BENCH_CPU:-0}
[[ "$BENCH_CPU" =~ ^[0-9]+$ ]] || { echo "BENCH_CPU must name one logical CPU" >&2; exit 2; }

cd -- "$(dirname -- "$0")/../.."
src=benchmarks/official_1brc_json
out=$src/.build
mkdir -p "$out"
export TMPDIR="$PWD/$out"
# Serialise invocations sharing this build directory.
exec 9>"$out/run.lock"
flock -n 9 || { echo "Track 1 already running" >&2; exit 1; }
: > "$out/results.tsv"
: > "$out/samples.tsv"
pin=(taskset -c "$BENCH_CPU")
opts=(-C opt-level=3 -C target-cpu=native)
{
    date -Is
    git rev-parse HEAD
    uname -srmo
    LC_ALL=C lscpu | grep -E '^(Model name|L3 cache|Hypervisor vendor):'
    echo "BENCH_CPU=$BENCH_CPU"
    rustc -Vv
    sha256sum ./target/release/pare-fast certs/pare_certs.tsv "$src"/*.rs "$src"/stations.txt "$src"/{run.sh,audit.py,check_corpora.py}
    "${pin[@]}" ./target/release/pare-fast --certs certs/pare_certs.tsv --verify-all
    "${pin[@]}" python3 -B "$src/audit.py" ./target/release/pare-fast "$src/kernels.rs" \
        --certs certs/pare_certs.tsv --out "$out" --json

    # Rust 2021 accepts the emitted #[link_section] spelling without any edits.
    "${pin[@]}" rustc --edition=2021 "${opts[@]}" --crate-type=rlib --crate-name pare \
        "$src/pare_lib.rs" --out-dir "$out"
    "${pin[@]}" rustc --edition=2024 "${opts[@]}" "$src/main.rs" \
        --extern "pare=$out/libpare.rlib" -o "$out/bench"
    "${pin[@]}" python3 -B "$src/audit.py" --linked
    printf 'Load before benchmark: '
    cat /proc/loadavg
} | tee "$out/environment.txt" >&2

cd "$src"
taskset -c "$BENCH_CPU" .build/bench | tee .build/results.tsv
printf 'Load after benchmark: ' | tee -a .build/environment.txt >&2
cat /proc/loadavg | tee -a .build/environment.txt >&2
date -Is | tee -a .build/environment.txt >&2
