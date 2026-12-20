#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PATH="$HOME/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
export BENCH_CPU=${BENCH_CPU:-0}
[[ "$BENCH_CPU" =~ ^[0-9]+$ ]] || { echo "Expected a single logical CPU" >&2; exit 2; }
pin=(taskset -c "$BENCH_CPU")
export RUSTFLAGS="-C target-cpu=native"
export CARGO_TARGET_DIR="$PWD/target" CARGO_HOME="$PWD/target/cargo-home" TMPDIR="$PWD/target/tmp"
unset PROFILE_PARSER CARGO_ENCODED_RUSTFLAGS GMON_OUT_PREFIX
mkdir -p "$TMPDIR" "$CARGO_HOME" target/emitted
exec 9>target/run.lock
flock -n 9 || { echo "Shootout already running" >&2; exit 1; }

{
    date -Is
    git rev-parse HEAD
    uname -srmo
    LC_ALL=C lscpu | grep -E '^(Model name|L3 cache|Hypervisor vendor):'
    echo "BENCH_CPU=$BENCH_CPU RUSTFLAGS=$RUSTFLAGS"
    rustc -Vv
    cargo -V
    sha256sum ../../target/release/pare-fast ../../certs/pare_certs.{tsv,json} \
        Cargo.{toml,lock} src/*.rs run.sh *.py
    "${pin[@]}" ../../target/release/pare-fast --verify-all
    "${pin[@]}" python3 -B audit.py
    if [[ "${PROFILE:-0}" == 1 ]]; then
        cargo rustc --release --locked -- -C link-arg=-pg
        "${pin[@]}" python3 -B profile_parsers.py > target/profile.tsv
        echo "Parser samples in target/profile.tsv"
    fi
    cargo build --release --locked
    "${pin[@]}" python3 -B audit.py --linked
    sha256sum target/release/real-crates-shootout
    printf 'Load before timing '
    cat /proc/loadavg
} | tee target/environment.txt >&2

"${pin[@]}" target/release/real-crates-shootout > target/samples.tsv
{ printf 'Load after timing '; cat /proc/loadavg; date -Is; } | tee -a target/environment.txt >&2
python3 -B summarize.py > target/results.tsv
cat target/results.tsv
cat target/summary.md >&2
