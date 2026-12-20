#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
export LC_ALL=C
BENCH_CPU=${BENCH_CPU:-0}
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p .build
export TMPDIR="$PWD/.build"
flags=(-C opt-level=3 -C target-cpu=native --out-dir .build)
native=(rustc --edition=2024 "${flags[@]}")
fast=(taskset -c "$BENCH_CPU" ./target/release/pare-fast)
build() {
    "${native[@]}" --crate-type=rlib --crate-name native kernels.rs
    "${native[@]}" --crate-type=rlib --crate-name probe saxpy_probe.rs
    # The emitter's #[link_section] syntax requires an older edition. Leave
    # the validated source intact and isolate only the generated glue here.
    rustc --edition=2021 "${flags[@]}" --crate-type=rlib .build/verified.rs
    "${native[@]}" --crate-name tsvc main.rs --extern native=.build/libnative.rlib \
        --extern verified=.build/libverified.rlib --extern probe=.build/libprobe.rlib
}

# Keep stdout exclusively for the 41 machine-readable RESULT rows.
{
    [[ $BENCH_CPU =~ ^[0-9]+$ ]] || { echo 'BENCH_CPU must be a logical CPU number'; exit 1; }
    taskset -c "$BENCH_CPU" true
    echo "TSVC | BENCH_CPU=$BENCH_CPU | $(date -u +%FT%TZ)"
    git rev-parse HEAD
    rustc -vV
    objdump --version | head -n 1
    rustc -C target-cpu=native --print cfg > .build/cfg
    for feature in 'target_arch="x86_64"' 'target_os="linux"' 'target_feature="avx2"'; do
        grep -Fxq "$feature" .build/cfg || { echo "Required cfg missing: $feature"; exit 1; }
    done
    (
        cd ../..
        here=benchmarks/official_tsvc
        sha256sum ./target/release/pare-fast certs/pare_certs.tsv "$here/kernels.rs"
        "${fast[@]}" --verify-all
        "${fast[@]}" "$here/kernels.rs" --out "$here/.build/pare"
        "${fast[@]}" "$here/saxpy_probe.rs" --out "$here/.build/probe"
    )
    python3 -B audit.py prepare
    TIMEFORMAT='rustc build (all crates and link), wall time %3R s'
    time build
    objdump -d -C -M intel --no-show-raw-insn .build/tsvc > .build/binary.asm
    python3 -B audit.py inspect
    taskset -c "$BENCH_CPU" .build/tsvc > .build/pairs.tsv
} >&2
python3 -B results.py > .build/results.tsv
cat .build/results.tsv
