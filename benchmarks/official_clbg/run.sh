#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")"
export PATH="$HOME/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
export LC_ALL=C
BENCH_CPU=${BENCH_CPU:-0}
[[ $BENCH_CPU =~ ^[0-9]+$ ]] || { echo "BENCH_CPU must be one logical CPU" >&2; exit 2; }
pin=(taskset -c "$BENCH_CPU")
mkdir -p .build/pare
export TMPDIR="$PWD/.build"
flags=(-C opt-level=3 -C target-cpu=native)
pare=../../target/release/pare-fast
certs=../../certs/pare_certs.tsv

# Keep stdout exclusively for ten-column RESULT rows.
{
    echo "CLBG  CPU $BENCH_CPU  $(date -u +%FT%TZ)  $(git rev-parse HEAD)"
    rustc -Vv
    cfg=$(rustc --print cfg "${flags[@]}")
    for feature in 'target_arch="x86_64"' 'target_os="linux"' 'target_feature="avx2"' 'target_feature="bmi1"' 'target_feature="popcnt"'; do
        grep -Fxq "$feature" <<< "$cfg" || { echo "missing $feature" >&2; exit 1; }
    done
    "${pin[@]}" "$pare" --certs "$certs" --verify-all
    "${pin[@]}" "$pare" kernels.rs --certs "$certs" --out .build/pare
    python3 -I -B verify.py lock
    # Pare's unmodified modules emit bare link_section (pre-2024 syntax).
    # Only this generated library needs edition 2021.
    echo "rustc wall time for generated Pare library"
    time rustc --edition=2021 "${flags[@]}" --crate-type=rlib --crate-name=pare \
        .build/pare/lib.rs -o .build/libpare.rlib
    echo "rustc wall time for native kernels, shared harness and link"
    time rustc --edition=2024 "${flags[@]}" main.rs --extern pare=.build/libpare.rlib \
        --emit=asm,link --out-dir .build --crate-name clbg
    python3 -I -B verify.py link
} >&2
exec "${pin[@]}" .build/clbg
