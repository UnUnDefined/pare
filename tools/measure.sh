#!/usr/bin/env bash
# Run after check.sh on a quiet Linux machine. Output is local to target/.
set -euo pipefail
cd "$(dirname "$0")/.."
unset CARGO_TARGET_DIR RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
out=target/measurement
mkdir -p "$out"
{
    rustc -Vv
    cargo -V
    uname -smr
    grep -m1 '^model name' /proc/cpuinfo
    grep '^Cpus_allowed_list' /proc/self/status
} > "$out/environment.txt"
for config in generic native; do
    flags=""
    if [[ $config = native ]]; then flags="-C target-cpu=native"; fi
    build="target/$config"
    RUSTFLAGS="$flags" cargo build --release --locked --example bench --target-dir "$build"
    elf="$build/release/examples/bench"
    python3 tools/verify.py "$elf" > "$out/$config.json"
    objdump -dC -Mintel "$elf" | sed -n \
        -e '/<simd_bridge::reference.*>:/,/^$/p' \
        -e '/<simd_bridge::add_scaled.*>:/,/^$/p' \
        -e '/<simd_bridge_add_scaled_avx2_v1>:/,/^$/p' > "$out/$config.asm"
    echo "$config RUSTFLAGS=$flags" | tee -a "$out/environment.txt"
    "$elf" --raw > "$out/$config.csv" 2> "$out/$config-pairs.csv" || {
        tail -n 5 "$out/$config-pairs.csv" >&2
        exit 1
    }
    cat "$out/$config.csv"
    if [[ $config = native ]]; then "$elf" --layout > "$out/layout.csv"; fi
done
python3 tools/screen.py "$out" | tee "$out/screen.md"
