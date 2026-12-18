#!/usr/bin/env bash
# Requires a trusted checkout of the specified Rattle release, rustup, and cc.
# Use sparse checkout if desired (see README). No downloaded checker binaries.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
rev=$(cd "$root/tools" && python3 -c 'from proof import REV; print(REV)')
cd "${1:?Pass the path to your upstream Rattle checkout}"
if [[ "$(git rev-parse HEAD)" != "$rev" || -n "$(git status --porcelain)" ]]; then
    echo "Expected a clean checkout of $rev" >&2
    exit 1
fi
cd antt
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS CARGO_TARGET_DIR
# Avoid full LTO in small environments. Retain upstream overflow checks.
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_PROFILE_RELEASE_OPT_LEVEL=1 CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true
cargo build --locked --release -p antt -p antt-core -j "${JOBS:-4}"
