#!/usr/bin/env bash
# Run from a trusted checkout. Pass an upstream Rattle path to test AnTT.
set -euo pipefail
if [[ $# -gt 0 ]]; then upstream=$(realpath "$1"); fi
cd "$(dirname "$0")/.."
tools/check-discovery.sh
cargo fmt --manifest-path examples/synthesis/Cargo.toml --check
rustfmt --check --edition 2021 --config skip_children=true tools/synth_driver.rs
python3 tools/test_synth_smt.py -v
python3 tools/test_synthesis.py -v
python3 tools/test_specialize.py -v
python3 tools/test_compact_chart.py -v
python3 tools/test_scheduled_chart.py -v
if [[ $# -gt 0 ]]; then
    python3 proof/synthesis/check.py "$upstream"
fi
