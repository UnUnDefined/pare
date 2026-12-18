#!/usr/bin/env bash
# The discovery crate is separate so the SIMD library can still build offline.
set -euo pipefail
cd "$(dirname "$0")/.."
manifest=tools/discover/Cargo.toml
cargo fmt --manifest-path "$manifest" --check
cargo fmt --manifest-path examples/discovery/Cargo.toml --check
cargo clippy --manifest-path "$manifest" --target-dir target/discover --locked --all-targets -- -D warnings
cargo test --manifest-path "$manifest" --target-dir target/discover --locked
python3 tools/test_remarks.py -v
python3 tools/test_discovery.py -v
