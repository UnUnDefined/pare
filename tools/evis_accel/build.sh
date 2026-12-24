#!/bin/bash
# Builds target/evis_accel/libevis_accel.so with rustc alone: one file, no Cargo, no crates. Prints its path.
# EVIS_ACCEL_FLAGS adds flags, for example "-C target-cpu=native". EVIS_ACCEL_OUT is another place for the result.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${EVIS_ACCEL_OUT:-$here/../../target/evis_accel/libevis_accel.so}
mkdir -p "$(dirname "$out")"
# in a folder of its own, since rustc leaves parts next to the result and several workers may build at once. Then moved into
# place in one step: a process that has the old one loaded keeps it
work=$(mktemp -d "$(dirname "$out")/build.XXXXXX")
trap 'rm -rf "$work"' EXIT
rustc --edition 2024 --crate-type cdylib --crate-name evis_accel -C opt-level=3 -C panic=abort -C strip=symbols ${EVIS_ACCEL_FLAGS:-} -o "$work/new.so" "$here/src/lib.rs"
mv "$work/new.so" "$out"
echo "$out"
