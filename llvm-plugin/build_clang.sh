#!/bin/bash
# Build libpare_clang_guard.so against rustc's own libLLVM, the one that `opt` in the same archive loads.
# Usage: build_clang.sh [output directory]
#
# The other plugins are the ones that rustc loads as well: build.sh (contracts) and build_x86_lower.sh (kernels). They are not
# built differently for C. The clang that makes the IR comes from tools/pare_clang/fetch_clang.sh.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HERE/../target/pare-clang}
DEV=$("$HERE/fetch_headers.sh")
SYSROOT=$(rustc --print sysroot)
LIB=libLLVM.so.23.1-rust-1.99.0-nightly
mkdir -p "$OUT"

SO=$OUT/libpare_clang_guard.so
# ABI: see build_x86_lower.sh
FLAGS=(-std=c++17 -O2 -fPIC -shared -fno-exceptions -fno-rtti -fvisibility=hidden
  -D_GNU_SOURCE -D_GLIBCXX_USE_CXX11_ABI=1 -D_GLIBCXX_ASSERTIONS
  -D__STDC_CONSTANT_MACROS -D__STDC_FORMAT_MACROS -D__STDC_LIMIT_MACROS
  -Wall -Wextra -isystem "$DEV/include")
KEY=$( { cat "$HERE/pare_clang_guard.cpp" "$0"; echo "${FLAGS[@]}"; sha256sum < "$DEV/include/llvm/Config/llvm-config.h"; } | sha256sum | cut -c1-64)
if [ -f "$SO" ] && [ "$(cat "$SO.key" 2>/dev/null)" = "$KEY" ]; then
  echo "$SO"
  exit 0
fi
"${CXX:-g++}" "${FLAGS[@]}" "$HERE/pare_clang_guard.cpp" -o "$SO.tmp" \
  -L"$SYSROOT/lib" -l:"$LIB" -Wl,--no-undefined -Wl,-z,now >&2
mv "$SO.tmp" "$SO"
echo "$KEY" > "$SO.key"
echo "$SO"
