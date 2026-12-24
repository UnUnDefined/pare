#!/bin/bash
# Build libpare_x86_parsers.so against rustc's own libLLVM. Usage: build_x86_parsers.sh [output directory] [more compiler flags]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HERE/../target/pare-x86-parsers}
DEV=$("$HERE/fetch_headers.sh")
SYSROOT=$(rustc --print sysroot)
LIB=libLLVM.so.23.1-rust-1.99.0-nightly
mkdir -p "$OUT"

SO=$OUT/libpare_x86_parsers.so
# The flags of build_x86_lower.sh, for its reasons. pare_x86_lower.cpp is included, so it is part of the key.
FLAGS=(-std=c++17 -O2 -fPIC -shared -fno-exceptions -fno-rtti -fvisibility=hidden
  -D_GNU_SOURCE -D_GLIBCXX_USE_CXX11_ABI=1 -D_GLIBCXX_ASSERTIONS
  -D__STDC_CONSTANT_MACROS -D__STDC_FORMAT_MACROS -D__STDC_LIMIT_MACROS
  -Wall -Wextra -isystem "$DEV/include" "${@:2}")
KEY=$( { cat "$HERE/pare_x86_parsers.cpp" "$HERE/pare_x86_lower.cpp" "$0"; echo "${FLAGS[@]}"; sha256sum < "$DEV/include/llvm/Config/llvm-config.h"; } | sha256sum | cut -c1-64)
if [ -f "$SO" ] && [ "$(cat "$SO.key" 2>/dev/null)" = "$KEY" ]; then
  echo "$SO"
  exit 0
fi
"${CXX:-g++}" "${FLAGS[@]}" "$HERE/pare_x86_parsers.cpp" -o "$SO.tmp" \
  -L"$SYSROOT/lib" -l:"$LIB" -Wl,--no-undefined -Wl,-z,now >&2
mv "$SO.tmp" "$SO"
echo "$KEY" > "$SO.key"
echo "$SO"
