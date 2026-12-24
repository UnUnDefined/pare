#!/bin/bash
# Build libpare_x86_ext.so against rustc's own libLLVM. Usage: build_x86_ext.sh [output directory]
# SANITIZE=1 builds the variant with ASan and UBSan that the tests load into LLVM's `opt`.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HERE/../target/pare-x86-ext}
DEV=$("$HERE/fetch_headers.sh")
SYSROOT=$(rustc --print sysroot)
LIB=libLLVM.so.23.1-rust-1.99.0-nightly
mkdir -p "$OUT"

SO=$OUT/libpare_x86_ext.so
SOURCE=$(sha256sum < "$HERE/pare_x86_ext.cpp" | cut -c1-64)
# ABI: flags are the ones llvm-config reports for this build (C++17, new libstdc++ string ABI, no
# RTTI, no exceptions). Linking the exact soname makes the loader refuse another LLVM version, and
# abi-breaking.h leaves an undefined DisableABIBreakingChecks that only a matching build defines.
FLAGS=(-std=c++17 -O2 -fPIC -shared -fno-exceptions -fno-rtti -fvisibility=hidden
  -D_GNU_SOURCE -D_GLIBCXX_USE_CXX11_ABI=1 -D_GLIBCXX_ASSERTIONS
  -D__STDC_CONSTANT_MACROS -D__STDC_FORMAT_MACROS -D__STDC_LIMIT_MACROS
  "-DPARE_SOURCE_KEY=\"$SOURCE\"" -Wall -Wextra -isystem "$DEV/include")
if [ "${SANITIZE:-0}" = 1 ]; then
  FLAGS+=(-g -fsanitize=address,undefined -fno-sanitize=vptr -fno-sanitize-recover=undefined)
fi
KEY=$( { cat "$HERE/pare_x86_ext.cpp" "$0"; echo "${FLAGS[@]}"; sha256sum < "$DEV/include/llvm/Config/llvm-config.h"; } | sha256sum | cut -c1-64)
if [ -f "$SO" ] && [ "$(cat "$SO.key" 2>/dev/null)" = "$KEY" ]; then
  echo "$SO"
  exit 0
fi
"${CXX:-g++}" "${FLAGS[@]}" "$HERE/pare_x86_ext.cpp" -o "$SO.tmp" \
  -L"$SYSROOT/lib" -l:"$LIB" -Wl,--no-undefined -Wl,-z,now >&2
mv "$SO.tmp" "$SO"
echo "$KEY" > "$SO.key"
echo "$SO"
