#!/bin/bash
# Build libpare_contract.so against rustc's own libLLVM. Usage: build.sh [output directory]
# PARE_BUILD_JOBS: compilers at once, 3 if not given.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HERE/../target/pare-contract}
DEV=$("$HERE/fetch_headers.sh")
SYSROOT=$(rustc --print sysroot)
LIB=libLLVM.so.23.1-rust-1.99.0-nightly
mkdir -p "$OUT"

SO=$OUT/libpare_contract.so
# ABI: flags are the ones llvm-config reports for this build (C++17, new libstdc++ string ABI, no
# RTTI, no exceptions). Linking the exact soname makes the loader refuse another LLVM version, and
# abi-breaking.h leaves an undefined DisableABIBreakingChecks that only a matching build defines.
FLAGS=(-std=c++17 -O2 -fPIC -fno-exceptions -fno-rtti -fvisibility=hidden
  -D_GNU_SOURCE -D_GLIBCXX_USE_CXX11_ABI=1 -D_GLIBCXX_ASSERTIONS
  -D__STDC_CONSTANT_MACROS -D__STDC_FORMAT_MACROS -D__STDC_LIMIT_MACROS
  -Wall -Wextra -isystem "$DEV/include")
# The modules of the plugin. The other plugins in this directory have files and build scripts of their own.
SOURCES=("$HERE/pare_contract.cpp" "$HERE"/src/*.cpp)
HEADERS=("$HERE"/src/*.h)
# Every source and header counts, by name and content, and so do the flags, this script and the compiler.
KEY=$( { cd "$HERE" && sha256sum pare_contract.cpp src/*.cpp src/*.h build.sh; echo "${FLAGS[@]}"; "${CXX:-g++}" --version
         sha256sum < "$DEV/include/llvm/Config/llvm-config.h"; } | sha256sum | cut -c1-64)
if [ -f "$SO" ] && [ "$(cat "$SO.key" 2>/dev/null)" = "$KEY" ]; then
  echo "$SO"
  exit 0
fi

# Objects are kept by the hash of what they were made from, so an edit of one module compiles one module.
OBJ=$OUT/obj
mkdir -p "$OBJ"
export CXX_=${CXX:-g++}
SHARED=$( { cat "${HEADERS[@]}"; echo "${FLAGS[@]}"; "$CXX_" --version; cat "$DEV/include/llvm/Config/llvm-config.h"; } | sha256sum | cut -c1-16)
OBJECTS=()
TODO=()
for S in "${SOURCES[@]}"; do
  O=$OBJ/$(basename "$S" .cpp)-$SHARED-$(sha256sum < "$S" | cut -c1-16).o
  OBJECTS+=("$O")
  [ -f "$O" ] || TODO+=("$S" "$O")
done
if [ ${#TODO[@]} -gt 0 ]; then
  printf '%s\0' "${TODO[@]}" | xargs -0 -n 2 -P "${PARE_BUILD_JOBS:-3}" bash -c \
    'S=${@: -2:1} O=${@: -1}; "$CXX_" "${@:1:$#-2}" -c "$S" -o "$O.$$" && mv "$O.$$" "$O"' _ "${FLAGS[@]}" >&2
fi
"$CXX_" "${FLAGS[@]}" -shared "${OBJECTS[@]}" -o "$SO.tmp" \
  -L"$SYSROOT/lib" -l:"$LIB" -Wl,--no-undefined -Wl,-z,now >&2
mv "$SO.tmp" "$SO"
echo "$KEY" > "$SO.key"
for O in "$OBJ"/*.o; do # what no source of today gives
  case " ${OBJECTS[*]} " in *" $O "*) ;; *) rm -f "$O" ;; esac
done
echo "$SO"
