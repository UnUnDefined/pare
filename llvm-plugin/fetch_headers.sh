#!/bin/bash
# Fetch the LLVM headers that match the pinned rustc, outside git.
#
# Source: the `rust-dev` component that rust-lang CI built together with this exact rustc. It holds
# the generated headers (llvm-config.h, abi-breaking.h, Intrinsics*.inc, *.def) and the same
# libLLVM the toolchain ships, so nothing is regenerated or guessed. The script refuses to continue
# unless the libLLVM in the archive is byte-identical to the one in the installed toolchain.
#
# CI artifacts expire (about 168 days). Keep the tarball, or set PARE_RUST_DEV_TARBALL to a copy.
set -euo pipefail

RUSTC_COMMIT=d453bdd8f092d099bc336f0bda4163f809ad18e0
LLVM_COMMIT=21cf28432798952d942bacc6bcee3a328faa3638   # gitlink of src/llvm-project at RUSTC_COMMIT
TARBALL_SHA256=7f36d678626f9b9ac2a9c7e7b3bbdbacfdef7a1ae1d33145b7e8c69efe2b60b4
NAME=rust-dev-nightly-x86_64-unknown-linux-gnu
URL=https://ci-artifacts.rust-lang.org/rustc-builds/$RUSTC_COMMIT/$NAME.tar.xz
LIB=libLLVM.so.23.1-rust-1.99.0-nightly

DEST=${PARE_LLVM_CACHE:-$HOME/.cache/pare-llvm-23.1-headers}
DEV=$DEST/rust-dev

have=$(rustc -vV | awk '/^commit-hash:/ {print $2}')
if [ "$have" != "$RUSTC_COMMIT" ]; then
  echo "fetch_headers: active rustc is $have, this plugin is pinned to $RUSTC_COMMIT" >&2
  exit 1
fi
SYSROOT=$(rustc --print sysroot)

STAMP=$DEV/.libllvm-verified

stamp_of() {
  [ -f "$DEV/lib/$LIB" ] && [ -f "$SYSROOT/lib/$LIB" ] && [ -f "$DEV/include/llvm/Support/VCSRevision.h" ] || return 1
  printf '%s|%s|%s|%s\n' "$RUSTC_COMMIT" "$LLVM_COMMIT" "$SYSROOT" \
    "$(stat -c '%s:%Y:%Z:%i' "$DEV/lib/$LIB" "$SYSROOT/lib/$LIB" "$DEV/include/llvm/Support/VCSRevision.h" | tr '\n' '|')"
}

check() {
  local cur
  cur=$(stamp_of) || return 1
  if [ -f "$STAMP" ] && [ "$(cat "$STAMP" 2>/dev/null)" = "$cur" ]; then
    return 0
  fi
  grep -q "$LLVM_COMMIT" "$DEV/include/llvm/Support/VCSRevision.h" || return 1
  cmp -s "$DEV/lib/$LIB" "$SYSROOT/lib/$LIB" || return 1
  local tmp="$STAMP.$$"
  if printf '%s\n' "$cur" > "$tmp" 2>/dev/null; then
    mv -f "$tmp" "$STAMP" 2>/dev/null || rm -f "$tmp" 2>/dev/null || true
  fi
}

if [ -f "$DEV/include/llvm/Config/llvm-config.h" ] && check; then
  echo "$DEV"
  exit 0
fi

mkdir -p "$DEST/dl"
TAR=${PARE_RUST_DEV_TARBALL:-$DEST/dl/rust-dev.tar.xz}
if [ ! -f "$TAR" ]; then
  curl -fL --retry 3 -o "$TAR.part" "$URL" >&2
  mv "$TAR.part" "$TAR"
fi
echo "$TARBALL_SHA256  $TAR" | sha256sum -c - >&2

mkdir -p "$DEV"
tar xJf "$TAR" -C "$DEV" --strip-components=2 "$NAME/rust-dev/include" "$NAME/rust-dev/lib" "$NAME/rust-dev/bin/opt" "$NAME/rust-dev/bin/llvm-config"
check || { echo "fetch_headers: headers or libLLVM do not match the installed toolchain" >&2; exit 1; }
echo "$DEV"
