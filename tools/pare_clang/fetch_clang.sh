#!/bin/bash
# Fetch a clang of the LLVM series that the plugins are built for, outside git and without root. Prints its directory.
#
# Source: the official release archive of the LLVM project on GitHub. Only the compiler, its headers and its runtime
# library are unpacked, about 5% of the archive. The IR that this clang writes is read by the `opt` that belongs to the
# pinned rustc (LLVM 23.1 as well, see llvm-plugin/fetch_headers.sh), because that is the LLVM the plugins link against.
#
# PARE_CLANG_CACHE: where it goes, ~/.cache/pare-clang if not given. PARE_CLANG_TARBALL: a copy of the archive.
set -euo pipefail

VERSION=23.1.0
NAME=LLVM-$VERSION-Linux-X64
SHA256=18da30f77f475688a18f7704d23f9f155ae007ed9922dbed6850a9419d9fec8c   # as GitHub publishes it for the release asset
URL=https://github.com/llvm/llvm-project/releases/download/llvmorg-$VERSION/$NAME.tar.xz

DEST=${PARE_CLANG_CACHE:-$HOME/.cache/pare-clang}
HOME_=$DEST/clang-$VERSION

if [ -f "$HOME_/.complete" ] && "$HOME_/bin/clang" --version 2>/dev/null | grep -q "clang version $VERSION"; then
  echo "$HOME_"
  exit 0
fi

mkdir -p "$DEST/dl"
TAR=${PARE_CLANG_TARBALL:-$DEST/dl/$NAME.tar.xz}
if [ ! -f "$TAR" ]; then
  curl -fL --retry 5 -C - -sS -o "$TAR.part" "$URL" >&2
  echo "$SHA256  $TAR.part" | sha256sum -c --quiet - >&2 || { rm -f "$TAR.part"; echo "fetch_clang: the download was damaged and is removed, start again" >&2; exit 1; }
  mv "$TAR.part" "$TAR"
fi
echo "$SHA256  $TAR" | sha256sum -c - >&2

mkdir -p "$HOME_"
tar xJf "$TAR" -C "$HOME_" --strip-components=1 --wildcards --no-wildcards-match-slash \
  "$NAME/bin/clang" "$NAME/bin/clang++" "$NAME/bin/clang-[0-9]*" >&2
tar xJf "$TAR" -C "$HOME_" --strip-components=1 "$NAME/lib/clang" >&2
"$HOME_/bin/clang" --version | grep -q "clang version $VERSION" || { echo "fetch_clang: the unpacked clang does not run" >&2; exit 1; }
touch "$HOME_/.complete"
echo "$HOME_"
