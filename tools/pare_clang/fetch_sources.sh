#!/bin/bash
# Five small C and C++ libraries that other people wrote (MIT, zlib and public domain licences), pinned by commit and SHA-256, for
# bench_c.py. They are not copied into git. Prints the directory.
set -euo pipefail
DEST=${PARE_CLANG_CACHE:-$HOME/.cache/pare-clang}/sources-1
RAW=https://raw.githubusercontent.com

if [ ! -f "$DEST/.complete" ]; then
  mkdir -p "$DEST"
  cd "$DEST"
  get() { curl -fsSL --retry 5 --max-time 120 -o "$2.part" "$1" && echo "$3  $2.part" | sha256sum -c --quiet - >&2 && mv "$2.part" "$2"; }
  get $RAW/zserge/jsmn/25647e692c7906b96ffd2b05ca54c097948e879c/jsmn.h jsmn.h c04533e9181e1e33baceb0f55ac449b05145bb936e8c68cc77dfe0d8277514fb
  C=$RAW/DaveGamble/cJSON/6d9f2443ab071f86e5d9b43025a40929ec41c46c
  get $C/cJSON.c cJSON.c 607e756460fa0de37d20a7a9181f2de29c97bfb7ce5a0e6c2f548243836cd852
  get $C/cJSON.h cJSON.h 25b0145150d500498e4d209cec69c18c42cf818bffcc54690be3b895a2a16dee
  L=$RAW/lvandeve/lodepng/95678a980e3f3d5633fa4a58a8d3e7b3854d64ee
  get $L/lodepng.cpp lodepng.cpp e57210f585149d639533ed2d5f816400b3924544c244c641eed9adace1db4220
  get $L/lodepng.h lodepng.h 0af6855efe5ae33fabc342c1a5dc7866c39be5e23b69518c9a2cc9155db0808a
  A=$RAW/kokke/tiny-AES-c/23856752fbd139da0b8ca6e471a13d5bcc99a08d
  get $A/aes.c aes.c f7f78b44654efd3542b6886923dd05194286807ebcfeb078ea05d21fe901ee9e
  get $A/aes.h aes.h 9f74a4de3bd11621ff6e8fb9b352b060f699e6c1c67f81a22d104aacad61a23b
  get https://github.com/richgel999/miniz/releases/download/3.1.2/miniz-3.1.2.zip miniz.zip f0446d863f9c19926ad9483c523fdc42e42b8d4a6a431d27e09d49c79a140d9a
  python3 -I -m zipfile -e miniz.zip miniz.zip.d
  mv miniz.zip.d/miniz.c miniz.zip.d/miniz.h .
  echo '#include "jsmn.h"' > jsmn.c   # all of it is in the header
  touch .complete
fi
echo "$DEST"
