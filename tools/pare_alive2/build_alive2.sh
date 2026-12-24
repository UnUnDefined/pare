#!/bin/bash
# Build alive-tv against the LLVM 23.1 that rustc ships, without root and without LLVM's CMake files.
#
#   tools/pare_alive2/build_alive2.sh [directory]        default: ~/.cache/pare-alive2
#
# Two things are unusual here. rustc's libLLVM has no RTTI, and Alive2 insists on it: the few typeinfo symbols that the
# linker misses are made up below. They are only ever looked at by a dynamic_cast or a catch of an LLVM class, and Alive2 has none.
# And every compiler runs under pare_slot.py, one slot each, because more than six busy cores stop this machine.
set -euo pipefail
OUT=${1:-$HOME/.cache/pare-alive2}
COMMIT=a68009c # 2026-07-23, the last one before Alive2 followed LLVM trunk away from release 23
DEV=$HOME/.cache/pare-llvm-23.1-headers/rust-dev
Z3=${PARE_Z3:-$(ls -d "$HOME"/envs/simd-bridge/lib/python3*/site-packages/z3 | head -1)}
SLOT=${PARE_SLOT:-/home/micah/work/pare-ood/pare_slot.py}
LLVM=libLLVM.so.23.1-rust-1.99.0-nightly
mkdir -p "$OUT"
cd "$OUT"
[ -x bin/alive-tv ] && [ "$(cat bin/commit 2>/dev/null)" = "$COMMIT, libstdc++ first" ] && { echo "$OUT/bin/alive-tv"; exit 0; }

[ -d alive2 ] || git clone -q --filter=blob:none https://github.com/AliveToolkit/alive2.git alive2
git -C alive2 checkout -q "$COMMIT"
if ! command -v re2c > /dev/null && [ ! -x re2c-deb/root/usr/bin/re2c ]; then
  mkdir -p re2c-deb
  (cd re2c-deb && apt-get download re2c > /dev/null && dpkg -x re2c_*.deb root)
fi
mkdir -p obj gen/tools bin
echo "#define ALIVE_VERSION_MACRO \"$COMMIT\"" > gen/version_gen.h

FLAGS=(-std=c++20 -O1 -fPIC -fexceptions -w -DNO_REDIS_SUPPORT -DNDEBUG -D_GNU_SOURCE -D_GLIBCXX_USE_CXX11_ABI=1
  -D__STDC_CONSTANT_MACROS -D__STDC_FORMAT_MACROS -D__STDC_LIMIT_MACROS
  -I"$OUT/alive2" -I"$OUT/gen" -isystem "$Z3/include" -isystem "$DEV/include")
export SLOT
printf '%s\n' "${FLAGS[@]}" > obj/flags
one() { # compiles one file, if it is not there yet
  O=obj/$(echo "$1" | tr / _).o
  [ -f "$O" ] && exit 0
  mapfile -t F < obj/flags
  "$SLOT" -- g++ "${F[@]}" -c "alive2/$1" -o "$O.tmp" && mv "$O.tmp" "$O"
}
export -f one
(cd alive2 && ls ir/*.cpp smt/*.cpp util/*.cpp tools/transform.cpp llvm_util/*.cpp tools/alive-tv.cpp) | grep -v "util/parallel" |
  xargs -P "${PARE_ALIVE_JOBS:-3}" -I{} bash -c 'one {}'

# libstdc++ comes first: rustc's libLLVM exports a copy of its own, and Z3 crashes with half of each.
link() { "$SLOT" -- g++ obj/*.o "$@" -Wl,--no-as-needed -lstdc++ -o bin/alive-tv.tmp -L"$DEV/lib" -l:"$LLVM" -L"$Z3/lib" -lz3 -lz -lpthread -Wl,-rpath,"$DEV/lib:$Z3/lib"; }
rm -f obj/typeinfo.o
if ! link 2> obj/link.txt; then
  grep -o "typeinfo for llvm::[A-Za-z_:0-9<> ,*&()]*" obj/link.txt | sort -u > obj/missing.txt || true
  grep -oE "_ZTIN?[A-Za-z0-9_]+" <(nm -u obj/*.o | sort -u) | grep "llvm" | sort -u > obj/names.txt || true
  { echo '.section .data.rel.ro,"aw"'
    while read -r S; do # a class without bases, by the C++ ABI
      echo ".weak $S; .balign 8; $S: .quad _ZTVN10__cxxabiv117__class_type_infoE+16; .quad 1f"
      echo ".pushsection .rodata; 1: .asciz \"${S#_ZTI}\"; .popsection"
    done < obj/names.txt
    echo '.section .note.GNU-stack,"",@progbits'; } > obj/typeinfo.s
  g++ -c obj/typeinfo.s -o obj/typeinfo.o
  link || { head -40 obj/link.txt >&2; exit 1; }
fi
mv bin/alive-tv.tmp bin/alive-tv
echo "$COMMIT, libstdc++ first" > bin/commit
echo "$OUT/bin/alive-tv"
