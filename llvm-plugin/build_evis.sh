#!/bin/bash
# Build libevis.so, the one LLVM plugin, against rustc's own libLLVM.
#
#   build_evis.sh [output directory]          target/evis/libevis.so if not given. Prints its path, everything else goes to stderr
#   build_evis.sh --pch-only                  only make the precompiled header, or find it. Prints its path
#   build_evis.sh --compile-only FILE.cpp ..  compile these files against the frozen headers, throw the objects away. For a track that works
#                                             while the files of the others do not exist yet
#
#   SANITIZE=1          with ASan and UBSan, into <output directory>/asan/libevis.so. EVIS_ASAN=1 is the same
#   EVIS_BUILD_JOBS     compilers at once. Else EVIS_WORKERS, else PARE_WORKERS, else 1. Never more than 4, nor more than the slots of the gate
#   EVIS_CPP_CACHE      ~/.cache/evis-cpp-obj, shared by all worktrees: pch/<key>/evis_pch.h.gch, obj/<file>-<key of its headers>-<its hash>.o
#   EVIS_WERROR=0       with --compile-only: warnings are only shown
#
# Beside libevis.so stand three keys, 64 hex digits each:
#   libevis.so.key          everything. If it is right, nothing is built
#   libevis.so.extract_key  only what decides how contracts read: src/*, evis_contract.*, evis_common.*, flags, compiler, llvm-config.h
#   libevis.so.lower_key    everything under evis/ but evis_contract.*, and flags, compiler, llvm-config.h
set -euo pipefail
shopt -s nullglob
export LC_ALL=C
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
START=$EPOCHREALTIME

# The version of the kernels of Engine B that are written in LLVM IR. Raise it when one of them computes something else, see evis_digests.h.
SEQ_IR=ir-2

die() { echo "build_evis: $*" >&2; exit 1; }
since() { awk -v a="$1" -v b="$EPOCHREALTIME" 'BEGIN { printf "%.1f s", b - a }'; }
hash() { sha256sum | cut -c1-64; }

MODE=build OUT= FILES=()
while [ $# -gt 0 ]; do
  case $1 in
    --pch-only) MODE=pch ;;
    --compile-only) MODE=compile; shift; FILES=("$@"); break ;;
    -h | --help) sed -n '2,/^set /{/^set /d;s/^# \{0,1\}//;p}' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*) die "no such option: $1" ;;
    *) [ -z "$OUT" ] || die "more than one output directory"; OUT=$1 ;;
  esac
  shift
done
[ $MODE != compile ] || [ ${#FILES[@]} -gt 0 ] || die "--compile-only needs a file"

JOBS=${EVIS_BUILD_JOBS:-${EVIS_WORKERS:-${PARE_WORKERS:-1}}}
[[ $JOBS =~ ^[1-9][0-9]?$ ]] || die "not a number of compilers: $JOBS"
if [ -n "${EVIS_SLOT_TICKET:-}" ] && [[ ${EVIS_WORKERS:-} =~ ^[1-9][0-9]?$ ]] && ((EVIS_WORKERS < JOBS)); then
  JOBS=$EVIS_WORKERS # the gate has granted this many
fi
((JOBS <= 4)) || JOBS=4

DEV=$("$HERE/fetch_headers.sh")
CXX_=${CXX:-g++}
CACHE=${EVIS_CPP_CACHE:-$HOME/.cache/evis-cpp-obj}
mkdir -p "$CACHE/pch" "$CACHE/obj" "$CACHE/bin"

# ABI: flags are the ones llvm-config reports for this build (C++17, new libstdc++ string ABI, no RTTI, no exceptions).
# No path of a worktree may stand here, or no two worktrees would share an object.
FLAGS=(-std=c++17 -O2 -fPIC -fno-exceptions -fno-rtti -fvisibility=hidden
  -D_GNU_SOURCE -D_GLIBCXX_USE_CXX11_ABI=1 -D_GLIBCXX_ASSERTIONS
  -D__STDC_CONSTANT_MACROS -D__STDC_FORMAT_MACROS -D__STDC_LIMIT_MACROS
  -Wall -Wextra -Werror)
SAN=()
if [ "${SANITIZE:-${EVIS_ASAN:-0}}" = 1 ]; then
  SAN=(-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize=vptr -fno-sanitize-recover=undefined)
fi
FLAGS+=("${SAN[@]}")
SYS=(-isystem "$DEV/include")
INC=(-I"$HERE/evis" -I"$HERE" -ffile-prefix-map="$HERE"=llvm-plugin) # not hashed: these paths leave no trace in an object

# -- what everything is made of -------------------------------------------------------------------------------------

declare -A SUM # file under llvm-plugin -> its hash, as it was when this script started
while read -r H N; do SUM[$N]=$H; done < <(cd "$HERE" && sha256sum include/evis_pch.h src/*.cpp src/*.h evis/*.cpp evis/*.h evis/*.inc build_evis.sh)

LLVM_CONFIG=$(hash < "$DEV/include/llvm/Config/llvm-config.h")
names() { local N; for N in "$@"; do echo "$N ${SUM[$N]:-absent}"; done; }
key() { local B=$1; shift; { echo "$B"; names "$@"; } | hash | cut -c1-16; }

K_BASE=$({ printf '%s\n' "${FLAGS[@]}" "$DEV"; "$CXX_" --version; "$CXX_" -dumpmachine; echo "$LLVM_CONFIG"
           hash < "$DEV/include/llvm/Support/VCSRevision.h"; names include/evis_pch.h; } | hash | cut -c1-16)

# Every file belongs to a group, and its object is named after the headers that this group may include. compile_one makes sure that it includes no others.
H_SRC=($(cd "$HERE" && echo src/*.h))
H_COMMON=(evis/evis_common.h evis/evis_digests.h)
H_CONTRACT=("${H_COMMON[@]}" "${H_SRC[@]}" evis/evis_contract.h)
H_VEC=("${H_COMMON[@]}" evis/evis_vec.h evis/evis_vec_ir.h)
[ ! -f "$HERE/evis/evis_vec_kernels.inc" ] || H_VEC+=(evis/evis_vec_kernels.inc)
H_VEC+=(evis/evis_vec_fission.h)
H_SEQ=("${H_COMMON[@]}" evis/evis_seq.h evis/evis_seq_byterun.h evis/evis_seq_bitclosed.h evis/evis_seq_kernels.inc)
H_HINTS=("${H_COMMON[@]}" evis/evis_hints.h)
H_PLUGIN=("${H_COMMON[@]}" evis/evis_contract.h evis/evis_vec.h evis/evis_seq.h evis/evis_hints.h)
K_SRC=$(key "$K_BASE" "${H_SRC[@]}")
K_COMMON=$(key "$K_BASE" "${H_COMMON[@]}")
K_CONTRACT=$(key "$K_COMMON" "${H_CONTRACT[@]}")
K_VEC=$(key "$K_COMMON" "${H_VEC[@]}")
K_SEQ=$(key "$K_COMMON" "${H_SEQ[@]}")
K_HINTS=$(key "$K_COMMON" "${H_HINTS[@]}")
K_PLUGIN=$(key "$K_COMMON" "${H_PLUGIN[@]}")

group() { # file under llvm-plugin -> its group. Nothing for a file that is not part of the plugin
  case $1 in
    src/*.cpp) echo SRC ;;
    evis/evis_common.cpp | evis/evis_plan.cpp | evis/evis_loop_utils.cpp | evis/evis_digests.cpp) echo COMMON ;;
    evis/evis_contract*.cpp) echo CONTRACT ;;
    evis/evis_vec*.cpp) echo VEC ;;
    evis/evis_seq*.cpp) echo SEQ ;;
    evis/evis_hints*.cpp | evis/evis_clang_guard*.cpp) echo HINTS ;;
    evis/evis_plugin.cpp) echo PLUGIN ;;
  esac
}

# -- the cache ------------------------------------------------------------------------------------------------------

# All builds hold this lock together. Only when nobody holds it, old files are thrown away.
exec 7>> "$CACHE/gc.lock"
flock -s 7
sweep() { # once a day, what nobody has used for two weeks
  [ -z "$(find "$CACHE/gc.stamp" -mtime -1 2> /dev/null)" ] || return 0
  flock -u 7
  flock -n -x 7 || return 0
  touch "$CACHE/gc.stamp"
  find "$CACHE/obj" "$CACHE/pch" -type f -mtime +14 -delete
  find "$CACHE/pch" -mindepth 1 -type d -empty -delete
}

PCH=$CACHE/pch/$K_BASE/evis_pch.h
make_pch() {
  if [ -f "$PCH.gch" ] && [ -f "$PCH" ]; then
    touch -c "$PCH.gch" "$PCH"
    return
  fi
  local T0=$EPOCHREALTIME T=$PCH.tmp.$$
  mkdir -p "$(dirname "$PCH")"
  exec 8>> "$PCH.lock"
  flock 8
  if ! [ -f "$PCH.gch" ]; then # nobody else made it while we waited
    cp "$HERE/include/evis_pch.h" "$T"
    [ "$(hash < "$T")" = "${SUM[include/evis_pch.h]}" ] || { rm -f "$T"; die "evis_pch.h changed while it was read, try again"; }
    mv "$T" "$PCH" # the compiler takes evis_pch.h.gch in place of the file beside it
    "$CXX_" "${FLAGS[@]}" "${SYS[@]}" -x c++-header "$PCH" -o "$T.gch" >&2 || { rm -f "$T.gch"; die "the precompiled header does not compile"; }
    mv "$T.gch" "$PCH.gch"
    echo "build_evis: precompiled header in $(since "$T0"), $(du -h "$PCH.gch" | cut -f1)" >&2
  fi
  flock -u 8
}
# If the compiler does not want the precompiled header it says so and reads the text.
WITH_PCH=(-include "$PCH" -Winvalid-pch -Wno-error=invalid-pch)

# Compiles $1 into $2 with the flags behind $3. $3 is a group, or - for a file that may include anything. An object only gets its name if all it was
# made of is still what the name says: files are edited while builds run, and the cache is shared.
compile_one() {
  local S=$1 O=$2 G=$3 T=$2.tmp.$BASHPID D REL Bad=
  shift 3
  "$CXX_" "${FLAGS[@]}" "${INC[@]}" "${SYS[@]}" "$@" -MMD -MF "$T.d" -c "$S" -o "$T" >&2 || { rm -f "$T" "$T.d"; return 1; }
  if [ "$G" != - ]; then
    local -n Allowed=H_$G
    while read -r D; do
      REL=$(realpath -m --relative-to="$HERE" "$D")
      case $REL in ../* | /*) continue ;; esac # LLVM, the system, the precompiled header, the generated file
      if [ "$(hash < "$D")" != "${SUM[$REL]:-}" ]; then
        Bad="$REL changed during the build, try again"
      elif [[ $REL != *.cpp && " ${Allowed[*]} " != *" $REL "* ]]; then
        Bad="$S includes $REL, but its group $G in build_evis.sh does not list that header, so an edit of it would go unnoticed"
      elif [[ $REL == *.cpp && $REL != "$(realpath -m --relative-to="$HERE" "$S")" ]]; then
        Bad="$S includes the source file $REL"
      fi
    done < <(tr -s '\\\n ' '\n' < "$T.d" | grep '^/' | grep -v ':$' | sort -u)
  fi
  rm -f "$T.d"
  [ -z "$Bad" ] || { rm -f "$T"; echo "build_evis: $Bad" >&2; return 1; }
  mv "$T" "$O"
}
compile_cached() { # the same, unless somebody else is making this very object right now
  exec 8>> "$2.lock"
  flock 8
  [ -f "$2" ] || compile_one "$@"
}

RUNNING=0 FAILED=0
start() { # a command in the background, at most $JOBS at once
  ((RUNNING < JOBS)) || { wait -n || FAILED=1; RUNNING=$((RUNNING - 1)); }
  "$@" &
  RUNNING=$((RUNNING + 1))
}
finish() {
  while ((RUNNING)); do
    wait -n || FAILED=1
    RUNNING=$((RUNNING - 1))
  done
}

# -- only a part ----------------------------------------------------------------------------------------------------

if [ $MODE = pch ]; then
  make_pch
  echo "$PCH.gch"
  sweep
  exit 0
fi

if [ $MODE = compile ]; then
  make_pch
  TMP=$(mktemp -d)
  trap 'rm -rf "$TMP"' EXIT
  MORE=()
  [ "${EVIS_WERROR:-1}" = 1 ] || MORE=(-Wno-error)
  try_one() {
    local T0=$EPOCHREALTIME G
    G=$(group "$(realpath -m --relative-to="$HERE" "$1")")
    compile_one "$1" "$2" "${G:--}" "${WITH_PCH[@]}" "${MORE[@]}" || { echo "FAILED $1" >&2; return 1; }
    echo "ok $1 $(since "$T0")" >&2
  }
  N=0
  for S in "${FILES[@]}"; do
    [ -f "$S" ] || die "no such file: $S"
    N=$((N + 1))
    start try_one "$(realpath "$S")" "$TMP/$N.o"
  done
  finish
  exit $FAILED
fi

# -- all of it ------------------------------------------------------------------------------------------------------

[ -f "$HERE/evis/evis_plugin.cpp" ] || die "evis/evis_plugin.cpp does not exist yet. Until the tracks are merged use --compile-only"
OUT=$(realpath -m "${OUT:-$HERE/../target/evis}")
[ ${#SAN[@]} = 0 ] || OUT=$OUT/asan
SO=$OUT/libevis.so
SOURCES=($(cd "$HERE" && echo src/*.cpp evis/*.cpp))

KEY=$({ echo "$K_BASE"; names $(printf '%s\n' "${!SUM[@]}" | sort); } | hash)
if [ -f "$SO" ] && [ "$(cat "$SO.key" 2> /dev/null)" = "$KEY" ]; then
  echo "$SO"
  exit 0
fi
mkdir -p "$OUT/obj/gen"
exec 9>> "$OUT/build.lock"
flock 9
if [ -f "$SO" ] && [ "$(cat "$SO.key" 2> /dev/null)" = "$KEY" ]; then # somebody else has built it in the meantime
  echo "$SO"
  exit 0
fi
make_pch

# The hashes that a plan has to name. evis_digests.h says what goes into each.
GEN=$OUT/obj/gen/evis_digests.cpp
VEC_FILES=(evis/evis_vec.h evis/evis_vec.cpp evis/evis_vec_symbolic.cpp evis/evis_vec_pixel.cpp evis/evis_common.h evis/evis_loop_utils.cpp)
for S in $(cd "$HERE" && printf '%s\n' evis/evis_vec*.cpp evis/evis_vec*.inc evis/evis_vec_ir.h | sort); do # what else there is of Engine A. pare_opt_x86_ext/kernels.py does the same
  [[ " ${VEC_FILES[*]} " == *" $S "* ]] || VEC_FILES+=("$S")
done
VEC_KEY=$(names "${VEC_FILES[@]}" | sed 's|^evis/||' | hash)
SEQ_KEY=$({ cat "$HERE/evis/evis_seq_kernels.inc"; printf %s "$SEQ_IR"; } | hash)
cat > "$GEN.tmp" << EOF
// Made by llvm-plugin/build_evis.sh
#include "evis_digests.h"

namespace evis {
const char *evisVecSourceKey() { return "$VEC_KEY"; }
const char *evisSeqKernelDigest() { return "$SEQ_KEY"; }
const char *evisPluginBuildId() { return "$KEY"; }
} // namespace evis
EOF
cmp -s "$GEN.tmp" "$GEN" && rm "$GEN.tmp" || mv "$GEN.tmp" "$GEN"

OBJECTS=() MADE=0
for S in "${SOURCES[@]}"; do
  G=$(group "$S")
  [ -n "$G" ] || die "$S belongs to no group. Add it to group() in build_evis.sh"
  K=K_$G
  O=$CACHE/obj/$(basename "$S" .cpp)-${!K}-${SUM[$S]:0:16}.o
  OBJECTS+=("$O")
  if [ -f "$O" ]; then
    touch -c "$O"
  else
    MADE=$((MADE + 1))
    start compile_cached "$HERE/$S" "$O" "$G" "${WITH_PCH[@]}"
  fi
done
O=$CACHE/obj/evis_digests-$K_COMMON-$(hash < "$GEN" | cut -c1-16).o
OBJECTS+=("$O")
[ -f "$O" ] || start compile_cached "$GEN" "$O" COMMON # needs nothing of LLVM, and is faster without the header
finish
((FAILED == 0)) || die "not built"
COMPILED=$(since "$START")

# g++ looks for a program named ld.lld. The archive of LLVM has it as lld, which goes by the name it is called by.
LINK=()
if [ -x "$DEV/bin/lld" ]; then
  [ "$(readlink "$CACHE/bin/ld.lld" 2> /dev/null)" = "$DEV/bin/lld" ] || { ln -s "$DEV/bin/lld" "$CACHE/bin/ld.lld.$$" && mv -T "$CACHE/bin/ld.lld.$$" "$CACHE/bin/ld.lld"; }
  LINK=(-B"$CACHE/bin" -fuse-ld=lld)
fi
# Linking the exact soname makes the loader refuse another LLVM version, and abi-breaking.h leaves an undefined DisableABIBreakingChecks that only a
# matching build defines. One symbol goes out: -fvisibility=hidden alone leaves the templates of libstdc++ visible.
echo '{ global: llvmGetPassPluginInfo; local: *; };' > "$OUT/obj/gen/exports.map"
SYSROOT=$(rustc --print sysroot)
T0=$EPOCHREALTIME
"$CXX_" "${SAN[@]}" -shared "${OBJECTS[@]}" -o "$SO.tmp.$$" -L"$SYSROOT/lib" -l:libLLVM.so.23.1-rust-1.99.0-nightly \
  -Wl,--no-undefined -Wl,-z,now -Wl,-Bsymbolic-functions -Wl,--version-script="$OUT/obj/gen/exports.map" "${LINK[@]}" >&2 ||
  { rm -f "$SO.tmp.$$"; die "not linked"; }

put() { echo "$2" > "$1.tmp.$$" && mv "$1.tmp.$$" "$1"; }
rm -f "$SO.key" # from here to the last line the library and its keys do not belong together
mv "$SO.tmp.$$" "$SO"
put "$SO.extract_key" "$({ echo "$K_BASE"; echo "$LLVM_CONFIG"; names $(cd "$HERE" && echo src/*.cpp src/*.h evis/evis_contract.* evis/evis_common.*); } | hash)"
put "$SO.lower_key" "$({ echo "$K_BASE"; echo "$LLVM_CONFIG"; names $(cd "$HERE" && ls evis/*.cpp evis/*.h evis/*.inc | grep -v '^evis/evis_contract\.'); } | hash)"
put "$SO.key" "$KEY"
echo "build_evis: $MADE of ${#SOURCES[@]} files compiled after $COMPILED, linked in $(since "$T0"), $(since "$START") in all" >&2
echo "$SO"
sweep
