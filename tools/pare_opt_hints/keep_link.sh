#!/bin/bash
# The linker for the benchmark programs: `cc`, and next to the program a copy of all that is needed to link it once more in
# another order. layouts.py does that. rustc deletes its object files, the libraries stay where they are.
set -euo pipefail
out=; last=
for a in "$@"; do
  [ "$last" = -o ] && out=$a
  last=$a
done
case $(basename "$out") in
  workloads*)
    keep=$out.relink
    rm -rf "$keep" && mkdir -p "$keep"
    n=0
    for a in "$@"; do
      if [[ $a == *.o && -f $a ]]; then
        n=$((n + 1)) && cp "$a" "$keep/$n.o" && a=$keep/$n.o
      elif [[ $a == @* ]]; then
        echo "keep_link.sh: cannot follow $a" >&2 && exit 1
      fi
      printf '%s\n' "$a"
    done > "$keep/args" ;;
esac
exec cc "$@"
