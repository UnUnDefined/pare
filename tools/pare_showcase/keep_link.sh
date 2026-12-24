#!/bin/bash
# The linker for the showcase: `cc`, and next to the program a copy of what is needed to link it again with its functions in another
# order. rustc deletes its object files after the link, the libraries stay where they are.
set -euo pipefail
out=; last=
for a in "$@"; do
  [ "$last" = -o ] && out=$a
  last=$a
done
case $(basename "$out") in
  showcase*)
    keep=$out.relink
    mkdir -p "$keep"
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
