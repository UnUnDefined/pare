#!/usr/bin/env python3
"""X1: which proved one-instruction covers did LLVM miss in the code that runs?

    python3 -B tools/pare_opt_x86/covers.py        (after `pare_bench/runtime_bench.py` and `bench_x86.py --steps count,wall`)

Layer 1 proves that values of hot functions are covered by one instruction or a short idiom (`isa_cover`). A rewrite is only
worth writing if rustc -C target-cpu=native does not use that instruction already. For every proved cover this looks up the
function in the native program without the plugin, disassembles it and asks whether the instruction is there. The answer is
about the function, not the exact place: "missed" is certain, "there" may stand for another use of the same instruction.
"""
import collections
import functools
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools", ROOT / "tools/pare_bench"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from pare_opt_x86 import bench_x86  # noqa: E402

# spec of isa.py -> instructions that count as "LLVM has done it", as a pattern on mnemonics
DONE = {"popcnt": "popcnt|vpopcnt", "tzcnt": "tzcnt|bsf", "lzcnt": "lzcnt|bsr", "bswap": "bswap|movbe|v?pshufb", "rol": "ro[lr]x?|sh[lr]d|v?pshuf|v?psll", "andn": "andn|v?pandn", "blsi": "blsi",
        "blsr": "blsr", "blsmsk": "blsmsk", "bzhi": "bzhi|and|movz", "bextr": "bextr|sh[rl]x?|movz|and", "pext": "pext|v?pmadd|v?pmovmsk", "pdep": "pdep|v?pshufb", "mulx": "mulx?|imul",
        "adc": "adcx?|adox", "adc_carry": "adcx?|adox|setb|setae", "sbb": "sbb", "sbb_borrow": "sbb|setb|setae", "add_sat": "v?padds|v?paddus|cmov|sbb|sar", "sub_sat": "v?psubs|v?psubus|cmov|sbb",
        "min": "v?pmin|cmov", "max": "v?pmax|cmov", "abs": "v?pabs|cmov|neg", "cmov": "cmov|v?pblend|v?blend|set", "pclmulqdq": "v?pclmul", "pmaddubsw": "v?pmaddub|v?pmaddwd|lea", "pmaddwd": "v?pmaddwd",
        "psadbw": "v?psadbw", "psadbw_zero": "v?psadbw", "pavg": "v?pavg", "paddb": "v?padd|add|lea", "psubb": "v?psub|sub", "any_byte_equal": "v?pcmpeq|setb|sete", "any_byte_high": "v?pmovmsk|test|and",
        "pmovmskb": "v?pmovmsk", "in_range": "cmp|v?pmin|set", "bt": "bt", "pshufb": "v?pshufb", "pshufb_pair": "v?pshufb", "vpternlog": "vpternlog|andn|xor|and|or", "crc32": "crc32", "absdiff": "v?psubus|cmov"}
LACKS = {"vpternlog"}  # needs AVX-512, which this processor does not have


@functools.lru_cache(None)
def code(split):
    """normalised function name -> set of mnemonics, in the native program without the plugin"""
    path = bench_x86.binary(split, "plain", "wall")
    out, now = collections.defaultdict(set), None
    text = subprocess.run(["objdump", "-d", "--no-show-raw-insn", "-M", "intel", path], capture_output=True, text=True, check=True).stdout
    for line in text.splitlines():
        if line.endswith(">:"):
            now = bench_x86.plain_name(line.split("<", 1)[1][:-2])
        elif now and "\t" in line:
            out[now].add(line.split("\t", 1)[1].replace("{vex}", "").split()[0])
    return out


def specs(row):
    """The instructions that proved covers of a region name."""
    return {p["claim"]["op"] for p in row["proofs"] if p["by"] == "isa_cover" and p["says"] == "Cover"}


def survey():
    """[(spec, split, function, state)] for every proved cover"""
    store, seen, out = bench_x86.rb.OUT / "proofs", set(), []
    for f in sorted(store.iterdir()):
        row = json.loads(f.read_text())
        name = bench_x86.plain_name(row["region"].split("#")[0])
        for s in specs(row):
            if (s, name) in seen:
                continue
            seen.add((s, name))
            where = [split for split in ("train", "val") if name in code(split)]
            if not where:
                out.append((s, "", name, "inlined"))
                continue
            there = any(re.match(DONE.get(s, s), m) for m in code(where[0])[name])
            out.append((s, where[0], name, "no such instruction here" if s in LACKS else "there" if there else "missed"))
    return out


def main():
    rows, count = survey(), collections.defaultdict(collections.Counter)
    for s, _, _, state in rows:
        count[s][state] += 1
    print(f"{'cover':16} {'there':>6} {'missed':>7} {'inlined away':>13}")
    for s, c in sorted(count.items(), key=lambda x: -sum(x[1].values())):
        print(f"{s:16} {c['there']:6} {c['missed']:7} {c['inlined']:13}" + ("   not on this processor" if c["no such instruction here"] else ""))
    for s, split, name, state in rows:
        if state == "missed":
            print(f"missed: {s:14} {split:5} {name[-120:]}")
    (bench_x86.OUT / "covers.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
