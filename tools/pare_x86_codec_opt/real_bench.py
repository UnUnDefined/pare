"""Two Train-50 dependency crates, rebuilt with and without the rewrite, on real streams.

The driver is not wired to this pass yet (that is Wave 2), so the experiment is
done at the IR level and says so: a small binary that depends on the crates is
built by cargo with one codegen unit per crate and `--emit=llvm-ir`; for each crate
of interest its IR is compiled twice by `pare-llvm compile-ll --verify`, once as
rustc emitted it and once rewritten, the object in a copy of the crate's rlib is
replaced, and cargo's own link line is run again.  The two binaries differ in
nothing but the rewritten loops and the kernels.

A third binary replaces each kernel by a counting stand-in, to report how often
and on how many bytes the fast path runs for a given input.

    python3 -m pare_x86_codec_opt.real_bench --project DIR --out real.json
"""

from __future__ import annotations

import argparse
import bz2
import json
from pathlib import Path
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import zlib
from typing import Dict, List

from . import e2e, ir_rewrite, proof

COUNTER = r"""
#include <stdint.h>
#include <stdio.h>
static unsigned long long calls[2], bytes[2];
__attribute__((destructor)) static void report(void) {
    fprintf(stderr, "KERNEL copy %llu %llu crc %llu %llu\n", calls[0], bytes[0], calls[1], bytes[1]);
}
void COPY(uint8_t *dst, uint64_t dist, uint64_t len) {
    calls[0]++; bytes[0] += len;
    if (dist) for (uint64_t i = 0; i < len; i++) dst[i] = dst[i - dist];
}
"""


def texts(seed: int = 1) -> Dict[str, bytes]:
    rng = random.Random(seed)
    words = [bytes(rng.choice(b"abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2, 9)))
             for _ in range(3000)]
    prose = b" ".join(rng.choice(words) for _ in range(180000))[:1 << 20]
    runs = bytearray()
    while len(runs) < 1 << 20:
        period = bytes(rng.getrandbits(8) for _ in range(rng.choice((1, 1, 2, 3, 4, 8))))
        runs += period * (rng.randint(24, 600) // len(period))
    table = bytearray()
    while len(table) < 1 << 20:
        table += b"%08d,%s,%d\n" % (rng.randrange(10 ** 8), rng.choice(words), rng.randrange(100))
    return dict(prose=prose, runs=bytes(runs[:1 << 20]), table=bytes(table[:1 << 20]))


def build(project: Path, work: Path) -> Dict[str, object]:
    args = shlex.split((project / "link-args.txt").read_text())
    while "=" in args[0] and "/" not in args[0].split("=")[0]:
        args.pop(0)                      # rustc prints the linker's environment first
    out_index = args.index("-o") + 1
    crates = {}
    for path in args:
        if path.endswith(".rlib") and str(project) in path:
            ll = [p for p in Path(path).parent.glob("*.ll")]
            if len(ll) == 1:
                crates[Path(path)] = ll[0]
    work.mkdir(parents=True, exist_ok=True)
    kernels: Dict[str, object] = {}
    sites: List[Dict[str, object]] = []
    swap = {"native": {}, "pare": {}}
    for rlib, ll in crates.items():
        text = ll.read_text()
        new_text, found, specs, _ = ir_rewrite.rewrite(text)
        if not found:
            continue
        for s in found:
            sites.append(dict(crate=rlib.name, function=s["function"], header=s["header"],
                              family=s["family"], unroll=s["unroll"], symbols=s["symbols"]))
        kernels.update(specs)
        members = subprocess.check_output(["ar", "t", str(rlib)], text=True).split()
        objects = [m for m in members if m.endswith(".o")]
        assert len(objects) == 1, objects
        for arm, source in (("native", text), ("pare", new_text)):
            folder = work / arm / rlib.stem
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "module.ll").write_text(source)
            e2e.compile_ll(folder / "module.ll", folder / objects[0])
            copy = folder / rlib.name
            shutil.copyfile(rlib, copy)
            subprocess.check_call(["ar", "r", str(copy), str(folder / objects[0])],
                                  stderr=subprocess.DEVNULL)
            swap[arm][str(rlib)] = str(copy)
    kernel_obj = proof.embed(kernels, work / "kernels.o")
    # counting stand-ins with the same symbols
    source = COUNTER
    for symbol in kernels:
        if symbol.startswith("__pare_co_"):
            source = source.replace("COPY", symbol)
        else:
            source += (f"uint32_t {symbol}(uint32_t crc, const uint8_t *p, uint64_t n) {{\n"
                       "    calls[1]++; bytes[1] += n; return REAL(crc, p, n);\n}\n")
    real_crc = next((s for s in kernels if not s.startswith("__pare_co_")), None)
    if real_crc:
        # The stand-in still has to return the right CRC: call the real kernel under another name.
        renamed = work / "crc_real.o"
        subprocess.check_call(["objcopy", "--redefine-sym", f"{real_crc}=pare_real_crc",
                               "--globalize-symbol", "pare_real_crc", str(kernel_obj), str(renamed)])
        source = ("#include <stdint.h>\nuint32_t pare_real_crc(uint32_t, const uint8_t *, uint64_t);\n"
                  "#define REAL pare_real_crc\n" + source)
    (work / "count.c").write_text(source)
    subprocess.check_call(["cc", "-O1", "-c", "-o", str(work / "count.o"), str(work / "count.c")])
    binaries = {}
    for arm, extra in (("native", []), ("pare", [str(kernel_obj)]),
                       ("count", [str(work / "count.o")] + ([str(work / "crc_real.o")] if real_crc else []))):
        line = [swap["native" if arm == "native" else "pare"].get(a, a) for a in args]
        line[out_index] = str(work / f"bench_{arm}")
        subprocess.check_call(line + extra)
        binaries[arm] = line[out_index]
    return dict(binaries=binaries, sites=sites, kernels=sorted(kernels))


def measure(binaries: Dict[str, str], work: Path, rounds: int, cpu: int) -> List[Dict[str, object]]:
    rows = []
    for name, raw in texts().items():
        for kind, packed in (("inflate", zlib.compress(raw, 6)), ("bz2", bz2.compress(raw, 9))):
            data = work / f"{name}.{kind}"
            data.write_bytes(packed)
            base = [kind, str(data), str(len(raw))]
            times = {"native": [], "pare": []}
            sums = {}
            for r in range(rounds // 2):
                order = ("native", "pare") if r % 2 == 0 else ("pare", "native")
                for arm in order:
                    out = subprocess.check_output(["taskset", "-c", str(cpu), binaries[arm], *base, "2"],
                                                  text=True).split()
                    times[arm] += [float(out[0]), float(out[2])]
                    sums[arm] = out[1]
            count = subprocess.run([binaries["count"], *base, "1"], capture_output=True, text=True)
            kernel = next((l for l in count.stderr.splitlines() if l.startswith("KERNEL")), "")
            native, pare = statistics.median(times["native"]), statistics.median(times["pare"])
            rows.append(dict(stream=name, codec=kind, raw_bytes=len(raw), packed_bytes=len(packed),
                             native_ns=native, pare_ns=pare, speedup=round(native / pare, 4),
                             same_output=sums["native"] == sums["pare"], kernel_calls=kernel))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--work", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rounds", type=int, default=22)
    parser.add_argument("--cpu", type=int, default=0)
    args = parser.parse_args()
    project = Path(args.project).resolve()
    work = Path(args.work).resolve() if args.work else project / "arms"
    built = build(project, work)
    rows = measure(built["binaries"], work, args.rounds, args.cpu)
    Path(args.out).write_text(json.dumps(dict(sites=built["sites"], kernels=built["kernels"], rows=rows),
                                         indent=2) + "\n")
    for s in built["sites"]:
        print("site", s)
    for r in rows:
        print(f"{r['codec']:8s} {r['stream']:6s} {r['native_ns'] / 1e6:9.3f} ms -> {r['pare_ns'] / 1e6:9.3f} ms "
              f"({r['speedup']:.3f}x) same={r['same_output']} {r['kernel_calls']}")


if __name__ == "__main__":
    sys.exit(main())
