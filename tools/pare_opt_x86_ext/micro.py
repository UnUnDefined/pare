#!/usr/bin/env python3
"""Every kernel family by itself: the loops of `test_loops.rs` as rustc -O -C target-cpu=native makes them and with their fast loops, and for
the mixers (E4) code written by hand against rustc's.

    python3 -B tools/pare_opt_x86_ext/micro.py [--rounds 15] [--steps build,loops,count,mixers]

Both arms are called in turns on CPU 0; printed are medians. Instructions come from Callgrind. All loops are lowered here, also those
that the planner would leave alone because LLVM makes vectors of them itself: the first column says what it would really do.
"option" stands for the copy kernel, which has to be asked for.
"""
import argparse
import ctypes
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from pare_opt_x86_ext import bench_ext, kernels, machine, planner  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = ROOT / "target/pare-opt-x86-ext-micro"
RUSTC = ["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "--cap-lints=allow", "--crate-type=cdylib"]
OLD = ["-Ctarget-cpu=native", "-Ctarget-feature=-gfni,-avxvnni", "-Crelro-level=off"]  # what Valgrind can read
SCALAR = ["-Cno-vectorize-loops", "-Cno-vectorize-slp"]  # LLVM makes vectors of these mixers itself, with a multiplication put together from parts
SIZES = (16, 64, 256, 4096)
FAMILIES = {"E1 copies within one buffer": [("copy_back", d) for d in (1, 2, 3, 4, 7, 8, 16, 31, 32, 64, 1000)] + [("copy_window", 1), ("copy_window", 5), ("copy_back4", 4), ("copy_back4", 12)],
            "E2 floating point": [(x, 0) for x in ("axpy4", "axpy8", "fused8", "ratio8", "root8", "negated4", "smaller4", "larger8", "between4", "reversed8", "rows4", "rows8")],
            "E3 tables": [(x, 0) for x in ("upper", "table32", "table64", "table256", "hex_digits", "hex_values", "five_bits")],
            "E3 pixels": [(x, 0) for x in ("ycbcr", "gray", "blend", "bgr", "clamp16", "smooth", "fill_pixels")], "others": [(x, 0) for x in ("mix32", "swap16", "backward", "until_zero", "last_and_count")]}


def build():
    shutil.rmtree(OUT, ignore_errors=True)
    env = bench_ext.base.environment()
    for x in ("contracts", "survey"):
        (OUT / x).mkdir(parents=True)

    def rustc(source, name, *more, **extra):
        subprocess.run([*RUSTC, *more, f"--crate-name={source.stem}", source, "-o", OUT / name], check=True, env={**env, **{k: str(v) for k, v in extra.items()}})
    loops, plugin = HERE / "test_loops.rs", f"-Zllvm-plugins={kernels.plugin()}"
    rustc(HERE / "micro.rs", "libmicro.so", "-Ctarget-cpu=native")
    rustc(HERE / "micro.rs", "libscalar.so", "-Ctarget-cpu=native", *SCALAR)
    rustc(HERE / "micro.rs", "libcounted.so", *OLD)
    rustc(HERE / "micro.rs", "libcountedscalar.so", *OLD, *SCALAR)
    rustc(loops, "libplain.so", *OLD)
    rustc(loops, "libsurvey.so", *OLD, f"-Zllvm-plugins={bench_ext.rb.plugin()}", plugin, PARE_CONTRACT_OUT=OUT / "contracts", PARE_X86_EXT_SURVEY=OUT / "survey", **bench_ext.MODES)
    good = lambda x: not x["function"].startswith("bad_")  # noqa: E731
    copies = lambda x: x["function"] in ("copy_back", "copy_window", "copy_back4")  # noqa: E731
    chosen = {e["function"]: e["lanes"] for e in planner.make(OUT / "contracts", OUT / "survey", 1, good, copies=True)[0]}
    entries = planner.make(OUT / "contracts", OUT / "survey", 1, lambda x: good(x) and not copies(x), force="any")[0] + planner.make(OUT / "contracts", OUT / "survey", 1, copies, force=0)[0]
    kernels.write_plan(OUT / "plan.json", entries)
    rustc(loops, "libext.so", *OLD, plugin, PARE_X86_EXT_PLAN=OUT / "plan.json")
    (OUT / "chosen.json").write_text(json.dumps({"chosen": chosen, "lanes": {e["function"]: e["lanes"] for e in entries}}))


def medians(run, rounds):
    out = (ctypes.c_double * (2 * rounds))()
    run(out)
    x, y = out[0::2], out[1::2]
    return statistics.median(x), statistics.median(y), statistics.median(a / b for a, b in zip(x, y))


def loops(rounds):
    P, S = ctypes.c_void_p, ctypes.c_size_t
    pair, a, b = ctypes.CDLL(str(OUT / "libmicro.so")).pair, ctypes.CDLL(str(OUT / "libplain.so")), ctypes.CDLL(str(OUT / "libext.so"))
    pair.argtypes, pair.restype = [P, P, P, P, S, ctypes.c_uint64, ctypes.c_uint64, S, S, P], None
    source, target = ctypes.create_string_buffer(1 << 17), ctypes.create_string_buffer(1 << 17)
    rows = {}
    for name, arg in [x for l in FAMILIES.values() for x in l]:
        # Text without a letter that ends a loop: hexadecimal digits are good for every table, and small numbers for floating point.
        source.raw = (b"\0\0\x80\x3f" * (1 << 15) if name[-1] == "4" else b"\0\0\0\0\0\0\xf0\x3f" * (1 << 14) if name[-1] == "8" else b"0123456789abcdefABCDEF" * 6000)[:1 << 17].ljust(1 << 17, b"0")
        a_ = arg or (0x3f000000 if name[-1] == "4" else 0x3fe0000000000000 if name[-1] == "8" else 77)
        d, s = ctypes.addressof(target) + 4096, ctypes.addressof(source)
        f, g = (ctypes.cast(getattr(x, name), P) for x in (a, b))
        rows[f"{name} {arg}" if arg else name] = {n: medians(lambda out: pair(f, g, d, s, n, a_, 1, max(20, 40000 // (n + 20)), rounds, out), rounds) for n in SIZES}
    return rows


# Through `pair` in micro.rs: Callgrind loses sight of a function that ctypes calls. Every function runs twice.
CALLER = """import ctypes, sys
from ctypes import c_void_p as P, c_size_t as S, c_uint64 as U
pair = ctypes.CDLL(sys.argv[2]).pair; pair.argtypes = [P, P, P, P, S, U, U, S, S, P]
lib = ctypes.CDLL(sys.argv[1]); s = ctypes.create_string_buffer(b"0123456789abcdefABCDEF" * 5900, 1 << 17); d = ctypes.create_string_buffer(1 << 17)
for name, a in zip(sys.argv[4::2], sys.argv[5::2]):
    f = ctypes.cast(getattr(lib, name), P)
    pair(f, f, ctypes.addressof(d) + 4096, ctypes.addressof(s), int(sys.argv[3]), int(a), 1, 1, 0, None)
"""


def callgrind(lib, code, *args):
    """{function of this library: instructions, with everything that it calls}"""
    out = OUT / f"callgrind.{lib}"
    subprocess.run(["valgrind", "--tool=callgrind", f"--callgrind-out-file={out}", sys.executable, "-S", "-c", code, OUT / f"lib{lib}.so", *map(str, args)], check=True, capture_output=True,
                   env={**bench_ext.base.environment(), "PYTHONHASHSEED": "0"})
    text = subprocess.run(["callgrind_annotate", "--inclusive=yes", "--threshold=100", "--show-percs=no", out], check=True, capture_output=True, text=True).stdout
    return {m[2]: int(m[1].replace(",", "")) for m in re.finditer(rf"^\s*([\d,]+)\s+\S*?:(\w+)(?:'\d+)? \[\S*lib{lib}\.so\]", text, re.M)}


def count():
    """Instructions of one call with 256 turns: name -> [plain, with the fast loop]"""
    names = {}
    for name, arg in [x for l in FAMILIES.values() for x in l]:
        names.setdefault(name, arg or 77)
    got = [callgrind(lib, CALLER, OUT / "libcounted.so", 256, *[x for kv in names.items() for x in kv]) for lib in ("plain", "ext")]
    return {n: [g[n] // 2 for g in got] for n in names}


CASES = ["xxh64, 4 lanes of 64 bits", "seahash, 4 lanes of 64 bits", "xxh32, 4 lanes of 32 bits", "varint, all of 1 byte", "varint, 1 or 2 bytes", "varint, 1 to 5 bytes", "varint, all of 5 bytes"]


ARMS = [("xxh64_scalar", "xxh64_avx2"), ("seahash_scalar", "seahash_avx2"), ("xxh32_scalar", "xxh32_sse")] + [("varint_scalar", "varint_pext")] * 4


def count_mixers():
    """Instructions for 16 KB: name -> [without vectors, rustc, by hand]"""
    code = "import ctypes, sys; assert ctypes.CDLL(sys.argv[1]).mixers(int(sys.argv[2]), 16384, 1, 0, None)"
    rows = {}
    for i, name in enumerate(CASES):
        (plain, best), some = ARMS[i], callgrind("counted", code, i)
        rows[name] = [callgrind("countedscalar", code, i)[plain], some[plain], some[best]]
    return rows


def mixers(rounds):
    """Nanoseconds for 16 KB: name -> [without vectors, by hand, median ratio, rustc, by hand, median ratio]"""
    rows = {}
    for i, name in enumerate(CASES):
        rows[name] = []
        for lib in ("scalar", "micro"):
            f = ctypes.CDLL(str(OUT / f"lib{lib}.so")).mixers
            f.argtypes = [ctypes.c_size_t] * 4 + [ctypes.c_void_p]

            def run(out):
                if not f(i, 16384, 20, rounds, out):
                    raise AssertionError(f"{name}: the two arms disagree")
            rows[name] += medians(run, rounds)
    return rows


def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--rounds", type=int, default=15)
    a.add_argument("--steps", default="build,loops,count,mixers")
    a = a.parse_args(argv)
    machine.quiet()
    steps, path = a.steps.split(","), OUT / "results.json"
    if "build" in steps:
        build()
    r = json.loads(path.read_text()) if path.exists() else {}
    if "count" in steps:
        r["count"], r["count_mixers"] = count(), count_mixers()
    os.sched_setaffinity(0, {0})
    if "loops" in steps:
        r["loops"], r["load"] = loops(a.rounds), os.getloadavg()
    if "mixers" in steps:
        r["mixers"] = mixers(a.rounds)
    path.write_text(json.dumps(r, indent=1))
    r, how = json.loads(path.read_text()), json.loads((OUT / "chosen.json").read_text())
    for family, some in FAMILIES.items():
        print(f"\n{family:28} {'instructions, 256 turns':>26}   nanoseconds for {', '.join(map(str, SIZES))} turns; the median ratio of pairs")
        for name, arg in some:
            t, c = r["loops"][f"{name} {arg}" if arg else name], r["count"][name]
            print(f"{name + (f' {arg}' if arg else ''):18} {'LLVM  ' if name not in how['chosen'] else 'chosen' if how['chosen'][name] else 'option'} {how['lanes'].get(name, '-'):>2}" + (f" {c[0]:>7,} -> {c[1]:>6,} (x{c[0] / max(c[1], 1):.2f})" if arg in (0, 1, 4) else " " * 26)
                  + "".join(f" | {t[str(n)][0]:6.1f} -> {t[str(n)][1]:6.1f} x{t[str(n)][2]:.2f}" for n in SIZES))
    print("\nE4, 16 KB: one lane at a time | rustc | by hand; instructions, then microseconds and the median ratios of one lane and of rustc to by hand")
    for name, (x, y, q, x2, y2, q2) in r["mixers"].items():
        i, j, k = r["count_mixers"][name]
        print(f"{name:28} {i:>8,} | {j:>8,} | {k:>8,}   {x / 1000:7.2f} | {x2 / 1000:7.2f} | {min(y, y2) / 1000:7.2f}   x{q:.2f}, x{q2:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
