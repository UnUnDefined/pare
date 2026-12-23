#!/usr/bin/env python3
"""Times that do not depend on where the linker happened to put a function.

    python3 -B tools/pare_opt_hints/layouts.py --split train --arm native --arm hints ... [--layouts 8] [--rounds 12] [--only WORKLOAD ...]

Two builds with the same instructions can differ by 8% on the clock, because every change moves the code behind it. A second build does not
show that, and neither does a narrow interval. So every build is linked several times with its functions in another random order. Builds
with as many functions get the same orders, others get orders of their own. The interval at the end is over the orders, not over the runs: it
says how far the result would move if the linker had decided otherwise.

The programs are those of bench_hints.py or combined.py. They have to be built with keep_link.sh as the linker, which both do.
"""
import argparse
import json
import os
import random
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools/pare_bench")]
import corpus  # noqa: E402
import runtime_bench as rb  # noqa: E402

LINKER = Path(__file__).resolve().parent / "keep_link.sh"
WORKERS = int(os.environ.get("PARE_WORKERS", 2))  # never more: this machine makes mistakes under load


def variable():
    """What makes Cargo use keep_link.sh."""
    return {f"CARGO_TARGET_{rb.TRIPLE.upper().replace('-', '_')}_LINKER": str(LINKER)}


def link(binary, seed, out):
    """`binary` once more, with its functions in the order that belongs to `seed`."""
    keep, = binary.parent.rglob("workloads*.relink")  # where it is depends on the version of Cargo
    args = (keep / "args").read_text().splitlines()
    args[args.index("-o") + 1] = str(out)
    r = subprocess.run(["cc", *args, f"-Wl,--shuffle-sections=.text*={seed}"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{binary}: cannot link again\n{r.stderr[-3000:]}")
    return out


def run(path, name, src, pin=0):
    r = subprocess.run(["taskset", "-c", str(pin), path, name, src], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{path} {name}: {r.stderr[-600:]}")
    return r.stdout.split()[1], int(r.stderr.split()[-1])


def interval(values, rng, n=2000):
    draws = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return [round(x, 4) for x in (statistics.fmean(values), draws[n // 40], draws[-n // 40])]


def measure(programs, src, names, layouts, rounds, work, expected=None, log=print):
    """{workload: {arm: [mean ratio against the first arm, low, high]}}. `programs`: {arm: path}. In each order the runs of all arms take
    turns on CPU 0, every other round backwards, and the median ratio of a round is what this order says."""
    work.mkdir(parents=True, exist_ok=True)
    jobs = [(a, s) for s in range(1, layouts + 1) for a in programs]
    with ThreadPoolExecutor(WORKERS) as pool:
        linked = dict(zip(jobs, pool.map(lambda j: link(programs[j[0]], j[1], work / f"{j[0]}-{j[1]}"), jobs)))
    base, *others = programs
    rows, rng = {}, random.Random(1)
    for name in names:
        said, ms = {a: [] for a in others}, {a: [] for a in programs}
        for s in range(1, layouts + 1):
            times = {a: [] for a in programs}
            for i in range(rounds):
                for a in list(programs)[::1 if i % 2 else -1]:
                    result, t = run(linked[a, s], name, src)
                    if result != (expected[name] if expected else corpus.WORKLOADS[name]["result"]):
                        raise SystemExit(f"{name} {a}: wrong result")
                    times[a].append(t)
            for a in others:
                said[a].append(statistics.median(x / y for x, y in zip(times[a], times[base])))
            for a in programs:
                ms[a].append(statistics.median(times[a]) / 1e6)
        rows[name] = {"ms": {a: round(statistics.fmean(x), 4) for a, x in ms.items()}, "against " + base: {a: interval(x, rng) for a, x in said.items()},
                      "orders": {a: [round(x, 4) for x in v] for a, v in said.items()}, "load": round(os.getloadavg()[0], 1)}
        log(f"{name:22}{rows[name]['ms'][base]:9.3f} ms  " + "  ".join(f"{a} {m:.3f}x [{lo:.3f}, {hi:.3f}]" for a, (m, lo, hi) in rows[name]["against " + base].items()) + f"  load {rows[name]['load']}", flush=True)
    for f in linked.values():
        f.unlink()
    return rows


def main(argv):
    from pare_opt_hints import bench_hints as b, build
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=corpus.SPLITS, required=True)
    p.add_argument("--arm", action="append")
    p.add_argument("--also", action="append", default=[], metavar="NAME=PROGRAM", help="a build from somewhere else")
    p.add_argument("--layouts", type=int, default=8)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--only", nargs="*")
    a = p.parse_args(argv)
    build.isolate()
    programs = {x: b.binary(a.split, x) for x in a.arm or ["native", "placebo", "hints"]} | {k: Path(v) for k, v in (x.split("=", 1) for x in a.also)}
    b.save(a.split, "layouts", measure(programs, b.where(a.split) / "src", b.names(a.split, a.only), a.layouts, a.rounds, b.where(a.split) / "layouts"))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
