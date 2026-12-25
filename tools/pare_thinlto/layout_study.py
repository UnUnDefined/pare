#!/usr/bin/env python3
"""How much does the order of functions in a program move its time, and does 64-byte alignment stop that?

    python3 -B tools/pare_thinlto/layout_study.py build SPLIT ARM ...       SPLIT: train or val. ARM: A, B or C
    python3 -B tools/pare_thinlto/layout_study.py measure WORKLOAD ... [--orders 32] [--rounds 31]
    python3 -B tools/pare_thinlto/layout_study.py where WORKLOAD ...        does the place of the hottest functions explain the time?
    python3 -B tools/pare_thinlto/layout_study.py stack WORKLOAD ...        does the size of the environment?
    python3 -B tools/pare_thinlto/layout_study.py report

  A   LLVM's own alignment: functions start at multiples of 16
  B   functions start at multiples of 64
  C   B, and innermost loops start at multiples of 64
  S   32 copies of one and the same program of arm A. All spread that this shows is noise of the clock, not layout

Every arm is linked in the same 32 random orders. All programs of all arms run once per round, in a new random order each time, so a slow
minute of the machine hits everything alike. What one order says is `low` of its rounds, see adaptive_layout.py. The rounds with even and with odd
numbers are also looked at separately: a real effect of the layout is there both times, noise is not. `repeatable` is the part they agree on.

Every process does its work often enough to fill about 20 ms. `warm` is the median of these runs without the first, `cold` is the first: it pays for page
faults and empty caches, and it is what tools/pare_bench reports. The study uses no build with Pare in it.
"""
import argparse
import collections
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
from pare_thinlto import adaptive_layout as al, builds, thinlto_harness as h  # noqa: E402

OUT = builds.OUT / "layout"
BASE = ("-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ctarget-feature=+adx", "-Cdebuginfo=2", "-Crelro-level=off", "--cap-lints=allow")
FLAGS = {"A": (), "B": ("-Cllvm-args=-align-all-functions=6",)}
FLAGS["C"] = (*FLAGS["B"], "-Cllvm-args=-x86-experimental-pref-innermost-loop-alignment=6")
NOISY, CONTROL = ("toml", "http", "roxmltree", "url_parse", "urlencoding"), ("json_rust",)


def split_of(name):
    split = h.corpus.WORKLOADS.get(name, {}).get("split")
    if split not in ("train", "val"):
        raise SystemExit(f"{name} is not in Train or Val-1")
    return split


def target(split, arm):
    return OUT / split / f"target-{arm}"


def made_from(split, arm):
    """What a build depends on"""
    return h.digest(split, *BASE, *FLAGS[arm], repr(builds.MODES["off"]))


def build(split, arm):
    row = builds.build(h.source(split) / "bin", "off", target(split, arm), (*BASE, *FLAGS[arm]), main=made_from(split, arm))
    print(split, arm, json.dumps(row), flush=True)


def orders(split, arm):
    """The linker of an arm. S links once and copies."""
    if arm != "S":
        return al.Orders(target(split, arm), split[0] + arm, OUT / "orders")
    one, same = al.Orders(target(split, "A"), split[0] + "A", OUT / "orders"), al.Orders(target(split, "A"), split[0] + "S", OUT / "orders")

    def copy(seed):
        if not same.path(seed).exists():
            shutil.copy(one(1), part := same.path(seed).with_name(f"{same.path(seed).name}.{os.getpid()}"))
            part.rename(same.path(seed))
        return same.path(seed)
    return copy


# -- statistics -------------------------------------------------------------------------------------------------------------

def quartiles(xs):
    return statistics.quantiles(xs, n=4, method="inclusive")


def repeatable(first, second):
    """Standard deviation of what both halves of the rounds agree on, relative to the mean. 0 if they do not agree."""
    a, b = statistics.fmean(first), statistics.fmean(second)
    together = statistics.fmean((x / a - 1) * (y / b - 1) for x, y in zip(first, second)) * len(first) / (len(first) - 1)
    return math.sqrt(max(0.0, together))


def spread(times):
    """`times`: one list of rounds per order. Everything in percent of the mean."""
    each = [al.low(t) for t in times]
    mean = statistics.fmean(each)
    q = quartiles(each)
    sd = statistics.stdev(each) / mean
    return {"mean_ms": mean / 1e6, "sd": 100 * sd, "iqr": 100 * (q[2] - q[0]) / mean, "range": 100 * (max(each) - min(each)) / mean,
            "repeatable": 100 * repeatable([al.low(t[::2]) for t in times], [al.low(t[1::2]) for t in times]), "orders_1pct": al.orders_needed(sd, 0.01)}


def bootstrap(fn, n, rng, draws=2000):
    """The middle 95% of fn(indices) over samples of the orders."""
    some = sorted(fn([rng.randrange(n) for _ in range(n)]) for _ in range(draws))
    return [some[int(0.025 * draws)], some[int(0.975 * draws)]]


def against(base, arm, rng):
    """Mean time and spread of an arm relative to A, each with a 95% interval over the orders. The same seed is the same order in both."""
    a, b = ([al.low(t) for t in x] for x in (base, arm))
    ratio = lambda ix: statistics.fmean(b[i] for i in ix) / statistics.fmean(a[i] for i in ix)  # noqa: E731

    def calm(ix):
        x, y = [a[i] for i in ix], [b[i] for i in ix]
        return (statistics.pstdev(y) / statistics.fmean(y)) / max(1e-9, statistics.pstdev(x) / statistics.fmean(x))
    everything = range(len(a))
    return {"time": ratio(everything), "time_95": bootstrap(ratio, len(a), rng), "spread": calm(everything), "spread_95": bootstrap(calm, len(a), rng)}


def measured(name):
    row = builds.reread(OUT / f"{name}.json")
    if row is None:
        raise SystemExit(f"{name} was not measured yet: layout_study.py measure {name}")
    return row


# -- measuring ----------------------------------------------------------------------------------------------------------------

def measure(name, n, rounds):
    split, arms = split_of(name), ("A", "B", "C", "S")
    for a in "ABC":
        if not h.current(target(split, a), made_from(split, a)):
            build(split, a)  # `Orders` sees that what it linked before is from another build
    programs = {(a, s): orders(split, a)(s) for a in arms for s in range(1, n + 1)}
    clock = al.Clock(name, h.source(split) / "src", h.corpus.WORKLOADS[name]["result"]).settle(programs["A", 1])
    times, rng, keys = collections.defaultdict(list), random.Random(name), list(programs)
    for r in range(rounds):
        rng.shuffle(keys)
        for k in keys:
            times[k].append(clock.both(programs[k], (k[1], r)))
    row = {"split": split, "orders": n, "rounds": rounds, "times": {a: [[t[1] for t in times[a, s]] for s in range(1, n + 1)] for a in arms},
           "cold": {a: [[t[0] for t in times[a, s]] for s in range(1, n + 1)] for a in arms}, "clock": {"runs": clock.runs, "reps": clock.reps, "repeated": clock.repeated, "kept_disturbed": clock.kept_disturbed}}
    builds.write(OUT / f"{name}.json", json.dumps(row))
    show(name, row)


def show(name, row):
    rng = random.Random(1)
    for how, a, t in ((k, a, t) for k in ("times", "cold") for a, t in row[k].items()):
        s = spread(t)
        print(f"{name:14}{'warm' if how == 'times' else how} {a}  {s['mean_ms']:8.3f} ms  sd {s['sd']:5.2f}%  iqr {s['iqr']:5.2f}%  range {s['range']:5.2f}%  repeatable {s['repeatable']:5.2f}%  orders for 1% {s['orders_1pct']:4}", end="")
        if a != "A":
            x = against(row[how]["A"], t, rng)
            print(f"  time {x['time']:.4f}x [{x['time_95'][0]:.4f}, {x['time_95'][1]:.4f}]  spread {x['spread']:.2f}x [{x['spread_95'][0]:.2f}, {x['spread_95'][1]:.2f}]", end="")
        print(flush=True)
    print(f"{'':14}{row['clock']}", flush=True)


# -- why ------------------------------------------------------------------------------------------------------------------------

def hottest(name, most=4, share=5):
    """[(symbol, % of the instructions)] of a workload, counted once by Callgrind."""
    from pare_opt_x86 import bench_x86
    split, out = split_of(name), OUT / f"{name}.callgrind"
    subprocess.run(["valgrind", "--tool=callgrind", "--demangle=no", f"--callgrind-out-file={out}", f"--toggle-collect=*work_{name}*", orders(split, "A")(1), name, h.source(split) / "src"], capture_output=True, check=True)
    cost = bench_x86.by_function(out)
    out.unlink()
    total = sum(cost.values())
    return [(f, 100 * n / total) for f, n in cost.most_common(most) if 100 * n / total >= share]


def addresses(program):
    return {f[2]: int(f[0], 16) for f in map(str.split, subprocess.run(["nm", "--defined-only", program], capture_output=True, text=True, check=True).stdout.splitlines()) if len(f) == 3}


def explained(groups, values):
    """The share of the variance that lies between the groups, corrected for the number of groups. 0 is what chance gives."""
    n, by = len(values), collections.defaultdict(list)
    for g, v in zip(groups, values):
        by[g].append(v)
    mean, all_ = statistics.fmean(values), sum((v - statistics.fmean(values)) ** 2 for v in values)
    within = sum((v - statistics.fmean(x)) ** 2 for x in by.values() for v in x)
    if len(by) < 2 or n <= len(by) or not all_ or mean == 0:
        return 0.0
    return 1 - (within / (n - len(by))) / (all_ / (n - 1))


def chance(groups, values, rng, draws=2000):
    """How often a random assignment explains as much."""
    real, groups = explained(groups, values), list(groups)
    hits = 0
    for _ in range(draws):
        rng.shuffle(groups)
        hits += explained(groups, values) >= real
    return (hits + 1) / (draws + 1)


def place(name):
    split, row, rng = split_of(name), measured(name), random.Random(1)
    each = [al.low(t) for t in row["times"]["A"]]
    maps, out = [addresses(orders(split, "A")(s)) for s in range(1, row["orders"] + 1)], []
    for f, share in hottest(name):
        if not all(f in m for m in maps):
            continue
        phase = [m[f] % 64 // 16 for m in maps]
        out.append({"function": f, "share": round(share, 1), "explains": round(100 * explained(phase, each), 1), "p": round(chance(phase, each, rng), 4),
                    "mean_by_phase": {16 * k: round(statistics.fmean(t for t, q in zip(each, phase) if q == k) / statistics.fmean(each), 4) for k in sorted(set(phase))}})
    row["where"] = out
    builds.write(OUT / f"{name}.json", json.dumps(row))
    print(name, json.dumps(out, indent=1), flush=True)


def stack(name, sizes=16, rounds=31):
    """One program, one order, 16 sizes of the environment, with and without random addresses."""
    split, reps, rng, times = split_of(name), measured(name)["clock"]["reps"], random.Random(2), collections.defaultdict(list)
    program, src = orders(split, "A")(1), h.source(split) / "src"
    clocks = {k: al.Clock(name, src, h.corpus.WORKLOADS[name]["result"], prefix=p, reps=reps) for k, p in (("random", ()), ("fixed", ("setarch", "-R")))}
    keys = [(k, i) for k in clocks for i in range(sizes)]
    for _ in range(rounds):
        rng.shuffle(keys)
        for k, i in keys:
            times[k, i].append(clocks[k].quiet(program, 272 * i)[1])
    row = measured(name)
    row["stack"] = {k: spread([times[k, i] for i in range(sizes)]) for k in clocks}
    builds.write(OUT / f"{name}.json", json.dumps(row))
    print(name, {k: {a: round(b, 2) for a, b in v.items()} for k, v in row["stack"].items()}, flush=True)


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("build", "measure", "where", "stack", "report"))
    p.add_argument("rest", nargs="*")
    p.add_argument("--orders", type=int, default=32)
    p.add_argument("--rounds", type=int, default=31)
    a = p.parse_args(argv)
    if a.orders < 2 or a.rounds < 4:
        p.error("two orders and four rounds at least, or there is no spread")
    if a.step == "build" and (not a.rest or a.rest[0] not in ("train", "val") or not a.rest[1:] or set(a.rest[1:]) - set(FLAGS)):
        p.error(f"build SPLIT ARM ..., with train or val and arms out of {' '.join(FLAGS)}. S is linked from A")
    if a.step == "build":
        for arm in a.rest[1:]:
            build(a.rest[0], arm)
        return
    for name in a.rest or (*NOISY, *CONTROL):
        if a.step == "measure":
            measure(name, a.orders, a.rounds)
        elif a.step == "where":
            place(name)
        elif a.step == "stack":
            stack(name)
        else:
            show(name, measured(name))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
