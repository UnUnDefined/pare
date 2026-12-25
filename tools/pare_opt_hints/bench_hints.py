#!/usr/bin/env python3
"""What do proved hints do to real crates? The workloads of tools/pare_bench, built with and without them.

    python3 -B tools/pare_opt_hints/bench_hints.py record [--split S]     record contracts and hints with libevis.so, S: train, val or both
    python3 -B tools/pare_opt_hints/bench_hints.py plan [--split S] [--fresh]     prove, and write hints.json. --fresh: no proof of an earlier run
                                                                          --tables: small tables too, which made every function they touched slower
    python3 -B tools/pare_opt_hints/bench_hints.py arms [--split S] [--arm A ...]     build native, placebo, hints, ...
    python3 -B tools/pare_opt_hints/bench_hints.py pick [--split S]       after a count of native, all_placebo and all: keep the hints only where they help
    python3 -B tools/pare_opt_hints/bench_hints.py check | count | time | report  [--split S] [--arm A ...] [--rounds N] [--only WORKLOAD ...]
    python3 -B tools/pare_opt_hints/bench_hints.py tests CRATE ...     the crate's own `cargo test`, native and with hints made for that very build

  native    rustc without any plugin
  placebo   the functions that have hints are simplified once more, no hint is applied. What this arm gains is not due to a proof
  facts     the hints without a condition, then the same simplification
  hints     all of them, second copies of loops too. `assume` and `bare` are variants of it, see build.py
  all       in functions where no loop changes, too. all_placebo is the placebo for the same functions
  picked    of those the ones that `pick` keeps, chosen by a profile of the very workloads that are reported. It has its picked_placebo

check compares what every workload computes with the result in the manifest of tools/pare_bench. count runs Callgrind: the
instructions executed inside the workload, which no other program on the machine can change. time runs the arms in turn on CPU 0,
forwards and backwards, and compares within a round. Nothing is written into a checkout: sources are exported to target/.
"""
import argparse
import collections
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools/pare_bench")]
import corpus  # noqa: E402
import runtime_bench as rb  # noqa: E402
from pare_opt_hints import build, layouts, planner  # noqa: E402

OUT = ROOT / "target/pare-opt-hints/bench"
WORKERS = int(os.environ.get("PARE_WORKERS", 2))  # never more: this machine makes mistakes under load
FLAGS = rb.FLAGS.split()
OTHER = {x + y: (z, f"hints-{x}.json") for x in ("all", "picked") for y, z in (("", "hints"), ("_placebo", "placebo"))}
BRANCH = re.compile(r"\tj(?!mp)\w+\s")


def where(split):
    return OUT / split


def binary(split, arm):
    return where(split) / f"target-{arm}" / rb.TRIPLE / "release/workloads"


# -- building ---------------------------------------------------------------------------------------------

def export(split):
    work = where(split)
    if work.exists():
        shutil.rmtree(work)
    for crate in dict.fromkeys(corpus.WORKLOADS[w]["crate"] for w in rb.workloads(split)):
        rb.export(crate, work / "src" / crate)
    (work / "bin/src").mkdir(parents=True)
    shutil.copy(rb.HERE / f"{split}.rs", work / "bin/src/main.rs")
    (work / "bin/Cargo.toml").write_text(rb.cargo_toml(split))
    shutil.copy(rb.HERE / f"{split}.lock", work / "bin/Cargo.lock")


def cargo(cwd, arm, work, target, manifest=None, verb=("build", "--release"), jobs=1, options=None):
    """`work` receives what the plugins write."""
    env = build.environment(arm, work, manifest)
    env.update(CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL="0", RUSTFLAGS=" ".join([*build.flags(arm), *(FLAGS if options is None else options)]), **layouts.variable())
    return subprocess.run(["cargo", *verb, "--offline", f"-j{jobs}", "--target", rb.TRIPLE], cwd=cwd, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)


def build_arm(split, arm, jobs=1):
    start, target = time.monotonic(), where(split) / f"target-{arm}"
    shutil.rmtree(target, ignore_errors=True)
    kind, manifest = OTHER.get(arm, (arm, "hints.json"))
    r = cargo(where(split) / "bin", kind, where(split) / arm, target, (where(split) / manifest).resolve(), ("build", "--release", "--locked"), jobs)
    if r.returncode:
        raise SystemExit(f"{split} {arm}: build failed\n{r.stderr[-4000:]}")
    refused = [x for x in r.stderr.splitlines() if "pare_hints:" in x]
    print(f"{split} {arm}: built in {time.monotonic() - start:.0f} s" + "".join(f"\n  {x}" for x in refused[:5]), flush=True)


def stats(work):
    """What the pass says it did in one build, all modules together."""
    total, skipped, sizes, fate = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter), {}
    path = Path(work) / "stats.jsonl"
    for line in open(path, encoding="utf-8") if path.exists() else ():
        r = json.loads(line)
        for k in ("applied", "functions", "rejected_functions"):
            total[k] += r[k]
        skipped.update(r["skipped"])
        for k in ("before", "edited", "after"):
            sizes[k].update(r[k])
        fate.update(r["hints"])
    return {**total, "skipped": dict(skipped), "sizes": {k: dict(v) for k, v in sizes.items()}, "fate": fate}


def make_plan(split, fresh, budget=12, with_tables=False):
    work = where(split)
    if fresh:
        os.environ.pop("PARE_CONTRACT_CACHE", None)
    else:
        os.environ["PARE_CONTRACT_CACHE"] = str(ROOT / "target/pare-opt-hints/proof-cache")
    start = time.monotonic()
    m = planner.plan(work / "record/contracts", work / "record/record", WORKERS, budget, log=lambda *x: print(*x, flush=True), with_tables=with_tables, everywhere=True)
    (work / "hints-all.json").write_text(planner.seal(m))
    m = planner.looped(m, planner.read_records(work / "record/record"))
    (work / "hints.json").write_text(planner.seal(m))
    print(f"{split}: planned in {time.monotonic() - start:.0f} s, {json.dumps(m['summary'])}", flush=True)


# -- running ----------------------------------------------------------------------------------------------

def run(split, arm, name, pin=None):
    """(what the workload computed, nanoseconds)."""
    cmd = [*(["taskset", "-c", str(pin)] if pin is not None else []), binary(split, arm), name, where(split) / "src"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{name} {arm}: exit code {r.returncode} {r.stderr[-600:]}")
    return r.stdout.split()[1], int(r.stderr.split()[-1])


def callgrind(split, arm, name):
    """(result, instructions inside the workload, {mangled function: its own})."""
    out = where(split) / f"{name}.{arm}.callgrind"
    r = subprocess.run(["valgrind", "--tool=callgrind", f"--callgrind-out-file={out}", f"--toggle-collect=*work_{name}*", "--demangle=no", "--compress-strings=no", "--compress-pos=no",
                        binary(split, arm), name, where(split) / "src"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{name} {arm}: {r.stderr[-600:]}")
    cost, fn, callee = collections.Counter(), "?", False
    for line in open(out, encoding="utf-8", errors="replace"):
        if line.startswith("fn="):
            fn = line[3:].strip()
        elif line.startswith("calls="):
            callee = True  # the next line is what the callee cost, and that is counted there
        elif line[0].isdigit():
            if not callee:
                cost[fn] += int(line.split()[1])
            callee = False
    out.unlink()
    return r.stdout.split()[1], sum(cost.values()), cost


def code(path):
    """What is in the machine code. Calls of panics go through a table of addresses and cannot be told from others here: the pass counts them."""
    p = subprocess.Popen(["objdump", "-d", "--no-show-raw-insn", "-C", path], stdout=subprocess.PIPE, text=True)
    n = collections.Counter()
    for line in p.stdout:
        if ":\t" in line:
            n["instructions"] += 1
            n["branches"] += bool(BRANCH.search(line))
    if p.wait():
        raise SystemExit("objdump failed")
    return dict(n)


def save(split, key, value):
    path = where(split) / "results.json"
    all_ = json.loads(path.read_text()) if path.exists() else {}
    all_.setdefault(key, {}).update(value)
    path.write_text(json.dumps(all_, indent=1) + "\n")


def names(split, only):
    return [w for w in rb.workloads(split) if not only or w in only]


def check(split, arms, only):
    bad = []
    todo = [(w, a) for w in names(split, only) for a in arms]
    with ThreadPoolExecutor(WORKERS) as pool:
        got = dict(zip(todo, pool.map(lambda x: run(split, x[1], x[0])[0], todo)))
    for (w, a), result in got.items():
        if result != corpus.WORKLOADS[w]["result"]:
            bad.append(f"{w} {a}: computed {result}, expected {corpus.WORKLOADS[w]['result']}")
    print(f"{split}: {len(todo)} runs, {len(bad)} with a wrong result", *bad, sep="\n  ", flush=True)
    save(split, "check", {a: {"runs": sum(x == a for _, x in todo), "wrong": sum(f" {a}:" in b for b in bad)} for a in arms})
    return bad


def count(split, arms, only):
    todo = [(w, a) for w in names(split, only) for a in arms]
    hinted = {f["function"] for f in json.loads((where(split) / "hints.json").read_text())["functions"]}
    with ThreadPoolExecutor(WORKERS) as pool:
        got = dict(zip(todo, pool.map(lambda x: callgrind(split, x[1], x[0]), todo)))
    rows = {}
    for w in names(split, only):
        rows[w] = {"instructions": {a: got[w, a][1] for a in arms}}
        if any(got[w, a][0] != corpus.WORKLOADS[w]["result"] for a in arms):
            raise SystemExit(f"{w}: wrong result under Callgrind")
        base = next((a for a in ("placebo", "idle", "hints") if a in arms), None)  # native has other symbol names
        if base:
            cost, total = got[w, base][2], got[w, base][1]
            rows[w]["hinted functions"] = {f: round(100 * cost[f] / total, 2) for f in sorted(hinted & cost.keys(), key=lambda f: -cost[f]) if cost[f] / total >= 0.0005}
            rows[w]["percent in hinted functions"] = round(100 * sum(cost[f] for f in hinted & cost.keys()) / total, 2)
    if not only:
        costs = {a: collections.Counter() for a in arms}
        for (_, a), (_, _, cost) in got.items():
            for f, n in cost.items():
                costs[a][planner.plain(f)] += n
        (where(split) / "costs.json").write_text(json.dumps(costs))
    save(split, "count", rows)
    save(split, "code", {a: code(binary(split, a)) for a in arms})
    for w, r in rows.items():
        n = r["instructions"]
        print(f"{split} {w:20}" + "".join(f"{a}: {v} " + (f"({v / n[arms[0]]:.4f}x)  " if a != arms[0] else " ") for a, v in n.items()) + f" in hinted functions {r.get('percent in hinted functions')}%", flush=True)


def pick(split):
    costs = json.loads((where(split) / "costs.json").read_text())
    m, rows = planner.pick(planner.opened((where(split) / "hints-all.json").read_text()), costs["native"], costs["all_placebo"], costs["all"])
    (where(split) / "hints-picked.json").write_text(planner.seal(m))
    save(split, "pick", {"functions": rows})
    print(f"{split}: {len(rows)} functions with hints ran, {len(m['functions'])} are better for them: {json.dumps({k: v for k, v in m['summary'].items() if k != 'picked_from'})}", flush=True)


def interval(ratios, rng):
    """Median and its 95% interval, by resampling rounds."""
    draws = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(1000))
    return statistics.median(ratios), draws[25], draws[974]


def clock(split, arms, only, rounds):
    """Arms in turn on CPU 0, every other round backwards. Each round gives one ratio per arm."""
    rng, rows = random.Random(1), {}
    for w in names(split, only):
        times = {a: [] for a in arms}
        for i in range(rounds):
            for a in arms if i % 2 == 0 else reversed(arms):
                times[a].append(run(split, a, w, pin=0)[1])
        rows[w] = {"rounds": rounds, "load": round(os.getloadavg()[0], 1), "ms": {a: round(statistics.median(t) / 1e6, 4) for a, t in times.items()}, "fastest ms": {a: round(min(t) / 1e6, 4) for a, t in times.items()},
                   "against " + arms[0]: {a: [round(x, 4) for x in interval([t / n for t, n in zip(times[a], times[arms[0]])], rng)] for a in arms[1:]}}
        print(f"{split} {w:20}{rows[w]['ms'][arms[0]]:9.3f} ms  " + "  ".join(f"{a} {m:.3f}x [{lo:.3f}, {hi:.3f}]" for a, (m, lo, hi) in rows[w]["against " + arms[0]].items()) + f"  load {rows[w]['load']}", flush=True)
    save(split, "time", rows)


# -- a crate's own tests ------------------------------------------------------------------------------------

def own_tests(crate, budget=6, jobs=WORKERS):
    """Hints are made for the very build of the tests, dependencies included, and the tests run with and without them."""
    base = OUT / "tests" / crate
    shutil.rmtree(base, ignore_errors=True)
    rb.export(crate, base / "src")
    repo = corpus.ROOT / corpus.CRATES[crate]["dir"]
    if not (base / "src/Cargo.lock").exists() and (repo / "Cargo.lock").exists():
        shutil.copy(repo / "Cargo.lock", base / "src/Cargo.lock")
    out = {"crate": crate}
    opt = ["-Ctarget-cpu=x86-64-v3", "--cap-lints", "allow"]
    for arm in ("record", "native", "hints"):
        verb = ("test", "--release", "--no-fail-fast") if arm != "record" else ("test", "--release", "--no-run")
        r = cargo(base / "src", arm, base / arm, base / f"target-{arm}", (base / "hints.json").resolve(), verb, jobs, opt)
        if arm == "record":
            if r.returncode:
                return {**out, "error": r.stderr[-1500:]}
            m = planner.plan(base / "record/contracts", base / "record/record", WORKERS, budget)
            (base / "hints.json").write_text(planner.seal(m))
            out["planned"] = m["summary"]["hints"]
            continue
        said = re.findall(r"^test (.+?) \.\.\. (\w+)", r.stdout, re.M)
        out[arm] = {"exit": r.returncode, "passed": sum(x == "ok" for _, x in said), "failed": sorted(n for n, x in said if x == "FAILED"), "tests": sorted(f"{n} {x}" for n, x in said)}
        if not said:
            out[arm]["error"] = r.stderr[-1500:]
    s = stats(base / "hints")
    out.update(applied=s.get("applied", 0), skipped=s["skipped"], same=out["native"].pop("tests") == out["hints"].pop("tests"))
    return out


# -- the command line -----------------------------------------------------------------------------------------

def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("record", "plan", "arms", "pick", "check", "count", "time", "report", "tests"))
    p.add_argument("crates", nargs="*")
    p.add_argument("--split", choices=("train", "val", "both"), default="both")
    p.add_argument("--arm", action="append")
    p.add_argument("--only", nargs="*")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--tables", action="store_true")
    a = p.parse_args(argv)
    splits, arms = corpus.SPLITS if a.split == "both" else (a.split,), a.arm or ["native", "placebo", "facts", "hints"]
    build.isolate()
    build.plugins()
    if a.command == "record":
        for s in splits:
            export(s)
        with ThreadPoolExecutor(len(splits)) as pool:
            list(pool.map(lambda s: build_arm(s, "record", max(1, WORKERS // len(splits))), splits))
    elif a.command == "plan":
        for s in splits:
            make_plan(s, a.fresh, with_tables=a.tables)
    elif a.command == "arms":
        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(lambda x: build_arm(*x), [(s, x) for s in reversed(splits) for x in arms]))
        for s in splits:
            save(s, "stats", {x: {k: v for k, v in stats(where(s) / x).items() if k != "fate"} for x in arms if x not in ("native", "idle", "record")})
    elif a.command == "pick":
        for s in splits:
            pick(s)
    elif a.command == "check":
        return any([check(s, arms, a.only) for s in splits])
    elif a.command == "count":
        for s in splits:
            count(s, arms, a.only)
    elif a.command == "time":
        for s in splits:
            clock(s, arms, a.only, a.rounds)
    elif a.command == "tests":
        rows, path = [], OUT / "tests.json"
        for crate in a.crates:
            rows.append(own_tests(crate))
            print(json.dumps(rows[-1])[:1500], flush=True)
            known = json.loads(path.read_text()) if path.exists() else {}
            path.write_text(json.dumps({**known, crate: rows[-1]}, indent=1) + "\n")
        return any(not r.get("same") for r in rows)
    else:
        for s in splits:
            print(json.dumps(json.loads((where(s) / "results.json").read_text()), indent=1))
    changed = [c for s in splits for c in {corpus.WORKLOADS[w]["crate"] for w in rb.workloads(s)} if corpus.dirty(c)]
    print("checkouts with changes:", changed or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
