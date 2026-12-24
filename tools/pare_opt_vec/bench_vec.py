#!/usr/bin/env python3
"""What do safe prefixes do to programs? The Train workloads of tools/pare_bench and the loops of micro.rs.

    python3 -B tools/pare_opt_vec/bench_vec.py arm NAME                    build the Train workloads as native, vec, all, c or survey
    python3 -B tools/pare_opt_vec/bench_vec.py check ARM ...               does every workload compute what it should?
    python3 -B tools/pare_opt_vec/bench_vec.py count ARM ... [--part I/N]  instructions executed inside each workload (Callgrind)
    python3 -B tools/pare_opt_vec/bench_vec.py time ARM ... --only W ...   on CPU 0, averaged over random orders of the functions
    python3 -B tools/pare_opt_vec/bench_vec.py micro ARM ... --only F ...  the same for loops of micro.rs, with --sizes
    python3 -B tools/pare_opt_vec/bench_vec.py real CRATE ...              the same for real/CRATE.rs: public functions of Train crates with a loop that qualifies
    python3 -B tools/pare_opt_vec/bench_vec.py tests CRATE ...             the crate's own `cargo test`, native and vec

    --orders N    random orders of the functions (24)       --rounds N    runs of each program in each order (5)
    --seconds S   stop a workload or loop after S seconds, and say how many orders that were

Train only. There is no option for another split. Sources are exported to target/, nothing is written into a checkout.
"""
import argparse
import fcntl
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pare_opt_vec import build  # noqa: E402
import corpus  # noqa: E402
import runtime_bench as rb  # noqa: E402

SPLIT = "train"
WORK = build.OUT / "train"
MICRO = build.OUT / "micro"
LINKER = build.OUT / "keep_link.sh"
# `cc`, and next to the program a copy of all that is needed to link it once more in another order. rustc deletes its object files.
KEEP = r"""#!/bin/bash
set -euo pipefail
out=; last=
for a in "$@"; do [ "$last" = -o ] && out=$a; last=$a; done
case $(basename "$out") in
  workloads*|micro*)
    keep=$out.relink; rm -rf "$keep"; mkdir -p "$keep"; n=0
    for a in "$@"; do
      if [[ $a == *.o && -f $a ]]; then n=$((n + 1)); cp "$a" "$keep/$n.o"; a=$keep/$n.o
      elif [[ $a == @* ]]; then echo "keep_link: cannot follow $a" >&2; exit 1; fi
      printf '%s\n' "$a"
    done > "$keep/args" ;;
esac
exec cc "$@"
"""


def linker():
    build.OUT.mkdir(parents=True, exist_ok=True)
    if not LINKER.exists() or LINKER.read_text() != KEEP:
        new = LINKER.with_suffix(f".{os.getpid()}")
        new.write_text(KEEP)
        new.chmod(0o755)
        new.rename(LINKER)
    return str(LINKER)


# -- building -------------------------------------------------------------------------------------------------

def export():
    """The crates at their pinned commits, once."""
    if (WORK / "bin/Cargo.toml").exists():
        return
    new = build.fresh(build.OUT / f"train-{os.getpid()}")
    for crate in dict.fromkeys(corpus.WORKLOADS[w]["crate"] for w in rb.workloads(SPLIT)):
        rb.export(crate, new / "src" / crate)
    (new / "bin/src").mkdir(parents=True)
    shutil.copy(rb.HERE / f"{SPLIT}.rs", new / "bin/src/main.rs")
    (new / "bin/Cargo.toml").write_text(rb.cargo_toml(SPLIT))
    shutil.copy(rb.HERE / f"{SPLIT}.lock", new / "bin/Cargo.lock")
    try:
        new.rename(WORK)
    except OSError:  # another process was faster
        shutil.rmtree(new)


def binary(arm):
    return WORK / f"target-{arm}" / rb.TRIPLE / "release/workloads"


def log_of(arm):
    return WORK / f"{arm}.jsonl"


def cargo(cwd, arm, target, verb, log=None, options=(), **more):
    env = build.environment(arm, log, CARGO_TARGET_DIR=str(target), RUSTFLAGS=" ".join([f"-Zllvm-plugins={build.plugin()}", *rb.FLAGS.split(), *options]),
                            **{f"CARGO_TARGET_{rb.TRIPLE.upper().replace('-', '_')}_LINKER": linker()}, **more)
    return subprocess.run(["cargo", *verb, "--offline", "-j1", "--target", rb.TRIPLE], cwd=cwd, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)


def arm(name):
    start = time.monotonic()
    export()
    target = build.fresh(WORK / f"target-{name}")
    r = cargo(WORK / "bin", name, target, ("build", "--release", "--locked"), log_of(name))
    if r.returncode:
        raise SystemExit(f"{name}: build failed\n{r.stderr[-4000:]}")
    said = [x for x in r.stderr.splitlines() if "pare_vec_prefix:" in x]
    lines = [json.loads(x) for x in log_of(name).read_text().splitlines()] if log_of(name).exists() else []
    print(f"{name}: built in {time.monotonic() - start:.0f} s, {len(lines)} loops in the log, {sum(x['applied'] for x in lines)} changed", *said[:5], sep="\n  ", flush=True)


# -- running ----------------------------------------------------------------------------------------------------

def run(path, args, pin=None):
    """(result, nanoseconds)"""
    r = subprocess.run([*(["taskset", "-c", str(pin)] if pin is not None else []), path, *args], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{path} {args}: exit code {r.returncode} {r.stderr[-600:]}")
    return r.stdout, r.stderr


def workload(path, name, pin=None):
    out, err = run(path, [name, WORK / "src"], pin)
    return out.split()[1], int(err.split()[-1])


def small(path, name, n, turns, pin=None):
    out, _ = run(path, ["time", name, str(n), str(turns)], pin)
    return out.split()[0], int(out.split()[1])


def check(arms, only):
    bad = 0
    for w in only or rb.workloads(SPLIT):
        for a in arms:
            got, want = workload(binary(a), w)[0], corpus.WORKLOADS[w]["result"]
            bad += got != want
            if got != want:
                print(f"{w} {a}: computed {got}, expected {want}")
    print(f"{len(only or rb.workloads(SPLIT)) * len(arms)} runs, {bad} wrong")
    return bad


def callgrind(path, name, *args):
    """(output, {function: instructions of its own}) inside work_<name>."""
    out = build.OUT / f"{name}.{os.getpid()}.callgrind"
    r = subprocess.run(["valgrind", "--tool=callgrind", f"--callgrind-out-file={out}", f"--toggle-collect=*work_{name}*", "--demangle=no", "--compress-strings=no", "--compress-pos=no", path, *(args or (name, WORK / "src"))],
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{name}: {r.stderr[-600:]}")
    cost, fn, callee = {}, "?", False
    for line in open(out, encoding="utf-8", errors="replace"):
        if line.startswith("fn="):
            fn = line[3:].strip()
        elif line.startswith("calls="):
            callee = True  # the next line is what the callee cost, and that is counted there
        elif line[0].isdigit():
            if not callee:
                cost[fn] = cost.get(fn, 0) + int(line.split()[1])
            callee = False
    out.unlink()
    return r.stdout.split(), cost


def save(name, value):
    """One file per item, so that parts can run side by side."""
    d = build.OUT / "results"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(value, indent=1) + "\n")


def count(arms, only, part):
    i, of = map(int, part.split("/"))
    for w in (only or rb.workloads(SPLIT))[i::of]:
        got = {a: callgrind(binary(a), w) for a in arms}
        if any(g[0][1] != corpus.WORKLOADS[w]["result"] for g in got.values()):
            raise SystemExit(f"{w}: wrong result under Callgrind")
        n = {a: sum(g[1].values()) for a, g in got.items()}
        fast = {a: sum(v for f, v in g[1].items() if "pare.fast" in f) for a, g in got.items()}
        save(f"count-{w}", {"instructions": n, "in fast functions": fast})
        print(f"{w:18}" + "  ".join(f"{a} {v}" + (f" ({v / n[arms[0]]:.4f}x, {100 * fast[a] / max(v, 1):.1f}% in fast functions)" if a != arms[0] else "") for a, v in n.items()), flush=True)


# -- times that do not depend on where the linker put a function -----------------------------------------------------

def link(program, seed):
    """`program` once more, with its functions in the order that belongs to `seed`."""
    out = program.parent / f"{program.name}-{seed}"
    if out.exists() and out.stat().st_mtime > program.stat().st_mtime:
        return out
    top = next((p for p in program.parents if p.name == "release"), program.parent)  # Cargo links somewhere below it
    keep = [k for k in top.rglob("*.relink") if k.name.startswith(program.name) and (k / "args").exists()]
    if len(keep) != 1:
        raise SystemExit(f"{program}: {len(keep)} saved links")
    args = (keep[0] / "args").read_text().splitlines()
    new = out.with_name(f"{out.name}.{os.getpid()}")  # another process may do the same
    args[args.index("-o") + 1] = str(new)
    r = subprocess.run(["cc", *args, f"-Wl,--shuffle-sections=.text*={seed}"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{program}: cannot link again\n{r.stderr[-2000:]}")
    new.rename(out)
    return out


def interval(values, rng, n=2000):
    draws = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return [round(x, 4) for x in (statistics.fmean(values), draws[n // 40], draws[-n // 40])]


def orders(programs, run_one, rounds, n_orders, seconds):
    """Arms take turns on CPU 0, every other round backwards. The best run of each program in an order says how fast that order is, and
    the interval is over the orders: how far the result would move if the linker had decided otherwise."""
    linked = {(a, s): link(p, s) for a, p in programs.items() for s in range(1, n_orders + 1)}
    base, *others = programs
    ms, ratios, results, start = {a: [] for a in programs}, {a: [] for a in others}, set(), time.monotonic()
    for s in range(1, n_orders + 1):
        times = {a: [] for a in programs}
        for i in range(rounds):
            for a in list(programs)[::1 if i % 2 else -1]:
                result, t = run_one(linked[a, s])
                results.add(result)
                times[a].append(t)
        for a in programs:
            ms[a].append(min(times[a]) / 1e6)
        for a in others:
            ratios[a].append(ms[a][-1] / ms[base][-1])
        if time.monotonic() - start > seconds and s >= 8:
            break
    if len(results) != 1:
        raise SystemExit(f"different results: {results}")
    rng = random.Random(1)
    return {"orders": len(ms[base]), "ms": {a: round(statistics.fmean(v), 4) for a, v in ms.items()}, "spread": {a: round(max(v) / min(v), 3) for a, v in ms.items()},
            "ratio": {a: interval(v, rng) for a, v in ratios.items()}, "load": round(os.getloadavg()[0], 1)}, results.pop()


def show(name, row):
    base, *others = row["ms"]
    print(f"{name:26}" + "  ".join(f"{base} {row['ms'][base]:.3f} -> {a} {row['ms'][a]:.3f} ms ({1 / r[0]:.2f}x as fast; time x{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}])" for a, r in row["ratio"].items())
          + f"  {row['orders']} orders, spread {row['spread'][base]:.2f}, load {row['load']}", flush=True)


def clock(arms, only, rounds, n_orders, seconds):
    for w in only or rb.workloads(SPLIT):
        row, result = orders({a: binary(a) for a in arms}, lambda p, w=w: workload(p, w, pin=0), rounds, n_orders, seconds)
        if result != corpus.WORKLOADS[w]["result"]:
            raise SystemExit(f"{w}: wrong result")
        save(f"time-{w}", row)
        show(w, row)


def micro_binary(arm):
    """micro.rs in this arm. Built again if it, the plugin or this folder changed."""
    d, key = MICRO / arm, "\n".join([str(build.plugin()), Path(build.plugin() + ".key").read_text(), (Path(__file__).parent / "micro.rs").read_text(), KEEP, repr(build.ARMS[arm]), repr(build.FLAGS)])
    MICRO.mkdir(parents=True, exist_ok=True)
    with open(MICRO / f"{arm}.lock", "w") as lock:  # another process may want the same one
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (d / "micro").exists() or not (d / "key").exists() or (d / "key").read_text() != key:
            build.fresh(d)
            build.rustc(Path(__file__).parent / "micro.rs", d / "micro", arm, d / "log.jsonl", (f"-Clinker={linker()}", f"--remap-path-prefix={Path(__file__).parent}=/src"))
            (d / "key").write_text(key)
    return d / "micro"


def micro(arms, only, sizes, rounds, n_orders, seconds):
    programs = {a: micro_binary(a) for a in arms}
    names = only or subprocess.run([programs[arms[0]]], capture_output=True, text=True, check=True).stdout.split()
    for f in names:
        for n in sizes:
            turns = max(1, int(20_000_000 / (n + 20)))
            row, _ = orders(programs, lambda p, f=f, n=n, t=turns: small(p, f, n, t, pin=0), rounds, n_orders, seconds)
            row["ns per call"] = {a: round(v * 1e6 / turns, 1) for a, v in row["ms"].items()}
            save(f"micro-{f}-{n}", row)
            show(f"{f} n={n}", row)


# -- real loops, called through the public functions of their crates --------------------------------------------------------

REAL = {"tiny-skia": [("gray", 512, 20), ("gray_alpha", 512, 20), ("rgb", 512, 15)], "exrs": [("decode", 256, 10), ("encode", 256, 4)]}  # case, side of the image, turns


def real_binary(crate, arm):
    """real/CRATE.rs as an example inside an exported copy of the crate, so that it gets the dependencies which that crate pins."""
    if corpus.CRATES[crate]["split"] != SPLIT:
        raise SystemExit(f"{crate} is not a Train crate")
    base = build.fresh(build.OUT / "real" / crate / arm)
    rb.export(crate, base / "src")
    lock = corpus.ROOT / corpus.CRATES[crate]["dir"] / "Cargo.lock"
    if not (base / "src/Cargo.lock").exists() and lock.exists():
        shutil.copy(lock, base / "src/Cargo.lock")
    shutil.copy(Path(__file__).parent / "real" / f"{crate}.rs", base / "src/examples/micro_real.rs")
    r = cargo(base / "src", arm, base / "target", ("build", "--release", "--example", "micro_real"), base / "log.jsonl", (f"--remap-path-prefix={base}=/real",))
    if r.returncode:
        raise SystemExit(f"{crate}: {r.stderr[-3000:]}")
    return base / "target" / rb.TRIPLE / "release/examples/micro_real"


def real(crates, rounds, n_orders, seconds):
    for crate in crates:
        programs = {a: real_binary(crate, a) for a in ("native", "vec")}
        for case, side, turns in REAL[crate]:
            got = {a: callgrind(p, "real", "time", case, str(side), "1") for a, p in programs.items()}
            n = {a: sum(g[1].values()) for a, g in got.items()}
            fast = {f: v for f, v in got["vec"][1].items() if "pare.fast" in f}
            row, _ = orders(programs, lambda p, c=case, s=side, t=turns: small(p, c, s, t, pin=0), rounds, n_orders, seconds)
            row |= {"instructions": n, "in fast functions": sum(fast.values()), "same": len({g[0][0] for g in got.values()}) == 1}
            save(f"real-{crate}-{case}", row)
            show(f"{crate} {case}", row)
            print(f"    instructions {n['native']} -> {n['vec']} ({n['vec'] / n['native']:.4f}x), {sum(fast.values())} of them in {len(fast)} fast functions; results {'the same' if row['same'] else 'DIFFERENT'}", flush=True)


# -- a crate's own tests ------------------------------------------------------------------------------------------------

def outcome(r):
    return sorted(re.findall(r"^test (.+?) \.\.\. (\w+)", r.stdout, re.M)), len(re.findall(r"^test result:", r.stdout, re.M))


def tests(crates):
    bad = 0
    for crate in crates:
        if corpus.CRATES[crate]["split"] != SPLIT:
            raise SystemExit(f"{crate} is not a Train crate")
        base = build.fresh(build.OUT / "tests" / crate)
        rb.export(crate, base / "src")
        repo = corpus.ROOT / corpus.CRATES[crate]["dir"]
        if not (base / "src/Cargo.lock").exists() and (repo / "Cargo.lock").exists():
            shutil.copy(repo / "Cargo.lock", base / "src/Cargo.lock")
        got = {a: cargo(base / "src", a, base / f"target-{a}", ("test", "--release", "--no-fail-fast"), base / f"{a}.jsonl") for a in ("native", "vec")}
        (native, suites), (vec, again) = outcome(got["native"]), outcome(got["vec"])
        log = [json.loads(x) for x in (base / "vec.jsonl").read_text().splitlines()] if (base / "vec.jsonl").exists() else []
        row = {"crate": crate, "suites": suites, "passed": sum(x == "ok" for _, x in native), "failed": sum(x == "FAILED" for _, x in native), "same": native == vec and suites == again, "changed": sum(x["applied"] for x in log)}
        if not suites:
            row["why"] = (re.findall(r"^error.*", got["native"].stderr, re.M) or [got["native"].stderr[-200:]])[0][:200]
        elif not row["same"]:
            row["different"] = [str(x) for x in set(native) ^ set(vec)][:10] or got["vec"].stderr[-600:]
        bad += bool(suites) and not row["same"]
        save(f"tests-{crate}", row)
        print(json.dumps(row), flush=True)
    return bad


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("command", choices=("arm", "check", "count", "time", "micro", "real", "tests"))
    a.add_argument("names", nargs="+")
    a.add_argument("--only", nargs="*")
    a.add_argument("--sizes", type=int, nargs="*", default=[1000])
    a.add_argument("--rounds", type=int, default=5)
    a.add_argument("--orders", type=int, default=24)
    a.add_argument("--seconds", type=float, default=60)
    a.add_argument("--part", default="0/1")
    a = a.parse_args(argv)
    build.isolate()
    if a.command == "arm":
        return [arm(n) for n in a.names] and 0
    if a.command == "check":
        return bool(check(a.names, a.only))
    if a.command == "count":
        return count(a.names, a.only, a.part)
    if a.command == "time":
        return clock(a.names, a.only, a.rounds, a.orders, a.seconds)
    if a.command == "micro":
        return micro(a.names, a.only, a.sizes, a.rounds, a.orders, a.seconds)
    if a.command == "real":
        return real(a.names, a.rounds, a.orders, a.seconds)
    return bool(tests(a.names))


if __name__ == "__main__":
    sys.exit(main())
