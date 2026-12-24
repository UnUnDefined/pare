#!/usr/bin/env python3
"""Train and Val-1: native LLVM against native LLVM plus the plan.

    python3 -B tools/pare_opt_x86/bench_x86.py [--split train|val|both] [--steps count,wall,time] [--rounds 9]
    python3 -B tools/pare_opt_x86/bench_x86.py --blind [--split train|val|val2|both] [--steps build,time] [--rounds 9]
    python3 -B tools/pare_opt_x86/bench_x86.py --sweep 4,8,16      how many turns should a search peel? Train only

Functions start at multiples of 64 bytes in all builds, plain included, unless --no-align64 is given.

Four builds per split and flavour, all with -C target-cpu=native:

    plain    no plugin at all. This is what everything is compared with
    survey   both plugins loaded, nothing changed: contracts of layer 1 and one fingerprint per function
    all      both plugins loaded, every proved loop lowered
    pare     both plugins loaded, only the loops of functions that `all` made cheaper

A proof says that a rewrite is right, not that it pays: skipping three bytes with a vector costs more than three turns.
So functions are kept by measurement, on the same workloads that are reported afterwards. That is profile-guided
optimisation with the profile taken from the test input, and the numbers have to be read that way.

--blind measures what somebody gets who has no profile. Nothing is chosen by what it did here. Two builds instead of `pare`:

    safe     every proved loop. A search makes its first turns as before (`planner.PEEL`) and only then touches a vector, so
             a short one costs what it did. This is what the planner writes, and the default
    all      the same, but searches ask for a vector at once. That is what `all` was before there was peeling

It is the only mode for Val-2, the split that nobody has looked at.

Sources are exported from the pinned commits, so no checkout is touched.
"""
import argparse
import collections
import concurrent.futures
import json
import os
import random
import re
import resource
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools", ROOT / "tools/pare_bench"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import corpus  # noqa: E402
import runtime_bench as rb  # noqa: E402
from pare_opt_x86 import kernels, planner  # noqa: E402

os.environ.setdefault("EVIS_USE_LIBEVIS", "0")  # this and all that import it load the old plugins, so the proofs have to be about those

OUT = ROOT / "target/pare-opt-x86"
# Two flavours. `wall` is what gets timed: everything this processor has. Valgrind 3.22 cannot decode GFNI, AVX-VNNI and carry-less
# multiplication in 256 bits, so instructions are counted in builds without those three. That holds for both sides alike. A CRC is
# folded in registers of 128 bits there and of 256 in what gets timed. And it reads no symbols, so counts nothing, when the relro
# segment ends just where a page does and the kernel makes one mapping of two. Without relro there is only one.
FLAVOURS = {"wall": "-C target-cpu=native", "count": "-C target-cpu=native -C target-feature=-gfni,-avxvnni,-vpclmulqdq -C relro-level=off"}
FLAGS = "-C opt-level=3 -C debuginfo=2 --cap-lints allow "
JOBS = int(os.environ.get("PARE_BUILD_JOBS", 2))  # pare_slot.py says how many
# Every function starts at a multiple of 64 bytes. Where the linker puts a function moves the time of the same code by up to 21%; with
# this the time spreads 31% to 74% less over link orders, for 1.9% more code (docs/wave_d09_thinlto_layout_report.md). It is in the
# flags of both sides or of neither. The command line has it on, `--no-align64` is how it was before; who imports this file says
# `align64()` first. Instruction counts do not depend on it.
ALIGN64 = "-C llvm-args=-align-all-functions=6"
aligned = False


def prepare(split, folder=OUT):
    """The benchmark program of a split and the sources of its crates."""
    w = folder / split
    if not (w / "bin/Cargo.lock").exists():
        shutil.rmtree(w, ignore_errors=True)
        for crate in dict.fromkeys(corpus.WORKLOADS[x]["crate"] for x in rb.workloads(split)):
            rb.export(crate, w / "src" / crate)
        (w / "bin/src").mkdir(parents=True)
        shutil.copy(rb.HERE / f"{split}.rs", w / "bin/src/main.rs")
        (w / "bin/Cargo.toml").write_text(rb.cargo_toml(split))
        shutil.copy(rb.HERE / f"{split}.lock", w / "bin/Cargo.lock")
    return w


resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # a crash is a result here, not something to write to disk


def environment(**more):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_") and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")}
    return {**env, "CARGO_INCREMENTAL": "0", "CARGO_BUILD_JOBS": str(JOBS), **more}


def plugins():
    return f"-Zllvm-plugins={rb.plugin()} -Zllvm-plugins={kernels.plugin()} "


def align64(on=True):
    """Builds from here on have functions at multiples of 64 bytes, or not."""
    global aligned
    aligned = on


def flags(arm, flavour):
    return ("" if arm == "plain" else plugins()) + FLAGS + FLAVOURS[flavour] + (f" {ALIGN64}" if aligned else "")


def folder(split, flavour):
    return OUT / split / flavour


def binary(split, arm, flavour):
    return folder(split, flavour) / f"target-{arm}" / rb.TRIPLE / "release/workloads"


def build(split, arm, flavour, **more):
    w, target = prepare(split), folder(split, flavour) / f"target-{arm}"
    shutil.rmtree(target, ignore_errors=True)
    env = environment(CARGO_TARGET_DIR=str(target), RUSTFLAGS=flags(arm, flavour), **more)
    r = subprocess.run(["cargo", "build", "--release", "--locked", "--offline", f"-j{JOBS}", "--target", rb.TRIPLE], cwd=w / "bin", env=env,
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise SystemExit(f"{split} {arm}: build failed\n{r.stderr[-6000:]}")
    (target / "aligned").write_text(str(aligned))
    return binary(split, arm, flavour)


def survey(split, flavour):
    """Contracts and fingerprints from one build. Returns the two folders."""
    folders = folder(split, flavour) / "contracts", folder(split, flavour) / "survey"
    for f in folders:
        shutil.rmtree(f, ignore_errors=True)
        f.mkdir(parents=True)
    build(split, "survey", flavour, PARE_CONTRACT_OUT=str(folders[0]), PARE_X86_SURVEY=str(folders[1]), **{f"PARE_CONTRACT_{k}": v for k, v in rb.MODES.items()})
    return folders


def lower(split, flavour, plan, arm="pare"):
    """Build with a plan. Returns what the plugin said about each entry."""
    log = folder(split, flavour) / f"{arm}.log.jsonl"
    log.unlink(missing_ok=True)
    build(split, arm, flavour, PARE_X86_PLAN=str(plan), PARE_X86_LOG=str(log))
    return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []


# -- measuring ----------------------------------------------------------------------------------------------------------

def once(path, split, name, cpu=0):
    r = subprocess.run(["taskset", "-c", str(cpu), path, name, OUT / split / "src"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{path} {name}: {r.stderr[-600:]}")
    return r.stdout.split()[1], int(r.stderr.split()[-1])


def callgrind(path, split, name, out=None):
    """(instructions inside the workload, result), counted by Valgrind."""
    out = out or path.parent / f"{name}.callgrind"
    r = subprocess.run(["valgrind", "--tool=callgrind", "--demangle=no", f"--callgrind-out-file={out}", f"--toggle-collect=*work_{name}*", path, name, OUT / split / "src"],
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"callgrind {path} {name}: {r.stderr[-900:]}")
    m = re.search(r"^(?:summary|totals): (\d+)", out.read_text(), re.M)
    if not int(m.group(1)):
        raise SystemExit(f"callgrind {path} {name}: nothing was counted. Does Valgrind see the function work_{name}?")
    return int(m.group(1)), r.stdout.split()[1]


def by_function(out):
    """function -> its own instructions, from a callgrind file"""
    names, cost, fn, skip = {}, collections.Counter(), None, False
    for line in Path(out).read_text().splitlines():
        if line.startswith("fn="):
            m = re.match(r"fn=\((\d+)\)(?: (.*))?", line)
            if m.group(2):
                names[m.group(1)] = m.group(2)
            fn = names[m.group(1)]
        elif m := re.match(r"cfn=\((\d+)\)(?: (.*))?", line):
            if m.group(2):
                names[m.group(1)] = m.group(2)
        elif line.startswith("calls="):
            skip = True
        elif re.match(r"[+\-*\d]", line) and fn:
            if not skip:
                cost[fn] += int(line.split()[1]) if len(line.split()) > 1 else 0
            skip = False
    return cost


# -- choosing ---------------------------------------------------------------------------------------------------------

GAIN = 0.95  # a function stays lowered if it needs at most this share of the instructions it needed before


def plain_name(symbol):
    """A symbol without the hashes of its crates: they depend on the compiler flags."""
    return re.sub(r"Cs[0-9a-zA-Z]+?_", "Cs_", symbol)


def costs(split, arm, flavour="count", names=None):
    """(workload -> (instructions, result), workload -> function -> instructions)"""
    path, names = binary(split, arm, flavour), names or rb.workloads(split)
    with concurrent.futures.ThreadPoolExecutor(JOBS) as pool:
        rows = dict(zip(names, pool.map(lambda n: callgrind(path, split, n), names)))
    inside = {}
    for n in names:
        inside[n] = collections.Counter()
        for fn, k in by_function(path.parent / f"{n}.callgrind").items():
            inside[n][plain_name(fn)] += k
    return rows, inside


def choose(entries, before, after):
    """(functions worth it, a row for every lowered function that ran). `before` and `after` are what `costs` counted."""
    kinds = collections.defaultdict(set)
    for e in entries:
        kinds[plain_name(e["function"])].add(e["kind"])
    old, new = (sum(x, collections.Counter()) for x in (before, after))
    limbs = [f for f, k in kinds.items() if "limbs" in k and new[f]]
    rows = []
    for f, k in kinds.items():
        if not old[f]:
            continue
        # The limb kernel is a function of its own. Its cost goes to its callers; with more than one, to each in full.
        now = new[f] + (new["pare_x86_mul_acc"] if f in limbs else 0)
        rows.append({"function": f, "kinds": sorted(k), "before": old[f], "after": now, "kept": now <= GAIN * old[f]})
    rows.sort(key=lambda r: r["after"] - r["before"])
    return {r["function"] for r in rows if r["kept"]}, rows


def plan(split, flavour, keep=None, short=()):
    """Plan every loop of the survey, or those in the functions `keep`. Checksums in the functions `short` get only the
    instruction for one byte, no blocks. Returns (path, entries, refusals)."""
    w = folder(split, flavour)
    entries, evidence, refused = planner.make(w / "contracts", w / "survey", JOBS)
    if keep is not None:
        entries = [e for e in entries if plain_name(e["function"]) in keep]
    for e in entries:
        if e["kind"] == "crc32c" and plain_name(e["function"]) in short:
            e["kind"] = "crc32c_step"
    path = w / ("x86_plan.json" if keep is not None else "x86_plan_all.json")
    kernels.write_plan(path, entries)
    path.with_suffix(".proofs.json").write_text(json.dumps({e["proof"]: evidence[e["proof"]] for e in entries}, indent=1))
    return path, entries, refused


def tally(log):
    return dict(collections.Counter(f"{r['kind']} {r['action']}{': ' + r['why'] if r['why'] else ''}" for r in log).most_common())


# -- the whole thing ----------------------------------------------------------------------------------------------------

def count(split):
    """Choose by instruction counts, then count again with only the chosen ones."""
    build(split, "plain", "count")
    survey(split, "count")
    path, entries, refused = plan(split, "count")
    said = tally(lower(split, "count", path, "all"))
    base, before = costs(split, "plain")
    everything, after = costs(split, "all")
    keep, rows = choose(entries, before.values(), after.values())
    short = {r["function"] for r in rows if r["kinds"] == ["crc32c"] and not r["kept"]}
    while True:  # a second time only if the instruction alone does not pay either
        path, kept, _ = plan(split, "count", keep | short, short)
        final = tally(lower(split, "count", path))
        now, inside = costs(split, "pare")
        again = {r["function"]: r for r in choose(kept, before.values(), inside.values())[1] if r["function"] in short}
        bad = {f for f, r in again.items() if not r["kept"]}
        rows = [r for r in rows if r["function"] not in again] + list(again.values())
        if not bad:
            break
        short -= bad
    return {"planned": len(entries), "refused": dict(refused.most_common()), "all": said, "functions": rows, "kept": final, "short": sorted(short),
            "workloads": {n: {"plain": base[n][0], "all": everything[n][0], "pare": now[n][0], "result": base[n][1],
                              "same_result": base[n][1] == everything[n][1] == now[n][1], "recorded_result": corpus.WORKLOADS[n]["result"] == base[n][1]} for n in base}}


def wall(split, keep, short):
    build(split, "plain", "wall")
    survey(split, "wall")
    path, entries, _ = plan(split, "wall", keep, short)
    return tally(lower(split, "wall", path))


def interval(ratios, seed=1):
    """The middle 95% of the medians of 2000 samples drawn from these."""
    rng = random.Random(seed)
    some = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(2000))
    return [some[49], some[1949]]


def timing(split, rounds, names=None, arms=("pare",)):
    """Runs on processor 0, one at a time, the builds in turn and every other round backwards. Ratios are plain / arm within a round,
    so more than 1 is faster. With one arm its numbers stand at the top, with more there is a table for each."""
    out = {}
    for arm in ("plain", *arms):  # programs may be from an earlier run, and all of them have to be of one kind
        note = folder(split, "wall") / f"target-{arm}/aligned"
        if (note.read_text() if note.exists() else "False") != str(aligned):
            raise SystemExit(f"{split} {arm}: this program was built {'without' if aligned else 'with'} --align64. Build it again, or time it as it was built")
    for n in names or rb.workloads(split):
        runs = {arm: [] for arm in ("plain", *arms)}
        for i in range(rounds):
            for arm in list(runs)[::1 if i % 2 else -1]:
                runs[arm].append(once(binary(split, arm, "wall"), split, n))
        if len({x for some in runs.values() for x, _ in some}) != 1:
            raise SystemExit(f"{split} {n}: results differ")
        plain, rows = [t for _, t in runs["plain"]], {}
        for arm in arms:
            mine = [t for _, t in runs[arm]]
            ratios = [x / y for x, y in zip(plain, mine)]
            rows[arm] = {f"{arm}_ns": min(mine), "min_ratio": min(plain) / min(mine), "median_ratio": statistics.median(ratios), "interval": interval(ratios), f"{arm}_median_ns": statistics.median(mine)}
        out[n] = {"plain_ns": min(plain), "plain_median_ns": statistics.median(plain), "rounds": rounds, **(rows[arms[0]] if len(arms) == 1 else rows)}
    return out


# -- without a profile --------------------------------------------------------------------------------------------------

BLIND = ("safe", "all")


def peeled(entries, turns, left=planner.LEFT):
    """The same plan with another number of turns in front of each search. None at all: the vector comes first, whatever is left."""
    return [{**e, "peel": turns, "min": left if turns else 1} if e["kind"] == "scan" and (e["peel"] or not turns) else e for e in entries]


def sweep(turns, split="train"):
    """Instructions per workload for several numbers of peeled turns, and for none. The choice is made on Train and nowhere else, so
    there is no other split to ask for. Only workloads that run a function with a search in it are counted again: in the others
    every function that runs is the one of the plain build."""
    build(split, "plain", "count")
    survey(split, "count")
    path, entries, _ = plan(split, "count")
    base, inside = costs(split, "plain")
    mine = {plain_name(e["function"]) for e in entries if e["kind"] == "scan"}
    names = [n for n in base if any(inside[n][f] for f in mine)]
    entries, out = [e for e in entries if e["kind"] == "scan"], {"plain": {n: base[n][0] for n in names}}
    for k in (0, *turns):
        arm = f"peel{k}"
        kernels.write_plan(path.with_name(f"x86_plan_{arm}.json"), peeled(entries, k))
        lower(split, "count", path.with_name(f"x86_plan_{arm}.json"), arm)
        got, _ = costs(split, arm, names=names)
        assert all(got[n][1] == base[n][1] for n in names), "wrong result"
        out[k] = {n: got[n][0] for n in names}
        ratio = {n: out[k][n] / base[n][0] for n in names}
        worst = sorted(ratio, key=ratio.get)
        print(f"peel {k:2}: mean over these {len(names)} workloads {statistics.geometric_mean(ratio.values()):.4f}x, worst " + ", ".join(f"{n} {ratio[n]:.4f}x" for n in worst[::-1][:4])
              + "; best " + ", ".join(f"{n} {ratio[n]:.4f}x" for n in worst[:4]), flush=True)
    return out


def blind(split):
    """Both builds in both flavours, what the plugin did in them, and the instructions of each workload."""
    out = {}
    for flavour in FLAVOURS:
        build(split, "plain", flavour)
        survey(split, flavour)
        path, entries, refused = plan(split, flavour)
        safe = path.with_name("x86_plan_safe.json")
        kernels.write_plan(safe, entries)
        kernels.write_plan(path, peeled(entries, 0))
        out[flavour] = {"proved": dict(collections.Counter(e["kind"] for e in entries)), "refused": dict(refused.most_common()),
                        "all": tally(lower(split, flavour, path, "all")), "safe": tally(lower(split, flavour, safe, "safe"))}
    got = {arm: costs(split, arm) for arm in ("plain", *BLIND)}
    out["changed"] = {arm: {n: sorted(f for f in got[arm][1][n] if f.startswith("pare_x86")) for n in rb.workloads(split)} for arm in BLIND}
    out["workloads"] = {n: {**{arm: got[arm][0][n][0] for arm in got}, "result": got["plain"][0][n][1], "same_result": len({got[arm][0][n][1] for arm in got}) == 1,
                             "recorded_result": corpus.WORKLOADS[n]["result"] == got["plain"][0][n][1]}  # not so if a crate has other code for this processor
                        for n in rb.workloads(split)}
    return out


def blind_table(split, r):
    rows, clock = r["blind"]["workloads"], r.get("blind_time", {})
    lines = ["", f"{split}, no profile used. Proved loops: {r['blind']['wall']['proved']}", f"  safe: {r['blind']['wall']['safe']}", f"  all:  {r['blind']['wall']['all']}"]
    for arm in BLIND:
        lines += ["", f"{arm}: native -> with the kernels", f"{'workload':24} {'instructions':>27} {'':>9}   {'median milliseconds':>20} {'median ratio':>13}  95% interval"]
        for n, c in sorted(rows.items(), key=lambda kv: -kv[1]["plain"] / kv[1][arm]):
            t = clock.get(n)
            lines.append(f"{n:24} {c['plain']:>12,} -> {c[arm]:>11,} (x{c['plain'] / c[arm]:.3f})" + ("" if c["same_result"] else " WRONG RESULT")
                         + (f"  {t['plain_median_ns'] / 1e6:8.3f} -> {t[arm][arm + '_median_ns'] / 1e6:8.3f} (x{t[arm]['median_ratio']:.3f})  {t[arm]['interval'][0]:.3f} to {t[arm]['interval'][1]:.3f}" if t else ""))
        geo = lambda xs: statistics.geometric_mean(xs)  # noqa: E731
        lines.append(f"{'geometric mean':24} instructions x{geo(c['plain'] / c[arm] for c in rows.values()):.4f}" + (f", time x{geo(t[arm]['median_ratio'] for t in clock.values()):.4f}" if clock else "")
                     + f", {sum(c['plain'] != c[arm] for c in rows.values())} of {len(rows)} workloads execute another number of instructions, all results as without them: {all(c['same_result'] for c in rows.values())}")
    other = [n for n, c in rows.items() if not c["recorded_result"]]
    lines.append(f"another result than the recorded one in every build, plain included, because the crate has other code for this processor: {', '.join(other) or 'none'}")
    return "\n".join(lines)


def dirty():
    """Crates whose checkout has changes. There must be none."""
    return [c for c in sorted({w["crate"] for w in corpus.WORKLOADS.values()}) if corpus.dirty(c)]


def table(r):
    lines = []
    for split, x in r.items():
        lines += ["", f"{split}: {x['count']['planned']} loops proved, kept {x['count']['kept']}",
                  f"{'workload':24} {'instructions':>27} {'':>8}   {'milliseconds':>19} {'min':>7} {'median':>7}"]
        for n, c in sorted(x["count"]["workloads"].items(), key=lambda kv: -kv[1]["plain"] / kv[1]["pare"]):
            t = x.get("time", {}).get(n)
            lines.append(f"{n:24} {c['plain']:>12,} -> {c['pare']:>11,} (x{c['plain'] / c['pare']:.3f})" + ("" if c["same_result"] else " WRONG RESULT")
                         + (f"  {t['plain_ns'] / 1e6:8.3f} -> {t['pare_ns'] / 1e6:7.3f} (x{t['min_ratio']:.3f}) (x{t['median_ratio']:.3f})" if t else ""))
        a, b = (sum(c[k] for c in x["count"]["workloads"].values()) for k in ("plain", "pare"))
        geo = statistics.geometric_mean(c["plain"] / c["pare"] for c in x["count"]["workloads"].values())
        lines.append(f"{'sum':24} {a:>12,} -> {b:>11,} (x{a / b:.3f}), geometric mean x{geo:.4f}")
    return "\n".join(lines)


def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", default="both", choices=("train", "val", "val2", "both"))
    a.add_argument("--steps", default=None, help="count,wall,time, or with --blind build,time")
    a.add_argument("--blind", action="store_true")
    a.add_argument("--sweep", default="", help="numbers of turns to peel, for example 4,8,16")
    a.add_argument("--rounds", type=int, default=9)
    a.add_argument("--align64", action=argparse.BooleanOptionalAction, default=True, help="functions at multiples of 64 bytes in every build, so that link order moves the times less")
    a = a.parse_args(argv)
    align64(a.align64)
    steps, ok, everything = (a.steps or ("build,time" if a.blind else "count,wall,time")).split(","), True, {}
    if a.sweep:
        out = OUT / "train/sweep.json"
        out.write_text(json.dumps(sweep([int(x) for x in a.sweep.split(",")]), indent=1))
        return 0
    if a.split == "val2":
        if not a.blind:
            raise SystemExit("Val-2 is measured with --blind and no other way: the other mode chooses by what it sees")
        import val2_bench  # from here on corpus.py and runtime_bench.py know the split
        val2_bench.prepare()
    if a.blind:
        for split in ("train", "val") if a.split == "both" else (a.split,):
            out = OUT / split / "results.json"
            r = json.loads(out.read_text()) if out.exists() else {}
            if "build" in steps:
                r["blind"] = blind(split)
            if "time" in steps:
                r["blind_load"], r["blind_time"], r["blind_align64"] = os.getloadavg(), timing(split, a.rounds, arms=BLIND), aligned
            out.write_text(json.dumps(r, indent=1))
            print(blind_table(split, r), flush=True)
            ok &= all(c["same_result"] for c in r["blind"]["workloads"].values())
        print("checkouts with changes:", ", ".join(dirty()) or "none")
        return 0 if ok and not dirty() else 1
    for split in ("train", "val") if a.split == "both" else (a.split,):
        out = OUT / split / "results.json"
        r = json.loads(out.read_text()) if out.exists() else {}
        if "count" in steps:
            r["count"] = count(split)
        if "wall" in steps:
            r["wall"] = wall(split, {f["function"] for f in r["count"]["functions"] if f["kept"]}, r["count"]["short"])
        if "time" in steps:
            r["load"], r["align64"] = os.getloadavg(), aligned
            r["time"] = timing(split, a.rounds)
        out.write_text(json.dumps(r, indent=1))
        everything[split] = r
        ok &= all(c["same_result"] for c in r["count"]["workloads"].values())
    print(table(everything))
    print("checkouts with changes:", ", ".join(dirty()) or "none")
    return 0 if ok and not dirty() else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
