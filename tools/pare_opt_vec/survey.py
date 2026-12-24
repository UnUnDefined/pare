#!/usr/bin/env python3
"""How many hot loops of the Train crates fill a growing buffer, how many of them can have a safe prefix, and what keeps the others from it?

    python3 -B tools/pare_opt_vec/survey.py run [--part I/N]      the Train workloads under Callgrind: what share of the instructions is executed in such loops
    python3 -B tools/pare_opt_vec/survey.py static [--part I/N]   every Train crate, compiled: how many such loops there are
    python3 -B tools/pare_opt_vec/survey.py report                both in one table, from the files that the parts left

The plugin only looks (PARE_VEC_SURVEY): it tries every loop on a copy of the function, all the way through LLVM's vectorizer, and throws
the copy away. So `qualifies` means that vector code came out, nothing less.

A loop is in the log if it has a call behind a test, or a call that grows a buffer. An executed instruction belongs to the smallest loop of
its function that holds its source position. Positions are those of the inlined code too, so two loops made from the same source line in
the same function cannot be told apart.

`run` needs `bench_vec.py arm survey` first. Its program is the native one: nothing was changed. Train only, and there is no option for
another split. A library crate alone has no generic code in it, because nobody says for which types, so `static` counts too few loops.
"""
import argparse
import bisect
import collections
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pare_opt_vec import bench_vec as bench, build  # noqa: E402
import corpus  # noqa: E402
import runtime_bench as rb  # noqa: E402

RESULTS = build.OUT / "results"


def read(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()] if Path(path).exists() else []


def plain(names):
    names = list(names)
    out = subprocess.run(["c++filt", "-s", "rust"], input="\n".join(names) + "\n", capture_output=True, text=True, check=True).stdout.splitlines()
    return {n: re.sub(r"\[[0-9a-f]{16}\]|::h[0-9a-f]{16}$", "", x) for n, x in zip(names, out)}


def callgrind(path, name):
    out = bench.WORK / f"{name}.survey.callgrind"
    r = subprocess.run(["valgrind", "--tool=callgrind", f"--callgrind-out-file={out}", f"--toggle-collect=*work_{name}*", "--dump-instr=yes", "--dump-line=no", "--compress-pos=no", "--compress-strings=no",
                        path, name, bench.WORK / "src"], capture_output=True, text=True)
    if r.returncode or r.stdout.split()[1] != corpus.WORKLOADS[name]["result"]:
        raise SystemExit(f"{name}: {r.stderr[-600:]}")
    with open(out, encoding="utf-8", errors="replace") as f:
        cost = rb.costs(f)
    out.unlink()  # large
    return cost


def run(part):
    i, of = map(int, part.split("/"))
    path = str(bench.binary("survey"))
    names = rb.symbols(path)
    starts, loops = [a for a, _, _ in names], collections.defaultdict(list)
    for r in read(bench.log_of("survey")):
        loops[r["function"]].append({**r, "locs": set(r["locs"])})
    for w in rb.workloads("train")[i::of]:
        cost = callgrind(path, w)
        chains, last = rb.source_chains(path, sorted({at for where, at in cost if where == path})), (None, "")
        share, calls, every = collections.Counter(), collections.Counter(), sum(cost.values())
        for (where, at), n in sorted(cost.items(), key=lambda x: x[0][1]):
            if where != path:
                continue
            j = bisect.bisect_right(starts, at) - 1
            if j < 0 or at >= names[j][1]:
                continue
            chain = chains[at]
            if chain.split("<")[0].endswith((":0", ":?")) and last[0] == j:
                chain = last[1]
            last = j, chain
            if any(re.search("grow_one|finish_grow|reserve_for_push|do_reserve_and_handle", x) for x in names[j][2]):
                calls["in the functions that grow a buffer"] += n
            of_it = [(f, k) for f in sorted(names[j][2]) for k, r in enumerate(loops.get(f, ())) if chain in r["locs"]]
            if of_it:
                share[min(of_it, key=lambda x: len(loops[x[0]][x[1]]["locs"]))] += n
        shown = plain({f for f, _ in share})
        rows = [{"function": shown[f], "header": loops[f][k]["header"], "share": round(100 * n / every, 3), **{x: loops[f][k][x] for x in ("growth", "vector", "bits", "size", "checks", "why")},
                 "calls": sorted(set(plain(loops[f][k]["calls"]).values()))[:6]} for (f, k), n in share.most_common()]
        row = {"workload": w, "instructions": every, "growing": round(100 * calls["in the functions that grow a buffer"] / every, 3), "loops": rows}
        bench.save(f"survey-run-{w}", row)
        g = [r for r in rows if r["growth"]]
        print(f"{w:18} in loops that grow a buffer {sum(r['share'] for r in g):6.2f}%, of these qualify {sum(r['share'] for r in g if r['vector']):6.2f}%; other loops with calls that qualify "
              f"{sum(r['share'] for r in rows if r['vector'] and not r['growth']):6.2f}%", flush=True)
        for r in rows[:6]:
            if r["share"] >= 1:
                print(f"    {r['share']:6.2f}% {'grows ' if r['growth'] else ''}{'QUALIFIES ' if r['vector'] else ''}{r['function'][:90]}  {'; '.join(r['why'][:3])}", flush=True)


def libraries(src):
    """Names of the libraries that this repository defines, as they are in the names of modules."""
    names = set()
    for f in src.rglob("Cargo.toml"):
        try:
            t = tomllib.loads(f.read_text())
            names.add((t.get("lib", {}).get("name") or t["package"]["name"]).replace("-", "_"))
        except (KeyError, tomllib.TOMLDecodeError):  # a workspace, or a template
            pass
    return names


def static(part):
    i, of = map(int, part.split("/"))
    for crate in [c for c, e in corpus.CRATES.items() if e["split"] == "train" and e["dir"]][i::of]:
        entry, base = corpus.CRATES[crate], build.fresh(build.OUT / "static" / crate)
        rb.export(crate, base / "src")
        lock = corpus.ROOT / entry["dir"] / "Cargo.lock"
        if not (base / "src/Cargo.lock").exists() and lock.exists():
            shutil.copy(lock, base / "src/Cargo.lock")
        rows, errors, mine = [], [], libraries(base / "src")
        for j, where in enumerate([p["path"] for p in entry.get("packages", ())] or ["."]):  # without a list, the root and what it builds by default
            log = base / f"{j}.jsonl"
            r = bench.cargo(base / "src" / where, "survey", base / "target", ("build", "--release", "--lib"), log, CARGO_PROFILE_RELEASE_LTO="off")  # a library built for LTO stops before the vectorizer
            if r.returncode:
                errors.append((re.findall(r"^error.*", r.stderr, re.M) or [r.stderr[-200:]])[0][:200])
            rows += [x for x in read(log) if x["module"].split(".")[0] in mine]
        shown = plain({r["function"] for r in rows})
        bench.save(f"survey-static-{crate}", {"crate": crate, "errors": errors, "loops": [{"function": shown[r["function"]], **{k: r[k] for k in ("header", "growth", "vector", "bits", "size", "checks", "why")}} for r in rows]})
        shutil.rmtree(base / "target", ignore_errors=True)
        g = [r for r in rows if r["growth"]]
        print(f"{crate:18} {len(g):4} loops grow a buffer, {sum(r['vector'] for r in g):3} qualify; {len(rows) - len(g):4} others have a call behind a test, {sum(r['vector'] for r in rows if not r['growth']):3} qualify", *errors[:1], flush=True)


def report():
    runs, builds = ([json.loads(f.read_text()) for f in sorted(RESULTS.glob(p))] for p in ("survey-run-*.json", "survey-static-*.json"))
    n = len(runs)
    if n:
        def mean(test):
            return sum(r["share"] for w in runs for r in w["loops"] if test(r)) / n
        print(f"{n} Train workloads, means of the shares of executed instructions")
        print(f"  in loops with a call behind a test, or that grow a buffer  {mean(lambda r: True):6.2f}%")
        print(f"  in loops that grow a buffer                                {mean(lambda r: r['growth']):6.2f}%")
        print(f"  of these qualify                                           {mean(lambda r: r['growth'] and r['vector']):6.2f}%")
        print(f"  others that qualify                                        {mean(lambda r: not r['growth'] and r['vector']):6.2f}%")
        print(f"  in grow_one, finish_grow and the like                      {sum(w['growing'] for w in runs) / n:6.2f}%")
        hot = [(w["workload"], r) for w in runs for r in w["loops"] if r["growth"] and r["share"] >= 0.1]
        print(f"  {len(hot)} growing loops with 0.1% or more of a workload, {sum(r['vector'] for _, r in hot)} qualify")
        why = collections.defaultdict(lambda: [0, 0.0])
        for _, r in hot:
            if not r["vector"]:
                for x in list(dict.fromkeys(r["why"]))[:1]:
                    why[x][0] += 1
                    why[x][1] += r["share"] / n
        for x, (k, s) in sorted(why.items(), key=lambda x: -x[1][1]):
            print(f"    {k:4} loops {s:6.2f}%  {x}")
    if builds:
        good = [b for b in builds if not b["errors"]]
        g = [r for b in good for r in b["loops"] if r["growth"]]
        print(f"{len(builds)} Train crates compiled, {len(builds) - len(good)} failed ({', '.join(b['crate'] for b in builds if b['errors'])}); {len(g)} loops grow a buffer, {sum(r['vector'] for r in g)} qualify")
        for x, k in collections.Counter(r["why"][0] for r in g if r["why"] and not r["vector"]).most_common():
            print(f"    {k:4} loops  {x}")
        for b in good:
            for r in b["loops"]:
                if r["vector"]:
                    print(f"  {b['crate']:16} {'grows ' if r['growth'] else 'other '} {r['bits']} bits, {r['checks']} checks  {r['function'][:110]}")


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("command", choices=("run", "static", "report"))
    a.add_argument("--part", default="0/1")
    a = a.parse_args(argv)
    build.isolate()
    return report() if a.command == "report" else (run if a.command == "run" else static)(a.part)


if __name__ == "__main__":
    sys.exit(main())
