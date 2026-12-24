#!/usr/bin/env python3
"""Layer 2A (compiler hints) and layer 2B (proved x86 kernels) in one release build, and what each of them adds.

    python3 -B tools/pare_opt_hints/combined.py build | check | count | time | report  [--split train|val] [--layouts 8] [--rounds 12] [--only WORKLOAD ...]

  native     rustc without any plugin
  hints      libpare_hints.so applies hints.json, in functions where that saved instructions
  x86        libpare_x86_lower.so applies its plan, in functions where that saved instructions
  combined   both, in one run of rustc

ORDER MATTERS. A plugin acts in the order of the command line, and here the hints come first. A plan of layer 2B is tied to the code of a
function by a hash, and its proofs are about that code. So for `combined` the contracts and the survey are made anew, by a build in which
the hints have been applied already: layer 2B proves what it needs about the changed function, its new loops included, and in the last build
it meets that very function again. Whatever does not fit is skipped, as always.

  look       nothing changes. Contracts, the record for the hints, and the survey for x86
  *-all      every proved hint, every proved kernel
  placebo    the functions that have hints are simplified once more and nothing else
  hints      only in functions that needed fewer instructions with them than without, and than in `placebo` (planner.pick).
             Contracts and survey of what they made of the code
  x86, combined     only in functions that needed at most 95% of the instructions with a kernel (bench_x86.choose)

So all three are chosen by a profile, and it is taken from the workloads that are reported. bench_hints.py also has the hints without that.

All arms are built with -C target-cpu=native without GFNI and AVX-VNNI, which Valgrind cannot decode, so what is counted is what is timed.
"""
import argparse
import collections
import concurrent.futures
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools/pare_bench")]
import corpus  # noqa: E402
import runtime_bench as rb  # noqa: E402
from pare_opt_hints import build, layouts, planner  # noqa: E402
from pare_opt_x86 import bench_x86 as bx, kernels, planner as x86_planner  # noqa: E402

OUT = ROOT / "target/pare-opt-hints/combined"
FLAVOUR = "count"
WORKERS = int(os.environ.get("PARE_WORKERS", 2))  # never more: this machine makes mistakes under load
ARMS = ("native", "hints", "x86", "combined")
ALONE = ("hints", "combined-all", "combined")  # where 64-bit multiplications stay out of vectors. Not where hints are chosen by a profile
bx.OUT, bx.JOBS = OUT, WORKERS


def folder(split):
    return bx.folder(split, FLAVOUR)


def binary(split, arm):
    return bx.binary(split, arm, FLAVOUR)


def flags(arm):
    if arm == "native":
        return bx.FLAGS + bx.FLAVOURS[FLAVOUR]
    contract, hints = build.plugins()
    return " ".join(f"-Zllvm-plugins={p}" for p in (hints, contract, kernels.plugin())) + " " + bx.FLAGS + bx.FLAVOURS[FLAVOUR]


def cargo(split, arm, **asked):
    w, target, start = bx.prepare(split, OUT), folder(split) / f"target-{arm}", time.monotonic()
    shutil.rmtree(target, ignore_errors=True)
    env = {**build.clean(), "CARGO_TARGET_DIR": str(target), "CARGO_INCREMENTAL": "0", "RUSTFLAGS": flags(arm), "PARE_HINTS_ANTISLP": str(int(arm in ALONE)), **layouts.variable(), **asked}
    r = subprocess.run(["cargo", "build", "--release", "--locked", "--offline", f"-j{WORKERS}", "--target", rb.TRIPLE], cwd=w / "bin", env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise SystemExit(f"{split} {arm}: build failed\n{r.stderr[-5000:]}")
    said = [x for x in r.stderr.splitlines() if "pare_" in x and ":" in x][:5]
    print(f"{split} {arm}: built in {time.monotonic() - start:.0f} s", *said, sep="\n  ", flush=True)


def fresh(*folders):
    for f in folders:
        shutil.rmtree(f, ignore_errors=True)
        f.mkdir(parents=True)


def watch(work):
    """Contracts and survey of whatever the passes before have left."""
    fresh(work / "contracts", work / "survey")
    return {"PARE_CONTRACT_OUT": str(work / "contracts"), "PARE_X86_SURVEY": str(work / "survey"), **{f"PARE_CONTRACT_{k}": str(v) for k, v in build.CONTRACT.items()}}


def with_hints(work, name="hints.json"):
    work.mkdir(parents=True, exist_ok=True)
    (work / "stats.jsonl").unlink(missing_ok=True)
    return {"PARE_HINTS_FILE": str(work.parent / name), "PARE_HINTS_STATS": str(work / "stats.jsonl")}


def lowered(split, arm, entries, **more):
    """Build with these kernels. What the plugin says it did."""
    work = folder(split) / arm
    fresh(work)
    kernels.write_plan(work / "x86_plan.json", entries)
    log = work / "x86.jsonl"
    cargo(split, arm, PARE_X86_PLAN=str(work / "x86_plan.json"), PARE_X86_LOG=str(log), **(with_hints(work) if more.get("hints") else {}))
    return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []


def make(split):
    base = folder(split)
    base.mkdir(parents=True, exist_ok=True)
    cargo(split, "native")
    look, hinted = base / "look", base / "hints"
    fresh(look, hinted, look / "record")
    cargo(split, "look", PARE_HINTS_RECORD=str(look / "record"), **watch(look))
    m = planner.plan(look / "contracts", look / "record", WORKERS, log=lambda *x: print(*x, flush=True), everywhere=True)
    (base / "hints-all.json").write_text(planner.seal(m))
    cargo(split, "hints-all", **with_hints(base / "hints-all", "hints-all.json"))
    cargo(split, "placebo", **with_hints(base / "placebo", "hints-all.json"), PARE_HINTS_PLACEBO="1")
    m, picked = planner.pick(m, *(sum(bx.costs(split, a, FLAVOUR)[1].values(), collections.Counter()) for a in ("native", "placebo", "hints-all")))
    (base / "hints.json").write_text(planner.seal(m))
    cargo(split, "hints", **with_hints(hinted), **watch(hinted))
    out = {"hints": {**m["summary"], "rows": picked}}
    for arm, seen, before, hints in (("x86", look, "native", False), ("combined", hinted, "hints", True)):
        entries, evidence, refused = x86_planner.make(seen / "contracts", seen / "survey", WORKERS)
        said = lowered(split, f"{arm}-all", entries, hints=hints)
        old, new = (bx.costs(split, a, FLAVOUR)[1] for a in (before, f"{arm}-all"))
        keep, rows = bx.choose(entries, old.values(), new.values())
        kept = [e for e in entries if bx.plain_name(e["function"]) in keep]
        final = lowered(split, arm, kept, hints=hints)
        (base / arm / "x86_proofs.json").write_text(json.dumps({e["proof"]: evidence[e["proof"]] for e in kept}, indent=1))
        out[arm] = {"proved": dict(collections.Counter(e["kind"] for e in entries)), "all": bx.tally(said), "kept": bx.tally(final), "functions": rows, "refused": dict(refused.most_common(12)),
                    "loops": sorted([bx.plain_name(e["function"]), e["kind"], e["header"]] for e in kept)}
    save(split, "build", out)


def save(split, key, value):
    path = OUT / split / "results.json"
    all_ = json.loads(path.read_text()) if path.exists() else {}
    all_.setdefault(key, {}).update(value)
    path.write_text(json.dumps(all_, indent=1) + "\n")


def names(split, only):
    return [w for w in rb.workloads(split) if not only or w in only]


def expected(split, only):
    """What native computes. ahash has other code for a processor with AES, so the recorded result is not always the right one here."""
    return {w: bx.once(binary(split, "native"), split, w)[0] for w in names(split, only)}


def check(split, only):
    want, bad = expected(split, only), []
    jobs = [(w, a) for w in want for a in ARMS[1:]]
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        for (w, a), (got, _) in zip(jobs, pool.map(lambda j: bx.once(binary(split, j[1]), split, j[0]), jobs)):
            if got != want[w]:
                bad.append(f"{w} {a}: computed {got}, native {want[w]}")
    other = [w for w, r in want.items() if r != corpus.WORKLOADS[w]["result"]]
    print(f"{split}: {len(jobs)} runs, {len(bad)} with another result than native; native itself differs from the recorded result in: {', '.join(other) or 'none'}", *bad, sep="\n  ", flush=True)
    save(split, "check", {"runs": len(jobs), "wrong": bad, "native differs from the record": other})
    return bad


def count(split, only):
    jobs = [(w, a) for w in names(split, only) for a in ARMS]
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        got = dict(zip(jobs, pool.map(lambda j: bx.callgrind(binary(split, j[1]), split, j[0])[0], jobs)))
    save(split, "count", {w: {a: got[w, a] for a in ARMS} for w in names(split, only)})


def report(split):
    r = json.loads((OUT / split / "results.json").read_text())
    print(f"\n{split}: {r['build']['hints']['hints']} of {r['build']['hints']['picked_from']['hints']} hints; x86 alone {r['build']['x86']['kept']}; after the hints {r['build']['combined']['kept']}")
    print(f"{'workload':22}{'instructions':>15}" + "".join(f"{a:>11}" for a in ARMS[1:]) + "     ms" + "".join(f"{a:>26}" for a in ARMS[1:]))
    for w, n in sorted(r["count"].items(), key=lambda x: x[1]["combined"] / x[1]["native"]):
        t = r.get("time", {}).get(w)
        print(f"{w:22}{n['native']:>15,}" + "".join(f"{n[a] / n['native']:>10.3f}x" for a in ARMS[1:])
              + (f"{t['ms']['native']:7.3f}" + "".join("{:>9.3f}x [{:.3f}, {:.3f}]".format(*t["against native"][a]) for a in ARMS[1:]) if t else ""))
    print(f"{'geometric mean':37}" + "".join(f"{statistics.geometric_mean(n[a] / n['native'] for n in r['count'].values()):>10.4f}x" for a in ARMS[1:])
          + ("       " + "".join(f"{statistics.geometric_mean(t['against native'][a][0] for t in r['time'].values()):>9.4f}x                " for a in ARMS[1:]) if r.get("time") else ""))


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("steps", nargs="+", choices=("build", "check", "count", "time", "report"))
    p.add_argument("--split", choices=corpus.SPLITS, action="append")
    p.add_argument("--layouts", type=int, default=8)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--only", nargs="*")
    a, bad = p.parse_args(argv), []
    build.isolate()
    for split in a.split or corpus.SPLITS:
        for step in a.steps:
            if step == "build":
                make(split)
            elif step == "check":
                bad += check(split, a.only)
            elif step == "count":
                count(split, a.only)
            elif step == "time":
                save(split, "time", layouts.measure({x: binary(split, x) for x in ARMS}, OUT / split / "src", names(split, a.only), a.layouts, a.rounds, OUT / split / "layouts", expected(split, a.only)))
            else:
                report(split)
    print("checkouts with changes:", ", ".join(bx.dirty()) or "none")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
