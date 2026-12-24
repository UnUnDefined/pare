#!/usr/bin/env python3
"""Train and Val-1: native LLVM against native LLVM plus the loops of llvm-plugin/pare_x86_ext.cpp. No profile is used.

    python3 -B tools/pare_opt_x86_ext/bench_ext.py [--blind] [--split train|val|both] [--steps survey,plan,build,count,time,table] [--rounds 15]

Builds per split and flavour, all with -C target-cpu=native:

    plain    no plugin at all. This is what everything is compared with
    survey   the contract plugin and this one loaded, nothing changed: contracts of layer 1, and one turn of every loop
    ext      this plugin loaded with the plan

Which loops are lowered is decided by the proofs and by a count of machine instructions in `planner.py`, never by a run of the
workload: --blind is the only mode there is, and the flag only says so. The builds, the counting and the clock are those of
`tools/pare_opt_x86/bench_x86.py`, in a folder of its own and with at most two processes.
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools", ROOT / "tools/pare_bench"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from pare_opt_x86 import bench_x86 as base  # noqa: E402
from pare_opt_x86_ext import kernels, machine  # noqa: E402

OUT = ROOT / "target/pare-opt-x86-ext"
SPLITS = ("train", "val")
base.OUT, base.JOBS = OUT, 1  # one process here; `both` runs two of them side by side
base.prepare.__defaults__ = (OUT,)
base.plugins = lambda: f"-Zllvm-plugins={base.rb.plugin()} -Zllvm-plugins={kernels.plugin()} "
folder, rb = base.folder, base.rb
MODES = {"PARE_CONTRACT_BLOCKS_MIN": "1000000", **{f"PARE_CONTRACT_{k}": "1" for k in ("CALLS", "UNDEF", "FLOAT", "BLOCKS")}}  # loops only, with the places of their values: code between loops takes minutes in some crates


def survey(split, flavour):
    """Contracts and turns from one build. Returns the two folders."""
    folders = folder(split, flavour) / "contracts", folder(split, flavour) / "survey"
    for f in folders:
        shutil.rmtree(f, ignore_errors=True)
        f.mkdir(parents=True)
    base.build(split, "survey", flavour, PARE_CONTRACT_OUT=str(folders[0]), PARE_X86_EXT_SURVEY=str(folders[1]), **MODES)
    return folders


def lower(split, flavour, plan):
    """Build with a plan. Returns what the plugin said about each entry."""
    log = folder(split, flavour) / "ext.log.jsonl"
    log.unlink(missing_ok=True)
    base.build(split, "ext", flavour, PARE_X86_EXT_PLAN=str(plan), PARE_X86_EXT_LOG=str(log))
    return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []


def plan(split, flavour, *more):
    """Every loop that is proved and cheaper by the count of machine instructions. The planner is a program of its own, so its
    processes start clean. Returns (path, its report)."""
    w = folder(split, flavour)
    path = w / "plan.json"
    subprocess.run([sys.executable, "-B", ROOT / "tools/pare_opt_x86_ext/planner.py", w / "contracts", w / "survey", path, "--workers", "1", *more], check=True, env=base.environment())
    return path


def changed(inside, plain):
    """Functions that hold a fast loop and ran, with their own instructions before and after."""
    return {f: [plain[f], inside[f]] for f in inside if plain[f] != inside[f] and max(plain[f], inside[f]) > 1000}


def count(split):
    """Instructions of every workload in both builds."""
    got = {arm: base.costs(split, arm) for arm in ("plain", "ext")}
    return {n: {**{arm: got[arm][0][n][0] for arm in got}, "result": got["plain"][0][n][1], "same_result": got["plain"][0][n][1] == got["ext"][0][n][1],
                "recorded_result": base.corpus.WORKLOADS[n]["result"] == got["plain"][0][n][1],
                "functions": changed(got["ext"][1][n], got["plain"][1][n])} for n in rb.workloads(split)}


def table(split, r):
    rows, clock = r["count"], r.get("time", {})
    lines = ["", f"{split}: native -> with the loops of pare_x86_ext, no profile used", f"{'workload':24} {'instructions':>27} {'':>9}   {'median milliseconds':>20} {'median ratio':>13}  95% interval"]
    for n, c in sorted(rows.items(), key=lambda kv: -kv[1]["plain"] / kv[1]["ext"]):
        t = clock.get(n)
        lines.append(f"{n:24} {c['plain']:>12,} -> {c['ext']:>11,} (x{c['plain'] / c['ext']:.3f})" + ("" if c["same_result"] else " WRONG RESULT")
                     + (f"  {t['plain_median_ns'] / 1e6:8.3f} -> {t['ext_median_ns'] / 1e6:8.3f} (x{t['median_ratio']:.3f})  {t['interval'][0]:.3f} to {t['interval'][1]:.3f}" if t else ""))
    lines.append(f"{'geometric mean':24} instructions x{statistics.geometric_mean(c['plain'] / c['ext'] for c in rows.values()):.4f}"
                 + (f", time x{statistics.geometric_mean(t['median_ratio'] for t in clock.values()):.4f}" if clock else "")
                 + f"; {sum(c['plain'] != c['ext'] for c in rows.values())} of {len(rows)} workloads execute another number of instructions; all results as without the plugin: {all(c['same_result'] for c in rows.values())}")
    lines.append("another result than the recorded one in both builds, because the crate has other code for this processor: " + (", ".join(n for n, c in rows.items() if not c["recorded_result"]) or "none"))
    return "\n".join(lines)


def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", default="both", choices=(*SPLITS, "val2", "both"))
    a.add_argument("--blind", action="store_true")
    a.add_argument("--copies", action="store_true", help="also use the kernel for copies within one buffer, which costs yazi 11 percent of its time")
    a.add_argument("--steps", default="survey,plan,build,count,time,table")
    a.add_argument("--flavours", default="wall,count")
    a.add_argument("--rounds", type=int, default=15)
    a.add_argument("--only", default="", help="time only these workloads, with commas between them")
    a = a.parse_args(argv)
    steps, ok = a.steps.split(","), True
    if a.split == "val2":
        import val2_bench  # from here on corpus.py and runtime_bench.py know the split
        val2_bench.prepare()
    machine.quiet()
    for split in SPLITS if a.split == "both" else (a.split,):
        base.prepare(split)
        out = OUT / split / "results.json"
        r = json.loads(out.read_text()) if out.exists() else {}
        for flavour in a.flavours.split(","):
            if "survey" in steps:
                survey(split, flavour)
            if "plan" in steps:
                plan(split, flavour, *["--copies"] * a.copies)
            if "build" in steps:
                base.build(split, "plain", flavour)
                r.setdefault("log", {})[flavour] = base.tally(lower(split, flavour, folder(split, flavour) / "plan.json"))
                print(split, flavour, r["log"][flavour], flush=True)
        if "count" in steps:
            r["count"] = count(split)
        if "time" in steps:
            r["load"] = os.getloadavg()
            r["time"] = {**r.get("time", {}), **base.timing(split, a.rounds, [n for n in a.only.split(",") if n] or None, arms=("ext",))}
        out.write_text(json.dumps(r, indent=1))
        if "count" in r and "table" in steps:
            print(table(split, r), flush=True)
            ok &= all(c["same_result"] for c in r["count"].values())
    print("checkouts with changes:", ", ".join(base.dirty()) or "none")
    return 0 if ok and not base.dirty() else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
