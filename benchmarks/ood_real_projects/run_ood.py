#!/usr/bin/env python3
"""Release gates, deterministic upstream workloads and paired CPU-pinned trials."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from statistics import median, quantiles

from build import fasta, library, link, work
from gate import FLAGS, HERE, OUT, PROJECTS, TARGETS, clean, test
from pare_cargo_wrap import build_wrapper
from pare_wrap_gen import REV, certificates, digest, save

FEATURES = {
    "bstr": [""],
    "rust-bio": ["", "runtime-dispatch-simd"],
    "image-png": ["benchmarks", "benchmarks,unstable", "benchmarks,zlib-rs"],
    "candle": [""],
}


def sample(cpu, binary, args):
    raw = subprocess.check_output(["taskset", "-c", str(cpu), binary, *args], text=True)
    data = {}
    for line in raw.splitlines():
        name, size, n, elapsed, checksum = line.split("\t")
        if name in data or int(n) <= 0 or int(elapsed) <= 0 or not re.fullmatch("[a-f0-9]{16}", checksum):
            raise ValueError(f"invalid sample {line}")
        data[name] = [int(size), checksum, int(n), int(elapsed)]
    if not data:
        raise ValueError("empty benchmark")
    return data


def measure(cpu, rounds, target, args, paired):
    variants = ["baseline", "pare"] if paired else ["baseline"]
    for v in variants:
        sample(cpu, target / v, args)  # whole-process warmup, plus per-case warmup
    trials = []
    for i in range(rounds):
        order = variants[::-1] if i % 2 else variants
        trials.append([[v, sample(cpu, target / v, args)] for v in order])
    return trials


def stats(values):
    q1, _, q3 = quantiles(values, n=4, method="inclusive")
    return {"median": median(values), "iqr": q3 - q1, "minimum": min(values), "maximum": max(values)}


def summarize(trials, paired):
    names = trials[0][0][1]
    rows = {}
    for i, trial in enumerate(trials):
        expected = ["baseline", "pare"] if paired else ["baseline"]
        if [v for v, _ in trial] != (expected[::-1] if i % 2 else expected):
            raise ValueError("incorrect pairing")
        for _, samples in trial:
            if samples.keys() != names.keys() or any(s[:2] != names[k][:2] for k, s in samples.items()):
                raise ValueError("different cases, sizes or output hashes")
    for name, (size, checksum, _, _) in names.items():
        times = {}
        for trial in trials:
            for v, samples in trial:
                n, elapsed = samples[name][2:]
                if n <= 0 or elapsed <= 0:
                    raise ValueError("nonpositive sample")
                times.setdefault(v, []).append(elapsed / n)
        row = {"bytes": size, "output": checksum, "baseline_ns": stats(times["baseline"])}
        if paired:
            ratios = [a / b for a, b in zip(times["baseline"], times["pare"])]
            row.update(
                pare_ns=stats(times["pare"]),
                speedup=stats(ratios),
                win_rate=sum(r > 1 for r in ratios) / len(ratios),
            )
        rows[name] = row
    return rows


def simd_comparison(trials):
    """Compare the wrapped scalar entry against the unchanged upstream SIMD entry."""
    results = {}
    for name in trials[0][0][1]:
        if "/hamming/" not in name:
            continue
        other = name.replace("/hamming/", "/simd_hamming/")
        ratios = []
        for trial in trials:
            pair = dict(trial)
            a, b = pair["baseline"][other], pair["pare"][name]
            if a[:2] != b[:2]:
                raise ValueError("Hamming implementations disagree")
            ratios.append((a[3] / a[2]) / (b[3] / b[2]))
        results[name] = stats(ratios)
    return results


def gates(project):
    results = {"default": test(project)}
    for features in FEATURES[project]:
        if features:
            results[features] = test(project, features)
    if project == "bstr":
        results["bench"] = test(project, bench=True)
    if project == "rust-bio":
        try:
            results["generic-simd"] = test(project, "generic-simd")
        except RuntimeError:
            text = (OUT / project / "test-generic-simd.log").read_text()
            if "bytecount" not in text or "no method named `to_int`" not in text:
                raise
            results["generic-simd"] = {"unavailable": "bytecount Mask::to_int (E0599)"}
    return results


def calibrate(project, features, cpu, target, plan):
    """Find a sustained crossover on synthetic inputs independent of the corpora."""
    for entry in plan["entries"]:
        entry["threshold"] = 32
    save(target / "pare_plan.json", plan)
    link(project, features, "pare")
    probe = measure(cpu, 8, target, ["calibrate"], True)
    rows = summarize(probe, True)
    for entry in plan["entries"]:
        cases = ("is_ascii",) if entry["adapter"] == "ascii" else ("to_str", "to_str_lossy")
        probes = sorted({row["bytes"] for row in rows.values() if row["bytes"] >= 32})
        speeds = [median(rows[f"probe-{n}/{case}"]["speedup"]["median"] for case in cases) for n in probes]
        # The short leaf and aligned bulk path are different algorithms.
        # Calibrate independently so the overlap at 192 cannot veto 32..127.
        short = [v for n, v in zip(probes, speeds) if n < 128]
        entry["threshold"] = next((n for i, n in enumerate(probes) if n >= 128 and min(speeds[i:]) >= 1.03), 2**63 - 1)
        entry["short"] = median(short) >= 1.0
    save(target / "calibration.json", {"samples": probe, "rows": rows})
    save(target / "pare_plan.json", plan)


def run(project, features, tests, cpu, rounds, rustc, revisions):
    target = work(project, features)
    plan = library(project, features)
    paired = bool(plan["entries"])
    if project == "bstr" and {e["adapter"] for e in plan["entries"]} != {"ascii", "validate"}:
        raise ValueError("bstr needs both audited boundaries")
    timings = {"baseline_ns": link(project, features, "baseline")}
    if project == "rust-bio" and os.getenv("PARE_SHADOW") == "1":
        cert = certificates()[REV]
        ir = target / "baseline.ll"
        source = (HERE / "bio.rs").read_bytes()
        plan["shadow_overlay"] = {
            "caller_ir": str(ir),
            "ir_sha256": digest(ir.read_bytes()),
            "source_sha256": digest(source),
            "calls": source.count(b"bio::alphabets::dna::revcomp("),
            "bytes_sha256": cert["bytes_sha256"],
        }
        save(target / "pare_plan.json", plan)
        paired = True
    if project == "bstr":
        calibrate(project, features, cpu, target, plan)
    if paired:
        timings["pare_ns"] = link(project, features, "pare")
    args = [TARGETS / project]
    if project == "rust-bio":
        args.append(fasta())
    trials = measure(cpu, rounds, target, args, paired)
    report = {
        "project": project,
        "features": features,
        "tests": tests,
        "rustc": rustc,
        "flags": FLAGS,
        "cpu": cpu,
        "model": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "revisions": revisions,
        "cargo_lock": digest((TARGETS / project / "Cargo.lock").read_bytes()),
        "baseline_sha256": digest((target / "baseline").read_bytes()),
        "discovery_ns": plan["discovery_ns"],
        "compile": timings,
        "paired": paired,
        "rounds": rounds,
        "store": {k: c["bytes_sha256"] for k, c in certificates().items()},
        "rows": summarize(trials, paired),
    }
    if paired:
        report["audit"] = json.loads((target / "pare.pare-lock.json").read_bytes())
    if project == "rust-bio":
        report["vs_upstream_simd"] = simd_comparison(trials)
    save(target / "trials.json", trials)
    save(target / "report.json", report)
    print(
        f"{project} {features or 'default'} {len(report['rows'])} cases "
        f"{'paired' if paired else 'baseline only'}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("projects", nargs="*", default=list(PROJECTS))
    p.add_argument("--rounds", type=int, choices=range(15, 21), default=16)
    p.add_argument("--cpu", type=int, default=int(os.getenv("BENCH_CPU", "0")))
    args = p.parse_args()
    if not set(args.projects) <= PROJECTS.keys() or args.cpu not in os.sched_getaffinity(0):
        p.error("unknown project or unavailable CPU")
    revisions = clean()
    rustc = subprocess.check_output(["rustc", "-V"], text=True).strip()
    if not rustc.startswith("rustc 1.99.0-nightly "):
        raise ValueError(rustc)
    build_wrapper()
    try:
        for project in args.projects:
            tests = gates(project)
            print(project, tests, flush=True)
            for features in FEATURES[project]:
                run(project, features, tests, args.cpu, args.rounds, rustc, revisions)
    finally:
        if clean() != revisions:
            raise ValueError("upstream revision changed during run")


if __name__ == "__main__":
    main()
