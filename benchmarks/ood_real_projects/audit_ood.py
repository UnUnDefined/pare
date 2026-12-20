#!/usr/bin/env python3
"""Recompute paired statistics and re-extract each live leaf from its ELF."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from build import work
from gate import FLAGS, OUT, PROJECTS, TARGETS, clean, summary, test_dir
from pare_wrap_gen import ASCII, REV, audit_binary, certificates, check_entries, digest
from run_ood import FEATURES, simd_comparison, summarize


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_lock(lock, binary, certs):
    require(
        lock["schema"] == "pare.audit.v1" and lock["integration"] in ("elf_wrap", "shadow_overlay"),
        "unknown integration",
    )
    require(digest(binary.read_bytes()) == lock["binary_sha256"], "binary hash mismatch")
    entries = lock["entries"]
    check_entries(entries, certs)
    symbols = set(subprocess.check_output(["nm", "--defined-only", binary]).split())
    for entry in entries:
        require(("__wrap_" + entry["symbol"]).encode() in symbols, "wrapper missing")
        require(entry["symbol"].encode() in symbols, "original missing")
    keys = {k for e in entries for k in e["certificates"]}
    if lock["integration"] == "shadow_overlay":
        keys.add(REV)
    if any(e["adapter"] == "ascii" and e.get("short", e["threshold"] < 128) for e in entries):
        require(lock.get("short_leaves") == audit_binary(binary, certs, [ASCII], "_short"),
                "bad short-path linked evidence")
    require(keys and lock["leaves"] == audit_binary(binary, certs, keys), "bad linked evidence")


def test_gates(project, report, certs):
    root = OUT / project
    for feature in {"default", report["features"] or "default"}:
        log = root / f"test-{feature}.log"
        counts = summary(log)
        require(counts == report["tests"][feature] and counts["passed"] > 0, "test counts changed")
    if project == "bstr":
        require(
            summary(root / "bench-test.log", True) == report["tests"]["bench"],
            "missing upstream benchmark smoke tests",
        )
        locks = list((test_dir(project) / "release").rglob("bstr-*.pare-lock.json"))
        require(len(locks) == 1, "no unique upstream bstr benchmark lock")
        lock = json.loads(locks[0].read_bytes())
        check_lock(lock, Path(lock["binary"]), certs)
        require(ASCII in lock["leaves"], "benchmark missed ASCII adapter")
        docs = list((test_dir(project) / "pare/doctests").glob("*.json"))
        require(
            any(any(e["adapter"] == "ascii" for e in json.loads(p.read_bytes())["entries"]) for p in docs),
            "no live ASCII doctest",
        )


def audit(project, features, revisions, certs, require_paired=False):
    target = work(project, features)
    report = json.loads((target / "report.json").read_bytes())
    trials = json.loads((target / "trials.json").read_bytes())
    plan = json.loads((target / "pare_plan.json").read_bytes())
    require((report["project"], report["features"]) == (project, features), "wrong project")
    require(
        report["flags"] == FLAGS and report["rustc"].startswith("rustc 1.99.0-nightly "),
        "wrong flags or toolchain",
    )
    require(report["revisions"] == revisions, "target commit changed")
    require(
        report["cargo_lock"] == digest((TARGETS / project / "Cargo.lock").read_bytes()),
        "dependency lock changed",
    )
    require(len(certs) == 51 and report["store"] == {k: c["bytes_sha256"] for k, c in certs.items()},
            "unexpected certificate inventory")
    test_gates(project, report, certs)
    paired = report["paired"]
    require(len(trials) == report["rounds"] and 15 <= len(trials) <= 20, "invalid round count")
    rows = summarize(trials, paired)
    require(rows == report["rows"], "results differ from raw samples")
    require(
        len(rows) == {"bstr": 39, "image-png": 39, "rust-bio": 10, "candle": 16}[project], "missing workloads"
    )
    require(digest((target / "baseline").read_bytes()) == report["baseline_sha256"], "baseline ELF changed")
    if not paired:
        require(
            not require_paired
            and not plan["entries"]
            and not plan.get("shadow_overlay")
            and project == "candle",
            "paired result required",
        )
        print(project, features or "default", "BASELINE ONLY", len(rows))
        return []
    lock = json.loads((target / "pare.pare-lock.json").read_bytes())
    require(lock == report["audit"] and lock["entries"] == plan["entries"], "lock disagrees with plan")
    check_lock(lock, target / "pare", certs)
    if project == "image-png":
        require(set(lock["leaves"]) == {f"scan:prefix_add_u8_s{i}" for i in range(1, 5)},
                "missing Sub scan")
    if project == "rust-bio":
        require(report["vs_upstream_simd"] == simd_comparison(trials), "wrong SIMD comparison")
        require(set(lock["leaves"]) == {"bytes:hamming_u8", REV}, "missing Hamming or IUPAC")
    if project == "bstr":
        require({e["adapter"] for e in lock["entries"]} == {"ascii", "validate"}, "missing bstr interception")
    fails = [
        (name, row["speedup"]["median"]) for name, row in rows.items() if row["speedup"]["median"] < 0.97
    ]
    print(project, features or "default", "FAIL" if fails else "PASS", len(rows), "paired cases")
    for name, speed in fails:
        print(f"  FAIL {name} {speed:.5f}x")
    return fails


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", nargs="*", default=list(PROJECTS))
    parser.add_argument("--require-paired", action="store_true")
    args = parser.parse_args()
    revisions = clean()
    certs = certificates()
    failed = False
    for project in args.projects:
        for feature in FEATURES[project]:
            try:
                failed |= bool(audit(project, feature, revisions, certs, args.require_paired))
            except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as e:
                print("FAIL", project, feature, e, file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
