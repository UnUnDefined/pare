#!/usr/bin/env python3
"""Recompute a tuning run and optionally check the chosen assembly in your app."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import kernel
import optimize as opt
from proof import REV


def require(test, message):
    if not test:
        raise ValueError(message)


def audit(folder):
    meta = json.loads((folder / "run.json").read_text())
    checked = meta["rattle"] == "both checkers"
    train_pairs, pairs = (4, 6) if meta["quick"] else (6, 12)
    requests = {}
    with (folder / "train.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(int(row[c]) for c in opt.COLUMNS)
            if row["pair"] == "0":
                requests.setdefault(key, []).append(row["operation"])
    require(requests, "no measured cases")
    known = set(opt.ASSEMBLY)
    for k, ops in requests.items():
        allowed = known.copy()
        if meta["experimental"]:
            allowed.update(opt.EXTRA)
            if 0 < k[0] <= 128:
                allowed.add("exact")
        require(
            known <= set(ops) <= allowed and len(set(ops)) == len(ops),
            "bad candidate list",
        )
    scores = opt.read_scores(folder / "train.csv", requests, train_pairs)
    picks = opt.train(requests, scores, train_pairs)
    modes = ["selected", "dispatch"]
    plans = {mode: picks for mode in modes}
    for stage in ["confirm", "validate"]:
        jobs = {k: modes for k in set(plans["selected"]) | set(plans["dispatch"])}
        scores = opt.read_scores(folder / f"{stage}.csv", jobs, pairs)
        plans = {mode: opt.validate(plans[mode], scores, pairs, mode) for mode in modes}
    scores = opt.read_scores(
        folder / "holdout.csv", {k: modes for k in requests}, pairs
    )
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch)
        passed = opt.report(out, requests, plans, scores, pairs, checked)
        require(passed == meta["all_won"], "all_won differs")
        require(
            (out / "summary.csv").read_bytes() == (folder / "summary.csv").read_bytes(),
            "summary differs",
        )
    source = opt.policy(plans["selected"], plans["dispatch"]).encode()
    require(
        source == (folder / "policy.rs").read_bytes()
        and sha256(source).hexdigest() == meta["policy_sha256"],
        "policy differs",
    )
    hashes = {opt.ASSEMBLY[0]: kernel.DIGEST}
    hashes.update({opt.ASSEMBLY[i]: value[2] for i, value in opt.VARIANTS.items()})
    for phase in ["train", "confirm", "validate", "holdout"]:
        require(meta[phase]["symbols"] == hashes, f"{phase} symbol hashes differ")
    if checked:
        for name, digest in hashes.items():
            report = json.loads((folder / f"{name}.json").read_text())
            require(
                report["elf_sha256"] == meta["holdout"]["elf"]
                and report["kernel_sha256"] == digest
                and report["rattle_commit"] == REV
                and report["identity"] == "matched"
                and report["checker_sha256"]
                and report["core_sha256"],
                f"{name} report differs",
            )
    if (folder / "bridge-trial").is_file():
        require(
            opt.identities(folder / "bridge-trial") == meta["holdout"],
            "saved executable differs",
        )
    print("Recomputed policy and scores match the recorded run.")
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="output from cargo simd-optimize")
    parser.add_argument(
        "--elf",
        type=Path,
        help="check assembly used by the policy in an unstripped executable",
    )
    parser.add_argument(
        "--mode",
        choices=["selected", "dispatch"],
        help="limit required symbols to the policy used by this executable",
    )
    parser.add_argument(
        "--rattle", type=Path, help="run both checkers on required assembly in --elf"
    )
    args = parser.parse_args()
    if (args.rattle or args.mode) and not args.elf:
        parser.error("--mode and --rattle require --elf")
    plans = audit(args.folder)
    if not args.elf:
        return
    used = {
        name
        for mode, plan in plans.items()
        if args.mode in (None, mode)
        for name in plan.values()
    }
    required = used.intersection(opt.ASSEMBLY)
    if used - required:
        print("Outside the proof: " + ", ".join(sorted(used - required)))
    require(required, "no assembly selected in this mode to verify")
    elf = args.elf.resolve()
    before = opt.identities(elf, required)
    print(json.dumps(before, indent=2))
    if args.rattle:
        base = opt.ROOT / "target"
        base.mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="app-proof-", dir=base))
        print(f"Proof reports: {out}")
        opt.prove(elf, args.rattle.resolve(), out, required)
        require(
            before == opt.identities(elf, required), "executable changed during proof"
        )
        print("Both checkers passed for the requested assembly symbols.")
    else:
        print("Checked symbol bytes only.")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(f"Audit stopped: {exc}")
