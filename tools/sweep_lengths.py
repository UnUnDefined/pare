#!/usr/bin/env python3
"""Retime the same trusted, verified comparison executables at extra lengths.

The default audit only reads saved data. --measure runs local --keep-elf
workers. Only use it on your own trusted build, on the original host.
"""

import argparse
import csv
import io
import json
import os
from pathlib import Path

from audit import require
from audit_synthesis import audit
import fuse
import optimize
import scheduled_chart
from synthesize import COLUMNS, digest, dump, evidence

SIZES = "1..65,95..97,127..129,191..193,255..257,511..513,1023..1025"
LAYOUTS = "0:0"
PAIRS = 12


def sweep(source, out, measure=False, four=None):
    audit(source)
    run = json.loads((source / "run.json").read_text())
    require(
        "tiny_limit" in run and not run["quick"], "need a full scheduled comparison"
    )
    if four:
        fuse.audit_four(source, four)
        batch = json.loads((four / "run.json").read_text())
        modes = ["rust_fused", "fused"]
    elif run.get("specialize"):
        modes = ["rattle_scheduled", "compact", "specialized"]
    else:
        modes = list(scheduled_chart.MODES)
    jobs = dict.fromkeys(optimize.workload(SIZES, LAYOUTS), modes)
    meta = {
        key: run[key]
        for key in ("tiny_limit", "baseline", "cpu", "rustc", "flags", "affinity")
    }
    meta.update(
        source_sha256=digest(source / "run.json"),
        sizes=SIZES,
        layouts=LAYOUTS,
        pairs=PAIRS,
        raw_sha256={},
    )
    if four:
        meta.update(baseline=batch["baseline"], four_sha256=digest(four / "run.json"))
    if measure:
        require(
            meta["affinity"] == sorted(os.sched_getaffinity(0)),
            "use the original CPU affinity",
        )
        out.mkdir(parents=True)
    output = io.StringIO()
    table = csv.writer(output, lineterminator="\n")
    table.writerow(COLUMNS)
    for entry in run["kernels"]:
        name = entry["directory"]
        kernel = json.loads((source / name / "kernel.json").read_text())
        if four:
            record = batch["kernels"][name]
            expected = record["assembly"]["elf_sha256"]
        else:
            require(
                set(modes) <= set(kernel["choices"]),
                f"{name} lacks requested direct controls",
            )
            expected = kernel["trial_sha256"]
        dest = out / name
        if measure:
            trial = (four or source) / name / "trial"
            require(
                trial.is_file() and digest(trial) == expected,
                "missing or changed --keep-elf worker",
            )
            dest.mkdir()
            optimize.measure(
                trial.resolve(), jobs, "holdout", PAIRS, 1000, dest, argv=("bench",)
            )
            require(digest(trial) == expected, "worker changed during timing")
        raw = dest / "holdout.csv"
        meta["raw_sha256"][name] = digest(raw)
        scores = optimize.read_scores(raw, jobs, PAIRS)
        for (key, mode), (ratio, count) in scores.items():
            won = optimize.passes((ratio, count), PAIRS, 1.1)
            table.writerow(
                [
                    entry["function"],
                    *key,
                    mode,
                    mode,
                    f"{ratio:.6f}",
                    count,
                    PAIRS,
                    "win" if won else "unconfirmed",
                    fuse.evidence(mode, record["reducer"], key[0])
                    if four
                    else evidence(mode, kernel["smt"], key[0]),
                ]
            )
    summary = out / "summary.csv"
    manifest = out / "run.json"
    if measure:
        dump(manifest, meta)
        summary.write_text(output.getvalue())
        if not four and not run.get("specialize"):
            scheduled_chart.render(out)
    require(
        json.loads(manifest.read_text()) == meta, "sweep metadata or raw timings differ"
    )
    require(summary.read_text() == output.getvalue(), "sweep summary differs")
    print(f"Checked {len(jobs) * len(run['kernels'])} extra cases per mode.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="full scheduled or specialized run")
    parser.add_argument("out", type=Path, help="separate length sweep directory")
    parser.add_argument(
        "--measure", action="store_true", help="execute trusted local workers"
    )
    parser.add_argument(
        "--four", type=Path, help="measure the checked four-update workers instead"
    )
    args = parser.parse_args()
    sweep(args.source, args.out, args.measure, args.four)
