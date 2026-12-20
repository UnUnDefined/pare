#!/usr/bin/env python3
"""Write portable tables, timing samples and compiler evidence for review."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

from audit_ood import audit
from build import FASTA, FASTA_SHA, work
from gate import HERE, clean, test_dir
from pare_wrap_gen import certificates, save
from run_ood import FEATURES

SYMBOLS = re.compile(
    r"4bstr(5ascii20first_non_ascii_byte|4utf88validate)\(|3png(14benchable_apis|6filter)8unfilter\("
    r"|3bio9alignment8distance(4simd)?7hamming\(|9BlockQ8_0.*7vec_dot\(|3cpu3avx\d+vec_dot_[bf16_32]+\("
    r"|3bio9alphabets3dna7revcompRhRShE"
)


def main():
    revisions = clean()
    certs = certificates()
    snapshot = HERE / "snapshot"
    snapshot.mkdir(exist_ok=True)
    facts = {"commits": revisions, "runs": [], "fasta": FASTA, "fasta_sha256": FASTA_SHA}
    metrics = ["baseline_ns", "pare_ns", "speedup"]
    fields = ["median", "iqr", "minimum", "maximum"]
    with (
        (snapshot / "results.csv").open("w", newline="") as dest,
        (snapshot / "samples.jsonl").open("w") as raw,
    ):
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(
            [
                "project",
                "features",
                "case",
                "bytes",
                "output",
                "status",
                "win_rate",
                *(m + "_" + f for m in metrics for f in fields),
            ]
        )
        for project, variants in FEATURES.items():
            for feature in variants:
                fails = dict(audit(project, feature, revisions, certs))
                target = work(project, feature)
                report = json.loads((target / "report.json").read_bytes())
                trials = json.loads((target / "trials.json").read_bytes())
                rows = report.pop("rows")
                report.pop("revisions")
                if "audit" in report:
                    report["audit"].pop("binary")
                build = json.loads((target / "build.json").read_bytes())
                report["signatures"] = []
                for file in [Path(build["ir"]), target / "baseline.ll"]:
                    with file.open() as inp:
                        report["signatures"].extend(
                            line.strip()
                            for line in inp
                            if line.startswith("define ") and SYMBOLS.search(line)
                        )
                facts["runs"].append(report)
                for case, row in rows.items():
                    status = ("FAIL" if case in fails else "PASS") if report["paired"] else "baseline"
                    writer.writerow(
                        [
                            project,
                            feature or "default",
                            case,
                            row["bytes"],
                            row["output"],
                            status,
                            row.get("win_rate"),
                            *(row.get(m, {}).get(f) for m in metrics for f in fields),
                        ]
                    )
                    samples = {"project": project, "feature": feature, "case": case}
                    for v in trials[0]:
                        name = v[0]
                        samples[name] = [dict(trial)[name][case][2:] for trial in trials]
                    raw.write(json.dumps(samples, separators=(",", ":")) + "\n")
    base = work("bstr", "")
    facts["overhead"] = json.loads((base / "overhead.json").read_bytes())
    facts["calibration"] = json.loads((base / "calibration.json").read_bytes())["rows"]
    root = test_dir("bstr")
    facts["doctest_binaries"] = Counter(
        e["adapter"]
        for file in (root / "pare/doctests").glob("*.json")
        for e in json.loads(file.read_bytes())["entries"]
    )
    lock = next((root / "release").rglob("bstr-*.pare-lock.json"))
    facts["upstream_bench"] = json.loads(lock.read_bytes())
    facts["upstream_bench"].pop("binary")
    save(snapshot / "evidence.json", facts)


if __name__ == "__main__":
    main()
