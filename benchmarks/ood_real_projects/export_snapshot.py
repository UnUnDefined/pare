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


def render(snapshot, facts, suites):
    from statistics import median

    lines = ["# Pare on unmodified Rust projects", ""]
    first = facts["runs"][0]
    paired = [row for _, rows in suites for row in rows.values() if "speedup" in row]
    failed = sum(row["speedup"]["median"] < 0.97 for row in paired)
    lines += [
        f"**{len(paired)-failed}/{len(paired)} paired cases passed the 0.97× gate.** "
        f"The paired audit {'failed' if failed else 'passed'}. "
        "Candle has 16 native measurements and no eligible substitution.",
        "",
        f"{first['model']}, CPU {first['cpu']}, {first['rustc']}, `{first['flags']}`. "
        f"Each configuration used {first['rounds']} serial rounds. The baseline ran first on odd rounds. "
        "Speedup is the median of same-round baseline time divided by Pare time. "
        "A value below 1 is slower even when it passes the gate. Smaller changes can reflect layout or noise.",
        "",
        f"The store contained {len(first['store'])} certificates with empty axiom lists. "
        "Only the leaves listed for each workload were retained. The post-link audit extracted their bytes "
        "and compared each SHA-256 against the store. All paired output hashes agreed.",
        "",
        "[Full precision and spread](results.csv) · [Iterations and elapsed nanoseconds](samples.jsonl) · "
        "[Tests, revisions, signatures and ELF evidence](evidence.json) · [Reproduction](../README.md)",
        "",
        "## Upstream release gates", "",
        "| Package | Configuration | Passed | Ignored |", "|---|---|---:|---:|",
    ]
    printed = set()
    for report, rows in suites:
        project = report["project"]
        if project in printed:
            continue
        printed.add(project)
        for name, status in report["tests"].items():
            value = status.get("passed", status.get("success", status.get("unavailable")))
            lines.append(f"| {project} | {name} | {value} | {status.get('ignored', '—')} |")
    lines += ["", "The bstr bench count covers Criterion smoke checks. "
              "The optional generic SIMD configuration of Rust-bio is listed separately from its default tests."]
    for report, rows in suites:
        project = report["project"]
        name = report["features"] or "default"
        lines += ["", f"## {project} · {name}", ""]
        if not report["paired"]:
            lines += ["The optimized upstream FP32, f16, bf16 and scaled Q8_0 dots remain unchanged. "
                      "No certificate matched their complete semantics. A paired speedup is undefined.", "",
                      "| Case | Native ns |", "|---|---:|"]
            for case, row in rows.items():
                lines.append(f"| {case} | {row['baseline_ns']['median']:.4f} |")
            continue
        audit = report["audit"]
        misses = [k for k, row in rows.items() if row["speedup"]["median"] < 0.97]
        lines += [f"**{len(rows)-len(misses)}/{len(rows)} passed.** Linked "
                  + ", ".join(f"`{key}`" for key in audit["leaves"]) + ".", ""]
        if project == "bstr":
            for e in audit["entries"]:
                lines.append(f"- `{e['adapter']}` used the 32–127 B path "
                             f"{'when eligible' if e['short'] else 'in calibration only'} "
                             f"and a bulk threshold of {e['threshold']} B.")
            lines += ["", "Empty and initial high-bit exits can bypass the leaf. "
                      "Mixed input delegates to the upstream validator. See the [alignment investigation](../README.md).", ""]
        elif project == "image-png":
            decoded = [row["speedup"]["median"] for k, row in rows.items() if k.startswith("decode/")]
            lines += [f"Only public Sub calls for complete rows with bpp 1–4 can use the new kernels. "
                      f"The {len(decoded)} private decoder paths had a median ratio of {median(decoded):.5f}× "
                      f"({min(decoded):.5f}× to {max(decoded):.5f}×). Their calls stay inside the library.", ""]
        elif project == "rust-bio":
            lines += ["Hamming uses ELF interposition. Reverse complement uses an explicitly opted-in "
                      "temporary copy of the benchmark caller. The full byte alphabet passed an upstream "
                      "complement comparison. All allocations within the API remain timed.", ""]
            lines += ["The SIMD API remains upstream in both arms. Below, the baseline SIMD time is divided "
                      "by the time for the certified scalar replacement in the same round. "
                      "This compares two APIs. The regression gate checks each API against itself. "
                      "See also the [earlier replacement of both APIs](bio_both_adapters.json).", "",
                      "| Case | Pare relative to upstream SIMD |", "|---|---:|"]
            for case, ratios in report["vs_upstream_simd"].items():
                lines.append(f"| {case} | {ratios['median']:.5f}× |")
            lines.append("")
        lines += ["| Case | Bytes | Native ns | Pare ns | Paired ratio | Gate |",
                  "|---|---:|---:|---:|---:|---|"]
        for case, row in rows.items():
            lines.append(f"| {case} | {row['bytes']} | {row['baseline_ns']['median']:.4f} | "
                         f"{row['pare_ns']['median']:.4f} | {row['speedup']['median']:.5f}× | "
                         f"{'**FAIL**' if case in misses else 'PASS'} |")
    (snapshot / "RESULTS.md").write_text("\n".join(lines) + "\n")


def main():
    suites = []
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
                suites.append((report, rows))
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
    render(snapshot, facts, suites)


if __name__ == "__main__":
    main()
