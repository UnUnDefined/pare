#!/usr/bin/env python3
"""Emit and benchmark four updates against four original calls and fused Rust.

--measure compiles trusted source, generates a new executable and checks
its Rattle symbol before running it. The default audit never runs a worker.
"""

import argparse
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from audit import require
from audit_synthesis import assembly, audit
import optimize as opt
from proof import ROOT
import synth_codegen as gen
import synth_fuse as fusion
import synth_rattle
import synth_smt
from synthesize import COLUMNS, FLAGS, digest, dump, linked, source_module

MODES = ["fused", "rust_fused", "scheduled_four"]
PAIRS = 12
VARIANT = "rattle_scheduled"


def glue(meta):
    params = ", ".join(meta["ir"]["order"])
    return f"""
include!("module.rs");
#[inline(never)]
pub fn scalar({fusion.ARGS}) {{
    for k in keys {{super::original::{meta["function"]}({params});}}
}}

#[inline(never)]
fn scheduled_four({fusion.ARGS}) {{
    for k in keys {{rattle_scheduled(dst,src,k);}}
}}

pub fn oracle(mut dst:u32,src:u32,keys:[u32;4])->u32 {{
    for k in keys {{dst=({gen.scalar(meta["ir"]["expr"], True)}) as u32;}}
    dst
}}
pub const CHOICES:&[(&str,super::Op)]=&[
    ("fused",apply_four),("rust_fused",four_scalar),("scheduled_four",scheduled_four)
];
pub fn cached(_:&[u32],_:&[u32])->super::Op {{apply_four}}
"""


def build(archive, upstream, source, out, entry, meta, jobs, keep, factor):
    require(digest(source) == meta["source_sha256"], "original source changed")
    ir = meta["ir"]
    expr, plan = ir["expr"], meta["plan"]
    smt = synth_smt.prove(expr, plan, out)
    reducer = fusion.reduction(expr, out, factor)
    code = synth_rattle.encode(upstream, expr, VARIANT)
    module = gen.module(ir, plan, {VARIANT: code}) + fusion.emit(plan, reducer, expr)
    with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
        work = Path(tmp)
        driver = (ROOT / "tools/synth_driver.rs").read_text()
        (work / "driver.rs").write_text(driver + "\n" + source_module(meta, source))
        (work / "module.rs").write_text(module)
        (work / "generated.rs").write_text(glue(meta))
        if shutil.which("rustfmt"):
            subprocess.run(
                ["rustfmt", "--edition=2021", "module.rs"], cwd=work, check=True
            )
        shutil.copyfile(work / "module.rs", out / "generated.rs")
        elf = work / "trial"
        subprocess.run(
            [
                "rustc",
                "--edition=2021",
                "--cfg",
                "four_updates",
                *FLAGS,
                "-Aunused_variables",
                "-Aunused_parens",
                "driver.rs",
                "-o",
                elf,
            ],
            cwd=work,
            check=True,
        )
        identity = linked(elf, expr, code, VARIANT)
        audit(
            archive,
            kernel=entry["directory"],
            elf=elf,
            rattle=upstream,
            variant=VARIANT,
        )
        checks = json.loads(subprocess.check_output([elf, "check"]))
        opt.measure(elf, jobs, "holdout", PAIRS, 1000, out, argv=("bench",))
        require(digest(elf) == identity["elf_sha256"], "timing binary changed")
        require(digest(source) == meta["source_sha256"], "source changed during timing")
        if keep:
            shutil.copy2(elf, out / "trial")
    return dict(
        reducer=reducer,
        lane=smt,
        checks=checks,
        assembly=identity,
        module_sha256=digest(out / "generated.rs"),
        raw_sha256=digest(out / "holdout.csv"),
        reduction_sha256=digest(out / "reduce.smt2") if reducer else None,
    )


def evidence(name, reducer, n):
    if name == "rust_fused":
        return "fused scalar Rust + differential tests"
    if name == "scheduled_four":
        return "four calls to AnTT-checked body"
    if reducer == fusion.FACTORED:
        return "Z3 factored recurrence + differential tests"
    if reducer == fusion.PREFIX:
        return "Z3 prefix + lane checks and differential tests"
    if not reducer:
        return "Z3 lane + differential tests"
    if n < gen.TINY_LIMIT:
        return "Z3 parameter identity + inline Rust"
    return "Z3 parameter identity + AnTT body"


def check(dest, record, meta, prove, upstream, factor):
    reducer = record["reducer"]
    require(
        reducer in (None, fusion.PREFIX, fusion.FACTORED, *fusion.REDUCERS),
        "unknown parameter rule",
    )
    require(record["module_sha256"] == digest(dest / "generated.rs"), "module differs")
    require(record["raw_sha256"] == digest(dest / "holdout.csv"), "timings differ")
    require(
        record["assembly"]["sha256"] == meta[VARIANT]["sha256"], "wrong Rattle bytes"
    )
    require(
        record["checks"]["operations"] == len(MODES) + 1,
        "incomplete differential checks",
    )
    updated = {**meta, VARIANT: {**meta[VARIANT], **record["assembly"]}}
    assembly(dest, updated, None, upstream, VARIANT)
    trial = dest / "trial"
    if trial.exists():
        require(record["assembly"]["elf_sha256"] == digest(trial), "trial differs")
    query = dest / "reduce.smt2"
    require(bool(reducer) == query.exists(), "reduction query missing or unexpected")
    if reducer:
        require(record["reduction_sha256"] == digest(query), "parameter proof changed")
    require(
        [item["file"] for item in record["lane"]["obligations"]]
        == [
            "lane.smt2",
            "bounds-4.smt2",
            "bounds-8.smt2",
            "bounds-16.smt2",
            "bounds-32.smt2",
        ],
        "incomplete proof set",
    )
    for item in record["lane"]["obligations"]:
        require(
            item["status"] == "unsat"
            and Path(item["file"]).name == item["file"]
            and digest(dest / item["file"]) == item["sha256"],
            "lane proof differs",
        )
    if prove:
        with tempfile.TemporaryDirectory() as tmp:
            expr = meta["ir"]["expr"]
            smt = synth_smt.prove(expr, meta["plan"], Path(tmp))
            require(
                smt["obligations"] == record["lane"]["obligations"],
                "lane replay differs",
            )
            require(
                fusion.reduction(expr, Path(tmp), factor) == reducer,
                "parameter rule failed",
            )
            if reducer:
                require(
                    query.read_bytes() == (Path(tmp) / query.name).read_bytes(),
                    "query replay differs",
                )


def audit_four(archive, out, prove=False, rattle=None):
    return run(
        argparse.Namespace(
            archive=archive,
            out=out,
            prove=prove,
            rattle=rattle,
            measure=False,
            require_all=False,
        )
    )


def run(args):
    archive, out = args.archive, args.out
    audit(archive)
    parent = json.loads((archive / "run.json").read_text())
    require(
        parent["baseline"] == "original Rust"
        and "cases" in parent
        and not parent["quick"],
        "need a full tuned original-source run",
    )
    jobs = dict.fromkeys(opt.workload(parent["sizes"], parent["layouts"]), MODES)
    manifest = out / "run.json"
    if args.measure:
        require(args.source and args.rattle, "--measure requires --source and --rattle")
        require(
            parent["affinity"] == sorted(os.sched_getaffinity(0)),
            "match the original CPU affinity",
        )
        require(
            parent["flags"] == " ".join(FLAGS)
            and parent["rustc"] == subprocess.check_output(["rustc", "-Vv"], text=True),
            "compiler settings differ",
        )
        out.mkdir(parents=True)
        (ROOT / "target").mkdir(exist_ok=True)
        run = {
            key: parent[key]
            for key in (
                "sizes",
                "layouts",
                "cpu",
                "rustc",
                "flags",
                "affinity",
                "cases",
            )
        }
        run.update(
            factor=args.factor,
            baseline="four original Rust calls",
            archive_sha256=digest(archive / "run.json"),
            kernels={},
        )
    else:
        run = json.loads(manifest.read_text())
    require(
        all(
            run[k] == parent[k]
            for k in ("sizes", "layouts", "cpu", "rustc", "flags", "affinity", "cases")
        ),
        "timing configuration differs",
    )
    require(run["baseline"] == "four original Rust calls", "baseline differs")
    require(run["archive_sha256"] == digest(archive / "run.json"), "parent run differs")
    report = io.StringIO()
    table = csv.writer(report, lineterminator="\n")
    table.writerow(COLUMNS)
    wins = 0
    for entry in parent["kernels"]:
        name = entry["directory"]
        meta = json.loads((archive / name / "kernel.json").read_text())
        require(
            set(meta["ir"]["order"]) == {"dst", "src", "k"} and meta.get(VARIANT),
            "need scheduled two-slice transforms with scalar keys",
        )
        dest = out / name
        if args.measure:
            print(f"Fusing {entry['function']}", flush=True)
            dest.mkdir()
            run["kernels"][name] = build(
                archive,
                args.rattle.resolve(),
                args.source.resolve(),
                dest,
                entry,
                meta,
                jobs,
                args.keep_elf,
                args.factor,
            )
        rec = run["kernels"][name]
        check(
            dest,
            rec,
            meta,
            args.prove,
            None if args.measure else args.rattle,
            run.get("factor", False),
        )
        scores = opt.read_scores(dest / "holdout.csv", jobs, PAIRS)
        for (key, op), (ratio, count) in scores.items():
            won = bool(key[0]) and opt.passes((ratio, count), PAIRS, 1.10)
            wins += int(won and op == "fused")
            table.writerow(
                [
                    entry["function"],
                    *key,
                    op,
                    op,
                    f"{ratio:.6f}",
                    count,
                    PAIRS,
                    "win" if won else "unconfirmed",
                    evidence(op, rec["reducer"], key[0]),
                ]
            )
    summary = out / "summary.csv"
    if args.measure:
        dump(manifest, run)
        summary.write_text(report.getvalue())
    require(report.getvalue() == summary.read_text(), "fused summary differs")
    print(f"Fused wins {wins}/{parent['cases']} against four separate Rust calls.")
    return 2 if args.require_all and wins != parent["cases"] else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--measure", action="store_true", help="compile and run the trusted Rust source"
    )
    parser.add_argument("--rattle", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument(
        "--prove", action="store_true", help="replay Z3 checks during audit"
    )
    parser.add_argument(
        "--factor",
        action="store_true",
        help="also factor eligible shift-and-add recurrences during generation",
    )
    parser.add_argument("--keep-elf", action="store_true")
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    raise SystemExit(run(args))
