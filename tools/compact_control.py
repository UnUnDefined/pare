#!/usr/bin/env python3
"""Compare compact Rattle and native compact Rust to AVX2-only compact Rust.

Use trusted outputs of the two-slice demo. Rebuild code from the IR, then
check the compact symbol in the new executable with both AnTT checkers.
The original benchmark's source files and executables are never run here.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile

from audit import require
from audit_synthesis import audit
import optimize
from proof import ROOT
import synth_codegen as gen
import synth_rattle
from synthesize import digest, dump, FLAGS, glue, linked

MODES = ("rattle_compact", "compact")
CAP = ["-C", "target-feature=-avx512f"]


def build(meta, upstream, work):
    ir = meta["ir"]
    require(ir["order"] == ["dst", "src", "k"], "control expects the demo signature")
    expr = ir["expr"]
    plan = gen.lower(expr)
    assembly = synth_rattle.encode(upstream, expr, "rattle_compact")
    # Build both Rust versions from the same emitter. Only the baseline
    # crate loses AVX-512. Separate compilation prevents feature leakage.
    limited = gen.module(ir, plan).replace("fn compact(", "pub fn compact(")
    (work / "limited.rs").write_text(limited)
    common = [
        "rustc",
        "--edition=2021",
        *FLAGS,
        "-Aunused_parens",
        "-Aunused_variables",
    ]
    subprocess.run(
        [*common, *CAP, "--crate-type=rlib", "limited.rs"], cwd=work, check=True
    )
    (work / "module.rs").write_text(gen.module(ir, plan, {"rattle_compact": assembly}))
    source = glue(meta, MODES, None).replace(
        "pub(super) use reference as scalar;",
        "pub(super) use limited::compact as scalar;",
    )
    require("limited::compact as scalar" in source, "missing AVX2 baseline")
    (work / "generated.rs").write_text(source)
    (work / "driver.rs").write_bytes((ROOT / "tools/synth_driver.rs").read_bytes())
    subprocess.run(
        [*common, "driver.rs", "--extern", "limited=liblimited.rlib", "-o", "control"],
        cwd=work,
        check=True,
    )
    return assembly


def run(archive, upstream, out):
    archive, upstream = archive.resolve(), upstream.resolve()
    audit(archive)
    params = json.loads((archive / "run.json").read_text())
    require(params["flags"] == " ".join(FLAGS), "unexpected compiler flags")
    jobs = dict.fromkeys(optimize.workload(params["sizes"], params["layouts"]), MODES)
    features = subprocess.check_output(
        ["rustc", "--print", "cfg", *FLAGS, *CAP], text=True
    )
    require(
        'target_feature="avx2"' in features
        and 'target_feature="avx512' not in features,
        "expected AVX2 without AVX-512",
    )
    out.mkdir(parents=True, exist_ok=False)
    runs, rows = [], []
    for entry in params["kernels"]:
        name = entry["directory"]
        meta = json.loads((archive / name / "kernel.json").read_text())
        require(meta.get("rattle_compact"), "missing compact assembly")
        dest = out / name
        dest.mkdir()
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            code = build(meta, upstream, work)
            elf = work / "control"
            audit(
                archive, kernel=name, elf=elf, rattle=upstream, variant="rattle_compact"
            )
            identity = linked(elf, meta["ir"]["expr"], code, "rattle_compact")
            listing = subprocess.check_output(
                ["objdump", "-Cd", "-Mintel", elf], text=True
            )
            blocks = [
                block
                for block in listing.split("\n\n")
                if any(
                    sig in block.partition("\n")[0]
                    for sig in (
                        "<limited::compact>:",
                        "<driver::generated::compact>:",
                        "<driver::generated::rattle_compact>:",
                        "<bridge_synth_",
                    )
                )
            ]
            require(
                any("<limited::compact>:" in block for block in blocks),
                "cannot locate limited Rust compact loop",
            )
            (dest / "disassembly.txt").write_text("\n\n".join(blocks) + "\n")
            checks = json.loads(subprocess.check_output([elf, "check"]))
            scores = optimize.measure(
                elf, jobs, "holdout", 12, 1000, dest, argv=("bench",)
            )
            require(digest(elf) == identity["elf_sha256"], "control binary changed")
            for ((n, s, d), mode), (ratio, wins) in scores.items():
                rows.append([entry["function"], n, s, d, mode, f"{ratio:.6f}", wins])
            runs.append(
                dict(
                    entry,
                    **identity,
                    checks=checks,
                    raw_sha256=digest(dest / "holdout.csv"),
                )
            )
    with (out / "summary.csv").open("w", newline="") as stream:
        table = csv.writer(stream, lineterminator="\n")
        table.writerow(
            [
                "function",
                "elements",
                "src_mod64",
                "dst_mod64",
                "mode",
                "speedup_vs_avx2_rust",
                "wins_of_12",
            ]
        )
        table.writerows(rows)
    dump(
        out / "control.json",
        dict(
            benchmark_sha256=digest(archive / "run.json"),
            baseline="Rust compact",
            baseline_flags=" ".join(FLAGS + CAP),
            candidate_flags=" ".join(FLAGS),
            rustc=subprocess.check_output(["rustc", "-Vv"], text=True),
            affinity=sorted(os.sched_getaffinity(0)),
            kernels=runs,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--rattle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.rattle, args.out)
