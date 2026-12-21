#!/usr/bin/env python3
"""Run the proof-carrying machine-code optimizer on one LLVM IR unit, outside a build.

    pare_x86opt_cli.py unit.ll -o unit.o [--report report.json] [--rustc RUSTC]

Exit status 0 with `changed: false` in the report means the unit was left alone and
`unit.o` is the plain llc object.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pare_x86opt import driver  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ir", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--rustc", default=os.getenv("RUSTC", "rustc"))
    parser.add_argument("--opt", type=int, default=3)
    parser.add_argument("--pare-llvm", type=Path,
                        default=Path(os.getenv("PARE_BIN_DIR", ROOT / "target/release")) / "pare-llvm")
    args = parser.parse_args()

    def llvm(stage, *rest):
        subprocess.run([args.pare_llvm, stage + "-ll", *map(str, rest)], check=True, capture_output=True)

    work = args.output.with_suffix(".x86opt-work")
    work.mkdir(parents=True, exist_ok=True)
    base = work / "baseline.o"
    llvm("compile", args.ir, "-o", base, "--opt", args.opt)
    record = {}
    changed = driver.optimize_unit(ir=args.ir, baseline=base.read_bytes(), out=work / "unit.o",
                                   llvm=llvm, rustc=args.rustc, opt=args.opt, record=record)
    args.output.write_bytes((work / "unit.o" if changed else base).read_bytes())
    report = dict(record["x86opt"], changed=changed)
    if args.report:
        args.report.write_text(json.dumps(report, indent=1))
    summary = {k: report.get(k) for k in ("changed", "declined", "skipped", "stats", "seconds", "seconds_total")}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
