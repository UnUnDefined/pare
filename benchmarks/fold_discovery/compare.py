"""Replay recorded medians, or compile and time newly selected modules."""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kernel

FUNCTIONS = {"remaining": "balance", "inventory": "heldout", "retained_flags": "heldout"}


def check_record(file):
    with file.open() as src:
        rows = list(csv.DictReader(src))
    if len(rows) != 90:
        raise ValueError("expected 30 rounds for each function")
    print(file.name, "   native us    manual us    Pare us     native/Pare   manual/Pare")
    for name in FUNCTIONS:
        group = [r for r in rows if r["function"] == name]
        if [int(r["round"]) for r in group] != list(range(30)):
            raise ValueError("missing rounds")
        if any((r["length"], r["reps"]) != ("65539", "16") for r in group):
            raise ValueError("unexpected size or batch")
        n, m, p = [
            statistics.median(int(r[k + "_ns"]) / 16000 for r in group)
            for k in ("native", "manual", "selected")
        ]
        print(f"{name:16} {n:8.3f} {m:11.3f} {p:11.3f} {n / p:13.3f} {m / p:12.3f}")


def launch(args):
    examples = ROOT / "examples/fold_discovery"
    env = dict(os.environ, FOLD_EXAMPLES=str(examples))
    entries = []
    for name, module in FUNCTIONS.items():
        folder = getattr(args, module).resolve()
        env[module.upper() + "_OUT"] = str(folder)
        report = json.loads((folder / "discovery.json").read_bytes())
        if sha256((examples / f"{module}.rs").read_bytes()).hexdigest() != report["source_sha256"]:
            raise ValueError(f"{module}: input file changed")
        fn = next(row for row in report["functions"] if row["name"] == name)
        if fn["selected"] != "rattle256":
            raise ValueError(f"{name}: selection was {fn['selected']}. No forced substitution.")
        code = (folder / f"selected/{name}.rs").read_bytes()
        if sha256(code).hexdigest() != fn["files"]["rattle256.rs"]:
            raise ValueError(f"{name}: selected source changed")
        entries.append(fn["linked"])
    with tempfile.TemporaryDirectory() as t:
        exe = Path(t) / "confirm"
        subprocess.run(
            [
                "rustc",
                "--edition=2024",
                "-C",
                "opt-level=3",
                "-C",
                "target-cpu=native",
                HERE / "compare.rs",
                "-o",
                exe,
            ],
            env=env,
            check=True,
        )
        data = exe.read_bytes()
        for leaf in entries:
            code = kernel.extract(data, leaf["symbol"].encode(), leaf["bytes"]).code
            if sha256(code).hexdigest() != leaf["sha256"]:
                raise ValueError("linked Rattle bytes differ")
        result = subprocess.check_output(["taskset", "-c", str(args.cpu), exe])
        with args.out.open("xb") as target:
            target.write(result)
        check_record(args.out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cpu", type=int, default=0)
    for arg in ("balance", "heldout", "out"):
        cli.add_argument("--" + arg, type=Path)
    opts = cli.parse_args()
    if any((opts.balance, opts.heldout, opts.out)):
        if not all((opts.balance, opts.heldout, opts.out)):
            cli.error("fresh timing requires --balance, --heldout and --out")
        launch(opts)
    else:
        for run in (1, 2, 3, 4, 5):
            check_record(HERE / f"run-{run}.csv")
