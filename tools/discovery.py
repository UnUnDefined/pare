"""Inventory Rust loop syntax, attach vectorizer evidence and route known operations."""

import argparse
from collections import Counter, defaultdict
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from proof import ROOT
from remarks import parse_remarks

EXCLUDED = {".git", ".hg", ".svn", ".deps", "node_modules", "target"}
PARSER = ROOT / "tools/discover/Cargo.toml"


def arguments(parser):
    group = parser.add_argument_group("loop discovery")
    group.add_argument(
        "--discover",
        type=Path,
        nargs="?",
        const=Path("."),
        help="scan a Rust file, directory or Cargo.toml without building it",
    )
    group.add_argument(
        "--json", action="store_true", help="print the full discovery report as JSON"
    )
    group.add_argument(
        "--limit", type=int, default=30, help="text report row limit (0 for all)"
    )
    group.add_argument(
        "--tune",
        action="store_true",
        help="benchmark synthesized kernels or the built-in operation for matches",
    )
    source = group.add_mutually_exclusive_group()
    source.add_argument(
        "--remarks", type=Path, help="read a saved LLVM loop-vectorize log"
    )
    source.add_argument(
        "--llvm",
        metavar="TARGET",
        help="build a trusted Cargo target: lib, bin:NAME or example:NAME",
    )
    group.add_argument("--package", help="select a workspace package for --llvm")


def sources(path):
    path = path.resolve(strict=True)
    if path.is_file() and path.suffix == ".rs":
        return path.parent, [path]
    if path.is_file() and path.name == "Cargo.toml":
        path = path.parent
    if not path.is_dir():
        raise ValueError("expected a Rust source file, directory or Cargo.toml")

    def fail(error):
        raise error

    files = []
    for folder, children, names in os.walk(path, onerror=fail):
        children[:] = [
            name
            for name in children
            if name not in EXCLUDED and not (Path(folder) / name).is_symlink()
        ]
        for name in names:
            file = Path(folder) / name
            if file.suffix == ".rs" and not file.is_symlink() and file.is_file():
                files.append(file)
    if not files:
        raise ValueError(f"no Rust source files under {path}")
    return path, sorted(files)


def parse(root, files):
    # Always build the bundled parser in our own project. A foreign Cargo.toml,
    # .cargo/config.toml and build.rs are all ignored during a source scan.
    result = subprocess.run(
        [
            "cargo",
            "run",
            "--quiet",
            "--release",
            "--locked",
            "--manifest-path",
            PARSER,
            "--target-dir",
            ROOT / "target/discover",
        ],
        cwd=ROOT,
        input=json.dumps([str(path) for path in files]),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    report = {
        "schema": 1,
        "root": str(root),
        "files": len(files),
        "macros": 0,
        "errors": [],
        "loops": [],
    }
    for file, line in zip(files, result.stdout.split("\n")[:-1], strict=True):
        name = file.relative_to(root).as_posix()
        data = json.loads(line)
        if "error" in data:
            report["errors"].append({"file": name, "error": data["error"]})
            continue
        report["macros"] += data["macros"]
        for loop in data["loops"]:
            loop.update(file=name, remarks=[])
            report["loops"].append(loop)
    return report


def collect(root, target, package):
    manifest = root / "Cargo.toml"
    if not manifest.is_file():
        raise ValueError(
            "--llvm requires the Cargo project directory or manifest as the scan root"
        )
    if target == "lib":
        switches = ["--lib"]
    else:
        kind, _, name = target.partition(":")
        if kind not in ("bin", "example") or not name or name.startswith("-"):
            raise ValueError("--llvm needs lib, bin:NAME or example:NAME")
        switches = ["--" + kind, name]
    command = ["cargo", "rustc", "--release", "--manifest-path", manifest]
    if package:
        command.extend(["--package", package])
    command.extend(
        [
            *switches,
            "--",
            "-C",
            "target-cpu=native",
            "-C",
            "debuginfo=1",
            "-C",
            "codegen-units=1",
            "-C",
            "remark=loop-vectorize",
        ]
    )
    print(f"Compiling trusted target {target} in {root}", file=sys.stderr)
    with tempfile.TemporaryDirectory() as folder:
        log = Path(folder) / "remarks.log"
        with log.open("wb") as stream:
            result = subprocess.run(command, cwd=root, stdout=stream, stderr=stream)
        if result.returncode:
            raise ValueError(
                "Cargo build failed\n" + log.read_text(errors="replace")[-4000:]
            )
        return parse_remarks(log)


def contains(loop, line, column):
    start = loop["line"], loop["column"]
    end = loop["end_line"], loop["end_column"]
    if not column:
        return start[0] <= line <= end[0]
    return start <= (line, column) < end


def attach(report, records):
    """Use only unambiguous locations, preferring the innermost containing loop."""
    by_file = defaultdict(list)
    for loop in report["loops"]:
        by_file[loop["file"]].append(loop)
    root = Path(report["root"])
    unmatched = []
    for item in records:
        path = Path(item["file"])
        if path.is_absolute():
            name = (
                path.relative_to(root).as_posix() if path.is_relative_to(root) else None
            )
        else:
            name = path.as_posix()
            if name not in by_file:
                matches = [
                    key
                    for key in by_file
                    if (root / key).as_posix().endswith("/" + name)
                ]
                name = matches[0] if len(matches) == 1 else None
        options = [
            loop
            for loop in by_file.get(name, [])
            if contains(loop, item["line"], item["column"])
        ]
        if len(options) > 1 and item["column"]:
            inner = max(o["depth"] for o in options)
            options = [o for o in options if o["depth"] == inner]
        if len(options) == 1:
            options[0]["remarks"].append(item)
        else:
            unmatched.append(item)
    report["unmatched_remarks"] = unmatched
    for loop in report["loops"]:
        states = {d["status"] for d in loop["remarks"]}
        outcomes = states & {"vectorized", "missed"}
        if len(outcomes) > 1:
            status = "mixed"
        elif outcomes:
            status = outcomes.pop()
        else:
            status = "analysis" if states else "unknown"
        loop["llvm"] = status


def annotate(report, synthesis=False):
    # These are review priorities. Neither syntax nor an LLVM remark is a
    # performance measurement or an equivalence check.
    for loop in report["loops"]:
        candidate = loop["candidate"]
        if synthesis and loop["ir"]:
            loop["review"] = (
                "verify the normalized expression against the source contract"
            )
        elif candidate:
            loop["review"] = "benchmark add_scaled, then verify the source contract"
            if (
                Path(report["root"]) / loop["file"] == ROOT / "src/lib.rs"
                and loop["function"] == "reference"
            ):
                loop["review"] = "built-in baseline, keep the reference unchanged"
            else:
                candidate["example_call"] = (
                    "crate::policy::add_scaled({dst}, {src}, {scale});".format(
                        **candidate
                    )
                )
        elif loop["llvm"] == "missed":
            loop["review"] = "inspect the LLVM miss and profile this loop"
        elif loop["llvm"] == "mixed":
            loop["review"] = "check which compiled instance is hot"
        elif loop["llvm"] == "vectorized":
            loop["review"] = "already vectorized in at least one instance"
        elif loop["llvm"] == "analysis":
            loop["review"] = "inspect the compiler explanation"
        elif loop["kind"].startswith("iterator."):
            loop["review"] = "confirm iterator method resolution and profile"
        else:
            loop["review"] = "profile before choosing a transformation"

    def order(loop):
        priority = {
            "missed": 0,
            "mixed": 1,
            "analysis": 2,
            "unknown": 3,
            "vectorized": 4,
        }
        numeric = bool(
            set(loop["features"])
            & {"arithmetic", "compound assignment", "wrapping arithmetic"}
        )
        return (
            loop["candidate"] is None,
            priority[loop["llvm"]],
            not numeric,
            loop["file"],
            loop["line"],
            loop["column"],
        )

    report["loops"].sort(key=order)
    report["kinds"] = dict(
        sorted(Counter(row["kind"] for row in report["loops"]).items())
    )
    report["llvm_statuses"] = dict(
        sorted(Counter(row["llvm"] for row in report["loops"]).items())
    )
    report["candidates"] = sum(
        loop["candidate"] is not None for loop in report["loops"]
    )


def display(report, limit):
    rows = report["loops"]
    explicit = sum(
        count
        for kind, count in report["kinds"].items()
        if not kind.startswith("iterator.")
    )
    print(
        f"Files {report['files']}   Explicit loops {explicit}   Possible iterator consumers {len(rows) - explicit}"
    )
    print(
        f"add_scaled matches {report['candidates']}   File errors {len(report['errors'])}   Unexpanded macros {report['macros']}"
    )
    print(
        "The scan includes inactive cfg branches. Iterator methods are inferred by name and argument count."
    )
    if report["evidence"]:
        summary = ", ".join(f"{n} {key}" for key, n in report["llvm_statuses"].items())
        print(
            f"LLVM ({report['evidence']})  {summary}  {len(report['unmatched_remarks'])} unmatched diagnostics"
        )
    for row in rows[: limit or None]:
        loc = "{file}:{line}:{column}".format(**row)
        print(
            f"{loc}  {row['function'] or '<item>'}  {row['kind']}  LLVM {row['llvm']}"
        )
        if "synthesis" in report:
            print(
                f"  {row.get('synthesis_status') or row.get('unsupported') or 'not selected'}"
            )
            if row.get("synthesis_call"):
                print("  Review only: " + row["synthesis_call"])
        else:
            print(f"  {row['review']}")
        if row["features"]:
            print("  " + ", ".join(row["features"]))
        for note in row["remarks"]:
            print("  " + note["message"])
        if (
            "synthesis" not in report
            and row["candidate"]
            and "example_call" in row["candidate"]
        ):
            print("  Review only: " + row["candidate"]["example_call"])
    if limit and len(rows) > limit:
        print(f"{len(rows) - limit} more sites. Pass --limit 0 or --json for all.")
    for error in report["errors"]:
        print("{file}: {error}".format(**error), file=sys.stderr)
    if report.get("output"):
        print(f"Report: {report['output']}/discovery.json")
    if report.get("synthesis"):
        print(report["synthesis"]["message"])
    if report.get("tuning"):
        print(report["tuning"]["message"])


def discover(args, tuner, synthesizer=None):
    if args.limit < 0:
        raise ValueError("--limit must be nonnegative")
    if args.package and not args.llvm:
        raise ValueError("--package requires --llvm")
    root, files = sources(args.discover)
    if args.out and args.out.exists():
        raise ValueError(f"output already exists: {args.out}")
    records = []
    if args.remarks:
        records = parse_remarks(args.remarks)
    if args.llvm:
        records = collect(root, args.llvm, args.package)
    report = parse(root, files)
    report["evidence"] = str(args.remarks) if args.remarks else args.llvm
    attach(report, records)
    annotate(report, synthesis=bool(synthesizer))
    out = None
    if args.out:
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
    elif args.tune or synthesizer:
        (ROOT / "target").mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="discovery-", dir=ROOT / "target"))
    if out:
        report["output"] = str(out)
    status = 1 if report["errors"] else 0
    if synthesizer:
        if not report["errors"]:
            status = synthesizer(args, report, out)
        else:
            report["synthesis"] = {"message": "Scan incomplete. Synthesis skipped."}
    elif args.tune:
        if report["errors"] or not report["candidates"]:
            status = 1
            report["tuning"] = {
                "message": "Tuning skipped. A complete scan with an add_scaled match is required."
            }
        else:
            # Only our reviewed harness runs. Never load or execute a loop
            # extracted from arbitrary source on the basis of a syntax match.
            settings = argparse.Namespace(**vars(args))
            settings.out = out / "tuning"
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    status = tuner(settings)
                message = "Timed the built-in add_scaled contract. Review your source and the holdout before use."
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                status = 1
                message = f"Tuning stopped. {exc}"
                if args.json:
                    print(message, file=sys.stderr)
            report["tuning"] = {
                "operation": "add_scaled",
                "directory": "tuning",
                "exit_code": status,
                "message": message,
            }
    if out or args.json:
        printed = json.dumps(report, indent=2) + "\n"
        if out:
            (out / "discovery.json").write_text(printed)
        if args.json:
            sys.stdout.write(printed)
    if not args.json:
        display(report, args.limit)
    return status
