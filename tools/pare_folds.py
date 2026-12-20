"""Opt-in discovery of early exits and nonempty block summaries for u32 folds."""

from __future__ import annotations

import csv
import json
import os
import statistics as stats
import subprocess
import sys
import tempfile
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import pare_fold_codegen as gen
import pare_fold_search as search
import pare_ir_v2 as ir

ROOT = gen.ROOT
TOOLS = ROOT / "tools"
FLAGS = ["--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native"]
SCHEMA = "pare.fold.discovery.v1"


def dump(obj):
    return json.dumps(obj, sort_keys=True, indent=2) + "\n"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def context():
    sources = [
        Path(__file__),
        TOOLS / "pare_fold_search.py",
        TOOLS / "pare_fold_codegen.py",
        TOOLS / "fold_driver.rs",
        TOOLS / "pare_ir_v2.py",
        TOOLS / "pare_discover_v2.py",
        TOOLS / "fold-front/src/main.rs",
        TOOLS / "fold-front/Cargo.lock",
        ROOT / "src/bin/pare-fast.rs",
        ROOT / "certs/pare_certs.tsv",
    ]
    cfg = subprocess.check_output(["rustc", *FLAGS, "--print", "cfg"], text=True).splitlines()
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "unknown",
    )
    return {
        "rustc": subprocess.check_output(["rustc", "-vV"], text=True),
        "flags": FLAGS,
        "cfg": sorted(cfg),
        "cpu": cpu,
        "z3": search.z3.get_version_string(),
        "tools": {str(p.relative_to(ROOT)): digest(p) for p in sources},
    }


def summary(data, variants):
    rows = defaultdict(dict)
    for row in csv.DictReader(data.splitlines()):
        key = (row["variant"], row["phase"], row["case"])
        pair = int(row["pair"])
        if (
            pair in rows[key]
            or min(
                int(row[field])
                for field in ("native_reps", "candidate_reps", "native_ns", "candidate_ns")
            )
            < 1
        ):
            raise ValueError("invalid timing pair")
        rows[key][pair] = (
            int(row["native_ns"]) / int(row["native_reps"]),
            int(row["candidate_ns"]) / int(row["candidate_reps"]),
        )
    report = {}
    for name in variants:
        report[name] = {}
        for phase in ("train", "holdout"):
            by_case = {}
            for (v, p, case), timings in rows.items():
                if v != name or p != phase:
                    continue
                if set(timings) != set(range(1, 11)):
                    raise ValueError(f"incomplete timing pairs for {name}/{case}")
                by_case[case] = {
                    "ratio": stats.median(n / c for n, c in timings.values()),
                    "native_ns": stats.median(n for n, c in timings.values()),
                    "candidate_ns": stats.median(c for n, c in timings.values()),
                    "wins": sum(n > c for n, c in timings.values()),
                }
            # All implementations use the original loop below 1024 words.
            active = [r for c, r in by_case.items() if not c.startswith("small_")]
            if len(active) != 12 or len(by_case) != 18:
                raise ValueError("incomplete benchmark matrix")
            mean = stats.geometric_mean(r["ratio"] for r in active)
            worst = min(r["ratio"] for r in active)
            wins = sum(r["ratio"] >= 1.10 and r["wins"] >= 8 for r in active)
            # The length dispatch itself is observable even on the original path.
            short_veto = any(
                c.startswith("small_")
                and r["ratio"] < 0.90
                and r["candidate_ns"] - r["native_ns"] > 5
                for c, r in by_case.items()
            )
            report[name][phase] = {
                "short_veto": short_veto,
                "cases": by_case,
                "geomean": mean,
                "worst": worst,
                "strong_wins": wins,
                "eligible": not short_veto and mean >= 1.10 and worst >= 0.90 and wins >= 2,
            }
    return report


def choose(report):
    """Pick on training only. A holdout veto never sends us back for a second pick."""
    eligible = [name for name, score in report.items() if score["train"]["eligible"]]
    if not eligible:
        return "native", "no candidate cleared training"
    winner = max(eligible, key=lambda v: report[v]["train"]["geomean"])
    if not report[winner]["holdout"]["eligible"]:
        return "native", f"{winner} failed confirmation"
    return winner, "passed training and confirmation"


def build_tools():
    front = TOOLS / "fold-front"
    for manifest, target, extra in [
        (front / "Cargo.toml", front / "target", []),
        (ROOT / "Cargo.toml", ROOT / "target", ["--bin", "pare-fast"]),
    ]:
        subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "--quiet",
                "--release",
                "--manifest-path",
                manifest,
                "--target-dir",
                target,
                *extra,
            ],
            check=True,
        )
    return front / "target/release/pare-fold-front", ROOT / "target/release/pare-fast"


def check_variants(folder, fn, cases, leaf, measure, steady):
    (folder / "driver.rs").write_text(gen.harness(fn, cases, steady))
    with tempfile.TemporaryDirectory(prefix="pare-fold-") as td:
        exe = Path(td) / "driver"
        subprocess.run(["rustc", *FLAGS, "driver.rs", "-o", exe], cwd=folder, check=True)
        linked = gen.verify_leaf(exe, leaf[1]) if leaf else None
        run = subprocess.run(
            [exe, *(["--measure"] if measure else [])],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    if measure:
        (folder / "pairs.csv").write_text(run.stdout)
    return {
        "checks": run.stderr.strip(),
        "linked": linked,
        "timings": summary(run.stdout, cases[1:]) if measure else {},
    }


def read_plan(path, ctx):
    """The caller supplies a trusted plan. Its filename pins the complete contents."""
    if path is None:
        return {}
    data = path.read_bytes()
    if path.name != sha256(data).hexdigest() + ".json":
        raise ValueError("reuse requires the exact content-addressed plan filename")
    plan = json.loads(data)
    if plan["schema"] != SCHEMA or plan["context"] != ctx:
        raise ValueError("plan belongs to different tools, CPU or compiler")
    return plan["entries"]


def process(fn, folder, fast, args, ctx, cached):
    folder.mkdir()
    node = gen.canonical(fn)
    key = ir.fingerprint_ir(node)
    result = {"name": fn["name"], "ir": ir.canonical_json(node), "fingerprint": key}
    (folder / "native.rs").write_text(gen.render(fn, {}, "native"))
    reused = key in cached
    if reused:
        entry = cached[key]
        if entry["ir"] != result["ir"]:
            raise ValueError("IR binding mismatch")
        laws = entry["laws"]
    else:
        laws = search.discover(fn["step"], timeout_ms=args.timeout_ms)
    result.update(reused=reused, laws=laws, selected="native", reason="no proved rewrite")
    avx2 = all(
        f in ctx["cfg"]
        for f in ['target_arch="x86_64"', 'target_os="linux"', 'target_feature="avx2"']
    )
    variants = list(gen.variants(laws, avx2))
    if reused:
        if entry["selected"] not in variants:
            raise ValueError("cached policy unavailable")
        variants = [entry["selected"]]
    leaf = None
    if "rattle256" in variants:
        unique = sha256((key + fn["name"]).encode()).hexdigest()[:24]
        leaf = gen.make_leaf(laws["merge"], folder, fast, unique)
    for variant in variants:
        (folder / f"{variant}.rs").write_text(gen.render(fn, laws, variant, leaf))
    if variants:
        measure = args.measure and not reused
        steady = search.steady_input(fn["step"], fn["init"], laws["absorber"]) if measure else None
        result["steady_input"] = steady
        # A timeout or unsatisfiable fixed-point query gives no evidence for
        # the cost of a full scan. Never promote an early exit on that basis.
        missing_control = measure and laws["absorber"] is not None and steady is None
        result.update(
            check_variants(
                folder, fn, ["native", *variants], leaf, measure and not missing_control, steady
            )
        )
        if missing_control:
            result["reason"] = "no full-scan witness, skipping measurement"
        elif reused:
            result.update(
                selected=entry["selected"], reason="trusted measured plan, rechecked outputs"
            )
        elif args.measure:
            result["selected"], result["reason"] = choose(result["timings"])
        else:
            result["reason"] = "differential checks only, use --measure to select"
    result["files"] = {p.name: digest(p) for p in sorted(folder.glob("*.rs"))}
    return result


def run(args):
    if args.pin_cpu is not None:
        os.sched_setaffinity(0, {args.pin_cpu})
    front, fast = build_tools()
    ctx = context()
    cached = read_plan(args.reuse, ctx)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "input.rs"
    snapshot.write_bytes(args.source.read_bytes())
    parsed = json.loads(subprocess.check_output([front, snapshot]))
    accepted = parsed["functions"]
    if accepted:
        # Type-check only accepted standalone functions before modeling their semantics.
        (out / "accepted.rs").write_text("\n".join(f["source"] for f in accepted))
        subprocess.run(
            [
                "rustc",
                "--edition=2024",
                "--crate-type=lib",
                "--emit=metadata",
                "accepted.rs",
                "-o",
                "accepted.rmeta",
            ],
            cwd=out,
            check=True,
        )
        (out / "accepted.rmeta").unlink()
    bundle = {
        "schema": SCHEMA,
        "source_sha256": digest(snapshot),
        "context": ctx,
        "pin_cpu": args.pin_cpu,
        "rejected": parsed["rejected"],
        "functions": [],
    }
    plan = {"schema": SCHEMA, "context": ctx, "entries": {}}
    print(f"Accepted {len(accepted)}, skipped {len(parsed['rejected'])}", flush=True)
    for index, fn in enumerate(accepted):
        folder = out / f"fold-{index:03}"
        r = process(fn, folder, fast, args, ctx, cached)
        r["folder"] = folder.name
        bundle["functions"].append(r)
        stop, merge = r["laws"]["absorber"], r["laws"]["merge"]
        print(
            f"{fn['name']}: stop={stop}, merge={merge} -> {r['selected']} ({r['reason']})",
            flush=True,
        )
        if r["selected"] != "native":
            plan["entries"][r["fingerprint"]] = {k: r[k] for k in ("ir", "laws", "selected")}
    # Only publish selected modules after every check passed. No writes to the 41-entry store.
    selected = out / "selected"
    selected.mkdir()
    for r in bundle["functions"]:
        src = out / r["folder"] / f"{r['selected']}.rs"
        (selected / f"{r['name']}.rs").write_bytes(src.read_bytes())
    if plan["entries"]:
        data = dump(plan).encode()
        file = sha256(data).hexdigest() + ".json"
        (out / file).write_bytes(data)
        bundle["plan"] = file
        print("Reusable plan:", out / file)
    (out / "discovery.json").write_text(dump(bundle))
    print("Report:", out / "discovery.json")
    return 0


def cli(args):
    try:
        return run(args)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        if getattr(exc, "stderr", None):
            print(exc.stderr, file=sys.stderr)
        raise SystemExit(f"pare discover: {exc}") from exc
