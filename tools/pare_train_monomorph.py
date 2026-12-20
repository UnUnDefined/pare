#!/usr/bin/env python3
"""Harvest optimized primary library and test-harness IR from Train only.

Cargo runs build scripts and proc macros. Use with trusted local checkouts.
Sources (including any lockfile) are copied before Cargo sees them. Neither
dependency IR nor old files from a previous harvest are scan inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/ood_real_projects/SPLIT_MANIFEST.json"
HARVEST = ROOT.parent / "train25_harvest"


def train():
    entries = json.loads(MANIFEST.read_text())["splits"]["train"]
    by_id = {row["id"]: row for row in entries}
    if len(entries) != 25 or len(by_id) != 25:
        raise ValueError("expected exactly 25 distinct Train entries")
    return by_id


def checkout(name):
    for parent in ("targets", "heldout", "train_targets"):
        p = ROOT.parent / parent / name
        if not p.is_symlink() and (p / ".git").is_dir():
            return p
    raise FileNotFoundError(name)


def clean_revision(repo):
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=repo, text=True)
    if git("status", "--porcelain"):
        raise RuntimeError(f"dirty checkout: {repo}")
    return git("rev-parse", "HEAD").strip()


def module_versions(folder, pattern):
    # Compare the filesystem to itself. A VM's wall clock may be ahead of
    # recorded mtimes, particularly for small harnesses on a warm rebuild.
    return {p: (s.st_ino, s.st_mtime_ns, s.st_size)
            for p in folder.glob(pattern) if (s := p.stat()).st_size}


def changed_modules(folder, pattern, before):
    return sorted(p for p, v in module_versions(folder, pattern).items() if before.get(p) != v)


def rustc_wrapper(args):
    # Cargo invokes the workspace wrapper once per compilation unit, with
    # a unique --out-dir + -C extra-filename pair. Include integration tests.
    if "CARGO_PRIMARY_PACKAGE" not in os.environ or "--test" not in args:
        os.execvp(args[0], args)
    out = Path(args[args.index("--out-dir") + 1])
    crate = args[args.index("--crate-name") + 1]
    suffix = next(a.split("=", 1)[1] for a in args if a.startswith("extra-filename="))
    pattern = f"{crate}{suffix}*.ll"
    before = module_versions(out, pattern)
    subprocess.run([*args, "--emit=llvm-ir,link", "-Ctarget-cpu=native"], check=True, close_fds=False)
    files = changed_modules(out, pattern, before)
    if not files:
        raise RuntimeError(f"missing IR for {crate} in {out}")
    index = Path(os.environ["PARE_TEST_INDEX"]) / (crate + suffix + ".json")
    index.write_text(json.dumps([str(p) for p in files]))


def compile_entry(row, jobs):
    name = row["id"]
    repo = checkout(name)
    rev = clean_revision(repo)
    dest = HARVEST / name / "monomorph"
    dest.mkdir(parents=True, exist_ok=True)
    package = ["-p", row["crate"]] if "crate" in row else []
    env = dict(os.environ, CARGO_TARGET_DIR=str(dest / "target"), CARGO_BUILD_JOBS=str(jobs),
               GIT_TERMINAL_PROMPT="0", CARGO_PROFILE_RELEASE_LTO="false")
    try:
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            src = Path(tmp) / "src"
            shutil.copytree(repo, src, symlinks=True, copy_function=shutil.copy,
                            ignore=shutil.ignore_patterns(".git", "target"))
            # Two snapshots lack native dev prerequisites. Remove only the
            # example-only audio dependency and the C-reference comparison
            # harness in the private copy. Keep all pure Rust consumers.
            missing_reference = name == "qoi" and not (src / "ext/qoi/qoi.h").exists()
            missing_audio = name == "hound" and (
                not shutil.which("pkg-config") or subprocess.run(["pkg-config", "--exists", "alsa"]).returncode)
            if missing_audio or missing_reference:
                manifest = src / "Cargo.toml"
                dep = "cpal" if name == "hound" else "libqoi"
                manifest.write_text("".join(line for line in manifest.read_text().splitlines(True)
                                            if not line.startswith(dep + " = ")))
                if missing_reference:
                    (src / "tests/test_gen.rs").rename(Path(tmp) / "test_gen.rs")
            index = Path(tmp) / "index"
            index.mkdir()
            # Include the workspace's graph implementation tests. Its
            # front package currently consists almost entirely of reexports.
            test_packages = list(package)
            if name == "petgraph":
                test_packages.extend(["-p", "petgraph-core", "--features", "petgraph-core/test-utils"])
            commands = {
                "lib": ["cargo", "rustc", "--release", "--lib", *package, "--",
                        "--emit=llvm-ir,link", "-Ctarget-cpu=native"],
                "tests": ["cargo", "test", "--release", "--tests", "--no-run", *test_packages],
            }
            result = {"id": name, "rev": rev}
            for mode, cmd in commands.items():
                if mode == "tests":
                    env.update(RUSTC_WORKSPACE_WRAPPER=str(Path(__file__).resolve()),
                               PARE_TEST_INDEX=str(index))
                else:
                    before = module_versions(dest / "target", "**/*.ll")
                log = dest / f"{mode}.log"
                with log.open("w") as out:
                    rc = subprocess.run(cmd, cwd=src, env=env, stdout=out, stderr=subprocess.STDOUT)
                if mode == "lib":
                    files = changed_modules(dest / "target", "**/*.ll", before)
                else:
                    files = sorted(Path(p) for f in index.glob("*.json") for p in json.loads(f.read_text()))
                result[mode] = {"exit": rc.returncode, "files": [str(p) for p in files]}
                (dest / "inputs.json").write_text(json.dumps(result, indent=2) + "\n")
                print(name, mode, rc.returncode, len(files), "modules", flush=True)
            validate_inputs(result, dest)
            return result
    finally:
        if clean_revision(repo) != rev:
            raise RuntimeError(f"checkout changed: {repo}")


def validate_inputs(result, dest):
    paths = []
    for mode in ("lib", "tests"):
        record = result[mode]
        if record["exit"] or not record["files"]:
            raise RuntimeError(f"missing {mode} harvest, see {dest / (mode + '.log')}")
        for name in record["files"]:
            path = Path(name).resolve(strict=True)
            if path.suffix != ".ll" or not path.is_relative_to(dest / "target") or path in paths:
                raise ValueError(f"invalid scan input {path}")
            paths.append(path)
    return paths


def summarize(reports, laws):
    findings = [f for r in reports for f in r["findings"]]
    active = [f for f in findings if f["actionable"]]
    steps = {f["law_id"] for f in findings if "law_id" in f}
    proved = {key: [kind for kind in ("absorber", "merge") if laws[key][kind] is not None]
              for key in sorted(steps)}
    census = {}
    for report in reports:
        for key, (scalar, narrow) in report["census"].items():
            pair = census.setdefault(key, [0, 0])
            pair[0] += scalar
            pair[1] += narrow
    return {
        "modules": len(reports),
        "ll_bytes": sum(r["ll_bytes"] for r in reports),
        "scan_ms": round(sum(r["scan_ms"] for r in reports), 3),
        "loops": sum(r["total_loops"] for r in reports),
        "scalar": sum(r["scalar_loops"] for r in reports),
        "narrow": sum(r["sse2_loops"] for r in reports),
        "findings": len(findings),
        "actionable": len(active),
        "can_rewrite_loop": sum(f["rewrite_spec"]["can_rewrite_loop"] for f in active),
        "bound_with_cert": sum(f["rewrite_spec"]["can_rewrite_loop"] and
                               f["rewrite_spec"]["cert_available"] for f in active),
        "classes": dict(Counter(f["class"] for f in findings)),
        "actionable_classes": dict(Counter(f["class"] for f in active)),
        "laws": sum(map(len, proved.values())), "proved": proved, "census": census,
        "timeouts": sum(laws[k]["evidence"]["timed_out"] for k in steps),
    }


def scan(ids):
    import pare_ood_discover as discovery

    discovery.build()
    summary = []
    for name in ids:
        repo = checkout(name)
        dest = HARVEST / name / "monomorph"
        inputs = json.loads((dest / "inputs.json").read_text())
        if inputs["id"] != name or inputs["rev"] != clean_revision(repo):
            raise RuntimeError(f"stale harvest: {name}")
        paths = validate_inputs(inputs, dest)
        data = discovery.analyze(paths, HARVEST / "train25-laws.json", 3000, census=True)
        discovery._write(dest / "discovery.json", data)
        reports, laws = data["reports"], data["laws"]
        split = len(inputs["lib"]["files"])
        row = dict(id=name, rev=inputs["rev"], lib=summarize(reports[:split], laws),
                   tests=summarize(reports[split:], laws), **summarize(reports, laws))
        summary.append(row)
        print(f"{name:16} | {row['ll_bytes']/1e6:.3f} | {row['scan_ms']:.3f} | "
              f"{row['loops']} | {row['findings']} | {row['actionable']} | "
              f"{row['can_rewrite_loop']} | {row['laws']}", flush=True)
        if clean_revision(repo) != inputs["rev"]:
            raise RuntimeError(f"checkout changed: {name}")
    filename = "train25-monomorph.json" if set(ids) == set(train()) else "subset-monomorph.json"
    discovery._write(HARVEST / filename, summary)


def main():
    entries = train()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", choices=entries, nargs="+", default=list(entries))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--mode", choices=("build", "scan", "all"), default="all")
    args = parser.parse_args()
    if args.jobs < 1 or args.workers < 1:
        parser.error("expected positive concurrency")
    if len(set(args.ids)) != len(args.ids):
        parser.error("duplicate Train id")
    if args.mode != "scan":
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            builds = [pool.submit(compile_entry, entries[name], args.jobs) for name in args.ids]
            for future in as_completed(builds):
                future.result()
    if args.mode != "build":
        scan(args.ids)


if __name__ == "__main__":
    if "PARE_TEST_INDEX" in os.environ:
        rustc_wrapper(sys.argv[1:])
    else:
        main()
