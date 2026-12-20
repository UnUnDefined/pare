#!/usr/bin/env python3
"""Discover loops and bit-vector laws in LLVM IR or a trusted Cargo project.

Cargo may create a lock file even with --target-dir, so build a private
workspace copy. Like cargo build, this executes build scripts and macros.
The report is advisory. Cached law evidence is never a kernel certificate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "target"
BINARY = TARGET / "release/pare-ir"
DEFAULT_CACHE = TARGET / "pare-fold-cache.json"


def build():
    subprocess.run(["cargo", "build", "--quiet", "--locked", "--release",
                    "--target-dir", TARGET, "--bin", "pare-ir"], cwd=ROOT, check=True)


def emit(project: Path, work: Path) -> list[Path]:
    manifest = project / "Cargo.toml" if project.is_dir() else project
    workspace = Path(subprocess.check_output(
        ["cargo", "locate-project", "--workspace", "--manifest-path", manifest,
         "--message-format", "plain"], cwd=manifest.parent, text=True).strip()).parent
    source = work / "src"
    shutil.copytree(workspace, source, symlinks=True,
                    ignore=shutil.ignore_patterns(".git", "target"))
    copied = source / manifest.relative_to(workspace)
    output = work / "artifacts"
    meta = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--manifest-path", copied, "--format-version", "1", "--no-deps"],
        cwd=copied.parent))
    packages = [p for p in meta["packages"] if Path(p["manifest_path"]) == copied]
    if not packages:  # virtual workspace
        packages = [p for p in meta["packages"] if p["id"] in meta["workspace_members"]]
    for package in packages:
        for target in package["targets"]:
            if "bin" in target["kind"]:
                selector = ["--bin", target["name"]]
            elif set(target["kind"]) & {"lib", "rlib", "cdylib", "dylib", "staticlib", "proc-macro"}:
                selector = ["--lib"]
            else:
                continue
            if features := target.get("required-features"):
                selector += ["--features", ",".join(features)]
            subprocess.run(["cargo", "rustc", "--release", "--manifest-path", package["manifest_path"],
                            "--target-dir", output, *selector, "--", "--emit=llvm-ir",
                            "-C", "target-cpu=native"], cwd=copied.parent, check=True)
    files = sorted(output.rglob("*.ll"))
    if not files:
        raise ValueError("cargo emitted no LLVM IR")
    return files


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp, indent=2, sort_keys=True)
        tmp.write("\n")
    Path(tmp.name).replace(path)


def analyze(files, cache_path, timeout_ms, *, census=False):
    if __package__:
        from . import pare_fold_search as search
    else:
        import pare_fold_search as search

    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    reports, laws = [], {}
    counts = Counter()
    hits = 0
    version = [search.z3.get_version_string()]
    for module in ("pare_fold_search.py", "pare_discover_v2.py", "pare_ir_v2.py"):
        version.append(sha256(Path(__file__).with_name(module).read_bytes()).hexdigest())
    for path in files:
        flags = ["--census"] if census else []
        report = json.loads(subprocess.check_output([BINARY, path, "--json", *flags]))
        reports.append(report)
        for finding in report["findings"]:
            counts[finding["class"]] += 1
            if "fold_expr" not in finding:
                continue
            bits = finding["details"].get("state_bits", finding["elem_bits"])
            expr = finding["fold_expr"]
            key = sha256(json.dumps([version, bits, expr, timeout_ms]).encode()).hexdigest()
            finding["law_id"] = key
            if key in laws:
                continue
            if key in cache:
                hits += 1
                laws[key] = cache[key]
                continue
            if expr[0] == "tuple":
                result = search.discover_tuple(expr[1], bits=bits, timeout_ms=timeout_ms)
            else:
                result = search.discover(expr, bits=bits, pre_map=True, timeout_ms=timeout_ms)
            laws[key] = dict(bits=bits, step=expr, **result)
            if not result["evidence"]["timed_out"] and all(
                    q["result"] != "unknown" for q in result["evidence"]["queries"]):
                cache[key] = laws[key]
    if cache and len(laws) > hits:
        _write(cache_path, cache)
    return {"reports": reports, "classes": dict(counts), "laws": laws, "cache_hits": hits}


def configure(parser):
    parser.add_argument("source", type=Path, help="LLVM .ll file, IR directory, or trusted Cargo workspace/package")
    parser.add_argument("--out", type=Path, default=Path("ood_discovery.json"))
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--timeout-ms", type=int, default=3000, help="solver budget per unique step")
    parser.set_defaults(func=cli)


def cli(args):
    source = args.source.resolve(strict=True)
    build()
    with tempfile.TemporaryDirectory(dir=TARGET) as directory:
        if source.is_file() and source.suffix == ".ll":
            files = [source]
        elif source.is_dir() and not (source / "Cargo.toml").exists():
            files = sorted(source.rglob("*.ll"))
            if not files:
                raise ValueError("expected a Cargo project or LLVM .ll files")
        else:
            files = emit(source, Path(directory))
        data = analyze(files, args.cache, args.timeout_ms)
    data["source"] = str(source)
    _write(args.out, data)
    for report in data["reports"]:
        found = report["findings"]
        print(f"{Path(report['ll_file']).name}  {report['scan_ms']:.3f} ms  "
              f"{report['total_loops']} loops  {len(found)} findings  "
              f"{sum(f['actionable'] for f in found)} actionable")
    print("  ".join(f"{name} ×{n}" for name, n in sorted(data["classes"].items())))
    laws = list(data["laws"].values())
    print(f"{len(laws)} distinct folds  {data['cache_hits']} cached  "
          f"{sum(l['absorber'] is not None for l in laws)} absorbers  "
          f"{sum(l['merge'] is not None for l in laws)} merges  "
          f"{sum(l['evidence']['timed_out'] for l in laws)} timeouts  → {args.out}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    configure(parser)
    raise SystemExit(cli(parser.parse_args()))
