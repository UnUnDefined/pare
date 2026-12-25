#!/usr/bin/env python3
"""Blind Val-Fresh v2 admission. Only the plain -O3 arm is available.

    python3 -B tools/evis_bench/val_fresh_v2.py --plain-only --freeze --workers 4

The v1 runner has module-level paths, cached functions, and source paths bound
at definition time. Give v2 a private instance, including its locks and caches,
so importing both splits in one process never redirects a v1 build or ledger.
"""
import argparse
import functools
import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "val_fresh_v2_manifest.json"
SOURCES = HERE / "val_fresh_v2_src"
MS = (0.2, 15.0)


def cache():
    return Path.home() / ".cache/evis-val-fresh-v2"


def forbidden(*args, **kwargs):
    raise RuntimeError("Val-Fresh v2 is blind. Only plain builds are allowed.")


def runner():
    spec = importlib.util.spec_from_file_location("_fresh_v2_runner", HERE / "val_fresh.py")
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    h.MANIFEST, h.SOURCES, h.MS, h.cache = MANIFEST, SOURCES, MS, cache
    h.harness_files = functools.partial(h.harness_files, sources=SOURCES)
    h.rust_program = functools.partial(h.rust_program, package=SOURCES / "rust")
    h.cc_programs = functools.partial(h.cc_programs, sources=SOURCES / "cc")
    h.owner = functools.partial(h.owner, sources=SOURCES / "cc")
    h.score = h.evis = h.evis_key = h.evis_environment = forbidden
    # Never forward a caller's VF_EVIS through v1's Cargo wrapper.
    h.WRAP = """#!/bin/bash
set -eu
for a in "$@"; do
  if [ "$a" = --target ]; then
    readarray -t base < "$VF_BASE"
    exec "$@" "${base[@]}"
  fi
done
exec "$@"
"""
    # Keep Clang native. For Rust, v1 excludes instructions that Valgrind
    # 3.22 cannot decode (notably GFNI) in its -O3 line-table build only.
    h.CC["admit"] = (*h.CC["wall"], "-gline-tables-only", "-gdwarf-4")
    return h


vf = runner()


def check_layouts(rows, workers):
    """Link each program once per seed, sharing the Rust image across its rows."""
    built = vf.programs(rows, ("wall",), workers=workers)
    inputs = vf.data(vf.read_manifest(MANIFEST))
    groups = {}
    for (name, _), program in built.items():
        groups.setdefault(program.folder, []).append(name)
    seeds = range(1, vf.FINAL["orders"] + 1)
    results = {name: [] for name in rows}
    images = {folder: set() for folder in groups}

    def check(job):
        folder, seed = job
        binary = vf.Program(folder).ordered(seed)
        return folder, vf.sha256(binary), {name: vf.result(binary, name, inputs) for name in groups[folder]}

    with ThreadPoolExecutor(workers) as pool:
        jobs = ((folder, seed) for folder in groups for seed in seeds)
        for folder, sha, batch in pool.map(check, jobs):
            images[folder].add(sha)
            for name, value in batch.items():
                results[name].append(value)
    for folder, hashes in images.items():
        if len(hashes) != len(seeds):
            raise vf.Failed(f"{folder}: only {len(hashes)} distinct lld layouts")
    for name, values in results.items():
        program = built[name, "wall"].folder / "workloads"
        expected = vf.result(program, name, inputs)
        if values != [expected] * len(seeds) or rows[name].get("expected_checksum", expected) != expected:
            raise vf.Failed(f"{name}: checksum differs across layouts or from the frozen result")
    print(f"{len(results)} plain checksums agree across {len(seeds)} lld layouts each", flush=True)
    return results


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plain-only", required=True, action="store_true")
    parser.add_argument("--freeze", required=True, action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("a positive worker count is required")
    if vf.looks():
        parser.error("a split with previous looks cannot be frozen")
    manifest = vf.read_manifest(MANIFEST)
    rows = manifest["workloads"]
    if len(rows) != 28 or sum(w["lang"] == "rust" for w in rows.values()) != 17:
        parser.error("freeze requires the full roster of 17 Rust and 11 C/C++ workloads")
    for row in rows.values():
        if row["lang"] != "rust" and any(not f.startswith(("-D", "-std=")) and f != "-fwrapv" for f in row["flags"]):
            parser.error("unexpected C/C++ compiler option")
    layouts = check_layouts(rows, args.workers)
    args.cpu = None
    # The v1 admission procedure independently checks repeated native runs and
    # the Callgrind result before writing the manifest. Its builds are cached.
    vf.plain(args, manifest, rows)
    (cache() / "ledger.jsonl").touch(exist_ok=True)
    evidence = cache() / f"layouts-{vf.digest(manifest)}.json"
    evidence.write_text(json.dumps(layouts, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except vf.Failed as error:
        sys.exit(f"val_fresh_v2: {error}")
