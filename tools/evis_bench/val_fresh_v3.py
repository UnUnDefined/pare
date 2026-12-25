#!/usr/bin/env python3
"""Blind Val-Fresh v3 admission. Only the plain -O3 arm is available.

    python3 -B tools/evis_bench/val_fresh_v3.py --plain-only --freeze --workers 2

The v1 runner has module-level paths, cached functions, and source paths bound
at definition time. Give v3 a private instance, including its locks and caches,
so importing both splits in one process never redirects a v1 build or ledger.
"""
import argparse
import functools
import importlib.util
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "val_fresh_v3_manifest.json"
SOURCES = HERE / "val_fresh_v3_src"
MS = (0.2, 15.0)
SERIAL = '--cfg=curve25519_dalek_backend="serial"'


def cache():
    return Path.home() / ".cache/evis-val-fresh-v3"


def forbidden(*args, **kwargs):
    raise RuntimeError("Val-Fresh v3 is blind. Only plain builds are allowed.")


def runner():
    spec = importlib.util.spec_from_file_location("_fresh_v3_runner", HERE / "val_fresh.py")
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    h.MANIFEST, h.SOURCES, h.MS, h.cache = MANIFEST, SOURCES, MS, cache
    h.harness_files = functools.partial(h.harness_files, sources=SOURCES)
    h.rust_program = functools.partial(h.rust_program, package=SOURCES / "rust")
    h.cc_programs = functools.partial(h.cc_programs, sources=SOURCES / "cc")
    h.owner = functools.partial(h.owner, sources=SOURCES / "cc")
    h.score = h.evis = h.evis_key = h.evis_environment = h.plugin_path = forbidden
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
    # Cargo queries target cfg through the same wrapper as the actual build.
    # Dalek must see the override in both, or its build script selects SIMD.
    for flavour in ("wall", "admit"):
        h.RUST[flavour] += (SERIAL,)
    return h


vf = runner()

# corpus_tiers gives labels, not upstream package names. Include the open
# Dev-84 repository and package aliases used by the v2 audit, plus image-webp.
DEV_NAMES = """
adler2 ahash base32 bio-seq bmp bspline cgmath claxon configparser crcxx daachorse difflib
elf fst glam-rs hex hound http humantime image-gif itoa jpeg-decoder json-rust libbzip2-rs
libflate lz4_flex lzfse_rust metrohash microfft murmur3 nalgebra num-bigint pcx postcard
pulldown-cmark punycode qoi resp rkyv roxmltree rust-csv rust-url ruzstd seahash semver seq_io
serde_json sha1_smol sha2-const simple-dns simplecss siphasher texture2ddecoder tinyjson toml
tsz unsigned-varint urlencoding uuid vbyte wildmatch xml-rs xxhash-rust yazi
csv-core gif glam json libbz2-rs-sys percent-encoding serde url xml image-webp
""".split()
OPEN = {"corpus_tiers.json": 84, "train_cc_manifest.json": 12,
        "val_fresh_manifest.json": 28, "val_fresh_v2_manifest.json": 28}


def identities(rows):
    return {re.sub("[^a-z0-9]+", "_", label.lower())
            for name, w in rows.items()
            for label in (name, w.get("name", name), w.get("library", name), *w.get("own", ()))}


def check_overlap(rows):
    names = identities(rows)
    pins = {w["sha256"] for w in rows.values()}
    for filename, count in OPEN.items():
        old = vf.read_manifest(HERE / filename)["workloads"]
        if len(old) != count:
            raise vf.Failed(f"{filename} should contain {count} open workloads")
        known = identities(old)
        if filename == "corpus_tiers.json":
            known |= identities(dict.fromkeys(DEV_NAMES, {}))
        hits = {(a, b) for a in names for b in known
                if a == b or a.startswith(b + "_") or b.startswith(a + "_")}
        if hits or pins.intersection(w.get("sha256") for w in old.values()):
            raise vf.Failed(f"overlap with {filename}: {sorted(hits)}")


def check_archives(rows):
    """Check the C/C++ source lock before allowing downloads or cached builds."""
    expected = (SOURCES / "cc/sources.lock").read_text().splitlines()
    actual = [f"{w['sha256']} {w['url']}" for w in rows.values() if w["lang"] != "rust"]
    if sorted(actual) != sorted(expected):
        raise vf.Failed("C/C++ source pins differ from cc/sources.lock")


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
    domains = Counter(w["domain"] for w in rows.values())
    if len(domains) != 11 or max(domains.values()) > 3 or len({w["library"] for w in rows.values()}) != 28:
        parser.error("expected 28 distinct libraries across 11 domains, at most three per domain")
    check_overlap(rows)
    check_archives(rows)
    for row in rows.values():
        if row["lang"] not in vf.LANGS["all"]:
            parser.error("unknown language")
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
        sys.exit(f"val_fresh_v3: {error}")
