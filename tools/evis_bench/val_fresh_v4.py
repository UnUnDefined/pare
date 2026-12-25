#!/usr/bin/env python3
"""Blind Val-Fresh v4 admission. Only the plain -O3 arm is available.

    python3 -B tools/evis_bench/val_fresh_v4.py --plain-only --freeze --workers 2

The v1 runner has module-level paths, cached functions, and source paths bound
at definition time. Give v4 a private instance, including its locks and caches,
so importing both splits in one process never redirects a v1 build or ledger.
"""
import argparse
import functools
import hashlib
import importlib.util
import json
import os
import re
import sys
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "val_fresh_v4_manifest.json"
SOURCES = HERE / "val_fresh_v4_src"
MS = (0.2, 15.0)
SCALAR = "-Ctarget-feature=-bmi2"


def cache():
    return Path.home() / ".cache/evis-val-fresh-v4"


def forbidden(*args, **kwargs):
    raise RuntimeError("Val-Fresh v4 is blind. Only plain builds are allowed.")


def runner():
    spec = importlib.util.spec_from_file_location("_fresh_v4_runner", HERE / "val_fresh.py")
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    h.MANIFEST, h.SOURCES, h.MS, h.cache = MANIFEST, SOURCES, MS, cache
    h.harness_files = functools.partial(h.harness_files, sources=SOURCES)
    h.rust_program = functools.partial(h.rust_program, package=SOURCES / "rust")
    h.cc_programs = functools.partial(h.cc_programs, sources=SOURCES / "cc")
    h.owner = functools.partial(h.owner, sources=SOURCES / "cc")
    h.EVIS = ""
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
    # QFilter's fallback needs both the legacy Cargo feature and no BMI2.
    for flavour in ("wall", "admit"):
        h.RUST[flavour] += (SCALAR,)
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
        "val_fresh_manifest.json": 28, "val_fresh_v2_manifest.json": 28,
        "val_fresh_v3_manifest.json": 28}


# Freeze-host package union from the three public Dev-84 binary locks.
# Keep the same exclusions for offline tests without a local Dev-84 cache.
DEV_PACKAGES = """
adler2 adler32 ahash allocator-api2 approx autocfg base32 bio-seq bio-seq-derive bitflags bitvec bmp
bspline buffer-redux bumpalo bytecheck bytecheck_derive bytemuck byteorder bytes cfg-if cgmath
claxon color_quant configparser crc32fast crcxx crossbeam-utils csv-core daachorse dary_heap difflib
displaydoc elf equivalent foldhash form_urlencoded fst funty futures-core futures-task futures-util
getopts getrandom gif glam hashbrown hex hound http humantime icu_collections icu_locale_core
icu_normalizer icu_normalizer_data icu_properties icu_properties_data icu_provider idna idna_adapter
indexmap itoa jpeg-decoder js-sys json libbz2-rs-sys libc libflate libflate_lz77 litemap log
lz4_flex lzfse_rust matrixmultiply memchr metrohash microfft munge munge_macro murmur3 nalgebra
nalgebra-macros no_std_io2 num-bigint num-complex num-integer num-rational num-traits once_cell
paste pcx percent-encoding pin-project-lite postcard postcard-core potential_utf proc-macro2
ptr_meta ptr_meta_derive pulldown-cmark pulldown-cmark-escape punycode qoi quote r-efi radium rancor
rawpointer rend resp rkyv rkyv_derive rle-decode-fast roxmltree rustversion ruzstd scoped_threadpool
seahash semver seq_io serde serde_core serde_derive serde_json serde_spanned sha1_smol sha2-const
simba simdutf8 simple-dns simplecss siphasher slab smallvec stable_deref_trait static_assertions syn
synstructure tap texture2ddecoder tinyjson tinystr tinyvec toml toml_datetime toml_parser
toml_writer trait-set tsz twox-hash typenum unicase unicode-ident unicode-width unsigned-varint url
urlencoding utf8_iter utf_types uuid vbyte version_check wasm-bindgen wasm-bindgen-macro
wasm-bindgen-macro-support wasm-bindgen-shared weezl wide wildmatch winnow workloads writeable wyz
xml xxhash-rust yazi yoke yoke-derive zerocopy zerocopy-derive zerofrom zerofrom-derive zerotrie
zerovec zerovec-derive zmij
""".split()


def identities(rows):
    return {re.sub("[^a-z0-9]+", "_", label.lower())
            for name, w in rows.items()
            for label in (name, w.get("name", name), w.get("library", name), *w.get("own", ()))}


def cargo_names(folder):
    deps = tomllib.loads((folder / "Cargo.toml").read_text())["dependencies"]
    packages = tomllib.loads((folder / "Cargo.lock").read_text())["package"]
    return {*deps, *(p["name"] for p in packages),
            *(d["package"] for d in deps.values() if isinstance(d, dict) and "package" in d)}


def cc_names(split, row):
    """Include upstream aliases, translation units and nested library headers."""
    src = HERE / (split + "_src")
    if split != "train_cc":
        src = src / "cc"
    yield row["url"].split("/")[4] if row["url"].startswith("https://codeload.github.com/") else row["library"]
    for name in row["sources"]:
        yield Path(name).stem
    # Header-only inclusions count too. In particular, v3's Fluxsort uses
    # Quadsort, even on test hosts that have not downloaded Fluxsort yet.
    if row["library"] == "fluxsort":
        yield "quadsort"
    vendor = Path.home() / ".cache" / ("evis-" + split.replace("_", "-")) / "vendor"
    for home in vendor.glob(row["name"] + "-*"):
        includes = [src, *(home / d for d in row["include"])]
        todo = [src / f for f in row["harness"]] + [home / f for f in row["sources"]]
        seen = set()
        while todo:
            path = todo.pop().resolve()
            if path in seen or not path.is_file():
                continue
            if not (path.is_relative_to(home) or path.is_relative_to(src)):
                continue
            seen.add(path)
            for header in re.findall(r'^\s*#\s*include\s*[<"]([^">]+)', path.read_text(errors="ignore"), re.M):
                yield Path(header).stem
                for folder in (path.parent, *includes):
                    if (folder / header).is_file():
                        todo.append(folder / header)
                        break


@functools.cache
def open_dependencies():
    packages = set(DEV_PACKAGES)
    packages.add("minilp")  # The upstream of v2 microlp.
    public = Path.home() / ".cache/evis-dev84-cache/sources"
    for split in ("train", "val", "val2"):
        for lock in (public / split).glob("*/bin/Cargo.lock"):
            packages.update(cargo_names(lock.parent))
    for file in OPEN:
        if file == "corpus_tiers.json":
            continue
        split = file.removesuffix("_manifest.json")
        if split != "train_cc":
            packages.update(cargo_names(HERE / (split + "_src/rust")))
        for row in vf.read_manifest(HERE / file)["workloads"].values():
            if row["lang"] != "rust":
                packages.update(cc_names(split, row))
    return identities(dict.fromkeys(packages, {}))


def check_sealed(rows):
    """Optional custodian-supplied one-way guard. No raw split inputs."""
    path = Path(os.environ.get("EVIS_SEALED_GUARD", HERE / "sealed_guard.sha256"))
    if not path.exists() and "EVIS_SEALED_GUARD" not in os.environ:
        return False
    if path.suffix != ".sha256" or not path.is_file():
        raise vf.Failed("blind digest guard unavailable")
    try:
        blocked = set(path.read_bytes().splitlines())
    except OSError:
        raise vf.Failed("blind digest guard unreadable") from None
    if not blocked or not all(re.fullmatch(b"[a-f0-9]{64}", key) for key in blocked):
        raise vf.Failed("invalid blind digest guard")
    keys = {hashlib.sha256(label.encode()).hexdigest() for label in identities(rows)}
    keys.update(w["sha256"] for w in rows.values())
    if blocked.intersection(k.encode() for k in keys):
        raise vf.Failed("blind guard overlap")
    return True


def check_overlap(rows):
    names = identities(rows)
    if names & open_dependencies():
        raise vf.Failed(f"overlap with open dependencies: {sorted(names & open_dependencies())}")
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


def check_rust(rows):
    """Tie each primary package to the exact Cargo resolution before compiling."""
    folder = SOURCES / "rust"
    cargo = tomllib.loads((folder / "Cargo.toml").read_text())
    deps = cargo["dependencies"]
    lock = tomllib.loads((folder / "Cargo.lock").read_text())
    hashes = {(p["name"], p["version"]): p.get("checksum") for p in lock["package"]}
    rust = [w for w in rows.values() if w["lang"] == "rust"]
    if set(deps) != {w["library"] for w in rust}:
        raise vf.Failed("unexpected primary Rust dependencies")
    if "legacy_x86_64_support" not in deps["qfilter"].get("features", ()):
        raise vf.Failed("QFilter scalar fallback required")
    flags = ["-Copt-level=3", "-Ccodegen-units=1", "-Ctarget-cpu=native", SCALAR]
    for row in rust:
        name, version = row["library"], row["version"]
        dep = deps[name]
        pin = dep if isinstance(dep, str) else dep["version"]
        if pin != "=" + version or hashes.get((name, version)) != row["sha256"]:
            raise vf.Failed(f"{name} source pin differs from Cargo")
        if row["own"] != [name] or row["flags"] != flags:
            raise vf.Failed(f"{name} ownership or flags differ")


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
    if any(os.environ.get(k) for k in ("LD_PRELOAD", "VF_EVIS", "EVIS_PLUGIN", "RUSTC_WRAPPER")):
        parser.error("refusing inherited compiler or loader overrides")
    if vf.looks():
        parser.error("a split with previous looks cannot be frozen")
    manifest = vf.read_manifest(MANIFEST)
    rows = manifest["workloads"]
    if len(rows) != 28 or sum(w["lang"] == "rust" for w in rows.values()) != 17:
        parser.error("freeze requires the full roster of 17 Rust and 11 C/C++ workloads")
    domains = Counter(w["domain"] for w in rows.values())
    previous = vf.read_manifest(HERE / "val_fresh_v3_manifest.json")["workloads"]
    if (set(domains) != {w["domain"] for w in previous.values()}
            or not all(2 <= n <= 3 for n in domains.values())
            or len({w["library"] for w in rows.values()}) != 28):
        parser.error("expected 28 distinct libraries across 11 domains, two or three per domain")
    if sorted(w["spec_row"] for w in rows.values()) != list(range(1, 29)):
        parser.error("invalid roster numbering")
    check_overlap(rows)
    if not check_sealed(rows):
        print("No blind digest guard installed. Sealed disjointness unverified.", flush=True)
    check_rust(rows)
    check_archives(rows)
    for row in rows.values():
        if row["lang"] not in vf.LANGS["all"]:
            parser.error("unknown language")
        if row["lang"] != "rust" and any(not f.startswith(("-D", "-std=")) and f != "-fwrapv" for f in row["flags"]):
            parser.error("unexpected C/C++ compiler option")
    layouts = check_layouts(rows, args.workers)
    args.cpu = 0  # Match the reference logical processor used by the final timer.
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
        sys.exit(f"val_fresh_v4: {error}")
