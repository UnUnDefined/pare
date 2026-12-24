#!/usr/bin/env python3
"""The blind benchmark for Wave D: 19 crates that no session on discovery or optimization has seen.

    python3 -B tools/pare_bench/val4_bench.py                  layer 1: how much of what they execute is described and explained?
    python3 -B tools/pare_bench/val4_bench.py --x86            layer 2B: native code against native code with proved kernels, no profile used
    python3 -B tools/pare_bench/val4_bench.py --hints          layer 2A: native code against native code with proved hints
    python3 -B tools/pare_bench/val4_bench.py --wallclock      how fast do they run, and is every result still the same?
    python3 -B tools/pare_bench/val4_bench.py --check          are the crates pinned, clean, new, and free of x86 code down to the last dependency?
    python3 -B tools/pare_bench/val4_bench.py --fetch          clone what is missing, at the pinned commits
    python3 -B tools/pare_bench/val4_bench.py --own-tests [CRATE ...]     each crate's own `cargo test`, in an export of the pinned commit

On the workstation every one of them belongs behind the CPU gate: pare_slot.py -- python3 -B tools/pare_bench/val4_bench.py ...
Measuring is done by `runtime_bench.py`, `pare_opt_x86/bench_x86.py` and `pare_opt_hints/bench_hints.py` themselves. This file
only brings other crates and workloads. Options, as far as they are not the same as there:

    --workers N       at most N provers, profilers and compiler jobs (1)
    --against FILE    the change of the means since FILE, for example tools/pare_bench/val4_baseline.json
    --rounds N        rounds for the clock (11 for --wallclock, 9 for --x86 and --hints; 0 leaves the clock out of the last two)
    --flags="..." --env K=V      for --wallclock: a second build with these, which takes turns with the plain one
    --resume          for --hints, which takes over three hours: go on with a run that was stopped. The plan and every build that got done are kept
    --save FILE       write the last results of all modes into FILE
    --lock            resolve the dependencies anew. Writes val4.lock and the expected results in val4_manifest.json. Needs the network.

HOW THIS STAYS BLIND. What is printed are means over all workloads and by kind of code. Two options show more, and both SPEND THE
SPLIT for whoever reads the output:

    --per-workload    the rows behind the means
    --show-hotspots   the functions that are not explained as well

Whoever works on discovery or on an optimization reads the means. They do not open val4.rs, val4.lock, val4_manifest.json,
val4_baseline.json or val4_targets/, and read docs/wave_d10_blind_val4_report.md down to its dividing line only.
"""
import argparse
import contextlib
import ctypes
import hashlib
import io
import json
import os
import re
import resource
import shutil
import statistics
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import corpus  # noqa: E402
import runtime_bench as bench  # noqa: E402

SPLIT = "val4"
FILE, LOCK, PROGRAM = HERE / "val4_manifest.json", HERE / "val4.lock", HERE / "val4.rs"
MANIFEST = json.loads(FILE.read_text(encoding="utf-8"))
CRATES, WORKLOADS = MANIFEST["crates"], MANIFEST["workloads"]
EARLIER = dict(corpus.CRATES)  # Train and Val-1
PARADIGMS = {"text": "Text, markup, queries, templates", "codec": "Encodings and wire formats", "hash": "Hashes and checksums",
             "compression": "Compression", "media": "Images, sound, geometry", "structure": "Data structures and search"}
# Every crate of the earlier splits by name. The names of Val-2 and Val-3 came with the task: nothing here opens their files.
TAKEN = {"Train and Val-1": """BLAKE3 RustFFT aHash adler2 arrow-rs base32 bio-seq bitpacking bmp bstr calamine candle ciborium clap claxon crc32fast exrs faer-rs
    fastq-rs fdeflate fst fxread glam-rs hex highway-rs hound http httparse humantime image-gif image-png image-webp itoa jpeg-decoder json-rust libbzip2-rs libflate
    lz4_flex lzma-rs matrixmultiply murmur3 nalgebra ndarray needletail nom num-bigint petgraph postcard prost pulldown-cmark qoi rkyv rmp roaring-rs roxmltree
    rust-base64 rust-bio rust-csv rust-lapper rust-snappy rust-url ruzstd seahash semver seq_io serde_json sha1_smol siphasher statrs tiny-skia tinyjson toml
    unsigned-varint urlencoding uuid wildmatch xml-rs xxhash-rust yaml-rust2 yazi""".split(),
         "Val-2": """bspline cgmath configparser crcxx daachorse difflib elf lzfse_rust metrohash microfft pcx punycode resp sha2-const simple-dns simplecss
    texture2ddecoder tsz vbyte""".split(),
         "Val-3": """adpcm arcode ascon-hash bendy bs58 delaunator density-rs fasteval fastnoise-lite fletcher freeverb jotdown lzss naive-cityhash qrcodegen rapidfuzz
    rust-stemmers tl yasna""".split()}
# Anything that is x86 code by hand or asks for it. Stricter than corpus.X86: a mere `cfg(target_feature)` counts too.
X86 = re.compile(r"\b(?:core|std)::arch\b|\b(?:global_|naked_)?asm!\s*[({\[]|\b_mm\d*_\w+\s*\(|\btarget_feature\b|\bis_x86_feature_detected\b|cpuid|\b(?:core|std)::simd\b|\bportable_simd\b|\b(?:avx|sse)\d*\b", re.I)

# Private helper packages whose names two repositories share by chance. They are no crates, and problems() makes sure that none is linked.
HELPERS = {"benchmarks", "ensure-no-std"}

# Only in this process: corpus.py and runtime_bench.py now know a third split. Train and Val-1 stay known, for the overlap checks.
corpus.CRATES.update(CRATES)
corpus.WORKLOADS.update(WORKLOADS)
bench.OUT = OUT = bench.ROOT / "target/pare-bench-val4"


def store():
    FILE.write_text(json.dumps(MANIFEST, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# -- is the split what it claims to be? ----------------------------------------------------------------

def norm(name):
    return name.lower().replace("_", "-")


def locked():
    """Everything the program is linked with or built by: [{name, version, ...}]."""
    return tomllib.loads(LOCK.read_text())["package"]


def hand_x86(folder):
    """Source files with x86 code or a question about x86 features, build scripts included. Tests, benches and examples are not linked."""
    files = (f for f in folder.rglob("*") if f.suffix in (".rs", ".s", ".S", ".asm", ".c", ".h") and f.is_file() and not corpus.NOT_LIBRARY & set(f.relative_to(folder).parts[:-1]))
    return sorted(str(f.relative_to(folder)) for f in files if X86.search(re.sub(r"//.*", "", f.read_text(encoding="utf-8", errors="replace"))))


def linked(crate):
    """Folders of the packages in the repository of a crate that are linked. Bindings for other languages and benches lie next to them in some."""
    repo, names, out = corpus.ROOT / CRATES[crate]["dir"], {p["name"] for p in locked() if "source" not in p}, []
    for f in repo.rglob("Cargo.toml"):
        if not corpus.NOT_LIBRARY & set(f.relative_to(repo).parts[:-1]) and tomllib.loads(f.read_text(encoding="utf-8")).get("package", {}).get("name") in names:
            out.append(f.parent)
    return out


def dependencies():
    """{name-version: folder with its source, or None} for the locked packages from a registry."""
    roots = list((Path.home() / ".cargo/registry/src").glob("*"))
    names = [f"{p['name']}-{p['version']}" for p in locked() if "source" in p]
    return {n: next((r / n for r in roots if (r / n).is_dir()), None) for n in names}


def mentioned():
    """{package: where} for every dependency that a Train or Val-1 crate declares or locks. Its code may have been seen there."""
    seen = {}

    def tables(t):
        for k, v in t.items():
            if k in ("dependencies", "dev-dependencies", "build-dependencies") and isinstance(v, dict):
                yield from (spec.get("package", name) if isinstance(spec, dict) else name for name, spec in v.items())
            elif isinstance(v, dict):
                yield from tables(v)

    def read(f, crate):
        try:
            t = tomllib.loads(f.read_text(encoding="utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError):  # test cases and templates
            return
        for name in [p["name"] for p in t.get("package", ())] if f.suffix == ".lock" else tables(t):
            seen.setdefault(norm(name), crate)
    for crate, e in EARLIER.items():
        for f in (corpus.ROOT / e["dir"]).rglob("Cargo.*") if e["dir"] else ():
            if f.name in ("Cargo.toml", "Cargo.lock"):
                read(f, crate)
    for split in corpus.SPLITS:
        read(HERE / f"{split}.lock", split)
    return seen


def told(crate, path):
    """[name, version, licence] as Cargo.toml has them, looked up in the workspace if it says so."""
    repo = corpus.ROOT / CRATES[crate]["dir"]
    package = tomllib.loads((repo / path / "Cargo.toml").read_text())["package"]
    shared = tomllib.loads((repo / "Cargo.toml").read_text()).get("workspace", {}).get("package", {})
    return [shared[k] if isinstance(package[k], dict) else package[k] for k in ("name", "version", "license")]


def problems():
    # Over Train, Val-1 and this split: pins, clean checkouts, x86 code in the whole repository, no repository or package twice.
    out = [x for x in corpus.problems() if not any(x.endswith(f": {h} is in both splits") for h in HELPERS)]
    taken = {norm(n): where for where, names in TAKEN.items() for n in names}
    theirs, seen = {norm(p): c for p, c in corpus.others(SPLIT).items()}, mentioned()
    for crate, e in CRATES.items():
        if e["split"] != SPLIT or e["hand_x86"] is not False or e["dir"] != f"val4_targets/{crate}" or e["paradigm"] not in PARADIGMS or len(e["commit"]) != 40 or not e["domain"]:
            out.append(f"{crate}: bad entry in the manifest")
            continue
        for p in e["packages"]:
            says = told(crate, p["path"])
            if says != [p["name"], e["version"], e["license"]]:
                out.append(f"{crate}: Cargo.toml says {' '.join(says)}")
        folders = linked(crate)
        if not folders:
            out.append(f"{crate}: not in the lock file")
        found = [x for f in folders for x in hand_x86(f)]
        if found:
            out.append(f"{crate}: x86 code or features in {found[:3]}")
        repo = e["repo"].lower().removesuffix("/").removesuffix(".git").rsplit("/", 1)[-1]
        for p in {norm(repo), *map(norm, corpus.packages(crate))}:
            if p in taken:
                out.append(f"{crate}: {p} is a crate of {taken[p]}")
            if p in seen and p != norm(repo) and p not in HELPERS:
                out.append(f"{crate}: {p} is a dependency of {seen[p]}")
    for p in locked():
        if norm(p["name"]) in taken or norm(p["name"]) in theirs or norm(p["name"]) in HELPERS:
            out.append(f"{p['name']}: a package of {taken.get(norm(p['name'])) or theirs.get(norm(p['name']))} is linked")
    for name, folder in dependencies().items():
        found = ["no source here, run cargo fetch"] if folder is None else hand_x86(folder)
        if found:
            out.append(f"dependency {name}: {found[:3]}")
    return out


# -- each crate's own tests --------------------------------------------------------------------------------

def own_tests(crates):
    """`cargo test` in an export, so that nothing is written into a checkout. `tests` in the manifest says where and how."""
    path = OUT / "own_tests.json"
    OUT.mkdir(parents=True, exist_ok=True)
    bad = []
    for crate in crates or CRATES:
        e, base, start = CRATES[crate], OUT / "own-tests" / crate, time.monotonic()
        how = e.get("tests", {})
        shutil.rmtree(base, ignore_errors=True)
        bench.export(crate, base)
        if how.get("fresh_lock"):
            (base / "Cargo.lock").unlink()
        where, env = base / how.get("dir", "."), {k: v for k, v in os.environ.items() if not k.startswith("PARE_") and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")}
        for package, version in how.get("precise", {}).items():
            u = subprocess.run(["cargo", "update", "-q", "-p", package, "--precise", version], cwd=where, env=env, capture_output=True, text=True)
            if u.returncode:
                raise SystemExit(f"{crate}: cannot pin {package} {version}\n{u.stderr[-1500:]}")
        r = subprocess.run(["cargo", "test", "-j1", "--no-fail-fast", *how.get("args", ())], cwd=where, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        said = re.findall(r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", r.stdout, re.M)
        row = {"commit": e["commit"], "exit": r.returncode, **{k: sum(int(x[i]) for x in said) for i, k in enumerate(("passed", "failed", "ignored"))}, "seconds": round(time.monotonic() - start)}
        (OUT / f"own_tests.{crate}.log").write_text(r.stdout + r.stderr)
        if r.returncode or row["failed"] or not row["passed"]:
            bad.append(crate)
            print(f"{crate}: {row}", *(re.findall(r"^test .* FAILED$|^error.*|^thread .* panicked .*", r.stdout + "\n" + r.stderr, re.M)[:12]), f"see {OUT}/own_tests.{crate}.log", sep="\n  ")
        (OUT / f"own_tests.{crate}.json").write_text(json.dumps(row) + "\n")  # one file each, so that several of these may run at once
        shutil.rmtree(base / "target", ignore_errors=True)
    rows = {c: json.loads(f.read_text()) for c in CRATES if (f := OUT / f"own_tests.{c}.json").exists()}
    path.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"own tests of {len(rows)} of {len(CRATES)} crates: {sum(r['passed'] for r in rows.values())} passed, {sum(r['failed'] for r in rows.values())} failed, "
          f"{sum(r['ignored'] for r in rows.values())} ignored by the crates themselves; crates with a problem: {', '.join(bad) or 'none'}")
    return bool(bad)


# -- layer 1 -------------------------------------------------------------------------------------------------

def tools():
    """What the numbers depend on besides the crates."""
    changed = corpus.git(bench.ROOT, "status", "--porcelain", "--", "tools/pare_contract", "tools/pare_opt_x86", "tools/pare_opt_hints", "llvm-plugin", "src", "tools/pare_bench/runtime_bench.py", "tools/pare_bench/corpus.py")
    return {"commit": corpus.git(bench.ROOT, "rev-parse", "HEAD"), "changed": bool(changed), "plugin": hashlib.sha256(Path(bench.plugin()).read_bytes()).hexdigest()}


def paradigms(scores, columns=bench.SHARES):
    """{paradigm: mean of its workloads}, and how many there are."""
    groups = {p: [r for w, r in scores.items() if CRATES[WORKLOADS[w]["crate"]]["paradigm"] == p] for p in PARADIGMS}
    return {p: {"workloads": len(rows), **{c: statistics.mean(r[c] for r in rows) for c in columns}} for p, rows in groups.items() if rows}


@contextlib.contextmanager
def quiet(show):
    """The tools print a line per workload. Unless asked for, those go nowhere."""
    if show:
        yield
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            yield


def coverage(a):
    steps, start, names = {}, time.monotonic(), bench.workloads(SPLIT)

    def done(what):
        nonlocal start
        steps[what], start = round(time.monotonic() - start, 1), time.monotonic()
        print(f"{what}: {steps[what]} s", flush=True)

    if not a.discover_only:
        bench.build(SPLIT, a.workers, a.lock)
        done("build")
        with ThreadPoolExecutor(a.workers) as pool:
            counted = dict(zip(names, pool.map(lambda w: bench.callgrind(SPLIT, w), names)))
        for w, (result, _) in counted.items():
            if a.lock:
                WORKLOADS[w]["result"] = result
            elif WORKLOADS[w]["result"] != result:
                raise SystemExit(f"{w}: computed {result}, the manifest expects {WORKLOADS[w]['result']}")
        if a.lock:
            store()
        done("callgrind")
        bench.attribute(SPLIT, counted)
        done("attribute")
    profile = json.loads((OUT / SPLIT / "profile.json").read_text())
    if profile["inputs"] != bench.inputs(SPLIT):
        print("WARNING: the plugin, the crates or the workloads changed since they were profiled. Run without --discover-only.")
    rows, stats = bench.prove({SPLIT: profile}, a.workers, a.budget, a.min_share, a.fresh, True if a.use_scan else False if a.no_scan else None)
    done("prove")
    scores, left = bench.score(profile, rows)
    with quiet(a.per_workload or a.show_hotspots):
        mean = bench.report(SPLIT, profile, rows, scores, left, 12 if a.show_hotspots else 0)
    results = {**tools(), "proofs": stats, "seconds": steps, "splits": {SPLIT: {"mean": mean, "paradigms": paradigms(scores), "workloads": scores}}}
    (OUT / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    shown = (*bench.PLACES, *bench.EXPLAINED[::-1], "explained", *bench.WITHOUT, "fast+", "pieces+", "scalar")
    print(f"\n{'mean % of the instructions':34}" + "".join(f"{'one law' if c == 'known' else c:>10}" for c in shown))
    for p, r in results["splits"][SPLIT]["paradigms"].items():
        print(f"{PARADIGMS[p]:34}" + "".join(f"{r[c]:10.1f}" for c in shown) + f"   {r['workloads']} workloads")
    print(f"{'all, equal weight':34}" + "".join(f"{mean[c]:10.1f}" for c in shown) + f"   {len(scores)} workloads")
    print(f"\n{stats['regions']} different regions, {stats['proved_now']} proved now in {stats['wall']} s ({stats['cpu']} CPU s, {a.workers} workers), {stats['over_budget']} over the budget of {a.budget} s in some plug-in")
    if a.against:
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            bench.compare(json.loads(a.against.read_text()), results)
        print("\n".join(x for x in text.getvalue().splitlines() if a.per_workload or re.match(r"\s*(mean|native time|proof time)|\w+: change", x)))


# -- layer 2 -------------------------------------------------------------------------------------------------

def geometric(rows, one, other, column=lambda r: r):
    return statistics.geometric_mean(column(r)[one] / column(r)[other] for r in rows)


def x86(a):
    """bench_x86.py --blind. More than 1 is better."""
    from pare_opt_x86 import bench_x86
    bench_x86.JOBS = a.workers
    shutil.rmtree(bench_x86.OUT / SPLIT, ignore_errors=True)
    r = {"blind": bench_x86.blind(SPLIT)}
    rounds = 9 if a.rounds is None else a.rounds
    if rounds:
        r["blind_load"], r["blind_time"] = os.getloadavg(), bench_x86.timing(SPLIT, rounds, arms=bench_x86.BLIND)
    (bench_x86.OUT / SPLIT / "results.json").write_text(json.dumps(r, indent=1))
    with quiet(a.per_workload):
        print(bench_x86.blind_table(SPLIT, r))
    rows, clock = r["blind"]["workloads"], r.get("blind_time", {})
    out = {**tools(), "rounds": rounds, "load": r.get("blind_load"), "proved": r["blind"]["wall"]["proved"], "same_results": all(x["same_result"] and x["recorded_result"] for x in rows.values()), "arms": {}}
    for arm in bench_x86.BLIND:
        out["arms"][arm] = {"instructions": geometric(rows.values(), "plain", arm), "changed_workloads": sum(x["plain"] != x[arm] for x in rows.values()),
                            "time": statistics.geometric_mean(x[arm]["median_ratio"] for x in clock.values()) if clock else None}
    out["workloads"] = {w: {**{k: x[k] for k in ("plain", *bench_x86.BLIND)}, "time": {arm: {k: clock[w][arm][k] for k in ("median_ratio", "interval")} for arm in bench_x86.BLIND} if clock else None} for w, x in rows.items()}
    (OUT / "x86.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"layer 2B without a profile, {len(rows)} workloads, all results as recorded: {out['same_results']}, proved loops: {sum(out['proved'].values())}")
    for arm, x in out["arms"].items():
        print(f"  {arm:6} instructions x{x['instructions']:.4f}" + (f", time x{x['time']:.4f}" if clock else "") + f" (native / with kernels, geometric mean), {x['changed_workloads']} workloads execute another number of instructions")
    return not out["same_results"]


def hints(a):
    """bench_hints.py: record, plan, arms, check, count, time. More than 1 is better, as for the kernels."""
    from pare_opt_hints import bench_hints, build
    bench_hints.WORKERS, arms = a.workers, ["native", "placebo", "hints"]
    rounds = 9 if a.rounds is None else a.rounds
    build.plugins()
    with quiet(a.per_workload):
        if not (a.resume and (bench_hints.where(SPLIT) / "hints.json").exists()):
            shutil.rmtree(bench_hints.where(SPLIT), ignore_errors=True)
            bench_hints.export(SPLIT)
            bench_hints.build_arm(SPLIT, "record", a.workers)
            bench_hints.make_plan(SPLIT, a.fresh)
        for arm in arms:
            if not (a.resume and bench_hints.binary(SPLIT, arm).exists()):  # cargo puts it there when all else is done
                bench_hints.build_arm(SPLIT, arm, a.workers)
        bad = bench_hints.check(SPLIT, arms, None)
        bench_hints.count(SPLIT, arms, None)
        if rounds:
            bench_hints.clock(SPLIT, arms, None, rounds)
    r = json.loads((bench_hints.where(SPLIT) / "results.json").read_text())
    summary = json.loads((bench_hints.where(SPLIT) / "hints.json").read_text())["summary"]
    out = {**tools(), "rounds": rounds, "planned": summary["hints"], "applied": bench_hints.stats(bench_hints.where(SPLIT) / "hints").get("applied", 0), "same_results": not bad, "arms": {}, "workloads": {}}
    for arm in arms[1:]:
        out["arms"][arm] = {"instructions": geometric(r["count"].values(), "native", arm, lambda x: x["instructions"]), "time": statistics.geometric_mean(1 / x["against native"][arm][0] for x in r["time"].values()) if rounds else None,
                            "changed_workloads": sum(x["instructions"]["native"] != x["instructions"][arm] for x in r["count"].values())}
    for w, x in r["count"].items():
        out["workloads"][w] = {"instructions": x["instructions"], "time": {arm: 1 / r["time"][w]["against native"][arm][0] for arm in arms[1:]} if rounds else None}
    (OUT / "hints.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"layer 2A, {len(r['count'])} workloads, {out['planned']} hints planned, {out['applied']} applied, all results as recorded: {out['same_results']}")
    for arm, x in out["arms"].items():
        print(f"  {arm:8} instructions x{x['instructions']:.4f}" + (f", time x{x['time']:.4f}" if rounds else "") + f" (native / {arm}, geometric mean), {x['changed_workloads']} workloads execute another number of instructions")
    return bool(bad)


# -- the clock ---------------------------------------------------------------------------------------------

def compile_plain(arm, flags, env, jobs):
    """The same program without the plugin, in a directory of its own."""
    work = OUT / f"clock-{arm}"
    shutil.rmtree(work, ignore_errors=True)
    (work / "bin/src").mkdir(parents=True)
    for crate in CRATES:
        bench.export(crate, work / "src" / crate)
    shutil.copy(PROGRAM, work / "bin/src/main.rs")
    (work / "bin/Cargo.toml").write_text(bench.cargo_toml(SPLIT))
    shutil.copy(LOCK, work / "bin/Cargo.lock")
    clean = {k: v for k, v in os.environ.items() if not k.startswith("PARE_") and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER")}
    r = subprocess.run(["cargo", "build", "--release", "--locked", f"-j{jobs}", "--target", bench.TRIPLE], cwd=work / "bin", capture_output=True, text=True, stdin=subprocess.DEVNULL,
                       env={**clean, "CARGO_TARGET_DIR": str(work / "target"), "CARGO_INCREMENTAL": "0", "RUSTFLAGS": f"{bench.FLAGS} {flags}".strip(), **env})
    if r.returncode:
        raise SystemExit(f"{arm}: build failed\n{r.stderr[-6000:]}")
    return work / "target" / bench.TRIPLE / "release/workloads", work / "src"


def time_one(program, name, rounds):
    """Nanoseconds of each round. A wrong result stops everything."""
    r = subprocess.run([program[0], name, program[1], str(rounds)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{name}: exit code {r.returncode}\n{r.stderr[-600:]}")
    if r.stdout.split() != [name, WORKLOADS[name]["result"]]:
        raise SystemExit(f"{name}: computed {r.stdout.strip()}, the manifest expects {WORKLOADS[name]['result']}. {program[0]}")
    return [int(x) for x in r.stderr.split()]


def wallclock(a):
    env, rounds = dict(x.split("=", 1) for x in a.env), a.rounds or 11
    if rounds < 2:
        raise SystemExit("the first round is not counted, so there have to be two")
    arms = {"plain": compile_plain("plain", "", {}, a.workers)}
    if a.flags or env:
        arms["other"] = compile_plain("other", a.flags, env, a.workers)
    best = {arm: {w: [] for w in WORKLOADS} for arm in arms}
    for run in range(a.runs):  # one at a time, and the builds take turns in being first
        for w in WORKLOADS:
            for arm in list(arms)[::-1 if run % 2 else 1]:
                best[arm][w].append(min(time_one(arms[arm], w, rounds)[1:]))
    rows = {arm: {w: {"ms": statistics.median(t) / 1e6, "spread": 100 * (max(t) - min(t)) / statistics.median(t), "each_ms": [x / 1e6 for x in t]} for w, t in ws.items()} for arm, ws in best.items()}
    ratios = {w: rows["other"][w]["ms"] / r["ms"] for w, r in rows["plain"].items()} if "other" in arms else {}
    if a.per_workload:
        for w, r in rows["plain"].items():
            print(f"{w:20}{r['ms']:9.3f} ms, spread {r['spread']:4.1f}%" + (f"{rows['other'][w]['ms']:9.3f} ms, spread {rows['other'][w]['spread']:4.1f}%{ratios[w]:7.3f}x" if ratios else ""))
    ms = [r["ms"] for r in rows["plain"].values()]
    print(f"{len(ms)} workloads, {min(ms):.1f} to {max(ms):.1f} ms, median spread between processes {statistics.median(r['spread'] for r in rows['plain'].values()):.1f}%. Every result was the recorded one, bit by bit."
          + (f"\ntime of the second build: {statistics.geometric_mean(ratios.values()):.3f}x (geometric mean, less is faster)" if ratios else ""))
    (OUT / "wallclock.json").write_text(json.dumps({"commit": corpus.git(bench.ROOT, "rev-parse", "HEAD"), "flags": bench.FLAGS, "other": {"flags": a.flags, "env": env} if ratios else None, "load": os.getloadavg(),
                                                    "runs": a.runs, "rounds": rounds, "arms": rows}, indent=1) + "\n")


def save(file):
    """All modes in one file. Shape and names of layer 1 are those of baseline.json, so --against reads it."""
    out = {"blind": "Means only for sessions on discovery or optimization: do not read `workloads` or `own_tests`.", **json.loads((OUT / "results.json").read_text())}
    for key, name in (("wallclock", "wallclock"), ("layer2_x86", "x86"), ("layer2_hints", "hints"), ("own_tests", "own_tests")):
        if (OUT / f"{name}.json").exists():
            out[key] = json.loads((OUT / f"{name}.json").read_text())
    file.write_text(json.dumps(out, indent=1) + "\n")


def isolate():
    """No core dumps, neither of this process nor of its children: on this machine they go through a pipe that can block for minutes.
    A limit of 1 is what the kernel reads as `do not even start the pipe`. The provers do the first part again for themselves (census.isolate)."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE
    if resource.getrlimit(resource.RLIMIT_CORE)[1] != 0:  # bench_x86 sets it to 0 when it is imported, and a limit cannot be raised again
        resource.setrlimit(resource.RLIMIT_CORE, (1, 1))


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--budget", type=int, default=20)
    p.add_argument("--min-share", type=float, default=0.1)
    p.add_argument("--runs", type=int, default=11)
    p.add_argument("--rounds", type=int)
    p.add_argument("--against", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument("--flags", default="")
    p.add_argument("--env", action="append", default=[], metavar="K=V")
    p.add_argument("--own-tests", nargs="*", metavar="CRATE")
    for flag in ("--check", "--fetch", "--wallclock", "--x86", "--hints", "--discover-only", "--fresh", "--lock", "--use-scan", "--no-scan", "--per-workload", "--show-hotspots", "--resume"):
        p.add_argument(flag, action="store_true")
    a = p.parse_args(argv)
    isolate()
    if a.fetch:
        corpus.CRATES = CRATES  # nothing of the other splits
        corpus.fetch()
        corpus.CRATES = {**EARLIER, **CRATES}
    if a.check or a.fetch:
        bad = problems()
        print("\n".join(bad) or f"no problems: {len(CRATES)} crates, {len(WORKLOADS)} workloads, {len(locked()) - 1} linked packages")
        return bool(bad)
    if a.save:
        return save(a.save)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.own_tests is not None:
        bad = own_tests(a.own_tests)
    else:
        bad = (wallclock if a.wallclock else x86 if a.x86 else hints if a.hints else coverage)(a)
    changed = [c for c in CRATES if corpus.dirty(c)]
    print("checkouts with changes:", len(changed) or "none")
    return bool(changed or bad)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
