#!/usr/bin/env python3
"""The crates' own test suites, compiled by rustc alone and with the loops of llvm-plugin/evis/evis_vec_symbolic.cpp.

    python3 -B tools/pare_opt_x86_ext/crate_tests.py [--every] [--workers 2] [crate ...]

Each suite is optimized like a release build. Loops are lowered in the crate, in its dependencies and in the tests themselves: those
that the planner chooses, or with --every each loop that it can prove, whether it pays or not and whatever LLVM would do with it.
The kernel for copies, which is an option, is used here.
Both runs must pass and fail the same tests. The sources are copies of the pinned commits, so no checkout is touched. Link-time
optimization is off: fat LTO skips the place in LLVM's pipeline where the plugin works.
"""
import argparse
import collections
import concurrent.futures
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from pare_opt_x86 import crate_tests as older  # noqa: E402
from pare_opt_x86_ext import bench_ext, kernels, machine, planner  # noqa: E402

OUT = ROOT / "target/pare-opt-x86-ext-crates"
base = bench_ext.base
LIB = ["--lib", "--tests"]
# name -> (repository, folder of the package inside it, what else cargo should be told)
CRATES = {**{n: older.CRATES[n] for n in ("hex", "num-bigint", "http", "json", "pulldown-cmark", "roxmltree", "toml", "serde_json", "url", "idna", "ruzstd", "seq_io", "fst", "base32")},
          "qoi": ("qoi", ".", LIB), "yazi": ("yazi", ".", []), "gif": ("image-gif", ".", LIB), "lz4_flex": ("lz4_flex", ".", LIB), "csv-core": ("rust-csv", "csv-core", []), "xml": ("xml-rs", ".", LIB),
          "sha1_smol": ("sha1_smol", ".", []), "jpeg-decoder": ("jpeg-decoder", ".", LIB), "libbz2-rs-sys": ("libbzip2-rs", "libbz2-rs-sys", LIB), "bio-seq": ("bio-seq", "bio-seq", LIB),
          "libflate": ("libflate", ".", LIB), "bmp": ("bmp", ".", LIB), "hound": ("hound", ".", LIB), "claxon": ("claxon", ".", ["--lib"]), "tinyjson": ("tinyjson", ".", LIB), "nalgebra": ("nalgebra", ".", ["--lib"])}

# What the copies need to build on this machine. qoi: two of its four test files compare with a C library that is not in the checkout.
EDITS = {**older.EDITS, "qoi": [("Cargo.toml", r'libqoi = .*\n', "")]}
WITHOUT = {"hex": ["benches"], "qoi": ["libqoi", "tests/test_gen.rs", "tests/test_ref.rs"]}


def cargo(crate, arm, run=True, **env):
    _, folder, more = CRATES[crate]
    w = OUT / crate
    flags = ("" if arm == "plain" else base.plugins()) + "-C opt-level=3 --cap-lints allow " + base.FLAVOURS["wall"]
    env = base.environment(CARGO_TARGET_DIR=str(w / f"target-{arm}"), RUSTFLAGS=flags, CARGO_BUILD_JOBS="1", CARGO_NET_OFFLINE="true", CARGO_PROFILE_RELEASE_LTO="off", **env)
    return subprocess.run(["cargo", "test", "--release", "--offline", "--target", base.rb.TRIPLE, *more, *([] if run else ["--no-run"]), "--no-fail-fast", "--", *(["--test-threads=1"] if run else [])],
                          cwd=w / "src" / folder, env=env, capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, timeout=1500)


def one(job):
    crate, every = job
    machine.quiet()
    w = OUT / crate
    shutil.rmtree(w, ignore_errors=True)
    w.mkdir(parents=True)
    base.rb.export(CRATES[crate][0], w / "src")
    for file, pattern, text in EDITS.get(crate, []):
        f = w / "src" / file
        new, n = re.subn(pattern, text, f.read_text())
        assert n == 1, (file, pattern, n)
        f.write_text(new)
    for x in WITHOUT.get(crate, []):
        x = w / "src" / x
        shutil.rmtree(x) if x.is_dir() else x.unlink()
    try:
        plain = cargo(crate, "plain")
    except FileNotFoundError as e:
        return {"crate": crate, "why": f"no such folder: {e.filename}"}
    tests, suites = older.outcome(plain)
    if not suites:
        return {"crate": crate, "why": "the suite does not build here: " + (re.findall(r"^error.*", plain.stderr, re.M) or [plain.stderr[-200:]])[0][:200]}
    for x in ("contracts", "survey"):
        (w / x).mkdir()
    r = cargo(crate, "survey", run=False, PARE_CONTRACT_OUT=str(w / "contracts"), EVIS_SURVEY=str(w / "survey"), EVIS_SURVEY_ENGINES="vec", **bench_ext.MODES)
    if r.returncode:
        return {"crate": crate, "why": "survey: " + r.stderr[-600:]}
    entries, _, rows = planner.make(w / "contracts", w / "survey/vec", 1, force="any" if every else None, copies=True)
    kernels.write_evis_plan(w / "plan.json", entries)
    log = w / "log.jsonl"
    r = cargo(crate, "ext", EVIS_PLAN=str(w / "plan.json"), EVIS_LOG=str(log))
    said = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    now, again = older.outcome(r)
    return {"crate": crate, "suites": suites, "passed": sum(n for (_, x), n in tests.items() if x == "ok"), "failed_in_both": sorted(t for t, x in tests if x == "FAILED" and (t, x) in now),
            "same": now == tests and suites == again, "different": sorted(map(str, (now - tests) + (tests - now)))[:20], "every": every, "understood": len(rows),
            "lowered": sum(x["action"] == "lowered" for x in said), "skipped": collections.Counter(x["why"] for x in said if x["action"] == "skipped")}


def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("crates", nargs="*", default=list(CRATES))
    a.add_argument("--every", action="store_true")
    a.add_argument("--workers", type=int, default=2)
    a = a.parse_args(argv)
    base.plugins()
    rows = []
    with concurrent.futures.ProcessPoolExecutor(min(a.workers, 2)) as pool:
        for r in pool.map(one, [(c, a.every) for c in a.crates]):
            rows.append(r)
            print(f"{r['crate']:15} " + (r["why"] if "why" in r else f"{r['suites']} suites, {r['passed']} tests pass, {'the same with' if r['same'] else 'DIFFERENT with'} {r['lowered']} of {r['understood']} loops lowered"
                                         + (f", {len(r['failed_in_both'])} fail in both" if r["failed_in_both"] else "") + (f", skipped {dict(r['skipped'])}" if r["skipped"] else "") + ("" if r["same"] else f": {r['different']}")), flush=True)
            path = OUT / ("results_every.json" if a.every else "results.json")
            old = {x["crate"]: x for x in json.loads(path.read_text())} if path.exists() else {}
            path.write_text(json.dumps(list({**old, r["crate"]: r}.values()), indent=1))
    print("checkouts with changes:", ", ".join(base.dirty()) or "none")
    return 0 if all(r.get("same", True) for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
