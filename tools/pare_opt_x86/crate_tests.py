#!/usr/bin/env python3
"""The crates' own test suites, compiled by rustc alone and with every proved loop lowered.

    python3 -B tools/pare_opt_x86/crate_tests.py [--lto fat] [crate ...]

Each suite is optimized like a release build. Nothing is chosen by speed here: every loop that the planner proves is
lowered, in the crate, in its dependencies and in the tests themselves. Both runs must pass and fail the same tests.
The sources are copies of the pinned commits. Link-time optimization is off unless asked for, whatever a crate says. With
`--lto fat` each suite is optimized when it is linked, and the kernels go in there.
"""
import argparse
import collections
import concurrent.futures
import ctypes
import functools
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools", ROOT / "tools/pare_bench"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import corpus  # noqa: E402
from pare_opt_x86 import bench_x86, kernels, planner  # noqa: E402

OUT = ROOT / "target/pare-opt-x86-crates"
# name -> (repository, folder of the package inside it, what else cargo should be told)
CRATES = {"hex": ("hex", ".", []), "adler2": ("adler2", ".", []), "num-bigint": ("num-bigint", ".", []), "http": ("http", ".", ["--lib", "--tests"]), "json": ("json-rust", ".", []),
          "pulldown-cmark": ("pulldown-cmark", "pulldown-cmark", ["--lib", "--tests"]), "pulldown-cmark-escape": ("pulldown-cmark", "pulldown-cmark-escape", []), "roxmltree": ("roxmltree", ".", ["--lib", "--tests"]),
          "toml_parser": ("toml", "crates/toml_parser", []), "toml": ("toml", "crates/toml", ["--lib", "--tests"]), "serde_json": ("serde_json", ".", ["--lib", "--tests"]), "url": ("rust-url", "url", ["--lib", "--tests"]),
          "idna": ("rust-url", "idna", ["--lib", "--tests"]), "percent-encoding": ("rust-url", "percent_encoding", []), "ruzstd": ("ruzstd", "ruzstd", ["--lib"]), "seq_io": ("seq_io", ".", ["--lib", "--tests"]),
          "fst": ("fst", ".", ["--lib"]), "semver": ("semver", ".", []), "base32": ("base32", ".", []), "libflate": ("libflate", ".", ["--lib", "--tests"]), "yazi": ("yazi", ".", []),
          "urlencoding": ("urlencoding", ".", [])}
# Two suites want crates that are not on this machine. Changes to the copies: (file, pattern, text instead). The suite
# `tests` of idna, which is the Unicode conformance file, is lost that way.
EDITS = {"hex": [("Cargo.toml", r'faster-hex = .*\n', ""), ("Cargo.toml", r'\[\[bench\]\]\nname = "hex"\nharness = false\n', "")],
         "idna": [("idna/Cargo.toml", r'assert_matches = .*\n', ""), ("idna/Cargo.toml", r'tester = .*\n', ""), ("idna/Cargo.toml", r'\[\[test\]\]\nname = "tests"\nharness = false\n', ""),
                  ("idna/tests/unit.rs", r"use assert_matches::assert_matches;", "macro_rules! assert_matches { ($e:expr, $p:pat) => { assert!(matches!($e, $p)) }; }")]}


def place(crate, lto):
    return OUT / (crate if lto == "off" else f"{crate}-{lto}")


def cargo(crate, arm, lto="off", jobs=1, run=True, **env):
    _, folder, more = CRATES[crate]
    w = place(crate, lto)
    flags = ("" if arm == "plain" else bench_x86.plugins()) + "-C opt-level=3 --cap-lints allow " + bench_x86.FLAVOURS["wall"]
    env = bench_x86.environment(CARGO_TARGET_DIR=str(w / f"target-{arm}"), RUSTFLAGS=flags, CARGO_BUILD_JOBS=str(jobs), CARGO_NET_OFFLINE="true", CARGO_PROFILE_RELEASE_LTO=lto, **env)
    return subprocess.run(["cargo", "test", "--release", "--offline", "--target", bench_x86.rb.TRIPLE, *more, *([] if run else ["--no-run"]), "--no-fail-fast", "--", *(["--test-threads=1"] if run else [])],
                          cwd=w / "src" / folder, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=900)


def outcome(r):
    """{(test, passed?): how often}, and the number of suites"""
    return collections.Counter(re.findall(r"^test (.+?) \.\.\. (ok|FAILED|ignored)", r.stdout, re.M)), len(re.findall(r"^test result:", r.stdout, re.M))


def one(crate, lto="off"):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    w = place(crate, lto)
    shutil.rmtree(w, ignore_errors=True)
    w.mkdir(parents=True)
    bench_x86.rb.export(CRATES[crate][0], w / "src")
    for file, pattern, text in EDITS.get(crate, []):
        f = w / "src" / file
        new, n = re.subn(pattern, text, f.read_text())
        assert n == 1, (file, pattern, n)
        f.write_text(new)
    if crate == "hex":
        shutil.rmtree(w / "src/benches")
    plain = cargo(crate, "plain", lto)
    tests, suites = outcome(plain)
    if not suites:
        return {"crate": crate, "why": "the suite does not build here: " + (re.findall(r"^error.*", plain.stderr, re.M) or [plain.stderr[-200:]])[0][:200]}
    for x in ("contracts", "survey"):
        (w / x).mkdir()
    r = cargo(crate, "survey", lto, run=False, PARE_CONTRACT_OUT=str(w / "contracts"), PARE_X86_SURVEY=str(w / "survey"), **{f"PARE_CONTRACT_{k}": v for k, v in bench_x86.rb.MODES.items()})
    if r.returncode:
        return {"crate": crate, "why": "survey: " + r.stderr[-600:]}
    entries, _, _ = planner.make(w / "contracts", w / "survey", 1)
    kernels.write_plan(w / "plan.json", entries)
    r = cargo(crate, "pare", lto, PARE_X86_PLAN=str(w / "plan.json"), PARE_X86_LOG=str(w / "log.jsonl"))
    log = [json.loads(x) for x in (w / "log.jsonl").read_text().splitlines()] if (w / "log.jsonl").exists() else []
    now, again = outcome(r)
    return {"crate": w.name, "suites": suites, "passed": sum(n for (_, x), n in tests.items() if x == "ok"), "failed_in_both": sorted(t for t, x in tests if x == "FAILED" and (t, x) in now),
            "same": now == tests and suites == again, "different": sorted(map(str, (now - tests) + (tests - now)))[:20],
            "lowered": dict(collections.Counter(x["kind"] for x in log if x["action"] == "lowered")), "skipped": sum(x["action"] == "skipped" for x in log)}


def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("crates", nargs="*", default=list(CRATES))
    a.add_argument("--lto", default="off", choices=("off", "fat"))
    a = a.parse_args(argv)
    bench_x86.plugins()
    planner.proofs.ensure()
    rows = []
    with concurrent.futures.ProcessPoolExecutor(2) as pool:
        for r in pool.map(functools.partial(one, lto=a.lto), a.crates):
            rows.append(r)
            print(f"{r['crate']:18} " + (r["why"] if "why" in r else f"{r['suites']} suites, {r['passed']} tests pass, {'the same with' if r['same'] else 'DIFFERENT with'} {r['lowered']} lowered"
                                         + (f", {len(r['failed_in_both'])} fail in both" if r["failed_in_both"] else "") + ("" if r["same"] else f": {r['different']}")), flush=True)
    old = {r["crate"]: r for r in json.loads((OUT / "results.json").read_text())} if (OUT / "results.json").exists() else {}
    (OUT / "results.json").write_text(json.dumps(list({**old, **{r["crate"]: r for r in rows}}.values()), indent=1))
    print("checkouts with changes:", ", ".join(bench_x86.dirty()) or "none")
    return 0 if all(r.get("same", True) for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
