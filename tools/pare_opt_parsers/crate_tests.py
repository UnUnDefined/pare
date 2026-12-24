#!/usr/bin/env python3
"""The crates' own test suites, compiled by rustc alone and with every proved parser loop lowered.

    python3 -B tools/pare_opt_parsers/crate_tests.py [crate ...]

As `pare_opt_x86/crate_tests.py`, whose list of crates and way of counting this uses. Nothing is chosen by speed: every loop
that the planners prove is lowered, in the crate, in its dependencies and in the tests. Both runs must agree on every test.
"""
import argparse
import collections
import ctypes
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools", ROOT / "tools/pare_bench"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from pare_opt_parsers import bench, kernels, plan  # noqa: E402
from pare_opt_x86 import bench_x86 as bx, crate_tests as other  # noqa: E402

OUT = ROOT / "target/pare-parsers-crates"
CRATES = {**{n: other.CRATES[n] for n in ("json", "roxmltree", "pulldown-cmark", "pulldown-cmark-escape", "toml_parser", "toml", "serde_json", "seq_io", "http", "url", "urlencoding")},
          "csv-core": ("rust-csv", "csv-core", []), "csv": ("rust-csv", ".", ["--lib", "--tests"]), "xml": ("xml-rs", ".", ["--lib", "--tests"])}

DEBUG = {"csv"}  # its tests run the example programs and look for them in a folder with the name "debug": the other profile, with the same flags
ZIPPED = {"xml": "tests/xmlts20130923.zip"}  # its tests call `unzip`, which this machine does not have


def cargo(crate, arm, run=True, **env):
    _, folder, more = CRATES[crate]
    w = OUT / crate
    plugins = "" if arm == "plain" else "".join(f"-Zllvm-plugins={p} " for p in (bench.rb.plugin(), kernels.plugin()))
    env = bx.environment(CARGO_TARGET_DIR=str(w / f"target-{arm}"), RUSTFLAGS=plugins + "-C opt-level=3 --cap-lints allow " + bx.FLAVOURS["wall"], CARGO_BUILD_JOBS="1", CARGO_NET_OFFLINE="true", CARGO_PROFILE_RELEASE_LTO="off", **env)
    if crate in DEBUG:
        env |= {f"CARGO_PROFILE_DEV_{k}": v for k, v in (("OPT_LEVEL", "3"), ("DEBUG", "0"), ("DEBUG_ASSERTIONS", "false"), ("OVERFLOW_CHECKS", "false"))}
        subprocess.run(["cargo", "build", "--offline", "--target", bench.rb.TRIPLE, "--examples"], cwd=w / "src" / folder, env=env, capture_output=True, stdin=subprocess.DEVNULL, timeout=1500, check=True)
    return subprocess.run(["cargo", "test", *([] if crate in DEBUG else ["--release"]), "--offline", "--target", bench.rb.TRIPLE, *more, *([] if run else ["--no-run"]), "--no-fail-fast", "--", *(["--test-threads=1"] if run else [])],
                          cwd=w / "src" / folder, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=1500)


def one(crate):
    w = OUT / crate
    shutil.rmtree(w, ignore_errors=True)
    w.mkdir(parents=True)
    bench.rb.export(CRATES[crate][0], w / "src")
    if crate in ZIPPED:
        z = w / "src" / CRATES[crate][1] / ZIPPED[crate]
        zipfile.ZipFile(z).extractall(z.parent)
    plain = cargo(crate, "plain")
    tests, suites = other.outcome(plain)
    if not suites:
        return {"crate": crate, "why": "the suite does not build here: " + (re.findall(r"^error.*", plain.stderr, re.M) or [plain.stderr[-200:]])[0][:200]}
    for x in ("contracts", "survey"):
        (w / x).mkdir()
    r = cargo(crate, "survey", run=False, PARE_CONTRACT_OUT=str(w / "contracts"), PARE_PARSERS_SURVEY=str(w / "survey"), **{f"PARE_CONTRACT_{k}": v for k, v in bench.rb.MODES.items()})
    if r.returncode:
        return {"crate": crate, "why": "survey: " + r.stderr[-600:]}
    entries, _, _ = plan.make(w / "contracts", w / "survey")
    kernels.write_plan(w / "plan.json", entries)
    r = cargo(crate, "pare", PARE_PARSERS_PLAN=str(w / "plan.json"), PARE_PARSERS_LOG=str(w / "log.jsonl"))
    log = [json.loads(x) for x in (w / "log.jsonl").read_text().splitlines()] if (w / "log.jsonl").exists() else []
    now, again = other.outcome(r)
    return {"crate": crate, "suites": suites, "passed": sum(n for (_, x), n in tests.items() if x == "ok"), "failed_in_both": sorted(t for t, x in tests if x == "FAILED" and (t, x) in now),
            "same": now == tests and suites == again, "different": sorted(map(str, (now - tests) + (tests - now)))[:20],
            "lowered": dict(collections.Counter(x["kind"] for x in log if x["action"] == "lowered")), "skipped": dict(collections.Counter(x["why"][:80] for x in log if x["action"] == "skipped"))}


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("crates", nargs="*", default=list(CRATES))
    a = a.parse_args(argv)
    results = OUT / "results.json"
    good = True
    for c in a.crates:
        r = one(c)
        good &= r.get("same", True)
        old = json.loads(results.read_text()) if results.exists() else {}
        results.write_text(json.dumps({**old, c: r}, indent=1))
        print(f"{c:22} " + (r["why"] if "why" in r else f"{r['suites']} suites, {r['passed']} tests pass, {'the same with' if r['same'] else 'DIFFERENT with'} {r['lowered']} lowered, skipped {r['skipped']}"
                            + (f", {len(r['failed_in_both'])} fail in both" if r["failed_in_both"] else "") + ("" if r["same"] else f": {r['different']}")), flush=True)
    print("checkouts with changes:", ", ".join(bx.dirty()) or "none")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
