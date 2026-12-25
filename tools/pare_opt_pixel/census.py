#!/usr/bin/env python3
"""Which loops of real crates are clamped fixed-point loops? Builds libraries with the survey of the plugin. Changes nothing.

    python3 -B tools/pare_opt_pixel/census.py [crate ...]

Only crates of Train and Val-1, from copies of the pinned commits. A loop counts if it is innermost and writes 8, 16, 32 or
64-bit integers to memory. What is not generic is all that a library build compiles, so generic code that nobody calls is missing.
"""
import collections
import ctypes
import fcntl
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from pare_opt_pixel import bench, planner  # noqa: E402
from pare_x86_core import cache  # noqa: E402

OUT = bench.OUT / "census"
MEDIA = "jpeg-decoder image-webp image-gif qoi bmp hound claxon exrs tiny-skia fdeflate".split()


def survey(crate):
    """(rows of the crate itself, why it did not build)"""
    entry = bench.corpus.CRATES.get(crate)
    if entry is None or entry["split"] not in ("train", "val"):
        raise SystemExit(f"{crate} is not in Train or Val-1")
    w = OUT / crate
    file = w / "survey.jsonl"
    shutil.rmtree(w, ignore_errors=True)
    bench.rb.export(crate, w / "src")
    options = (entry.get("packages") or [{}])[0].get("options", {})
    flags = (["--no-default-features"] if options.get("default-features") is False else []) + (["--features", ",".join(options["features"])] if options.get("features") else [])
    env = bench.environment(CARGO_TARGET_DIR=str(w / "target"), RUSTFLAGS=f"-Zllvm-plugins={planner.plugin()} -Copt-level=3 -Cdebuginfo=1 -Ctarget-cpu=x86-64-v3 --cap-lints allow", CARGO_PROFILE_RELEASE_LTO="off", PARE_PIXEL_SURVEY=str(file))
    r = subprocess.run(["cargo", "build", "--release", "--lib", "--offline", "-j1", *flags], cwd=w / "src", env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode:
        return [], next((x for x in r.stderr.splitlines() if x.startswith("error")), r.stderr[-200:])
    rows = planner.read(file)
    own = [x for x in rows if x["module"].split(".")[0].rsplit("-", 1)[0].replace("-", "_") in (crate.replace("-", "_"), "gif", "exr", "tiny_skia", "tiny_skia_path", "image_webp")]
    return own or rows, None


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    out = {}
    for crate in argv or MEDIA:
        rows, why = survey(crate)
        shutil.rmtree(OUT / crate / "target", ignore_errors=True)
        formulas = collections.Counter(r["formula"] for r in rows if r["formula"])
        kernels = {f: planner.kernel(f)[1] for f in formulas}
        out[crate] = {"failed": why, "loops": len(rows), "with a formula": sum(formulas.values()), "nothing to round": sum(n for f, n in formulas.items() if kernels[f] == planner.PLAIN),
                      "with a kernel": [{"formula": f, "where": sorted({r.get("line", r["function"]) for r in rows if r["formula"] == f})} for f in formulas if kernels[f] is None],
                      "other": {f: k for f, k in kernels.items() if k not in (None, planner.PLAIN)},
                      "why none": collections.Counter(r["why"] for r in rows if not r["formula"]).most_common(6)}
        x = out[crate]
        print(f"{crate:14} " + (why or f"{x['loops']} loops, {x['with a formula']} with a formula, {x['nothing to round']} of these round and clamp nothing, {len(x['with a kernel'])} kernels"), flush=True)
        for k in x["with a kernel"]:
            print("    ", ", ".join(k["where"]), "\n         ", k["formula"])
        for f, k in x["other"].items():
            print("     no kernel:", k, "\n         ", f)
        print("     left:", x["why none"])
    # Lock a stable sibling because publish replaces the JSON file atomically.
    path = OUT / "census.json"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = json.loads(path.read_text()) if path.exists() else {}
        cache.publish(path, json.dumps({**old, **out}, indent=1).encode())


if __name__ == "__main__":
    main(sys.argv[1:])
