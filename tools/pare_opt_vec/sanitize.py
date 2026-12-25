#!/usr/bin/env python3
"""The safe prefixes (build.py says from which plugin) under AddressSanitizer and UndefinedBehaviorSanitizer.

    python3 -B tools/pare_opt_vec/sanitize.py [Train crate ...]

rustc cannot host a sanitized plugin, so bitcode goes through the `opt` that belongs to rustc's own libLLVM: that of micro.rs and of whole
crates, as rustc hands it to LLVM. Each file goes through the plugin in every arm, with broken IR, and with chunks of one turn. libLLVM
itself is not instrumented, and its own `operator new` keeps the check that new and delete belong together switched off.
The code that comes out is another matter: tools/test_pare_opt_vec.py runs it under AddressSanitizer.
"""
import collections
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pare_opt_vec import bench_vec as bench, build  # noqa: E402
import corpus  # noqa: E402
import runtime_bench as rb  # noqa: E402

OUT = build.OUT / "sanitize"
CRATES = ["nom", "tiny-skia", "roxmltree", "json-rust"]  # the first two have loops that qualify
ARMS = {**build.ARMS, "fault": {"PARE_VEC": "1", "PARE_VEC_FAULT": "1"}, "one turn": {"PARE_VEC": "1", "PARE_VEC_SCALAR": "1", "PARE_VEC_MIN": "1"}}
LIMITS = "detect_leaks=1:alloc_dealloc_mismatch=0:detect_container_overflow=0:check_initialization_order=1:detect_stack_use_after_return=1"


def sanitized():
    """(plugin, runtime library)"""
    OUT.mkdir(parents=True, exist_ok=True)
    runtime = subprocess.run(["g++", "-print-file-name=libasan.so"], capture_output=True, text=True, check=True).stdout.strip()
    if build.libevis():  # it has a build of that kind of its own
        r = subprocess.run(["bash", build.EVIS, OUT / "plugin"], env={**os.environ, "SANITIZE": "1"}, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("the plugin does not build\n" + r.stderr[-3000:])
        return r.stdout.strip(), runtime
    cxx = OUT / "cxx"
    cxx.write_text('#!/bin/sh\nexec g++ "$@" -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize=vptr -fno-sanitize-recover=undefined\n')
    cxx.chmod(0o755)
    so = subprocess.run(["bash", build.LEGACY, OUT / "plugin"], env={**os.environ, "CXX": str(cxx)}, capture_output=True, text=True, check=True).stdout.strip()
    return so, runtime


def bitcode(crates):
    d = build.fresh(OUT / "in")
    subprocess.run(["rustc", "--edition=2021", *build.FLAGS, "-Ccodegen-units=1", "-Cno-prepopulate-passes", "--emit=llvm-bc", Path(__file__).parent / "micro.rs", "-o", d / "micro.bc"], check=True, env=build.environment("native"))
    for crate in crates:
        if corpus.CRATES[crate]["split"] != "train":
            raise SystemExit(f"{crate} is not a Train crate")
        base = build.fresh(OUT / "src" / crate)
        rb.export(crate, base / "src")
        env = build.environment("native", CARGO_TARGET_DIR=str(base / "target"), RUSTFLAGS="--emit=llvm-bc -Cno-prepopulate-passes -Ctarget-cpu=x86-64-v3 -Ccodegen-units=1 --cap-lints allow")
        for path in [p["path"] for p in corpus.CRATES[crate].get("packages", ())] or ["."]:
            r = subprocess.run(["cargo", "build", "--release", "--offline", "--lib", "-j1", "--target", rb.TRIPLE], cwd=base / "src" / path, env=env, capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f"{crate}: {r.stderr[-1500:]}")
        for bc in (base / "target" / rb.TRIPLE).rglob("*.bc"):
            shutil.copy(bc, d / f"{crate}--{bc.name}")
    return sorted(d.glob("*.bc"))


def main(crates):
    build.isolate()
    so, runtime = sanitized()
    dev = Path(subprocess.run(["bash", build.ROOT / "llvm-plugin/fetch_headers.sh"], capture_output=True, text=True, check=True).stdout.strip())
    total, bad = collections.Counter(), []
    for f in bitcode(crates):
        for arm, variables in ARMS.items():
            log = OUT / "log.jsonl"
            log.unlink(missing_ok=True)
            env = {**build.environment("native"), **variables, ("PARE_VEC_SURVEY" if arm == "survey" else "PARE_VEC_LOG"): str(log),
                   "LD_PRELOAD": runtime, "LD_LIBRARY_PATH": str(dev / "lib"), "UBSAN_OPTIONS": "print_stacktrace=1", "ASAN_OPTIONS": LIMITS}
            r = subprocess.run([dev / "bin/opt", f"-load-pass-plugin={so}", "-passes=default<O3>", "-verify-each=0", "-disable-output", f], env=env, capture_output=True, text=True)
            wrong = any("runtime error:" in x or "ERROR: AddressSanitizer" in x for x in r.stderr.splitlines()) or any("leak of" in b and any(s in b for s in build.SOURCES) for b in r.stderr.split("\n\n"))
            if wrong or (r.returncode and "LeakSanitizer" not in r.stderr):
                bad.append(f"{f.name}, {arm}: {r.stderr[:3000]}")
            rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
            total["runs of opt"] += 1
            total["loops tried"] += len(rows)
            total[f"changed: {arm}"] += sum(r["applied"] for r in rows)
    print(f"{len(bad)} with a sanitizer error or a crash;", dict(total))
    print(*(f"FAIL {b}" for b in bad), sep="\n")
    return bad


if __name__ == "__main__":
    sys.exit(bool(main(sys.argv[1:] or CRATES)))
