#!/usr/bin/env python3
"""Run the plugin built with AddressSanitizer and UndefinedBehaviorSanitizer over a bitcode corpus.

    python3 -B llvm-plugin/sanitize.py [Train crate ...]

rustc cannot host a sanitized plugin, so the corpus goes through the `opt` that was built with rustc's
own libLLVM. The inputs are the test sources (loop-free code, nested loops, bulk memory, vectors,
non-affine addresses), the hand-written IR of the tests, and whole crates with their dependencies. Each
is optimized by `opt` at O1, O2 and O3, the test sources also as compiled for size, with the plugin at
the same places in the pipeline as in rustc. The runs whose name ends in `-calls` describe calls too
(PARE_CONTRACT_CALLS=1): helpers taken in, calls as one step, recursion, replaceable definitions, unwinding,
fast paths, deep call graphs, and the full LTO pipeline, where functions change between two visits.
libLLVM itself is not instrumented: an error inside it is not seen unless the plugin causes it. It also
brings its own `operator new`, so the check that new and delete belong together has to stay off, and
so does the one for the unused part of containers that libLLVM filled.
"""
import collections
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import test_pare_contract as t  # noqa: E402
from pare_contract import census, schema  # noqa: E402

OUT = ROOT / "target/pare-sanitize"
CRATES = ["yazi", "pulldown-cmark", "num-bigint", "roxmltree", "image-webp"]
BASE = ["-Cno-prepopulate-passes", "--emit=llvm-bc"]


def main(crates):
    for d in ("in", "out", "src", "cargo"):  # the instrumented plugin is kept, it takes half a minute to build
        shutil.rmtree(OUT / d, ignore_errors=True)
    (OUT / "in").mkdir(parents=True)
    dev = t.headers()
    env = {**os.environ, "CXX": str(OUT / "cxx")}
    (OUT / "cxx").write_text('#!/bin/sh\nexec g++ "$@" -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize=vptr -fno-sanitize-recover=undefined\n')
    (OUT / "cxx").chmod(0o755)
    so = subprocess.run(["bash", ROOT / "llvm-plugin/build.sh", OUT / "plugin"], env=env, capture_output=True, text=True, check=True).stdout.strip()
    runtime = subprocess.run(["g++", "-print-file-name=libasan.so"], capture_output=True, text=True, check=True).stdout.strip()

    sources = {"corpus": t.corpus(), "red": t.HEAD + t.RED_RS, "straight": t.HEAD + t.STRAIGHT_RS, "beyond": t.HEAD + t.BEYOND_RS, "hacks": t.HEAD + t.HACK_RS,
               "calls": t.HEAD + t.CALLS_RS, "helpers": t.HEAD + t.random_calls(11, 60)}
    for name, text in sources.items():
        (OUT / "in" / f"{name}.rs").write_text(text)
        for level in "3s":
            t.run(t.RUST + BASE + [f"-Copt-level={level}", OUT / "in" / f"{name}.rs", "-o", OUT / "in" / f"{name}-{level}.bc"])
    handmade = {"red_ir": t.red_ir(), "beyond_ir": t.beyond_ir(), "impostor_ir": t.impostor_ir(), "callees_ir": t.callees_ir(), "invoke_ir": t.INVOKE_IR, "graph_ir": t.graph_ir(400)}
    for name, text in handmade.items():
        (OUT / "in" / f"{name}.ll").write_text(text)
    for crate in crates:  # optimized once by rustc, so that vector code and unrolled loops go in too
        flags = {**{k: v for k, v in os.environ.items() if not k.startswith("PARE_")}, "CARGO_TARGET_DIR": str(OUT / "cargo" / crate), "CARGO_INCREMENTAL": "0",
                 "RUSTFLAGS": "--emit=llvm-bc -Ctarget-cpu=x86-64-v3"}
        src = census.export(crate, OUT / "src")
        subprocess.run(["cargo", "build", "--release", "--offline", "--target", census.TRIPLE], cwd=src, env=flags, capture_output=True, check=True)
        found = list((OUT / "cargo" / crate / census.TRIPLE).rglob("*.bc"))
        if not found:
            raise SystemExit(f"{crate}: no bitcode")
        for bc in found:
            shutil.copy(bc, OUT / "in" / f"{crate}--{bc.name}")
    inputs = sorted((OUT / "in").glob("*.bc"))
    jobs = [(f, p, False) for f in inputs for p in ("default<O1>", "default<O2>", "default<O3>") if not f.stem.endswith("-s") or p == "default<O2>"]
    jobs += [(f, p, True) for f in inputs for p in ("default<O2>", "lto<O3>")]
    jobs += [(OUT / "in" / f"{n}.ll", p, calls) for n in handmade for p, calls in (("pare-contract", False), ("default<O2>", False), ("pare-contract", True), ("pare-contract-module", True), ("default<O2>", True), ("lto<O2>", True))]

    def one(job):
        path, passes, calls = job
        out = OUT / "out" / f"{path.stem}-{''.join(x for x in passes if x.isalnum())}{'-calls' if calls else ''}"
        out.mkdir(parents=True)
        e = {**os.environ, "LD_PRELOAD": runtime, "LD_LIBRARY_PATH": str(dev / "lib"), "PARE_CONTRACT_OUT": str(out), "PARE_CONTRACT_FUNCTION": "1", "PARE_CONTRACT_LOCS": "1",
             "ASAN_OPTIONS": "detect_leaks=1:alloc_dealloc_mismatch=0:detect_container_overflow=0:check_initialization_order=1:detect_stack_use_after_return=1", "UBSAN_OPTIONS": "print_stacktrace=1"}
        if calls:
            e.update(PARE_CONTRACT_CALLS="1", PARE_CONTRACT_ACYCLIC="400")
        r = subprocess.run([dev / "bin/opt", f"-load-pass-plugin={so}", f"-passes={passes}", "-disable-output", path], env=e, capture_output=True, text=True)
        leaks = [b for b in r.stderr.split("\n\n") if "leak of" in b and "pare_contract.cpp" in b]
        errors = [x for x in r.stderr.splitlines() if "runtime error:" in x or "ERROR: AddressSanitizer" in x]
        real = errors + leaks or r.returncode and "LeakSanitizer" not in r.stderr
        n = collections.Counter()
        for c in schema.load(out).contracts if not errors else ():
            n["contracts"] += 1
            n["complete"] += schema.full(c)
            n["loop-free"] += c["kind"] == "acyclic_function"
            n["whole functions with loops"] += c["kind"] == "function"
            n["fast paths"] += schema.guarded(c)
            n["inlined calls"] += len(c["metadata"].get("inlined_calls", ()))
            for why in ("recursive_call", "external_call", "indirect_call", "incomplete_callee"):
                n["declined, " + why] += any(u["reason"] == why for u in c["unaccounted"])
            for e in c.get("effects", ()):
                n["nested calls"] += e["kind"] == "loop_call"
                n["function calls"] += e["kind"] == "fn_call"
                n["bulk memory"] += e["kind"] in schema.BULK or e["kind"] in ("mem_compare", "mem_find")
            n["declined for vectors"] += any(u["reason"] == "vector_op" for u in c["unaccounted"])
        return path.name + (" with calls" if calls else ""), passes, real, r.stderr[-1500:] if real else "", n

    total = collections.Counter()
    bad = 0
    with ThreadPoolExecutor(6) as pool:
        for name, passes, real, text, n in pool.map(one, jobs):
            total.update(n)
            if real:
                bad += 1
                print(f"FAIL {name} {passes}\n{text}")
    print(f"{len(jobs)} runs of opt, {bad} with a sanitizer error;", dict(total))
    return bad


if __name__ == "__main__":
    sys.exit(bool(main(sys.argv[1:] or CRATES)))
