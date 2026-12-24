#!/usr/bin/env python3
"""llvm-plugin/pare_hints.cpp under AddressSanitizer and UndefinedBehaviorSanitizer.

    python3 -B tools/pare_opt_hints/sanitize.py [--seed N] [Train crate ... | none]

Like llvm-plugin/sanitize.py: rustc cannot host a sanitized plugin, so bitcode goes through the `opt` that belongs to rustc's own
libLLVM. The bitcode is that of the test sources and of whole crates. Every file is recorded by the sanitized plugin, planned, and
compiled in all arms. Then come manifests that nobody would write: numbers, words and whole entries changed at random, with a right
checksum, so that they get past the first door. They may do anything to the code but break the compiler. All of it goes through the
pipeline of a link with fat LTO as well, where the pass meets one function at a time. Runs with other crates may go side by side.
libLLVM itself is not instrumented, and its own `operator new` keeps the check that new and delete belong together switched off.
"""
import argparse
import collections
import copy
import json
import os
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import test_pare_opt_hints as t  # noqa: E402
import test_pare_opt_hints_antislp as lanes  # noqa: E402
from pare_contract import census, verify  # noqa: E402
from pare_opt_hints import build, planner  # noqa: E402

OUT = ROOT / "target/pare-opt-hints/sanitize"
CRATES = ["yazi", "roxmltree", "qoi"]
ARMS = ("idle", "placebo", "facts", "hints", "assume", "bare", "force", "early", "trace", "fault", "antislp", "words")
PIPELINES = {"": "default<O3>", "-link": "lto<O3>"}
MUTANTS = 90
WORKERS = int(os.environ.get("PARE_WORKERS", 2))  # never more: this machine makes mistakes under load


def sanitized():
    """(plugin, runtime library)"""
    OUT.mkdir(parents=True, exist_ok=True)
    cxx = OUT / "cxx"
    cxx.write_text('#!/bin/sh\nexec g++ "$@" -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize=vptr -fno-sanitize-recover=undefined\n')
    cxx.chmod(0o755)
    so = subprocess.run(["bash", ROOT / "llvm-plugin/build_hints.sh", OUT / "plugin"], env={**os.environ, "CXX": str(cxx)}, capture_output=True, text=True, check=True).stdout.strip()
    return so, subprocess.run(["g++", "-print-file-name=libasan.so"], capture_output=True, text=True, check=True).stdout.strip()


def opt(bitcode, arm, work, manifest, so, runtime, dev, pipeline, more=None):
    """What went wrong, or an empty string, and the lines the pass wrote."""
    env = build.environment("hints" if arm == "fault" else arm, work, manifest)
    env.update({"LD_PRELOAD": runtime, "LD_LIBRARY_PATH": str(dev / "lib"), "UBSAN_OPTIONS": "print_stacktrace=1",
                "ASAN_OPTIONS": "detect_leaks=1:alloc_dealloc_mismatch=0:detect_container_overflow=0:check_initialization_order=1:detect_stack_use_after_return=1"},
               **({"PARE_HINTS_FAULT": "1"} if arm == "fault" else {}), **(more or {}))
    loads = [f"-load-pass-plugin={p}" for p in ([build.plugins()[0]] if arm == "record" else []) + [so]]
    r = subprocess.run([dev / "bin/opt", *loads, f"-passes={pipeline}", "-verify-each=0", "-disable-output", bitcode], env=env, capture_output=True, text=True)
    errors = any("runtime error:" in x or "ERROR: AddressSanitizer" in x for x in r.stderr.splitlines())
    leaks = any("leak of" in b and "pare_hints.cpp" in b for b in r.stderr.split("\n\n"))
    lines = [json.loads(x) for x in (work / "stats.jsonl").read_text().splitlines()] if (work / "stats.jsonl").exists() else []
    said = work / "antislp.jsonl"
    lines += [json.loads(x) for x in said.read_text().splitlines()] if said.exists() else []
    return r.stderr[:3000] if errors or leaks or r.returncode and "LeakSanitizer" not in r.stderr else "", lines


def mutant(manifest, rng):
    """One to five changes anywhere in the functions."""
    m = copy.deepcopy(manifest)
    for _ in range(rng.randint(1, 5)):
        f = rng.choice(m["functions"])
        h = rng.choice(f["hints"])
        what = rng.randrange(12)
        if what < 3:
            h[rng.choice(("block", "to", "at"))] = rng.choice((rng.randrange(f["blocks"]), -1, f["blocks"], 2 ** 31, 2 ** 63, 0))
        elif what == 3:
            h["kind"], h["value"], h["at"], h["to"] = rng.choice(("edge", "bit", "table")), rng.random() < 0.5, rng.randrange(12), rng.randrange(f["blocks"])
        elif what == 4:
            h["loop"] = {"header": rng.randrange(f["blocks"]), "depth": rng.randrange(4)}
        elif what == 5:
            f["hints"] += copy.deepcopy(rng.sample(f["hints"], 1)) * rng.randrange(1, 4)
        elif what == 6:
            (h if rng.random() < 0.8 else f).pop(rng.choice(list(h if rng.random() < 0.5 else f)), None)
            if "hints" not in f or not f["hints"]:
                f["hints"] = [h]
            f.setdefault("blocks", 5)
        elif what == 7 and h.get("guard"):  # another test in front of the copy of a loop
            o = rng.choice(h["guard"])
            o[rng.choice(("op", "w", "v", "a", "at", "block"))] = rng.choice((0, 1, 7, 64, -1, "0", "18446744073709551615", [0, 0], [len(h["guard"]), 0], "arg", "value", "const", "sub", "udiv", "lshr", "ite", "ult"))
        elif what == 8 and h.get("ways"):
            w = rng.choice(h["ways"])
            w[rng.choice(("block", "to"))] = rng.randrange(f["blocks"])
            h["ways"] += copy.deepcopy(h["ways"][:rng.randrange(2)])
        elif what == 11 and h.get("guard"):  # another part of the test comes first
            h["first"] = rng.choice((*range(len(h["guard"])), -1, len(h["guard"]), 2 ** 31, 2 ** 63, "0", None, 0.5))
        elif what == 9 and h.get("values"):
            h["values"] = rng.choice((h["values"][::-1], h["values"][:-1], ["1"] * 256, [str(rng.getrandbits(8)) for _ in h["values"]], []))
            h["of"][rng.choice(("block", "at", "w"))] = rng.choice((0, 1, 2, 5, 8, 10 ** 6))
        else:
            m["functions"].append(copy.deepcopy(f))
    return m


def reaches(manifest, records, rng):
    """Hints with right fingerprints and descriptions, but on branches that nobody proved anything about."""
    out = copy.deepcopy(manifest)
    out["functions"] = []
    for (module, function), r in rng.sample(sorted(records.items()), min(200, len(records))):
        hints, conditions = [], [(b, at) for b, x in enumerate(r["blocks"]) for at, _ in x["bits"]]
        for b, x in enumerate(r["blocks"]):
            if "tests" in x and rng.random() < 0.3:
                hints.append({"id": f"e{b}", "kind": "edge", "block": b, "to": rng.choice(x["to"]), "tests": x["tests"], "requires": []})
            hints += [{"id": f"b{b}.{at}", "kind": "bit", "block": b, "at": at, "value": rng.random() < 0.5, "tests": says, "requires": []} for at, says in x["bits"] if rng.random() < 0.2]
            for at, op in enumerate(x["ops"]):  # any merge, as a table over any condition of the function. Its width is not known here, so all are tried
                if op == "phi" and conditions and rng.random() < 0.5:
                    of = rng.choice(conditions)
                    hints += [{"id": f"t{b}.{at}.{w}", "kind": "table", "block": b, "at": at, "tests": f"phi i{w}", "w": w, "of": {"op": "value", "w": 1, "block": of[0], "at": of[1]},
                               "values": [str(rng.getrandbits(min(w, 63))) for _ in range(2)], "requires": []} for w in (1, 8, 32, 64)]
        for loop in r["loops"]:  # a second copy of any loop, without any of its ways out, behind a test on an argument
            ways = [{"block": b, "to": to, "tests": r["blocks"][b]["tests"]} for b in loop["blocks"] if "tests" in r["blocks"][b] for to in set(r["blocks"][b]["to"]) - set(loop["blocks"]) if rng.random() < 0.7]
            if ways and rng.random() < 0.6:
                guard = [{"op": "arg", "w": 64, "at": 0}, {"op": "const", "w": 64, "v": "99"}, {"op": "ult", "w": 1, "a": [0, 1]}] if rng.random() < 0.5 else [{"op": "const", "w": 1, "v": "1"}]
                early = {"first": rng.randrange(len(guard))} if rng.random() < 0.5 else {}
                if early and guard[early["first"]]["w"] != 1:
                    early = {"first": len(guard) - 1}
                hints.append({**early, "id": f"v{loop['header']}", "kind": "version", "block": loop["header"], "loop": {"header": loop["header"], "depth": loop["depth"]}, "tests": f"loop of {len(loop['blocks'])}",
                              "ways": ways, "guard": guard, "requires": ["guard"]})
        if hints:
            out["functions"].append({"module": module, "function": function, "fingerprint": r["fingerprint"], "blocks": len(r["blocks"]), "hints": hints})
    return out


def main(crates, seed=7):
    global OUT
    build.isolate()
    so, runtime = sanitized()
    OUT /= "+".join(crates) or "tests"
    OUT.mkdir(exist_ok=True)
    dev = Path(subprocess.run(["bash", ROOT / "llvm-plugin/fetch_headers.sh"], capture_output=True, text=True, check=True).stdout.strip())
    for d in ("in", "work", "src", "cargo"):
        shutil.rmtree(OUT / d, ignore_errors=True)
    (OUT / "in").mkdir()
    for name, source in (("tests", t.SOURCE), ("lanes", lanes.SOURCE)) if not crates else ():
        (OUT / f"in/{name}.rs").write_text(source)
        subprocess.run(["rustc", "--edition=2021", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ccodegen-units=1", "-Cno-prepopulate-passes", "--emit=llvm-bc", OUT / f"in/{name}.rs", "-o", OUT / f"in/{name}.bc"], check=True, env=build.clean())
    for crate in crates:
        src = census.export(crate, OUT / "src")
        env = {**build.clean(), "CARGO_TARGET_DIR": str(OUT / "cargo" / crate), "CARGO_INCREMENTAL": "0", "RUSTFLAGS": "--emit=llvm-bc -Ctarget-cpu=x86-64-v3 -Ccodegen-units=1"}
        subprocess.run(["cargo", "build", "--release", "--offline", f"-j{WORKERS}", "--target", census.TRIPLE], cwd=src, env=env, capture_output=True, check=True)
        for bc in (OUT / "cargo" / crate / census.TRIPLE).rglob("*.bc"):
            shutil.copy(bc, OUT / "in" / f"{crate}--{bc.name}")
    inputs, total, bad = [(f, p) for f in sorted((OUT / "in").glob("*.bc")) for p in PIPELINES], collections.Counter(), []

    def one(job):
        (bitcode, p), arm, manifest, tag = job
        return job, opt(bitcode, arm, OUT / "work" / (bitcode.stem + p) / tag, manifest, so, runtime, dev, PIPELINES[p])

    def through(jobs):
        with ThreadPoolExecutor(WORKERS) as pool:
            for ((bitcode, p), arm, _, tag), (wrong, lines) in pool.map(one, jobs):
                total["runs of opt"] += 1
                if wrong:
                    bad.append(f"{bitcode.name} {PIPELINES[p]} {tag}\n{wrong}")
                for r in lines:
                    if "applied" not in r:
                        total[f"{PIPELINES[p]}: functions {'without SLP' if r['what'] == 'without SLP' else 'tried and left alone'}"] += 1
                        continue
                    total[f"{arm if tag == arm else 'changed manifests'}: applied"] += r["applied"]
                    if tag != arm:
                        total.update(f"changed manifests: {i[0]} applied" for i, fate in r["hints"] if fate == "applied" and i[0] in "ebtv")
                    total[f"{arm if tag == arm else 'changed manifests'}: skipped"] += sum(r["skipped"].values())

    through([(x, "record", None, "record") for x in inputs])
    jobs, rng = [], random.Random(seed)
    verify.TIMEOUT_MS = 4000
    for x in inputs:
        f, base = x[0], OUT / "work" / (x[0].stem + x[1])
        records = planner.read_records(base / "record/record")
        m = planner.plan(base / "record/contracts", base / "record/record", WORKERS, budget=6, with_tables=True, everywhere=True)
        total["functions recorded"] += len(records)
        total["hints"] += m["summary"]["hints"]
        path = base / "hints.json"
        path.write_text(planner.seal(m))
        jobs += [(x, arm, path, arm) for arm in ARMS]
        odd = [reaches(m, records, rng) for _ in range(4)] + ([mutant(m, rng) for _ in range(MUTANTS if f.stem == "tests" else 6)] if m["functions"] else [])
        for i, o in enumerate(odd):
            p = base / f"odd{i}.json"
            p.write_text(planner.seal(o))
            jobs.append((x, rng.choice(("hints", "assume", "bare", "force", "early", "trace")), p, f"odd{i}"))
    through(jobs)
    print(f"{len(bad)} with a sanitizer error or a crash;", dict(total))
    print(*(f"FAIL {b}" for b in bad), sep="\n")
    return bad


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--seed", type=int, default=7)  # of the changes to the manifests
    args.add_argument("crates", nargs="*", default=CRATES)
    a = args.parse_args()
    sys.exit(bool(main([c for c in a.crates if c != "none"], a.seed)))
