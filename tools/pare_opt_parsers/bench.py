#!/usr/bin/env python3
"""Parser loops, measured on the Train workloads: native LLVM against native LLVM plus this layer.

    python3 -B tools/pare_opt_parsers/bench.py [--split train|val] [--steps build,count,time,micro] [--seeds 1-24] [--rounds 5]

The place of a function in the program moves these times by up to 21% on this processor. So both builds are linked again in
random orders, the same seeds for both, and what is reported is the median over the orders of the ratio of the medians.
"""
import argparse
import collections
import concurrent.futures
import ctypes
import json
import os
import random
import re
import shlex
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools", ROOT / "tools/pare_bench"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import runtime_bench as rb  # noqa: E402
from pare_opt_parsers import kernels  # noqa: E402
from pare_opt_x86 import bench_x86 as bx  # noqa: E402

OUT = ROOT / "target/pare-parsers"
# Parsers, and the programs that the first gate of this layer made slower: http, urlencoding, url_parse and rkyv.
NAMES = {"train": ["csv_core", "json_rust", "roxmltree", "xml_rs", "pulldown_cmark", "http"], "val": ["toml", "urlencoding", "url_parse", "rkyv"]}
FLAGS = "-C opt-level=3 -C debuginfo=2 --cap-lints allow "
# Valgrind 3.22 decodes neither GFNI nor AVX-VNNI, and it wants a program without a separate read-only part.
# Every function on a cache line: otherwise the order of the functions moves the times by more than what is measured.
FLAVOURS = {"wall": bx.FLAVOURS["wall"] + " -C llvm-args=-align-all-functions=6", "count": bx.FLAVOURS["count"] + " -C relro-level=off"}
JOBS = int(os.environ.get("PARE_BUILD_JOBS", "1"))
LINKER = """#!/bin/bash
# Links as usual, and keeps what is needed to link the benchmark program again.
if [ -n "$PARE_KEEP_LINK" ] && [[ " $* " == *"/workloads "* ]]; then
  rm -rf "$PARE_KEEP_LINK"; mkdir -p "$PARE_KEEP_LINK"; : > "$PARE_KEEP_LINK/args"
  for a in "$@"; do
    if [ -f "$a" ] && [[ "$a" == *.o ]]; then n=$(basename "$a"); cp "$a" "$PARE_KEEP_LINK/$n"; a="$PARE_KEEP_LINK/$n"; fi
    printf '%s\\n' "$a" >> "$PARE_KEEP_LINK/args"
  done
fi
exec /usr/bin/cc "$@"
"""


def folder(split, flavour):
    return OUT / split / flavour


def binary(split, flavour, arm, seed=None):
    return folder(split, flavour) / (f"target-{arm}/{rb.TRIPLE}/release/workloads" if seed is None else f"orders/{arm}-{seed}")


def build(split, flavour, arm, plugins=(), **env):
    w, here = bx.prepare(split), folder(split, flavour)
    target = here / f"target-{arm}"
    shutil.rmtree(target, ignore_errors=True)
    here.mkdir(parents=True, exist_ok=True)
    link = here / "linker/cc"  # rustc guesses the language of a linker from its name
    link.parent.mkdir(exist_ok=True)
    link.write_text(LINKER)
    link.chmod(0o755)
    flags = "".join(f"-Zllvm-plugins={p} " for p in plugins) + FLAGS + FLAVOURS[flavour] + f" -C linker={link}"
    env = bx.environment(CARGO_TARGET_DIR=str(target), RUSTFLAGS=flags, PARE_KEEP_LINK=str(here / f"link-{arm}"), **{k: str(v) for k, v in env.items()})
    env["CARGO_BUILD_JOBS"] = str(JOBS)
    r = subprocess.run(["cargo", "build", "--release", "--locked", "--offline", f"-j{JOBS}", "--target", rb.TRIPLE], cwd=w / "bin", env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise SystemExit(f"{split} {arm}: build failed\n{r.stderr[-6000:]}")
    return binary(split, flavour, arm)


def survey(split, flavour):
    """Contracts of layer 1 and what this plugin could do, from one build. Returns the two folders."""
    folders = folder(split, flavour) / "contracts", folder(split, flavour) / "survey"
    for f in folders:
        shutil.rmtree(f, ignore_errors=True)
        f.mkdir(parents=True)
    build(split, flavour, "survey", (rb.plugin(), kernels.plugin()), PARE_CONTRACT_OUT=folders[0], PARE_PARSERS_SURVEY=folders[1], **{f"PARE_CONTRACT_{k}": v for k, v in rb.MODES.items()})
    return folders


def lower(split, flavour, plan, arm="run"):
    """Build with a plan. Returns what the plugin said about each entry."""
    log = folder(split, flavour) / f"{arm}.log.jsonl"
    log.unlink(missing_ok=True)
    build(split, flavour, arm, (rb.plugin(), kernels.plugin()), PARE_PARSERS_PLAN=plan, PARE_PARSERS_LOG=log)
    return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []


def relink(split, arm, seed, flavour="wall"):
    """The same program with its functions in another order."""
    keep, out = folder(split, flavour) / f"link-{arm}", binary(split, flavour, arm, seed)
    out.parent.mkdir(exist_ok=True)
    args = (keep / "args").read_text().splitlines()
    args[args.index("-o") + 1] = str(out)
    r = subprocess.run(["cc", *args, f"-Wl,--shuffle-sections=.text*={seed}"], cwd=OUT / split / "bin" if (OUT / split / "bin").exists() else ROOT, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"link {arm} {seed}: {r.stderr[-2000:]}")
    return out


def count(split, arm, names):
    """workload -> {instructions, result, functions}"""
    path = binary(split, "count", arm)
    with concurrent.futures.ThreadPoolExecutor(JOBS) as pool:
        rows = dict(zip(names, pool.map(lambda n: bx.callgrind(path, split, n), names)))
    return {n: {"instructions": k, "result": r, "functions": dict(bx.by_function(path.parent / f"{n}.callgrind").most_common(12))} for n, (k, r) in rows.items()}


def timing(split, names, arms, seeds, rounds, cpu=0):
    """workload -> arm -> list over the orders of the median nanoseconds. All builds in turn, every other round backwards."""
    out = {n: {a: [] for a in arms} for n in names}
    for seed in seeds:
        for a in arms:
            relink(split, a, seed)
        for n in names:
            runs = {a: [] for a in arms}
            for i in range(rounds):
                for a in arms[::1 if (i + seed) % 2 else -1]:
                    runs[a].append(bx.once(binary(split, "wall", a, seed), split, n, cpu))
            if len({r for x in runs.values() for r, _ in x}) != 1:
                raise SystemExit(f"{n}: results differ")
            for a in arms:
                out[n][a].append(statistics.median(t for _, t in runs[a]))
        for a in arms:
            binary(split, "wall", a, seed).unlink()
    return out


def summary(times, base, arm):
    """Ratios new / old: below 1 is faster."""
    ratios = [y / x for x, y in zip(times[base], times[arm])]
    low, high = bx.interval(ratios)
    return {"old_ms": statistics.median(times[base]) / 1e6, "new_ms": statistics.median(times[arm]) / 1e6, "ratio": statistics.median(ratios), "low": low, "high": high, "best": min(ratios), "worst": max(ratios)}


# -- what is chosen ----------------------------------------------------------------------------------------------------------

def planned(split, flavour, blocks=False):
    """The plan with every proved loop, blind: nothing in it was chosen by a measurement."""
    from pare_opt_parsers import plan
    here = folder(split, flavour)
    entries, evidence, refused = plan.make(here / "contracts", here / "survey", blocks=blocks)
    kernels.write_plan(here / "plan.json", entries)
    (here / "plan.proofs.json").write_text(json.dumps(evidence, indent=1))
    (here / "refused.json").write_text(json.dumps(refused, indent=1))
    return entries, evidence


# -- whole buffers, for the prefix-XOR kernel alone ------------------------------------------------------------------------------

MICRO_RS = r"""
use std::{env, hint::black_box, time::Instant};
#[inline(never)] #[no_mangle] fn quotes(p: &[u8]) -> (u64, bool) { let (mut q, mut c) = (false, 0u64); for &b in p { if b == b'"' { q = !q; } else if b == b',' && !q { c += 1; } } (c, q) }
#[inline(never)] #[no_mangle] fn comments(p: &[u8]) -> (u64, bool) { let (mut q, mut c) = (false, 0u64); for &b in p { if q { c += 1; if b == b'\n' { q = false; } } else if b == b'#' { q = true; } } (c, q) }
#[inline(never)] #[no_mangle] fn strings(p: &[u8]) -> (u64, bool) { let (mut i, mut q, mut e, mut c) = (0, false, false, 0u64);
    while i < p.len() { let b = p[i]; let (slash, quote) = (b == b'\\', b == b'"'); if slash && !q { break }
        if !q && matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',') { c += 1; } q ^= quote && !e; e = slash && !e; i += 1; } (c + i as u64, q) }
fn main() {
    let a: Vec<String> = env::args().collect(); let (n, reps): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let word: &[u8] = match a[1].as_str() { "quotes" => b"12,\"a, b\",word,\"x\",,3.5,", "comments" => b"key = 1 # why, and how\nother = 2\n", _ => b"{\"key\": \"a \\\"b\\\" c\", \"n\": [1, 2]}, " };
    let mut x = 0x9E3779B97F4A7C15u64; let mut text = Vec::with_capacity(n + 64);
    while text.len() < n { x ^= x << 13; x ^= x >> 7; x ^= x << 17; text.extend_from_slice(word); if x & 3 == 0 { text.extend_from_slice(&b"abcdefghijklmnop"[..(x >> 8) as usize % 16]); } } text.truncate(n);
    let f = match a[1].as_str() { "quotes" => quotes, "comments" => comments, _ => strings }; let mut sum = 0u64;
    for _ in 0..reps / 4 { sum = sum.wrapping_add(f(black_box(&text)).0); } let t = Instant::now(); let mut r = 0;
    for _ in 0..reps { r = f(black_box(&text)).0; sum = sum.wrapping_add(r); } let t = t.elapsed().as_nanos(); println!("{} {}", r, t / reps as u128); eprintln!("{}", black_box(sum)); }
"""
MICRO = {"quotes": "commas outside of quotes", "comments": "bytes inside line comments", "strings": "marks outside of strings with escapes, two layers"}


def micro_build():
    """The program without and with the plan. {arm: path}"""
    from pare_opt_parsers import plan
    d = OUT / "micro"
    shutil.rmtree(d, ignore_errors=True)
    (d / "contracts").mkdir(parents=True)
    (d / "survey").mkdir()
    (d / "m.rs").write_text(MICRO_RS)
    clean = {k: v for k, v in os.environ.items() if not k.startswith("PARE_")}

    def rustc(arm, plugins=(), **env):
        r = subprocess.run(["rustc", "--edition=2021", "-Copt-level=3", "-Ccodegen-units=1", *FLAVOURS["wall"].split(), *(f"-Zllvm-plugins={p}" for p in plugins), "-Cdebuginfo=0", "--cap-lints=allow", d / "m.rs", "-o", d / arm],
                           env={**clean, **{k: str(v) for k, v in env.items()}}, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stderr[-3000:])
        return d / arm
    both = rb.plugin(), kernels.plugin()
    out = {"plain": rustc("plain")}
    rustc("survey-program", both, PARE_CONTRACT_OUT=d / "contracts", PARE_PARSERS_SURVEY=d / "survey", **{f"PARE_CONTRACT_{k}": v for k, v in rb.MODES.items()})
    entries, _, refused = plan.make(d / "contracts", d / "survey", only=lambda c: c["metadata"]["function"] in MICRO, blocks=True)
    kernels.write_plan(d / "plan.json", entries)
    out["run"] = rustc("run", both, PARE_PARSERS_PLAN=d / "plan.json", PARE_PARSERS_LOG=d / "log")
    said = {x["function"]: (x["kind"], x["action"], x["why"]) for x in map(json.loads, (d / "log").read_text().splitlines())}
    if {n: s[:2] for n, s in said.items()} != {n: ("bits", "lowered") for n in MICRO}:
        raise SystemExit(f"micro: {said}, refused {refused}")
    return out


def micro(sizes=(16, 64, 256, 4096, 1 << 20), rounds=9, cpu=0):
    """name -> size -> [median ns without, with]"""
    out, programs = {n: {} for n in MICRO}, micro_build()
    for n in MICRO:
        for size in sizes:
            reps, got = max(20, (1 << 23) // max(size, 64)), {a: [] for a in programs}
            for i in range(rounds):
                for a in list(programs)[::1 if i % 2 else -1]:
                    got[a].append(subprocess.run(["taskset", "-c", str(cpu), programs[a], n, str(size), str(reps)], capture_output=True, text=True, check=True).stdout.split())
            if len({r for x in got.values() for r, _ in x}) != 1:
                raise SystemExit(f"micro {n} {size}: results differ")
            out[n][size] = [statistics.median(int(t) for _, t in got[a]) for a in ("plain", "run")]
    return out


# -- all of it ----------------------------------------------------------------------------------------------------------------

def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", default="train", choices=NAMES)
    a.add_argument("--steps", default="build,count,time")
    a.add_argument("--names", default="")
    a.add_argument("--seeds", default="1-24", help="first-last")
    a.add_argument("--rounds", type=int, default=5)
    a.add_argument("--prefix-xor", action="store_true", help="also the blocks of 64 turns, which are off by default")
    a = a.parse_args(argv)
    steps, split, names = a.steps.split(","), a.split, a.names.split(",") if a.names else NAMES[a.split]
    save = lambda name, d: (OUT / f"{split}-{name}.json").write_text(json.dumps(d, indent=1))  # noqa: E731
    flavours = [f for f, s in (("wall", "time"), ("count", "count")) if s in steps]
    if "build" in steps:
        for f in flavours:
            build(split, f, "plain")
            survey(split, f)
            entries, _ = planned(split, f, a.prefix_xor)
            said = lower(split, f, folder(split, f) / "plan.json")
            print(f"{split} {f}: {len(entries)} loops planned,", dict(collections.Counter((x["kind"], x["action"], x["why"]) for x in said)), flush=True)
    if "count" in steps:
        rows = {arm: count(split, arm, names) for arm in ("plain", "run")}
        for n in names:
            old, new = rows["plain"][n], rows["run"][n]
            if old["result"] != new["result"]:
                raise SystemExit(f"{n}: another result")
            print(f"{n:16} {old['instructions']:>14,} -> {new['instructions']:>14,} instructions ({new['instructions'] / old['instructions']:.3f}x)", flush=True)
        save("count", rows)
    if "time" in steps:
        low, high = map(int, a.seeds.split("-"))
        path = OUT / f"{split}-time.json"
        old = json.loads(path.read_text()) if path.exists() and low > 1 else {}  # the orders can be done in parts
        times = timing(split, names, ("plain", "run"), range(low, high + 1), a.rounds)
        for n in names:
            for arm in times[n]:
                times[n][arm] = old.get(n, {}).get(arm, []) + times[n][arm]
        save("time", {**old, **times})
        for n in names:
            s = summary(times[n], "plain", "run")
            print(f"{n:16} {s['old_ms']:9.3f} -> {s['new_ms']:9.3f} ms ({s['ratio']:.3f}x, 95% {s['low']:.3f} to {s['high']:.3f}, single orders {s['best']:.3f} to {s['worst']:.3f}), {len(times[n]['plain'])} orders", flush=True)
    if "micro" in steps:
        rows = micro()
        (OUT / "micro.json").write_text(json.dumps(rows, indent=1))
        for n, by in rows.items():
            for size, (x, y) in by.items():
                print(f"{MICRO[n]:52} {size:8} bytes {x:10.0f} -> {y:10.0f} ns ({y / x:.3f}x), {size / max(y, 1):.1f} GB/s", flush=True)
    print("checkouts with changes:", ", ".join(bx.dirty()) or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
