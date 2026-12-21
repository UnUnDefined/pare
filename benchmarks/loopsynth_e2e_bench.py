#!/usr/bin/env python3
"""Three-arm public-API workloads using only Train-50 path dependencies."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT.parent / "train50_extra"
ARMS = ("native", "roundtrip", "pare-loopsynth")
CASES = [
    f"{op}{bits}" for op in ("mul", "add", "pow") for bits in (256, 1024, 4096, 16384)
] + ["attributes", "huge", "hdr16", "hdr64", "hdr96", "hdr256", "hdr1024"]
MAIN = r"""
use num_bigint::BigUint;
use std::{hint::black_box as bb, time::Instant};
fn operand(n: usize, mut x: u64) -> BigUint {
    let mut bytes = vec![0; n/8];
    for b in &mut bytes {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        *b = x as u8;
    }
    *bytes.last_mut().unwrap() |= 128;
    BigUint::from_bytes_le(&bytes)
}
fn opts<'a>() -> roxmltree::ParsingOptions<'a> { roxmltree::ParsingOptions { allow_dtd:true, ..Default::default() } }
#[inline(never)]
#[no_mangle]
pub fn workload(args:&[String])->(u128,u64) {
    let case = &args[1];
    let count:usize = args[2].parse().unwrap();
    let mut hash = 0xcbf29ce484222325u64;
    let mut mix = |x:u64| hash = (hash ^ x).wrapping_mul(0x100000001b3);
    let elapsed;
    if let Some(length) = case.strip_prefix("hdr") {
        let name:Vec<u8>=b"x-service-request-trace-id-".iter().copied().cycle()
            .take(length.parse().unwrap()).collect();
        let parse=|| http::HeaderName::from_lowercase(bb(&name)).unwrap();
        let start=Instant::now();
        for _ in 0..count { bb(parse()); }
        elapsed=start.elapsed();
        for b in parse().as_str().bytes() { mix(b as u64); }
    } else if case == "attributes" || case == "huge" {
        let xml = std::fs::read_to_string(&args[3]).unwrap();
        let start = Instant::now();
        for _ in 0..count {
            let doc = roxmltree::Document::parse_with_options(bb(&xml), opts()).unwrap();
            bb(&doc);
            bb(doc.descendants().count());
        }
        elapsed = start.elapsed();
        let doc = roxmltree::Document::parse_with_options(&xml, opts()).unwrap();
        mix(doc.descendants().count() as u64);
        for node in doc.descendants() {
            for b in node.tag_name().name().bytes().chain(node.text().unwrap_or("").bytes()) { mix(b as u64); }
            for a in node.attributes() {
                for b in a.name().bytes().chain(a.value().bytes()) { mix(b as u64); }
            }
        }
    } else {
        let bits = case[3..].parse::<usize>().unwrap();
        let a = operand(bits, 0x34ff113422226677);
        let b = operand(bits, 0x956112544a65dde1);
        let run = || match &case[..3] {
            "mul" => bb(&a) * bb(&b),
            "add" => bb(&a) + bb(&b),
            "pow" => bb(&a).pow(bb(5u32)),
            _ => unreachable!(),
        };
        let start = Instant::now();
        for _ in 0..count { bb(run()); }
        elapsed = start.elapsed();
        for x in run().iter_u64_digits() { mix(x); }
    }
    (elapsed.as_nanos(),hash)
}
fn main() {
    let args:Vec<_> = std::env::args().collect();
    let (ns,hash)=workload(&args);
    println!("{} {:016x}",ns,hash);
}
"""


def build(work, arm, tag):
    manifest = f"""[package]
name="lsbench"
version="0.1.0"
edition="2021"
[dependencies]
num-bigint={{path="{TRAIN/'num-bigint'}"}}
roxmltree={{path="{TRAIN/'roxmltree'}"}}
http={{path="{TRAIN/'http'}"}}
[profile.release]
codegen-units=1
"""
    (work / "src").mkdir(parents=True, exist_ok=True)
    (work / "Cargo.toml").write_text(manifest)
    (work / "src/main.rs").write_text(MAIN)
    target = work / tag
    if (target / "release").exists():
        raise ValueError("use fresh build directories for timing")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_")}
    env.update(
        CARGO_TARGET_DIR=str(target),
        RUSTFLAGS="-Ctarget-cpu=native"
        + (" -Ctarget-feature=-gfni" if tag.endswith("-cg") else ""),
        RUSTC_WRAPPER="",
    )
    if arm != "native":
        env.update(
            RUSTC_WRAPPER=str(ROOT / "target/release/pare-rustc"),
            PARE_ENABLE="1",
            PARE_STRICT="1",
            PARE_MODE="ir",
            PARE_SIMD="0",
            PARE_BCE="0",
            PARE_X86OPT="0",
            PARE_PYTHON=sys.executable,
            PARE_CRATES="num_bigint,roxmltree,http",
            PARE_CACHE=str(work / "cache"),
            PARE_ROUNDTRIP=str(int(arm == "roundtrip")),
            PARE_LOOPSYNTH=str(int(arm == "pare-loopsynth")),
        )
    start = time.monotonic()
    subprocess.run(
        ["cargo", "build", "--offline", "--release"], cwd=work, env=env, check=True
    )
    elapsed = time.monotonic() - start
    exe = target / "release/lsbench"
    leaves = {}
    for lock in target.rglob("lsbench.pare-lock.json"):
        leaves.update(json.loads(lock.read_bytes())["leaves"])
    sites = [
        s
        for report in target.rglob("*.pare-ir.json")
        for module in json.loads(report.read_bytes())["modules"]
        for s in module.get("loopsynth_sites", [])
    ]
    if arm == ARMS[-1] and (not sites or not leaves):
        raise RuntimeError("missing real LoopSynth evidence")
    save(
        work,
        tag + ".json",
        dict(
            seconds=elapsed,
            sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
            sites=sites,
            leaves=leaves,
        ),
    )
    print(tag, elapsed, flush=True)


def sample(work, arm, case, count, profile=False):
    folder = arm + "-cg" if profile and case in ("attributes", "huge") else arm
    exe = work / folder / "release/lsbench"
    cmd = [exe, case, str(count), TRAIN / "roxmltree/benches" / (case + ".xml")]
    out = work / (arm + "-" + case + ".cg")
    if profile:
        # Identical argv and loader paths even for whole-process counts.
        cmd[0] = work / "profile-elf"
        shutil.copyfile(exe, cmd[0])
        cmd[0].chmod(0o755)
        cmd = [
            "valgrind",
            "--tool=callgrind",
            "--quiet",
            "--collect-atstart=no",
            "--toggle-collect=workload",
            f"--callgrind-out-file={out}",
            *cmd,
        ]
    else:
        cmd = ["taskset", "-c", "0", *cmd]
    ns, checksum = subprocess.check_output(cmd, text=True).split()
    if profile:
        return int(re.search(r"^summary: (\d+)", out.read_text(), re.M)[1]), checksum
    return int(ns) / count, checksum


def save(work, name, rows):
    (work / name).write_text(json.dumps(rows, indent=2) + "\n")


def instructions(work):
    rows = {}
    for case in CASES:
        if case in ("attributes", "huge"):
            count = 1
        elif case.startswith(("add", "hdr")):
            count = 4096
        else:
            count = min(4096, max(8, 2**19 // int(case[3:])))
        first = [sample(work, a, case, count, True) for a in ARMS]
        again = [sample(work, a, case, count, True) for a in ARMS]
        if (
            first != again
            or any(v[0] == 0 for v in first)
            or len({v[1] for v in first}) != 1
        ):
            raise RuntimeError((case, first, again))
        values = [v[0] for v in first]
        rows[case] = dict(
            count=count,
            checksum=first[0][1],
            Ir=dict(zip(ARMS, values)),
            delta_percent={
                a: 100 * (values[-1] / x - 1) for a, x in zip(ARMS[:2], values)
            },
        )
        print(case, rows[case], flush=True)
        save(work, "ir.json", rows)


def check_cpu():
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if int(p.name) != os.getpid() and os.sched_getaffinity(int(p.name)) == {0}:
                raise RuntimeError(f"CPU 0 already pinned by PID {p.name}")
        except (ProcessLookupError, PermissionError):
            continue


def summary(values):
    lo, med, hi = statistics.quantiles(values, n=4, method="inclusive")
    return dict(median=med, q1=lo, q3=hi)


def wall(work, rounds):
    if rounds < 21:
        raise ValueError("need at least 21 rounds")
    ir = json.loads((work / "ir.json").read_bytes())
    rows = {}
    for case in CASES:
        check_cpu()
        ns, _ = sample(work, ARMS[0], case, ir[case]["count"])
        count = max(1, round(15_000_000 / ns))
        times = {a: [] for a in ARMS}
        for r in range(-2, rounds):
            for a in ARMS if r % 2 == 0 else reversed(ARMS):
                ns, checksum = sample(work, a, case, count)
                if checksum != ir[case]["checksum"]:
                    raise ValueError(f"checksum mismatch for {case}/{a}")
                if r >= 0:
                    times[a].append(ns)
        speed = {
            a: summary([x / y for x, y in zip(times[a], times[ARMS[2]])])
            for a in ARMS[:2]
        }
        rows[case] = dict(
            count=count,
            checksum=checksum,
            rounds=rounds,
            speedup=speed,
            ns={a: summary(v) for a, v in times.items()},
            raw_ns=times,
        )
        print(case, speed, flush=True)
        save(work, "wall.json", rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--phase", choices=["build", "ir", "wall", "all"], default="all")
    ap.add_argument("--rounds", type=int, default=22)
    args = ap.parse_args()
    work = args.work.resolve()
    if work.is_relative_to(TRAIN) or work.is_relative_to(ROOT.parent / "train_targets"):
        ap.error("use a separate build directory")
    if args.phase in ("build", "all"):
        if work.exists() and any(work.iterdir()):
            ap.error("choose a fresh directory for the cold build")
        for arm in ARMS:
            build(work, arm, arm)
        build(work, ARMS[-1], "warm")
        for arm in ARMS:
            build(work, arm, arm + "-cg")
        if (work / "warm/release/lsbench").read_bytes() != (
            work / "pare-loopsynth/release/lsbench"
        ).read_bytes():
            raise RuntimeError("cold and warm ELFs differ")
    if args.phase in ("ir", "all"):
        instructions(work)
    if args.phase in ("wall", "all"):
        wall(work, args.rounds)


if __name__ == "__main__":
    main()
