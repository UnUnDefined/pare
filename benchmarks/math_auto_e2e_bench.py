#!/usr/bin/env python3
"""Train-only Cargo comparison. Use an external work directory with disposable sources/."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import time
import zlib

from inline_vec_e2e_bench import ARCHIVES, TRAIN, checkouts, clean, save
from loopsynth_e2e_bench import summary

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("native", "roundtrip", "pare-auto")
PATHS = dict(
    crc32fast="crc32fast",
    snap="rust-snappy",
    claxon="claxon",
    png="image-png",
    exr="exrs",
    calamine="calamine",
    http="http",
    bio="rust-bio",
    **{"num-bigint": "num-bigint"},
)
CASES = dict(
    crc=16,
    software=4,
    table=128,
    snap=2,
    flac=1,
    ogg=2,
    png=1,
    gzip=1,
    exr=1,
    xlsx=1,
    formula=128,
    sub4096=256,
    sub16384=128,
    mul4096=16,
    div_rem=4,
    header=1024,
    gff4096=16,
)
FLAGS = "-Ctarget-cpu=native -Ccodegen-units=1"
# Valgrind 3.22 cannot decode a 256-bit VPCLMUL. Use identical flags in
# all three arms of this second experiment, including the native control.
PROFILE = FLAGS + " -Ctarget-feature=-gfni,-avxvnni,-vpclmulqdq"
MAIN = r"""
use std::{hint::black_box as bb, io::{Cursor, Read, Write}, time::Instant};
use num_bigint::BigUint;
use num_integer::Integer;

#[no_mangle] #[inline(never)]
pub fn workload(f: &mut dyn FnMut(), count: usize) {
    for _ in 0..count { f(); }
}
fn run<T>(count: usize, mut compute: impl FnMut() -> T, output: impl Fn(T) -> Vec<u8>) {
    let start = Instant::now();
    workload(&mut || { bb(compute()); }, count);
    let ns = start.elapsed().as_nanos();
    let bytes = output(compute());
    let hash = bytes.iter().fold(0xcbf29ce484222325u64,
        |a, &b| (a ^ b as u64).wrapping_mul(0x100000001b3));
    println!("{ns} {hash:016x}");
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let case = &args[1][..];
    let n = args[2].parse().unwrap();
    let data = std::fs::read(&args[3]).unwrap();
    let fixture = |path| std::fs::read(std::path::Path::new(&args[4]).join(path)).unwrap();
    match case {
        "crc" | "software" | "table" => {
            let input = if case == "table" { &data[..512] } else { &data[..] };
            let start = if case == "crc" {
                assert!(crc32fast::Hasher::internal_new_specialized(0,0).is_some());
                crc32fast::Hasher::new()
            } else { crc32fast::Hasher::internal_new_baseline(0,0) };
            run(n, || {
                let mut hasher = bb(&start).clone();
                hasher.update(bb(input));
                hasher.finalize()
            }, |x| x.to_le_bytes().to_vec());
        },
        "sub4096" | "sub16384" | "mul4096" | "div_rem" => {
            let len = if case == "sub16384" || case == "div_rem" { 2048 } else { 512 };
            let mut a = BigUint::from_bytes_le(&data[..len]);
            let rhs = if case == "div_rem" { len / 2 } else { len };
            let mut b = BigUint::from_bytes_le(&data[len..len+rhs]);
            a.set_bit(len as u64 * 8 - 1, true);
            b.set_bit(rhs as u64 * 8 - 1, true);
            if a < b { std::mem::swap(&mut a, &mut b); }
            match case {
                "div_rem" => run(n, || bb(&a).div_rem(bb(&b)), |(q,r)| {
                    assert_eq!(&q * &b + &r, a); assert!(r < b);
                    [q.to_bytes_le(), r.to_bytes_le()].concat()
                }),
                "mul4096" => run(n, || bb(&a) * bb(&b), |x| x.to_bytes_le()),
                _ => run(n, || bb(&a) - bb(&b), |x| x.to_bytes_le()),
            }
        },
        "snap" => {
            let mut w = snap::write::FrameEncoder::new(Vec::new());
            w.write_all(&data).unwrap();
            let frame = w.into_inner().unwrap();
            run(n, || {
                let mut out = Vec::new();
                snap::read::FrameDecoder::new(bb(&frame[..])).read_to_end(&mut out).unwrap();
                out
            }, |v| v);
        },
        "gzip" => {
            let mut w = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            w.write_all(&data).unwrap();
            let frame = w.finish().unwrap();
            run(n, || {
                let mut out = Vec::new();
                flate2::read::GzDecoder::new(bb(&frame[..])).read_to_end(&mut out).unwrap();
                out
            }, |v| v);
        },
        "ogg" => {
            let mut w = ogg::PacketWriter::new(Vec::new());
            w.write_packet(data.into_boxed_slice(), 1, ogg::PacketWriteEndInfo::EndStream, 0).unwrap();
            let frame = w.into_inner();
            run(n, || ogg::PacketReader::new(Cursor::new(bb(&frame[..])))
                .read_packet_expected().unwrap().data, |v| v);
        },
        "flac" => {
            let frame = fixture("claxon/testsamples/p0.flac");
            run(n, || claxon::FlacReader::new(Cursor::new(bb(&frame[..]))).unwrap()
                .samples().take(65536).collect::<Result<Vec<_>,_>>().unwrap(),
                |samples| { assert_eq!(samples.len(),65536);
                    samples.into_iter().flat_map(i32::to_le_bytes).collect() });
        },
        "png" => {
            let mut frame = Vec::new();
            let enc = png::Encoder::new(&mut frame, 256, 256);
            enc.write_header().unwrap().write_image_data(&data).unwrap();
            run(n, || {
                let mut reader = png::Decoder::new(Cursor::new(bb(&frame))).read_info().unwrap();
                let mut buf = vec![0; reader.output_buffer_size().unwrap()];
                let info = reader.next_frame(&mut buf).unwrap();
                buf.truncate(info.buffer_size()); buf
            }, |v| v);
        },
        "exr" => {
            use exr::prelude::*;
            let frame = fixture("exrs/tests/images/valid/custom/compression_methods/f32/zip.exr");
            run(n, || read().no_deep_data().largest_resolution_level().all_channels()
                .all_layers().all_attributes().non_parallel().from_buffered(Cursor::new(bb(&frame))).unwrap(),
                |image| image.layer_data.iter().flat_map(|l| l.channel_data.list.iter())
                    .flat_map(|c| c.sample_data.values_as_f32()).flat_map(f32::to_le_bytes).collect());
        },
        "formula" => run(n, || calamine::expand_shared_formula(
            bb("SUM($A2:$XFD2)+AVERAGE(B3:C9)-$C$1"), (1,0), (17,0)).unwrap(),
            |f| f.into_bytes()),
        "xlsx" => {
            use calamine::{Reader, Xlsx};
            let frame = fixture("calamine/tests/any_sheets.xlsx");
            run(n, || Xlsx::new(Cursor::new(bb(&frame))).unwrap().worksheets(),
                |sheets| { assert!(!sheets.is_empty()); format!("{sheets:?}").into_bytes() });
        },
        "header" => {
            let s = "x-request-client-trace-".repeat(4);
            run(n, || http::HeaderName::from_lowercase(bb(s.as_bytes())).unwrap(),
                |name| name.as_str().as_bytes().to_vec());
        },
        "gff4096" => {
            use bio::io::gff::{GffType, Writer, Record};
            let mut r = Record::new();
            *r.seqname_mut() = "chr1".into();
            *r.source_mut() = "a".repeat(4096);
            *r.feature_type_mut() = "exon".into();
            *r.start_mut() = 1;
            *r.end_mut() = 124;
            r.attributes_mut().insert("Name".into(), "A".repeat(4096));
            run(n, || {
                let mut out = Vec::new();
                Writer::new(&mut out,GffType::GFF3).write(bb(&r)).unwrap();
                out
            }, |v| v);
        },
        _ => unreachable!(),
    }
}
"""


PACKAGES = (
    "crc32fast",
    "rust-snappy",
    "calamine",
    "claxon",
    "exrs",
    "fastq-rs",
    "fxread",
    "image-gif",
    "image-webp",
    "num-bigint",
)


def inventory(work, fetch=False):
    """Audit original repositories and the nine Train-only manifest pins."""
    revs = clean()
    for name, (repo, _) in ARCHIVES.items():
        path = work / "pins" / name
        manifest = TRAIN / "train25_harvest" / name / "monomorph/inputs.json"
        rev = json.loads(manifest.read_bytes())["rev"]
        if not re.fullmatch("[0-9a-f]{40}", rev):
            raise ValueError(name)
        git = ["git", "-C", path]
        if fetch and not path.exists():
            path.mkdir(parents=True)
            sp.run([*git, "init", "-q"], check=True)
            sp.run([*git, "fetch", "--depth=1", f"https://github.com/{repo}.git", rev], check=True)
            sp.run([*git, "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
        head = sp.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        if head != rev or sp.check_output([*git, "status", "--porcelain", "-uall"]):
            raise ValueError(f"dirty or wrong revision: {name}")
        revs[name] = rev
    if len(revs) != 50:
        raise ValueError("incomplete Train inventory")
    return revs


def stage(work):
    targets = {p.name: p for p in checkouts()}
    targets.update({name: work / "pins" / name for name in ARCHIVES})
    for name in sorted(set(PACKAGES) | set(PATHS.values())):
        dst = work / "sources" / name
        if not dst.exists():
            shutil.copytree(
                targets[name], dst, symlinks=True, ignore=shutil.ignore_patterns(".git", "target")
            )
        if dst.resolve() == targets[name].resolve() or (dst / ".git").exists():
            raise ValueError("expected a disposable copy")
    samples = work / "sources/claxon/testsamples"
    sp.run(["sh", "populate.sh"], cwd=samples, check=True)
    for i in range(5):
        with (samples / f"p{i}.flac").open("rb") as f:
            if f.read(4) != b"fLaC":
                raise ValueError("missing Claxon fixture")


def environment():
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("PARE_", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "CARGO_ENCODED_RUSTFLAGS")
        )
    }


def upstream(work):
    output = work / "tests"
    output.mkdir()
    for name in PACKAGES:
        folder = work / "sources" / name
        (folder / "target").mkdir(exist_ok=True)  # GIF doctest writes here
        env = environment()
        env.update(
            RUSTC_WRAPPER=str(ROOT / "target/release/pare-rustc"),
            PARE_AUTO="1",
            PARE_STRICT="1",
            PARE_MATHSYNTH="1",
            PARE_CACHE=str(work / "test-cache"),
            CARGO_TARGET_DIR=str(output / name),
            CARGO_PROFILE_RELEASE_DEBUG="0",
            RUSTFLAGS=FLAGS,
            RUST_TEST_THREADS="3",
            RAYON_NUM_THREADS="3",
            PARE_PYTHON=sys.executable,
        )
        extra = ["-p", "snap", "-p", "snap-test"] if name == "rust-snappy" else []
        with (output / (name + ".log")).open("w") as log:
            sp.run(
                ["cargo", "test", "--release", "--offline", "--no-fail-fast", "-j4", *extra],
                cwd=folder,
                env=env,
                stdout=log,
                stderr=sp.STDOUT,
                check=True,
            )
        print(name, "passed", flush=True)
    audit_tests(output)


def audit_tests(output):
    rows = {}
    for name in PACKAGES:
        log = (output / (name + ".log")).read_text()
        counts = re.findall(r"test result: ok\. (\d+) passed; 0 failed; (\d+) ignored", log)
        if not counts or "test result: FAILED" in log or "error: test failed" in log:
            raise ValueError(name)
        target = output / name
        modules = [
            m for p in target.rglob("*.pare-ir.json") for m in json.loads(p.read_bytes())["modules"]
        ]
        locks = [json.loads(p.read_bytes()) for p in target.rglob("*.pare-lock.json")]
        if not locks or any(
            m.get("fallback_reason") or m.get("bce_fallback_reason") for m in modules
        ):
            raise ValueError(name)
        stats = {}
        for family in ("cegis_vec", "loopsynth", "mathsynth"):
            stats[family] = dict(
                sites=sum(m.get(family + "_sites_count", 0) for m in modules),
                linked=sum(family in l for lock in locks for l in lock["leaves"].values()),
                retries=sum(
                    "worker_retry" in k for m in modules for k in m.get(family + "_kernels", [])
                ),
            )
        passed, ignored = [sum(map(int, col)) for col in zip(*counts)]
        rows[name] = dict(
            passed=passed, ignored=ignored, modules=len(modules), locks=len(locks), **stats
        )
    save(output.parent / "upstream.json", rows)


def setup(work):
    src = work / "sources"
    harness = work / "harness"
    (harness / "src").mkdir(parents=True, exist_ok=True)
    manifest = """[workspace]
[package]
name="mathbench"
version="0.1.0"
edition="2021"
[dependencies]
num-integer="0.1"
ogg="=0.5.1"
flate2="1"
"""
    for name, directory in PATHS.items():
        manifest += f'{name}={{path="{src / directory}"}}\n'
    manifest += f'[patch.crates-io]\ncrc32fast={{path="{src / "crc32fast"}"}}\n'
    (harness / "Cargo.toml").write_text(manifest)
    (harness / "src/main.rs").write_text(MAIN)
    # Common payload for frame checks and independent arithmetic oracles.
    data = bytearray(hashlib.shake_256(b"train math benchmark").digest(65536))
    for i in range(4096, len(data), 1024):
        data[i : i + 512] = data[:512]
    (work / "data").write_bytes(data)
    sp.run(["cargo", "generate-lockfile", "--offline"], cwd=harness, check=True)


def build(work, run, arm, phase):
    target = run / f"{arm}-{phase}"
    if target.exists():
        raise ValueError(f"need fresh target {target}")
    env = environment()
    flags = PROFILE if run.name == "profile" else FLAGS
    env.update(CARGO_TARGET_DIR=str(target), RUSTFLAGS=flags)
    if arm != "native":
        env.update(
            RUSTC_WRAPPER=str(ROOT / "target/release/pare-rustc"),
            PARE_STRICT="1",
            PARE_PYTHON=sys.executable,
            PARE_CACHE=str(run / "cache"),
            PARE_CRATES=",".join([*PATHS, "mathbench", "ogg", "flate2"]),
        )
        if arm == "roundtrip":
            env.update(PARE_ENABLE="1", PARE_MODE="ir", PARE_ROUNDTRIP="1")
        else:
            env["PARE_AUTO"] = "1"
    start = time.monotonic()
    with target.with_suffix(".log").open("w") as log:
        sp.run(
            ["cargo", "build", "--locked", "--offline", "--release", "-j4"],
            env=env,
            cwd=work / "harness",
            stdout=log,
            stderr=sp.STDOUT,
            check=True,
        )
    elapsed = time.monotonic() - start
    elf = target / "release/mathbench"
    sha = hashlib.sha256(elf.read_bytes()).hexdigest()
    modules = [
        m for p in target.rglob("*.pare-ir.json") for m in json.loads(p.read_bytes())["modules"]
    ]
    if any(m.get("fallback_reason") or m.get("bce_fallback_reason") for m in modules):
        raise ValueError("unexpected fallback")
    locks = list(target.rglob("mathbench.pare-lock.json"))
    leaves = {}
    if arm != "native":
        (lock,) = locks
        record = json.loads(lock.read_bytes())
        if record["binary_sha256"] != sha or not modules:
            raise ValueError("missing or stale audit")
        leaves = record["leaves"]
        raw = elf.read_bytes()
        for leaf in leaves.values():
            pos = leaf["offset"]
            code = raw[pos : pos + leaf["size"]]
            if (
                leaf["axioms"]
                or leaf["address"] % 32
                or hashlib.sha256(code).hexdigest() != leaf["sha256"]
            ):
                raise ValueError("ELF proof mismatch")
            if "mathsynth" in leaf:
                proof = leaf["mathsynth"]
                if (
                    proof["antt"]["axioms"] != "none"
                    or proof["sha256"] != leaf["sha256"]
                    or proof["machine"] != {"bitwuzla": "unsat", "z3": "unsat"}
                ):
                    raise ValueError("unproved math leaf")
    stats = {}
    for name in ("cegis_vec", "loopsynth", "mathsynth"):
        sites = [s for m in modules for s in m.get(name + "_sites", [])]
        kernels = [k for m in modules for k in m.get(name + "_kernels", [])]
        linked = [k for k, leaf in leaves.items() if name in leaf]
        if arm == "pare-auto" and (not sites or not linked):
            raise ValueError(f"no live {name} sites or leaves")
        stats[name] = dict(
            sites=len(sites), misses=sum(not k["cache_hit"] for k in kernels), linked=len(linked)
        )
    save(
        target.with_suffix(".json"),
        dict(seconds=elapsed, sha256=sha, flags=flags, stats=stats, leaves=leaves),
    )
    print(run.name, phase, arm, round(elapsed, 2), stats, flush=True)


def builds(work, run):
    run.mkdir()
    for phase in ("cold", "warm"):
        with ThreadPoolExecutor(len(ARMS)) as pool:
            list(pool.map(lambda a: build(work, run, a, phase), ARMS))
    for arm in ARMS:
        cold, warm = [
            json.loads((run / f"{arm}-{phase}.json").read_bytes()) for phase in ("cold", "warm")
        ]
        if cold["sha256"] != warm["sha256"] or any(s["misses"] for s in warm["stats"].values()):
            raise ValueError(f"build changed or incomplete warm cache: {arm}")


def reference(data, case):
    def fnv(buf):
        h = 0xCBF29CE484222325
        for byte in buf:
            h = ((h ^ byte) * 0x100000001B3) % (1 << 64)
        return f"{h:016x}"

    def le(value):
        return value.to_bytes(max(1, (value.bit_length() + 7) // 8), "little")

    if case in ("crc", "software", "table"):
        return fnv(zlib.crc32(data[:512] if case == "table" else data).to_bytes(4, "little"))
    if case in ("png", "gzip", "snap", "ogg"):
        return fnv(data)
    if case.startswith(("sub", "mul", "div")):
        n = 2048 if case in ("sub16384", "div_rem") else 512
        m = 1024 if case == "div_rem" else n
        a = int.from_bytes(data[:n], "little") | (1 << (8 * n - 1))
        b = int.from_bytes(data[n : n + m], "little") | (1 << (8 * m - 1))
        if case == "div_rem":
            q, r = divmod(a, b)
            return fnv(le(q) + le(r))
        return fnv(le(a * b if case == "mul4096" else abs(a - b)))
    if case == "header":
        return fnv(b"x-request-client-trace-" * 4)
    return None


def sample(run, arm, case, n, profile=False):
    work = run.parent
    folder = run / f"{arm}-warm/release"
    cmd = ["./mathbench", case, str(n), str(work / "data"), str(work / "sources")]
    if profile:
        path = run / f"{case}-{arm}.cg"
        cmd = [
            "valgrind",
            "--tool=callgrind",
            "--quiet",
            "--collect-atstart=no",
            "--toggle-collect=workload",
            f"--callgrind-out-file={path}",
            *cmd,
        ]
    else:
        cmd = ["taskset", "-c", "0", *cmd]
    ns, checksum = sp.check_output(cmd, cwd=folder, text=True).split()
    if profile:
        return int(re.search(r"^summary: (\d+)", path.read_text(), re.M)[1]), checksum
    return int(ns) / n, checksum


def measure_ir(run):
    def measure(case):
        n = CASES[case]
        # Workbook loading varies slightly across processes. Keep the raw
        # instruction counts and never label a varying count deterministic.
        repetitions = 5 if case == "xlsx" else 2
        reps = [{arm: sample(run, arm, case, n, True) for arm in ARMS} for _ in range(repetitions)]
        checks = {v[1] for rep in reps for v in rep.values()}
        if len(checks) != 1 or any(v[0] <= 0 for rep in reps for v in rep.values()):
            raise ValueError((case, reps))
        stable = all(rep == reps[0] for rep in reps)
        print(case, "exact" if stable else "variable", reps[0], flush=True)
        return dict(
            n=n,
            checksum=checks.pop(),
            stable=stable,
            Ir={a: v[0] for a, v in reps[0].items()} if stable else None,
            repeats=reps,
        )

    if run.name != "profile":
        raise ValueError("use the Callgrind-compatible build")
    with ThreadPoolExecutor(4) as pool:
        results = dict(zip(CASES, pool.map(measure, CASES)))
    save(run / "ir.json", results)


def measure_wall(run):
    data = (run.parent / "data").read_bytes()
    ir = json.loads((run.parent / "profile/ir.json").read_bytes())
    rows = {}
    for case in CASES:
        estimate, checksum = sample(run, "native", case, CASES[case])
        expected = reference(data, case)
        if checksum != ir[case]["checksum"] or (expected and expected != checksum):
            raise ValueError((case, checksum, expected))
        count = max(1, round(20_000_000 / estimate))
        times = {a: [] for a in ARMS}
        for i in range(-2, 22):
            for arm in ARMS if i % 2 == 0 else reversed(ARMS):
                ns, got = sample(run, arm, case, count)
                if got != checksum:
                    raise ValueError((case, arm, i, got, checksum))
                if i >= 0:
                    times[arm].append(ns)
        paired = {
            a: summary([x / y for x, y in zip(times[a], times["pare-auto"])]) for a in ARMS[:2]
        }
        rows[case] = dict(
            n=count,
            checksum=checksum,
            ns=times,
            paired=paired,
            summary={a: summary(v) for a, v in times.items()},
        )
        print(case, paired, flush=True)
        save(run / "wall.json", rows)


def trace(run):
    """Break only between entry and return of workload, outside timed runs."""
    elf = run / "pare-auto-warm/release/mathbench"
    record = json.loads((run / "pare-auto-warm.json").read_bytes())
    if hashlib.sha256(elf.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("ELF changed")
    # A leaf breakpoint with a continue command cancels GDB's finish.
    # Stop explicitly at the caller's return PC, before the untimed oracle.
    script = [
        "set pagination off",
        "set confirm off",
        "tbreak *workload",
        "run",
        "set $return_pc = *(void **)$rsp",
        "tbreak *$return_pc",
        "commands",
        "silent",
        'printf "DONE\\n"',
        "end",
    ]
    for entry in record["leaves"].values():
        sym = entry["symbol"]
        if not re.fullmatch(r"__pare_\w+", sym):
            raise ValueError(sym)
        script += [
            f"tbreak {sym}",
            "commands",
            "silent",
            f'printf "HIT {sym}\\n"',
            "continue",
            "end",
        ]
    script.append("continue")
    commands = run / "hits.gdb"
    commands.write_text("\n".join(script) + "\n")
    hits = {}
    for case in CASES:
        out = sp.check_output(
            [
                "gdb",
                "-nx",
                "-q",
                "-batch",
                "-x",
                commands,
                "--args",
                elf,
                case,
                "1",
                run.parent / "data",
                run.parent / "sources",
            ],
            text=True,
            stderr=sp.STDOUT,
        )
        (run / f"{case}.trace").write_text(out)
        if not re.search(r"^DONE$", out, re.M) or "received signal" in out or "exited" in out:
            raise ValueError(out)
        hits[case] = re.findall(r"^HIT (\w+)", out, re.M)
        print(case, hits[case], flush=True)
    save(run / "hits.json", hits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("steps", nargs="*", default=["build", "ir", "trace", "wall"])
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    before = inventory(work, fetch=True)
    save(work / "revisions.json", before)
    if {"test", "build"}.intersection(args.steps):
        stage(work)
    for step in args.steps:
        if step == "test":
            upstream(work)
        elif step == "build":
            setup(work)
            for mode in ("profile", "wide"):
                builds(work, work / mode)
        elif step == "ir":
            measure_ir(work / "profile")
        elif step in ("trace", "wall"):
            for mode in ("profile", "wide"):
                (trace if step == "trace" else measure_wall)(work / mode)
        else:
            parser.error(f"unknown step {step}")
    if inventory(work) != before:
        raise RuntimeError("Train revisions changed")
