#!/usr/bin/env python3
"""Train-50 only. Disposable source copies, isolated target directories."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess as sp
import sys
import tarfile
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT.parent
# Harvest-only sources, pinned to the commits in the Train-25 manifests.
ARCHIVES = {
    "bstr": ("BurntSushi/bstr", "bstr"),
    "rust-bio": ("rust-bio/rust-bio", "bio"),
    "needletail": ("onecodex/needletail", "needletail"),
    "rust-csv": ("BurntSushi/rust-csv", "csv"),
    "lz4_flex": ("PSeitz/lz4_flex", "lz4_flex"),
    "roaring-rs": ("RoaringBitmap/roaring-rs", "roaring"),
    "image-png": ("image-rs/image-png", "png"),
    "arrow-rs": ("apache/arrow-rs", "arrow-arith"),
    "candle": ("huggingface/candle", "candle-core"),
}
ARMS = ("native", "roundtrip", "inline", "combined", "wide")


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def environment(work, arm, crates, target):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_")}
    env.update(
        CARGO_TARGET_DIR=str(target),
        RUSTFLAGS="-Ctarget-cpu=native",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="1",
        CARGO_PROFILE_RELEASE_LTO="off",
        RUSTC_WRAPPER="",
        RUST_TEST_THREADS="2",
    )
    if arm != "native":
        env.update(
            RUSTC_WRAPPER=str(ROOT / "target/release/pare-rustc"),
            PARE_MODE="ir",
            PARE_ENABLE="1",
            PARE_STRICT="1",
            PARE_SIMD="0",
            PARE_BCE=str(int(arm == "combined")),
            PARE_CACHE=str(work / "cache"),
            PARE_CRATES=crates,
            PARE_PYTHON=sys.executable,
            PARE_INLINE_VEC=str(int(arm != "roundtrip")),
            PARE_INLINE_VEC_WIDTH="256" if arm == "wide" else "128",
            PARE_ROUNDTRIP=str(int(arm == "roundtrip")),
        )
    return env


def checkouts():
    for group in ("train_targets", "train50_extra"):
        for d in sorted((TRAIN / group).iterdir()):
            if (d / "Cargo.toml").exists():
                yield d


def clean():
    revisions = {}
    for d in checkouts():
        status = sp.check_output(["git", "-C", d, "status", "--porcelain", "-uall"])
        if status:
            raise RuntimeError((d, status))
        revisions[d.name] = sp.check_output(
            ["git", "-C", d, "rev-parse", "HEAD"], text=True
        ).strip()
    return revisions


def prepare(work):
    folder = work / "sources"
    folder.mkdir(parents=True, exist_ok=True)
    revs = clean()
    packages = {}
    for src in checkouts():
        path = folder / src.name
        if not path.exists():
            shutil.copytree(
                src, path, symlinks=True, ignore=shutil.ignore_patterns(".git", "target")
            )
        info = tomllib.loads((path / "Cargo.toml").read_text())
        packages[src.name] = info.get("package", {}).get("name", src.name)
    tests = folder / "yaml-rust2/tests/yaml-test-suite"
    if not (tests / "src").exists():
        rev = sp.check_output(
            [
                "git",
                "-C",
                TRAIN / "train50_extra/yaml-rust2",
                "ls-tree",
                "HEAD",
                "tests/yaml-test-suite",
            ],
            text=True,
        ).split()[2]
        archive = work / "yaml-data.tar.gz"
        sp.run(
            [
                "curl",
                "-fsSL",
                "-o",
                archive,
                f"https://codeload.github.com/yaml/yaml-test-suite/tar.gz/{rev}",
            ],
            check=True,
        )
        with tarfile.open(archive) as tf:
            tf.extractall(work, filter="data")
        shutil.copytree(work / ("yaml-test-suite-" + rev), tests, dirs_exist_ok=True)
    header = folder / "qoi/ext/qoi/qoi.h"
    if not header.exists():
        rev = sp.check_output(
            ["git", "-C", TRAIN / "train_targets/qoi", "ls-tree", "HEAD", "ext/qoi"], text=True
        ).split()[2]
        sp.run(
            [
                "curl",
                "-fsSL",
                "-o",
                header,
                f"https://raw.githubusercontent.com/phoboslab/qoi/{rev}/qoi.h",
            ],
            check=True,
        )
    for name, (repo, package) in ARCHIVES.items():
        inputs = TRAIN / "train25_harvest" / name / "monomorph/inputs.json"
        rev = json.loads(inputs.read_bytes())["rev"]
        assert re.fullmatch("[a-f0-9]{40}", rev)
        path = folder / name
        if not path.exists():
            archive = work / (name + ".tar.gz")
            sp.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "-o",
                    archive,
                    f"https://codeload.github.com/{repo}/tar.gz/{rev}",
                ],
                check=True,
            )
            with tarfile.open(archive) as tf:
                top = tf.next().name
                assert top.endswith("-" + rev) and "/" not in top
                tf.extractall(folder, filter="data")
                (folder / top).rename(path)
        revs[name], packages[name] = rev, package
    save(work / "revisions.json", revs)
    save(work / "packages.json", packages)


def summary(target, crate, exclude=()):
    reports = [
        p
        for p in target.rglob("*.pare-ir.json")
        if p not in exclude and p.name.split("-")[0] == crate.replace("-", "_")
    ]
    modules = [m for p in reports for m in json.loads(p.read_bytes())["modules"]]
    counts = {
        k: sum(m.get(k, 0) for m in modules)
        for k in (
            "mir_slices_matched",
            "assumes_proved_unsat",
            "functions_vectorized",
            "vector_loops_added",
            "early_exit_loops",
            "single_exit_loops",
            "locals_matched",
            "bce_sites_count",
            "inline_vec_ns",
        )
    }
    return dict(
        counts,
        reports=[str(p) for p in reports],
        skipped=[m["inline_vec_skipped"] for m in modules if m.get("inline_vec_skipped")],
        winners=[
            s for m in modules for s in m.get("inline_vec_functions", []) if s["vector_loops_added"]
        ],
    )


def require_success(folder, names):
    failures = []
    for name in names:
        for arm in ("inline", "combined"):
            report = folder / f"{name}.{arm}.json"
            if json.loads(report.read_bytes())["status"]:
                failures.append(str(report))
    if failures:
        raise RuntimeError(f"failed cargo runs: {failures}")


def sweep(work, workers, selected):
    packages = json.loads((work / "packages.json").read_bytes())
    results = work / "sweep"
    results.mkdir(exist_ok=True)
    order = "pulldown-cmark roxmltree http nom yaml-rust2 semver needletail bstr yazi fdeflate calamine image-webp num-bigint tiny-skia rust-bio rust-csv".split()
    names = selected or order + [k for k in packages if k not in order]

    def run(index):
        for name in names[index::workers]:
            pkg = packages[name]
            for arm in ("inline", "combined"):
                log = results / f"{name}.{arm}.log"
                output = log.with_suffix(".json")
                if output.exists() and json.loads(output.read_bytes())["status"] == 0:
                    continue
                target = work / f"sweep-{index if not selected else name}-{arm}"
                env = environment(work, arm, pkg, target)
                row = {}
                with log.open("w") as f:
                    for stage, cmd in (("build", ["build", "--lib"]), ("tests", ["test", "--lib"])):
                        start = time.monotonic()
                        rc = sp.call(
                            ["cargo", *cmd, "--offline", "--release", "-j", "3", "-p", pkg],
                            env=env,
                            cwd=work / "sources" / name,
                            stdout=f,
                            stderr=sp.STDOUT,
                        )
                        row[stage] = dict(summary(target, pkg), seconds=time.monotonic() - start)
                        if rc:
                            break
                text = log.read_text(errors="replace")
                row.update(
                    status=rc,
                    passed=sum(map(int, re.findall(r"test result: .*? (\d+) passed", text))),
                    failed=sum(map(int, re.findall(r"(\d+) failed;", text))),
                )
                save(output, row)
                print(
                    name, arm, rc, row["passed"], row["build"]["functions_vectorized"], flush=True
                )

    try:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(run, range(workers)))
        require_success(results, names)
    finally:
        save(work / "clean.json", clean())


# The harness calls public APIs. Only the upstream dependency crates are
# eligible for rewriting. Keep calibration, data generation and the full
# output digest outside the timed and profiled region.
DEPENDENCIES = {
    "pulldown-cmark": "pulldown-cmark/pulldown-cmark",
    "calamine": "calamine",
    "bio": "rust-bio",
    "num-bigint": "num-bigint",
    "roxmltree": "roxmltree",
    "yaml-rust2": "yaml-rust2",
    "http": "http",
    "nom": "nom",
    "image-webp": "image-webp",
    "fdeflate": "fdeflate",
    "base64": "rust-base64",
}
CASES = {
    "markdown": 2,
    "references": 128,
    "metadata": 4,
    "gff32": 128,
    "gff4096": 16,
    "suffix": 2,
    "be32": 512,
    "le4096": 16,
    "formula": 128,
    "xml": 1,
    "yaml": 2,
    "header": 1024,
    "nom": 128,
    "deflate": 4,
    "webp": 2,
    "base64": 16,
    "gff16": 128,
    "gff64": 128,
}

MAIN = r"""
use std::{hint::black_box as bb,time::Instant};
use bio::io::gff::{GffType,Writer,Record};
fn digest(s:&[u8])->u64 {
    s.iter().fold(0xcbf29ce484222325u64,|a,&b|(a^b as u64).wrapping_mul(0x100000001b3))
}
#[no_mangle] #[inline(never)]
pub fn workload(f:&mut dyn FnMut(),n:usize){
    for _ in 0..n { f() }
}
fn run<T>(n:usize, mut compute:impl FnMut()->T, output:impl Fn(T)->u64){
    let start=Instant::now();
    workload(&mut || {bb(compute());},n);
    let ns=start.elapsed().as_nanos();
    let hash=output(compute());
    println!("{} {:016x}",ns,hash);
}
fn main(){
    let args:Vec<_>=std::env::args().collect();
    let n=args[2].parse().unwrap();
    match &*args[1] {
        "markdown"|"metadata"=>{
            use pulldown_cmark::{Parser,Options};
            let text=if args[1]=="markdown"{
                std::fs::read_to_string(&args[3]).unwrap()
            }else{
                let spaces=" ".repeat(128);
                format!("---\ntitle: Report\n---{spaces}\n\n# A\n\n{}",
                        format!("* item\n{spaces}\n* another\n\n").repeat(64))
            };
            run(n,||{
                let mut html=String::new();
                pulldown_cmark::html::push_html(&mut html,Parser::new_ext(bb(&text),Options::all()));
                html
            },|s|digest(s.as_bytes()));
        },
        "gff16"|"gff32"|"gff64"|"gff4096"=>{
            let len=args[1][3..].parse().unwrap();
            let mut r=Record::new();
            *r.seqname_mut()="chr1".into();
            *r.source_mut()="a".repeat(len);
            *r.feature_type_mut()="exon".into();
            *r.start_mut()=1;
            *r.end_mut()=124;
            r.attributes_mut().insert("Name".into(),"A".repeat(len));
            run(n,||{
                let mut out=Vec::new();
                Writer::new(&mut out,GffType::GFF3).write(bb(&r)).unwrap();
                out
            },|v|digest(&v));
        },
        "suffix"=>{
            let dna=b"ACGTGATAGCTGAGGAC".repeat(128);
            let mut s=dna; s.push(b'$');
            run(n,||bio::data_structures::suffix_array::suffix_array(bb(&s)),
                |v|digest(&v.iter().flat_map(|x|x.to_le_bytes()).collect::<Vec<_>>()));
        },
        "be32"|"le4096"=>{
            let len=args[1][2..].parse().unwrap();
            let s:Vec<u8>=(0..len).map(|i|((i*31+7)%16) as u8).collect();
            let f=if args[1]=="be32"{num_bigint::BigUint::from_radix_be}
                  else{num_bigint::BigUint::from_radix_le};
            run(n,||f(bb(&s),16).unwrap(), |x|digest(&x.to_bytes_le()));
        },
        "formula"=>run(n,||calamine::expand_shared_formula(
            bb("SUM($A2:$XFD2)+AVERAGE(B3:C9)-$C$1"),(1,0),(17,0)).unwrap(),
            |f|digest(f.as_bytes())),
        "xml"=>{
            let xml=std::fs::read_to_string(&args[3]).unwrap();
            run(n,||roxmltree::Document::parse_with_options(bb(&xml),roxmltree::ParsingOptions{allow_dtd:true,..Default::default()}).unwrap(),|doc|{
                let mut s=String::new();
                for node in doc.descendants(){
                    s.push_str(node.tag_name().name());s.push_str(node.text().unwrap_or(""));
                    for a in node.attributes(){s.push_str(a.name());s.push_str(a.value())}
                }
                digest(s.as_bytes())
            });
        },
        "yaml"=>{
            let s=" - {service: search, ports: [80, 443], enabled: true}\n".repeat(64);
            run(n,||yaml_rust2::YamlLoader::load_from_str(bb(&s)).unwrap(),
                |v|digest(format!("{v:?}").as_bytes()));
        },
        "header"=>{
            let s="x-request-client-trace-".repeat(4);
            run(n,||http::HeaderName::from_lowercase(bb(s.as_bytes())).unwrap(),
                |h|digest(h.as_str().as_bytes()));
        },
        "nom"=>{
            let s="request_".repeat(128)+"=value";
            run(n,||nom::bytes::complete::take_till1::<_,_,nom::error::Error<_>>(
                |c|c=='=')(bb(&*s)).unwrap(), |(r,t)|digest(r.as_bytes())^digest(t.as_bytes()));
        },
        "deflate"|"webp"|"base64"=>{
            let pixels:Vec<u8>=(0..128*128).map(|i|((i/128) ^ (i/16)) as u8).collect();
            if args[1]=="base64" {
                use base64::Engine;
                let engine=base64::engine::general_purpose::STANDARD;
                let text=engine.encode(&pixels);
                run(n,||engine.decode(bb(&text)).unwrap(),|v|digest(&v));
            } else if args[1]=="deflate" {
                run(n,||fdeflate::compress_to_vec_with_level(bb(&pixels),6),|v|digest(&v));
            } else {
                run(n,||{
                    let mut out=Vec::new();
                    image_webp::WebPEncoder::new(&mut out)
                        .encode(bb(&pixels),128,128,image_webp::ColorType::L8).unwrap();
                    out
                },|v|digest(&v));
            }
        },
        _=>unreachable!()
    }
}
"""


def build(work, workers, selected):
    folder = work / "harness"
    (folder / "src").mkdir(parents=True, exist_ok=True)
    manifest = '[package]\nname="ivbench"\nversion="0.1.0"\nedition="2021"\n[dependencies]\n'
    for crate, source in DEPENDENCIES.items():
        manifest += f'{crate}={{path="{work / "sources" / source}"}}\n'
    (folder / "Cargo.toml").write_text(manifest)
    (folder / "src/main.rs").write_text(MAIN)
    sp.run(["cargo", "generate-lockfile", "--offline"], cwd=folder, check=True)

    def compile_arm(arm):
        target = work / ("bench-" + arm)
        env = environment(work, arm, ",".join(DEPENDENCIES), target)
        env["RUSTFLAGS"] += " -Ctarget-feature=-gfni,-avxvnni"
        start = time.monotonic()
        with (work / (arm + ".build")).open("w") as log:
            sp.run(
                ["cargo", "build", "--release", "--locked", "--offline", "-j", "4"],
                cwd=folder,
                env=env,
                check=True,
                stdout=log,
                stderr=sp.STDOUT,
            )
        elf = target / "release/ivbench"
        result = dict(
            seconds=time.monotonic() - start,
            sha256=hashlib.sha256(elf.read_bytes()).hexdigest(),
            crates={c: summary(target, c) for c in DEPENDENCIES},
        )
        save(work / (arm + ".json"), result)
        print(arm, result["seconds"], flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(compile_arm, selected or ARMS))


def identity(work):
    """Compare the full object member, including sections and string tables."""

    def members(arm, crate):
        root = work / ("bench-" + arm) / "release"
        (lib,) = root.rglob("lib" + crate.replace("-", "_") + "-*.rlib")
        names = sp.check_output(["ar", "t", lib], text=True).splitlines()
        return {
            n: hashlib.sha256(sp.check_output(["ar", "p", lib, n])).hexdigest()
            for n in names
            if n.endswith(".rcgu.o")
        }

    rows = []
    for arm in ("inline", "combined", "wide"):
        counts = json.loads((work / (arm + ".json")).read_bytes())["crates"]
        for name, crate in counts.items():
            ref, cur = members("native", name), members(arm, name)
            assert crate["reports"] and ref and ref.keys() == cur.keys(), (arm, name)
            for report in crate["reports"]:
                for m in json.loads(Path(report).read_bytes())["modules"]:
                    if "object_sha256" not in m:
                        member = m["member"]
                        rows.append(
                            dict(
                                arm=arm,
                                crate=name,
                                member=member,
                                native=ref[member],
                                actual=cur[member],
                            )
                        )
    save(work / "identity.json", rows)
    failed = [r for r in rows if r["actual"] != r["native"]]
    if failed or not rows:
        raise RuntimeError(("native object mismatch", failed))
    print(len(rows), "identical native objects")


def control(work):
    """Re-run the passes on exactly the winning functions without any injection."""
    sys.path.insert(0, str(ROOT / "tools"))
    import pare_inline_vec as vec

    results = {}
    for crate in json.loads((work / "inline.json").read_bytes())["crates"].values():
        for report in crate["reports"]:
            for module in json.loads(Path(report).read_bytes())["modules"]:
                symbols = {
                    s["function"]
                    for s in module.get("inline_vec_functions", ())
                    if s["vector_loops_added"]
                }
                if not symbols:
                    continue
                raw = Path(module["ir"]).read_bytes()
                for pipeline in (
                    vec.PASSES,
                    "loop-simplify,loop-mssa(licm),gvn," + vec.PASSES,
                    "loop-vectorize",
                ):
                    with vec.llvm.module(raw) as mod:
                        vec._optimize(mod, symbols, pipeline, 128, live=True)
                        for symbol in sorted(symbols):
                            ref = vec._api().GetNamedFunction(mod, symbol.encode())
                            results.setdefault(symbol, {})[pipeline] = vec._vectors(
                                vec.llvm.printed(ref)
                            )
    save(work / "control.json", results)


def sample(work, arm, case, count, profile):
    exe = work / ("bench-" + arm) / "release/ivbench"
    path = "pulldown-cmark/README.md" if case == "markdown" else "roxmltree/benches/attributes.xml"
    args = [case, str(count), work / "sources" / path]
    if case == "references":
        # Link definitions with a title and trailing whitespace reach
        # the out-of-line blank-line scanner in the optimized parser.
        fixture = work / "one-reference.md"
        if not fixture.exists():
            # One key avoids randomized collision costs in the reference map.
            fixture.write_text('[intro]: /intro "Introduction"' + " " * 128 + "\n\n[intro]\n")
        args = ["markdown", str(count), fixture]
    if profile:
        dst = work / ("profile-" + case)
        shutil.copyfile(exe, dst)
        dst.chmod(0o755)
        cg = work / f"{arm}-{case}.cg"
        cmd = [
            "valgrind",
            "--tool=callgrind",
            "--quiet",
            "--collect-atstart=no",
            "--toggle-collect=workload",
            f"--callgrind-out-file={cg}",
            dst,
            *args,
        ]
    else:
        cmd = ["taskset", "-c", "0", exe, *args]
    ns, checksum = sp.check_output(cmd, text=True).split()
    if profile:
        return int(re.search(r"^summary: (\d+)", cg.read_text(), re.M)[1]), checksum
    return int(ns) / count, checksum


def instructions(work, workers, selected):
    def profile(case):
        count = CASES[case]
        runs = []
        for _ in range(2):
            runs.append({a: sample(work, a, case, count, True) for a in ARMS})
        values = {a: x for a, (x, _) in runs[0].items()}
        hashes = {h for row in runs for x, h in row.values()}
        if len(hashes) != 1 or min(values.values()) <= 0:
            raise ValueError((case, runs))
        row = dict(
            count=count,
            Ir=values,
            checksum=hashes.pop(),
            repeat=runs[1],
            deterministic=runs[0] == runs[1],
        )
        print(case, row["deterministic"], values, flush=True)
        save(work / f"{case}.ir.json", row)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(profile, selected or CASES))
    rows = {
        c: json.loads((work / f"{c}.ir.json").read_bytes())
        for c in CASES
        if (work / f"{c}.ir.json").exists()
    }
    save(work / "ir.json", rows)
    if unstable := [k for k, row in rows.items() if not row["deterministic"]]:
        raise RuntimeError(f"nonrepeatable Ir: {unstable}")


def courtesy():
    last = 0
    while True:
        ps = sp.check_output(["ps", "aux"], text=True)
        if not re.search(r"x86opt_bench|taskset -c 0(?:\s|$)", ps, re.M):
            return
        if time.monotonic() - last >= 60:
            print("waiting for CPU 0", flush=True)
            last = time.monotonic()
        time.sleep(0.5)


def wall(work, selected):
    ir = json.loads((work / "ir.json").read_bytes())
    results = {}
    if selected and (work / "wall.json").exists():
        results = json.loads((work / "wall.json").read_bytes())

    def stats(values):
        lo, med, hi = statistics.quantiles(values, n=4, method="inclusive")
        return dict(q1=lo, median=med, q3=hi)

    for case in selected or CASES:
        courtesy()
        n = ir[case]["count"]
        while True:
            ns, _ = sample(work, "native", case, n, False)
            if ns * n >= 5_000_000:
                break
            n *= min(64, max(2, round(12_000_000 / (ns * n))))
        for a in ARMS:
            sample(work, a, case, n, False)
        rounds = []
        for r in range(22):
            courtesy()
            order = ARMS[r % len(ARMS) :] + ARMS[: r % len(ARMS)]
            row = {}
            for a in (order if r % 2 == 0 else reversed(order)):
                row[a], check = sample(work, a, case, n, False)
                if check != ir[case]["checksum"]:
                    raise ValueError((case, a, check))
            rounds.append(row)
        times = {a: stats([r[a] for r in rounds]) for a in ARMS}
        ratios = {
            base: {a: stats([r[base] / r[a] for r in rounds]) for a in ARMS}
            for base in ("native", "roundtrip", "wide")
        }
        results[case] = dict(count=n, rounds=rounds, ns=times, ratios=ratios)
        print(case, {a: round(t["median"], 2) for a, t in times.items()}, flush=True)
        save(work / "wall.json", results)


def upstream(work, workers, selected):
    """Run the complete package test commands on the cached sweep artifacts."""
    folder = work / "upstream"
    folder.mkdir(exist_ok=True)
    packages = json.loads((work / "packages.json").read_bytes())
    names = (
        selected
        or "semver pulldown-cmark roxmltree num-bigint calamine http yaml-rust2 nom needletail yazi fdeflate tiny-skia image-webp rust-bio rust-csv bstr rmp rust-snappy qoi clap".split()
    )

    def test(name):
        pkg = packages[name]
        for arm in ("inline", "combined"):
            tag = f"{name}.{arm}"
            previous = json.loads((work / "sweep" / (tag + ".json")).read_bytes())
            path = Path((previous["build"]["reports"] or previous["tests"]["reports"])[0])
            target = next(d.parent for d in path.parents if d.name == "release")
            env = environment(work, arm, pkg, target)
            if name == "clap":
                # The upstream builder tests assert debug-only panics.
                # Snapbox otherwise finds the enclosing Pare manifest.
                env.update(
                    CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS="true",
                    CARGO_INCREMENTAL="0",
                    CARGO_PROFILE_DEV_CODEGEN_UNITS="1",
                    CARGO_RUSTC_CURRENT_DIR=str(work / "sources" / name),
                )
            if name == "rust-csv":
                # Upstream searches current_exe's ancestors for "debug"
                # even in release. Execute the same ELF under that name.
                compat = target / "fixture/debug"
                compat.mkdir(exist_ok=True, parents=True)
                examples = compat / "examples"
                if not examples.exists():
                    examples.symlink_to(target / "release/examples", target_is_directory=True)
                runner = compat / "run.py"
                runner.write_text("""#!/usr/bin/env python3
import os, shutil, sys
from pathlib import Path
if not Path(sys.argv[1]).name.startswith("tests-"):
    os.execv(sys.argv[1],sys.argv[1:])
exe=Path(__file__).parent/Path(sys.argv[1]).name
shutil.copy2(sys.argv[1],exe)
os.execv(exe,[str(exe),*sys.argv[2:]])
""")
                runner.chmod(0o755)
                env["CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER"] = str(runner)
            log = folder / (tag + ".log")
            with log.open("w") as stream:
                status = sp.call(
                    ["cargo", "test", "--offline", "--release", "-j", "3", "-p", pkg],
                    cwd=work / "sources" / name,
                    env=env,
                    stdout=stream,
                    stderr=sp.STDOUT,
                )
            text = log.read_text(errors="replace")
            tally = [
                sum(map(int, re.findall(r"(\d+) " + word + "[;.]", text)))
                for word in ("passed", "failed", "ignored")
            ]
            print(tag, status, tally, flush=True)
            save(folder / (tag + ".json"), dict(status=status, tests=tally))

    try:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(test, names))
        require_success(folder, names)
    finally:
        save(work / "clean.json", clean())


def library_audit(work, workers, selected):
    """Rebuild just the package with warm dependencies, including rlib
    for packages that otherwise request a combined cdylib and rlib."""
    folder = work / "libraries"
    folder.mkdir(exist_ok=True)
    packages = json.loads((work / "packages.json").read_bytes())

    def run(name):
        pkg = packages[name]
        for arm in ("inline", "combined"):
            tag = f"{name}.{arm}"
            result = folder / (tag + ".json")
            if result.exists():
                continue
            old = work / "sweep" / (tag + ".json")
            if not old.exists():
                continue
            previous = json.loads(old.read_bytes())
            if previous["status"]:
                continue
            build = previous["build"]
            path = Path((build["reports"] or previous["tests"]["reports"])[0])
            target = next(d.parent for d in path.parents if d.name == "release")
            env = environment(work, arm, pkg, target)
            before = set(target.rglob("*.pare-ir.json"))
            units = "32" if build["skipped"] else "1"
            start = time.monotonic()
            with (folder / (tag + ".log")).open("w") as stream:
                rc = sp.call(
                    [
                        "cargo",
                        "rustc",
                        "--offline",
                        "--release",
                        "-j",
                        "2",
                        "--lib",
                        "--crate-type",
                        "rlib",
                        "-p",
                        pkg,
                        "--",
                        "-Copt-level=3",
                        "-Ccodegen-units=" + units,
                    ],
                    cwd=work / "sources" / name,
                    env=env,
                    stdout=stream,
                    stderr=sp.STDOUT,
                )
            row = summary(target, pkg, before)
            row["seconds"] = time.monotonic() - start
            print(tag, rc, row["mir_slices_matched"], row["functions_vectorized"], flush=True)
            if rc or len(row["reports"]) != 1:
                raise RuntimeError((tag, rc, row["reports"]))
            save(result, row)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, selected or packages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=[
            "prepare",
            "sweep",
            "libraries",
            "upstream",
            "build",
            "identity",
            "control",
            "ir",
            "wall",
        ],
    )
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--only", nargs="+")
    opts = parser.parse_args()
    work = opts.work.resolve()
    if opts.mode == "prepare":
        prepare(work)
    elif opts.mode == "sweep":
        sweep(work, opts.workers, opts.only)

    elif opts.mode == "build":
        build(work, opts.workers, opts.only)
    elif opts.mode == "identity":
        identity(work)
    elif opts.mode == "control":
        control(work)
    elif opts.mode == "ir":
        instructions(work, opts.workers, opts.only)
    elif opts.mode == "wall":
        wall(work, opts.only)
    elif opts.mode == "upstream":
        upstream(work, opts.workers, opts.only)
    elif opts.mode == "libraries":
        library_audit(work, opts.workers, opts.only)
