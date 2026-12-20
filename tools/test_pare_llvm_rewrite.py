#!/usr/bin/env python3
"""Offline LLVM integration, negative controls, upstream tests and paired timings.

Run with the reviewed Train checkouts next to this worktree. All Cargo products,
test writes, derived images, audit records and logs stay under target/.
"""
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
import subprocess
import tempfile
import zlib

import pare_cert_archive as archive
from pare_cargo_wrap import build_wrapper
from pare_wrap_gen import ASCII, HAM, ROOT, SCAN, digest, save

BIN = ROOT / "target/release"
FIX = ROOT / "tools/llvm_fixtures"
TRAIN = ROOT.parent / "targets"
PNG = TRAIN / "image-png"
BSTR = TRAIN / "bstr"
CPU = str(os.environ.get("BENCH_CPU", min(os.sched_getaffinity(0))))
FLAGS = ["-Copt-level=3", "-Ctarget-cpu=native", "-Zmin-function-alignment=64", "-Ccodegen-units=1"]
PREFIX = {SCAN + str(i) for i in range(1, 5)}
UNKNOWN = {ASCII, HAM, SCAN + "1", SCAN + "2"}


def clean():
    revs = {}
    for project in (BSTR, PNG):
        git = ["git", "-C", project]
        assert subprocess.check_output([*git, "status", "--porcelain"]) == b""
        subprocess.run([*git, "diff", "--exit-code", "HEAD"], check=True)
        revs[project.name] = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    return revs


def environment(out, name, mode, units=1):
    wrapper = BIN / "pare-rustc"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_") and k not in
           ("CARGO_ENCODED_RUSTFLAGS", "CARGO_ENCODED_RUSTDOCFLAGS", "RUSTC_WORKSPACE_WRAPPER")}
    env.update(PARE_ENABLE="0" if mode == "native" else "1", PARE_MODE="ir",
               PARE_ROUNDTRIP="1" if mode == "round" else "0", PARE_CRATES=name,
               PARE_CACHE=str(out.parent / "cache"), CARGO_TARGET_DIR=str(out), CARGO_PROFILE_RELEASE_DEBUG="0",
               RUSTC_WRAPPER=str(wrapper), RUSTFLAGS=" ".join(FLAGS[:-1] + [f"-Ccodegen-units={units}"]),
               RUSTDOCFLAGS=f"-Zunstable-options --test-builder-wrapper={wrapper}")
    return env


def cargo(out, project, name, mode, units=1):
    env = environment(out, name, mode, units)
    args = ["cargo", "build", "--offline", "--release"]
    out.mkdir()
    if project in (PNG, BSTR):
        args += ["--locked", "-p", name]
        if mode == "native":
            args += ["--lib"]
        else:
            args[1] = "test"
            scratch = out / "fixtures"
            (scratch / "target").mkdir(parents=True)
            for d in ["tests", "src"]:
                if (project / d).exists():
                    shutil.copytree(project / d, scratch / d)
            shutil.copy2(project / "Cargo.toml", scratch)
            env.update(PARE_TEST_CWD=str(scratch), CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER=str(
                ROOT / "benchmarks/ood_real_projects/fixture_runner.py"))
    log = out / "cargo.log"
    with log.open("w") as stream:
        rc = subprocess.run(args, cwd=project, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if rc.returncode:
        raise RuntimeError(f"{log}\n{log.read_text()[-3200:]}")
    if args[1] == "test":
        results = re.findall(r"test result: ok\. (\d+) passed; 0 failed; (\d+) ignored", log.read_text())
        passed, ignored = [sum(map(int, col)) for col in zip(*results)]
        assert passed == (118 if project == PNG else 244), results
        print(out.name, passed, "passed,", ignored, "ignored")
        return dict(passed=passed, ignored=ignored)


def library(out, name):
    lib, = (out / "release").rglob("lib" + name + "-*.rlib")
    return lib


def records(out, name, expected, units=1):
    lib = library(out, name)
    report = lib.with_name(lib.stem[3:] + ".pare-ir.json")
    modules = json.loads(report.read_bytes())["modules"]
    assert len(modules) == units
    sites = []
    for m in modules:
        if "compile_ns" not in m:
            assert units > 1 and not m["sites"]
            continue
        member = m["member"]
        assert digest(subprocess.check_output(["ar", "p", lib, member])) == m["object_sha256"]
        ir = Path(m["ir"])
        if units > 1:
            assert ir.with_suffix(".o").name == member
        if m["sites"]:
            rewritten = ir.with_suffix(".pare.ll").read_text()
            for site in m["sites"]:
                assert f"define internal fastcc " in rewritten
                assert re.search(r"^define internal fastcc .*?@" + re.escape(site["function"]) + r"\(",
                                 rewritten, re.M)
                if name == "png":
                    assert site["function"].endswith("3png6filter8unfilter")
                else:
                    assert site["function"].endswith(("internal_sub", "internal_hamming", "internal_ascii"))
                if "result" in site:
                    assert "[ %pare.res." in rewritten
                sites.append(site["cert"])
        print(out.name, member, {k[:-3] + "_ms": v / 1e6 for k, v in m.items() if k.endswith("_ns")})
    assert sorted(sites) == sorted(expected), sites
    if units > 1:
        assert sum(bool(m["sites"]) for m in modules) >= 2
    return modules


def audited(path, expected):
    proof = json.loads(Path(str(path) + ".pare-lock.json").read_bytes())
    assert proof["binary_sha256"] == digest(path.read_bytes())
    assert set(proof["leaves"]) == expected
    assert proof["leaves"] == archive.audit(path, archive.checked())
    if expected:
        disasm = subprocess.check_output(["objdump", "-d", path], text=True)
        for leaf in proof["leaves"].values():
            assert re.search(r"\bcall\s+[0-9a-f]+ <" + leaf["symbol"] + ">", disasm)
    return proof


def controls(root, module, binary, evidence):
    """Fail closed on stale/wrong edges, non-dominating SSA, and byte tampering."""
    ir = Path(module["ir"])
    source = ir.read_bytes()
    plan = json.loads(ir.with_suffix(".plan.json").read_bytes())
    path, out = root / "bad.json", root / "unchanged"
    out.write_bytes(b"unchanged")

    def reject(*args):
        p = subprocess.run([BIN / "pare-llvm", *args, "-o", out], capture_output=True)
        assert p.returncode > 0 and out.read_bytes() == b"unchanged", p
        return p.stderr

    bad = root / "bad.ll"
    bad.write_bytes(b"invalid")
    reject("compile-ll", bad)
    bad.write_text('target triple = "x86_64-unknown-linux-gnu"\n'
                   'define i64 @bad() {\nentry:\n br label %exit\nexit:\n'
                   ' %v = phi i64 [ 1, %exit ]\n ret i64 %v\n}\n')
    assert b"PHI" in reject("compile-ll", bad)
    site = next(s for s in plan["sites"] if s["cert"] == ASCII)
    for changes in [dict(preheader=site["exit"]), dict(cert="absent"), dict(threshold=0),
                    dict(args=site["args"][::-1]), dict(result="%missing"), dict(bad=1),
                    dict(args=[site["args"][0], site["result"]])]:
        save(path, dict(plan, sites=[{**site, **changes}]))
        msg = reject("rewrite-ll", ir, "--plan", path)
        if changes.get("args", [])[-1:] == [site["result"]]:
            assert b"dominate" in msg, msg
    save(path, dict(plan, input_sha256="0" * 64))
    reject("rewrite-ll", ir, "--plan", path)
    assert ir.read_bytes() == source
    # A private direct-return live-out without a preexisting exit PHI.
    direct = FIX / "count.ll"
    count = dict(function="count", cert="bytes:count_byte", args=["%p", "%n", "%key"],
                 threshold=64, preheader="pre", header="loop", exit="exit", result="%sum")
    save(path, dict(plan, input_sha256=digest(direct.read_bytes()), sites=[count]))
    subprocess.run([BIN / "pare-llvm", "rewrite-ll", direct, "--plan", path, "-o", out], check=True)
    assert "ret i64 %pare.merge.0" in out.read_text()
    for field, value in [("axioms", ["x"]), ("bytes_sha256", "0" * 64), ("abi_sig", "bad")]:
        data = json.loads(archive.STORE.read_bytes())
        data["certificates"][-1][field] = value
        save(path, data)
        try:
            archive.checked(path)
        except ValueError:
            continue
        raise AssertionError("accepted tampered certificate")
    data = bytearray(binary.read_bytes())
    data[evidence["leaves"][ASCII]["offset"]] ^= 1
    out.write_bytes(data)
    try:
        archive.audit(out, archive.checked())
    except ValueError as e:
        assert "linked bytes" in str(e)
    else:
        raise AssertionError("accepted tampered ELF")


def paired(exes, args=()):
    samples = defaultdict(lambda: defaultdict(list))
    for i in range(9):
        order = list(exes)
        if i % 2:
            order.reverse()
        for mode in order:
            lines = subprocess.check_output(["taskset", "-c", CPU, exes[mode], *args], text=True)
            for line in lines.splitlines():
                key, ns = line.rsplit(" ", 1)
                samples[key][mode].append(int(ns))
    result = {}
    for key, times in samples.items():
        assert set(times) == set(exes)
        med = {mode: statistics.median(seq) for mode, seq in times.items()}
        result[key] = dict(samples_ns=times, median_ns=med,
                           speedup={k: med["native"] / t for k, t in med.items() if k != "native"})
        print(key, med, {k: round(x, 4) for k, x in result[key]["speedup"].items()})
    return result


def synthetic(root):
    crate = root / "unknown_crate"
    (crate / "src").mkdir(parents=True)
    (crate / "Cargo.toml").write_text('[workspace]\n[package]\nname="unknown_crate"\nversion="0.0.0"\nedition="2021"\n')
    shutil.copyfile(FIX / "unknown.rs", crate / "src/lib.rs")
    shutil.copyfile(FIX / "check.rs", crate / "src/main.rs")
    result, exes = {}, {}
    for mode in ("native", "ir", "multi"):
        out = root / ("unknown-" + mode)
        units = 4 if mode == "multi" else 1
        cargo(out, crate, crate.name, mode, units)
        exe = out / "release" / crate.name
        subprocess.run([exe, "check"], check=True)
        if mode != "multi":
            exes[mode] = exe
        if mode != "native":
            modules = records(out, crate.name, UNKNOWN, units)
            lock, = (out / "release").rglob("unknown_crate.pare-lock.json")
            proof = audited(lock.with_name(crate.name), UNKNOWN)
            assert digest(exe.read_bytes()) == proof["binary_sha256"]
            result[mode] = dict(modules=modules, audit=proof)
            if mode == "ir":
                controls(root, modules[0], exe, proof)
    # Direct executable codegen, private generic monomorphizations and
    # preheaders with the loop on the true edge. No rlib in this link.
    generic = root / "generic"
    subprocess.run([BIN / "pare-rustc", "rustc", "--edition=2021", "--crate-name=generic",
                    "--crate-type=bin", *FLAGS, FIX / "generic.rs", "-o", generic],
                   env=environment(root / "direct", "generic", "ir"), check=True)
    subprocess.run([generic], check=True)
    result["generic"] = audited(generic, PREFIX)
    result["bench"] = paired(exes)
    assert all(t["speedup"]["ir"] > 1 for t in result["bench"].values())
    return result


def filters(path):
    data = path.read_bytes()
    w, h = struct.unpack(">II", data[16:24])
    assert data[24] == 8 and data[28] == 0
    bpp = {0: 1, 2: 3, 3: 1, 6: 4}[data[25]]
    pos, compressed = 8, bytearray()
    while pos < len(data):
        n = int.from_bytes(data[pos:pos+4], "big")
        if data[pos+4:pos+8] == b"IDAT":
            compressed += data[pos+8:pos+8+n]
        pos += 12 + n
    raw = zlib.decompress(compressed)
    assert len(raw) == (1 + w*bpp)*h
    return dict(width=w, height=h, bpp=bpp, sub_rows=raw[::1+w*bpp].count(1), sha256=digest(data))


def upstream(root, project, name):
    result, exes = {}, {}
    for mode in (("native", "round", "ir") if name == "png" else ("native", "round")):
        out = root / (name + "-" + mode)
        tests = cargo(out, project, name, mode)
        lib = library(out, name)
        expected = PREFIX if mode == "ir" else set()
        # Use the exact rlib(s) tested by Cargo, including its dependency set.
        exe = out / "decoder_probe"
        env = environment(out, name, mode)
        paths = sorted({p.parent for p in (out / "release").rglob("*.rlib")})
        subprocess.run([BIN / "pare-rustc", "rustc", "--edition=2021", "--crate-name=decoder_probe",
                        "--crate-type=bin", *FLAGS, FIX / f"{name}.rs", "--extern", f"{name}={lib}",
                        *(f"-Ldependency={p}" for p in paths), "-o", exe], env=env, check=True)
        exes[mode] = exe
        if mode != "native":
            result[mode] = dict(tests=tests, modules=records(out, name, expected), audit=audited(exe, expected))
            # Library unit tests build a separate executable directly from src/lib.rs.
            harness, = (out / "release").rglob(f"{name}-*.pare-lock.json")
            unit = harness.with_name(harness.name.removesuffix(".pare-lock.json"))
            result[mode]["harness"] = audited(unit, expected)
    if name == "png":
        images = sorted((project / "tests/benches").glob("*.png"))
        assert len(images) == 15
        source, = (p for p in images if p.name == "Exoplanet_Phase_Curve_(Diagram).png")
        subprocess.run([exes["native"], "sub", source], cwd=root, check=True)
        result["filters"] = {p.name: filters(p) for p in images}
        result["derived"] = {}
        for suffix, stride in (("rgb", 3), ("rgba", 4)):
            path = root / f"sub-{suffix}.png"
            stats = filters(path)
            assert stats["bpp"] == stride and stats["sub_rows"] == stats["height"]
            result["derived"][suffix] = stats
            images.append(path)
        hashes = {mode: digest(subprocess.check_output([exe, "check", *images])) for mode, exe in exes.items()}
        assert len(set(hashes.values())) == 1, hashes
        result["pixel_sha256"] = hashes["native"]
        result["bench"] = paired(exes, ["time", *images])
        result["originals_ns"] = {mode: sum(result["bench"][p.name]["median_ns"][mode] for p in images[:-2])
                                  for mode in exes}
        print("15 original files, sum of per-file medians", result["originals_ns"])
    else:
        result["bench"] = paired(exes)
    return result


def main():
    build_wrapper()
    root = Path(tempfile.mkdtemp(prefix="llvm-", dir=ROOT / "target"))
    print("evidence", root)
    result = dict(train=clean(), flags=FLAGS, cpu=CPU, rustc=subprocess.check_output(["rustc", "-vV"], text=True))
    try:
        result["synthetic"] = synthetic(root)
        result["bstr"] = upstream(root, BSTR, "bstr")
        result["png"] = upstream(root, PNG, "png")
    finally:
        save(root / "results.json", result)
        assert clean() == result["train"]
    print("PASS", root / "results.json")


if __name__ == "__main__":
    main()
