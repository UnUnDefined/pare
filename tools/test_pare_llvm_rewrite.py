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
import sys
import tempfile
import unittest
from unittest import mock
import zlib

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import pare_cert_archive as archive
import pare_llvm_driver as driver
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
    env.update(PARE_PYTHON=sys.executable, PARE_STRICT="1", PARE_PLANNER="witness",
               PARE_ENABLE="0" if mode == "native" else "1", PARE_MODE="ir",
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
        if "object_sha256" not in m:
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


TRIPLE = 'target triple = "x86_64-unknown-linux-gnu"\n'
DELIM = "bytes:find_first_delim1"


def split_site(name, cert, args, early, normal, **kwargs):
    return dict(function=name, cert=cert, args=args, threshold=64, preheader="entry",
                header="loop", exit="done", exit_mode="split_ult_len", early_exit="hit",
                early_incoming=early, normal_incoming=normal, **kwargs)


def search(name, literal, pointer):
    needle = "32" if literal else "%delim"
    arg = "const:i8:32" if literal else "%delim"
    ty = "ptr" if pointer else "i64"
    hit = "%addr" if pointer else "%i"
    end = "%end" if pointer else "%next"
    site = split_site(name, DELIM, ["%p", "%n", arg],
                      {hit: "$result_ptr" if pointer else "$result"},
                      {"%missing": "$end_ptr" if pointer else "%n", "%tag": "const:u32:0"})
    if pointer:
        site["base_ptr"] = "%p"
    return f"""
define {ty} @{name}(ptr %p, i64 %n, i8 %delim) {{
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %zero, label %loop
zero:
  ret {ty} {"%p" if pointer else "0"}
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %step ]
  %addr = getelementptr inbounds i8, ptr %p, i64 %i
  %v = load i8, ptr %addr
  %found = icmp eq i8 %v, {needle}
  br i1 %found, label %hit, label %step
step:
  %next = add i64 %i, 1
  %end = getelementptr inbounds i8, ptr %p, i64 %next
  %stop = icmp eq i64 %next, %n
  br i1 %stop, label %done, label %loop
hit:
  br label %return
return:
  ret {ty} {hit}
done:
  %missing = phi {ty} [ {end}, %step ]
  %tag = phi i32 [ 0, %step ]
  ret {ty} %missing
}}
""", site


def checked(name, op):
    site = split_site(name, "checked:" + name, ["%a", "%b", "%dst", "%n"],
                      {"%overflow": "$result"}, {"%next": "$result"},
                      disjoint_pairs=[dict(a_ptr="%dst", b_ptr=p, len="%n", elem_bytes=4)
                                      for p in ("%a", "%b")])
    return f"""
declare {{i32, i1}} @llvm.{op}.with.overflow.i32(i32, i32)
define i64 @{name}(ptr %a, ptr %b, ptr %dst, i64 %n) {{
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %zero, label %loop
zero:
  ret i64 0
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %step ]
  %ap = getelementptr i32, ptr %a, i64 %i
  %bp = getelementptr i32, ptr %b, i64 %i
  %x = load i32, ptr %ap
  %y = load i32, ptr %bp
  %op = call {{i32, i1}} @llvm.{op}.with.overflow.i32(i32 %x, i32 %y)
  %bad = extractvalue {{i32, i1}} %op, 1
  br i1 %bad, label %hit, label %step
step:
  %v = extractvalue {{i32, i1}} %op, 0
  %dp = getelementptr i32, ptr %dst, i64 %i
  store i32 %v, ptr %dp
  %next = add i64 %i, 1
  %stop = icmp eq i64 %next, %n
  br i1 %stop, label %done, label %loop
hit:
  %overflow = phi i64 [ %i, %loop ]
  ret i64 %overflow
done:
  %used = add i64 %next, 0
  ret i64 %used
}}
""", site


class LLVMRewrite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_wrapper()
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "target")
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.certs = archive.checked()
        cls.lib = cls.root / "libpare_certs.a"
        archive.emit(cls.certs, cls.lib)

    def setUp(self):
        self.work = self.root / self._testMethodName
        self.work.mkdir()

    def rewrite(self, cases, *, reject=False, schema="pare.llvm.v2"):
        ir = self.work / "input.ll"
        plan = self.work / "plan.json"
        out = self.work / "output.ll"
        ir.write_text(TRIPLE + "\n".join(body for body, _ in cases))
        save(plan, dict(schema=schema, input_sha256=digest(ir.read_bytes()),
                        sites=[site for _, site in cases]))
        args = [BIN / "pare-llvm", "rewrite-ll", ir, "--plan", plan, "-o", out]
        if reject:
            out.write_text("original")
            proc = subprocess.run(args, capture_output=True)
            self.assertGreater(proc.returncode, 0, proc)
            self.assertEqual(out.read_text(), "original")
            return proc.stderr
        subprocess.run(args, check=True)
        return out

    def execute(self, cases, harness, wrap=()):
        out = self.rewrite(cases)
        obj, exe = self.work / "unit.o", self.work / "test"
        subprocess.run([BIN / "pare-llvm", "compile-ll", out, "--verify", "-o", obj], check=True)
        subprocess.run(["cc", "-O2", "-Wall", "-Werror", "-x", "c", "-", "-x", "none",
                        obj, self.lib, "-Wl,--gc-sections", *(f"-Wl,--wrap={s}" for s in wrap),
                        *("-Wl,-u," + site["function"] for _, site in cases), "-o", exe],
                       input="#include <assert.h>\n#include <stdint.h>\n#include <string.h>\n" + harness,
                       text=True, check=True)
        evidence = archive.audit(exe, self.certs)
        self.assertEqual(set(evidence), {site["cert"] for _, site in cases})
        for key, entry in evidence.items():
            self.assertEqual(entry["sha256"], self.certs[key]["bytes_sha256"])
        subprocess.run([exe], check=True, timeout=15)
        return out.read_text()

    def test_constant_tables(self):
        cases, checks = [], []
        # Include zero and high bytes. Different hex spelling must share the same global.
        for i, size in enumerate((32, 32, 64, 512, 1)):
            name = f"{self.root.name}_{i}"
            table = bytes(j * 59 % 256 for j in range(size)).hex()
            arg = "const_bytes:" + (table.upper() if i == 1 else table)
            site = dict(function=name, cert=HAM, threshold=1, preheader="entry", header="loop",
                        exit="done", result="%sum", args=["%p", arg, f"const:i64:{size}"])
            body = f"""
define i64 @{name}(ptr %p) {{
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %sum, %loop ]
  %at = getelementptr i8, ptr %p, i64 %i
  %v = load i8, ptr %at
  %j = trunc i64 %i to i8
  %expected = mul i8 %j, 59
  %different = icmp ne i8 %v, %expected
  %inc = zext i1 %different to i64
  %sum = add i64 %acc, %inc
  %next = add i64 %i, 1
  %stop = icmp eq i64 %next, {size}
  br i1 %stop, label %done, label %loop
done:
  ret i64 %sum
}}
"""
            cases.append((body, site))
            checks.append(f"""
    size_t {name}(const uint8_t *);
    assert({name}(buf) == 0);
    buf[{size-1}] ^= 255;
    assert({name}(buf) == 1);
    buf[{size-1}] ^= 255;
""")
        text = self.execute(cases, """
int main(void) {
    uint8_t buf[512];
    for (size_t i = 0; i < sizeof buf; i++) buf[i] = i * 59;
""" + "".join(checks) + "}\n")
        tables = re.findall(r"^(@\.pare\.lut\.\d+) = private unnamed_addr constant "
                            r"\[(\d+) x i8\] .+, align 16$", text, re.M)
        self.assertCountEqual([n for _, n in tables], ["32", "64", "512", "1"])
        for symbol, n in tables:
            self.assertEqual(text.count(f"ptr {symbol},"), 2 if n == "32" else 1)

    def test_cursor_and_search_flags(self):
        # A hit past the slice-relative length in absolute coordinates must
        # still take the early edge. Return the index and store both flags.
        cases = []
        single, split = (f"{self.root.name}_{i}" for i in range(2))
        for name in (single, split):
            args = ["%sub", "%len", "const:i8:-1"]
            body = f"""
define i64 @{name}(ptr %buf, i64 %pos, i64 %end, ptr %flags) {{
entry:
  %sub = getelementptr inbounds i8, ptr %buf, i64 %pos
  %len = sub i64 %end, %pos
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %step ]
  %addr = getelementptr inbounds i8, ptr %sub, i64 %i
  %v = load i8, ptr %addr
  %yes = icmp eq i8 %v, -1
  %no = icmp ne i8 %v, -1
  %index = add i64 %pos, %i
  br i1 %yes, label %{"hit" if name == split else "done"}, label %step
step:
  %next = add i64 %i, 1
  %stop = icmp eq i64 %next, %len
  br i1 %stop, label %done, label %loop
"""
            if name == single:
                # Both i1 values escape directly and need new merge PHIs.
                site = dict(function=name, cert=DELIM, threshold=64, args=args, post_add="%pos",
                            preheader="entry", header="loop", exit="done",
                            incoming={"%idx": "$result", "%yes": "$found", "%no": "$not_found"})
                body += """
done:
  %idx = phi i64 [ %index, %loop ], [ %end, %step ]
  %hit_bit = zext i1 %yes to i8
  %miss_bit = select i1 %no, i8 2, i8 0
  %bits = or i8 %hit_bit, %miss_bit
  store i8 %bits, ptr %flags
  ret i64 %idx
}
"""
            else:
                # Distinct tags make the branch independently observable.
                site = split_site(name, DELIM, args, {}, {}, post_add="%pos")
                for block, pred, idx, tag, key in (("hit", "loop", "%index", 4, "early_incoming"),
                                                  ("done", "step", "%end", 8, "normal_incoming")):
                    site[key] = {f"%{block}_idx": "$result", f"%{block}_f": "$found",
                                 f"%{block}_nf": "$not_found"}
                    body += f"""
{block}:
  %{block}_idx = phi i64 [ {idx}, %{pred} ]
  %{block}_f = phi i1 [ %yes, %{pred} ]
  %{block}_nf = phi i1 [ %no, %{pred} ]
  %{block}_a = select i1 %{block}_f, i8 {tag+1}, i8 {tag}
  %{block}_b = select i1 %{block}_nf, i8 2, i8 0
  %{block}_bits = or i8 %{block}_a, %{block}_b
  store i8 %{block}_bits, ptr %flags
  ret i64 %{block}_idx
"""
                body += "}\n"
            cases.append((body, site))
        text = self.execute(cases, f"""
size_t {single}(const uint8_t *, size_t, size_t, uint8_t *);
size_t {split}(const uint8_t *, size_t, size_t, uint8_t *);
int main(void) {{
    uint8_t buf[320], flags;
    const size_t pos = 173;
    for (size_t n = 63; n <= 129; n++) {{
        for (size_t i = 0; i <= n; i++) {{
            memset(buf, 255, sizeof buf);
            memset(buf + pos, 0, i);
            assert({single}(buf, pos, pos+n, &flags) == pos+i);
            assert(flags == (i < n ? 1 : 2));
            assert({split}(buf, pos, pos+n, &flags) == pos+i);
            assert(flags == (i < n ? 5 : 10));
        }}
    }}
}}
""")
        for i in range(2):
            self.assertEqual(text.count(f"icmp ult i64 %pare.res.{i}, %len"), 1)
            self.assertEqual(text.count(f"icmp eq i64 %pare.res.{i}, %len"), 1)
            self.assertIn(f"add i64 %pos, %pare.res.{i}", text)
        self.assertIn("br i1 %pare.found.1, label %hit, label %done", text)

    def test_cursor_pointer_result(self):
        single, split = (f"{self.root.name}_{i}" for i in range(2))
        body, site = search(split, True, True)
        body = body.replace("ptr %p, i64 %n, i8 %delim", "ptr %buf, i64 %n, i64 %pos").replace(
            "entry:\n", "entry:\n  %p = getelementptr inbounds i8, ptr %buf, i64 %pos\n")
        site.update(base_ptr="%buf", post_add="%pos")
        # Join the two scalar edges to exercise a pointer-only single exit too.
        joined = body.replace(f"@{split}", f"@{single}").replace(
            "ret ptr %addr", "%ptr = phi ptr [ %addr, %hit ], [ %missing, %done ]\n  ret ptr %ptr"
        ).replace("ret ptr %missing", "br label %return")
        one = dict(function=single, cert=DELIM, args=site["args"], threshold=64, preheader="entry",
                   header="loop", exit="return", incoming={"%ptr": "$result_ptr"},
                   base_ptr="%buf", post_add="%pos")
        text = self.execute([(joined, one), (body, site)], f"""
uint8_t *{single}(uint8_t *, size_t, size_t);
uint8_t *{split}(uint8_t *, size_t, size_t);
int main(void) {{
    uint8_t buf[256];
    const size_t pos = 119;
    for (size_t n = 63; n <= 65; n++) {{
        for (size_t i = 0; i <= n; i++) {{
            memset(buf, 0, sizeof buf);
            buf[pos+i] = 32;
            assert({single}(buf, n, pos) == buf + pos + i);
            assert({split}(buf, n, pos) == buf + pos + i);
        }}
    }}
}}
""")
        self.assertEqual(text.count("getelementptr inbounds i8, ptr %buf, i64 %pare.final."), 2)

    def test_typed_exit_constants(self):
        name = self.root.name
        body, site = search(name, True, False)
        # Compare every escaping PHI to its scalar value, including the high bits.
        values = [("ptr", "null", "null"), ("i1", "0", "false"), ("i1", "1", "true"),
                  ("i8", "-1", "255"), ("i16", "-32768", "32768"), ("i16", "65535", "-1"),
                  ("i32", "-2147483648", "2147483648"), ("i64", "-9223372036854775808", "9223372036854775808"),
                  ("i64", "18446744073709551615", "-1")]
        phis, checks = [], []
        valid = "true"
        for i, (ty, literal, expected) in enumerate(values):
            site["normal_incoming"][f"%c{i}"] = f"const:{ty}:{literal}"
            phis.append(f"  %c{i} = phi {ty} [ {expected}, %step ]")
            checks.append(f"  %eq{i} = icmp eq {ty} %c{i}, {expected}")
            checks.append(f"  %ok{i} = and i1 {valid}, %eq{i}")
            valid = f"%ok{i}"
        body = body.replace("  ret i64 %missing", "\n".join(phis + checks + [
            f"  %answer = select i1 {valid}, i64 %missing, i64 -1", "  ret i64 %answer"]))
        text = self.execute([(body, site)], f"""
size_t {name}(uint8_t *, size_t, uint8_t);
int main(void) {{
    uint8_t buf[129] = {{0}};
    assert({name}(buf, 63, 0) == 63);
    assert({name}(buf, sizeof buf, 0) == sizeof buf);
    buf[127] = 32;
    assert({name}(buf, sizeof buf, 0) == 127);
}}
""")
        for i, value in enumerate(("null", "false", "true", "-1")):
            self.assertRegex(text, rf"%c{i} = phi .* \[ {value}, %pare\.fast\.0 \]")

        for index, token in ((0, "const:ptr:0"), (0, "const_bytes:ff"), (0, "const:i64:0"),
                             (1, "const:i1:2"), (1, "const:i1:00"), (1, "const:i1:-1"),
                             (1, "const:i1:true"), (3, "const:i8:poison"), (3, "undef"),
                             (4, "const:i16:-32769"), (4, "const:i16:65536"),
                             (6, "const:i32:4294967296"), (7, "const:i64:-9223372036854775809"),
                             (8, "const:i64:18446744073709551616")):
            with self.subTest(token=token):
                normal = {**site["normal_incoming"], f"%c{index}": token}
                self.rewrite([(body, dict(site, normal_incoming=normal))], reject=True)

    def test_search(self):
        cases = [search(name, literal, ptr) for name, literal, ptr in (
            ("lit", True, False), ("dyn", False, False), ("lit_ptr", True, True), ("dyn_ptr", False, True))]
        cases[0][1]["tv_proof"] = {"checks": [True, None, {"note": "λ\n\"{}", "time": -1.23e-6}]}
        text = self.execute(cases, r"""
size_t lit(uint8_t *, size_t, uint8_t), dyn(uint8_t *, size_t, uint8_t);
uint8_t *lit_ptr(uint8_t *, size_t, uint8_t), *dyn_ptr(uint8_t *, size_t, uint8_t);
int main(void) {
    uint8_t buf[257];
    const size_t sizes[] = {0, 1, 63, 64, 128, 257};
    for (size_t t = 0; t < sizeof sizes / sizeof *sizes; t++) {
        size_t n = sizes[t];
        for (size_t hit = 0; hit <= n; hit++) {
            memset(buf, 3, sizeof buf);
            if (hit < n) buf[hit] = 32;
            assert(lit(buf, n, 7) == hit);
            assert(lit_ptr(buf, n, 7) == buf + hit);
            if (hit < n) buf[hit] = 241;
            assert(dyn(buf, n, 241) == hit);
            assert(dyn_ptr(buf, n, 241) == buf + hit);
        }
    }
}
""")
        self.assertIn("i8 zeroext 32", text)
        self.assertIn("i8 zeroext %delim", text)
        self.assertRegex(text, r"declare hidden i64 .*?\(ptr, i64, i8 zeroext\)")
        self.assertIn("getelementptr inbounds i8, ptr %p, i64 %pare.res.", text)
        self.assertIn("getelementptr inbounds i8, ptr %p, i64 %n", text)
        self.assertIn("icmp ult i64 %pare.res.", text)

    def test_checked_and_alias_guards(self):
        cases = [checked("add_i32", "sadd"), checked("sub_i32", "ssub"), checked("add_u32", "uadd")]
        # Linker wrapping counts actual leaf calls without changing any audited bytes.
        text = self.execute(cases, r"""
typedef size_t operation(uint32_t *, uint32_t *, uint32_t *, size_t);
extern operation add_i32, sub_i32, add_u32, __real___pare_add_i32;
static int calls;
size_t __wrap___pare_add_i32(uint32_t *a, uint32_t *b, uint32_t *d, size_t n) {
    calls++;
    return __real___pare_add_i32(a, b, d, n);
}
int main(void) {
    enum { N = 197 };
    operation *ops[] = {add_i32, sub_i32, add_u32};
    const size_t ends[] = {N, 0, 17, 64, 131, N-1};
    uint32_t a[N+1], b[N], d[N+1];
    for (int k = 0; k < 3; k++) {
        for (size_t t = 0; t < sizeof ends / sizeof *ends; t++) {
            size_t end = ends[t];
            for (size_t i = 0; i < N; i++) {
                a[i] = i * 7 + 15;
                b[i] = i + 1;
            }
            if (end < N) a[end] = k == 0 ? INT32_MAX : k == 1 ? 0x80000000u : UINT32_MAX;
            memset(d, 0xa5, sizeof d);
            calls = 0;
            assert(ops[k](a, b, d, N) == end);
            assert(calls == (k == 0));
            for (size_t i = 0; i < end; i++)
                assert(d[i] == (k == 1 ? a[i] - b[i] : a[i] + b[i]));
            for (size_t i = end; i <= N; i++) assert(d[i] == 0xa5a5a5a5u);
        }
    }
    for (int reverse = 0; reverse < 2; reverse++) {
        for (size_t i = 0; i < N; i++) { a[i] = i + 5; b[i] = i + 1; }
        calls = 0;
        assert(add_i32(reverse ? b : a, reverse ? a : b, a + 1, N) == N);
        assert(calls == 0);
        for (size_t i = 0; i <= N; i++) assert(a[i] == 5 + i*(i+1)/2);
    }
    assert(add_i32(a, b, d, 63) == 63 && calls == 0);
    assert(add_i32(a, b, d, 64) == 64 && calls == 1);
}
""", wrap=["__pare_add_i32"])
        self.assertEqual(text.count("ptrtoint ptr"), 12)
        self.assertEqual(text.count("icmp ule i64 %n, 4611686018427387903"), 6)
        self.assertEqual(text.count("icmp uge i64 %pare.end."), 12)

    def test_seed_and_address_overflow(self):
        # The extra range operands are never dereferenced. Force size and
        # address wrap independently while keeping the real slice valid.
        body = (FIX / "count.ll").read_text().removeprefix(TRIPLE).replace(
            "private i64 @count(ptr %p, i64 %n, i8 %key)",
            "i64 @count(ptr %p, i64 %n, i8 %key, i64 %seed, ptr %a, ptr %b, i64 %size)").replace(
                "%acc = phi i64 [ 0,", "%acc = phi i64 [ %seed,").replace("ret i64 0", "ret i64 %seed")
        site = dict(function="count", cert="bytes:count_byte", args=["%p", "%n", "%key"],
                    preheader="pre", header="loop", exit="exit", threshold=64, post_add="%seed",
                    incoming={"%sum": "$result"},
                    disjoint_pairs=[dict(a_ptr="%a", b_ptr="%b", len="%size", elem_bytes=4)])
        text = self.execute([(body, site)], r"""
size_t count(uint8_t *, size_t, uint8_t, size_t, void *, void *, size_t);
size_t __real___pare_count_byte(uint8_t *, size_t, uint8_t);
static int calls;
size_t __wrap___pare_count_byte(uint8_t *p, size_t n, uint8_t k) {
    calls++;
    return __real___pare_count_byte(p, n, k);
}
static void check(size_t n, size_t a, size_t b, size_t len, int fast) {
    uint8_t buf[200];
    memset(buf, 207, sizeof buf);
    calls = 0;
    size_t seed = SIZE_MAX - 50;
    assert(count(buf, n, 207, seed, (void *)a, (void *)b, len) == seed + n);
    assert(calls == fast);
}
int main(void) {
    check(17, 1024, 2048, 256, 0);
    check(200, 1024, 2048, 256, 1);
    check(200, 2048, 1024, 256, 1);
    check(200, 1024, 2048, 257, 0);
    check(200, 1024, 2048, SIZE_MAX/4 + 1, 0);
    check(200, SIZE_MAX-3, 1024, 1, 0);
    check(200, 1024, SIZE_MAX-3, 1, 0);
}
""", wrap=["__pare_count_byte"])
        self.assertIn("add i64 %seed, %pare.res.", text)

    def test_all_certificate_abis(self):
        # Exercise declarations, calls and object emission for the full
        # table. These type probes do not execute arbitrary memory kernels.
        def ty(name):
            if name.startswith("*") or name == "ptr":
                return "ptr"
            return {"usize": "i64", "f32": "float", "f64": "double", "()": "void"}.get(
                name, name.replace("u", "i"))

        cases = []
        for i, (key, cert) in enumerate(self.certs.items()):
            params, _, ret = cert["abi_sig"].partition(" -> ")
            args = [p.split(": ") for p in params.split(", ")]
            sig = ", ".join(f"{ty(t)} %{k}" for k, t in args)
            site = dict(function=f"probe{i}", cert=key, args=["%" + k for k, _ in args],
                        threshold=64, preheader="entry", header="loop", exit="exit")
            result = ty(ret or "()")
            end = "ret void"
            if result != "void":
                site["result"] = "%v"
                end = f"%v = phi {result} [ zeroinitializer, %loop ]\n  ret {result} %v"
            body = f"""
define {result} @probe{i}({sig}) {{
entry:
  br label %loop
loop:
  %once = phi i1 [ true, %entry ], [ false, %loop ]
  br i1 %once, label %loop, label %exit
exit:
  {end}
}}
"""
            cases.append((body, site))
        self.assertGreaterEqual(len(cases), 63)
        self.execute(cases, "int main(void) { return 0; }")

    def test_legacy_pointer_and_literals(self):
        body, site = search(self.root.name, True, True)
        schema = "pare.llvm.v1"
        for changes in (dict(post_add="%n"), dict(args=["%p", "%n", "const:i8:-1"]),
                        dict(args=["const_bytes:00", "%n", "const:i8:32"])):
            with self.subTest(changes=changes):
                self.rewrite([(body, {**site, **changes})], reject=True, schema=schema)

        # v1 could return a seeded index alongside a slice-relative pointer.
        body = body.replace("i8 %delim)", "i64 %pos, ptr %out)").replace(
            "  %found =", "  %abs = add i64 %pos, %i\n  %found =").replace(
            "hit:\n", "hit:\n  %idx = phi i64 [ %abs, %loop ]\n  store i64 %idx, ptr %out\n")
        site["post_add"] = "%pos"
        site["early_incoming"]["%idx"] = "$result"
        text = self.rewrite([(body, site)], schema=schema).read_text()
        self.assertIn("getelementptr inbounds i8, ptr %p, i64 %pare.res.", text)
        self.assertIn("getelementptr inbounds i8, ptr %p, i64 %n", text)
        self.assertIn("[ %pare.final.0, %pare.fast.0 ]", text)

    def test_invalid_tables_and_flags(self):
        body, site = search(self.root.name, True, False)
        for value in ("", "a", "123", "+0", "0x", "gg", "00 1", "00" * 513, "é0"):
            with self.subTest(value=value):
                args = ["const_bytes:" + value, "%n", "const:i8:32"]
                self.rewrite([(body, dict(site, args=args))], reject=True)
        # LLVM represents all of these pointers identically. Reject tables
        # placed in writable slots or in pointers to wider element types.
        for ty in ("*mut u8", "*const u32"):
            key = next(k for k, c in self.certs.items()
                       if c["abi_sig"].split(", ")[0].split(": ")[1] == ty)
            args = ["const_bytes:00"] + ["%n"] * self.certs[key]["abi_sig"].count(", ")
            bad = dict(site, cert=key, args=args)
            self.assertIn(b"const byte pointer", self.rewrite([(body, bad)], reject=True))
        for token in ("$found", "$not_found"):
            with self.subTest(token=token):
                bad = dict(site, early_incoming={"%i": token})
                self.assertIn(b"invalid exit binding type", self.rewrite([(body, bad)], reject=True))
                bad = dict(site, normal_incoming={"%missing": token, "%tag": "const:i32:0"})
                self.assertIn(b"invalid exit binding type", self.rewrite([(body, bad)], reject=True))
                bad = dict(function=site["function"], cert=SCAN + "1", args=["%p", "%n"],
                           preheader="entry", header="loop", exit="done", threshold=64,
                           incoming={"%found": token})
                self.assertIn(b"requires i64", self.rewrite([(body, bad)], reject=True))

    def test_invalid_plans(self):
        body, site = search("probe", True, True)
        for changes in (dict(exit_mode="bad"), dict(early_exit="done"), dict(early_exit="step"),
                        dict(extra=42), dict(base_ptr="%n"), dict(post_add="%delim"), dict(chunks=0),
                        dict(tv_proof=[]), dict(early_incoming={"%p": "$result_ptr"}),
                        dict(normal_incoming={"%missing": "$end_ptr"}), dict(normal_incoming={}),
                        dict(disjoint_pairs=[dict(a_ptr="%p", b_ptr="%p", len="%n", elem_bytes=0)]),
                        dict(disjoint_pairs=[dict(a_ptr="%n", b_ptr="%p", len="%n", elem_bytes=4)]),
                        dict(disjoint_pairs=[dict(a_ptr="%p", b_ptr="%p", len="%n", elem_bytes=4, x=2)]),
                        *(dict(args=["%p", "%n", arg]) for arg in
                          ("const:i8:256", "const:u32:1", "const:i8:-129", "const:ptr:0", "%v",
                           "const_bytes:00", "const:i8:+1", "const:i8:1.0", "const:ptr:null",
                           "undef", "poison", "const:i8:undef", "const:i8:poison"))):
            with self.subTest(changes=changes):
                self.rewrite([(body, {**site, **changes})], reject=True)
        for field in ("base_ptr", "early_exit", "early_incoming"):
            self.rewrite([(body, {k: v for k, v in site.items() if k != field})], reject=True)
        body, site = checked("add_u32", "uadd")
        self.assertIn(b"missing exit PHI", self.rewrite([(body, dict(site, early_incoming={}))], reject=True))

    def test_shared_use_requires_a_dominating_merge(self):
        body, site = search("probe", True, False)
        # Both paths reach the return. A merge in the hit block alone
        # cannot repair the shared use, even if it fixes its local one.
        body = body.split("\nhit:")[0] + """
hit:
  %copy = add i64 %i, 0
  br label %return
done:
  br label %return
return:
  ret i64 %i
}
"""
        site["normal_incoming"] = {}
        self.assertIn(b"dominate", self.rewrite([(body, site)], reject=True))

    def test_planners(self):
        body, tv = search("first", True, False)
        other, witness = search("second", False, False)
        ir = self.work / "all.ll"
        ir.write_text(TRIPLE + body + other)
        diag = [{"status": "proved"}]
        stub = mock.Mock()
        stub.discover_tv.return_value = ([tv], diag)
        duplicate = dict(tv, threshold=99)
        overlap = dict(tv, preheader="loop", header="step")
        with mock.patch.dict(sys.modules, pare_loop_tv=stub), \
                mock.patch.object(Path, "is_file", return_value=True), \
                mock.patch.object(driver.planner, "discover", return_value=[duplicate, overlap, witness]) as legacy:
            record = {}
            self.assertEqual(driver.discover(ir, "auto", None, record), [tv, witness])
            self.assertEqual(record["tv_diagnostics"], diag)
            self.assertEqual(driver.discover(ir, "tv", None, {}), [tv])
            self.assertEqual(driver.discover(ir, "witness", None, {}), [duplicate, overlap, witness])
            self.assertEqual(legacy.call_count, 2)
            self.assertEqual(stub.discover_tv.call_count, 2)

    def test_tv_driver(self):
        body, site = search("case", False, True)
        site["tv_proof"] = {"checked": True}
        ident = "unit.hash-cgu.0"
        member = f"unit.{ident}.rcgu.o"
        ir = self.work / "unit.ll"
        ir.write_text(f"; ModuleID = '{ident}'\n" + TRIPLE + body)
        report = self.work / "unit.pare-ir.json"
        ctx = dict(out=str(self.work / "unit"), previous={}, report=str(report))
        diagnostics = [{"proved": 1}]
        stub = mock.Mock()
        stub.discover_tv = lambda path, scanner: ([site], diagnostics)
        with mock.patch.dict(sys.modules, pare_loop_tv=stub), \
                mock.patch.dict(os.environ, PARE_STRICT="1", PARE_PLANNER="tv"):
            os.environ.pop("PARE_PLAN", None)
            os.environ.pop("PARE_ROUNDTRIP", None)
            objects, _ = driver.replacements(ctx, [member], self.work)
        record, = json.loads(report.read_bytes())["modules"]
        self.assertEqual(record["object_sha256"], digest(objects[member].read_bytes()))
        self.assertEqual(record["planner"], "tv")
        self.assertEqual(record["tv_diagnostics"], diagnostics)
        self.assertEqual(record["sites_count"], 1)
        self.assertIsNone(record["fallback_reason"])
        for stage in ("scan", "rewrite", "compile"):
            self.assertGreater(record[stage + "_ns"], 0)
        data = json.loads(ir.with_suffix(".plan.json").read_bytes())
        self.assertEqual(data["schema"], "pare.llvm.v2")
        self.assertEqual(data["sites"], [site])

    def build_scan_rlib(self, stride, *, use_path):
        name = f"{self.root.name}_{stride}"
        lib = self.work / f"lib{name}.rlib"
        src = f"""
#[inline(never)]
pub fn {name}(s: &[u8], delim: u8) -> usize {{
    s.iter().position(|&b| b == delim).unwrap_or(s.len())
}}

#[inline(never)]
pub fn {name}_scan(s: &mut [u8]) {{
    let mut z = [0u8; {stride}];
    for v in s.chunks_exact_mut({stride}) {{
        for j in 0..{stride} {{
            z[j] = z[j].wrapping_add(v[j]);
            v[j] = z[j];
        }}
    }}
}}
"""
        env = environment(self.work, name, "ir")
        env["PARE_PLANNER"] = "tv"
        env["VIRTUAL_ENV"] = str(self.work / "absent")
        if use_path:
            del env["PARE_PYTHON"]
            env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        read, write = os.pipe()
        try:
            env["CARGO_MAKEFLAGS"] = f"-j --jobserver-auth={read},{write}"
            proc = subprocess.run([BIN / "pare-rustc", "rustc", "--edition=2021", "--crate-name", name,
                                   "--crate-type=rlib", *FLAGS, "-", "-o", lib], input=src,
                                  env=env, pass_fds=(read, write), text=True, capture_output=True)
        finally:
            os.close(read)
            os.close(write)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("jobserver", proc.stderr)
        keys = {DELIM, SCAN + str(stride)}
        member = "pare_certs_embedded.o"
        self.assertEqual(driver.members(lib).count(member), 1)
        obj = self.work / member
        obj.write_bytes(subprocess.check_output(["ar", "p", lib, member]))
        symbols = subprocess.check_output(["readelf", "-sW", obj], text=True)
        self.assertEqual({row[-1]: row[3:6] for line in symbols.splitlines()
                          if (row := line.split()) and row[-1].startswith("__pare_")},
                         {archive.symbol(self.certs[k]): ["FUNC", "WEAK", "HIDDEN"] for k in keys})
        return name, lib, keys

    def test_self_contained_rlibs(self):
        direct = os.environ.copy()
        direct.pop("RUSTC_WRAPPER", None)
        externs, checks, expected = [], [], set()
        # Both libraries need the same search leaf and a distinct scan leaf.
        # The latter forces both archive members to be extracted at link time.
        for stride in (2, 3):
            name, lib, keys = self.build_scan_rlib(stride, use_path=not externs)
            externs.extend(["--extern", f"{name}={lib}"])
            checks.append(f"""
let mut buf = [1u8; 384];
{name}::{name}_scan(&mut buf);
assert_eq!(buf[383], {384 // stride});
assert_eq!({name}::{name}(&buf, 100), 99 * {stride});
""")
            expected.update(keys)
            exe = self.work / "consumer"
            source = "fn main() {\n" + "".join(checks) + "}\n"
            for linker in (["-Zunstable-options", "-Clinker-features=+lld"],
                           ["-Clinker-features=-lld", "-Clink-arg=-fuse-ld=bfd"]):
                with self.subTest(libraries=len(checks), linker=linker):
                    subprocess.run(["rustc", "--edition=2021", *linker, *externs, "-", "-o", exe],
                                   env=direct, input=source, text=True, check=True)
                    subprocess.run([exe], check=True)
                    self.assertEqual(set(archive.audit(exe, self.certs)), expected)

        # Include the normal strong archive as well, and check the wrapper's audit.
        subprocess.run([BIN / "pare-rustc", "rustc", "--edition=2021", *externs, "-", "-o", exe],
                       input=source, env=environment(self.work, name, "ir"), text=True, check=True)
        audited(exe, expected)
        doc = "/// ```\n" + "".join(f"/// {line}\n" for line in source.splitlines()) + "/// ```\npub struct Doc;"
        subprocess.run(["rustdoc", "--test", "--edition=2021", *externs, "-"],
                       env=direct, input=doc, text=True, check=True)

    def test_lto_passthrough(self):
        name = self.root.name
        env = environment(self.work, name, "ir")
        args = [BIN / "pare-rustc", "rustc", "--crate-name", name, "--edition=2021"]
        lib = self.work / f"lib{name}.rlib"
        exe = self.work / name
        for out, flags in ((lib, ["-C", "lto=thin"]), (lib, ["-Clinker-plugin-lto"]),
                           (lib, ["-Cembed-bitcode=yes"]), (lib, ["--codegen=lto=fat"]),
                           (exe, ["-C", "lto"]), (exe, ["-Clinker-plugin-lto"])):
            with self.subTest(flags=flags):
                kind = "--test" if out == exe else "--crate-type=rlib"
                cmd = [*args, kind, *flags, "-", "-o", out]
                # Library pass-through preserves bitcode even with no Python or PARE_STRICT_LTO=1.
                passthrough = env if out == exe else dict(env, PARE_PYTHON=str(self.work / "absent"))
                proc = subprocess.run(cmd, env=passthrough, input="", capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertTrue(out.is_file())
                if out == exe and flags == ["-C", "lto"]:
                    # Post-LTO links are now intercepted and emit a Pare report + lock.
                    self.assertTrue(Path(str(out) + ".pare-ir.json").exists())
                    audited(out, set())
                else:
                    self.assertFalse(Path(str(out) + ".pare-ir.json").exists())
                    if out == exe:
                        self.assertEqual(archive.audit(out, archive.checked()), {})
                for ext in ("", ".pare-ir.json", ".pare-lock.json"):
                    f = Path(str(out) + ext)
                    if f.exists():
                        f.unlink()
                proc = subprocess.run(cmd, env=dict(env, PARE_STRICT_LTO="1"),
                                      input="", capture_output=True, text=True)
                if out == exe and flags == ["-Clinker-plugin-lto"]:
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn("external linker-plugin-lto", proc.stderr)
                    self.assertFalse(out.exists())
                else:
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertTrue(out.is_file())
                    for ext in ("", ".pare-ir.json", ".pare-lock.json"):
                        f = Path(str(out) + ext)
                        if f.exists():
                            f.unlink()

        # Disabled codegen options must still reach the planner in strict mode.
        subprocess.run([*args, "--crate-type=rlib", "-Clto=thin", "--codegen", "lto=false",
                        "-Clinker-plugin-lto", "-C", "linker-plugin-lto=no", "-Cembed-bitcode=no",
                        *FLAGS, FIX / "unknown.rs", "-o", lib],
                       env=dict(env, PARE_STRICT_LTO="1"), check=True)
        self.assertIn("pare_certs_embedded.o", driver.members(lib))

    def test_driver_rewrite_fallback(self):
        # Compile the same binary again with a corrupted plan for the exact
        # module. Check that we executed the original object via rustc's link.
        exe = self.work / "app"
        env = environment(self.work / "direct", "arbitrary", "ir")
        del env["PARE_CRATES"]
        args = [BIN / "pare-rustc", "rustc", "--edition=2021", "--crate-name=arbitrary",
                "--crate-type=bin", *FLAGS, FIX / "generic.rs", "-o", exe]
        report = Path(str(exe) + ".pare-ir.json")
        subprocess.run(args, env=env, check=True)
        subprocess.run([exe], check=True)
        audited(exe, PREFIX)
        module, = json.loads(report.read_bytes())["modules"]
        self.assertEqual(module["planner"], "witness")
        self.assertIsNone(module["fallback_reason"])
        self.assertEqual(module["sites_count"], len(PREFIX))
        self.assertGreater(module["compile_ns"], 0)
        ir = Path(module["ir"])
        plan = self.work / "bad.json"
        save(plan, dict(schema="pare.llvm.v2", input_sha256=digest(ir.read_bytes()),
                        sites=[dict(module["sites"][0], cert="invalid")]))
        env["PARE_PLAN"] = str(plan)
        for strict in ("0", "1"):
            env["PARE_STRICT"] = strict
            proc = subprocess.run(args, env=env, capture_output=True, text=True)
            self.assertIn("unknown cert", proc.stderr)
            record, = json.loads(report.read_bytes())["modules"]
            self.assertIn("rewrite", record["fallback_reason"])
            self.assertGreater(record["rewrite_ns"], 0)
            self.assertEqual(record["compile_ns"], 0)
            self.assertNotIn("object_sha256", record)
            if strict == "0":
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("warning:", proc.stderr)
                subprocess.run([exe], check=True)
                audited(exe, set())
            else:
                self.assertNotEqual(proc.returncode, 0)

    def test_driver_compile_fallback(self):
        # Exercise archive replacement with one healthy and one failed CGU.
        out = self.work / "test"
        lib = self.work / "libtest.rlib"
        report = self.work / "test.pare-ir.json"
        ctx = dict(out=str(out), previous={}, report=str(report))
        original = []
        for i in range(2):
            ident = f"test.hash-cgu.{i}"
            obj = self.work / f"test.{ident}.rcgu.o"
            subprocess.run(["cc", "-c", "-x", "c", "-", "-o", obj],
                           input=f"int original{i};", text=True, check=True)
            original.append(obj)
            body = TRIPLE + "define void @new() {ret void}" if i == 0 else "invalid"
            obj.with_suffix(".ll").write_text(f"; ModuleID = '{ident}'\n{body}")
        subprocess.run(["ar", "rcs", lib, *original], check=True)
        with mock.patch.dict(os.environ, {"PARE_ROUNDTRIP": "1"}, clear=False), \
                mock.patch("sys.stderr") as stderr:
            os.environ.pop("PARE_PLAN", None)
            os.environ.pop("PARE_STRICT", None)
            driver.replace_library(ctx, lib)
            self.assertIn("warning:", str(stderr.write.call_args_list))
            first, second = json.loads(report.read_bytes())["modules"]
            self.assertIsNone(first["fallback_reason"])
            self.assertIn("compile", second["fallback_reason"])
            self.assertGreater(second["compile_ns"], 0)
            for i, obj in enumerate(original):
                data = subprocess.check_output(["ar", "p", lib, obj.name])
                self.assertEqual(data == obj.read_bytes(), i == 1)
                if i == 0:
                    self.assertEqual(digest(data), first["object_sha256"])
            before = lib.read_bytes()
            os.environ["PARE_STRICT"] = "1"
            with self.assertRaisesRegex(RuntimeError, "compile"):
                driver.replace_library(ctx, lib)
            self.assertEqual(lib.read_bytes(), before)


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
