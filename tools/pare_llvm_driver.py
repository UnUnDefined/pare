#!/usr/bin/env python3
"""IR mode of pare-rustc. Intercept both archives and rustc's direct links."""
import json
import os
from functools import cache
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import pare_cert_archive as archive
import pare_llvm_plan as planner
from pare_wrap_gen import ROOT, digest, option, options, output, save

BIN = Path(os.environ.get("PARE_BIN_DIR", ROOT / "target/release"))


def run(*args):
    start = perf_counter_ns()
    subprocess.run(args, check=True, close_fds=False)
    return perf_counter_ns() - start


def members(lib):
    return subprocess.check_output(["ar", "t", lib], text=True).splitlines()


def stamp(path):
    stat = path.stat()
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def modules(out, names, previous):
    """Only inspect objects actually in this build. Ignore stale sibling IR."""
    units = [n for n in names if n.startswith(out.name + ".") and n.endswith(".rcgu.o")
             and "-cgu." in n]
    if not units or len(set(units)) != len(units):
        raise ValueError(f"missing or ambiguous codegen units for {out}")
    for name in units:
        if Path(name).name != name:
            raise ValueError("invalid archive member")
        candidates = [(out.parent / name).with_suffix(".ll")]
        if len(units) == 1:
            candidates.append(out.with_name(out.name + ".ll"))
        fresh = [p for p in candidates if p.is_file() and previous.get(p.name) != stamp(p)]
        if len(fresh) != 1:
            raise ValueError(f"missing or ambiguous fresh IR for {name}")
        ir, = fresh
        # The module ID is embedded in the member name even for a single
        # CGU, where rustc normally shortens the IR filename.
        with ir.open("rb") as stream:
            line = stream.readline().decode().strip()
        module = name[len(out.name) + 1:-len(".rcgu.o")]
        if line != f"; ModuleID = '{module}'":
            raise ValueError(f"mismatched IR {ir} for {name}: {line}")
        yield name, ir


def replacements(ctx, names, td):
    out = Path(ctx["out"])
    explicit = os.getenv("PARE_PLAN")
    roundtrip = os.getenv("PARE_ROUNDTRIP") == "1"
    if explicit and roundtrip:
        raise ValueError("choose either round trip or explicit plan")
    requested = json.loads(Path(explicit).read_bytes()) if explicit else None
    get_catalog = cache(lambda: planner.catalog(ctx["rustc"], ctx["flags"]))
    records = []
    objects = {}
    for member, ir in modules(out, names, ctx["previous"]):
        begin = perf_counter_ns()
        if explicit:
            if requested["input_sha256"] != digest(ir.read_bytes()):
                continue
            sites = requested["sites"]
            if not sites:
                raise ValueError("empty explicit plan")
        elif roundtrip:
            sites = []
        else:
            sites = planner.discover(ir, BIN / "pare-ir", get_catalog)
        record = dict(member=member, ir=str(ir), sites=sites, scan_ns=perf_counter_ns() - begin)
        records.append(record)
        if not sites and not roundtrip:
            continue
        source = ir
        if sites:
            plan = Path(explicit) if explicit else ir.with_suffix(".plan.json")
            if not explicit:
                save(plan, planner.plan(ir, sites))
            source = ir.with_suffix(".pare.ll")
            record["rewrite_ns"] = run(BIN / "pare-llvm", "rewrite-ll", ir, "--plan", plan, "-o", source)
        obj = td / member
        record["compile_ns"] = run(BIN / "pare-llvm", "compile-ll", source, "--verify", "-o", obj)
        record["object_sha256"] = digest(obj.read_bytes())
        objects[member] = obj
    if explicit and len(records) != 1:
        raise ValueError("explicit plan must select exactly one module")
    save(Path(ctx["report"]), dict(schema="pare.llvm.build.v1", modules=records))
    return objects


def replace_library(ctx, lib):
    before = members(lib)
    with tempfile.TemporaryDirectory(dir=lib.parent) as tmp:
        td = Path(tmp)
        objects = replacements(ctx, before, td)
        if not objects:
            return
        copy = td / lib.name
        shutil.copyfile(lib, copy)
        run("ar", "rs", copy, *objects.values())
        if members(copy) != before:
            raise ValueError("archive member list changed")
        for name, obj in objects.items():
            if subprocess.check_output(["ar", "p", copy, name]) != obj.read_bytes():
                raise ValueError(f"archive replacement failed for {name}")
        os.replace(copy, lib)


def link(ctx, args):
    """--test compiles the library source into the harness itself. Replace
    those objects here, before rustc removes its temporary link inputs."""
    out = Path(ctx["out"])
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        inputs = {Path(a).name: a for a in args if a.endswith(".rcgu.o")
                  and Path(a).absolute().parent == out.parent}
        objects = replacements(ctx, inputs, Path(td))
        mapping = {inputs[name]: str(obj) for name, obj in objects.items()}
        run(ctx["linker"], *(mapping.get(a, a) for a in args))


def run_rustc(rustc, args):
    doctest = args[-1:] == ["-"] and any(a.startswith("@") for a in args)
    if doctest:
        args = [arg for a in args for arg in (Path(a[1:]).read_text().splitlines() if a.startswith("@") else [a])]
    name = option(args, "--crate-name", "rust_out")
    lib = option(args, "--crate-type") in ("lib", "rlib") and "--test" not in args
    selected = os.getenv("PARE_CRATES")
    target = not doctest and (selected is None or name in {
        c.strip().replace("-", "_") for c in selected.split(",")})
    out = output(args).absolute()
    flags = list(options(args, "-C"))
    os.environ["RUSTC"] = rustc
    if target:
        if any((v == "lto" or v.startswith(("linker-plugin-lto", "lto=", "embed-bitcode=yes"))) and
               v not in ("lto=no", "lto=off", "linker-plugin-lto=no") for v in flags):
            raise ValueError("IR replacement requires native non-LTO objects")
        # Adding a second emit kind changes rustc's interpretation of -o.
        # Keep the requested link path separate from the CGU filename stem.
        emit = [v for group in options(args, "--emit") for v in group.split(",")]
        if any(v.startswith("llvm-ir=") for v in emit):
            raise ValueError("IR mode needs compiler-selected llvm-ir paths")
        explicit = any(v.startswith("link=") for v in emit)
        if "-o" in args:
            pos = args.index("-o")
            del args[pos:pos + 2]
            if not option(args, "--out-dir"):
                args.extend(["--out-dir", str(out.parent)])
            args.append(f"--emit=link={out}")
            explicit = True
        extra = next((v[15:] for v in flags if v.startswith("extra-filename=")), "")
        stem = Path(option(args, "--out-dir", ".")).absolute() / (name + extra)
        previous = {p.name: stamp(p) for p in stem.parent.glob(stem.name + ".*ll")}
        ctx = dict(out=str(stem), previous=previous, rustc=rustc, report=str(out) + ".pare-ir.json",
                   flags=["-C" + v for v in flags if v.startswith(
                       ("target-cpu=", "target-feature=", "opt-level=", "no-vectorize-", "panic="))])
        if not option(args, "--emit"):
            args.append("--emit=link")
        if "llvm-ir" not in emit:
            args.append("--emit=llvm-ir")
        if not lib:
            ctx["linker"] = next((v[7:] for v in reversed(flags) if v.startswith("linker=")), "cc")
            os.environ["PARE_LINK_CONTEXT"] = json.dumps(ctx)
            args.append(f"-Clinker={Path(__file__).resolve()}")
    if lib:
        run(rustc, *args)
        rl = out if explicit else out.with_name("lib" + out.name + ".rlib")
        replace_library(ctx, rl)
        return

    certs = archive.checked()
    store = Path(os.getenv("PARE_CACHE", out.parent / "pare")).resolve()
    key = digest(archive.STORE.read_bytes() + Path(archive.__file__).read_bytes())
    static = store / key / "libpare_certs.a"
    if not static.exists():
        archive.emit(certs, static, rustc)
    run(rustc, *args, "-C", f"link-arg={static}")
    lock = Path(str(out) + ".pare-lock.json")
    try:
        leaves = archive.audit(out, certs)
        proof = dict(schema="pare.audit.v1", integration="llvm_ir", binary=str(out),
                     binary_sha256=digest(out.read_bytes()), leaves=leaves)
        save(lock, proof)
        if doctest:
            save(store / "doctests" / (proof["binary_sha256"] + ".json"), proof)
    except Exception:
        out.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    if "PARE_LINK_CONTEXT" in os.environ:
        link(json.loads(os.environ.pop("PARE_LINK_CONTEXT")), sys.argv[1:])
    else:
        run_rustc(sys.argv[1], sys.argv[2:])
