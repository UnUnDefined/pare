#!/usr/bin/env python3
"""IR mode of pare-rustc. Intercept both archives and rustc's direct links."""
import inspect
import json
import os
from contextlib import contextmanager
from functools import cache
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter_ns

# rustc starts its linker by shebang. Keep the planner in the wrapper's
# interpreter even when the virtual environment is not first on PATH.
if __name__ == "__main__" and "PARE_LINK_CONTEXT" in os.environ:
    python = json.loads(os.environ["PARE_LINK_CONTEXT"]).get("python", sys.executable)
    if python != sys.executable:
        os.execv(python, [python, *sys.argv])

import pare_cert_archive as archive
import pare_llvm_plan as planner
from pare_wrap_gen import ROOT, digest, option, options, output, save

BIN = Path(os.environ.get("PARE_BIN_DIR", ROOT / "target/release"))


@contextmanager
def without_jobserver():
    # Tools such as the TV planner probe rustc with closed descriptors.
    # Keep Cargo's pipe credentials only for the compiler it launched.
    flags = os.environ.pop("CARGO_MAKEFLAGS", None)
    try:
        yield
    finally:
        if flags is not None:
            os.environ["CARGO_MAKEFLAGS"] = flags


def compile_rustc(*args):
    subprocess.run(args, check=True, close_fds=False)


def members(lib):
    return subprocess.check_output(["ar", "t", lib], text=True).splitlines()


def stamp(path):
    stat = path.stat()
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def module_ir(out, name, single, previous):
    """Reject stale siblings and IR whose module ID does not match the object."""
    if Path(name).name != name:
        raise ValueError("invalid archive member")
    candidates = [(out.parent / name).with_suffix(".ll")]
    if single:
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
    return ir


def tv_sites(ir, scanner):
    from pare_loop_tv import discover_tv

    # The validator may run its own scanner or take the pare-ir path.
    try:
        inspect.signature(discover_tv).bind(ir)
    except TypeError:
        result = discover_tv(ir, scanner)
    else:
        result = discover_tv(ir)
    if isinstance(result, dict):
        return result["sites"], result.get("tv_diagnostics", result.get("diagnostics", []))
    if isinstance(result, tuple):
        return result
    return result, []


def region_blocks(graph, site):
    exits = {site["exit"], site.get("early_exit")}
    blocks = set()
    work = [site["header"]]
    while work:
        block = work.pop()
        if block not in exits and block not in blocks:
            blocks.add(block)
            work.extend(planner.EDGE.findall(graph.get(block, "")))
    return blocks


def discover(ir, mode, get_catalog, record):
    scanner = BIN / "pare-ir"
    sites = []
    if mode == "tv" or (mode == "auto" and Path(__file__).with_name("pare_loop_tv.py").is_file()):
        sites, record["tv_diagnostics"] = tv_sites(ir, scanner)
    witnesses = [] if mode == "tv" else planner.discover(ir, scanner, get_catalog)
    # Only parse CFGs where both planners offered candidates. Keep the TV
    # site if a witness starts on a different edge of the same region.
    shared = {s["function"] for s in sites} & {s["function"] for s in witnesses}
    graphs = {}
    if shared:
        text = ir.read_text()
        graphs = {m[2]: planner.blocks(text, m) for m in planner.DEF.finditer(text) if m[2] in shared}
    unique, covered = {}, {}
    for site in [*sites, *witnesses]:
        fn = site["function"]
        edge = fn, site["preheader"], site["header"]
        if edge in unique:
            continue
        if fn in shared:
            body = region_blocks(graphs.get(fn, {}), site)
            used = covered.setdefault(fn, set())
            if used.intersection(body):
                continue
            used.update(body)
        unique[edge] = site
    return list(unique.values())


def llvm(record, stage, *args):
    start = perf_counter_ns()
    try:
        subprocess.run([BIN / "pare-llvm", stage + "-ll", *args], check=True,
                       capture_output=True)
    finally:
        record[stage + "_ns"] = perf_counter_ns() - start


def failure(record, stage, exc, linker):
    detail = str(exc)
    if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
        detail = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr
    detail = detail.strip() or type(exc).__name__
    record["fallback_reason"] = f"{stage}: {detail.splitlines()[0][:300]}"
    if os.getenv("PARE_STRICT") == "1":
        raise RuntimeError(f"Pare failed for {record['member']} during {stage}: {detail}") from exc
    # rustc suppresses successful linker output. Its parent reports these
    # warnings after the link, from the same per-module record.
    if not linker:
        warn(record)


def warn(record):
    print(f"warning: Pare kept original {record['member']} ({record['fallback_reason']})",
          file=sys.stderr)


def replacements(ctx, names, td):
    out = Path(ctx["out"])
    explicit = os.getenv("PARE_PLAN")
    roundtrip = os.getenv("PARE_ROUNDTRIP") == "1"
    if explicit and roundtrip:
        raise ValueError("choose either round trip or explicit plan")
    mode = os.getenv("PARE_PLANNER", "auto")
    if mode not in ("auto", "tv", "witness"):
        raise ValueError("PARE_PLANNER must be auto, tv or witness")
    if explicit or roundtrip:
        mode = "explicit" if explicit else "roundtrip"
    get_catalog = cache(lambda: planner.catalog(ctx["rustc"], ctx["flags"]))
    records = []
    objects = {}
    try:
        members = [n for n in names if n.startswith(out.name + ".") and n.endswith(".rcgu.o")
                   and "-cgu." in n]
        units = []
        ambiguous = not members or len(set(members)) != len(members)
        for member in members or [out.name]:
            record = dict(member=member, ir=None, planner=mode, sites=[], sites_count=0,
                          tv_diagnostics=[], scan_ns=0, rewrite_ns=0, compile_ns=0, fallback_reason=None)
            records.append(record)
            try:
                if ambiguous:
                    raise ValueError("missing or ambiguous codegen units")
                ir = module_ir(out, member, len(members) == 1, ctx["previous"])
                record["ir"] = str(ir)
                units.append((record, ir))
            except (ValueError, OSError) as exc:
                failure(record, "scan", exc, "linker" in ctx)
        selected = None
        selection_error = None
        if explicit:
            try:
                requested = json.loads(Path(explicit).read_bytes())
                matches = [ir for _, ir in units if requested["input_sha256"] == digest(ir.read_bytes())]
                if len(matches) != 1:
                    raise ValueError("explicit plan must select exactly one module")
                selected, = matches
            except (OSError, ValueError, TypeError, KeyError) as exc:
                selection_error = exc
        for record, ir in units:
            member = record["member"]
            stage = "scan"
            begin = perf_counter_ns()
            try:
                if selection_error:
                    raise selection_error
                if explicit and ir != selected:
                    continue
                if explicit:
                    sites = requested["sites"]
                    if not isinstance(sites, list) or not sites:
                        raise ValueError("empty or malformed explicit plan")
                elif roundtrip:
                    sites = []
                else:
                    sites = discover(ir, mode, get_catalog, record)
                record.update(sites=sites, sites_count=len(sites), scan_ns=perf_counter_ns() - begin)
                if not sites and not roundtrip:
                    continue
                source = ir
                if sites:
                    stage = "rewrite"
                    plan = Path(explicit) if explicit else ir.with_suffix(".plan.json")
                    if not explicit:
                        data = planner.plan(ir, sites)
                        if mode != "witness":
                            data["schema"] = "pare.llvm.v2"
                        save(plan, data)
                    source = ir.with_suffix(".pare.ll")
                    llvm(record, stage, ir, "--plan", plan, "-o", source)
                stage = "compile"
                obj = td / member
                llvm(record, stage, source, "--verify", "-o", obj)
                record["object_sha256"] = digest(obj.read_bytes())
                objects[member] = obj
            except Exception as exc:
                failure(record, stage, exc, "linker" in ctx)
            finally:
                if stage == "scan":
                    record["scan_ns"] = perf_counter_ns() - begin
    finally:
        save(Path(ctx["report"]), dict(schema="pare.llvm.build.v1", modules=records))
    return objects, records


@without_jobserver()
def replace_library(ctx, lib):
    before = members(lib)
    with tempfile.TemporaryDirectory(dir=lib.parent) as tmp:
        td = Path(tmp)
        objects, records = replacements(ctx, before, td)
        if not objects:
            return
        # A failed CGU may have planned sites but retains its original object.
        used = {site["cert"] for rec in records if rec["member"] in objects for site in rec["sites"]}
        expected = before.copy()
        if used:
            embedded = td / "pare_certs_embedded.o"
            archive.emit_weak_leaf_obj(archive.checked(), used, embedded, ctx["rustc"])
            objects[embedded.name] = embedded
            if embedded.name not in expected:
                expected.append(embedded.name)
        copy = td / lib.name
        shutil.copyfile(lib, copy)
        subprocess.run(["ar", "rs", copy, *objects.values()], check=True)
        if members(copy) != expected:
            raise ValueError("archive member list changed")
        for name, obj in objects.items():
            if subprocess.check_output(["ar", "p", copy, name]) != obj.read_bytes():
                raise ValueError(f"archive replacement failed for {name}")
        os.replace(copy, lib)


@without_jobserver()
def link(ctx, args):
    """--test compiles the library source into the harness itself. Replace
    those objects here, before rustc removes its temporary link inputs."""
    out = Path(ctx["out"])
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        inputs = {Path(a).name: a for a in args if a.endswith(".rcgu.o")
                  and Path(a).absolute().parent == out.parent}
        objects, _ = replacements(ctx, inputs, Path(td))
        mapping = {inputs[name]: str(obj) for name, obj in objects.items()}
        subprocess.run([ctx["linker"], *(mapping.get(a, a) for a in args)], check=True)


def codegen_flags(args):
    args = iter(args)
    for arg in args:
        if arg in ("-C", "--codegen"):
            yield next(args, "")
        elif arg.startswith("-C"):
            yield arg[2:]
        elif arg.startswith("--codegen="):
            yield arg.removeprefix("--codegen=")


def lto_enabled(flags):
    enabled = {}
    for flag in flags:
        key, _, value = flag.partition("=")
        key = key.replace("_", "-")
        if key in ("lto", "linker-plugin-lto", "embed-bitcode"):
            enabled[key] = value not in ("no", "off", "false", "n")
    return any(enabled.values())


def run_rustc(rustc, args):
    doctest = args[-1:] == ["-"] and any(a.startswith("@") for a in args)
    if doctest:
        args = [arg for a in args for arg in (Path(a[1:]).read_text().splitlines() if a.startswith("@") else [a])]
    name = option(args, "--crate-name")
    if not name:
        source = next((Path(a) for a in args if a.endswith(".rs") and not a.startswith("-")), None)
        name = source.stem.replace("-", "_") if source else "rust_out"
    lib = option(args, "--crate-type") in ("lib", "rlib") and "--test" not in args
    selected = os.getenv("PARE_CRATES")
    target = not doctest and (selected is None or name in {
        c.strip().replace("-", "_") for c in selected.split(",")})
    flags = list(codegen_flags(args))
    if target and lto_enabled(flags):
        if os.getenv("PARE_STRICT_LTO") == "1":
            raise SystemExit("pare-rustc: IR replacement requires native non-LTO objects")
        target = False
    if lib and not target:
        compile_rustc(rustc, *args)
        return
    out = output(args if option(args, "--crate-name") else [*args, "--crate-name", name]).absolute()
    os.environ["RUSTC"] = rustc
    if target:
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
        ctx = dict(python=sys.executable, out=str(stem), previous=previous, rustc=rustc, report=str(out) + ".pare-ir.json",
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
        compile_rustc(rustc, *args)
        rl = out if explicit else out.with_name("lib" + out.name + ".rlib")
        replace_library(ctx, rl)
        return

    certs = archive.checked()
    store = Path(os.getenv("PARE_CACHE", out.parent / "pare")).resolve()
    key = digest(archive.STORE.read_bytes() + Path(archive.__file__).read_bytes())
    static = store / key / "libpare_certs.a"
    if not static.exists():
        archive.emit(certs, static, rustc)
    compile_rustc(rustc, *args, "-C", f"link-arg={static}")
    if target and Path(ctx["report"]).is_file():
        for record in json.loads(Path(ctx["report"]).read_bytes())["modules"]:
            if record["fallback_reason"]:
                warn(record)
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
