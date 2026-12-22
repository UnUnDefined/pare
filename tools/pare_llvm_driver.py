#!/usr/bin/env python3
"""The Pare pipeline, from rustc's optimized LLVM IR to an audited executable.

pare-rustc starts this file in place of rustc. It also names itself as rustc's
linker, because rustc deletes a final crate's objects right after linking them.

    replacements   IR of each codegen unit -> passes -> checked object
    replace_library, link   swap the changed objects into the rlib or the link
    audit          read the linked kernels back out of the finished ELF

A unit that no pass changes keeps rustc's own object, byte for byte.
"""
from contextlib import ExitStack, contextmanager
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from time import perf_counter_ns

# rustc starts its linker by shebang. Keep the wrapper's interpreter
# even when the virtual environment is not first on PATH.
if __name__ == "__main__" and "PARE_LINK_CONTEXT" in os.environ:
    python = json.loads(os.environ["PARE_LINK_CONTEXT"]).get("python", sys.executable)
    if python != sys.executable:
        os.execv(python, [python, *sys.argv])

import kernel

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("PARE_BIN_DIR", ROOT / "target/release"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write((json.dumps(data, indent=2, sort_keys=True) + "\n").encode())
    os.replace(tmp.name, path)


def stamp(path):
    stat = path.stat()
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


# --- Subprocesses and failures

@contextmanager
def without_jobserver():
    # Pare's tools run rustc with closed descriptors. Keep Cargo's
    # pipe credentials only for the compiler it launched.
    flags = os.environ.pop("CARGO_MAKEFLAGS", None)
    try:
        yield
    finally:
        if flags is not None:
            os.environ["CARGO_MAKEFLAGS"] = flags


def compile_rustc(*args):
    subprocess.run(args, check=True, close_fds=False)


def pare_llvm(stage, *args):
    subprocess.run([BIN / "pare-llvm", stage + "-ll", *args], check=True, capture_output=True)


def llvm(record, stage, *args):
    start = perf_counter_ns()
    try:
        pare_llvm(stage, *args)
    finally:
        record[stage + "_ns"] = perf_counter_ns() - start


def checked_worker(cmd, name):
    """Discard partial output on a native solver crash. Retry at most once."""
    run = subprocess.run(cmd, capture_output=True)
    crashed = run.returncode == -signal.SIGSEGV
    if crashed:
        print(f"warning: Pare {name} worker received SIGSEGV, retrying entire proof",
              file=sys.stderr)
        run = subprocess.run(cmd, capture_output=True)
    run.check_returncode()
    result = json.loads(run.stdout)
    if crashed:
        result["worker_retry"] = "SIGSEGV"
    return result


class CertificationError(ValueError):
    """Proof failure that must stop the build even outside strict mode."""


def warn(record):
    print(f"warning: Pare kept original {record['member']} ({record['fallback_reason']})",
          file=sys.stderr)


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


# --- Binding IR to the codegen unit it came from

# An upstream ThinLTO ModuleID includes the original archive member, down
# to its .rcgu.o suffix. A local CGU and the merged fat CGU have no suffix.
UPSTREAM = re.compile(r"(?P<crate>\w+)-[0-9a-f]+\.(?P=crate)\.[0-9a-z]+-cgu\.\d+\.rcgu\.o")
RUNTIME = {"std", "std_detect", "panic_unwind", "panic_abort", "unwind", "gimli",
           "addr2line", "rustc_demangle", "object", "miniz_oxide"}


def selected_crates():
    names = os.getenv("PARE_CRATES")
    return None if names is None else {c.strip().replace("-", "_") for c in names.split(",")}


def module_id(out, name):
    if (Path(name).name != name or not name.startswith(out.name + ".")
            or not name.endswith(".rcgu.o")):
        raise ValueError("invalid codegen member")
    return name[len(out.name) + 1:-len(".rcgu.o")]


def module_ir(out, name, single, previous):
    """Reject stale siblings and IR whose module ID does not match the object."""
    module = module_id(out, name)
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
    if line != f"; ModuleID = '{module}'":
        raise ValueError(f"mismatched IR {ir} for {name}: {line}")
    return ir


def thin_skip(record, out, crates):
    """Why ThinLTO leaves this unit alone, or None. Upstream crates arrive here too."""
    ident = module_id(out, record["member"])
    dep = UPSTREAM.fullmatch(ident)
    if not dep and not re.fullmatch(r"\w+\.[0-9a-z]+-cgu\.\d+", ident):
        raise ValueError(f"unexpected ThinLTO module ID: {ident}")
    crate = record["crate"] = dep["crate"] if dep else ident.partition(".")[0]
    if crates is not None:
        return None if crate in crates else "PARE_CRATES"
    return "runtime" if dep and crate in RUNTIME and os.getenv("PARE_LTO_STD") != "1" else None


# --- The four synthesis passes

def synthesize(source, ir, record, name, suffix, rewrite, certify):
    """Only publish translated IR after certifying all distinct leaf specs."""
    start = perf_counter_ns()
    raw = source.read_bytes()
    translated, sites, specs, rejected = rewrite(raw.decode())
    record.update({f"{name}_input_sha256": digest(raw), f"{name}_sites": sites,
                   f"{name}_rejected": dict(rejected), f"{name}_sites_count": len(sites),
                   f"{name}_scan_ns": perf_counter_ns() - start})
    if not sites:
        return source, {}
    start = perf_counter_ns()
    try:
        record[f"{name}_kernels"] = [certify(spec) for spec in specs.values()]
    except Exception as exc:
        # A damaged certificate cannot be treated as an ordinary pattern miss.
        if name in ("mathsynth", "codec_opt"):
            raise CertificationError(f"{name}: {exc}") from exc
        raise
    record[f"{name}_cert_ns"] = perf_counter_ns() - start
    output = ir.with_suffix(suffix)
    data = translated.encode()
    output.write_bytes(data)
    record[f"{name}_sha256"] = digest(data)
    return output, specs


def cegis_vec(source, ir, record):
    from pare_x86_cegis_vec.ir_rewrite import rewrite
    from pare_x86_cegis_vec.proof import certify
    return synthesize(source, ir, record, "cegis_vec", ".pare-cv.ll", rewrite, certify)


def loopsynth(source, ir, record):
    from pare_x86_loopsynth.ir_tv import rewrite
    from pare_x86_loopsynth.proof import certify, synth

    def loop_certify(spec):
        if not isinstance(spec, str):
            return certify(spec)
        # Only the integer kernels use string specs. A cold multiply proof
        # has crashed in a real build. Isolate it from the Cargo process.
        cmd = [sys.executable, "-B", "-c",
               "import sys,json; sys.path.insert(0,sys.argv[1]); "
               "from pare_x86_loopsynth.proof import certify; "
               "print(json.dumps(certify(sys.argv[2])))",
               str(Path(__file__).resolve().parent), spec]
        evidence = checked_worker(cmd, "LoopSynth")
        k = synth(spec)
        if (evidence["symbol"], evidence["sha256"]) != (k.symbol, k.code_sha256):
            raise ValueError("LoopSynth worker returned a different kernel")
        return evidence

    return synthesize(source, ir, record, "loopsynth", ".pare-ls.ll", rewrite, loop_certify)


def mathsynth(source, ir, record):
    from pare_x86_math_synth.ir_rewrite import rewrite
    from pare_x86_math_synth.proof import certify
    return synthesize(source, ir, record, "mathsynth", ".pare-ms.ll", rewrite, certify)


def codec_opt(source, ir, record):
    from pare_x86_codec_opt.ir_rewrite import rewrite
    from pare_x86_codec_opt.proof import certify

    def scan(text):
        return rewrite(text, reserved=rewritten_loops(record))

    return synthesize(source, ir, record, "codec_opt", ".pare-co.ll", scan, certify)


# Insertion order also determines the order of archive members.
SYNTH_PASSES = {
    "cegis_vec": cegis_vec,
    "loopsynth": loopsynth,
    # MathSynth skips modules already containing its symbols. CodecOpt
    # can introduce those same CRC calls when splitting a fused loop.
    "mathsynth": mathsynth,
    "codec_opt": codec_opt,
}
EMBEDDED = tuple(f"pare_{name}_embedded.o" for name in SYNTH_PASSES)
# Symbol prefix of each family's leaves -> (evidence key, package that can re-prove them).
FAMILIES = {
    b"__pare_cv_": ("cegis_vec", "pare_x86_cegis_vec"),
    b"__pare_ls_": ("loopsynth", "pare_x86_loopsynth"),
    b"__pare_ms_": ("mathsynth", "pare_x86_math_synth"),
    b"__pare_co_": ("codec_opt", "pare_x86_codec_opt"),
}


def rewritten_loops(record):
    """Reserve original headers, including scalar fallback paths."""
    return {(site["function"], site["header"])
            for stage in SYNTH_PASSES for site in record.get(stage + "_sites", ())
            if "header" in site}


def active_passes():
    passes = {}
    for name, run in SYNTH_PASSES.items():
        flag = "PARE_" + name.upper()
        value = os.getenv(flag, "0")
        if value not in ("0", "1"):
            raise ValueError(f"{flag} must be 0 or 1")
        if value == "1":
            passes[name] = run
    return passes


def leaf_objects(leaves, records, objects, td):
    """Embed the leaves that the compiled units call, one object per family."""
    def add(name, kernels, embed):
        obj = td / f"pare_{name}_embedded.o"
        embed(kernels, obj)
        leaf_digest = digest(obj.read_bytes())
        for record in records:
            if record["member"] not in objects:
                continue
            if name in ("mathsynth", "codec_opt"):
                used = any(sym in kernels for site in record.get("codec_opt_sites", ())
                           for sym in site["symbols"])
                if name == "mathsynth":
                    used = used or record.get("mathsynth_sites")
            else:
                used = record.get(f"{name}_sites")
            if used:
                record[f"{name}_object_sha256"] = leaf_digest
        added[obj.name] = obj

    added = {}
    if leaves["cegis_vec"]:
        from pare_x86_loopsynth.proof import embed
        add("cegis_vec", leaves["cegis_vec"], embed)
    if leaves["loopsynth"]:
        from pare_x86_loopsynth.proof import embed, synth
        add("loopsynth", {sym: synth(spec) for sym, spec in leaves["loopsynth"].items()}, embed)
    # CodecOpt delegates CRC proofs to MathSynth even standalone.
    # Keep one definition per symbol across both passes and all CGUs.
    for symbol in list(leaves["codec_opt"]):
        if symbol.startswith("__pare_ms_"):
            spec = leaves["codec_opt"].pop(symbol)
            if leaves["mathsynth"].setdefault(symbol, spec) != spec:
                raise CertificationError(f"conflicting CRC specs for {symbol}")
    if leaves["mathsynth"]:
        from pare_x86_math_synth.proof import embed
        add("mathsynth", leaves["mathsynth"], embed)
    if leaves["codec_opt"]:
        from pare_x86_codec_opt.proof import embed
        add("codec_opt", leaves["codec_opt"], embed)
    return added


# --- Opt-in passes: slice facts for LLVM, and the machine-code optimizer

def paired_compilation(ctx, rustc, args, stack, lib):
    """A private sibling build. Neither debug flags nor MIR output are
    requested of the invocation producing the user's native objects.
    """
    start = perf_counter_ns()
    directory = Path(stack.enter_context(tempfile.TemporaryDirectory(
        dir=Path(ctx["out"]).parent)))
    clean = []
    it = iter(args)
    for arg in it:
        if arg in ("--out-dir", "--emit", "-o", "--json", "--error-format"):
            next(it)
        elif arg in ("-C", "--codegen", "-Z"):
            value = next(it)
            if not value.startswith(("incremental=", "temps-dir=")):
                clean.extend((arg, value))
        elif not arg.startswith(("-Cllvm-args=-preserve-ll-uselistorder", "--out-dir=",
                                 "--emit=", "-Cincremental=", "-Ztemps-dir=", "--json=",
                                 "--error-format=", "--codegen=incremental=")):
            clean.append(arg)
    mir = directory / "paired.mir"
    clean += ["--out-dir", str(directory), "-Cdebuginfo=2", "-Zmir-include-spans=yes"]
    if "temps" in ctx:
        # Mirror rustc's small-CGU merging. --emit=llvm-ir forces a
        # different partition on builds without explicit codegen-units.
        clean += [f"--emit=mir={mir},link", "-Ztemps-dir=" + str(directory)]
        if not lib:
            clean.append("-Clinker=/bin/true")
    else:
        clean.append(f"--emit=mir={mir},llvm-ir")
    subprocess.run([rustc, *clean], check=True, close_fds=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if not mir.is_file():
        raise ValueError("missing paired MIR")
    ctx["inline_vec"] = str(directory)
    ctx["inline_vec_emission_ns"] = perf_counter_ns() - start


def inline_ir_view(ir):
    # LLVM 23 can print invalid use counts on folded ptrtoint constants
    # or untyped inline asm. This affects either save-temps disassembly.
    # Drop only these printing directives in a private view.
    data = ir.read_bytes()
    if b"uselistorder i64 ptrtoint " not in data and b"uselistorder ptr asm " not in data:
        return ir
    view = ir.with_suffix(".ordered.ll")
    view.write_bytes(re.sub(rb"^ *uselistorder (?:i64 ptrtoint|ptr asm) .*\n", b"",
                            data, flags=re.M))
    return view


def inline_vec(ctx, record, ir):
    from pare_inline_vec import live_inline_vec

    start = perf_counter_ns()
    try:
        root = Path(ctx["inline_vec"])
        member = record["member"]
        record.update(mir_slices_matched=0, assumes_proved_unsat=0,
                      functions_vectorized=0, vector_loops_added=0, inline_vec_functions=[])
        paired = root / ir.name.replace(".ordered.ll", ".ll")
        if "temps" in ctx:
            bc = (root / member).with_suffix(".bc")
            if bc.is_file():
                llvm(record, "disassemble", bc, "-o", paired)

        def first_line(path):
            with path.open("rb") as f:
                return f.readline()

        if not paired.is_file() or first_line(paired) != first_line(ir):
            record["inline_vec_skipped"] = "no_matching_paired_cgu"
            return ir
        budget = int(os.getenv("PARE_INLINE_VEC_MAX_MIB", "128"))
        if budget and paired.stat().st_size > budget * 1024**2:
            record["inline_vec_skipped"] = "debug_ir_size_budget"
            return ir
        if "temps" in ctx:
            paired = inline_ir_view(paired)
        native = ir.read_bytes()
        width = os.getenv("PARE_INLINE_VEC_WIDTH", "auto")
        data = live_inline_vec(native, paired.read_bytes(), (root / "paired.mir").read_text(),
                               record, prefer_width=width if width == "auto" else int(width))
        if data == native:
            return ir
        output = ir.with_suffix(".pare-inline-vec.ll")
        output.write_bytes(data)
        return output
    finally:
        record["inline_vec_ns"] = perf_counter_ns() - start


def machine_optimizer():
    """The proof-carrying machine-code pass, when PARE_X86OPT=1 asks for it."""
    mode = os.getenv("PARE_X86OPT", "0").lower()
    if mode in ("0", "off", "false", ""):
        return None
    if mode not in ("1", "on", "true"):
        raise ValueError("PARE_X86OPT must be 1/on/true or 0/off/false")
    from pare_x86opt import driver

    return driver


# --- One build: units in, replacement objects out

def scan_units(ctx, names, records):
    """Yield (record, IR) for each codegen unit whose IR provably belongs to its object."""
    out = Path(ctx["out"])
    crates = selected_crates()
    members = [n for n in names if n.startswith(out.name + ".") and n.endswith(".rcgu.o")
               and "-cgu." in n]
    ambiguous = not members or len(set(members)) != len(members)
    if ctx["lto_mode"] == "fat" and len(members) != 1:
        ambiguous = True
    for member in members or [out.name]:
        record = dict(member=member, ir=None, compile_ns=0, fallback_reason=None)
        records.append(record)
        try:
            if ambiguous:
                raise ValueError("missing or ambiguous codegen units")
            if ctx["lto_mode"] == "thin":
                skip = thin_skip(record, out, crates)
                if skip:
                    record["skipped"] = skip
                    continue
            if "temps" in ctx:
                # A private, initially empty temps-dir binds the final
                # bitcode to this invocation. Never read .no-opt.bc.
                bc = (Path(ctx["temps"]) / member).with_suffix(".bc")
                llvm(record, "disassemble", bc, "-o", (out.parent / member).with_suffix(".ll"))
            ir = module_ir(out, member, len(members) == 1, ctx["previous"])
            if ctx.get("inline_vec"):
                ir = inline_ir_view(ir)
            record["ir"] = str(ir)
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            failure(record, "scan", exc, "linker" in ctx)
            continue
        yield record, ir


def replacements(ctx, names, td, original):
    """`original(member)` returns the bytes of rustc's own object for a codegen unit."""
    linker = "linker" in ctx
    passes = active_passes()
    x86opt = machine_optimizer()
    records = []
    objects = {}
    leaves = {name: {} for name in SYNTH_PASSES}
    try:
        for record, ir in list(scan_units(ctx, names, records)):
            member = record["member"]
            source = ir
            if ctx.get("inline_vec"):
                try:
                    source = inline_vec(ctx, record, ir)
                except Exception as exc:
                    failure(record, "inline_vec", exc, linker)
            # Each pass consumes the previous verified translation. A CGU
            # contributes no leaves until the entire chain compiles.
            pending = {}
            try:
                for name, run in passes.items():
                    source, kernels = run(source, ir, record)
                    if record[f"{name}_sites"]:
                        pending[name] = kernels
            except CertificationError:
                raise
            except Exception as exc:
                failure(record, name, exc, linker)
                continue
            obj = td / member
            if source != ir:
                try:
                    # Preserve per-function CPU/features, including mixed post-LTO
                    # modules. Repeating the host flags here would erase them.
                    # Both Rust validators bind to the final buffer, even when
                    # a later pass has added more calls to the same module.
                    checks = []
                    if pending:
                        final = record[f"{next(reversed(pending))}_sha256"]
                        if digest(source.read_bytes()) != final:
                            raise ValueError("translated IR digest mismatch")
                        if pending.get("loopsynth"):
                            checks.extend(["--loopsynth-sha256", final])
                        if pending.get("cegis_vec"):
                            checks.extend(["--cegis-vec-sha256", final])
                    llvm(record, "compile", source, "--verify", "-o", obj, "--opt", ctx["opt"], *checks)
                    for name, kernels in pending.items():
                        leaves[name].update(kernels)
                    record["object_sha256"] = digest(obj.read_bytes())
                    objects[member] = obj
                except Exception as exc:
                    failure(record, "compile", exc, linker)
                    continue
            if x86opt:
                # The unit's machine code, as this build would otherwise ship it: the
                # object just compiled from rewritten IR, or rustc's own. A unit that
                # the optimizer leaves alone keeps exactly that object.
                try:
                    baseline = obj.read_bytes() if member in objects else original(member)
                    # `ar` names a member after its file, so keep the member's own name.
                    better = td / "x86opt" / member
                    better.parent.mkdir(exist_ok=True)
                    if x86opt.optimize_unit(ir=source, baseline=baseline, out=better, llvm=pare_llvm,
                                            rustc=ctx["rustc"], opt=ctx["opt"], record=record):
                        record["object_sha256"] = digest(better.read_bytes())
                        objects[member] = better
                except Exception as exc:
                    failure(record, "x86opt", exc, linker)
        objects.update(leaf_objects(leaves, records, objects, td))
    finally:
        report = dict(schema="pare.llvm.build.v1", lto_mode=ctx["lto_mode"], modules=records)
        if "inline_vec_emission_ns" in ctx:
            report["inline_vec_emission_ns"] = ctx["inline_vec_emission_ns"]
        save(Path(ctx["report"]), report)
    return objects


def members(lib):
    return subprocess.check_output(["ar", "t", lib], text=True).splitlines()


@without_jobserver()
def replace_library(ctx, lib):
    before = members(lib)
    with tempfile.TemporaryDirectory(dir=lib.parent) as tmp:
        td = Path(tmp)
        objects = replacements(
            ctx, before, td, lambda member: subprocess.check_output(["ar", "p", lib, member]))
        if not objects:
            return
        copy = td / lib.name
        shutil.copyfile(lib, copy)
        subprocess.run(["ar", "rs", copy, *objects.values()], check=True)
        if members(copy) != before + [name for name in EMBEDDED if name in objects]:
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
        obj_dir = Path(ctx.get("temps", out.parent))
        paths = [a for a in args if a.endswith(".rcgu.o") and Path(a).absolute().parent == obj_dir]
        inputs = {Path(a).name: a for a in paths}
        objects = replacements(ctx, [Path(a).name for a in paths], Path(td),
                               lambda member: Path(inputs[member]).read_bytes())
        embedded = [str(objects.pop(name)) for name in EMBEDDED if name in objects]
        mapping = {inputs[name]: str(obj) for name, obj in objects.items()}
        subprocess.run([ctx["linker"], *(mapping.get(a, a) for a in args), *embedded], check=True)


# --- The audit of the finished ELF

def linked_certificates(binary):
    """Evidence for every family present in this ELF. A transitive archive can
    supply a leaf even when no pass ran on the final crate."""
    data = binary.read_bytes()
    certs = {}
    for prefix, (name, package) in FAMILIES.items():
        if prefix in data:
            for cert in import_module(package + ".proof").linked(binary):
                certs[cert["cert_key"]] = dict(cert, family=name)
    return certs


def audit(binary, certs):
    """Every Pare symbol must be known, aligned, and hold exactly the certified bytes."""
    data = binary.read_bytes()
    names = subprocess.check_output(["nm", "--defined-only", binary]).splitlines()
    if not any(line.strip() for line in names):
        raise ValueError("stripped or empty ELF")
    evidence = {}
    for line in names:
        if not line.strip():
            continue
        name = line.split()[-1]
        if not name.startswith(b"__pare_"):
            continue
        symbol = name.decode()
        if symbol not in certs:
            raise ValueError(f"unknown Pare symbol {symbol!r}")
        cert = certs[symbol]
        found = kernel.extract(data, name, cert["bytes_len"])
        if found.address % 32 or digest(found.code) != cert["bytes_sha256"]:
            raise ValueError(f"linked bytes or alignment differ for {symbol!r}")
        evidence[symbol] = dict(symbol=symbol, address=found.address, offset=found.offset,
                                size=len(found.code), sha256=digest(found.code), axioms=[])
    return evidence


# --- The rustc invocation

def options(args, key):
    for i, arg in enumerate(args):
        if arg == key:
            yield args[i + 1]
        elif arg.startswith(key + "="):
            yield arg[len(key) + 1:]
        elif key == "-C" and arg.startswith(key):
            yield arg[len(key):]


def option(args, key, default=None):
    return next(options(args, key), default)


def output(args):
    emits = [e for vals in options(args, "--emit") for e in vals.split(",")]
    explicit = next((e[5:] for e in emits if e.startswith("link=")), option(args, "-o"))
    if explicit:
        return Path(explicit)
    extra = next((v[15:] for v in options(args, "-C") if v.startswith("extra-filename=")), "")
    return Path(option(args, "--out-dir", ".")) / (option(args, "--crate-name") + extra)


def codegen_flags(args):
    args = iter(args)
    for arg in args:
        if arg == "-O":
            yield "opt-level=2"
            continue
        if arg in ("-C", "--codegen"):
            flag = next(args, "")
        elif arg.startswith("-C"):
            flag = arg[2:]
        elif arg.startswith("--codegen="):
            flag = arg.removeprefix("--codegen=")
        else:
            continue
        key, sep, value = flag.partition("=")
        yield key.replace("_", "-") + sep + value


def lto_options(flags):
    settings = {}
    for flag in flags:
        key, _, value = flag.partition("=")
        settings[key.replace("_", "-")] = value or "yes"

    def enabled(key):
        return settings.get(key, "no") not in ("no", "off", "false", "n")

    mode = "off"
    if enabled("lto"):
        mode = "thin" if settings["lto"] == "thin" else "fat"
    return mode, enabled("linker-plugin-lto"), enabled("embed-bitcode")


def run_rustc(rustc, args):
    with ExitStack() as stack:
        run_compiler(rustc, args, stack)


def run_compiler(rustc, args, stack):
    if os.getenv("PARE_AUTO") == "1":
        for name in SYNTH_PASSES:
            os.environ.setdefault("PARE_" + name.upper(), "1")
    name = option(args, "--crate-name")
    if not name:
        source = next((Path(a) for a in args if a.endswith(".rs") and not a.startswith("-")), None)
        name = source.stem.replace("-", "_") if source else "rust_out"
    lib = option(args, "--crate-type") in ("lib", "rlib") and "--test" not in args
    selected = selected_crates()
    flags = list(codegen_flags(args))
    lto, plugin, bitcode = lto_options(flags)
    # ThinLTO selects individual upstream modules at link time. FatLTO
    # offers just one indivisible module, selected by the final crate name.
    target = selected is None or name in selected or lto == "thin"
    if lib and (not target or lto != "off" or plugin or bitcode):
        compile_rustc(rustc, *args)
        return
    if plugin:
        if os.getenv("PARE_STRICT_LTO") == "1":
            raise SystemExit("pare-rustc: external linker-plugin-lto provides no post-LTO native objects")
        compile_rustc(rustc, *args)
        return
    out = output(args if option(args, "--crate-name") else [*args, "--crate-name", name]).absolute()
    os.environ["RUSTC"] = rustc
    if target:
        # Adding a second emit kind changes rustc's interpretation of -o.
        # Keep the requested link path separate from the CGU filename stem.
        emit = [v for group in options(args, "--emit") for v in group.split(",")]
        if any(v.startswith("llvm-ir=") for v in emit):
            raise ValueError("Pare needs compiler-selected llvm-ir paths")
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
        stem.parent.mkdir(exist_ok=True, parents=True)
        previous = {p.name: stamp(p) for p in stem.parent.glob(stem.name + ".*ll")}
        level = next((v[10:] for v in reversed(flags) if v.startswith("opt-level=")), "0")
        ctx = dict(python=sys.executable, out=str(stem), previous=previous, rustc=rustc,
                   report=str(out) + ".pare-ir.json", lto_mode=lto,
                   opt="2" if level in ("s", "z") else level)
        # Asking rustc for textual IR implicitly forces a single CGU.
        # Even -Ccodegen-units=16 disables rustc's small-CGU merging.
        # Preserve the compiler's partitioner for default non-LTO builds.
        if not option(args, "--emit"):
            args.append("--emit=link")
        default_partition = not any(v.startswith(("codegen-units=", "save-temps")) for v in flags)
        inline = os.getenv("PARE_INLINE_VEC") == "1"
        # Textual IR normally adds names to the embedded .llvmbc section.
        # Likewise -preserve-bc-uselistorder changes that section even in
        # a CGU with no hits. Keep both native defaults when scanning libraries.
        native_bc = (lib and any(os.getenv("PARE_" + key.upper()) == "1" for key in SYNTH_PASSES)
                     and not any(v.startswith("embed-bitcode=") for v in flags))
        # Even with explicit partitions, textual IR emission changes the
        # rmeta fingerprint of a plain rlib. Read the saved native bitcode
        # when possible, respecting the caller's own save-temps setting.
        saved_native = native_bc and not inline and not any(v.startswith("save-temps") for v in flags)
        if ("llvm-ir" not in emit and lto == "off" and (default_partition or saved_native)
                and not any("temps-dir" in a for a in args)
                and "nightly" in subprocess.check_output([rustc, "--version"], text=True, close_fds=False)):
            ctx["temps"] = stack.enter_context(tempfile.TemporaryDirectory(dir=stem.parent))
            args.extend(["-Csave-temps", "-Ztemps-dir=" + ctx["temps"]])
            if not native_bc:
                args.append("-Cllvm-args=-preserve-bc-uselistorder")
        elif "llvm-ir" not in emit:
            # Instruction selection can depend on LLVM use-list iteration
            # order, which an ordinary textual IR dump loses.
            args.extend(["--emit=llvm-ir", "-Cllvm-args=-preserve-ll-uselistorder"])
            # Asking for IR normally makes rustc name anonymous constants.
            # Retain native naming (including promoted ThinLTO symbols) in
            # both invocations. The resulting objects keep native .strtab.
            if (inline or native_bc) and not any("fewer-names" in a for a in args):
                args.append("-Zfewer-names=yes")
        if inline and not any(f.startswith("no-vectorize-loops") for f in flags):
            try:
                paired_compilation(ctx, rustc, args, stack, lib)
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                failure(dict(member=name), "inline_vec emission", exc, False)
        if not lib:
            ctx["linker"] = next((v[7:] for v in reversed(flags) if v.startswith("linker=")), "cc")
            os.environ["PARE_LINK_CONTEXT"] = json.dumps(ctx)
            args.append(f"-Clinker={Path(__file__).resolve()}")
    if lib:
        compile_rustc(rustc, *args)
        replace_library(ctx, out if explicit else out.with_name("lib" + out.name + ".rlib"))
        return

    lock = Path(str(out) + ".pare-lock.json")
    try:
        compile_rustc(rustc, *args)
        if target and Path(ctx["report"]).is_file():
            for record in json.loads(Path(ctx["report"]).read_bytes())["modules"]:
                if record.get("fallback_reason"):
                    warn(record)
        certs = linked_certificates(out)
        leaves = audit(out, certs)
        for symbol, leaf in leaves.items():
            leaf[certs[symbol]["family"]] = certs[symbol]["proof"]
        save(lock, dict(schema="pare.audit.v1", integration="llvm_ir", binary=str(out),
                        binary_sha256=digest(out.read_bytes()), leaves=leaves))
    except Exception:
        out.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    if "PARE_LINK_CONTEXT" in os.environ:
        link(json.loads(os.environ.pop("PARE_LINK_CONTEXT")), sys.argv[1:])
    else:
        run_rustc(sys.argv[1], sys.argv[2:])
