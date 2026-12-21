#!/usr/bin/env python3
"""IR mode of pare-rustc. Intercept both archives and rustc's direct links."""
import inspect
import json
import os
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path
import re
import shutil
import signal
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


def witness_sites(ir, scanner, get_catalog):
    # LLVM prints use-list directives after the final terminator. They are
    # not instructions, but the text witness matcher treats them as such.
    # Only its CFG view omits them. Plans, TV and codegen use the exact IR.
    raw = ir.read_bytes()
    if b"\n  uselistorder " not in raw:
        return planner.discover(ir, scanner, get_catalog)
    with tempfile.TemporaryDirectory(dir=ir.parent) as td:
        view = Path(td) / ir.name
        view.write_bytes(re.sub(rb"^  uselistorder [^\n]*\n", b"", raw, flags=re.M))
        return planner.discover(view, scanner, get_catalog)


def discover(ir, mode, get_catalog, record):
    scanner = BIN / "pare-ir"
    sites = []
    if mode == "tv" or (mode == "auto" and Path(__file__).with_name("pare_loop_tv.py").is_file()):
        sites, record["tv_diagnostics"] = tv_sites(ir, scanner)
    witnesses = [] if mode == "tv" else witness_sites(ir, scanner, get_catalog)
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
        key = "bce_rewrite_ns" if stage == "bce" else stage + "_ns"
        record[key] = perf_counter_ns() - start


def failure(record, stage, exc, linker):
    detail = str(exc)
    if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
        detail = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr
    detail = detail.strip() or type(exc).__name__
    key = "bce_fallback_reason" if stage.startswith("bce ") else "fallback_reason"
    record[key] = f"{stage}: {detail.splitlines()[0][:300]}"
    if os.getenv("PARE_STRICT") == "1":
        raise RuntimeError(f"Pare failed for {record['member']} during {stage}: {detail}") from exc
    # rustc suppresses successful linker output. Its parent reports these
    # warnings after the link, from the same per-module record.
    if not linker:
        warn(record, key)


def warn(record, key):
    action = "skipped BCE for" if key == "bce_fallback_reason" else "kept original"
    print(f"warning: Pare {action} {record['member']} ({record[key]})", file=sys.stderr)


def bce_planner():
    mode = os.getenv("PARE_BCE", "auto").lower()
    if mode in ("0", "off", "false"):
        return None
    if mode not in ("auto", "1", "on", "true"):
        raise ValueError("PARE_BCE must be auto, 1/on/true or 0/off/false")
    try:
        from pare_bce import discover_bce
    except ImportError as exc:
        if mode == "auto":
            return None
        raise RuntimeError(f"PARE_BCE={mode} requires pare_bce.discover_bce: {exc}") from exc
    return isolated_bce


def isolated_bce(source, *, timeout_ms, allow_version_loop):
    """Contain native solver faults outside the linker and rustc wrapper.

    Never consume partial stdout. A fresh process must independently re-prove
    the entire module. A second crash follows the normal strict error path.
    """
    cmd = [sys.executable, "-B", ROOT / "tools/pare_bce.py", source,
           "--timeout-ms", str(timeout_ms)]
    if not allow_version_loop:
        cmd.append("--no-version-loop")
    return checked_worker(cmd, "BCE")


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


def rewrite_bce(ir, source, discover_bce, record, linker):
    """Bind the proof to the exact CFG left by SIMD, preserving that IR on failure."""
    record.update(bce_sites=[], bce_sites_count=0, bce_eliminated=0, bce_versioned_loops=0,
                  bce_versioned_checks=0, bce_rewrite_ns=0, bce_fallback_reason=None)
    start = perf_counter_ns()
    try:
        version = os.getenv("PARE_BCE_VERSION_LOOP", "1") != "0"
        result = discover_bce(source, timeout_ms=int(os.getenv("PARE_BCE_TIMEOUT_MS", "250")),
                              allow_version_loop=version)
        if result.get("worker_retry"):
            record["bce_worker_retry"] = result["worker_retry"]
        sites = result["sites"]
        if result["schema"] != "pare.bce.v1" or not isinstance(sites, list):
            raise ValueError("invalid BCE plan")
        loops = [s for s in sites if s["kind"] == "version_loop"]
        eliminated = sum(s["kind"] == "eliminate" for s in sites)
        if eliminated + len(loops) != len(sites) or (loops and not version):
            raise ValueError("unexpected BCE site kind")
        record.update(bce_sites=sites, bce_sites_count=len(sites), bce_eliminated=eliminated,
                      bce_versioned_loops=len(loops),
                      bce_versioned_checks=sum(len(s.get("eliminations", [])) for s in loops))
        if not sites:
            return source
        sha = digest(source.read_bytes())
        if result["input_sha256"] != sha:
            raise ValueError("BCE input_sha256 mismatch")
    except Exception as exc:
        failure(record, "bce scan", exc, linker)
        return source
    finally:
        record["bce_scan_ns"] = perf_counter_ns() - start

    try:
        plan = ir.with_suffix(".bce.plan.json")
        save(plan, dict(schema="pare.bce.v1", input_sha256=sha, sites=sites))
        output = ir.with_suffix(".pare-bce.ll")
        previous = stamp(output) if output.is_file() else None
        flags = ["--no-post-opt"] if os.getenv("PARE_BCE_POST_OPT") == "0" else []
        llvm(record, "bce", source, "--plan", plan, "-o", output, "--verify", *flags)
        if not output.is_file() or stamp(output) == previous:
            raise ValueError("bce-ll did not produce fresh IR")
        return output
    except Exception as exc:
        failure(record, "bce rewrite", exc, linker)
        return source


def cegis_candidates(ir, record, cache_dir):
    """Cache certified whole-function maps. They are not static SIMD plan sites."""
    start = perf_counter_ns()
    record["cegis_sites"] = []
    try:
        from pare_cegis import synthesize

        cache_dir = Path(cache_dir).expanduser()
        rewritten = {s["function"] for s in record.get("sites", [])}
        if not record.get("bce_fallback_reason"):
            rewritten.update(s["function"] for s in record.get("bce_sites", []))
        raw = ir.read_bytes()
        text = raw.decode()
        attempts = 0
        for match in planner.DEF.finditer(text):
            name = match[2]
            if name in rewritten or not match[1].rstrip().endswith("void"):
                continue
            if not match[3].startswith("ptr ") or "i64 " not in match[3]:
                continue
            body = text[match.end():text.index("\n}", match.end())]
            if not all(op in body for op in (" = phi ", " = load ", "store ")):
                continue
            # Let the lifter decide purity and the authenticated cache decide
            # reuse. A cold proof can take seconds, so only try a second map
            # after a quick rejection or a warm hit.
            attempts += 1
            try:
                entry = synthesize(raw, symbol=name, cache_dir=cache_dir)
                record["cegis_sites"].append(dict(
                    function=name, symbol=entry["symbol"], loop_sha256=entry["loop_sha256"],
                    abi_sig=entry["abi_sig"], bytes_sha256=entry["bytes_sha256"]))
            except Exception as exc:
                record.setdefault("cegis_diagnostics", []).append(dict(function=name, reason=str(exc)[:300]))
            if attempts == 2 or perf_counter_ns() - start >= 250_000_000:
                break
    except Exception as exc:
        record["cegis_diagnostics"] = [dict(reason=str(exc)[:300])]
    finally:
        record["cegis_ns"] = perf_counter_ns() - start
    return record["cegis_sites"]


def pare_llvm(stage, *args):
    subprocess.run([BIN / "pare-llvm", stage + "-ll", *args], check=True, capture_output=True)


def machine_optimizer():
    """The proof-carrying machine-code pass, when PARE_X86OPT=1 asks for it."""
    mode = os.getenv("PARE_X86OPT", "0").lower()
    if mode in ("0", "off", "false", ""):
        return None
    if mode not in ("1", "on", "true"):
        raise ValueError("PARE_X86OPT must be 1/on/true or 0/off/false")
    from pare_x86opt import driver

    return driver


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
        if name in ("mathsynth", "codec_opt", "bitpack", "pixel_math"):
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
        kernel = synth(spec)
        if (evidence["symbol"], evidence["sha256"]) != (kernel.symbol, kernel.code_sha256):
            raise ValueError("LoopSynth worker returned a different kernel")
        return evidence

    return synthesize(source, ir, record, "loopsynth", ".pare-ls.ll", rewrite, loop_certify)


def mathsynth(source, ir, record):
    from pare_x86_math_synth.ir_rewrite import rewrite as math_rewrite
    from pare_x86_math_synth.proof import certify as math_certify
    return synthesize(source, ir, record, "mathsynth", ".pare-ms.ll", math_rewrite, math_certify)


class CertificationError(ValueError):
    """Proof failure that must stop the build even outside strict mode."""


def rewritten_loops(record):
    """Reserve original headers, including scalar fallback paths."""
    return {(site["function"], site["header"])
            for stage in SYNTH_PASSES for site in record.get(stage + "_sites", ())
            if "header" in site}


def codec_opt(source, ir, record):
    from pare_x86_codec_opt.ir_rewrite import rewrite
    from pare_x86_codec_opt.proof import certify

    def scan(text):
        return rewrite(text, reserved=rewritten_loops(record))

    return synthesize(source, ir, record, "codec_opt", ".pare-co.ll", scan, certify)


def bitpack(source, ir, record):
    from pare_x86_bitpack.ir_rewrite import rewrite as bitpack_rewrite
    from pare_x86_bitpack.proof import certify as bitpack_certify

    def scan(text):
        return bitpack_rewrite(text, reserved=rewritten_loops(record))

    return synthesize(source, ir, record, "bitpack", ".pare-bp.ll", scan, bitpack_certify)


def pixel_math(source, ir, record):
    from pare_x86_pixel_math.ir_rewrite import rewrite_specs as pixel_rewrite
    from pare_x86_pixel_math.proof import certify as pixel_certify

    def scan(text):
        translated, sites, specs, rejected = pixel_rewrite(text, reserved=rewritten_loops(record))
        return translated, sites, specs, Counter(item["reason"] for item in rejected)

    return synthesize(source, ir, record, "pixel_math", ".pare-pm.ll", scan, pixel_certify)


# Insertion order also determines the order of archive members.
SYNTH_PASSES = {
    "cegis_vec": cegis_vec,
    "loopsynth": loopsynth,
    # MathSynth skips modules already containing its symbols. CodecOpt
    # can introduce those same CRC calls when splitting a fused loop.
    "mathsynth": mathsynth,
    "codec_opt": codec_opt,
    "bitpack": bitpack,
    "pixel_math": pixel_math,
}
EMBEDDED = tuple(f"pare_{name}_embedded.o" for name in SYNTH_PASSES)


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


def inline_vec(ctx, record, ir, source, discover_bce):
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
            return source
        budget = int(os.getenv("PARE_INLINE_VEC_MAX_MIB", "128"))
        if budget and paired.stat().st_size > budget * 1024**2:
            record["inline_vec_skipped"] = "debug_ir_size_budget"
            return source
        if "temps" in ctx:
            paired = inline_ir_view(paired)
        # Prove BCE again on the private build, never reuse a plan across
        # inputs. A differing result cannot pass the definition check.
        if discover_bce and record.get("bce_sites_count") and not record.get("bce_fallback_reason"):
            audit = dict(member=member)
            paired = rewrite_bce(paired, paired, discover_bce, audit, "linker" in ctx)
            record["inline_vec_bce_sites"] = audit.get("bce_sites_count", 0)
        native = source.read_bytes()
        width = os.getenv("PARE_INLINE_VEC_WIDTH", "auto")
        data = live_inline_vec(native, paired.read_bytes(), (root / "paired.mir").read_text(),
                               record, prefer_width=width if width == "auto" else int(width))
        if data == native:
            return source
        output = ir.with_suffix(".pare-inline-vec.ll")
        output.write_bytes(data)
        return output
    finally:
        record["inline_vec_ns"] = perf_counter_ns() - start


def replacements(ctx, names, td, original=None):
    """`original(member)` returns the bytes of rustc's own object for a codegen unit."""
    out = Path(ctx["out"])
    explicit = os.getenv("PARE_PLAN")
    roundtrip = os.getenv("PARE_ROUNDTRIP") == "1"
    x86opt = machine_optimizer()
    if explicit and roundtrip:
        raise ValueError("choose either round trip or explicit plan")
    mode = os.getenv("PARE_PLANNER", "auto")
    if mode not in ("auto", "tv", "witness"):
        raise ValueError("PARE_PLANNER must be auto, tv or witness")
    discover_bce = cegis_cache = None
    if explicit or roundtrip:
        mode = "explicit" if explicit else "roundtrip"
    else:
        discover_bce = bce_planner()
        if os.getenv("PARE_CEGIS") == "1":
            cache_root = Path(os.getenv("PARE_CACHE", "~/.cache/pare"))
            cegis_cache = os.getenv("PARE_CEGIS_CACHE") or cache_root / "cegis"
    get_catalog = cache(lambda: planner.catalog(ctx["rustc"], ctx["flags"]))
    lto = ctx.get("lto_mode", "off")
    crates = selected_crates()
    records = []
    objects = {}
    leaves = {name: {} for name in SYNTH_PASSES}

    def active(flag):
        value = os.getenv(flag, "0")
        if value not in ("0", "1"):
            raise ValueError(f"{flag} must be 0 or 1")
        return value == "1" and not (explicit or roundtrip)

    passes = {name: run for name, run in SYNTH_PASSES.items() if active("PARE_" + name.upper())}
    try:
        members = [n for n in names if n.startswith(out.name + ".") and n.endswith(".rcgu.o")
                   and "-cgu." in n]
        units = []
        ambiguous = not members or len(set(members)) != len(members)
        if lto == "fat" and len(members) != 1:
            ambiguous = True
        for member in members or [out.name]:
            record = dict(member=member, ir=None, planner=mode, sites=[], sites_count=0,
                          tv_diagnostics=[], scan_ns=0, rewrite_ns=0, compile_ns=0, fallback_reason=None)
            records.append(record)
            try:
                if ambiguous:
                    raise ValueError("missing or ambiguous codegen units")
                if lto == "thin":
                    ident = module_id(out, member)
                    dep = UPSTREAM.fullmatch(ident)
                    if not dep and not re.fullmatch(r"\w+\.[0-9a-z]+-cgu\.\d+", ident):
                        raise ValueError(f"unexpected ThinLTO module ID: {ident}")
                    crate = dep["crate"] if dep else ident.partition(".")[0]
                    record["crate"] = crate
                    if crates is not None:
                        if crate not in crates:
                            record["skipped"] = "PARE_CRATES"
                            continue
                    elif dep and crate in RUNTIME and os.getenv("PARE_LTO_STD") != "1":
                        record["skipped"] = "runtime"
                        continue
                if "temps" in ctx:
                    # A private, initially empty temps-dir binds the final
                    # bitcode to this invocation. Never read .no-opt.bc.
                    bc = (Path(ctx["temps"]) / member).with_suffix(".bc")
                    dest = (out.parent / member).with_suffix(".ll")
                    llvm(record, "disassemble", bc, "-o", dest)
                ir = module_ir(out, member, len(members) == 1, ctx["previous"])
                if ctx.get("inline_vec"):
                    ir = inline_ir_view(ir)
                record["ir"] = str(ir)
                units.append((record, ir))
            except (ValueError, OSError, subprocess.CalledProcessError) as exc:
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
                if not ctx.get("simd", True) and not roundtrip:
                    record["simd_skipped"] = "target requires avx2, bmi1 and popcnt"
                    if explicit:
                        raise ValueError(record["simd_skipped"])
                    sites = []
                elif explicit:
                    sites = requested["sites"]
                    if not isinstance(sites, list) or not sites:
                        raise ValueError("empty or malformed explicit plan")
                elif roundtrip or os.getenv("PARE_SIMD", "1") == "0":
                    # PARE_SIMD=0 leaves the IR alone, so that a later pass (BCE, or the
                    # machine-code optimizer) can be measured by itself.
                    sites = []
                else:
                    sites = discover(ir, mode, get_catalog, record)
                if not ctx.get("fma", True):
                    allowed = [s for s in sites if not s["cert"].startswith(("fp:fma_", "fp:dot_"))]
                    if explicit and len(allowed) != len(sites):
                        raise ValueError("explicit plan requires target feature fma")
                    sites = allowed
                record.update(sites=sites, sites_count=len(sites), scan_ns=perf_counter_ns() - begin)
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
            except Exception as exc:
                failure(record, stage, exc, "linker" in ctx)
                continue
            finally:
                if stage == "scan":
                    record["scan_ns"] = perf_counter_ns() - begin

            if discover_bce:
                source = rewrite_bce(ir, source, discover_bce, record, "linker" in ctx)
            if ctx.get("inline_vec"):
                try:
                    source = inline_vec(ctx, record, ir, source, discover_bce)
                except Exception as exc:
                    failure(record, "inline_vec", exc, "linker" in ctx)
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
                failure(record, name, exc, "linker" in ctx)
                continue
            if cegis_cache and ctx.get("simd", True):
                cegis_candidates(ir, record, cegis_cache)
            machine = x86opt is not None and not roundtrip and original is not None
            if source == ir and not roundtrip and not machine:
                continue
            obj = td / member
            opt = ctx.get("opt")
            if source != ir or roundtrip:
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
                    llvm(record, "compile", source, "--verify", "-o", obj,
                         *(["--opt", opt] if opt is not None else []), *checks)
                    for name, kernels in pending.items():
                        leaves[name].update(kernels)
                    record["object_sha256"] = digest(obj.read_bytes())
                    objects[member] = obj
                except Exception as exc:
                    failure(record, "compile", exc, "linker" in ctx)
                    continue
            if machine:
                # The unit's machine code, as this build would otherwise ship it: the
                # object just compiled from rewritten IR, or rustc's own. A unit that
                # the optimizer leaves alone keeps exactly that object.
                try:
                    baseline = obj.read_bytes() if member in objects else original(member)
                    # `ar` names a member after its file, so keep the member's own name.
                    better = td / "x86opt" / member
                    better.parent.mkdir(exist_ok=True)
                    if x86opt.optimize_unit(ir=source, baseline=baseline, out=better, llvm=pare_llvm,
                                            rustc=ctx["rustc"], opt=opt, record=record):
                        record["object_sha256"] = digest(better.read_bytes())
                        objects[member] = better
                except Exception as exc:
                    failure(record, "x86opt", exc, "linker" in ctx)
        def add_leaves(name, kernels, embed):
            leaf_obj = td / f"pare_{name}_embedded.o"
            embed(kernels, leaf_obj)
            objects[leaf_obj.name] = leaf_obj
            leaf_digest = digest(leaf_obj.read_bytes())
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

        if leaves["cegis_vec"]:
            from pare_x86_loopsynth.proof import embed
            add_leaves("cegis_vec", leaves["cegis_vec"], embed)
        if leaves["loopsynth"]:
            from pare_x86_loopsynth.proof import embed, synth
            add_leaves("loopsynth", {sym: synth(spec) for sym, spec in leaves["loopsynth"].items()}, embed)
        # CodecOpt delegates CRC proofs to MathSynth even standalone.
        # Keep one definition per symbol across both passes and all CGUs.
        for symbol in list(leaves["codec_opt"]):
            if symbol.startswith("__pare_ms_"):
                spec = leaves["codec_opt"].pop(symbol)
                if leaves["mathsynth"].setdefault(symbol, spec) != spec:
                    raise CertificationError(f"conflicting CRC specs for {symbol}")
        if leaves["mathsynth"]:
            from pare_x86_math_synth.proof import embed as math_embed
            add_leaves("mathsynth", leaves["mathsynth"], math_embed)
        if leaves["codec_opt"]:
            from pare_x86_codec_opt.proof import embed as codec_embed
            add_leaves("codec_opt", leaves["codec_opt"], codec_embed)
        if leaves["bitpack"]:
            from pare_x86_bitpack.proof import embed as bitpack_embed
            add_leaves("bitpack", leaves["bitpack"], bitpack_embed)
        if leaves["pixel_math"]:
            from pare_x86_pixel_math.proof import embed as pixel_embed
            add_leaves("pixel_math", leaves["pixel_math"], pixel_embed)
    finally:
        report = dict(schema="pare.llvm.build.v1", lto_mode=lto, modules=records)
        if "inline_vec_emission_ns" in ctx:
            report["inline_vec_emission_ns"] = ctx["inline_vec_emission_ns"]
        save(Path(ctx["report"]), report)
    return objects, records


@without_jobserver()
def replace_library(ctx, lib):
    before = members(lib)
    with tempfile.TemporaryDirectory(dir=lib.parent) as tmp:
        td = Path(tmp)
        objects, records = replacements(
            ctx, before, td, lambda member: subprocess.check_output(["ar", "p", lib, member]))
        if not objects:
            return
        # A failed CGU may have planned sites but retains its original object.
        used = {site["cert"] for rec in records if rec["member"] in objects for site in rec["sites"]}
        expected = before + [name for name in EMBEDDED if name in objects]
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
        obj_dir = Path(ctx.get("temps", out.parent))
        paths = [a for a in args if a.endswith(".rcgu.o") and Path(a).absolute().parent == obj_dir]
        inputs = {Path(a).name: a for a in paths}
        objects, _ = replacements(ctx, [Path(a).name for a in paths], Path(td),
                                  lambda member: Path(inputs[member]).read_bytes())
        for name in EMBEDDED:
            leaf_obj = objects.pop(name, None)
            if leaf_obj:
                args = [*args, str(leaf_obj)]
        mapping = {inputs[name]: str(obj) for name, obj in objects.items()}
        subprocess.run([ctx["linker"], *(mapping.get(a, a) for a in args)], check=True)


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


@without_jobserver()
def target_features(rustc, flags):
    # Ask the compiler to resolve CPU aliases, implied features and repeated
    # +/- feature flags. The IR leaves have no runtime feature dispatch.
    cfg = subprocess.check_output([rustc, "--print", "cfg", *flags], text=True)
    return set(re.findall(r'^target_feature="([^"]+)"$', cfg, re.M))


def run_rustc(rustc, args):
    with ExitStack() as stack:
        run_compiler(rustc, args, stack)


def run_compiler(rustc, args, stack):
    if os.getenv("PARE_AUTO") == "1":
        for name in SYNTH_PASSES:
            os.environ.setdefault("PARE_" + name.upper(), "1")
    if os.getenv("PARE_CEGIS_VEC") == "1" or os.getenv("PARE_AUTO") == "1":
        os.environ.setdefault("PARE_BCE", "0")
    doctest = args[-1:] == ["-"] and any(a.startswith("@") for a in args)
    if doctest:
        args = [arg for a in args for arg in (Path(a[1:]).read_text().splitlines() if a.startswith("@") else [a])]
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
    target = not doctest and (selected is None or name in selected or lto == "thin")
    if lib and (not target or lto != "off" or plugin or bitcode):
        compile_rustc(rustc, *args)
        return
    if plugin:
        if os.getenv("PARE_STRICT_LTO") == "1":
            raise SystemExit("pare-rustc: external linker-plugin-lto provides no post-LTO native objects")
        compile_rustc(rustc, *args)
        return
    ir_flags = ["-C" + v for v in flags if v.startswith(
        ("target-cpu=", "target-feature=", "opt-level=", "no-vectorize-", "panic="))]
    features = set()
    if target and os.getenv("PARE_ROUNDTRIP") != "1":
        features = target_features(rustc, ir_flags)
    simd = {"avx2", "bmi1", "popcnt"} <= features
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
        stem.parent.mkdir(exist_ok=True, parents=True)
        previous = {p.name: stamp(p) for p in stem.parent.glob(stem.name + ".*ll")}
        level = next((v[10:] for v in reversed(flags) if v.startswith("opt-level=")), "0")
        ctx = dict(python=sys.executable, out=str(stem), previous=previous, rustc=rustc,
                   report=str(out) + ".pare-ir.json", flags=ir_flags, lto_mode=lto, simd=simd,
                   fma="fma" in features, opt="2" if level in ("s", "z") else level)
        # Asking rustc for textual IR implicitly forces a single CGU.
        # Even -Ccodegen-units=16 disables rustc's small-CGU merging.
        # Preserve the compiler's partitioner for default non-LTO builds.
        if not option(args, "--emit"):
            args.append("--emit=link")
        default_partition = not any(v.startswith(("codegen-units=", "save-temps")) for v in flags)
        inline = (os.getenv("PARE_INLINE_VEC") == "1" and os.getenv("PARE_ROUNDTRIP") != "1"
                  and not os.getenv("PARE_PLAN"))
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
        rl = out if explicit else out.with_name("lib" + out.name + ".rlib")
        replace_library(ctx, rl)
        return

    certs = archive.checked()
    store = Path(os.getenv("PARE_CACHE", out.parent / "pare")).resolve()
    if simd:
        key = digest(archive.STORE.read_bytes() + Path(archive.__file__).read_bytes())
        static = store / key / "libpare_certs.a"
        if not static.exists():
            archive.emit(certs, static, rustc)
        args.extend(["-C", f"link-arg={static}"])
    lock = Path(str(out) + ".pare-lock.json")
    try:
        compile_rustc(rustc, *args)
        if target and Path(ctx["report"]).is_file():
            for record in json.loads(Path(ctx["report"]).read_bytes())["modules"]:
                for key in ("bce_fallback_reason", "fallback_reason"):
                    if record.get(key):
                        warn(record, key)

        # A transitive archive can supply a leaf even if discovery is off
        # in the consumer. Import only the verifiers present in this ELF.
        data = out.read_bytes()
        evidence = {}

        def collect(name, linked):
            for cert in linked(out):
                key = cert["cert_key"]
                evidence[key] = (name, cert.pop("proof"))
                cert["symbol"] = key.removeprefix("__")
                certs[key] = cert

        if b"__pare_cv_" in data:
            from pare_x86_cegis_vec.proof import linked as linked_vectors
            collect("cegis_vec", linked_vectors)
        if b"__pare_ls_" in data:
            from pare_x86_loopsynth.proof import linked
            collect("loopsynth", linked)
        if b"__pare_ms_" in data:
            from pare_x86_math_synth.proof import linked as math_linked
            collect("mathsynth", math_linked)
        if b"__pare_co_" in data:
            from pare_x86_codec_opt.proof import linked as codec_linked
            collect("codec_opt", codec_linked)
        if b"__pare_bp_" in data:
            from pare_x86_bitpack.proof import linked as bitpack_linked
            collect("bitpack", bitpack_linked)
        if b"__pare_pm_" in data:
            from pare_x86_pixel_math.proof import linked as pixel_linked
            collect("pixel_math", pixel_linked)
        leaves = archive.audit(out, certs)
        for key, (name, info) in evidence.items():
            leaves[key][name] = info
        proof = dict(schema="pare.audit.v1", integration="llvm_ir", binary=str(out),
                     binary_sha256=digest(data), leaves=leaves)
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
