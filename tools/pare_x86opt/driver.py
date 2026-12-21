"""Where the machine-code optimizer meets Pare's build: one codegen unit at a time.

The unit's final IR is printed as assembly by the same llc that would have encoded
it, the assembly is assembled back by that llc, and the result must equal the object
the build was going to use, section for section. Only then is anything rewritten, so
a unit the optimizer leaves alone, or cannot round-trip, keeps its original object.
"""

from collections import Counter
from functools import lru_cache
import os
from pathlib import Path
import re
import subprocess
import time

from . import memo
from .asmfile import module_asm
from .elfobj import Obj, differing_sections
from .engine import MOVES, Optimizer
from .isa import backend_for_triple
from .store import shared

DEFINE = re.compile(r'^define\b[^@\n]*@("(?:[^"\\]|\\.)*"|[-\w.$]+)\(', re.M)
GROUP = re.compile(r"^attributes #(\d+) = \{(.*)\}$", re.M)
# Keywords of LLVM IR, as words of their own: `load volatile`, `store atomic`, `atomicrmw`,
# `cmpxchg`, `fence`, `call ... asm "..."`. A name that merely contains one is not one.
SPECIAL = re.compile(r'(?<![\w.$@%"-])(?:volatile|atomic|atomicrmw|cmpxchg|fence|asm)(?![\w.$"-])')
NL = chr(10)
# rustc's name for a feature -> LLVM's, where they differ
RUST_TO_LLVM = {"bmi1": "bmi"}


def enabled():
    return os.getenv("PARE_X86OPT") == "1"


def attributes(ir_text):
    """Function symbol -> (target-cpu, target-features), from the unit's IR."""
    groups = {}
    for number, body in GROUP.findall(ir_text):
        cpu = re.search(r'"target-cpu"="([^"]*)"', body)
        features = re.search(r'"target-features"="([^"]*)"', body)
        groups[number] = (cpu[1] if cpu else "", features[1] if features else "")
    out = {}
    for found in DEFINE.finditer(ir_text):
        line = ir_text[found.start():ir_text.index("\n", found.start())]
        ref = re.search(r"\) [^{]*?#(\d+)", line)
        out[found[1].strip('"')] = groups.get(ref[1], ("", "")) if ref else ("", "")
    return out


@lru_cache(maxsize=None)
def resolved(rustc, cpu, features):
    """Every feature a (cpu, features) pair turns on, as rustc itself resolves it, in LLVM's
    names. Anything rustc does not confirm is treated as off."""
    flags = ["-Ctarget-cpu=" + (cpu or "x86-64")]
    if features:
        flags.append("-Ctarget-feature=" + features)
    env = {k: v for k, v in os.environ.items() if k != "CARGO_MAKEFLAGS"}
    try:
        cfg = subprocess.run([rustc, "--print", "cfg", *flags], capture_output=True, text=True,
                             env=env, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    names = set(re.findall(r'^target_feature="([^"]+)"$', cfg, re.M))
    return frozenset(RUST_TO_LLVM.get(n, n) for n in names)


def ordinary_memory(ir_text):
    """Function symbol -> whether every access in its IR is a plain read or write of ordinary
    memory. A volatile or atomic access, a fence or inline assembly makes it False: such a
    function's loads and stores mean more than their values, and machine code does not say
    which ones. A symbol that is not listed is not known to be ordinary."""
    out = {}
    for found in DEFINE.finditer(ir_text):
        end = ir_text.find(NL + "}", found.start())
        body = ir_text[found.start():end if end >= 0 else len(ir_text)]
        out[found[1].strip('"')] = not SPECIAL.search(body)
    return out


def assembler_target(groups):
    """One cpu and feature list that can assemble every function of the unit."""
    cpus = Counter(cpu for cpu, _ in groups.values() if cpu)
    cpu = cpus.most_common(1)[0][0] if cpus else "x86-64"
    wanted = sorted({f for _, features in groups.values() for f in features.split(",")
                     if f.startswith("+")})
    return cpu, ",".join(wanted)


def optimize_unit(*, ir: Path, baseline: bytes, out: Path, llvm, rustc, opt=None, record=None):
    """Try to improve one unit. Returns True if `out` now holds a replacement object.

    `llvm(stage, *args)` runs `pare-llvm <stage>-ll`. `baseline` is the object the build
    would otherwise use for this IR.
    """
    record = record if record is not None else {}
    began = time.perf_counter()
    stats = record.setdefault("x86opt", {})
    try:
        text = ir.read_text()
        keep = os.getenv("PARE_X86OPT_KEEP")
        if keep:
            # For replaying a unit outside a build (pare_x86opt_cli.py): its IR, by content.
            kept = Path(keep) / f"{memo.digest(text).hex()}-O{opt if opt is not None else 3}.ll"
            if not kept.exists():
                kept.parent.mkdir(parents=True, exist_ok=True)
                kept.write_text(text)
        triple = re.search(r'^target triple = "([^"]+)"', text, re.M)
        isa = backend_for_triple(triple[1] if triple else "")
        groups = attributes(text)
        cpu, features = assembler_target(groups)
        level = ["--opt", str(opt)] if opt is not None else []
        asm_path = out.with_suffix(".x86opt.s")

        def assemble(source):
            wrapped = out.with_suffix(".x86opt.ll")
            wrapped.write_text(module_asm(source, triple[1]))
            obj = out.with_suffix(".x86opt.o")
            try:
                llvm("compile", wrapped, "-o", obj, "--cpu", cpu, "--features", features, *level)
            except subprocess.CalledProcessError as failure:
                detail = failure.stderr or b""
                detail = detail.decode(errors="replace") if isinstance(detail, bytes) else str(detail)
                first = (detail.strip().splitlines() or ["failed"])[0][:200]
                raise ValueError("assembler: " + first) from failure
            return obj.read_bytes()

        # A unit that cannot be printed as assembly and assembled back, untouched, is not a
        # unit this pass can say anything about. It keeps its object: that is a decline, not
        # a failure, whatever the strictness. Nothing has been rewritten yet.
        try:
            llvm("asm", ir, "-o", asm_path, *level)
            asm_text = asm_path.read_text()
            start = assemble(asm_text)
        except (subprocess.CalledProcessError, OSError, ValueError) as failure:
            detail = getattr(failure, "stderr", b"") or str(failure).encode()
            detail = detail.decode(errors="replace") if isinstance(detail, bytes) else str(detail)
            stats["declined"] = "assembly_unavailable"
            stats["reason"] = (detail.strip().splitlines() or [type(failure).__name__])[0][:200]
            return False
        differ = differing_sections(Obj(baseline), Obj(start))
        if differ is None or differ or Obj(baseline).symbol_view() != Obj(start).symbol_view():
            stats["declined"] = "assembly_round_trip_differs"
            stats["differing_sections"] = len(differ) if differ is not None else -1
            return False
        stats["round_trip_identical"] = True

        def features_for(symbol):
            pair = groups.get(symbol)
            return resolved(rustc, *pair) if pair else frozenset()

        store = shared()
        ordinary = ordinary_memory(text)
        moves = tuple(m for m in os.getenv("PARE_X86OPT_MOVES", ",".join(MOVES)).split(",") if m)
        optimizer = Optimizer(
            isa, store,
            certificates=os.getenv("PARE_X86OPT_CERT", "antt"),
            use_cost=os.getenv("PARE_X86OPT_COST", "uica") != "off",
            moves=moves, workdir=out.with_suffix(".x86opt.proofs"),
            rounds=int(os.getenv("PARE_X86OPT_ROUNDS", "2")),
            verdicts=os.getenv("PARE_X86OPT_SMT_CACHE", "all"),
            ordinary=lambda symbol: ordinary.get(symbol, False),
        )
        result = optimizer.run(asm_text, start, assemble, features_for)
        store.save()
        memo.save_all()
        stats.update(optimizer.report())
        if result is None:
            return False
        out.write_bytes(result[1])
        asm_path.write_text(result[0])
        return True
    finally:
        stats["seconds_total"] = round(time.perf_counter() - began, 4)
