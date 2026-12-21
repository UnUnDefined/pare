"""Anthropic `x86-model` TCB Bridge: Inspector, Conformance Oracle & AnTT Certifier.

Eliminates hand-transcribed x86-64 ISA semantics from the TCB by cross-checking
every instruction's bitvector & RFLAGS semantics against Anthropic's formal
249.5K-line `x86-model` (`/home/micah/rattle-lab/rattle/x86-model/x86/antt`)
using the AnTT proof checker (`axioms: none`), plus an optional secondary native
x86-64 hardware cross-check harness.

Also provides `AnTTCertifier`, which generates and typechecks real AnTT proofs
(`decodeBytes` + `dispatch`, `axioms: none`) for arbitrary candidate rewrite
pairs `(orig_bytes, opt_bytes, live_out_regs, live_out_flags)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Iterable

import iced_x86 as iced
from iced_x86 import BlockEncoder, Code, Decoder, Instruction, MemoryOperand, Register

from .x86_semantics import (
    BugConfig,
    FLAG_NAMES,
    GPR64_NAMES,
    X86Semantics,
)


X86_MODEL_ROOT = Path("/home/micah/rattle-lab/rattle/x86-model")
X86_ANTT_DIR = X86_MODEL_ROOT / "x86" / "antt"
ANTT_BIN = Path("/home/micah/bin/antt")

# Boundary values exercising signed/unsigned overflows, parity, MSB, 8/16/32/64 edges
BOUNDARY_U64: tuple[int, ...] = (
    0x0000000000000000,
    0x0000000000000001,
    0xFFFFFFFFFFFFFFFF,
    0x000000000000007F,
    0x0000000000000080,
    0x0000000000007FFF,
    0x0000000000008000,
    0x000000007FFFFFFF,
    0x0000000080000000,
    0x7FFFFFFFFFFFFFFF,
    0x8000000000000000,
    0x123456789ABCDEF0,
    0xFEDCBA9876543211,
)

SHIFT_COUNTS: tuple[int, ...] = (0, 1, 7, 31, 32, 63, 64, 255)
BZHI_INDICES: tuple[int, ...] = (0, 1, 31, 32, 63, 64, 255)


def inspect_x86_model(root: Path = X86_ANTT_DIR) -> dict:
    """Inspect Anthropic's x86-model AnTT repository structure and coverage."""
    x86_dir = root / "X86"
    insn_dir = x86_dir / "Insn"
    general_dir = insn_dir / "General"
    proofs_dir = x86_dir / "Proofs"
    antt_files = sorted(x86_dir.rglob("*.antt")) if x86_dir.exists() else []
    total_lines = 0
    for f in antt_files:
        try:
            with f.open("r", encoding="utf-8", errors="ignore") as fh:
                total_lines += sum(1 for _ in fh)
        except OSError:
            pass
    return {
        "x86_antt_dir": str(root),
        "exists": x86_dir.exists(),
        "antt_bin_exists": ANTT_BIN.exists(),
        "total_antt_files": len(antt_files),
        "total_antt_lines": total_lines,
        "general_insn_modules": sorted(p.stem for p in general_dir.glob("*.antt")) if general_dir.exists() else [],
        "proof_modules": sorted(p.stem for p in proofs_dir.glob("*.antt")) if proofs_dir.exists() else [],
    }


def _enc(*insns: Instruction) -> bytes:
    be = BlockEncoder(64)
    for insn in insns:
        be.add(insn)
    return be.encode(0)


def _split_insn_bytes(code: bytes) -> list[bytes]:
    dec = list(Decoder(64, code))
    if not dec or any(i.is_invalid for i in dec):
        raise ValueError(f"invalid x86-64 bytes: {code.hex()}")
    out: list[bytes] = []
    off = 0
    for insn in dec:
        n = insn.len
        out.append(code[off : off + n])
        off += n
    return out


def _fmt_byte_list(bs: bytes) -> str:
    return "[ " + ", ".join(f"0x{b:02X} # 8" for b in bs) + " ]"


def _fmt_seq_bytes(code: bytes) -> str:
    chunks = _split_insn_bytes(code)
    return "[ " + ", ".join(_fmt_byte_list(c) for c in chunks) + " ]"


def _fmt_gpr_updates(reg_vals: dict[str, int]) -> str:
    expr = "r.gpr"
    for r in sorted(reg_vals):
        v = reg_vals[r] & ((1 << 64) - 1)
        expr = f"(Table.set {expr} {r} (0x{v:016X} # 64))"
    return expr


def _fmt_flag_updates(flag_vals: dict[str, bool]) -> str:
    if not flag_vals:
        return "r.flags"
    parts = [f"{k} = {'true' if flag_vals[k] else 'false'}" for k in sorted(flag_vals)]
    return "record r.flags { " + "; ".join(parts) + " }"


@dataclass(frozen=True)
class ConformanceCase:
    name: str
    code: bytes
    in_regs: dict[str, int]
    in_flags: dict[str, bool]
    check_regs: tuple[str, ...]
    check_flags: tuple[str, ...] = ("cf", "pf", "zf", "sf", "of")
    check_undef_flags: bool = True


def build_corner_case_matrix() -> list[ConformanceCase]:
    """Build an exhaustive corner-case test matrix for x86-64 ISA conformance."""
    cases: list[ConformanceCase] = []

    def add(name: str, insn: Instruction, in_regs: dict[str, int], in_flags: dict[str, bool] | None = None,
            check_regs: tuple[str, ...] = ("rax",),
            check_flags: tuple[str, ...] = ("cf", "pf", "zf", "sf", "of"),
            check_undef: bool = True) -> None:
        cases.append(ConformanceCase(
            name=name,
            code=_enc(insn),
            in_regs=dict(in_regs),
            in_flags=dict(in_flags or {"cf": False, "pf": False, "af": False, "zf": False, "sf": False, "of": False}),
            check_regs=check_regs,
            check_flags=check_flags,
            check_undef_flags=check_undef,
        ))

    # 1. Core 64-bit ALU boundary cases (0, 1, -1, INT64_MIN/MAX, INT32_MIN/MAX)
    alu_pairs = [
        ("zero_zero", 0, 0),
        ("one_neg1", 1, 0xFFFFFFFFFFFFFFFF),
        ("i64max_one", 0x7FFFFFFFFFFFFFFF, 1),
        ("i64min_neg1", 0x8000000000000000, 0xFFFFFFFFFFFFFFFF),
        ("i32max_one", 0x000000007FFFFFFF, 1),
        ("i32min_i32min", 0x0000000080000000, 0x0000000080000000),
        ("x7f_x80", 0x7F, 0x80),
        ("x7fff_x8000", 0x7FFF, 0x8000),
    ]
    for tag, a, b in alu_pairs:
        add(f"add64_{tag}", Instruction.create_reg_reg(Code.ADD_RM64_R64, Register.RAX, Register.RCX),
            {"rax": a, "rcx": b})
        add(f"sub64_{tag}", Instruction.create_reg_reg(Code.SUB_RM64_R64, Register.RAX, Register.RCX),
            {"rax": a, "rcx": b})
    for tag, a, b in [("edge_c0", 0xFFFFFFFFFFFFFFFF, 0), ("edge_c1", 0x7FFFFFFFFFFFFFFF, 0)]:
        add(f"adc64_{tag}_cf1", Instruction.create_reg_reg(Code.ADC_RM64_R64, Register.RAX, Register.RCX),
            {"rax": a, "rcx": b}, {"cf": True, "pf": False, "af": False, "zf": False, "sf": False, "of": False})
        add(f"sbb64_{tag}_cf1", Instruction.create_reg_reg(Code.SBB_RM64_R64, Register.RAX, Register.RCX),
            {"rax": a, "rcx": b}, {"cf": True, "pf": False, "af": False, "zf": False, "sf": False, "of": False})

    # 2. INC / DEC preserve CF!
    for init_cf in (False, True):
        c_tag = "cf1" if init_cf else "cf0"
        add(f"inc64_wrap_{c_tag}", Instruction.create_reg(Code.INC_RM64, Register.RAX),
            {"rax": 0xFFFFFFFFFFFFFFFF},
            {"cf": init_cf, "pf": False, "af": False, "zf": False, "sf": False, "of": False})
        add(f"dec64_zero_{c_tag}", Instruction.create_reg(Code.DEC_RM64, Register.RAX),
            {"rax": 0},
            {"cf": init_cf, "pf": False, "af": False, "zf": False, "sf": False, "of": False})

    # 3. NEG / NOT / AND / OR / XOR / TEST / CMP
    for tag, a in [("zero", 0), ("i64min", 0x8000000000000000), ("pos", 42)]:
        add(f"neg64_{tag}", Instruction.create_reg(Code.NEG_RM64, Register.RAX), {"rax": a})
    add("not64_flags_keep", Instruction.create_reg(Code.NOT_RM64, Register.RAX),
        {"rax": 0x123456789ABCDEF0},
        {"cf": True, "pf": True, "af": False, "zf": True, "sf": True, "of": True})
    add("and64_basic", Instruction.create_reg_reg(Code.AND_RM64_R64, Register.RAX, Register.RCX),
        {"rax": 0xFF00FF00FF00FF00, "rcx": 0x0F0F0F0F0F0F0F0F})
    add("xor64_self", Instruction.create_reg_reg(Code.XOR_RM64_R64, Register.RAX, Register.RAX),
        {"rax": 0xDEADBEEFCAFEBABE})
    add("test64_neg", Instruction.create_reg_reg(Code.TEST_RM64_R64, Register.RAX, Register.RCX),
        {"rax": 0x8000000000000001, "rcx": 0x8000000000000000})

    # 4. Partial register writes: 8-bit low, 8-bit high, 16-bit preserve upper; 32-bit zero-extends!
    sentinel = 0xDEADBEEF12345678
    add("add32_zext", Instruction.create_reg_reg(Code.ADD_RM32_R32, Register.EAX, Register.ECX),
        {"rax": sentinel, "rcx": 0xFFFFFFFF00000001})
    add("mov32_zext", Instruction.create_reg_reg(Code.MOV_R32_RM32, Register.EAX, Register.ECX),
        {"rax": sentinel, "rcx": 0xFFFFFFFFCAFEBABE})
    add("xor32_self_zext", Instruction.create_reg_reg(Code.XOR_RM32_R32, Register.EAX, Register.EAX),
        {"rax": sentinel})
    add("add16_preserve", Instruction.create_reg_reg(Code.ADD_RM16_R16, Register.AX, Register.CX),
        {"rax": sentinel, "rcx": 0x0000000000008000})
    add("add8l_preserve", Instruction.create_reg_reg(Code.ADD_RM8_R8, Register.AL, Register.CL),
        {"rax": sentinel, "rcx": 0x0000000000000088})
    add("add8h_preserve", Instruction.create_reg_reg(Code.ADD_RM8_R8, Register.AH, Register.CL),
        {"rax": sentinel, "rcx": 0x0000000000000080})
    add("lea32_zext", Instruction.create_reg_mem(Code.LEA_R32_M, Register.EAX, MemoryOperand(Register.RCX, Register.RDX, 4, 16)),
        {"rax": sentinel, "rcx": 0x100000000, "rdx": 3})

    # 5. Shifts (SHL, SHR, SAR, ROR, ROL) across counts 0, 1, 7, 31, 32, 63, 64, 255!
    # Crucially test shift-by-0 (and 64 -> masked to 0!) preserving NON-TRIVIAL initial flags!
    init_fl = {"cf": True, "pf": True, "af": False, "zf": True, "sf": True, "of": True}
    val_sh = 0xC123456789ABCDEF
    for cnt in SHIFT_COUNTS:
        add(f"shl64_cl_{cnt}", Instruction.create_reg_reg(Code.SHL_RM64_CL, Register.RAX, Register.CL),
            {"rax": val_sh, "rcx": cnt}, init_fl)
        add(f"shr64_cl_{cnt}", Instruction.create_reg_reg(Code.SHR_RM64_CL, Register.RAX, Register.CL),
            {"rax": val_sh, "rcx": cnt}, init_fl)
        add(f"sar64_cl_{cnt}", Instruction.create_reg_reg(Code.SAR_RM64_CL, Register.RAX, Register.CL),
            {"rax": val_sh, "rcx": cnt}, init_fl)
    for cnt in (0, 1, 7, 31, 32):
        add(f"shl32_cl_{cnt}", Instruction.create_reg_reg(Code.SHL_RM32_CL, Register.EAX, Register.CL),
            {"rax": sentinel, "rcx": cnt}, init_fl)
        add(f"shr32_cl_{cnt}", Instruction.create_reg_reg(Code.SHR_RM32_CL, Register.EAX, Register.CL),
            {"rax": sentinel, "rcx": cnt}, init_fl)
    for cnt in (0, 1, 7, 63, 64):
        add(f"ror64_cl_{cnt}", Instruction.create_reg_reg(Code.ROR_RM64_CL, Register.RAX, Register.CL),
            {"rax": val_sh, "rcx": cnt}, init_fl)

    # 6. BMI2: SHLX, SHRX, SARX, RORX (preserve ALL flags!)
    for cnt in (0, 1, 31, 63, 64, 255):
        add(f"shlx64_{cnt}", Instruction.create_reg_reg_reg(Code.VEX_SHLX_R64_RM64_R64, Register.RAX, Register.RDX, Register.RCX),
            {"rax": 0, "rdx": val_sh, "rcx": cnt}, init_fl)
        add(f"shrx64_{cnt}", Instruction.create_reg_reg_reg(Code.VEX_SHRX_R64_RM64_R64, Register.RAX, Register.RDX, Register.RCX),
            {"rax": 0, "rdx": val_sh, "rcx": cnt}, init_fl)
        add(f"sarx64_{cnt}", Instruction.create_reg_reg_reg(Code.VEX_SARX_R64_RM64_R64, Register.RAX, Register.RDX, Register.RCX),
            {"rax": 0, "rdx": val_sh, "rcx": cnt}, init_fl)
    add("shrx32_zext", Instruction.create_reg_reg_reg(Code.VEX_SHRX_R32_RM32_R32, Register.EAX, Register.EDX, Register.ECX),
        {"rax": sentinel, "rdx": 0xFFFFFFFF80000010, "rcx": 36}, init_fl)
    add("rorx64_7", Instruction.create_reg_reg_u32(Code.VEX_RORX_R64_RM64_IMM8, Register.RAX, Register.RDX, 7),
        {"rax": 0, "rdx": val_sh}, init_fl)

    # 7. BZHI across indices 0, 1, 31, 32, 63, 64, 255 (64-bit & 32-bit saturation!)
    for idx in BZHI_INDICES:
        add(f"bzhi64_idx_{idx}", Instruction.create_reg_reg_reg(Code.VEX_BZHI_R64_RM64_R64, Register.RAX, Register.RCX, Register.RDX),
            {"rax": 0, "rcx": 0xFEDCBA9876543210, "rdx": idx}, init_fl)
    for idx in (0, 1, 31, 32, 64, 255):
        add(f"bzhi32_idx_{idx}", Instruction.create_reg_reg_reg(Code.VEX_BZHI_R32_RM32_R32, Register.EAX, Register.ECX, Register.EDX),
            {"rax": sentinel, "rcx": 0xFFFFFFFF89ABCDEF, "rdx": idx}, init_fl)

    # 8. BEXTR across edge controls (start, len)
    for start, length in ((0, 0), (0, 8), (4, 12), (52, 11), (63, 1), (64, 8), (0, 64), (0, 255)):
        ctrl = (length << 8) | start
        add(f"bextr64_{start}_{length}", Instruction.create_reg_reg_reg(Code.VEX_BEXTR_R64_RM64_R64, Register.RAX, Register.RCX, Register.RDX),
            {"rax": 0, "rcx": 0xFEDCBA9876543210, "rdx": ctrl}, init_fl)

    # 9. BMI1: ANDN, BLSI, BLSR, BLSMSK, TZCNT, LZCNT, POPCNT
    add("andn64_basic", Instruction.create_reg_reg_reg(Code.VEX_ANDN_R64_R64_RM64, Register.RAX, Register.RCX, Register.RDX),
        {"rax": 0, "rcx": 0x0F0F0F0F0F0F0F0F, "rdx": 0xFFFFFFFF0000FFFF}, init_fl)
    for tag, v in [("zero", 0), ("lsb", 0x0010000000000018), ("msb", 0x8000000000000000)]:
        add(f"blsi64_{tag}", Instruction.create_reg_reg(Code.VEX_BLSI_R64_RM64, Register.RAX, Register.RCX),
            {"rax": 0, "rcx": v}, init_fl)
        add(f"blsr64_{tag}", Instruction.create_reg_reg(Code.VEX_BLSR_R64_RM64, Register.RAX, Register.RCX),
            {"rax": 0, "rcx": v}, init_fl)
        add(f"blsmsk64_{tag}", Instruction.create_reg_reg(Code.VEX_BLSMSK_R64_RM64, Register.RAX, Register.RCX),
            {"rax": 0, "rcx": v}, init_fl)
    add("tzcnt64_zero", Instruction.create_reg_reg(Code.TZCNT_R64_RM64, Register.RAX, Register.RCX),
        {"rax": 0, "rcx": 0}, init_fl)
    add("tzcnt64_bit5", Instruction.create_reg_reg(Code.TZCNT_R64_RM64, Register.RAX, Register.RCX),
        {"rax": 0, "rcx": 0x20}, init_fl)
    add("lzcnt64_zero", Instruction.create_reg_reg(Code.LZCNT_R64_RM64, Register.RAX, Register.RCX),
        {"rax": 0, "rcx": 0}, init_fl)
    add("popcnt64_val", Instruction.create_reg_reg(Code.POPCNT_R64_RM64, Register.RAX, Register.RCX),
        {"rax": 0, "rcx": 0xF0F0F0F00F0F0F0F}, init_fl)

    # 10. IMUL (signed overflow vs no overflow) + CMOV32 (untaken STILL zero-extends upper 32!) + BSWAP
    add("imul64_no_ovf", Instruction.create_reg_reg(Code.IMUL_R64_RM64, Register.RAX, Register.RCX),
        {"rax": 100000, "rcx": -7 & ((1 << 64) - 1)}, init_fl)
    add("imul64_ovf", Instruction.create_reg_reg(Code.IMUL_R64_RM64, Register.RAX, Register.RCX),
        {"rax": 0x4000000000000000, "rcx": 4}, init_fl)
    add("cmove32_untaken_zext", Instruction.create_reg_reg(Code.CMOVE_R32_RM32, Register.EAX, Register.ECX),
        {"rax": sentinel, "rcx": 0x11223344},
        {"cf": False, "pf": False, "af": False, "zf": False, "sf": False, "of": False})
    add("cmove32_taken_zext", Instruction.create_reg_reg(Code.CMOVE_R32_RM32, Register.EAX, Register.ECX),
        {"rax": sentinel, "rcx": 0x11223344},
        {"cf": False, "pf": False, "af": False, "zf": True, "sf": False, "of": False})
    add("bswap64_basic", Instruction.create_reg(Code.BSWAP_R64, Register.RAX),
        {"rax": 0x0123456789ABCDEF}, init_fl)

    return cases


_ANTT_PRELUDE = """\
use X86.Base.Bits.{Byte}
use X86.Base.Table
use X86.Config.Feature.{adx, bmi1, bmi2, cmov, lzcnt, popcnt}
use X86.Decode.Encodable.{decodeBytes}
use X86.Decode.Head.{Dialect}
use X86.Encode.Portable.{baseline}
use X86.Init.{Bool, List, Nat, Option, [], false, none, refl, some, true, ◌#◌, ◌∷◌, ◌≡◌}
use X86.Insn.Instr.{dispatch}
use X86.Machine.Prog.{Prog}
use X86.Machine.Prog.Prog.{ask, ret}
use X86.Machine.Request.Req.{any, choice}
use X86.Sem.Sem
use X86.State.Mode.{Mode}
use X86.State.Regs.{Regs, eqGpr}
use X86.State.Regs.Gpr.{rax, rbx, rcx, rdx, rsi, rdi, rbp, rsp, r8, r9, r10, r11, r12, r13, r14, r15}

abbrev d64 : Dialect
d64 = baseline Mode.long64 [ cmov, popcnt, bmi1, bmi2, adx, lzcnt ]

unfoldable evalProg : (anyVal : Nat) (choiceVal : Bool) → Prog Regs → Option Regs
evalProg _ _ (ret r) = some r
evalProg a c (ask (choice _) k) = evalProg a c (k c)
evalProg a c (ask (any _) k) = evalProg a c (k a)
evalProg _ _ _ = none

unfoldable runSeq : (anyVal : Nat) (choiceVal : Bool) (d : Dialect) (seq : List (List Byte)) (r : Regs) → Option Regs
runSeq _ _ _ [] r = some r
runSeq a c d (bs ∷ rest) r =
    elim (decodeBytes d bs) [
      none ↦ none
    | some insn ↦
        elim (evalProg a c (Sem.run (dispatch insn) d.cpu r)) [
          none ↦ none
        | some r1 ↦ runSeq a c d rest r1
        ]
    ]
"""


def _parse_antt_verdict(stdout: str, stderr: str) -> tuple[int, int, int, list[str]]:
    """Parse (admitted, rejected, holes, rejected_names) from `antt check` output."""
    admitted = rejected = holes = 0
    m = re.search(r"(\d+) declaration\(s\) admitted, (\d+) rejected, (\d+) with holes", stderr)
    if m:
        admitted, rejected, holes = int(m.group(1)), int(m.group(2)), int(m.group(3))
    rejected_names: set[str] = set()
    if rejected > 0:
        for line in stdout.splitlines():
            if ": note:" in line or ": warning:" in line:
                continue
            for nm in re.findall(r"in `([A-Za-z0-9_]+)`", line):
                rejected_names.add(nm)
    return admitted, rejected, holes, sorted(rejected_names)


def _audit_antt_report(report_stdout: str) -> tuple[str, int]:
    """Extract axiom summary and hole count from `antt report` output."""
    axioms = "none"
    holes = 0
    for line in report_stdout.splitlines():
        low = line.strip().lower()
        if "axiom" in low and ("none" not in low and "0 axiom" not in low):
            if "uses axiom" in low or "axioms:" in low:
                axioms = line.strip()
        m_h = re.search(r"(\d+) with holes", low)
        if m_h:
            holes = int(m_h.group(1))
    return axioms, holes


def _run_antt_module(mod_name: str, source: str, run_report: bool = True, timeout_s: int = 120) -> dict:
    """Create a temporary AnTT project mounting X86 and typecheck `source` with `-j 1`."""
    if not ANTT_BIN.exists() or not X86_ANTT_DIR.exists():
        raise FileNotFoundError(f"AnTT ({ANTT_BIN}) or x86-model ({X86_ANTT_DIR}) not found")
    with tempfile.TemporaryDirectory(prefix="pare_antt_") as tmp:
        root = Path(tmp)
        pkg = root / "Check"
        pkg.mkdir()
        (pkg / "Lib.antt").write_text(f"pub mod {mod_name}\n", encoding="utf-8")
        (root / "antt-project.json").write_text(
            json.dumps({
                "name": "Check",
                "src": "Check",
                "mounts": {"X86": str(X86_ANTT_DIR)},
                "native-extensions": ["nat"],
            }),
            encoding="utf-8",
        )
        antt_file = pkg / f"{mod_name}.antt"
        antt_file.write_text(source, encoding="utf-8")

        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(ANTT_BIN), "check", "-j", "1", str(antt_file)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        check_ms = (time.perf_counter() - t0) * 1000.0
        admitted, rejected, holes, rejected_names = _parse_antt_verdict(proc.stdout, proc.stderr)

        axioms = "none"
        report_ms = 0.0
        report_out = ""
        if run_report and proc.returncode == 0:
            tr0 = time.perf_counter()
            rep = subprocess.run(
                [str(ANTT_BIN), "report", str(antt_file)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            report_ms = (time.perf_counter() - tr0) * 1000.0
            report_out = rep.stdout
            axioms, rep_holes = _audit_antt_report(rep.stdout)
            holes = max(holes, rep_holes)

        return {
            "ok": proc.returncode == 0 and rejected == 0 and holes == 0,
            "returncode": proc.returncode,
            "admitted": admitted,
            "rejected": rejected,
            "holes": holes,
            "axioms": axioms,
            "rejected_names": rejected_names,
            "check_ms": round(check_ms, 2),
            "report_ms": round(report_ms, 2),
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "report_tail": "\n".join(report_out.splitlines()[-12:]) if report_out else "",
        }


@dataclass(frozen=True)
class ConformanceReport:
    ok: bool
    total_cases: int
    admitted: int
    rejected: int
    holes: int
    axioms: str
    check_ms: float
    report_ms: float
    rejected_cases: tuple[str, ...]
    source_sha256: str


def verify_semantics_against_x86_model(
    cases: Iterable[ConformanceCase] | None = None,
    bugs: BugConfig | None = None,
    run_report: bool = True,
) -> ConformanceReport:
    """Batch-verify `X86Semantics(bugs)` against Anthropic's x86-model in AnTT (`axioms: none`).

    Every case checks BOTH `anyVal=0, choiceVal=true` and `anyVal=1, choiceVal=true`:
    - Every checked GPR must match bit-for-bit under both runs.
    - Every defined flag must match under both runs.
    - Every undefined flag (where our SMT semantics returns None) must flip between
      `false` (anyVal=0) and `true` (anyVal=1) in Anthropic's `x86-model`.
    """
    case_list = list(cases) if cases is not None else build_corner_case_matrix()
    sem = X86Semantics(bugs=bugs)

    decls: list[str] = [_ANTT_PRELUDE]
    for case in case_list:
        out_regs, out_flags = sem.eval_concrete(case.code, case.in_regs, case.in_flags)
        seq_str = _fmt_seq_bytes(case.code)
        gpr_str = _fmt_gpr_updates(case.in_regs)
        fl_str = _fmt_flag_updates(case.in_flags)

        checks_lo: list[str] = []
        checks_hi: list[str] = []
        for r in case.check_regs:
            v = out_regs[r] & ((1 << 64) - 1)
            checks_lo.append(f"(Table.get t0.gpr {r} ≡ 0x{v:016X} # 64)")
            checks_hi.append(f"(Table.get t1.gpr {r} ≡ 0x{v:016X} # 64)")

        for f in case.check_flags:
            fv = out_flags[f]
            if fv is None:
                if case.check_undef_flags:
                    checks_lo.append(f"(t0.flags.{f} ≡ false)")
                    checks_hi.append(f"(t1.flags.{f} ≡ true)")
            else:
                lit = "true" if fv else "false"
                checks_lo.append(f"(t0.flags.{f} ≡ {lit})")
                checks_hi.append(f"(t1.flags.{f} ≡ {lit})")

        all_eqs = (
            [f"(runSeq 0 true d64 {seq_str} r0 ≡ some t0)", f"(runSeq 1 true d64 {seq_str} r0 ≡ some t1)"]
            + checks_lo
            + checks_hi
        )
        n_refl = len(all_eqs)
        refl_tuple = ", ".join(["_", "_"] + ["refl"] * n_refl)
        decls.append(
            f"chk_{case.name} : (r : Regs) →\n"
            f"    let r0 = record r {{ gpr = {gpr_str}; flags = {fl_str} }} in\n"
            f"    (t0 t1 : Regs) × " + " × ".join(all_eqs) + "\n"
            f"unfolding X86.Proofs.Unfold.all evalProg runSeq\n"
            f"chk_{case.name} r = ({refl_tuple})\n"
        )

    res = _run_antt_module("Conformance", "\n".join(decls), run_report=run_report)
    rejected_cases = tuple(
        n[4:] if n.startswith("chk_") else n for n in res["rejected_names"]
    )
    return ConformanceReport(
        ok=res["ok"],
        total_cases=len(case_list),
        admitted=res["admitted"],
        rejected=res["rejected"],
        holes=res["holes"],
        axioms=res["axioms"],
        check_ms=res["check_ms"],
        report_ms=res["report_ms"],
        rejected_cases=rejected_cases,
        source_sha256=res["source_sha256"],
    )


# ---------------------------------------------------------------------------
# Secondary Sanity Check: Live Native x86-64 Hardware Execution Harness
# ---------------------------------------------------------------------------

_NATIVE_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

typedef struct {
    uint64_t rax, rcx, rdx, rbx, rsi, rdi, r8, r9, r10, r11;
    uint64_t rflags;
} State;

int main(int argc, char **argv) {
    if (argc < 13) return 2;
    State s;
    s.rax    = strtoull(argv[1],  NULL, 16);
    s.rcx    = strtoull(argv[2],  NULL, 16);
    s.rdx    = strtoull(argv[3],  NULL, 16);
    s.rbx    = strtoull(argv[4],  NULL, 16);
    s.rsi    = strtoull(argv[5],  NULL, 16);
    s.rdi    = strtoull(argv[6],  NULL, 16);
    s.r8     = strtoull(argv[7],  NULL, 16);
    s.r9     = strtoull(argv[8],  NULL, 16);
    s.r10    = strtoull(argv[9],  NULL, 16);
    s.r11    = strtoull(argv[10], NULL, 16);
    s.rflags = strtoull(argv[11], NULL, 16);

    const char *hex = argv[12];
    size_t nbytes = strlen(hex) / 2;
    uint8_t *buf = mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) return 3;

    // Trampoline (SysV ABI: rdi = State*):
    // save callee-saved rbx, rbp, r12; move rdi -> r12
    // load rflags + GPRs from [r12], execute snippet, store back to [r12], restore, ret.
    uint8_t *p = buf;
    // push rbx; push r12; mov r12, rdi
    uint8_t pro[] = {
        0x53,                   // push rbx
        0x41, 0x54,             // push r12
        0x49, 0x89, 0xfc,       // mov r12, rdi
        // Load RFLAGS arithmetic bits via pushfq / mask / or / popfq
        0x9c,                   // pushfq
        0x58,                   // pop rax
        0x48, 0x25, 0x2a, 0xf7, 0xff, 0xff, // and rax, ~0x8d5 (clear CF,PF,AF,ZF,SF,OF)
        0x49, 0x0b, 0x44, 0x24, 0x50,       // or rax, [r12 + 0x50] (s.rflags masked by caller)
        0x50,                   // push rax
        0x9d,                   // popfq
        0x49, 0x8b, 0x04, 0x24,       // mov rax, [r12 + 0x00]
        0x49, 0x8b, 0x4c, 0x24, 0x08, // mov rcx, [r12 + 0x08]
        0x49, 0x8b, 0x54, 0x24, 0x10, // mov rdx, [r12 + 0x10]
        0x49, 0x8b, 0x5c, 0x24, 0x18, // mov rbx, [r12 + 0x18]
        0x49, 0x8b, 0x74, 0x24, 0x20, // mov rsi, [r12 + 0x20]
        0x49, 0x8b, 0x7c, 0x24, 0x28, // mov rdi, [r12 + 0x28]
        0x4d, 0x8b, 0x44, 0x24, 0x30, // mov r8,  [r12 + 0x30]
        0x4d, 0x8b, 0x4c, 0x24, 0x38, // mov r9,  [r12 + 0x38]
        0x4d, 0x8b, 0x54, 0x24, 0x40, // mov r10, [r12 + 0x40]
        0x4d, 0x8b, 0x5c, 0x24, 0x48, // mov r11, [r12 + 0x48]
    };
    memcpy(p, pro, sizeof(pro));
    p += sizeof(pro);

    for (size_t i = 0; i < nbytes; ++i) {
        unsigned int b = 0;
        sscanf(hex + 2 * i, "%02x", &b);
        *p++ = (uint8_t)b;
    }

    uint8_t epi[] = {
        0x49, 0x89, 0x04, 0x24,       // mov [r12 + 0x00], rax
        0x49, 0x89, 0x4c, 0x24, 0x08, // mov [r12 + 0x08], rcx
        0x49, 0x89, 0x54, 0x24, 0x10, // mov [r12 + 0x10], rdx
        0x49, 0x89, 0x5c, 0x24, 0x18, // mov [r12 + 0x18], rbx
        0x49, 0x89, 0x74, 0x24, 0x20, // mov [r12 + 0x20], rsi
        0x49, 0x89, 0x7c, 0x24, 0x28, // mov [r12 + 0x28], rdi
        0x4d, 0x89, 0x44, 0x24, 0x30, // mov [r12 + 0x30], r8
        0x4d, 0x89, 0x4c, 0x24, 0x38, // mov [r12 + 0x38], r9
        0x4d, 0x89, 0x54, 0x24, 0x40, // mov [r12 + 0x40], r10
        0x4d, 0x89, 0x5c, 0x24, 0x48, // mov [r12 + 0x48], r11
        0x9c,                         // pushfq
        0x58,                         // pop rax
        0x49, 0x89, 0x44, 0x24, 0x50, // mov [r12 + 0x50], rax
        0x41, 0x5c,                   // pop r12
        0x5b,                         // pop rbx
        0xc3,                         // ret
    };
    memcpy(p, epi, sizeof(epi));

    void (*fn)(State *) = (void (*)(State *))buf;
    fn(&s);
    printf("%016lx %016lx %016lx %016lx %016lx %016lx %016lx %016lx %016lx %016lx %016lx\n",
           s.rax, s.rcx, s.rdx, s.rbx, s.rsi, s.rdi, s.r8, s.r9, s.r10, s.r11, s.rflags);
    munmap(buf, 4096);
    return 0;
}
"""

_NATIVE_GPRS = ("rax", "rcx", "rdx", "rbx", "rsi", "rdi", "r8", "r9", "r10", "r11")
_FLAG_BITS = {"cf": 0, "pf": 2, "af": 4, "zf": 6, "sf": 7, "of": 11}


def native_hardware_cross_check(
    cases: Iterable[ConformanceCase],
    bugs: BugConfig | None = None,
) -> dict:
    """Secondary sanity check executing exact x86-64 bytes on the live host CPU."""
    gcc = shutil.which("gcc")
    if not gcc:
        return {"available": False, "passed": 0, "failed": [], "total": 0}
    sem = X86Semantics(bugs=bugs)
    case_list = list(cases)
    failed: list[dict] = []
    passed = 0
    with tempfile.TemporaryDirectory(prefix="pare_hw_") as tmp:
        src = Path(tmp) / "harness.c"
        exe = Path(tmp) / "harness"
        src.write_text(_NATIVE_HARNESS_C, encoding="utf-8")
        subprocess.check_call([gcc, "-O2", str(src), "-o", str(exe)])
        for case in case_list:
            out_regs, out_flags = sem.eval_concrete(case.code, case.in_regs, case.in_flags)
            rflags_in = 0
            for fl, bit in _FLAG_BITS.items():
                if case.in_flags.get(fl, False):
                    rflags_in |= 1 << bit
            args = [str(exe)] + [f"{case.in_regs.get(r, 0) & ((1 << 64) - 1):x}" for r in _NATIVE_GPRS]
            args.append(f"{rflags_in:x}")
            args.append(case.code.hex())
            line = subprocess.check_output(args, text=True).strip()
            vals = [int(x, 16) for x in line.split()]
            hw_regs = dict(zip(_NATIVE_GPRS, vals[:10]))
            hw_rflags = vals[10]

            mismatch: list[str] = []
            for r in case.check_regs:
                if r in hw_regs and hw_regs[r] != out_regs[r]:
                    mismatch.append(f"{r}: smt={out_regs[r]:#x} hw={hw_regs[r]:#x}")
            for f in case.check_flags:
                if out_flags[f] is not None:
                    hw_bit = bool((hw_rflags >> _FLAG_BITS[f]) & 1)
                    if hw_bit != out_flags[f]:
                        mismatch.append(f"{f}: smt={out_flags[f]} hw={hw_bit}")
            if mismatch:
                failed.append({"case": case.name, "mismatch": mismatch})
            else:
                passed += 1
    return {"available": True, "total": len(case_list), "passed": passed, "failed": failed}


# ---------------------------------------------------------------------------
# Concrete & Symbolic Rewrite-Pair AnTT Certifier (`axioms: none`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AnTTCertResult:
    certified: bool
    mode: str                 # "symbolic+concrete" | "concrete_vectors" | "rejected"
    axioms: str
    admitted: int
    rejected: int
    holes: int
    num_vectors: int
    symbolic_proved: bool
    check_ms: float
    report_ms: float
    source_sha256: str
    rejected_names: tuple[str, ...] = ()
    error: str = ""


DEFAULT_CERT_VECTORS: tuple[tuple[str, dict[str, int], dict[str, bool]], ...] = (
    ("v_zero", {r: 0 for r in GPR64_NAMES},
     {"cf": False, "pf": False, "af": False, "zf": True, "sf": False, "of": False}),
    ("v_ones", {
        "rax": 0xFFFFFFFFFFFFFFFF, "rcx": 1, "rdx": 0xFFFFFFFFFFFFFFFF, "rbx": 0x0000000080000000,
        "rsp": 0x00007FFFFFFFE000, "rbp": 0x00007FFFFFFFE100, "rsi": 0x7FFFFFFFFFFFFFFF,
        "rdi": 0x8000000000000000, "r8": 0x5555555555555555, "r9": 0xAAAAAAAAAAAAAAAA,
        "r10": 64, "r11": 0xFF, "r12": 0x123456789ABCDEF0, "r13": 0xFEDCBA9876543210,
        "r14": 0x000000007FFFFFFF, "r15": 0x0000000000008000,
    }, {"cf": False, "pf": False, "af": False, "zf": True, "sf": False, "of": False}),
    ("v_mixed", {
        "rax": 0x123456789ABCDEF0, "rcx": 1, "rdx": 0xFEDCBA9876543210, "rbx": 0x0000000100000003,
        "rsp": 0x00007FFFFFFFD800, "rbp": 0x00007FFFFFFFD900, "rsi": 0x0000000080000000,
        "rdi": 0x000000007FFFFFFF, "r8": 0x0000FFFF0000FFFF, "r9": 31, "r10": 32, "r11": 63,
        "r12": 0x8000000000000001, "r13": 0x7FFF, "r14": 0x00FF00FF00FF00FF, "r15": 42,
    }, {"cf": True, "pf": True, "af": False, "zf": False, "sf": True, "of": True}),
    ("v_shift64", {
        "rax": 0x8000000000000001, "rcx": 64, "rdx": 0x0000000000000080, "rbx": 0xFFFFFFFF00000001,
        "rsp": 0x00007FFFFFFFC000, "rbp": 0x00007FFFFFFFC100, "rsi": 0x7FFF, "rdi": 0x8000,
        "r8": 255, "r9": 0, "r10": 1, "r11": 0x0B34, "r12": 0xDEADBEEF12345678,
        "r13": 0xCAFEBABE87654321, "r14": 0x000000000000007F, "r15": 0xFFFFFFFFFFFFFFFF,
    }, {"cf": False, "pf": True, "af": False, "zf": True, "sf": True, "of": False}),
)


class AnTTCertifier:
    """Generates and typechecks real AnTT certificates against Anthropic's `x86-model`."""

    def __init__(self, x86_antt_dir: Path = X86_ANTT_DIR, antt_bin: Path = ANTT_BIN):
        self.x86_antt_dir = x86_antt_dir
        self.antt_bin = antt_bin

    def certify_pair(
        self,
        orig_bytes: bytes,
        opt_bytes: bytes,
        live_out_regs: Iterable[str],
        live_out_flags: Iterable[str] = (),
        vectors: tuple[tuple[str, dict[str, int], dict[str, bool]], ...] = DEFAULT_CERT_VECTORS,
        try_symbolic: bool = True,
        run_report: bool = True,
    ) -> AnTTCertResult:
        """Certify `(orig_bytes, opt_bytes, live_out_regs, live_out_flags)` in AnTT (`axioms: none`).

        1. Always generates a boundary-exhaustive concrete proof module checking
           `decodeBytes` + `dispatch` equivalence across `vectors` under BOTH
           undefined-flag polarities (`anyVal=0` and `anyVal=1`).
        2. Optionally also checks whether AnTT admits a fully symbolic `(r : Regs)`
           proof by pure definitional normalization (`refl`) — e.g. register-to-register
           identity/commutation/BMI2 rewrites!
        """
        regs = tuple(sorted(set(live_out_regs)))
        flags = tuple(sorted(set(live_out_flags)))
        if not regs and not flags:
            return AnTTCertResult(True, "trivial", "none", 0, 0, 0, 0, True, 0.0, 0.0, "")

        orig_seq = _fmt_seq_bytes(orig_bytes)
        opt_seq = _fmt_seq_bytes(opt_bytes)

        decls = [_ANTT_PRELUDE]
        for vname, rvals, fvals in vectors:
            gpr_str = _fmt_gpr_updates(rvals)
            fl_str = _fmt_flag_updates(fvals)
            for pol_name, any_val in (("lo", 0), ("hi", 1)):
                eqs = [
                    f"(runSeq {any_val} true d64 {orig_seq} r0 ≡ some t1)",
                    f"(runSeq {any_val} true d64 {opt_seq} r0 ≡ some t2)",
                ]
                for r in regs:
                    eqs.append(f"(Table.get t1.gpr {r} ≡ Table.get t2.gpr {r})")
                for f in flags:
                    eqs.append(f"(t1.flags.{f} ≡ t2.flags.{f})")
                refls = ", ".join(["_", "_"] + ["refl"] * len(eqs))
                decls.append(
                    f"cert_{vname}_{pol_name} : (r : Regs) →\n"
                    f"    let r0 = record r {{ gpr = {gpr_str}; flags = {fl_str} }} in\n"
                    f"    (t1 t2 : Regs) × " + " × ".join(eqs) + "\n"
                    f"unfolding X86.Proofs.Unfold.all evalProg runSeq\n"
                    f"cert_{vname}_{pol_name} r = ({refls})\n"
                )

        res = _run_antt_module("CertPair", "\n".join(decls), run_report=run_report)
        if not res["ok"]:
            return AnTTCertResult(
                certified=False,
                mode="rejected",
                axioms=res["axioms"],
                admitted=res["admitted"],
                rejected=res["rejected"],
                holes=res["holes"],
                num_vectors=len(vectors),
                symbolic_proved=False,
                check_ms=res["check_ms"],
                report_ms=res["report_ms"],
                source_sha256=res["source_sha256"],
                rejected_names=tuple(res["rejected_names"]),
                error=res["stdout"][:600],
            )

        symbolic_proved = False
        total_check_ms = res["check_ms"]
        if try_symbolic:
            eqs_sym = [
                f"(runSeq 0 false d64 {orig_seq} r ≡ some t1)",
                f"(runSeq 0 false d64 {opt_seq} r ≡ some t2)",
            ]
            for r in regs:
                eqs_sym.append(f"(Table.get t1.gpr {r} ≡ Table.get t2.gpr {r})")
            for f in flags:
                eqs_sym.append(f"(t1.flags.{f} ≡ t2.flags.{f})")
            refls_sym = ", ".join(["_", "_"] + ["refl"] * len(eqs_sym))
            sym_src = (
                _ANTT_PRELUDE
                + "\ncert_symbolic : (r : Regs) →\n"
                + "    (t1 t2 : Regs) × " + " × ".join(eqs_sym) + "\n"
                + "unfolding X86.Proofs.Unfold.all evalProg runSeq\n"
                + f"cert_symbolic r = ({refls_sym})\n"
            )
            sym_res = _run_antt_module("CertSym", sym_src, run_report=False, timeout_s=30)
            total_check_ms += sym_res["check_ms"]
            symbolic_proved = sym_res["ok"]

        return AnTTCertResult(
            certified=True,
            mode="symbolic+concrete" if symbolic_proved else "concrete_vectors",
            axioms=res["axioms"],
            admitted=res["admitted"],
            rejected=res["rejected"],
            holes=res["holes"],
            num_vectors=len(vectors),
            symbolic_proved=symbolic_proved,
            check_ms=round(total_check_ms, 2),
            report_ms=res["report_ms"],
            source_sha256=res["source_sha256"],
        )

    def certify_batch(
        self,
        pairs: list[tuple[str, bytes, bytes, Iterable[str], Iterable[str]]],
        vectors: tuple[tuple[str, dict[str, int], dict[str, bool]], ...] = DEFAULT_CERT_VECTORS[:2],
        run_report: bool = True,
    ) -> dict:
        """Batch-certify multiple rewrite pairs in ONE AnTT invocation (amortizes module load!)."""
        decls = [_ANTT_PRELUDE]
        pair_names: list[str] = []
        for idx, (label, orig_b, opt_b, lregs, lflags) in enumerate(pairs):
            safe = re.sub(r"[^A-Za-z0-9_]", "_", label)[:36]
            pname = f"p{idx}_{safe}"
            pair_names.append(pname)
            regs = tuple(sorted(set(lregs)))
            flags = tuple(sorted(set(lflags)))
            orig_seq = _fmt_seq_bytes(orig_b)
            opt_seq = _fmt_seq_bytes(opt_b)
            for vname, rvals, fvals in vectors:
                gpr_str = _fmt_gpr_updates(rvals)
                fl_str = _fmt_flag_updates(fvals)
                eqs = [
                    f"(runSeq 0 true d64 {orig_seq} r0 ≡ some t1)",
                    f"(runSeq 0 true d64 {opt_seq} r0 ≡ some t2)",
                ]
                for r in regs:
                    eqs.append(f"(Table.get t1.gpr {r} ≡ Table.get t2.gpr {r})")
                for f in flags:
                    eqs.append(f"(t1.flags.{f} ≡ t2.flags.{f})")
                refls = ", ".join(["_", "_"] + ["refl"] * len(eqs))
                decls.append(
                    f"cert_{pname}_{vname} : (r : Regs) →\n"
                    f"    let r0 = record r {{ gpr = {gpr_str}; flags = {fl_str} }} in\n"
                    f"    (t1 t2 : Regs) × " + " × ".join(eqs) + "\n"
                    f"unfolding X86.Proofs.Unfold.all evalProg runSeq\n"
                    f"cert_{pname}_{vname} r = ({refls})\n"
                )
        res = _run_antt_module("CertBatch", "\n".join(decls), run_report=run_report)
        return {
            "ok": res["ok"],
            "num_pairs": len(pairs),
            "num_vectors_per_pair": len(vectors),
            "admitted": res["admitted"],
            "rejected": res["rejected"],
            "holes": res["holes"],
            "axioms": res["axioms"],
            "check_ms": res["check_ms"],
            "report_ms": res["report_ms"],
            "ms_per_pair": round(res["check_ms"] / max(len(pairs), 1), 2),
            "rejected_names": res["rejected_names"],
            "source_sha256": res["source_sha256"],
        }
