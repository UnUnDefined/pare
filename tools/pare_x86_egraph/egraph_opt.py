"""Flag-aware `egglog` E-Graph Machine-Code Superoptimizer for x86-64.

Lifts straight-line x86-64 GPR/bitmanip/address/flag sub-DAGs into an `egglog`
e-graph, runs bounded equality saturation with algebraic + x86-ISA (BMI1/BMI2/
LEA/bitfield/flag-reuse/strength-reduction) rewrite rules, extracts the lowest
uiCA-calibrated microarchitectural cost DAG respecting target CPU features and
register pressure, lowers to real x86-64 machine bytes (`iced_x86`), and gates
EVERY candidate rewrite on:
  1. Bitwuzla + Z3 dual-solver `UNSAT` over exact live-out GPRs + RFLAGS.
  2. Real `uiCA` Raptor Lake (`RKL`) microarchitectural improvement.
  3. Optional Anthropic `x86-model` AnTT certification (`axioms: none`).

Zero crate names or function names anywhere — purely general ISA semantics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from threading import local
import time
from typing import Iterable

import iced_x86 as iced
from iced_x86 import (
    BlockEncoder,
    Code,
    Decoder,
    FlowControl,
    Formatter,
    FormatterSyntax,
    Instruction,
    InstructionInfoFactory,
    MemoryOperand,
    Mnemonic,
    OpAccess,
    OpKind,
    Register,
    RflagsBits,
)

from .uica_cost import compare_uica
from .x86_model_oracle import AnTTCertResult, AnTTCertifier
from .x86_semantics import (
    CANON_TO_ICED32,
    CANON_TO_ICED64,
    EquivalenceResult,
    FLAG_NAMES,
    GPR64_NAMES,
    UnsupportedInstruction,
    reg_info,
    verify_rewrite_dual_smt,
)


_GPR_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(GPR64_NAMES)}
_IDX_TO_GPR: tuple[str, ...] = GPR64_NAMES
_SCRATCH_PREF: tuple[str, ...] = (
    "rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "rbx", "r12", "r13", "r14", "r15"
)

_RFLAGS_MAP: tuple[tuple[int, str], ...] = (
    (RflagsBits.CF, "cf"),
    (RflagsBits.PF, "pf"),
    (RflagsBits.AF, "af"),
    (RflagsBits.ZF, "zf"),
    (RflagsBits.SF, "sf"),
    (RflagsBits.OF, "of"),
)

_FMT = Formatter(FormatterSyntax.INTEL)


def format_bytes(code: bytes) -> str:
    """Format x86-64 machine code bytes as concise Intel disassembly."""
    insns = list(Decoder(64, code))
    return "; ".join(_FMT.format(i) for i in insns)


@dataclass(frozen=True)
class CpuFeatures:
    bmi1: bool = True
    bmi2: bool = True
    cmov: bool = True
    adx: bool = True
    lzcnt: bool = True
    popcnt: bool = True


# ---------------------------------------------------------------------------
# Exact Backward Liveness (GPRs + Individual RFLAGS)
# ---------------------------------------------------------------------------

def _flags_from_mask(mask: int) -> frozenset[str]:
    return frozenset(name for bit, name in _RFLAGS_MAP if mask & bit)


_INFO_FACTORY = InstructionInfoFactory()


def insn_reg_rw(insn: iced.Instruction) -> tuple[frozenset[str], frozenset[str]]:
    """Return exact (read_gprs, killed_gprs) via iced_x86 InstructionInfoFactory.

    Captures ALL explicit AND implicit GPR reads/writes (including MUL/MULX/DIV/
    CDQ/CQO/CMPXCHG/PUSH/POP/REP/zeroing idioms), and treats 8/16-bit writes as
    upper-bit-preserving reads rather than full kills.
    """
    if insn.mnemonic == Mnemonic.NOP:
        return frozenset(), frozenset()
    info = _INFO_FACTORY.info(insn)
    reads: set[str] = set()
    kills: set[str] = set()
    for ur in info.used_registers():
        try:
            canon, w, _ = reg_info(ur.register)
        except UnsupportedInstruction:
            continue
        acc = ur.access
        if acc in (OpAccess.READ, OpAccess.COND_READ, OpAccess.READ_WRITE, OpAccess.READ_COND_WRITE):
            reads.add(canon)
        if acc in (OpAccess.WRITE, OpAccess.READ_WRITE):
            if w >= 32:
                kills.add(canon)
            else:
                reads.add(canon)
        elif acc in (OpAccess.COND_WRITE, OpAccess.READ_COND_WRITE):
            if w < 32:
                reads.add(canon)
    return frozenset(reads), frozenset(kills)


def insn_flag_rw(insn: iced.Instruction) -> tuple[frozenset[str], frozenset[str]]:
    """Return (read_flags, overwritten_flags) for an instruction."""
    r = _flags_from_mask(insn.rflags_read)
    # Shift by CL might not modify flags when CL&mask == 0, so conservatively don't treat as kill!
    mn = insn.mnemonic
    if mn in (Mnemonic.SHL, Mnemonic.SAL, Mnemonic.SHR, Mnemonic.SAR, Mnemonic.ROL, Mnemonic.ROR):
        if insn.op1_kind == OpKind.REGISTER and insn.op1_register == Register.CL:
            return r, frozenset()
    w = _flags_from_mask(insn.rflags_written | insn.rflags_cleared | insn.rflags_set | insn.rflags_undefined)
    return r, w


def compute_liveness(
    insns: list[iced.Instruction],
    exit_live_regs: Iterable[str],
    exit_live_flags: Iterable[str] = (),
) -> list[tuple[frozenset[str], frozenset[str]]]:
    """Return list of `(live_out_regs, live_out_flags)` after each instruction `i`."""
    n = len(insns)
    out: list[tuple[frozenset[str], frozenset[str]]] = [None] * n  # type: ignore[list-item]
    live_r = frozenset(exit_live_regs)
    live_f = frozenset(exit_live_flags)
    for i in range(n - 1, -1, -1):
        out[i] = (live_r, live_f)
        r_r, k_r = insn_reg_rw(insns[i])
        r_f, k_f = insn_flag_rw(insns[i])
        live_r = (live_r - k_r) | r_r
        live_f = (live_f - k_f) | r_f
    return out


# ---------------------------------------------------------------------------
# `egglog` E-Graph Ruleset (Microarchitecturally Cost-Annotated + Feature-Gated)
# ---------------------------------------------------------------------------

def _to_i64(val: int) -> int:
    val &= (1 << 64) - 1
    return val - (1 << 64) if val >= (1 << 63) else val


def _to_u64(val: int) -> int:
    return val & ((1 << 64) - 1)


def _fits_i32(val: int) -> bool:
    return -(1 << 31) <= val <= (1 << 31) - 1


def _build_egglog_rules(features: CpuFeatures) -> str:
    c_bmi1 = 9 if features.bmi1 else 100000
    c_bextr = 15 if features.bmi1 else 100000
    c_bmi2 = 9 if features.bmi2 else 100000
    return f"""
(datatype X
  (Reg i64 :cost 0)
  (Imm i64 :cost 1)
  ;; 64-bit standard ops (2-op ALU costs 12; variable CL shift costs 35 for 3 uops on RKL)
  (Add64 X X :cost 12)
  (Sub64 X X :cost 12)
  (And64 X X :cost 12)
  (Or64  X X :cost 12)
  (Xor64 X X :cost 12)
  (Not64 X   :cost 12)
  (Neg64 X   :cost 12)
  (Mul64 X X :cost 35)
  (Shl64 X X :cost 12)
  (Shr64 X X :cost 12)
  (Sar64 X X :cost 12)
  (Ror64 X X :cost 12)
  (ShlVar64 X X :cost 35)
  (ShrVar64 X X :cost 35)
  (SarVar64 X X :cost 35)
  ;; 64-bit LEA (non-destructive 3-op address/arith; note i64 args add +1 each in egglog)
  (LeaBD64 X i64 :cost 8)
  (LeaSD64 X i64 i64 :cost 9)
  (Lea64   X X i64 i64 :cost 9)
  ;; 64-bit BMI1 / BMI2
  (Shlx64   X X :cost {c_bmi2})
  (Shrx64   X X :cost {c_bmi2})
  (Sarx64   X X :cost {c_bmi2})
  (Rorx64   X i64 :cost {c_bmi2})
  (Andn64   X X :cost {c_bmi1})
  (Blsi64   X   :cost {c_bmi1})
  (Blsr64   X   :cost {c_bmi1})
  (Blsmsk64 X   :cost {c_bmi1})
  (Bextr64  X i64 :cost {c_bextr})
  ;; 32-bit zero-extending ops
  (Zext32 X :cost 8)
  (Add32 X X :cost 12)
  (Sub32 X X :cost 12)
  (And32 X X :cost 12)
  (Or32  X X :cost 12)
  (Xor32 X X :cost 12)
  (Not32 X   :cost 12)
  (Neg32 X   :cost 12)
  (Shl32 X X :cost 12)
  (Shr32 X X :cost 12)
  (Sar32 X X :cost 12)
  (Ror32 X X :cost 12)
  (ShlVar32 X X :cost 35)
  (ShrVar32 X X :cost 35)
  (SarVar32 X X :cost 35)
  (LeaBD32 X i64 :cost 8)
  (Lea32   X X i64 i64 :cost 9)
  (Shlx32   X X :cost {c_bmi2})
  (Shrx32   X X :cost {c_bmi2})
  (Sarx32   X X :cost {c_bmi2})
  (Rorx32   X i64 :cost {c_bmi2})
  (Andn32   X X :cost {c_bmi1})
  (Blsi32   X   :cost {c_bmi1})
  (Blsr32   X   :cost {c_bmi1})
  (Blsmsk32 X   :cost {c_bmi1})
)

;; --- Basic algebraic identities (64-bit) ---
(rewrite (Add64 x (Imm 0)) x)
(rewrite (Add64 (Imm 0) x) x)
(rewrite (Sub64 x (Imm 0)) x)
(rewrite (Sub64 x x) (Imm 0))
(rewrite (Sub64 (Imm 0) x) (Neg64 x))
(rewrite (Xor64 x (Imm 0)) x)
(rewrite (Xor64 (Imm 0) x) x)
(rewrite (Xor64 x x) (Imm 0))
(rewrite (Or64  x (Imm 0)) x)
(rewrite (Or64  (Imm 0) x) x)
(rewrite (Or64  x x) x)
(rewrite (And64 x (Imm 0)) (Imm 0))
(rewrite (And64 (Imm 0) x) (Imm 0))
(rewrite (And64 x (Imm -1)) x)
(rewrite (And64 (Imm -1) x) x)
(rewrite (And64 x x) x)
(rewrite (Not64 (Not64 x)) x)
(rewrite (Neg64 (Neg64 x)) x)
(rewrite (Shl64 x (Imm 0)) x)
(rewrite (Shr64 x (Imm 0)) x)
(rewrite (Sar64 x (Imm 0)) x)
(rewrite (Ror64 x (Imm 0)) x)
(rewrite (Mul64 x (Imm 0)) (Imm 0))
(rewrite (Mul64 x (Imm 1)) x)
(rewrite (Mul64 (Imm 1) x) x)

;; Cancellation identities
(rewrite (Xor64 (Xor64 x y) y) x)
(rewrite (Xor64 y (Xor64 x y)) x)
(rewrite (Sub64 (Add64 x y) y) x)
(rewrite (Sub64 (Add64 y x) y) x)
(rewrite (Add64 (Sub64 x y) y) x)
(rewrite (Add64 y (Sub64 x y)) x)

;; Commutativity
(rewrite (Add64 x y) (Add64 y x))
(rewrite (And64 x y) (And64 y x))
(rewrite (Or64  x y) (Or64  y x))
(rewrite (Xor64 x y) (Xor64 y x))
(rewrite (Mul64 x y) (Mul64 y x))

;; Normalize Sub-imm into Add-neg-imm (enables chained LEA/const folding!)
(rewrite (Sub64 x (Imm c)) (Add64 x (Imm (- 0 c))) :when ((> c -2147483648) (< c 2147483648)))
(rewrite (Add64 x (Neg64 y)) (Sub64 x y))

;; Constant folding & reassociation of consecutive constants
(rewrite (Add64 (Imm a) (Imm b)) (Imm (+ a b)) :when ((> a -1073741824) (< a 1073741824) (> b -1073741824) (< b 1073741824)))
(rewrite (Add64 (Add64 x (Imm a)) (Imm b)) (Add64 x (Imm (+ a b)))
         :when ((> a -1073741824) (< a 1073741824) (> b -1073741824) (< b 1073741824)))
(rewrite (And64 (And64 x (Imm a)) (Imm b)) (And64 x (Imm (& a b))))
(rewrite (Or64  (Or64  x (Imm a)) (Imm b)) (Or64  x (Imm (| a b))))
(rewrite (Xor64 (Xor64 x (Imm a)) (Imm b)) (Xor64 x (Imm (^ a b))))
(rewrite (Shl64 (Shl64 x (Imm a)) (Imm b)) (Shl64 x (Imm (+ a b))) :when ((>= a 0) (>= b 0) (< (+ a b) 64)))
(rewrite (Shr64 (Shr64 x (Imm a)) (Imm b)) (Shr64 x (Imm (+ a b))) :when ((>= a 0) (>= b 0) (< (+ a b) 64)))
(rewrite (Sar64 (Sar64 x (Imm a)) (Imm b)) (Sar64 x (Imm (+ a b))) :when ((>= a 0) (>= b 0) (< (+ a b) 64)))

;; Strength reduction: Multiply by small constants -> Shift / LEA!
(rewrite (Add64 x x) (Shl64 x (Imm 1)))
(rewrite (Mul64 x (Imm 2)) (Shl64 x (Imm 1)))
(rewrite (Mul64 x (Imm 4)) (Shl64 x (Imm 2)))
(rewrite (Mul64 x (Imm 8)) (Shl64 x (Imm 3)))
(rewrite (Mul64 x (Imm 3)) (Lea64 x x 2 0))
(rewrite (Mul64 x (Imm 5)) (Lea64 x x 4 0))
(rewrite (Mul64 x (Imm 9)) (Lea64 x x 8 0))
(rewrite (Mul64 x (Imm 6)) (Shl64 (Lea64 x x 2 0) (Imm 1)))
(rewrite (Mul64 x (Imm 10)) (Shl64 (Lea64 x x 4 0) (Imm 1)))

;; --- Chained LEA Discovery (multi-step fusion!) ---
(rewrite (Add64 x (Imm d)) (LeaBD64 x d) :when ((>= d -2147483648) (<= d 2147483647) (!= d 0)))
(rewrite (Add64 x y) (Lea64 x y 1 0))
(rewrite (Add64 x (Shl64 y (Imm 1))) (Lea64 x y 2 0))
(rewrite (Add64 x (Shl64 y (Imm 2))) (Lea64 x y 4 0))
(rewrite (Add64 x (Shl64 y (Imm 3))) (Lea64 x y 8 0))
(rewrite (Add64 (Shl64 y (Imm 1)) (Imm d)) (LeaSD64 y 2 d) :when ((>= d -2147483648) (<= d 2147483647)))
(rewrite (Add64 (Shl64 y (Imm 2)) (Imm d)) (LeaSD64 y 4 d) :when ((>= d -2147483648) (<= d 2147483647)))
(rewrite (Add64 (Shl64 y (Imm 3)) (Imm d)) (LeaSD64 y 8 d) :when ((>= d -2147483648) (<= d 2147483647)))
;; Multi-step chaining onto existing LEA nodes!
(rewrite (Add64 (LeaBD64 b d1) (Imm d2)) (LeaBD64 b (+ d1 d2))
         :when ((> d1 -1073741824) (< d1 1073741824) (> d2 -1073741824) (< d2 1073741824)))
(rewrite (Add64 (LeaBD64 b d) i) (Lea64 b i 1 d))
(rewrite (Add64 (LeaBD64 b d) (Shl64 i (Imm 1))) (Lea64 b i 2 d))
(rewrite (Add64 (LeaBD64 b d) (Shl64 i (Imm 2))) (Lea64 b i 4 d))
(rewrite (Add64 (LeaBD64 b d) (Shl64 i (Imm 3))) (Lea64 b i 8 d))
(rewrite (Add64 (LeaBD64 b1 d1) (LeaBD64 b2 d2)) (Lea64 b1 b2 1 (+ d1 d2))
         :when ((> d1 -1073741824) (< d1 1073741824) (> d2 -1073741824) (< d2 1073741824)))
(rewrite (Add64 (Lea64 b i s d1) (Imm d2)) (Lea64 b i s (+ d1 d2))
         :when ((> d1 -1073741824) (< d1 1073741824) (> d2 -1073741824) (< d2 1073741824)))
(rewrite (Add64 (LeaSD64 i s d) b) (Lea64 b i s d))
(rewrite (LeaBD64 b 0) b)

;; --- BMI1 / BMI2 Target ISA Discovery (64-bit) ---
(rewrite (ShlVar64 x c) (Shlx64 x c))
(rewrite (ShrVar64 x c) (Shrx64 x c))
(rewrite (SarVar64 x c) (Sarx64 x c))
(rewrite (Ror64 x (Imm k)) (Rorx64 x k) :when ((> k 0) (< k 64)))
(rewrite (And64 (Not64 a) b) (Andn64 a b))
(rewrite (And64 x (Neg64 x)) (Blsi64 x))
(rewrite (And64 x (Sub64 x (Imm 1))) (Blsr64 x))
(rewrite (And64 x (Add64 x (Imm -1))) (Blsr64 x))
(rewrite (And64 x (LeaBD64 x -1)) (Blsr64 x))
(rewrite (Xor64 x (Sub64 x (Imm 1))) (Blsmsk64 x))
(rewrite (Xor64 x (Add64 x (Imm -1))) (Blsmsk64 x))
(rewrite (Xor64 x (LeaBD64 x -1)) (Blsmsk64 x))

;; Zero-extension canonicalization
(rewrite (And64 x (Imm 4294967295)) (Zext32 x))
(rewrite (Zext32 (Zext32 x)) (Zext32 x))
(rewrite (Zext32 (Add32 a b)) (Add32 a b))
(rewrite (Zext32 (Sub32 a b)) (Sub32 a b))
(rewrite (Zext32 (And32 a b)) (And32 a b))
(rewrite (Zext32 (Or32  a b)) (Or32  a b))
(rewrite (Zext32 (Xor32 a b)) (Xor32 a b))
(rewrite (Zext32 (Lea32 b i s d)) (Lea32 b i s d))
(rewrite (Zext32 (LeaBD32 b d)) (LeaBD32 b d))

;; --- 32-bit Algebraic + LEA + BMI1/BMI2 Rules ---
(rewrite (Add32 x y) (Add32 y x))
(rewrite (And32 x y) (And32 y x))
(rewrite (Or32  x y) (Or32  y x))
(rewrite (Xor32 x y) (Xor32 y x))
(rewrite (Add32 x (Imm 0)) (Zext32 x))
(rewrite (Sub32 x (Imm 0)) (Zext32 x))
(rewrite (Sub32 x x) (Imm 0))
(rewrite (Xor32 x x) (Imm 0))
(rewrite (Sub32 (Imm 0) x) (Neg32 x))
(rewrite (Sub32 x (Imm c)) (Add32 x (Imm (- 0 c))) :when ((> c -1073741824) (< c 1073741824)))
(rewrite (Add32 x (Imm d)) (LeaBD32 x d) :when ((>= d -2147483648) (<= d 2147483647) (!= d 0)))
(rewrite (Add32 x y) (Lea32 x y 1 0))
(rewrite (Add32 x (Shl32 y (Imm 1))) (Lea32 x y 2 0))
(rewrite (Add32 x (Shl32 y (Imm 2))) (Lea32 x y 4 0))
(rewrite (Add32 x (Shl32 y (Imm 3))) (Lea32 x y 8 0))
(rewrite (Add32 (LeaBD32 b d) i) (Lea32 b i 1 d))
(rewrite (Add32 (LeaBD32 b d1) (Imm d2)) (LeaBD32 b (+ d1 d2))
         :when ((> d1 -1073741824) (< d1 1073741824) (> d2 -1073741824) (< d2 1073741824)))
(rewrite (Add32 (Lea32 b i s d1) (Imm d2)) (Lea32 b i s (+ d1 d2))
         :when ((> d1 -1073741824) (< d1 1073741824) (> d2 -1073741824) (< d2 1073741824)))
(rewrite (ShlVar32 x c) (Shlx32 x c))
(rewrite (ShrVar32 x c) (Shrx32 x c))
(rewrite (SarVar32 x c) (Sarx32 x c))
(rewrite (Ror32 x (Imm k)) (Rorx32 x k) :when ((> k 0) (< k 32)))
(rewrite (And32 (Not32 a) b) (Andn32 a b))
(rewrite (And32 x (Neg32 x)) (Blsi32 x))
(rewrite (And32 x (Sub32 x (Imm 1))) (Blsr32 x))
(rewrite (And32 x (Add32 x (Imm -1))) (Blsr32 x))
(rewrite (And32 x (LeaBD32 x -1)) (Blsr32 x))
(rewrite (Xor32 x (Sub32 x (Imm 1))) (Blsmsk32 x))
(rewrite (Xor32 x (Add32 x (Imm -1))) (Blsmsk32 x))
(rewrite (Xor32 x (LeaBD32 x -1)) (Blsmsk32 x))
"""


_eg_local = local()


def _get_egraph(features: CpuFeatures):
    from egglog import bindings
    cache = getattr(_eg_local, "graphs", None)
    if cache is None:
        cache = {}
        _eg_local.graphs = cache
    if features not in cache:
        g = bindings.EGraph(num_threads=1)
        g.parse_and_run_program(_build_egglog_rules(features))
        cache[features] = g
    return cache[features]


# ---------------------------------------------------------------------------
# S-Expression Parser for Extracted `egglog` Terms
# ---------------------------------------------------------------------------

def _parse_sexp(text: str):
    tokens = text.replace("(", " ( ").replace(")", " ) ").split()
    pos = 0

    def parse():
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok == "(":
            items = []
            while tokens[pos] != ")":
                items.append(parse())
            pos += 1
            return tuple(items)
        try:
            return int(tok)
        except ValueError:
            return tok

    return parse()


# ---------------------------------------------------------------------------
# Lifting Straight-Line x86-64 Sequence to `egglog` Program
# ---------------------------------------------------------------------------

def _lift_sequence(insns: list[iced.Instruction]) -> tuple[list[str], dict[str, str], dict | None]:
    """Lift pure-GPR x86-64 instructions to egglog `(let $vN ...)` bindings.

    Returns `(egglog_lines, reg_env, last_flag_info)`.
    Raises `UnsupportedInstruction` if any instruction is outside the liftable subset.
    """
    env: dict[str, str] = {r: f"(Reg {_GPR_TO_IDX[r]})" for r in GPR64_NAMES}
    lines: list[str] = []
    vid = 0
    # Track last flag-setting ALU/logic operation for redundant TEST/CMP elimination
    last_flag: dict | None = None

    def fresh(expr: str) -> str:
        nonlocal vid
        vid += 1
        name = f"$v{vid}"
        lines.append(f"(let {name} {expr})")
        return name

    def read_op(insn: iced.Instruction, idx: int, width: int) -> str:
        kind = insn.op_kind(idx)
        if kind == OpKind.REGISTER:
            canon, rw, off = reg_info(insn.op_register(idx))
            if off != 0 or rw not in (32, 64):
                raise UnsupportedInstruction(f"partial reg {insn}")
            return env[canon]
        if kind in (
            OpKind.IMMEDIATE8, OpKind.IMMEDIATE16, OpKind.IMMEDIATE32, OpKind.IMMEDIATE64,
            OpKind.IMMEDIATE8TO16, OpKind.IMMEDIATE8TO32, OpKind.IMMEDIATE8TO64,
            OpKind.IMMEDIATE32TO64,
        ):
            imm = insn.immediate(idx)
            if width == 32:
                imm &= 0xFFFFFFFF
            return f"(Imm {_to_i64(imm)})"
        raise UnsupportedInstruction(f"unsupported op kind {kind}")

    for insn in insns:
        mn = insn.mnemonic
        if mn == Mnemonic.NOP:
            continue

        if mn == Mnemonic.MOV:
            if insn.op0_kind != OpKind.REGISTER:
                raise UnsupportedInstruction(f"non-reg mov dst: {insn}")
            dst, w, off = reg_info(insn.op0_register)
            if off != 0 or w not in (32, 64):
                raise UnsupportedInstruction(f"partial mov: {insn}")
            src_e = read_op(insn, 1, w)
            if w == 32:
                env[dst] = fresh(f"(Zext32 {src_e})") if not src_e.startswith("(Imm ") else fresh(src_e)
            else:
                env[dst] = src_e
            continue

        if mn == Mnemonic.LEA:
            dst, w, off = reg_info(insn.op0_register)
            if off != 0 or w not in (32, 64):
                raise UnsupportedInstruction(f"16-bit lea: {insn}")
            disp = _to_i64(insn.memory_displacement)
            if not _fits_i32(disp):
                raise UnsupportedInstruction("lea disp > i32")
            base = insn.memory_base
            index = insn.memory_index
            scale = insn.memory_index_scale
            suf = "64" if w == 64 else "32"
            if base != Register.NONE and index != Register.NONE:
                b_e = env[reg_info(base)[0]]
                i_e = env[reg_info(index)[0]]
                env[dst] = fresh(f"(Lea{suf} {b_e} {i_e} {scale} {disp})")
            elif base != Register.NONE:
                b_e = env[reg_info(base)[0]]
                env[dst] = fresh(f"(LeaBD{suf} {b_e} {disp})") if disp != 0 else (fresh(f"(Zext32 {b_e})") if w == 32 else b_e)
            elif index != Register.NONE:
                i_e = env[reg_info(index)[0]]
                if w == 64 and scale in (2, 4, 8):
                    env[dst] = fresh(f"(LeaSD64 {i_e} {scale} {disp})")
                else:
                    sh = {1: 0, 2: 1, 4: 2, 8: 3}[scale]
                    scaled = fresh(f"(Shl{suf} {i_e} (Imm {sh}))") if sh else i_e
                    env[dst] = fresh(f"(Add{suf} {scaled} (Imm {disp}))") if disp else scaled
            else:
                env[dst] = fresh(f"(Imm {_to_i64(disp & (0xFFFFFFFF if w == 32 else (1 << 64) - 1))})")
            continue

        if mn in (Mnemonic.ADD, Mnemonic.SUB, Mnemonic.AND, Mnemonic.OR, Mnemonic.XOR):
            if insn.op0_kind != OpKind.REGISTER:
                raise UnsupportedInstruction(f"mem dst: {insn}")
            dst, w, off = reg_info(insn.op0_register)
            if off != 0 or w not in (32, 64):
                raise UnsupportedInstruction(f"partial alu: {insn}")
            a_e = env[dst]
            b_e = read_op(insn, 1, w)
            op_map = {Mnemonic.ADD: "Add", Mnemonic.SUB: "Sub", Mnemonic.AND: "And", Mnemonic.OR: "Or", Mnemonic.XOR: "Xor"}
            suf = "64" if w == 64 else "32"
            res = fresh(f"({op_map[mn]}{suf} {a_e} {b_e})")
            env[dst] = res
            kind = "logic" if mn in (Mnemonic.AND, Mnemonic.OR, Mnemonic.XOR) else "arith"
            last_flag = {"kind": kind, "expr": res, "width": w}
            continue

        if mn in (Mnemonic.INC, Mnemonic.DEC):
            dst, w, off = reg_info(insn.op0_register)
            if off != 0 or w not in (32, 64):
                raise UnsupportedInstruction(f"partial inc/dec: {insn}")
            suf = "64" if w == 64 else "32"
            op = "Add" if mn == Mnemonic.INC else "Sub"
            res = fresh(f"({op}{suf} {env[dst]} (Imm 1))")
            env[dst] = res
            last_flag = {"kind": "incdec", "expr": res, "width": w}
            continue

        if mn in (Mnemonic.NOT, Mnemonic.NEG):
            dst, w, off = reg_info(insn.op0_register)
            if off != 0 or w not in (32, 64):
                raise UnsupportedInstruction(f"partial not/neg: {insn}")
            suf = "64" if w == 64 else "32"
            op = "Not" if mn == Mnemonic.NOT else "Neg"
            res = fresh(f"({op}{suf} {env[dst]})")
            env[dst] = res
            if mn == Mnemonic.NEG:
                last_flag = {"kind": "arith", "expr": res, "width": w}
            continue

        if mn == Mnemonic.IMUL:
            dst, w, off = reg_info(insn.op0_register)
            if off != 0 or w != 64:
                raise UnsupportedInstruction(f"unsupported imul: {insn}")
            if insn.op_count == 2:
                a_e = env[dst]
                b_e = read_op(insn, 1, w)
            elif insn.op_count == 3:
                a_e = read_op(insn, 1, w)
                b_e = read_op(insn, 2, w)
            else:
                raise UnsupportedInstruction(f"1-op imul: {insn}")
            env[dst] = fresh(f"(Mul64 {a_e} {b_e})")
            last_flag = None
            continue

        if mn in (Mnemonic.SHL, Mnemonic.SAL, Mnemonic.SHR, Mnemonic.SAR, Mnemonic.ROR):
            dst, w, off = reg_info(insn.op0_register)
            if off != 0 or w not in (32, 64):
                raise UnsupportedInstruction(f"partial shift: {insn}")
            suf = "64" if w == 64 else "32"
            base_op = {Mnemonic.SHL: "Shl", Mnemonic.SAL: "Shl", Mnemonic.SHR: "Shr", Mnemonic.SAR: "Sar", Mnemonic.ROR: "Ror"}[mn]
            if insn.op1_kind == OpKind.REGISTER and insn.op1_register == Register.CL:
                if mn == Mnemonic.ROR:
                    raise UnsupportedInstruction("ror cl not lifted")
                res = fresh(f"({base_op}Var{suf} {env[dst]} {env['rcx']})")
            else:
                cnt = insn.immediate(1) & (0x3F if w == 64 else 0x1F)
                res = fresh(f"({base_op}{suf} {env[dst]} (Imm {cnt}))")
            env[dst] = res
            last_flag = None
            continue

        if mn in (Mnemonic.SHLX, Mnemonic.SHRX, Mnemonic.SARX):
            dst, w, _ = reg_info(insn.op0_register)
            suf = "64" if w == 64 else "32"
            op = {Mnemonic.SHLX: "Shlx", Mnemonic.SHRX: "Shrx", Mnemonic.SARX: "Sarx"}[mn]
            src_e = read_op(insn, 1, w)
            cnt_e = read_op(insn, 2, w)
            env[dst] = fresh(f"({op}{suf} {src_e} {cnt_e})")
            continue

        if mn == Mnemonic.RORX:
            dst, w, _ = reg_info(insn.op0_register)
            suf = "64" if w == 64 else "32"
            src_e = read_op(insn, 1, w)
            cnt = insn.immediate(2) & (0x3F if w == 64 else 0x1F)
            env[dst] = fresh(f"(Rorx{suf} {src_e} {cnt})")
            continue

        if mn == Mnemonic.ANDN:
            dst, w, _ = reg_info(insn.op0_register)
            suf = "64" if w == 64 else "32"
            a_e = read_op(insn, 1, w)
            b_e = read_op(insn, 2, w)
            res = fresh(f"(Andn{suf} {a_e} {b_e})")
            env[dst] = res
            last_flag = {"kind": "bmi_zs", "expr": res, "width": w}
            continue

        if mn in (Mnemonic.BLSI, Mnemonic.BLSR, Mnemonic.BLSMSK):
            dst, w, _ = reg_info(insn.op0_register)
            suf = "64" if w == 64 else "32"
            op = {Mnemonic.BLSI: "Blsi", Mnemonic.BLSR: "Blsr", Mnemonic.BLSMSK: "Blsmsk"}[mn]
            src_e = read_op(insn, 1, w)
            res = fresh(f"({op}{suf} {src_e})")
            env[dst] = res
            last_flag = {"kind": "bmi_zs", "expr": res, "width": w}
            continue

        raise UnsupportedInstruction(f"unliftable instruction: {insn}")

    return lines, env, last_flag


# ---------------------------------------------------------------------------
# Register-Pressure-Aware Code Generator (Extracted `egglog` AST -> `iced_x86`)
# ---------------------------------------------------------------------------

class CodegenError(Exception):
    """Raised when register pressure or operand constraints prevent lowering."""


def _reg_code(name: str, width: int) -> int:
    return CANON_TO_ICED64[name] if width == 64 else CANON_TO_ICED32[name]


def _used_input_regs(ast) -> set[str]:
    if not isinstance(ast, tuple):
        return set()
    op = ast[0]
    if op == "Reg":
        return {_IDX_TO_GPR[ast[1]]}
    out: set[str] = set()
    for ch in ast[1:]:
        out |= _used_input_regs(ch)
    return out


def _ast_size(ast) -> int:
    if not isinstance(ast, tuple):
        return 0
    if ast[0] in ("Reg", "Imm"):
        return 0
    return 1 + sum(_ast_size(ch) for ch in ast[1:])


def _emit_mov_imm(dst: str, imm: int, width: int, preserve_flags: bool) -> Instruction:
    u = imm & ((1 << width) - 1)
    if u == 0 and not preserve_flags:
        r32 = _reg_code(dst, 32)
        return Instruction.create_reg_reg(Code.XOR_RM32_R32, r32, r32)
    if width == 32:
        return Instruction.create_reg_u32(Code.MOV_R32_IMM32, _reg_code(dst, 32), u)
    if 0 <= u <= 0xFFFFFFFF:
        return Instruction.create_reg_u32(Code.MOV_R32_IMM32, _reg_code(dst, 32), u)
    if -(1 << 31) <= _to_i64(u) <= (1 << 31) - 1:
        return Instruction.create_reg_i32(Code.MOV_RM64_IMM32, _reg_code(dst, 64), _to_i64(u))
    return Instruction.create_reg_u64(Code.MOV_R64_IMM64, _reg_code(dst, 64), u)


def _emit_mov_reg(dst: str, src: str, width: int) -> Instruction | None:
    if dst == src and width == 64:
        return None
    if width == 64:
        return Instruction.create_reg_reg(Code.MOV_R64_RM64, _reg_code(dst, 64), _reg_code(src, 64))
    return Instruction.create_reg_reg(Code.MOV_R32_RM32, _reg_code(dst, 32), _reg_code(src, 32))


def _emit_lea(dst: str, base: str | None, index: str | None, scale: int, disp: int, width: int) -> Instruction:
    # x86-64 SIB encoding forbids RSP as index register!
    if index == "rsp":
        if scale == 1 and base != "rsp":
            base, index = index, base
        else:
            raise CodegenError("RSP cannot be scaled LEA index")
    if not _fits_i32(disp):
        raise CodegenError("LEA displacement exceeds signed i32")
    b_reg = _reg_code(base, 64) if base is not None else Register.NONE
    i_reg = _reg_code(index, 64) if index is not None else Register.NONE
    displ_size = 4 if base is None else (1 if disp != 0 else 0)
    mem = MemoryOperand(b_reg, i_reg, scale if index is not None else 1, disp, displ_size)
    code = Code.LEA_R64_M if width == 64 else Code.LEA_R32_M
    return Instruction.create_reg_mem(code, _reg_code(dst, width), mem)


def _emit_roots(
    roots: dict[str, tuple],
    all_live_out: frozenset[str],
    preserve_flags: bool,
) -> bytes:
    """Lower extracted `{dst_reg: ast}` map into assembled x86-64 bytes.

    Tracks register liveness & available scratch registers carefully so no live-in
    register needed by another expression is ever clobbered prematurely.
    """
    # Filter trivial identity roots `dst == (Reg dst)`
    pending = {
        r: ast for r, ast in roots.items()
        if not (isinstance(ast, tuple) and ast[0] == "Reg" and _IDX_TO_GPR[ast[1]] == r)
    }
    if not pending:
        return b""

    # Initial values still needed by any root that reads them
    # Track where each original input register currently lives!
    in_loc: dict[str, str] = {r: r for r in GPR64_NAMES}
    needed_inputs: set[str] = set()
    for ast in pending.values():
        needed_inputs |= _used_input_regs(ast)
    # Any live-out register NOT in pending is an identity root that preserves its own input!
    preserved_roots = set(all_live_out) - set(pending.keys())
    needed_inputs |= preserved_roots

    # Schedule roots so that any root `r` whose destination register is NOT needed
    # by remaining roots (or is only needed by itself) goes first; if a cycle exists,
    # save the conflicting input into a free scratch register!
    insns: list[Instruction] = []

    def free_scratch(protected: set[str]) -> str:
        for cand in _SCRATCH_PREF:
            if cand not in protected:
                return cand
        raise CodegenError("insufficient scratch registers (register pressure)")

    # Protected registers: those holding needed inputs or already-computed final outputs
    computed_outputs: set[str] = set(preserved_roots)

    def current_protected(exclude_root: str | None = None) -> set[str]:
        prot = set(computed_outputs)
        for r, ast in pending.items():
            if r == exclude_root:
                continue
            for inp in _used_input_regs(ast):
                prot.add(in_loc[inp])
        return prot

    def lower_node(ast, target: str, extra_prot: set[str]) -> str:
        """Emit code computing `ast`, returning the register holding the result (preferring `target`)."""
        op = ast[0]

        if op == "Reg":
            src = in_loc[_IDX_TO_GPR[ast[1]]]
            return src

        if op == "Imm":
            insns.append(_emit_mov_imm(target, ast[1], 64, preserve_flags))
            return target

        if op == "Zext32":
            ch = lower_node(ast[1], target, extra_prot)
            insns.append(Instruction.create_reg_reg(Code.MOV_R32_RM32, _reg_code(target, 32), _reg_code(ch, 32)))
            return target

        # LEA forms (non-destructive!)
        if op in ("LeaBD64", "LeaBD32"):
            w = 64 if op.endswith("64") else 32
            b_reg = lower_node(ast[1], target, extra_prot)
            insns.append(_emit_lea(target, b_reg, None, 1, ast[2], w))
            return target

        if op == "LeaSD64":
            i_reg = lower_node(ast[1], target, extra_prot)
            insns.append(_emit_lea(target, None, i_reg, ast[2], ast[3], 64))
            return target

        if op in ("Lea64", "Lea32"):
            w = 64 if op.endswith("64") else 32
            b_ast, i_ast, scale, disp = ast[1], ast[2], ast[3], ast[4]
            if b_ast == i_ast:
                b_reg = lower_node(b_ast, target, extra_prot)
                insns.append(_emit_lea(target, b_reg, b_reg, scale, disp, w))
                return target
            b_prot = extra_prot | {in_loc[r] for r in _used_input_regs(i_ast)}
            b_tgt = target if target not in b_prot else free_scratch(b_prot | {target})
            b_reg = lower_node(b_ast, b_tgt, b_prot)
            i_prot = extra_prot | {b_reg}
            i_tgt = target if target not in i_prot else free_scratch(i_prot | {target})
            i_reg = lower_node(i_ast, i_tgt, i_prot)
            insns.append(_emit_lea(target, b_reg, i_reg, scale, disp, w))
            return target

        # BMI2 3-operand shifts & rotates (non-destructive & flag-preserving!)
        if op in ("Shlx64", "Shrx64", "Sarx64", "Shlx32", "Shrx32", "Sarx32"):
            w = 64 if op.endswith("64") else 32
            code_map = {
                "Shlx64": Code.VEX_SHLX_R64_RM64_R64, "Shrx64": Code.VEX_SHRX_R64_RM64_R64, "Sarx64": Code.VEX_SARX_R64_RM64_R64,
                "Shlx32": Code.VEX_SHLX_R32_RM32_R32, "Shrx32": Code.VEX_SHRX_R32_RM32_R32, "Sarx32": Code.VEX_SARX_R32_RM32_R32,
            }
            s_ast, c_ast = ast[1], ast[2]
            s_prot = extra_prot | {in_loc[r] for r in _used_input_regs(c_ast)}
            s_tgt = target if target not in s_prot else free_scratch(s_prot | {target})
            s_reg = lower_node(s_ast, s_tgt, s_prot)
            c_prot = extra_prot | {s_reg}
            c_tgt = target if target not in c_prot else free_scratch(c_prot | {target})
            c_reg = lower_node(c_ast, c_tgt, c_prot)
            insns.append(Instruction.create_reg_reg_reg(code_map[op], _reg_code(target, w), _reg_code(s_reg, w), _reg_code(c_reg, w)))
            return target

        if op in ("Rorx64", "Rorx32"):
            w = 64 if op.endswith("64") else 32
            code = Code.VEX_RORX_R64_RM64_IMM8 if w == 64 else Code.VEX_RORX_R32_RM32_IMM8
            s_reg = lower_node(ast[1], target, extra_prot)
            insns.append(Instruction.create_reg_reg_u32(code, _reg_code(target, w), _reg_code(s_reg, w), ast[2] & 0xFF))
            return target

        # BMI1 non-destructive ops
        if op in ("Andn64", "Andn32"):
            w = 64 if op.endswith("64") else 32
            code = Code.VEX_ANDN_R64_R64_RM64 if w == 64 else Code.VEX_ANDN_R32_R32_RM32
            a_ast, b_ast = ast[1], ast[2]
            a_prot = extra_prot | {in_loc[r] for r in _used_input_regs(b_ast)}
            a_tgt = target if target not in a_prot else free_scratch(a_prot | {target})
            a_reg = lower_node(a_ast, a_tgt, a_prot)
            b_prot = extra_prot | {a_reg}
            b_tgt = target if target not in b_prot else free_scratch(b_prot | {target})
            b_reg = lower_node(b_ast, b_tgt, b_prot)
            insns.append(Instruction.create_reg_reg_reg(code, _reg_code(target, w), _reg_code(a_reg, w), _reg_code(b_reg, w)))
            return target

        if op in ("Blsi64", "Blsr64", "Blsmsk64", "Blsi32", "Blsr32", "Blsmsk32"):
            w = 64 if op.endswith("64") else 32
            code_map = {
                "Blsi64": Code.VEX_BLSI_R64_RM64, "Blsr64": Code.VEX_BLSR_R64_RM64, "Blsmsk64": Code.VEX_BLSMSK_R64_RM64,
                "Blsi32": Code.VEX_BLSI_R32_RM32, "Blsr32": Code.VEX_BLSR_R32_RM32, "Blsmsk32": Code.VEX_BLSMSK_R32_RM32,
            }
            s_reg = lower_node(ast[1], target, extra_prot)
            insns.append(Instruction.create_reg_reg(code_map[op], _reg_code(target, w), _reg_code(s_reg, w)))
            return target

        if op == "Bextr64":
            s_reg = lower_node(ast[1], target, extra_prot)
            ctrl_reg = free_scratch(extra_prot | {target, s_reg})
            insns.append(_emit_mov_imm(ctrl_reg, ast[2], 32, preserve_flags))
            insns.append(Instruction.create_reg_reg_reg(
                Code.VEX_BEXTR_R64_RM64_R64, _reg_code(target, 64), _reg_code(s_reg, 64), _reg_code(ctrl_reg, 64)
            ))
            return target

        # Unary 2-op (NOT, NEG)
        if op in ("Not64", "Neg64", "Not32", "Neg32"):
            w = 64 if op.endswith("64") else 32
            code_map = {"Not64": Code.NOT_RM64, "Neg64": Code.NEG_RM64, "Not32": Code.NOT_RM32, "Neg32": Code.NEG_RM32}
            s_reg = lower_node(ast[1], target, extra_prot)
            if s_reg != target:
                mv = _emit_mov_reg(target, s_reg, w)
                if mv:
                    insns.append(mv)
            insns.append(Instruction.create_reg(code_map[op], _reg_code(target, w)))
            return target

        # Standard 2-op binary ALU & shifts
        is_64 = op.endswith("64")
        w = 64 if is_64 else 32
        base_op = op[:-2]

        if base_op in ("Shl", "Shr", "Sar", "Ror"):
            s_ast, c_ast = ast[1], ast[2]
            if not (isinstance(c_ast, tuple) and c_ast[0] == "Imm"):
                raise CodegenError(f"non-imm shift {op}")
            cnt = c_ast[1] & (0x3F if w == 64 else 0x1F)
            s_reg = lower_node(s_ast, target, extra_prot)
            if s_reg != target:
                mv = _emit_mov_reg(target, s_reg, w)
                if mv:
                    insns.append(mv)
            imm_codes = {
                ("Shl", 64): Code.SHL_RM64_IMM8, ("Shr", 64): Code.SHR_RM64_IMM8,
                ("Sar", 64): Code.SAR_RM64_IMM8, ("Ror", 64): Code.ROR_RM64_IMM8,
                ("Shl", 32): Code.SHL_RM32_IMM8, ("Shr", 32): Code.SHR_RM32_IMM8,
                ("Sar", 32): Code.SAR_RM32_IMM8, ("Ror", 32): Code.ROR_RM32_IMM8,
            }
            insns.append(Instruction.create_reg_u32(imm_codes[(base_op, w)], _reg_code(target, w), cnt))
            return target

        if base_op in ("ShlVar", "ShrVar", "SarVar"):
            s_ast, c_ast = ast[1], ast[2]
            if not (isinstance(c_ast, tuple) and c_ast[0] == "Reg" and _IDX_TO_GPR[c_ast[1]] == "rcx" and in_loc["rcx"] == "rcx"):
                raise CodegenError("variable non-BMI2 shift requires CL in rcx")
            s_reg = lower_node(s_ast, target, extra_prot | {"rcx"})
            if s_reg != target:
                mv = _emit_mov_reg(target, s_reg, w)
                if mv:
                    insns.append(mv)
            cl_codes = {
                ("ShlVar", 64): Code.SHL_RM64_CL, ("ShrVar", 64): Code.SHR_RM64_CL, ("SarVar", 64): Code.SAR_RM64_CL,
                ("ShlVar", 32): Code.SHL_RM32_CL, ("ShrVar", 32): Code.SHR_RM32_CL, ("SarVar", 32): Code.SAR_RM32_CL,
            }
            insns.append(Instruction.create_reg_reg(cl_codes[(base_op, w)], _reg_code(target, w), Register.CL))
            return target

        if base_op in ("Add", "Sub", "And", "Or", "Xor", "Mul"):
            a_ast, b_ast = ast[1], ast[2]
            comm = base_op in ("Add", "And", "Or", "Xor", "Mul")
            # Put immediate on RHS if commutative
            if comm and isinstance(a_ast, tuple) and a_ast[0] == "Imm" and not (isinstance(b_ast, tuple) and b_ast[0] == "Imm"):
                a_ast, b_ast = b_ast, a_ast
            # If commutative and rhs is already in target, swap to avoid mov!
            if comm and isinstance(b_ast, tuple) and b_ast[0] == "Reg" and in_loc[_IDX_TO_GPR[b_ast[1]]] == target:
                a_ast, b_ast = b_ast, a_ast

            # Special case: immediate operand fitting signed i32
            if isinstance(b_ast, tuple) and b_ast[0] == "Imm" and _fits_i32(b_ast[1]):
                imm = b_ast[1]
                a_reg = lower_node(a_ast, target, extra_prot)
                if base_op == "Mul" and w == 64:
                    insns.append(Instruction.create_reg_reg_i32(Code.IMUL_R64_RM64_IMM32, _reg_code(target, 64), _reg_code(a_reg, 64), imm))
                    return target
                if a_reg != target:
                    mv = _emit_mov_reg(target, a_reg, w)
                    if mv:
                        insns.append(mv)
                imm_map = {
                    ("Add", 64): Code.ADD_RM64_IMM32, ("Sub", 64): Code.SUB_RM64_IMM32,
                    ("And", 64): Code.AND_RM64_IMM32, ("Or", 64): Code.OR_RM64_IMM32, ("Xor", 64): Code.XOR_RM64_IMM32,
                    ("Add", 32): Code.ADD_RM32_IMM32, ("Sub", 32): Code.SUB_RM32_IMM32,
                    ("And", 32): Code.AND_RM32_IMM32, ("Or", 32): Code.OR_RM32_IMM32, ("Xor", 32): Code.XOR_RM32_IMM32,
                }
                insns.append(Instruction.create_reg_i32(imm_map[(base_op, w)], _reg_code(target, w), imm))
                return target

            # Register-register binary op
            a_prot = extra_prot | {in_loc[r] for r in _used_input_regs(b_ast)}
            a_tgt = target if target not in a_prot else free_scratch(a_prot | {target})
            a_reg = lower_node(a_ast, a_tgt, a_prot)
            b_prot = extra_prot | {a_reg}
            b_tgt = free_scratch(b_prot | {target}) if (isinstance(b_ast, tuple) and b_ast[0] != "Reg") else target
            b_reg = lower_node(b_ast, b_tgt, b_prot)
            if a_reg != target:
                if b_reg == target:
                    if comm:
                        a_reg, b_reg = b_reg, a_reg
                    else:
                        tmp_b = free_scratch(extra_prot | {a_reg, target})
                        insns.append(_emit_mov_reg(tmp_b, b_reg, 64))  # type: ignore[arg-type]
                        b_reg = tmp_b
                        insns.append(_emit_mov_reg(target, a_reg, w))  # type: ignore[arg-type]
                else:
                    mv = _emit_mov_reg(target, a_reg, w)
                    if mv:
                        insns.append(mv)
            rr_map = {
                ("Add", 64): Code.ADD_RM64_R64, ("Sub", 64): Code.SUB_RM64_R64,
                ("And", 64): Code.AND_RM64_R64, ("Or", 64): Code.OR_RM64_R64,
                ("Xor", 64): Code.XOR_RM64_R64, ("Mul", 64): Code.IMUL_R64_RM64,
                ("Add", 32): Code.ADD_RM32_R32, ("Sub", 32): Code.SUB_RM32_R32,
                ("And", 32): Code.AND_RM32_R32, ("Or", 32): Code.OR_RM32_R32,
                ("Xor", 32): Code.XOR_RM32_R32,
            }
            insns.append(Instruction.create_reg_reg(rr_map[(base_op, w)], _reg_code(target, w), _reg_code(b_reg, w)))
            return target

        raise CodegenError(f"unhandled AST op: {op}")

    # Emit each pending root in a dependency-respecting order
    while pending:
        # Prefer a root whose destination register is NOT read by any other pending root
        chosen = None
        for r in sorted(pending):
            prot_other = current_protected(exclude_root=r)
            if r not in prot_other:
                chosen = r
                break
        if chosen is None:
            # Dependency cycle: relocate one needed input to a free scratch register!
            chosen = sorted(pending)[0]
            prot_all = current_protected() | {chosen}
            backup = free_scratch(prot_all)
            insns.append(Instruction.create_reg_reg(Code.MOV_R64_RM64, _reg_code(backup, 64), _reg_code(chosen, 64)))
            for k, v in list(in_loc.items()):
                if v == chosen:
                    in_loc[k] = backup

        ast = pending.pop(chosen)
        prot = current_protected()
        res_reg = lower_node(ast, chosen, prot)
        if res_reg != chosen:
            mv = _emit_mov_reg(chosen, res_reg, 64)
            if mv:
                insns.append(mv)
        computed_outputs.add(chosen)

    if not insns:
        return b""
    be = BlockEncoder(64)
    for insn in insns:
        be.add(insn)
    return be.encode(0)


# ---------------------------------------------------------------------------
# Main E-Graph Machine-Code Superoptimizer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RewriteResult:
    optimized: bool
    orig_bytes: bytes
    opt_bytes: bytes
    orig_asm: str
    opt_asm: str
    live_out_regs: tuple[str, ...]
    live_out_flags: tuple[str, ...]
    kind: str                       # "egraph_alu" | "egraph_flag_elim" | "egraph_prefix+flag" | "none"
    egraph_ms: float
    smt: EquivalenceResult | None
    uica: dict | None
    antt: AnTTCertResult | None = None
    reason: str = ""


class EGraphSuperoptimizer:
    """Flag-aware `egglog` e-graph superoptimizer with Bitwuzla+Z3 & uiCA verification."""

    def __init__(
        self,
        features: CpuFeatures | None = None,
        uica_arch: str = "RKL",
        smt_timeout_ms: int = 4000,
        egraph_iters: int = 5,
    ):
        self.features = features or CpuFeatures()
        self.uica_arch = uica_arch
        self.smt_timeout_ms = smt_timeout_ms
        self.egraph_iters = egraph_iters

    def _run_egraph_extract(
        self,
        insns: list[iced.Instruction],
        live_out_regs: tuple[str, ...],
    ) -> tuple[dict[str, tuple], float]:
        lines, env, _ = _lift_sequence(insns)
        g = _get_egraph(self.features)
        prog = "\n".join(lines)
        extract_cmds = "\n".join(f"(let $out_{r} {env[r]})" for r in live_out_regs)
        extract_q = "\n".join(f"(extract $out_{r})" for r in live_out_regs)

        t0 = time.perf_counter()
        g.parse_and_run_program("(push)")
        try:
            res = g.parse_and_run_program(
                prog + "\n" + extract_cmds + f"\n(run {self.egraph_iters})\n" + extract_q
            )
        finally:
            g.parse_and_run_program("(pop)")
        eg_ms = (time.perf_counter() - t0) * 1000.0

        extracted: dict[str, tuple] = {}
        terms = res[-len(live_out_regs):] if live_out_regs else []
        for r, eb in zip(live_out_regs, terms):
            sexp = eb.termdag.to_string(eb.term)
            extracted[r] = _parse_sexp(sexp)
        return extracted, eg_ms

    def _check_redundant_flag_tail(
        self,
        insns: list[iced.Instruction],
        orig_bytes: bytes,
        live_out_regs: tuple[str, ...],
        live_out_flags: tuple[str, ...],
    ) -> tuple[bytes, float] | None:
        """Use egglog equivalence to detect redundant trailing `test r, r` or `cmp r, 0`."""
        if len(insns) < 2:
            return None
        tail = insns[-1]
        mn = tail.mnemonic
        is_test_self = (
            mn == Mnemonic.TEST
            and tail.op0_kind == OpKind.REGISTER
            and tail.op1_kind == OpKind.REGISTER
            and tail.op0_register == tail.op1_register
        )
        is_cmp_zero = (
            mn == Mnemonic.CMP
            and tail.op0_kind == OpKind.REGISTER
            and tail.op1_kind != OpKind.REGISTER
            and tail.immediate(1) == 0
        )
        if not (is_test_self or is_cmp_zero):
            return None

        test_reg, test_w, test_off = reg_info(tail.op0_register)
        if test_off != 0 or test_w not in (32, 64):
            return None

        prefix = insns[:-1]
        try:
            lines, env, last_flag = _lift_sequence(prefix)
        except UnsupportedInstruction:
            return None
        if last_flag is None or last_flag["width"] != test_w:
            return None

        # Check via egglog if `env[test_reg]` is provably equal to `last_flag["expr"]`!
        g = _get_egraph(self.features)
        t0 = time.perf_counter()
        g.parse_and_run_program("(push)")
        try:
            res = g.parse_and_run_program(
                "\n".join(lines)
                + f"\n(let $fl_a {env[test_reg]})\n(let $fl_b {last_flag['expr']})\n"
                + f"(run {self.egraph_iters})\n(extract $fl_a)\n(extract $fl_b)\n"
            )
        finally:
            g.parse_and_run_program("(pop)")
        eg_ms = (time.perf_counter() - t0) * 1000.0
        t_a = res[-2].termdag.to_string(res[-2].term)
        t_b = res[-1].termdag.to_string(res[-1].term)
        if t_a != t_b:
            return None

        # Drop the redundant trailing TEST/CMP — dual-solver Bitwuzla+Z3 will certify exact flags!
        prefix_len = sum(i.len for i in prefix)
        return orig_bytes[:prefix_len], eg_ms

    def optimize_sequence(
        self,
        orig_bytes: bytes,
        live_out_regs: Iterable[str],
        live_out_flags: Iterable[str] = (),
        certify_antt: bool = False,
        require_uica_win: bool = True,
    ) -> RewriteResult:
        """Optimize a straight-line x86-64 machine-code sequence via egglog + Bitwuzla+Z3 + uiCA."""
        live_regs = tuple(sorted(set(live_out_regs)))
        live_flags = tuple(sorted(set(live_out_flags)))
        insns = list(Decoder(64, orig_bytes))
        orig_asm = format_bytes(orig_bytes)

        if not insns or any(i.is_invalid for i in insns):
            return RewriteResult(False, orig_bytes, orig_bytes, orig_asm, orig_asm, live_regs, live_flags,
                                 "none", 0.0, None, None, reason="invalid_x86")

        candidates: list[tuple[str, bytes, float]] = []

        # Strategy 1: Redundant TEST/CMP elimination (even when flags ARE live!)
        if live_flags:
            red = self._check_redundant_flag_tail(insns, orig_bytes, live_regs, live_flags)
            if red is not None:
                cand_b, eg_ms = red
                candidates.append(("egraph_flag_elim", cand_b, eg_ms))

        # Strategy 2: Full-sequence egglog equality saturation + cost-guided extraction
        try:
            extracted, eg_ms = self._run_egraph_extract(insns, live_regs)
            cand_b = _emit_roots(extracted, frozenset(live_regs), preserve_flags=bool(live_flags))
            if cand_b and cand_b != orig_bytes:
                candidates.append(("egraph_alu", cand_b, eg_ms))
        except (UnsupportedInstruction, CodegenError):
            eg_ms = 0.0

        # Strategy 3: If flags are live and last insn sets flags (e.g. CMP/TEST/ADD),
        # optimize the prefix feeding the flag-setter while preserving the tail!
        if live_flags and len(insns) >= 3:
            tail = insns[-1]
            prefix = insns[:-1]
            tail_reads, tail_kills = insn_reg_rw(tail)
            prefix_live = tuple(sorted((set(live_regs) - set(tail_kills)) | set(tail_reads)))
            tail_f_reads, _ = insn_flag_rw(tail)
            if not tail_f_reads:
                try:
                    ext_p, eg_p_ms = self._run_egraph_extract(prefix, prefix_live)
                    cand_p = _emit_roots(ext_p, frozenset(prefix_live), preserve_flags=False)
                    tail_bytes = orig_bytes[sum(i.len for i in prefix):]
                    full_cand = cand_p + tail_bytes
                    if full_cand and full_cand != orig_bytes:
                        candidates.append(("egraph_prefix+flag", full_cand, eg_p_ms))
                except (UnsupportedInstruction, CodegenError):
                    pass

        # Evaluate candidates: MUST pass Bitwuzla+Z3 dual-solver UNSAT AND uiCA improvement!
        best: RewriteResult | None = None
        last_reason = "no_improvement"
        total_eg_ms = sum(c[2] for c in candidates) if candidates else eg_ms

        seen_bytes: set[bytes] = {orig_bytes}
        for kind, cand_b, c_eg_ms in candidates:
            if cand_b in seen_bytes:
                continue
            seen_bytes.add(cand_b)
            # Gate 1: Bitwuzla + Z3 dual-solver UNSAT!
            smt = verify_rewrite_dual_smt(
                orig_bytes, cand_b, live_regs, live_flags,
                timeout_ms=self.smt_timeout_ms, mode="both",
            )
            if not smt.equivalent:
                last_reason = f"smt_rejected:{smt.reason}"
                continue
            # Gate 2: Real uiCA Raptor Lake microarchitectural check!
            uica = compare_uica(orig_bytes, cand_b, arch=self.uica_arch)
            if require_uica_win and not uica["improved"]:
                last_reason = f"uica_no_win:{uica['orig_cycles']}->{uica['opt_cycles']}"
                continue

            # Keep lowest uiCA cycles (tie-break: fewer insns, fewer bytes)
            cand_res = RewriteResult(
                optimized=True,
                orig_bytes=orig_bytes,
                opt_bytes=cand_b,
                orig_asm=orig_asm,
                opt_asm=format_bytes(cand_b),
                live_out_regs=live_regs,
                live_out_flags=live_flags,
                kind=kind,
                egraph_ms=round(c_eg_ms, 3),
                smt=smt,
                uica=uica,
                reason="verified",
            )
            if best is None or (
                cand_res.uica["opt_cycles"], cand_res.uica["opt_insns"], cand_res.uica["opt_bytes"]
            ) < (
                best.uica["opt_cycles"], best.uica["opt_insns"], best.uica["opt_bytes"]
            ):
                best = cand_res

        if best is not None:
            if certify_antt:
                cert = AnTTCertifier().certify_pair(best.orig_bytes, best.opt_bytes, live_regs, live_flags)
                best = RewriteResult(
                    optimized=best.optimized,
                    orig_bytes=best.orig_bytes,
                    opt_bytes=best.opt_bytes,
                    orig_asm=best.orig_asm,
                    opt_asm=best.opt_asm,
                    live_out_regs=best.live_out_regs,
                    live_out_flags=best.live_out_flags,
                    kind=best.kind,
                    egraph_ms=best.egraph_ms,
                    smt=best.smt,
                    uica=best.uica,
                    antt=cert,
                    reason=best.reason,
                )
            return best

        return RewriteResult(
            optimized=False,
            orig_bytes=orig_bytes,
            opt_bytes=orig_bytes,
            orig_asm=orig_asm,
            opt_asm=orig_asm,
            live_out_regs=live_regs,
            live_out_flags=live_flags,
            kind="none",
            egraph_ms=round(total_eg_ms, 3),
            smt=None,
            uica=None,
            reason=last_reason,
        )


def is_pure_gpr_insn(insn: iced.Instruction) -> bool:
    """Return True if `insn` is a register-only GPR/bitmanip/flag op liftable by egglog."""
    mn = insn.mnemonic
    if mn in (Mnemonic.LEA,):
        try:
            _, w, off = reg_info(insn.op0_register)
            if off != 0 or w not in (32, 64):
                return False
            if insn.memory_base != Register.NONE:
                reg_info(insn.memory_base)
            if insn.memory_index != Register.NONE:
                reg_info(insn.memory_index)
            return _fits_i32(_to_i64(insn.memory_displacement))
        except UnsupportedInstruction:
            return False
    for idx in range(insn.op_count):
        if insn.op_kind(idx) == OpKind.MEMORY:
            return False
    allowed = {
        Mnemonic.MOV, Mnemonic.ADD, Mnemonic.SUB, Mnemonic.AND, Mnemonic.OR, Mnemonic.XOR,
        Mnemonic.INC, Mnemonic.DEC, Mnemonic.NOT, Mnemonic.NEG, Mnemonic.IMUL,
        Mnemonic.SHL, Mnemonic.SAL, Mnemonic.SHR, Mnemonic.SAR, Mnemonic.ROR,
        Mnemonic.SHLX, Mnemonic.SHRX, Mnemonic.SARX, Mnemonic.RORX,
        Mnemonic.ANDN, Mnemonic.BLSI, Mnemonic.BLSR, Mnemonic.BLSMSK,
        Mnemonic.TEST, Mnemonic.CMP,
    }
    if mn not in allowed:
        return False
    for idx in range(insn.op_count):
        if insn.op_kind(idx) == OpKind.REGISTER:
            try:
                _, w, off = reg_info(insn.op_register(idx))
                if mn in (Mnemonic.SHL, Mnemonic.SAL, Mnemonic.SHR, Mnemonic.SAR) and idx == 1 and insn.op_register(idx) == Register.CL:
                    continue
                if off != 0 or w not in (32, 64):
                    return False
            except UnsupportedInstruction:
                return False
    return True


def extract_basic_block_windows(
    block_bytes: bytes,
    exit_live_regs: Iterable[str] | None = None,
    exit_live_flags: Iterable[str] = (),
    min_window_insns: int = 2,
) -> list[tuple[int, int, bytes, tuple[str, ...], tuple[str, ...]]]:
    """Find maximal straight-line pure-GPR windows inside a basic block with exact liveness.

    Returns list of `(start_idx, end_idx, window_bytes, live_out_regs, live_out_flags)`.
    """
    insns = list(Decoder(64, block_bytes))
    if not insns or any(i.is_invalid for i in insns):
        return []
    # Default conservative exit liveness: all caller/callee GPRs used in the block
    if exit_live_regs is None:
        used: set[str] = set()
        for i in insns:
            r, k = insn_reg_rw(i)
            used |= r | k
        exit_live_regs = used

    # Compute instruction byte offsets
    offsets: list[int] = []
    pos = 0
    for insn in insns:
        offsets.append(pos)
        pos += insn.len
    offsets.append(pos)

    liveness = compute_liveness(insns, exit_live_regs, exit_live_flags)
    windows: list[tuple[int, int, bytes, tuple[str, ...], tuple[str, ...]]] = []

    i = 0
    n = len(insns)
    while i < n:
        if not is_pure_gpr_insn(insns[i]):
            i += 1
            continue
        j = i
        while j < n and is_pure_gpr_insn(insns[j]):
            # Split after a TEST/CMP since it is a natural flag-producing tail
            if insns[j].mnemonic in (Mnemonic.TEST, Mnemonic.CMP):
                j += 1
                break
            j += 1
        if j - i >= min_window_insns:
            w_bytes = block_bytes[offsets[i] : offsets[j]]
            lr, lf = liveness[j - 1]
            # Restrict live_out_regs to registers touched by the window (other regs are untouched!)
            touched: set[str] = set()
            for k_idx in range(i, j):
                rr, kk = insn_reg_rw(insns[k_idx])
                touched |= rr | kk
            win_live_regs = tuple(sorted(lr & touched))
            windows.append((i, j, w_bytes, win_live_regs, tuple(sorted(lf))))
        i = j
    return windows
