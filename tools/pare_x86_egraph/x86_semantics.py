"""Exact SMT bitvector semantics for x86-64 GPR/bitmanip/address/flag instructions.

Grounded against Anthropic's formal x86-model (`x86_model_oracle.py`) and paired
with Pare's Bitwuzla+Z3 dual-solver UNSAT verifier (`tools/pare_tv/solver.py`).

Key architectural subtleties explicitly modeled:
- 8-bit low/high, 16-bit (upper-bit preserving), 32-bit (upper-32 zero-extending),
  and 64-bit register reads/writes.
- Per-flag tri-state definedness: undefined flags (e.g. AF on logic/shifts,
  OF on shift count > 1, PF/AF on BMI1/BMI2, SF on BEXTR, ZF/SF/PF/AF on IMUL)
  are represented as fresh unconstrained symbolic Booleans so no rewrite can ever
  depend on undefined flag values.
- Shift-by-0 (after width-dependent masking: 0x1f for 8/16/32-bit, 0x3f for 64-bit)
  preserving all RFLAGS.
- BZHI 8-bit index (index & 0xff) saturating at operand width (32 or 64) with CF=(k>=w).
- CMOVcc 32-bit zero-extending upper 32 bits even when the condition is false.
- Optional BugConfig fault-injection hooks for adversarial conformance testing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Iterable

import iced_x86 as iced
from iced_x86 import Code, Decoder, Mnemonic, OpKind, Register
import z3

_TOOLS_DIR = str(Path(__file__).resolve().parents[1])
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from pare_tv import solver as pare_solver  # noqa: E402


GPR64_NAMES: tuple[str, ...] = (
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)

FLAG_NAMES: tuple[str, ...] = ("cf", "pf", "af", "zf", "sf", "of")

# Map iced_x86 Register -> (canon_gpr64_name, bit_width, bit_offset)
_REG_INFO: dict[int, tuple[str, int, int]] = {}


def _init_reg_table() -> None:
    specs = [
        ("rax", Register.RAX, Register.EAX, Register.AX, Register.AL, Register.AH),
        ("rcx", Register.RCX, Register.ECX, Register.CX, Register.CL, Register.CH),
        ("rdx", Register.RDX, Register.EDX, Register.DX, Register.DL, Register.DH),
        ("rbx", Register.RBX, Register.EBX, Register.BX, Register.BL, Register.BH),
        ("rsp", Register.RSP, Register.ESP, Register.SP, Register.SPL, None),
        ("rbp", Register.RBP, Register.EBP, Register.BP, Register.BPL, None),
        ("rsi", Register.RSI, Register.ESI, Register.SI, Register.SIL, None),
        ("rdi", Register.RDI, Register.EDI, Register.DI, Register.DIL, None),
        ("r8", Register.R8, Register.R8D, Register.R8W, Register.R8L, None),
        ("r9", Register.R9, Register.R9D, Register.R9W, Register.R9L, None),
        ("r10", Register.R10, Register.R10D, Register.R10W, Register.R10L, None),
        ("r11", Register.R11, Register.R11D, Register.R11W, Register.R11L, None),
        ("r12", Register.R12, Register.R12D, Register.R12W, Register.R12L, None),
        ("r13", Register.R13, Register.R13D, Register.R13W, Register.R13L, None),
        ("r14", Register.R14, Register.R14D, Register.R14W, Register.R14L, None),
        ("r15", Register.R15, Register.R15D, Register.R15W, Register.R15L, None),
    ]
    for canon, r64, r32, r16, r8l, r8h in specs:
        _REG_INFO[r64] = (canon, 64, 0)
        _REG_INFO[r32] = (canon, 32, 0)
        _REG_INFO[r16] = (canon, 16, 0)
        _REG_INFO[r8l] = (canon, 8, 0)
        if r8h is not None:
            _REG_INFO[r8h] = (canon, 8, 8)


_init_reg_table()

CANON_TO_ICED64: dict[str, int] = {
    name: getattr(Register, name.upper()) for name in GPR64_NAMES
}
CANON_TO_ICED32: dict[str, int] = {
    "rax": Register.EAX, "rcx": Register.ECX, "rdx": Register.EDX, "rbx": Register.EBX,
    "rsp": Register.ESP, "rbp": Register.EBP, "rsi": Register.ESI, "rdi": Register.EDI,
    "r8": Register.R8D, "r9": Register.R9D, "r10": Register.R10D, "r11": Register.R11D,
    "r12": Register.R12D, "r13": Register.R13D, "r14": Register.R14D, "r15": Register.R15D,
}
CANON_TO_ICED16: dict[str, int] = {
    "rax": Register.AX, "rcx": Register.CX, "rdx": Register.DX, "rbx": Register.BX,
    "rsp": Register.SP, "rbp": Register.BP, "rsi": Register.SI, "rdi": Register.DI,
    "r8": Register.R8W, "r9": Register.R9W, "r10": Register.R10W, "r11": Register.R11W,
    "r12": Register.R12W, "r13": Register.R13W, "r14": Register.R14W, "r15": Register.R15W,
}
CANON_TO_ICED8: dict[str, int] = {
    "rax": Register.AL, "rcx": Register.CL, "rdx": Register.DL, "rbx": Register.BL,
    "rsp": Register.SPL, "rbp": Register.BPL, "rsi": Register.SIL, "rdi": Register.DIL,
    "r8": Register.R8L, "r9": Register.R9L, "r10": Register.R10L, "r11": Register.R11L,
    "r12": Register.R12L, "r13": Register.R13L, "r14": Register.R14L, "r15": Register.R15L,
}


def reg_info(reg: int) -> tuple[str, int, int]:
    """Return (canonical_gpr64_name, width_bits, bit_offset) for an iced Register."""
    if reg not in _REG_INFO:
        raise UnsupportedInstruction(f"unsupported register: {reg}")
    return _REG_INFO[reg]


class UnsupportedInstruction(Exception):
    """Raised when an instruction or operand kind is outside the modeled GPR subset."""


@dataclass(frozen=True)
class BugConfig:
    """Deliberate fault-injection toggles for adversarial conformance testing."""
    skip_shift0_flag_preserve: bool = False  # Bug 1: clobber flags when shift count == 0
    wrong_shl_of_gt1: bool = False           # Bug 2: claim SHL OF is defined & msb^cf for count > 1
    skip_32bit_zext: bool = False            # Bug 3: preserve upper 32 bits on 32-bit write
    wrong_bzhi_mask6: bool = False           # Bug 4: mask BZHI index to 6 bits instead of 8 bits
    wrong_inc_clears_cf: bool = False        # Bug 5: INC/DEC clears CF instead of preserving it
    wrong_cmov32_no_zext: bool = False       # Bug 6: CMOVcc 32-bit skips upper-32 zero-ext when untaken
    wrong_bextr_defined_sf: bool = False     # Bug 7: claim BEXTR defines SF=msb(res) instead of undef


@dataclass
class SymState:
    regs: dict[str, z3.BitVecRef]
    flags: dict[str, z3.BoolRef]
    flag_defined: dict[str, z3.BoolRef]
    tag: str = "s"
    _undef_counter: int = 0

    def clone(self, tag: str | None = None) -> "SymState":
        return SymState(
            regs=dict(self.regs),
            flags=dict(self.flags),
            flag_defined=dict(self.flag_defined),
            tag=tag if tag is not None else self.tag,
            _undef_counter=self._undef_counter,
        )

    def fresh_undef_flag(self, name: str) -> z3.BoolRef:
        self._undef_counter += 1
        return z3.Bool(f"__undef_{self.tag}_{name}_{self._undef_counter}")

    @classmethod
    def symbolic(cls, prefix: str = "in", tag: str = "s") -> "SymState":
        regs = {r: z3.BitVec(f"{prefix}_{r}", 64) for r in GPR64_NAMES}
        flags = {f: z3.Bool(f"{prefix}_{f}") for f in FLAG_NAMES}
        flag_defined = {f: z3.BoolVal(True) for f in FLAG_NAMES}
        return cls(regs=regs, flags=flags, flag_defined=flag_defined, tag=tag)

    @classmethod
    def concrete(
        cls,
        reg_vals: dict[str, int] | None = None,
        flag_vals: dict[str, bool] | None = None,
        tag: str = "c",
    ) -> "SymState":
        reg_vals = reg_vals or {}
        flag_vals = flag_vals or {}
        regs = {r: z3.BitVecVal(reg_vals.get(r, 0) & ((1 << 64) - 1), 64) for r in GPR64_NAMES}
        flags = {f: z3.BoolVal(bool(flag_vals.get(f, False))) for f in FLAG_NAMES}
        flag_defined = {f: z3.BoolVal(True) for f in FLAG_NAMES}
        return cls(regs=regs, flags=flags, flag_defined=flag_defined, tag=tag)


def _msb(v: z3.BitVecRef) -> z3.BoolRef:
    w = v.size()
    return z3.Extract(w - 1, w - 1, v) == z3.BitVecVal(1, 1)


def _bit(v: z3.BitVecRef, idx: int) -> z3.BoolRef:
    return z3.Extract(idx, idx, v) == z3.BitVecVal(1, 1)


def _parity(v: z3.BitVecRef) -> z3.BoolRef:
    lo8 = z3.Extract(7, 0, v) if v.size() > 8 else v
    p = z3.Extract(0, 0, lo8)
    for i in range(1, 8):
        p = p ^ z3.Extract(i, i, lo8)
    return p == z3.BitVecVal(0, 1)


def _eval_cond(cond: str, flags: dict[str, z3.BoolRef]) -> z3.BoolRef:
    cf, pf, zf, sf, of = flags["cf"], flags["pf"], flags["zf"], flags["sf"], flags["of"]
    table = {
        "o": of,
        "no": z3.Not(of),
        "b": cf,
        "ae": z3.Not(cf),
        "e": zf,
        "ne": z3.Not(zf),
        "be": z3.Or(cf, zf),
        "a": z3.And(z3.Not(cf), z3.Not(zf)),
        "s": sf,
        "ns": z3.Not(sf),
        "p": pf,
        "np": z3.Not(pf),
        "l": sf != of,
        "ge": sf == of,
        "le": z3.Or(zf, sf != of),
        "g": z3.And(z3.Not(zf), sf == of),
    }
    if cond not in table:
        raise UnsupportedInstruction(f"unsupported condition: {cond}")
    return table[cond]


_CMOV_COND: dict[int, str] = {
    Mnemonic.CMOVO: "o", Mnemonic.CMOVNO: "no", Mnemonic.CMOVB: "b", Mnemonic.CMOVAE: "ae",
    Mnemonic.CMOVE: "e", Mnemonic.CMOVNE: "ne", Mnemonic.CMOVBE: "be", Mnemonic.CMOVA: "a",
    Mnemonic.CMOVS: "s", Mnemonic.CMOVNS: "ns", Mnemonic.CMOVP: "p", Mnemonic.CMOVNP: "np",
    Mnemonic.CMOVL: "l", Mnemonic.CMOVGE: "ge", Mnemonic.CMOVLE: "le", Mnemonic.CMOVG: "g",
}

_SET_COND: dict[int, str] = {
    Mnemonic.SETO: "o", Mnemonic.SETNO: "no", Mnemonic.SETB: "b", Mnemonic.SETAE: "ae",
    Mnemonic.SETE: "e", Mnemonic.SETNE: "ne", Mnemonic.SETBE: "be", Mnemonic.SETA: "a",
    Mnemonic.SETS: "s", Mnemonic.SETNS: "ns", Mnemonic.SETP: "p", Mnemonic.SETNP: "np",
    Mnemonic.SETL: "l", Mnemonic.SETGE: "ge", Mnemonic.SETLE: "le", Mnemonic.SETG: "g",
}


class X86Semantics:
    """Symbolic & concrete bitvector interpreter for x86-64 GPR instructions."""

    def __init__(self, bugs: BugConfig | None = None):
        self.bugs = bugs or BugConfig()

    def read_reg(self, st: SymState, reg: int) -> z3.BitVecRef:
        canon, w, off = reg_info(reg)
        full = st.regs[canon]
        if w == 64:
            return full
        return z3.Extract(off + w - 1, off, full)

    def write_reg(self, st: SymState, reg: int, val: z3.BitVecRef) -> None:
        canon, w, off = reg_info(reg)
        assert val.size() == w, f"width mismatch {val.size()} != {w}"
        old = st.regs[canon]
        if w == 64:
            st.regs[canon] = val
        elif w == 32:
            if self.bugs.skip_32bit_zext:
                st.regs[canon] = z3.Concat(z3.Extract(63, 32, old), val)
            else:
                st.regs[canon] = z3.ZeroExt(32, val)
        elif w == 16:
            st.regs[canon] = z3.Concat(z3.Extract(63, 16, old), val)
        elif w == 8 and off == 0:
            st.regs[canon] = z3.Concat(z3.Extract(63, 8, old), val)
        elif w == 8 and off == 8:
            st.regs[canon] = z3.Concat(z3.Extract(63, 16, old), val, z3.Extract(7, 0, old))
        else:
            raise UnsupportedInstruction(f"bad reg slice {reg}")

    def _read_op(self, st: SymState, insn: iced.Instruction, idx: int, width: int) -> z3.BitVecRef:
        kind = insn.op_kind(idx)
        if kind == OpKind.REGISTER:
            return self.read_reg(st, insn.op_register(idx))
        if kind in (
            OpKind.IMMEDIATE8, OpKind.IMMEDIATE16, OpKind.IMMEDIATE32, OpKind.IMMEDIATE64,
            OpKind.IMMEDIATE8TO16, OpKind.IMMEDIATE8TO32, OpKind.IMMEDIATE8TO64,
            OpKind.IMMEDIATE32TO64,
        ):
            imm = insn.immediate(idx) & ((1 << width) - 1)
            return z3.BitVecVal(imm, width)
        raise UnsupportedInstruction(f"unsupported operand kind {kind} in {insn}")

    def _op_width(self, insn: iced.Instruction, idx: int) -> int:
        kind = insn.op_kind(idx)
        if kind == OpKind.REGISTER:
            return reg_info(insn.op_register(idx))[1]
        raise UnsupportedInstruction(f"cannot determine width from operand {idx} of {insn}")

    def _set_flag(self, st: SymState, name: str, val: z3.BoolRef, defined: z3.BoolRef | None = None) -> None:
        st.flags[name] = val
        st.flag_defined[name] = z3.BoolVal(True) if defined is None else defined

    def _undef_flag(self, st: SymState, name: str) -> None:
        st.flags[name] = st.fresh_undef_flag(name)
        st.flag_defined[name] = z3.BoolVal(False)

    def _set_result_szp(self, st: SymState, res: z3.BitVecRef) -> None:
        self._set_flag(st, "zf", res == z3.BitVecVal(0, res.size()))
        self._set_flag(st, "sf", _msb(res))
        self._set_flag(st, "pf", _parity(res))

    def _set_add_flags(
        self, st: SymState, a: z3.BitVecRef, b: z3.BitVecRef, c_in: z3.BitVecRef | None,
        res: z3.BitVecRef, keep_cf: bool = False,
    ) -> None:
        w = res.size()
        ext_a = z3.ZeroExt(1, a)
        ext_b = z3.ZeroExt(1, b)
        full = ext_a + ext_b + (z3.ZeroExt(w, c_in) if c_in is not None else z3.BitVecVal(0, w + 1))
        cf = z3.Extract(w, w, full) == z3.BitVecVal(1, 1)
        of = _msb((a ^ res) & (b ^ res))
        af = ((a ^ b ^ res) & z3.BitVecVal(0x10, w)) != z3.BitVecVal(0, w)
        if not keep_cf:
            self._set_flag(st, "cf", cf)
        self._set_flag(st, "of", of)
        self._set_flag(st, "af", af)
        self._set_result_szp(st, res)

    def _set_sub_flags(
        self, st: SymState, a: z3.BitVecRef, b: z3.BitVecRef, c_in: z3.BitVecRef | None,
        res: z3.BitVecRef, keep_cf: bool = False,
    ) -> None:
        w = res.size()
        ext_a = z3.ZeroExt(1, a)
        ext_b = z3.ZeroExt(1, b)
        full = ext_a - ext_b - (z3.ZeroExt(w, c_in) if c_in is not None else z3.BitVecVal(0, w + 1))
        cf = z3.Extract(w, w, full) == z3.BitVecVal(1, 1)
        of = _msb((a ^ b) & (a ^ res))
        af = ((a ^ b ^ res) & z3.BitVecVal(0x10, w)) != z3.BitVecVal(0, w)
        if not keep_cf:
            self._set_flag(st, "cf", cf)
        self._set_flag(st, "of", of)
        self._set_flag(st, "af", af)
        self._set_result_szp(st, res)

    def _set_logic_flags(self, st: SymState, res: z3.BitVecRef) -> None:
        self._set_flag(st, "cf", z3.BoolVal(False))
        self._set_flag(st, "of", z3.BoolVal(False))
        self._undef_flag(st, "af")
        self._set_result_szp(st, res)

    def _effective_address(self, st: SymState, insn: iced.Instruction) -> z3.BitVecRef:
        addr = z3.BitVecVal(insn.memory_displacement & ((1 << 64) - 1), 64)
        base = insn.memory_base
        if base != Register.NONE:
            bval = self.read_reg(st, base)
            if bval.size() == 32:
                bval = z3.ZeroExt(32, bval)
            addr = addr + bval
        idx = insn.memory_index
        if idx != Register.NONE:
            ival = self.read_reg(st, idx)
            if ival.size() == 32:
                ival = z3.ZeroExt(32, ival)
            scale = insn.memory_index_scale
            if scale > 1:
                ival = ival * z3.BitVecVal(scale, 64)
            addr = addr + ival
        return addr

    def _shift_step(self, st: SymState, insn: iced.Instruction, kind: str) -> None:
        w = self._op_width(insn, 0)
        a = self.read_reg(st, insn.op0_register)
        mask = 0x3F if w == 64 else 0x1F
        if insn.op1_kind == OpKind.REGISTER:
            raw_cnt = self.read_reg(st, insn.op1_register)  # CL (8-bit)
            k8 = raw_cnt & z3.BitVecVal(mask, 8)
        else:
            k8 = z3.BitVecVal(insn.immediate(1) & mask, 8)

        k_w = z3.ZeroExt(w - 8, k8) if w > 8 else k8
        k_is_0 = k8 == z3.BitVecVal(0, 8)
        k_is_1 = k8 == z3.BitVecVal(1, 8)
        k_lt_w = z3.ULT(k8, z3.BitVecVal(w, 8))
        k_le_w = z3.ULE(k8, z3.BitVecVal(w, 8))

        if kind == "shl":
            res = z3.If(k_lt_w, a << k_w, z3.BitVecVal(0, w))
            # CF = bit(a, w - k) for 1 <= k <= w
            shift_for_cf = z3.BitVecVal(w, w) - k_w
            cf_raw = z3.Extract(0, 0, z3.LShR(a, shift_for_cf)) == z3.BitVecVal(1, 1)
            cf_new = z3.If(k_le_w, cf_raw, st.fresh_undef_flag("shl_cf"))
            cf_def = k_le_w
            of_1 = _msb(res) != cf_raw
            if self.bugs.wrong_shl_of_gt1:
                of_new = of_1
                of_def = z3.BoolVal(True)
            else:
                of_new = z3.If(k_is_1, of_1, st.fresh_undef_flag("shl_of"))
                of_def = k_is_1
        elif kind == "shr":
            res = z3.If(k_lt_w, z3.LShR(a, k_w), z3.BitVecVal(0, w))
            cf_raw = z3.Extract(0, 0, z3.LShR(a, k_w - z3.BitVecVal(1, w))) == z3.BitVecVal(1, 1)
            cf_new = z3.If(k_le_w, cf_raw, st.fresh_undef_flag("shr_cf"))
            cf_def = k_le_w
            of_new = z3.If(k_is_1, _msb(a), st.fresh_undef_flag("shr_of"))
            of_def = k_is_1
        elif kind == "sar":
            sign_fill = z3.If(_msb(a), z3.BitVecVal((1 << w) - 1, w), z3.BitVecVal(0, w))
            res = z3.If(k_lt_w, a >> k_w, sign_fill)
            idx = z3.If(z3.ULT(k_w - z3.BitVecVal(1, w), z3.BitVecVal(w - 1, w)),
                        k_w - z3.BitVecVal(1, w), z3.BitVecVal(w - 1, w))
            cf_new = z3.Extract(0, 0, z3.LShR(a, idx)) == z3.BitVecVal(1, 1)
            cf_def = z3.BoolVal(True)
            of_new = z3.If(k_is_1, z3.BoolVal(False), st.fresh_undef_flag("sar_of"))
            of_def = k_is_1
        elif kind in ("rol", "ror"):
            # Rotate count modulo width
            r8 = z3.URem(k8, z3.BitVecVal(w, 8))
            r_w = z3.ZeroExt(w - 8, r8) if w > 8 else r8
            inv_w = z3.BitVecVal(w, w) - r_w
            if kind == "rol":
                res = z3.If(r8 == z3.BitVecVal(0, 8), a, (a << r_w) | z3.LShR(a, inv_w))
                cf_new = _bit(res, 0)
                of_1 = _msb(res) != cf_new
            else:
                res = z3.If(r8 == z3.BitVecVal(0, 8), a, z3.LShR(a, r_w) | (a << inv_w))
                cf_new = _msb(res)
                of_1 = _bit(res, w - 1) != _bit(res, w - 2)
            self.write_reg(st, insn.op0_register, res)
            of_new = z3.If(k_is_1, of_1, st.fresh_undef_flag(f"{kind}_of"))
            if self.bugs.skip_shift0_flag_preserve:
                self._set_flag(st, "cf", cf_new)
                self._set_flag(st, "of", of_new, defined=k_is_1)
            else:
                self._set_flag(st, "cf", z3.If(k_is_0, st.flags["cf"], cf_new),
                               defined=z3.If(k_is_0, st.flag_defined["cf"], z3.BoolVal(True)))
                self._set_flag(st, "of", z3.If(k_is_0, st.flags["of"], of_new),
                               defined=z3.If(k_is_0, st.flag_defined["of"], k_is_1))
            return
        else:
            raise UnsupportedInstruction(f"unknown shift {kind}")

        self.write_reg(st, insn.op0_register, res)
        af_undef = st.fresh_undef_flag(f"{kind}_af")
        if self.bugs.skip_shift0_flag_preserve:
            self._set_flag(st, "cf", cf_new, defined=cf_def)
            self._set_flag(st, "of", of_new, defined=of_def)
            self._set_flag(st, "af", af_undef, defined=z3.BoolVal(False))
            self._set_result_szp(st, res)
        else:
            self._set_flag(st, "cf", z3.If(k_is_0, st.flags["cf"], cf_new),
                           defined=z3.If(k_is_0, st.flag_defined["cf"], cf_def))
            self._set_flag(st, "of", z3.If(k_is_0, st.flags["of"], of_new),
                           defined=z3.If(k_is_0, st.flag_defined["of"], of_def))
            self._set_flag(st, "af", z3.If(k_is_0, st.flags["af"], af_undef),
                           defined=z3.If(k_is_0, st.flag_defined["af"], z3.BoolVal(False)))
            self._set_flag(st, "zf", z3.If(k_is_0, st.flags["zf"], res == z3.BitVecVal(0, w)),
                           defined=z3.If(k_is_0, st.flag_defined["zf"], z3.BoolVal(True)))
            self._set_flag(st, "sf", z3.If(k_is_0, st.flags["sf"], _msb(res)),
                           defined=z3.If(k_is_0, st.flag_defined["sf"], z3.BoolVal(True)))
            self._set_flag(st, "pf", z3.If(k_is_0, st.flags["pf"], _parity(res)),
                           defined=z3.If(k_is_0, st.flag_defined["pf"], z3.BoolVal(True)))

    def step(self, st: SymState, insn: iced.Instruction) -> None:
        """Symbolically execute one decoded x86-64 instruction, mutating `st`."""
        mn = insn.mnemonic

        if mn == Mnemonic.NOP:
            return

        if mn == Mnemonic.MOV:
            w = self._op_width(insn, 0)
            val = self._read_op(st, insn, 1, w)
            self.write_reg(st, insn.op0_register, val)
            return

        if mn == Mnemonic.MOVZX:
            dst_w = self._op_width(insn, 0)
            src_w = self._op_width(insn, 1)
            val = self.read_reg(st, insn.op1_register)
            self.write_reg(st, insn.op0_register, z3.ZeroExt(dst_w - src_w, val))
            return

        if mn in (Mnemonic.MOVSX, Mnemonic.MOVSXD):
            dst_w = self._op_width(insn, 0)
            src_w = self._op_width(insn, 1)
            val = self.read_reg(st, insn.op1_register)
            if dst_w > src_w:
                val = z3.SignExt(dst_w - src_w, val)
            elif dst_w < src_w:
                val = z3.Extract(dst_w - 1, 0, val)
            self.write_reg(st, insn.op0_register, val)
            return

        if mn == Mnemonic.LEA:
            dst_w = self._op_width(insn, 0)
            ea = self._effective_address(st, insn)
            val = ea if dst_w == 64 else z3.Extract(dst_w - 1, 0, ea)
            self.write_reg(st, insn.op0_register, val)
            return

        if mn == Mnemonic.ADD:
            w = self._op_width(insn, 0)
            a = self.read_reg(st, insn.op0_register)
            b = self._read_op(st, insn, 1, w)
            res = a + b
            self.write_reg(st, insn.op0_register, res)
            self._set_add_flags(st, a, b, None, res)
            return

        if mn == Mnemonic.ADC:
            w = self._op_width(insn, 0)
            a = self.read_reg(st, insn.op0_register)
            b = self._read_op(st, insn, 1, w)
            c_bit = z3.If(st.flags["cf"], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            res = a + b + z3.ZeroExt(w - 1, c_bit)
            self.write_reg(st, insn.op0_register, res)
            self._set_add_flags(st, a, b, c_bit, res)
            return

        if mn == Mnemonic.SUB:
            w = self._op_width(insn, 0)
            a = self.read_reg(st, insn.op0_register)
            b = self._read_op(st, insn, 1, w)
            res = a - b
            self.write_reg(st, insn.op0_register, res)
            self._set_sub_flags(st, a, b, None, res)
            return

        if mn == Mnemonic.SBB:
            w = self._op_width(insn, 0)
            a = self.read_reg(st, insn.op0_register)
            b = self._read_op(st, insn, 1, w)
            c_bit = z3.If(st.flags["cf"], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            res = a - b - z3.ZeroExt(w - 1, c_bit)
            self.write_reg(st, insn.op0_register, res)
            self._set_sub_flags(st, a, b, c_bit, res)
            return

        if mn == Mnemonic.CMP:
            w = self._op_width(insn, 0)
            a = self.read_reg(st, insn.op0_register)
            b = self._read_op(st, insn, 1, w)
            self._set_sub_flags(st, a, b, None, a - b)
            return

        if mn == Mnemonic.INC:
            w = self._op_width(insn, 0)
            a = self.read_reg(st, insn.op0_register)
            one = z3.BitVecVal(1, w)
            res = a + one
            self.write_reg(st, insn.op0_register, res)
            if self.bugs.wrong_inc_clears_cf:
                self._set_add_flags(st, a, one, None, res, keep_cf=True)
                self._set_flag(st, "cf", z3.BoolVal(False))
            else:
                self._set_add_flags(st, a, one, None, res, keep_cf=True)
            return

        if mn == Mnemonic.DEC:
            w = self._op_width(insn, 0)
            a = self.read_reg(st, insn.op0_register)
            one = z3.BitVecVal(1, w)
            res = a - one
            self.write_reg(st, insn.op0_register, res)
            if self.bugs.wrong_inc_clears_cf:
                self._set_sub_flags(st, a, one, None, res, keep_cf=True)
                self._set_flag(st, "cf", z3.BoolVal(False))
            else:
                self._set_sub_flags(st, a, one, None, res, keep_cf=True)
            return

        if mn == Mnemonic.NEG:
            w = self._op_width(insn, 0)
            a = self.read_reg(st, insn.op0_register)
            zero = z3.BitVecVal(0, w)
            res = zero - a
            self.write_reg(st, insn.op0_register, res)
            self._set_sub_flags(st, zero, a, None, res)
            return

        if mn == Mnemonic.NOT:
            a = self.read_reg(st, insn.op0_register)
            self.write_reg(st, insn.op0_register, ~a)
            return

        if mn in (Mnemonic.AND, Mnemonic.OR, Mnemonic.XOR):
            w = self._op_width(insn, 0)
            a = self.read_reg(st, insn.op0_register)
            b = self._read_op(st, insn, 1, w)
            res = (a & b) if mn == Mnemonic.AND else ((a | b) if mn == Mnemonic.OR else (a ^ b))
            self.write_reg(st, insn.op0_register, res)
            self._set_logic_flags(st, res)
            return

        if mn == Mnemonic.TEST:
            w = self._op_width(insn, 0)
            a = self.read_reg(st, insn.op0_register)
            b = self._read_op(st, insn, 1, w)
            self._set_logic_flags(st, a & b)
            return

        if mn == Mnemonic.IMUL:
            if insn.op_count == 2:
                w = self._op_width(insn, 0)
                a = self.read_reg(st, insn.op0_register)
                b = self._read_op(st, insn, 1, w)
            elif insn.op_count == 3:
                w = self._op_width(insn, 0)
                a = self.read_reg(st, insn.op1_register)
                b = self._read_op(st, insn, 2, w)
            else:
                raise UnsupportedInstruction("1-operand IMUL not supported")
            prod = z3.SignExt(w, a) * z3.SignExt(w, b)
            res = z3.Extract(w - 1, 0, prod)
            ovf = z3.SignExt(w, res) != prod
            self.write_reg(st, insn.op0_register, res)
            self._set_flag(st, "cf", ovf)
            self._set_flag(st, "of", ovf)
            for fl in ("zf", "sf", "pf", "af"):
                self._undef_flag(st, fl)
            return

        if mn in (Mnemonic.SHL, Mnemonic.SAL):
            self._shift_step(st, insn, "shl")
            return
        if mn == Mnemonic.SHR:
            self._shift_step(st, insn, "shr")
            return
        if mn == Mnemonic.SAR:
            self._shift_step(st, insn, "sar")
            return
        if mn == Mnemonic.ROL:
            self._shift_step(st, insn, "rol")
            return
        if mn == Mnemonic.ROR:
            self._shift_step(st, insn, "ror")
            return

        # BMI2: SHLX, SHRX, SARX, RORX (flag-preserving!)
        if mn in (Mnemonic.SHLX, Mnemonic.SHRX, Mnemonic.SARX):
            w = self._op_width(insn, 0)
            src = self.read_reg(st, insn.op1_register)
            cnt_reg = self.read_reg(st, insn.op2_register)
            mask = 0x3F if w == 64 else 0x1F
            k = cnt_reg & z3.BitVecVal(mask, w)
            if mn == Mnemonic.SHLX:
                res = src << k
            elif mn == Mnemonic.SHRX:
                res = z3.LShR(src, k)
            else:
                res = src >> k
            self.write_reg(st, insn.op0_register, res)
            return

        if mn == Mnemonic.RORX:
            w = self._op_width(insn, 0)
            src = self.read_reg(st, insn.op1_register)
            k = insn.immediate(2) & (0x3F if w == 64 else 0x1F)
            if k == 0:
                res = src
            else:
                res = z3.LShR(src, z3.BitVecVal(k, w)) | (src << z3.BitVecVal(w - k, w))
            self.write_reg(st, insn.op0_register, res)
            return

        # BMI1: ANDN, BLSI, BLSR, BLSMSK, BEXTR, TZCNT
        if mn == Mnemonic.ANDN:
            w = self._op_width(insn, 0)
            a = self.read_reg(st, insn.op1_register)
            b = self.read_reg(st, insn.op2_register)
            res = (~a) & b
            self.write_reg(st, insn.op0_register, res)
            self._set_flag(st, "cf", z3.BoolVal(False))
            self._set_flag(st, "of", z3.BoolVal(False))
            self._set_flag(st, "zf", res == z3.BitVecVal(0, w))
            self._set_flag(st, "sf", _msb(res))
            self._undef_flag(st, "pf")
            self._undef_flag(st, "af")
            return

        if mn in (Mnemonic.BLSI, Mnemonic.BLSR, Mnemonic.BLSMSK):
            w = self._op_width(insn, 0)
            src = self.read_reg(st, insn.op1_register)
            zero = z3.BitVecVal(0, w)
            one = z3.BitVecVal(1, w)
            if mn == Mnemonic.BLSI:
                res = (zero - src) & src
                cf = src != zero
            elif mn == Mnemonic.BLSR:
                res = (src - one) & src
                cf = src == zero
            else:
                res = (src - one) ^ src
                cf = src == zero
            self.write_reg(st, insn.op0_register, res)
            self._set_flag(st, "cf", cf)
            self._set_flag(st, "of", z3.BoolVal(False))
            self._set_flag(st, "zf", res == zero)
            self._set_flag(st, "sf", _msb(res))
            self._undef_flag(st, "pf")
            self._undef_flag(st, "af")
            return

        if mn == Mnemonic.BZHI:
            w = self._op_width(insn, 0)
            src = self.read_reg(st, insn.op1_register)
            idx_reg = self.read_reg(st, insn.op2_register)
            if self.bugs.wrong_bzhi_mask6:
                k = idx_reg & z3.BitVecVal(0x3F if w == 64 else 0x1F, w)
            else:
                k = idx_reg & z3.BitVecVal(0xFF, w)
            sat = z3.UGE(k, z3.BitVecVal(w, w))
            mask = (z3.BitVecVal(1, w) << k) - z3.BitVecVal(1, w)
            res = z3.If(sat, src, src & mask)
            self.write_reg(st, insn.op0_register, res)
            self._set_flag(st, "cf", sat)
            self._set_flag(st, "of", z3.BoolVal(False))
            self._set_flag(st, "zf", res == z3.BitVecVal(0, w))
            self._set_flag(st, "sf", _msb(res))
            self._undef_flag(st, "pf")
            self._undef_flag(st, "af")
            return

        if mn == Mnemonic.BEXTR:
            w = self._op_width(insn, 0)
            src = self.read_reg(st, insn.op1_register)
            ctrl = self.read_reg(st, insn.op2_register)
            start = ctrl & z3.BitVecVal(0xFF, w)
            length = z3.LShR(ctrl, z3.BitVecVal(8, w)) & z3.BitVecVal(0xFF, w)
            shifted = z3.If(z3.UGE(start, z3.BitVecVal(w, w)), z3.BitVecVal(0, w), z3.LShR(src, start))
            mask = (z3.BitVecVal(1, w) << length) - z3.BitVecVal(1, w)
            res = z3.If(z3.UGE(length, z3.BitVecVal(w, w)), shifted, shifted & mask)
            self.write_reg(st, insn.op0_register, res)
            self._set_flag(st, "cf", z3.BoolVal(False))
            self._set_flag(st, "of", z3.BoolVal(False))
            self._set_flag(st, "zf", res == z3.BitVecVal(0, w))
            if self.bugs.wrong_bextr_defined_sf:
                self._set_flag(st, "sf", _msb(res))
            else:
                self._undef_flag(st, "sf")
            self._undef_flag(st, "pf")
            self._undef_flag(st, "af")
            return

        if mn == Mnemonic.BSWAP:
            w = self._op_width(insn, 0)
            a = self.read_reg(st, insn.op0_register)
            nbytes = w // 8
            parts = [z3.Extract(8 * i + 7, 8 * i, a) for i in range(nbytes)]
            self.write_reg(st, insn.op0_register, z3.Concat(*parts))
            return

        if mn in (Mnemonic.TZCNT, Mnemonic.LZCNT):
            w = self._op_width(insn, 0)
            src = self.read_reg(st, insn.op1_register)
            res = z3.BitVecVal(w, w)
            if mn == Mnemonic.TZCNT:
                for bit_i in range(w - 1, -1, -1):
                    res = z3.If(_bit(src, bit_i), z3.BitVecVal(bit_i, w), res)
            else:
                for bit_i in range(w):
                    res = z3.If(_bit(src, bit_i), z3.BitVecVal(w - 1 - bit_i, w), res)
            self.write_reg(st, insn.op0_register, res)
            self._set_flag(st, "cf", src == z3.BitVecVal(0, w))
            self._set_flag(st, "zf", res == z3.BitVecVal(0, w))
            for fl in ("sf", "of", "pf", "af"):
                self._undef_flag(st, fl)
            return

        if mn == Mnemonic.POPCNT:
            w = self._op_width(insn, 0)
            src = self.read_reg(st, insn.op1_register)
            res = z3.BitVecVal(0, w)
            for bit_i in range(w):
                res = res + z3.ZeroExt(w - 1, z3.Extract(bit_i, bit_i, src))
            self.write_reg(st, insn.op0_register, res)
            self._set_flag(st, "zf", src == z3.BitVecVal(0, w))
            for fl in ("cf", "of", "sf", "pf", "af"):
                self._set_flag(st, fl, z3.BoolVal(False))
            return

        if mn in _CMOV_COND:
            w = self._op_width(insn, 0)
            cond = _eval_cond(_CMOV_COND[mn], st.flags)
            old_dst = self.read_reg(st, insn.op0_register)
            src = self.read_reg(st, insn.op1_register)
            if w == 32 and self.bugs.wrong_cmov32_no_zext:
                canon, _, _ = reg_info(insn.op0_register)
                st.regs[canon] = z3.If(cond, z3.ZeroExt(32, src), st.regs[canon])
            else:
                self.write_reg(st, insn.op0_register, z3.If(cond, src, old_dst))
            return

        if mn in _SET_COND:
            cond = _eval_cond(_SET_COND[mn], st.flags)
            self.write_reg(st, insn.op0_register, z3.If(cond, z3.BitVecVal(1, 8), z3.BitVecVal(0, 8)))
            return

        if mn in (Mnemonic.ADCX, Mnemonic.ADOX):
            w = self._op_width(insn, 0)
            a = self.read_reg(st, insn.op0_register)
            b = self.read_reg(st, insn.op1_register)
            fl = "cf" if mn == Mnemonic.ADCX else "of"
            c_bit = z3.If(st.flags[fl], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            full = z3.ZeroExt(1, a) + z3.ZeroExt(1, b) + z3.ZeroExt(w, c_bit)
            self.write_reg(st, insn.op0_register, z3.Extract(w - 1, 0, full))
            self._set_flag(st, fl, z3.Extract(w, w, full) == z3.BitVecVal(1, 1))
            return

        raise UnsupportedInstruction(f"unmodeled instruction: {insn}")

    def run_bytes(self, st: SymState, code: bytes) -> list[iced.Instruction]:
        insns = list(Decoder(64, code))
        if not insns or any(i.is_invalid for i in insns):
            raise UnsupportedInstruction("invalid x86-64 machine bytes")
        for insn in insns:
            self.step(st, insn)
        return insns

    def eval_concrete(
        self,
        code: bytes,
        reg_vals: dict[str, int] | None = None,
        flag_vals: dict[str, bool] | None = None,
    ) -> tuple[dict[str, int], dict[str, bool | None]]:
        """Evaluate `code` concretely; undefined flags return None."""
        st = SymState.concrete(reg_vals=reg_vals, flag_vals=flag_vals, tag="eval")
        self.run_bytes(st, code)
        out_regs: dict[str, int] = {}
        for r in GPR64_NAMES:
            s = z3.simplify(st.regs[r])
            assert z3.is_bv_value(s), f"non-concrete reg {r}: {s}"
            out_regs[r] = s.as_long()
        out_flags: dict[str, bool | None] = {}
        for f in FLAG_NAMES:
            d = z3.simplify(st.flag_defined[f])
            assert z3.is_true(d) or z3.is_false(d), f"non-concrete flag_defined {f}: {d}"
            if z3.is_false(d):
                out_flags[f] = None
            else:
                v = z3.simplify(st.flags[f])
                assert z3.is_true(v) or z3.is_false(v), f"non-concrete flag {f}: {v}"
                out_flags[f] = z3.is_true(v)
        return out_regs, out_flags


@dataclass(frozen=True)
class EquivalenceResult:
    equivalent: bool
    solver: str
    ms: float
    reason: str
    counterexample: dict[str, int | bool] | None = None


def verify_rewrite_dual_smt(
    orig_bytes: bytes,
    opt_bytes: bytes,
    live_out_regs: Iterable[str],
    live_out_flags: Iterable[str] = (),
    timeout_ms: int = 4000,
    bugs: BugConfig | None = None,
    mode: str = "both",
) -> EquivalenceResult:
    """Prove exact bit-level equivalence of `orig_bytes` and `opt_bytes` via Bitwuzla+Z3 UNSAT.

    Checks that for ALL 64-bit input register files and ALL input RFLAGS:
    1. Every register in `live_out_regs` has the exact same 64-bit post-state.
    2. Every flag in `live_out_flags` is defined by `opt` whenever defined by `orig`,
       and has the exact same Boolean value (even under arbitrary undefined-flag choices).
    """
    sem = X86Semantics(bugs=bugs)
    init = SymState.symbolic(prefix="in", tag="init")
    st_orig = init.clone(tag="orig")
    st_opt = init.clone(tag="opt")

    t0 = time.perf_counter()
    try:
        sem.run_bytes(st_orig, orig_bytes)
        sem.run_bytes(st_opt, opt_bytes)
    except UnsupportedInstruction as exc:
        return EquivalenceResult(False, mode, (time.perf_counter() - t0) * 1000, f"unsupported:{exc}")

    live_regs = tuple(sorted(set(live_out_regs)))
    live_flags = tuple(sorted(set(live_out_flags)))
    if not live_regs and not live_flags:
        return EquivalenceResult(True, "trivial", 0.0, "empty_live_out")

    checks: list[tuple[z3.BoolRef, str]] = []
    for r in live_regs:
        if r not in st_orig.regs:
            return EquivalenceResult(False, mode, 0.0, f"unknown_reg:{r}")
        checks.append((st_orig.regs[r] == st_opt.regs[r], f"reg_mismatch:{r}"))

    for f in live_flags:
        if f not in st_orig.flags:
            return EquivalenceResult(False, mode, 0.0, f"unknown_flag:{f}")
        # If orig defines the flag, opt must define it and produce the identical value.
        cond_def = z3.Implies(st_orig.flag_defined[f], st_opt.flag_defined[f])
        cond_val = z3.Implies(st_orig.flag_defined[f], st_orig.flags[f] == st_opt.flags[f])
        checks.append((z3.And(cond_def, cond_val), f"flag_mismatch:{f}"))

    bad = z3.Or(*(z3.Not(c) for c, _ in checks))
    try:
        used, ms = pare_solver.solve(mode, bad, checks, timeout_ms)
        return EquivalenceResult(True, used, ms, "unsat")
    except Exception as exc:
        # Extract concrete counterexample via Z3 for diagnostic clarity
        cex: dict[str, int | bool] | None = None
        s = z3.SolverFor("QF_BV")
        s.set(timeout=min(timeout_ms, 1500))
        s.add(bad)
        if s.check() == z3.sat:
            m = s.model()
            cex = {}
            for r in GPR64_NAMES:
                val = m.eval(init.regs[r], model_completion=True)
                if z3.is_bv_value(val):
                    cex[r] = val.as_long()
            for f in FLAG_NAMES:
                val = m.eval(init.flags[f], model_completion=True)
                if z3.is_true(val) or z3.is_false(val):
                    cex[f] = z3.is_true(val)
        ms = (time.perf_counter() - t0) * 1000
        return EquivalenceResult(False, mode, ms, str(exc), counterexample=cex)
