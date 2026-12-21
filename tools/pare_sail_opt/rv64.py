"""Sail-RISC-V formal semantics and rewrite discovery for RV64IM + Zba/Zbb/Zbs.

Faithful QF_BV transcription of Sail-RISC-V semantics:
- 64-bit x0..x31 with ABI aliases (zero, ra, sp, t0..t6, s0..s11, a0..a7).
- Hardwired-zero x0 invariant: reads are always 0, writes are always discarded.
- 32-bit *w instructions SIGN-extend bit 31 across bits 63..32 (unlike x86/ARM64!).
- Exact shift-amount masking: 6 bits (rs2 & 63) for 64-bit ops, 5 bits
  (rs2 & 31) for 32-bit *w ops.
- Exact Zba (sh1add/sh2add/sh3add/add.uw/sh{1,2,3}add.uw/slli.uw/zext.w),
  Zbb (andn/orn/xnor/min/max/minu/maxu/rol/ror/rori/rolw/rorw/roriw/
       sext.b/sext.h/zext.h/clz/ctz/cpop/clzw/ctzw/cpopw/rev8/orc.b),
  and Zbs (bset/bseti/bclr/bclri/binv/binvi/bext/bexti) semantics and gating.
"""

from __future__ import annotations

import re
from typing import Sequence

import z3

from .spec import (
    ArchState,
    FormalISABackend,
    Instruction,
    RewriteCandidate,
    TargetConfig,
    UnsupportedInstruction,
)


RV64_REGS: tuple[str, ...] = tuple(f"x{i}" for i in range(32))

ABI_TO_CANON: dict[str, str] = {
    "zero": "x0",
    "ra": "x1",
    "sp": "x2",
    "gp": "x3",
    "tp": "x4",
    "t0": "x5",
    "t1": "x6",
    "t2": "x7",
    "s0": "x8",
    "fp": "x8",
    "s1": "x9",
    "a0": "x10",
    "a1": "x11",
    "a2": "x12",
    "a3": "x13",
    "a4": "x14",
    "a5": "x15",
    "a6": "x16",
    "a7": "x17",
    "s2": "x18",
    "s3": "x19",
    "s4": "x20",
    "s5": "x21",
    "s6": "x22",
    "s7": "x23",
    "s8": "x24",
    "s9": "x25",
    "s10": "x26",
    "s11": "x27",
    "t3": "x28",
    "t4": "x29",
    "t5": "x30",
    "t6": "x31",
}
for _i in range(32):
    ABI_TO_CANON[f"x{_i}"] = f"x{_i}"

CANON_TO_ABI: dict[str, str] = {
    "x0": "zero",
    "x1": "ra",
    "x2": "sp",
    "x3": "gp",
    "x4": "tp",
    "x5": "t0",
    "x6": "t1",
    "x7": "t2",
    "x8": "s0",
    "x9": "s1",
    "x10": "a0",
    "x11": "a1",
    "x12": "a2",
    "x13": "a3",
    "x14": "a4",
    "x15": "a5",
    "x16": "a6",
    "x17": "a7",
    "x18": "s2",
    "x19": "s3",
    "x20": "s4",
    "x21": "s5",
    "x22": "s6",
    "x23": "s7",
    "x24": "s8",
    "x25": "s9",
    "x26": "s10",
    "x27": "s11",
    "x28": "t3",
    "x29": "t4",
    "x30": "t5",
    "x31": "t6",
}

RV64_CALLEE_SAVED = frozenset(
    {"x1", "x2", "x8", "x9", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27"}
)
RV64_RETURN_REGS = frozenset({"x10", "x11"})
RV64_ARG_REGS = frozenset(f"x{i}" for i in range(10, 18))
RV64_CALLER_SAVED = frozenset(
    {"x1", "x5", "x6", "x7", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x28", "x29", "x30", "x31"}
)

_RV64_FEATURE_MAP: dict[str, frozenset[str]] = {
    # M extension
    "mul": frozenset({"m"}),
    "mulw": frozenset({"m"}),
    "mulh": frozenset({"m"}),
    "mulhu": frozenset({"m"}),
    "mulhsu": frozenset({"m"}),
    # Zba extension
    "sh1add": frozenset({"zba"}),
    "sh2add": frozenset({"zba"}),
    "sh3add": frozenset({"zba"}),
    "add.uw": frozenset({"zba"}),
    "sh1add.uw": frozenset({"zba"}),
    "sh2add.uw": frozenset({"zba"}),
    "sh3add.uw": frozenset({"zba"}),
    "slli.uw": frozenset({"zba"}),
    "zext.w": frozenset({"zba"}),
    # Zbb extension
    "andn": frozenset({"zbb"}),
    "orn": frozenset({"zbb"}),
    "xnor": frozenset({"zbb"}),
    "min": frozenset({"zbb"}),
    "max": frozenset({"zbb"}),
    "minu": frozenset({"zbb"}),
    "maxu": frozenset({"zbb"}),
    "rol": frozenset({"zbb"}),
    "ror": frozenset({"zbb"}),
    "rori": frozenset({"zbb"}),
    "rolw": frozenset({"zbb"}),
    "rorw": frozenset({"zbb"}),
    "roriw": frozenset({"zbb"}),
    "sext.b": frozenset({"zbb"}),
    "sext.h": frozenset({"zbb"}),
    "zext.h": frozenset({"zbb"}),
    "clz": frozenset({"zbb"}),
    "ctz": frozenset({"zbb"}),
    "cpop": frozenset({"zbb"}),
    "clzw": frozenset({"zbb"}),
    "ctzw": frozenset({"zbb"}),
    "cpopw": frozenset({"zbb"}),
    "rev8": frozenset({"zbb"}),
    "orc.b": frozenset({"zbb"}),
    # Zbs extension
    "bset": frozenset({"zbs"}),
    "bseti": frozenset({"zbs"}),
    "bclr": frozenset({"zbs"}),
    "bclri": frozenset({"zbs"}),
    "binv": frozenset({"zbs"}),
    "binvi": frozenset({"zbs"}),
    "bext": frozenset({"zbs"}),
    "bexti": frozenset({"zbs"}),
}

# Every instruction that is guaranteed to produce a sign-extended 32-bit value in bits 63..32
_W_SIGN_EXTENDING_OPS = frozenset(
    {
        "addw",
        "subw",
        "addiw",
        "mulw",
        "sllw",
        "srlw",
        "sraw",
        "slliw",
        "srliw",
        "sraiw",
        "negw",
        "sext.w",
        "rolw",
        "rorw",
        "roriw",
        "clzw",
        "ctzw",
        "cpopw",
    }
)

_MODELED_MNEMONICS = frozenset(
    {
        "nop",
        "mv",
        "li",
        "lui",
        "neg",
        "negw",
        "not",
        "sext.w",
        "add",
        "sub",
        "addi",
        "addw",
        "subw",
        "addiw",
        "and",
        "andi",
        "or",
        "ori",
        "xor",
        "xori",
        "sll",
        "srl",
        "sra",
        "slli",
        "srli",
        "srai",
        "sllw",
        "srlw",
        "sraw",
        "slliw",
        "srliw",
        "sraiw",
        "slt",
        "sltu",
        "slti",
        "sltiu",
        "seqz",
        "snez",
        "sltz",
        "sgtz",
        "mul",
        "mulw",
        "mulh",
        "mulhu",
        "mulhsu",
        # Zba
        "sh1add",
        "sh2add",
        "sh3add",
        "add.uw",
        "sh1add.uw",
        "sh2add.uw",
        "sh3add.uw",
        "slli.uw",
        "zext.w",
        # Zbb
        "andn",
        "orn",
        "xnor",
        "min",
        "max",
        "minu",
        "maxu",
        "rol",
        "ror",
        "rori",
        "rolw",
        "rorw",
        "roriw",
        "sext.b",
        "sext.h",
        "zext.h",
        "clz",
        "ctz",
        "cpop",
        "clzw",
        "ctzw",
        "cpopw",
        "rev8",
        "orc.b",
        # Zbs
        "bset",
        "bseti",
        "bclr",
        "bclri",
        "binv",
        "binvi",
        "bext",
        "bexti",
    }
)

_IMM_RE = re.compile(r"^(-?(?:0x[0-9a-fA-F]+|\d+))$")
_BRANCH_2OP = frozenset({"beqz", "bnez", "bltz", "bgez", "blez", "bgtz"})
_BRANCH_3OP = frozenset({"beq", "bne", "blt", "bge", "bltu", "bgeu", "bgt", "ble", "bgtu", "bleu"})
_MEM_LOADS = frozenset({"lb", "lh", "lw", "ld", "lbu", "lhu", "lwu"})
_MEM_STORES = frozenset({"sb", "sh", "sw", "sd"})


def parse_reg(tok: str) -> str:
    t = tok.strip().lower()
    if t not in ABI_TO_CANON:
        raise ValueError(f"Not a RISC-V integer register: {tok!r}")
    return ABI_TO_CANON[t]


def try_parse_reg(tok: str) -> str | None:
    return ABI_TO_CANON.get(tok.strip().lower())


def parse_imm(tok: str) -> int | None:
    m = _IMM_RE.match(tok.strip())
    if not m:
        return None
    return int(m.group(1), 0)


def fits_simm12(val: int) -> bool:
    return -2048 <= val <= 2047


def _extract_regs_conservative(ops: Sequence[str]) -> set[str]:
    found: set[str] = set()
    for op in ops:
        for tok in re.findall(r"\b[a-z][a-z0-9]*\b", op.lower()):
            c = ABI_TO_CANON.get(tok)
            if c is not None and c != "x0":
                found.add(c)
    return found


def _sext32(val32: z3.BitVecRef) -> z3.BitVecRef:
    return z3.SignExt(32, val32)


def _zext32(val64: z3.BitVecRef) -> z3.BitVecRef:
    return z3.ZeroExt(32, z3.Extract(31, 0, val64))


def _bv_rol(val: z3.BitVecRef, sh: z3.BitVecRef, width: int) -> z3.BitVecRef:
    mask = z3.BitVecVal(width - 1, width)
    amt = sh & mask
    w_bv = z3.BitVecVal(width, width)
    return z3.If(
        amt == z3.BitVecVal(0, width),
        val,
        (val << amt) | z3.LShR(val, w_bv - amt),
    )


def _bv_ror(val: z3.BitVecRef, sh: z3.BitVecRef, width: int) -> z3.BitVecRef:
    mask = z3.BitVecVal(width - 1, width)
    amt = sh & mask
    w_bv = z3.BitVecVal(width, width)
    return z3.If(
        amt == z3.BitVecVal(0, width),
        val,
        z3.LShR(val, amt) | (val << (w_bv - amt)),
    )


def _bv_clz(val: z3.BitVecRef, width: int) -> z3.BitVecRef:
    res = z3.BitVecVal(width, width)
    for i in range(width):
        res = z3.If(
            z3.Extract(i, i, val) == z3.BitVecVal(1, 1),
            z3.BitVecVal(width - 1 - i, width),
            res,
        )
    return res


def _bv_ctz(val: z3.BitVecRef, width: int) -> z3.BitVecRef:
    res = z3.BitVecVal(width, width)
    for i in range(width - 1, -1, -1):
        res = z3.If(
            z3.Extract(i, i, val) == z3.BitVecVal(1, 1),
            z3.BitVecVal(i, width),
            res,
        )
    return res


def _bv_cpop(val: z3.BitVecRef, width: int) -> z3.BitVecRef:
    acc = z3.ZeroExt(width - 1, z3.Extract(0, 0, val))
    for i in range(1, width):
        acc = acc + z3.ZeroExt(width - 1, z3.Extract(i, i, val))
    return acc


def _bv_rev8(val: z3.BitVecRef) -> z3.BitVecRef:
    return z3.Concat(*[z3.Extract(8 * i + 7, 8 * i, val) for i in range(8)])


def _bv_orc_b(val: z3.BitVecRef) -> z3.BitVecRef:
    out_bytes = []
    for i in range(7, -1, -1):
        b = z3.Extract(8 * i + 7, 8 * i, val)
        out_bytes.append(
            z3.If(b == z3.BitVecVal(0, 8), z3.BitVecVal(0, 8), z3.BitVecVal(0xFF, 8))
        )
    return z3.Concat(*out_bytes)


class RV64SailBackend(FormalISABackend):
    """Sail-RISC-V formal backend for RV64IM + Zba + Zbb + Zbs."""

    arch_name = "riscv64"
    comment_regex = r"#.*$"
    canonical_regs = RV64_REGS
    flag_names = ()
    callee_saved_regs = RV64_CALLEE_SAVED
    return_regs = RV64_RETURN_REGS
    arg_regs = RV64_ARG_REGS
    caller_saved_regs = RV64_CALLER_SAVED
    zero_reg = "x0"

    def default_config(self) -> TargetConfig:
        return TargetConfig(
            triple="riscv64-unknown-linux-gnu",
            cpu="generic-rv64",
            features=frozenset({"m", "a", "f", "d", "c", "zba", "zbb", "zbs"}),
        )

    def fresh_state(self, prefix: str = "s0") -> ArchState:
        regs: dict[str, z3.BitVecRef] = {"x0": z3.BitVecVal(0, 64)}
        for r in self.canonical_regs:
            if r != "x0":
                regs[r] = z3.BitVec(f"{prefix}_{r}", 64)
        return ArchState(regs=regs, flags={})

    def _read_reg(self, state: ArchState, canon: str) -> z3.BitVecRef:
        # Sail-RISC-V invariant: X(0) always reads as 0.
        if canon == "x0":
            return z3.BitVecVal(0, 64)
        return state.get_reg(canon)

    def _write_reg(self, state: ArchState, canon: str, val: z3.BitVecRef) -> None:
        # Sail-RISC-V invariant: writes to X(0) are discarded!
        if canon == "x0":
            return
        state.set_reg(canon, val)

    def parse_instruction(self, line: str) -> Instruction:
        clean = re.sub(self.comment_regex, "", line).strip()
        parts = clean.split(None, 1)
        mnem = parts[0].lower() if parts else ""
        ops = (
            tuple(a.strip() for a in parts[1].split(",") if a.strip())
            if len(parts) > 1
            else ()
        )
        req_feats = _RV64_FEATURE_MAP.get(mnem, frozenset())

        if mnem == "ret":
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads=frozenset({"x1"}),
                is_return=True,
                is_branch=True,
                is_barrier=True,
            )
        if mnem in ("call", "tail"):
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads=self.arg_regs,
                writes=self.caller_saved_regs,
                is_call=True,
                is_branch=(mnem == "tail"),
                is_barrier=True,
                has_side_effect=True,
            )
        if mnem in ("j", "jr"):
            reads = _extract_regs_conservative(ops) if mnem == "jr" else set()
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads=frozenset(reads),
                is_branch=True,
                is_barrier=True,
            )
        if mnem in ("jal", "jalr"):
            reads = _extract_regs_conservative(ops[1:] if len(ops) > 1 else ops)
            writes = set(self.caller_saved_regs)
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads=frozenset(reads) | self.arg_regs,
                writes=frozenset(writes),
                is_call=True,
                is_barrier=True,
                has_side_effect=True,
            )
        if mnem in _BRANCH_2OP:
            r0 = try_parse_reg(ops[0]) if ops else None
            reads = frozenset({r0}) if (r0 and r0 != "x0") else frozenset()
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads=reads,
                is_branch=True,
                is_barrier=True,
            )
        if mnem in _BRANCH_3OP:
            reads_s: set[str] = set()
            for o in ops[:2]:
                r = try_parse_reg(o)
                if r and r != "x0":
                    reads_s.add(r)
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads=frozenset(reads_s),
                is_branch=True,
                is_barrier=True,
            )
        if mnem in _MEM_LOADS:
            dst = try_parse_reg(ops[0]) if ops else None
            reads = _extract_regs_conservative(ops[1:])
            writes = frozenset({dst}) if (dst and dst != "x0") else frozenset()
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads=frozenset(reads),
                writes=writes,
                is_memory=True,
                has_side_effect=True,
                modeled=False,
            )
        if mnem in _MEM_STORES:
            reads = _extract_regs_conservative(ops)
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads=frozenset(reads),
                is_memory=True,
                has_side_effect=True,
                modeled=False,
            )
        # Relocations / PC-relative / floating-point / vector / atomics -> unmodeled
        if (
            any("%" in o or "(" in o for o in ops)
            or mnem in ("auipc", "lla", "la", "ecall", "ebreak", "fence", "fence.i")
            or mnem.startswith(("f", "v", "amo", "lr.", "sc.", "csr"))
        ):
            reads = _extract_regs_conservative(ops[1:] if len(ops) > 1 else ops)
            dst = try_parse_reg(ops[0]) if ops else None
            writes = frozenset({dst}) if (dst and dst != "x0") else frozenset()
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads=frozenset(reads),
                writes=writes,
                required_features=req_feats,
                is_barrier=mnem in ("ecall", "ebreak", "fence", "fence.i"),
                has_side_effect=mnem not in ("auipc", "lla", "la"),
                modeled=False,
            )

        # Modeled integer / M / Zba / Zbb / Zbs instructions
        if mnem == "nop":
            return Instruction(raw=clean, mnemonic=mnem, operands=ops, modeled=True)

        if mnem in _MODELED_MNEMONICS and ops:
            dst = try_parse_reg(ops[0])
            if dst is not None:
                writes = frozenset({dst}) if dst != "x0" else frozenset()
                reads_s = set()
                for o in ops[1:]:
                    r = try_parse_reg(o)
                    if r is not None and r != "x0":
                        reads_s.add(r)
                # Ensure all non-register operands are pure integer immediates
                ok = True
                for o in ops[1:]:
                    if try_parse_reg(o) is None and parse_imm(o) is None:
                        ok = False
                        break
                return Instruction(
                    raw=clean,
                    mnemonic=mnem,
                    operands=ops,
                    reads=frozenset(reads_s),
                    writes=writes,
                    required_features=req_feats,
                    modeled=ok,
                )

        # Conservative fallback
        reads = _extract_regs_conservative(ops)
        dst = try_parse_reg(ops[0]) if ops else None
        writes = frozenset({dst}) if (dst and dst != "x0") else frozenset()
        return Instruction(
            raw=clean,
            mnemonic=mnem,
            operands=ops,
            reads=frozenset(reads),
            writes=writes,
            required_features=req_feats,
            modeled=False,
        )

    def step(self, state: ArchState, insn: Instruction) -> ArchState:
        if not insn.modeled:
            raise UnsupportedInstruction(f"Unmodeled RV64 instruction: {insn.raw}")
        st = state.copy()
        m = insn.mnemonic
        ops = insn.operands

        if m == "nop":
            return st

        rd = parse_reg(ops[0])

        # --- 2-operand pseudo & unary instructions ---
        if m == "mv":
            if len(ops) != 2:
                raise UnsupportedInstruction(insn.raw)
            self._write_reg(st, rd, self._read_reg(st, parse_reg(ops[1])))
            return st

        if m == "li":
            if len(ops) != 2:
                raise UnsupportedInstruction(insn.raw)
            imm = parse_imm(ops[1])
            if imm is None:
                raise UnsupportedInstruction(insn.raw)
            self._write_reg(st, rd, z3.BitVecVal(imm & ((1 << 64) - 1), 64))
            return st

        if m == "lui":
            if len(ops) != 2:
                raise UnsupportedInstruction(insn.raw)
            imm = parse_imm(ops[1])
            if imm is None or not (0 <= imm <= 0xFFFFF):
                raise UnsupportedInstruction(insn.raw)
            val32 = z3.BitVecVal((imm << 12) & 0xFFFFFFFF, 32)
            self._write_reg(st, rd, _sext32(val32))
            return st

        if m in ("neg", "negw", "not", "sext.w", "zext.w", "sext.b", "sext.h", "zext.h", "seqz", "snez", "sltz", "sgtz", "clz", "ctz", "cpop", "clzw", "ctzw", "cpopw", "rev8", "orc.b"):
            if len(ops) != 2:
                raise UnsupportedInstruction(insn.raw)
            v = self._read_reg(st, parse_reg(ops[1]))
            if m == "neg":
                res = -v
            elif m == "negw":
                res = _sext32(-z3.Extract(31, 0, v))
            elif m == "not":
                res = ~v
            elif m == "sext.w":
                res = _sext32(z3.Extract(31, 0, v))
            elif m == "zext.w":
                res = _zext32(v)
            elif m == "sext.b":
                res = z3.SignExt(56, z3.Extract(7, 0, v))
            elif m == "sext.h":
                res = z3.SignExt(48, z3.Extract(15, 0, v))
            elif m == "zext.h":
                res = z3.ZeroExt(48, z3.Extract(15, 0, v))
            elif m == "seqz":
                res = z3.If(v == z3.BitVecVal(0, 64), z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
            elif m == "snez":
                res = z3.If(v != z3.BitVecVal(0, 64), z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
            elif m == "sltz":
                res = z3.If(v < z3.BitVecVal(0, 64), z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
            elif m == "sgtz":
                res = z3.If(v > z3.BitVecVal(0, 64), z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
            elif m == "clz":
                res = _bv_clz(v, 64)
            elif m == "ctz":
                res = _bv_ctz(v, 64)
            elif m == "cpop":
                res = _bv_cpop(v, 64)
            elif m == "clzw":
                res = _sext32(_bv_clz(z3.Extract(31, 0, v), 32))
            elif m == "ctzw":
                res = _sext32(_bv_ctz(z3.Extract(31, 0, v), 32))
            elif m == "cpopw":
                res = _sext32(_bv_cpop(z3.Extract(31, 0, v), 32))
            elif m == "rev8":
                res = _bv_rev8(v)
            else:  # orc.b
                res = _bv_orc_b(v)
            self._write_reg(st, rd, res)
            return st

        # --- 3-operand immediate instructions ---
        if m in ("addi", "addiw", "andi", "ori", "xori", "slti", "sltiu"):
            if len(ops) != 3:
                raise UnsupportedInstruction(insn.raw)
            a = self._read_reg(st, parse_reg(ops[1]))
            imm = parse_imm(ops[2])
            if imm is None or not fits_simm12(imm):
                raise UnsupportedInstruction(f"Immediate {ops[2]} out of 12-bit signed range: {insn.raw}")
            imm64 = z3.BitVecVal(imm & ((1 << 64) - 1), 64)
            if m == "addi":
                res = a + imm64
            elif m == "addiw":
                res = _sext32(z3.Extract(31, 0, a) + z3.BitVecVal(imm & 0xFFFFFFFF, 32))
            elif m == "andi":
                res = a & imm64
            elif m == "ori":
                res = a | imm64
            elif m == "xori":
                res = a ^ imm64
            elif m == "slti":
                res = z3.If(a < imm64, z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
            else:  # sltiu
                res = z3.If(z3.ULT(a, imm64), z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
            self._write_reg(st, rd, res)
            return st

        # --- Shift / Rotate / Single-bit Immediate instructions ---
        if m in ("slli", "srli", "srai", "slli.uw", "rori", "bseti", "bclri", "binvi", "bexti"):
            if len(ops) != 3:
                raise UnsupportedInstruction(insn.raw)
            a = self._read_reg(st, parse_reg(ops[1]))
            sh = parse_imm(ops[2])
            if sh is None or not (0 <= sh <= 63):
                raise UnsupportedInstruction(f"6-bit shift/bit imm out of range: {insn.raw}")
            sh_bv = z3.BitVecVal(sh, 64)
            if m == "slli":
                res = a << sh_bv
            elif m == "srli":
                res = z3.LShR(a, sh_bv)
            elif m == "srai":
                res = a >> sh_bv
            elif m == "slli.uw":
                res = _zext32(a) << sh_bv
            elif m == "rori":
                res = _bv_ror(a, sh_bv, 64)
            elif m == "bseti":
                res = a | (z3.BitVecVal(1, 64) << sh_bv)
            elif m == "bclri":
                res = a & ~(z3.BitVecVal(1, 64) << sh_bv)
            elif m == "binvi":
                res = a ^ (z3.BitVecVal(1, 64) << sh_bv)
            else:  # bexti
                res = z3.LShR(a, sh_bv) & z3.BitVecVal(1, 64)
            self._write_reg(st, rd, res)
            return st

        if m in ("slliw", "srliw", "sraiw", "roriw"):
            if len(ops) != 3:
                raise UnsupportedInstruction(insn.raw)
            a32 = z3.Extract(31, 0, self._read_reg(st, parse_reg(ops[1])))
            sh = parse_imm(ops[2])
            if sh is None or not (0 <= sh <= 31):
                raise UnsupportedInstruction(f"5-bit *w shift imm out of range: {insn.raw}")
            sh_bv = z3.BitVecVal(sh, 32)
            if m == "slliw":
                r32 = a32 << sh_bv
            elif m == "srliw":
                r32 = z3.LShR(a32, sh_bv)
            elif m == "sraiw":
                r32 = a32 >> sh_bv
            else:  # roriw
                r32 = _bv_ror(a32, sh_bv, 32)
            self._write_reg(st, rd, _sext32(r32))
            return st

        # --- 3-operand Register-Register instructions ---
        if len(ops) != 3:
            raise UnsupportedInstruction(insn.raw)
        a = self._read_reg(st, parse_reg(ops[1]))
        b = self._read_reg(st, parse_reg(ops[2]))

        if m == "add":
            res = a + b
        elif m == "sub":
            res = a - b
        elif m == "addw":
            res = _sext32(z3.Extract(31, 0, a) + z3.Extract(31, 0, b))
        elif m == "subw":
            res = _sext32(z3.Extract(31, 0, a) - z3.Extract(31, 0, b))
        elif m == "and":
            res = a & b
        elif m == "or":
            res = a | b
        elif m == "xor":
            res = a ^ b
        elif m == "sll":
            res = a << (b & z3.BitVecVal(63, 64))
        elif m == "srl":
            res = z3.LShR(a, b & z3.BitVecVal(63, 64))
        elif m == "sra":
            res = a >> (b & z3.BitVecVal(63, 64))
        elif m == "sllw":
            res = _sext32(z3.Extract(31, 0, a) << (z3.Extract(31, 0, b) & z3.BitVecVal(31, 32)))
        elif m == "srlw":
            res = _sext32(z3.LShR(z3.Extract(31, 0, a), z3.Extract(31, 0, b) & z3.BitVecVal(31, 32)))
        elif m == "sraw":
            res = _sext32(z3.Extract(31, 0, a) >> (z3.Extract(31, 0, b) & z3.BitVecVal(31, 32)))
        elif m == "slt":
            res = z3.If(a < b, z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
        elif m == "sltu":
            res = z3.If(z3.ULT(a, b), z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
        elif m == "mul":
            res = a * b
        elif m == "mulw":
            res = _sext32(z3.Extract(31, 0, a) * z3.Extract(31, 0, b))
        elif m == "mulh":
            res = z3.Extract(127, 64, z3.SignExt(64, a) * z3.SignExt(64, b))
        elif m == "mulhu":
            res = z3.Extract(127, 64, z3.ZeroExt(64, a) * z3.ZeroExt(64, b))
        elif m == "mulhsu":
            res = z3.Extract(127, 64, z3.SignExt(64, a) * z3.ZeroExt(64, b))
        # Zba
        elif m == "sh1add":
            res = (a << z3.BitVecVal(1, 64)) + b
        elif m == "sh2add":
            res = (a << z3.BitVecVal(2, 64)) + b
        elif m == "sh3add":
            res = (a << z3.BitVecVal(3, 64)) + b
        elif m == "add.uw":
            res = _zext32(a) + b
        elif m == "sh1add.uw":
            res = (_zext32(a) << z3.BitVecVal(1, 64)) + b
        elif m == "sh2add.uw":
            res = (_zext32(a) << z3.BitVecVal(2, 64)) + b
        elif m == "sh3add.uw":
            res = (_zext32(a) << z3.BitVecVal(3, 64)) + b
        # Zbb
        elif m == "andn":
            res = a & (~b)
        elif m == "orn":
            res = a | (~b)
        elif m == "xnor":
            res = ~(a ^ b)
        elif m == "min":
            res = z3.If(a < b, a, b)
        elif m == "max":
            res = z3.If(a > b, a, b)
        elif m == "minu":
            res = z3.If(z3.ULT(a, b), a, b)
        elif m == "maxu":
            res = z3.If(z3.UGT(a, b), a, b)
        elif m == "rol":
            res = _bv_rol(a, b, 64)
        elif m == "ror":
            res = _bv_ror(a, b, 64)
        elif m == "rolw":
            res = _sext32(_bv_rol(z3.Extract(31, 0, a), z3.Extract(31, 0, b), 32))
        elif m == "rorw":
            res = _sext32(_bv_ror(z3.Extract(31, 0, a), z3.Extract(31, 0, b), 32))
        # Zbs
        elif m == "bset":
            res = a | (z3.BitVecVal(1, 64) << (b & z3.BitVecVal(63, 64)))
        elif m == "bclr":
            res = a & ~(z3.BitVecVal(1, 64) << (b & z3.BitVecVal(63, 64)))
        elif m == "binv":
            res = a ^ (z3.BitVecVal(1, 64) << (b & z3.BitVecVal(63, 64)))
        elif m == "bext":
            res = z3.LShR(a, b & z3.BitVecVal(63, 64)) & z3.BitVecVal(1, 64)
        else:
            raise UnsupportedInstruction(f"Unhandled RV64 instruction: {insn.raw}")

        self._write_reg(st, rd, res)
        return st

    def estimate_cost(
        self, insns: Sequence[Instruction], config: TargetConfig
    ) -> tuple[int, float]:
        """Modern RV64 out-of-order core latency model (cycles)."""
        lat = 0.0
        for insn in insns:
            m = insn.mnemonic
            if m in ("mul", "mulw", "mulh", "mulhu", "mulhsu"):
                lat += 3.0
            elif m in ("clz", "ctz", "cpop", "clzw", "ctzw", "cpopw"):
                lat += 1.5
            elif m == "nop":
                lat += 0.25
            else:
                lat += 1.0
        return (len(insns), lat)

    def branch_targets(self, insn: Instruction) -> list[str]:
        m = insn.mnemonic
        if m == "j" and insn.operands:
            return [insn.operands[0]]
        if m in _BRANCH_2OP and len(insn.operands) == 2:
            return [insn.operands[1]]
        if m in _BRANCH_3OP and len(insn.operands) == 3:
            return [insn.operands[2]]
        return []

    def is_unconditional_jump(self, insn: Instruction) -> bool:
        return insn.mnemonic in ("j", "jr", "ret", "tail")

    def propose_rewrites(
        self,
        block: Sequence[Instruction],
        live_after_regs: Sequence[frozenset[str]],
        live_after_flags: Sequence[frozenset[str]],
        config: TargetConfig,
    ) -> list[RewriteCandidate]:
        """Discover single-instruction, adjacent, and small-window RV64 rewrites."""
        cands: list[RewriteCandidate] = []
        n = len(block)

        def emit(
            rule: str,
            start: int,
            end: int,
            new_asm: Sequence[str],
            req: frozenset[str] = frozenset(),
            pair_verify: tuple[tuple[str, ...], tuple[str, ...]] | None = None,
        ) -> None:
            orig_slice = tuple(block[start:end])
            if pair_verify is None:
                if not all(ins.modeled for ins in orig_slice):
                    return
                v_orig, v_new = None, None
            else:
                v_orig, v_new = pair_verify
            if not config.has_features(req):
                return
            cands.append(
                RewriteCandidate(
                    rule_name=rule,
                    start_idx=start,
                    end_idx=end,
                    orig_insns=orig_slice,
                    new_asm=tuple(new_asm),
                    required_features=req,
                    live_out_regs=live_after_regs[end - 1],
                    live_out_flags=frozenset(),
                    verify_orig_asm=v_orig,
                    verify_new_asm=v_new,
                )
            )

        for i in range(n):
            i1 = block[i]
            if not i1.modeled:
                continue
            m1, o1 = i1.mnemonic, i1.operands

            # --- Single-instruction dead/identity eliminations ---
            if m1 == "nop":
                emit("rv64_elim_nop", i, i + 1, ())
                continue
            if o1:
                d1_c = try_parse_reg(o1[0])
                # Write to x0 / zero is ALWAYS a no-op!
                if d1_c == "x0":
                    emit("rv64_elim_write_x0", i, i + 1, ())
                    continue
                if m1 == "mv" and len(o1) == 2 and try_parse_reg(o1[1]) == d1_c:
                    emit("rv64_elim_self_mv", i, i + 1, ())
                    continue
                if (
                    m1 in ("addi", "ori", "xori", "slli", "srli", "srai")
                    and len(o1) == 3
                    and try_parse_reg(o1[1]) == d1_c
                    and parse_imm(o1[2]) == 0
                ):
                    emit("rv64_elim_identity_imm0", i, i + 1, ())
                    continue
                if m1 == "andi" and len(o1) == 3 and try_parse_reg(o1[1]) == d1_c and parse_imm(o1[2]) == -1:
                    emit("rv64_elim_andi_neg1", i, i + 1, ())
                    continue
            else:
                continue

            d1_tok = o1[0]
            d1_canon = try_parse_reg(d1_tok)
            if d1_canon is None or d1_canon == "x0":
                continue

            # --- 3-instruction Zbs / rotate patterns (adjacent) ---
            if i + 2 < n and block[i + 1].modeled and block[i + 2].modeled:
                i2, i3 = block[i + 1], block[i + 2]
                m2, o2 = i2.mnemonic, i2.operands
                m3, o3 = i3.mnemonic, i3.operands
                # li tmp, 1 ; sll tmp, tmp, idx ; or/xor/andn d, rs1, tmp -> bset/binv/bclr
                if (
                    m1 == "li"
                    and len(o1) == 2
                    and parse_imm(o1[1]) == 1
                    and m2 == "sll"
                    and len(o2) == 3
                    and try_parse_reg(o2[1]) == d1_canon
                ):
                    tmp2 = try_parse_reg(o2[0])
                    idx_tok = o2[2]
                    if (
                        tmp2
                        and (d1_canon not in live_after_regs[i + 2] or d1_canon == try_parse_reg(o3[0]))
                        and (tmp2 not in live_after_regs[i + 2] or tmp2 == try_parse_reg(o3[0]))
                        and m3 in ("or", "xor", "andn")
                        and len(o3) == 3
                    ):
                        zbs_map = {"or": "bset", "xor": "binv", "andn": "bclr"}
                        a3, b3 = try_parse_reg(o3[1]), try_parse_reg(o3[2])
                        if b3 == tmp2 and a3 != tmp2:
                            emit(
                                f"rv64_zbs_{zbs_map[m3]}",
                                i,
                                i + 3,
                                (f"{zbs_map[m3]} {o3[0]}, {o3[1]}, {idx_tok}",),
                                frozenset({"zbs"}),
                            )
                        elif a3 == tmp2 and b3 != tmp2 and m3 in ("or", "xor"):
                            emit(
                                f"rv64_zbs_{zbs_map[m3]}",
                                i,
                                i + 3,
                                (f"{zbs_map[m3]} {o3[0]}, {o3[2]}, {idx_tok}",),
                                frozenset({"zbs"}),
                            )
                # slli t1, x, k ; srli t2, x, (64-k) ; or d, t1, t2 -> rori d, x, (64-k) (Zbb!)
                if (
                    m1 in ("slli", "srli")
                    and m2 in ("slli", "srli")
                    and m1 != m2
                    and m3 == "or"
                    and len(o1) == 3
                    and len(o2) == 3
                    and len(o3) == 3
                ):
                    k1, k2 = parse_imm(o1[2]), parse_imm(o2[2])
                    t2_c = try_parse_reg(o2[0])
                    d3_c = try_parse_reg(o3[0])
                    if (
                        k1 is not None
                        and k2 is not None
                        and k1 + k2 == 64
                        and try_parse_reg(o1[1]) == try_parse_reg(o2[1])
                        and t2_c != d1_canon
                        and try_parse_reg(o1[1]) != d1_canon
                        and {try_parse_reg(o3[1]), try_parse_reg(o3[2])} == {d1_canon, t2_c}
                        and (d1_canon not in live_after_regs[i + 2] or d3_c == d1_canon)
                        and (t2_c not in live_after_regs[i + 2] or d3_c == t2_c)
                    ):
                        ror_amt = k1 if m1 == "srli" else k2
                        emit(
                            "rv64_zbb_rori_from_shifts",
                            i,
                            i + 3,
                            (f"rori {o3[0]}, {o1[1]}, {ror_amt}",),
                            frozenset({"zbb"}),
                        )

            # --- Pair / small-window (up to distance 6) discovery ---
            mid_writes: set[str] = set()
            mid_reads: set[str] = set()
            mid_has_unmodeled = False

            for j in range(i + 1, min(i + 7, n)):
                i2 = block[j]
                if i2.is_barrier or i2.is_branch or i2.is_call:
                    break
                if not i2.modeled:
                    if (
                        d1_canon in i2.reads
                        or d1_canon in i2.writes
                        or bool(i1.reads & i2.writes)
                    ):
                        break
                    mid_writes |= i2.writes
                    mid_reads |= i2.reads
                    mid_has_unmodeled = True
                    continue
                m2, o2 = i2.mnemonic, i2.operands
                mid = [ins.raw for ins in block[i + 1 : j]]
                d1_dead_after_j = d1_canon not in live_after_regs[j]
                can_sink_i1_to_j = (
                    (d1_canon not in mid_reads)
                    and (d1_canon not in mid_writes)
                    and not (i1.reads & mid_writes)
                )
                def emit_fused(rule: str, fused_insns: Sequence[str], req: frozenset[str] = frozenset()) -> None:
                    pv = ((i1.raw, i2.raw), tuple(fused_insns)) if mid_has_unmodeled else None
                    emit(rule, i, j + 1, (*mid, *fused_insns), req, pair_verify=pv)

                # 1. Zba: slli tmp, r1, {1,2,3} ; add d, r2, tmp -> sh{1,2,3}add d, r1, r2
                if can_sink_i1_to_j and m1 == "slli" and m2 == "add" and len(o1) == 3 and len(o2) == 3:
                    sh = parse_imm(o1[2])
                    d2_c = try_parse_reg(o2[0])
                    a2_c, b2_c = try_parse_reg(o2[1]), try_parse_reg(o2[2])
                    if sh in (1, 2, 3) and d2_c and (d1_dead_after_j or d2_c == d1_canon):
                        zba_op = f"sh{sh}add"
                        if b2_c == d1_canon and a2_c != d1_canon:
                            emit_fused(f"rv64_zba_{zba_op}", (f"{zba_op} {o2[0]}, {o1[1]}, {o2[1]}",), frozenset({"zba"}))
                        elif a2_c == d1_canon and b2_c != d1_canon:
                            emit_fused(f"rv64_zba_{zba_op}", (f"{zba_op} {o2[0]}, {o1[1]}, {o2[2]}",), frozenset({"zba"}))
                        elif a2_c == d1_canon and b2_c == d1_canon:
                            # (x << k) + (x << k) == x << (k+1)
                            emit_fused("rv64_slli_double", (f"slli {o2[0]}, {o1[1]}, {sh + 1}",))

                # 2. Zba: zext.w tmp, r1 ; add/slli/sh{1,2,3}add -> add.uw / slli.uw / sh{1,2,3}add.uw
                if can_sink_i1_to_j and m1 == "zext.w" and len(o1) == 2:
                    d2_c = try_parse_reg(o2[0]) if o2 else None
                    if d2_c and (d1_dead_after_j or d2_c == d1_canon):
                        if m2 == "add" and len(o2) == 3:
                            a2_c, b2_c = try_parse_reg(o2[1]), try_parse_reg(o2[2])
                            if a2_c == d1_canon and b2_c != d1_canon:
                                emit_fused("rv64_zba_add_uw", (f"add.uw {o2[0]}, {o1[1]}, {o2[2]}",), frozenset({"zba"}))
                            elif b2_c == d1_canon and a2_c != d1_canon:
                                emit_fused("rv64_zba_add_uw", (f"add.uw {o2[0]}, {o1[1]}, {o2[1]}",), frozenset({"zba"}))
                        elif m2 == "slli" and len(o2) == 3 and try_parse_reg(o2[1]) == d1_canon:
                            emit_fused("rv64_zba_slli_uw", (f"slli.uw {o2[0]}, {o1[1]}, {o2[2]}",), frozenset({"zba"}))
                        elif m2 in ("sh1add", "sh2add", "sh3add") and len(o2) == 3 and try_parse_reg(o2[1]) == d1_canon and try_parse_reg(o2[2]) != d1_canon:
                            emit_fused(f"rv64_zba_{m2}_uw", (f"{m2}.uw {o2[0]}, {o1[1]}, {o2[2]}",), frozenset({"zba"}))

                # 3. Zbb: not / xori -1 + and/or/xor -> andn/orn/xnor
                is_not = (m1 == "not" and len(o1) == 2) or (m1 == "xori" and len(o1) == 3 and parse_imm(o1[2]) == -1)
                if can_sink_i1_to_j and is_not and m2 in ("and", "or", "xor") and len(o2) == 3:
                    d2_c = try_parse_reg(o2[0])
                    a2_c, b2_c = try_parse_reg(o2[1]), try_parse_reg(o2[2])
                    if d2_c and (d1_dead_after_j or d2_c == d1_canon):
                        zbb_op = {"and": "andn", "or": "orn", "xor": "xnor"}[m2]
                        if b2_c == d1_canon and a2_c != d1_canon:
                            emit_fused(f"rv64_zbb_{zbb_op}", (f"{zbb_op} {o2[0]}, {o2[1]}, {o1[1]}",), frozenset({"zbb"}))
                        elif a2_c == d1_canon and b2_c != d1_canon:
                            emit_fused(f"rv64_zbb_{zbb_op}", (f"{zbb_op} {o2[0]}, {o2[2]}, {o1[1]}",), frozenset({"zbb"}))

                # 4. Shift-pair extensions & Zbs bit extraction: slli + srli/srai
                if can_sink_i1_to_j and m1 == "slli" and m2 in ("srli", "srai") and len(o1) == 3 and len(o2) == 3:
                    k1, k2 = parse_imm(o1[2]), parse_imm(o2[2])
                    d2_c = try_parse_reg(o2[0])
                    if (
                        k1 is not None
                        and k2 is not None
                        and try_parse_reg(o2[1]) == d1_canon
                        and d2_c
                        and (d1_dead_after_j or d2_c == d1_canon)
                    ):
                        if m2 == "srli" and k1 == 56 and k2 == 56:
                            emit_fused("rv64_zext_b_andi", (f"andi {o2[0]}, {o1[1]}, 255",))
                        elif m2 == "srli" and k1 == 48 and k2 == 48:
                            emit_fused("rv64_zbb_zext_h", (f"zext.h {o2[0]}, {o1[1]}",), frozenset({"zbb"}))
                        elif m2 == "srli" and k1 == 32 and k2 == 32:
                            emit_fused("rv64_zba_zext_w", (f"zext.w {o2[0]}, {o1[1]}",), frozenset({"zba"}))
                        elif m2 == "srai" and k1 == 56 and k2 == 56:
                            emit_fused("rv64_zbb_sext_b", (f"sext.b {o2[0]}, {o1[1]}",), frozenset({"zbb"}))
                        elif m2 == "srai" and k1 == 48 and k2 == 48:
                            emit_fused("rv64_zbb_sext_h", (f"sext.h {o2[0]}, {o1[1]}",), frozenset({"zbb"}))
                        elif m2 == "srai" and k1 == 32 and k2 == 32:
                            emit_fused("rv64_sext_w_from_shifts", (f"sext.w {o2[0]}, {o1[1]}",))
                        elif m2 == "srli" and k2 == 63 and 0 <= k1 <= 63:
                            bit_idx = 63 - k1
                            emit_fused("rv64_zbs_bexti_from_shifts", (f"bexti {o2[0]}, {o1[1]}, {bit_idx}",), frozenset({"zbs"}))

                # 5. Zbs: srli/srl + andi 1 -> bexti/bext
                if can_sink_i1_to_j and m1 in ("srli", "srl") and m2 == "andi" and len(o1) == 3 and len(o2) == 3:
                    d2_c = try_parse_reg(o2[0])
                    if (
                        try_parse_reg(o2[1]) == d1_canon
                        and parse_imm(o2[2]) == 1
                        and d2_c
                        and (d1_dead_after_j or d2_c == d1_canon)
                    ):
                        op_b = "bexti" if m1 == "srli" else "bext"
                        emit_fused(f"rv64_zbs_{op_b}", (f"{op_b} {o2[0]}, {o1[1]}, {o1[2]}",), frozenset({"zbs"}))

                # 6. Redundant sext.w after any *w sign-extending op!
                if m1 in _W_SIGN_EXTENDING_OPS and m2 == "sext.w" and len(o2) == 2 and not mid_has_unmodeled:
                    if d1_canon not in mid_writes and try_parse_reg(o2[1]) == d1_canon:
                        d2_c = try_parse_reg(o2[0])
                        if d2_c == d1_canon:
                            emit("rv64_elim_redundant_sext_w", i, j + 1, (i1.raw, *mid))

                # 7. li tmp, imm + ALU -> immediate ALU or Zbs bseti/bclri/binvi
                if can_sink_i1_to_j and m1 == "li" and len(o1) == 2 and len(o2) == 3:
                    imm = parse_imm(o1[1])
                    d2_c = try_parse_reg(o2[0])
                    a2_c, b2_c = try_parse_reg(o2[1]), try_parse_reg(o2[2])
                    if imm is not None and d2_c and (d1_dead_after_j or d2_c == d1_canon):
                        # Commutative immediate ops: add, and, or, xor, addw
                        imm_map = {"add": "addi", "and": "andi", "or": "ori", "xor": "xori", "addw": "addiw"}
                        if m2 in imm_map and fits_simm12(imm):
                            if b2_c == d1_canon and a2_c != d1_canon:
                                emit_fused(f"rv64_fold_li_{m2}", (f"{imm_map[m2]} {o2[0]}, {o2[1]}, {imm}",))
                            elif a2_c == d1_canon and b2_c != d1_canon:
                                emit_fused(f"rv64_fold_li_{m2}", (f"{imm_map[m2]} {o2[0]}, {o2[2]}, {imm}",))
                        elif m2 == "sub" and b2_c == d1_canon and a2_c != d1_canon and fits_simm12(-imm):
                            emit_fused("rv64_fold_li_sub", (f"addi {o2[0]}, {o2[1]}, {-imm}",))
                        elif m2 == "subw" and b2_c == d1_canon and a2_c != d1_canon and fits_simm12(-imm):
                            emit_fused("rv64_fold_li_subw", (f"addiw {o2[0]}, {o2[1]}, {-imm}",))
                        elif m2 in ("sll", "srl", "sra") and b2_c == d1_canon and a2_c != d1_canon:
                            emit_fused(f"rv64_fold_li_{m2}", (f"{m2}i {o2[0]}, {o2[1]}, {imm & 63}",))
                        elif m2 in ("sllw", "srlw", "sraw") and b2_c == d1_canon and a2_c != d1_canon:
                            emit_fused(f"rv64_fold_li_{m2}", (f"{m2[:-1]}iw {o2[0]}, {o2[1]}, {imm & 31}",))
                        # Zbs single-bit immediate folding when bit >= 11 (outside 12-bit signed imm!)
                        uimm = imm & ((1 << 64) - 1)
                        if m2 in ("or", "xor") and uimm > 0 and (uimm & (uimm - 1)) == 0:
                            bit_k = uimm.bit_length() - 1
                            zbs_i = "bseti" if m2 == "or" else "binvi"
                            if b2_c == d1_canon and a2_c != d1_canon:
                                emit_fused(f"rv64_zbs_li_{zbs_i}", (f"{zbs_i} {o2[0]}, {o2[1]}, {bit_k}",), frozenset({"zbs"}))
                            elif a2_c == d1_canon and b2_c != d1_canon:
                                emit_fused(f"rv64_zbs_li_{zbs_i}", (f"{zbs_i} {o2[0]}, {o2[2]}, {bit_k}",), frozenset({"zbs"}))
                        inv_u = (~uimm) & ((1 << 64) - 1)
                        if m2 == "and" and inv_u > 0 and (inv_u & (inv_u - 1)) == 0:
                            bit_k = inv_u.bit_length() - 1
                            if b2_c == d1_canon and a2_c != d1_canon:
                                emit_fused("rv64_zbs_li_bclri", (f"bclri {o2[0]}, {o2[1]}, {bit_k}",), frozenset({"zbs"}))
                            elif a2_c == d1_canon and b2_c != d1_canon:
                                emit_fused("rv64_zbs_li_bclri", (f"bclri {o2[0]}, {o2[2]}, {bit_k}",), frozenset({"zbs"}))

                # 8. Chained addi / slli / srli / srai / andi / ori / xori folding
                if can_sink_i1_to_j and m1 == m2 and m1 in ("addi", "slli", "srli", "srai", "andi", "ori", "xori") and len(o1) == 3 and len(o2) == 3:
                    c1, c2 = parse_imm(o1[2]), parse_imm(o2[2])
                    d2_c = try_parse_reg(o2[0])
                    if (
                        c1 is not None
                        and c2 is not None
                        and try_parse_reg(o2[1]) == d1_canon
                        and d2_c
                        and (d1_dead_after_j or d2_c == d1_canon)
                    ):
                        if m1 == "addi" and fits_simm12(c1 + c2):
                            if c1 + c2 == 0:
                                if try_parse_reg(o1[1]) == d2_c:
                                    emit_fused("rv64_fold_addi_zero", ())
                                else:
                                    emit_fused("rv64_fold_addi_mv", (f"mv {o2[0]}, {o1[1]}",))
                            else:
                                emit_fused("rv64_fold_addi_addi", (f"addi {o2[0]}, {o1[1]}, {c1 + c2}",))
                        elif m1 in ("slli", "srli") and c1 + c2 < 64:
                            emit_fused(f"rv64_fold_{m1}_{m1}", (f"{m1} {o2[0]}, {o1[1]}, {c1 + c2}",))
                        elif m1 == "srai":
                            emit_fused("rv64_fold_srai_srai", (f"srai {o2[0]}, {o1[1]}, {min(63, c1 + c2)}",))
                        elif m1 == "andi":
                            comb = c1 & c2
                            if fits_simm12(comb):
                                emit_fused("rv64_fold_andi_andi", (f"andi {o2[0]}, {o1[1]}, {comb}",))
                        elif m1 == "ori":
                            comb = c1 | c2
                            if fits_simm12(comb):
                                emit_fused("rv64_fold_ori_ori", (f"ori {o2[0]}, {o1[1]}, {comb}",))
                        elif m1 == "xori":
                            comb = c1 ^ c2
                            if fits_simm12(comb):
                                if comb == 0 and try_parse_reg(o1[1]) == d2_c:
                                    emit_fused("rv64_fold_xori_zero", ())
                                else:
                                    emit_fused("rv64_fold_xori_xori", (f"xori {o2[0]}, {o1[1]}, {comb}",))

                # 9. Copy propagation: mv tmp, src ; op d, ..., tmp
                if can_sink_i1_to_j and m1 == "mv" and len(o1) == 2:
                    src1_tok = o1[1]
                    src1_c = try_parse_reg(src1_tok)
                    d2_c = try_parse_reg(o2[0]) if o2 else None
                    if src1_c is not None and d2_c is not None:
                        # Round-trip mv a, b ; mv b, a -> mv a, b
                        if m2 == "mv" and len(o2) == 2 and try_parse_reg(o2[1]) == d1_canon and d2_c == src1_c and not mid_has_unmodeled:
                            emit("rv64_elim_roundtrip_mv", i, j + 1, (i1.raw, *mid))
                        elif d1_dead_after_j or d2_c == d1_canon:
                            new_ops = list(o2)
                            changed = False
                            for k_op in range(1, len(new_ops)):
                                if try_parse_reg(new_ops[k_op]) == d1_canon:
                                    new_ops[k_op] = src1_tok
                                    changed = True
                            if changed:
                                emit_fused(f"rv64_copy_prop_{m2}", (f"{m2} {', '.join(new_ops)}",))

                # 10. Direct-destination fusion: op tmp, ... ; mv d, tmp -> op d, ...
                if (
                    can_sink_i1_to_j
                    and m2 == "mv"
                    and len(o2) == 2
                    and m1 != "mv"
                    and try_parse_reg(o2[1]) == d1_canon
                    and d1_dead_after_j
                ):
                    d2_c = try_parse_reg(o2[0])
                    if (
                        d2_c is not None
                        and d2_c != "x0"
                        and d2_c != d1_canon
                        and d2_c not in mid_reads
                        and d2_c not in mid_writes
                    ):
                        new_o1 = (o2[0],) + o1[1:]
                        emit_fused("rv64_direct_dst_mv", (f"{m1} {', '.join(new_o1)}",), i1.required_features)

                mid_writes |= i2.writes
                mid_reads |= i2.reads
                if d1_canon in i2.writes:
                    break

        return cands
