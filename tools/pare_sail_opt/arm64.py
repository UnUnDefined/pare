"""Sail-ARMv8.5-A formal semantics and rewrite discovery for AArch64.

Faithful QF_BV transcription of Sail-ARMv8.5-A / ASL semantics:
- 64-bit X0..X30, SP, and hardwired-zero XZR/WZR.
- Strict SP vs XZR (register 31) legality per instruction class.
- Implicit 32-bit W-register zero-extension into 64-bit X registers.
- Exact AddWithCarry(x, y, carry_in) NZCV semantics (including ARM64 carry
  inversion on subtraction/cmp: C=1 iff no borrow, opposite of x86 CF).
- Exact logical NZCV semantics (ands/bics/tst clear C=0, V=0).
- Exact ConditionHolds(cond) and per-condition flag liveness sets.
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


ARM64_REGS: tuple[str, ...] = tuple(f"x{i}" for i in range(31)) + ("sp",)
ARM64_FLAGS: tuple[str, ...] = ("N", "Z", "C", "V")
ARM64_CALLEE_SAVED = frozenset(f"x{i}" for i in range(19, 31)) | {"sp"}
ARM64_RETURN_REGS = frozenset(f"x{i}" for i in range(0, 9))
ARM64_ARG_REGS = frozenset(f"x{i}" for i in range(0, 9))
ARM64_CALLER_SAVED = frozenset(f"x{i}" for i in range(0, 19))

COND_FLAGS: dict[str, frozenset[str]] = {
    "eq": frozenset({"Z"}),
    "ne": frozenset({"Z"}),
    "cs": frozenset({"C"}),
    "hs": frozenset({"C"}),
    "cc": frozenset({"C"}),
    "lo": frozenset({"C"}),
    "mi": frozenset({"N"}),
    "pl": frozenset({"N"}),
    "vs": frozenset({"V"}),
    "vc": frozenset({"V"}),
    "hi": frozenset({"C", "Z"}),
    "ls": frozenset({"C", "Z"}),
    "ge": frozenset({"N", "V"}),
    "lt": frozenset({"N", "V"}),
    "gt": frozenset({"N", "Z", "V"}),
    "le": frozenset({"N", "Z", "V"}),
    "al": frozenset(),
    "nv": frozenset(),
}

COND_INVERT: dict[str, str] = {
    "eq": "ne",
    "ne": "eq",
    "cs": "cc",
    "hs": "lo",
    "cc": "cs",
    "lo": "hs",
    "mi": "pl",
    "pl": "mi",
    "vs": "vc",
    "vc": "vs",
    "hi": "ls",
    "ls": "hi",
    "ge": "lt",
    "lt": "ge",
    "gt": "le",
    "le": "gt",
}

_REG_RE = re.compile(r"^(x|w)(\d+|zr|sp)$|^sp$|^fp$|^lr$")
_IMM_RE = re.compile(r"^#(-?(?:0x[0-9a-fA-F]+|\d+))$")
_SHIFT_MOD_RE = re.compile(r"^(lsl|lsr|asr|ror)\s+#(\d+)$")
_EXT_MOD_RE = re.compile(
    r"^(uxtb|uxth|uxtw|uxtx|sxtb|sxth|sxtw|sxtx)(?:\s+#(\d+))?$"
)

# Instructions whose encodings allow SP as Rn/Rd (immediate / extended forms).
_SP_ALLOWED_ADD_SUB = frozenset({"add", "sub", "adds", "subs", "cmp", "cmn"})
_SP_ALLOWED_LOGIC_IMM_DST = frozenset({"and", "orr", "eor"})

# Feature requirements per mnemonic.
_ARM64_FEATURE_MAP: dict[str, frozenset[str]] = {
    "crc32b": frozenset({"crc"}),
    "crc32h": frozenset({"crc"}),
    "crc32w": frozenset({"crc"}),
    "crc32x": frozenset({"crc"}),
    "crc32cb": frozenset({"crc"}),
    "crc32ch": frozenset({"crc"}),
    "crc32cw": frozenset({"crc"}),
    "crc32cx": frozenset({"crc"}),
    "cnt": frozenset({"cssc"}),
    "ctz": frozenset({"cssc"}),
    "smax": frozenset({"cssc"}),
    "smin": frozenset({"cssc"}),
    "umax": frozenset({"cssc"}),
    "umin": frozenset({"cssc"}),
    "abs": frozenset({"cssc"}),
}

_MODELED_MNEMONICS = frozenset(
    {
        "mov",
        "movz",
        "movn",
        "movk",
        "mvn",
        "nop",
        "add",
        "adds",
        "sub",
        "subs",
        "neg",
        "negs",
        "cmp",
        "cmn",
        "and",
        "ands",
        "orr",
        "eor",
        "bic",
        "bics",
        "orn",
        "eon",
        "tst",
        "lsl",
        "lsr",
        "asr",
        "ror",
        "ubfx",
        "sbfx",
        "bfi",
        "bfxil",
        "extr",
        "ubfiz",
        "sbfiz",
        "uxtb",
        "uxth",
        "uxtw",
        "sxtb",
        "sxth",
        "sxtw",
        "mul",
        "madd",
        "msub",
        "mneg",
        "csel",
        "csinc",
        "csinv",
        "csneg",
        "cset",
        "csetm",
        "cinc",
        "cinv",
        "cneg",
        "ccmp",
        "ccmn",
        "rev",
        "rev16",
        "rev32",
        "rbit",
        "clz",
        "cnt",
        "ctz",
        "smax",
        "smin",
        "umax",
        "umin",
        "abs",
    }
)


def parse_reg(tok: str) -> tuple[str | None, int, bool]:
    """Parse an AArch64 integer register token.

    Returns (canonical_name_or_None_for_zr, width_bits, is_sp).
    Raises ValueError if not an integer GPR / SP / ZR token.
    """
    t = tok.strip().lower()
    if t == "sp":
        return ("sp", 64, True)
    if t == "wsp":
        return ("sp", 32, True)
    if t == "fp":
        return ("x29", 64, False)
    if t == "lr":
        return ("x30", 64, False)
    if t == "xzr":
        return (None, 64, False)
    if t == "wzr":
        return (None, 32, False)
    m = _REG_RE.match(t)
    if not m:
        raise ValueError(f"Not an AArch64 integer register: {tok!r}")
    prefix, num_s = m.group(1), m.group(2)
    idx = int(num_s)
    if not (0 <= idx <= 30):
        raise ValueError(f"Invalid AArch64 register index: {tok!r}")
    return (f"x{idx}", 64 if prefix == "x" else 32, False)


def try_parse_reg(tok: str) -> tuple[str | None, int, bool] | None:
    try:
        return parse_reg(tok)
    except ValueError:
        return None


def parse_imm(tok: str) -> int | None:
    m = _IMM_RE.match(tok.strip())
    if not m:
        return None
    return int(m.group(1), 0)


def is_valid_addsub_imm(val: int) -> bool:
    """True iff val fits AArch64 12-bit unsigned add/sub immediate (optionally << 12)."""
    if 0 <= val <= 0xFFF:
        return True
    if (val & 0xFFF) == 0 and 0 <= (val >> 12) <= 0xFFF:
        return True
    return False


def is_valid_logical_imm(val: int, width: int) -> bool:
    """Exact ARMv8 DecodeBitMasks check for logical immediate encodings.

    A logical immediate is a non-all-zeros, non-all-ones value formed by
    repeating a rotated contiguous run of 1-bits of element size e in
    {2, 4, 8, 16, 32, (64 if width == 64)}.
    """
    mask = (1 << width) - 1
    v = val & mask
    if v == 0 or v == mask:
        return False
    sizes = (2, 4, 8, 16, 32, 64) if width == 64 else (2, 4, 8, 16, 32)
    for e in sizes:
        elem_mask = (1 << e) - 1
        pat = v & elem_mask
        # Must repeat identically across all width // e lanes
        rep = 0
        for shift in range(0, width, e):
            rep |= pat << shift
        if rep != v:
            continue
        if pat == 0 or pat == elem_mask:
            continue
        # Check whether pat is a rotation of a single contiguous run of 1s in e bits.
        # Double pat to detect transitions across wrap-around.
        transitions = 0
        for b in range(e):
            cur = (pat >> b) & 1
            nxt = (pat >> ((b + 1) % e)) & 1
            if cur != nxt:
                transitions += 1
        if transitions == 2:
            return True
    return False


def format_reg(canon: str | None, width: int, is_sp: bool = False) -> str:
    if canon is None:
        return "xzr" if width == 64 else "wzr"
    if canon == "sp" or is_sp:
        return "sp" if width == 64 else "wsp"
    return canon if width == 64 else ("w" + canon[1:])


def _split_operands(rest: str) -> tuple[str, ...]:
    """Split comma-separated operands while respecting [...] brackets."""
    ops: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in rest:
        if ch == "[":
            depth += 1
            cur.append(ch)
        elif ch == "]":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            tok = "".join(cur).strip()
            if tok:
                ops.append(tok)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        ops.append(tail)
    return tuple(ops)


def _extract_regs_conservative(ops: Sequence[str]) -> set[str]:
    """Conservatively scan any register tokens (including inside [base, idx])."""
    found: set[str] = set()
    for op in ops:
        for tok in re.findall(r"\b(?:x\d+|w\d+|sp|wsp|fp|lr)\b", op.lower()):
            parsed = try_parse_reg(tok)
            if parsed is not None and parsed[0] is not None:
                found.add(parsed[0])
    return found


def _bv_mask_shift(amt: z3.BitVecRef, width: int) -> z3.BitVecRef:
    return amt & z3.BitVecVal(width - 1, width)


def _bv_ror(val: z3.BitVecRef, amt: z3.BitVecRef, width: int) -> z3.BitVecRef:
    sh = _bv_mask_shift(amt, width)
    w_bv = z3.BitVecVal(width, width)
    return z3.If(
        sh == z3.BitVecVal(0, width),
        val,
        z3.LShR(val, sh) | (val << (w_bv - sh)),
    )


def _bv_clz(val: z3.BitVecRef, width: int) -> z3.BitVecRef:
    res = z3.BitVecVal(width, width)
    for i in range(width):
        bit = z3.Extract(i, i, val)
        res = z3.If(bit == z3.BitVecVal(1, 1), z3.BitVecVal(width - 1 - i, width), res)
    return res


def _bv_ctz(val: z3.BitVecRef, width: int) -> z3.BitVecRef:
    res = z3.BitVecVal(width, width)
    for i in range(width - 1, -1, -1):
        bit = z3.Extract(i, i, val)
        res = z3.If(bit == z3.BitVecVal(1, 1), z3.BitVecVal(i, width), res)
    return res


def _bv_popcount(val: z3.BitVecRef, width: int) -> z3.BitVecRef:
    bits = [z3.ZeroExt(width - 1, z3.Extract(i, i, val)) for i in range(width)]
    acc = bits[0]
    for b in bits[1:]:
        acc = acc + b
    return acc


def _bv_rbit(val: z3.BitVecRef, width: int) -> z3.BitVecRef:
    return z3.Concat(*[z3.Extract(i, i, val) for i in range(width)])


def _bv_rev_bytes(val: z3.BitVecRef, width: int) -> z3.BitVecRef:
    nbytes = width // 8
    return z3.Concat(*[z3.Extract(8 * i + 7, 8 * i, val) for i in range(nbytes)])


def _bv_rev16(val: z3.BitVecRef, width: int) -> z3.BitVecRef:
    chunks = []
    for base in range(width - 16, -1, -16):
        lo = z3.Extract(base + 7, base, val)
        hi = z3.Extract(base + 15, base + 8, val)
        chunks.append(z3.Concat(lo, hi))
    return z3.Concat(*chunks)


def _bv_rev32(val: z3.BitVecRef) -> z3.BitVecRef:
    hi = _bv_rev_bytes(z3.Extract(63, 32, val), 32)
    lo = _bv_rev_bytes(z3.Extract(31, 0, val), 32)
    return z3.Concat(hi, lo)


def _add_with_carry(
    x: z3.BitVecRef, y: z3.BitVecRef, carry_in: int, width: int
) -> tuple[z3.BitVecRef, z3.BoolRef, z3.BoolRef, z3.BoolRef, z3.BoolRef]:
    """Sail-ARMv8.5-A AddWithCarry(x, y, carry_in)."""
    cin = z3.BitVecVal(carry_in, width + 1)
    u_sum = z3.ZeroExt(1, x) + z3.ZeroExt(1, y) + cin
    res = z3.Extract(width - 1, 0, u_sum)
    n_flag = z3.Extract(width - 1, width - 1, res) == z3.BitVecVal(1, 1)
    z_flag = res == z3.BitVecVal(0, width)
    c_flag = z3.Extract(width, width, u_sum) == z3.BitVecVal(1, 1)
    s_sum = z3.SignExt(1, x) + z3.SignExt(1, y) + cin
    v_flag = z3.SignExt(1, res) != s_sum
    return res, n_flag, z_flag, c_flag, v_flag


def _condition_holds(cond: str, state: ArchState) -> z3.BoolRef:
    """Sail-ARMv8.5-A ConditionHolds(cond)."""
    c = cond.lower()
    N, Z, C, V = (
        state.get_flag("N"),
        state.get_flag("Z"),
        state.get_flag("C"),
        state.get_flag("V"),
    )
    if c == "eq":
        return Z
    if c == "ne":
        return z3.Not(Z)
    if c in ("cs", "hs"):
        return C
    if c in ("cc", "lo"):
        return z3.Not(C)
    if c == "mi":
        return N
    if c == "pl":
        return z3.Not(N)
    if c == "vs":
        return V
    if c == "vc":
        return z3.Not(V)
    if c == "hi":
        return z3.And(C, z3.Not(Z))
    if c == "ls":
        return z3.Or(z3.Not(C), Z)
    if c == "ge":
        return N == V
    if c == "lt":
        return N != V
    if c == "gt":
        return z3.And(z3.Not(Z), N == V)
    if c == "le":
        return z3.Or(Z, N != V)
    if c in ("al", "nv"):
        return z3.BoolVal(True)
    raise UnsupportedInstruction(f"Unknown ARM64 condition code: {cond}")


def _apply_shift(
    val: z3.BitVecRef, kind: str, amt: int, width: int
) -> z3.BitVecRef:
    if amt < 0 or amt >= width:
        raise UnsupportedInstruction(f"Shift amount {amt} out of range for width {width}")
    if amt == 0:
        return val
    sh = z3.BitVecVal(amt, width)
    if kind == "lsl":
        return val << sh
    if kind == "lsr":
        return z3.LShR(val, sh)
    if kind == "asr":
        return val >> sh
    if kind == "ror":
        return _bv_ror(val, sh, width)
    raise UnsupportedInstruction(f"Unknown shift kind: {kind}")


def _apply_extend(
    val64: z3.BitVecRef, ext_kind: str, shift: int, width: int
) -> z3.BitVecRef:
    if shift < 0 or shift > 4:
        raise UnsupportedInstruction(f"Extend shift {shift} out of range 0..4")
    if ext_kind == "uxtb":
        base = z3.ZeroExt(width - 8, z3.Extract(7, 0, val64))
    elif ext_kind == "uxth":
        base = z3.ZeroExt(width - 16, z3.Extract(15, 0, val64))
    elif ext_kind == "uxtw":
        base = (
            z3.Extract(31, 0, val64)
            if width == 32
            else z3.ZeroExt(32, z3.Extract(31, 0, val64))
        )
    elif ext_kind == "uxtx":
        base = z3.Extract(width - 1, 0, val64)
    elif ext_kind == "sxtb":
        base = z3.SignExt(width - 8, z3.Extract(7, 0, val64))
    elif ext_kind == "sxth":
        base = z3.SignExt(width - 16, z3.Extract(15, 0, val64))
    elif ext_kind == "sxtw":
        base = (
            z3.Extract(31, 0, val64)
            if width == 32
            else z3.SignExt(32, z3.Extract(31, 0, val64))
        )
    elif ext_kind == "sxtx":
        base = z3.Extract(width - 1, 0, val64)
    else:
        raise UnsupportedInstruction(f"Unknown extend kind: {ext_kind}")
    return base << z3.BitVecVal(shift, width) if shift else base


class AArch64SailBackend(FormalISABackend):
    """Sail-ARMv8.5-A formal backend for AArch64 machine-code optimization."""

    arch_name = "aarch64"
    comment_regex = r"//.*$"
    canonical_regs = ARM64_REGS
    flag_names = ARM64_FLAGS
    callee_saved_regs = ARM64_CALLEE_SAVED
    return_regs = ARM64_RETURN_REGS
    arg_regs = ARM64_ARG_REGS
    caller_saved_regs = ARM64_CALLER_SAVED
    zero_reg = None  # xzr/wzr handled explicitly via None canonical reg

    def default_config(self) -> TargetConfig:
        return TargetConfig(
            triple="aarch64-unknown-linux-gnu",
            cpu="neoverse-v2",
            features=frozenset({"crc", "lse"}),
        )

    def fresh_state(self, prefix: str = "s0") -> ArchState:
        regs = {r: z3.BitVec(f"{prefix}_{r}", 64) for r in self.canonical_regs}
        flags = {f: z3.Bool(f"{prefix}_F_{f}") for f in self.flag_names}
        return ArchState(regs=regs, flags=flags)

    def _read_reg(self, state: ArchState, canon: str | None, width: int) -> z3.BitVecRef:
        if canon is None:
            return z3.BitVecVal(0, width)
        v = state.get_reg(canon)
        return v if width == 64 else z3.Extract(31, 0, v)

    def _write_reg(
        self, state: ArchState, canon: str | None, width: int, val: z3.BitVecRef
    ) -> None:
        if canon is None:
            return
        if width == 32:
            # Sail-ARMv8: writing Wd zero-extends into Xd<63:32> = 0.
            state.set_reg(canon, z3.ZeroExt(32, val))
        else:
            state.set_reg(canon, val)

    def parse_instruction(self, line: str) -> Instruction:
        clean = re.sub(self.comment_regex, "", line).strip()
        parts = clean.split(None, 1)
        mnem = parts[0].lower() if parts else ""
        ops = _split_operands(parts[1]) if len(parts) > 1 else ()
        req_feats = _ARM64_FEATURE_MAP.get(mnem, frozenset())

        # Control flow & memory classification
        if mnem == "ret":
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads=frozenset({"x30"}),
                is_return=True,
                is_branch=True,
                is_barrier=True,
            )
        if mnem in ("bl", "blr"):
            reads = set(self.arg_regs)
            if mnem == "blr" and ops:
                r = try_parse_reg(ops[0])
                if r and r[0]:
                    reads.add(r[0])
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads=frozenset(reads),
                writes=self.caller_saved_regs | frozenset({"x30"}),
                writes_flags=frozenset(ARM64_FLAGS),
                is_call=True,
                is_barrier=True,
                has_side_effect=True,
            )
        if mnem == "b" or mnem == "br":
            reads = _extract_regs_conservative(ops) if mnem == "br" else set()
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads=frozenset(reads),
                is_branch=True,
                is_barrier=True,
            )
        if mnem.startswith("b."):
            cc = mnem[2:]
            rflags = COND_FLAGS.get(cc, frozenset(ARM64_FLAGS))
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads_flags=rflags,
                is_branch=True,
                is_barrier=True,
            )
        if mnem in ("cbz", "cbnz", "tbz", "tbnz"):
            reads = _extract_regs_conservative(ops[:1])
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads=frozenset(reads),
                is_branch=True,
                is_barrier=True,
            )
        # Memory loads/stores/atomics/system/SIMD
        if (
            mnem.startswith(("ldr", "ldp", "ldur", "ldar", "ldxr", "ldaxr", "str", "stp", "stur", "stlr", "stxr", "stlxr", "cas", "swp", "ldadd", "adrp", "adr", "svc", "brk", "hlt", "dmb", "dsb", "isb", "mrs", "msr"))
            or any("[" in o or ":" in o or o.lower().startswith(("v", "q", "d", "s", "h", "b", "z", "p")) and re.match(r"^[vqdsbhzp]\d+", o.lower()) for o in ops)
        ):
            reads = _extract_regs_conservative(ops)
            writes: set[str] = set()
            if mnem.startswith(("ldr", "ldur", "ldar", "ldxr", "ldaxr", "adrp", "adr")) and ops:
                r = try_parse_reg(ops[0])
                if r and r[0]:
                    writes.add(r[0])
                    reads.discard(r[0])
                    # Re-add if also used inside address expression
                    reads |= _extract_regs_conservative(ops[1:])
            elif mnem.startswith("ldp") and len(ops) >= 2:
                for o in ops[:2]:
                    r = try_parse_reg(o)
                    if r and r[0]:
                        writes.add(r[0])
                        reads.discard(r[0])
                reads |= _extract_regs_conservative(ops[2:])
            # Pre/post-indexed writeback modifies base reg
            if any("!" in o for o in ops) or (
                len(ops) >= 3 and "[" in ops[-2] and ops[-1].startswith("#")
            ):
                for o in ops:
                    if "[" in o:
                        base_regs = _extract_regs_conservative([o])
                        writes |= base_regs
                        reads |= base_regs
            is_mem = mnem.startswith(("ldr", "ldp", "ldur", "ldar", "ldxr", "str", "stp", "stur", "stlr", "stxr", "cas", "swp", "ldadd"))
            return Instruction(
                raw=clean,
                mnemonic=mnem,
                operands=ops,
                reads=frozenset(reads),
                writes=frozenset(writes),
                required_features=req_feats,
                is_memory=is_mem,
                has_side_effect=not mnem.startswith(("adrp", "adr")),
                is_barrier=mnem.startswith(("svc", "brk", "hlt", "dmb", "dsb", "isb", "mrs", "msr")),
                modeled=False,
            )

        # Modeled integer/flag/bitfield instructions
        reads_s: set[str] = set()
        writes_s: set[str] = set()
        rflags_s: set[str] = set()
        wflags_s: set[str] = set()
        modeled = False

        if mnem == "nop":
            modeled = True
        elif mnem in ("cmp", "cmn", "tst"):
            for o in ops:
                r = try_parse_reg(o)
                if r and r[0]:
                    reads_s.add(r[0])
            wflags_s.update(ARM64_FLAGS)
            modeled = len(ops) in (2, 3) and try_parse_reg(ops[0]) is not None
        elif mnem in ("ccmp", "ccmn"):
            if len(ops) == 4:
                for o in ops[:2]:
                    r = try_parse_reg(o)
                    if r and r[0]:
                        reads_s.add(r[0])
                cc = ops[3].lower()
                rflags_s.update(COND_FLAGS.get(cc, ARM64_FLAGS))
                wflags_s.update(ARM64_FLAGS)
                modeled = try_parse_reg(ops[0]) is not None and cc in COND_FLAGS
        elif mnem in _MODELED_MNEMONICS and ops:
            dst = try_parse_reg(ops[0])
            if dst is not None:
                if dst[0] is not None:
                    writes_s.add(dst[0])
                # Instructions that ALSO read their destination register
                if mnem in ("movk", "bfi", "bfxil"):
                    if dst[0] is not None:
                        reads_s.add(dst[0])
                for o in ops[1:]:
                    r = try_parse_reg(o)
                    if r and r[0]:
                        reads_s.add(r[0])
                if mnem in ("adds", "subs", "negs", "ands", "bics"):
                    wflags_s.update(ARM64_FLAGS)
                if mnem in ("csel", "csinc", "csinv", "csneg"):
                    if len(ops) == 4 and ops[3].lower() in COND_FLAGS:
                        rflags_s.update(COND_FLAGS[ops[3].lower()])
                        modeled = True
                elif mnem in ("cset", "csetm"):
                    if len(ops) == 2 and ops[1].lower() in COND_FLAGS:
                        rflags_s.update(COND_FLAGS[ops[1].lower()])
                        modeled = True
                elif mnem in ("cinc", "cinv", "cneg"):
                    if len(ops) == 3 and ops[2].lower() in COND_FLAGS:
                        rflags_s.update(COND_FLAGS[ops[2].lower()])
                        modeled = True
                else:
                    modeled = True
        else:
            # Conservative fallback for unmodeled scalar/misc instructions
            reads_s = _extract_regs_conservative(ops)
            if ops:
                r = try_parse_reg(ops[0])
                if r and r[0]:
                    writes_s.add(r[0])

        return Instruction(
            raw=clean,
            mnemonic=mnem,
            operands=ops,
            reads=frozenset(reads_s),
            writes=frozenset(writes_s),
            reads_flags=frozenset(rflags_s),
            writes_flags=frozenset(wflags_s),
            required_features=req_feats,
            modeled=modeled,
        )

    def _validate_sp_legality(
        self, mnem: str, ops: tuple[str, ...], is_imm_or_ext: bool
    ) -> None:
        """Enforce Sail-ARMv8.5-A register-31 (SP vs XZR) encoding rules."""
        parsed = [try_parse_reg(o) for o in ops]
        if mnem == "mov" and len(ops) == 2:
            p0, p1 = parsed[0], parsed[1]
            if p0 and p0[2]:  # dst is sp
                if p1 is None or p1[0] is None:  # imm or xzr cannot mov to sp
                    raise UnsupportedInstruction("Illegal mov into SP")
            if p1 and p1[2]:  # src is sp
                if p0 is None or p0[0] is None:
                    raise UnsupportedInstruction("Illegal mov from SP to ZR")
            return
        if mnem in _SP_ALLOWED_ADD_SUB and is_imm_or_ext:
            # adds/subs/cmp/cmn: SP allowed as Rn only, NOT Rd!
            if mnem in ("adds", "subs") and parsed[0] and parsed[0][2]:
                raise UnsupportedInstruction(f"{mnem} cannot write SP")
            # For extended-register form, Rm cannot be SP
            if len(parsed) >= 3 and parsed[2] and parsed[2][2]:
                raise UnsupportedInstruction(f"{mnem} cannot use SP as Rm")
            if mnem in ("cmp", "cmn") and len(parsed) >= 2 and parsed[1] and parsed[1][2]:
                raise UnsupportedInstruction(f"{mnem} cannot use SP as Rm")
            return
        if mnem in _SP_ALLOWED_LOGIC_IMM_DST and is_imm_or_ext:
            # Logical immediate: SP allowed as Rd ONLY, NOT Rn!
            if len(parsed) >= 2 and parsed[1] and parsed[1][2]:
                raise UnsupportedInstruction(f"{mnem} immediate cannot read SP")
            return
        # All other instructions forbid SP completely
        for idx, p in enumerate(parsed):
            if p and p[2]:
                raise UnsupportedInstruction(
                    f"Illegal SP operand #{idx} in AArch64 instruction {mnem}"
                )

    def step(self, state: ArchState, insn: Instruction) -> ArchState:
        if not insn.modeled:
            raise UnsupportedInstruction(f"Unmodeled ARM64 instruction: {insn.raw}")
        st = state.copy()
        m = insn.mnemonic
        ops = insn.operands

        if m == "nop":
            return st

        # Helper to parse modifier on 3rd/4th operand
        def parse_rhs(
            src_tok: str,
            mod_tok: str | None,
            width: int,
            allow_ext: bool,
            allow_ror: bool = False,
        ) -> tuple[z3.BitVecRef, bool]:
            """Returns (rhs_bv, is_imm_or_ext_encoding)."""
            imm = parse_imm(src_tok)
            if imm is not None:
                if mod_tok is not None:
                    sm = _SHIFT_MOD_RE.match(mod_tok.lower())
                    if sm and sm.group(1) == "lsl":
                        imm = imm << int(sm.group(2))
                    else:
                        raise UnsupportedInstruction(f"Bad imm modifier: {mod_tok}")
                return z3.BitVecVal(imm & ((1 << width) - 1), width), True
            reg = parse_reg(src_tok)
            if mod_tok is None:
                if reg[1] != width:
                    raise UnsupportedInstruction(f"Width mismatch: {insn.raw}")
                # Unshifted register form of add/sub/adds/subs/cmp/cmn can use
                # the extended-register encoding (uxtx #0) which permits SP as Rn/Rd!
                return self._read_reg(st, reg[0], width), allow_ext
            ml = mod_tok.lower()
            sm = _SHIFT_MOD_RE.match(ml)
            if sm:
                kind, amt = sm.group(1), int(sm.group(2))
                if kind == "ror" and not allow_ror:
                    raise UnsupportedInstruction(f"ror not allowed in {m}")
                if reg[1] != width:
                    raise UnsupportedInstruction(f"Shift reg width mismatch: {insn.raw}")
                # Sail-ARMv8: in ADD/SUB(extended), lsl #0..#4 is a legal alias
                # for uxtx/uxtw #0..#4 when Rn or Rd is SP!
                is_ext_alias = allow_ext and kind == "lsl" and 0 <= amt <= 4
                return _apply_shift(self._read_reg(st, reg[0], width), kind, amt, width), is_ext_alias
            em = _EXT_MOD_RE.match(ml)
            if em and allow_ext:
                ext_kind = em.group(1)
                sh = int(em.group(2)) if em.group(2) else 0
                raw64 = self._read_reg(st, reg[0], 64)
                return _apply_extend(raw64, ext_kind, sh, width), True
            raise UnsupportedInstruction(f"Unsupported modifier {mod_tok!r} in {insn.raw}")

        # --- Data movement ---
        if m == "mov":
            if len(ops) != 2:
                raise UnsupportedInstruction(insn.raw)
            dst = parse_reg(ops[0])
            self._validate_sp_legality(m, ops, True)
            imm = parse_imm(ops[1])
            if imm is not None:
                val = z3.BitVecVal(imm & ((1 << dst[1]) - 1), dst[1])
            else:
                src = parse_reg(ops[1])
                if src[1] != dst[1]:
                    raise UnsupportedInstruction(f"mov width mismatch: {insn.raw}")
                val = self._read_reg(st, src[0], dst[1])
            self._write_reg(st, dst[0], dst[1], val)
            return st

        if m in ("movz", "movn", "movk"):
            if len(ops) not in (2, 3):
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            dst = parse_reg(ops[0])
            w = dst[1]
            imm = parse_imm(ops[1])
            if imm is None or not (0 <= imm <= 0xFFFF):
                raise UnsupportedInstruction(insn.raw)
            sh = 0
            if len(ops) == 3:
                sm = _SHIFT_MOD_RE.match(ops[2].lower())
                if not sm or sm.group(1) != "lsl":
                    raise UnsupportedInstruction(insn.raw)
                sh = int(sm.group(2))
                if sh not in ((0, 16, 32, 48) if w == 64 else (0, 16)):
                    raise UnsupportedInstruction(insn.raw)
            if m == "movz":
                res = z3.BitVecVal((imm << sh) & ((1 << w) - 1), w)
            elif m == "movn":
                res = z3.BitVecVal((~(imm << sh)) & ((1 << w) - 1), w)
            else:  # movk
                old = self._read_reg(st, dst[0], w)
                clear_mask = ~((0xFFFF << sh)) & ((1 << w) - 1)
                res = (old & z3.BitVecVal(clear_mask, w)) | z3.BitVecVal(imm << sh, w)
            self._write_reg(st, dst[0], w, res)
            return st

        if m == "mvn":
            if len(ops) not in (2, 3):
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            dst = parse_reg(ops[0])
            w = dst[1]
            rhs, _ = parse_rhs(ops[1], ops[2] if len(ops) == 3 else None, w, False, True)
            self._write_reg(st, dst[0], w, ~rhs)
            return st

        # --- Add / Sub / Cmp / Cmn / Neg ---
        if m in ("add", "adds", "sub", "subs"):
            if len(ops) not in (3, 4):
                raise UnsupportedInstruction(insn.raw)
            dst = parse_reg(ops[0])
            rn = parse_reg(ops[1])
            w = dst[1]
            if rn[1] != w:
                raise UnsupportedInstruction(f"Width mismatch: {insn.raw}")
            rhs, is_imm_or_ext = parse_rhs(
                ops[2], ops[3] if len(ops) == 4 else None, w, True, False
            )
            self._validate_sp_legality(m, ops, is_imm_or_ext)
            lhs = self._read_reg(st, rn[0], w)
            if m in ("sub", "subs"):
                res, nf, zf, cf, vf = _add_with_carry(lhs, ~rhs, 1, w)
            else:
                res, nf, zf, cf, vf = _add_with_carry(lhs, rhs, 0, w)
            self._write_reg(st, dst[0], w, res)
            if m in ("adds", "subs"):
                st.set_flag("N", nf)
                st.set_flag("Z", zf)
                st.set_flag("C", cf)
                st.set_flag("V", vf)
            return st

        if m in ("neg", "negs"):
            if len(ops) not in (2, 3):
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            dst = parse_reg(ops[0])
            w = dst[1]
            rhs, _ = parse_rhs(ops[1], ops[2] if len(ops) == 3 else None, w, False, False)
            res, nf, zf, cf, vf = _add_with_carry(z3.BitVecVal(0, w), ~rhs, 1, w)
            self._write_reg(st, dst[0], w, res)
            if m == "negs":
                st.set_flag("N", nf)
                st.set_flag("Z", zf)
                st.set_flag("C", cf)
                st.set_flag("V", vf)
            return st

        if m in ("cmp", "cmn"):
            if len(ops) not in (2, 3):
                raise UnsupportedInstruction(insn.raw)
            rn = parse_reg(ops[0])
            w = rn[1]
            rhs, is_imm_or_ext = parse_rhs(
                ops[1], ops[2] if len(ops) == 3 else None, w, True, False
            )
            self._validate_sp_legality(m, ops, is_imm_or_ext)
            lhs = self._read_reg(st, rn[0], w)
            if m == "cmp":
                _, nf, zf, cf, vf = _add_with_carry(lhs, ~rhs, 1, w)
            else:
                _, nf, zf, cf, vf = _add_with_carry(lhs, rhs, 0, w)
            st.set_flag("N", nf)
            st.set_flag("Z", zf)
            st.set_flag("C", cf)
            st.set_flag("V", vf)
            return st

        if m in ("ccmp", "ccmn"):
            if len(ops) != 4:
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            rn = parse_reg(ops[0])
            w = rn[1]
            imm2 = parse_imm(ops[1])
            if imm2 is not None:
                rhs = z3.BitVecVal(imm2 & ((1 << w) - 1), w)
            else:
                rm = parse_reg(ops[1])
                if rm[1] != w:
                    raise UnsupportedInstruction(insn.raw)
                rhs = self._read_reg(st, rm[0], w)
            nzcv = parse_imm(ops[2])
            if nzcv is None or not (0 <= nzcv <= 15):
                raise UnsupportedInstruction(insn.raw)
            cond = _condition_holds(ops[3], st)
            lhs = self._read_reg(st, rn[0], w)
            if m == "ccmp":
                _, nf, zf, cf, vf = _add_with_carry(lhs, ~rhs, 1, w)
            else:
                _, nf, zf, cf, vf = _add_with_carry(lhs, rhs, 0, w)
            st.set_flag("N", z3.If(cond, nf, z3.BoolVal(bool((nzcv >> 3) & 1))))
            st.set_flag("Z", z3.If(cond, zf, z3.BoolVal(bool((nzcv >> 2) & 1))))
            st.set_flag("C", z3.If(cond, cf, z3.BoolVal(bool((nzcv >> 1) & 1))))
            st.set_flag("V", z3.If(cond, vf, z3.BoolVal(bool(nzcv & 1))))
            return st

        # --- Logical ---
        if m in ("and", "ands", "orr", "eor", "bic", "bics", "orn", "eon"):
            if len(ops) not in (3, 4):
                raise UnsupportedInstruction(insn.raw)
            dst = parse_reg(ops[0])
            rn = parse_reg(ops[1])
            w = dst[1]
            if rn[1] != w:
                raise UnsupportedInstruction(insn.raw)
            rhs, is_imm = parse_rhs(
                ops[2], ops[3] if len(ops) == 4 else None, w, False, True
            )
            if is_imm and m in ("bic", "bics", "orn", "eon"):
                raise UnsupportedInstruction(f"{m} has no immediate form")
            self._validate_sp_legality(m, ops, is_imm)
            lhs = self._read_reg(st, rn[0], w)
            if m in ("and", "ands"):
                res = lhs & rhs
            elif m == "orr":
                res = lhs | rhs
            elif m == "eor":
                res = lhs ^ rhs
            elif m in ("bic", "bics"):
                res = lhs & (~rhs)
            elif m == "orn":
                res = lhs | (~rhs)
            else:  # eon
                res = lhs ^ (~rhs)
            self._write_reg(st, dst[0], w, res)
            if m in ("ands", "bics"):
                # Sail-ARMv8: logical flag-setting clears C=0, V=0!
                st.set_flag("N", z3.Extract(w - 1, w - 1, res) == z3.BitVecVal(1, 1))
                st.set_flag("Z", res == z3.BitVecVal(0, w))
                st.set_flag("C", z3.BoolVal(False))
                st.set_flag("V", z3.BoolVal(False))
            return st

        if m == "tst":
            if len(ops) not in (2, 3):
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            rn = parse_reg(ops[0])
            w = rn[1]
            rhs, _ = parse_rhs(
                ops[1], ops[2] if len(ops) == 3 else None, w, False, True
            )
            res = self._read_reg(st, rn[0], w) & rhs
            st.set_flag("N", z3.Extract(w - 1, w - 1, res) == z3.BitVecVal(1, 1))
            st.set_flag("Z", res == z3.BitVecVal(0, w))
            st.set_flag("C", z3.BoolVal(False))
            st.set_flag("V", z3.BoolVal(False))
            return st

        # --- Shifts & Rotates ---
        if m in ("lsl", "lsr", "asr", "ror"):
            if len(ops) != 3:
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            dst = parse_reg(ops[0])
            rn = parse_reg(ops[1])
            w = dst[1]
            if rn[1] != w:
                raise UnsupportedInstruction(insn.raw)
            lhs = self._read_reg(st, rn[0], w)
            imm = parse_imm(ops[2])
            if imm is not None:
                res = _apply_shift(lhs, m, imm, w)
            else:
                rm = parse_reg(ops[2])
                if rm[1] != w:
                    raise UnsupportedInstruction(insn.raw)
                sh = _bv_mask_shift(self._read_reg(st, rm[0], w), w)
                if m == "lsl":
                    res = lhs << sh
                elif m == "lsr":
                    res = z3.LShR(lhs, sh)
                elif m == "asr":
                    res = lhs >> sh
                else:
                    res = _bv_ror(lhs, sh, w)
            self._write_reg(st, dst[0], w, res)
            return st

        # --- Bitfields & Extensions ---
        if m in ("ubfx", "sbfx", "ubfiz", "sbfiz", "bfi", "bfxil"):
            if len(ops) != 4:
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            dst = parse_reg(ops[0])
            rn = parse_reg(ops[1])
            w = dst[1]
            if rn[1] != w:
                raise UnsupportedInstruction(insn.raw)
            lsb = parse_imm(ops[2])
            bf_w = parse_imm(ops[3])
            if lsb is None or bf_w is None or bf_w < 1 or lsb < 0 or lsb + bf_w > w:
                raise UnsupportedInstruction(insn.raw)
            src = self._read_reg(st, rn[0], w)
            if m == "ubfx":
                bits = z3.Extract(lsb + bf_w - 1, lsb, src)
                res = bits if bf_w == w else z3.ZeroExt(w - bf_w, bits)
            elif m == "sbfx":
                bits = z3.Extract(lsb + bf_w - 1, lsb, src)
                res = bits if bf_w == w else z3.SignExt(w - bf_w, bits)
            elif m == "ubfiz":
                bits = z3.Extract(bf_w - 1, 0, src)
                ext = bits if bf_w == w else z3.ZeroExt(w - bf_w, bits)
                res = ext << z3.BitVecVal(lsb, w)
            elif m == "sbfiz":
                bits = z3.Extract(bf_w - 1, 0, src)
                ext = bits if bf_w == w else z3.SignExt(w - bf_w, bits)
                res = ext << z3.BitVecVal(lsb, w)
            elif m == "bfi":
                old = self._read_reg(st, dst[0], w)
                mask = ((1 << bf_w) - 1) << lsb
                bits = z3.Extract(bf_w - 1, 0, src)
                ext = bits if bf_w == w else z3.ZeroExt(w - bf_w, bits)
                res = (old & z3.BitVecVal((~mask) & ((1 << w) - 1), w)) | (
                    ext << z3.BitVecVal(lsb, w)
                )
            else:  # bfxil
                old = self._read_reg(st, dst[0], w)
                mask = (1 << bf_w) - 1
                bits = z3.Extract(lsb + bf_w - 1, lsb, src)
                ext = bits if bf_w == w else z3.ZeroExt(w - bf_w, bits)
                res = (old & z3.BitVecVal((~mask) & ((1 << w) - 1), w)) | ext
            self._write_reg(st, dst[0], w, res)
            return st

        if m == "extr":
            if len(ops) != 4:
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            dst = parse_reg(ops[0])
            rn = parse_reg(ops[1])
            rm = parse_reg(ops[2])
            w = dst[1]
            if rn[1] != w or rm[1] != w:
                raise UnsupportedInstruction(insn.raw)
            lsb = parse_imm(ops[3])
            if lsb is None or not (0 <= lsb < w):
                raise UnsupportedInstruction(insn.raw)
            cat = z3.Concat(self._read_reg(st, rn[0], w), self._read_reg(st, rm[0], w))
            res = z3.Extract(lsb + w - 1, lsb, cat)
            self._write_reg(st, dst[0], w, res)
            return st

        if m in ("uxtb", "uxth", "uxtw", "sxtb", "sxth", "sxtw"):
            if len(ops) != 2:
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            dst = parse_reg(ops[0])
            rn = parse_reg(ops[1])
            w = dst[1]
            raw64 = self._read_reg(st, rn[0], 64)
            res = _apply_extend(raw64, m, 0, w)
            self._write_reg(st, dst[0], w, res)
            return st

        # --- Multiply ---
        if m in ("mul", "mneg"):
            if len(ops) != 3:
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            dst, rn, rm = parse_reg(ops[0]), parse_reg(ops[1]), parse_reg(ops[2])
            w = dst[1]
            if rn[1] != w or rm[1] != w:
                raise UnsupportedInstruction(insn.raw)
            prod = self._read_reg(st, rn[0], w) * self._read_reg(st, rm[0], w)
            res = -prod if m == "mneg" else prod
            self._write_reg(st, dst[0], w, res)
            return st

        if m in ("madd", "msub"):
            if len(ops) != 4:
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            dst, rn, rm, ra = (
                parse_reg(ops[0]),
                parse_reg(ops[1]),
                parse_reg(ops[2]),
                parse_reg(ops[3]),
            )
            w = dst[1]
            if rn[1] != w or rm[1] != w or ra[1] != w:
                raise UnsupportedInstruction(insn.raw)
            prod = self._read_reg(st, rn[0], w) * self._read_reg(st, rm[0], w)
            acc = self._read_reg(st, ra[0], w)
            res = (acc + prod) if m == "madd" else (acc - prod)
            self._write_reg(st, dst[0], w, res)
            return st

        # --- Conditional Select / Set ---
        if m in ("csel", "csinc", "csinv", "csneg"):
            if len(ops) != 4:
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            dst, rn, rm = parse_reg(ops[0]), parse_reg(ops[1]), parse_reg(ops[2])
            w = dst[1]
            if rn[1] != w or rm[1] != w:
                raise UnsupportedInstruction(insn.raw)
            cond = _condition_holds(ops[3], st)
            a = self._read_reg(st, rn[0], w)
            b = self._read_reg(st, rm[0], w)
            if m == "csinc":
                b = b + z3.BitVecVal(1, w)
            elif m == "csinv":
                b = ~b
            elif m == "csneg":
                b = -b
            self._write_reg(st, dst[0], w, z3.If(cond, a, b))
            return st

        if m in ("cset", "csetm"):
            if len(ops) != 2:
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            dst = parse_reg(ops[0])
            w = dst[1]
            cond = _condition_holds(ops[1], st)
            true_v = z3.BitVecVal(1 if m == "cset" else ((1 << w) - 1), w)
            self._write_reg(st, dst[0], w, z3.If(cond, true_v, z3.BitVecVal(0, w)))
            return st

        if m in ("cinc", "cinv", "cneg"):
            if len(ops) != 3:
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            dst, rn = parse_reg(ops[0]), parse_reg(ops[1])
            w = dst[1]
            if rn[1] != w:
                raise UnsupportedInstruction(insn.raw)
            cond = _condition_holds(ops[2], st)
            v = self._read_reg(st, rn[0], w)
            alt = v + z3.BitVecVal(1, w) if m == "cinc" else (~v if m == "cinv" else -v)
            self._write_reg(st, dst[0], w, z3.If(cond, alt, v))
            return st

        # --- Bit manipulation & CSSC ---
        if m in ("rev", "rev16", "rev32", "rbit", "clz", "cnt", "ctz", "abs"):
            if len(ops) != 2:
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            dst, rn = parse_reg(ops[0]), parse_reg(ops[1])
            w = dst[1]
            if rn[1] != w:
                raise UnsupportedInstruction(insn.raw)
            v = self._read_reg(st, rn[0], w)
            if m == "rev":
                res = _bv_rev_bytes(v, w)
            elif m == "rev16":
                res = _bv_rev16(v, w)
            elif m == "rev32":
                if w != 64:
                    raise UnsupportedInstruction("rev32 requires 64-bit X registers")
                res = _bv_rev32(v)
            elif m == "rbit":
                res = _bv_rbit(v, w)
            elif m == "clz":
                res = _bv_clz(v, w)
            elif m == "cnt":
                res = _bv_popcount(v, w)
            elif m == "ctz":
                res = _bv_ctz(v, w)
            else:  # abs
                res = z3.If(v < z3.BitVecVal(0, w), -v, v)
            self._write_reg(st, dst[0], w, res)
            return st

        if m in ("smax", "smin", "umax", "umin"):
            if len(ops) != 3:
                raise UnsupportedInstruction(insn.raw)
            self._validate_sp_legality(m, ops, False)
            dst, rn = parse_reg(ops[0]), parse_reg(ops[1])
            w = dst[1]
            if rn[1] != w:
                raise UnsupportedInstruction(insn.raw)
            lhs = self._read_reg(st, rn[0], w)
            imm = parse_imm(ops[2])
            if imm is not None:
                rhs = z3.BitVecVal(imm & ((1 << w) - 1), w)
            else:
                rm = parse_reg(ops[2])
                if rm[1] != w:
                    raise UnsupportedInstruction(insn.raw)
                rhs = self._read_reg(st, rm[0], w)
            if m == "smax":
                res = z3.If(lhs > rhs, lhs, rhs)
            elif m == "smin":
                res = z3.If(lhs < rhs, lhs, rhs)
            elif m == "umax":
                res = z3.If(z3.UGT(lhs, rhs), lhs, rhs)
            else:
                res = z3.If(z3.ULT(lhs, rhs), lhs, rhs)
            self._write_reg(st, dst[0], w, res)
            return st

        raise UnsupportedInstruction(f"Unhandled ARM64 instruction: {insn.raw}")

    def estimate_cost(
        self, insns: Sequence[Instruction], config: TargetConfig
    ) -> tuple[int, float]:
        """Neoverse-V2 / modern AArch64 latency model (cycles)."""
        lat = 0.0
        for insn in insns:
            m = insn.mnemonic
            if m in ("mul", "madd", "msub", "mneg"):
                lat += 2.0
            elif m in ("add", "adds", "sub", "subs") and len(insn.operands) == 4:
                # Shifted/extended ALU is 1-2 cycles on Neoverse-V2, still beats 2 insns
                lat += 1.5
            elif m in ("and", "ands", "orr", "eor", "bic", "bics", "orn", "eon") and len(insn.operands) == 4:
                lat += 1.2
            elif m in ("nop",):
                lat += 0.25
            else:
                lat += 1.0
        return (len(insns), lat)

    def branch_targets(self, insn: Instruction) -> list[str]:
        m = insn.mnemonic
        if m == "b" or m.startswith("b."):
            if insn.operands:
                return [insn.operands[0]]
        if m in ("cbz", "cbnz") and len(insn.operands) == 2:
            return [insn.operands[1]]
        if m in ("tbz", "tbnz") and len(insn.operands) == 3:
            return [insn.operands[2]]
        return []

    def is_unconditional_jump(self, insn: Instruction) -> bool:
        return insn.mnemonic in ("b", "br", "ret")

    def propose_rewrites(
        self,
        block: Sequence[Instruction],
        live_after_regs: Sequence[frozenset[str]],
        live_after_flags: Sequence[frozenset[str]],
        config: TargetConfig,
    ) -> list[RewriteCandidate]:
        """Discover single-instruction, adjacent, and small-window AArch64 rewrites."""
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
            cands.append(
                RewriteCandidate(
                    rule_name=rule,
                    start_idx=start,
                    end_idx=end,
                    orig_insns=orig_slice,
                    new_asm=tuple(new_asm),
                    required_features=req,
                    live_out_regs=live_after_regs[end - 1],
                    live_out_flags=live_after_flags[end - 1],
                    verify_orig_asm=v_orig,
                    verify_new_asm=v_new,
                )
            )

        for i in range(n):
            i1 = block[i]
            if not i1.modeled:
                continue
            m1, o1 = i1.mnemonic, i1.operands

            # --- Single-instruction simplifications ---
            if m1 == "nop":
                emit("arm64_elim_nop", i, i + 1, ())
                continue
            if m1 == "mov" and len(o1) == 2 and o1[0].lower() == o1[1].lower():
                p0 = try_parse_reg(o1[0])
                # Note: mov w0, w0 zero-extends x0! Only identity for 64-bit x-reg!
                if p0 and p0[1] == 64:
                    emit("arm64_elim_self_mov64", i, i + 1, ())
                    continue
            if m1 in ("add", "sub", "orr", "eor", "lsl", "lsr", "asr", "ror") and len(o1) == 3:
                p0, p1 = try_parse_reg(o1[0]), try_parse_reg(o1[1])
                imm = parse_imm(o1[2])
                p2 = try_parse_reg(o1[2])
                if p0 and p1 and p0 == p1 and p0[1] == 64 and imm == 0:
                    emit("arm64_elim_identity_imm0", i, i + 1, ())
                    continue
                if m1 in ("add", "orr", "eor") and p0 and p0[1] == 64 and not p0[2]:
                    if (p1 and p1[0] is None and p2 == p0) or (p2 and p2[0] is None and p1 == p0):
                        emit("arm64_elim_identity_zr", i, i + 1, ())
                        continue
            if m1 == "csel" and len(o1) == 4 and o1[1].lower() == o1[2].lower():
                emit("arm64_csel_same_src", i, i + 1, (f"mov {o1[0]}, {o1[1]}",))

            # --- Pair / small-window (up to distance 4) discovery ---
            d1_tok = o1[0] if o1 else ""
            d1_p = try_parse_reg(d1_tok)
            if d1_p is None or d1_p[0] is None:
                # Special case: cmp/subs/adds followed by redundant cmp/tst
                if m1 in ("adds", "subs", "ands", "bics") and i + 1 < n:
                    pass
                continue
            d1_canon, d1_w, d1_sp = d1_p

            # Scan window j in [i+1, min(i+7, n)) for dataflow consumer of d1
            mid_writes: set[str] = set()
            mid_reads: set[str] = set()
            mid_writes_flags = False
            mid_reads_flags = False
            mid_has_unmodeled = False

            for j in range(i + 1, min(i + 7, n)):
                i2 = block[j]
                if i2.is_barrier or i2.is_branch or i2.is_call:
                    break
                if not i2.modeled:
                    # Allow skipping disjoint non-barrier memory/address insns
                    # if they do not read/write d1 or i1's sources or flags.
                    if (
                        d1_canon in i2.reads
                        or d1_canon in i2.writes
                        or bool(i1.reads & i2.writes)
                        or (bool(i1.writes_flags) and bool(i2.reads_flags or i2.writes_flags))
                        or (bool(i1.reads_flags) and bool(i2.writes_flags))
                    ):
                        break
                    mid_writes |= i2.writes
                    mid_reads |= i2.reads
                    mid_has_unmodeled = True
                    continue
                m2, o2 = i2.mnemonic, i2.operands
                mid = [ins.raw for ins in block[i + 1 : j]]
                d1_dead_after_j = d1_canon not in live_after_regs[j]
                d1_used_in_mid = d1_canon in mid_reads
                i1_srcs_clobbered_in_mid = bool(i1.reads & mid_writes)
                flags_clobbered_in_mid = mid_writes_flags or mid_reads_flags

                # Check if we can fold (i1, i2) keeping mid intact (placing fused insn at j)
                can_sink_i1_to_j = (
                    (not d1_used_in_mid)
                    and (not i1_srcs_clobbered_in_mid)
                    and (d1_canon not in mid_writes)
                    and (not i1.writes_flags or not flags_clobbered_in_mid)
                    and (not i1.reads_flags or not mid_writes_flags)
                )
                def emit_fused(rule: str, fused_insns: Sequence[str], req: frozenset[str] = frozenset()) -> None:
                    pv = ((i1.raw, i2.raw), tuple(fused_insns)) if mid_has_unmodeled else None
                    emit(rule, i, j + 1, (*mid, *fused_insns), req, pair_verify=pv)

                # 1. Redundant cmp #0 / tst after ALU -> flag-setting ALU (adds/subs/ands/bics/negs)
                if (
                    can_sink_i1_to_j
                    and j == i + 1
                    and m1 in ("add", "sub", "and", "bic", "neg")
                    and m2 in ("cmp", "tst")
                    and len(o2) == 2
                ):
                    p2_0 = try_parse_reg(o2[0])
                    if (
                        m2 == "cmp"
                        and p2_0 == d1_p
                        and parse_imm(o2[1]) == 0
                        and not d1_sp
                    ):
                        # Only propose if live flags are subset of {N, Z}
                        # (C and V differ between adds/subs/ands and cmp #0!)
                        if live_after_flags[j].issubset({"N", "Z"}):
                            fused = f"{m1}s {', '.join(o1)}"
                            emit(f"arm64_fuse_{m1}_cmp0", i, j + 1, (fused,))
                    elif (
                        m2 == "tst"
                        and m1 in ("and", "bic")
                        and p2_0 == d1_p
                        and try_parse_reg(o2[1]) == d1_p
                        and not d1_sp
                    ):
                        fused = f"{m1}s {', '.join(o1)}"
                        emit(f"arm64_fuse_{m1}_tst", i, j + 1, (fused,))

                # 1b. Exact sub d, a, b ; cmp a, b -> subs d, a, b (identical full NZCV!)
                # Guard: d must not alias a or b, otherwise cmp reads the updated d!
                if (
                    j == i + 1
                    and m1 == "sub"
                    and m2 == "cmp"
                    and len(o1) == 3
                    and len(o2) == 2
                    and not d1_sp
                    and d1_canon not in i1.reads
                    and o1[1].lower() == o2[0].lower()
                    and o1[2].lower() == o2[1].lower()
                ):
                    emit("arm64_fuse_sub_cmp_exact", i, j + 1, (f"subs {', '.join(o1)}",))

                # 1c. Exact and d, a, b ; tst a, b -> ands d, a, b (identical full NZCV!)
                if (
                    j == i + 1
                    and m1 == "and"
                    and m2 == "tst"
                    and len(o1) == 3
                    and len(o2) == 2
                    and not d1_sp
                    and d1_canon not in i1.reads
                    and o1[1].lower() == o2[0].lower()
                    and o1[2].lower() == o2[1].lower()
                ):
                    emit("arm64_fuse_and_tst_exact", i, j + 1, (f"ands {', '.join(o1)}",))

                # 1d. Redundant cmp #0 / tst right after adds/subs/ands/bics
                if (
                    j == i + 1
                    and m1 in ("adds", "subs", "ands", "bics")
                    and m2 in ("cmp", "tst")
                    and len(o2) == 2
                    and try_parse_reg(o2[0]) == d1_p
                ):
                    if (
                        m2 == "cmp"
                        and parse_imm(o2[1]) == 0
                        and live_after_flags[j].issubset({"N", "Z"})
                    ) or (
                        m2 == "tst"
                        and m1 in ("ands", "bics")
                        and try_parse_reg(o2[1]) == d1_p
                    ):
                        emit("arm64_elim_redundant_cmp", i, j + 1, (i1.raw,))

                # 2. Shifted-operand fusion: lsl/lsr/asr/ror #k + ALU/cmp/tst
                if (
                    can_sink_i1_to_j
                    and m1 in ("lsl", "lsr", "asr", "ror")
                    and len(o1) == 3
                    and parse_imm(o1[2]) is not None
                    and not d1_sp
                ):
                    sh_imm = parse_imm(o1[2])
                    src1 = o1[1]
                    src1_p = try_parse_reg(src1)
                    if src1_p and not src1_p[2] and 0 <= sh_imm < d1_w:
                        # Target consumer must not already have a shift/extend modifier
                        if (
                            m2 in ("add", "sub", "adds", "subs", "and", "ands", "orr", "eor", "bic", "bics", "orn", "eon")
                            and len(o2) == 3
                        ):
                            allow_ror = m2 in ("and", "ands", "orr", "eor", "bic", "bics", "orn", "eon")
                            if m1 != "ror" or allow_ror:
                                d2_p = try_parse_reg(o2[0])
                                a2_p = try_parse_reg(o2[1])
                                b2_p = try_parse_reg(o2[2])
                                no_sp = not (
                                    (d2_p and d2_p[2])
                                    or (a2_p and a2_p[2])
                                    or (b2_p and b2_p[2])
                                )
                                if no_sp and d2_p and (d1_dead_after_j or d2_p[0] == d1_canon):
                                    if b2_p == d1_p and a2_p is not None and a2_p != d1_p:
                                        fused = f"{m2} {o2[0]}, {o2[1]}, {src1}, {m1} #{sh_imm}"
                                        emit_fused(f"arm64_fuse_{m1}_{m2}", (fused,))
                                    elif (
                                        a2_p == d1_p
                                        and b2_p is not None
                                        and b2_p != d1_p
                                        and m2 in ("add", "adds", "and", "ands", "orr", "eor")
                                    ):
                                        fused = f"{m2} {o2[0]}, {o2[2]}, {src1}, {m1} #{sh_imm}"
                                        emit_fused(f"arm64_fuse_{m1}_{m2}_comm", (fused,))
                        elif m2 in ("cmp", "cmn", "tst") and len(o2) == 2:
                            allow_ror = m2 == "tst"
                            if m1 != "ror" or allow_ror:
                                a2_p = try_parse_reg(o2[0])
                                b2_p = try_parse_reg(o2[1])
                                if (
                                    d1_dead_after_j
                                    and a2_p
                                    and not a2_p[2]
                                    and b2_p == d1_p
                                    and a2_p != d1_p
                                ):
                                    fused = f"{m2} {o2[0]}, {src1}, {m1} #{sh_imm}"
                                    emit_fused(f"arm64_fuse_{m1}_{m2}", (fused,))

                # 3. Bitfield extraction: lsr #k + and #mask -> ubfx; lsl #a + lsr/asr #b -> ubfx/sbfx
                if can_sink_i1_to_j and m1 == "lsr" and m2 == "and" and len(o1) == 3 and len(o2) == 3:
                    k = parse_imm(o1[2])
                    mask = parse_imm(o2[2])
                    d2_p = try_parse_reg(o2[0])
                    if (
                        k is not None
                        and mask is not None
                        and mask > 0
                        and (mask & (mask + 1)) == 0
                        and try_parse_reg(o2[1]) == d1_p
                        and d2_p
                        and d2_p[1] == d1_w
                        and not d2_p[2]
                        and (d1_dead_after_j or d2_p[0] == d1_canon)
                    ):
                        bf_w = mask.bit_length()
                        if k + bf_w <= d1_w:
                            fused = f"ubfx {o2[0]}, {o1[1]}, #{k}, #{bf_w}"
                            emit_fused("arm64_fuse_lsr_and_ubfx", (fused,))

                if can_sink_i1_to_j and m1 == "lsl" and m2 in ("lsr", "asr") and len(o1) == 3 and len(o2) == 3:
                    a = parse_imm(o1[2])
                    b = parse_imm(o2[2])
                    d2_p = try_parse_reg(o2[0])
                    if (
                        a is not None
                        and b is not None
                        and b >= a
                        and b < d1_w
                        and try_parse_reg(o2[1]) == d1_p
                        and d2_p
                        and d2_p[1] == d1_w
                        and not d2_p[2]
                        and (d1_dead_after_j or d2_p[0] == d1_canon)
                    ):
                        lsb = b - a
                        bf_w = d1_w - b
                        op_bf = "ubfx" if m2 == "lsr" else "sbfx"
                        if bf_w >= 1 and lsb + bf_w <= d1_w:
                            fused = f"{op_bf} {o2[0]}, {o1[1]}, #{lsb}, #{bf_w}"
                            emit_fused(f"arm64_fuse_lsl_{m2}_{op_bf}", (fused,))

                # 4. Multiply-add/sub fusion: mul + add/sub/neg -> madd/msub/mneg
                if can_sink_i1_to_j and m1 == "mul" and len(o1) == 3:
                    if m2 in ("add", "sub") and len(o2) == 3:
                        d2_p = try_parse_reg(o2[0])
                        a2_p = try_parse_reg(o2[1])
                        b2_p = try_parse_reg(o2[2])
                        if (
                            d2_p
                            and d2_p[1] == d1_w
                            and not d2_p[2]
                            and (d1_dead_after_j or d2_p[0] == d1_canon)
                        ):
                            if m2 == "add" and a2_p == d1_p and b2_p and not b2_p[2] and b2_p != d1_p:
                                fused = f"madd {o2[0]}, {o1[1]}, {o1[2]}, {o2[2]}"
                                emit_fused("arm64_fuse_mul_add_madd", (fused,))
                            elif m2 == "add" and b2_p == d1_p and a2_p and not a2_p[2] and a2_p != d1_p:
                                fused = f"madd {o2[0]}, {o1[1]}, {o1[2]}, {o2[1]}"
                                emit_fused("arm64_fuse_mul_add_madd", (fused,))
                            elif m2 == "sub" and b2_p == d1_p and a2_p and not a2_p[2] and a2_p != d1_p:
                                fused = f"msub {o2[0]}, {o1[1]}, {o1[2]}, {o2[1]}"
                                emit_fused("arm64_fuse_mul_sub_msub", (fused,))
                    elif m2 == "neg" and len(o2) == 2:
                        d2_p = try_parse_reg(o2[0])
                        if (
                            d2_p
                            and d2_p[1] == d1_w
                            and not d2_p[2]
                            and try_parse_reg(o2[1]) == d1_p
                            and (d1_dead_after_j or d2_p[0] == d1_canon)
                        ):
                            fused = f"mneg {o2[0]}, {o1[1]}, {o1[2]}"
                            emit_fused("arm64_fuse_mul_neg_mneg", (fused,))

                # 5. Inverted bitwise fusion: mvn + and/ands/orr/eor -> bic/bics/orn/eon
                if can_sink_i1_to_j and m1 == "mvn" and len(o1) == 2:
                    inv_map = {"and": "bic", "ands": "bics", "orr": "orn", "eor": "eon"}
                    if m2 in inv_map and len(o2) == 3:
                        d2_p = try_parse_reg(o2[0])
                        a2_p = try_parse_reg(o2[1])
                        b2_p = try_parse_reg(o2[2])
                        if (
                            d2_p
                            and d2_p[1] == d1_w
                            and not d2_p[2]
                            and (d1_dead_after_j or d2_p[0] == d1_canon)
                        ):
                            if b2_p == d1_p and a2_p and not a2_p[2] and a2_p != d1_p:
                                fused = f"{inv_map[m2]} {o2[0]}, {o2[1]}, {o1[1]}"
                                emit_fused(f"arm64_fuse_mvn_{m2}", (fused,))
                            elif a2_p == d1_p and b2_p and not b2_p[2] and b2_p != d1_p:
                                fused = f"{inv_map[m2]} {o2[0]}, {o2[2]}, {o1[1]}"
                                emit_fused(f"arm64_fuse_mvn_{m2}", (fused,))

                # 6. Extended-register fusion: uxtb/uxth/uxtw/sxtb/sxth/sxtw + add/sub/adds/subs/cmp
                if can_sink_i1_to_j and m1 in ("uxtb", "uxth", "uxtw", "sxtb", "sxth", "sxtw") and len(o1) == 2:
                    if m2 in ("add", "sub", "adds", "subs") and len(o2) == 3:
                        d2_p = try_parse_reg(o2[0])
                        a2_p = try_parse_reg(o2[1])
                        b2_p = try_parse_reg(o2[2])
                        if d2_p and d2_p[1] == 64 and b2_p == d1_p and a2_p and a2_p != d1_p:
                            if d1_dead_after_j or d2_p[0] == d1_canon:
                                fused = f"{m2} {o2[0]}, {o2[1]}, {o1[1]}, {m1}"
                                emit_fused(f"arm64_fuse_{m1}_{m2}", (fused,))

                # 7. Redundant 32-bit zero-extension after W-reg write!
                if d1_w == 32 and not d1_sp and (not mid_writes or d1_canon not in mid_writes):
                    # uxtw xD, wD  or  mov wD, wD  or  and xD, xD, #0xffffffff
                    if (
                        m2 == "uxtw"
                        and len(o2) == 2
                        and try_parse_reg(o2[1]) == d1_p
                        and try_parse_reg(o2[0]) == (d1_canon, 64, False)
                    ):
                        emit("arm64_elim_redundant_uxtw", i, j + 1, (i1.raw, *mid))
                    elif (
                        m2 == "mov"
                        and len(o2) == 2
                        and try_parse_reg(o2[0]) == d1_p
                        and try_parse_reg(o2[1]) == d1_p
                    ):
                        emit("arm64_elim_redundant_mov_w32", i, j + 1, (i1.raw, *mid))
                    elif (
                        m2 == "and"
                        and len(o2) == 3
                        and try_parse_reg(o2[0]) == (d1_canon, 64, False)
                        and try_parse_reg(o2[1]) == (d1_canon, 64, False)
                        and parse_imm(o2[2]) == 0xFFFFFFFF
                    ):
                        emit("arm64_elim_redundant_and32", i, j + 1, (i1.raw, *mid))

                # 8. Chained add/sub immediate folding
                if (
                    can_sink_i1_to_j
                    and m1 in ("add", "sub")
                    and m2 in ("add", "sub")
                    and len(o1) == 3
                    and len(o2) == 3
                ):
                    c1, c2 = parse_imm(o1[2]), parse_imm(o2[2])
                    d2_p = try_parse_reg(o2[0])
                    if (
                        c1 is not None
                        and c2 is not None
                        and try_parse_reg(o2[1]) == d1_p
                        and d2_p
                        and d2_p[1] == d1_w
                        and (d1_dead_after_j or d2_p[0] == d1_canon)
                    ):
                        net = (c1 if m1 == "add" else -c1) + (c2 if m2 == "add" else -c2)
                        if net == 0:
                            if o2[0].lower() == o1[1].lower() and d1_w == 64:
                                emit_fused("arm64_fold_addsub_zero", ())
                            else:
                                emit_fused("arm64_fold_addsub_mov", (f"mov {o2[0]}, {o1[1]}",))
                        elif net > 0 and is_valid_addsub_imm(net):
                            emit_fused("arm64_fold_addsub_imm", (f"add {o2[0]}, {o1[1]}, #{net}",))
                        elif net < 0 and is_valid_addsub_imm(-net):
                            emit_fused("arm64_fold_addsub_imm", (f"sub {o2[0]}, {o1[1]}, #{-net}",))

                # 9. mov #imm + add/sub/cmp/and/orr/eor -> immediate form when encodable
                if can_sink_i1_to_j and m1 == "mov" and len(o1) == 2 and parse_imm(o1[1]) is not None:
                    imm = parse_imm(o1[1])
                    if m2 in ("add", "sub", "adds", "subs") and len(o2) == 3:
                        d2_p, a2_p, b2_p = try_parse_reg(o2[0]), try_parse_reg(o2[1]), try_parse_reg(o2[2])
                        if d2_p and (d1_dead_after_j or d2_p[0] == d1_canon):
                            if b2_p == d1_p and a2_p and a2_p != d1_p:
                                if is_valid_addsub_imm(imm):
                                    emit_fused(f"arm64_fold_mov_imm_{m2}", (f"{m2} {o2[0]}, {o2[1]}, #{imm}",))
                                elif imm < 0 and is_valid_addsub_imm(-imm) and m2 in ("add", "sub"):
                                    inv_op = "sub" if m2 == "add" else "add"
                                    emit_fused(f"arm64_fold_mov_negimm_{m2}", (f"{inv_op} {o2[0]}, {o2[1]}, #{-imm}",))
                            elif a2_p == d1_p and b2_p and b2_p != d1_p and m2 in ("add", "adds"):
                                if is_valid_addsub_imm(imm):
                                    emit_fused(f"arm64_fold_mov_imm_{m2}", (f"{m2} {o2[0]}, {o2[2]}, #{imm}",))
                    elif m2 in ("cmp", "cmn") and len(o2) == 2 and d1_dead_after_j:
                        a2_p, b2_p = try_parse_reg(o2[0]), try_parse_reg(o2[1])
                        if b2_p == d1_p and a2_p and a2_p != d1_p and is_valid_addsub_imm(imm):
                            emit_fused(f"arm64_fold_mov_imm_{m2}", (f"{m2} {o2[0]}, #{imm}",))
                    elif m2 in ("and", "ands", "orr", "eor") and len(o2) == 3:
                        d2_p, a2_p, b2_p = try_parse_reg(o2[0]), try_parse_reg(o2[1]), try_parse_reg(o2[2])
                        if (
                            d2_p
                            and is_valid_logical_imm(imm, d2_p[1])
                            and (d1_dead_after_j or d2_p[0] == d1_canon)
                        ):
                            if b2_p == d1_p and a2_p and a2_p != d1_p:
                                emit_fused(f"arm64_fold_mov_logimm_{m2}", (f"{m2} {o2[0]}, {o2[1]}, #{imm}",))
                            elif a2_p == d1_p and b2_p and b2_p != d1_p:
                                emit_fused(f"arm64_fold_mov_logimm_{m2}", (f"{m2} {o2[0]}, {o2[2]}, #{imm}",))

                # 10. Copy propagation: mov tmp, src ; op ..., tmp  AND  op tmp, ... ; mov d, tmp
                if (
                    can_sink_i1_to_j
                    and m1 == "mov"
                    and len(o1) == 2
                    and try_parse_reg(o1[1]) is not None
                ):
                    src1_tok = o1[1]
                    src1_p = try_parse_reg(src1_tok)
                    # Redundant round-trip mov: mov a, b ; mov b, a -> mov a, b
                    if (
                        m2 == "mov"
                        and len(o2) == 2
                        and try_parse_reg(o2[1]) == d1_p
                        and try_parse_reg(o2[0]) == src1_p
                        and d1_w == 64
                        and not mid_has_unmodeled
                    ):
                        emit("arm64_elim_roundtrip_mov", i, j + 1, (i1.raw, *mid))
                    elif (
                        m2 == "mov"
                        and len(o2) == 2
                        and try_parse_reg(o2[1]) == d1_p
                        and (d1_dead_after_j or try_parse_reg(o2[0])[0] == d1_canon)
                    ):
                        emit_fused("arm64_copy_prop_mov_mov", (f"mov {o2[0]}, {src1_tok}",))
                    elif (
                        m2 in ("add", "sub", "adds", "subs", "and", "ands", "orr", "eor", "bic", "orn", "eon", "lsl", "lsr", "asr", "ror", "cmp", "tst", "csel", "csinc", "csinv", "csneg")
                        and d1_w == 64
                    ):
                        d2_p = try_parse_reg(o2[0]) if m2 not in ("cmp", "tst") else None
                        if d1_dead_after_j or (d2_p and d2_p[0] == d1_canon):
                            # Replace operand(s) matching d1 with src1
                            start_op = 0 if m2 in ("cmp", "tst") else 1
                            new_ops = list(o2)
                            changed = False
                            for k_op in range(start_op, len(new_ops)):
                                if try_parse_reg(new_ops[k_op]) == d1_p:
                                    new_ops[k_op] = src1_tok
                                    changed = True
                            if changed:
                                emit_fused(f"arm64_copy_prop_{m2}", (f"{m2} {', '.join(new_ops)}",))

                # Direct-destination fusion: op tmp, ... ; mov d, tmp -> op d, ...
                if (
                    can_sink_i1_to_j
                    and m2 == "mov"
                    and len(o2) == 2
                    and m1 in ("add", "sub", "adds", "subs", "and", "ands", "orr", "eor", "bic", "orn", "eon", "lsl", "lsr", "asr", "ror", "ubfx", "sbfx", "mul", "madd", "msub", "csel", "cset")
                ):
                    d2_p = try_parse_reg(o2[0])
                    if (
                        d2_p
                        and not d2_p[2]
                        and d2_p[1] == d1_w
                        and try_parse_reg(o2[1]) == d1_p
                        and d1_dead_after_j
                        and d2_p[0] != d1_canon
                        and (d2_p[0] not in mid_reads and d2_p[0] not in mid_writes)
                    ):
                        new_o1 = (o2[0],) + o1[1:]
                        emit_fused("arm64_direct_dst_mov", (f"{m1} {', '.join(new_o1)}",))

                # 11. cset w, cc ; eor w, w, #1 -> cset w, inv(cc)
                if (
                    can_sink_i1_to_j
                    and m1 == "cset"
                    and m2 == "eor"
                    and len(o1) == 2
                    and len(o2) == 3
                ):
                    cc = o1[1].lower()
                    d2_p = try_parse_reg(o2[0])
                    if (
                        cc in COND_INVERT
                        and try_parse_reg(o2[1]) == d1_p
                        and parse_imm(o2[2]) == 1
                        and d2_p
                        and d2_p[1] == d1_w
                        and (d1_dead_after_j or d2_p[0] == d1_canon)
                    ):
                        emit_fused("arm64_invert_cset", (f"cset {o2[0]}, {COND_INVERT[cc]}",))

                # Update mid-slice hazards; stop if d1 is redefined
                mid_writes |= i2.writes
                mid_reads |= i2.reads
                if i2.writes_flags:
                    mid_writes_flags = True
                if i2.reads_flags:
                    mid_reads_flags = True
                if d1_canon in i2.writes:
                    break

        return cands
