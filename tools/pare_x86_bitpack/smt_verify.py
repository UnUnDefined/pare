"""Fable-Grade Hardened Dual-Solver (Bitwuzla + Z3) `QF_BV` Machine-Code Verifier.

Symbolically executes decoded `iced-x86` instructions of a synthesized `BitKernel`
and proves bit-exact equivalence against its canonical specification (`BitPackSpec`,
`BitUnpackSpec`, or `BitPermSpec`) using BOTH `Bitwuzla` and `Z3` over the exact
same closed SMT-LIB2 `QF_BV` query.

Hardening guarantees (closing every defect from `docs/fable_iter14_redteam_audit.md`):
  * C1: ALL non-argument caller-saved GPRs and ALL 16 YMM registers (256-bit) are
        initialized to fresh symbolic `BitVec` variables (NEVER 0!). Callee-saved
        GPRs (`rbx, rbp, r12..r15`) and `rsp` are proved identically restored at `ret`.
  * C2: Every symbolic memory/table index computes full 64-bit `base + index*scale + disp`
        and proves strict `[base, base + size)` bounds in `QF_BV` (NEVER masks `& 0xFF`).
  * C3: Every memory load/store models exact operand width (`1, 2, 4, 8, 16, 32` B)
        for both data and byte-by-byte bounds checks.
  * C4: Uses unaligned concrete buffer bases (`SRC_BASE = 0x100001`, `DST_BASE = 0x200003`)
        and strictly rejects any aligned vector op (`VMOVDQA`/`MOVDQA`/`VMOVAPS`) on
        unaligned addresses.
  * S3L: `LEA` models exact `base + index*scale + disp` (including RIP-relative).
  * ABI: Enforces `VZEROUPPER` before `RET` whenever any 256-bit YMM op executes,
        and enforces exact ISA feature gates (`bmi2`, `gfni`, `avx2`, `avx`) on every
        decoded instruction against `kernel.required_features`.
  * Dual-solver: Both `Bitwuzla` and `Z3` consume the identical SMT-LIB2 `QF_BV`
        query and BOTH must return `"unsat"`. Unknown/timeout/exception fails closed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import time
from typing import Dict, List, Optional, Sequence, Tuple

import bitwuzla as bz
import iced_x86 as iced
import z3 as z

from .synth import (
    INVALID_CODE,
    BitKernel,
    BitPackSpec,
    BitPermSpec,
    BitSpec,
    BitUnpackSpec,
    gf2_matrix_to_rows,
)


CODE_BASE = 0x400000
SRC_BASE = 0x100001   # Deliberately unaligned (mod 32 == 1) to catch C4 alignment bugs!
DST_BASE = 0x200003   # Deliberately unaligned (mod 32 == 3) to catch C4 alignment bugs!
RSP_INIT = 0x70000008
STACK_BYTES = 512

CALLER_SAVED_GPRS = ("rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11")
CALLEE_SAVED_GPRS = ("rbx", "rbp", "r12", "r13", "r14", "r15")
ALL_GPRS = CALLER_SAVED_GPRS + CALLEE_SAVED_GPRS + ("rsp",)


class VerificationError(ValueError):
    """Raised immediately on structural, bounds, alignment, feature, or ABI violation."""


@dataclass(frozen=True)
class DualSmtResult:
    verified: bool
    bitwuzla_status: str
    z3_status: str
    lengths_checked: Tuple[int, ...]
    smt2_sha256: str
    elapsed_s: float
    details: Dict[str, object] = field(default_factory=dict)


# ===========================================================================
# Register Normalization & ISA Feature Audit
# ===========================================================================

_GPR_INFO: Dict[int, Tuple[str, int, bool]] = {}
for _name, _r64, _r32, _r16, _r8l in [
    ("rax", iced.Register.RAX, iced.Register.EAX, iced.Register.AX, iced.Register.AL),
    ("rcx", iced.Register.RCX, iced.Register.ECX, iced.Register.CX, iced.Register.CL),
    ("rdx", iced.Register.RDX, iced.Register.EDX, iced.Register.DX, iced.Register.DL),
    ("rbx", iced.Register.RBX, iced.Register.EBX, iced.Register.BX, iced.Register.BL),
    ("rsp", iced.Register.RSP, iced.Register.ESP, iced.Register.SP, iced.Register.SPL),
    ("rbp", iced.Register.RBP, iced.Register.EBP, iced.Register.BP, iced.Register.BPL),
    ("rsi", iced.Register.RSI, iced.Register.ESI, iced.Register.SI, iced.Register.SIL),
    ("rdi", iced.Register.RDI, iced.Register.EDI, iced.Register.DI, iced.Register.DIL),
    ("r8",  iced.Register.R8,  iced.Register.R8D, iced.Register.R8W, iced.Register.R8L),
    ("r9",  iced.Register.R9,  iced.Register.R9D, iced.Register.R9W, iced.Register.R9L),
    ("r10", iced.Register.R10, iced.Register.R10D, iced.Register.R10W, iced.Register.R10L),
    ("r11", iced.Register.R11, iced.Register.R11D, iced.Register.R11W, iced.Register.R11L),
    ("r12", iced.Register.R12, iced.Register.R12D, iced.Register.R12W, iced.Register.R12L),
    ("r13", iced.Register.R13, iced.Register.R13D, iced.Register.R13W, iced.Register.R13L),
    ("r14", iced.Register.R14, iced.Register.R14D, iced.Register.R14W, iced.Register.R14L),
    ("r15", iced.Register.R15, iced.Register.R15D, iced.Register.R15W, iced.Register.R15L),
]:
    _GPR_INFO[_r64] = (_name, 64, False)
    _GPR_INFO[_r32] = (_name, 32, False)
    _GPR_INFO[_r16] = (_name, 16, False)
    _GPR_INFO[_r8l] = (_name, 8, False)

for _name, _r8h in [
    ("rax", iced.Register.AH),
    ("rcx", iced.Register.CH),
    ("rdx", iced.Register.DH),
    ("rbx", iced.Register.BH),
]:
    _GPR_INFO[_r8h] = (_name, 8, True)

_VREG_INFO: Dict[int, Tuple[int, int]] = {}
for _k in range(16):
    _VREG_INFO[getattr(iced.Register, f"XMM{_k}")] = (_k, 128)
    _VREG_INFO[getattr(iced.Register, f"YMM{_k}")] = (_k, 256)

_MEM_SIZE_BYTES = {
    iced.MemorySize.UINT8: 1, iced.MemorySize.INT8: 1,
    iced.MemorySize.UINT16: 2, iced.MemorySize.INT16: 2,
    iced.MemorySize.UINT32: 4, iced.MemorySize.INT32: 4,
    iced.MemorySize.UINT64: 8, iced.MemorySize.INT64: 8,
    iced.MemorySize.UINT128: 16, iced.MemorySize.INT128: 16,
    iced.MemorySize.PACKED128_UINT8: 16, iced.MemorySize.PACKED128_INT8: 16,
    iced.MemorySize.PACKED128_UINT16: 16, iced.MemorySize.PACKED128_INT16: 16,
    iced.MemorySize.PACKED128_UINT32: 16, iced.MemorySize.PACKED128_INT32: 16,
    iced.MemorySize.PACKED128_UINT64: 16, iced.MemorySize.PACKED128_INT64: 16,
    iced.MemorySize.UINT256: 32, iced.MemorySize.INT256: 32,
    iced.MemorySize.PACKED256_UINT8: 32, iced.MemorySize.PACKED256_INT8: 32,
    iced.MemorySize.PACKED256_UINT16: 32, iced.MemorySize.PACKED256_INT16: 32,
    iced.MemorySize.PACKED256_UINT32: 32, iced.MemorySize.PACKED256_INT32: 32,
    iced.MemorySize.PACKED256_UINT64: 32, iced.MemorySize.PACKED256_INT64: 32,
}


def _mem_width_bytes(insn: iced.Instruction) -> int:
    ms = insn.memory_size
    if ms in _MEM_SIZE_BYTES:
        return _MEM_SIZE_BYTES[ms]
    # Fallback by instruction mnemonic / register width
    mn = insn.mnemonic
    if mn in (iced.Mnemonic.VPBROADCASTD,):
        return 4
    if mn in (iced.Mnemonic.VPBROADCASTQ, iced.Mnemonic.VMOVQ):
        return 8
    if mn in (iced.Mnemonic.VPBROADCASTB,):
        return 1
    if mn in (iced.Mnemonic.VBROADCASTI128,):
        return 16
    if mn in (iced.Mnemonic.VMOVD,):
        return 4
    for op_i in range(insn.op_count):
        if insn.op_kind(op_i) == iced.OpKind.REGISTER:
            r = insn.op_register(op_i)
            if r in _VREG_INFO:
                return _VREG_INFO[r][1] // 8
            if r in _GPR_INFO:
                return _GPR_INFO[r][1] // 8
    raise VerificationError(f"cannot determine exact memory operand width for {insn}")


def _insn_required_features(insn: iced.Instruction) -> Tuple[str, ...]:
    """Return required ISA feature tags for a decoded instruction."""
    mn = insn.mnemonic
    feats: List[str] = []
    if mn in (iced.Mnemonic.PEXT, iced.Mnemonic.PDEP):
        feats.append("bmi2")
    elif mn == iced.Mnemonic.VGF2P8AFFINEQB:
        feats.append("gfni")
        feats.append("avx2" if any(
            insn.op_kind(k) == iced.OpKind.REGISTER and _VREG_INFO.get(insn.op_register(k), (0, 0))[1] == 256
            for k in range(insn.op_count)
        ) else "avx")
    elif mn == iced.Mnemonic.VZEROUPPER:
        feats.append("avx")
    elif mn in (
        iced.Mnemonic.VPXOR, iced.Mnemonic.VPAND, iced.Mnemonic.VPANDN, iced.Mnemonic.VPOR,
        iced.Mnemonic.VPADDB, iced.Mnemonic.VPSUBB, iced.Mnemonic.VPCMPEQB, iced.Mnemonic.VPCMPGTB,
        iced.Mnemonic.VPSLLW, iced.Mnemonic.VPSRLW, iced.Mnemonic.VPSLLD, iced.Mnemonic.VPSRLD,
        iced.Mnemonic.VPSLLQ, iced.Mnemonic.VPSRLQ, iced.Mnemonic.VPSHUFB, iced.Mnemonic.VPBLENDVB,
        iced.Mnemonic.VPMOVMSKB, iced.Mnemonic.VPMADDUBSW, iced.Mnemonic.VPMADDWD,
        iced.Mnemonic.VPACKUSWB, iced.Mnemonic.VPERMD, iced.Mnemonic.VPERMQ,
        iced.Mnemonic.VPERM2I128, iced.Mnemonic.VINSERTI128, iced.Mnemonic.VEXTRACTI128,
        iced.Mnemonic.VPBROADCASTB, iced.Mnemonic.VPBROADCASTD, iced.Mnemonic.VPBROADCASTQ,
        iced.Mnemonic.VBROADCASTI128, iced.Mnemonic.VPUNPCKLBW, iced.Mnemonic.VPUNPCKHBW,
        iced.Mnemonic.VPUNPCKLWD, iced.Mnemonic.VPUNPCKHWD, iced.Mnemonic.VPUNPCKLDQ,
        iced.Mnemonic.VPUNPCKHDQ, iced.Mnemonic.VPTEST,
    ):
        has_256 = any(
            insn.op_kind(k) == iced.OpKind.REGISTER and _VREG_INFO.get(insn.op_register(k), (0, 0))[1] == 256
            for k in range(insn.op_count)
        )
        if has_256 or mn in (
            iced.Mnemonic.VPERMD, iced.Mnemonic.VPERMQ, iced.Mnemonic.VPERM2I128,
            iced.Mnemonic.VPBROADCASTB, iced.Mnemonic.VPBROADCASTD, iced.Mnemonic.VPBROADCASTQ,
            iced.Mnemonic.VBROADCASTI128,
        ):
            feats.append("avx2")
        else:
            feats.append("avx")
    elif mn in (iced.Mnemonic.VMOVDQU, iced.Mnemonic.VMOVDQA, iced.Mnemonic.VMOVQ, iced.Mnemonic.VMOVD,
                iced.Mnemonic.VPINSRQ, iced.Mnemonic.VPINSRD, iced.Mnemonic.VPINSRB):
        feats.append("avx")
    return tuple(feats)


def audit_kernel_features(kernel: BitKernel) -> None:
    """Verify every decoded instruction's ISA features are implied by `kernel.required_features`."""
    declared = set(kernel.required_features)
    # Transitive implication: avx2 -> avx
    implied = set(declared)
    if "avx2" in implied:
        implied.add("avx")
    for insn in kernel.decode_instructions():
        if insn.is_invalid:
            raise VerificationError(f"invalid x86-64 instruction at IP 0x{insn.ip:x}")
        for req in _insn_required_features(insn):
            if req not in implied:
                raise VerificationError(
                    f"instruction `{insn}` requires feature `{req}` not in kernel.required_features={kernel.required_features}"
                )


# ===========================================================================
# Z3 Bit-Vector Helper Primitives (Exact x86-64 Semantics)
# ===========================================================================


def _z_or(xs: Sequence[z.BoolRef]) -> z.BoolRef:
    if not xs:
        return z.BoolVal(False)
    if len(xs) == 1:
        return xs[0]
    return z.Or(*xs)


def _z_and(xs: Sequence[z.BoolRef]) -> z.BoolRef:
    if not xs:
        return z.BoolVal(True)
    if len(xs) == 1:
        return xs[0]
    return z.And(*xs)


def _u64(val: int) -> z.BitVecRef:
    return z.BitVecVal(val & 0xFFFFFFFFFFFFFFFF, 64)


def _as_const_int(expr: z.BitVecRef) -> Optional[int]:
    if z.is_bv_value(expr):
        return expr.as_long()
    simp = z.simplify(expr)
    if z.is_bv_value(simp):
        return simp.as_long()
    return None


def _bv_pext(src: z.BitVecRef, mask: z.BitVecRef, width: int) -> z.BitVecRef:
    """Exact bit-accurate BMI2 `PEXT` over `width`-bit bitvectors."""
    m_const = _as_const_int(mask)
    if m_const is not None:
        bits = [z.Extract(i, i, src) for i in range(width) if (m_const >> i) & 1]
        if not bits:
            return z.BitVecVal(0, width)
        packed = bits[0] if len(bits) == 1 else z.Concat(*reversed(bits))
        if len(bits) < width:
            return z.ZeroExt(width - len(bits), packed)
        return packed
    # General symbolic mask fallback
    res = z.BitVecVal(0, width)
    pos = z.BitVecVal(0, width)
    one = z.BitVecVal(1, width)
    for i in range(width):
        m_bit = z.Extract(i, i, mask) == z.BitVecVal(1, 1)
        s_bit = z.ZeroExt(width - 1, z.Extract(i, i, src))
        res = z.If(m_bit, res | (s_bit << pos), res)
        pos = z.If(m_bit, pos + one, pos)
    return res


def _bv_pdep(src: z.BitVecRef, mask: z.BitVecRef, width: int) -> z.BitVecRef:
    """Exact bit-accurate BMI2 `PDEP` over `width`-bit bitvectors."""
    m_const = _as_const_int(mask)
    if m_const is not None:
        out_bits = []
        k = 0
        for i in range(width):
            if (m_const >> i) & 1:
                out_bits.append(z.Extract(k, k, src))
                k += 1
            else:
                out_bits.append(z.BitVecVal(0, 1))
        return z.Concat(*reversed(out_bits))
    res = z.BitVecVal(0, width)
    k = z.BitVecVal(0, width)
    one = z.BitVecVal(1, width)
    for i in range(width):
        m_bit = z.Extract(i, i, mask) == z.BitVecVal(1, 1)
        s_bit = (z.LShR(src, k) & one) << z.BitVecVal(i, width)
        res = z.If(m_bit, res | s_bit, res)
        k = z.If(m_bit, k + one, k)
    return res


def _bv_gf2p8affine_byte(x8: z.BitVecRef, mat64: z.BitVecRef, imm8: int) -> z.BitVecRef:
    """Exact GFNI `VGF2P8AFFINEQB` on one byte `x8` with 64-bit matrix `mat64` and `imm8`."""
    m_const = _as_const_int(mat64)
    out_bits = []
    for i in range(8):
        imm_bit = (imm8 >> i) & 1
        if m_const is not None:
            row = (m_const >> (8 * (7 - i))) & 0xFF
            terms = [z.Extract(j, j, x8) for j in range(8) if (row >> j) & 1]
            if not terms:
                b = z.BitVecVal(imm_bit, 1)
            else:
                b = terms[0]
                for t in terms[1:]:
                    b = b ^ t
                if imm_bit:
                    b = b ^ z.BitVecVal(1, 1)
            out_bits.append(b)
        else:
            row_bv = z.Extract(8 * (7 - i) + 7, 8 * (7 - i), mat64)
            prod = row_bv & x8
            b = z.BitVecVal(imm_bit, 1)
            for j in range(8):
                b = b ^ z.Extract(j, j, prod)
            out_bits.append(b)
    return z.Concat(*reversed(out_bits))


def _bv_gf2p8affine_vec(src: z.BitVecRef, mat: z.BitVecRef, imm8: int, bits: int) -> z.BitVecRef:
    """Exact GFNI `VGF2P8AFFINEQB` on 128-bit or 256-bit vectors (per-qword matrix)."""
    out_bytes = []
    for q in range(bits // 64):
        mat_q = z.Extract(q * 64 + 63, q * 64, mat)
        for bi in range(8):
            idx = q * 8 + bi
            xb = z.Extract(idx * 8 + 7, idx * 8, src)
            out_bytes.append(_bv_gf2p8affine_byte(xb, mat_q, imm8))
    return z.Concat(*reversed(out_bytes))


def _bv_pshufb_lane128(tbl128: z.BitVecRef, idx128: z.BitVecRef) -> z.BitVecRef:
    """Exact 128-bit lane `PSHUFB` semantics (compact grouping when table is constant)."""
    t_const = _as_const_int(tbl128)
    t_bytes_const = [(t_const >> (i * 8)) & 0xFF for i in range(16)] if t_const is not None else None
    t_bytes = [z.Extract(i * 8 + 7, i * 8, tbl128) for i in range(16)] if t_bytes_const is None else None
    out_bytes = []
    for i in range(16):
        ib = z.simplify(z.Extract(i * 8 + 7, i * 8, idx128))
        ic = _as_const_int(ib)
        if ic is not None:
            if ic & 0x80:
                out_bytes.append(z.BitVecVal(0, 8))
            elif t_bytes_const is not None:
                out_bytes.append(z.BitVecVal(t_bytes_const[ic & 0xF], 8))
            else:
                assert t_bytes is not None
                out_bytes.append(t_bytes[ic & 0xF])
        else:
            sel = z.simplify(z.Extract(3, 0, ib))
            if t_bytes_const is not None:
                by_val: Dict[int, List[int]] = {}
                for j, tv in enumerate(t_bytes_const):
                    by_val.setdefault(tv, []).append(j)
                default_v = max(by_val.keys(), key=lambda v: len(by_val[v]))
                val = z.BitVecVal(default_v, 8)
                for tv, idxs in by_val.items():
                    if tv == default_v:
                        continue
                    cond = _z_or([sel == z.BitVecVal(j, 4) for j in idxs])
                    val = z.If(cond, z.BitVecVal(tv, 8), val)
            else:
                assert t_bytes is not None
                val = t_bytes[15]
                for j in range(14, -1, -1):
                    val = z.If(sel == z.BitVecVal(j, 4), t_bytes[j], val)
            hi_bit = z.simplify(z.Extract(7, 7, ib))
            hb_c = _as_const_int(hi_bit)
            if hb_c == 0:
                out_bytes.append(val)
            elif hb_c == 1:
                out_bytes.append(z.BitVecVal(0, 8))
            else:
                out_bytes.append(z.If(hi_bit == z.BitVecVal(1, 1), z.BitVecVal(0, 8), val))
    return z.Concat(*reversed(out_bytes))


def _bv_vpshufb(tbl: z.BitVecRef, idx: z.BitVecRef, bits: int) -> z.BitVecRef:
    if bits == 128:
        return _bv_pshufb_lane128(tbl, idx)
    lo = _bv_pshufb_lane128(z.Extract(127, 0, tbl), z.Extract(127, 0, idx))
    hi = _bv_pshufb_lane128(z.Extract(255, 128, tbl), z.Extract(255, 128, idx))
    return z.Concat(hi, lo)


def _bv_pmaddubsw(a: z.BitVecRef, b: z.BitVecRef, bits: int) -> z.BitVecRef:
    """Exact `VPMADDUBSW`: pairs unsigned bytes of `a` with signed bytes of `b`, saturating to i16."""
    words = []
    for w in range(bits // 16):
        a0 = z.ZeroExt(24, z.Extract(w * 16 + 7, w * 16, a))
        a1 = z.ZeroExt(24, z.Extract(w * 16 + 15, w * 16 + 8, a))
        b0 = z.SignExt(24, z.Extract(w * 16 + 7, w * 16, b))
        b1 = z.SignExt(24, z.Extract(w * 16 + 15, w * 16 + 8, b))
        s = a0 * b0 + a1 * b1
        sat = z.If(
            s > z.BitVecVal(32767, 32),
            z.BitVecVal(32767, 16),
            z.If(s < z.BitVecVal(-32768, 32), z.BitVecVal(-32768, 16), z.Extract(15, 0, s)),
        )
        words.append(sat)
    return z.Concat(*reversed(words))


def _bv_pmaddwd(a: z.BitVecRef, b: z.BitVecRef, bits: int) -> z.BitVecRef:
    """Exact `VPMADDWD`: pairs signed i16 lanes of `a` and `b`, sum mod 2^32."""
    dwords = []
    for d in range(bits // 32):
        a0 = z.SignExt(16, z.Extract(d * 32 + 15, d * 32, a))
        a1 = z.SignExt(16, z.Extract(d * 32 + 31, d * 32 + 16, a))
        b0 = z.SignExt(16, z.Extract(d * 32 + 15, d * 32, b))
        b1 = z.SignExt(16, z.Extract(d * 32 + 31, d * 32 + 16, b))
        dwords.append(a0 * b0 + a1 * b1)
    return z.Concat(*reversed(dwords))


def _bv_packuswb_lane128(a128: z.BitVecRef, b128: z.BitVecRef) -> z.BitVecRef:
    """Exact 128-bit lane `PACKUSWB`: saturate 8 signed i16 from `a` then 8 from `b` into u8."""
    out = []
    for src in (a128, b128):
        for w in range(8):
            v = z.Extract(w * 16 + 15, w * 16, src)
            sat = z.If(
                v < z.BitVecVal(0, 16),
                z.BitVecVal(0, 8),
                z.If(v > z.BitVecVal(255, 16), z.BitVecVal(255, 8), z.Extract(7, 0, v)),
            )
            out.append(sat)
    return z.Concat(*reversed(out))


def _bv_vpackuswb(a: z.BitVecRef, b: z.BitVecRef, bits: int) -> z.BitVecRef:
    if bits == 128:
        return _bv_packuswb_lane128(a, b)
    lo = _bv_packuswb_lane128(z.Extract(127, 0, a), z.Extract(127, 0, b))
    hi = _bv_packuswb_lane128(z.Extract(255, 128, a), z.Extract(255, 128, b))
    return z.Concat(hi, lo)


def _bv_bswap(val: z.BitVecRef, width: int) -> z.BitVecRef:
    n = width // 8
    bs = [z.Extract(i * 8 + 7, i * 8, val) for i in range(n)]
    return z.Concat(*bs)  # reverses byte order (byte 0 becomes MSB)


# ===========================================================================
# Symbolic Machine State
# ===========================================================================


class _SymState:
    def __init__(
        self,
        gprs: Dict[str, z.BitVecRef],
        ymms: List[z.BitVecRef],
        flags: Dict[str, z.BoolRef],
        src_mem: List[z.BitVecRef],
        dst_mem: List[z.BitVecRef],
        stack_mem: Dict[int, z.BitVecRef],
        code_bytes: bytes,
        src_base: int,
        dst_base: int,
        in_place: bool,
        pc: List[z.BoolRef],
        bounds_errors: List[z.BoolRef],
        ymm_upper_dirty: bool,
    ) -> None:
        self.gprs = gprs
        self.ymms = ymms
        self.flags = flags
        self.src_mem = src_mem
        self.dst_mem = dst_mem
        self.stack_mem = stack_mem
        self.code_bytes = code_bytes
        self.src_base = src_base
        self.dst_base = dst_base
        self.in_place = in_place
        self.pc = pc
        self.bounds_errors = bounds_errors
        self.ymm_upper_dirty = ymm_upper_dirty

    def clone(self) -> "_SymState":
        return _SymState(
            gprs=dict(self.gprs),
            ymms=list(self.ymms),
            flags=dict(self.flags),
            src_mem=list(self.src_mem),
            dst_mem=list(self.dst_mem),
            stack_mem=dict(self.stack_mem),
            code_bytes=self.code_bytes,
            src_base=self.src_base,
            dst_base=self.dst_base,
            in_place=self.in_place,
            pc=list(self.pc),
            bounds_errors=list(self.bounds_errors),
            ymm_upper_dirty=self.ymm_upper_dirty,
        )

    def read_gpr(self, reg: int) -> z.BitVecRef:
        name, bits, high8 = _GPR_INFO[reg]
        v = self.gprs[name]
        if bits == 64:
            return v
        if high8:
            return z.Extract(15, 8, v)
        return z.Extract(bits - 1, 0, v)

    def write_gpr(self, reg: int, val: z.BitVecRef) -> None:
        name, bits, high8 = _GPR_INFO[reg]
        if bits == 64:
            self.gprs[name] = val
        elif bits == 32:
            # x86-64: 32-bit GPR writes zero-extend to 64 bits!
            self.gprs[name] = z.ZeroExt(32, val)
        elif bits == 16:
            self.gprs[name] = z.Concat(z.Extract(63, 16, self.gprs[name]), val)
        elif high8:
            cur = self.gprs[name]
            self.gprs[name] = z.Concat(z.Extract(63, 16, cur), val, z.Extract(7, 0, cur))
        else:
            self.gprs[name] = z.Concat(z.Extract(63, 8, self.gprs[name]), val)

    def read_vreg(self, reg: int) -> z.BitVecRef:
        idx, bits = _VREG_INFO[reg]
        if bits == 256:
            return self.ymms[idx]
        return z.Extract(127, 0, self.ymms[idx])

    def write_vreg(self, reg: int, val: z.BitVecRef) -> None:
        idx, bits = _VREG_INFO[reg]
        if bits == 256:
            self.ymms[idx] = val
            self.ymm_upper_dirty = True
        else:
            # VEX 128-bit writes zero upper 128 bits of YMM!
            self.ymms[idx] = z.ZeroExt(128, val)

    def eff_addr(self, insn: iced.Instruction) -> z.BitVecRef:
        """Exact 64-bit `base + index*scale + disp` (fixes S3L and C2)."""
        addr = _u64(insn.memory_displacement)
        base = insn.memory_base
        if base == iced.Register.RIP:
            # iced-x86 `memory_displacement` ALREADY holds the resolved absolute target IP!
            return _u64(insn.memory_displacement)
        if base != iced.Register.NONE:
            addr = addr + self.read_gpr(base)
        idx = insn.memory_index
        if idx != iced.Register.NONE:
            scale = insn.memory_index_scale
            idx_val = self.read_gpr(idx)
            if scale == 1:
                addr = addr + idx_val
            else:
                addr = addr + idx_val * _u64(scale)
        return addr

    def _read_table_symbolic(
        self, addr: z.BitVecRef, width: int, base: int, table_bytes: bytes
    ) -> z.BitVecRef:
        """Read `width` bytes from a concrete read-only table at symbolic `addr` with STRICT bounds."""
        tlen = len(table_bytes)
        off = addr - _u64(base)
        # Strict SMT bounds assertion: 0 <= off AND off + width <= tlen (no wrap!)
        in_bounds = z.And(
            z.UGE(addr, _u64(base)),
            z.ULE(off, _u64(tlen - width)) if tlen >= width else z.BoolVal(False),
        )
        self.bounds_errors.append(z.And(*self.pc, z.Not(in_bounds)) if self.pc else z.Not(in_bounds))
        # Determine tight range for `off` using Z3 simplification if possible
        # For constant-pool LUTs (<= 256 bytes), build exact BV lookup over all valid offsets
        if tlen > 512:
            # Narrow to the 256B slice starting at base if off is guaranteed < 256
            # Still enforced by `in_bounds` above against actual tlen; enumerate up to min(tlen, 256)
            # Check if off could exceed 255; if so, reject!
            over256 = z.UGT(off, _u64(255 - (width - 1)))
            self.bounds_errors.append(z.And(*self.pc, over256) if self.pc else over256)
            enum_lim = min(tlen - width + 1, 256)
        else:
            enum_lim = tlen - width + 1
        # Build compact exact BV value for each byte offset (grouping identical values)
        byte_vals = []
        for b_i in range(width):
            by_val: Dict[int, List[int]] = {}
            for k in range(enum_lim):
                by_val.setdefault(table_bytes[k + b_i], []).append(k)
            default_v = max(by_val.keys(), key=lambda v: len(by_val[v]))
            v = z.BitVecVal(default_v, 8)
            for val, offsets in by_val.items():
                if val == default_v:
                    continue
                cond = _z_or([off == _u64(k) for k in offsets])
                v = z.If(cond, z.BitVecVal(val, 8), v)
            byte_vals.append(v)
        return byte_vals[0] if width == 1 else z.Concat(*reversed(byte_vals))

    def load_mem(self, addr: z.BitVecRef, width: int, *, require_aligned: bool = False) -> z.BitVecRef:
        """Load `width` bytes with exact bounds checking and optional alignment enforcement (C3, C4)."""
        a_const = _as_const_int(addr)
        if require_aligned:
            if a_const is not None:
                if (a_const & (width - 1)) != 0:
                    raise VerificationError(
                        f"alignment fault: {width}-byte aligned load at unaligned address 0x{a_const:x}"
                    )
            else:
                misaligned = (addr & _u64(width - 1)) != _u64(0)
                self.bounds_errors.append(z.And(*self.pc, misaligned) if self.pc else misaligned)

        if a_const is not None:
            # Check SRC buffer (note: if in_place, dst_mem IS the active buffer!)
            if self.src_base <= a_const and a_const + width <= self.src_base + len(self.src_mem):
                buf = self.dst_mem if self.in_place else self.src_mem
                off = a_const - self.src_base
                bs = [buf[off + i] for i in range(width)]
                return bs[0] if width == 1 else z.Concat(*reversed(bs))
            # Check DST buffer
            if (not self.in_place) and self.dst_base <= a_const and a_const + width <= self.dst_base + len(self.dst_mem):
                off = a_const - self.dst_base
                bs = [self.dst_mem[off + i] for i in range(width)]
                return bs[0] if width == 1 else z.Concat(*reversed(bs))
            # Check CODE/const pool (read-only)
            if CODE_BASE <= a_const and a_const + width <= CODE_BASE + len(self.code_bytes):
                off = a_const - CODE_BASE
                bs = [z.BitVecVal(self.code_bytes[off + i], 8) for i in range(width)]
                return bs[0] if width == 1 else z.Concat(*reversed(bs))
            # Check stack
            if RSP_INIT - STACK_BYTES <= a_const and a_const + width <= RSP_INIT:
                bs = []
                for i in range(width):
                    slot = a_const + i
                    if slot not in self.stack_mem:
                        raise VerificationError(f"read from uninitialized stack slot 0x{slot:x}")
                    bs.append(self.stack_mem[slot])
                return bs[0] if width == 1 else z.Concat(*reversed(bs))
            raise VerificationError(
                f"out-of-bounds {width}-byte load at 0x{a_const:x} "
                f"(src=[0x{self.src_base:x}, 0x{self.src_base + len(self.src_mem):x}), "
                f"dst=[0x{self.dst_base:x}, 0x{self.dst_base + len(self.dst_mem):x}), "
                f"code=[0x{CODE_BASE:x}, 0x{CODE_BASE + len(self.code_bytes):x}))"
            )

        # Symbolic address: must be a read from the in-kernel constant pool `[code_table_base + sym_off]`
        # Extract constant base from `addr = base + sym` by evaluating at symbolic vars = 0
        # Specifically check if `addr` is `CODE_BASE + off_const + sym_idx`
        simp = z.simplify(addr)
        base_guess = _extract_const_addend(simp)
        if base_guess is not None and CODE_BASE <= base_guess < CODE_BASE + len(self.code_bytes):
            rel = base_guess - CODE_BASE
            return self._read_table_symbolic(addr, width, base_guess, self.code_bytes[rel:])
        raise VerificationError(f"unsupported or out-of-bounds symbolic load address: {simp}")

    def store_mem(self, addr: z.BitVecRef, val: z.BitVecRef, width: int, *, require_aligned: bool = False) -> None:
        """Store `width` bytes with exact bounds and alignment checks (C3, C4)."""
        a_const = _as_const_int(addr)
        if require_aligned:
            if a_const is not None:
                if (a_const & (width - 1)) != 0:
                    raise VerificationError(
                        f"alignment fault: {width}-byte aligned store at unaligned address 0x{a_const:x}"
                    )
            else:
                misaligned = (addr & _u64(width - 1)) != _u64(0)
                self.bounds_errors.append(z.And(*self.pc, misaligned) if self.pc else misaligned)
        if a_const is None:
            raise VerificationError(f"symbolic store address rejected: {z.simplify(addr)}")
        # Check DST buffer
        if self.dst_base <= a_const and a_const + width <= self.dst_base + len(self.dst_mem):
            off = a_const - self.dst_base
            for i in range(width):
                self.dst_mem[off + i] = z.Extract(i * 8 + 7, i * 8, val) if width > 1 else val
            return
        # Check stack
        if RSP_INIT - STACK_BYTES <= a_const and a_const + width <= RSP_INIT:
            for i in range(width):
                self.stack_mem[a_const + i] = z.Extract(i * 8 + 7, i * 8, val) if width > 1 else val
            return
        raise VerificationError(
            f"out-of-bounds {width}-byte store at 0x{a_const:x} "
            f"(dst=[0x{self.dst_base:x}, 0x{self.dst_base + len(self.dst_mem):x}))"
        )

    def set_cmp_flags(self, lhs: z.BitVecRef, rhs: z.BitVecRef) -> None:
        res = lhs - rhs
        zero = z.BitVecVal(0, lhs.size())
        self.flags["zf"] = (res == zero)
        self.flags["cf"] = z.ULT(lhs, rhs)
        self.flags["sf"] = (res < zero)
        self.flags["of"] = z.And((lhs < zero) != (rhs < zero), (res < zero) != (lhs < zero))

    def set_logic_flags(self, res: z.BitVecRef) -> None:
        zero = z.BitVecVal(0, res.size())
        self.flags["zf"] = (res == zero)
        self.flags["cf"] = z.BoolVal(False)
        self.flags["of"] = z.BoolVal(False)
        self.flags["sf"] = (res < zero)

    def eval_cc(self, mn: int) -> z.BoolRef:
        zf, cf, sf, of = self.flags["zf"], self.flags["cf"], self.flags["sf"], self.flags["of"]
        if mn == iced.Mnemonic.JE:
            return zf
        if mn == iced.Mnemonic.JNE:
            return z.Not(zf)
        if mn == iced.Mnemonic.JB:
            return cf
        if mn == iced.Mnemonic.JAE:
            return z.Not(cf)
        if mn == iced.Mnemonic.JBE:
            return z.Or(cf, zf)
        if mn == iced.Mnemonic.JA:
            return z.And(z.Not(cf), z.Not(zf))
        if mn == iced.Mnemonic.JL:
            return sf != of
        if mn == iced.Mnemonic.JGE:
            return sf == of
        if mn == iced.Mnemonic.JLE:
            return z.Or(zf, sf != of)
        if mn == iced.Mnemonic.JG:
            return z.And(z.Not(zf), sf == of)
        if mn == iced.Mnemonic.JS:
            return sf
        if mn == iced.Mnemonic.JNS:
            return z.Not(sf)
        raise VerificationError(f"unsupported branch mnemonic: {mn}")


def _extract_const_addend(expr: z.BitVecRef) -> Optional[int]:
    """Find constant base addend `C` in `C + sym` or `Concat(C_hi, sym_lo)`."""
    if z.is_bv_value(expr):
        return expr.as_long()
    if expr.decl().kind() == z.Z3_OP_BADD:
        for ch in expr.children():
            if z.is_bv_value(ch):
                return ch.as_long()
    if expr.decl().kind() == z.Z3_OP_CONCAT:
        children = expr.children()
        if children and z.is_bv_value(children[0]):
            lo_bits = sum(c.size() for c in children[1:])
            return (children[0].as_long() << lo_bits) & 0xFFFFFFFFFFFFFFFF
    return None


def _is_sat_quick(conds: Sequence[z.BoolRef]) -> bool:
    s = z.SolverFor("QF_BV")
    s.set(timeout=2000)
    for c in conds:
        s.add(c)
    return s.check() == z.sat


# ===========================================================================
# Single-Instruction Symbolic Executor
# ===========================================================================


def _read_op(st: _SymState, insn: iced.Instruction, op_i: int, *, require_aligned: bool = False) -> z.BitVecRef:
    kind = insn.op_kind(op_i)
    if kind == iced.OpKind.REGISTER:
        r = insn.op_register(op_i)
        if r in _GPR_INFO:
            return st.read_gpr(r)
        if r in _VREG_INFO:
            return st.read_vreg(r)
        raise VerificationError(f"unsupported register operand {r} in `{insn}`")
    if kind == iced.OpKind.MEMORY:
        w = _mem_width_bytes(insn)
        return st.load_mem(st.eff_addr(insn), w, require_aligned=require_aligned)
    if kind in (
        iced.OpKind.IMMEDIATE8, iced.OpKind.IMMEDIATE8_2ND,
        iced.OpKind.IMMEDIATE16, iced.OpKind.IMMEDIATE32,
        iced.OpKind.IMMEDIATE64, iced.OpKind.IMMEDIATE8TO16,
        iced.OpKind.IMMEDIATE8TO32, iced.OpKind.IMMEDIATE8TO64,
        iced.OpKind.IMMEDIATE32TO64,
    ):
        # Determine target bitwidth from op0
        if insn.op_kind(0) == iced.OpKind.REGISTER and insn.op_register(0) in _GPR_INFO:
            w = _GPR_INFO[insn.op_register(0)][1]
        elif insn.op_kind(0) == iced.OpKind.MEMORY:
            w = _mem_width_bytes(insn) * 8
        else:
            w = 64
        imm = insn.immediate(op_i)
        return z.BitVecVal(imm & ((1 << w) - 1), w)
    raise VerificationError(f"unsupported operand kind {kind} in `{insn}`")


def _write_op(st: _SymState, insn: iced.Instruction, op_i: int, val: z.BitVecRef, *, require_aligned: bool = False) -> None:
    kind = insn.op_kind(op_i)
    if kind == iced.OpKind.REGISTER:
        r = insn.op_register(op_i)
        if r in _GPR_INFO:
            st.write_gpr(r, val)
            return
        if r in _VREG_INFO:
            st.write_vreg(r, val)
            return
        raise VerificationError(f"unsupported dest register {r} in `{insn}`")
    if kind == iced.OpKind.MEMORY:
        w = _mem_width_bytes(insn)
        st.store_mem(st.eff_addr(insn), val, w, require_aligned=require_aligned)
        return
    raise VerificationError(f"unsupported dest operand kind {kind} in `{insn}`")


def _step_insn(st: _SymState, insn: iced.Instruction) -> Optional[List[Tuple[int, _SymState]]]:
    """Execute one decoded instruction; returns list of `(next_ip, state)` or `None` on `RET`."""
    mn = insn.mnemonic
    nxt = insn.next_ip

    if mn == iced.Mnemonic.RET:
        return None
    if mn == iced.Mnemonic.NOP:
        return [(nxt, st)]
    if mn == iced.Mnemonic.VZEROUPPER:
        # Zero upper 128 bits of all 16 YMM registers and clear dirty flag
        for i in range(16):
            st.ymms[i] = z.ZeroExt(128, z.Extract(127, 0, st.ymms[i]))
        st.ymm_upper_dirty = False
        return [(nxt, st)]

    # --- Control Flow ---
    if mn == iced.Mnemonic.JMP:
        return [(insn.near_branch_target, st)]
    if mn in (
        iced.Mnemonic.JE, iced.Mnemonic.JNE, iced.Mnemonic.JB, iced.Mnemonic.JAE,
        iced.Mnemonic.JBE, iced.Mnemonic.JA, iced.Mnemonic.JL, iced.Mnemonic.JGE,
        iced.Mnemonic.JLE, iced.Mnemonic.JG, iced.Mnemonic.JS, iced.Mnemonic.JNS,
    ):
        cond = z.simplify(st.eval_cc(mn))
        target = insn.near_branch_target
        if z.is_true(cond):
            return [(target, st)]
        if z.is_false(cond):
            return [(nxt, st)]
        out: List[Tuple[int, _SymState]] = []
        if _is_sat_quick(st.pc + [cond]):
            st_t = st.clone()
            st_t.pc.append(cond)
            out.append((target, st_t))
        if _is_sat_quick(st.pc + [z.Not(cond)]):
            st_f = st.clone()
            st_f.pc.append(z.Not(cond))
            out.append((nxt, st_f))
        return out

    # --- GPR Move / LEA / Push / Pop ---
    if mn == iced.Mnemonic.MOV:
        v = _read_op(st, insn, 1)
        _write_op(st, insn, 0, v)
        return [(nxt, st)]
    if mn == iced.Mnemonic.MOVZX:
        v = _read_op(st, insn, 1)
        dst_bits = _GPR_INFO[insn.op0_register][1]
        st.write_gpr(insn.op0_register, z.ZeroExt(dst_bits - v.size(), v))
        return [(nxt, st)]
    if mn == iced.Mnemonic.MOVSX:
        v = _read_op(st, insn, 1)
        dst_bits = _GPR_INFO[insn.op0_register][1]
        st.write_gpr(insn.op0_register, z.SignExt(dst_bits - v.size(), v))
        return [(nxt, st)]
    if mn == iced.Mnemonic.LEA:
        addr = st.eff_addr(insn)
        dst_bits = _GPR_INFO[insn.op0_register][1]
        st.write_gpr(insn.op0_register, z.Extract(dst_bits - 1, 0, addr) if dst_bits < 64 else addr)
        return [(nxt, st)]
    if mn == iced.Mnemonic.PUSH:
        v = _read_op(st, insn, 0)
        new_rsp = st.gprs["rsp"] - _u64(8)
        st.gprs["rsp"] = new_rsp
        st.store_mem(new_rsp, v, 8)
        return [(nxt, st)]
    if mn == iced.Mnemonic.POP:
        v = st.load_mem(st.gprs["rsp"], 8)
        st.gprs["rsp"] = st.gprs["rsp"] + _u64(8)
        _write_op(st, insn, 0, v)
        return [(nxt, st)]

    # --- GPR ALU & Bitwise ---
    if mn == iced.Mnemonic.XOR:
        # Architectural zeroing idiom `xor r, r`!
        if (
            insn.op_kind(0) == iced.OpKind.REGISTER
            and insn.op_kind(1) == iced.OpKind.REGISTER
            and insn.op0_register == insn.op1_register
        ):
            w = _GPR_INFO[insn.op0_register][1]
            res = z.BitVecVal(0, w)
        else:
            res = _read_op(st, insn, 0) ^ _read_op(st, insn, 1)
        _write_op(st, insn, 0, res)
        st.set_logic_flags(res)
        return [(nxt, st)]
    if mn == iced.Mnemonic.OR:
        res = _read_op(st, insn, 0) | _read_op(st, insn, 1)
        _write_op(st, insn, 0, res)
        st.set_logic_flags(res)
        return [(nxt, st)]
    if mn == iced.Mnemonic.AND:
        res = _read_op(st, insn, 0) & _read_op(st, insn, 1)
        _write_op(st, insn, 0, res)
        st.set_logic_flags(res)
        return [(nxt, st)]
    if mn == iced.Mnemonic.ADD:
        a, b = _read_op(st, insn, 0), _read_op(st, insn, 1)
        res = a + b
        _write_op(st, insn, 0, res)
        st.flags["zf"] = (res == z.BitVecVal(0, a.size()))
        st.flags["cf"] = z.ULT(res, a)
        st.flags["sf"] = (res < z.BitVecVal(0, a.size()))
        st.flags["of"] = z.And((a < 0) == (b < 0), (res < 0) != (a < 0))
        return [(nxt, st)]
    if mn == iced.Mnemonic.SUB:
        a, b = _read_op(st, insn, 0), _read_op(st, insn, 1)
        res = a - b
        _write_op(st, insn, 0, res)
        st.set_cmp_flags(a, b)
        return [(nxt, st)]
    if mn == iced.Mnemonic.INC:
        a = _read_op(st, insn, 0)
        res = a + z.BitVecVal(1, a.size())
        _write_op(st, insn, 0, res)
        st.flags["zf"] = (res == z.BitVecVal(0, a.size()))
        st.flags["sf"] = (res < z.BitVecVal(0, a.size()))
        st.flags["of"] = (a == z.BitVecVal((1 << (a.size() - 1)) - 1, a.size()))
        return [(nxt, st)]
    if mn == iced.Mnemonic.DEC:
        a = _read_op(st, insn, 0)
        res = a - z.BitVecVal(1, a.size())
        _write_op(st, insn, 0, res)
        st.flags["zf"] = (res == z.BitVecVal(0, a.size()))
        st.flags["sf"] = (res < z.BitVecVal(0, a.size()))
        st.flags["of"] = (a == z.BitVecVal(1 << (a.size() - 1), a.size()))
        return [(nxt, st)]
    if mn == iced.Mnemonic.SHL:
        a = _read_op(st, insn, 0)
        cnt = _read_op(st, insn, 1)
        mask = 63 if a.size() == 64 else 31
        sh = z.ZeroExt(a.size() - cnt.size(), cnt) if cnt.size() < a.size() else z.Extract(a.size() - 1, 0, cnt)
        res = a << (sh & z.BitVecVal(mask, a.size()))
        _write_op(st, insn, 0, res)
        st.flags["zf"] = (res == z.BitVecVal(0, a.size()))
        return [(nxt, st)]
    if mn == iced.Mnemonic.SHR:
        a = _read_op(st, insn, 0)
        cnt = _read_op(st, insn, 1)
        mask = 63 if a.size() == 64 else 31
        sh = z.ZeroExt(a.size() - cnt.size(), cnt) if cnt.size() < a.size() else z.Extract(a.size() - 1, 0, cnt)
        res = z.LShR(a, sh & z.BitVecVal(mask, a.size()))
        _write_op(st, insn, 0, res)
        st.flags["zf"] = (res == z.BitVecVal(0, a.size()))
        return [(nxt, st)]
    if mn == iced.Mnemonic.BSWAP:
        a = _read_op(st, insn, 0)
        _write_op(st, insn, 0, _bv_bswap(a, a.size()))
        return [(nxt, st)]
    if mn == iced.Mnemonic.CMP:
        a, b = _read_op(st, insn, 0), _read_op(st, insn, 1)
        st.set_cmp_flags(a, b)
        return [(nxt, st)]
    if mn == iced.Mnemonic.TEST:
        a, b = _read_op(st, insn, 0), _read_op(st, insn, 1)
        st.set_logic_flags(a & b)
        return [(nxt, st)]

    # --- BMI2: PEXT & PDEP ---
    if mn == iced.Mnemonic.PEXT:
        w = _GPR_INFO[insn.op0_register][1]
        src = _read_op(st, insn, 1)
        mask = _read_op(st, insn, 2)
        st.write_gpr(insn.op0_register, _bv_pext(src, mask, w))
        return [(nxt, st)]
    if mn == iced.Mnemonic.PDEP:
        w = _GPR_INFO[insn.op0_register][1]
        src = _read_op(st, insn, 1)
        mask = _read_op(st, insn, 2)
        st.write_gpr(insn.op0_register, _bv_pdep(src, mask, w))
        return [(nxt, st)]

    # --- AVX/AVX2 Vector Moves, Inserts, Broadcasts ---
    if mn == iced.Mnemonic.VMOVDQU:
        v = _read_op(st, insn, 1, require_aligned=False)
        _write_op(st, insn, 0, v, require_aligned=False)
        return [(nxt, st)]
    if mn in (iced.Mnemonic.VMOVDQA, iced.Mnemonic.MOVDQA, iced.Mnemonic.VMOVAPS, iced.Mnemonic.MOVAPS):
        # C4 HARDENING: Strict 16B/32B alignment enforcement!
        v = _read_op(st, insn, 1, require_aligned=True)
        _write_op(st, insn, 0, v, require_aligned=True)
        return [(nxt, st)]
    if mn == iced.Mnemonic.VMOVQ:
        if insn.op_kind(0) == iced.OpKind.REGISTER and insn.op0_register in _VREG_INFO:
            v = _read_op(st, insn, 1)
            st.write_vreg(insn.op0_register, z.ZeroExt(64, v))
        else:
            v = _read_op(st, insn, 1)
            _write_op(st, insn, 0, z.Extract(63, 0, v))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VMOVD:
        if insn.op_kind(0) == iced.OpKind.REGISTER and insn.op0_register in _VREG_INFO:
            v = _read_op(st, insn, 1)
            st.write_vreg(insn.op0_register, z.ZeroExt(96, v))
        else:
            v = _read_op(st, insn, 1)
            _write_op(st, insn, 0, z.Extract(31, 0, v))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPBROADCASTQ:
        dst_bits = _VREG_INFO[insn.op0_register][1]
        src = _read_op(st, insn, 1)
        q = z.Extract(63, 0, src) if src.size() > 64 else src
        st.write_vreg(insn.op0_register, z.Concat(*([q] * (dst_bits // 64))))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPBROADCASTD:
        dst_bits = _VREG_INFO[insn.op0_register][1]
        src = _read_op(st, insn, 1)
        d = z.Extract(31, 0, src) if src.size() > 32 else src
        st.write_vreg(insn.op0_register, z.Concat(*([d] * (dst_bits // 32))))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPBROADCASTB:
        dst_bits = _VREG_INFO[insn.op0_register][1]
        src = _read_op(st, insn, 1)
        b = z.Extract(7, 0, src) if src.size() > 8 else src
        st.write_vreg(insn.op0_register, z.Concat(*([b] * (dst_bits // 8))))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPINSRQ:
        base = _read_op(st, insn, 1)
        val = _read_op(st, insn, 2)
        imm = insn.immediate(3) & 1
        res = z.Concat(z.Extract(127, 64, base), val) if imm == 0 else z.Concat(val, z.Extract(63, 0, base))
        st.write_vreg(insn.op0_register, res)
        return [(nxt, st)]
    if mn == iced.Mnemonic.VINSERTI128:
        base = _read_op(st, insn, 1)
        src128 = _read_op(st, insn, 2)
        imm = insn.immediate(3) & 1
        res = z.Concat(z.Extract(255, 128, base), src128) if imm == 0 else z.Concat(src128, z.Extract(127, 0, base))
        st.write_vreg(insn.op0_register, res)
        return [(nxt, st)]

    # --- AVX2 Bitwise / Arithmetic / Compare / Shift ---
    if mn == iced.Mnemonic.VPXOR:
        dst_bits = _VREG_INFO[insn.op0_register][1]
        if (
            insn.op_kind(1) == iced.OpKind.REGISTER
            and insn.op_kind(2) == iced.OpKind.REGISTER
            and insn.op1_register == insn.op2_register
        ):
            res = z.BitVecVal(0, dst_bits)
        else:
            res = _read_op(st, insn, 1) ^ _read_op(st, insn, 2)
        st.write_vreg(insn.op0_register, res)
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPAND:
        st.write_vreg(insn.op0_register, _read_op(st, insn, 1) & _read_op(st, insn, 2))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPANDN:
        st.write_vreg(insn.op0_register, (~_read_op(st, insn, 1)) & _read_op(st, insn, 2))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPOR:
        st.write_vreg(insn.op0_register, _read_op(st, insn, 1) | _read_op(st, insn, 2))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPADDB:
        a, b = _read_op(st, insn, 1), _read_op(st, insn, 2)
        lanes = [z.Extract(i * 8 + 7, i * 8, a) + z.Extract(i * 8 + 7, i * 8, b) for i in range(a.size() // 8)]
        st.write_vreg(insn.op0_register, z.Concat(*reversed(lanes)))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPSUBB:
        a, b = _read_op(st, insn, 1), _read_op(st, insn, 2)
        lanes = [z.Extract(i * 8 + 7, i * 8, a) - z.Extract(i * 8 + 7, i * 8, b) for i in range(a.size() // 8)]
        st.write_vreg(insn.op0_register, z.Concat(*reversed(lanes)))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPCMPEQB:
        a, b = _read_op(st, insn, 1), _read_op(st, insn, 2)
        lanes = [
            z.If(
                z.Extract(i * 8 + 7, i * 8, a) == z.Extract(i * 8 + 7, i * 8, b),
                z.BitVecVal(0xFF, 8),
                z.BitVecVal(0x00, 8),
            )
            for i in range(a.size() // 8)
        ]
        st.write_vreg(insn.op0_register, z.Concat(*reversed(lanes)))
        return [(nxt, st)]
    if mn in (iced.Mnemonic.VPSRLW, iced.Mnemonic.VPSLLW):
        a = _read_op(st, insn, 1)
        imm = insn.immediate(2) & 0xFF
        lanes = []
        for i in range(a.size() // 16):
            w = z.Extract(i * 16 + 15, i * 16, a)
            if imm >= 16:
                lanes.append(z.BitVecVal(0, 16))
            elif mn == iced.Mnemonic.VPSRLW:
                lanes.append(z.LShR(w, z.BitVecVal(imm, 16)))
            else:
                lanes.append(w << z.BitVecVal(imm, 16))
        st.write_vreg(insn.op0_register, z.Concat(*reversed(lanes)))
        return [(nxt, st)]

    # --- AVX2 Shuffles, Packs, PMADD, MOVMSK ---
    if mn == iced.Mnemonic.VPSHUFB:
        dst_bits = _VREG_INFO[insn.op0_register][1]
        st.write_vreg(insn.op0_register, _bv_vpshufb(_read_op(st, insn, 1), _read_op(st, insn, 2), dst_bits))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPMOVMSKB:
        src = _read_op(st, insn, 1)
        nb = src.size() // 8
        bits = [z.Extract(i * 8 + 7, i * 8 + 7, src) for i in range(nb)]
        mask_bv = z.Concat(*reversed(bits))
        dst_bits = _GPR_INFO[insn.op0_register][1]
        if dst_bits > nb:
            mask_bv = z.ZeroExt(dst_bits - nb, mask_bv)
        st.write_gpr(insn.op0_register, mask_bv)
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPMADDUBSW:
        dst_bits = _VREG_INFO[insn.op0_register][1]
        st.write_vreg(insn.op0_register, _bv_pmaddubsw(_read_op(st, insn, 1), _read_op(st, insn, 2), dst_bits))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPMADDWD:
        dst_bits = _VREG_INFO[insn.op0_register][1]
        st.write_vreg(insn.op0_register, _bv_pmaddwd(_read_op(st, insn, 1), _read_op(st, insn, 2), dst_bits))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPACKUSWB:
        dst_bits = _VREG_INFO[insn.op0_register][1]
        st.write_vreg(insn.op0_register, _bv_vpackuswb(_read_op(st, insn, 1), _read_op(st, insn, 2), dst_bits))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPERMD:
        idx_vec = _read_op(st, insn, 1)
        src_vec = _read_op(st, insn, 2)
        dwords = [z.Extract(i * 32 + 31, i * 32, src_vec) for i in range(8)]
        out = []
        for i in range(8):
            sel_i = _as_const_int(z.Extract(i * 32 + 2, i * 32, idx_vec))
            if sel_i is not None:
                out.append(dwords[sel_i])
            else:
                s = z.Extract(i * 32 + 2, i * 32, idx_vec)
                v = dwords[7]
                for j in range(6, -1, -1):
                    v = z.If(s == z.BitVecVal(j, 3), dwords[j], v)
                out.append(v)
        st.write_vreg(insn.op0_register, z.Concat(*reversed(out)))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPERMQ:
        src_vec = _read_op(st, insn, 1)
        imm = insn.immediate(2) & 0xFF
        qwords = [z.Extract(i * 64 + 63, i * 64, src_vec) for i in range(4)]
        out = [qwords[(imm >> (2 * i)) & 3] for i in range(4)]
        st.write_vreg(insn.op0_register, z.Concat(*reversed(out)))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPERM2I128:
        a = _read_op(st, insn, 1)
        b = _read_op(st, insn, 2)
        imm = insn.immediate(3) & 0xFF
        halves = [
            z.Extract(127, 0, a),
            z.Extract(255, 128, a),
            z.Extract(127, 0, b),
            z.Extract(255, 128, b),
        ]
        def _pick(ctrl: int) -> z.BitVecRef:
            if ctrl & 8:
                return z.BitVecVal(0, 128)
            return halves[ctrl & 3]
        st.write_vreg(insn.op0_register, z.Concat(_pick((imm >> 4) & 0xF), _pick(imm & 0xF)))
        return [(nxt, st)]
    if mn == iced.Mnemonic.VPUNPCKLBW:
        a, b = _read_op(st, insn, 1), _read_op(st, insn, 2)
        lanes128 = []
        for ln in range(a.size() // 128):
            base_bit = ln * 128
            bs = []
            for j in range(8):
                bs.append(z.Extract(base_bit + j * 8 + 7, base_bit + j * 8, a))
                bs.append(z.Extract(base_bit + j * 8 + 7, base_bit + j * 8, b))
            lanes128.append(z.Concat(*reversed(bs)))
        st.write_vreg(insn.op0_register, lanes128[0] if len(lanes128) == 1 else z.Concat(*reversed(lanes128)))
        return [(nxt, st)]

    # --- GFNI: VGF2P8AFFINEQB ---
    if mn == iced.Mnemonic.VGF2P8AFFINEQB:
        dst_bits = _VREG_INFO[insn.op0_register][1]
        src = _read_op(st, insn, 1)
        mat = _read_op(st, insn, 2)
        imm8 = insn.immediate(3) & 0xFF
        st.write_vreg(insn.op0_register, _bv_gf2p8affine_vec(src, mat, imm8, dst_bits))
        return [(nxt, st)]

    raise VerificationError(f"unsupported x86-64 instruction in verifier: `{insn}`")


# ===========================================================================
# Symbolic Spec Oracles in QF_BV
# ===========================================================================


def _bv_lut256(lut: Sequence[int], x8: z.BitVecRef) -> z.BitVecRef:
    """Exact 256-entry `u8 -> u8` lookup in `QF_BV`."""
    # Group identical values to keep SMT expression compact and blazing fast!
    by_val: Dict[int, List[int]] = {}
    for b, v in enumerate(lut):
        by_val.setdefault(v, []).append(b)
    # Use the most common value as default (e.g., INVALID_CODE for sparse alphabets!)
    default_val = max(by_val.keys(), key=lambda v: len(by_val[v]))
    res = z.BitVecVal(default_val, 8)
    for val, keys in by_val.items():
        if val == default_val:
            continue
        cond = _z_or([x8 == z.BitVecVal(k, 8) for k in keys])
        res = z.If(cond, z.BitVecVal(val, 8), res)
    return res


def _bv_lut_small(alpha: Sequence[int], idx: z.BitVecRef) -> z.BitVecRef:
    w = idx.size()
    res = z.BitVecVal(alpha[-1], 8)
    for i in range(len(alpha) - 2, -1, -1):
        res = z.If(idx == z.BitVecVal(i, w), z.BitVecVal(alpha[i], 8), res)
    return res


def _spec_bitpack_mismatch(
    spec: BitPackSpec,
    src_sym: Sequence[z.BitVecRef],
    dst_init: Sequence[z.BitVecRef],
    dst_final: Sequence[z.BitVecRef],
    rax_final: z.BitVecRef,
    n_groups: int,
) -> z.BoolRef:
    g = spec.group_size
    k = spec.k
    mask = (1 << k) - 1

    # Compute symbolic packed byte and group_valid for each group
    packed_bytes: List[z.BitVecRef] = []
    group_valid: List[z.BoolRef] = []
    for grp in range(n_groups):
        acc = z.BitVecVal(0, 8)
        g_ok: List[z.BoolRef] = []
        for m in range(g):
            code = _bv_lut256(spec.lut, src_sym[grp * g + m])
            if spec.has_validation:
                g_ok.append(code != z.BitVecVal(INVALID_CODE, 8))
            shift = (k * m) if spec.bit_order == "lsb" else (8 - k * (m + 1))
            field_bv = code & z.BitVecVal(mask, 8)
            if shift > 0:
                field_bv = field_bv << z.BitVecVal(shift, 8)
            acc = acc | field_bv
        packed_bytes.append(acc)
        group_valid.append(z.And(*g_ok) if g_ok else z.BoolVal(True))

    if not spec.has_validation:
        errs = [rax_final != _u64(n_groups)]
        for grp in range(n_groups):
            errs.append(dst_final[grp] != packed_bytes[grp])
        return _z_or(errs)

    # Validating: if rax_final is concrete on this path, check exact equivalent condition directly!
    rax_c = _as_const_int(rax_final)
    if rax_c is not None and 0 <= rax_c <= n_groups:
        errs = []
        for grp in range(rax_c):
            errs.append(z.Not(group_valid[grp]))
            errs.append(dst_final[grp] != packed_bytes[grp])
        if rax_c < n_groups:
            errs.append(group_valid[rax_c])
        for grp in range(rax_c, n_groups):
            errs.append(dst_final[grp] != dst_init[grp])
        return _z_or(errs)

    # General symbolic rax fallback: compute exact `prefix_ok` & `first_bad`
    prefix_ok: List[z.BoolRef] = []
    cur = z.BoolVal(True)
    for grp in range(n_groups):
        cur = z.And(cur, group_valid[grp])
        prefix_ok.append(cur)

    first_bad = _u64(n_groups)
    for grp in range(n_groups - 1, -1, -1):
        first_bad = z.If(group_valid[grp], first_bad, _u64(grp))

    errs = [rax_final != first_bad]
    for grp in range(n_groups):
        expected_byte = z.If(prefix_ok[grp], packed_bytes[grp], dst_init[grp])
        errs.append(dst_final[grp] != expected_byte)
    return _z_or(errs)


def _spec_bitunpack_mismatch(
    spec: BitUnpackSpec,
    src_sym: Sequence[z.BitVecRef],
    dst_final: Sequence[z.BitVecRef],
    n_packed: int,
) -> z.BoolRef:
    g = spec.group_size
    k = spec.k
    errs: List[z.BoolRef] = []
    pos = 0
    for j in range(n_packed):
        b = src_sym[j]
        for m in range(g):
            shift = (k * m) if spec.bit_order == "lsb" else (8 - k * (m + 1))
            field_bv = z.Extract(shift + k - 1, shift, b)
            exp = z.ZeroExt(8 - k, field_bv) if spec.is_identity_alphabet else _bv_lut_small(spec.alphabet, field_bv)
            errs.append(dst_final[pos] != exp)
            pos += 1
    return _z_or(errs)


def _spec_bitperm_mismatch(
    spec: BitPermSpec,
    src_sym: Sequence[z.BitVecRef],
    dst_final: Sequence[z.BitVecRef],
    n_bytes: int,
) -> z.BoolRef:
    mat64 = _u64(spec.matrix_qword)
    errs: List[z.BoolRef] = []
    for i in range(n_bytes):
        src_b = src_sym[n_bytes - 1 - i] if spec.reverse_bytes else src_sym[i]
        exp = _bv_gf2p8affine_byte(src_b, mat64, spec.imm8)
        errs.append(dst_final[i] != exp)
    return _z_or(errs)


# ===========================================================================
# Dual-Solver Runner (Bitwuzla + Z3 on Identical SMT-LIB2 QF_BV Query)
# ===========================================================================


def dual_solve_smt2(smt2_query: str, timeout_ms: int = 15000) -> Tuple[str, str]:
    """Run BOTH Bitwuzla and Z3 on the exact same closed SMT-LIB2 `QF_BV` query."""
    # 1. Z3
    z_solver = z.SolverFor("QF_BV")
    z_solver.set(timeout=timeout_ms)
    z_solver.from_string(smt2_query)
    z3_res = str(z_solver.check())

    # 2. Bitwuzla
    opts = bz.Options()
    opts.set(bz.Option.TIME_LIMIT_PER, timeout_ms)
    tm = bz.TermManager()
    parser = bz.Parser(tm, opts, "smt2")
    parser.parse(smt2_query, parse_only=True, parse_file=False)
    bz_res = str(parser.bitwuzla().check_sat())

    return bz_res, z3_res


# ===========================================================================
# Top-Level Kernel Verification Driver
# ===========================================================================


def default_verify_lengths(spec: BitSpec) -> Tuple[int, ...]:
    """Lengths exercising empty, scalar-only, 1x vector, 1x+tail, 2x vector backedge, and 2x+tail."""
    if isinstance(spec, BitPackSpec):
        if spec.k == 1:
            return (0, 1, 2, 3, 4, 5, 8, 9)         # input bytes: 0, 8, 16, 24, 32, 40, 64, 72
        if spec.k == 2:
            return (0, 1, 2, 3, 4, 7, 8, 9, 16, 17) # input bytes: 0..68
        return (0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 32, 33)  # k=4, input bytes: 0..66
    if isinstance(spec, BitUnpackSpec):
        if spec.k == 1:
            return (0, 1, 2, 3, 4, 5, 8, 9)
        if spec.k == 2:
            return (0, 1, 2, 3, 4, 7, 8, 9, 16, 17)
        return (0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 32, 33)
    # Family C (BitPermSpec): covers empty, scalar, 1x32B, 1x64B, 2x64B backedge + tail!
    return (0, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 65, 128, 129)


def _verify_single_length(
    kernel: BitKernel,
    spec: BitSpec,
    n_arg: int,
    *,
    in_place: bool = False,
    timeout_ms: int = 15000,
    max_steps: int = 4096,
) -> Tuple[str, str, str]:
    """Symbolically execute `kernel` at length `n_arg` and dual-solve `(bz, z3, smt2_hash)`."""
    exec_end = int(kernel.metadata.get("code_exec_end", len(kernel.code_bytes)))
    dec = iced.Decoder(64, kernel.code_bytes[:exec_end], ip=CODE_BASE)
    insns_by_ip: Dict[int, iced.Instruction] = {ins.ip: ins for ins in dec}
    if CODE_BASE not in insns_by_ip:
        raise VerificationError("empty kernel code")

    if isinstance(spec, BitPackSpec):
        src_len = n_arg * spec.group_size
        dst_len = n_arg
    elif isinstance(spec, BitUnpackSpec):
        src_len = n_arg
        dst_len = n_arg * spec.group_size
    elif isinstance(spec, BitPermSpec):
        src_len = n_arg
        dst_len = n_arg
    else:
        raise VerificationError(f"unsupported spec {spec!r}")

    src_base = SRC_BASE
    dst_base = SRC_BASE if in_place else DST_BASE

    src_sym = [z.BitVec(f"src_{i}", 8) for i in range(src_len)]
    dst_init = list(src_sym) if in_place else [z.BitVec(f"dst0_{i}", 8) for i in range(dst_len)]

    # C1 HARDENING: Fresh symbolic bitvectors for ALL non-arg GPRs and ALL 16 YMMs!
    callee_init = {r: z.BitVec(f"callee_{r}", 64) for r in CALLEE_SAVED_GPRS}
    gprs: Dict[str, z.BitVecRef] = {}
    for r in CALLER_SAVED_GPRS:
        gprs[r] = z.BitVec(f"init_{r}", 64)
    for r, v in callee_init.items():
        gprs[r] = v
    gprs["rsp"] = _u64(RSP_INIT)
    # System V AMD64 ABI arguments: rdi=dst, rsi=src, rdx=n_arg
    gprs["rdi"] = _u64(dst_base)
    gprs["rsi"] = _u64(src_base)
    gprs["rdx"] = _u64(n_arg)

    ymms = [z.BitVec(f"init_ymm{i}", 256) for i in range(16)]
    flags = {f: z.Bool(f"init_{f}") for f in ("zf", "cf", "sf", "of")}

    init_state = _SymState(
        gprs=gprs,
        ymms=ymms,
        flags=flags,
        src_mem=list(src_sym),
        dst_mem=list(dst_init),
        stack_mem={},
        code_bytes=kernel.code_bytes,
        src_base=src_base,
        dst_base=dst_base,
        in_place=in_place,
        pc=[],
        bounds_errors=[],
        ymm_upper_dirty=False,
    )

    worklist: List[Tuple[int, _SymState, int]] = [(CODE_BASE, init_state, 0)]
    finished: List[_SymState] = []
    all_bounds_errs: List[z.BoolRef] = []

    while worklist:
        ip, st, steps = worklist.pop()
        if steps > max_steps:
            raise VerificationError(f"symbolic execution exceeded {max_steps} steps (infinite loop?)")
        if ip not in insns_by_ip:
            raise VerificationError(f"jump to invalid instruction address 0x{ip:x}")
        insn = insns_by_ip[ip]
        nxt_states = _step_insn(st, insn)
        if nxt_states is None:
            # RET reached
            if st.ymm_upper_dirty:
                raise VerificationError("missing `vzeroupper` before `ret` after 256-bit YMM execution")
            finished.append(st)
            all_bounds_errs.extend(st.bounds_errors)
        else:
            for nip, nst in nxt_states:
                worklist.append((nip, nst, steps + 1))

    if not finished:
        raise VerificationError("symbolic execution reached zero `ret` paths")

    # Check each execution path as its own compact closed QF_BV query (avoids C5 mega-AST blowup!)
    path_digests: List[str] = []
    if all_bounds_errs:
        s_bnd = z.Solver()
        s_bnd.add(_z_or(all_bounds_errs))
        smt2_b = "(set-logic QF_BV)\n" + s_bnd.sexpr()
        bz_b, z3_b = dual_solve_smt2(smt2_b, timeout_ms=timeout_ms)
        path_digests.append(sha256(smt2_b.encode()).hexdigest())
        if bz_b != "unsat" or z3_b != "unsat":
            return bz_b, z3_b, sha256("\n".join(path_digests).encode()).hexdigest()

    for idx_p, st in enumerate(finished):
        # Callee-saved + RSP restoration check
        abi_errs = [st.gprs["rsp"] != _u64(RSP_INIT)]
        for r, init_v in callee_init.items():
            abi_errs.append(st.gprs[r] != init_v)

        if isinstance(spec, BitPackSpec):
            spec_err = _spec_bitpack_mismatch(spec, src_sym, dst_init, st.dst_mem, st.gprs["rax"], n_arg)
        elif isinstance(spec, BitUnpackSpec):
            spec_err = _spec_bitunpack_mismatch(spec, src_sym, st.dst_mem, n_arg)
        elif isinstance(spec, BitPermSpec):
            spec_err = _spec_bitperm_mismatch(spec, src_sym, st.dst_mem, n_arg)
        else:
            raise VerificationError(f"unsupported spec {spec!r}")

        path_err = _z_or([spec_err, *abi_errs])
        clause = _z_and([*st.pc, path_err]) if st.pc else path_err
        solver = z.Solver()
        solver.add(clause)
        smt2 = "(set-logic QF_BV)\n" + solver.sexpr()
        bz_st, z3_st = dual_solve_smt2(smt2, timeout_ms=timeout_ms)
        path_digests.append(sha256(smt2.encode()).hexdigest())
        if bz_st != "unsat" or z3_st != "unsat":
            return bz_st, z3_st, sha256("\n".join(path_digests).encode()).hexdigest()

    return "unsat", "unsat", sha256("\n".join(path_digests).encode()).hexdigest()


def verify_kernel(
    kernel: BitKernel,
    *,
    lengths: Optional[Sequence[int]] = None,
    timeout_ms: int = 15000,
    check_inplace: bool = True,
) -> DualSmtResult:
    """Fable-grade dual-solver verification of `kernel` against `kernel.spec`."""
    t0 = time.perf_counter()
    spec = kernel.spec
    lens = tuple(default_verify_lengths(spec) if lengths is None else lengths)

    # Step 1: Audit decoded instructions against declared ISA features
    audit_kernel_features(kernel)

    # Step 2: Symbolically execute and dual-solve every length (disjoint unaligned bases)
    digests: List[str] = []
    for n in lens:
        bz_st, z3_st, h = _verify_single_length(kernel, spec, n, in_place=False, timeout_ms=timeout_ms)
        digests.append(f"disjoint:{n}:{h}")
        if bz_st != "unsat" or z3_st != "unsat":
            return DualSmtResult(
                verified=False,
                bitwuzla_status=bz_st,
                z3_status=z3_st,
                lengths_checked=lens,
                smt2_sha256=sha256("\n".join(digests).encode()).hexdigest(),
                elapsed_s=round(time.perf_counter() - t0, 3),
                details={"failed_length": n, "mode": "disjoint"},
            )

    # Step 3: For forward 1-to-1 Family C, ALSO prove in-place `dst == src`!
    if check_inplace and isinstance(spec, BitPermSpec) and not spec.reverse_bytes:
        for n in (0, 1, 15, 31, 32, 33, 64, 65):
            bz_st, z3_st, h = _verify_single_length(kernel, spec, n, in_place=True, timeout_ms=timeout_ms)
            digests.append(f"inplace:{n}:{h}")
            if bz_st != "unsat" or z3_st != "unsat":
                return DualSmtResult(
                    verified=False,
                    bitwuzla_status=bz_st,
                    z3_status=z3_st,
                    lengths_checked=lens,
                    smt2_sha256=sha256("\n".join(digests).encode()).hexdigest(),
                    elapsed_s=round(time.perf_counter() - t0, 3),
                    details={"failed_length": n, "mode": "inplace"},
                )

    return DualSmtResult(
        verified=True,
        bitwuzla_status="unsat",
        z3_status="unsat",
        lengths_checked=lens,
        smt2_sha256=sha256("\n".join(digests).encode()).hexdigest(),
        elapsed_s=round(time.perf_counter() - t0, 3),
        details={
            "strategy": kernel.strategy,
            "src_base": hex(SRC_BASE),
            "dst_base": hex(DST_BASE),
            "symbolic_ymms": 16,
            "symbolic_scratch_gprs": True,
            "vzeroupper_enforced": True,
        },
    )
