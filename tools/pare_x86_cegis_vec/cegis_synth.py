"""Automated CEGIS / Exact-Synthesis AVX2 + GFNI Instruction Synthesizer & Codegen.

Synthesizes minimum-cycle (uiCA RKL-ranked) x86-64 AVX2 (and optionally GFNI)
lane-wise vector programs and strictly page-safe, aliasing-safe 32B/iter loop
kernels for ANY arbitrary 256-bit byte predicate ``P: BV8 -> Bool`` and/or
ANY arbitrary 256-byte pure transform ``T: BV8 -> BV8``.

Zero hardcoded predicates or crate/function names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
import subprocess
import tempfile
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import iced_x86 as iced

from .spec import ALL_256_MASK, BytePredicate, ByteTransform, LoopSpec
from .uica_eval import evaluate_loop_uica, uica_available


# ---------------------------------------------------------------------------
# Lane-Level Vector SSA Program IR (256-bit YMM, 32 x 8-bit lanes)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LaneOp:
    """Single AVX2/GFNI lane-wise operation over YMM registers.

    Operands are integer register ids (0..15) or string constant keys ``"cN"``
    referring to 32-byte constants in ``LaneProgram.constants``.
    """

    opcode: str
    dst: int
    a: int | str
    b: Optional[int | str] = None
    c: Optional[int | str] = None  # selector for vpblendvb
    imm: Optional[int] = None  # imm8 for vpsrlw, vpsllw, vgf2p8affineqb


@dataclass(frozen=True)
class LaneProgram:
    """Self-contained AVX2/GFNI lane-wise vector computation reading ``ymm0``."""

    kind: str  # "predicate" | "transform"
    tier: str  # e.g. "tier0_sign", "tier1_range", "tier2a_ascii_lut", "tier2b_256_factor", "tier2u_256_blend", "tier3_gfni"
    ops: Tuple[LaneOp, ...]
    out_reg: int  # YMM register containing output (0..15)
    constants: Tuple[Tuple[str, bytes], ...]  # ordered (name, 32-byte value)
    required_features: Tuple[str, ...]
    output_inverted: bool = False  # predicate only: True iff MSB(out) == !P(b)
    msb_only: bool = True  # predicate only: True iff only bit 7 is guaranteed; False iff full 0x00/0xFF lane mask
    uica_cpi: Optional[float] = None

    def const_dict(self) -> Dict[str, bytes]:
        return dict(self.constants)


def _splat32(byte_val: int) -> bytes:
    return bytes([byte_val & 0xFF] * 32)


def _dup16(lut16: bytes) -> bytes:
    if len(lut16) != 16:
        raise ValueError("expected 16-byte LUT")
    return lut16 + lut16


def _splat_qword32(qword: int) -> bytes:
    q = (qword & ((1 << 64) - 1)).to_bytes(8, "little")
    return q * 4


def _parity8(x: int) -> int:
    return (x & 0xFF).bit_count() & 1


def _gf2p8affine_byte(x: int, matrix_qword: int, imm8: int) -> int:
    """Bit-exact Intel SDM / Anthropic X86.Arith.Crypto.Galois semantics."""
    out = 0
    for i in range(8):
        row = (matrix_qword >> (8 * (7 - i))) & 0xFF
        bit = _parity8(row & x) ^ ((imm8 >> i) & 1)
        out |= bit << i
    return out


def eval_lane_program_word(prog: LaneProgram, b_lo: int, b_hi: int) -> Tuple[int, int]:
    """Evaluate ``prog`` on a 2-byte pair ``(b_lo, b_hi)`` (testing 16-bit shift safety)."""
    consts = prog.const_dict()
    regs: Dict[int, Tuple[int, int]] = {0: (b_lo & 0xFF, b_hi & 0xFF)}

    def get_pair(opnd: int | str) -> Tuple[int, int]:
        if isinstance(opnd, str):
            raw = consts[opnd]
            return (raw[0], raw[1])
        return regs[opnd]

    def get_lut16(opnd: int | str) -> bytes:
        if isinstance(opnd, str):
            return consts[opnd][:16]
        raise ValueError("vpshufb table operand must be a constant LUT")

    def get_qword(opnd: int | str) -> int:
        if isinstance(opnd, str):
            return int.from_bytes(consts[opnd][:8], "little")
        raise ValueError("vgf2p8affineqb matrix operand must be a constant")

    def s8(v: int) -> int:
        return v - 256 if v >= 128 else v

    for op in prog.ops:
        oc = op.opcode
        if oc == "vmovdqa_const":
            regs[op.dst] = get_pair(op.a)
        elif oc == "vpcmpeqb":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (0xFF if a0 == b0 else 0, 0xFF if a1 == b1 else 0)
        elif oc == "vpcmpgtb":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (0xFF if s8(a0) > s8(b0) else 0, 0xFF if s8(a1) > s8(b1) else 0)
        elif oc == "vpaddb":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = ((a0 + b0) & 0xFF, (a1 + b1) & 0xFF)
        elif oc == "vpsubb":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = ((a0 - b0) & 0xFF, (a1 - b1) & 0xFF)
        elif oc == "vpsubusb":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (max(0, a0 - b0), max(0, a1 - b1))
        elif oc == "vpminub":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (min(a0, b0), min(a1, b1))
        elif oc == "vpmaxub":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (max(a0, b0), max(a1, b1))
        elif oc == "vpand":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (a0 & b0, a1 & b1)
        elif oc == "vpandn":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = ((~a0 & 0xFF) & b0, (~a1 & 0xFF) & b1)
        elif oc == "vpor":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (a0 | b0, a1 | b1)
        elif oc == "vpxor":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (a0 ^ b0, a1 ^ b1)
        elif oc == "vpsrlw_imm":
            a0, a1 = get_pair(op.a)
            w = (a1 << 8) | a0
            sh = op.imm or 0
            w2 = (w >> sh) if sh < 16 else 0
            regs[op.dst] = (w2 & 0xFF, (w2 >> 8) & 0xFF)
        elif oc == "vpsllw_imm":
            a0, a1 = get_pair(op.a)
            w = (a1 << 8) | a0
            sh = op.imm or 0
            w2 = ((w << sh) & 0xFFFF) if sh < 16 else 0
            regs[op.dst] = (w2 & 0xFF, (w2 >> 8) & 0xFF)
        elif oc == "vpshufb":
            lut = get_lut16(op.a)
            i0, i1 = get_pair(op.b)  # type: ignore[arg-type]
            r0 = 0 if (i0 & 0x80) else lut[i0 & 0x0F]
            r1 = 0 if (i1 & 0x80) else lut[i1 & 0x0F]
            regs[op.dst] = (r0, r1)
        elif oc == "vpblendvb":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            s0, s1 = get_pair(op.c)  # type: ignore[arg-type]
            regs[op.dst] = (b0 if (s0 & 0x80) else a0, b1 if (s1 & 0x80) else a1)
        elif oc == "vgf2p8affineqb":
            a0, a1 = get_pair(op.a)
            mat = get_qword(op.b)  # type: ignore[arg-type]
            imm8 = (op.imm or 0) & 0xFF
            regs[op.dst] = (_gf2p8affine_byte(a0, mat, imm8), _gf2p8affine_byte(a1, mat, imm8))
        else:
            raise ValueError(f"unsupported LaneOp opcode: {oc}")
    return regs[prog.out_reg]


def verify_lane_program_predicate(prog: LaneProgram, pred: BytePredicate) -> bool:
    """Exhaustive 256-byte + cross-lane-16-bit verification of a predicate LaneProgram."""
    for b in range(256):
        # Test with BOTH 0x00 and 0xFF neighbor byte to guarantee zero 16-bit lane bleed!
        for neigh in (0x00, 0xFF):
            r0, _ = eval_lane_program_word(prog, b, neigh)
            _, r1 = eval_lane_program_word(prog, neigh, b)
            exp = pred.eval_byte(b)
            if prog.output_inverted:
                exp = not exp
            if not prog.msb_only:
                exp_byte = 0xFF if exp else 0x00
                if r0 != exp_byte or r1 != exp_byte:
                    return False
            else:
                if bool(r0 & 0x80) != exp or bool(r1 & 0x80) != exp:
                    return False
    return True


def verify_lane_program_transform(prog: LaneProgram, tr: ByteTransform) -> bool:
    """Exhaustive 256-byte + cross-lane-16-bit verification of a transform LaneProgram."""
    for b in range(256):
        exp = tr.eval_byte(b)
        for neigh in (0x00, 0xFF):
            r0, _ = eval_lane_program_word(prog, b, neigh)
            _, r1 = eval_lane_program_word(prog, neigh, b)
            if r0 != exp or r1 != exp:
                return False
    return True


# ---------------------------------------------------------------------------
# Constant Allocation & Assembly Rendering for LaneProgram
# ---------------------------------------------------------------------------

def _assign_const_regs(
    prog: LaneProgram,
    first_const_reg: int = 6,
    max_const_reg: int = 15,
) -> Tuple[Dict[str, int], List[Tuple[str, bytes]]]:
    """Assign YMM registers to hoisted constants; overflow stays memory-loaded."""
    reg_map: Dict[str, int] = {}
    mem_consts: List[Tuple[str, bytes]] = []
    cur = first_const_reg
    for cname, cbytes in prog.constants:
        if cur <= max_const_reg:
            reg_map[cname] = cur
            cur += 1
        else:
            mem_consts.append((cname, cbytes))
    return reg_map, mem_consts


def _render_lane_program_asm(
    prog: LaneProgram,
    const_reg_map: Dict[str, int],
    const_label_prefix: str,
    scratch_mem_reg: int = 5,
) -> List[str]:
    """Emit Intel-syntax AVX2/GFNI instructions for ``prog``."""
    lines: List[str] = []

    def opnd_reg(x: int | str, load_into: int) -> str:
        if isinstance(x, int):
            return f"ymm{x}"
        if x in const_reg_map:
            return f"ymm{const_reg_map[x]}"
        lines.append(f"    vmovdqu ymm{load_into}, [rip + {const_label_prefix}_{x}]")
        return f"ymm{load_into}"

    def opnd_rm(x: int | str) -> str:
        if isinstance(x, int):
            return f"ymm{x}"
        if x in const_reg_map:
            return f"ymm{const_reg_map[x]}"
        return f"ymmword ptr [rip + {const_label_prefix}_{x}]"

    for op in prog.ops:
        oc = op.opcode
        d = f"ymm{op.dst}"
        if oc == "vmovdqa_const":
            r = opnd_rm(op.a)
            if r.startswith("ymmword"):
                lines.append(f"    vmovdqu {d}, {r}")
            else:
                lines.append(f"    vmovdqa {d}, {r}")
        elif oc in (
            "vpcmpeqb", "vpcmpgtb", "vpaddb", "vpsubb", "vpsubusb",
            "vpminub", "vpmaxub", "vpand", "vpandn", "vpor", "vpxor", "vpshufb",
        ):
            ra = opnd_reg(op.a, scratch_mem_reg)
            rb = opnd_rm(op.b)  # type: ignore[arg-type]
            lines.append(f"    {oc} {d}, {ra}, {rb}")
        elif oc == "vpsrlw_imm":
            ra = opnd_reg(op.a, scratch_mem_reg)
            lines.append(f"    vpsrlw {d}, {ra}, {op.imm}")
        elif oc == "vpsllw_imm":
            ra = opnd_reg(op.a, scratch_mem_reg)
            lines.append(f"    vpsllw {d}, {ra}, {op.imm}")
        elif oc == "vpblendvb":
            ra = opnd_reg(op.a, scratch_mem_reg)
            rb = opnd_rm(op.b)  # type: ignore[arg-type]
            rc = opnd_reg(op.c, scratch_mem_reg)  # type: ignore[arg-type]
            lines.append(f"    vpblendvb {d}, {ra}, {rb}, {rc}")
        elif oc == "vgf2p8affineqb":
            ra = opnd_reg(op.a, scratch_mem_reg)
            rb = opnd_rm(op.b)  # type: ignore[arg-type]
            lines.append(f"    vgf2p8affineqb {d}, {ra}, {rb}, {op.imm}")
        else:
            raise ValueError(f"cannot render opcode {oc}")
    return lines


def _score_lane_program_uica(prog: LaneProgram, *, arch: str = "RKL") -> float:
    """Measure steady-state uiCA RKL cycles/iter of a LaneProgram inside a 32B scan/map loop."""
    reg_map, _ = _assign_const_regs(prog)
    # For uiCA isolated loop, replace any spilled rip-relative load with [r10] so loop is self-contained
    body_lines = [".Lloop:", "    vmovdqu ymm0, [rdi + rax]"]
    fake_reg_map = dict(reg_map)
    for cname, _ in prog.constants:
        if cname not in fake_reg_map:
            fake_reg_map[cname] = 15  # approximate L1 constant register/load
    body_lines.extend(_render_lane_program_asm(prog, fake_reg_map, ".Lc"))
    if prog.kind == "predicate":
        body_lines.append(f"    vpmovmskb edx, ymm{prog.out_reg}")
        if prog.output_inverted:
            body_lines.append("    cmp edx, -1")
        else:
            body_lines.append("    test edx, edx")
    else:
        body_lines.append(f"    vmovdqu [rsi + rax], ymm{prog.out_reg}")
    body_lines.extend([
        "    add rax, 32",
        "    cmp rax, r8",
        "    jbe .Lloop",
    ])
    asm = "\n".join(body_lines)
    if uica_available():
        return evaluate_loop_uica(asm, elements_per_iter=32, arch=arch).cycles_per_iter
    return float(len(prog.ops)) + 1.0


# ---------------------------------------------------------------------------
# Predicate CEGIS / Multi-Tier Exact Synthesizer (ALL 256 Bytes!)
# ---------------------------------------------------------------------------

def _circular_runs(pred: BytePredicate) -> List[Tuple[int, int]]:
    """Decompose a 256-bit truth table into maximal contiguous circular runs ``(lo, width)``."""
    bits = [(pred.bits256 >> b) & 1 for b in range(256)]
    if all(bits) or not any(bits):
        return []
    # Find a 0->1 transition
    start0 = next(i for i in range(256) if bits[i] == 1 and bits[(i - 1) & 0xFF] == 0)
    runs: List[Tuple[int, int]] = []
    i = 0
    while i < 256:
        idx = (start0 + i) & 0xFF
        if bits[idx] == 1:
            lo = idx
            w = 0
            while i < 256 and bits[(start0 + i) & 0xFF] == 1:
                w += 1
                i += 1
            runs.append((lo, w))
        else:
            i += 1
    return runs


def _build_single_run_ops(
    lo: int,
    width: int,
    dst_reg: int,
    tmp_reg: int,
    consts: Dict[str, bytes],
    prefix: str,
) -> List[LaneOp]:
    """Emit 1 or 2 AVX2 instructions producing 0xFF iff ``b in [lo, lo+width-1] mod 256``."""
    hi = (lo + width - 1) & 0xFF
    if width == 1:
        ck = f"{prefix}_eq_{lo:02x}"
        consts[ck] = _splat32(lo)
        return [LaneOp("vpcmpeqb", dst_reg, 0, ck)]
    # Check 1-insn signed vpcmpgtb(b, thresh): matches signed(b) > signed(thresh), i.e. [thresh+1 .. 0x7F]
    if hi == 0x7F and lo != 0x80:
        thresh = (lo - 1) & 0xFF
        ck = f"{prefix}_gt_{thresh:02x}"
        consts[ck] = _splat32(thresh)
        return [LaneOp("vpcmpgtb", dst_reg, 0, ck)]
    # Check 1-insn signed vpcmpgtb(thresh, b): matches signed(b) < signed(thresh), i.e. [0x80 .. thresh-1]
    if lo == 0x80 and hi != 0x7F:
        thresh = (hi + 1) & 0xFF
        ck = f"{prefix}_lt_{thresh:02x}"
        consts[ck] = _splat32(thresh)
        return [LaneOp("vpcmpgtb", dst_reg, ck, 0)]
    # General 2-insn wrapping range for ANY lo in 0..255 and ANY width in 1..255!
    # x = (b + (0x80 - lo)) & 0xFF maps [lo, lo+w-1] to [-128, -128+w-1];
    # signed(x) < (-128 + w) <==> vpcmpgtb((-128 + w) & 0xFF, x) == 0xFF!
    shift = (0x80 - lo) & 0xFF
    limit = ((-128 + width) & 0xFF)
    ck_s = f"{prefix}_sh_{shift:02x}"
    ck_l = f"{prefix}_lim_{limit:02x}"
    consts[ck_s] = _splat32(shift)
    consts[ck_l] = _splat32(limit)
    return [
        LaneOp("vpaddb", tmp_reg, 0, ck_s),
        LaneOp("vpcmpgtb", dst_reg, ck_l, tmp_reg),
    ]


def _synth_bitmask_candidates(pred: BytePredicate, want_full_mask: bool) -> List[LaneProgram]:
    """Check exact `(b & M) == C` and `((b + D) & M) == C` (and complement)."""
    cands: List[LaneProgram] = []
    for invert, eff in ((False, pred), (True, pred.complement())):
        if invert and want_full_mask:
            # Can invert mask via vpxor(..., 0xFF) if needed
            pass
        bs = eff.matching_bytes()
        n = len(bs)
        if n == 0 or (n & (n - 1)) != 0 or n >= 128:
            continue
        # Test D = 0 first, then D = 1..255
        for d in range(256):
            shifted = [(b + d) & 0xFF for b in bs]
            base = shifted[0]
            diff = 0
            for v in shifted:
                diff |= v ^ base
            mask = (~diff) & 0xFF
            if (1 << (8 - mask.bit_count())) != n:
                continue
            target = base & mask
            consts: Dict[str, bytes] = {}
            ops: List[LaneOp] = []
            src_reg = 0
            if d != 0:
                consts["d"] = _splat32(d)
                ops.append(LaneOp("vpaddb", 1, 0, "d"))
                src_reg = 1
            if mask != 0xFF:
                consts["m"] = _splat32(mask)
                ops.append(LaneOp("vpand", 1, src_reg, "m"))
                src_reg = 1
            consts["t"] = _splat32(target)
            ops.append(LaneOp("vpcmpeqb", 1, src_reg, "t"))
            out_inv = invert
            if invert and want_full_mask:
                consts["ff"] = _splat32(0xFF)
                ops.append(LaneOp("vpxor", 1, 1, "ff"))
                out_inv = False
            cands.append(
                LaneProgram(
                    kind="predicate",
                    tier="tier1_bitmask" if d == 0 else "tier1_shifted_bitmask",
                    ops=tuple(ops),
                    out_reg=1,
                    constants=tuple(consts.items()),
                    required_features=("avx2",),
                    output_inverted=out_inv,
                    msb_only=False,
                )
            )
            break  # smallest D found
    return cands


def _synth_gfni_predicate_candidates(pred: BytePredicate) -> List[LaneProgram]:
    """Check if P(b) is a GF(2)-affine parity function ``parity(b & mask) ^ c``."""
    c0 = 1 if pred.eval_byte(0) else 0
    mask = 0
    for j in range(8):
        if (1 if pred.eval_byte(1 << j) else 0) != c0:
            mask |= 1 << j
    for b in range(256):
        if (_parity8(b & mask) ^ c0) != (1 if pred.eval_byte(b) else 0):
            return []
    # Put mask in row 0 (controls output bit 7 -> MSB!)
    matrix_qword = mask  # byte[0] = mask -> output bit 7 = parity(b & mask) ^ imm8[7]
    imm8 = 0x80 if c0 else 0x00
    return [
        LaneProgram(
            kind="predicate",
            tier="tier3_gfni_parity",
            ops=(LaneOp("vgf2p8affineqb", 1, 0, "gf_mat", imm=imm8),),
            out_reg=1,
            constants=(("gf_mat", _splat_qword32(matrix_qword)),),
            required_features=("avx2", "gfni"),
            output_inverted=False,
            msb_only=True,
        )
    ]


def _synth_tier2a_ascii_lut(pred: BytePredicate, want_full_mask: bool) -> Optional[LaneProgram]:
    """Uniform-high 128-bit fast vpshufb nibble-LUT (6 vector ops, no vpand on lo)."""
    if not pred.is_uniform_high():
        return None
    invert = pred.eval_byte(128)
    lo_lut = bytearray(16)
    hi_lut = bytearray(16)
    for h in range(8):
        hi_lut[h] = 1 << h
    for lo in range(16):
        m = 0
        for h in range(8):
            val = pred.eval_byte((h << 4) | lo)
            eff = (not val) if invert else val
            if eff:
                m |= 1 << h
        lo_lut[lo] = m
    consts = [
        ("c0f", _splat32(0x0F)),
        ("lo_lut", _dup16(bytes(lo_lut))),
        ("hi_lut", _dup16(bytes(hi_lut))),
        ("zero", _splat32(0)),
    ]
    ops: List[LaneOp] = [
        LaneOp("vpshufb", 1, "lo_lut", 0),  # auto-zeroes when b >= 128!
        LaneOp("vpsrlw_imm", 2, 0, imm=4),
        LaneOp("vpand", 2, 2, "c0f"),
        LaneOp("vpshufb", 2, "hi_lut", 2),
        LaneOp("vpand", 1, 1, 2),
        LaneOp("vpcmpeqb", 1, 1, "zero"),  # 0xFF iff eff(b)==False iff P(b)==invert
    ]
    out_inv = not invert
    if out_inv and want_full_mask:
        consts.append(("ff", _splat32(0xFF)))
        ops.append(LaneOp("vpxor", 1, 1, "ff"))
        out_inv = False
    return LaneProgram(
        kind="predicate",
        tier="tier2a_uniform_hi_nibble_lut",
        ops=tuple(ops),
        out_reg=1,
        constants=tuple(consts),
        required_features=("avx2",),
        output_inverted=out_inv,
        msb_only=False,
    )


def _synth_tier2b_factorable_256(pred: BytePredicate, want_full_mask: bool) -> Optional[LaneProgram]:
    """Full 256-byte factorable nibble-LUT when distinct non-zero rows or cols <= 8."""
    for invert, eff in ((False, pred), (True, pred.complement())):
        for transpose in (False, True):
            rows: List[int] = []
            for r in range(16):
                row_bits = 0
                for c in range(16):
                    b = ((c << 4) | r) if transpose else ((r << 4) | c)
                    if eff.eval_byte(b):
                        row_bits |= 1 << c
                rows.append(row_bits)
            distinct = []
            row_to_bit: Dict[int, int] = {}
            for rb in rows:
                if rb != 0 and rb not in row_to_bit:
                    row_to_bit[rb] = len(distinct)
                    distinct.append(rb)
            if len(distinct) > 8:
                continue
            r_lut = bytearray(16)
            c_lut = bytearray(16)
            for r, rb in enumerate(rows):
                if rb != 0:
                    r_lut[r] = 1 << row_to_bit[rb]
            for c in range(16):
                m = 0
                for bit_idx, rb in enumerate(distinct):
                    if (rb >> c) & 1:
                        m |= 1 << bit_idx
                c_lut[c] = m
            # Map r_lut/c_lut back to hi_lut/lo_lut
            if transpose:
                lo_lut, hi_lut = bytes(r_lut), bytes(c_lut)
            else:
                hi_lut, lo_lut = bytes(r_lut), bytes(c_lut)

            consts = [
                ("c0f", _splat32(0x0F)),
                ("lo_lut", _dup16(lo_lut)),
                ("hi_lut", _dup16(hi_lut)),
                ("zero", _splat32(0)),
            ]
            ops: List[LaneOp] = [
                LaneOp("vpand", 1, 0, "c0f"),
                LaneOp("vpsrlw_imm", 2, 0, imm=4),
                LaneOp("vpand", 2, 2, "c0f"),
                LaneOp("vpshufb", 1, "lo_lut", 1),
                LaneOp("vpshufb", 2, "hi_lut", 2),
                LaneOp("vpand", 1, 1, 2),
            ]
            if len(distinct) <= 7 and not invert:
                # All values in 0..127 -> signed vpcmpgtb(ymm1, 0) gives 0xFF directly for P(b)!
                ops.append(LaneOp("vpcmpgtb", 1, 1, "zero"))
                out_inv = False
            else:
                ops.append(LaneOp("vpcmpeqb", 1, 1, "zero"))
                out_inv = not invert
                if out_inv and want_full_mask:
                    consts.append(("ff", _splat32(0xFF)))
                    ops.append(LaneOp("vpxor", 1, 1, "ff"))
                    out_inv = False
            return LaneProgram(
                kind="predicate",
                tier="tier2b_256_factor_lut",
                ops=tuple(ops),
                out_reg=1,
                constants=tuple(consts),
                required_features=("avx2",),
                output_inverted=out_inv,
                msb_only=False,
            )
    return None


def _synth_tier2u_universal_256(pred: BytePredicate, want_full_mask: bool) -> LaneProgram:
    """100% Universal AVX2 synthesizer for ANY of the 2^256 possible byte predicates."""
    lo_lut0 = bytearray(16)
    lo_lut1 = bytearray(16)
    pow2_lut = bytearray(16)
    for k in range(8):
        pow2_lut[k] = 1 << k
    for lo in range(16):
        m0 = 0
        m1 = 0
        for h in range(8):
            if pred.eval_byte((h << 4) | lo):
                m0 |= 1 << h
            if pred.eval_byte(((h + 8) << 4) | lo):
                m1 |= 1 << h
        lo_lut0[lo] = m0
        lo_lut1[lo] = m1
    consts = [
        ("c0f", _splat32(0x0F)),
        ("c07", _splat32(0x07)),
        ("lo0", _dup16(bytes(lo_lut0))),
        ("lo1", _dup16(bytes(lo_lut1))),
        ("pow2", _dup16(bytes(pow2_lut))),
        ("zero", _splat32(0)),
    ]
    ops: List[LaneOp] = [
        LaneOp("vpand", 1, 0, "c0f"),
        LaneOp("vpsrlw_imm", 2, 0, imm=4),
        LaneOp("vpand", 2, 2, "c07"),
        LaneOp("vpshufb", 3, "lo0", 1),
        LaneOp("vpshufb", 1, "lo1", 1),
        LaneOp("vpblendvb", 1, 3, 1, 0),
        LaneOp("vpshufb", 2, "pow2", 2),
        LaneOp("vpand", 1, 1, 2),
        LaneOp("vpcmpeqb", 1, 1, "zero"),
    ]
    out_inv = True
    if want_full_mask:
        consts.append(("ff", _splat32(0xFF)))
        ops.append(LaneOp("vpxor", 1, 1, "ff"))
        out_inv = False
    return LaneProgram(
        kind="predicate",
        tier="tier2u_universal_256_blend",
        ops=tuple(ops),
        out_reg=1,
        constants=tuple(consts),
        required_features=("avx2",),
        output_inverted=out_inv,
        msb_only=False,
    )


def synthesize_predicate_plan(
    pred: BytePredicate,
    *,
    allowed_features: Iterable[str] = ("avx2", "bmi1", "popcnt"),
    want_full_mask: bool = False,
    use_uica: bool = True,
    uica_arch: str = "RKL",
) -> LaneProgram:
    """Synthesize the minimum-cycle AVX2(+GFNI) LaneProgram for ANY 256-bit ``BytePredicate``."""
    feats = {f.lower() for f in allowed_features}
    if "avx2" not in feats:
        raise ValueError("AVX2 feature is required for vector predicate synthesis")

    candidates: List[LaneProgram] = []

    # Tier 0a: Constants
    if pred.bits256 == 0:
        candidates.append(
            LaneProgram(
                kind="predicate",
                tier="tier0_const_false",
                ops=(LaneOp("vpxor", 1, 0, 0),),
                out_reg=1,
                constants=(),
                required_features=("avx2",),
                output_inverted=False,
                msb_only=False,
            )
        )
    elif pred.bits256 == ALL_256_MASK:
        candidates.append(
            LaneProgram(
                kind="predicate",
                tier="tier0_const_true",
                ops=(LaneOp("vpcmpeqb", 1, 0, 0),),
                out_reg=1,
                constants=(),
                required_features=("avx2",),
                output_inverted=False,
                msb_only=False,
            )
        )

    # Tier 0b: Single bit k (including sign bit k=7 -> 0 ALU ops!)
    if not want_full_mask:
        for k in range(8):
            bit_mask = 1 << k
            bit_pred = BytePredicate.from_callable(lambda b, m=bit_mask: bool(b & m))
            for inv, target_p in ((False, bit_pred), (True, bit_pred.complement())):
                if pred == target_p:
                    if k == 7:
                        candidates.append(
                            LaneProgram(
                                kind="predicate",
                                tier="tier0_sign_bit",
                                ops=(),
                                out_reg=0,
                                constants=(),
                                required_features=("avx2",),
                                output_inverted=inv,
                                msb_only=True,
                            )
                        )
                    else:
                        candidates.append(
                            LaneProgram(
                                kind="predicate",
                                tier="tier0_single_bit_shift",
                                ops=(LaneOp("vpsllw_imm", 1, 0, imm=7 - k),),
                                out_reg=1,
                                constants=(),
                                required_features=("avx2",),
                                output_inverted=inv,
                                msb_only=True,
                            )
                        )

    # Tier 1a: Exact bitmask (b & M) == C or ((b + D) & M) == C
    candidates.extend(_synth_bitmask_candidates(pred, want_full_mask=want_full_mask))

    # Tier 1b: Contiguous circular runs (1..4 runs, covering 1..4 exact bytes, ranges, range+bytes!)
    for inv, eff in ((False, pred), (True, pred.complement())):
        runs = _circular_runs(eff)
        if 1 <= len(runs) <= 4:
            consts: Dict[str, bytes] = {}
            ops: List[LaneOp] = []
            for idx, (lo, w) in enumerate(runs):
                if idx == 0:
                    ops.extend(_build_single_run_ops(lo, w, 1, 2, consts, f"r{idx}"))
                else:
                    ops.extend(_build_single_run_ops(lo, w, 2, 3, consts, f"r{idx}"))
                    ops.append(LaneOp("vpor", 1, 1, 2))
            out_inv = inv
            if inv and want_full_mask:
                consts["ff"] = _splat32(0xFF)
                ops.append(LaneOp("vpxor", 1, 1, "ff"))
                out_inv = False
            tier_name = (
                "tier1_exact_bytes"
                if all(w == 1 for _, w in runs)
                else ("tier1_single_range" if len(runs) == 1 else "tier1_multi_range")
            )
            candidates.append(
                LaneProgram(
                    kind="predicate",
                    tier=tier_name,
                    ops=tuple(ops),
                    out_reg=1,
                    constants=tuple(consts.items()),
                    required_features=("avx2",),
                    output_inverted=out_inv,
                    msb_only=False,
                )
            )

    # Tier 2A: Uniform-high 128-bit fast vpshufb LUT
    t2a = _synth_tier2a_ascii_lut(pred, want_full_mask=want_full_mask)
    if t2a is not None:
        candidates.append(t2a)

    # Tier 2B: Factorable 256-byte nibble LUT (works even for non-uniform 0x80..0xFF!)
    t2b = _synth_tier2b_factorable_256(pred, want_full_mask=want_full_mask)
    if t2b is not None:
        candidates.append(t2b)

    # Tier 2U: Universal 256-byte vpblendvb LUT (always valid!)
    if not candidates or not pred.is_uniform_high():
        candidates.append(_synth_tier2u_universal_256(pred, want_full_mask=want_full_mask))

    # Tier 3: GFNI parity (strictly gated by "gfni" in allowed_features!)
    if "gfni" in feats and not want_full_mask:
        candidates.extend(_synth_gfni_predicate_candidates(pred))

    # Verify every candidate exhaustively over ALL 256 bytes (+ cross-lane 16-bit bleed)
    verified = [c for c in candidates if verify_lane_program_predicate(c, pred)]
    if not verified:
        raise RuntimeError(f"internal error: no verified predicate candidate for {pred.digest()}")

    # Rank candidates: pre-prune clearly bloated candidates, then rank top finalists with real uiCA RKL
    def approx_key(c: LaneProgram) -> Tuple[int, int, int]:
        return (len(c.ops), 1 if c.output_inverted else 0, len(c.constants))

    verified.sort(key=approx_key)
    shortlist = verified[:4]

    if use_uica and uica_available() and len(shortlist) > 1:
        scored: List[Tuple[float, int, int, LaneProgram]] = []
        for c in shortlist:
            cpi = _score_lane_program_uica(c, arch=uica_arch)
            scored.append((cpi, len(c.ops), 1 if c.output_inverted else 0, c))
        scored.sort(key=lambda t: (round(t[0], 1), t[1], t[2]))
        best_cpi, _, _, best = scored[0]
        return LaneProgram(
            kind=best.kind,
            tier=best.tier,
            ops=best.ops,
            out_reg=best.out_reg,
            constants=best.constants,
            required_features=best.required_features,
            output_inverted=best.output_inverted,
            msb_only=best.msb_only,
            uica_cpi=best_cpi,
        )

    best = shortlist[0]
    best_cpi = _score_lane_program_uica(best, arch=uica_arch) if (use_uica and uica_available()) else None
    return LaneProgram(
        kind=best.kind,
        tier=best.tier,
        ops=best.ops,
        out_reg=best.out_reg,
        constants=best.constants,
        required_features=best.required_features,
        output_inverted=best.output_inverted,
        msb_only=best.msb_only,
        uica_cpi=best_cpi,
    )


# ---------------------------------------------------------------------------
# Transform CEGIS / Multi-Tier Exact Synthesizer (ALL 256-Byte Maps!)
# ---------------------------------------------------------------------------

def _synth_gfni_transform(tr: ByteTransform) -> Optional[LaneProgram]:
    """Solve for exact GF(2) affine matrix ``T(b) = A * b ^ c`` (1 single vgf2p8affineqb!)."""
    c = tr.eval_byte(0)
    cols = [tr.eval_byte(1 << j) ^ c for j in range(8)]
    # Build 64-bit matrix: byte[7 - i] has bit j set iff (cols[j] >> i) & 1
    matrix = 0
    for i in range(8):
        row = 0
        for j in range(8):
            if (cols[j] >> i) & 1:
                row |= 1 << j
        matrix |= row << (8 * (7 - i))
    # Verify across all 256 bytes
    for b in range(256):
        if _gf2p8affine_byte(b, matrix, c) != tr.eval_byte(b):
            return None
    return LaneProgram(
        kind="transform",
        tier="tier3_gfni_affine",
        ops=(LaneOp("vgf2p8affineqb", 1, 0, "gf_mat", imm=c),),
        out_reg=1,
        constants=(("gf_mat", _splat_qword32(matrix)),),
        required_features=("avx2", "gfni"),
    )


def _synth_conditional_delta_transforms(
    tr: ByteTransform,
    allowed_features: Iterable[str],
) -> List[LaneProgram]:
    """Synthesize conditional add/xor delta (e.g. to_ascii_lowercase, to_ascii_uppercase, swapcase)."""
    cands: List[LaneProgram] = []
    # Check additive deltas: T(b) = (b + delta(b)) & 0xFF
    add_deltas = [(tr.eval_byte(b) - b) & 0xFF for b in range(256)]
    uniq_add = sorted(set(add_deltas) - {0})
    if 1 <= len(uniq_add) <= 2:
        consts: Dict[str, bytes] = {}
        ops: List[LaneOp] = []
        acc_reg = 0
        ok = True
        for idx, d in enumerate(uniq_add):
            p = BytePredicate.from_callable(lambda b, dd=d: add_deltas[b] == dd)
            sub = synthesize_predicate_plan(
                p, allowed_features=allowed_features, want_full_mask=True, use_uica=False
            )
            if len(sub.ops) > 6:
                ok = False
                break
            # Remap sub constants and registers: sub uses regs 1..3; keep acc in reg 4 if idx > 0
            pfx = f"ad{idx}_"
            for ck, cv in sub.constants:
                consts[pfx + ck] = cv
            for sop in sub.ops:
                ops.append(
                    LaneOp(
                        sop.opcode,
                        sop.dst,
                        (pfx + sop.a) if isinstance(sop.a, str) else sop.a,
                        (pfx + sop.b) if isinstance(sop.b, str) else sop.b,
                        (pfx + sop.c) if isinstance(sop.c, str) else sop.c,
                        sop.imm,
                    )
                )
            dk = f"{pfx}delta"
            consts[dk] = _splat32(d)
            ops.append(LaneOp("vpand", 1, sub.out_reg, dk))
            out_r = 4 if idx + 1 < len(uniq_add) else 1
            ops.append(LaneOp("vpaddb", out_r, acc_reg, 1))
            acc_reg = out_r
        if ok:
            cands.append(
                LaneProgram(
                    kind="transform",
                    tier="tier1_cond_add_delta",
                    ops=tuple(ops),
                    out_reg=acc_reg,
                    constants=tuple(consts.items()),
                    required_features=("avx2",),
                )
            )

    # Check XOR deltas: T(b) = b ^ xdelta(b)
    xor_deltas = [tr.eval_byte(b) ^ b for b in range(256)]
    uniq_xor = sorted(set(xor_deltas) - {0})
    if 1 <= len(uniq_xor) <= 2:
        consts = {}
        ops = []
        acc_reg = 0
        ok = True
        for idx, d in enumerate(uniq_xor):
            p = BytePredicate.from_callable(lambda b, dd=d: xor_deltas[b] == dd)
            sub = synthesize_predicate_plan(
                p, allowed_features=allowed_features, want_full_mask=True, use_uica=False
            )
            if len(sub.ops) > 6:
                ok = False
                break
            pfx = f"xd{idx}_"
            for ck, cv in sub.constants:
                consts[pfx + ck] = cv
            for sop in sub.ops:
                ops.append(
                    LaneOp(
                        sop.opcode,
                        sop.dst,
                        (pfx + sop.a) if isinstance(sop.a, str) else sop.a,
                        (pfx + sop.b) if isinstance(sop.b, str) else sop.b,
                        (pfx + sop.c) if isinstance(sop.c, str) else sop.c,
                        sop.imm,
                    )
                )
            dk = f"{pfx}delta"
            consts[dk] = _splat32(d)
            ops.append(LaneOp("vpand", 1, sub.out_reg, dk))
            out_r = 4 if idx + 1 < len(uniq_xor) else 1
            ops.append(LaneOp("vpxor", out_r, acc_reg, 1))
            acc_reg = out_r
        if ok:
            cands.append(
                LaneProgram(
                    kind="transform",
                    tier="tier1_cond_xor_delta",
                    ops=tuple(ops),
                    out_reg=acc_reg,
                    constants=tuple(consts.items()),
                    required_features=("avx2",),
                )
            )
    return cands


def _synth_universal_lut_transform(tr: ByteTransform) -> LaneProgram:
    """Universal 16-slice vpshufb + vpblendvb decomposition for ANY 256-byte transform."""
    # Group identical 16-byte high-nibble slices to minimize work
    slices = [bytes(tr.table[h * 16 : (h + 1) * 16]) for h in range(16)]
    slice_groups: Dict[bytes, List[int]] = {}
    for h, sl in enumerate(slices):
        slice_groups.setdefault(sl, []).append(h)

    # Pick most frequent slice as default base
    groups_sorted = sorted(slice_groups.items(), key=lambda kv: -len(kv[1]))
    default_slice, _ = groups_sorted[0]
    other_groups = groups_sorted[1:]

    consts: List[Tuple[str, bytes]] = [("c0f", _splat32(0x0F))]
    ops: List[LaneOp] = [LaneOp("vpand", 1, 0, "c0f")]  # ymm1 = lo

    if not other_groups:
        # Depends ONLY on low nibble (b & 0x0F)!
        consts.append(("sl0", _dup16(default_slice)))
        ops.append(LaneOp("vpshufb", 1, "sl0", 1))
        return LaneProgram(
            kind="transform",
            tier="tier2_lo_nibble_lut",
            ops=tuple(ops),
            out_reg=1,
            constants=tuple(consts),
            required_features=("avx2",),
        )

    # Compute ymm2 = hi = (b >> 4) & 0x0F
    ops.extend([
        LaneOp("vpsrlw_imm", 2, 0, imm=4),
        LaneOp("vpand", 2, 2, "c0f"),
    ])
    # Initialize ymm3 = default_slice[lo] (or broadcast if default_slice is constant)
    if len(set(default_slice)) == 1:
        consts.append(("def_v", _splat32(default_slice[0])))
        ops.append(LaneOp("vmovdqa_const", 3, "def_v"))
    else:
        consts.append(("def_sl", _dup16(default_slice)))
        ops.append(LaneOp("vpshufb", 3, "def_sl", 1))

    for g_idx, (sl, hs) in enumerate(other_groups):
        # Compute ymm4 = sl[lo]
        if len(set(sl)) == 1:
            ck = f"g{g_idx}_v"
            consts.append((ck, _splat32(sl[0])))
            src_cand: int | str = ck
        else:
            ck = f"g{g_idx}_sl"
            consts.append((ck, _dup16(sl)))
            ops.append(LaneOp("vpshufb", 4, ck, 1))
            src_cand = 4
        # Build selector mask in ymm5 for hi in hs
        if len(hs) == 1:
            hk = f"g{g_idx}_h{hs[0]:x}"
            consts.append((hk, _splat32(hs[0])))
            ops.append(LaneOp("vpcmpeqb", 5, 2, hk))
        else:
            # 16-byte indicator LUT on hi!
            ind = bytearray(16)
            for h in hs:
                ind[h] = 0xFF
            ik = f"g{g_idx}_ind"
            consts.append((ik, _dup16(bytes(ind))))
            ops.append(LaneOp("vpshufb", 5, ik, 2))
        ops.append(LaneOp("vpblendvb", 3, 3, src_cand, 5))

    return LaneProgram(
        kind="transform",
        tier="tier2u_256_lut_transform",
        ops=tuple(ops),
        out_reg=3,
        constants=tuple(consts),
        required_features=("avx2",),
    )


def synthesize_transform_plan(
    tr: ByteTransform,
    *,
    allowed_features: Iterable[str] = ("avx2", "bmi1", "popcnt"),
    use_uica: bool = True,
    uica_arch: str = "RKL",
) -> LaneProgram:
    """Synthesize the minimum-cycle AVX2(+GFNI) LaneProgram for ANY 256-byte ``ByteTransform``."""
    feats = {f.lower() for f in allowed_features}
    if "avx2" not in feats:
        raise ValueError("AVX2 feature is required for vector transform synthesis")

    candidates: List[LaneProgram] = []

    # Tier 0: Identity / Constant
    if tr.is_identity():
        return LaneProgram(
            kind="transform",
            tier="tier0_identity",
            ops=(),
            out_reg=0,
            constants=(),
            required_features=("avx2",),
            uica_cpi=0.5,
        )
    cval = tr.is_constant()
    if cval is not None:
        return LaneProgram(
            kind="transform",
            tier="tier0_constant",
            ops=(LaneOp("vmovdqa_const", 1, "cval"),),
            out_reg=1,
            constants=(("cval", _splat32(cval)),),
            required_features=("avx2",),
            uica_cpi=0.5,
        )

    # Tier 1: Single bitwise/arithmetic op with constant
    # XOR: T(b) == b ^ c
    cx = tr.eval_byte(0)
    if all(tr.eval_byte(b) == (b ^ cx) for b in range(256)):
        candidates.append(
            LaneProgram("transform", "tier1_xor", (LaneOp("vpxor", 1, 0, "c"),), 1, (("c", _splat32(cx)),), ("avx2",))
        )
    # ADD: T(b) == (b + c) & 0xFF
    ca = tr.eval_byte(0)
    if all(tr.eval_byte(b) == ((b + ca) & 0xFF) for b in range(256)):
        candidates.append(
            LaneProgram("transform", "tier1_add", (LaneOp("vpaddb", 1, 0, "c"),), 1, (("c", _splat32(ca)),), ("avx2",))
        )
    # AND: T(b) == b & c
    cand_m = tr.eval_byte(0xFF)
    if all(tr.eval_byte(b) == (b & cand_m) for b in range(256)):
        candidates.append(
            LaneProgram("transform", "tier1_and", (LaneOp("vpand", 1, 0, "c"),), 1, (("c", _splat32(cand_m)),), ("avx2",))
        )
    # OR: T(b) == b | c
    cor_m = tr.eval_byte(0)
    if all(tr.eval_byte(b) == (b | cor_m) for b in range(256)):
        candidates.append(
            LaneProgram("transform", "tier1_or", (LaneOp("vpor", 1, 0, "c"),), 1, (("c", _splat32(cor_m)),), ("avx2",))
        )
    # ANDN: T(b) == (~b) & c
    candn_m = tr.eval_byte(0)
    if all(tr.eval_byte(b) == ((~b & 0xFF) & candn_m) for b in range(256)):
        candidates.append(
            LaneProgram("transform", "tier1_andn", (LaneOp("vpandn", 1, 0, "c"),), 1, (("c", _splat32(candn_m)),), ("avx2",))
        )
    # MINU / MAXU / SUBUSB
    cmax = tr.eval_byte(0xFF)
    if all(tr.eval_byte(b) == min(b, cmax) for b in range(256)):
        candidates.append(
            LaneProgram("transform", "tier1_minub", (LaneOp("vpminub", 1, 0, "c"),), 1, (("c", _splat32(cmax)),), ("avx2",))
        )
    cmin = tr.eval_byte(0)
    if all(tr.eval_byte(b) == max(b, cmin) for b in range(256)):
        candidates.append(
            LaneProgram("transform", "tier1_maxub", (LaneOp("vpmaxub", 1, 0, "c"),), 1, (("c", _splat32(cmin)),), ("avx2",))
        )
    csub = (0xFF - tr.eval_byte(0xFF)) & 0xFF
    if all(tr.eval_byte(b) == max(0, b - csub) for b in range(256)):
        candidates.append(
            LaneProgram("transform", "tier1_subusb", (LaneOp("vpsubusb", 1, 0, "c"),), 1, (("c", _splat32(csub)),), ("avx2",))
        )

    # Logical shifts without GFNI
    for k in range(1, 8):
        if all(tr.eval_byte(b) == (b >> k) for b in range(256)):
            candidates.append(
                LaneProgram(
                    "transform",
                    "tier1_lshr",
                    (LaneOp("vpsrlw_imm", 1, 0, imm=k), LaneOp("vpand", 1, 1, "m")),
                    1,
                    (("m", _splat32(0xFF >> k)),),
                    ("avx2",),
                )
            )
        if all(tr.eval_byte(b) == ((b << k) & 0xFF) for b in range(256)):
            candidates.append(
                LaneProgram(
                    "transform",
                    "tier1_shl",
                    (LaneOp("vpsllw_imm", 1, 0, imm=k), LaneOp("vpand", 1, 1, "m")),
                    1,
                    (("m", _splat32((0xFF << k) & 0xFF)),),
                    ("avx2",),
                )
            )

    # Tier 3: GFNI 1-insn affine transform (bit-reverse, nibble-swap, Gray code, bit permute, shift!)
    if "gfni" in feats:
        gf = _synth_gfni_transform(tr)
        if gf is not None:
            candidates.append(gf)

    # Tier 1b: Conditional delta (to_ascii_lowercase, to_ascii_uppercase, swapcase, etc.)
    candidates.extend(_synth_conditional_delta_transforms(tr, allowed_features=allowed_features))

    # Tier 1c: Two-value binary output T(b) in {v0, v1}
    uniq_out = sorted(set(tr.table))
    if len(uniq_out) == 2:
        v0, v1 = uniq_out
        p = BytePredicate.from_callable(lambda b: tr.eval_byte(b) == v1)
        sub = synthesize_predicate_plan(p, allowed_features=allowed_features, want_full_mask=True, use_uica=False)
        consts = list(sub.constants) + [("v0", _splat32(v0)), ("v1", _splat32(v1))]
        ops = list(sub.ops) + [LaneOp("vpblendvb", 1, "v0", "v1", sub.out_reg)]
        candidates.append(
            LaneProgram("transform", "tier1_binary_select", tuple(ops), 1, tuple(consts), sub.required_features)
        )

    # Tier 2: Additive / XOR nibble decomposition T(b) = F(lo) ^ G(hi) or (F(lo) + G(hi)) & 0xFF
    f_lo = [tr.eval_byte(lo) for lo in range(16)]
    g_hi_xor = [tr.eval_byte(hi << 4) ^ f_lo[0] for hi in range(16)]
    if all(tr.eval_byte((hi << 4) | lo) == (f_lo[lo] ^ g_hi_xor[hi]) for hi in range(16) for lo in range(16)):
        candidates.append(
            LaneProgram(
                "transform",
                "tier2_nibble_xor_decomp",
                (
                    LaneOp("vpand", 1, 0, "c0f"),
                    LaneOp("vpsrlw_imm", 2, 0, imm=4),
                    LaneOp("vpand", 2, 2, "c0f"),
                    LaneOp("vpshufb", 1, "f_lo", 1),
                    LaneOp("vpshufb", 2, "g_hi", 2),
                    LaneOp("vpxor", 1, 1, 2),
                ),
                1,
                (("c0f", _splat32(0x0F)), ("f_lo", _dup16(bytes(f_lo))), ("g_hi", _dup16(bytes(g_hi_xor)))),
                ("avx2",),
            )
        )
    g_hi_add = [(tr.eval_byte(hi << 4) - f_lo[0]) & 0xFF for hi in range(16)]
    if all(tr.eval_byte((hi << 4) | lo) == ((f_lo[lo] + g_hi_add[hi]) & 0xFF) for hi in range(16) for lo in range(16)):
        candidates.append(
            LaneProgram(
                "transform",
                "tier2_nibble_add_decomp",
                (
                    LaneOp("vpand", 1, 0, "c0f"),
                    LaneOp("vpsrlw_imm", 2, 0, imm=4),
                    LaneOp("vpand", 2, 2, "c0f"),
                    LaneOp("vpshufb", 1, "f_lo", 1),
                    LaneOp("vpshufb", 2, "g_hi", 2),
                    LaneOp("vpaddb", 1, 1, 2),
                ),
                1,
                (("c0f", _splat32(0x0F)), ("f_lo", _dup16(bytes(f_lo))), ("g_hi", _dup16(bytes(g_hi_add)))),
                ("avx2",),
            )
        )

    # Tier 2U: Universal 16-slice vpshufb + vpblendvb (always succeeds for ANY 256-byte map!)
    candidates.append(_synth_universal_lut_transform(tr))

    verified = [c for c in candidates if verify_lane_program_transform(c, tr)]
    if not verified:
        raise RuntimeError(f"internal error: no verified transform candidate for {tr.digest()}")

    verified.sort(key=lambda c: (len(c.ops), len(c.constants)))
    shortlist = verified[:4]

    if use_uica and uica_available() and len(shortlist) > 1:
        scored = [(_score_lane_program_uica(c, arch=uica_arch), len(c.ops), c) for c in shortlist]
        scored.sort(key=lambda t: (t[0], t[1]))
        best_cpi, _, best = scored[0]
        return LaneProgram(
            best.kind, best.tier, best.ops, best.out_reg, best.constants, best.required_features, uica_cpi=best_cpi
        )

    best = shortlist[0]
    best_cpi = _score_lane_program_uica(best, arch=uica_arch) if (use_uica and uica_available()) else None
    return LaneProgram(
        best.kind, best.tier, best.ops, best.out_reg, best.constants, best.required_features, uica_cpi=best_cpi
    )


# ---------------------------------------------------------------------------
# Full Page-Safe, Aliasing-Safe x86-64 Kernel Synthesis & Assembly
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SynthesizedKernel:
    """Assembled, position-independent SysV x86-64 machine-code kernel."""

    spec: LoopSpec
    symbol: str
    abi_sig: str
    required_features: Tuple[str, ...]
    predicate_plan: Optional[LaneProgram]
    transform_plan: Optional[LaneProgram]
    asm_source: str
    hot_loop_asm: str
    code_bytes: bytes
    code_end: int  # offset where executable code ends (before embedded rodata tables)
    code_sha256: str
    text_offset_map: Dict[str, int]
    metadata: dict = field(default_factory=dict)

    def decode_instructions(self) -> Tuple[iced.Instruction, ...]:
        decoder = iced.Decoder(64, self.code_bytes[: self.code_end], ip=0)
        insns = tuple(decoder)
        if any(i.is_invalid for i in insns):
            raise ValueError(f"invalid x86-64 instruction decoded in {self.symbol}")
        return insns


def _assemble_kernel(symbol: str, asm_source: str) -> Tuple[bytes, Dict[str, int]]:
    with tempfile.TemporaryDirectory() as td:
        s_path = os.path.join(td, "kernel.s")
        o_path = os.path.join(td, "kernel.o")
        bin_path = os.path.join(td, "kernel.bin")
        full_src = (
            ".intel_syntax noprefix\n"
            ".text\n"
            f".globl {symbol}\n"
            f".type {symbol}, @function\n"
            f"{symbol}:\n"
            + asm_source
            + "\n"
        )
        with open(s_path, "w") as f:
            f.write(full_src)
        subprocess.check_call(["as", "--64", s_path, "-o", o_path])
        subprocess.check_call(["objcopy", "-O", "binary", "--only-section=.text", o_path, bin_path])
        code = Path_read_bytes(bin_path)
        nm_out = subprocess.check_output(["nm", "-n", "--defined-only", o_path], text=True)
        offsets: Dict[str, int] = {}
        for ln in nm_out.splitlines():
            parts = ln.split()
            if len(parts) >= 3:
                offsets[parts[2]] = int(parts[0], 16)
        return code, offsets


def Path_read_bytes(p: str) -> bytes:
    with open(p, "rb") as f:
        return f.read()


def _emit_rodata_bytes(label: str, data: bytes, align: int = 32) -> List[str]:
    lines = [f"    .balign {align}", f"{label}:"]
    for i in range(0, len(data), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i : i + 16])
        lines.append(f"    .byte {chunk}")
    return lines


def _emit_const_loads(
    const_reg_map: Dict[str, int],
    consts: Tuple[Tuple[str, bytes], ...],
    prefix: str,
) -> List[str]:
    lines: List[str] = []
    for cname, cbytes in consts:
        if cname not in const_reg_map:
            continue
        reg = const_reg_map[cname]
        if all(b == 0 for b in cbytes):
            lines.append(f"    vpxor ymm{reg}, ymm{reg}, ymm{reg}")
        else:
            lines.append(f"    vmovdqu ymm{reg}, [rip + {prefix}_{cname}]")
    return lines


def synthesize_kernel(
    spec: LoopSpec,
    *,
    allowed_features: Iterable[str] = ("avx2", "bmi1", "popcnt"),
    symbol: Optional[str] = None,
    use_uica: bool = True,
    uica_arch: str = "RKL",
) -> SynthesizedKernel:
    """Synthesize a complete, page-safe, aliasing-safe SysV x86-64 kernel for ``spec``."""
    if spec.direction != "forward":
        raise ValueError(f"only forward loops are supported for vector codegen (got {spec.direction})")
    feats_avail = {f.lower() for f in allowed_features}
    if "avx2" not in feats_avail:
        raise ValueError("avx2 feature is required")

    sym = symbol or f"pare_cegis_{spec.kind}_{spec.spec_id()}"
    code_end_lbl = f"__pare_code_end_{sym}"
    req_feats: set[str] = {"avx2"}
    pred_plan: Optional[LaneProgram] = None
    tr_plan: Optional[LaneProgram] = None

    # ---- 1. Parameterized scan_until / count_match / lane_map ----
    if spec.param_kind is not None:
        return _synth_parameterized_kernel(spec, sym, feats_avail)

    # ---- 2. Static scan_until & all_match ----
    if spec.kind in ("scan_until", "all_match"):
        assert spec.predicate is not None
        if "bmi1" not in feats_avail and spec.kind == "scan_until":
            raise ValueError("bmi1 (tzcnt) feature is required for scan_until")
        stop_pred = spec.predicate if spec.kind == "scan_until" else spec.predicate.complement()
        pred_plan = synthesize_predicate_plan(
            stop_pred, allowed_features=feats_avail, want_full_mask=False, use_uica=use_uica, uica_arch=uica_arch
        )
        req_feats.update(pred_plan.required_features)
        if spec.kind == "scan_until":
            req_feats.add("bmi1")

        reg_map, _ = _assign_const_regs(pred_plan, first_const_reg=6, max_const_reg=15)
        body_ops = _render_lane_program_asm(pred_plan, reg_map, ".Lp")
        hot_lines = [
            ".Lloop:",
            "    vmovdqu ymm0, [rdi + rax]",
            *body_ops,
            f"    vpmovmskb edx, ymm{pred_plan.out_reg}",
        ]
        if pred_plan.output_inverted:
            hot_lines.extend(["    cmp edx, -1", "    jne .Lfound"])
        else:
            hot_lines.extend(["    test edx, edx", "    jnz .Lfound"])
        hot_lines.extend([
            "    add rax, 32",
            "    cmp rax, r8",
            "    jbe .Lloop",
        ])
        hot_loop_asm = "\n".join(hot_lines)

        asm_lines = [
            "    xor eax, eax",
            "    cmp rsi, 32",
            "    jb .Lscalar_entry",
            "    lea r8, [rsi - 32]",
            *_emit_const_loads(reg_map, pred_plan.constants, ".Lp"),
            "    .p2align 4",
            *hot_lines,
            "    vzeroupper",
            ".Lscalar_entry:",
            "    cmp rax, rsi",
            "    jae .Lnot_found",
            "    lea r9, [rip + .Lscalar_stop_lut]",
            ".Lscalar_loop:",
            "    movzx ecx, byte ptr [rdi + rax]",
            "    cmp byte ptr [r9 + rcx], 0",
            "    jne .Lscalar_hit",
            "    inc rax",
            "    cmp rax, rsi",
            "    jb .Lscalar_loop",
            ".Lnot_found:",
        ]
        if spec.kind == "all_match":
            asm_lines.extend([
                "    mov eax, 1",
                "    ret",
                ".Lfound:",
                "    vzeroupper",
                ".Lscalar_hit:",
                "    xor eax, eax",
                "    ret",
            ])
            abi_sig = "fn(*const u8, usize) -> u8"
        else:
            found_lines = ["    ret", ".Lfound:"]
            if pred_plan.output_inverted:
                found_lines.append("    not edx")
            found_lines.extend([
                "    tzcnt edx, edx",
                "    add rax, rdx",
                "    vzeroupper",
                ".Lscalar_hit:",
                "    ret",
            ])
            asm_lines.extend(found_lines)
            abi_sig = "fn(*const u8, usize) -> usize"

        asm_lines.append(f"{code_end_lbl}:")
        for cname, cbytes in pred_plan.constants:
            if cname in reg_map and all(b == 0 for b in cbytes):
                continue
            asm_lines.extend(_emit_rodata_bytes(f".Lp_{cname}", cbytes, align=32))
        asm_lines.extend(_emit_rodata_bytes(".Lscalar_stop_lut", stop_pred.to_lut256(), align=16))

    # ---- 3. Static count_match ----
    elif spec.kind == "count_match":
        assert spec.predicate is not None
        if "popcnt" not in feats_avail:
            raise ValueError("popcnt feature is required for count_match")
        req_feats.add("popcnt")
        pred_plan = synthesize_predicate_plan(
            spec.predicate, allowed_features=feats_avail, want_full_mask=False, use_uica=use_uica, uica_arch=uica_arch
        )
        req_feats.update(pred_plan.required_features)
        reg_map, _ = _assign_const_regs(pred_plan, first_const_reg=6, max_const_reg=15)
        body_ops = _render_lane_program_asm(pred_plan, reg_map, ".Lp")
        hot_lines = [
            ".Lloop:",
            "    vmovdqu ymm0, [rdi + rcx]",
            *body_ops,
            f"    vpmovmskb edx, ymm{pred_plan.out_reg}",
        ]
        if pred_plan.output_inverted:
            hot_lines.append("    not edx")
        hot_lines.extend([
            "    popcnt edx, edx",
            "    add rax, rdx",
            "    add rcx, 32",
            "    cmp rcx, r8",
            "    jbe .Lloop",
        ])
        hot_loop_asm = "\n".join(hot_lines)
        asm_lines = [
            "    xor eax, eax",
            "    xor ecx, ecx",
            "    cmp rsi, 32",
            "    jb .Lscalar_entry",
            "    lea r8, [rsi - 32]",
            *_emit_const_loads(reg_map, pred_plan.constants, ".Lp"),
            "    .p2align 4",
            *hot_lines,
            "    vzeroupper",
            ".Lscalar_entry:",
            "    cmp rcx, rsi",
            "    jae .Ldone",
            "    lea r9, [rip + .Lscalar_match_lut]",
            ".Lscalar_loop:",
            "    movzx r10d, byte ptr [rdi + rcx]",
            "    movzx edx, byte ptr [r9 + r10]",
            "    add rax, rdx",
            "    inc rcx",
            "    cmp rcx, rsi",
            "    jb .Lscalar_loop",
            ".Ldone:",
            "    ret",
            f"{code_end_lbl}:",
        ]
        for cname, cbytes in pred_plan.constants:
            if cname in reg_map and all(b == 0 for b in cbytes):
                continue
            asm_lines.extend(_emit_rodata_bytes(f".Lp_{cname}", cbytes, align=32))
        asm_lines.extend(_emit_rodata_bytes(".Lscalar_match_lut", spec.predicate.to_lut256(), align=16))
        abi_sig = "fn(*const u8, usize) -> u64"

    # ---- 4. Static scan_and_copy (dst=rdi, src=rsi, len=rdx -> rax=copied_len) ----
    elif spec.kind == "scan_and_copy":
        assert spec.predicate is not None
        tr = spec.effective_transform()
        pred_plan = synthesize_predicate_plan(
            spec.predicate, allowed_features=feats_avail, want_full_mask=False, use_uica=use_uica, uica_arch=uica_arch
        )
        tr_plan = synthesize_transform_plan(
            tr, allowed_features=feats_avail, use_uica=use_uica, uica_arch=uica_arch
        )
        req_feats.update(pred_plan.required_features)
        req_feats.update(tr_plan.required_features)

        # Allocate non-overlapping YMM const registers for predicate and transform
        p_reg_map, _ = _assign_const_regs(pred_plan, first_const_reg=6, max_const_reg=15)
        next_reg = 6 + len(p_reg_map)
        t_reg_map, _ = _assign_const_regs(tr_plan, first_const_reg=next_reg, max_const_reg=15)

        p_ops = _render_lane_program_asm(pred_plan, p_reg_map, ".Lp", scratch_mem_reg=5)
        t_ops = _render_lane_program_asm(tr_plan, t_reg_map, ".Lt", scratch_mem_reg=5)

        hot_lines = [
            ".Lloop:",
            "    vmovdqu ymm0, [rsi + rax]",
            *p_ops,
            f"    vpmovmskb ecx, ymm{pred_plan.out_reg}",
        ]
        if pred_plan.output_inverted:
            hot_lines.extend(["    cmp ecx, -1", "    jne .Lvec_hit"])
        else:
            hot_lines.extend(["    test ecx, ecx", "    jnz .Lvec_hit"])
        hot_lines.extend(t_ops)
        hot_lines.extend([
            f"    vmovdqu [rdi + rax], ymm{tr_plan.out_reg}",
            "    add rax, 32",
            "    cmp rax, r8",
            "    jbe .Lloop",
        ])
        hot_loop_asm = "\n".join(hot_lines)

        asm_lines = [
            "    xor eax, eax",
            "    cmp rdx, 32",
            "    jb .Lscalar_entry",
            # Strict overflow-free aliasing guard: vectorize IFF dst == src OR disjoint!
            "    cmp rdi, rsi",
            "    je .Lvec_ok",
            "    mov r9, rdi",
            "    sub r9, rsi",
            "    cmp r9, rdx",
            "    jb .Lscalar_entry",
            "    mov r9, rsi",
            "    sub r9, rdi",
            "    cmp r9, rdx",
            "    jb .Lscalar_entry",
            ".Lvec_ok:",
            "    lea r8, [rdx - 32]",
            *_emit_const_loads(p_reg_map, pred_plan.constants, ".Lp"),
            *_emit_const_loads(t_reg_map, tr_plan.constants, ".Lt"),
            "    .p2align 4",
            *hot_lines,
            ".Lvec_hit:",
            "    vzeroupper",
            ".Lscalar_entry:",
            "    cmp rax, rdx",
            "    jae .Ldone",
            "    lea r9, [rip + .Lscalar_stop_lut]",
            "    lea r10, [rip + .Lscalar_tr_lut]",
            ".Lscalar_loop:",
            "    movzx ecx, byte ptr [rsi + rax]",
            "    cmp byte ptr [r9 + rcx], 0",
            "    jne .Ldone",
            "    mov cl, byte ptr [r10 + rcx]",
            "    mov byte ptr [rdi + rax], cl",
            "    inc rax",
            "    cmp rax, rdx",
            "    jb .Lscalar_loop",
            ".Ldone:",
            "    ret",
            f"{code_end_lbl}:",
        ]
        for cname, cbytes in pred_plan.constants:
            if cname in p_reg_map and all(b == 0 for b in cbytes):
                continue
            asm_lines.extend(_emit_rodata_bytes(f".Lp_{cname}", cbytes, align=32))
        for cname, cbytes in tr_plan.constants:
            if cname in t_reg_map and all(b == 0 for b in cbytes):
                continue
            asm_lines.extend(_emit_rodata_bytes(f".Lt_{cname}", cbytes, align=32))
        asm_lines.extend(_emit_rodata_bytes(".Lscalar_stop_lut", spec.predicate.to_lut256(), align=16))
        asm_lines.extend(_emit_rodata_bytes(".Lscalar_tr_lut", tr.to_bytes(), align=16))
        abi_sig = "fn(*mut u8, *const u8, usize) -> usize"

    # ---- 5. Static lane_map (dst=rdi, src=rsi, len=rdx) ----
    elif spec.kind == "lane_map":
        assert spec.transform is not None
        tr_plan = synthesize_transform_plan(
            spec.transform, allowed_features=feats_avail, use_uica=use_uica, uica_arch=uica_arch
        )
        req_feats.update(tr_plan.required_features)
        t_reg_map, _ = _assign_const_regs(tr_plan, first_const_reg=6, max_const_reg=15)
        t_ops = _render_lane_program_asm(tr_plan, t_reg_map, ".Lt", scratch_mem_reg=5)
        hot_lines = [
            ".Lloop:",
            "    vmovdqu ymm0, [rsi + rax]",
            *t_ops,
            f"    vmovdqu [rdi + rax], ymm{tr_plan.out_reg}",
            "    add rax, 32",
            "    cmp rax, r8",
            "    jbe .Lloop",
        ]
        hot_loop_asm = "\n".join(hot_lines)
        asm_lines = [
            "    xor eax, eax",
            "    cmp rdx, 32",
            "    jb .Lscalar_entry",
            "    cmp rdi, rsi",
            "    je .Lvec_ok",
            "    mov r9, rdi",
            "    sub r9, rsi",
            "    cmp r9, rdx",
            "    jb .Lscalar_entry",
            "    mov r9, rsi",
            "    sub r9, rdi",
            "    cmp r9, rdx",
            "    jb .Lscalar_entry",
            ".Lvec_ok:",
            "    lea r8, [rdx - 32]",
            *_emit_const_loads(t_reg_map, tr_plan.constants, ".Lt"),
            "    .p2align 4",
            *hot_lines,
            "    vzeroupper",
            ".Lscalar_entry:",
            "    cmp rax, rdx",
            "    jae .Ldone",
            "    lea r10, [rip + .Lscalar_tr_lut]",
            ".Lscalar_loop:",
            "    movzx ecx, byte ptr [rsi + rax]",
            "    mov cl, byte ptr [r10 + rcx]",
            "    mov byte ptr [rdi + rax], cl",
            "    inc rax",
            "    cmp rax, rdx",
            "    jb .Lscalar_loop",
            ".Ldone:",
            "    ret",
            f"{code_end_lbl}:",
        ]
        for cname, cbytes in tr_plan.constants:
            if cname in t_reg_map and all(b == 0 for b in cbytes):
                continue
            asm_lines.extend(_emit_rodata_bytes(f".Lt_{cname}", cbytes, align=32))
        asm_lines.extend(_emit_rodata_bytes(".Lscalar_tr_lut", spec.transform.to_bytes(), align=16))
        abi_sig = "fn(*mut u8, *const u8, usize)"

    # ---- 6. Static lane_reduce (ptr=rdi, len=rsi, init=rdx -> rax) ----
    elif spec.kind == "lane_reduce":
        tr = spec.effective_transform()
        tr_plan = synthesize_transform_plan(
            tr, allowed_features=feats_avail, use_uica=use_uica, uica_arch=uica_arch
        )
        req_feats.update(tr_plan.required_features)
        # Reserve ymm14 = accumulator, ymm15 = zero (for vpsadbw)
        t_reg_map, _ = _assign_const_regs(tr_plan, first_const_reg=6, max_const_reg=13)
        t_ops = _render_lane_program_asm(tr_plan, t_reg_map, ".Lt", scratch_mem_reg=5)
        rop = spec.reduce_op
        if rop == "add":
            hot_lines = [
                ".Lloop:",
                "    vmovdqu ymm0, [rdi + rcx]",
                *t_ops,
                f"    vpsadbw ymm1, ymm{tr_plan.out_reg}, ymm15",
                "    vpaddq ymm14, ymm14, ymm1",
                "    add rcx, 32",
                "    cmp rcx, r8",
                "    jbe .Lloop",
            ]
            init_vec = [
                "    vpxor ymm14, ymm14, ymm14",
                "    vpxor ymm15, ymm15, ymm15",
            ]
            horiz = [
                "    vextracti128 xmm1, ymm14, 1",
                "    vpaddq xmm14, xmm14, xmm1",
                "    vpsrldq xmm1, xmm14, 8",
                "    vpaddq xmm14, xmm14, xmm1",
                "    vmovq r11, xmm14",
                "    add rax, r11",
            ]
            scalar_comb = "    add rax, r11"
        elif rop in ("xor", "or", "and"):
            vop = {"xor": "vpxor", "or": "vpor", "and": "vpand"}[rop]
            sop = {"xor": "xor", "or": "or", "and": "and"}[rop]
            hot_lines = [
                ".Lloop:",
                "    vmovdqu ymm0, [rdi + rcx]",
                *t_ops,
                f"    {vop} ymm14, ymm14, ymm{tr_plan.out_reg}",
                "    add rcx, 32",
                "    cmp rcx, r8",
                "    jbe .Lloop",
            ]
            if rop == "and":
                init_vec = ["    vpcmpeqb ymm14, ymm14, ymm14"]
            else:
                init_vec = ["    vpxor ymm14, ymm14, ymm14"]
            horiz = [
                "    vextracti128 xmm1, ymm14, 1",
                f"    {vop} xmm14, xmm14, xmm1",
                "    vpsrldq xmm1, xmm14, 8",
                f"    {vop} xmm14, xmm14, xmm1",
                "    vpsrldq xmm1, xmm14, 4",
                f"    {vop} xmm14, xmm14, xmm1",
                "    vpsrldq xmm1, xmm14, 2",
                f"    {vop} xmm14, xmm14, xmm1",
                "    vpsrldq xmm1, xmm14, 1",
                f"    {vop} xmm14, xmm14, xmm1",
                "    vmovd r11d, xmm14",
                "    movzx r11, r11b",
                f"    {sop} rax, r11",
            ]
            scalar_comb = f"    {sop} rax, r11"
        else:
            raise ValueError(f"unsupported reduce_op: {rop}")

        hot_loop_asm = "\n".join(hot_lines)
        asm_lines = [
            "    mov rax, rdx",
            "    xor ecx, ecx",
            "    cmp rsi, 32",
            "    jb .Lscalar_entry",
            "    lea r8, [rsi - 32]",
            *_emit_const_loads(t_reg_map, tr_plan.constants, ".Lt"),
            *init_vec,
            "    .p2align 4",
            *hot_lines,
            *horiz,
            "    vzeroupper",
            ".Lscalar_entry:",
            "    cmp rcx, rsi",
            "    jae .Ldone",
            "    lea r10, [rip + .Lscalar_tr_lut]",
            ".Lscalar_loop:",
            "    movzx r11d, byte ptr [rdi + rcx]",
            "    movzx r11d, byte ptr [r10 + r11]",
            scalar_comb,
            "    inc rcx",
            "    cmp rcx, rsi",
            "    jb .Lscalar_loop",
            ".Ldone:",
            "    ret",
            f"{code_end_lbl}:",
        ]
        for cname, cbytes in tr_plan.constants:
            if cname in t_reg_map and all(b == 0 for b in cbytes):
                continue
            asm_lines.extend(_emit_rodata_bytes(f".Lt_{cname}", cbytes, align=32))
        asm_lines.extend(_emit_rodata_bytes(".Lscalar_tr_lut", tr.to_bytes(), align=16))
        abi_sig = "fn(*const u8, usize, u64) -> u64"
    else:
        raise ValueError(f"unsupported loop kind: {spec.kind}")

    asm_source = "\n".join(asm_lines) + "\n"
    code, offsets = _assemble_kernel(sym, asm_source)
    code_end = offsets.get(code_end_lbl, len(code))
    kernel = SynthesizedKernel(
        spec=spec,
        symbol=sym,
        abi_sig=abi_sig,
        required_features=tuple(sorted(req_feats)),
        predicate_plan=pred_plan,
        transform_plan=tr_plan,
        asm_source=asm_source,
        hot_loop_asm=hot_loop_asm,
        code_bytes=code,
        code_end=code_end,
        code_sha256=hashlib.sha256(code).hexdigest(),
        text_offset_map=offsets,
        metadata={
            "pred_tier": pred_plan.tier if pred_plan else None,
            "tr_tier": tr_plan.tier if tr_plan else None,
            "uica_pred_cpi": pred_plan.uica_cpi if pred_plan else None,
            "uica_tr_cpi": tr_plan.uica_cpi if tr_plan else None,
        },
    )
    kernel.decode_instructions()
    return kernel


def _synth_parameterized_kernel(
    spec: LoopSpec,
    sym: str,
    feats_avail: set[str],
) -> SynthesizedKernel:
    """Synthesize AVX2 vpbroadcastb parameterized kernels (eq_byte / ne_byte / xor_byte)."""
    code_end_lbl = f"__pare_code_end_{sym}"
    req = {"avx2"}
    if spec.kind == "scan_until" and spec.param_kind in ("eq_byte", "ne_byte"):
        if "bmi1" not in feats_avail:
            raise ValueError("bmi1 required for parameterized scan_until")
        req.add("bmi1")
        is_ne = spec.param_kind == "ne_byte"
        hot_lines = [
            ".Lloop:",
            "    vmovdqu ymm0, [rdi + rax]",
            "    vpcmpeqb ymm0, ymm0, ymm6",
            "    vpmovmskb ecx, ymm0",
        ]
        if is_ne:
            hot_lines.extend(["    not ecx", "    test ecx, ecx", "    jnz .Lfound"])
        else:
            hot_lines.extend(["    test ecx, ecx", "    jnz .Lfound"])
        hot_lines.extend([
            "    add rax, 32",
            "    cmp rax, r8",
            "    jbe .Lloop",
        ])
        asm_lines = [
            "    xor eax, eax",
            "    cmp rsi, 32",
            "    jb .Lscalar_entry",
            "    lea r8, [rsi - 32]",
            "    vmovd xmm6, edx",
            "    vpbroadcastb ymm6, xmm6",
            "    .p2align 4",
            *hot_lines,
            "    vzeroupper",
            ".Lscalar_entry:",
            "    cmp rax, rsi",
            "    jae .Ldone",
            ".Lscalar_loop:",
            "    cmp byte ptr [rdi + rax], dl",
            "    jne .Ldone" if is_ne else "    je .Ldone",
            "    inc rax",
            "    cmp rax, rsi",
            "    jb .Lscalar_loop",
            ".Ldone:",
            "    ret",
            ".Lfound:",
            "    tzcnt ecx, ecx",
            "    add rax, rcx",
            "    vzeroupper",
            "    ret",
            f"{code_end_lbl}:",
        ]
        abi_sig = "fn(*const u8, usize, u8) -> usize"
    elif spec.kind == "count_match" and spec.param_kind in ("eq_byte", "ne_byte"):
        if "popcnt" not in feats_avail:
            raise ValueError("popcnt required for parameterized count_match")
        req.add("popcnt")
        is_ne = spec.param_kind == "ne_byte"
        hot_lines = [
            ".Lloop:",
            "    vmovdqu ymm0, [rdi + rcx]",
            "    vpcmpeqb ymm0, ymm0, ymm6",
            "    vpmovmskb r9d, ymm0",
        ]
        if is_ne:
            hot_lines.append("    not r9d")
        hot_lines.extend([
            "    popcnt r9d, r9d",
            "    add rax, r9",
            "    add rcx, 32",
            "    cmp rcx, r8",
            "    jbe .Lloop",
        ])
        asm_lines = [
            "    xor eax, eax",
            "    xor ecx, ecx",
            "    cmp rsi, 32",
            "    jb .Lscalar_entry",
            "    lea r8, [rsi - 32]",
            "    vmovd xmm6, edx",
            "    vpbroadcastb ymm6, xmm6",
            "    .p2align 4",
            *hot_lines,
            "    vzeroupper",
            ".Lscalar_entry:",
            "    cmp rcx, rsi",
            "    jae .Ldone",
            ".Lscalar_loop:",
            "    xor r9d, r9d",
            "    cmp byte ptr [rdi + rcx], dl",
            "    setne r9b" if is_ne else "    sete r9b",
            "    add rax, r9",
            "    inc rcx",
            "    cmp rcx, rsi",
            "    jb .Lscalar_loop",
            ".Ldone:",
            "    ret",
            f"{code_end_lbl}:",
        ]
        abi_sig = "fn(*const u8, usize, u8) -> u64"
    elif spec.kind == "lane_map" and spec.param_kind == "xor_byte":
        hot_lines = [
            ".Lloop:",
            "    vmovdqu ymm0, [rsi + rax]",
            "    vpxor ymm0, ymm0, ymm6",
            "    vmovdqu [rdi + rax], ymm0",
            "    add rax, 32",
            "    cmp rax, r8",
            "    jbe .Lloop",
        ]
        asm_lines = [
            "    xor eax, eax",
            "    cmp rdx, 32",
            "    jb .Lscalar_entry",
            "    cmp rdi, rsi",
            "    je .Lvec_ok",
            "    mov r9, rdi",
            "    sub r9, rsi",
            "    cmp r9, rdx",
            "    jb .Lscalar_entry",
            "    mov r9, rsi",
            "    sub r9, rdi",
            "    cmp r9, rdx",
            "    jb .Lscalar_entry",
            ".Lvec_ok:",
            "    lea r8, [rdx - 32]",
            "    vmovd xmm6, ecx",
            "    vpbroadcastb ymm6, xmm6",
            "    .p2align 4",
            *hot_lines,
            "    vzeroupper",
            ".Lscalar_entry:",
            "    cmp rax, rdx",
            "    jae .Ldone",
            ".Lscalar_loop:",
            "    mov r10b, byte ptr [rsi + rax]",
            "    xor r10b, cl",
            "    mov byte ptr [rdi + rax], r10b",
            "    inc rax",
            "    cmp rax, rdx",
            "    jb .Lscalar_loop",
            ".Ldone:",
            "    ret",
            f"{code_end_lbl}:",
        ]
        abi_sig = "fn(*mut u8, *const u8, usize, u8)"
    else:
        raise ValueError(f"unsupported parameterized kernel: {spec.kind}/{spec.param_kind}")

    asm_source = "\n".join(asm_lines) + "\n"
    code, offsets = _assemble_kernel(sym, asm_source)
    code_end = offsets.get(code_end_lbl, len(code))
    k = SynthesizedKernel(
        spec=spec,
        symbol=sym,
        abi_sig=abi_sig,
        required_features=tuple(sorted(req)),
        predicate_plan=None,
        transform_plan=None,
        asm_source=asm_source,
        hot_loop_asm="\n".join(hot_lines),
        code_bytes=code,
        code_end=code_end,
        code_sha256=hashlib.sha256(code).hexdigest(),
        text_offset_map=offsets,
        metadata={"param_kind": spec.param_kind},
    )
    k.decode_instructions()
    return k
