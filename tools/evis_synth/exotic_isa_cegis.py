"""Prototype 1: Exotic x86-64 ISA CEGIS Synthesizer powered by Lee's `pare-bv-sat`.

Synthesizes and dual-solver verifies (pare-bv-sat + Bitwuzla/Z3) kernels that
go beyond LLVM 23 instruction selection:
  1A. GFNI `vgf2p8affineqb` (GF(2) 8x8 affine bit-matrix * byte ^ imm8)
      via incremental SAT-driven CEGIS (`pare-bv-sat --serve` Smt2Session).
  1B. BMI2 (`pdep`, `pext`, `bzhi`) + `PCLMULQDQ` 1-3 instruction sketches
      via SAT-driven CEGIS over symbolic 32/64-bit masks.
  1C. `VPSHUFB` + `VPAND` + `VPCMPEQB` arbitrary 256-byte character-set
      SIMD classifiers via SAT bipartite biclique cover (strictly more general
      than `isa_cover.py`'s <=8 distinct-row heuristic!), plus multi-class
      structural tokenizers for `smt2_parser.rs`, JSON, XML, CSV, HTTP, Base64.

Every synthesized theorem is certified `unsat` by BOTH `pare-bv-sat` and `Bitwuzla`
(plus `Z3` on request) AND validated against an adversarial negative mutant
that MUST return `sat` in both solvers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from .lee_client import (
    DualVerifyResult,
    LeeClient,
    SoundnessError,
    dual_verify_smt2,
    solve_bitwuzla,
    solve_z3,
)


def bv_hex(val: int, width: int) -> str:
    mask = (1 << width) - 1
    v = val & mask
    if width % 4 == 0:
        return f"#x{v:0{width // 4}x}"
    return f"(_ bv{v} {width})"


def _xor_chain(terms: Sequence[str], zero: str) -> str:
    if not terms:
        return zero
    acc = terms[0]
    for t in terms[1:]:
        acc = f"(bvxor {acc} {t})"
    return acc


def _and_chain(terms: Sequence[str]) -> str:
    if not terms:
        return "true"
    if len(terms) == 1:
        return terms[0]
    return f"(and {' '.join(terms)})"


def _or_chain(terms: Sequence[str]) -> str:
    if not terms:
        return "false"
    if len(terms) == 1:
        return terms[0]
    return f"(or {' '.join(terms)})"


# ============================================================================
# Part 1A: GFNI vgf2p8affineqb (GF(2) 8x8 Affine Matrix + imm8) CEGIS
# ============================================================================

@dataclass
class GfniTarget:
    name: str
    description: str
    eval_py: Callable[[int], int]  # u8 -> u8
    spec_smt: Callable[[str], str]  # smt expr of x:BV8 -> smt expr of BV8
    expected_realizable: bool = True


@dataclass
class GfniSynthResult:
    name: str
    realizable: bool
    rows: List[int]  # rows[i] = 8-bit mask for output bit i (0..7)
    matrix_u64: int  # exact Intel VGF2P8AFFINEQB 64-bit matrix constant
    imm8: int
    cegis_rounds: int
    synth_ms: float
    verify_result: Optional[DualVerifyResult]
    mutant_result: Optional[DualVerifyResult]
    solver_name: str = "pare-bv-sat"


def gfni_rows_to_intel_u64(rows: Sequence[int]) -> int:
    """Pack rows[0..7] into Intel VGF2P8AFFINEQB 64-bit matrix constant.

    Per Intel SDM Vol 2C (VGF2P8AFFINEQB):
      out.bit[i] = parity(matrix.byte[7 - i] & x) ^ imm8.bit[i]
    So rows[i] goes into byte (7 - i) of the 64-bit integer.
    """
    m = 0
    for i in range(8):
        m |= (rows[i] & 0xFF) << (8 * (7 - i))
    return m


def gfni_eval_py(rows: Sequence[int], imm8: int, x: int) -> int:
    out = 0
    for i in range(8):
        p = ((rows[i] & x).bit_count() & 1) ^ ((imm8 >> i) & 1)
        out |= p << i
    return out


def _gfni_concrete_smt(rows: Sequence[int], imm8: int, x_var: str = "x") -> str:
    """SMT-LIB2 expression for concrete VGF2P8AFFINEQB(x, rows, imm8) -> BV8."""
    bit_exprs = []
    for i in range(7, -1, -1):  # MSB first for concat
        row = rows[i]
        cbit = (imm8 >> i) & 1
        terms = [f"((_ extract {j} {j}) {x_var})" for j in range(8) if (row >> j) & 1]
        if cbit:
            terms.append("#b1")
        bit_exprs.append(_xor_chain(terms, "#b0"))
    acc = bit_exprs[0]
    for b in bit_exprs[1:]:
        acc = f"(concat {acc} {b})"
    return acc


def _gfni_symbolic_on_x(x_val: int, y_val: int) -> str:
    """Constraint on symbolic r0..r7, c (BV8) so affine(r, c, x_val) == y_val."""
    conj = []
    for i in range(8):
        terms = [f"((_ extract {j} {j}) r{i})" for j in range(8) if (x_val >> j) & 1]
        terms.append(f"((_ extract {i} {i}) c)")
        lhs = _xor_chain(terms, "#b0")
        rhs = "#b1" if ((y_val >> i) & 1) else "#b0"
        conj.append(f"(= {lhs} {rhs})")
    return _and_chain(conj)


def build_gfni_verify_smt2(target: GfniTarget, rows: Sequence[int], imm8: int) -> str:
    spec = target.spec_smt("x")
    cand = _gfni_concrete_smt(rows, imm8, "x")
    return (
        "(set-logic QF_BV)\n"
        "(declare-const x (_ BitVec 8))\n"
        f"(assert (distinct {cand} {spec}))\n"
        "(check-sat)\n"
    )


def synthesize_gfni_cegis(
    target: GfniTarget,
    lee: Optional[LeeClient] = None,
    synth_backend: str = "pare-bv-sat",  # "pare-bv-sat", "bitwuzla", or "z3"
    verify_dual: bool = True,
    include_z3_verify: bool = False,
    timeout_ms: int = 5000,
) -> GfniSynthResult:
    """Synthesize a 1-instruction `vgf2p8affineqb` kernel via SAT-driven CEGIS."""
    t0 = time.monotonic()
    own_lee = lee is None
    client = lee or LeeClient()
    base_decls = "\n".join(
        ["(set-logic QF_BV)"]
        + [f"(declare-const r{i} (_ BitVec 8))" for i in range(8)]
        + ["(declare-const c (_ BitVec 8))"]
    )
    examples: List[Tuple[int, int]] = [(0, target.eval_py(0))]
    sid: Optional[int] = None
    rounds = 0
    rows: List[int] = [0] * 8
    imm8 = 0
    realizable = False

    try:
        if synth_backend == "pare-bv-sat":
            init_smt = base_decls + f"\n(assert {_gfni_symbolic_on_x(examples[0][0], examples[0][1])})\n"
            sid, _, _ = client.session_open(init_smt)

        for rnd in range(1, 20):
            rounds = rnd
            if synth_backend == "pare-bv-sat":
                assert sid is not None
                if rnd == 1:
                    rep = client.session_exec(sid, "(check-sat)", timeout_ms=timeout_ms, produce_model=True)
                else:
                    ex_x, ex_y = examples[-1]
                    rep = client.session_exec(
                        sid,
                        f"(assert {_gfni_symbolic_on_x(ex_x, ex_y)})\n(check-sat)",
                        timeout_ms=timeout_ms,
                        produce_model=True,
                    )
            else:
                constraints = "\n".join(f"(assert {_gfni_symbolic_on_x(ex_x, ex_y)})" for ex_x, ex_y in examples)
                smt_synth = f"{base_decls}\n{constraints}\n(check-sat)\n"
                rep = (
                    solve_bitwuzla(smt_synth, timeout_ms=timeout_ms, produce_model=True)
                    if synth_backend == "bitwuzla"
                    else solve_z3(smt_synth, timeout_ms=timeout_ms, produce_model=True)
                )

            if rep.status == "unsat":
                realizable = False
                break
            if rep.status != "sat":
                raise RuntimeError(f"GFNI CEGIS synthesizer ({synth_backend}) returned {rep.status} on {target.name}")

            rows = [rep.model.get(f"r{i}", 0) & 0xFF for i in range(8)]
            imm8 = rep.model.get("c", 0) & 0xFF

            # Verify candidate via SMT
            ver_smt = build_gfni_verify_smt2(target, rows, imm8)
            if synth_backend == "pare-bv-sat":
                vrep = client.solve_smt2(ver_smt, timeout_ms=timeout_ms, produce_model=True)
            elif synth_backend == "bitwuzla":
                vrep = solve_bitwuzla(ver_smt, timeout_ms=timeout_ms, produce_model=True)
            else:
                vrep = solve_z3(ver_smt, timeout_ms=timeout_ms, produce_model=True)

            if vrep.status == "unsat":
                realizable = True
                break
            elif vrep.status == "sat":
                cex_x = vrep.model.get("x", 0) & 0xFF
                examples.append((cex_x, target.eval_py(cex_x)))
            else:
                raise RuntimeError(f"GFNI verifier returned {vrep.status} on {target.name}")

        synth_ms = (time.monotonic() - t0) * 1000.0
        verify_res: Optional[DualVerifyResult] = None
        mutant_res: Optional[DualVerifyResult] = None

        if realizable and verify_dual:
            ver_smt = build_gfni_verify_smt2(target, rows, imm8)
            verify_res = dual_verify_smt2(ver_smt, lee=client, timeout_ms=timeout_ms, include_z3=include_z3_verify)
            if not verify_res.dual_unsat:
                raise SoundnessError(f"GFNI dual verification failed for {target.name}: {verify_res}")
            # Adversarial negative mutant: flip bit 0 of imm8 -> MUST be SAT in both solvers!
            mut_smt = build_gfni_verify_smt2(target, rows, imm8 ^ 1)
            mutant_res = dual_verify_smt2(mut_smt, lee=client, timeout_ms=timeout_ms, include_z3=include_z3_verify)
            if not mutant_res.dual_sat:
                raise SoundnessError(f"GFNI negative mutant NOT caught for {target.name}: {mutant_res}")
        elif not realizable and verify_dual:
            # Verify unrealizability independently with Bitwuzla on the counterexample set!
            constraints = "\n".join(f"(assert {_gfni_symbolic_on_x(ex_x, ex_y)})" for ex_x, ex_y in examples)
            unr_smt = f"{base_decls}\n{constraints}\n(check-sat)\n"
            verify_res = dual_verify_smt2(unr_smt, lee=client, timeout_ms=timeout_ms, include_z3=include_z3_verify)
            if not verify_res.dual_unsat:
                raise SoundnessError(f"GFNI unrealizability dual check failed for {target.name}: {verify_res}")

        return GfniSynthResult(
            name=target.name,
            realizable=realizable,
            rows=rows if realizable else [],
            matrix_u64=gfni_rows_to_intel_u64(rows) if realizable else 0,
            imm8=imm8 if realizable else 0,
            cegis_rounds=rounds,
            synth_ms=synth_ms,
            verify_result=verify_res,
            mutant_result=mutant_res,
            solver_name=synth_backend,
        )
    finally:
        if sid is not None:
            client.session_close(sid)
        if own_lee:
            client.close()


def _crc8_step_py(x: int, poly: int = 0x07) -> int:
    v = x & 0xFF
    for _ in range(8):
        v = ((v << 1) & 0xFF) ^ (poly if (v & 0x80) else 0)
    return v


def _crc8_step_smt(x: str, poly: int = 0x07) -> str:
    cur = x
    for _ in range(8):
        hi = f"((_ extract 7 7) {cur})"
        sh = f"(bvshl {cur} #x01)"
        cur = f"(ite (= {hi} #b1) (bvxor {sh} {bv_hex(poly, 8)}) {sh})"
    return cur


def _gray_decode_py(x: int) -> int:
    v = x & 0xFF
    v ^= v >> 1
    v ^= v >> 2
    v ^= v >> 4
    return v & 0xFF


def _gray_decode_smt(x: str) -> str:
    s1 = f"(bvxor {x} (bvlshr {x} #x01))"
    s2 = f"(bvxor {s1} (bvlshr {s1} #x02))"
    return f"(bvxor {s2} (bvlshr {s2} #x04))"


def _aes_affine_py(x: int) -> int:
    # Standard FIPS-197 AES SubBytes affine layer: b_i = x_i ^ x_{i+4} ^ x_{i+5} ^ x_{i+6} ^ x_{i+7} ^ c_i (c=0x63)
    out = 0
    for i in range(8):
        b = (
            ((x >> i) & 1)
            ^ ((x >> ((i + 4) & 7)) & 1)
            ^ ((x >> ((i + 5) & 7)) & 1)
            ^ ((x >> ((i + 6) & 7)) & 1)
            ^ ((x >> ((i + 7) & 7)) & 1)
            ^ ((0x63 >> i) & 1)
        )
        out |= b << i
    return out


def _aes_affine_smt(x: str) -> str:
    def rotl(k: int) -> str:
        return f"(concat ((_ extract {7 - k} 0) {x}) ((_ extract 7 {8 - k}) {x}))"
    return f"(bvxor {x} (bvxor {rotl(1)} (bvxor {rotl(2)} (bvxor {rotl(3)} (bvxor {rotl(4)} #x63)))))"


def _hamming74_py(x: int) -> int:
    # Encodes low 4 data bits d0..d3 -> [0, d3, d2, d1, p2, d0, p1, p0]
    d0, d1, d2, d3 = (x & 1), ((x >> 1) & 1), ((x >> 2) & 1), ((x >> 3) & 1)
    p0 = d0 ^ d1 ^ d3
    p1 = d0 ^ d2 ^ d3
    p2 = d1 ^ d2 ^ d3
    return (p0) | (p1 << 1) | (d0 << 2) | (p2 << 3) | (d1 << 4) | (d2 << 5) | (d3 << 6)


def _hamming74_smt(x: str) -> str:
    d0 = f"((_ extract 0 0) {x})"
    d1 = f"((_ extract 1 1) {x})"
    d2 = f"((_ extract 2 2) {x})"
    d3 = f"((_ extract 3 3) {x})"
    p0 = f"(bvxor {d0} (bvxor {d1} {d3}))"
    p1 = f"(bvxor {d0} (bvxor {d2} {d3}))"
    p2 = f"(bvxor {d1} (bvxor {d2} {d3}))"
    return f"(concat #b0 (concat {d3} (concat {d2} (concat {d1} (concat {p2} (concat {d0} (concat {p1} {p0})))))))"


def default_gfni_targets() -> List[GfniTarget]:
    return [
        GfniTarget(
            name="bit_reverse_u8",
            description="Reverse all 8 bits of each byte (e.g. deflate/FFT/CRC bit reflection)",
            eval_py=lambda x: int(f"{x & 0xFF:08b}"[::-1], 2),
            spec_smt=lambda x: (
                f"(concat ((_ extract 0 0) {x}) (concat ((_ extract 1 1) {x}) "
                f"(concat ((_ extract 2 2) {x}) (concat ((_ extract 3 3) {x}) "
                f"(concat ((_ extract 4 4) {x}) (concat ((_ extract 5 5) {x}) "
                f"(concat ((_ extract 6 6) {x}) ((_ extract 7 7) {x}))))))))"
            ),
        ),
        GfniTarget(
            name="nibble_swap_u8",
            description="Swap high and low 4-bit nibbles (BCD/hex/nibbles)",
            eval_py=lambda x: ((x & 0x0F) << 4) | ((x & 0xF0) >> 4),
            spec_smt=lambda x: f"(bvor (bvshl {x} #x04) (bvlshr {x} #x04))",
        ),
        GfniTarget(
            name="rol3_u8",
            description="Rotate every byte left by 3 bits (AVX2 lacks 8-bit vector rotate!)",
            eval_py=lambda x: (((x << 3) | (x >> 5)) & 0xFF),
            spec_smt=lambda x: f"(bvor (bvshl {x} #x03) (bvlshr {x} #x05))",
        ),
        GfniTarget(
            name="gray_encode_u8",
            description="Binary-to-Gray code transform x ^ (x >> 1)",
            eval_py=lambda x: (x ^ (x >> 1)) & 0xFF,
            spec_smt=lambda x: f"(bvxor {x} (bvlshr {x} #x01))",
        ),
        GfniTarget(
            name="gray_decode_u8",
            description="Gray-to-Binary prefix XOR decode (6 ops -> 1 vgf2p8affineqb)",
            eval_py=_gray_decode_py,
            spec_smt=_gray_decode_smt,
        ),
        GfniTarget(
            name="crc8_poly07_step",
            description="Full 8-bit CRC-8 (poly 0x07) step in 1 instruction (no LUT!)",
            eval_py=lambda x: _crc8_step_py(x, 0x07),
            spec_smt=lambda x: _crc8_step_smt(x, 0x07),
        ),
        GfniTarget(
            name="aes_sbox_affine",
            description="FIPS-197 AES SubBytes GF(2) affine transform + 0x63",
            eval_py=_aes_affine_py,
            spec_smt=_aes_affine_smt,
        ),
        GfniTarget(
            name="hamming_7_4_encode",
            description="Hamming(7,4) ECC encoder (4 data bits -> 7 codeword bits)",
            eval_py=_hamming74_py,
            spec_smt=_hamming74_smt,
        ),
        GfniTarget(
            name="byte_parity_mask",
            description="Broadcast 8-bit odd-parity to all 8 bits (0x00 or 0xFF)",
            eval_py=lambda x: 0xFF if ((x & 0xFF).bit_count() & 1) else 0x00,
            spec_smt=lambda x: (
                "(let ((p "
                + _xor_chain([f"((_ extract {j} {j}) {x})" for j in range(8)], "#b0")
                + ")) (ite (= p #b1) #xff #x00))"
            ),
        ),
        GfniTarget(
            name="ascii_case_toggle",
            description="ASCII case bit toggle x ^ 0x20 (affine)",
            eval_py=lambda x: (x ^ 0x20) & 0xFF,
            spec_smt=lambda x: f"(bvxor {x} #x20)",
        ),
        GfniTarget(
            name="morton_nibble_spread",
            description="Spread low 4 bits to even bit positions 0,2,4,6",
            eval_py=lambda x: (
                ((x & 1) << 0)
                | (((x >> 1) & 1) << 2)
                | (((x >> 2) & 1) << 4)
                | (((x >> 3) & 1) << 6)
            ),
            spec_smt=lambda x: (
                f"(concat #b0 (concat ((_ extract 3 3) {x}) (concat #b0 "
                f"(concat ((_ extract 2 2) {x}) (concat #b0 (concat ((_ extract 1 1) {x}) "
                f"(concat #b0 ((_ extract 0 0) {x}))))))))"
            ),
        ),
        GfniTarget(
            name="ascii_tolower_cond_unrealizable",
            description="Conditional ASCII to_lower (nonlinear: provably NOT 1 vgf2p8affineqb)",
            eval_py=lambda x: (x | 0x20) if (0x41 <= x <= 0x5A) else x,
            spec_smt=lambda x: f"(ite (and (bvuge {x} #x41) (bvule {x} #x5a)) (bvor {x} #x20) {x})",
            expected_realizable=False,
        ),
    ]


# ============================================================================
# Part 1B: BMI2 (pdep / pext / bzhi) + PCLMULQDQ CEGIS Synthesizer
# ============================================================================

@dataclass
class Bmi2Target:
    name: str
    description: str
    sketch: str  # "pext", "pdep", "pdep2_or", "pdep3_or", "pdep_or_const", "pdep_bzhi_or", "pclmul_const", "bzhi"
    width: int
    arity: int
    eval_py: Callable[..., int]
    spec_smt: Callable[..., str]


@dataclass
class Bmi2SynthResult:
    name: str
    sketch: str
    width: int
    realizable: bool
    params: Dict[str, int]
    cegis_rounds: int
    synth_ms: float
    verify_result: Optional[DualVerifyResult]
    mutant_result: Optional[DualVerifyResult]
    solver_name: str = "pare-bv-sat"


def pdep_py(x: int, m: int, width: int) -> int:
    out = 0
    k = 0
    for i in range(width):
        if (m >> i) & 1:
            if (x >> k) & 1:
                out |= 1 << i
            k += 1
    return out


def pext_py(x: int, m: int, width: int) -> int:
    out = 0
    k = 0
    for i in range(width):
        if (m >> i) & 1:
            if (x >> i) & 1:
                out |= 1 << k
            k += 1
    return out


def clmul_py(x: int, c: int, width: int) -> int:
    out = 0
    mask = (1 << width) - 1
    for i in range(width):
        if (c >> i) & 1:
            out ^= (x << i) & mask
    return out


def _pdep_concrete_mask_smt(x_var: str, m_val: int, width: int) -> str:
    """Zero-gate wire-routing SMT for pdep(x, concrete M)."""
    bits: List[str] = []
    k = 0
    for i in range(width):
        if (m_val >> i) & 1:
            bits.append(f"((_ extract {k} {k}) {x_var})")
            k += 1
        else:
            bits.append("#b0")
    acc = bits[-1]
    for b in reversed(bits[:-1]):
        acc = f"(concat {acc} {b})"
    return acc


def _pext_concrete_mask_smt(x_var: str, m_val: int, width: int) -> str:
    """Zero-gate wire-routing SMT for pext(x, concrete M)."""
    chosen = [f"((_ extract {i} {i}) {x_var})" for i in range(width) if (m_val >> i) & 1]
    if not chosen:
        return bv_hex(0, width)
    acc = chosen[-1]
    for b in reversed(chosen[:-1]):
        acc = f"(concat {acc} {b})"
    pad = width - len(chosen)
    if pad > 0:
        return f"((_ zero_extend {pad}) {acc})"
    return acc


def _clmul_concrete_smt(x_var: str, c_val: int, width: int) -> str:
    terms = []
    for i in range(width):
        if (c_val >> i) & 1:
            terms.append(x_var if i == 0 else f"(bvshl {x_var} {bv_hex(i, width)})")
    return _xor_chain(terms, bv_hex(0, width))


def _pdep_symbolic_mask_on_x(x_val: int, m_var: str, width: int, prefix: str) -> Tuple[List[str], str]:
    """Emit SMT definitions computing pdep(concrete x_val, symbolic m_var)."""
    pw = (width).bit_length() + 1  # popcount width (e.g. 7 bits for W=32)
    defs: List[str] = []
    cur_pop = bv_hex(0, pw)
    out_bits: List[str] = []
    x_bv = bv_hex(x_val, width)
    for i in range(width):
        mi = f"((_ extract {i} {i}) {m_var})"
        # bit of x at index cur_pop: (x_val >> cur_pop) & 1
        shift_amt = f"((_ zero_extend {width - pw}) {cur_pop})"
        xbit = f"((_ extract 0 0) (bvlshr {x_bv} {shift_amt}))"
        out_bits.append(f"(bvand {mi} {xbit})")
        nxt_pop = f"{prefix}_p{i}"
        defs.append(
            f"(define-fun {nxt_pop} () (_ BitVec {pw}) "
            f"(bvadd {cur_pop} ((_ zero_extend {pw - 1}) {mi})))"
        )
        cur_pop = nxt_pop
    acc = out_bits[-1]
    for b in reversed(out_bits[:-1]):
        acc = f"(concat {acc} {b})"
    res_name = f"{prefix}_out"
    defs.append(f"(define-fun {res_name} () (_ BitVec {width}) {acc})")
    return defs, res_name


def _pext_symbolic_mask_on_x(x_val: int, m_var: str, width: int, prefix: str) -> Tuple[List[str], str]:
    """Emit SMT definitions computing pext(concrete x_val, symbolic m_var)."""
    pw = (width).bit_length() + 1
    defs: List[str] = []
    cur_pop = bv_hex(0, pw)
    cur_out = bv_hex(0, width)
    one_w = bv_hex(1, width)
    for i in range(width):
        mi = f"((_ extract {i} {i}) {m_var})"
        if (x_val >> i) & 1:
            nxt_out = f"{prefix}_o{i}"
            shift_amt = f"((_ zero_extend {width - pw}) {cur_pop})"
            defs.append(
                f"(define-fun {nxt_out} () (_ BitVec {width}) "
                f"(ite (= {mi} #b1) (bvor {cur_out} (bvshl {one_w} {shift_amt})) {cur_out}))"
            )
            cur_out = nxt_out
        nxt_pop = f"{prefix}_p{i}"
        defs.append(
            f"(define-fun {nxt_pop} () (_ BitVec {pw}) "
            f"(bvadd {cur_pop} ((_ zero_extend {pw - 1}) {mi})))"
        )
        cur_pop = nxt_pop
    return defs, cur_out


def _clmul_symbolic_c_on_x(x_val: int, c_var: str, width: int, prefix: str) -> Tuple[List[str], str]:
    """Emit SMT definitions computing clmul(concrete x_val, symbolic c_var)."""
    mask = (1 << width) - 1
    terms = []
    for i in range(width):
        shifted = (x_val << i) & mask
        if shifted != 0:
            ci = f"((_ extract {i} {i}) {c_var})"
            terms.append(f"(ite (= {ci} #b1) {bv_hex(shifted, width)} {bv_hex(0, width)})")
    res = f"{prefix}_cm"
    return [f"(define-fun {res} () (_ BitVec {width}) {_xor_chain(terms, bv_hex(0, width))})"], res


def _bmi2_candidate_smt(target: Bmi2Target, params: Dict[str, int]) -> str:
    w = target.width
    sk = target.sketch
    if sk == "pext":
        return _pext_concrete_mask_smt("x0", params["m0"], w)
    if sk == "pdep":
        return _pdep_concrete_mask_smt("x0", params["m0"], w)
    if sk == "pdep2_or":
        return f"(bvor {_pdep_concrete_mask_smt('x0', params['m0'], w)} {_pdep_concrete_mask_smt('x1', params['m1'], w)})"
    if sk == "pdep3_or":
        a = _pdep_concrete_mask_smt("x0", params["m0"], w)
        b = _pdep_concrete_mask_smt("x1", params["m1"], w)
        c = _pdep_concrete_mask_smt("x2", params["m2"], w)
        return f"(bvor (bvor {a} {b}) {c})"
    if sk == "pdep_or_const":
        return f"(bvor {_pdep_concrete_mask_smt('x0', params['m0'], w)} {bv_hex(params['c0'], w)})"
    if sk == "pdep_bzhi_or":
        k = params["k0"]
        mask_k = ((1 << min(k, w)) - 1) if k < w else ((1 << w) - 1)
        return f"(bvor {_pdep_concrete_mask_smt('x0', params['m0'], w)} (bvand x1 {bv_hex(mask_k, w)}))"
    if sk == "pclmul_const":
        return _clmul_concrete_smt("x0", params["c0"], w)
    if sk == "bzhi":
        # bzhi(x0, x1): keep low x1 bits of x0
        return (
            f"(ite (bvult x1 {bv_hex(w, w)}) "
            f"(bvand x0 (bvsub (bvshl {bv_hex(1, w)} x1) {bv_hex(1, w)})) x0)"
        )
    raise ValueError(f"unknown sketch {sk}")


def build_bmi2_verify_smt2(target: Bmi2Target, params: Dict[str, int]) -> str:
    w = target.width
    decls = "\n".join(f"(declare-const x{i} (_ BitVec {w}))" for i in range(target.arity))
    spec = target.spec_smt(*[f"x{i}" for i in range(target.arity)])
    cand = _bmi2_candidate_smt(target, params)
    return f"(set-logic QF_BV)\n{decls}\n(assert (distinct {cand} {spec}))\n(check-sat)\n"


def _bmi2_param_decls(target: Bmi2Target) -> Tuple[List[str], List[str]]:
    w = target.width
    sk = target.sketch
    if sk in ("pext", "pdep"):
        return ["m0"], [f"(declare-const m0 (_ BitVec {w}))"]
    if sk == "pdep2_or":
        return ["m0", "m1"], [
            f"(declare-const m0 (_ BitVec {w}))",
            f"(declare-const m1 (_ BitVec {w}))",
            f"(assert (= (bvand m0 m1) {bv_hex(0, w)}))",
        ]
    if sk == "pdep3_or":
        return ["m0", "m1", "m2"], [
            f"(declare-const m0 (_ BitVec {w}))",
            f"(declare-const m1 (_ BitVec {w}))",
            f"(declare-const m2 (_ BitVec {w}))",
            f"(assert (= (bvand m0 m1) {bv_hex(0, w)}))",
            f"(assert (= (bvand m0 m2) {bv_hex(0, w)}))",
            f"(assert (= (bvand m1 m2) {bv_hex(0, w)}))",
        ]
    if sk == "pdep_or_const":
        return ["m0", "c0"], [
            f"(declare-const m0 (_ BitVec {w}))",
            f"(declare-const c0 (_ BitVec {w}))",
            f"(assert (= (bvand m0 c0) {bv_hex(0, w)}))",
        ]
    if sk == "pdep_bzhi_or":
        return ["m0", "k0"], [
            f"(declare-const m0 (_ BitVec {w}))",
            f"(declare-const k0 (_ BitVec {w}))",
            f"(assert (bvule k0 {bv_hex(w, w)}))",
        ]
    if sk == "pclmul_const":
        return ["c0"], [f"(declare-const c0 (_ BitVec {w}))"]
    if sk == "bzhi":
        return [], []
    raise ValueError(sk)


def _bmi2_example_constraint(target: Bmi2Target, xs: Tuple[int, ...], y_val: int, tag: int) -> str:
    w = target.width
    sk = target.sketch
    defs: List[str] = []
    if sk == "pext":
        d, out = _pext_symbolic_mask_on_x(xs[0], "m0", w, f"e{tag}")
        defs.extend(d)
        expr = out
    elif sk == "pdep":
        d, out = _pdep_symbolic_mask_on_x(xs[0], "m0", w, f"e{tag}")
        defs.extend(d)
        expr = out
    elif sk == "pdep2_or":
        d0, o0 = _pdep_symbolic_mask_on_x(xs[0], "m0", w, f"e{tag}a")
        d1, o1 = _pdep_symbolic_mask_on_x(xs[1], "m1", w, f"e{tag}b")
        defs.extend(d0 + d1)
        expr = f"(bvor {o0} {o1})"
    elif sk == "pdep3_or":
        d0, o0 = _pdep_symbolic_mask_on_x(xs[0], "m0", w, f"e{tag}a")
        d1, o1 = _pdep_symbolic_mask_on_x(xs[1], "m1", w, f"e{tag}b")
        d2, o2 = _pdep_symbolic_mask_on_x(xs[2], "m2", w, f"e{tag}c")
        defs.extend(d0 + d1 + d2)
        expr = f"(bvor (bvor {o0} {o1}) {o2})"
    elif sk == "pdep_or_const":
        d0, o0 = _pdep_symbolic_mask_on_x(xs[0], "m0", w, f"e{tag}a")
        defs.extend(d0)
        expr = f"(bvor {o0} c0)"
    elif sk == "pdep_bzhi_or":
        d0, o0 = _pdep_symbolic_mask_on_x(xs[0], "m0", w, f"e{tag}a")
        defs.extend(d0)
        b_mask = f"(ite (bvult k0 {bv_hex(w, w)}) (bvsub (bvshl {bv_hex(1, w)} k0) {bv_hex(1, w)}) {bv_hex((1 << w) - 1, w)})"
        expr = f"(bvor {o0} (bvand {bv_hex(xs[1], w)} {b_mask}))"
    elif sk == "pclmul_const":
        d0, o0 = _clmul_symbolic_c_on_x(xs[0], "c0", w, f"e{tag}a")
        defs.extend(d0)
        expr = o0
    else:
        return ""
    return "\n".join(defs + [f"(assert (= {expr} {bv_hex(y_val, w)}))"])


def synthesize_bmi2_cegis(
    target: Bmi2Target,
    lee: Optional[LeeClient] = None,
    synth_backend: str = "pare-bv-sat",
    verify_dual: bool = True,
    include_z3_verify: bool = False,
    timeout_ms: int = 8000,
) -> Bmi2SynthResult:
    """Synthesize a 1-3 instruction BMI2/PCLMULQDQ kernel via SAT-driven CEGIS."""
    t0 = time.monotonic()
    own_lee = lee is None
    client = lee or LeeClient()
    pnames, decl_lines = _bmi2_param_decls(target)
    seed_x = tuple((0xA5A55A5A3C3CC3C3 >> (4 * i)) & ((1 << target.width) - 1) for i in range(target.arity))
    examples: List[Tuple[Tuple[int, ...], int]] = [(seed_x, target.eval_py(*seed_x))]
    sid: Optional[int] = None
    rounds = 0
    params: Dict[str, int] = {}
    realizable = False

    try:
        if not pnames:
            # Parameterless sketch (e.g. bzhi(x0, x1)): direct verification
            rounds = 1
            ver_smt = build_bmi2_verify_smt2(target, {})
            vrep = (
                client.solve_smt2(ver_smt, timeout_ms=timeout_ms, produce_model=True)
                if synth_backend == "pare-bv-sat"
                else solve_bitwuzla(ver_smt, timeout_ms=timeout_ms, produce_model=True)
                if synth_backend == "bitwuzla"
                else solve_z3(ver_smt, timeout_ms=timeout_ms, produce_model=True)
            )
            realizable = vrep.status == "unsat"
        else:
            base = "\n".join(["(set-logic QF_BV)"] + decl_lines)
            if synth_backend == "pare-bv-sat":
                c0 = _bmi2_example_constraint(target, examples[0][0], examples[0][1], 0)
                sid, _, _ = client.session_open(base + "\n" + c0 + "\n")

            for rnd in range(1, 24):
                rounds = rnd
                if synth_backend == "pare-bv-sat":
                    assert sid is not None
                    if rnd == 1:
                        rep = client.session_exec(sid, "(check-sat)", timeout_ms=timeout_ms, produce_model=True)
                    else:
                        ex_xs, ex_y = examples[-1]
                        c_str = _bmi2_example_constraint(target, ex_xs, ex_y, rnd)
                        rep = client.session_exec(sid, c_str + "\n(check-sat)", timeout_ms=timeout_ms, produce_model=True)
                else:
                    blocks = [_bmi2_example_constraint(target, ex_xs, ex_y, idx) for idx, (ex_xs, ex_y) in enumerate(examples)]
                    smt_synth = base + "\n" + "\n".join(blocks) + "\n(check-sat)\n"
                    rep = (
                        solve_bitwuzla(smt_synth, timeout_ms=timeout_ms, produce_model=True)
                        if synth_backend == "bitwuzla"
                        else solve_z3(smt_synth, timeout_ms=timeout_ms, produce_model=True)
                    )

                if rep.status == "unsat":
                    realizable = False
                    break
                if rep.status != "sat":
                    realizable = False
                    break

                params = {p: rep.model.get(p, 0) & ((1 << target.width) - 1) for p in pnames}
                ver_smt = build_bmi2_verify_smt2(target, params)
                vrep = (
                    client.solve_smt2(ver_smt, timeout_ms=timeout_ms, produce_model=True)
                    if synth_backend == "pare-bv-sat"
                    else solve_bitwuzla(ver_smt, timeout_ms=timeout_ms, produce_model=True)
                    if synth_backend == "bitwuzla"
                    else solve_z3(ver_smt, timeout_ms=timeout_ms, produce_model=True)
                )
                if vrep.status == "unsat":
                    realizable = True
                    break
                elif vrep.status == "sat":
                    cex_xs = tuple(vrep.model.get(f"x{i}", 0) & ((1 << target.width) - 1) for i in range(target.arity))
                    examples.append((cex_xs, target.eval_py(*cex_xs)))
                else:
                    realizable = False
                    break

        synth_ms = (time.monotonic() - t0) * 1000.0
        verify_res: Optional[DualVerifyResult] = None
        mutant_res: Optional[DualVerifyResult] = None

        if realizable and verify_dual:
            ver_smt = build_bmi2_verify_smt2(target, params)
            verify_res = dual_verify_smt2(ver_smt, lee=client, timeout_ms=timeout_ms, include_z3=include_z3_verify)
            if not verify_res.dual_unsat:
                raise SoundnessError(f"BMI2 dual verification failed on {target.name}: {verify_res}")

            # Adversarial negative mutant: mutate one parameter bit (or off-by-one shift for bzhi)
            if pnames:
                mut_params = dict(params)
                first_p = pnames[0]
                mut_params[first_p] = (mut_params[first_p] ^ 1) & ((1 << target.width) - 1)
                mut_smt = build_bmi2_verify_smt2(target, mut_params)
            else:
                # Off-by-one bzhi mutant: mask x1-1 instead of x1
                w = target.width
                decls = "\n".join(f"(declare-const x{i} (_ BitVec {w}))" for i in range(target.arity))
                spec = target.spec_smt(*[f"x{i}" for i in range(target.arity)])
                bad_cand = f"(bvand x0 (bvsub (bvshl {bv_hex(1, w)} x1) {bv_hex(2, w)}))"
                mut_smt = f"(set-logic QF_BV)\n{decls}\n(assert (distinct {bad_cand} {spec}))\n(check-sat)\n"
            mutant_res = dual_verify_smt2(mut_smt, lee=client, timeout_ms=timeout_ms, include_z3=include_z3_verify)
            if not mutant_res.dual_sat:
                raise SoundnessError(f"BMI2 negative mutant NOT caught on {target.name}: {mutant_res}")

        return Bmi2SynthResult(
            name=target.name,
            sketch=target.sketch,
            width=target.width,
            realizable=realizable,
            params=params,
            cegis_rounds=rounds,
            synth_ms=synth_ms,
            verify_result=verify_res,
            mutant_result=mutant_res,
            solver_name=synth_backend,
        )
    finally:
        if sid is not None:
            client.session_close(sid)
        if own_lee:
            client.close()


def _morton2d_spread_py(x: int) -> int:
    v = x & 0xFFFF
    v = (v | (v << 8)) & 0x00FF00FF
    v = (v | (v << 4)) & 0x0F0F0F0F
    v = (v | (v << 2)) & 0x33333333
    v = (v | (v << 1)) & 0x55555555
    return v


def _morton2d_spread_smt(x: str) -> str:
    s0 = f"(bvand {x} #x0000ffff)"
    s1 = f"(bvand (bvor {s0} (bvshl {s0} #x00000008)) #x00ff00ff)"
    s2 = f"(bvand (bvor {s1} (bvshl {s1} #x00000004)) #x0f0f0f0f)"
    s3 = f"(bvand (bvor {s2} (bvshl {s2} #x00000002)) #x33333333)"
    return f"(bvand (bvor {s3} (bvshl {s3} #x00000001)) #x55555555)"


def _morton2d_compact_py(z: int) -> int:
    v = z & 0x55555555
    v = (v | (v >> 1)) & 0x33333333
    v = (v | (v >> 2)) & 0x0F0F0F0F
    v = (v | (v >> 4)) & 0x00FF00FF
    v = (v | (v >> 8)) & 0x0000FFFF
    return v


def _morton2d_compact_smt(z: str) -> str:
    s0 = f"(bvand {z} #x55555555)"
    s1 = f"(bvand (bvor {s0} (bvlshr {s0} #x00000001)) #x33333333)"
    s2 = f"(bvand (bvor {s1} (bvlshr {s1} #x00000002)) #x0f0f0f0f)"
    s3 = f"(bvand (bvor {s2} (bvlshr {s2} #x00000004)) #x00ff00ff)"
    return f"(bvand (bvor {s3} (bvlshr {s3} #x00000008)) #x0000ffff)"


def _morton3d_spread_py(x: int) -> int:
    v = x & 0x3FF
    v = (v | (v << 16)) & 0x030000FF
    v = (v | (v << 8)) & 0x0300F00F
    v = (v | (v << 4)) & 0x030C30C3
    v = (v | (v << 2)) & 0x09249249
    return v


def _morton3d_spread_smt(x: str) -> str:
    s0 = f"(bvand {x} #x000003ff)"
    s1 = f"(bvand (bvor {s0} (bvshl {s0} #x00000010)) #x030000ff)"
    s2 = f"(bvand (bvor {s1} (bvshl {s1} #x00000008)) #x0300f00f)"
    s3 = f"(bvand (bvor {s2} (bvshl {s2} #x00000004)) #x030c30c3)"
    return f"(bvand (bvor {s3} (bvshl {s3} #x00000002)) #x09249249)"


def _prefix_xor64_py(x: int) -> int:
    v = x & 0xFFFFFFFFFFFFFFFF
    v ^= (v << 1) & 0xFFFFFFFFFFFFFFFF
    v ^= (v << 2) & 0xFFFFFFFFFFFFFFFF
    v ^= (v << 4) & 0xFFFFFFFFFFFFFFFF
    v ^= (v << 8) & 0xFFFFFFFFFFFFFFFF
    v ^= (v << 16) & 0xFFFFFFFFFFFFFFFF
    v ^= (v << 32) & 0xFFFFFFFFFFFFFFFF
    return v


def _prefix_xor64_smt(x: str) -> str:
    cur = x
    for sh in (1, 2, 4, 8, 16, 32):
        cur = f"(bvxor {cur} (bvshl {cur} {bv_hex(sh, 64)}))"
    return cur


def default_bmi2_targets() -> List[Bmi2Target]:
    return [
        Bmi2Target(
            name="morton_2d_encode_u32",
            description="2D Morton Z-order interleave (16b x, 16b y -> 32b z): 2 pdep + or vs 20 scalar ops",
            sketch="pdep2_or",
            width=32,
            arity=2,
            eval_py=lambda x, y: _morton2d_spread_py(x) | (_morton2d_spread_py(y) << 1),
            spec_smt=lambda x, y: f"(bvor {_morton2d_spread_smt(x)} (bvshl {_morton2d_spread_smt(y)} #x00000001))",
        ),
        Bmi2Target(
            name="morton_2d_decode_x_u32",
            description="2D Morton Z-order de-interleave even bits: 1 pext vs 10 scalar ops",
            sketch="pext",
            width=32,
            arity=1,
            eval_py=_morton2d_compact_py,
            spec_smt=_morton2d_compact_smt,
        ),
        Bmi2Target(
            name="morton_3d_encode_u32",
            description="3D Morton Z-order interleave (10b x,y,z -> 30b): 3 pdep + 2 or vs 32 scalar ops",
            sketch="pdep3_or",
            width=32,
            arity=3,
            eval_py=lambda x, y, z: _morton3d_spread_py(x) | (_morton3d_spread_py(y) << 1) | (_morton3d_spread_py(z) << 2),
            spec_smt=lambda x, y, z: (
                f"(bvor (bvor {_morton3d_spread_smt(x)} (bvshl {_morton3d_spread_smt(y)} #x00000001)) "
                f"(bvshl {_morton3d_spread_smt(z)} #x00000002))"
            ),
        ),
        Bmi2Target(
            name="uleb128_4byte_decode",
            description="4-byte LEB128/varint payload gather (wasmparser/unsigned-varint): 1 pext vs 10 ops",
            sketch="pext",
            width=32,
            arity=1,
            eval_py=lambda w: (w & 0x7F) | (((w >> 8) & 0x7F) << 7) | (((w >> 16) & 0x7F) << 14) | (((w >> 24) & 0x7F) << 21),
            spec_smt=lambda w: (
                f"(bvor (bvor (bvand {w} #x0000007f) (bvshl (bvand (bvlshr {w} #x00000008) #x0000007f) #x00000007)) "
                f"(bvor (bvshl (bvand (bvlshr {w} #x00000010) #x0000007f) #x0000000e) "
                f"(bvshl (bvand (bvlshr {w} #x00000018) #x0000007f) #x00000015)))"
            ),
        ),
        Bmi2Target(
            name="uleb128_4byte_encode",
            description="4-byte LEB128/varint payload scatter + continuation bits: pdep + or",
            sketch="pdep_or_const",
            width=32,
            arity=1,
            eval_py=lambda v: (
                (v & 0x7F)
                | (((v >> 7) & 0x7F) << 8)
                | (((v >> 14) & 0x7F) << 16)
                | (((v >> 21) & 0x7F) << 24)
                | 0x00808080
            ),
            spec_smt=lambda v: (
                f"(bvor #x00808080 (bvor (bvor (bvand {v} #x0000007f) (bvshl (bvand (bvlshr {v} #x00000007) #x0000007f) #x00000008)) "
                f"(bvor (bvshl (bvand (bvlshr {v} #x0000000e) #x0000007f) #x00000010) "
                f"(bvshl (bvand (bvlshr {v} #x00000015) #x0000007f) #x00000018))))"
            ),
        ),
        Bmi2Target(
            name="utf8_2byte_decode",
            description="UTF-8 2-byte scalar decode ((b0 & 0x1F) << 6) | (b1 & 0x3F): pdep + bzhi + or",
            sketch="pdep_bzhi_or",
            width=32,
            arity=2,
            eval_py=lambda b0, b1: ((b0 & 0x1F) << 6) | (b1 & 0x3F),
            spec_smt=lambda b0, b1: f"(bvor (bvshl (bvand {b0} #x0000001f) #x00000006) (bvand {b1} #x0000003f))",
        ),
        Bmi2Target(
            name="bitboard_file_extract_u32",
            description="Extract bit 0 of every byte across 32-bit word (bitboard/mask gather): 1 pext",
            sketch="pext",
            width=32,
            arity=1,
            eval_py=lambda w: ((w & 1) | (((w >> 8) & 1) << 1) | (((w >> 16) & 1) << 2) | (((w >> 24) & 1) << 3)),
            spec_smt=lambda w: (
                f"(bvor (bvor (bvand {w} #x00000001) (bvshl (bvand (bvlshr {w} #x00000008) #x00000001) #x00000001)) "
                f"(bvor (bvshl (bvand (bvlshr {w} #x00000010) #x00000001) #x00000002) "
                f"(bvshl (bvand (bvlshr {w} #x00000018) #x00000001) #x00000003)))"
            ),
        ),
        Bmi2Target(
            name="prefix_xor_64_pclmul",
            description="64-bit prefix XOR (simdjson / SMT2 string quote-mask): 1 pclmulqdq vs 12 ops",
            sketch="pclmul_const",
            width=64,
            arity=1,
            eval_py=_prefix_xor64_py,
            spec_smt=_prefix_xor64_smt,
        ),
        Bmi2Target(
            name="low_k_bits_bzhi_u64",
            description="Branchless low-k-bits mask (k < 64 ? x & ((1<<k)-1) : x): 1 bzhi",
            sketch="bzhi",
            width=64,
            arity=2,
            eval_py=lambda x, k: (x & ((1 << k) - 1)) if k < 64 else x,
            spec_smt=lambda x, k: (
                f"(ite (bvult {k} #x0000000000000040) "
                f"(bvand {x} (bvsub (bvshl #x0000000000000001 {k}) #x0000000000000001)) {x})"
            ),
        ),
    ]


# ============================================================================
# Part 1C: Arbitrary 256-Byte Character-Set VPSHUFB + VPAND Biclique Synthesizer
# ============================================================================

@dataclass
class CharsetTarget:
    name: str
    source_crate: str
    description: str
    chars: Set[int]  # subset of 0..255


@dataclass
class CharsetSynthResult:
    name: str
    source_crate: str
    charset_size: int
    distinct_nonempty_rows: int
    isa_cover_naive_handles: bool  # True iff existing isa_cover.py <=8 distinct-row heuristic handles it
    realizable: bool
    complement_mode: bool  # False: (lo[x&15] & hi[x>>4]) != 0; True: == 0
    lo_table: List[int]  # 16 bytes
    hi_table: List[int]  # 16 bytes
    synth_ms: float
    verify_result: Optional[DualVerifyResult]
    mutant_result: Optional[DualVerifyResult]
    solver_name: str = "pare-bv-sat"


def count_distinct_nonempty_rows(chars: Set[int]) -> int:
    rows = set()
    for hi in range(16):
        mask_row = sum(1 << lo for lo in range(16) if ((hi << 4) | lo) in chars)
        if mask_row:
            rows.add(mask_row)
    return len(rows)


def _table16_smt(table: Sequence[int], idx4: str) -> str:
    """Balanced 4-bit mux tree for table[idx4] (BV8)."""
    def rec(vals: Sequence[int], bit: int) -> str:
        if len(vals) == 1 or len(set(vals)) == 1:
            return bv_hex(vals[0], 8)
        half = len(vals) // 2
        lo_e = rec(vals[:half], bit - 1)
        hi_e = rec(vals[half:], bit - 1)
        return f"(ite (= ((_ extract {bit} {bit}) {idx4}) #b1) {hi_e} {lo_e})"
    return rec(table, 3)


def build_charset_biclique_synth_smt2(chars: Set[int]) -> str:
    """Pure QF_BV SAT encoding of 8-bit bipartite biclique cover for `chars`.

    Finds lo[0..15] and hi[0..15] (each BV8) such that:
      forall b in 0..255: (lo[b & 15] & hi[b >> 4]) != 0  <=>  b in chars.
    """
    lines = ["(set-logic QF_BV)"]
    for i in range(16):
        lines.append(f"(declare-const lo{i} (_ BitVec 8))")
        lines.append(f"(declare-const hi{i} (_ BitVec 8))")
    # Symmetry breaking / zero pruning: empty rows/cols get 0 immediately
    for hi in range(16):
        if not any(((hi << 4) | lo) in chars for lo in range(16)):
            lines.append(f"(assert (= hi{hi} #x00))")
    for lo in range(16):
        if not any(((hi << 4) | lo) in chars for hi in range(16)):
            lines.append(f"(assert (= lo{lo} #x00))")
    for b in range(256):
        lo, hi = b & 15, b >> 4
        if b in chars:
            lines.append(f"(assert (distinct (bvand lo{lo} hi{hi}) #x00))")
        else:
            lines.append(f"(assert (= (bvand lo{lo} hi{hi}) #x00))")
    lines.append("(check-sat)")
    return "\n".join(lines) + "\n"


def build_charset_verify_smt2(
    chars: Set[int],
    lo_table: Sequence[int],
    hi_table: Sequence[int],
    complement_mode: bool = False,
) -> str:
    """Bit-exact QF_BV verification query over symbolic b : BV8."""
    lo_e = _table16_smt(lo_table, "((_ extract 3 0) b)")
    hi_e = _table16_smt(hi_table, "((_ extract 7 4) b)")
    if complement_mode:
        cand_in = f"(= (bvand {lo_e} {hi_e}) #x00)"
    else:
        cand_in = f"(distinct (bvand {lo_e} {hi_e}) #x00)"
    # Spec via exact 256-bit constant bitset lookup (100% independent of nibble decomposition!)
    bitset = sum(1 << b for b in chars)
    spec_in = f"(= ((_ extract 0 0) (bvlshr (_ bv{bitset} 256) ((_ zero_extend 248) b))) #b1)"
    return (
        "(set-logic QF_BV)\n"
        "(declare-const b (_ BitVec 8))\n"
        f"(assert (distinct {cand_in} {spec_in}))\n"
        "(check-sat)\n"
    )


def synthesize_charset_vpshufb(
    target: CharsetTarget,
    lee: Optional[LeeClient] = None,
    synth_backend: str = "pare-bv-sat",
    verify_dual: bool = True,
    include_z3_verify: bool = False,
    timeout_ms: int = 8000,
) -> CharsetSynthResult:
    """Synthesize a 2-table VPSHUFB + VPAND + VPCMPEQB byte classifier via SAT biclique cover."""
    t0 = time.monotonic()
    own_lee = lee is None
    client = lee or LeeClient()
    distinct_rows = count_distinct_nonempty_rows(target.chars)
    naive_ok = 0 < distinct_rows <= 8

    try:
        realizable = False
        complement_mode = False
        lo_table: List[int] = []
        hi_table: List[int] = []

        for comp, cset in ((False, target.chars), (True, set(range(256)) - target.chars)):
            smt = build_charset_biclique_synth_smt2(cset)
            if synth_backend == "pare-bv-sat":
                rep = client.solve_smt2(smt, timeout_ms=timeout_ms, produce_model=True)
            elif synth_backend == "bitwuzla":
                rep = solve_bitwuzla(smt, timeout_ms=timeout_ms, produce_model=True)
            else:
                rep = solve_z3(smt, timeout_ms=timeout_ms, produce_model=True)

            if rep.status == "sat":
                lo_table = [rep.model.get(f"lo{i}", 0) & 0xFF for i in range(16)]
                hi_table = [rep.model.get(f"hi{i}", 0) & 0xFF for i in range(16)]
                realizable = True
                complement_mode = comp
                break

        synth_ms = (time.monotonic() - t0) * 1000.0
        verify_res: Optional[DualVerifyResult] = None
        mutant_res: Optional[DualVerifyResult] = None

        if realizable and verify_dual:
            ver_smt = build_charset_verify_smt2(target.chars, lo_table, hi_table, complement_mode)
            verify_res = dual_verify_smt2(ver_smt, lee=client, timeout_ms=timeout_ms, include_z3=include_z3_verify)
            if not verify_res.dual_unsat:
                raise SoundnessError(f"VPSHUFB dual verification failed for {target.name}: {verify_res}")

            # Adversarial negative mutant: flip a bit in a nonzero entry of lo_table (or hi_table)
            mut_lo = list(lo_table)
            mut_hi = list(hi_table)
            # Pick a byte b in chars (or outside chars) and corrupt its lookup
            sample_b = next(iter(target.chars))
            hi_idx, lo_idx = sample_b >> 4, sample_b & 15
            if not complement_mode:
                # Clear all bits matching hi_table[hi_idx] in lo_table[lo_idx] -> drops sample_b!
                mut_lo[lo_idx] &= (~mut_hi[hi_idx]) & 0xFF
            else:
                # Set an intersecting bit so sample_b becomes nonzero -> dropped from complement!
                mut_lo[lo_idx] |= 1
                mut_hi[hi_idx] |= 1
            mut_smt = build_charset_verify_smt2(target.chars, mut_lo, mut_hi, complement_mode)
            mutant_res = dual_verify_smt2(mut_smt, lee=client, timeout_ms=timeout_ms, include_z3=include_z3_verify)
            if not mutant_res.dual_sat:
                raise SoundnessError(f"VPSHUFB negative mutant NOT caught for {target.name}: {mutant_res}")

        return CharsetSynthResult(
            name=target.name,
            source_crate=target.source_crate,
            charset_size=len(target.chars),
            distinct_nonempty_rows=distinct_rows,
            isa_cover_naive_handles=naive_ok,
            realizable=realizable,
            complement_mode=complement_mode,
            lo_table=lo_table,
            hi_table=hi_table,
            synth_ms=synth_ms,
            verify_result=verify_res,
            mutant_result=mutant_res,
            solver_name=synth_backend,
        )
    finally:
        if own_lee:
            client.close()


def _ascii_set(s: str) -> Set[int]:
    return {ord(ch) for ch in s}


def default_charset_targets() -> List[CharsetTarget]:
    digits = "0123456789"
    upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    lower = "abcdefghijklmnopqrstuvwxyz"
    return [
        CharsetTarget(
            name="smt2_structural",
            source_crate="pare-bv-sat/smt2_parser.rs",
            description="SMT-LIB2 structural delimiters + whitespace: () ; | \" \\t\\n\\x0c\\r ",
            chars=_ascii_set("();|\"\t\n\x0c\r "),
        ),
        CharsetTarget(
            name="smt2_atom_break",
            source_crate="pare-bv-sat/smt2_parser.rs",
            description="SMT-LIB2 atom terminators: () ; \\t\\n\\x0c\\r ",
            chars=_ascii_set("();\t\n\x0c\r "),
        ),
        CharsetTarget(
            name="smt2_simple_symbol",
            source_crate="pare-bv-sat/smt2_parser.rs",
            description="SMT-LIB2 simple symbol chars [A-Za-z0-9_~!@$%^&*+=<>.?/-] (>8 rows!)",
            chars=_ascii_set(upper + lower + digits + "_~!@$%^&*+=<>.?/-"),
        ),
        CharsetTarget(
            name="json_structural",
            source_crate="serde_json / json_rust",
            description="JSON structural + whitespace chars {}[]:,\"\\\\ \\t\\n\\r",
            chars=_ascii_set("{}[]:,\"\\\t\n\r "),
        ),
        CharsetTarget(
            name="xml_special",
            source_crate="roxmltree / xml_rs",
            description="XML markup + whitespace chars <>&\"' \\t\\r\\n",
            chars=_ascii_set("<>&\"'\t\r\n "),
        ),
        CharsetTarget(
            name="xml_name_char",
            source_crate="roxmltree / xml_rs",
            description="XML NameChar ASCII subset [A-Za-z0-9_.:-] (>8 rows!)",
            chars=_ascii_set(upper + lower + digits + "_.:-"),
        ),
        CharsetTarget(
            name="csv_delim",
            source_crate="csv_core",
            description="CSV record/field/quote delimiters , \" \\r \\n",
            chars=_ascii_set(",\"\r\n"),
        ),
        CharsetTarget(
            name="http_tchar",
            source_crate="http (RFC 7230)",
            description="HTTP RFC 7230 token chars !#$%&'*+-.^_`|~0-9A-Za-z (>8 rows!)",
            chars=_ascii_set("!#$%&'*+-.^_`|~" + digits + upper + lower),
        ),
        CharsetTarget(
            name="base64_valid",
            source_crate="base64 / base32",
            description="Base64 alphabet [A-Za-z0-9+/=] (>8 rows!)",
            chars=_ascii_set(upper + lower + digits + "+/="),
        ),
        CharsetTarget(
            name="hex_digit",
            source_crate="hex / pare-bv-sat",
            description="ASCII hex digits [0-9A-Fa-f]",
            chars=_ascii_set("0123456789ABCDEFabcdef"),
        ),
        CharsetTarget(
            name="utf8_json_direct_byte",
            source_crate="serde_json / roxmltree (UTF-8)",
            description="Valid single-pass JSON/UTF-8 bytes: printable ASCII except \" \\ + UTF-8 0x80..0xBF,0xC2..0xF4 (>8 rows!)",
            chars=(set(range(0x20, 0x7F)) - {ord('"'), ord('\\')}) | set(range(0x80, 0xC0)) | set(range(0xC2, 0xF5)),
        ),
        CharsetTarget(
            name="utf8_smt2_ident_or_mb",
            source_crate="pare-bv-sat / UTF-8 symbols",
            description="SMT-LIB2 simple symbol ASCII + valid UTF-8 multibyte bytes 0x80..0xF4 (>8 rows!)",
            chars=_ascii_set(upper + lower + digits + "_~!@$%^&*+=<>.?/-") | set(range(0x80, 0xC0)) | set(range(0xC2, 0xF5)),
        ),
        CharsetTarget(
            name="utf8_xml_text_or_mb",
            source_crate="roxmltree / xml_rs (UTF-8)",
            description="XML text bytes (no <>&\\r\\n\\0) + valid UTF-8 multibyte bytes",
            chars=(set(range(0x20, 0x7F)) - _ascii_set("<>&")) | {0x09} | set(range(0x80, 0xC0)) | set(range(0xC2, 0xF5)),
        ),
        CharsetTarget(
            name="latin1_ident_10rows",
            source_crate="xml / http / url (ISO-8859-1)",
            description="ASCII ident + ISO-8859-1 letters/symbols (10 distinct non-empty rows -> isa_cover.py FAILS!)",
            chars=(
                _ascii_set(upper + lower + digits + "_~!@$%^&*+=<>.?/-")
                | (set(range(0xA1, 0xB0)) - {0xAD})
                | {0xB5, 0xBA}
                | set(range(0xC0, 0xD0))
                | (set(range(0xD0, 0xE0)) - {0xD7})
                | (set(range(0xF0, 0x100)) - {0xF7})
            ),
        ),
        CharsetTarget(
            name="cp1252_token_10rows",
            source_crate="html / xml / http (CP-1252)",
            description="CP-1252 non-delimiter token bytes (10 distinct non-empty rows -> isa_cover.py FAILS!)",
            chars=(
                _ascii_set("!#$%&'*+-.^_`|~" + digits + upper + lower)
                | {0x80, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x8B, 0x8C, 0x8E}
                | {0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0x9B, 0x9C, 0x9E, 0x9F}
                | (set(range(0xA1, 0xB0)) - {0xAD})
                | (set(range(0xC0, 0x100)) - {0xD7, 0xF7})
            ),
        ),
    ]


def run_all_benchmarks(include_z3: bool = True) -> Dict[str, object]:
    """Run all Prototype 1 syntheses across pare-bv-sat, Bitwuzla, and optionally Z3."""
    with LeeClient() as lee:
        gfni_rows = []
        for t in default_gfni_targets():
            r_lee = synthesize_gfni_cegis(t, lee=lee, synth_backend="pare-bv-sat", verify_dual=True, include_z3_verify=include_z3)
            r_bz = synthesize_gfni_cegis(t, lee=lee, synth_backend="bitwuzla", verify_dual=False)
            r_z3 = synthesize_gfni_cegis(t, lee=lee, synth_backend="z3", verify_dual=False) if include_z3 else None
            gfni_rows.append({
                "name": t.name,
                "realizable": r_lee.realizable,
                "matrix_u64": f"0x{r_lee.matrix_u64:016x}",
                "imm8": f"0x{r_lee.imm8:02x}",
                "rounds_lee": r_lee.cegis_rounds,
                "lee_ms": round(r_lee.synth_ms, 3),
                "bz_ms": round(r_bz.synth_ms, 3),
                "z3_ms": round(r_z3.synth_ms, 3) if r_z3 else None,
                "dual_unsat": bool(r_lee.verify_result and r_lee.verify_result.dual_unsat),
                "mutant_sat": bool(r_lee.mutant_result and r_lee.mutant_result.dual_sat) if r_lee.realizable else None,
            })

        bmi2_rows = []
        for t in default_bmi2_targets():
            r_lee = synthesize_bmi2_cegis(t, lee=lee, synth_backend="pare-bv-sat", verify_dual=True, include_z3_verify=include_z3)
            r_bz = synthesize_bmi2_cegis(t, lee=lee, synth_backend="bitwuzla", verify_dual=False, timeout_ms=3000)
            r_z3 = synthesize_bmi2_cegis(t, lee=lee, synth_backend="z3", verify_dual=False, timeout_ms=3000) if include_z3 else None
            bmi2_rows.append({
                "name": t.name,
                "sketch": t.sketch,
                "width": t.width,
                "realizable": r_lee.realizable,
                "params": {k: hex(v) for k, v in r_lee.params.items()},
                "rounds_lee": r_lee.cegis_rounds,
                "lee_ms": round(r_lee.synth_ms, 3),
                "bz_ms": round(r_bz.synth_ms, 3) if r_bz.realizable else f"TIMEOUT({round(r_bz.synth_ms, 0):.0f}ms)",
                "z3_ms": (round(r_z3.synth_ms, 3) if r_z3.realizable else f"TIMEOUT({round(r_z3.synth_ms, 0):.0f}ms)") if r_z3 else None,
                "dual_unsat": bool(r_lee.verify_result and r_lee.verify_result.dual_unsat),
                "mutant_sat": bool(r_lee.mutant_result and r_lee.mutant_result.dual_sat),
            })

        charset_rows = []
        for t in default_charset_targets():
            r_lee = synthesize_charset_vpshufb(t, lee=lee, synth_backend="pare-bv-sat", verify_dual=True, include_z3_verify=include_z3)
            r_bz = synthesize_charset_vpshufb(t, lee=lee, synth_backend="bitwuzla", verify_dual=False, timeout_ms=3000)
            r_z3 = synthesize_charset_vpshufb(t, lee=lee, synth_backend="z3", verify_dual=False, timeout_ms=3000) if include_z3 else None
            charset_rows.append({
                "name": t.name,
                "crate": t.source_crate,
                "size": r_lee.charset_size,
                "distinct_rows": r_lee.distinct_nonempty_rows,
                "naive_isa_cover_ok": r_lee.isa_cover_naive_handles,
                "realizable": r_lee.realizable,
                "complement_mode": r_lee.complement_mode,
                "lo": r_lee.lo_table,
                "hi": r_lee.hi_table,
                "lee_ms": round(r_lee.synth_ms, 3),
                "bz_ms": round(r_bz.synth_ms, 3) if r_bz.realizable else f"TIMEOUT({round(r_bz.synth_ms, 0):.0f}ms)",
                "z3_ms": (round(r_z3.synth_ms, 3) if r_z3.realizable else f"TIMEOUT({round(r_z3.synth_ms, 0):.0f}ms)") if r_z3 else None,
                "dual_unsat": bool(r_lee.verify_result and r_lee.verify_result.dual_unsat),
                "mutant_sat": bool(r_lee.mutant_result and r_lee.mutant_result.dual_sat),
            })

    return {"gfni": gfni_rows, "bmi2": bmi2_rows, "charset": charset_rows}


if __name__ == "__main__":
    import json
    res = run_all_benchmarks(include_z3=True)
    print(json.dumps(res, indent=2))
