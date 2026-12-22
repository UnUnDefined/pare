"""Machine-code proofs for the ADX and AVX2 loop kernels.

Every proof runs the decoded bytes through the executor in `pare_x86_core`, needs
`unsat` from Bitwuzla and from Z3 on every query, and holds for every length: the
`lengths` arguments only say where to look for a concrete counterexample once the
general proof has failed.  All of them check that memory accesses stay inside the
buffers (so a kernel never touches the page after one), that callee-saved registers
and rsp survive, and that no path returns with dirty ymm registers.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import groupby
from typing import Sequence

import z3 as z

from pare_x86_core import x86sem as X
from pare_x86_core.inductive import (
    Bounded, LimbProof, LimbShape, Program, Region, ScanProof, limb_lemma,
)
from pare_x86_core.solver import (
    DualSmtResult, bv, conclude, conj, disj, extract, for_all_lengths,
)

from .detector import AsciiPredicate
from .synth import SynthesizedKernel, compile_ascii_nibble_luts


def _named(result: DualSmtResult) -> DualSmtResult:
    """Repeat what could not be stated under the names the callers look for."""
    info = result.details
    if "error" not in info or "failing_len" not in info:
        return result
    return replace(result, details=dict(info, **{
        f"{solver}_len{info['failing_len']}_error": info["error"] for solver in ("bitwuzla", "z3")}))


# ---------------------------------------------------------------------------
# Multi-limb arithmetic
# ---------------------------------------------------------------------------


def verify_no_carry_overflow_lemma() -> DualSmtResult:
    """One adcx/adox step is one step of acc + b * c + carry, and its carry fits a limb."""
    return conclude("adx_mul_acc_no_carry_overflow_lemma", lambda: limb_lemma(64), {"bitwidth": 64})


class _ShiftedOverlap(Bounded):
    """acc is b shifted up by one limb.  The scalar loop then reads limbs it has just written."""

    opaque_products = True

    def __init__(self, kernel: SynthesizedKernel, n: int):
        base, factor, carry = z.BitVecs("shared c cin", 64)
        super().__init__(
            Program(kernel.code_bytes), f"overlap/n{n}",
            {X.RDI: base + bv(8), X.RSI: base, X.RDX: factor, X.RCX: bv(n), X.R8: carry},
            [Region("shared", base, 8 * (n + 1), word=8, writable=True)])
        for st in self.paths():
            limb, claims = st.env.initial("shared", 0, 8), []
            for i in range(n):
                total = (self.multiply(factor, limb) + z.ZeroExt(64, carry)
                         + z.ZeroExt(64, st.env.initial("shared", 8 * i + 8, 8)))
                limb, carry = extract(63, 0, total), extract(127, 64, total)
                claims.append(st.env.read("shared", 8 * i + 8, 8) == limb)
            self.claim("limbs", st, conj(*claims, st.gpr[X.RAX] == carry))


def _verify_limbs(kernel: SynthesizedKernel, shape: LimbShape, lengths: Sequence[int], aliasing: str) -> DualSmtResult:
    if aliasing not in ("disjoint", "same_base"):
        raise ValueError(f"unknown aliasing mode: {aliasing}")

    def prove(n):
        return LimbProof(Program(kernel.code_bytes), kernel.text_offset_map, shape,
                         same_base=aliasing == "same_base", length=n).run()

    return _named(for_all_lengths(f"{kernel.family}[{kernel.symbol},{aliasing}]", prove, lengths,
                                  dict(aliasing=aliasing, code_sha256=kernel.code_sha256)))


def verify_adx_mul_acc(
    kernel: SynthesizedKernel,
    lengths: Sequence[int] = (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 24, 25),
    aliasing: str = "disjoint",  # "disjoint" | "same_base" | "shifted_overlap_1"
) -> DualSmtResult:
    """acc[0..n] += b[0..n] * c + carry_in, with the carry limb returned.

    "shifted_overlap_1" can only fail: it shows why the rewrite guards against overlap.
    """
    if aliasing == "shifted_overlap_1":
        return conclude(f"adx_mul_acc[{kernel.symbol},{aliasing}]",
                        lambda: [q for n in lengths for q in _ShiftedOverlap(kernel, n).queries()],
                        dict(aliasing=aliasing, lengths=list(lengths), all_lengths=False))
    return _verify_limbs(kernel, LimbShape(
        "mul_acc", 64, out=X.RDI, a=X.RDI, b=X.RSI, n=X.RCX, carry=X.R8, scalar=X.RDX, chain=X.R15,
        group=kernel.metadata["unroll"]), lengths, aliasing)


def verify_adx_add_carry(
    kernel: SynthesizedKernel,
    lengths: Sequence[int] = (0, 1, 2, 7, 8, 9, 16, 24, 25),
    aliasing: str = "disjoint",
) -> DualSmtResult:
    """dst[0..n] += src[0..n] + carry_in, with the carry returned."""
    return _verify_limbs(kernel, LimbShape(
        "add", 64, out=X.RDI, a=X.RDI, b=X.RSI, n=X.RDX, carry=X.RCX,
        group=kernel.metadata["unroll"]), lengths, aliasing)


# ---------------------------------------------------------------------------
# Byte-class scans
# ---------------------------------------------------------------------------


def _matches(pred: AsciiPredicate, byte: z.BitVecRef) -> z.BoolRef:
    """`pred.eval_byte`, as a union of ranges."""
    runs = [list(run) for hit, run in groupby(range(256), pred.eval_byte) if hit]
    return disj(*[conj(z.ULE(bv(run[0], 8), byte), z.ULE(byte, bv(run[-1], 8))) for run in runs])


def verify_ascii_nibble_lut_universal(pred: AsciiPredicate) -> DualSmtResult:
    """The two nibble tables classify all 256 bytes as the predicate does."""
    lo, hi, invert = compile_ascii_nibble_luts(pred)
    byte = z.BitVec("b", 8)
    row, column = (X.mux([bv(v, 8) for v in table], index) for table, index in (
        (lo, extract(3, 0, byte)), (hi, extract(7, 4, byte))))
    hit = (row & column == bv(0, 8)) if invert else (row & column != bv(0, 8))
    return conclude(f"ascii_nibble_lut_universal_{pred.mode}", lambda: [("tables", hit != _matches(pred, byte))],
                    dict(invert=invert, lo_lut=lo.hex(), hi_lut=hi.hex()))


def verify_avx2_ascii_mask(
    kernel: SynthesizedKernel,
    pred: AsciiPredicate,
    lengths: Sequence[int] = (0, 1, 7, 15, 31, 32, 33, 63, 64, 65),
) -> DualSmtResult:
    """The kernel returns the first byte the predicate rejects, or whether there is none."""
    def prove(n):
        return ScanProof(Program(kernel.code_bytes, kernel.metadata["code_end"]), kernel.text_offset_map,
                         lambda byte: _matches(pred, byte), every=pred.mode == "all_match", length=n).run()

    result = _named(for_all_lengths(f"avx2_ascii_mask[{kernel.symbol},{pred.mode}]", prove, lengths,
                                    dict(mode=pred.mode, code_sha256=kernel.code_sha256)))
    return replace(result, details=dict(result.details, page_safe=result.verified))
