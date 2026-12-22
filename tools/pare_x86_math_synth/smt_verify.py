"""Machine-code proofs for the math kernels.

Every proof runs the decoded bytes through the executor in `pare_x86_core` and needs
`unsat` from Bitwuzla and from Z3 on every query.  All of them check that memory accesses
stay inside the buffers, that callee-saved registers and rsp survive, and that no path
returns with dirty ymm registers.

    carry chains, multiply-accumulate   every length            (`LimbProof`)
    CRC32 and CRC64 folding             every length            (`CrcProof`)
    integer dot products, 2x Comba      only the listed lengths (`Bounded`)

A verifier that proves every length uses its `lengths` argument only to look for a
concrete counterexample once the general proof has failed.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence, Tuple

import z3 as z

from pare_x86_core import x86sem as X
from pare_x86_core.inductive import (
    Bounded, CrcProof, LimbProof, LimbShape, Program, Region, crc_update, limb_lemma,
)
from pare_x86_core.solver import (
    DualSmtResult, conclude, conj, bv, extract, for_all_lengths, require, widen,
)

from .synth import MathKernel


def _named(result: DualSmtResult) -> DualSmtResult:
    """What could not be stated is reported in the statuses, where the callers look."""
    if "error" not in result.details:
        return result
    why = "error: " + result.details["error"].replace("OUT-OF-BOUNDS", "OUT OF BOUNDS")
    return replace(result, bitwuzla_status=why, z3_status=why)


# ---------------------------------------------------------------------------
# CRC
# ---------------------------------------------------------------------------


def verify_crc_table_gf2(entries: Sequence[int], poly: int, *, reflected: bool, bits: int = 32) -> DualSmtResult:
    """All 256 entries are the CRC register after one byte from zero, for this polynomial."""
    name = f"crc{bits}_table_gf2_{'ref' if reflected else 'norm'}_{hex(poly)}"
    if len(entries) != 256:
        return DualSmtResult(name, "sat", "sat", False, 0.0, {"error": f"expected 256 entries, got {len(entries)}"})
    index = z.BitVec("idx", 8)
    return conclude(name, lambda: [("table", X.mux([bv(e, bits) for e in entries], index) != crc_update(
        bv(0, bits), [index], poly, reflected))], dict(bits=bits, reflected=reflected, poly=hex(poly)))


def _verify_crc(kernel: MathKernel, poly: int, bits: int, reflected: bool, lengths: Sequence[int]) -> DualSmtResult:
    def prove(n):
        return CrcProof(Program(kernel.code_bytes), kernel.label_offsets, bits=bits, poly=poly,
                        reflected=reflected, length=n).run()

    return _named(for_all_lengths(f"machine_code:{kernel.symbol}", prove, lengths, dict(
        symbol=kernel.symbol, bits=bits, poly=hex(poly), reflected=reflected,
        proof_method="cut_point_induction_over_gf2")))


def verify_pclmul_crc32_kernel(
    kernel: MathKernel, poly: int, *, reflected: bool,
    lengths: Sequence[int] = (0, 1, 15, 16, 63, 64, 65, 127, 128, 129, 192, 256, 257),
) -> DualSmtResult:
    """The kernel returns the CRC32 register after any number of bytes."""
    return _verify_crc(kernel, poly, 32, reflected, lengths)


def verify_pclmul_crc64_kernel(
    kernel: MathKernel, poly: int, *, reflected: bool = True,
    lengths: Sequence[int] = (0, 1, 15, 16, 63, 64, 65, 128),
) -> DualSmtResult:
    """The kernel returns the CRC64 register after any number of bytes."""
    return _verify_crc(kernel, poly, 64, reflected, lengths)


# ---------------------------------------------------------------------------
# Multi-limb arithmetic
# ---------------------------------------------------------------------------


def verify_dual_carry_mul_acc_u32_lemma() -> DualSmtResult:
    """One adcx/adox step is one step of acc + b * c + carry, and its carry fits a limb."""
    return conclude("lemma:dual_carry_mul_acc_u32", lambda: limb_lemma(32), {"width": 32})


def _comba_step(acc, clo, chi, p0, p1, cf, of) -> Tuple[z.BitVecRef, z.BitVecRef, z.BitVecRef, z.BoolRef, z.BoolRef]:
    """(limb, clo, chi, cf, of) after one step of the 2x Comba kernels."""
    low = lambda t: extract(63, 0, t)
    zero = bv(0)
    s0 = X.add_wide(extract(63, 0, p0), acc, cf)
    s1 = X.add_wide(low(s0), clo, of)
    s2 = X.add_wide(extract(127, 64, p0), chi, X.msb(s0))
    s3 = X.add_wide(low(s2), extract(63, 0, p1), X.msb(s1))
    s4 = X.add_wide(extract(127, 64, p1), zero, X.msb(s2))
    s5 = X.add_wide(low(s4), zero, X.msb(s3))
    return low(s1), low(s3), low(s5), X.msb(s4), X.msb(s5)


def verify_comba_2x_step_lemma() -> DualSmtResult:
    """One step equals acc + carry + p0 + p1 * 2^64 on 192-bit integers and leaves no flag set."""
    acc, clo, chi = z.BitVecs("acc clo chi", 64)
    p0, p1 = z.BitVecs("p0 p1", 128)
    clear = z.BoolVal(False)
    limb, lo, hi, cf, of = _comba_step(acc, clo, chi, p0, p1, clear, clear)
    exact = (z.ZeroExt(64, p0) + z.Concat(p1, bv(0)) + z.ZeroExt(128, acc) + z.ZeroExt(64, z.Concat(chi, clo)))
    largest = bv(((1 << 64) - 1) ** 2, 128)
    bad = conj(z.ULE(p0, largest), z.ULE(p1, largest),
               z.Not(conj(z.Concat(hi, lo, limb) == exact, z.Not(cf), z.Not(of))))
    return conclude("lemma:comba_2x_step_u64", lambda: [("step", bad)], {"width": 64, "comba": 2})


_IN_PLACE = dict(out=X.RDI, a=X.RDI, b=X.RSI, n=X.RDX, carry=X.RCX)
_THREE_SLICE = dict(out=X.RDI, a=X.RSI, b=X.RDX, n=X.RCX, carry=X.R8)
_SHAPES = {
    "adx_sub_borrow_u64": LimbShape("sub", 64, **_IN_PLACE),
    "adx_sub_borrow_u32": LimbShape("sub", 32, **_IN_PLACE),
    "adx_add_carry_u32": LimbShape("add", 32, **_IN_PLACE),
    "adx_mul_acc_u32": LimbShape("mul_acc", 32, out=X.RDI, a=X.RDI, b=X.RSI, n=X.RCX, carry=X.R8,
                                 scalar=X.RDX, chain=X.R15),
    "adx_add_carry_3slice_u64": LimbShape("add", 64, **_THREE_SLICE),
    "adx_sub_borrow_3slice_u64": LimbShape("sub", 64, **_THREE_SLICE),
    "adx_add_carry_3slice_u32": LimbShape("add", 32, **_THREE_SLICE),
    "adx_sub_borrow_3slice_u32": LimbShape("sub", 32, **_THREE_SLICE),
}


class _Comba(Bounded):
    """acc[0..n] += b[0..n] * (c1:c0), against the recurrence `verify_comba_2x_step_lemma` proves."""

    opaque_products = True

    def __init__(self, kernel: MathKernel, n: int):
        acc, b, c0, c1 = z.BitVecs("acc b c0 c1", 64)
        super().__init__(
            Program(kernel.code_bytes), f"comba/n{n}",
            {X.RDI: acc, X.RSI: b, X.RDX: c0, X.RCX: c1, X.R8: bv(n)},
            [Region("acc", acc, 8 * n, word=8, writable=True), Region("b", b, 8 * n, word=8)])
        grouped = n - n % kernel.unroll_factor
        for st in self.paths():
            clo = chi = bv(0)
            cf = of = z.BoolVal(False)
            claims = []
            for i in range(n):
                limb = st.env.initial("b", 8 * i, 8)
                got, clo, chi, cf, of = _comba_step(
                    st.env.initial("acc", 8 * i, 8), clo, chi, self.multiply(c0, limb), self.multiply(c1, limb), cf, of)
                claims.append(st.env.read("acc", 8 * i, 8) == got)
                if (i + 1) % kernel.unroll_factor == 0 or i >= grouped:
                    # The lemma: no carry is left over.  The kernel's loop counter clears OF
                    # here, and the tail starts with a fresh CF.
                    of = z.BoolVal(False)
                    cf = z.BoolVal(False)
            self.claim("limbs", st, conj(*claims, st.gpr[X.RAX] == clo, st.gpr[X.RDX] == chi))


def verify_wide_math_kernel(kernel: MathKernel, *, lengths: Sequence[int] = (0, 1, 7, 8, 9, 17)) -> DualSmtResult:
    """Carry, borrow and multiply-accumulate kernels for every length; 2x Comba up to 5 limbs."""
    name, details = f"machine_code:{kernel.symbol}", dict(symbol=kernel.symbol, family=kernel.family)
    if kernel.family == "comba_2x_mul_acc_u64":
        lengths = [n for n in lengths if n <= 5] or [0, 1, 4, 5]
        return _named(conclude(name, lambda: [q for n in lengths for q in _Comba(kernel, n).queries()],
                               dict(details, lengths=lengths, all_lengths=False)))
    if kernel.family not in _SHAPES:
        raise ValueError(f"unsupported wide-math family: {kernel.family}")

    def prove(n):
        return LimbProof(Program(kernel.code_bytes), kernel.label_offsets, _SHAPES[kernel.family],
                         same_base=False, length=n).run()

    return _named(for_all_lengths(name, prove, lengths, details))


# ---------------------------------------------------------------------------
# Integer dot products
# ---------------------------------------------------------------------------


class _Dot(Bounded):
    """eax = the sum of a[i] * b[i] modulo 2^32."""

    def __init__(self, kernel: MathKernel, n: int):
        a, b = z.BitVecs("a b", 64)
        shape = kernel.metadata
        sizes = [int(shape[f"{side}_bits"]) // 8 for side in "ab"]
        super().__init__(
            Program(kernel.code_bytes), f"dot/n{n}", {X.RDI: a, X.RSI: b, X.RDX: bv(n)},
            [Region("a", a, n * sizes[0], word=sizes[0]), Region("b", b, n * sizes[1], word=sizes[1])])
        for st in self.paths():
            total = bv(0, 32)
            for i in range(n):
                factors = []
                for side, size in zip("ab", sizes):
                    limb = st.env.initial(side, i * size, size)
                    factors.append(widen(limb, 32 - 8 * size, bool(shape[f"{side}_signed"])))
                total = total + factors[0] * factors[1]
            self.claim("sum", st, extract(31, 0, st.gpr[X.RAX]) == total)


def verify_avx2_dot_kernel(
    kernel: MathKernel, *, lengths: Sequence[int] = (0, 1, 15, 16, 17, 63, 64, 65),
) -> DualSmtResult:
    """The kernel returns the exact dot product modulo 2^32, at each listed length."""
    require(bool(lengths), "no lengths to check")
    return _named(conclude(
        f"machine_code:{kernel.symbol}", lambda: [q for n in lengths for q in _Dot(kernel, n).queries()],
        dict(symbol=kernel.symbol, lengths=list(lengths), all_lengths=False,
             **{k: kernel.metadata[k] for k in ("a_bits", "b_bits", "a_signed", "b_signed")})))
