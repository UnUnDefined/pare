"""Dual-solver (Bitwuzla + Z3) symbolic x86-64 machine-code & lane verifier.

Decodes the actual assembled x86-64 machine-code bytes (``kernel.code_bytes``)
with ``iced-x86`` and symbolically executes every instruction on BOTH
``Bitwuzla`` and ``Z3`` independently. Verification succeeds ONLY when:

  1. Both Bitwuzla and Z3 independently return ``UNSAT`` on the negated
     functional equivalence property (including all 256 byte values and cross-
     lane 16-bit shift safety).
  2. Every memory read and write is strictly in-bounds (zero guard-page
     over-reads, zero writes past ``stop_idx`` in ``scan_and_copy``).
  3. Aliasing safety for ``scan_and_copy`` and ``lane_map`` holds across
     disjoint, in-place (``dst == src``), forward-overlapping (``dst = src + 1``),
     and backward-overlapping (``src = dst + 1``) buffers.
  4. All SysV callee-saved registers (``rbx, rbp, r12..r15``) and ``rsp`` are
     preserved on every ``ret``.
  5. ``vzeroupper`` is executed on every exit path that touched 256-bit YMM state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import bitwuzla as bz
import iced_x86 as iced
import z3

from .cegis_synth import LaneProgram, SynthesizedKernel
from .spec import BytePredicate, ByteTransform, LoopSpec


@dataclass(frozen=True)
class DualSmtResult:
    property_name: str
    bitwuzla_status: str  # "unsat" | "sat" | "unknown" | "error"
    z3_status: str  # "unsat" | "sat" | "unknown" | "error"
    verified: bool
    elapsed_ms: float
    details: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Unified Bit-Vector Backend (Bitwuzla + Z3) with Constant Folding
# ---------------------------------------------------------------------------

def _const_int(x: Any) -> Optional[int]:
    if isinstance(x, tuple) and len(x) == 3 and x[0] == "__CONST__":
        return x[1]
    return None


def _const_bool(x: Any) -> Optional[bool]:
    if isinstance(x, tuple) and len(x) == 2 and x[0] == "__BCONST__":
        return x[1]
    return None


class _BVBackend:
    name: str = "base"

    def bv_const(self, val: int, bits: int) -> Any:
        return ("__CONST__", val & ((1 << bits) - 1), bits)

    def bool_const(self, val: bool) -> Any:
        return ("__BCONST__", bool(val))

    def _raw_bv_const(self, val: int, bits: int) -> Any: ...
    def _raw_bool_const(self, val: bool) -> Any: ...
    def _lift_bv(self, a: Any) -> Any:
        c = _const_int(a)
        if c is not None:
            return self._raw_bv_const(c, a[2])
        return a

    def _lift_bool(self, a: Any) -> Any:
        c = _const_bool(a)
        if c is not None:
            return self._raw_bool_const(c)
        return a

    def bv_width(self, a: Any) -> int:
        if isinstance(a, tuple) and len(a) == 3 and a[0] == "__CONST__":
            return a[2]
        return self._raw_bv_width(a)

    def _raw_bv_width(self, a: Any) -> int: ...
    def bv_var(self, name: str, bits: int) -> Any: ...

    def _raw_add(self, a: Any, b: Any) -> Any: ...
    def _raw_sub(self, a: Any, b: Any) -> Any: ...
    def _raw_bvand(self, a: Any, b: Any) -> Any: ...
    def _raw_bvor(self, a: Any, b: Any) -> Any: ...
    def _raw_bvxor(self, a: Any, b: Any) -> Any: ...
    def _raw_bvnot(self, a: Any) -> Any: ...
    def _raw_lshr(self, a: Any, b: Any) -> Any: ...
    def _raw_shl(self, a: Any, b: Any) -> Any: ...
    def _raw_zext(self, a: Any, extra: int) -> Any: ...
    def _raw_extract(self, hi: int, lo: int, a: Any) -> Any: ...
    def _raw_concat(self, parts: Sequence[Any]) -> Any: ...
    def _raw_eq(self, a: Any, b: Any) -> Any: ...
    def _raw_ult(self, a: Any, b: Any) -> Any: ...
    def _raw_ule(self, a: Any, b: Any) -> Any: ...
    def _raw_slt(self, a: Any, b: Any) -> Any: ...
    def _raw_sgt(self, a: Any, b: Any) -> Any: ...
    def _raw_band(self, a: Any, b: Any) -> Any: ...
    def _raw_bor(self, a: Any, b: Any) -> Any: ...
    def _raw_bnot(self, a: Any) -> Any: ...
    def _raw_ite(self, c: Any, t: Any, f: Any) -> Any: ...
    def check_unsat(self, formula: Any) -> str: ...

    # Constant-folding wrappers
    def add(self, a: Any, b: Any) -> Any:
        ca, cb = _const_int(a), _const_int(b)
        if ca is not None and cb is not None:
            return self.bv_const(ca + cb, a[2])
        if cb == 0:
            return a
        if ca == 0:
            return b
        return self._raw_add(self._lift_bv(a), self._lift_bv(b))

    def sub(self, a: Any, b: Any) -> Any:
        ca, cb = _const_int(a), _const_int(b)
        if ca is not None and cb is not None:
            return self.bv_const(ca - cb, a[2])
        if cb == 0:
            return a
        return self._raw_sub(self._lift_bv(a), self._lift_bv(b))

    def bvand(self, a: Any, b: Any) -> Any:
        ca, cb = _const_int(a), _const_int(b)
        w = self.bv_width(a)
        m = (1 << w) - 1
        if ca is not None and cb is not None:
            return self.bv_const(ca & cb, w)
        if ca == 0 or cb == 0:
            return self.bv_const(0, w)
        if ca == m:
            return b
        if cb == m:
            return a
        return self._raw_bvand(self._lift_bv(a), self._lift_bv(b))

    def bvor(self, a: Any, b: Any) -> Any:
        ca, cb = _const_int(a), _const_int(b)
        w = self.bv_width(a)
        m = (1 << w) - 1
        if ca is not None and cb is not None:
            return self.bv_const(ca | cb, w)
        if ca == 0:
            return b
        if cb == 0:
            return a
        if ca == m or cb == m:
            return self.bv_const(m, w)
        return self._raw_bvor(self._lift_bv(a), self._lift_bv(b))

    def bvxor(self, a: Any, b: Any) -> Any:
        ca, cb = _const_int(a), _const_int(b)
        w = self.bv_width(a)
        if ca is not None and cb is not None:
            return self.bv_const(ca ^ cb, w)
        if ca == 0:
            return b
        if cb == 0:
            return a
        return self._raw_bvxor(self._lift_bv(a), self._lift_bv(b))

    def bvnot(self, a: Any) -> Any:
        ca = _const_int(a)
        if ca is not None:
            return self.bv_const(~ca, a[2])
        return self._raw_bvnot(self._lift_bv(a))

    def lshr(self, a: Any, b: Any) -> Any:
        ca, cb = _const_int(a), _const_int(b)
        w = self.bv_width(a)
        if ca is not None and cb is not None:
            return self.bv_const((ca >> cb) if cb < w else 0, w)
        if cb == 0:
            return a
        return self._raw_lshr(self._lift_bv(a), self._lift_bv(b))

    def shl(self, a: Any, b: Any) -> Any:
        ca, cb = _const_int(a), _const_int(b)
        w = self.bv_width(a)
        if ca is not None and cb is not None:
            return self.bv_const((ca << cb) if cb < w else 0, w)
        if cb == 0:
            return a
        return self._raw_shl(self._lift_bv(a), self._lift_bv(b))

    def zext(self, a: Any, extra: int) -> Any:
        if extra == 0:
            return a
        ca = _const_int(a)
        if ca is not None:
            return self.bv_const(ca, a[2] + extra)
        return self._raw_zext(self._lift_bv(a), extra)

    def extract(self, hi: int, lo: int, a: Any) -> Any:
        w = hi - lo + 1
        ca = _const_int(a)
        if ca is not None:
            return self.bv_const((ca >> lo) & ((1 << w) - 1), w)
        if lo == 0 and hi == self.bv_width(a) - 1:
            return a
        return self._raw_extract(hi, lo, self._lift_bv(a))

    def concat(self, parts: Sequence[Any]) -> Any:
        if len(parts) == 1:
            return parts[0]
        if all(_const_int(p) is not None for p in parts):
            val = 0
            tot_w = 0
            for p in parts:
                val = (val << p[2]) | p[1]
                tot_w += p[2]
            return self.bv_const(val, tot_w)
        return self._raw_concat([self._lift_bv(p) for p in parts])

    def eq(self, a: Any, b: Any) -> Any:
        ca, cb = _const_int(a), _const_int(b)
        if ca is not None and cb is not None:
            return self.bool_const(ca == cb)
        return self._raw_eq(self._lift_bv(a), self._lift_bv(b))

    def ne(self, a: Any, b: Any) -> Any:
        return self.bnot(self.eq(a, b))

    def ult(self, a: Any, b: Any) -> Any:
        ca, cb = _const_int(a), _const_int(b)
        if ca is not None and cb is not None:
            return self.bool_const(ca < cb)
        if cb == 0:
            return self.bool_const(False)
        return self._raw_ult(self._lift_bv(a), self._lift_bv(b))

    def ule(self, a: Any, b: Any) -> Any:
        ca, cb = _const_int(a), _const_int(b)
        if ca is not None and cb is not None:
            return self.bool_const(ca <= cb)
        if ca == 0:
            return self.bool_const(True)
        return self._raw_ule(self._lift_bv(a), self._lift_bv(b))

    def ugt(self, a: Any, b: Any) -> Any:
        return self.ult(b, a)

    def uge(self, a: Any, b: Any) -> Any:
        return self.ule(b, a)

    def _s_int(self, v: int, w: int) -> int:
        return v - (1 << w) if v >= (1 << (w - 1)) else v

    def slt(self, a: Any, b: Any) -> Any:
        ca, cb = _const_int(a), _const_int(b)
        if ca is not None and cb is not None:
            return self.bool_const(self._s_int(ca, a[2]) < self._s_int(cb, b[2]))
        return self._raw_slt(self._lift_bv(a), self._lift_bv(b))

    def sgt(self, a: Any, b: Any) -> Any:
        ca, cb = _const_int(a), _const_int(b)
        if ca is not None and cb is not None:
            return self.bool_const(self._s_int(ca, a[2]) > self._s_int(cb, b[2]))
        return self._raw_sgt(self._lift_bv(a), self._lift_bv(b))

    def band(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bool(a), _const_bool(b)
        if ca is False or cb is False:
            return self.bool_const(False)
        if ca is True:
            return b
        if cb is True:
            return a
        return self._raw_band(self._lift_bool(a), self._lift_bool(b))

    def bor(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bool(a), _const_bool(b)
        if ca is True or cb is True:
            return self.bool_const(True)
        if ca is False:
            return b
        if cb is False:
            return a
        return self._raw_bor(self._lift_bool(a), self._lift_bool(b))

    def bnot(self, a: Any) -> Any:
        ca = _const_bool(a)
        if ca is not None:
            return self.bool_const(not ca)
        return self._raw_bnot(self._lift_bool(a))

    def ite(self, c: Any, t: Any, f: Any) -> Any:
        cc = _const_bool(c)
        if cc is True:
            return t
        if cc is False:
            return f
        # If both branches are identical constants
        ct, cf = _const_int(t), _const_int(f)
        if ct is not None and cf is not None and ct == cf:
            return t
        bt, bf = _const_bool(t), _const_bool(f)
        if bt is not None and bf is not None and bt == bf:
            return t
        if bt is not None or bf is not None:
            return self._raw_ite(self._lift_bool(c), self._lift_bool(t), self._lift_bool(f))
        return self._raw_ite(self._lift_bool(c), self._lift_bv(t), self._lift_bv(f))


class _BitwuzlaBackend(_BVBackend):
    name = "bitwuzla"

    def __init__(self) -> None:
        self.tm = bz.TermManager()
        self._sorts: Dict[int, Any] = {}
        self._bool_sort = self.tm.mk_bool_sort()

    def _sort(self, bits: int) -> Any:
        s = self._sorts.get(bits)
        if s is None:
            s = self.tm.mk_bv_sort(bits)
            self._sorts[bits] = s
        return s

    def _raw_bv_const(self, val: int, bits: int) -> Any:
        v = val & ((1 << bits) - 1)
        if bits <= 64:
            return self.tm.mk_bv_value(self._sort(bits), v)
        return self.tm.mk_bv_value(self._sort(bits), f"{v:x}", 16)

    def _raw_bool_const(self, val: bool) -> Any:
        return self.tm.mk_true() if val else self.tm.mk_false()

    def _raw_bv_width(self, a: Any) -> int:
        return a.sort().bv_size()

    def bv_var(self, name: str, bits: int) -> Any:
        return self.tm.mk_const(self._sort(bits), name)

    def _raw_add(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_ADD, [a, b])

    def _raw_sub(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_SUB, [a, b])

    def _raw_bvand(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_AND, [a, b])

    def _raw_bvor(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_OR, [a, b])

    def _raw_bvxor(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_XOR, [a, b])

    def _raw_bvnot(self, a: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_NOT, [a])

    def _raw_lshr(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_SHR, [a, b])

    def _raw_shl(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_SHL, [a, b])

    def _raw_zext(self, a: Any, extra: int) -> Any:
        return self.tm.mk_term(bz.Kind.BV_ZERO_EXTEND, [a], [extra])

    def _raw_extract(self, hi: int, lo: int, a: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_EXTRACT, [a], [hi, lo])

    def _raw_concat(self, parts: Sequence[Any]) -> Any:
        cur = parts[0]
        for p in parts[1:]:
            cur = self.tm.mk_term(bz.Kind.BV_CONCAT, [cur, p])
        return cur

    def _raw_eq(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.EQUAL, [a, b])

    def _raw_ult(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_ULT, [a, b])

    def _raw_ule(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_ULE, [a, b])

    def _raw_slt(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_SLT, [a, b])

    def _raw_sgt(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_SGT, [a, b])

    def _raw_band(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.AND, [a, b])

    def _raw_bor(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.OR, [a, b])

    def _raw_bnot(self, a: Any) -> Any:
        return self.tm.mk_term(bz.Kind.NOT, [a])

    def _raw_ite(self, c: Any, t: Any, f: Any) -> Any:
        return self.tm.mk_term(bz.Kind.ITE, [c, t, f])

    def check_unsat(self, formula: Any) -> str:
        cb = _const_bool(formula)
        if cb is False:
            return "unsat"
        if cb is True:
            return "sat"
        opts = bz.Options()
        solver = bz.Bitwuzla(self.tm, opts)
        solver.assert_formula(self._lift_bool(formula))
        r = solver.check_sat()
        if r == bz.Result.UNSAT:
            return "unsat"
        if r == bz.Result.SAT:
            return "sat"
        return "unknown"


class _Z3Backend(_BVBackend):
    name = "z3"

    def __init__(self) -> None:
        self.ctx = z3.Context()

    def _raw_bv_const(self, val: int, bits: int) -> Any:
        return z3.BitVecVal(val & ((1 << bits) - 1), bits, ctx=self.ctx)

    def _raw_bool_const(self, val: bool) -> Any:
        return z3.BoolVal(val, ctx=self.ctx)

    def _raw_bv_width(self, a: Any) -> int:
        return a.size()

    def bv_var(self, name: str, bits: int) -> Any:
        return z3.BitVec(name, bits, ctx=self.ctx)

    def _raw_add(self, a: Any, b: Any) -> Any:
        return a + b

    def _raw_sub(self, a: Any, b: Any) -> Any:
        return a - b

    def _raw_bvand(self, a: Any, b: Any) -> Any:
        return a & b

    def _raw_bvor(self, a: Any, b: Any) -> Any:
        return a | b

    def _raw_bvxor(self, a: Any, b: Any) -> Any:
        return a ^ b

    def _raw_bvnot(self, a: Any) -> Any:
        return ~a

    def _raw_lshr(self, a: Any, b: Any) -> Any:
        return z3.LShR(a, b)

    def _raw_shl(self, a: Any, b: Any) -> Any:
        return a << b

    def _raw_zext(self, a: Any, extra: int) -> Any:
        return z3.ZeroExt(extra, a)

    def _raw_extract(self, hi: int, lo: int, a: Any) -> Any:
        return z3.Extract(hi, lo, a)

    def _raw_concat(self, parts: Sequence[Any]) -> Any:
        # Collapse exact contiguous slices Extract(hi, lo, X) of the same BV term back to X
        if len(parts) >= 2 and all(z3.is_app_of(p, z3.Z3_OP_EXTRACT) for p in parts):
            base = parts[0].arg(0)
            if all(p.arg(0).eq(base) for p in parts[1:]):
                hi0 = parts[0].params()[0]
                lo_prev = parts[0].params()[1]
                contiguous = True
                for p in parts[1:]:
                    hi_p, lo_p = p.params()[0], p.params()[1]
                    if hi_p + 1 != lo_prev:
                        contiguous = False
                        break
                    lo_prev = lo_p
                if contiguous:
                    if hi0 == base.size() - 1 and lo_prev == 0:
                        return base
                    return z3.Extract(hi0, lo_prev, base)
        return z3.Concat(*parts)

    def _raw_eq(self, a: Any, b: Any) -> Any:
        return a == b

    def _raw_ult(self, a: Any, b: Any) -> Any:
        return z3.ULT(a, b)

    def _raw_ule(self, a: Any, b: Any) -> Any:
        return z3.ULE(a, b)

    def _raw_slt(self, a: Any, b: Any) -> Any:
        return a < b

    def _raw_sgt(self, a: Any, b: Any) -> Any:
        return a > b

    def _raw_band(self, a: Any, b: Any) -> Any:
        return z3.And(a, b)

    def _raw_bor(self, a: Any, b: Any) -> Any:
        return z3.Or(a, b)

    def _raw_bnot(self, a: Any) -> Any:
        return z3.Not(a)

    def _raw_ite(self, c: Any, t: Any, f: Any) -> Any:
        return z3.If(c, t, f)

    def check_unsat(self, formula: Any) -> str:
        cb = _const_bool(formula)
        if cb is False:
            return "unsat"
        if cb is True:
            return "sat"
        s = z3.SolverFor("QF_BV", ctx=self.ctx)
        s.add(z3.simplify(self._lift_bool(formula), bv_extract_prop=False))
        r = s.check()
        if r == z3.unsat:
            return "unsat"
        if r == z3.sat:
            return "sat"
        return "unknown"


# ---------------------------------------------------------------------------
# Exact Symbolic AVX2 + GFNI Lane Helpers
# ---------------------------------------------------------------------------

def _bv_lut16(bk: _BVBackend, lut_bytes: Sequence[Any], idx4: Any) -> Any:
    """Symbolic 16-entry byte lookup ``lut_bytes[idx4]`` where ``idx4`` is BV4."""
    cur = lut_bytes[15]
    for k in range(14, -1, -1):
        cur = bk.ite(bk.eq(idx4, bk.bv_const(k, 4)), lut_bytes[k], cur)
    return cur


def _bv_lut256(bk: _BVBackend, table: Sequence[int], b8: Any) -> Any:
    """Symbolic 256-entry byte lookup using binary decision tree (depth 8)."""
    if all(table[i] == i for i in range(256)):
        return b8
    def build(lo: int, hi: int, bit: int) -> Any:
        if lo == hi:
            return bk.bv_const(table[lo], 8)
        v0 = table[lo]
        if all(table[i] == v0 for i in range(lo + 1, hi + 1)):
            return bk.bv_const(v0, 8)
        mid = (lo + hi) // 2
        t_br = build(mid + 1, hi, bit - 1)
        f_br = build(lo, mid, bit - 1)
        cond = bk.eq(bk.extract(bit, bit, b8), bk.bv_const(1, 1))
        return bk.ite(cond, t_br, f_br)
    return build(0, 255, 7)


def _bv_pred256(bk: _BVBackend, pred: BytePredicate, b8: Any) -> Any:
    """Symbolic exact 256-bit predicate ``P(b8) -> Bool`` using depth-8 tree."""
    def build(lo: int, hi: int, bit: int) -> Any:
        if lo == hi:
            return bk.bool_const(pred.eval_byte(lo))
        v0 = pred.eval_byte(lo)
        if all(pred.eval_byte(i) == v0 for i in range(lo + 1, hi + 1)):
            return bk.bool_const(v0)
        mid = (lo + hi) // 2
        t_br = build(mid + 1, hi, bit - 1)
        f_br = build(lo, mid, bit - 1)
        cond = bk.eq(bk.extract(bit, bit, b8), bk.bv_const(1, 1))
        return bk.ite(cond, t_br, f_br)
    return build(0, 255, 7)


def _bv_gf2p8affine_byte(bk: _BVBackend, x8: Any, mat64: Any, imm8: int) -> Any:
    """Exact QF_BV semantics of Intel/Anthropic ``vgf2p8affineqb`` on one byte."""
    out_bits = []
    for i in range(7, -1, -1):  # MSB first for concat
        row_idx = 7 - i
        row8 = bk.extract(8 * row_idx + 7, 8 * row_idx, mat64)
        prod = bk.bvand(row8, x8)
        p = bk.bv_const((imm8 >> i) & 1, 1)
        for bit in range(8):
            p = bk.bvxor(p, bk.extract(bit, bit, prod))
        out_bits.append(p)
    return bk.concat(out_bits)


def _bv_tzcnt32(bk: _BVBackend, x32: Any) -> Any:
    cur = bk.bv_const(32, 32)
    for k in range(31, -1, -1):
        bit = bk.extract(k, k, x32)
        cur = bk.ite(bk.eq(bit, bk.bv_const(1, 1)), bk.bv_const(k, 32), cur)
    return cur


def _bv_popcnt32(bk: _BVBackend, x32: Any) -> Any:
    acc = bk.bv_const(0, 32)
    for k in range(32):
        acc = bk.add(acc, bk.zext(bk.extract(k, k, x32), 31))
    return acc


# ---------------------------------------------------------------------------
# Proof 1: Lane-Level Universal Equivalence (Bitwuzla + Z3)
# ---------------------------------------------------------------------------

def _check_lane_program_on_backend(
    bk: _BVBackend,
    prog: LaneProgram,
    spec_obj: BytePredicate | ByteTransform,
) -> str:
    b_lo = bk.bv_var("b_lo", 8)
    b_hi = bk.bv_var("b_hi", 8)
    consts = prog.const_dict()

    # Track each YMM register as a 2-byte lane pair (lane0, lane1)
    regs: Dict[int, Tuple[Any, Any]] = {0: (b_lo, b_hi)}

    def get_pair(opnd: int | str) -> Tuple[Any, Any]:
        if isinstance(opnd, str):
            raw = consts[opnd]
            return (bk.bv_const(raw[0], 8), bk.bv_const(raw[1], 8))
        return regs[opnd]

    for op in prog.ops:
        oc = op.opcode
        if oc == "vmovdqa_const":
            regs[op.dst] = get_pair(op.a)
        elif oc == "vpcmpeqb":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (
                bk.ite(bk.eq(a0, b0), bk.bv_const(0xFF, 8), bk.bv_const(0, 8)),
                bk.ite(bk.eq(a1, b1), bk.bv_const(0xFF, 8), bk.bv_const(0, 8)),
            )
        elif oc == "vpcmpgtb":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (
                bk.ite(bk.sgt(a0, b0), bk.bv_const(0xFF, 8), bk.bv_const(0, 8)),
                bk.ite(bk.sgt(a1, b1), bk.bv_const(0xFF, 8), bk.bv_const(0, 8)),
            )
        elif oc == "vpaddb":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (bk.add(a0, b0), bk.add(a1, b1))
        elif oc == "vpsubb":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (bk.sub(a0, b0), bk.sub(a1, b1))
        elif oc == "vpsubusb":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (
                bk.ite(bk.ult(a0, b0), bk.bv_const(0, 8), bk.sub(a0, b0)),
                bk.ite(bk.ult(a1, b1), bk.bv_const(0, 8), bk.sub(a1, b1)),
            )
        elif oc == "vpminub":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (bk.ite(bk.ult(a0, b0), a0, b0), bk.ite(bk.ult(a1, b1), a1, b1))
        elif oc == "vpmaxub":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (bk.ite(bk.ugt(a0, b0), a0, b0), bk.ite(bk.ugt(a1, b1), a1, b1))
        elif oc == "vpand":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (bk.bvand(a0, b0), bk.bvand(a1, b1))
        elif oc == "vpandn":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (bk.bvand(bk.bvnot(a0), b0), bk.bvand(bk.bvnot(a1), b1))
        elif oc == "vpor":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (bk.bvor(a0, b0), bk.bvor(a1, b1))
        elif oc == "vpxor":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            regs[op.dst] = (bk.bvxor(a0, b0), bk.bvxor(a1, b1))
        elif oc == "vpsrlw_imm":
            a0, a1 = get_pair(op.a)
            w16 = bk.concat([a1, a0])
            sh = bk.bv_const(op.imm or 0, 16)
            w2 = bk.lshr(w16, sh)
            regs[op.dst] = (bk.extract(7, 0, w2), bk.extract(15, 8, w2))
        elif oc == "vpsllw_imm":
            a0, a1 = get_pair(op.a)
            w16 = bk.concat([a1, a0])
            sh = bk.bv_const(op.imm or 0, 16)
            w2 = bk.shl(w16, sh)
            regs[op.dst] = (bk.extract(7, 0, w2), bk.extract(15, 8, w2))
        elif oc == "vpshufb":
            assert isinstance(op.a, str)
            lut = [bk.bv_const(v, 8) for v in consts[op.a][:16]]
            i0, i1 = get_pair(op.b)  # type: ignore[arg-type]
            r0 = bk.ite(
                bk.eq(bk.extract(7, 7, i0), bk.bv_const(1, 1)),
                bk.bv_const(0, 8),
                _bv_lut16(bk, lut, bk.extract(3, 0, i0)),
            )
            r1 = bk.ite(
                bk.eq(bk.extract(7, 7, i1), bk.bv_const(1, 1)),
                bk.bv_const(0, 8),
                _bv_lut16(bk, lut, bk.extract(3, 0, i1)),
            )
            regs[op.dst] = (r0, r1)
        elif oc == "vpblendvb":
            a0, a1 = get_pair(op.a)
            b0, b1 = get_pair(op.b)  # type: ignore[arg-type]
            s0, s1 = get_pair(op.c)  # type: ignore[arg-type]
            regs[op.dst] = (
                bk.ite(bk.eq(bk.extract(7, 7, s0), bk.bv_const(1, 1)), b0, a0),
                bk.ite(bk.eq(bk.extract(7, 7, s1), bk.bv_const(1, 1)), b1, a1),
            )
        elif oc == "vgf2p8affineqb":
            assert isinstance(op.b, str)
            mat_val = int.from_bytes(consts[op.b][:8], "little")
            mat64 = bk.bv_const(mat_val, 64)
            imm8 = (op.imm or 0) & 0xFF
            a0, a1 = get_pair(op.a)
            regs[op.dst] = (
                _bv_gf2p8affine_byte(bk, a0, mat64, imm8),
                _bv_gf2p8affine_byte(bk, a1, mat64, imm8),
            )
        else:
            raise ValueError(f"unmodeled LaneOp: {oc}")

    out0, out1 = regs[prog.out_reg]
    if isinstance(spec_obj, BytePredicate):
        exp0 = _bv_pred256(bk, spec_obj, b_lo)
        exp1 = _bv_pred256(bk, spec_obj, b_hi)
        if prog.output_inverted:
            exp0 = bk.bnot(exp0)
            exp1 = bk.bnot(exp1)
        if prog.msb_only:
            got0 = bk.eq(bk.extract(7, 7, out0), bk.bv_const(1, 1))
            got1 = bk.eq(bk.extract(7, 7, out1), bk.bv_const(1, 1))
            eq0 = bk.bor(bk.band(got0, exp0), bk.band(bk.bnot(got0), bk.bnot(exp0)))
            eq1 = bk.bor(bk.band(got1, exp1), bk.band(bk.bnot(got1), bk.bnot(exp1)))
        else:
            eb0 = bk.ite(exp0, bk.bv_const(0xFF, 8), bk.bv_const(0, 8))
            eb1 = bk.ite(exp1, bk.bv_const(0xFF, 8), bk.bv_const(0, 8))
            eq0 = bk.eq(out0, eb0)
            eq1 = bk.eq(out1, eb1)
        bad = bk.bnot(bk.band(eq0, eq1))
    else:
        exp0 = _bv_lut256(bk, spec_obj.table, b_lo)
        exp1 = _bv_lut256(bk, spec_obj.table, b_hi)
        bad = bk.bnot(bk.band(bk.eq(out0, exp0), bk.eq(out1, exp1)))

    return bk.check_unsat(bad)


def verify_lane_program_dual_smt(
    prog: LaneProgram,
    spec_obj: BytePredicate | ByteTransform,
    *,
    property_name: str = "lane_equiv",
) -> DualSmtResult:
    """Prove exact universal equivalence of ``prog`` across ALL 256x256 byte pairs on Bitwuzla + Z3."""
    t0 = time.perf_counter()
    bz_st = _check_lane_program_on_backend(_BitwuzlaBackend(), prog, spec_obj)
    z3_st = _check_lane_program_on_backend(_Z3Backend(), prog, spec_obj)
    elapsed = (time.perf_counter() - t0) * 1000.0
    return DualSmtResult(
        property_name=property_name,
        bitwuzla_status=bz_st,
        z3_status=z3_st,
        verified=(bz_st == "unsat" and z3_st == "unsat"),
        elapsed_ms=round(elapsed, 2),
        details={"tier": prog.tier, "num_ops": len(prog.ops), "features": prog.required_features},
    )


# ---------------------------------------------------------------------------
# Proof 2: Full Decoded x86-64 Machine-Code Symbolic Executor (Bitwuzla + Z3)
# ---------------------------------------------------------------------------

_REG_MAP: Dict[int, Tuple[str, int, int]] = {}


def _init_reg_map() -> None:
    if _REG_MAP:
        return
    gprs = [
        ("rax", iced.Register.RAX, iced.Register.EAX, iced.Register.AX, iced.Register.AL),
        ("rcx", iced.Register.RCX, iced.Register.ECX, iced.Register.CX, iced.Register.CL),
        ("rdx", iced.Register.RDX, iced.Register.EDX, iced.Register.DX, iced.Register.DL),
        ("rbx", iced.Register.RBX, iced.Register.EBX, iced.Register.BX, iced.Register.BL),
        ("rsp", iced.Register.RSP, iced.Register.ESP, iced.Register.SP, iced.Register.SPL),
        ("rbp", iced.Register.RBP, iced.Register.EBP, iced.Register.BP, iced.Register.BPL),
        ("rsi", iced.Register.RSI, iced.Register.ESI, iced.Register.SI, iced.Register.SIL),
        ("rdi", iced.Register.RDI, iced.Register.EDI, iced.Register.DI, iced.Register.DIL),
        ("r8", iced.Register.R8, iced.Register.R8D, iced.Register.R8W, iced.Register.R8L),
        ("r9", iced.Register.R9, iced.Register.R9D, iced.Register.R9W, iced.Register.R9L),
        ("r10", iced.Register.R10, iced.Register.R10D, iced.Register.R10W, iced.Register.R10L),
        ("r11", iced.Register.R11, iced.Register.R11D, iced.Register.R11W, iced.Register.R11L),
        ("r12", iced.Register.R12, iced.Register.R12D, iced.Register.R12W, iced.Register.R12L),
        ("r13", iced.Register.R13, iced.Register.R13D, iced.Register.R13W, iced.Register.R13L),
        ("r14", iced.Register.R14, iced.Register.R14D, iced.Register.R14W, iced.Register.R14L),
        ("r15", iced.Register.R15, iced.Register.R15D, iced.Register.R15W, iced.Register.R15L),
    ]
    for name, r64, r32, r16, r8 in gprs:
        _REG_MAP[r64] = (name, 64, 0)
        _REG_MAP[r32] = (name, 32, 0)
        _REG_MAP[r16] = (name, 16, 0)
        _REG_MAP[r8] = (name, 8, 0)
    for k in range(16):
        _REG_MAP[getattr(iced.Register, f"YMM{k}")] = (f"ymm{k}", 256, 0)
        _REG_MAP[getattr(iced.Register, f"XMM{k}")] = (f"ymm{k}", 128, 0)


_CALLEE_SAVED = ("rbx", "rbp", "r12", "r13", "r14", "r15", "rsp")


class _SymMachineState:
    def __init__(
        self,
        bk: _BVBackend,
        gprs: Dict[str, Any],
        ymms: Dict[str, List[Any]],
        mem: Dict[int, Any],
        pc: int,
        cond: Any,
        ymm_dirty: bool = False,
        flags: Optional[Dict[str, Any]] = None,
        safety_ok: Any = None,
    ) -> None:
        self.bk = bk
        self.gprs = gprs
        self.ymms = ymms  # "ymm0" -> list of 32 BV8 lanes!
        self.mem = mem
        self.pc = pc
        self.cond = cond
        self.ymm_dirty = ymm_dirty
        self.flags = flags or {}
        self.safety_ok = bk.bool_const(True) if safety_ok is None else safety_ok

    def clone(self, pc: int, cond: Any) -> "_SymMachineState":
        return _SymMachineState(
            self.bk,
            dict(self.gprs),
            {k: list(v) for k, v in self.ymms.items()},
            dict(self.mem),
            pc,
            cond,
            self.ymm_dirty,
            dict(self.flags),
            self.safety_ok,
        )


def _mem_access_bytes(insn: iced.Instruction) -> int:
    sz = iced.MemorySizeInfo(insn.memory_size).size
    if sz <= 0:
        raise RuntimeError(f"unknown memory access width ({insn.memory_size}) at {insn}")
    return sz


def _sym_exec_kernel(
    bk: _BVBackend,
    kernel: SynthesizedKernel,
    *,
    length: int,
    dst_base: int = 0x200003,
    src_base: int = 0x100001,
    code_base: int = 0x400000,
) -> Tuple[str, dict]:
    """Symbolically execute ``kernel.code_bytes`` from entry to every ``ret`` and verify all properties."""
    _init_reg_map()
    insns = kernel.decode_instructions()
    insn_at: Dict[int, iced.Instruction] = {code_base + i.ip: i for i in insns}

    spec = kernel.spec
    kind = spec.kind

    # Initial concrete/symbolic registers and memory:
    # ALL non-argument caller-saved GPRs and callee-saved GPRs start as fresh
    # symbolic 64-bit bitvectors (C1: never assume caller-saved scratch == 0!).
    init_gprs = {
        "rax": bk.bv_var("init_rax", 64),
        "rcx": bk.bv_var("init_rcx", 64),
        "rdx": bk.bv_var("init_rdx", 64),
        "rbx": bk.bv_var("init_rbx", 64),
        "rsp": bk.bv_const(0x700000, 64),
        "rbp": bk.bv_var("init_rbp", 64),
        "rsi": bk.bv_var("init_rsi", 64),
        "rdi": bk.bv_var("init_rdi", 64),
        "r8": bk.bv_var("init_r8", 64),
        "r9": bk.bv_var("init_r9", 64),
        "r10": bk.bv_var("init_r10", 64),
        "r11": bk.bv_var("init_r11", 64),
        "r12": bk.bv_var("init_r12", 64),
        "r13": bk.bv_var("init_r13", 64),
        "r14": bk.bv_var("init_r14", 64),
        "r15": bk.bv_var("init_r15", 64),
    }

    # Build symbolic input bytes (use concrete buffer addresses; bytes are fully symbolic BV8!)
    sym_src = [bk.bv_var(f"b_{i}", 8) for i in range(length)]
    sym_dst_init = [bk.bv_var(f"d0_{i}", 8) for i in range(length)]
    param_b = bk.bv_var("param_b", 8) if spec.param_kind is not None else None
    init_acc = bk.bv_var("init_acc", 64) if kind == "lane_reduce" else None

    mem: Dict[int, Any] = {}
    # Load code/rodata bytes into code_base..code_base+len(code_bytes)
    ro_lo = code_base
    ro_hi = code_base + len(kernel.code_bytes)
    for off, b in enumerate(kernel.code_bytes):
        mem[code_base + off] = bk.bv_const(b, 8)

    # Track exact allowed read/write address sets for strict page-safety!
    allowed_reads: set[int] = set(range(ro_lo, ro_hi))
    allowed_writes: set[int] = set()

    if kind in ("scan_until", "all_match", "count_match"):
        init_gprs["rdi"] = bk.bv_const(src_base, 64)
        init_gprs["rsi"] = bk.bv_const(length, 64)
        if param_b is not None:
            # SysV ABI: upper 56 bits of an i8 parameter register are unspecified!
            init_gprs["rdx"] = bk.concat([bk.bv_var("init_rdx_hi", 56), param_b])
        for i in range(length):
            mem[src_base + i] = sym_src[i]
            allowed_reads.add(src_base + i)
    elif kind == "lane_reduce":
        init_gprs["rdi"] = bk.bv_const(src_base, 64)
        init_gprs["rsi"] = bk.bv_const(length, 64)
        init_gprs["rdx"] = init_acc
        for i in range(length):
            mem[src_base + i] = sym_src[i]
            allowed_reads.add(src_base + i)
    elif kind in ("scan_and_copy", "lane_map"):
        init_gprs["rdi"] = bk.bv_const(dst_base, 64)
        init_gprs["rsi"] = bk.bv_const(src_base, 64)
        init_gprs["rdx"] = bk.bv_const(length, 64)
        if param_b is not None:
            # SysV ABI: upper 56 bits of an i8 parameter register are unspecified!
            init_gprs["rcx"] = bk.concat([bk.bv_var("init_rcx_hi", 56), param_b])
        # Initialize union of dst and src ranges properly (handles overlap & in-place!)
        for i in range(length):
            mem[dst_base + i] = sym_dst_init[i]
            allowed_writes.add(dst_base + i)
            allowed_reads.add(dst_base + i)
        for i in range(length):
            mem[src_base + i] = sym_src[i]
            allowed_reads.add(src_base + i)
    else:
        raise ValueError(f"unsupported kind: {kind}")

    # Snapshot initial memory for reference sequential spec evaluation!
    init_mem = dict(mem)
    is_overlapping = (
        kind in ("scan_and_copy", "lane_map")
        and dst_base != src_base
        and abs(dst_base - src_base) < length
    )
    ref_defs: List[Any] = []
    # C1: ALL 16 YMM registers start as fresh symbolic bitvectors (NOT constant 0!).
    ymms = {
        f"ymm{k}": [bk.bv_var(f"init_ymm{k}_{j}", 8) for j in range(32)]
        for k in range(16)
    }

    start_state = _SymMachineState(bk, dict(init_gprs), ymms, mem, code_base, bk.bool_const(True))
    worklist: List[_SymMachineState] = [start_state]
    finished: List[_SymMachineState] = []

    def read_reg(st: _SymMachineState, reg: int) -> Any:
        name, width, _ = _REG_MAP[reg]
        v = st.gprs[name]
        if width == 64:
            return v
        return bk.extract(width - 1, 0, v)

    def write_reg(st: _SymMachineState, reg: int, val: Any) -> None:
        name, width, _ = _REG_MAP[reg]
        if width == 64:
            st.gprs[name] = val
        elif width == 32:
            # x86-64 zero-extends 32-bit GPR writes to 64 bits!
            st.gprs[name] = bk.zext(val, 32)
        elif width == 16:
            st.gprs[name] = bk.concat([bk.extract(63, 16, st.gprs[name]), val])
        elif width == 8:
            st.gprs[name] = bk.concat([bk.extract(63, 8, st.gprs[name]), val])

    def calc_ea(st: _SymMachineState, insn: iced.Instruction) -> Optional[int]:
        # Must resolve to concrete 64-bit address, or None when index is symbolic (for rodata LUT reads).
        if insn.memory_base == iced.Register.RIP:
            # In iced-x86, memory_displacement for RIP-relative operands is already the target IP (when decoded at ip=0)
            return (code_base + insn.memory_displacement) & ((1 << 64) - 1)
        addr = 0
        if insn.memory_base != iced.Register.NONE:
            bv = read_reg(st, insn.memory_base)
            c = _const_int(bv)
            if c is None:
                raise AssertionError(f"PAGE-SAFETY VIOLATION: symbolic base address at {insn}")
            addr += c
        if insn.memory_index != iced.Register.NONE:
            iv = read_reg(st, insn.memory_index)
            c = _const_int(iv)
            if c is None:
                return None
            addr += c * insn.memory_index_scale
        disp = insn.memory_displacement
        if disp >= (1 << 63):
            disp -= 1 << 64
        return (addr + disp) & ((1 << 64) - 1)

    def read_mem_bytes_symbolic_idx(
        st: _SymMachineState, insn: iced.Instruction, nbytes: int
    ) -> List[Any]:
        # C2 + C3: Model [base_concrete + index_symbolic * scale + disp] reading nbytes
        # from an embedded 256B rodata LUT, enforcing 0 <= effective_offset <= 256 - nbytes!
        if insn.memory_base == iced.Register.NONE:
            raise AssertionError(f"PAGE-SAFETY VIOLATION: symbolic index without concrete base at {insn}")
        base_c = _const_int(read_reg(st, insn.memory_base))
        if base_c is None:
            raise AssertionError(f"PAGE-SAFETY VIOLATION: non-concrete LUT base at {insn}")
        # Verify base_c..base_c+255 is inside rodata
        if not (ro_lo <= base_c and base_c + 256 <= ro_hi):
            raise AssertionError(f"PAGE-SAFETY VIOLATION: symbolic index outside 256B rodata at {insn}")
        if nbytes <= 0 or nbytes > 256:
            raise AssertionError(f"PAGE-SAFETY VIOLATION: invalid LUT read width {nbytes} at {insn}")

        idx_bv = read_reg(st, insn.memory_index)
        idx_w = bk.bv_width(idx_bv)
        if idx_w < 64:
            idx_bv = bk.zext(idx_bv, 64 - idx_w)

        scale = insn.memory_index_scale
        if scale == 1:
            scaled = idx_bv
        elif scale == 2:
            scaled = bk.shl(idx_bv, bk.bv_const(1, 64))
        elif scale == 4:
            scaled = bk.shl(idx_bv, bk.bv_const(2, 64))
        elif scale == 8:
            scaled = bk.shl(idx_bv, bk.bv_const(3, 64))
        else:
            raise RuntimeError(f"unexpected index scale {scale} at {insn}")

        disp64 = insn.memory_displacement & ((1 << 64) - 1)
        eff_off = bk.add(scaled, bk.bv_const(disp64, 64))

        # Strictly require 0 <= eff_off <= 256 - nbytes (and no 64-bit scaling overflow).
        in_bounds = bk.ule(eff_off, bk.bv_const(256 - nbytes, 64))
        if scale > 1:
            in_bounds = bk.band(in_bounds, bk.ult(idx_bv, bk.bv_const((1 << 64) // scale, 64)))
        st.safety_ok = bk.band(st.safety_ok, in_bounds)

        tbl = [kernel.code_bytes[base_c - code_base + i] for i in range(256)]
        out = []
        for k in range(nbytes):
            off_k = eff_off if k == 0 else bk.add(eff_off, bk.bv_const(k, 64))
            out.append(_bv_lut256(bk, tbl, bk.extract(7, 0, off_k)))
        return out

    def read_mem_bytes(st: _SymMachineState, addr: int, nbytes: int, insn: iced.Instruction) -> List[Any]:
        out = []
        for k in range(nbytes):
            a = addr + k
            if a not in allowed_reads:
                raise AssertionError(f"PAGE-SAFETY VIOLATION: out-of-bounds read at {a:#x} in {insn}")
            out.append(st.mem[a])
        return out

    def read_mem_scalar(st: _SymMachineState, insn: iced.Instruction) -> Any:
        # C3: Use actual operand memory access width (1, 2, 4, 8) for both value and bounds!
        nbytes = _mem_access_bytes(insn)
        if nbytes not in (1, 2, 4, 8):
            raise RuntimeError(f"unsupported scalar memory read width {nbytes} at {insn}")
        ea = calc_ea(st, insn)
        if ea is None:
            raw_bytes = read_mem_bytes_symbolic_idx(st, insn, nbytes)
        else:
            raw_bytes = read_mem_bytes(st, ea, nbytes, insn)
        if nbytes == 1:
            return raw_bytes[0]
        return bk.concat([raw_bytes[nbytes - 1 - k] for k in range(nbytes)])

    def write_mem_bytes(st: _SymMachineState, addr: int, vals: Sequence[Any], insn: iced.Instruction) -> None:
        for k, v in enumerate(vals):
            a = addr + k
            if a not in allowed_writes:
                raise AssertionError(f"PAGE-SAFETY VIOLATION: out-of-bounds write at {a:#x} in {insn}")
            st.mem[a] = v

    def write_mem_scalar(st: _SymMachineState, insn: iced.Instruction, val: Any) -> None:
        # C3: Use actual operand memory access width (1, 2, 4, 8) for both value and bounds!
        nbytes = _mem_access_bytes(insn)
        if nbytes not in (1, 2, 4, 8):
            raise RuntimeError(f"unsupported scalar memory store width {nbytes} at {insn}")
        if bk.bv_width(val) != nbytes * 8:
            raise RuntimeError(f"store width mismatch ({bk.bv_width(val)} != {nbytes * 8}) at {insn}")
        ea = calc_ea(st, insn)
        if ea is None:
            raise AssertionError(f"PAGE-SAFETY VIOLATION: symbolic store address at {insn}")
        raw_bytes = [bk.extract(8 * k + 7, 8 * k, val) for k in range(nbytes)]
        write_mem_bytes(st, ea, raw_bytes, insn)

    def get_ymm_op(
        st: _SymMachineState,
        insn: iced.Instruction,
        op_idx: int,
        *,
        require_aligned: bool = False,
    ) -> List[Any]:
        ok = insn.op_kind(op_idx)
        if ok == iced.OpKind.REGISTER:
            name, width, _ = _REG_MAP[insn.op_register(op_idx)]
            lanes = st.ymms[name]
            return list(lanes[:16]) if width == 128 else list(lanes)
        if ok == iced.OpKind.MEMORY:
            ea = calc_ea(st, insn)
            if ea is None:
                raise AssertionError(f"PAGE-SAFETY VIOLATION: symbolic vector load address at {insn}")
            sz = _mem_access_bytes(insn)
            if require_aligned and (ea % sz) != 0:
                raise AssertionError(
                    f"ALIGNMENT VIOLATION: unaligned {sz}-byte aligned load at {ea:#x} in {insn}"
                )
            return read_mem_bytes(st, ea, sz, insn)
        raise RuntimeError(f"unsupported ymm operand kind {ok} in {insn}")

    def set_ymm(st: _SymMachineState, reg: int, lanes: List[Any]) -> None:
        name, width, _ = _REG_MAP[reg]
        if width == 256:
            st.ymms[name] = list(lanes)
            st.ymm_dirty = True
        else:
            # VEX 128-bit writes zero upper 128 bits!
            st.ymms[name] = list(lanes[:16]) + [bk.bv_const(0, 8) for _ in range(16)]

    def set_cmp_flags(st: _SymMachineState, a: Any, b: Any) -> None:
        st.flags["zf"] = bk.eq(a, b)
        st.flags["cf"] = bk.ult(a, b)

    max_paths = 512
    steps = 0
    while worklist:
        if len(finished) + len(worklist) > max_paths:
            raise RuntimeError(f"path explosion in symbolic execution ({max_paths} paths)")
        st = worklist.pop()
        while True:
            steps += 1
            if steps > 50000:
                raise RuntimeError("symbolic execution step limit exceeded")
            insn = insn_at.get(st.pc)
            if insn is None:
                raise RuntimeError(f"invalid PC {st.pc:#x}")
            mn = insn.mnemonic
            nxt_pc = code_base + insn.next_ip

            if mn == iced.Mnemonic.RET:
                if st.ymm_dirty:
                    raise AssertionError("ABI VIOLATION: ret reached without vzeroupper after YMM use")
                finished.append(st)
                break
            elif mn == iced.Mnemonic.VZEROUPPER:
                for k in range(16):
                    st.ymms[f"ymm{k}"][16:] = [bk.bv_const(0, 8) for _ in range(16)]
                st.ymm_dirty = False
            elif mn == iced.Mnemonic.NOP:
                pass
            elif mn == iced.Mnemonic.XOR:
                a = read_reg(st, insn.op0_register)
                b = read_reg(st, insn.op1_register)
                if (
                    insn.op0_kind == iced.OpKind.REGISTER
                    and insn.op1_kind == iced.OpKind.REGISTER
                    and insn.op0_register == insn.op1_register
                ):
                    r = bk.bv_const(0, bk.bv_width(a))
                else:
                    r = bk.bvxor(a, b)
                write_reg(st, insn.op0_register, r)
                st.flags["zf"] = bk.eq(r, bk.bv_const(0, bk.bv_width(r)))
                st.flags["cf"] = bk.bool_const(False)
            elif mn == iced.Mnemonic.ADD:
                a = read_reg(st, insn.op0_register)
                if insn.op1_kind == iced.OpKind.REGISTER:
                    b = read_reg(st, insn.op1_register)
                else:
                    b = bk.bv_const(insn.immediate(1), bk.bv_width(a))
                r = bk.add(a, b)
                write_reg(st, insn.op0_register, r)
                st.flags["zf"] = bk.eq(r, bk.bv_const(0, bk.bv_width(r)))
                st.flags["cf"] = bk.ult(r, a)
            elif mn == iced.Mnemonic.SUB:
                a = read_reg(st, insn.op0_register)
                if insn.op1_kind == iced.OpKind.REGISTER:
                    b = read_reg(st, insn.op1_register)
                else:
                    b = bk.bv_const(insn.immediate(1), bk.bv_width(a))
                if (
                    insn.op0_kind == iced.OpKind.REGISTER
                    and insn.op1_kind == iced.OpKind.REGISTER
                    and insn.op0_register == insn.op1_register
                ):
                    r = bk.bv_const(0, bk.bv_width(a))
                    st.flags["zf"] = bk.bool_const(True)
                    st.flags["cf"] = bk.bool_const(False)
                else:
                    r = bk.sub(a, b)
                    set_cmp_flags(st, a, b)
                write_reg(st, insn.op0_register, r)
            elif mn == iced.Mnemonic.INC:
                a = read_reg(st, insn.op0_register)
                r = bk.add(a, bk.bv_const(1, bk.bv_width(a)))
                write_reg(st, insn.op0_register, r)
                st.flags["zf"] = bk.eq(r, bk.bv_const(0, bk.bv_width(r)))
            elif mn == iced.Mnemonic.NOT:
                a = read_reg(st, insn.op0_register)
                write_reg(st, insn.op0_register, bk.bvnot(a))
            elif mn == iced.Mnemonic.OR:
                a = read_reg(st, insn.op0_register)
                b = read_reg(st, insn.op1_register)
                r = bk.bvor(a, b)
                write_reg(st, insn.op0_register, r)
                st.flags["zf"] = bk.eq(r, bk.bv_const(0, bk.bv_width(r)))
                st.flags["cf"] = bk.bool_const(False)
            elif mn == iced.Mnemonic.AND:
                a = read_reg(st, insn.op0_register)
                b = read_reg(st, insn.op1_register)
                r = bk.bvand(a, b)
                write_reg(st, insn.op0_register, r)
                st.flags["zf"] = bk.eq(r, bk.bv_const(0, bk.bv_width(r)))
                st.flags["cf"] = bk.bool_const(False)
            elif mn == iced.Mnemonic.MOV:
                if insn.op0_kind == iced.OpKind.REGISTER:
                    if insn.op1_kind == iced.OpKind.REGISTER:
                        write_reg(st, insn.op0_register, read_reg(st, insn.op1_register))
                    elif insn.op1_kind == iced.OpKind.MEMORY:
                        val = read_mem_scalar(st, insn)
                        dst_w = _REG_MAP[insn.op0_register][1]
                        if bk.bv_width(val) != dst_w:
                            raise RuntimeError(f"MOV width mismatch ({bk.bv_width(val)} != {dst_w}) at {insn}")
                        write_reg(st, insn.op0_register, val)
                    else:
                        w = _REG_MAP[insn.op0_register][1]
                        write_reg(st, insn.op0_register, bk.bv_const(insn.immediate(1), w))
                elif insn.op0_kind == iced.OpKind.MEMORY:
                    if insn.op1_kind == iced.OpKind.REGISTER:
                        val = read_reg(st, insn.op1_register)
                    else:
                        nbytes = _mem_access_bytes(insn)
                        val = bk.bv_const(insn.immediate(1), nbytes * 8)
                    write_mem_scalar(st, insn, val)
            elif mn == iced.Mnemonic.MOVZX:
                dst_w = _REG_MAP[insn.op0_register][1]
                if insn.op1_kind == iced.OpKind.MEMORY:
                    src_val = read_mem_scalar(st, insn)
                else:
                    src_val = read_reg(st, insn.op1_register)
                src_w = bk.bv_width(src_val)
                if src_w >= dst_w:
                    raise RuntimeError(f"MOVZX width mismatch ({src_w} -> {dst_w}) at {insn}")
                write_reg(st, insn.op0_register, bk.zext(src_val, dst_w - src_w))
            elif mn == iced.Mnemonic.LEA:
                ea = calc_ea(st, insn)
                if ea is None:
                    raise AssertionError(f"PAGE-SAFETY VIOLATION: symbolic LEA operand at {insn}")
                dst_w = _REG_MAP[insn.op0_register][1]
                write_reg(st, insn.op0_register, bk.bv_const(ea, dst_w))
            elif mn == iced.Mnemonic.CMP:
                if insn.op0_kind == iced.OpKind.MEMORY:
                    a = read_mem_scalar(st, insn)
                else:
                    a = read_reg(st, insn.op0_register)
                if insn.op1_kind == iced.OpKind.MEMORY:
                    b = read_mem_scalar(st, insn)
                elif insn.op1_kind == iced.OpKind.REGISTER:
                    b = read_reg(st, insn.op1_register)
                else:
                    b = bk.bv_const(insn.immediate(1), bk.bv_width(a))
                set_cmp_flags(st, a, b)
            elif mn == iced.Mnemonic.TEST:
                a = read_reg(st, insn.op0_register)
                b = read_reg(st, insn.op1_register)
                r = bk.bvand(a, b)
                st.flags["zf"] = bk.eq(r, bk.bv_const(0, bk.bv_width(r)))
                st.flags["cf"] = bk.bool_const(False)
            elif mn == iced.Mnemonic.SETE:
                write_reg(st, insn.op0_register, bk.ite(st.flags["zf"], bk.bv_const(1, 8), bk.bv_const(0, 8)))
            elif mn == iced.Mnemonic.SETNE:
                write_reg(st, insn.op0_register, bk.ite(bk.bnot(st.flags["zf"]), bk.bv_const(1, 8), bk.bv_const(0, 8)))
            elif mn == iced.Mnemonic.TZCNT:
                a = read_reg(st, insn.op1_register)
                write_reg(st, insn.op0_register, _bv_tzcnt32(bk, a))
            elif mn == iced.Mnemonic.POPCNT:
                a = read_reg(st, insn.op1_register)
                write_reg(st, insn.op0_register, _bv_popcnt32(bk, a))
            elif mn in (iced.Mnemonic.JE, iced.Mnemonic.JNE, iced.Mnemonic.JB, iced.Mnemonic.JAE, iced.Mnemonic.JBE, iced.Mnemonic.JA):
                tgt = code_base + insn.near_branch_target
                if mn == iced.Mnemonic.JE:
                    bcond = st.flags["zf"]
                elif mn == iced.Mnemonic.JNE:
                    bcond = bk.bnot(st.flags["zf"])
                elif mn == iced.Mnemonic.JB:
                    bcond = st.flags["cf"]
                elif mn == iced.Mnemonic.JAE:
                    bcond = bk.bnot(st.flags["cf"])
                elif mn == iced.Mnemonic.JBE:
                    bcond = bk.bor(st.flags["cf"], st.flags["zf"])
                else:
                    bcond = bk.band(bk.bnot(st.flags["cf"]), bk.bnot(st.flags["zf"]))
                cb = _const_bool(bcond)
                if cb is True:
                    st.pc = tgt
                    continue
                if cb is False:
                    st.pc = nxt_pc
                    continue
                # Symbolic branch: fork feasible paths!
                t_cond = bk.band(st.cond, bcond)
                f_cond = bk.band(st.cond, bk.bnot(bcond))
                worklist.append(st.clone(tgt, t_cond))
                st.cond = f_cond
                st.pc = nxt_pc
                continue
            elif mn == iced.Mnemonic.JMP:
                st.pc = code_base + insn.near_branch_target
                continue
            # --- AVX2 / GFNI Vector Instructions ---
            elif mn in (iced.Mnemonic.VMOVDQU, iced.Mnemonic.VMOVDQA):
                req_align = (mn == iced.Mnemonic.VMOVDQA)
                if insn.op0_kind == iced.OpKind.REGISTER:
                    lanes = get_ymm_op(st, insn, 1, require_aligned=req_align)
                    set_ymm(st, insn.op0_register, lanes)
                else:
                    ea = calc_ea(st, insn)
                    if ea is None:
                        raise AssertionError(f"PAGE-SAFETY VIOLATION: symbolic vector store address at {insn}")
                    lanes = get_ymm_op(st, insn, 1)
                    if req_align and (ea % len(lanes)) != 0:
                        raise AssertionError(
                            f"ALIGNMENT VIOLATION: unaligned {len(lanes)}-byte aligned store at {ea:#x} in {insn}"
                        )
                    write_mem_bytes(st, ea, lanes, insn)
            elif mn == iced.Mnemonic.VMOVD:
                if _REG_MAP[insn.op0_register][0].startswith("ymm"):
                    v32 = read_reg(st, insn.op1_register)
                    lanes = [bk.extract(8 * k + 7, 8 * k, v32) for k in range(4)] + [bk.bv_const(0, 8) for _ in range(12)]
                    set_ymm(st, insn.op0_register, lanes)
                else:
                    lanes = get_ymm_op(st, insn, 1)
                    v32 = bk.concat([lanes[3], lanes[2], lanes[1], lanes[0]])
                    write_reg(st, insn.op0_register, v32)
            elif mn == iced.Mnemonic.VMOVQ:
                lanes = get_ymm_op(st, insn, 1)
                v64 = bk.concat([lanes[7 - k] for k in range(8)])
                write_reg(st, insn.op0_register, v64)
            elif mn == iced.Mnemonic.VPBROADCASTB:
                src = get_ymm_op(st, insn, 1)
                b0 = src[0]
                set_ymm(st, insn.op0_register, [b0 for _ in range(32)])
            elif mn == iced.Mnemonic.VPCMPEQB:
                a = get_ymm_op(st, insn, 1)
                b = get_ymm_op(st, insn, 2)
                if (
                    insn.op1_kind == iced.OpKind.REGISTER
                    and insn.op2_kind == iced.OpKind.REGISTER
                    and insn.op1_register == insn.op2_register
                ):
                    res = [bk.bv_const(0xFF, 8) for _ in range(len(a))]
                else:
                    res = [bk.ite(bk.eq(x, y), bk.bv_const(0xFF, 8), bk.bv_const(0, 8)) for x, y in zip(a, b)]
                set_ymm(st, insn.op0_register, res)
            elif mn == iced.Mnemonic.VPCMPGTB:
                a = get_ymm_op(st, insn, 1)
                b = get_ymm_op(st, insn, 2)
                res = [bk.ite(bk.sgt(x, y), bk.bv_const(0xFF, 8), bk.bv_const(0, 8)) for x, y in zip(a, b)]
                set_ymm(st, insn.op0_register, res)
            elif mn == iced.Mnemonic.VPADDB:
                a, b = get_ymm_op(st, insn, 1), get_ymm_op(st, insn, 2)
                set_ymm(st, insn.op0_register, [bk.add(x, y) for x, y in zip(a, b)])
            elif mn == iced.Mnemonic.VPSUBB:
                a, b = get_ymm_op(st, insn, 1), get_ymm_op(st, insn, 2)
                if (
                    insn.op1_kind == iced.OpKind.REGISTER
                    and insn.op2_kind == iced.OpKind.REGISTER
                    and insn.op1_register == insn.op2_register
                ):
                    res = [bk.bv_const(0, 8) for _ in range(len(a))]
                else:
                    res = [bk.sub(x, y) for x, y in zip(a, b)]
                set_ymm(st, insn.op0_register, res)
            elif mn == iced.Mnemonic.VPSUBUSB:
                a, b = get_ymm_op(st, insn, 1), get_ymm_op(st, insn, 2)
                set_ymm(st, insn.op0_register, [bk.ite(bk.ult(x, y), bk.bv_const(0, 8), bk.sub(x, y)) for x, y in zip(a, b)])
            elif mn == iced.Mnemonic.VPMINUB:
                a, b = get_ymm_op(st, insn, 1), get_ymm_op(st, insn, 2)
                set_ymm(st, insn.op0_register, [bk.ite(bk.ult(x, y), x, y) for x, y in zip(a, b)])
            elif mn == iced.Mnemonic.VPMAXUB:
                a, b = get_ymm_op(st, insn, 1), get_ymm_op(st, insn, 2)
                set_ymm(st, insn.op0_register, [bk.ite(bk.ugt(x, y), x, y) for x, y in zip(a, b)])
            elif mn == iced.Mnemonic.VPAND:
                a, b = get_ymm_op(st, insn, 1), get_ymm_op(st, insn, 2)
                set_ymm(st, insn.op0_register, [bk.bvand(x, y) for x, y in zip(a, b)])
            elif mn == iced.Mnemonic.VPANDN:
                a, b = get_ymm_op(st, insn, 1), get_ymm_op(st, insn, 2)
                set_ymm(st, insn.op0_register, [bk.bvand(bk.bvnot(x), y) for x, y in zip(a, b)])
            elif mn == iced.Mnemonic.VPOR:
                a, b = get_ymm_op(st, insn, 1), get_ymm_op(st, insn, 2)
                set_ymm(st, insn.op0_register, [bk.bvor(x, y) for x, y in zip(a, b)])
            elif mn == iced.Mnemonic.VPXOR:
                a, b = get_ymm_op(st, insn, 1), get_ymm_op(st, insn, 2)
                if (
                    insn.op1_kind == iced.OpKind.REGISTER
                    and insn.op2_kind == iced.OpKind.REGISTER
                    and insn.op1_register == insn.op2_register
                ):
                    res = [bk.bv_const(0, 8) for _ in range(len(a))]
                else:
                    res = [bk.bvxor(x, y) for x, y in zip(a, b)]
                set_ymm(st, insn.op0_register, res)
            elif mn in (iced.Mnemonic.VPSRLW, iced.Mnemonic.VPSLLW):
                a = get_ymm_op(st, insn, 1)
                sh = bk.bv_const(insn.immediate(2), 16)
                out: List[Any] = []
                for k in range(0, len(a), 2):
                    w16 = bk.concat([a[k + 1], a[k]])
                    w2 = bk.lshr(w16, sh) if mn == iced.Mnemonic.VPSRLW else bk.shl(w16, sh)
                    out.append(bk.extract(7, 0, w2))
                    out.append(bk.extract(15, 8, w2))
                set_ymm(st, insn.op0_register, out)
            elif mn == iced.Mnemonic.VPSHUFB:
                a = get_ymm_op(st, insn, 1)
                b = get_ymm_op(st, insn, 2)
                out = []
                for half in (0, 16):
                    lut = a[half : half + 16]
                    for k in range(16):
                        idx = b[half + k]
                        v = bk.ite(
                            bk.eq(bk.extract(7, 7, idx), bk.bv_const(1, 1)),
                            bk.bv_const(0, 8),
                            _bv_lut16(bk, lut, bk.extract(3, 0, idx)),
                        )
                        out.append(v)
                set_ymm(st, insn.op0_register, out)
            elif mn == iced.Mnemonic.VPBLENDVB:
                a = get_ymm_op(st, insn, 1)
                b = get_ymm_op(st, insn, 2)
                s = get_ymm_op(st, insn, 3)
                out = [
                    bk.ite(bk.eq(bk.extract(7, 7, sel), bk.bv_const(1, 1)), y, x)
                    for x, y, sel in zip(a, b, s)
                ]
                set_ymm(st, insn.op0_register, out)
            elif mn == iced.Mnemonic.VGF2P8AFFINEQB:
                a = get_ymm_op(st, insn, 1)
                b = get_ymm_op(st, insn, 2)
                imm8 = insn.immediate(3) & 0xFF
                out = []
                for q in range(4):
                    mat64 = bk.concat([b[8 * q + 7 - j] for j in range(8)])
                    for j in range(8):
                        out.append(_bv_gf2p8affine_byte(bk, a[8 * q + j], mat64, imm8))
                set_ymm(st, insn.op0_register, out)
            elif mn == iced.Mnemonic.VPMOVMSKB:
                a = get_ymm_op(st, insn, 1)
                bits = [bk.extract(7, 7, a[k]) for k in range(len(a) - 1, -1, -1)]
                m32 = bk.concat(bits)
                write_reg(st, insn.op0_register, m32)
            elif mn == iced.Mnemonic.VPSADBW:
                a = get_ymm_op(st, insn, 1)
                b = get_ymm_op(st, insn, 2)
                out = []
                for q in range(4):
                    acc16 = bk.bv_const(0, 16)
                    for j in range(8):
                        x, y = a[8 * q + j], b[8 * q + j]
                        diff = bk.ite(bk.uge(x, y), bk.sub(x, y), bk.sub(y, x))
                        acc16 = bk.add(acc16, bk.zext(diff, 8))
                    out.append(bk.extract(7, 0, acc16))
                    out.append(bk.extract(15, 8, acc16))
                    out.extend([bk.bv_const(0, 8) for _ in range(6)])
                set_ymm(st, insn.op0_register, out)
            elif mn == iced.Mnemonic.VPADDQ:
                a, b = get_ymm_op(st, insn, 1), get_ymm_op(st, insn, 2)
                out = []
                for q in range(len(a) // 8):
                    qa = bk.concat([a[8 * q + 7 - j] for j in range(8)])
                    qb = bk.concat([b[8 * q + 7 - j] for j in range(8)])
                    qs = bk.add(qa, qb)
                    out.extend([bk.extract(8 * j + 7, 8 * j, qs) for j in range(8)])
                set_ymm(st, insn.op0_register, out)
            elif mn == iced.Mnemonic.VEXTRACTI128:
                a = get_ymm_op(st, insn, 1)
                imm = insn.immediate(2) & 1
                half = a[16:32] if imm else a[0:16]
                set_ymm(st, insn.op0_register, half)
            elif mn == iced.Mnemonic.VPSRLDQ:
                a = get_ymm_op(st, insn, 1)
                sh = insn.immediate(2) & 0xFF
                out = []
                for half in range(0, len(a), 16):
                    h = a[half : half + 16]
                    if sh >= 16:
                        out.extend([bk.bv_const(0, 8) for _ in range(16)])
                    else:
                        out.extend(h[sh:] + [bk.bv_const(0, 8) for _ in range(sh)])
                set_ymm(st, insn.op0_register, out)
            else:
                raise RuntimeError(f"unmodeled x86 instruction in symbolic verifier: {insn} ({mn})")

            st.pc = nxt_pc

    # Build reference sequential byte-by-byte specification over symbolic initial memory!
    ref_mem = dict(init_mem)

    def ref_stop(b8: Any) -> Any:
        if spec.param_kind == "eq_byte":
            return bk.eq(b8, param_b)
        if spec.param_kind == "ne_byte":
            return bk.ne(b8, param_b)
        assert spec.predicate is not None
        return _bv_pred256(bk, spec.predicate, b8)

    def ref_tr(b8: Any) -> Any:
        if spec.param_kind == "xor_byte":
            return bk.bvxor(b8, param_b)
        tr = spec.effective_transform()
        if tr.is_identity():
            return b8
        return _bv_lut256(bk, tr.table, b8)

    if kind == "scan_until":
        ref_ret = bk.bv_const(length, 64)
        for i in range(length - 1, -1, -1):
            ref_ret = bk.ite(ref_stop(ref_mem[src_base + i]), bk.bv_const(i, 64), ref_ret)
    elif kind == "all_match":
        assert spec.predicate is not None
        ok = bk.bool_const(True)
        for i in range(length):
            ok = bk.band(ok, _bv_pred256(bk, spec.predicate, ref_mem[src_base + i]))
        ref_ret = bk.ite(ok, bk.bv_const(1, 8), bk.bv_const(0, 8))
    elif kind == "count_match":
        ref_ret = bk.bv_const(0, 64)
        for i in range(length):
            ref_ret = bk.add(ref_ret, bk.ite(ref_stop(ref_mem[src_base + i]), bk.bv_const(1, 64), bk.bv_const(0, 64)))
    elif kind == "lane_reduce":
        if spec.reduce_op == "add":
            # Verify BV64 addition associativity+commutativity lemma directly, then group 32B chunks
            # into 4x8B partial sums (algebraically identical to sequential sum, avoiding CDCL adder-tree blowup)
            xa, xb, xc = bk.bv_var("lem_a", 64), bk.bv_var("lem_b", 64), bk.bv_var("lem_c", 64)
            lem_bad = bk.bor(
                bk.ne(bk.add(bk.add(xa, xb), xc), bk.add(xa, bk.add(xb, xc))),
                bk.ne(bk.add(xa, xb), bk.add(xb, xa)),
            )
            if bk.check_unsat(lem_bad) != "unsat":
                return "unknown", {"error": "add ring lemma failed"}
            q_acc = [bk.bv_const(0, 64) for _ in range(4)]
            pos = 0
            while pos + 32 <= length:
                for q in range(4):
                    s16 = bk.bv_const(0, 16)
                    for j in range(8):
                        s16 = bk.add(s16, bk.zext(ref_tr(ref_mem[src_base + pos + 8 * q + j]), 8))
                    q_acc[q] = bk.add(q_acc[q], bk.zext(s16, 48))
                pos += 32
            vec_sum = bk.add(bk.add(q_acc[0], q_acc[2]), bk.add(q_acc[1], q_acc[3]))
            ref_ret = bk.add(init_acc, vec_sum)
            while pos < length:
                ref_ret = bk.add(ref_ret, bk.zext(ref_tr(ref_mem[src_base + pos]), 56))
                pos += 1
        elif spec.reduce_op == "xor":
            # Reassociate only after proving the monoid and widening laws.
            # A flat parity chain vs a balanced tree otherwise produces an
            # exponential SAT instance even on a single 32-byte group.
            x, y, w = (bk.bv_var("xor_" + k, 8) for k in "xyw")
            xor = bk.bvxor
            bad = bk.bor(bk.ne(xor(x, y), xor(y, x)),
                         bk.ne(xor(x, xor(y, w)), xor(xor(x, y), w)))
            bad = bk.bor(bad, bk.ne(bk.zext(xor(x, y), 56),
                                   xor(bk.zext(x, 56), bk.zext(y, 56))))
            if bk.check_unsat(bad) != "unsat":
                return "unknown", {"error": "xor regrouping lemma failed"}
            ref_ret = init_acc
            stop = length - length % 32
            if stop:
                lanes = [bk.bv_const(0, 8)] * 32
                for i in range(stop):
                    lanes[i % 32] = xor(lanes[i % 32], ref_tr(ref_mem[src_base + i]))
                while len(lanes) > 1:
                    half = len(lanes) // 2
                    lanes = [xor(a, b) for a, b in zip(lanes[:half], lanes[half:])]
                ref_ret = xor(ref_ret, bk.zext(lanes[0], 56))
            for i in range(stop, length):
                ref_ret = xor(ref_ret, bk.zext(ref_tr(ref_mem[src_base + i]), 56))
        else:
            ref_ret = init_acc
            for i in range(length):
                v = bk.zext(ref_tr(ref_mem[src_base + i]), 56)
                if spec.reduce_op == "or":
                    ref_ret = bk.bvor(ref_ret, v)
                elif spec.reduce_op == "and":
                    ref_ret = bk.bvand(ref_ret, v)
    elif kind == "scan_and_copy":
        stopped = bk.bool_const(False)
        ref_ret = bk.bv_const(0, 64)
        for i in range(length):
            b_i = ref_mem[src_base + i]
            if is_overlapping and _const_int(b_i) is None:
                b_var = bk.bv_var(f"ref_b_{i}", 8)
                ref_defs.append(bk.eq(b_var, b_i))
                b_i = b_var
            hit = ref_stop(b_i)
            do_copy = bk.band(bk.bnot(stopped), bk.bnot(hit))
            new_v = bk.ite(do_copy, ref_tr(b_i), ref_mem[dst_base + i])
            if is_overlapping:
                d_var = bk.bv_var(f"ref_d_{i}", 8)
                ref_defs.append(bk.eq(d_var, new_v))
                new_v = d_var
            ref_mem[dst_base + i] = new_v
            ref_ret = bk.ite(do_copy, bk.add(ref_ret, bk.bv_const(1, 64)), ref_ret)
            stopped = bk.bor(stopped, hit)
    elif kind == "lane_map":
        ref_ret = None
        for i in range(length):
            b_i = ref_mem[src_base + i]
            if is_overlapping and _const_int(b_i) is None:
                b_var = bk.bv_var(f"ref_b_{i}", 8)
                ref_defs.append(bk.eq(b_var, b_i))
                b_i = b_var
            new_v = ref_tr(b_i)
            if is_overlapping:
                d_var = bk.bv_var(f"ref_d_{i}", 8)
                ref_defs.append(bk.eq(d_var, new_v))
                new_v = d_var
            ref_mem[dst_base + i] = new_v

    defs_conj = bk.bool_const(True)
    for d in ref_defs:
        defs_conj = bk.band(defs_conj, d)

    # Assert on EVERY finished path independently (avoids cross-path SAT blowup while remaining 100% exact!)
    if not finished:
        return "unknown", {"paths": 0, "steps": steps, "length": length, "error": "no terminating paths"}
    for st in finished:
        path_ok = st.safety_ok
        for rname in _CALLEE_SAVED:
            path_ok = bk.band(path_ok, bk.eq(st.gprs[rname], init_gprs[rname]))
        if kind == "all_match":
            path_ok = bk.band(path_ok, bk.eq(bk.extract(7, 0, st.gprs["rax"]), ref_ret))
        elif kind != "lane_map":
            path_ok = bk.band(path_ok, bk.eq(st.gprs["rax"], ref_ret))
        if kind in ("scan_and_copy", "lane_map"):
            for i in range(length):
                path_ok = bk.band(path_ok, bk.eq(st.mem[dst_base + i], ref_mem[dst_base + i]))
        st_status = bk.check_unsat(bk.band(defs_conj, bk.band(st.cond, bk.bnot(path_ok))))
        if st_status != "unsat":
            return st_status, {"paths": len(finished), "steps": steps, "length": length}

    return "unsat", {"paths": len(finished), "steps": steps, "length": length}


def verify_kernel_dual_smt(
    kernel: SynthesizedKernel,
    *,
    lengths: Sequence[int] = (0, 1, 15, 31, 32, 33, 64),
    check_aliasing: bool = True,
) -> DualSmtResult:
    """Prove full machine-code equivalence, page-safety, aliasing-safety & ABI on Bitwuzla + Z3."""
    t0 = time.perf_counter()
    cases: List[Tuple[str, int, int, int]] = []
    # C4: Use unaligned base addresses (0x200003, 0x100001) so aligned-only loads/stores (VMOVDQA) fault!
    for n in lengths:
        cases.append((f"disjoint_n{n}", n, 0x200003, 0x100001))
    if check_aliasing and kernel.spec.kind in ("scan_and_copy", "lane_map"):
        # Explicit adversarial aliasing configurations at unaligned bases!
        for n in (32, 33):
            cases.append((f"inplace_n{n}", n, 0x100001, 0x100001))
            cases.append((f"fwd_overlap_n{n}", n, 0x100002, 0x100001))
            cases.append((f"bwd_overlap_n{n}", n, 0x100001, 0x100002))

    bz_worst = "unsat"
    z3_worst = "unsat"
    case_details: Dict[str, dict] = {}

    for label, n, dst_b, src_b in cases:
        try:
            s_bz, d_bz = _sym_exec_kernel(_BitwuzlaBackend(), kernel, length=n, dst_base=dst_b, src_base=src_b)
        except AssertionError as e:
            s_bz, d_bz = "sat", {"error": str(e)}
        try:
            s_z3, d_z3 = _sym_exec_kernel(_Z3Backend(), kernel, length=n, dst_base=dst_b, src_base=src_b)
        except AssertionError as e:
            s_z3, d_z3 = "sat", {"error": str(e)}

        case_details[label] = {"bitwuzla": s_bz, "z3": s_z3, "paths": d_bz.get("paths", 0)}
        if s_bz != "unsat":
            bz_worst = s_bz
        if s_z3 != "unsat":
            z3_worst = s_z3
        if bz_worst != "unsat" or z3_worst != "unsat":
            break

    elapsed = (time.perf_counter() - t0) * 1000.0
    return DualSmtResult(
        property_name=f"machine_code_{kernel.symbol}",
        bitwuzla_status=bz_worst,
        z3_status=z3_worst,
        verified=(bz_worst == "unsat" and z3_worst == "unsat"),
        elapsed_ms=round(elapsed, 2),
        details={"cases": case_details, "code_sha256": kernel.code_sha256},
    )
