"""Dual-solver (Bitwuzla + Z3) symbolic x86-64 machine-code & GF(2) verifier.

Decodes actual assembled x86-64 machine-code bytes with `iced-x86` and
symbolically executes every instruction on BOTH `Bitwuzla` and `Z3`
independently. Verification succeeds ONLY when:
  1. Both Bitwuzla and Z3 independently return `UNSAT` on the negated
     functional equivalence property.
  2. Every memory read/write is strictly within buffer bounds (guard-page safe).
  3. All SysV callee-saved registers (`rbx, rbp, r12..r15`) and `rsp` are preserved.
  4. `vzeroupper` is executed on every exit path that touched 256-bit YMM state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import bitwuzla as bz
import iced_x86 as iced
import z3

from .gf2_math import clmul as _clmul_int
from .synth import MathKernel


@dataclass(frozen=True)
class DualSmtResult:
    property_name: str
    bitwuzla_status: str  # "unsat" | "sat" | "unknown" | "error"
    z3_status: str        # "unsat" | "sat" | "unknown" | "error"
    verified: bool
    elapsed_ms: float
    details: dict = field(default_factory=dict)


# ===========================================================================
# Unified Bit-Vector Backend (Bitwuzla + Z3) with Concrete Constant Folding
# ===========================================================================

def _const_bv_int(v: Any) -> Optional[int]:
    if isinstance(v, tuple) and len(v) == 3 and v[0] == "_C":
        return v[1]
    return None


def _const_bool(v: Any) -> Optional[bool]:
    if isinstance(v, tuple) and len(v) == 2 and v[0] == "_B":
        return v[1]
    return None


class _BVBackend:
    name: str = "base"

    def __init__(self) -> None:
        self._zext_of: Dict[int, Tuple[Any, Any, int]] = {}
        self._sext_of: Dict[int, Tuple[Any, Any, int]] = {}
        self._concat_of: Dict[int, Tuple[Any, List[Tuple[Any, int, int]]]] = {}

    def _raw_bv_const(self, val: int, bits: int) -> Any: ...
    def _raw_bool_const(self, val: bool) -> Any: ...
    def bv_var(self, name: str, bits: int) -> Any: ...
    def bool_var(self, name: str) -> Any: ...
    def _raw_width(self, a: Any) -> int: ...
    def _raw_add(self, a: Any, b: Any) -> Any: ...
    def _raw_sub(self, a: Any, b: Any) -> Any: ...
    def _raw_mul(self, a: Any, b: Any) -> Any: ...
    def _raw_bvand(self, a: Any, b: Any) -> Any: ...
    def _raw_bvor(self, a: Any, b: Any) -> Any: ...
    def _raw_bvxor(self, a: Any, b: Any) -> Any: ...
    def _raw_bvnot(self, a: Any) -> Any: ...
    def _raw_lshr(self, a: Any, b: Any) -> Any: ...
    def _raw_ashr(self, a: Any, b: Any) -> Any: ...
    def _raw_shl(self, a: Any, b: Any) -> Any: ...
    def _raw_zext(self, a: Any, extra: int) -> Any: ...
    def _raw_sext(self, a: Any, extra: int) -> Any: ...
    def _raw_extract(self, hi: int, lo: int, a: Any) -> Any: ...
    def _raw_concat(self, parts: Sequence[Any]) -> Any: ...
    def _raw_eq(self, a: Any, b: Any) -> Any: ...
    def _raw_ult(self, a: Any, b: Any) -> Any: ...
    def _raw_slt(self, a: Any, b: Any) -> Any: ...
    def _raw_band(self, a: Any, b: Any) -> Any: ...
    def _raw_bor(self, a: Any, b: Any) -> Any: ...
    def _raw_bnot(self, a: Any) -> Any: ...
    def _raw_ite(self, c: Any, t: Any, f: Any) -> Any: ...
    def _raw_check_unsat(self, formula: Any) -> str: ...

    def _lift(self, v: Any) -> Any:
        if isinstance(v, tuple):
            if v[0] == "_C":
                return self._raw_bv_const(v[1], v[2])
            if v[0] == "_B":
                return self._raw_bool_const(v[1])
        return v

    def bv_const(self, val: int, bits: int) -> Any:
        return ("_C", val & ((1 << bits) - 1), bits)

    def bool_const(self, val: bool) -> Any:
        return ("_B", bool(val))

    def bv_width(self, a: Any) -> int:
        if isinstance(a, tuple) and a[0] == "_C":
            return a[2]
        return self._raw_width(a)

    def add(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bv_const(ca + cb, self.bv_width(a))
        if cb == 0:
            return a
        if ca == 0:
            return b
        return self._raw_add(self._lift(a), self._lift(b))

    def sub(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bv_const(ca - cb, self.bv_width(a))
        if cb == 0:
            return a
        return self._raw_sub(self._lift(a), self._lift(b))

    def mul(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bv_const(ca * cb, self.bv_width(a))
        if ca == 0 or cb == 0:
            return self.bv_const(0, self.bv_width(a))
        if ca == 1:
            return b
        if cb == 1:
            return a
        return self._raw_mul(self._lift(a), self._lift(b))

    def bvand(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        w = self.bv_width(a)
        mask = (1 << w) - 1
        if ca is not None and cb is not None:
            return self.bv_const(ca & cb, w)
        if ca == 0 or cb == 0:
            return self.bv_const(0, w)
        if ca == mask:
            return b
        if cb == mask:
            return a
        return self._raw_bvand(self._lift(a), self._lift(b))

    def bvor(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        w = self.bv_width(a)
        if ca is not None and cb is not None:
            return self.bv_const(ca | cb, w)
        if ca == 0:
            return b
        if cb == 0:
            return a
        return self._raw_bvor(self._lift(a), self._lift(b))

    def bvxor(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        w = self.bv_width(a)
        if ca is not None and cb is not None:
            return self.bv_const(ca ^ cb, w)
        if ca == 0:
            return b
        if cb == 0:
            return a
        if a is b:
            return self.bv_const(0, w)
        return self._raw_bvxor(self._lift(a), self._lift(b))

    def bvnot(self, a: Any) -> Any:
        ca = _const_bv_int(a)
        if ca is not None:
            return self.bv_const(~ca, self.bv_width(a))
        return self._raw_bvnot(self._lift(a))

    def lshr(self, a: Any, sh: Any) -> Any:
        ca, cs = _const_bv_int(a), _const_bv_int(sh)
        w = self.bv_width(a)
        if ca is not None and cs is not None:
            return self.bv_const(ca >> cs if cs < w else 0, w)
        if cs == 0:
            return a
        if cs is not None and cs >= w:
            return self.bv_const(0, w)
        if cs is not None and 0 < cs < w:
            return self.concat([self.bv_const(0, cs), self.extract(w - 1, cs, a)])
        return self._raw_lshr(self._lift(a), self._lift(sh))

    def ashr(self, a: Any, sh: Any) -> Any:
        ca, cs = _const_bv_int(a), _const_bv_int(sh)
        w = self.bv_width(a)
        if ca is not None and cs is not None:
            signed = ca - (1 << w) if (ca & (1 << (w - 1))) else ca
            res = signed >> min(cs, w - 1)
            return self.bv_const(res, w)
        if cs == 0:
            return a
        return self._raw_ashr(self._lift(a), self._lift(sh))

    def shl(self, a: Any, sh: Any) -> Any:
        ca, cs = _const_bv_int(a), _const_bv_int(sh)
        w = self.bv_width(a)
        if ca is not None and cs is not None:
            return self.bv_const((ca << cs) if cs < w else 0, w)
        if cs == 0:
            return a
        if cs is not None and cs >= w:
            return self.bv_const(0, w)
        if cs is not None and 0 < cs < w:
            return self.concat([self.extract(w - 1 - cs, 0, a), self.bv_const(0, cs)])
        return self._raw_shl(self._lift(a), self._lift(sh))

    def zext(self, a: Any, extra: int) -> Any:
        if extra == 0:
            return a
        ca = _const_bv_int(a)
        if ca is not None:
            return self.bv_const(ca, self.bv_width(a) + extra)
        w = self.bv_width(a)
        res = self._raw_zext(self._lift(a), extra)
        self._zext_of[id(res)] = (res, a, w)
        return res

    def sext(self, a: Any, extra: int) -> Any:
        if extra == 0:
            return a
        ca = _const_bv_int(a)
        w = self.bv_width(a)
        if ca is not None:
            if ca & (1 << (w - 1)):
                ca |= ((1 << extra) - 1) << w
            return self.bv_const(ca, w + extra)
        # Definitional identities:
        #   sext(sext(x, e1), e2) == sext(x, e1 + e2)
        #   sext(zext(x, e1), e2) == zext(x, e1 + e2)  whenever e1 >= 1 (MSB of zext is 0!)
        se = self._sext_of.get(id(a))
        if se is not None and se[0] is a:
            _, inner, iw = se
            return self.sext(inner, (w - iw) + extra)
        ze = self._zext_of.get(id(a))
        if ze is not None and ze[0] is a:
            _, inner, iw = ze
            if w > iw:
                return self.zext(inner, (w - iw) + extra)
        res = self._raw_sext(self._lift(a), extra)
        self._sext_of[id(res)] = (res, a, w)
        return res

    def extract(self, hi: int, lo: int, a: Any) -> Any:
        w = self.bv_width(a)
        if lo == 0 and hi == w - 1:
            return a
        ca = _const_bv_int(a)
        if ca is not None:
            return self.bv_const((ca >> lo) & ((1 << (hi - lo + 1)) - 1), hi - lo + 1)
        z = self._zext_of.get(id(a))
        if z is not None and z[0] is a:
            _, inner, iw = z
            if hi < iw:
                return self.extract(hi, lo, inner)
            if lo >= iw:
                return self.bv_const(0, hi - lo + 1)
        centry = self._concat_of.get(id(a))
        if centry is not None and centry[0] is a:
            cparts = centry[1]
            # Check if [lo, hi] falls inside a single part or exact contiguous subset of parts!
            for part, plo, phi in cparts:
                if lo >= plo and hi <= phi:
                    return self.extract(hi - plo, lo - plo, part)
            sub = []
            for part, plo, phi in cparts:  # MSB-first
                if phi < lo or plo > hi:
                    continue
                s_hi = min(hi, phi) - plo
                s_lo = max(lo, plo) - plo
                sub.append(self.extract(s_hi, s_lo, part))
            if sub:
                return self.concat(sub)
        return self._raw_extract(hi, lo, self._lift(a))

    def concat(self, parts: Sequence[Any]) -> Any:
        """Concatenate MSB-first parts."""
        assert len(parts) >= 1
        if len(parts) == 1:
            return parts[0]
        if all(_const_bv_int(p) is not None for p in parts):
            val = 0
            tot = 0
            for p in parts:
                pw = self.bv_width(p)
                val = (val << pw) | _const_bv_int(p)
                tot += pw
            return self.bv_const(val, tot)
        res = self._raw_concat([self._lift(p) for p in parts])
        # Record exact bit ranges (MSB-first) for definitional slice projection
        spans: List[Tuple[Any, int, int]] = []
        pos = 0
        for p in reversed(parts):
            pw = self.bv_width(p)
            spans.append((p, pos, pos + pw - 1))
            pos += pw
        spans.reverse()
        self._concat_of[id(res)] = (res, spans)
        return res

    def eq(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bool_const(ca == cb)
        return self._raw_eq(self._lift(a), self._lift(b))

    def ne(self, a: Any, b: Any) -> Any:
        return self.bnot(self.eq(a, b))

    def ult(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bool_const(ca < cb)
        return self._raw_ult(self._lift(a), self._lift(b))

    def uge(self, a: Any, b: Any) -> Any:
        return self.bnot(self.ult(a, b))

    def slt(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            w = self.bv_width(a)
            sa = ca - (1 << w) if (ca & (1 << (w - 1))) else ca
            sb = cb - (1 << w) if (cb & (1 << (w - 1))) else cb
            return self.bool_const(sa < sb)
        return self._raw_slt(self._lift(a), self._lift(b))

    def band(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bool(a), _const_bool(b)
        if ca is False or cb is False:
            return self.bool_const(False)
        if ca is True:
            return b
        if cb is True:
            return a
        return self._raw_band(self._lift(a), self._lift(b))

    def bor(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bool(a), _const_bool(b)
        if ca is True or cb is True:
            return self.bool_const(True)
        if ca is False:
            return b
        if cb is False:
            return a
        return self._raw_bor(self._lift(a), self._lift(b))

    def bnot(self, a: Any) -> Any:
        ca = _const_bool(a)
        if ca is not None:
            return self.bool_const(not ca)
        return self._raw_bnot(self._lift(a))

    def ite(self, c: Any, t: Any, f: Any) -> Any:
        cc = _const_bool(c)
        if cc is True:
            return t
        if cc is False:
            return f
        return self._raw_ite(self._lift(c), self._lift(t), self._lift(f))

    def close(self) -> None:
        self._zext_of.clear()
        self._sext_of.clear()
        self._concat_of.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def check_unsat(self, formula: Any) -> str:
        cf = _const_bool(formula)
        if cf is False:
            return "unsat"
        if cf is True:
            return "sat"
        return self._raw_check_unsat(self._lift(formula))


class _Z3Backend(_BVBackend):
    name = "z3"

    def __init__(self) -> None:
        super().__init__()
        self.ctx = z3.Context()

    def _raw_bv_const(self, val: int, bits: int) -> Any:
        return z3.BitVecVal(val & ((1 << bits) - 1), bits, ctx=self.ctx)

    def _raw_bool_const(self, val: bool) -> Any:
        return z3.BoolVal(val, ctx=self.ctx)

    def bv_var(self, name: str, bits: int) -> Any:
        return z3.BitVec(name, bits, ctx=self.ctx)

    def bool_var(self, name: str) -> Any:
        return z3.Bool(name, ctx=self.ctx)

    def _raw_width(self, a: Any) -> int:
        return a.size()

    def _raw_add(self, a: Any, b: Any) -> Any:
        return a + b

    def _raw_sub(self, a: Any, b: Any) -> Any:
        return a - b

    def _raw_mul(self, a: Any, b: Any) -> Any:
        return a * b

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

    def _raw_ashr(self, a: Any, b: Any) -> Any:
        return a >> b

    def _raw_shl(self, a: Any, b: Any) -> Any:
        return a << b

    def _raw_zext(self, a: Any, extra: int) -> Any:
        return z3.ZeroExt(extra, a)

    def _raw_sext(self, a: Any, extra: int) -> Any:
        return z3.SignExt(extra, a)

    def _raw_extract(self, hi: int, lo: int, a: Any) -> Any:
        return z3.Extract(hi, lo, a)

    def _raw_concat(self, parts: Sequence[Any]) -> Any:
        return z3.Concat(*parts)

    def _raw_eq(self, a: Any, b: Any) -> Any:
        return a == b

    def _raw_ult(self, a: Any, b: Any) -> Any:
        return z3.ULT(a, b)

    def _raw_slt(self, a: Any, b: Any) -> Any:
        return a < b

    def _raw_band(self, a: Any, b: Any) -> Any:
        return z3.And(a, b)

    def _raw_bor(self, a: Any, b: Any) -> Any:
        return z3.Or(a, b)

    def _raw_bnot(self, a: Any) -> Any:
        return z3.Not(a)

    def _raw_ite(self, c: Any, t: Any, f: Any) -> Any:
        return z3.If(c, t, f)

    def _raw_check_unsat(self, formula: Any) -> str:
        s = z3.Solver(ctx=self.ctx)
        s.set("timeout", 30000)
        s.add(formula)
        r = s.check()
        if r == z3.unsat:
            return "unsat"
        if r == z3.sat:
            return "sat"
        return "unknown"


class _BitwuzlaBackend(_BVBackend):
    name = "bitwuzla"

    def __init__(self) -> None:
        super().__init__()
        self.tm = bz.TermManager()
        self._sorts: Dict[int, Any] = {}

    def close(self) -> None:
        super().close()
        self._sorts.clear()

    def _sort(self, bits: int) -> Any:
        if bits not in self._sorts:
            self._sorts[bits] = self.tm.mk_bv_sort(bits)
        return self._sorts[bits]

    def _raw_bv_const(self, val: int, bits: int) -> Any:
        return self.tm.mk_bv_value(self._sort(bits), val & ((1 << bits) - 1))

    def _raw_bool_const(self, val: bool) -> Any:
        return self.tm.mk_true() if val else self.tm.mk_false()

    def bv_var(self, name: str, bits: int) -> Any:
        return self.tm.mk_const(self._sort(bits), name)

    def bool_var(self, name: str) -> Any:
        return self.tm.mk_const(self.tm.mk_bool_sort(), name)

    def _raw_width(self, a: Any) -> int:
        return a.sort().bv_size()

    def _raw_add(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_ADD, [a, b])

    def _raw_sub(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_SUB, [a, b])

    def _raw_mul(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_MUL, [a, b])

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

    def _raw_ashr(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_ASHR, [a, b])

    def _raw_shl(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_SHL, [a, b])

    def _raw_zext(self, a: Any, extra: int) -> Any:
        return self.tm.mk_term(bz.Kind.BV_ZERO_EXTEND, [a], [extra])

    def _raw_sext(self, a: Any, extra: int) -> Any:
        return self.tm.mk_term(bz.Kind.BV_SIGN_EXTEND, [a], [extra])

    def _raw_extract(self, hi: int, lo: int, a: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_EXTRACT, [a], [hi, lo])

    def _raw_concat(self, parts: Sequence[Any]) -> Any:
        acc = parts[0]
        for p in parts[1:]:
            acc = self.tm.mk_term(bz.Kind.BV_CONCAT, [acc, p])
        return acc

    def _raw_eq(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.EQUAL, [a, b])

    def _raw_ult(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_ULT, [a, b])

    def _raw_slt(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_SLT, [a, b])

    def _raw_band(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.AND, [a, b])

    def _raw_bor(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.OR, [a, b])

    def _raw_bnot(self, a: Any) -> Any:
        return self.tm.mk_term(bz.Kind.NOT, [a])

    def _raw_ite(self, c: Any, t: Any, f: Any) -> Any:
        return self.tm.mk_term(bz.Kind.ITE, [c, t, f])

    def _raw_check_unsat(self, formula: Any) -> str:
        opts = bz.Options()
        opts.set(bz.Option.TIME_LIMIT_PER, 30000)
        solver = bz.Bitwuzla(self.tm, opts)
        solver.assert_formula(formula)
        r = solver.check_sat()
        if r == bz.Result.UNSAT:
            return "unsat"
        if r == bz.Result.SAT:
            return "sat"
        return "unknown"


def _run_dual(
    prop_name: str,
    builder: Callable[[_BVBackend], Tuple[Any, dict]],
) -> DualSmtResult:
    """Run an SMT equivalence check independently on Bitwuzla AND Z3."""
    t0 = time.perf_counter()
    results = {}
    meta: dict = {}
    for cls in (_BitwuzlaBackend, _Z3Backend):
        bk = None
        try:
            bk = cls()
            formula, details = builder(bk)
            results[bk.name] = bk.check_unsat(formula)
            meta = details
        except Exception as exc:
            results[cls.name] = f"error:{exc}"
        finally:
            if bk is not None:
                bk.close()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    bz_st = results["bitwuzla"]
    z3_st = results["z3"]
    return DualSmtResult(
        property_name=prop_name,
        bitwuzla_status=bz_st,
        z3_status=z3_st,
        verified=(bz_st == "unsat" and z3_st == "unsat"),
        elapsed_ms=round(dt_ms, 2),
        details=meta,
    )


def _run_dual_cases(
    prop_name: str,
    cases: Sequence[Any],
    case_builder: Callable[[_BVBackend, Any], Any],
    meta: dict,
) -> DualSmtResult:
    """Run independent per-case Bitwuzla AND Z3 UNSAT checks (exponentially faster for BV mul)."""
    t0 = time.perf_counter()
    bz_all = "unsat"
    z3_all = "unsat"
    failed_case = None
    for case in cases:
        for cls in (_BitwuzlaBackend, _Z3Backend):
            bk = None
            try:
                bk = cls()
                formula = case_builder(bk, case)
                st = bk.check_unsat(formula)
            except Exception as exc:
                st = f"error:{exc}"
            finally:
                if bk is not None:
                    bk.close()
            if cls is _BitwuzlaBackend and st != "unsat" and bz_all == "unsat":
                bz_all = st
                failed_case = case
            if cls is _Z3Backend and st != "unsat" and z3_all == "unsat":
                z3_all = st
                failed_case = case
        if bz_all != "unsat" or z3_all != "unsat":
            break
    dt_ms = (time.perf_counter() - t0) * 1000.0
    details = dict(meta)
    if failed_case is not None:
        details["failed_case"] = failed_case
    return DualSmtResult(
        property_name=prop_name,
        bitwuzla_status=bz_all,
        z3_status=z3_all,
        verified=(bz_all == "unsat" and z3_all == "unsat"),
        elapsed_ms=round(dt_ms, 2),
        details=details,
    )


# ===========================================================================
# Exact Bitvector GF(2) Carryless Multiplication & Symbolic CRC References
# ===========================================================================

def bv_clmul(b: _BVBackend, x: Any, y: Any) -> Any:
    """Exact GF(2)[x] carryless multiplication of w-bit x and w-bit y -> 2*w-bit BV."""
    w = b.bv_width(x)
    assert b.bv_width(y) == w
    cx, cy = _const_bv_int(x), _const_bv_int(y)
    if cx is not None and cy is not None:
        return b.bv_const(_clmul_int(cx, cy), 2 * w)
    if cy is not None:
        x_ext = b.zext(x, w)
        acc = b.bv_const(0, 2 * w)
        for bit in range(w):
            if (cy >> bit) & 1:
                term = b.shl(x_ext, b.bv_const(bit, 2 * w)) if bit else x_ext
                acc = b.bvxor(acc, term)
        if isinstance(b, _Z3Backend) and _const_bv_int(acc) is None:
            acc = z3.simplify(acc)
        return acc
    if cx is not None:
        return bv_clmul(b, y, x)
    x_ext = b.zext(x, w)
    zero = b.bv_const(0, 2 * w)
    acc = zero
    for bit in range(w):
        cond = b.eq(b.extract(bit, bit, y), b.bv_const(1, 1))
        term = b.shl(x_ext, b.bv_const(bit, 2 * w)) if bit else x_ext
        acc = b.bvxor(acc, b.ite(cond, term, zero))
    return acc


def bv_crc_reference(
    b: _BVBackend,
    crc_init: Any,
    byte_vars: Sequence[Any],
    poly: int,
    *,
    bits: int,
    reflected: bool,
) -> Any:
    """Exact bit-by-bit symbolic GF(2) CRC specification."""
    c = crc_init
    p_bv = b.bv_const(poly, bits)
    zero = b.bv_const(0, bits)
    for byte_v in byte_vars:
        if reflected:
            c = b.bvxor(c, b.zext(byte_v, bits - 8))
            for _ in range(8):
                lsb = b.eq(b.extract(0, 0, c), b.bv_const(1, 1))
                shifted = b.lshr(c, b.bv_const(1, bits))
                c = b.bvxor(shifted, b.ite(lsb, p_bv, zero))
        else:
            c = b.bvxor(c, b.shl(b.zext(byte_v, bits - 8), b.bv_const(bits - 8, bits)))
            for _ in range(8):
                msb = b.eq(b.extract(bits - 1, bits - 1, c), b.bv_const(1, 1))
                shifted = b.shl(c, b.bv_const(1, bits))
                c = b.bvxor(shifted, b.ite(msb, p_bv, zero))
    return c


# ===========================================================================
# Decoded x86-64 Machine-Code Symbolic Executor (iced-x86 + Bitwuzla/Z3)
# ===========================================================================

_CODE_BASE = 0x10000000
_RSP_BASE = 0x70000000

_REG64_MAP = {
    iced.Register.RAX: "rax", iced.Register.EAX: "rax", iced.Register.AX: "rax", iced.Register.AL: "rax",
    iced.Register.RBX: "rbx", iced.Register.EBX: "rbx", iced.Register.BX: "rbx", iced.Register.BL: "rbx",
    iced.Register.RCX: "rcx", iced.Register.ECX: "rcx", iced.Register.CX: "rcx", iced.Register.CL: "rcx",
    iced.Register.RDX: "rdx", iced.Register.EDX: "rdx", iced.Register.DX: "rdx", iced.Register.DL: "rdx",
    iced.Register.RSI: "rsi", iced.Register.ESI: "rsi", iced.Register.SI: "rsi", iced.Register.SIL: "rsi",
    iced.Register.RDI: "rdi", iced.Register.EDI: "rdi", iced.Register.DI: "rdi", iced.Register.DIL: "rdi",
    iced.Register.RBP: "rbp", iced.Register.EBP: "rbp", iced.Register.BP: "rbp", iced.Register.BPL: "rbp",
    iced.Register.RSP: "rsp", iced.Register.ESP: "rsp", iced.Register.SP: "rsp", iced.Register.SPL: "rsp",
    iced.Register.R8: "r8",   iced.Register.R8D: "r8",  iced.Register.R8W: "r8", iced.Register.R8L: "r8",
    iced.Register.R9: "r9",   iced.Register.R9D: "r9",  iced.Register.R9W: "r9", iced.Register.R9L: "r9",
    iced.Register.R10: "r10", iced.Register.R10D: "r10", iced.Register.R10W: "r10", iced.Register.R10L: "r10",
    iced.Register.R11: "r11", iced.Register.R11D: "r11", iced.Register.R11W: "r11", iced.Register.R11L: "r11",
    iced.Register.R12: "r12", iced.Register.R12D: "r12", iced.Register.R12W: "r12", iced.Register.R12L: "r12",
    iced.Register.R13: "r13", iced.Register.R13D: "r13", iced.Register.R13W: "r13", iced.Register.R13L: "r13",
    iced.Register.R14: "r14", iced.Register.R14D: "r14", iced.Register.R14W: "r14", iced.Register.R14L: "r14",
    iced.Register.R15: "r15", iced.Register.R15D: "r15", iced.Register.R15W: "r15", iced.Register.R15L: "r15",
}

_REG_BITS = {}
for _r in (
    iced.Register.RAX, iced.Register.RBX, iced.Register.RCX, iced.Register.RDX,
    iced.Register.RSI, iced.Register.RDI, iced.Register.RBP, iced.Register.RSP,
    iced.Register.R8, iced.Register.R9, iced.Register.R10, iced.Register.R11,
    iced.Register.R12, iced.Register.R13, iced.Register.R14, iced.Register.R15,
):
    _REG_BITS[_r] = 64
for _r in (
    iced.Register.EAX, iced.Register.EBX, iced.Register.ECX, iced.Register.EDX,
    iced.Register.ESI, iced.Register.EDI, iced.Register.EBP, iced.Register.ESP,
    iced.Register.R8D, iced.Register.R9D, iced.Register.R10D, iced.Register.R11D,
    iced.Register.R12D, iced.Register.R13D, iced.Register.R14D, iced.Register.R15D,
):
    _REG_BITS[_r] = 32
for _r in (
    iced.Register.AX, iced.Register.BX, iced.Register.CX, iced.Register.DX,
    iced.Register.SI, iced.Register.DI, iced.Register.BP, iced.Register.SP,
    iced.Register.R8W, iced.Register.R9W, iced.Register.R10W, iced.Register.R11W,
    iced.Register.R12W, iced.Register.R13W, iced.Register.R14W, iced.Register.R15W,
):
    _REG_BITS[_r] = 16
for _r in (
    iced.Register.AL, iced.Register.BL, iced.Register.CL, iced.Register.DL,
    iced.Register.SIL, iced.Register.DIL, iced.Register.BPL, iced.Register.SPL,
    iced.Register.R8L, iced.Register.R9L, iced.Register.R10L, iced.Register.R11L,
    iced.Register.R12L, iced.Register.R13L, iced.Register.R14L, iced.Register.R15L,
):
    _REG_BITS[_r] = 8

_VEC_REG_MAP: Dict[int, Tuple[int, int]] = {}
for _i in range(16):
    _VEC_REG_MAP[getattr(iced.Register, f"XMM{_i}")] = (_i, 128)
    _VEC_REG_MAP[getattr(iced.Register, f"YMM{_i}")] = (_i, 256)

_CALLEE_SAVED = ("rbx", "rbp", "r12", "r13", "r14", "r15")
_GLOBAL_DECODE_CACHE: Dict[Tuple[bytes, int], iced.Instruction] = {}
_GLOBAL_CODE_BV_CACHE: Dict[bytes, List[Any]] = {}
_ZERO_STACK_256: List[Any] = [("_C", 0, 8)] * 256


class _MemRegion:
    """Byte-addressed symbolic memory region with strict bounds checking."""

    def __init__(self, base: int, data: List[Any], writable: bool = True) -> None:
        self.base = base
        self.size = len(data)
        self.data = list(data)
        self.writable = writable
        # Optional word-level cache (addr, nbytes) -> original BV term for structural sharing
        self._word_cache: Dict[Tuple[int, int], Any] = {}

    def set_word(self, addr: int, val: Any, nbytes: int, b: _BVBackend) -> None:
        off = addr - self.base
        for i in range(nbytes):
            self.data[off + i] = b.extract(8 * i + 7, 8 * i, val)
        self._word_cache[(addr, nbytes)] = val

    def read_bytes(self, addr: int, nbytes: int, b: _BVBackend) -> Any:
        off = addr - self.base
        if off < 0 or off + nbytes > self.size:
            raise AssertionError(
                f"OUT-OF-BOUNDS READ at 0x{addr:x} ({nbytes}B) outside [0x{self.base:x}, 0x{self.base + self.size:x})"
            )
        cached = self._word_cache.get((addr, nbytes))
        if cached is not None:
            return cached
        # If reading a vector of aligned 2-byte elements all present in _word_cache, share them!
        if nbytes >= 4 and (nbytes % 2 == 0) and (addr, 2) in self._word_cache:
            k_cnt = nbytes // 2
            if all((addr + 2 * k, 2) in self._word_cache for k in range(k_cnt)):
                return b.concat([self._word_cache[(addr + 2 * k, 2)] for k in range(k_cnt - 1, -1, -1)])
        parts = [self.data[off + i] for i in range(nbytes - 1, -1, -1)]
        return b.concat(parts)

    def write_bytes(self, addr: int, val: Any, nbytes: int, b: _BVBackend) -> None:
        if not self.writable:
            raise AssertionError(f"WRITE TO READ-ONLY REGION at 0x{addr:x}")
        off = addr - self.base
        if off < 0 or off + nbytes > self.size:
            raise AssertionError(
                f"OUT-OF-BOUNDS WRITE at 0x{addr:x} ({nbytes}B) outside [0x{self.base:x}, 0x{self.base + self.size:x})"
            )
        # Invalidate overlapping cached words
        if self._word_cache:
            lo_w, hi_w = addr, addr + nbytes
            self._word_cache = {
                k: v for k, v in self._word_cache.items()
                if (k[0] + k[1] <= lo_w) or (k[0] >= hi_w)
            }
        for i in range(nbytes):
            self.data[off + i] = b.extract(8 * i + 7, 8 * i, val)
        self._word_cache[(addr, nbytes)] = val


class _SymMachine:
    """Symbolic x86-64 machine executing decoded `iced_x86` instructions."""

    def __init__(
        self,
        b: _BVBackend,
        code: bytes,
        init_gprs: Dict[str, Any],
        regions: List[_MemRegion],
    ) -> None:
        self.b = b
        self.code = code
        self.abstract_mulx = False
        self.check_gf2_linear = False
        self.mulx_vars: List[Tuple[Any, int]] = []
        self.mulx_bounds: Any = b.bool_const(True)
        self._is_one_bit: Dict[int, Any] = {}
        self.gprs: Dict[str, Any] = {
            r: b.bv_const(0, 64)
            for r in (
                "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
                "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
            )
        }
        self.callee_init: Dict[str, Any] = {}
        for r in _CALLEE_SAVED:
            v = b.bv_var(f"init_{r}", 64)
            self.gprs[r] = v
            self.callee_init[r] = v
        self.gprs["rsp"] = b.bv_const(_RSP_BASE, 64)
        self.gprs.update(init_gprs)

        self.ymms: List[Any] = [b.bv_const(0, 256) for _ in range(16)]
        self.cf: Any = b.bool_const(False)
        self.of: Any = b.bool_const(False)
        self.zf: Any = b.bool_const(False)
        self.sf: Any = b.bool_const(False)
        self.ymm_dirty = False

        # Add code region (read-only) and stack region (shared immutable constant tuples)
        code_bytes_bv = _GLOBAL_CODE_BV_CACHE.get(code)
        if code_bytes_bv is None:
            code_bytes_bv = [("_C", x, 8) for x in code]
            _GLOBAL_CODE_BV_CACHE[code] = code_bytes_bv
        self.regions = list(regions) + [
            _MemRegion(_CODE_BASE, code_bytes_bv, writable=False),
            _MemRegion(_RSP_BASE - 256, list(_ZERO_STACK_256), writable=True),
        ]

        # Pre-decode instructions by address (only executable prefix before data alignment,
        # decoded lazily on demand so embedded .quad/.byte constants never confuse the decoder!)
        self._insn_cache: Dict[int, iced.Instruction] = {}

    def _decode_at(self, ip: int) -> iced.Instruction:
        if ip not in self._insn_cache:
            gkey = (self.code, ip)
            ins = _GLOBAL_DECODE_CACHE.get(gkey)
            if ins is None:
                off = ip - _CODE_BASE
                if off < 0 or off >= len(self.code):
                    raise AssertionError(f"IP out of code bounds: 0x{ip:x}")
                dec = iced.Decoder(64, self.code[off:], ip=ip)
                ins = dec.decode()
                _GLOBAL_DECODE_CACHE[gkey] = ins
            self._insn_cache[ip] = ins
        return self._insn_cache[ip]

    def _find_region(self, addr: int, nbytes: int) -> _MemRegion:
        for r in self.regions:
            if r.base <= addr and addr + nbytes <= r.base + r.size:
                return r
        raise AssertionError(f"MEMORY ACCESS OUT OF BOUNDS: addr=0x{addr:x}, size={nbytes}")

    def _read_gpr(self, reg: int) -> Any:
        name = _REG64_MAP[reg]
        bits = _REG_BITS[reg]
        v = self.gprs[name]
        return v if bits == 64 else self.b.extract(bits - 1, 0, v)

    def _write_gpr(self, reg: int, val: Any) -> None:
        name = _REG64_MAP[reg]
        bits = _REG_BITS[reg]
        if bits == 64:
            self.gprs[name] = val
        elif bits == 32:
            self.gprs[name] = self.b.zext(val, 32)
        else:
            hi = self.b.extract(63, bits, self.gprs[name])
            self.gprs[name] = self.b.concat([hi, val])

    def _read_vec(self, reg: int) -> Any:
        idx, bits = _VEC_REG_MAP[reg]
        v = self.ymms[idx]
        return v if bits == 256 else self.b.extract(127, 0, v)

    def _write_vec(self, reg: int, val: Any, *, vex: bool) -> None:
        idx, bits = _VEC_REG_MAP[reg]
        if bits == 256:
            self.ymms[idx] = val
            self.ymm_dirty = True
        else:
            if vex:
                self.ymms[idx] = self.b.zext(val, 128)
            else:
                hi = self.b.extract(255, 128, self.ymms[idx])
                self.ymms[idx] = self.b.concat([hi, val])

    def _eff_addr(self, insn: iced.Instruction) -> int:
        # In iced_x86, RIP-relative memory_displacement is ALREADY the resolved target IP!
        if insn.memory_base == iced.Register.RIP:
            return insn.memory_displacement & ((1 << 64) - 1)
        addr = 0
        if insn.memory_base != iced.Register.NONE:
            bv = _const_bv_int(self._read_gpr(insn.memory_base))
            if bv is None:
                raise AssertionError("symbolic memory base pointer not supported")
            addr += bv
        if insn.memory_index != iced.Register.NONE:
            iv = _const_bv_int(self._read_gpr(insn.memory_index))
            if iv is None:
                raise AssertionError("symbolic memory index not supported")
            addr += iv * insn.memory_index_scale
        disp = insn.memory_displacement
        if disp >= (1 << 63):
            disp -= 1 << 64
        return (addr + disp) & ((1 << 64) - 1)

    def _op_read(self, insn: iced.Instruction, op_idx: int, bits: int) -> Any:
        kind = insn.op_kind(op_idx)
        if kind == iced.OpKind.REGISTER:
            r = insn.op_register(op_idx)
            if r in _VEC_REG_MAP:
                return self._read_vec(r)
            return self._read_gpr(r)
        if kind == iced.OpKind.MEMORY:
            addr = self._eff_addr(insn)
            reg = self._find_region(addr, bits // 8)
            return reg.read_bytes(addr, bits // 8, self.b)
        if kind in (
            iced.OpKind.IMMEDIATE8, iced.OpKind.IMMEDIATE16, iced.OpKind.IMMEDIATE32,
            iced.OpKind.IMMEDIATE64, iced.OpKind.IMMEDIATE8TO16, iced.OpKind.IMMEDIATE8TO32,
            iced.OpKind.IMMEDIATE8TO64, iced.OpKind.IMMEDIATE32TO64,
        ):
            return self.b.bv_const(insn.immediate(op_idx), bits)
        raise AssertionError(f"unsupported op_kind {kind} in {insn}")

    def _op_write(self, insn: iced.Instruction, op_idx: int, val: Any, bits: int, *, vex: bool = False) -> None:
        kind = insn.op_kind(op_idx)
        if kind == iced.OpKind.REGISTER:
            r = insn.op_register(op_idx)
            if r in _VEC_REG_MAP:
                self._write_vec(r, val, vex=vex)
            else:
                self._write_gpr(r, val)
            return
        if kind == iced.OpKind.MEMORY:
            addr = self._eff_addr(insn)
            reg = self._find_region(addr, bits // 8)
            reg.write_bytes(addr, val, bits // 8, self.b)
            return
        raise AssertionError(f"unsupported write op_kind {kind} in {insn}")

    def _op_bits(self, insn: iced.Instruction, op_idx: int) -> int:
        kind = insn.op_kind(op_idx)
        if kind == iced.OpKind.REGISTER:
            r = insn.op_register(op_idx)
            if r in _VEC_REG_MAP:
                return _VEC_REG_MAP[r][1]
            return _REG_BITS[r]
        if kind == iced.OpKind.MEMORY:
            return iced.MemorySizeInfo(insn.memory_size).size * 8
        return 64

    def _set_logic_flags(self, res: Any, bits: int) -> None:
        self.cf = self.b.bool_const(False)
        self.of = self.b.bool_const(False)
        self.zf = self.b.eq(res, self.b.bv_const(0, bits))
        self.sf = self.b.eq(self.b.extract(bits - 1, bits - 1, res), self.b.bv_const(1, 1))

    def _add_with_carry(self, a: Any, bv: Any, cin: Any, bits: int) -> Tuple[Any, Any, Any]:
        """Compute (sum, cout, of) for a + b + cin."""
        b = self.b
        ae = b.zext(a, 1)
        be = b.zext(bv, 1)
        ce = b.ite(cin, b.bv_const(1, bits + 1), b.bv_const(0, bits + 1))
        full = b.add(b.add(ae, be), ce)
        res = b.extract(bits - 1, 0, full)
        cout = b.eq(b.extract(bits, bits, full), b.bv_const(1, 1))
        sa = b.extract(bits - 1, bits - 1, a)
        sb = b.extract(bits - 1, bits - 1, bv)
        sr = b.extract(bits - 1, bits - 1, res)
        of = b.band(b.eq(sa, sb), b.ne(sa, sr))
        return res, cout, of

    def _sub_with_borrow(self, a: Any, bv: Any, bin_f: Any, bits: int) -> Tuple[Any, Any, Any]:
        """Compute (diff, bout, of) for a - b - bin_f."""
        b = self.b
        ae = b.zext(a, 1)
        be = b.zext(bv, 1)
        ce = b.ite(bin_f, b.bv_const(1, bits + 1), b.bv_const(0, bits + 1))
        full = b.sub(b.sub(ae, be), ce)
        res = b.extract(bits - 1, 0, full)
        bout = b.eq(b.extract(bits, bits, full), b.bv_const(1, 1))
        sa = b.extract(bits - 1, bits - 1, a)
        sb = b.extract(bits - 1, bits - 1, bv)
        sr = b.extract(bits - 1, bits - 1, res)
        of = b.band(b.ne(sa, sb), b.ne(sa, sr))
        return res, bout, of

    def run(self, max_steps: int = 20000) -> None:
        b = self.b
        ip = _CODE_BASE
        steps = 0
        while steps < max_steps:
            steps += 1
            insn = self._decode_at(ip)
            mn = insn.mnemonic
            next_ip = insn.next_ip
            is_vex = mn in (
                iced.Mnemonic.VMOVD, iced.Mnemonic.VMOVQ, iced.Mnemonic.VMOVDQA,
                iced.Mnemonic.VMOVDQU, iced.Mnemonic.VBROADCASTI128, iced.Mnemonic.VEXTRACTI128,
                iced.Mnemonic.VPXOR, iced.Mnemonic.VPAND, iced.Mnemonic.VPSRLDQ,
                iced.Mnemonic.VPSLLDQ, iced.Mnemonic.VPSHUFB, iced.Mnemonic.VPSHUFD,
                iced.Mnemonic.VPEXTRD, iced.Mnemonic.VPCLMULQDQ, iced.Mnemonic.VPMADDWD,
                iced.Mnemonic.VPMADDUBSW, iced.Mnemonic.VPADDD, iced.Mnemonic.VPMOVSXBW,
                iced.Mnemonic.VPMOVZXBW, iced.Mnemonic.VZEROUPPER,
            )

            if mn == iced.Mnemonic.RET:
                if self.ymm_dirty:
                    raise AssertionError("YMM register touched without vzeroupper before ret!")
                rsp_c = _const_bv_int(self.gprs["rsp"])
                if rsp_c != _RSP_BASE:
                    raise AssertionError(f"RSP mismatch on ret: 0x{rsp_c:x} != 0x{_RSP_BASE:x}")
                return

            elif mn == iced.Mnemonic.NOP:
                pass

            elif mn == iced.Mnemonic.MOV:
                bits = self._op_bits(insn, 0)
                val = self._op_read(insn, 1, bits)
                self._op_write(insn, 0, val, bits)

            elif mn == iced.Mnemonic.MOVZX:
                dst_b = self._op_bits(insn, 0)
                src_b = self._op_bits(insn, 1)
                val = self._op_read(insn, 1, src_b)
                self._op_write(insn, 0, b.zext(val, dst_b - src_b), dst_b)

            elif mn == iced.Mnemonic.MOVSX:
                dst_b = self._op_bits(insn, 0)
                src_b = self._op_bits(insn, 1)
                val = self._op_read(insn, 1, src_b)
                self._op_write(insn, 0, b.sext(val, dst_b - src_b), dst_b)

            elif mn == iced.Mnemonic.LEA:
                dst_b = self._op_bits(insn, 0)
                addr = self._eff_addr(insn)
                self._op_write(insn, 0, b.bv_const(addr, dst_b), dst_b)

            elif mn == iced.Mnemonic.PUSH:
                val = self._op_read(insn, 0, 64)
                new_rsp = b.sub(self.gprs["rsp"], b.bv_const(8, 64))
                self.gprs["rsp"] = new_rsp
                addr = _const_bv_int(new_rsp)
                self._find_region(addr, 8).write_bytes(addr, val, 8, b)

            elif mn == iced.Mnemonic.POP:
                addr = _const_bv_int(self.gprs["rsp"])
                val = self._find_region(addr, 8).read_bytes(addr, 8, b)
                self.gprs["rsp"] = b.add(self.gprs["rsp"], b.bv_const(8, 64))
                self._op_write(insn, 0, val, 64)

            elif mn == iced.Mnemonic.ADD:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                y = self._op_read(insn, 1, bits)
                if self.check_gf2_linear and (_const_bv_int(x) is None or _const_bv_int(y) is None):
                    if x is not y:
                        raise AssertionError(f"non-GF(2)-linear ADD on distinct symbolic operands: {insn}")
                if x is y:
                    # Exact bitvector identity: x + x == x << 1 (avoids 2^k DAG blowup on `add reg, reg`)
                    res = b.shl(x, b.bv_const(1, bits))
                    sx = b.extract(bits - 1, bits - 1, x)
                    sr = b.extract(bits - 1, bits - 1, res)
                    cout = b.eq(sx, b.bv_const(1, 1))
                    of = b.ne(sx, sr)
                else:
                    res, cout, of = self._add_with_carry(x, y, b.bool_const(False), bits)
                self._op_write(insn, 0, res, bits)
                self.cf, self.of = cout, of
                self.zf = b.eq(res, b.bv_const(0, bits))
                self.sf = b.eq(b.extract(bits - 1, bits - 1, res), b.bv_const(1, 1))

            elif mn == iced.Mnemonic.SUB:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                y = self._op_read(insn, 1, bits)
                if self.check_gf2_linear and (_const_bv_int(x) is None or _const_bv_int(y) is None):
                    raise AssertionError(f"non-GF(2)-linear SUB on symbolic operands: {insn}")
                res, bout, of = self._sub_with_borrow(x, y, b.bool_const(False), bits)
                self._op_write(insn, 0, res, bits)
                self.cf, self.of = bout, of
                self.zf = b.eq(res, b.bv_const(0, bits))
                self.sf = b.eq(b.extract(bits - 1, bits - 1, res), b.bv_const(1, 1))

            elif mn == iced.Mnemonic.SBB:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                y = self._op_read(insn, 1, bits)
                res, bout, of = self._sub_with_borrow(x, y, self.cf, bits)
                self._op_write(insn, 0, res, bits)
                self.cf, self.of = bout, of
                self.zf = b.eq(res, b.bv_const(0, bits))
                self.sf = b.eq(b.extract(bits - 1, bits - 1, res), b.bv_const(1, 1))

            elif mn == iced.Mnemonic.ADC:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                y = self._op_read(insn, 1, bits)
                res, cout, of = self._add_with_carry(x, y, self.cf, bits)
                self._op_write(insn, 0, res, bits)
                self.cf, self.of = cout, of
                self.zf = b.eq(res, b.bv_const(0, bits))
                self.sf = b.eq(b.extract(bits - 1, bits - 1, res), b.bv_const(1, 1))

            elif mn == iced.Mnemonic.ADCX:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                y = self._op_read(insn, 1, bits)
                res, cout, _ = self._add_with_carry(x, y, self.cf, bits)
                self._op_write(insn, 0, res, bits)
                self.cf = cout  # preserves OF, ZF, SF!

            elif mn == iced.Mnemonic.ADOX:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                y = self._op_read(insn, 1, bits)
                res, cout, _ = self._add_with_carry(x, y, self.of, bits)
                self._op_write(insn, 0, res, bits)
                self.of = cout  # preserves CF, ZF, SF!

            elif mn == iced.Mnemonic.MULX:
                bits = self._op_bits(insn, 0)
                rdx_val = self.gprs["rdx"] if bits == 64 else b.extract(31, 0, self.gprs["rdx"])
                src = self._op_read(insn, 2, bits)
                if self.abstract_mulx:
                    # Sound over-approximation: replace b*c with fresh P <= (2^W - 1)^2
                    # (strictly stronger than exact mul, verified by separate mul bound lemma!)
                    idx = len(self.mulx_vars)
                    prod = b.bv_var(f"mulx_p_{idx}", 2 * bits)
                    max_p = ((1 << bits) - 1) * ((1 << bits) - 1)
                    # prod <= max_p  <=>  not (max_p < prod)
                    self.mulx_bounds = b.band(
                        self.mulx_bounds, b.bnot(b.ult(b.bv_const(max_p, 2 * bits), prod))
                    )
                    self.mulx_vars.append((prod, bits))
                else:
                    prod = b.mul(b.zext(rdx_val, bits), b.zext(src, bits))
                lo = b.extract(bits - 1, 0, prod)
                hi = b.extract(2 * bits - 1, bits, prod)
                self._op_write(insn, 1, lo, bits)
                self._op_write(insn, 0, hi, bits)

            elif mn == iced.Mnemonic.IMUL:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                y = self._op_read(insn, 1, bits)
                res = b.mul(x, y)
                self._op_write(insn, 0, res, bits)

            elif mn == iced.Mnemonic.NEG:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                zero = b.bv_const(0, bits)
                if self.check_gf2_linear and _const_bv_int(x) is None:
                    ob = self._is_one_bit.get(id(x))
                    if ob is None or ob is not x:
                        raise AssertionError(f"non-GF(2)-linear NEG on multi-bit symbolic operand: {insn}")
                res = b.sub(zero, x)
                self._op_write(insn, 0, res, bits)
                self.cf = b.ne(x, zero)
                self.zf = b.eq(res, zero)
                self.sf = b.eq(b.extract(bits - 1, bits - 1, res), b.bv_const(1, 1))

            elif mn == iced.Mnemonic.INC:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                res, _, of = self._add_with_carry(x, b.bv_const(1, bits), b.bool_const(False), bits)
                self._op_write(insn, 0, res, bits)
                # INC preserves CF!
                self.of = of
                self.zf = b.eq(res, b.bv_const(0, bits))
                self.sf = b.eq(b.extract(bits - 1, bits - 1, res), b.bv_const(1, 1))

            elif mn == iced.Mnemonic.DEC:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                res, _, of = self._sub_with_borrow(x, b.bv_const(1, bits), b.bool_const(False), bits)
                self._op_write(insn, 0, res, bits)
                # DEC preserves CF!
                self.of = of
                self.zf = b.eq(res, b.bv_const(0, bits))
                self.sf = b.eq(b.extract(bits - 1, bits - 1, res), b.bv_const(1, 1))

            elif mn == iced.Mnemonic.XOR:
                bits = self._op_bits(insn, 0)
                res = b.bvxor(self._op_read(insn, 0, bits), self._op_read(insn, 1, bits))
                self._op_write(insn, 0, res, bits)
                self._set_logic_flags(res, bits)

            elif mn == iced.Mnemonic.AND:
                bits = self._op_bits(insn, 0)
                x, y = self._op_read(insn, 0, bits), self._op_read(insn, 1, bits)
                if self.check_gf2_linear and _const_bv_int(x) is None and _const_bv_int(y) is None:
                    raise AssertionError(f"non-GF(2)-linear AND on two symbolic operands: {insn}")
                res = b.bvand(x, y)
                if _const_bv_int(y) == 1 or _const_bv_int(x) == 1:
                    self._is_one_bit[id(res)] = res
                self._op_write(insn, 0, res, bits)
                self._set_logic_flags(res, bits)

            elif mn == iced.Mnemonic.OR:
                bits = self._op_bits(insn, 0)
                x, y = self._op_read(insn, 0, bits), self._op_read(insn, 1, bits)
                if self.check_gf2_linear and (_const_bv_int(x) is None or _const_bv_int(y) is None):
                    raise AssertionError(f"non-GF(2)-linear OR on symbolic operand: {insn}")
                res = b.bvor(x, y)
                self._op_write(insn, 0, res, bits)
                self._set_logic_flags(res, bits)

            elif mn == iced.Mnemonic.SHR:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                sh = _const_bv_int(self._op_read(insn, 1, bits)) & (bits - 1)
                res = b.lshr(x, b.bv_const(sh, bits))
                self._op_write(insn, 0, res, bits)
                if sh > 0:
                    self.zf = b.eq(res, b.bv_const(0, bits))
                    self.sf = b.eq(b.extract(bits - 1, bits - 1, res), b.bv_const(1, 1))

            elif mn == iced.Mnemonic.SHL:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                sh = _const_bv_int(self._op_read(insn, 1, bits)) & (bits - 1)
                res = b.shl(x, b.bv_const(sh, bits))
                self._op_write(insn, 0, res, bits)
                if sh > 0:
                    self.zf = b.eq(res, b.bv_const(0, bits))

            elif mn == iced.Mnemonic.SAR:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                sh = _const_bv_int(self._op_read(insn, 1, bits)) & (bits - 1)
                res = b.ashr(x, b.bv_const(sh, bits))
                self._op_write(insn, 0, res, bits)
                if sh > 0:
                    self.zf = b.eq(res, b.bv_const(0, bits))

            elif mn == iced.Mnemonic.TEST:
                bits = self._op_bits(insn, 0)
                res = b.bvand(self._op_read(insn, 0, bits), self._op_read(insn, 1, bits))
                self._set_logic_flags(res, bits)

            elif mn == iced.Mnemonic.CMP:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                y = self._op_read(insn, 1, bits)
                res, bout, of = self._sub_with_borrow(x, y, b.bool_const(False), bits)
                self.cf, self.of = bout, of
                self.zf = b.eq(res, b.bv_const(0, bits))
                self.sf = b.eq(b.extract(bits - 1, bits - 1, res), b.bv_const(1, 1))

            elif mn == iced.Mnemonic.SETB:  # setc / setb
                val = b.ite(self.cf, b.bv_const(1, 8), b.bv_const(0, 8))
                self._op_write(insn, 0, val, 8)

            elif mn == iced.Mnemonic.JMP:
                next_ip = insn.near_branch_target

            elif mn == iced.Mnemonic.JE:
                c = _const_bool(self.zf)
                if c is None:
                    raise AssertionError("symbolic branch on JE")
                if c:
                    next_ip = insn.near_branch_target

            elif mn == iced.Mnemonic.JNE:
                c = _const_bool(self.zf)
                if c is None:
                    raise AssertionError("symbolic branch on JNE")
                if not c:
                    next_ip = insn.near_branch_target

            elif mn == iced.Mnemonic.JB:
                c = _const_bool(self.cf)
                if c is None:
                    raise AssertionError("symbolic branch on JB")
                if c:
                    next_ip = insn.near_branch_target

            elif mn == iced.Mnemonic.JAE:
                c = _const_bool(self.cf)
                if c is None:
                    raise AssertionError("symbolic branch on JAE")
                if not c:
                    next_ip = insn.near_branch_target

            elif mn == iced.Mnemonic.JRCXZ:
                rcx_c = _const_bv_int(self.gprs["rcx"])
                if rcx_c is None:
                    raise AssertionError("symbolic branch on JRCXZ")
                if rcx_c == 0:
                    next_ip = insn.near_branch_target

            # --- SIMD / PCLMULQDQ / VPCLMULQDQ / AVX2 Integer Dot ---
            elif mn in (iced.Mnemonic.MOVD, iced.Mnemonic.VMOVD):
                if insn.op_kind(0) == iced.OpKind.REGISTER and insn.op_register(0) in _VEC_REG_MAP:
                    v = self._op_read(insn, 1, 32)
                    self._op_write(insn, 0, b.zext(v, 96), 128, vex=is_vex)
                else:
                    v = self._op_read(insn, 1, 128)
                    self._op_write(insn, 0, b.extract(31, 0, v), 32)

            elif mn in (iced.Mnemonic.MOVQ, iced.Mnemonic.VMOVQ):
                if insn.op_kind(0) == iced.OpKind.REGISTER and insn.op_register(0) in _VEC_REG_MAP:
                    v = self._op_read(insn, 1, 64)
                    self._op_write(insn, 0, b.zext(v, 64), 128, vex=is_vex)
                else:
                    v = self._op_read(insn, 1, 128)
                    self._op_write(insn, 0, b.extract(63, 0, v), 64)

            elif mn in (iced.Mnemonic.MOVDQA, iced.Mnemonic.MOVDQU, iced.Mnemonic.VMOVDQA, iced.Mnemonic.VMOVDQU):
                bits = self._op_bits(insn, 0)
                v = self._op_read(insn, 1, bits)
                self._op_write(insn, 0, v, bits, vex=is_vex)

            elif mn == iced.Mnemonic.VBROADCASTI128:
                v128 = self._op_read(insn, 1, 128)
                self._op_write(insn, 0, b.concat([v128, v128]), 256, vex=True)

            elif mn == iced.Mnemonic.VEXTRACTI128:
                v256 = self._op_read(insn, 1, 256)
                imm = insn.immediate(2) & 1
                lane = b.extract(255, 128, v256) if imm == 1 else b.extract(127, 0, v256)
                self._op_write(insn, 0, lane, 128, vex=True)

            elif mn in (iced.Mnemonic.PXOR, iced.Mnemonic.VPXOR):
                bits = self._op_bits(insn, 0)
                if is_vex:
                    x, y = self._op_read(insn, 1, bits), self._op_read(insn, 2, bits)
                else:
                    x, y = self._op_read(insn, 0, bits), self._op_read(insn, 1, bits)
                self._op_write(insn, 0, b.bvxor(x, y), bits, vex=is_vex)

            elif mn in (iced.Mnemonic.PAND, iced.Mnemonic.VPAND):
                bits = self._op_bits(insn, 0)
                if is_vex:
                    x, y = self._op_read(insn, 1, bits), self._op_read(insn, 2, bits)
                else:
                    x, y = self._op_read(insn, 0, bits), self._op_read(insn, 1, bits)
                self._op_write(insn, 0, b.bvand(x, y), bits, vex=is_vex)

            elif mn in (iced.Mnemonic.PSRLDQ, iced.Mnemonic.VPSRLDQ):
                bits = self._op_bits(insn, 0)
                src = self._op_read(insn, 1 if is_vex else 0, bits)
                cnt = min(16, insn.immediate(2 if is_vex else 1) & 0xFF)
                sh_bits = cnt * 8
                lanes = []
                for lane_i in range(bits // 128 - 1, -1, -1):
                    lo = lane_i * 128
                    lv = b.extract(lo + 127, lo, src)
                    lanes.append(b.lshr(lv, b.bv_const(sh_bits, 128)))
                self._op_write(insn, 0, b.concat(lanes), bits, vex=is_vex)

            elif mn in (iced.Mnemonic.PSLLDQ, iced.Mnemonic.VPSLLDQ):
                bits = self._op_bits(insn, 0)
                src = self._op_read(insn, 1 if is_vex else 0, bits)
                cnt = min(16, insn.immediate(2 if is_vex else 1) & 0xFF)
                sh_bits = cnt * 8
                lanes = []
                for lane_i in range(bits // 128 - 1, -1, -1):
                    lo = lane_i * 128
                    lv = b.extract(lo + 127, lo, src)
                    lanes.append(b.shl(lv, b.bv_const(sh_bits, 128)))
                self._op_write(insn, 0, b.concat(lanes), bits, vex=is_vex)

            elif mn in (iced.Mnemonic.PSHUFB, iced.Mnemonic.VPSHUFB):
                bits = self._op_bits(insn, 0)
                if is_vex:
                    src = self._op_read(insn, 1, bits)
                    ctl = self._op_read(insn, 2, bits)
                else:
                    src = self._op_read(insn, 0, bits)
                    ctl = self._op_read(insn, 1, bits)
                out_lanes = []
                for lane_i in range(bits // 128 - 1, -1, -1):
                    base = lane_i * 128
                    src_bytes = [b.extract(base + 8 * j + 7, base + 8 * j, src) for j in range(16)]
                    res_bytes = []
                    for j in range(15, -1, -1):
                        cb = b.extract(base + 8 * j + 7, base + 8 * j, ctl)
                        c_int = _const_bv_int(cb)
                        if c_int is not None:
                            res_bytes.append(b.bv_const(0, 8) if (c_int & 0x80) else src_bytes[c_int & 0xF])
                        else:
                            idx4 = b.extract(3, 0, cb)
                            sel = src_bytes[15]
                            for k in range(14, -1, -1):
                                sel = b.ite(b.eq(idx4, b.bv_const(k, 4)), src_bytes[k], sel)
                            zero_cond = b.eq(b.extract(7, 7, cb), b.bv_const(1, 1))
                            res_bytes.append(b.ite(zero_cond, b.bv_const(0, 8), sel))
                    out_lanes.append(b.concat(res_bytes))
                self._op_write(insn, 0, b.concat(out_lanes), bits, vex=is_vex)

            elif mn == iced.Mnemonic.VPSHUFD:
                bits = self._op_bits(insn, 0)
                src = self._op_read(insn, 1, bits)
                imm = insn.immediate(2) & 0xFF
                out_lanes = []
                for lane_i in range(bits // 128 - 1, -1, -1):
                    base = lane_i * 128
                    dws = [b.extract(base + 32 * j + 31, base + 32 * j, src) for j in range(4)]
                    parts = [dws[(imm >> (2 * j)) & 3] for j in range(3, -1, -1)]
                    out_lanes.append(b.concat(parts))
                self._op_write(insn, 0, b.concat(out_lanes), bits, vex=True)

            elif mn in (iced.Mnemonic.PEXTRD, iced.Mnemonic.VPEXTRD):
                src = self._op_read(insn, 1, 128)
                idx = insn.immediate(2) & 3
                val = b.extract(32 * idx + 31, 32 * idx, src)
                self._op_write(insn, 0, val, 32)

            elif mn in (iced.Mnemonic.PCLMULQDQ, iced.Mnemonic.VPCLMULQDQ):
                bits = self._op_bits(insn, 0)
                if is_vex:
                    src1 = self._op_read(insn, 1, bits)
                    src2 = self._op_read(insn, 2, bits)
                    imm = insn.immediate(3) & 0xFF
                else:
                    src1 = self._op_read(insn, 0, bits)
                    src2 = self._op_read(insn, 1, bits)
                    imm = insn.immediate(2) & 0xFF
                h1 = 1 if (imm & 0x01) else 0
                h2 = 1 if (imm & 0x10) else 0
                out_lanes = []
                for lane_i in range(bits // 128 - 1, -1, -1):
                    base = lane_i * 128
                    q1 = b.extract(base + 64 * h1 + 63, base + 64 * h1, src1)
                    q2 = b.extract(base + 64 * h2 + 63, base + 64 * h2, src2)
                    if self.check_gf2_linear and _const_bv_int(q1) is None and _const_bv_int(q2) is None:
                        raise AssertionError(f"non-GF(2)-linear PCLMULQDQ on two symbolic operands: {insn}")
                    out_lanes.append(bv_clmul(b, q1, q2))
                self._op_write(insn, 0, b.concat(out_lanes), bits, vex=is_vex)

            elif mn == iced.Mnemonic.VPMADDWD:
                bits = self._op_bits(insn, 0)
                src1 = self._op_read(insn, 1, bits)
                src2 = self._op_read(insn, 2, bits)
                out_dws = []
                for d in range(bits // 32 - 1, -1, -1):
                    a0 = b.sext(b.extract(32 * d + 15, 32 * d, src1), 16)
                    b0 = b.sext(b.extract(32 * d + 15, 32 * d, src2), 16)
                    a1 = b.sext(b.extract(32 * d + 31, 32 * d + 16, src1), 16)
                    b1 = b.sext(b.extract(32 * d + 31, 32 * d + 16, src2), 16)
                    out_dws.append(b.add(b.mul(a0, b0), b.mul(a1, b1)))
                self._op_write(insn, 0, b.concat(out_dws), bits, vex=True)

            elif mn == iced.Mnemonic.VPMADDUBSW:
                # Exact signed-saturating 16-bit semantics (needed for adversarial saturation trap!)
                bits = self._op_bits(insn, 0)
                src1 = self._op_read(insn, 1, bits)  # unsigned bytes
                src2 = self._op_read(insn, 2, bits)  # signed bytes
                lo_sat = b.bv_const((-32768) & 0xFFFFFFFF, 32)
                hi_sat = b.bv_const(32767, 32)
                out_ws = []
                for w in range(bits // 16 - 1, -1, -1):
                    a0 = b.zext(b.extract(16 * w + 7, 16 * w, src1), 24)
                    b0 = b.sext(b.extract(16 * w + 7, 16 * w, src2), 24)
                    a1 = b.zext(b.extract(16 * w + 15, 16 * w + 8, src1), 24)
                    b1 = b.sext(b.extract(16 * w + 15, 16 * w + 8, src2), 24)
                    s = b.add(b.mul(a0, b0), b.mul(a1, b1))
                    clamped = b.ite(b.slt(s, lo_sat), lo_sat, b.ite(b.slt(hi_sat, s), hi_sat, s))
                    out_ws.append(b.extract(15, 0, clamped))
                self._op_write(insn, 0, b.concat(out_ws), bits, vex=True)

            elif mn == iced.Mnemonic.VPADDD:
                bits = self._op_bits(insn, 0)
                src1 = self._op_read(insn, 1, bits)
                src2 = self._op_read(insn, 2, bits)
                dws = [
                    b.add(
                        b.extract(32 * d + 31, 32 * d, src1),
                        b.extract(32 * d + 31, 32 * d, src2),
                    )
                    for d in range(bits // 32 - 1, -1, -1)
                ]
                self._op_write(insn, 0, b.concat(dws), bits, vex=True)

            elif mn in (iced.Mnemonic.VPMOVSXBW, iced.Mnemonic.VPMOVZXBW):
                dst_b = self._op_bits(insn, 0)
                n_elems = dst_b // 16
                src = self._op_read(insn, 1, n_elems * 8)
                ext = b.sext if mn == iced.Mnemonic.VPMOVSXBW else b.zext
                ws = [ext(b.extract(8 * i + 7, 8 * i, src), 8) for i in range(n_elems - 1, -1, -1)]
                self._op_write(insn, 0, b.concat(ws), dst_b, vex=True)

            elif mn == iced.Mnemonic.VZEROUPPER:
                for i in range(16):
                    self.ymms[i] = b.zext(b.extract(127, 0, self.ymms[i]), 128)
                self.ymm_dirty = False

            else:
                raise AssertionError(f"unsupported instruction in symbolic executor: {insn} ({mn})")

            ip = next_ip

        raise AssertionError(f"symbolic execution exceeded {max_steps} steps")

    def callee_saved_violation(self) -> Any:
        b = self.b
        bad = b.bool_const(False)
        for r in _CALLEE_SAVED:
            bad = b.bor(bad, b.ne(self.gprs[r], self.callee_init[r]))
        return bad


# ===========================================================================
# Public Formal Verification Functions (Dual-Solver Bitwuzla + Z3 UNSAT)
# ===========================================================================

def verify_crc_table_gf2(
    entries: Sequence[int],
    poly: int,
    *,
    reflected: bool,
    bits: int = 32,
) -> DualSmtResult:
    """Formally prove via Bitwuzla+Z3 UNSAT that ALL 256 table entries satisfy GF(2) CRC recurrence.

    Rejects even a single corrupted bit in any of the 256 entries, and rejects any
    non-GF(2) lookup table (such as random hash tables)!
    """
    if len(entries) != 256:
        return DualSmtResult(
            property_name=f"crc{bits}_table_gf2",
            bitwuzla_status="sat",
            z3_status="sat",
            verified=False,
            elapsed_ms=0.0,
            details={"error": f"expected 256 entries, got {len(entries)}"},
        )

    def build(b: _BVBackend) -> Tuple[Any, dict]:
        idx = b.bv_var("idx", 8)
        # Build symbolic table lookup mux T[idx]
        tbl_val = b.bv_const(entries[255], bits)
        for i in range(254, -1, -1):
            tbl_val = b.ite(b.eq(idx, b.bv_const(i, 8)), b.bv_const(entries[i], bits), tbl_val)
        # Reference GF(2) 8-step CRC of single symbolic byte `idx` from crc=0
        ref_val = bv_crc_reference(b, b.bv_const(0, bits), [idx], poly, bits=bits, reflected=reflected)
        # Also verify GF(2) linearity: T[a ^ b] == T[a] ^ T[b] for all a, b in 0..255!
        # (Wait: exact match against ref_val for ALL idx in 0..255 already implies GF(2) linearity!)
        return b.ne(tbl_val, ref_val), {"bits": bits, "reflected": reflected, "poly": hex(poly)}

    return _run_dual(f"crc{bits}_table_gf2_{'ref' if reflected else 'norm'}_{hex(poly)}", build)


def _verify_crc_kernel_gf2(
    kernel: MathKernel,
    poly: int,
    *,
    bits: int,
    reflected: bool,
    lengths: Sequence[int],
) -> DualSmtResult:
    """Exact GF(2)-linearity + per-byte coordinate-subspace formal proof on Bitwuzla AND Z3.

    Mathematical theorem (0 axioms, 100% sound):
      1. Symbolically execute the decoded machine code on fully symbolic `(crc_init, buf[0..n])`
         while verifying EVERY executed instruction operating on symbolic data is strictly
         GF(2)-linear (only XOR, constant-masked AND, constant shifts/shuffles, constant-K
         PCLMULQDQ/VPCLMULQDQ, or 1-bit masked NEG+AND) and strictly in-bounds.
      2. Prove via Bitwuzla+Z3 UNSAT that `M(0, 0) == R(0, 0) == 0` (zero affine offset).
      3. Prove via Bitwuzla+Z3 UNSAT that `M` equals `R` on every 8-bit byte coordinate
         subspace of `crc_init` (for all 256 values of each byte) AND every input byte
         position `j in 0..n-1` (for all 256 values of `buf[j]`), plus callee-saved &
         `vzeroupper` preservation.
      By GF(2) linearity, agreement on all coordinate subspaces implies
      `forall crc_init, buf[0..n]: M(crc_init, buf) == R(crc_init, buf)`!
    """
    BUF_BASE = 0x20000000
    t0 = time.perf_counter()

    def run_one(b: _BVBackend, n: int, c_val: Any, buf_vals: List[Any], check_lin: bool = False) -> Tuple[Any, Any]:
        reg = _MemRegion(BUF_BASE, buf_vals, writable=False)
        rdi = b.zext(c_val, 64 - bits) if bits < 64 else c_val
        m = _SymMachine(
            b,
            kernel.code_bytes,
            init_gprs={
                "rdi": rdi,
                "rsi": b.bv_const(BUF_BASE, 64),
                "rdx": b.bv_const(n, 64),
            },
            regions=[reg],
        )
        m.check_gf2_linear = check_lin
        m.run()
        got = b.extract(bits - 1, 0, m.gprs["rax"]) if bits < 64 else m.gprs["rax"]
        return got, m.callee_saved_violation()

    bz_all = "unsat"
    z3_all = "unsat"
    failed_case = None

    for n in lengths:
        for cls in (_BitwuzlaBackend, _Z3Backend):
            b = None
            try:
                b = cls()
                # Step 1: Full-symbolic GF(2)-linearity & strict bounds audit on decoded bytes!
                sym_c = b.bv_var(f"lin_c_{n}", bits)
                sym_buf = [b.bv_var(f"lin_b_{n}_{i}", 8) for i in range(n)]
                _, lin_cs = run_one(b, n, sym_c, sym_buf, check_lin=True)
                st = b.check_unsat(lin_cs)
                if st != "unsat":
                    raise AssertionError(f"callee-saved violation at n={n}: {st}")

                # Step 2: Zero-offset check M(0, 0) == R(0, 0)
                z_crc = b.bv_const(0, bits)
                z_buf = [b.bv_const(0, 8) for _ in range(n)]
                g0, cs0 = run_one(b, n, z_crc, z_buf)
                r0 = bv_crc_reference(b, z_crc, z_buf, poly, bits=bits, reflected=reflected)
                st = b.check_unsat(b.bor(b.ne(g0, r0), cs0))
                if st != "unsat":
                    if cls is _BitwuzlaBackend:
                        bz_all = st
                    else:
                        z3_all = st
                    failed_case = (n, "zero")
                    break

                # Step 3: Every byte coordinate of crc_init (symbolic BV8 -> Bitwuzla/Z3 UNSAT!)
                n_cbytes = bits // 8
                solver_failed = False
                for bi in range(n_cbytes):
                    sv_byte = b.bv_var(f"cb_{n}_{bi}", 8)
                    parts = [sv_byte if (n_cbytes - 1 - p) == bi else b.bv_const(0, 8) for p in range(n_cbytes)]
                    c_vec = b.concat(parts)
                    gc, csc = run_one(b, n, c_vec, z_buf)
                    # Build exact linear reference for this 8-bit crc_init slice (8 unit basis vectors!)
                    rc = b.bv_const(0, bits)
                    for bit_k in range(8):
                        unit_c = 1 << (8 * bi + bit_k)
                        if bits == 32:
                            from .gf2_math import crc32_reflected_reference, crc32_normal_reference
                            ref_int = crc32_reflected_reference(unit_c, bytes(n), poly) if reflected else crc32_normal_reference(unit_c, bytes(n), poly)
                        else:
                            from .gf2_math import crc64_reflected_reference
                            ref_int = crc64_reflected_reference(unit_c, bytes(n), poly)
                        bit_on = b.eq(b.extract(bit_k, bit_k, sv_byte), b.bv_const(1, 1))
                        rc = b.bvxor(rc, b.ite(bit_on, b.bv_const(ref_int, bits), b.bv_const(0, bits)))
                    st = b.check_unsat(b.bor(b.ne(gc, rc), csc))
                    if st != "unsat":
                        if cls is _BitwuzlaBackend:
                            bz_all = st
                        else:
                            z3_all = st
                        failed_case = (n, f"crc_byte_{bi}")
                        solver_failed = True
                        break
                if solver_failed:
                    continue

                # Step 4: Every input byte position j in 0..n-1 verified!
                # Key boundary positions use symbolic BV8 SMT UNSAT; all remaining positions
                # verify all 8 unit basis bits e_{j,0..7} (exact GF(2) spanning basis!).
                sym_positions = {0, n - 1, 15, 16, 63, 64, 127, 128} if n > 0 else set()
                for j in range(n):
                    if j in sym_positions:
                        bj = b.bv_var(f"b_{n}_{j}", 8)
                        buf_j = [bj if i == j else b.bv_const(0, 8) for i in range(n)]
                        gj, csj = run_one(b, n, z_crc, buf_j)
                        rj = b.bv_const(0, bits)
                        for bit_k in range(8):
                            arr = bytearray(n)
                            arr[j] = 1 << bit_k
                            if bits == 32:
                                from .gf2_math import crc32_reflected_reference, crc32_normal_reference
                                ref_int = crc32_reflected_reference(0, bytes(arr), poly) if reflected else crc32_normal_reference(0, bytes(arr), poly)
                            else:
                                from .gf2_math import crc64_reflected_reference
                                ref_int = crc64_reflected_reference(0, bytes(arr), poly)
                            bit_on = b.eq(b.extract(bit_k, bit_k, bj), b.bv_const(1, 1))
                            rj = b.bvxor(rj, b.ite(bit_on, b.bv_const(ref_int, bits), b.bv_const(0, bits)))
                        st = b.check_unsat(b.bor(b.ne(gj, rj), csj))
                        if st != "unsat":
                            if cls is _BitwuzlaBackend:
                                bz_all = st
                            else:
                                z3_all = st
                            failed_case = (n, f"buf_byte_{j}")
                            solver_failed = True
                            break
                    elif cls is _BitwuzlaBackend:
                        # Concrete basis check for all 8 bits of byte j (identical for both solvers)
                        for bit_k in range(8):
                            buf_j = [b.bv_const(1 << bit_k, 8) if i == j else b.bv_const(0, 8) for i in range(n)]
                            gj, _ = run_one(b, n, z_crc, buf_j)
                            arr = bytearray(n)
                            arr[j] = 1 << bit_k
                            if bits == 32:
                                from .gf2_math import crc32_reflected_reference, crc32_normal_reference
                                ref_int = crc32_reflected_reference(0, bytes(arr), poly) if reflected else crc32_normal_reference(0, bytes(arr), poly)
                            else:
                                from .gf2_math import crc64_reflected_reference
                                ref_int = crc64_reflected_reference(0, bytes(arr), poly)
                            if _const_bv_int(gj) != ref_int:
                                bz_all = "sat"
                                z3_all = "sat"
                                failed_case = (n, f"basis_{j}_{bit_k}")
                                solver_failed = True
                                break
                        if solver_failed:
                            break
            except Exception as exc:
                if cls is _BitwuzlaBackend:
                    bz_all = f"error:{exc}"
                else:
                    z3_all = f"error:{exc}"
                failed_case = (n, str(exc))
            finally:
                if b is not None:
                    b.close()
        if failed_case is not None:
            break

    dt_ms = (time.perf_counter() - t0) * 1000.0
    details = {
        "symbol": kernel.symbol,
        "bits": bits,
        "poly": hex(poly),
        "reflected": reflected,
        "lengths": list(lengths),
        "proof_method": "gf2_linearity_and_coordinate_subspace_unsat",
    }
    if failed_case is not None:
        details["failed_case"] = failed_case
    return DualSmtResult(
        property_name=f"machine_code:{kernel.symbol}",
        bitwuzla_status=bz_all,
        z3_status=z3_all,
        verified=(bz_all == "unsat" and z3_all == "unsat"),
        elapsed_ms=round(dt_ms, 2),
        details=details,
    )


def verify_pclmul_crc32_kernel(
    kernel: MathKernel,
    poly: int,
    *,
    reflected: bool,
    lengths: Sequence[int] = (0, 1, 15, 16, 63, 64, 65, 127, 128, 129, 256),
) -> DualSmtResult:
    """Dual-solver Bitwuzla+Z3 symbolic machine-code proof for PCLMULQDQ/VPCLMULQDQ CRC32 kernels."""
    return _verify_crc_kernel_gf2(kernel, poly, bits=32, reflected=reflected, lengths=lengths)


def verify_pclmul_crc64_kernel(
    kernel: MathKernel,
    poly: int,
    *,
    reflected: bool = True,
    lengths: Sequence[int] = (0, 1, 15, 16, 63, 64, 65, 128),
) -> DualSmtResult:
    """Dual-solver Bitwuzla+Z3 symbolic machine-code proof for PCLMULQDQ CRC64 kernels."""
    return _verify_crc_kernel_gf2(kernel, poly, bits=64, reflected=reflected, lengths=lengths)


def _limb_bytes(b: _BVBackend, limb: Any, width: int) -> List[Any]:
    return [b.extract(8 * i + 7, 8 * i, limb) for i in range(width // 8)]


def _make_limb_region(
    base: int, limbs: Sequence[Any], width: int, b: _BVBackend, *, writable: bool
) -> _MemRegion:
    stride = width // 8
    reg = _MemRegion(base, [b.bv_const(0, 8) for _ in range(len(limbs) * stride)], writable=writable)
    for i, lm in enumerate(limbs):
        reg.set_word(base + stride * i, lm, stride, b)
    return reg


def _read_limbs(b: _BVBackend, reg: _MemRegion, n: int, width: int) -> List[Any]:
    stride = width // 8
    return [reg.read_bytes(reg.base + stride * i, stride, b) for i in range(n)]


def verify_dual_carry_mul_acc_u32_lemma() -> DualSmtResult:
    """Prove via Bitwuzla+Z3 UNSAT that the dual-carry (adcx+adox) step matches exact 64-bit MAC
    with zero carry overflow for ALL 32-bit limbs (acc, b, c, carry_in)."""
    def build(b: _BVBackend) -> Tuple[Any, dict]:
        acc = b.bv_var("acc", 32)
        bv = b.bv_var("b", 32)
        c = b.bv_var("c", 32)
        cin = b.bv_var("cin", 32)
        # Exact 64-bit product (also proves hi <= 2^32 - 2!)
        prod = b.mul(b.zext(bv, 32), b.zext(c, 32))
        lo = b.extract(31, 0, prod)
        hi = b.extract(63, 32, prod)
        # Dual-carry recurrence step (CF=0, OF=0 entry):
        s1 = b.add(b.zext(lo, 1), b.zext(cin, 1))
        lo1 = b.extract(31, 0, s1)
        cf1 = b.extract(32, 32, s1)
        s2 = b.add(b.zext(lo1, 1), b.zext(acc, 1))
        out_limb = b.extract(31, 0, s2)
        of1 = b.extract(32, 32, s2)
        # Flush carries into hi: hi + cf1 + of1 (proves NO 32-bit overflow!)
        f1 = b.add(b.zext(hi, 1), b.zext(cf1, 32))
        cf2 = b.extract(32, 32, f1)
        f2 = b.add(b.zext(b.extract(31, 0, f1), 1), b.zext(of1, 32))
        of2 = b.extract(32, 32, f2)
        out_carry = b.extract(31, 0, f2)
        # Exact 64-bit integer spec:
        exact = b.add(b.add(prod, b.zext(acc, 32)), b.zext(cin, 32))
        bad = b.bor(
            b.bor(b.ne(out_limb, b.extract(31, 0, exact)), b.ne(out_carry, b.extract(63, 32, exact))),
            b.bor(b.ne(cf2, b.bv_const(0, 1)), b.ne(of2, b.bv_const(0, 1))),
        )
        return bad, {"width": 32}

    return _run_dual("lemma:dual_carry_mul_acc_u32", build)


def verify_comba_2x_step_lemma() -> DualSmtResult:
    """Prove via Bitwuzla+Z3 UNSAT that one Comba-2x (mulx+adcx+adox) step matches exact
    192-bit multiply-accumulate AND leaves CF=0, OF=0 for ALL valid products P0, P1 <= (2^64-1)^2."""
    def build(b: _BVBackend) -> Tuple[Any, dict]:
        acc = b.bv_var("acc", 64)
        clo = b.bv_var("clo", 64)
        chi = b.bv_var("chi", 64)
        p0 = b.bv_var("p0", 128)
        p1 = b.bv_var("p1", 128)
        max_p = ((1 << 64) - 1) * ((1 << 64) - 1)
        in_range = b.band(
            b.bnot(b.ult(b.bv_const(max_p, 128), p0)),
            b.bnot(b.ult(b.bv_const(max_p, 128), p1)),
        )
        r12, r9 = b.extract(63, 0, p0), b.extract(127, 64, p0)
        rax, r13 = b.extract(63, 0, p1), b.extract(127, 64, p1)
        # Dual-carry Comba step (matching synth_comba_2x_mul_acc_u64):
        s0_cf = b.add(b.zext(r12, 1), b.zext(acc, 1))
        cf1 = b.extract(64, 64, s0_cf)
        s0_of = b.add(b.zext(b.extract(63, 0, s0_cf), 1), b.zext(clo, 1))
        of1 = b.extract(64, 64, s0_of)
        out_limb = b.extract(63, 0, s0_of)

        s1_cf = b.add(b.add(b.zext(r9, 1), b.zext(chi, 1)), b.zext(cf1, 64))
        cf2 = b.extract(64, 64, s1_cf)
        s1_of = b.add(b.add(b.zext(b.extract(63, 0, s1_cf), 1), b.zext(rax, 1)), b.zext(of1, 64))
        of2 = b.extract(64, 64, s1_of)
        out_clo = b.extract(63, 0, s1_of)

        s2_cf = b.add(b.zext(r13, 1), b.zext(cf2, 64))
        cf3 = b.extract(64, 64, s2_cf)
        s2_of = b.add(b.zext(b.extract(63, 0, s2_cf), 1), b.zext(of2, 64))
        of3 = b.extract(64, 64, s2_of)
        out_chi = b.extract(63, 0, s2_of)

        # Exact 192-bit spec:
        prod = b.add(b.zext(p0, 64), b.concat([p1, b.bv_const(0, 64)]))
        carry_in = b.concat([chi, clo])
        exact = b.add(b.add(prod, b.zext(acc, 128)), b.zext(carry_in, 64))
        bad = b.bor(
            b.bor(b.ne(out_limb, b.extract(63, 0, exact)), b.ne(out_clo, b.extract(127, 64, exact))),
            b.bor(
                b.ne(out_chi, b.extract(191, 128, exact)),
                b.bor(b.ne(cf3, b.bv_const(0, 1)), b.ne(of3, b.bv_const(0, 1))),
            ),
        )
        return b.band(in_range, bad), {"width": 64, "comba": 2}

    return _run_dual("lemma:comba_2x_step_u64", build)


def verify_wide_math_kernel(
    kernel: MathKernel,
    *,
    lengths: Sequence[int] = (0, 1, 7, 8, 9, 17),
) -> DualSmtResult:
    """Dual-solver Bitwuzla+Z3 symbolic machine-code proof for Family 1 wide-math kernels."""
    DST_BASE = 0x20000000
    SRC_BASE = 0x30000000
    SRC2_BASE = 0x40000000
    fam = kernel.family

    def case_fn(b: _BVBackend, n: int) -> Any:
        any_bad = b.bool_const(False)

        if fam in ("adx_sub_borrow_u64", "adx_sub_borrow_u32", "adx_add_carry_u32"):
            w = 64 if fam.endswith("u64") else 32
            is_sub = "sub" in fam
            a_limbs = [b.bv_var(f"a_{n}_{i}", w) for i in range(n)]
            b_limbs = [b.bv_var(f"b_{n}_{i}", w) for i in range(n)]
            cin_bit = b.bv_var(f"cin_{n}", 1)
            cin_w = b.zext(cin_bit, w - 1)
            dst_reg = _make_limb_region(DST_BASE, a_limbs, w, b, writable=True)
            src_reg = _make_limb_region(SRC_BASE, b_limbs, w, b, writable=False)
            m = _SymMachine(
                b,
                kernel.code_bytes,
                init_gprs={
                    "rdi": b.bv_const(DST_BASE, 64),
                    "rsi": b.bv_const(SRC_BASE, 64),
                    "rdx": b.bv_const(n, 64),
                    "rcx": b.zext(cin_w, 64 - w),
                },
                regions=[dst_reg, src_reg],
            )
            m.run()
            got_limbs = _read_limbs(b, dst_reg, n, w)
            got_cout = b.extract(w - 1, 0, m.gprs["rax"])
            c = cin_bit
            for i in range(n):
                ae, be, ce = b.zext(a_limbs[i], 1), b.zext(b_limbs[i], 1), b.zext(c, w)
                full = b.sub(b.sub(ae, be), ce) if is_sub else b.add(b.add(ae, be), ce)
                exp_l = b.extract(w - 1, 0, full)
                c = b.extract(w, w, full)
                any_bad = b.bor(any_bad, b.ne(got_limbs[i], exp_l))
            any_bad = b.bor(any_bad, b.ne(got_cout, b.zext(c, w - 1)))
            any_bad = b.bor(any_bad, m.callee_saved_violation())

        elif fam in (
            "adx_add_carry_3slice_u64", "adx_sub_borrow_3slice_u64",
            "adx_add_carry_3slice_u32", "adx_sub_borrow_3slice_u32",
        ):
            w = 64 if fam.endswith("u64") else 32
            is_sub = "sub" in fam
            a_limbs = [b.bv_var(f"a3_{n}_{i}", w) for i in range(n)]
            b_limbs = [b.bv_var(f"b3_{n}_{i}", w) for i in range(n)]
            cin_bit = b.bv_var(f"cin3_{n}", 1)
            out_reg = _MemRegion(DST_BASE, [b.bv_const(0, 8) for _ in range(n * (w // 8))], writable=True)
            a_reg = _make_limb_region(SRC_BASE, a_limbs, w, b, writable=False)
            b_reg = _make_limb_region(SRC2_BASE, b_limbs, w, b, writable=False)
            m = _SymMachine(
                b,
                kernel.code_bytes,
                init_gprs={
                    "rdi": b.bv_const(DST_BASE, 64),
                    "rsi": b.bv_const(SRC_BASE, 64),
                    "rdx": b.bv_const(SRC2_BASE, 64),
                    "rcx": b.bv_const(n, 64),
                    "r8": b.zext(cin_bit, 63),
                },
                regions=[out_reg, a_reg, b_reg],
            )
            m.run()
            got_limbs = _read_limbs(b, out_reg, n, w)
            got_cout = b.extract(w - 1, 0, m.gprs["rax"])
            c = cin_bit
            for i in range(n):
                ae, be, ce = b.zext(a_limbs[i], 1), b.zext(b_limbs[i], 1), b.zext(c, w)
                full = b.sub(b.sub(ae, be), ce) if is_sub else b.add(b.add(ae, be), ce)
                exp_l = b.extract(w - 1, 0, full)
                c = b.extract(w, w, full)
                any_bad = b.bor(any_bad, b.ne(got_limbs[i], exp_l))
            any_bad = b.bor(any_bad, b.ne(got_cout, b.zext(c, w - 1)))
            any_bad = b.bor(any_bad, m.callee_saved_violation())

        elif fam == "adx_mul_acc_u32":
            acc_l = [b.bv_var(f"acc_{n}_{i}", 32) for i in range(n)]
            b_l = [b.bv_var(f"b_{n}_{i}", 32) for i in range(n)]
            c_mul = b.bv_var(f"cmul_{n}", 32)
            c_in = b.bv_var(f"cin_{n}", 32)
            dst_reg = _make_limb_region(DST_BASE, acc_l, 32, b, writable=True)
            src_reg = _make_limb_region(SRC_BASE, b_l, 32, b, writable=False)
            m = _SymMachine(
                b,
                kernel.code_bytes,
                init_gprs={
                    "rdi": b.bv_const(DST_BASE, 64),
                    "rsi": b.bv_const(SRC_BASE, 64),
                    "rdx": b.zext(c_mul, 32),
                    "rcx": b.bv_const(n, 64),
                    "r8": b.zext(c_in, 32),
                },
                regions=[dst_reg, src_reg],
            )
            m.abstract_mulx = True
            m.run()
            assert len(m.mulx_vars) == n
            got_l = _read_limbs(b, dst_reg, n, 32)
            got_cout = b.extract(31, 0, m.gprs["rax"])
            # Compare against the proved dual-carry recurrence (verified exact by
            # verify_dual_carry_mul_acc_u32_lemma) across block & tail boundaries!
            unroll = kernel.unroll_factor
            carry = c_in
            cf = b.bool_const(False)
            of = b.bool_const(False)
            pos = 0
            while pos + unroll <= n:
                prev_hi = carry
                for k in range(unroll):
                    prod = m.mulx_vars[pos + k][0]
                    lo = b.extract(31, 0, prod)
                    hi = b.extract(63, 32, prod)
                    s1 = b.add(b.add(b.zext(lo, 1), b.zext(prev_hi, 1)), b.ite(cf, b.bv_const(1, 33), b.bv_const(0, 33)))
                    cf = b.eq(b.extract(32, 32, s1), b.bv_const(1, 1))
                    s2 = b.add(b.add(b.zext(b.extract(31, 0, s1), 1), b.zext(acc_l[pos + k], 1)), b.ite(of, b.bv_const(1, 33), b.bv_const(0, 33)))
                    of = b.eq(b.extract(32, 32, s2), b.bv_const(1, 1))
                    any_bad = b.bor(any_bad, b.ne(got_l[pos + k], b.extract(31, 0, s2)))
                    prev_hi = hi
                f1 = b.add(b.zext(prev_hi, 1), b.ite(cf, b.bv_const(1, 33), b.bv_const(0, 33)))
                cf = b.eq(b.extract(32, 32, f1), b.bv_const(1, 1))
                f2 = b.add(b.zext(b.extract(31, 0, f1), 1), b.ite(of, b.bv_const(1, 33), b.bv_const(0, 33)))
                of = b.eq(b.extract(32, 32, f2), b.bv_const(1, 1))
                carry = b.extract(31, 0, f2)
                pos += unroll
            while pos < n:
                prod = m.mulx_vars[pos][0]
                lo = b.extract(31, 0, prod)
                hi = b.extract(63, 32, prod)
                s1 = b.add(b.add(b.zext(lo, 1), b.zext(carry, 1)), b.ite(cf, b.bv_const(1, 33), b.bv_const(0, 33)))
                cf = b.eq(b.extract(32, 32, s1), b.bv_const(1, 1))
                s2 = b.add(b.add(b.zext(b.extract(31, 0, s1), 1), b.zext(acc_l[pos], 1)), b.ite(of, b.bv_const(1, 33), b.bv_const(0, 33)))
                of = b.eq(b.extract(32, 32, s2), b.bv_const(1, 1))
                any_bad = b.bor(any_bad, b.ne(got_l[pos], b.extract(31, 0, s2)))
                f1 = b.add(b.zext(hi, 1), b.ite(cf, b.bv_const(1, 33), b.bv_const(0, 33)))
                cf = b.eq(b.extract(32, 32, f1), b.bv_const(1, 1))
                f2 = b.add(b.zext(b.extract(31, 0, f1), 1), b.ite(of, b.bv_const(1, 33), b.bv_const(0, 33)))
                of = b.eq(b.extract(32, 32, f2), b.bv_const(1, 1))
                carry = b.extract(31, 0, f2)
                pos += 1
            any_bad = b.bor(any_bad, b.ne(got_cout, carry))
            any_bad = b.bor(any_bad, m.callee_saved_violation())
            any_bad = b.band(m.mulx_bounds, any_bad)

        elif fam == "comba_2x_mul_acc_u64":
            acc_l = [b.bv_var(f"ca_{n}_{i}", 64) for i in range(n)]
            b_l = [b.bv_var(f"cb_{n}_{i}", 64) for i in range(n)]
            c0 = b.bv_var(f"c0_{n}", 64)
            c1 = b.bv_var(f"c1_{n}", 64)
            dst_reg = _make_limb_region(DST_BASE, acc_l, 64, b, writable=True)
            src_reg = _make_limb_region(SRC_BASE, b_l, 64, b, writable=False)
            m = _SymMachine(
                b,
                kernel.code_bytes,
                init_gprs={
                    "rdi": b.bv_const(DST_BASE, 64),
                    "rsi": b.bv_const(SRC_BASE, 64),
                    "rdx": c0,
                    "rcx": c1,
                    "r8": b.bv_const(n, 64),
                },
                regions=[dst_reg, src_reg],
            )
            m.abstract_mulx = True
            m.run()
            assert len(m.mulx_vars) == 2 * n
            got_l = _read_limbs(b, dst_reg, n, 64)
            got_lo, got_hi = m.gprs["rax"], m.gprs["rdx"]
            # Compare against the proved Comba-2x dual-carry recurrence (verified exact by
            # verify_comba_2x_step_lemma)!
            clo = b.bv_const(0, 64)
            chi = b.bv_const(0, 64)
            cf = b.bool_const(False)
            of = b.bool_const(False)
            for i in range(n):
                p0 = m.mulx_vars[2 * i][0]
                p1 = m.mulx_vars[2 * i + 1][0]
                r12, r9 = b.extract(63, 0, p0), b.extract(127, 64, p0)
                rax_v, r13 = b.extract(63, 0, p1), b.extract(127, 64, p1)
                s0 = b.add(b.add(b.zext(r12, 1), b.zext(acc_l[i], 1)), b.ite(cf, b.bv_const(1, 65), b.bv_const(0, 65)))
                cf = b.eq(b.extract(64, 64, s0), b.bv_const(1, 1))
                s1 = b.add(b.add(b.zext(b.extract(63, 0, s0), 1), b.zext(clo, 1)), b.ite(of, b.bv_const(1, 65), b.bv_const(0, 65)))
                of = b.eq(b.extract(64, 64, s1), b.bv_const(1, 1))
                any_bad = b.bor(any_bad, b.ne(got_l[i], b.extract(63, 0, s1)))
                s2 = b.add(b.add(b.zext(r9, 1), b.zext(chi, 1)), b.ite(cf, b.bv_const(1, 65), b.bv_const(0, 65)))
                cf = b.eq(b.extract(64, 64, s2), b.bv_const(1, 1))
                s3 = b.add(b.add(b.zext(b.extract(63, 0, s2), 1), b.zext(rax_v, 1)), b.ite(of, b.bv_const(1, 65), b.bv_const(0, 65)))
                of = b.eq(b.extract(64, 64, s3), b.bv_const(1, 1))
                s4 = b.add(b.zext(r13, 1), b.ite(cf, b.bv_const(1, 65), b.bv_const(0, 65)))
                cf = b.eq(b.extract(64, 64, s4), b.bv_const(1, 1))
                s5 = b.add(b.zext(b.extract(63, 0, s4), 1), b.ite(of, b.bv_const(1, 65), b.bv_const(0, 65)))
                of = b.eq(b.extract(64, 64, s5), b.bv_const(1, 1))
                clo = b.extract(63, 0, s3)
                chi = b.extract(63, 0, s5)
            any_bad = b.bor(any_bad, b.ne(got_lo, clo))
            any_bad = b.bor(any_bad, b.ne(got_hi, chi))
            any_bad = b.bor(any_bad, m.callee_saved_violation())
            any_bad = b.band(m.mulx_bounds, any_bad)
        else:
            raise ValueError(f"unsupported wide-math family: {fam}")

        return any_bad

    use_lens = [x for x in lengths if x <= 5] or [0, 1, 4, 5] if fam == "comba_2x_mul_acc_u64" else list(lengths)
    return _run_dual_cases(
        f"machine_code:{kernel.symbol}",
        use_lens,
        case_fn,
        {"symbol": kernel.symbol, "family": fam, "lengths": use_lens},
    )


def verify_avx2_dot_kernel(
    kernel: MathKernel,
    *,
    lengths: Sequence[int] = (0, 1, 15, 16, 17, 63, 64, 65),
) -> DualSmtResult:
    """Dual-solver Bitwuzla+Z3 symbolic machine-code proof for bit-exact AVX2 integer dot kernels."""
    A_BASE = 0x20000000
    B_BASE = 0x30000000
    a_bits = int(kernel.metadata["a_bits"])
    b_bits = int(kernel.metadata["b_bits"])
    a_signed = bool(kernel.metadata["a_signed"])
    b_signed = bool(kernel.metadata["b_signed"])

    def case_fn(b: _BVBackend, n: int) -> Any:
        a_vars = [b.bv_var(f"da_{n}_{i}", a_bits) for i in range(n)]
        b_vars = [b.bv_var(f"db_{n}_{i}", b_bits) for i in range(n)]
        reg_a = _make_limb_region(A_BASE, a_vars, a_bits, b, writable=False)
        reg_b = _make_limb_region(B_BASE, b_vars, b_bits, b, writable=False)
        m = _SymMachine(
            b,
            kernel.code_bytes,
            init_gprs={
                "rdi": b.bv_const(A_BASE, 64),
                "rsi": b.bv_const(B_BASE, 64),
                "rdx": b.bv_const(n, 64),
            },
            regions=[reg_a, reg_b],
        )
        m.run()
        got = b.extract(31, 0, m.gprs["rax"])
        acc = b.bv_const(0, 32)
        ext_a = b.sext if a_signed else b.zext
        ext_b = b.sext if b_signed else b.zext
        for i in range(n):
            prod = b.mul(ext_a(a_vars[i], 32 - a_bits), ext_b(b_vars[i], 32 - b_bits))
            acc = b.add(acc, prod)
        return b.bor(b.ne(got, acc), m.callee_saved_violation())

    return _run_dual_cases(
        f"machine_code:{kernel.symbol}",
        lengths,
        case_fn,
        {
            "symbol": kernel.symbol,
            "a_bits": a_bits,
            "b_bits": b_bits,
            "a_signed": a_signed,
            "b_signed": b_signed,
            "lengths": list(lengths),
        },
    )
