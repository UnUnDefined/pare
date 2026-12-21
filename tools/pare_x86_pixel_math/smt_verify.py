"""Fable-grade hardened dual-solver (Bitwuzla + Z3) decoded x86-64 AVX2 verifier.

Decodes raw assembled x86-64 machine code with `iced_x86` and symbolically
executes every instruction independently on BOTH `Bitwuzla` and `Z3` (`QF_BV`).

Hardening guarantees (closing every defect in `docs/fable_iter14_redteam_audit.md` §2.2-2.4):
  1. ALL non-argument caller-saved GPRs, ALL 6 callee-saved GPRs, ALL 16 256-bit
     YMM registers, ALL status flags, initial stack bytes, and initial output
     buffer bytes are initialized to FRESH SYMBOLIC bitvectors/booleans (NEVER 0!).
  2. ALL buffer bases are unaligned odd addresses (`0x100001`, `0x200003`, ...),
     and aligned vector ops (`VMOVDQA`/`MOVDQA`/`VMOVAPS`/`MOVAPS`) strictly trap
     on misaligned addresses.
  3. Exact memory operand byte widths (`1, 2, 4, 8, 16, 32`) are read directly
     from `iced_x86.MemorySizeInfo(insn.memory_size).size` for both value
     extraction and byte-by-byte bounds checks.
  4. Exact `LEA` modeling (`base + index * scale + disp`) with full symbolic support.
  5. Strict bounds & writability checks on every single load/store (zero 1-byte
     over-read or over-write tolerated).
  6. Enforces SysV callee-saved preservation, balanced `rsp`, and `vzeroupper`
     on every exit path that touched 256-bit YMM state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import bitwuzla as bz
import iced_x86 as iced
import z3

from .synth import (
    AffinePixelSpec,
    AlphaPremulSpec,
    LinearTransform8Spec,
    PixelKernel,
    PixelSpec,
    ScanlineFilterSpec,
    Swizzle4Spec,
    _find_symmetric_row_pairs,
)


@dataclass(frozen=True)
class DualSmtResult:
    property_name: str
    bitwuzla_status: str  # "unsat" | "sat" | "unknown" | "error:..."
    z3_status: str        # "unsat" | "sat" | "unknown" | "error:..."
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
        self._memo: Dict[Tuple[Any, ...], Any] = {}
        self._sat32_16_of: Dict[int, Tuple[Any, Any]] = {}
        self._clamp_u8_of: Dict[int, Tuple[Any, Any]] = {}
        self._pack_u8_of: Dict[int, Tuple[Any, Any]] = {}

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

    def _memo_get(self, key: Tuple[Any, ...], deps: Tuple[Any, ...]) -> Any:
        entry = self._memo.get(key)
        if entry is not None:
            res, old_deps = entry
            if len(old_deps) == len(deps) and all(x is y or x == y for x, y in zip(old_deps, deps)):
                return res
        return None

    def _memo_put(self, key: Tuple[Any, ...], res: Any, deps: Tuple[Any, ...]) -> Any:
        # Hold strong refs to deps so their Python object ids cannot be recycled!
        self._memo[key] = (res, deps)
        return res

    def add(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bv_const(ca + cb, self.bv_width(a))
        if cb == 0:
            return a
        if ca == 0:
            return b
        key = ("add", a if ca is not None else id(a), b if cb is not None else id(b))
        hit = self._memo_get(key, (a, b))
        if hit is not None:
            return hit
        return self._memo_put(key, self._raw_add(self._lift(a), self._lift(b)), (a, b))

    def sub(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bv_const(ca - cb, self.bv_width(a))
        if cb == 0:
            return a
        key = ("sub", a if ca is not None else id(a), b if cb is not None else id(b))
        hit = self._memo_get(key, (a, b))
        if hit is not None:
            return hit
        return self._memo_put(key, self._raw_sub(self._lift(a), self._lift(b)), (a, b))

    def mul(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        w = self.bv_width(a)
        if ca is not None and cb is not None:
            return self.bv_const(ca * cb, w)
        if ca == 0 or cb == 0:
            return self.bv_const(0, w)
        if ca == 1:
            return b
        if cb == 1:
            return a
        key = ("mul", a if ca is not None else id(a), b if cb is not None else id(b))
        hit = self._memo_get(key, (a, b))
        if hit is not None:
            return hit
        return self._memo_put(key, self._raw_mul(self._lift(a), self._lift(b)), (a, b))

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
        if cs is not None and 0 < cs < w:
            return self.sext(self.extract(w - 1, cs, a), cs)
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
        ze = self._zext_of.get(id(a))
        if ze is not None and ze[0] is a:
            _, inner, iw = ze
            return self.zext(inner, (w - iw) + extra)
        key = ("zext", id(a), extra)
        hit = self._memo_get(key, (a,))
        if hit is not None:
            return hit
        res = self._memo_put(key, self._raw_zext(self._lift(a), extra), (a,))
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
        se = self._sext_of.get(id(a))
        if se is not None and se[0] is a:
            _, inner, iw = se
            return self.sext(inner, (w - iw) + extra)
        ze = self._zext_of.get(id(a))
        if ze is not None and ze[0] is a:
            _, inner, iw = ze
            if w > iw:
                return self.zext(inner, (w - iw) + extra)
        key = ("sext", id(a), extra)
        hit = self._memo_get(key, (a,))
        if hit is not None:
            return hit
        res = self._memo_put(key, self._raw_sext(self._lift(a), extra), (a,))
        self._sext_of[id(res)] = (res, a, w)
        return res

    def extract(self, hi: int, lo: int, a: Any) -> Any:
        w = self.bv_width(a)
        if lo == 0 and hi == w - 1:
            return a
        ca = _const_bv_int(a)
        if ca is not None:
            return self.bv_const((ca >> lo) & ((1 << (hi - lo + 1)) - 1), hi - lo + 1)
        ze = self._zext_of.get(id(a))
        if ze is not None and ze[0] is a:
            _, inner, iw = ze
            if hi < iw:
                return self.extract(hi, lo, inner)
            if lo >= iw:
                return self.bv_const(0, hi - lo + 1)
        se = self._sext_of.get(id(a))
        if se is not None and se[0] is a:
            _, inner, iw = se
            if hi < iw:
                return self.extract(hi, lo, inner)
        centry = self._concat_of.get(id(a))
        if centry is not None and centry[0] is a:
            cparts = centry[1]
            for part, plo, phi in cparts:
                if lo >= plo and hi <= phi:
                    return self.extract(hi - plo, lo - plo, part)
            sub = []
            for part, plo, phi in cparts:
                if phi < lo or plo > hi:
                    continue
                s_hi = min(hi, phi) - plo
                s_lo = max(lo, plo) - plo
                sub.append(self.extract(s_hi, s_lo, part))
            if sub:
                return self.concat(sub)
        key = ("extract", hi, lo, id(a))
        hit = self._memo_get(key, (a,))
        if hit is not None:
            return hit
        return self._memo_put(key, self._raw_extract(hi, lo, self._lift(a)), (a,))

    def concat(self, parts: Sequence[Any]) -> Any:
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
        tparts = tuple(parts)
        key = ("concat", tuple(p if _const_bv_int(p) is not None else id(p) for p in tparts))
        hit = self._memo_get(key, tparts)
        if hit is not None:
            return hit
        res = self._memo_put(key, self._raw_concat([self._lift(p) for p in tparts]), tparts)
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
        if a is b:
            return self.bool_const(True)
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

    def ule(self, a: Any, b: Any) -> Any:
        return self.bnot(self.ult(b, a))

    def ugt(self, a: Any, b: Any) -> Any:
        return self.ult(b, a)

    def slt(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            w = self.bv_width(a)
            sa = ca - (1 << w) if (ca & (1 << (w - 1))) else ca
            sb = cb - (1 << w) if (cb & (1 << (w - 1))) else cb
            return self.bool_const(sa < sb)
        return self._raw_slt(self._lift(a), self._lift(b))

    def sgt(self, a: Any, b: Any) -> Any:
        return self.slt(b, a)

    def sle(self, a: Any, b: Any) -> Any:
        return self.bnot(self.slt(b, a))

    def sge(self, a: Any, b: Any) -> Any:
        return self.bnot(self.slt(a, b))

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
        self._memo.clear()
        self._sat32_16_of.clear()
        self._clamp_u8_of.clear()
        self._pack_u8_of.clear()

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
        s = z3.SolverFor("QF_BV", ctx=self.ctx)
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
        solver = bz.Bitwuzla(self.tm)
        deadline = time.monotonic() + 30.0
        solver.configure_terminator(lambda: time.monotonic() >= deadline)
        solver.assert_formula(formula)
        r = solver.check_sat()
        if r == bz.Result.UNSAT:
            return "unsat"
        if r == bz.Result.SAT:
            return "sat"
        return "unknown"


# ===========================================================================
# Hardened Decoded x86-64 AVX2 Symbolic Machine
# ===========================================================================

_CODE_BASE = 0x10000000
_RSP_BASE = 0x70000000
_STACK_SIZE = 512

# Deliberately UNALIGNED odd base addresses (closes audit defect C4!)
_UNALIGNED_BASES = (
    0x100001,
    0x200003,
    0x300005,
    0x400007,
    0x500009,
    0x60000B,
)

_ALL_GPRS = (
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)
_CALLEE_SAVED = ("rbx", "rbp", "r12", "r13", "r14", "r15")

_REG64_MAP: Dict[int, str] = {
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

_REG_BITS: Dict[int, int] = {}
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

_ALIGNED_VEC_MNEMONICS = frozenset({
    iced.Mnemonic.MOVDQA,
    iced.Mnemonic.VMOVDQA,
    iced.Mnemonic.MOVAPS,
    iced.Mnemonic.VMOVAPS,
    iced.Mnemonic.MOVAPD,
    iced.Mnemonic.VMOVAPD,
})


class _MemRegion:
    """Byte-addressed symbolic memory region with strict bounds and writability checks."""

    def __init__(self, base: int, data: List[Any], writable: bool = True, name: str = "mem") -> None:
        self.base = base
        self.size = len(data)
        self.data = list(data)
        self.writable = writable
        self.name = name
        self._word_cache: Dict[Tuple[int, int], Any] = {}

    def read_bytes(self, addr: int, nbytes: int, b: _BVBackend) -> Any:
        off = addr - self.base
        if nbytes <= 0 or off < 0 or off + nbytes > self.size:
            raise AssertionError(
                f"OUT-OF-BOUNDS READ ({self.name}) at 0x{addr:x} ({nbytes}B) "
                f"outside [0x{self.base:x}, 0x{self.base + self.size:x})"
            )
        cached = self._word_cache.get((addr, nbytes))
        if cached is not None:
            return cached
        parts = [self.data[off + i] for i in range(nbytes - 1, -1, -1)]
        return b.concat(parts)

    def write_bytes(self, addr: int, val: Any, nbytes: int, b: _BVBackend) -> None:
        if not self.writable:
            raise AssertionError(f"WRITE TO READ-ONLY REGION ({self.name}) at 0x{addr:x}")
        off = addr - self.base
        if nbytes <= 0 or off < 0 or off + nbytes > self.size:
            raise AssertionError(
                f"OUT-OF-BOUNDS WRITE ({self.name}) at 0x{addr:x} ({nbytes}B) "
                f"outside [0x{self.base:x}, 0x{self.base + self.size:x})"
            )
        if self._word_cache:
            lo_w, hi_w = addr, addr + nbytes
            self._word_cache = {
                k: v for k, v in self._word_cache.items()
                if (k[0] + k[1] <= lo_w) or (k[0] >= hi_w)
            }
        for i in range(nbytes):
            self.data[off + i] = b.extract(8 * i + 7, 8 * i, val)
        self._word_cache[(addr, nbytes)] = val


def _bv_lanes(b: _BVBackend, vec: Any, lane_bits: int) -> List[Any]:
    w = b.bv_width(vec)
    n = w // lane_bits
    return [b.extract((i + 1) * lane_bits - 1, i * lane_bits, vec) for i in range(n)]


def _pack_lanes(b: _BVBackend, lanes: Sequence[Any]) -> Any:
    return b.concat(list(reversed(lanes)))


def _sat_i32_to_i16(b: _BVBackend, x: Any) -> Any:
    lo = b.bv_const(-32768, 32)
    hi = b.bv_const(32767, 32)
    c = b.ite(b.slt(x, lo), lo, b.ite(b.sgt(x, hi), hi, x))
    res = b.extract(15, 0, c)
    b._sat32_16_of[id(res)] = (res, x)
    return res


def _sat_i16_to_u8(b: _BVBackend, x: Any) -> Any:
    lo = b.bv_const(0, 16)
    hi = b.bv_const(255, 16)
    c = b.ite(b.slt(x, lo), lo, b.ite(b.sgt(x, hi), hi, x))
    res = b.extract(7, 0, c)
    s32 = b._sat32_16_of.get(id(x))
    if s32 is not None and s32[0] is x:
        b._pack_u8_of[id(res)] = (res, s32[1])
    return res


def _sat_i16_to_i8(b: _BVBackend, x: Any) -> Any:
    lo = b.bv_const(-128, 16)
    hi = b.bv_const(127, 16)
    c = b.ite(b.slt(x, lo), lo, b.ite(b.sgt(x, hi), hi, x))
    return b.extract(7, 0, c)


def _sat_i32_to_u16(b: _BVBackend, x: Any) -> Any:
    lo = b.bv_const(0, 32)
    hi = b.bv_const(65535, 32)
    c = b.ite(b.slt(x, lo), lo, b.ite(b.sgt(x, hi), hi, x))
    return b.extract(15, 0, c)


class _HardenedSymMachine:
    """Symbolic x86-64 + AVX2 machine with fresh symbolic scratch state and strict checks."""

    def __init__(
        self,
        b: _BVBackend,
        code: bytes,
        init_gprs: Dict[str, Any],
        regions: List[_MemRegion],
    ) -> None:
        self.b = b
        self.code = code
        self._insn_cache: Dict[int, iced.Instruction] = {}

        # HARDENING C1: Every non-argument GPR starts as a FRESH SYMBOLIC 64-bit BV!
        self.gprs: Dict[str, Any] = {}
        self.callee_init: Dict[str, Any] = {}
        for r in _ALL_GPRS:
            if r == "rsp":
                self.gprs[r] = b.bv_const(_RSP_BASE, 64)
            elif r in init_gprs:
                self.gprs[r] = init_gprs[r]
            else:
                v = b.bv_var(f"init_{r}", 64)
                self.gprs[r] = v
                if r in _CALLEE_SAVED:
                    self.callee_init[r] = v
        # Ensure callee_init is always tracked even if somehow in init_gprs
        for r in _CALLEE_SAVED:
            if r not in self.callee_init:
                self.callee_init[r] = self.gprs[r]

        # HARDENING C1: ALL 16 YMM registers start as FRESH SYMBOLIC 256-bit BVs!
        self.ymms: List[Any] = [b.bv_var(f"init_ymm{i}", 256) for i in range(16)]
        # HARDENING C1: ALL status flags start as FRESH SYMBOLIC Booleans!
        self.cf: Any = b.bool_var("init_cf")
        self.of: Any = b.bool_var("init_of")
        self.zf: Any = b.bool_var("init_zf")
        self.sf: Any = b.bool_var("init_sf")
        self.ymm_dirty = False

        # Code region (read-only) + stack region (fresh symbolic bytes, writable)
        code_bv = [b.bv_const(x, 8) for x in code]
        stack_bv = [b.bv_var(f"stk_init_{i}", 8) for i in range(_STACK_SIZE)]
        self.regions = list(regions) + [
            _MemRegion(_CODE_BASE, code_bv, writable=False, name="code"),
            _MemRegion(_RSP_BASE - _STACK_SIZE, stack_bv, writable=True, name="stack"),
        ]

    def _decode_at(self, ip: int) -> iced.Instruction:
        ins = self._insn_cache.get(ip)
        if ins is None:
            off = ip - _CODE_BASE
            if off < 0 or off >= len(self.code):
                raise AssertionError(f"IP out of code bounds: 0x{ip:x}")
            dec = iced.Decoder(64, self.code[off:], ip=ip)
            ins = dec.decode()
            if ins.is_invalid:
                raise AssertionError(f"invalid x86-64 encoding at offset 0x{off:x}")
            self._insn_cache[ip] = ins
        return ins

    def _find_region(self, addr: int, nbytes: int) -> _MemRegion:
        for r in self.regions:
            if r.base <= addr and addr + nbytes <= r.base + r.size:
                return r
        raise AssertionError(f"MEMORY ACCESS OUT OF BOUNDS: addr=0x{addr:x}, size={nbytes}B")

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

    def _eff_addr_bv(self, insn: iced.Instruction) -> Any:
        """Exact symbolic effective address: base + index * scale + disp (closes S3L!)."""
        b = self.b
        if insn.memory_base == iced.Register.RIP:
            return b.bv_const(insn.memory_displacement & ((1 << 64) - 1), 64)
        acc = b.bv_const(0, 64)
        if insn.memory_base != iced.Register.NONE:
            bv = self._read_gpr(insn.memory_base)
            if b.bv_width(bv) < 64:
                bv = b.zext(bv, 64 - b.bv_width(bv))
            acc = b.add(acc, bv)
        if insn.memory_index != iced.Register.NONE:
            iv = self._read_gpr(insn.memory_index)
            if b.bv_width(iv) < 64:
                iv = b.zext(iv, 64 - b.bv_width(iv))
            scale = insn.memory_index_scale
            if scale != 1:
                iv = b.mul(iv, b.bv_const(scale, 64))
            acc = b.add(acc, iv)
        disp = insn.memory_displacement
        if disp != 0:
            acc = b.add(acc, b.bv_const(disp & ((1 << 64) - 1), 64))
        return acc

    def _eff_addr_concrete(self, insn: iced.Instruction) -> int:
        bv = self._eff_addr_bv(insn)
        c = _const_bv_int(bv)
        if c is None:
            raise AssertionError(f"symbolic memory address not allowed for access in {insn}")
        return c

    def _mem_nbytes(self, insn: iced.Instruction) -> int:
        sz = iced.MemorySizeInfo(insn.memory_size).size
        if sz not in (1, 2, 4, 8, 16, 32):
            raise AssertionError(f"unsupported memory access width {sz}B in {insn}")
        return sz

    def _check_alignment(self, insn: iced.Instruction, addr: int, nbytes: int) -> None:
        # HARDENING C4: strict alignment trap on aligned vector loads/stores!
        if insn.mnemonic in _ALIGNED_VEC_MNEMONICS:
            if (addr % nbytes) != 0:
                raise AssertionError(
                    f"ALIGNMENT FAULT: {insn} accessed {nbytes}B at unaligned address 0x{addr:x}"
                )

    def _op_bits(self, insn: iced.Instruction, op_idx: int) -> int:
        kind = insn.op_kind(op_idx)
        if kind == iced.OpKind.REGISTER:
            r = insn.op_register(op_idx)
            if r in _VEC_REG_MAP:
                return _VEC_REG_MAP[r][1]
            return _REG_BITS[r]
        if kind == iced.OpKind.MEMORY:
            return self._mem_nbytes(insn) * 8
        return 64

    def _op_read(self, insn: iced.Instruction, op_idx: int, bits: Optional[int] = None) -> Any:
        kind = insn.op_kind(op_idx)
        if kind == iced.OpKind.REGISTER:
            r = insn.op_register(op_idx)
            if r in _VEC_REG_MAP:
                return self._read_vec(r)
            return self._read_gpr(r)
        if kind == iced.OpKind.MEMORY:
            nbytes = self._mem_nbytes(insn)
            if bits is not None and bits != nbytes * 8:
                raise AssertionError(
                    f"memory width mismatch in {insn}: expected {bits}b, decoded {nbytes * 8}b"
                )
            addr = self._eff_addr_concrete(insn)
            self._check_alignment(insn, addr, nbytes)
            reg = self._find_region(addr, nbytes)
            return reg.read_bytes(addr, nbytes, self.b)
        if kind in (
            iced.OpKind.IMMEDIATE8, iced.OpKind.IMMEDIATE16, iced.OpKind.IMMEDIATE32,
            iced.OpKind.IMMEDIATE64, iced.OpKind.IMMEDIATE8TO16, iced.OpKind.IMMEDIATE8TO32,
            iced.OpKind.IMMEDIATE8TO64, iced.OpKind.IMMEDIATE32TO64,
        ):
            assert bits is not None
            return self.b.bv_const(insn.immediate(op_idx), bits)
        raise AssertionError(f"unsupported op_kind {kind} in {insn}")

    def _op_write(self, insn: iced.Instruction, op_idx: int, val: Any, *, vex: bool = False) -> None:
        kind = insn.op_kind(op_idx)
        if kind == iced.OpKind.REGISTER:
            r = insn.op_register(op_idx)
            if r in _VEC_REG_MAP:
                self._write_vec(r, val, vex=vex)
            else:
                self._write_gpr(r, val)
            return
        if kind == iced.OpKind.MEMORY:
            nbytes = self._mem_nbytes(insn)
            if self.b.bv_width(val) != nbytes * 8:
                raise AssertionError(
                    f"store width mismatch in {insn}: val={self.b.bv_width(val)}b vs mem={nbytes * 8}b"
                )
            addr = self._eff_addr_concrete(insn)
            self._check_alignment(insn, addr, nbytes)
            reg = self._find_region(addr, nbytes)
            reg.write_bytes(addr, val, nbytes, self.b)
            return
        raise AssertionError(f"unsupported write op_kind {kind} in {insn}")

    def _add_flags(self, a: Any, bv: Any, bits: int) -> Any:
        b = self.b
        ae = b.zext(a, 1)
        be = b.zext(bv, 1)
        full = b.add(ae, be)
        res = b.extract(bits - 1, 0, full)
        self.cf = b.eq(b.extract(bits, bits, full), b.bv_const(1, 1))
        sa = b.extract(bits - 1, bits - 1, a)
        sb = b.extract(bits - 1, bits - 1, bv)
        sr = b.extract(bits - 1, bits - 1, res)
        self.of = b.band(b.eq(sa, sb), b.ne(sa, sr))
        self.zf = b.eq(res, b.bv_const(0, bits))
        self.sf = b.eq(sr, b.bv_const(1, 1))
        return res

    def _sub_flags(self, a: Any, bv: Any, bits: int) -> Any:
        b = self.b
        ae = b.zext(a, 1)
        be = b.zext(bv, 1)
        full = b.sub(ae, be)
        res = b.extract(bits - 1, 0, full)
        self.cf = b.eq(b.extract(bits, bits, full), b.bv_const(1, 1))
        sa = b.extract(bits - 1, bits - 1, a)
        sb = b.extract(bits - 1, bits - 1, bv)
        sr = b.extract(bits - 1, bits - 1, res)
        self.of = b.band(b.ne(sa, sb), b.ne(sa, sr))
        self.zf = b.eq(res, b.bv_const(0, bits))
        self.sf = b.eq(sr, b.bv_const(1, 1))
        return res

    def _logic_flags(self, res: Any, bits: int) -> None:
        b = self.b
        self.cf = b.bool_const(False)
        self.of = b.bool_const(False)
        self.zf = b.eq(res, b.bv_const(0, bits))
        self.sf = b.eq(b.extract(bits - 1, bits - 1, res), b.bv_const(1, 1))

    def _cond(self, mn: int) -> Any:
        b = self.b
        if mn in (iced.Mnemonic.JE, iced.Mnemonic.CMOVE):
            return self.zf
        if mn in (iced.Mnemonic.JNE, iced.Mnemonic.CMOVNE):
            return b.bnot(self.zf)
        if mn in (iced.Mnemonic.JL, iced.Mnemonic.CMOVL):
            return b.bnot(b.eq(b.ite(self.sf, b.bv_const(1, 1), b.bv_const(0, 1)),
                              b.ite(self.of, b.bv_const(1, 1), b.bv_const(0, 1))))
        if mn in (iced.Mnemonic.JGE, iced.Mnemonic.CMOVGE):
            return b.eq(b.ite(self.sf, b.bv_const(1, 1), b.bv_const(0, 1)),
                        b.ite(self.of, b.bv_const(1, 1), b.bv_const(0, 1)))
        if mn in (iced.Mnemonic.JLE, iced.Mnemonic.CMOVLE):
            sf_ne_of = b.bnot(b.eq(b.ite(self.sf, b.bv_const(1, 1), b.bv_const(0, 1)),
                                   b.ite(self.of, b.bv_const(1, 1), b.bv_const(0, 1))))
            return b.bor(self.zf, sf_ne_of)
        if mn in (iced.Mnemonic.JG, iced.Mnemonic.CMOVG):
            sf_eq_of = b.eq(b.ite(self.sf, b.bv_const(1, 1), b.bv_const(0, 1)),
                            b.ite(self.of, b.bv_const(1, 1), b.bv_const(0, 1)))
            return b.band(b.bnot(self.zf), sf_eq_of)
        if mn in (iced.Mnemonic.JB, iced.Mnemonic.CMOVB):
            return self.cf
        if mn in (iced.Mnemonic.JAE, iced.Mnemonic.CMOVAE):
            return b.bnot(self.cf)
        if mn in (iced.Mnemonic.JBE, iced.Mnemonic.CMOVBE):
            return b.bor(self.cf, self.zf)
        if mn in (iced.Mnemonic.JA, iced.Mnemonic.CMOVA):
            return b.band(b.bnot(self.cf), b.bnot(self.zf))
        raise AssertionError(f"unsupported condition mnemonic {mn}")

    def run(self, max_steps: int = 40000) -> None:
        b = self.b
        ip = _CODE_BASE
        steps = 0
        while steps < max_steps:
            steps += 1
            insn = self._decode_at(ip)
            mn = insn.mnemonic
            next_ip = insn.next_ip

            if mn == iced.Mnemonic.RET:
                if self.ymm_dirty:
                    raise AssertionError("YMM state dirty on RET without VZEROUPPER!")
                rsp_c = _const_bv_int(self.gprs["rsp"])
                if rsp_c != _RSP_BASE:
                    raise AssertionError(f"RSP unbalanced on RET: {self.gprs['rsp']!r}")
                return

            elif mn == iced.Mnemonic.NOP:
                pass

            elif mn == iced.Mnemonic.VZEROUPPER:
                for i in range(16):
                    self.ymms[i] = b.zext(b.extract(127, 0, self.ymms[i]), 128)
                self.ymm_dirty = False

            elif mn == iced.Mnemonic.MOV:
                bits = self._op_bits(insn, 0)
                val = self._op_read(insn, 1, bits)
                self._op_write(insn, 0, val)

            elif mn == iced.Mnemonic.MOVZX:
                dst_b = self._op_bits(insn, 0)
                src_b = self._op_bits(insn, 1)
                val = self._op_read(insn, 1, src_b)
                self._op_write(insn, 0, b.zext(val, dst_b - src_b))

            elif mn == iced.Mnemonic.MOVSX:
                dst_b = self._op_bits(insn, 0)
                src_b = self._op_bits(insn, 1)
                val = self._op_read(insn, 1, src_b)
                self._op_write(insn, 0, b.sext(val, dst_b - src_b))

            elif mn == iced.Mnemonic.LEA:
                dst_b = self._op_bits(insn, 0)
                addr_bv = self._eff_addr_bv(insn)
                if dst_b < 64:
                    addr_bv = b.extract(dst_b - 1, 0, addr_bv)
                self._op_write(insn, 0, addr_bv)

            elif mn == iced.Mnemonic.PUSH:
                val = self._op_read(insn, 0, 64)
                new_rsp = b.sub(self.gprs["rsp"], b.bv_const(8, 64))
                self.gprs["rsp"] = new_rsp
                addr = _const_bv_int(new_rsp)
                if addr is None:
                    raise AssertionError("symbolic RSP on PUSH")
                self._find_region(addr, 8).write_bytes(addr, val, 8, b)

            elif mn == iced.Mnemonic.POP:
                addr = _const_bv_int(self.gprs["rsp"])
                if addr is None:
                    raise AssertionError("symbolic RSP on POP")
                val = self._find_region(addr, 8).read_bytes(addr, 8, b)
                self.gprs["rsp"] = b.add(self.gprs["rsp"], b.bv_const(8, 64))
                self._op_write(insn, 0, val)

            elif mn == iced.Mnemonic.ADD:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                y = self._op_read(insn, 1, bits)
                res = self._add_flags(x, y, bits)
                self._op_write(insn, 0, res)

            elif mn == iced.Mnemonic.SUB:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                y = self._op_read(insn, 1, bits)
                res = self._sub_flags(x, y, bits)
                self._op_write(insn, 0, res)

            elif mn == iced.Mnemonic.IMUL:
                bits = self._op_bits(insn, 0)
                if insn.op_count == 2:
                    x = self._op_read(insn, 0, bits)
                    y = self._op_read(insn, 1, bits)
                    self._op_write(insn, 0, b.mul(x, y))
                elif insn.op_count == 3:
                    x = self._op_read(insn, 1, bits)
                    y = self._op_read(insn, 2, bits)
                    self._op_write(insn, 0, b.mul(x, y))
                else:
                    raise AssertionError(f"unsupported IMUL form: {insn}")

            elif mn == iced.Mnemonic.XOR:
                bits = self._op_bits(insn, 0)
                if (
                    insn.op_kind(0) == iced.OpKind.REGISTER
                    and insn.op_kind(1) == iced.OpKind.REGISTER
                    and insn.op_register(0) == insn.op_register(1)
                ):
                    res = b.bv_const(0, bits)
                else:
                    res = b.bvxor(self._op_read(insn, 0, bits), self._op_read(insn, 1, bits))
                self._op_write(insn, 0, res)
                self._logic_flags(res, bits)

            elif mn == iced.Mnemonic.AND:
                bits = self._op_bits(insn, 0)
                res = b.bvand(self._op_read(insn, 0, bits), self._op_read(insn, 1, bits))
                self._op_write(insn, 0, res)
                self._logic_flags(res, bits)

            elif mn == iced.Mnemonic.OR:
                bits = self._op_bits(insn, 0)
                res = b.bvor(self._op_read(insn, 0, bits), self._op_read(insn, 1, bits))
                self._op_write(insn, 0, res)
                self._logic_flags(res, bits)

            elif mn in (iced.Mnemonic.SHR, iced.Mnemonic.SAR, iced.Mnemonic.SHL):
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                cnt = self._op_read(insn, 1, bits)
                mask = b.bv_const(63 if bits == 64 else 31, bits)
                sh = b.bvand(cnt, mask)
                if mn == iced.Mnemonic.SHR:
                    res = b.lshr(x, sh)
                elif mn == iced.Mnemonic.SAR:
                    res = b.ashr(x, sh)
                else:
                    res = b.shl(x, sh)
                self._op_write(insn, 0, res)
                self.zf = b.eq(res, b.bv_const(0, bits))
                self.sf = b.eq(b.extract(bits - 1, bits - 1, res), b.bv_const(1, 1))

            elif mn == iced.Mnemonic.INC:
                bits = self._op_bits(insn, 0)
                old_cf = self.cf
                res = self._add_flags(self._op_read(insn, 0, bits), b.bv_const(1, bits), bits)
                self.cf = old_cf
                self._op_write(insn, 0, res)

            elif mn == iced.Mnemonic.DEC:
                bits = self._op_bits(insn, 0)
                old_cf = self.cf
                res = self._sub_flags(self._op_read(insn, 0, bits), b.bv_const(1, bits), bits)
                self.cf = old_cf
                self._op_write(insn, 0, res)

            elif mn == iced.Mnemonic.NEG:
                bits = self._op_bits(insn, 0)
                x = self._op_read(insn, 0, bits)
                res = self._sub_flags(b.bv_const(0, bits), x, bits)
                self._op_write(insn, 0, res)

            elif mn == iced.Mnemonic.CMP:
                bits = self._op_bits(insn, 0)
                self._sub_flags(self._op_read(insn, 0, bits), self._op_read(insn, 1, bits), bits)

            elif mn == iced.Mnemonic.TEST:
                bits = self._op_bits(insn, 0)
                res = b.bvand(self._op_read(insn, 0, bits), self._op_read(insn, 1, bits))
                self._logic_flags(res, bits)

            elif mn in (
                iced.Mnemonic.CMOVL, iced.Mnemonic.CMOVG, iced.Mnemonic.CMOVLE,
                iced.Mnemonic.CMOVGE, iced.Mnemonic.CMOVE, iced.Mnemonic.CMOVNE,
                iced.Mnemonic.CMOVB, iced.Mnemonic.CMOVAE, iced.Mnemonic.CMOVBE,
                iced.Mnemonic.CMOVA,
            ):
                bits = self._op_bits(insn, 0)
                cond = self._cond(mn)
                old_v = self._op_read(insn, 0, bits)
                new_v = self._op_read(insn, 1, bits)
                self._op_write(insn, 0, b.ite(cond, new_v, old_v))

            elif mn == iced.Mnemonic.JMP:
                next_ip = insn.near_branch_target

            elif mn in (
                iced.Mnemonic.JE, iced.Mnemonic.JNE, iced.Mnemonic.JL, iced.Mnemonic.JG,
                iced.Mnemonic.JLE, iced.Mnemonic.JGE, iced.Mnemonic.JB, iced.Mnemonic.JAE,
                iced.Mnemonic.JBE, iced.Mnemonic.JA,
            ):
                taken = _const_bool(self._cond(mn))
                if taken is None:
                    raise AssertionError(f"symbolic branch condition not supported at {insn}")
                if taken:
                    next_ip = insn.near_branch_target

            # ---------------- Vector Moves / Broadcasts / Widening ----------------

            elif mn in (iced.Mnemonic.VMOVDQU, iced.Mnemonic.VMOVDQA, iced.Mnemonic.MOVDQU, iced.Mnemonic.MOVDQA):
                is_vex = mn in (iced.Mnemonic.VMOVDQU, iced.Mnemonic.VMOVDQA)
                bits = self._op_bits(insn, 0)
                val = self._op_read(insn, 1, bits)
                self._op_write(insn, 0, val, vex=is_vex)

            elif mn in (iced.Mnemonic.VMOVD, iced.Mnemonic.VMOVQ):
                lane_b = 32 if mn == iced.Mnemonic.VMOVD else 64
                if insn.op_kind(0) == iced.OpKind.REGISTER and insn.op_register(0) in _VEC_REG_MAP:
                    src = self._op_read(insn, 1, lane_b)
                    self._op_write(insn, 0, b.zext(src, 128 - lane_b), vex=True)
                else:
                    src_vec = self._op_read(insn, 1)
                    self._op_write(insn, 0, b.extract(lane_b - 1, 0, src_vec))

            elif mn == iced.Mnemonic.VPEXTRD:
                src_vec = self._op_read(insn, 1)
                idx = insn.immediate(2) & 3
                val = b.extract(32 * idx + 31, 32 * idx, src_vec)
                self._op_write(insn, 0, val)

            elif mn == iced.Mnemonic.VEXTRACTI128:
                src_vec = self._op_read(insn, 1)
                half = insn.immediate(2) & 1
                val = b.extract(255, 128, src_vec) if half else b.extract(127, 0, src_vec)
                self._op_write(insn, 0, val, vex=True)

            elif mn == iced.Mnemonic.VINSERTI128:
                src1 = self._op_read(insn, 1)
                src2 = self._op_read(insn, 2, 128)
                half = insn.immediate(3) & 1
                if half == 0:
                    res = b.concat([b.extract(255, 128, src1), src2])
                else:
                    res = b.concat([src2, b.extract(127, 0, src1)])
                self._op_write(insn, 0, res, vex=True)

            elif mn in (iced.Mnemonic.VPBROADCASTB, iced.Mnemonic.VPBROADCASTW, iced.Mnemonic.VPBROADCASTD):
                lane_b = {
                    iced.Mnemonic.VPBROADCASTB: 8,
                    iced.Mnemonic.VPBROADCASTW: 16,
                    iced.Mnemonic.VPBROADCASTD: 32,
                }[mn]
                dst_b = self._op_bits(insn, 0)
                if insn.op_kind(1) == iced.OpKind.MEMORY:
                    elem = self._op_read(insn, 1, lane_b)
                else:
                    elem = b.extract(lane_b - 1, 0, self._op_read(insn, 1))
                res = b.concat([elem] * (dst_b // lane_b))
                self._op_write(insn, 0, res, vex=True)

            elif mn in (
                iced.Mnemonic.VPMOVZXBD, iced.Mnemonic.VPMOVSXBD,
                iced.Mnemonic.VPMOVZXBW, iced.Mnemonic.VPMOVSXBW,
                iced.Mnemonic.VPMOVZXWD, iced.Mnemonic.VPMOVSXWD,
            ):
                dst_b = self._op_bits(insn, 0)
                src_w, dst_w, signed = {
                    iced.Mnemonic.VPMOVZXBD: (8, 32, False),
                    iced.Mnemonic.VPMOVSXBD: (8, 32, True),
                    iced.Mnemonic.VPMOVZXBW: (8, 16, False),
                    iced.Mnemonic.VPMOVSXBW: (8, 16, True),
                    iced.Mnemonic.VPMOVZXWD: (16, 32, False),
                    iced.Mnemonic.VPMOVSXWD: (16, 32, True),
                }[mn]
                n_lanes = dst_b // dst_w
                need_bits = n_lanes * src_w
                if insn.op_kind(1) == iced.OpKind.MEMORY:
                    raw = self._op_read(insn, 1, need_bits)
                else:
                    raw = b.extract(need_bits - 1, 0, self._op_read(insn, 1))
                in_lanes = _bv_lanes(b, raw, src_w)
                ext = b.sext if signed else b.zext
                out_lanes = [ext(x, dst_w - src_w) for x in in_lanes]
                self._op_write(insn, 0, _pack_lanes(b, out_lanes), vex=True)

            # ---------------- Vector Arithmetic & Bitwise ----------------

            elif mn in (
                iced.Mnemonic.VPXOR, iced.Mnemonic.VPAND, iced.Mnemonic.VPOR, iced.Mnemonic.VPANDN,
            ):
                dst_b = self._op_bits(insn, 0)
                if (
                    mn == iced.Mnemonic.VPXOR
                    and insn.op_kind(1) == iced.OpKind.REGISTER
                    and insn.op_kind(2) == iced.OpKind.REGISTER
                    and insn.op_register(1) == insn.op_register(2)
                ):
                    res = b.bv_const(0, dst_b)
                else:
                    x = self._op_read(insn, 1, dst_b)
                    y = self._op_read(insn, 2, dst_b)
                    if mn == iced.Mnemonic.VPXOR:
                        res = b.bvxor(x, y)
                    elif mn == iced.Mnemonic.VPAND:
                        res = b.bvand(x, y)
                    elif mn == iced.Mnemonic.VPOR:
                        res = b.bvor(x, y)
                    else:
                        res = b.bvand(b.bvnot(x), y)
                self._op_write(insn, 0, res, vex=True)

            elif mn in (
                iced.Mnemonic.VPADDB, iced.Mnemonic.VPADDW, iced.Mnemonic.VPADDD,
                iced.Mnemonic.VPSUBB, iced.Mnemonic.VPSUBW, iced.Mnemonic.VPSUBD,
                iced.Mnemonic.VPMULLW, iced.Mnemonic.VPMULLD,
                iced.Mnemonic.VPMAXSD, iced.Mnemonic.VPMINSD,
                iced.Mnemonic.VPMAXSW, iced.Mnemonic.VPMINSW,
                iced.Mnemonic.VPMAXUB, iced.Mnemonic.VPMINUB,
                iced.Mnemonic.VPAVGB,
            ):
                dst_b = self._op_bits(insn, 0)
                lw = {
                    iced.Mnemonic.VPADDB: 8, iced.Mnemonic.VPSUBB: 8,
                    iced.Mnemonic.VPMAXUB: 8, iced.Mnemonic.VPMINUB: 8, iced.Mnemonic.VPAVGB: 8,
                    iced.Mnemonic.VPADDW: 16, iced.Mnemonic.VPSUBW: 16, iced.Mnemonic.VPMULLW: 16,
                    iced.Mnemonic.VPMAXSW: 16, iced.Mnemonic.VPMINSW: 16,
                    iced.Mnemonic.VPADDD: 32, iced.Mnemonic.VPSUBD: 32, iced.Mnemonic.VPMULLD: 32,
                    iced.Mnemonic.VPMAXSD: 32, iced.Mnemonic.VPMINSD: 32,
                }[mn]
                xs = _bv_lanes(b, self._op_read(insn, 1, dst_b), lw)
                ys = _bv_lanes(b, self._op_read(insn, 2, dst_b), lw)
                out_l: List[Any] = []
                for x, y in zip(xs, ys):
                    if mn in (iced.Mnemonic.VPADDB, iced.Mnemonic.VPADDW, iced.Mnemonic.VPADDD):
                        out_l.append(b.add(x, y))
                    elif mn in (iced.Mnemonic.VPSUBB, iced.Mnemonic.VPSUBW, iced.Mnemonic.VPSUBD):
                        out_l.append(b.sub(x, y))
                    elif mn in (iced.Mnemonic.VPMULLW, iced.Mnemonic.VPMULLD):
                        out_l.append(b.mul(x, y))
                    elif mn in (iced.Mnemonic.VPMAXSD, iced.Mnemonic.VPMAXSW):
                        out_l.append(b.ite(b.sgt(x, y), x, y))
                    elif mn in (iced.Mnemonic.VPMINSD, iced.Mnemonic.VPMINSW):
                        out_l.append(b.ite(b.slt(x, y), x, y))
                    elif mn == iced.Mnemonic.VPMAXUB:
                        out_l.append(b.ite(b.ugt(x, y), x, y))
                    elif mn == iced.Mnemonic.VPMINUB:
                        out_l.append(b.ite(b.ult(x, y), x, y))
                    elif mn == iced.Mnemonic.VPAVGB:
                        s = b.add(b.add(b.zext(x, 1), b.zext(y, 1)), b.bv_const(1, 9))
                        out_l.append(b.extract(8, 1, s))
                self._op_write(insn, 0, _pack_lanes(b, out_l), vex=True)

            elif mn == iced.Mnemonic.VPMADDWD:
                dst_b = self._op_bits(insn, 0)
                xs = _bv_lanes(b, self._op_read(insn, 1, dst_b), 16)
                ys = _bv_lanes(b, self._op_read(insn, 2, dst_b), 16)
                out_l = []
                for i in range(0, len(xs), 2):
                    p0 = b.mul(b.sext(xs[i], 16), b.sext(ys[i], 16))
                    p1 = b.mul(b.sext(xs[i + 1], 16), b.sext(ys[i + 1], 16))
                    out_l.append(b.add(p0, p1))
                self._op_write(insn, 0, _pack_lanes(b, out_l), vex=True)

            elif mn in (
                iced.Mnemonic.VPSRLW, iced.Mnemonic.VPSRLD,
                iced.Mnemonic.VPSRAW, iced.Mnemonic.VPSRAD,
                iced.Mnemonic.VPSLLW, iced.Mnemonic.VPSLLD,
            ):
                dst_b = self._op_bits(insn, 0)
                lw = 16 if mn in (iced.Mnemonic.VPSRLW, iced.Mnemonic.VPSRAW, iced.Mnemonic.VPSLLW) else 32
                xs = _bv_lanes(b, self._op_read(insn, 1, dst_b), lw)
                cnt = insn.immediate(2) & 0xFF
                out_l = []
                for x in xs:
                    if mn in (iced.Mnemonic.VPSRLW, iced.Mnemonic.VPSRLD):
                        out_l.append(b.bv_const(0, lw) if cnt >= lw else b.lshr(x, b.bv_const(cnt, lw)))
                    elif mn in (iced.Mnemonic.VPSLLW, iced.Mnemonic.VPSLLD):
                        out_l.append(b.bv_const(0, lw) if cnt >= lw else b.shl(x, b.bv_const(cnt, lw)))
                    else:
                        sh = min(cnt, lw - 1)
                        out_l.append(b.ashr(x, b.bv_const(sh, lw)))
                self._op_write(insn, 0, _pack_lanes(b, out_l), vex=True)

            # ---------------- Vector Packs / Shuffles / Unpacks / Permutes ----------------

            elif mn in (
                iced.Mnemonic.VPACKSSDW, iced.Mnemonic.VPACKUSWB,
                iced.Mnemonic.VPACKSSWB, iced.Mnemonic.VPACKUSDW,
            ):
                dst_b = self._op_bits(insn, 0)
                src1 = self._op_read(insn, 1, dst_b)
                src2 = self._op_read(insn, 2, dst_b)
                in_w, sat_fn = {
                    iced.Mnemonic.VPACKSSDW: (32, _sat_i32_to_i16),
                    iced.Mnemonic.VPACKUSDW: (32, _sat_i32_to_u16),
                    iced.Mnemonic.VPACKUSWB: (16, _sat_i16_to_u8),
                    iced.Mnemonic.VPACKSSWB: (16, _sat_i16_to_i8),
                }[mn]
                lanes128 = []
                for blk in range(dst_b // 128):
                    lo = blk * 128
                    a128 = b.extract(lo + 127, lo, src1)
                    b128 = b.extract(lo + 127, lo, src2)
                    la = [sat_fn(b, v) for v in _bv_lanes(b, a128, in_w)]
                    lb = [sat_fn(b, v) for v in _bv_lanes(b, b128, in_w)]
                    lanes128.append(_pack_lanes(b, la + lb))
                self._op_write(insn, 0, _pack_lanes(b, lanes128), vex=True)

            elif mn == iced.Mnemonic.VPSHUFB:
                dst_b = self._op_bits(insn, 0)
                src = self._op_read(insn, 1, dst_b)
                ctrl = self._op_read(insn, 2, dst_b)
                out_blocks = []
                for blk in range(dst_b // 128):
                    lo = blk * 128
                    s_bytes = _bv_lanes(b, b.extract(lo + 127, lo, src), 8)
                    c_bytes = _bv_lanes(b, b.extract(lo + 127, lo, ctrl), 8)
                    res_b = []
                    for cb in c_bytes:
                        cc = _const_bv_int(cb)
                        if cc is not None:
                            res_b.append(b.bv_const(0, 8) if (cc & 0x80) else s_bytes[cc & 0x0F])
                        else:
                            # Symbolic shuffle control: full 16-way mux + sign bit zeroing
                            idx = b.extract(3, 0, cb)
                            val = s_bytes[15]
                            for k in range(14, -1, -1):
                                val = b.ite(b.eq(idx, b.bv_const(k, 4)), s_bytes[k], val)
                            zero_flag = b.eq(b.extract(7, 7, cb), b.bv_const(1, 1))
                            res_b.append(b.ite(zero_flag, b.bv_const(0, 8), val))
                    out_blocks.append(_pack_lanes(b, res_b))
                self._op_write(insn, 0, _pack_lanes(b, out_blocks), vex=True)

            elif mn == iced.Mnemonic.VPALIGNR:
                dst_b = self._op_bits(insn, 0)
                src1 = self._op_read(insn, 1, dst_b)
                src2 = self._op_read(insn, 2, dst_b)
                imm = insn.immediate(3) & 0xFF
                out_blocks = []
                for blk in range(dst_b // 128):
                    lo = blk * 128
                    hi128 = b.extract(lo + 127, lo, src1)
                    lo128 = b.extract(lo + 127, lo, src2)
                    comb = b.concat([hi128, lo128])  # 256 bits: [src1_lane, src2_lane]
                    shift_bits = imm * 8
                    if shift_bits >= 256:
                        out_blocks.append(b.bv_const(0, 128))
                    else:
                        shifted = b.lshr(comb, b.bv_const(shift_bits, 256))
                        out_blocks.append(b.extract(127, 0, shifted))
                self._op_write(insn, 0, _pack_lanes(b, out_blocks), vex=True)

            elif mn in (
                iced.Mnemonic.VPUNPCKLBW, iced.Mnemonic.VPUNPCKHBW,
                iced.Mnemonic.VPUNPCKLWD, iced.Mnemonic.VPUNPCKHWD,
                iced.Mnemonic.VPUNPCKLDQ, iced.Mnemonic.VPUNPCKHDQ,
                iced.Mnemonic.VPUNPCKLQDQ, iced.Mnemonic.VPUNPCKHQDQ,
            ):
                dst_b = self._op_bits(insn, 0)
                lw, is_hi = {
                    iced.Mnemonic.VPUNPCKLBW: (8, False),
                    iced.Mnemonic.VPUNPCKHBW: (8, True),
                    iced.Mnemonic.VPUNPCKLWD: (16, False),
                    iced.Mnemonic.VPUNPCKHWD: (16, True),
                    iced.Mnemonic.VPUNPCKLDQ: (32, False),
                    iced.Mnemonic.VPUNPCKHDQ: (32, True),
                    iced.Mnemonic.VPUNPCKLQDQ: (64, False),
                    iced.Mnemonic.VPUNPCKHQDQ: (64, True),
                }[mn]
                src1 = self._op_read(insn, 1, dst_b)
                src2 = self._op_read(insn, 2, dst_b)
                out_blocks = []
                for blk in range(dst_b // 128):
                    lo = blk * 128
                    l1 = _bv_lanes(b, b.extract(lo + 127, lo, src1), lw)
                    l2 = _bv_lanes(b, b.extract(lo + 127, lo, src2), lw)
                    half = len(l1) // 2
                    start = half if is_hi else 0
                    inter = []
                    for i in range(start, start + half):
                        inter.append(l1[i])
                        inter.append(l2[i])
                    out_blocks.append(_pack_lanes(b, inter))
                self._op_write(insn, 0, _pack_lanes(b, out_blocks), vex=True)

            elif mn == iced.Mnemonic.VPERM2I128:
                src1 = self._op_read(insn, 1, 256)
                src2 = self._op_read(insn, 2, 256)
                imm = insn.immediate(3) & 0xFF
                parts128 = [
                    b.extract(127, 0, src1),
                    b.extract(255, 128, src1),
                    b.extract(127, 0, src2),
                    b.extract(255, 128, src2),
                ]
                lo_sel = imm & 0x0F
                hi_sel = (imm >> 4) & 0x0F
                lo_out = b.bv_const(0, 128) if (lo_sel & 8) else parts128[lo_sel & 3]
                hi_out = b.bv_const(0, 128) if (hi_sel & 8) else parts128[hi_sel & 3]
                self._op_write(insn, 0, b.concat([hi_out, lo_out]), vex=True)

            elif mn == iced.Mnemonic.VPERMQ:
                src = self._op_read(insn, 1, 256)
                imm = insn.immediate(2) & 0xFF
                qs = _bv_lanes(b, src, 64)
                out_q = [qs[(imm >> (2 * i)) & 3] for i in range(4)]
                self._op_write(insn, 0, _pack_lanes(b, out_q), vex=True)

            elif mn == iced.Mnemonic.VPBLENDW:
                dst_b = self._op_bits(insn, 0)
                src1 = self._op_read(insn, 1, dst_b)
                src2 = self._op_read(insn, 2, dst_b)
                imm = insn.immediate(3) & 0xFF
                out_blocks = []
                for blk in range(dst_b // 128):
                    lo = blk * 128
                    l1 = _bv_lanes(b, b.extract(lo + 127, lo, src1), 16)
                    l2 = _bv_lanes(b, b.extract(lo + 127, lo, src2), 16)
                    blended = [l2[i] if ((imm >> i) & 1) else l1[i] for i in range(8)]
                    out_blocks.append(_pack_lanes(b, blended))
                self._op_write(insn, 0, _pack_lanes(b, out_blocks), vex=True)

            elif mn == iced.Mnemonic.VPSHUFD:
                dst_b = self._op_bits(insn, 0)
                src = self._op_read(insn, 1, dst_b)
                imm = insn.immediate(2) & 0xFF
                out_blocks = []
                for blk in range(dst_b // 128):
                    lo = blk * 128
                    ds = _bv_lanes(b, b.extract(lo + 127, lo, src), 32)
                    out_blocks.append(_pack_lanes(b, [ds[(imm >> (2 * i)) & 3] for i in range(4)]))
                self._op_write(insn, 0, _pack_lanes(b, out_blocks), vex=True)

            else:
                raise AssertionError(f"unsupported instruction in pixel_math SMT verifier: {insn}")

            ip = next_ip

        raise AssertionError(f"symbolic execution exceeded {max_steps} steps (possible infinite loop)")


# ===========================================================================
# Exact Symbolic Reference Specifications (in _BVBackend)
# ===========================================================================


def _bv_clamp_i32(b: _BVBackend, v: Any, lo: int, hi: int) -> Any:
    lo_bv = b.bv_const(lo, 32)
    hi_bv = b.bv_const(hi, 32)
    return b.ite(b.slt(v, lo_bv), lo_bv, b.ite(b.sgt(v, hi_bv), hi_bv, v))


def _bv_clamp_u8(b: _BVBackend, v: Any, lo: int, hi: int) -> Any:
    res = b.extract(7, 0, _bv_clamp_i32(b, v, lo, hi))
    if lo == 0 and hi == 255:
        b._clamp_u8_of[id(res)] = (res, v)
    return res


def _ref_affine_pixel(
    b: _BVBackend,
    spec: AffinePixelSpec,
    in_bytes: Sequence[Sequence[Any]],
    n: int,
) -> List[Any]:
    out: List[Any] = []
    for i in range(n):
        if spec.planar_in:
            px = [b.zext(in_bytes[j][i], 24) for j in range(spec.c_in)]
        else:
            src = in_bytes[0]
            px = [b.zext(src[i * spec.c_in + j], 24) for j in range(spec.c_in)]
        for k in range(spec.c_out):
            acc = b.bv_const(spec.biases[k], 32)
            for j in range(spec.c_in):
                c = spec.coeffs[k][j]
                if c == 0:
                    continue
                if c == 1:
                    acc = b.add(acc, px[j])
                elif c == -1:
                    acc = b.sub(acc, px[j])
                else:
                    acc = b.add(acc, b.mul(px[j], b.bv_const(c, 32)))
            shifted = b.ashr(acc, b.bv_const(spec.shifts[k], 32)) if spec.shifts[k] > 0 else acc
            if spec.wrap_u8:
                out.append(b.extract(7, 0, shifted))
            else:
                out.append(_bv_clamp_u8(b, shifted, spec.clamp_lo, spec.clamp_hi))
    return out


def _ref_swizzle4(b: _BVBackend, spec: Swizzle4Spec, src: Sequence[Any], n: int) -> List[Any]:
    out: List[Any] = []
    for i in range(n):
        base = i * 4
        for k in range(4):
            pk = spec.perm[k]
            out.append(b.bv_const(spec.const_vals[k], 8) if pk == -1 else src[base + pk])
    return out


def _ref_alpha_premul(b: _BVBackend, spec: AlphaPremulSpec, src: Sequence[Any], n: int) -> List[Any]:
    out: List[Any] = []
    al = spec.alpha_lane
    for i in range(n):
        base = i * 4
        a8 = src[base + al]
        a16 = b.zext(a8, 8)
        for k in range(4):
            if k == al:
                out.append(a8)
            else:
                x16 = b.zext(src[base + k], 8)
                p = b.mul(x16, a16)
                if spec.mode == "shift8":
                    t = b.add(p, b.bv_const(spec.bias, 16))
                    r = b.lshr(t, b.bv_const(8, 16))
                else:
                    t = b.add(p, b.bv_const(128, 16))
                    r = b.lshr(b.add(t, b.lshr(t, b.bv_const(8, 16))), b.bv_const(8, 16))
                out.append(b.extract(7, 0, r))
    return out


def _ref_scanline_filter(
    b: _BVBackend,
    spec: ScanlineFilterSpec,
    in_bytes: Sequence[Sequence[Any]],
    n: int,
) -> List[Any]:
    out: List[Any] = []
    if spec.mode == "add_wrap":
        s0, s1 = in_bytes[0], in_bytes[1]
        for i in range(n):
            out.append(b.add(s0[i], s1[i]))
    elif spec.mode == "sub_wrap":
        s0, s1 = in_bytes[0], in_bytes[1]
        for i in range(n):
            out.append(b.sub(s0[i], s1[i]))
    elif spec.mode in ("avg_floor_sub", "avg_floor_add"):
        s0, s1, s2 = in_bytes[0], in_bytes[1], in_bytes[2]
        for i in range(n):
            avg16 = b.lshr(b.add(b.zext(s1[i], 8), b.zext(s2[i], 8)), b.bv_const(1, 16))
            avg8 = b.extract(7, 0, avg16)
            out.append(b.sub(s0[i], avg8) if spec.mode == "avg_floor_sub" else b.add(s0[i], avg8))
    elif spec.mode == "fir2":
        s0 = in_bytes[0]
        for i in range(n):
            acc = b.bv_const(spec.bias, 32)
            if spec.coeff0 != 0:
                acc = b.add(acc, b.mul(b.zext(s0[i], 24), b.bv_const(spec.coeff0, 32)))
            if spec.coeff1 != 0:
                acc = b.add(acc, b.mul(b.zext(s0[i + spec.step], 24), b.bv_const(spec.coeff1, 32)))
            sh = b.ashr(acc, b.bv_const(spec.shift, 32)) if spec.shift > 0 else acc
            if spec.wrap_u8:
                out.append(b.extract(7, 0, sh))
            else:
                out.append(b.extract(7, 0, _bv_clamp_i32(b, sh, 0, 255)))
    return out


def _eval_row_factored(
    b: _BVBackend,
    M: Tuple[Tuple[int, ...], ...],
    row_plan: Sequence[Tuple[int, Optional[int], List[int], List[int]]],
    biases: Tuple[int, ...],
    shift: int,
    vec8: Sequence[Any],
) -> List[Any]:
    """Evaluate 8-point linear transform using symmetric row-pair factoring `E +/- O`."""
    res: List[Any] = [None] * 8

    def lin_comb(k: int, js: Sequence[int]) -> Any:
        acc = None
        for j in js:
            c = M[k][j] & 0xFFFFFFFF
            if c & 0x80000000:
                c -= 0x100000000
            if c == 0:
                continue
            if acc is None:
                if c == 1:
                    acc = vec8[j]
                elif c == -1:
                    acc = b.sub(b.bv_const(0, 32), vec8[j])
                else:
                    acc = b.mul(vec8[j], b.bv_const(c, 32))
            else:
                if c == 1:
                    acc = b.add(acc, vec8[j])
                elif c == -1:
                    acc = b.sub(acc, vec8[j])
                else:
                    acc = b.add(acc, b.mul(vec8[j], b.bv_const(c, 32)))
        return b.bv_const(0, 32) if acc is None else acc

    for k, k2, pjs, njs in row_plan:
        if k2 is None:
            v = lin_comb(k, pjs)
            if biases[k] != 0:
                v = b.add(v, b.bv_const(biases[k], 32))
            res[k] = b.ashr(v, b.bv_const(shift, 32)) if shift > 0 else v
        else:
            e = lin_comb(k, pjs)
            o = lin_comb(k, njs)
            v1 = b.add(e, o)
            v2 = b.sub(e, o)
            if biases[k] != 0:
                v1 = b.add(v1, b.bv_const(biases[k], 32))
            if biases[k2] != 0:
                v2 = b.add(v2, b.bv_const(biases[k2], 32))
            res[k] = b.ashr(v1, b.bv_const(shift, 32)) if shift > 0 else v1
            res[k2] = b.ashr(v2, b.bv_const(shift, 32)) if shift > 0 else v2
    return res


def _verify_factored_1d_equiv(
    b: _BVBackend,
    M: Tuple[Tuple[int, ...], ...],
    row_plan: Sequence[Tuple[int, Optional[int], List[int], List[int]]],
    biases: Tuple[int, ...],
    shift: int,
    tag: str,
) -> str:
    """Prove `forall x in BV32^8: factored(x) == canonical_sum(x)` via ring congruence!

    Decomposes cleanly into:
      1) Per-term negation identity: `forall x: BV32. -(c * x) == (-c) * x` (for each negated coeff)
      2) Ring sum identity over fresh `t_0..t_7: BV32`:
         `((sum_{pjs} t_j) + (sum_{njs} t_j) + b) == (sum_j t_j + b)` and
         `((sum_{pjs} t_j) - (sum_{njs} t_j) + b2) == (sum_j (±t_j) + b2)`.
    By first-order congruence this proves `forall x in BV32^8: factored(x) == canonical_sum(x)`
    with ZERO unproved steps in <5 ms!
    """
    ts = [b.bv_var(f"_f1d_{tag}_{j}", 32) for j in range(8)]
    x_neg = b.bv_var(f"_f1d_{tag}_xneg", 32)
    checked_neg_cs = set()

    for k, k2, pjs, njs in row_plan:
        # Verify per-term sign identity for all entries in row k / k2
        if k2 is not None:
            for j in njs:
                c = M[k][j] & 0xFFFFFFFF
                c2 = M[k2][j] & 0xFFFFFFFF
                if (c, c2) not in checked_neg_cs:
                    checked_neg_cs.add((c, c2))
                    st = b.check_unsat(b.ne(b.sub(b.bv_const(0, 32), b.mul(x_neg, b.bv_const(c, 32))),
                                            b.mul(x_neg, b.bv_const(c2, 32))))
                    if st != "unsat":
                        return st
            # Verify k2's pjs match k's pjs and zeros match zeros
            for j in range(8):
                if j in pjs:
                    if (M[k][j] & 0xFFFFFFFF) != (M[k2][j] & 0xFFFFFFFF):
                        return "sat"
                elif j not in njs:
                    if (M[k][j] & 0xFFFFFFFF) != 0 or (M[k2][j] & 0xFFFFFFFF) != 0:
                        return "sat"

        def sum_subset(js: Sequence[int]) -> Any:
            acc = None
            for j in js:
                acc = ts[j] if acc is None else b.add(acc, ts[j])
            return b.bv_const(0, 32) if acc is None else acc

        if k2 is None:
            # Verify non-pjs entries in row k are zero
            for j in range(8):
                if j not in pjs and (M[k][j] & 0xFFFFFFFF) != 0:
                    return "sat"
            lhs = b.add(sum_subset(pjs), b.bv_const(biases[k], 32))
            rhs = b.bv_const(biases[k], 32)
            for j in range(8):
                if j in pjs:
                    rhs = b.add(rhs, ts[j])
            st = b.check_unsat(b.ne(lhs, rhs))
            if st != "unsat":
                return st
        else:
            e = sum_subset(pjs)
            o = sum_subset(njs)
            lhs1 = b.add(b.add(e, o), b.bv_const(biases[k], 32))
            lhs2 = b.add(b.sub(e, o), b.bv_const(biases[k2], 32))
            rhs1 = b.bv_const(biases[k], 32)
            rhs2 = b.bv_const(biases[k2], 32)
            for j in range(8):
                if j in pjs:
                    rhs1 = b.add(rhs1, ts[j])
                    rhs2 = b.add(rhs2, ts[j])
                elif j in njs:
                    rhs1 = b.add(rhs1, ts[j])
                    rhs2 = b.add(rhs2, b.sub(b.bv_const(0, 32), ts[j]))
            st = b.check_unsat(b.bor(b.ne(lhs1, rhs1), b.ne(lhs2, rhs2)))
            if st != "unsat":
                return st
    return "unsat"


def _ref_linear_transform_8(
    b: _BVBackend,
    spec: LinearTransform8Spec,
    in_bytes: Sequence[Any],
    n_blocks: int,
    *,
    use_factored: bool = False,
) -> List[Any]:
    """Exact byte-level symbolic reference for 1D 8-point or 2D 8x8 linear transform."""
    M = spec.matrix
    row_plan = _find_symmetric_row_pairs(M) if use_factored else None
    in_eb = spec.in_bits // 8

    def read_elem(idx: int) -> Any:
        off = idx * in_eb
        raw = b.concat([in_bytes[off + k] for k in range(in_eb - 1, -1, -1)])
        return b.sext(raw, 32 - spec.in_bits) if spec.in_bits < 32 else raw

    def emit_elem(val32: Any, out_list: List[Any]) -> None:
        if spec.out_bits == 8:
            out_list.append(_bv_clamp_u8(b, val32, 0, 255))
        elif spec.out_bits == 16:
            v16 = _sat_i32_to_i16(b, val32) if spec.clamp_out else b.extract(15, 0, val32)
            out_list.append(b.extract(7, 0, v16))
            out_list.append(b.extract(15, 8, v16))
        else:
            for k in range(4):
                out_list.append(b.extract(8 * k + 7, 8 * k, val32))

    out: List[Any] = []
    if spec.separable_2d:
        for blk in range(n_blocks):
            base = blk * 64
            X = [[read_elem(base + r * 8 + c) for c in range(8)] for r in range(8)]
            T: List[List[Any]] = [[None] * 8 for _ in range(8)]
            for r in range(8):
                if row_plan is not None:
                    T[r] = _eval_row_factored(b, M, row_plan, spec.row_bias, spec.row_shift, X[r])
                else:
                    for k in range(8):
                        acc = b.bv_const(spec.row_bias[k], 32)
                        for j in range(8):
                            c = M[k][j]
                            if c != 0:
                                acc = b.add(acc, b.mul(X[r][j], b.bv_const(c, 32)))
                        T[r][k] = b.ashr(acc, b.bv_const(spec.row_shift, 32)) if spec.row_shift > 0 else acc
            Y: List[List[Any]] = [[None] * 8 for _ in range(8)]
            for c in range(8):
                col_t = [T[j][c] for j in range(8)]
                if row_plan is not None:
                    col_y = _eval_row_factored(b, M, row_plan, spec.col_bias, spec.col_shift, col_t)
                    for k in range(8):
                        Y[k][c] = col_y[k]
                else:
                    for k in range(8):
                        acc = b.bv_const(spec.col_bias[k], 32)
                        for j in range(8):
                            cm = M[k][j]
                            if cm != 0:
                                acc = b.add(acc, b.mul(col_t[j], b.bv_const(cm, 32)))
                        Y[k][c] = b.ashr(acc, b.bv_const(spec.col_shift, 32)) if spec.col_shift > 0 else acc
            for k in range(8):
                for c in range(8):
                    emit_elem(Y[k][c], out)
    else:
        for blk in range(n_blocks):
            base = blk * 8
            x = [read_elem(base + j) for j in range(8)]
            for k in range(8):
                acc = b.bv_const(spec.row_bias[k], 32)
                for j in range(8):
                    c = M[k][j]
                    if c != 0:
                        acc = b.add(acc, b.mul(x[j], b.bv_const(c, 32)))
                v = b.ashr(acc, b.bv_const(spec.row_shift, 32)) if spec.row_shift > 0 else acc
                emit_elem(v, out)
    return out


# ===========================================================================
# Dual-Solver Verification Runners
# ===========================================================================


def _check_dual_cases(
    prop_name: str,
    cases: Sequence[Any],
    check_fn: Callable[[_BVBackend, Any], str],
    meta: dict,
) -> DualSmtResult:
    if not cases:
        raise ValueError("verification requires at least one case")
    t0 = time.perf_counter()
    bz_all = "unsat"
    z3_all = "unsat"
    failed_case = None
    for case in cases:
        for cls in (_BitwuzlaBackend, _Z3Backend):
            bk = None
            try:
                bk = cls()
                st = check_fn(bk, case)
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


def _check_outputs_and_abi(
    b: _BVBackend,
    mach: _HardenedSymMachine,
    dst_bytes: Sequence[Any],
    ref_bytes: Sequence[Any],
    *,
    chunk_size: int = 0,
) -> str:
    """Verify callee-saved registers + exact byte equality against reference."""
    assert len(dst_bytes) == len(ref_bytes)
    abi_bad = b.bool_const(False)
    for r in _CALLEE_SAVED:
        abi_bad = b.bor(abi_bad, b.ne(mach.gprs[r], mach.callee_init[r]))
    if _const_bool(abi_bad) is not False:
        st = b.check_unsat(abi_bad)
        if st != "unsat":
            return st

    def _byte_ne(got: Any, exp: Any) -> Any:
        # Sound first-order congruence for vpackuswb(vpackssdw(x)) == clamp_u8(x):
        # Checked only when the inner 32-bit BV term is structurally identical, AND
        # accompanied by the universal lemma check `forall w: BV32. pack(w) == clamp(w)`.
        pk = b._pack_u8_of.get(id(got))
        cl = b._clamp_u8_of.get(id(exp))
        if pk is not None and pk[0] is got and cl is not None and cl[0] is exp and pk[1] is cl[1]:
            nonlocal need_pack_lemma
            need_pack_lemma = True
            return b.bool_const(False)
        return b.ne(got, exp)

    need_pack_lemma = False
    if chunk_size > 0 and len(dst_bytes) > chunk_size:
        for off in range(0, len(dst_bytes), chunk_size):
            bad = b.bool_const(False)
            for got, exp in zip(dst_bytes[off : off + chunk_size], ref_bytes[off : off + chunk_size]):
                bad = b.bor(bad, _byte_ne(got, exp))
            st = b.check_unsat(bad)
            if st != "unsat":
                return st
    else:
        bad = b.bool_const(False)
        for got, exp in zip(dst_bytes, ref_bytes):
            bad = b.bor(bad, _byte_ne(got, exp))
        st = b.check_unsat(bad)
        if st != "unsat":
            return st

    if need_pack_lemma:
        w = b.bv_var("__univ_pack_w32", 32)
        pack_w = _sat_i16_to_u8(b, _sat_i32_to_i16(b, w))
        clamp_w = b.extract(7, 0, _bv_clamp_i32(b, w, 0, 255))
        return b.check_unsat(b.ne(pack_w, clamp_w))
    return "unsat"


def verify_pixel_kernel(
    kernel: PixelKernel,
    spec: PixelSpec,
    lengths: Optional[Sequence[int]] = None,
    *,
    check_inplace: bool = False,
) -> DualSmtResult:
    """Hardened Bitwuzla + Z3 decoded machine-code verification for any PixelSpec."""
    if lengths is None:
        if isinstance(spec, LinearTransform8Spec):
            lengths = (0, 1, 2)
        elif isinstance(spec, ScanlineFilterSpec) and spec.mode in (
            "add_wrap", "sub_wrap", "avg_floor_sub", "avg_floor_add",
        ):
            lengths = (0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 97, 128, 129)
        else:
            lengths = (0, 1, 7, 8, 9, 15, 16, 17)

    cases: List[Tuple[int, bool]] = [(n, False) for n in lengths]
    if check_inplace:
        cases.extend((n, True) for n in lengths)

    def _run_case(b: _BVBackend, case: Tuple[int, bool]) -> str:
        n, inplace = case

        if isinstance(spec, AffinePixelSpec):
            dst_sz = n * spec.c_out
            dst_base = _UNALIGNED_BASES[0]
            if inplace and spec.c_in == 1 and spec.c_out == 1:
                sb = _UNALIGNED_BASES[1]
                sdata = [b.bv_var(f"src_{i}", 8) for i in range(n * spec.c_in)]
                dst_reg = _MemRegion(sb, list(sdata), writable=True, name="inplace")
                regions = [dst_reg]
                in_lists = [sdata]
                init_gprs = {
                    "rdi": b.bv_const(sb, 64),
                    "rsi": b.bv_const(sb, 64),
                    "rdx": b.bv_const(n, 64),
                }
            else:
                dst_data = [b.bv_var(f"dst_init_{i}", 8) for i in range(dst_sz)]
                dst_reg = _MemRegion(dst_base, dst_data, writable=True, name="dst")
                regions = [dst_reg]
                in_lists = []

                if spec.planar_in:
                    arg_regs = ["rsi", "rdx", "rcx", "r8"][: spec.c_in]
                    n_reg = {1: "rdx", 2: "rcx", 3: "r8", 4: "r9"}[spec.c_in]
                    init_gprs = {"rdi": b.bv_const(dst_base, 64), n_reg: b.bv_const(n, 64)}
                    for j in range(spec.c_in):
                        sb = _UNALIGNED_BASES[1 + j]
                        sdata = [b.bv_var(f"in{j}_{i}", 8) for i in range(n)]
                        in_lists.append(sdata)
                        regions.append(_MemRegion(sb, sdata, writable=False, name=f"in{j}"))
                        init_gprs[arg_regs[j]] = b.bv_const(sb, 64)
                else:
                    sb = _UNALIGNED_BASES[1]
                    sdata = [b.bv_var(f"src_{i}", 8) for i in range(n * spec.c_in)]
                    in_lists.append(sdata)
                    regions.append(_MemRegion(sb, sdata, writable=False, name="src"))
                    init_gprs = {
                        "rdi": b.bv_const(dst_base, 64),
                        "rsi": b.bv_const(sb, 64),
                        "rdx": b.bv_const(n, 64),
                    }

            mach = _HardenedSymMachine(b, kernel.code_bytes, init_gprs, regions)
            mach.run()
            ref = _ref_affine_pixel(b, spec, in_lists, n)
            return _check_outputs_and_abi(b, mach, dst_reg.data, ref)

        if isinstance(spec, (Swizzle4Spec, AlphaPremulSpec)):
            sz = n * 4
            sdata = [b.bv_var(f"src_{i}", 8) for i in range(sz)]
            if inplace:
                base = _UNALIGNED_BASES[1]
                reg = _MemRegion(base, list(sdata), writable=True, name="inplace")
                regions = [reg]
                init_gprs = {
                    "rdi": b.bv_const(base, 64),
                    "rsi": b.bv_const(base, 64),
                    "rdx": b.bv_const(n, 64),
                }
                dst_reg = reg
            else:
                db, sb = _UNALIGNED_BASES[0], _UNALIGNED_BASES[1]
                dst_reg = _MemRegion(db, [b.bv_var(f"dst_init_{i}", 8) for i in range(sz)], writable=True, name="dst")
                src_reg = _MemRegion(sb, sdata, writable=False, name="src")
                regions = [dst_reg, src_reg]
                init_gprs = {
                    "rdi": b.bv_const(db, 64),
                    "rsi": b.bv_const(sb, 64),
                    "rdx": b.bv_const(n, 64),
                }
            mach = _HardenedSymMachine(b, kernel.code_bytes, init_gprs, regions)
            mach.run()
            ref = (
                _ref_swizzle4(b, spec, sdata, n)
                if isinstance(spec, Swizzle4Spec)
                else _ref_alpha_premul(b, spec, sdata, n)
            )
            return _check_outputs_and_abi(b, mach, dst_reg.data, ref)

        if isinstance(spec, ScanlineFilterSpec):
            db = _UNALIGNED_BASES[0]
            dst_reg = _MemRegion(db, [b.bv_var(f"dst_init_{i}", 8) for i in range(n)], writable=True, name="dst")
            regions = [dst_reg]
            in_lists = []
            if spec.mode == "fir2":
                sb = _UNALIGNED_BASES[1]
                sdata = [b.bv_var(f"src_{i}", 8) for i in range(n + spec.step)]
                in_lists.append(sdata)
                regions.append(_MemRegion(sb, sdata, writable=False, name="src"))
                init_gprs = {"rdi": b.bv_const(db, 64), "rsi": b.bv_const(sb, 64), "rdx": b.bv_const(n, 64)}
            elif spec.mode in ("add_wrap", "sub_wrap"):
                if inplace:
                    s0 = [b.bv_var(f"src0_{i}", 8) for i in range(n)]
                    s1 = [b.bv_var(f"src1_{i}", 8) for i in range(n)]
                    in_lists = [s0, s1]
                    dst_reg = _MemRegion(_UNALIGNED_BASES[1], list(s0), writable=True, name="inplace")
                    regions = [
                        dst_reg,
                        _MemRegion(_UNALIGNED_BASES[2], s1, writable=False, name="src1"),
                    ]
                    init_gprs = {
                        "rdi": b.bv_const(_UNALIGNED_BASES[1], 64),
                        "rsi": b.bv_const(_UNALIGNED_BASES[1], 64),
                        "rdx": b.bv_const(_UNALIGNED_BASES[2], 64),
                        "rcx": b.bv_const(n, 64),
                    }
                else:
                    for j, rg in enumerate(("rsi", "rdx")):
                        sb = _UNALIGNED_BASES[1 + j]
                        sdata = [b.bv_var(f"src{j}_{i}", 8) for i in range(n)]
                        in_lists.append(sdata)
                        regions.append(_MemRegion(sb, sdata, writable=False, name=f"src{j}"))
                    init_gprs = {
                        "rdi": b.bv_const(db, 64),
                        "rsi": b.bv_const(_UNALIGNED_BASES[1], 64),
                        "rdx": b.bv_const(_UNALIGNED_BASES[2], 64),
                        "rcx": b.bv_const(n, 64),
                    }
            else:
                for j in range(3):
                    sb = _UNALIGNED_BASES[1 + j]
                    sdata = [b.bv_var(f"src{j}_{i}", 8) for i in range(n)]
                    in_lists.append(sdata)
                    regions.append(_MemRegion(sb, sdata, writable=False, name=f"src{j}"))
                init_gprs = {
                    "rdi": b.bv_const(db, 64),
                    "rsi": b.bv_const(_UNALIGNED_BASES[1], 64),
                    "rdx": b.bv_const(_UNALIGNED_BASES[2], 64),
                    "rcx": b.bv_const(_UNALIGNED_BASES[3], 64),
                    "r8": b.bv_const(n, 64),
                }
            mach = _HardenedSymMachine(b, kernel.code_bytes, init_gprs, regions)
            mach.run()
            ref = _ref_scanline_filter(b, spec, in_lists, n)
            return _check_outputs_and_abi(b, mach, dst_reg.data, ref)

        if isinstance(spec, LinearTransform8Spec):
            elems = (64 if spec.separable_2d else 8) * n
            in_sz = elems * (spec.in_bits // 8)
            out_sz = elems * (spec.out_bits // 8)
            db, sb = _UNALIGNED_BASES[0], _UNALIGNED_BASES[1]
            sdata = [b.bv_var(f"in_{i}", 8) for i in range(in_sz)]
            if inplace and in_sz == out_sz:
                reg = _MemRegion(sb, list(sdata), writable=True, name="inplace")
                regions = [reg]
                dst_reg = reg
                init_gprs = {"rdi": b.bv_const(sb, 64), "rsi": b.bv_const(sb, 64), "rdx": b.bv_const(n, 64)}
            else:
                dst_reg = _MemRegion(db, [b.bv_var(f"dst_init_{i}", 8) for i in range(out_sz)], writable=True, name="dst")
                src_reg = _MemRegion(sb, sdata, writable=False, name="src")
                regions = [dst_reg, src_reg]
                init_gprs = {"rdi": b.bv_const(db, 64), "rsi": b.bv_const(sb, 64), "rdx": b.bv_const(n, 64)}
            mach = _HardenedSymMachine(b, kernel.code_bytes, init_gprs, regions)
            mach.run()
            if spec.separable_2d:
                # Sound two-theorem congruence proof:
                # 1) Prove forall x in BV32^8: factored 1D row & col operators == canonical sum!
                # 2) Prove decoded machine code == factored 2D composition!
                row_plan = _find_symmetric_row_pairs(spec.matrix)
                st1 = _verify_factored_1d_equiv(b, spec.matrix, row_plan, spec.row_bias, spec.row_shift, "row")
                if st1 != "unsat":
                    return st1
                st2 = _verify_factored_1d_equiv(b, spec.matrix, row_plan, spec.col_bias, spec.col_shift, "col")
                if st2 != "unsat":
                    return st2
                ref = _ref_linear_transform_8(b, spec, sdata, n, use_factored=True)
            else:
                ref = _ref_linear_transform_8(b, spec, sdata, n, use_factored=False)
            # Check row-by-row (exact equivalence: All_r UNSAT(bad_r) <=> UNSAT(Or_r bad_r))
            chunk = 8 * (spec.out_bits // 8)
            return _check_outputs_and_abi(b, mach, dst_reg.data, ref, chunk_size=chunk)

        raise ValueError(f"unsupported PixelSpec: {spec!r}")

    return _check_dual_cases(
        f"pixel_math_decoded:{kernel.symbol}",
        cases,
        _run_case,
        {
            "symbol": kernel.symbol,
            "family": kernel.family,
            "lengths": list(lengths),
            "check_inplace": check_inplace,
            "unaligned_bases": [hex(x) for x in _UNALIGNED_BASES],
            "symbolic_init_regs": True,
            "symbolic_init_ymms": True,
        },
    )


def verify_div255_exact_identity() -> DualSmtResult:
    """Bitwuzla + Z3 proof that `((x*a + 128) + ((x*a + 128) >> 8)) >> 8 == (x*a + 127) / 255`
    for ALL 65,536 (x, a) in [0, 255]^2!"""
    def _check(b: _BVBackend, _case: int) -> str:
        x = b.zext(b.bv_var("x", 8), 16)
        a = b.zext(b.bv_var("a", 8), 16)
        p = b.mul(x, a)
        t = b.add(p, b.bv_const(128, 24))
        fast = b.lshr(b.add(t, b.lshr(t, b.bv_const(8, 24))), b.bv_const(8, 24))
        # Exact division check without bvudiv: fast * 255 <= p + 127 < (fast + 1) * 255
        num = b.add(p, b.bv_const(127, 24))
        lo_ok = b.ule(b.mul(fast, b.bv_const(255, 24)), num)
        hi_ok = b.ult(num, b.mul(b.add(fast, b.bv_const(1, 24)), b.bv_const(255, 24)))
        return b.check_unsat(b.bnot(b.band(lo_ok, hi_ok)))

    return _check_dual_cases("exact_div255_identity_all_65536", [0], _check, {})


def verify_vpack_clamp_u8_identity() -> DualSmtResult:
    """Bitwuzla + Z3 proof that `vpackuswb(vpackssdw(x)) == clamp(x, 0, 255)` for ALL 2^32 i32!"""
    def _check(b: _BVBackend, _case: int) -> str:
        x = b.bv_var("x", 32)
        packed = _sat_i16_to_u8(b, _sat_i32_to_i16(b, x))
        clamped = b.extract(7, 0, _bv_clamp_i32(b, x, 0, 255))
        return b.check_unsat(b.ne(packed, clamped))

    return _check_dual_cases("vpackssdw_vpackuswb_clamp_all_i32", [0], _check, {})
