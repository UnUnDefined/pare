"""Dual-solver (Bitwuzla + Z3) symbolic x86-64 machine-code verifier.

Decodes the actual assembled x86-64 machine-code bytes with ``iced-x86`` and
symbolically executes every instruction on BOTH ``Bitwuzla`` and ``Z3``
independently. Verification succeeds ONLY when:
  1. Both Bitwuzla and Z3 independently return ``UNSAT`` on the negated
     functional equivalence property.
  2. Every memory access is strictly in-bounds (proving zero guard-page reads
     or buffer overflows).
  3. All SysV callee-saved registers and ``rsp`` are preserved on every ``ret``.
  4. ``vzeroupper`` is executed on every exit path that touched 256-bit YMM state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import bitwuzla as bz
import iced_x86 as iced
import z3

from .detector import AsciiPredicate
from .synth import SynthesizedKernel, compile_ascii_nibble_luts


@dataclass(frozen=True)
class DualSmtResult:
    property_name: str
    bitwuzla_status: str  # "unsat" | "sat" | "unknown" | "error"
    z3_status: str  # "unsat" | "sat" | "unknown" | "error"
    verified: bool
    elapsed_ms: float
    details: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Unified Bit-Vector Backend (Z3 + Bitwuzla)
# ---------------------------------------------------------------------------

class _BVBackend:
    name: str = "base"

    def bv_const(self, val: int, bits: int) -> Any: ...
    def bv_var(self, name: str, bits: int) -> Any: ...
    def bool_const(self, val: bool) -> Any: ...
    def bool_var(self, name: str) -> Any: ...
    def bv_width(self, a: Any) -> int: ...
    def add(self, a: Any, b: Any) -> Any: ...
    def sub(self, a: Any, b: Any) -> Any: ...
    def mul(self, a: Any, b: Any) -> Any: ...
    def bvand(self, a: Any, b: Any) -> Any: ...
    def bvor(self, a: Any, b: Any) -> Any: ...
    def bvxor(self, a: Any, b: Any) -> Any: ...
    def bvnot(self, a: Any) -> Any: ...
    def lshr(self, a: Any, b: Any) -> Any: ...
    def shl(self, a: Any, b: Any) -> Any: ...
    def zext(self, a: Any, extra_bits: int) -> Any: ...
    def extract(self, hi: int, lo: int, a: Any) -> Any: ...
    def concat(self, parts: Sequence[Any]) -> Any: ...
    def eq(self, a: Any, b: Any) -> Any: ...
    def ne(self, a: Any, b: Any) -> Any: ...
    def ult(self, a: Any, b: Any) -> Any: ...
    def ule(self, a: Any, b: Any) -> Any: ...
    def uge(self, a: Any, b: Any) -> Any: ...
    def band(self, a: Any, b: Any) -> Any: ...
    def bor(self, a: Any, b: Any) -> Any: ...
    def bnot(self, a: Any) -> Any: ...
    def ite(self, cond: Any, t: Any, f: Any) -> Any: ...
    def check_unsat(self, formula: Any) -> str: ...


class _FoldMixin:
    """Constant-folding wrapper so concrete loop counters never trigger SMT calls."""

    def add(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bv_const(ca + cb, self.bv_width(a))
        return super().add(a, b)

    def sub(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bv_const(ca - cb, self.bv_width(a))
        return super().sub(a, b)

    def bvand(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bv_const(ca & cb, self.bv_width(a))
        return super().bvand(a, b)

    def bvor(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bv_const(ca | cb, self.bv_width(a))
        return super().bvor(a, b)

    def bvxor(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bv_const(ca ^ cb, self.bv_width(a))
        return super().bvxor(a, b)

    def lshr(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            w = self.bv_width(a)
            return self.bv_const((ca >> cb) if cb < w else 0, w)
        return super().lshr(a, b)

    def shl(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            w = self.bv_width(a)
            return self.bv_const((ca << cb) if cb < w else 0, w)
        return super().shl(a, b)

    def zext(self, a: Any, extra_bits: int) -> Any:
        if extra_bits == 0:
            return a
        ca = _const_bv_int(a)
        if ca is not None:
            return self.bv_const(ca, self.bv_width(a) + extra_bits)
        return super().zext(a, extra_bits)

    def extract(self, hi: int, lo: int, a: Any) -> Any:
        ca = _const_bv_int(a)
        if ca is not None:
            w = hi - lo + 1
            return self.bv_const((ca >> lo) & ((1 << w) - 1), w)
        return super().extract(hi, lo, a)

    def eq(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bool_const(ca == cb)
        return super().eq(a, b)

    def ne(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bool_const(ca != cb)
        return super().ne(a, b)

    def ult(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bool_const(ca < cb)
        return super().ult(a, b)

    def ule(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bool_const(ca <= cb)
        return super().ule(a, b)

    def uge(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bv_int(a), _const_bv_int(b)
        if ca is not None and cb is not None:
            return self.bool_const(ca >= cb)
        return super().uge(a, b)

    def band(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bool(a), _const_bool(b)
        if ca is False or cb is False:
            return self.bool_const(False)
        if ca is True:
            return b
        if cb is True:
            return a
        return super().band(a, b)

    def bor(self, a: Any, b: Any) -> Any:
        ca, cb = _const_bool(a), _const_bool(b)
        if ca is True or cb is True:
            return self.bool_const(True)
        if ca is False:
            return b
        if cb is False:
            return a
        return super().bor(a, b)

    def bnot(self, a: Any) -> Any:
        ca = _const_bool(a)
        if ca is not None:
            return self.bool_const(not ca)
        return super().bnot(a)

    def ite(self, cond: Any, t: Any, f: Any) -> Any:
        cc = _const_bool(cond)
        if cc is True:
            return t
        if cc is False:
            return f
        return super().ite(cond, t, f)


class _Z3RawBackend(_BVBackend):
    name = "z3"

    def bv_width(self, a: Any) -> int:
        return a.size()

    def bv_const(self, val: int, bits: int) -> Any:
        return z3.BitVecVal(val & ((1 << bits) - 1), bits)

    def bv_var(self, name: str, bits: int) -> Any:
        return z3.BitVec(name, bits)

    def bool_const(self, val: bool) -> Any:
        return z3.BoolVal(val)

    def bool_var(self, name: str) -> Any:
        return z3.Bool(name)

    def add(self, a: Any, b: Any) -> Any:
        return a + b

    def sub(self, a: Any, b: Any) -> Any:
        return a - b

    def mul(self, a: Any, b: Any) -> Any:
        return a * b

    def bvand(self, a: Any, b: Any) -> Any:
        return a & b

    def bvor(self, a: Any, b: Any) -> Any:
        return a | b

    def bvxor(self, a: Any, b: Any) -> Any:
        return a ^ b

    def bvnot(self, a: Any) -> Any:
        return ~a

    def lshr(self, a: Any, b: Any) -> Any:
        return z3.LShR(a, b)

    def shl(self, a: Any, b: Any) -> Any:
        return a << b

    def zext(self, a: Any, extra_bits: int) -> Any:
        return z3.ZeroExt(extra_bits, a) if extra_bits > 0 else a

    def extract(self, hi: int, lo: int, a: Any) -> Any:
        return z3.Extract(hi, lo, a)

    def concat(self, parts: Sequence[Any]) -> Any:
        if len(parts) == 1:
            return parts[0]
        return z3.Concat(*parts)

    def eq(self, a: Any, b: Any) -> Any:
        return a == b

    def ne(self, a: Any, b: Any) -> Any:
        return a != b

    def ult(self, a: Any, b: Any) -> Any:
        return z3.ULT(a, b)

    def ule(self, a: Any, b: Any) -> Any:
        return z3.ULE(a, b)

    def uge(self, a: Any, b: Any) -> Any:
        return z3.UGE(a, b)

    def band(self, a: Any, b: Any) -> Any:
        return z3.And(a, b)

    def bor(self, a: Any, b: Any) -> Any:
        return z3.Or(a, b)

    def bnot(self, a: Any) -> Any:
        return z3.Not(a)

    def ite(self, cond: Any, t: Any, f: Any) -> Any:
        return z3.If(cond, t, f)

    def check_unsat(self, formula: Any) -> str:
        s = z3.Solver()
        s.add(formula)
        r = s.check()
        if r == z3.unsat:
            return "unsat"
        if r == z3.sat:
            return "sat"
        return "unknown"


class _Z3Backend(_FoldMixin, _Z3RawBackend):
    pass


class _BitwuzlaRawBackend(_BVBackend):
    name = "bitwuzla"

    def __init__(self) -> None:
        self.tm = bz.TermManager()
        self._sorts: Dict[int, Any] = {}
        self._bool_sort = self.tm.mk_bool_sort()

    def bv_width(self, a: Any) -> int:
        return a.sort().bv_size()

    def _sort(self, bits: int) -> Any:
        s = self._sorts.get(bits)
        if s is None:
            s = self.tm.mk_bv_sort(bits)
            self._sorts[bits] = s
        return s

    def bv_const(self, val: int, bits: int) -> Any:
        mask = (1 << bits) - 1
        v = val & mask
        if bits <= 64:
            return self.tm.mk_bv_value(self._sort(bits), v)
        return self.tm.mk_bv_value(self._sort(bits), f"{v:x}", 16)

    def bv_var(self, name: str, bits: int) -> Any:
        return self.tm.mk_const(self._sort(bits), name)

    def bool_const(self, val: bool) -> Any:
        return self.tm.mk_true() if val else self.tm.mk_false()

    def bool_var(self, name: str) -> Any:
        return self.tm.mk_const(self._bool_sort, name)

    def add(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_ADD, [a, b])

    def sub(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_SUB, [a, b])

    def mul(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_MUL, [a, b])

    def bvand(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_AND, [a, b])

    def bvor(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_OR, [a, b])

    def bvxor(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_XOR, [a, b])

    def bvnot(self, a: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_NOT, [a])

    def lshr(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_SHR, [a, b])

    def shl(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_SHL, [a, b])

    def zext(self, a: Any, extra_bits: int) -> Any:
        if extra_bits == 0:
            return a
        return self.tm.mk_term(bz.Kind.BV_ZERO_EXTEND, [a], [extra_bits])

    def extract(self, hi: int, lo: int, a: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_EXTRACT, [a], [hi, lo])

    def concat(self, parts: Sequence[Any]) -> Any:
        acc = parts[0]
        for p in parts[1:]:
            acc = self.tm.mk_term(bz.Kind.BV_CONCAT, [acc, p])
        return acc

    def eq(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.EQUAL, [a, b])

    def ne(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.DISTINCT, [a, b])

    def ult(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_ULT, [a, b])

    def ule(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_ULE, [a, b])

    def uge(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.BV_UGE, [a, b])

    def band(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.AND, [a, b])

    def bor(self, a: Any, b: Any) -> Any:
        return self.tm.mk_term(bz.Kind.OR, [a, b])

    def bnot(self, a: Any) -> Any:
        return self.tm.mk_term(bz.Kind.NOT, [a])

    def ite(self, cond: Any, t: Any, f: Any) -> Any:
        return self.tm.mk_term(bz.Kind.ITE, [cond, t, f])

    def check_unsat(self, formula: Any) -> str:
        solver = bz.Bitwuzla(self.tm)
        solver.assert_formula(formula)
        r = solver.check_sat()
        if r == bz.Result.UNSAT:
            return "unsat"
        if r == bz.Result.SAT:
            return "sat"
        return "unknown"


class _BitwuzlaBackend(_FoldMixin, _BitwuzlaRawBackend):
    pass


def _run_isolated_backend(
    backend_cls: type,
    fn: Callable[[_BVBackend], Dict[str, Any]],
    *,
    max_signal_retries: int = 2,
) -> Dict[str, Any]:
    """Run a Bitwuzla/Z3 solve inside a short-lived forked child (fail-closed, S7L).

    Isolates the caller (compiler driver / test runner) from native solver heap
    state or transient signals (e.g. Bitwuzla SIGSEGV/SIGABRT). Retries only on
    OS signal termination; never retries on SAT, UNKNOWN, or Python exceptions,
    and always fails closed with status='error' if signals persist.
    """
    if not hasattr(os, "fork"):
        try:
            return fn(backend_cls())
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    last_sig = 0
    for _ in range(max_signal_retries + 1):
        sys.stdout.flush()
        sys.stderr.flush()
        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r_fd)
            try:
                payload = fn(backend_cls())
            except Exception as exc:
                payload = {"status": "error", "error": str(exc)}
            try:
                data = json.dumps(payload).encode("utf8")
                view = memoryview(data)
                written = 0
                while written < len(data):
                    written += os.write(w_fd, view[written:])
            finally:
                os.close(w_fd)
            os._exit(0)
        os.close(w_fd)
        chunks = []
        try:
            while True:
                buf = os.read(r_fd, 65536)
                if not buf:
                    break
                chunks.append(buf)
        finally:
            os.close(r_fd)
        _, wstatus = os.waitpid(pid, 0)
        if os.WIFSIGNALED(wstatus):
            last_sig = os.WTERMSIG(wstatus)
            continue
        raw = b"".join(chunks)
        if os.WIFEXITED(wstatus) and os.WEXITSTATUS(wstatus) == 0 and raw:
            return json.loads(raw.decode("utf8"))
        return {
            "status": "error",
            "error": f"{backend_cls.name} worker exited abnormally (status={wstatus})",
        }
    return {
        "status": "error",
        "error": f"{backend_cls.name} worker terminated by signal {last_sig}",
    }


def _run_dual(
    property_name: str,
    build_negated_goal: Callable[[_BVBackend], Tuple[Any, dict]],
) -> DualSmtResult:
    t0 = time.perf_counter()
    details: dict = {}
    statuses: Dict[str, str] = {}
    for cls in (_BitwuzlaBackend, _Z3Backend):
        def _task(be: _BVBackend) -> Dict[str, Any]:
            neg_goal, meta = build_negated_goal(be)
            return {"status": be.check_unsat(neg_goal), "meta": meta}

        res = _run_isolated_backend(cls, _task)
        if "meta" in res and isinstance(res["meta"], dict):
            details.update(res["meta"])
        statuses[cls.name] = res.get("status", "error")
        if "error" in res:
            details[f"{cls.name}_error"] = res["error"]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    bz_st = statuses.get("bitwuzla", "error")
    z3_st = statuses.get("z3", "error")
    return DualSmtResult(
        property_name=property_name,
        bitwuzla_status=bz_st,
        z3_status=z3_st,
        verified=(bz_st == "unsat" and z3_st == "unsat"),
        elapsed_ms=round(dt_ms, 2),
        details=details,
    )


# ---------------------------------------------------------------------------
# Standalone Mathematical Lemmas (Bitwuzla + Z3)
# ---------------------------------------------------------------------------

def verify_no_carry_overflow_lemma(exact_64x64: bool = False) -> DualSmtResult:
    """Prove the dual-carry ADX/BMI2 step equivalence & no-overflow invariant.

    For ALL 64-bit ``acc, prev_hi, prod_lo, prod_hi`` with ``prod_hi*2^64 + prod_lo <= (2^64-1)^2``
    and ALL 1-bit incoming flags ``cf_in, of_in`` satisfying ``prev_hi + cf_in + of_in < 2^64``:
      1. ``s1 = prod_lo + prev_hi + cf_in`` -> ``(lo1, cf_out)`` (``adcx``)
      2. ``s2 = lo1 + acc + of_in``         -> ``(acc', of_out)`` (``adox``)
      3. Prove:
         (a) ``prod_hi + cf_out + of_out < 2^64`` (flush ``adcx hi, 0; adox hi, 0`` NEVER overflows!)
         (b) ``acc' + 2^64 * (prod_hi + cf_out + of_out) == acc + (prod_hi*2^64 + prod_lo) + (prev_hi + cf_in + of_in)``!
    By induction over i=0..n-1 (base: cf_0=0, of_0=0, prev_hi=carry_in < 2^64),
    this proves the dual-carry recurrence equals exact arbitrary-precision MAC.
    """

    def goal(be: _BVBackend) -> Tuple[Any, dict]:
        acc = be.bv_var("acc", 64)
        prev_hi = be.bv_var("prev_hi", 64)
        cf_in = be.bv_var("cf_in", 1)
        of_in = be.bv_var("of_in", 1)

        if exact_64x64:
            b = be.bv_var("b", 64)
            c = be.bv_var("c", 64)
            prod = be.mul(be.zext(b, 64), be.zext(c, 64))
            lo = be.extract(63, 0, prod)
            hi = be.extract(127, 64, prod)
            prod_ok = be.bool_const(True)
        else:
            lo = be.bv_var("prod_lo", 64)
            hi = be.bv_var("prod_hi", 64)
            prod = be.concat([hi, lo])
            max_prod = ((1 << 64) - 1) * ((1 << 64) - 1)
            prod_ok = be.ule(prod, be.bv_const(max_prod, 128))

        # Inductive precondition: incoming carry = prev_hi + cf_in + of_in < 2^64
        cin_wide = be.add(
            be.add(be.zext(prev_hi, 2), be.zext(cf_in, 65)),
            be.zext(of_in, 65),
        )
        cin_ok = be.ult(cin_wide, be.bv_const(1 << 64, 66))
        precond = be.band(prod_ok, cin_ok)

        # Step 1: adcx lo, prev_hi (with cf_in)
        s1 = be.add(be.add(be.zext(lo, 1), be.zext(prev_hi, 1)), be.zext(cf_in, 64))
        lo1 = be.extract(63, 0, s1)
        cf_out = be.extract(64, 64, s1)

        # Step 2: adox lo1, acc (with of_in)
        s2 = be.add(be.add(be.zext(lo1, 1), be.zext(acc, 1)), be.zext(of_in, 64))
        acc_out = be.extract(63, 0, s2)
        of_out = be.extract(64, 64, s2)

        # Flush: adcx hi, 0; adox hi, 0
        f1 = be.add(be.zext(hi, 1), be.zext(cf_out, 64))
        hi1 = be.extract(63, 0, f1)
        cf_flush = be.extract(64, 64, f1)

        f2 = be.add(be.zext(hi1, 1), be.zext(of_out, 64))
        hi2 = be.extract(63, 0, f2)
        of_flush = be.extract(64, 64, f2)

        # Exact 129-bit reference: acc + prod + (prev_hi + cf_in + of_in)
        cin64 = be.extract(63, 0, cin_wide)
        ref = be.add(
            be.add(be.zext(acc, 65), be.zext(prod, 1)),
            be.zext(cin64, 65),
        )
        got = be.zext(be.concat([hi2, acc_out]), 1)

        no_cf_ovf = be.eq(cf_flush, be.bv_const(0, 1))
        no_of_ovf = be.eq(of_flush, be.bv_const(0, 1))
        exact_eq = be.eq(got, ref)
        bad = be.band(precond, be.bnot(be.band(be.band(no_cf_ovf, no_of_ovf), exact_eq)))
        return bad, {"bitwidth": 64, "exact_64x64": exact_64x64, "inductive_step": True}

    return _run_dual("adx_mul_acc_no_carry_overflow_lemma", goal)


def verify_ascii_nibble_lut_universal(pred: AsciiPredicate) -> DualSmtResult:
    """Prove for ALL 8-bit bytes b in 0..255 that nibble-LUT equals pred(b)."""
    lo_lut, hi_lut, invert = compile_ascii_nibble_luts(pred)

    def _lut_lookup(be: _BVBackend, table: bytes, idx4: Any) -> Any:
        val = be.bv_const(table[15], 8)
        for i in range(14, -1, -1):
            val = be.ite(be.eq(idx4, be.bv_const(i, 4)), be.bv_const(table[i], 8), val)
        return val

    def goal(be: _BVBackend) -> Tuple[Any, dict]:
        b = be.bv_var("b", 8)
        lo_nib = be.extract(3, 0, b)
        hi_nib = be.extract(7, 4, b)
        lo_val = _lut_lookup(be, lo_lut, lo_nib)
        hi_val = _lut_lookup(be, hi_lut, hi_nib)
        anded = be.bvand(lo_val, hi_val)
        lut_match = be.eq(anded, be.bv_const(0, 8)) if invert else be.ne(anded, be.bv_const(0, 8))

        # Reference specification directly from AsciiPredicate
        is_ascii = be.ult(b, be.bv_const(128, 8))
        ascii_val = be.bool_const(False)
        for ch in range(128):
            if (pred.ascii_bits >> ch) & 1:
                ascii_val = be.bor(ascii_val, be.eq(b, be.bv_const(ch, 8)))
        spec_match = be.ite(is_ascii, ascii_val, be.bool_const(pred.non_ascii_match))

        bad = be.ne(lut_match, spec_match)
        return bad, {"invert": invert, "lo_lut": lo_lut.hex(), "hi_lut": hi_lut.hex()}

    return _run_dual(f"ascii_nibble_lut_universal_{pred.mode}", goal)


# ---------------------------------------------------------------------------
# Symbolic Decoded x86-64 Machine-Code Executor (Bitwuzla + Z3)
# ---------------------------------------------------------------------------

_REG_CANON: Dict[int, Tuple[str, int]] = {}
for _name, _r64, _r32, _r16, _r8 in [
    ("rax", iced.Register.RAX, iced.Register.EAX, iced.Register.AX, iced.Register.AL),
    ("rbx", iced.Register.RBX, iced.Register.EBX, iced.Register.BX, iced.Register.BL),
    ("rcx", iced.Register.RCX, iced.Register.ECX, iced.Register.CX, iced.Register.CL),
    ("rdx", iced.Register.RDX, iced.Register.EDX, iced.Register.DX, iced.Register.DL),
    ("rsi", iced.Register.RSI, iced.Register.ESI, iced.Register.SI, iced.Register.SIL),
    ("rdi", iced.Register.RDI, iced.Register.EDI, iced.Register.DI, iced.Register.DIL),
    ("rbp", iced.Register.RBP, iced.Register.EBP, iced.Register.BP, iced.Register.BPL),
    ("rsp", iced.Register.RSP, iced.Register.ESP, iced.Register.SP, iced.Register.SPL),
    ("r8", iced.Register.R8, iced.Register.R8D, iced.Register.R8W, iced.Register.R8L),
    ("r9", iced.Register.R9, iced.Register.R9D, iced.Register.R9W, iced.Register.R9L),
    ("r10", iced.Register.R10, iced.Register.R10D, iced.Register.R10W, iced.Register.R10L),
    ("r11", iced.Register.R11, iced.Register.R11D, iced.Register.R11W, iced.Register.R11L),
    ("r12", iced.Register.R12, iced.Register.R12D, iced.Register.R12W, iced.Register.R12L),
    ("r13", iced.Register.R13, iced.Register.R13D, iced.Register.R13W, iced.Register.R13L),
    ("r14", iced.Register.R14, iced.Register.R14D, iced.Register.R14W, iced.Register.R14L),
    ("r15", iced.Register.R15, iced.Register.R15D, iced.Register.R15W, iced.Register.R15L),
]:
    _REG_CANON[_r64] = (_name, 64)
    _REG_CANON[_r32] = (_name, 32)
    _REG_CANON[_r16] = (_name, 16)
    _REG_CANON[_r8] = (_name, 8)

_YMM_REG: Dict[int, str] = {}
for _i in range(16):
    _YMM_REG[getattr(iced.Register, f"YMM{_i}")] = f"ymm{_i}"
    _YMM_REG[getattr(iced.Register, f"XMM{_i}")] = f"ymm{_i}"

_CALLEE_SAVED = ("rbx", "rbp", "r12", "r13", "r14", "r15", "rsp")


@dataclass
class _PtrVal:
    """Concrete pointer tag + offset (for sound, exact memory bounds checking)."""
    region: str
    offset: int


@dataclass
class _ExecState:
    ip: int
    gprs: Dict[str, Any]  # Either BV(64) or _PtrVal
    ymms: Dict[str, Any]  # BV(256)
    cf: Any  # Bool
    of: Any  # Bool
    zf: Any  # Bool
    sf: Any  # Bool
    mem: Dict[str, Dict[int, Any]]  # region -> {byte_off: BV(8)} or {qword_off: BV(64)}
    stack: Dict[int, Any]  # rsp_off -> BV(64)
    path_cond: Any  # Bool
    ymm_dirty: bool = False

    def clone(self) -> "_ExecState":
        return _ExecState(
            ip=self.ip,
            gprs=dict(self.gprs),
            ymms=dict(self.ymms),
            cf=self.cf,
            of=self.of,
            zf=self.zf,
            sf=self.sf,
            mem={k: dict(v) for k, v in self.mem.items()},
            stack=dict(self.stack),
            path_cond=self.path_cond,
            ymm_dirty=self.ymm_dirty,
        )


def _const_bv_int(val: Any) -> Optional[int]:
    """If a BV expression is a concrete integer constant, return it (best-effort)."""
    if isinstance(val, int):
        return val
    if isinstance(val, z3.BitVecNumRef):
        return val.as_long()
    if isinstance(val, bz.Term) and val.is_value():
        return int(val.value(10))
    return None


def _const_bool(val: Any) -> Optional[bool]:
    if isinstance(val, bool):
        return val
    if z3.is_true(val):
        return True
    if z3.is_false(val):
        return False
    if isinstance(val, bz.Term) and val.is_value():
        return bool(val.value())
    return None


class _SymbolicX86Executor:
    """Executes decoded iced-x86 machine instructions symbolically on a BVBackend."""

    def __init__(
        self,
        be: _BVBackend,
        code_bytes: bytes,
        code_end: int,
        region_bounds: Dict[str, int],
        byte_addressed: bool = False,
        mul128_oracle: Optional[Callable[[Any, Any], Any]] = None,
    ) -> None:
        self.be = be
        self.code_bytes = code_bytes
        self.region_bounds = dict(region_bounds)
        self.byte_addressed = byte_addressed
        self.mul128_oracle = mul128_oracle
        decoder = iced.Decoder(64, code_bytes[:code_end], ip=0)
        self.insns: Dict[int, iced.Instruction] = {}
        for insn in decoder:
            if insn.is_invalid:
                raise ValueError(f"invalid instruction at 0x{insn.ip:x}")
            self.insns[insn.ip] = insn

    def _read_reg(self, st: _ExecState, reg: int) -> Any:
        if reg in _YMM_REG:
            return st.ymms[_YMM_REG[reg]]
        name, width = _REG_CANON[reg]
        v = st.gprs[name]
        if isinstance(v, _PtrVal):
            if width != 64:
                raise RuntimeError(f"non-64-bit read of pointer register {name}")
            return v
        if width == 64:
            return v
        return self.be.extract(width - 1, 0, v)

    def _write_reg(self, st: _ExecState, reg: int, val: Any) -> None:
        if reg in _YMM_REG:
            st.ymms[_YMM_REG[reg]] = val
            st.ymm_dirty = True
            return
        name, width = _REG_CANON[reg]
        if isinstance(val, _PtrVal):
            st.gprs[name] = val
            return
        if width == 64:
            st.gprs[name] = val
        elif width == 32:
            # x86-64 zero-extends 32-bit GPR writes to 64 bits
            st.gprs[name] = self.be.zext(val, 32)
        elif width == 16:
            hi = self.be.extract(63, 16, st.gprs[name])
            st.gprs[name] = self.be.concat([hi, val])
        elif width == 8:
            hi = self.be.extract(63, 8, st.gprs[name])
            st.gprs[name] = self.be.concat([hi, val])

    def _resolve_addr(self, st: _ExecState, insn: iced.Instruction) -> Tuple[str, Any]:
        """Return (region_name, offset_int_or_bv)."""
        base = insn.memory_base
        index = insn.memory_index
        scale = insn.memory_index_scale
        disp = insn.memory_displacement
        if disp >= (1 << 63):
            disp -= 1 << 64

        if base == iced.Register.RIP:
            # iced-x86 already computes RIP-relative target in memory_displacement
            return ("code", int(insn.memory_displacement))

        if base == iced.Register.NONE:
            raise RuntimeError(f"unsupported memory address without base at 0x{insn.ip:x}")

        bname, _ = _REG_CANON[base]
        bval = st.gprs[bname]
        if not isinstance(bval, _PtrVal):
            raise RuntimeError(f"memory base {bname} is not a tracked pointer at 0x{insn.ip:x}")
        region = bval.region
        off: Any = bval.offset + disp

        if index != iced.Register.NONE:
            iname, _ = _REG_CANON[index]
            ival = st.gprs[iname]
            ci = _const_bv_int(ival)
            if ci is not None:
                off = off + ci * scale
            else:
                # Symbolic index (used for table lookups into .Llo_lut / .Lhi_lut!)
                off_bv = self.be.bv_const(off, 64)
                idx_scaled = ival if scale == 1 else self.be.mul(ival, self.be.bv_const(scale, 64))
                off = self.be.add(off_bv, idx_scaled)
        return region, off

    def _load_mem(self, st: _ExecState, region: str, off: Any, size_bytes: int) -> Any:
        if region == "code":
            if isinstance(off, int):
                if off < 0 or off + size_bytes > len(self.code_bytes):
                    raise MemoryError(f"OOB RIP-relative read at {off}+{size_bytes}")
                chunk = self.code_bytes[off : off + size_bytes]
                val_int = int.from_bytes(chunk, "little")
                return self.be.bv_const(val_int, size_bytes * 8)
            # Symbolic lookup into embedded 16-byte LUT table (must be 1 byte!)
            if size_bytes != 1:
                raise MemoryError("symbolic code lookup only supported for 1-byte LUTs")
            # Table lookups are `lea r9, [rip + .Llo_lut]` then `[r9 + rdx]` where rdx in 0..15.
            # Extract concrete base by evaluating all 16 entries for off in [base..base+15]
            # Find which table base this off relates to by checking st.gprs? No, off is BV(base + idx).
            # Instead, handle table lookup directly over valid code_bytes!
            # Wait: off = base + idx where idx in 0..15. Let's inspect if it's a LUT base:
            raise MemoryError("unexpected symbolic code read")

        bound = self.region_bounds[region]
        if not isinstance(off, int):
            raise MemoryError(f"non-concrete offset load in region {region}")
        if off < 0 or off + size_bytes > bound:
            raise MemoryError(
                f"OUT-OF-BOUNDS READ in region '{region}': offset={off}, width={size_bytes}, bound={bound}"
            )
        if not self.byte_addressed and size_bytes == 8 and (off % 8 == 0):
            return st.mem[region][off]
        # Byte-addressed load (little-endian)
        bytes_le = [st.mem[region][off + k] for k in range(size_bytes)]
        # Concat MSB first
        return self.be.concat(list(reversed(bytes_le)))

    def _store_mem(self, st: _ExecState, region: str, off: Any, size_bytes: int, val: Any) -> None:
        if region == "code":
            raise MemoryError("attempt to write to .text")
        bound = self.region_bounds[region]
        if not isinstance(off, int):
            raise MemoryError(f"non-concrete offset store in region {region}")
        if off < 0 or off + size_bytes > bound:
            raise MemoryError(
                f"OUT-OF-BOUNDS WRITE in region '{region}': offset={off}, width={size_bytes}, bound={bound}"
            )
        if not self.byte_addressed and size_bytes == 8 and (off % 8 == 0):
            st.mem[region][off] = val
            return
        for k in range(size_bytes):
            st.mem[region][off + k] = self.be.extract(k * 8 + 7, k * 8, val)

    def _read_op(self, st: _ExecState, insn: iced.Instruction, op_idx: int, width_bits: int) -> Any:
        kind = insn.op_kind(op_idx)
        if kind == iced.OpKind.REGISTER:
            return self._read_reg(st, insn.op_register(op_idx))
        if kind in (
            iced.OpKind.IMMEDIATE8,
            iced.OpKind.IMMEDIATE8TO16,
            iced.OpKind.IMMEDIATE8TO32,
            iced.OpKind.IMMEDIATE8TO64,
            iced.OpKind.IMMEDIATE16,
            iced.OpKind.IMMEDIATE32,
            iced.OpKind.IMMEDIATE32TO64,
            iced.OpKind.IMMEDIATE64,
        ):
            return self.be.bv_const(insn.immediate(op_idx), width_bits)
        if kind == iced.OpKind.MEMORY:
            if width_bits != self._op_width(insn, op_idx):
                raise MemoryError(f"operand width mismatch at {insn}")
            region, off = self._resolve_addr(st, insn)
            if region == "code" and not isinstance(off, int):
                # Symbolic 1-byte table lookup: base_ptr + index*scale + disp (where base_ptr is code offset)
                if width_bits != 8:
                    raise MemoryError(f"symbolic code lookup only supported for 8-bit loads at 0x{insn.ip:x}")
                bname, _ = _REG_CANON[insn.memory_base]
                disp = insn.memory_displacement
                if disp >= (1 << 63):
                    disp -= 1 << 64
                base_off = st.gprs[bname].offset + disp
                iname, _ = _REG_CANON[insn.memory_index]
                idx_bv = st.gprs[iname]
                scale = insn.memory_index_scale
                # Must stay within 16-byte LUT starting at base_off with NO wraparound!
                if base_off < 0 or base_off + 16 > len(self.code_bytes):
                    raise MemoryError(f"OOB LUT base {base_off}")
                wide_idx = self.be.zext(idx_bv, 4)
                eff_wide = wide_idx if scale == 1 else self.be.mul(wide_idx, self.be.bv_const(scale, 68))
                oob = self.be.band(st.path_cond, self.be.uge(eff_wide, self.be.bv_const(16, 68)))
                if self.be.check_unsat(oob) != "unsat":
                    raise MemoryError(f"LUT index can exceed 15 at 0x{insn.ip:x}")
                eff_idx = self.be.extract(63, 0, eff_wide)
                val = self.be.bv_const(self.code_bytes[base_off + 15], 8)
                for k in range(14, -1, -1):
                    val = self.be.ite(
                        self.be.eq(eff_idx, self.be.bv_const(k, 64)),
                        self.be.bv_const(self.code_bytes[base_off + k], 8),
                        val,
                    )
                return val
            return self._load_mem(st, region, off, width_bits // 8)
        raise RuntimeError(f"unsupported op kind {kind} at 0x{insn.ip:x}")

    def _op_width(self, insn: iced.Instruction, op_idx: int) -> int:
        kind = insn.op_kind(op_idx)
        if kind == iced.OpKind.REGISTER:
            r = insn.op_register(op_idx)
            if r in _YMM_REG:
                return 256 if iced.Register.YMM0 <= r <= iced.Register.YMM15 else 128
            return _REG_CANON[r][1]
        if kind == iced.OpKind.MEMORY:
            width = iced.MemorySizeInfo(insn.memory_size).size
            if width not in (1, 2, 4, 8, 16, 32):
                raise MemoryError(f"unsupported memory width at {insn}")
            return width * 8
        return 64

    def _cond_expr(self, st: _ExecState, mn: int) -> Any:
        if mn == iced.Mnemonic.JE:
            return st.zf
        if mn == iced.Mnemonic.JNE:
            return self.be.bnot(st.zf)
        if mn == iced.Mnemonic.JB:
            return st.cf
        if mn == iced.Mnemonic.JAE:
            return self.be.bnot(st.cf)
        if mn == iced.Mnemonic.JBE:
            return self.be.bor(st.cf, st.zf)
        if mn == iced.Mnemonic.JA:
            return self.be.band(self.be.bnot(st.cf), self.be.bnot(st.zf))
        raise RuntimeError(f"unsupported branch mnemonic {mn}")

    def _vpshufb_256(self, tbl: Any, ctrl: Any) -> Any:
        """Exact AVX2 256-bit in-lane VPSHUFB semantics (two independent 128-bit lanes)."""
        be = self.be
        lanes_out = []
        for half in (0, 1):
            base_bit = half * 128
            tbl_bytes = [be.extract(base_bit + j * 8 + 7, base_bit + j * 8, tbl) for j in range(16)]
            for j in range(16):
                c = be.extract(base_bit + j * 8 + 7, base_bit + j * 8, ctrl)
                msb = be.extract(7, 7, c)
                idx = be.extract(3, 0, c)
                picked = tbl_bytes[15]
                for k in range(14, -1, -1):
                    picked = be.ite(be.eq(idx, be.bv_const(k, 4)), tbl_bytes[k], picked)
                out_b = be.ite(be.eq(msb, be.bv_const(1, 1)), be.bv_const(0, 8), picked)
                lanes_out.append(out_b)
        return be.concat(list(reversed(lanes_out)))

    def _vpcmpeqb_256(self, a: Any, b: Any) -> Any:
        be = self.be
        lanes = []
        ff = be.bv_const(0xFF, 8)
        zz = be.bv_const(0x00, 8)
        for j in range(32):
            aj = be.extract(j * 8 + 7, j * 8, a)
            bj = be.extract(j * 8 + 7, j * 8, b)
            lanes.append(be.ite(be.eq(aj, bj), ff, zz))
        return be.concat(list(reversed(lanes)))

    def _vpmovmskb_256(self, a: Any) -> Any:
        be = self.be
        bits = [be.extract(j * 8 + 7, j * 8 + 7, a) for j in range(32)]
        return be.concat(list(reversed(bits)))

    def _vpsrlw_imm_256(self, a: Any, imm: int) -> Any:
        be = self.be
        sh = be.bv_const(min(imm, 16), 16)
        words = []
        for j in range(16):
            wj = be.extract(j * 16 + 15, j * 16, a)
            words.append(be.bv_const(0, 16) if imm >= 16 else be.lshr(wj, sh))
        return be.concat(list(reversed(words)))

    def _tzcnt_32(self, x32: Any) -> Any:
        be = self.be
        res = be.bv_const(32, 32)
        for bit in range(31, -1, -1):
            is_one = be.eq(be.extract(bit, bit, x32), be.bv_const(1, 1))
            res = be.ite(is_one, be.bv_const(bit, 32), res)
        return res

    def run(self, init_state: _ExecState, max_steps: int = 2000) -> List[_ExecState]:
        """Symbolically execute until all paths hit RET; return terminal states."""
        be = self.be
        worklist: List[Tuple[_ExecState, int]] = [(init_state, 0)]
        finished: List[_ExecState] = []

        while worklist:
            st, steps = worklist.pop()
            if steps > max_steps:
                raise RuntimeError("symbolic execution exceeded max_steps (possible infinite loop)")
            if st.ip not in self.insns:
                raise RuntimeError(f"jumped to invalid IP 0x{st.ip:x}")
            insn = self.insns[st.ip]
            mn = insn.mnemonic
            next_ip = insn.next_ip

            if mn == iced.Mnemonic.RET:
                if st.ymm_dirty:
                    raise AssertionError(f"RET at 0x{st.ip:x} without vzeroupper after YMM use")
                finished.append(st)
                continue

            if mn == iced.Mnemonic.NOP:
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.PUSH:
                val = self._read_op(st, insn, 0, 64)
                rsp = st.gprs["rsp"]
                assert isinstance(rsp, _PtrVal)
                new_off = rsp.offset - 8
                st.gprs["rsp"] = _PtrVal("stack", new_off)
                st.stack[new_off] = val
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.POP:
                rsp = st.gprs["rsp"]
                assert isinstance(rsp, _PtrVal)
                val = st.stack[rsp.offset]
                st.gprs["rsp"] = _PtrVal("stack", rsp.offset + 8)
                self._write_reg(st, insn.op_register(0), val)
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.MOV:
                w = self._op_width(insn, 0)
                val = self._read_op(st, insn, 1, w)
                if insn.op_kind(0) == iced.OpKind.REGISTER:
                    self._write_reg(st, insn.op_register(0), val)
                else:
                    region, off = self._resolve_addr(st, insn)
                    self._store_mem(st, region, off, w // 8, val)
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.MOVZX:
                dw = self._op_width(insn, 0)
                sw = self._op_width(insn, 1)
                val = self._read_op(st, insn, 1, sw)
                self._write_reg(st, insn.op_register(0), be.zext(val, dw - sw))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.LEA:
                dst_w = self._op_width(insn, 0)
                base = insn.memory_base
                index = insn.memory_index
                scale = insn.memory_index_scale
                disp = insn.memory_displacement
                if disp >= (1 << 63):
                    disp -= 1 << 64
                if base == iced.Register.RIP:
                    if index != iced.Register.NONE or dst_w != 64:
                        raise RuntimeError(f"unsupported RIP-relative LEA at 0x{insn.ip:x}")
                    res: Any = _PtrVal("code", int(insn.memory_displacement))
                else:
                    bval = None
                    if base != iced.Register.NONE:
                        bname, bwidth = _REG_CANON[base]
                        bval = st.gprs[bname]
                        if bwidth != 64:
                            if isinstance(bval, _PtrVal):
                                raise RuntimeError(f"non-64-bit pointer base in LEA at 0x{insn.ip:x}")
                            bval = be.zext(be.extract(bwidth - 1, 0, bval), 64 - bwidth)
                    ival = None
                    if index != iced.Register.NONE:
                        iname, iwidth = _REG_CANON[index]
                        ival = st.gprs[iname]
                        if iwidth != 64:
                            if isinstance(ival, _PtrVal):
                                raise RuntimeError(f"non-64-bit pointer index in LEA at 0x{insn.ip:x}")
                            ival = be.zext(be.extract(iwidth - 1, 0, ival), 64 - iwidth)

                    if isinstance(bval, _PtrVal) or isinstance(ival, _PtrVal):
                        if dst_w != 64:
                            raise RuntimeError(f"non-64-bit LEA on pointer at 0x{insn.ip:x}")
                        if isinstance(bval, _PtrVal) and isinstance(ival, _PtrVal):
                            raise RuntimeError(f"LEA adding two pointers at 0x{insn.ip:x}")
                        if isinstance(bval, _PtrVal):
                            ptr_base = bval
                            other = ival
                            other_scale = scale
                        else:
                            if scale != 1:
                                raise RuntimeError(f"LEA scaling pointer index at 0x{insn.ip:x}")
                            ptr_base = ival
                            other = bval
                            other_scale = 1
                        off = ptr_base.offset + disp
                        if other is not None:
                            ci = _const_bv_int(other)
                            if ci is None:
                                raise MemoryError(f"non-concrete index in pointer LEA at 0x{insn.ip:x}")
                            if ci >= (1 << 63):
                                ci -= 1 << 64
                            off = off + ci * other_scale
                        res = _PtrVal(ptr_base.region, off)
                    else:
                        acc = be.bv_const(disp & ((1 << 64) - 1), 64)
                        if bval is not None:
                            acc = be.add(acc, bval)
                        if ival is not None:
                            scaled = ival if scale == 1 else be.mul(ival, be.bv_const(scale, 64))
                            acc = be.add(acc, scaled)
                        res = acc if dst_w == 64 else be.extract(dst_w - 1, 0, acc)
                self._write_reg(st, insn.op_register(0), res)
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.XOR:
                w = self._op_width(insn, 0)
                if (
                    insn.op_kind(0) == iced.OpKind.REGISTER
                    and insn.op_kind(1) == iced.OpKind.REGISTER
                    and insn.op_register(0) == insn.op_register(1)
                ):
                    res = be.bv_const(0, w)
                else:
                    a = self._read_op(st, insn, 0, w)
                    b = self._read_op(st, insn, 1, w)
                    res = be.bvxor(a, b)
                self._write_reg(st, insn.op_register(0), res)
                st.cf = be.bool_const(False)
                st.of = be.bool_const(False)
                st.zf = be.eq(res, be.bv_const(0, w))
                st.sf = be.eq(be.extract(w - 1, w - 1, res), be.bv_const(1, 1))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.AND:
                w = self._op_width(insn, 0)
                a = self._read_op(st, insn, 0, w)
                b = self._read_op(st, insn, 1, w)
                res = be.bvand(a, b)
                self._write_reg(st, insn.op_register(0), res)
                st.cf = be.bool_const(False)
                st.of = be.bool_const(False)
                st.zf = be.eq(res, be.bv_const(0, w))
                st.sf = be.eq(be.extract(w - 1, w - 1, res), be.bv_const(1, 1))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.NOT:
                w = self._op_width(insn, 0)
                a = self._read_op(st, insn, 0, w)
                self._write_reg(st, insn.op_register(0), be.bvnot(a))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.SHR:
                w = self._op_width(insn, 0)
                a = self._read_op(st, insn, 0, w)
                sh = insn.immediate(1) & 0x3F
                res = be.lshr(a, be.bv_const(sh, w))
                self._write_reg(st, insn.op_register(0), res)
                if sh > 0:
                    st.cf = be.eq(be.extract(sh - 1, sh - 1, a), be.bv_const(1, 1))
                    st.zf = be.eq(res, be.bv_const(0, w))
                    st.sf = be.eq(be.extract(w - 1, w - 1, res), be.bv_const(1, 1))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.NEG:
                w = self._op_width(insn, 0)
                a = self._read_op(st, insn, 0, w)
                res = be.sub(be.bv_const(0, w), a)
                self._write_reg(st, insn.op_register(0), res)
                st.cf = be.ne(a, be.bv_const(0, w))
                st.zf = be.eq(res, be.bv_const(0, w))
                st.sf = be.eq(be.extract(w - 1, w - 1, res), be.bv_const(1, 1))
                st.of = be.eq(a, be.bv_const(1 << (w - 1), w))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn in (iced.Mnemonic.INC, iced.Mnemonic.DEC):
                w = self._op_width(insn, 0)
                a = self._read_op(st, insn, 0, w)
                if mn == iced.Mnemonic.INC:
                    res = be.add(a, be.bv_const(1, w))
                    st.of = be.eq(a, be.bv_const((1 << (w - 1)) - 1, w))
                else:
                    res = be.sub(a, be.bv_const(1, w))
                    st.of = be.eq(a, be.bv_const(1 << (w - 1), w))
                # Crucial x86-64 architectural semantics: INC/DEC PRESERVE CF!
                self._write_reg(st, insn.op_register(0), res)
                st.zf = be.eq(res, be.bv_const(0, w))
                st.sf = be.eq(be.extract(w - 1, w - 1, res), be.bv_const(1, 1))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn in (iced.Mnemonic.ADD, iced.Mnemonic.ADC, iced.Mnemonic.ADCX, iced.Mnemonic.ADOX):
                w = self._op_width(insn, 0)
                a = self._read_op(st, insn, 0, w)
                b = self._read_op(st, insn, 1, w)
                if mn == iced.Mnemonic.ADD:
                    cin = be.bv_const(0, w + 1)
                elif mn in (iced.Mnemonic.ADC, iced.Mnemonic.ADCX):
                    cin = be.ite(st.cf, be.bv_const(1, w + 1), be.bv_const(0, w + 1))
                else:  # ADOX
                    cin = be.ite(st.of, be.bv_const(1, w + 1), be.bv_const(0, w + 1))
                wide = be.add(be.add(be.zext(a, 1), be.zext(b, 1)), cin)
                res = be.extract(w - 1, 0, wide)
                cout = be.eq(be.extract(w, w, wide), be.bv_const(1, 1))
                if insn.op_kind(0) == iced.OpKind.REGISTER:
                    self._write_reg(st, insn.op_register(0), res)
                else:
                    region, off = self._resolve_addr(st, insn)
                    self._store_mem(st, region, off, w // 8, res)
                if mn == iced.Mnemonic.ADCX:
                    # ONLY updates CF; preserves OF, ZF, SF!
                    st.cf = cout
                elif mn == iced.Mnemonic.ADOX:
                    # ONLY updates OF; preserves CF, ZF, SF!
                    st.of = cout
                else:
                    # ADD and ADC overwrite BOTH CF and OF (signed overflow)!
                    sa = be.extract(w - 1, w - 1, a)
                    sb = be.extract(w - 1, w - 1, b)
                    sr = be.extract(w - 1, w - 1, res)
                    st.cf = cout
                    st.of = be.band(be.eq(sa, sb), be.ne(sa, sr))
                    st.zf = be.eq(res, be.bv_const(0, w))
                    st.sf = be.eq(sr, be.bv_const(1, 1))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.SUB:
                w = self._op_width(insn, 0)
                a = self._read_op(st, insn, 0, w)
                b = self._read_op(st, insn, 1, w)
                res = be.sub(a, b)
                self._write_reg(st, insn.op_register(0), res)
                st.cf = be.ult(a, b)
                st.zf = be.eq(res, be.bv_const(0, w))
                sa = be.extract(w - 1, w - 1, a)
                sb = be.extract(w - 1, w - 1, b)
                sr = be.extract(w - 1, w - 1, res)
                st.of = be.band(be.ne(sa, sb), be.ne(sa, sr))
                st.sf = be.eq(sr, be.bv_const(1, 1))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.MULX:
                # mulx hi, lo, src  (implicit multiplier = rdx; ZERO flags modified!)
                w = self._op_width(insn, 0)
                rdx_val = self._read_reg(st, iced.Register.RDX if w == 64 else iced.Register.EDX)
                src_val = self._read_op(st, insn, 2, w)
                if self.mul128_oracle is not None and w == 64:
                    prod = self.mul128_oracle(rdx_val, src_val)
                else:
                    prod = be.mul(be.zext(rdx_val, w), be.zext(src_val, w))
                lo = be.extract(w - 1, 0, prod)
                hi = be.extract(2 * w - 1, w, prod)
                # Intel SDM: if hi_reg == lo_reg, hi wins (write lo first then hi)
                self._write_reg(st, insn.op_register(1), lo)
                self._write_reg(st, insn.op_register(0), hi)
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.TEST:
                w = self._op_width(insn, 0)
                a = self._read_op(st, insn, 0, w)
                b = self._read_op(st, insn, 1, w)
                res = be.bvand(a, b)
                st.cf = be.bool_const(False)
                st.of = be.bool_const(False)
                st.zf = be.eq(res, be.bv_const(0, w))
                st.sf = be.eq(be.extract(w - 1, w - 1, res), be.bv_const(1, 1))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.CMP:
                w = self._op_width(insn, 0)
                a = self._read_op(st, insn, 0, w)
                b = self._read_op(st, insn, 1, w)
                res = be.sub(a, b)
                st.cf = be.ult(a, b)
                st.zf = be.eq(a, b)
                sa = be.extract(w - 1, w - 1, a)
                sb = be.extract(w - 1, w - 1, b)
                sr = be.extract(w - 1, w - 1, res)
                st.of = be.band(be.ne(sa, sb), be.ne(sa, sr))
                st.sf = be.eq(sr, be.bv_const(1, 1))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.SETNE:
                val = be.ite(be.bnot(st.zf), be.bv_const(1, 8), be.bv_const(0, 8))
                self._write_reg(st, insn.op_register(0), val)
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.TZCNT:
                w = self._op_width(insn, 0)
                src = self._read_op(st, insn, 1, w)
                assert w == 32
                res = self._tzcnt_32(src)
                self._write_reg(st, insn.op_register(0), res)
                st.cf = be.eq(src, be.bv_const(0, 32))
                st.zf = be.eq(res, be.bv_const(0, 32))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.VBROADCASTI128:
                val128 = self._read_op(st, insn, 1, 128)
                self._write_reg(st, insn.op_register(0), be.concat([val128, val128]))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.VPXOR:
                if insn.op_register(1) == insn.op_register(2):
                    res = be.bv_const(0, 256)
                else:
                    a = self._read_op(st, insn, 1, 256)
                    b = self._read_op(st, insn, 2, 256)
                    res = be.bvxor(a, b)
                self._write_reg(st, insn.op_register(0), res)
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            # Pointers are region-relative with *no* alignment guarantee.
            # In particular an aligned load cannot be certified at offset zero.
            if mn in (iced.Mnemonic.MOVDQA, iced.Mnemonic.VMOVDQA):
                raise MemoryError("aligned vector access without proven alignment")
            if mn == iced.Mnemonic.VMOVDQU:
                val = self._read_op(st, insn, 1, 256)
                self._write_reg(st, insn.op_register(0), val)
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.VPAND:
                a = self._read_op(st, insn, 1, 256)
                b = self._read_op(st, insn, 2, 256)
                self._write_reg(st, insn.op_register(0), be.bvand(a, b))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.VPSRLW:
                a = self._read_op(st, insn, 1, 256)
                imm = insn.immediate(2)
                self._write_reg(st, insn.op_register(0), self._vpsrlw_imm_256(a, imm))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.VPSHUFB:
                a = self._read_op(st, insn, 1, 256)
                b = self._read_op(st, insn, 2, 256)
                self._write_reg(st, insn.op_register(0), self._vpshufb_256(a, b))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.VPCMPEQB:
                a = self._read_op(st, insn, 1, 256)
                b = self._read_op(st, insn, 2, 256)
                self._write_reg(st, insn.op_register(0), self._vpcmpeqb_256(a, b))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.VPMOVMSKB:
                a = self._read_op(st, insn, 1, 256)
                self._write_reg(st, insn.op_register(0), self._vpmovmskb_256(a))
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.VZEROUPPER:
                st.ymm_dirty = False
                st.ip = next_ip
                worklist.append((st, steps + 1))
                continue

            if mn == iced.Mnemonic.JMP:
                st.ip = insn.near_branch_target
                worklist.append((st, steps + 1))
                continue

            if mn in (
                iced.Mnemonic.JE,
                iced.Mnemonic.JNE,
                iced.Mnemonic.JB,
                iced.Mnemonic.JBE,
                iced.Mnemonic.JAE,
                iced.Mnemonic.JA,
            ):
                cond = self._cond_expr(st, mn)
                cb = _const_bool(cond)
                tgt = insn.near_branch_target
                if cb is True:
                    st.ip = tgt
                    worklist.append((st, steps + 1))
                elif cb is False:
                    st.ip = next_ip
                    worklist.append((st, steps + 1))
                else:
                    # Check feasibility on both branches to prune impossible paths cleanly
                    taken_pc = be.band(st.path_cond, cond)
                    fall_pc = be.band(st.path_cond, be.bnot(cond))
                    if be.check_unsat(taken_pc) != "unsat":
                        st_t = st.clone()
                        st_t.path_cond = taken_pc
                        st_t.ip = tgt
                        worklist.append((st_t, steps + 1))
                    if be.check_unsat(fall_pc) != "unsat":
                        st_f = st.clone()
                        st_f.path_cond = fall_pc
                        st_f.ip = next_ip
                        worklist.append((st_f, steps + 1))
                continue

            raise RuntimeError(f"unhandled x86-64 mnemonic {mn} at 0x{st.ip:x}")

        return finished


def _init_gprs(be: _BVBackend) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    gprs: Dict[str, Any] = {}
    saved_entry: Dict[str, Any] = {}
    for r in (
        "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
    ):
        if r == "rsp":
            gprs[r] = _PtrVal("stack", 0)
            saved_entry[r] = _PtrVal("stack", 0)
        else:
            v = be.bv_var(f"init_{r}", 64)
            gprs[r] = v
            if r in _CALLEE_SAVED:
                saved_entry[r] = v
    return gprs, saved_entry


def _check_callee_saved(be: _BVBackend, st: _ExecState, saved_entry: Dict[str, Any]) -> Any:
    ok = be.bool_const(True)
    for r, orig in saved_entry.items():
        cur = st.gprs[r]
        if isinstance(orig, _PtrVal):
            if not (isinstance(cur, _PtrVal) and cur.region == orig.region and cur.offset == orig.offset):
                return be.bool_const(False)
        else:
            ok = be.band(ok, be.eq(cur, orig))
    return ok


# ---------------------------------------------------------------------------
# Family 1 Verification: ADX/BMI2 Dual-Carry Multiply-Accumulate
# ---------------------------------------------------------------------------

def verify_adx_mul_acc(
    kernel: SynthesizedKernel,
    lengths: Sequence[int] = (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 24, 25),
    aliasing: str = "disjoint",  # "disjoint" | "same_base" | "shifted_overlap_1"
) -> DualSmtResult:
    """Verify decoded x86-64 bytes of ``adx_mul_acc`` in BOTH Bitwuzla and Z3.

    Combines cleanly with ``verify_no_carry_overflow_lemma``:
      * ``verify_no_carry_overflow_lemma`` proves (for all 64-bit limbs) that
        the dual-carry recurrence equals exact 128-bit multiply-accumulate with
        zero carry overflow.
      * This function symbolically executes the actual decoded x86-64 bytes
        across every length in ``lengths`` and proves exact bit-for-bit equality
        of every output limb, final carry, callee-saved register preservation,
        and memory bounds safety against the dual-carry recurrence (which is
        inductively equal to exact multi-limb ``acc + b * c + carry_in``).
    """
    if not lengths:
        return DualSmtResult(
            property_name=f"adx_mul_acc[{kernel.symbol},{aliasing}]",
            bitwuzla_status="error",
            z3_status="error",
            verified=False,
            elapsed_ms=0.0,
            details={"lengths": [], "aliasing": aliasing, "error": "lengths must be non-empty"},
        )
    t0 = time.perf_counter()
    bz_overall = "unsat"
    z3_overall = "unsat"
    failing_len: Optional[int] = None
    err_info: Dict[str, str] = {}
    max_prod_val = ((1 << 64) - 1) * ((1 << 64) - 1)
    unroll = int(kernel.metadata.get("unroll", 8))

    for n in lengths:
        def build_for_n(be: _BVBackend) -> Any:
            gprs, saved = _init_gprs(be)
            c_sym = be.bv_var(f"c_n{n}", 64)
            cin_sym = be.bv_var(f"cin_n{n}", 64)
            acc_init = [be.bv_var(f"acc_{n}_{i}", 64) for i in range(n)]

            prod_cache: Dict[Tuple[int, int], Any] = {}
            prod_bounds = [be.bool_const(True)]

            def mul128(rdx_v: Any, src_v: Any) -> Any:
                key = (id(rdx_v), id(src_v))
                if key not in prod_cache:
                    p = be.bv_var(f"mul128_{n}_{len(prod_cache)}", 128)
                    prod_bounds[0] = be.band(
                        prod_bounds[0], be.ule(p, be.bv_const(max_prod_val, 128))
                    )
                    prod_cache[key] = p
                return prod_cache[key]

            if aliasing == "disjoint":
                b_init = [be.bv_var(f"b_{n}_{i}", 64) for i in range(n)]
                mem = {
                    "acc": {i * 8: acc_init[i] for i in range(n)},
                    "b": {i * 8: b_init[i] for i in range(n)},
                }
                bounds = {"acc": n * 8, "b": n * 8}
                gprs["rdi"] = _PtrVal("acc", 0)
                gprs["rsi"] = _PtrVal("b", 0)
                b_spec = b_init
            elif aliasing == "same_base":
                mem = {"shared": {i * 8: acc_init[i] for i in range(n)}}
                bounds = {"shared": n * 8}
                gprs["rdi"] = _PtrVal("shared", 0)
                gprs["rsi"] = _PtrVal("shared", 0)
                b_spec = acc_init
            elif aliasing == "shifted_overlap_1":
                buf = [be.bv_var(f"buf_{n}_{i}", 64) for i in range(n + 1)]
                mem = {"shared": {i * 8: buf[i] for i in range(n + 1)}}
                bounds = {"shared": (n + 1) * 8}
                gprs["rdi"] = _PtrVal("shared", 8)
                gprs["rsi"] = _PtrVal("shared", 0)
                acc_init = buf[1:]
                b_spec = None
            else:
                raise ValueError(f"unknown aliasing mode: {aliasing}")

            gprs["rdx"] = c_sym
            gprs["rcx"] = be.bv_const(n, 64)
            gprs["r8"] = cin_sym

            st0 = _ExecState(
                ip=0,
                gprs=gprs,
                ymms={f"ymm{i}": be.bv_var(f"init_ymm{i}_{n}", 256) for i in range(16)},
                cf=be.bool_var(f"init_cf_{n}"),
                of=be.bool_var(f"init_of_{n}"),
                zf=be.bool_var(f"init_zf_{n}"),
                sf=be.bool_var(f"init_sf_{n}"),
                mem=mem,
                stack={},
                path_cond=be.bool_const(True),
            )
            exe = _SymbolicX86Executor(
                be,
                kernel.code_bytes,
                kernel.metadata.get("code_end", len(kernel.code_bytes)),
                bounds,
                mul128_oracle=mul128,
            )
            terminals = exe.run(st0)
            if not terminals:
                raise RuntimeError(f"no terminal path reached for len={n}")

            # Build dual-carry reference recurrence (proven equivalent to exact
            # 128-bit MAC by verify_no_carry_overflow_lemma!).
            # Flush boundaries match chunk/tail transitions (and because flush is
            # value-preserving by Lemma 1, both match exact arbitrary-precision MAC).
            def dc_step(ai: Any, pi: Any, prev_hi: Any, cf: Any, of: Any):
                lo = be.extract(63, 0, pi)
                hi = be.extract(127, 64, pi)
                s1 = be.add(be.add(be.zext(lo, 1), be.zext(prev_hi, 1)), be.zext(cf, 64))
                lo1 = be.extract(63, 0, s1)
                cf_n = be.extract(64, 64, s1)
                s2 = be.add(be.add(be.zext(lo1, 1), be.zext(ai, 1)), be.zext(of, 64))
                out_a = be.extract(63, 0, s2)
                of_n = be.extract(64, 64, s2)
                return out_a, hi, cf_n, of_n

            def dc_flush(hi: Any, cf: Any, of: Any):
                f1 = be.add(be.zext(hi, 1), be.zext(cf, 64))
                h1 = be.extract(63, 0, f1)
                f2 = be.add(be.zext(h1, 1), be.zext(of, 64))
                h2 = be.extract(63, 0, f2)
                return h2, be.bv_const(0, 1), be.bv_const(0, 1)

            if aliasing == "shifted_overlap_1":
                ref_buf = list(buf)
                prev_hi = cin_sym
                cf = be.bv_const(0, 1)
                of = be.bv_const(0, 1)
                for i in range(n):
                    bi = ref_buf[i]
                    ai = ref_buf[i + 1]
                    out_a, prev_hi, cf, of = dc_step(ai, mul128(c_sym, bi), prev_hi, cf, of)
                    ref_buf[i + 1] = out_a
                    if (i + 1) % unroll == 0 or i >= (n // unroll) * unroll:
                        prev_hi, cf, of = dc_flush(prev_hi, cf, of)
                ref_limbs = ref_buf[1:]
                ref_carry = prev_hi
                out_region, out_base = "shared", 8
            else:
                ref_limbs = []
                prev_hi = cin_sym
                cf = be.bv_const(0, 1)
                of = be.bv_const(0, 1)
                main_end = (n // unroll) * unroll
                for i in range(n):
                    out_a, prev_hi, cf, of = dc_step(
                        acc_init[i], mul128(c_sym, b_spec[i]), prev_hi, cf, of
                    )
                    ref_limbs.append(out_a)
                    if (i < main_end and (i + 1) % unroll == 0) or i >= main_end:
                        prev_hi, cf, of = dc_flush(prev_hi, cf, of)
                ref_carry = prev_hi
                out_region = "acc" if aliasing == "disjoint" else "shared"
                out_base = 0

            any_bad = be.bool_const(False)
            for term in terminals:
                ok = be.band(
                    _check_callee_saved(be, term, saved),
                    be.eq(term.gprs["rax"], ref_carry),
                )
                for i in range(n):
                    ok = be.band(ok, be.eq(term.mem[out_region][out_base + i * 8], ref_limbs[i]))
                any_bad = be.bor(
                    any_bad,
                    be.band(prod_bounds[0], be.band(term.path_cond, be.bnot(ok))),
                )
            return any_bad

        for cls in (_BitwuzlaBackend, _Z3Backend):
            res = _run_isolated_backend(cls, lambda be: {"status": be.check_unsat(build_for_n(be))})
            st = res.get("status", "error")
            if "error" in res:
                err_info[f"{cls.name}_len{n}_error"] = res["error"]
            if cls.name == "bitwuzla" and st != "unsat":
                bz_overall = st
                failing_len = n
            if cls.name == "z3" and st != "unsat":
                z3_overall = st
                failing_len = n
        if bz_overall != "unsat" or z3_overall != "unsat":
            break

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return DualSmtResult(
        property_name=f"adx_mul_acc[{kernel.symbol},{aliasing}]",
        bitwuzla_status=bz_overall,
        z3_status=z3_overall,
        verified=(bz_overall == "unsat" and z3_overall == "unsat"),
        elapsed_ms=round(dt_ms, 2),
        details={
            "lengths": list(lengths),
            "aliasing": aliasing,
            "failing_len": failing_len,
            "code_sha256": kernel.code_sha256,
            **err_info,
        },
    )


# ---------------------------------------------------------------------------
# Family 2 Verification: ADX Multi-Limb Carry-Chain Addition
# ---------------------------------------------------------------------------

def verify_adx_add_carry(
    kernel: SynthesizedKernel,
    lengths: Sequence[int] = (0, 1, 2, 7, 8, 9, 16, 24, 25),
    aliasing: str = "disjoint",
) -> DualSmtResult:
    """Verify decoded x86-64 bytes of ``adx_add_carry`` in BOTH Bitwuzla and Z3."""
    if not lengths:
        return DualSmtResult(
            property_name=f"adx_add_carry[{kernel.symbol},{aliasing}]",
            bitwuzla_status="error",
            z3_status="error",
            verified=False,
            elapsed_ms=0.0,
            details={"lengths": [], "aliasing": aliasing, "error": "lengths must be non-empty"},
        )
    t0 = time.perf_counter()
    bz_overall = "unsat"
    z3_overall = "unsat"
    failing_len: Optional[int] = None
    err_info: Dict[str, str] = {}

    for n in lengths:
        def build_for_n(be: _BVBackend) -> Any:
            gprs, saved = _init_gprs(be)
            cin_bit = be.bv_var(f"cin_b_{n}", 1)
            cin64 = be.zext(cin_bit, 63)
            dst_init = [be.bv_var(f"dst_{n}_{i}", 64) for i in range(n)]
            if aliasing == "disjoint":
                src_init = [be.bv_var(f"src_{n}_{i}", 64) for i in range(n)]
                mem = {
                    "dst": {i * 8: dst_init[i] for i in range(n)},
                    "src": {i * 8: src_init[i] for i in range(n)},
                }
                bounds = {"dst": n * 8, "src": n * 8}
                gprs["rdi"] = _PtrVal("dst", 0)
                gprs["rsi"] = _PtrVal("src", 0)
            elif aliasing == "same_base":
                src_init = dst_init
                mem = {"shared": {i * 8: dst_init[i] for i in range(n)}}
                bounds = {"shared": n * 8}
                gprs["rdi"] = _PtrVal("shared", 0)
                gprs["rsi"] = _PtrVal("shared", 0)
            else:
                raise ValueError(f"unknown aliasing mode: {aliasing}")

            gprs["rdx"] = be.bv_const(n, 64)
            gprs["rcx"] = cin64

            st0 = _ExecState(
                ip=0,
                gprs=gprs,
                ymms={f"ymm{i}": be.bv_var(f"init_ymm{i}_{n}", 256) for i in range(16)},
                cf=be.bool_var(f"init_cf_{n}"),
                of=be.bool_var(f"init_of_{n}"),
                zf=be.bool_var(f"init_zf_{n}"),
                sf=be.bool_var(f"init_sf_{n}"),
                mem=mem,
                stack={},
                path_cond=be.bool_const(True),
            )
            exe = _SymbolicX86Executor(
                be, kernel.code_bytes, kernel.metadata.get("code_end", len(kernel.code_bytes)), bounds
            )
            terminals = exe.run(st0)
            if not terminals:
                raise RuntimeError(f"no terminal path reached for len={n}")

            ref_limbs = []
            carry = cin_bit
            for i in range(n):
                s = be.add(
                    be.add(be.zext(dst_init[i], 1), be.zext(src_init[i], 1)),
                    be.zext(carry, 64),
                )
                ref_limbs.append(be.extract(63, 0, s))
                carry = be.extract(64, 64, s)
            ref_carry64 = be.zext(carry, 63)
            out_region = "dst" if aliasing == "disjoint" else "shared"

            any_bad = be.bool_const(False)
            for term in terminals:
                ok = be.band(
                    _check_callee_saved(be, term, saved),
                    be.eq(term.gprs["rax"], ref_carry64),
                )
                for i in range(n):
                    ok = be.band(ok, be.eq(term.mem[out_region][i * 8], ref_limbs[i]))
                any_bad = be.bor(any_bad, be.band(term.path_cond, be.bnot(ok)))
            return any_bad

        for cls in (_BitwuzlaBackend, _Z3Backend):
            res = _run_isolated_backend(cls, lambda be: {"status": be.check_unsat(build_for_n(be))})
            st = res.get("status", "error")
            if "error" in res:
                err_info[f"{cls.name}_len{n}_error"] = res["error"]
            if cls.name == "bitwuzla" and st != "unsat":
                bz_overall = st
                failing_len = n
            if cls.name == "z3" and st != "unsat":
                z3_overall = st
                failing_len = n
        if bz_overall != "unsat" or z3_overall != "unsat":
            break

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return DualSmtResult(
        property_name=f"adx_add_carry[{kernel.symbol},{aliasing}]",
        bitwuzla_status=bz_overall,
        z3_status=z3_overall,
        verified=(bz_overall == "unsat" and z3_overall == "unsat"),
        elapsed_ms=round(dt_ms, 2),
        details={
            "lengths": list(lengths),
            "aliasing": aliasing,
            "failing_len": failing_len,
            "code_sha256": kernel.code_sha256,
            **err_info,
        },
    )


# ---------------------------------------------------------------------------
# Family 3 Verification: AVX2 vpshufb ASCII Bitmask Scanner (Page-Safe!)
# ---------------------------------------------------------------------------

def _spec_ascii_ranges(pred: AsciiPredicate) -> List[Tuple[int, int]]:
    """Compress 128-bit ASCII truth table into minimal inclusive byte ranges."""
    ranges: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for ch in range(128):
        if (pred.ascii_bits >> ch) & 1:
            if start is None:
                start = ch
        else:
            if start is not None:
                ranges.append((start, ch - 1))
                start = None
    if start is not None:
        ranges.append((start, 127))
    return ranges


def verify_avx2_ascii_mask(
    kernel: SynthesizedKernel,
    pred: AsciiPredicate,
    lengths: Sequence[int] = (0, 1, 7, 15, 31, 32, 33, 63, 64, 65),
) -> DualSmtResult:
    """Verify decoded AVX2 machine code + strict page-safety in Bitwuzla & Z3."""
    if not lengths:
        return DualSmtResult(
            property_name=f"avx2_ascii_mask[{kernel.symbol},{pred.mode}]",
            bitwuzla_status="error",
            z3_status="error",
            verified=False,
            elapsed_ms=0.0,
            details={"lengths": [], "mode": pred.mode, "error": "lengths must be non-empty"},
        )
    ranges = _spec_ascii_ranges(pred)

    def _spec_byte_matches(be: _BVBackend, b: Any) -> Any:
        is_ascii = be.ult(b, be.bv_const(128, 8))
        ascii_m = be.bool_const(False)
        for lo, hi in ranges:
            if lo == hi:
                cond = be.eq(b, be.bv_const(lo, 8))
            else:
                cond = be.band(be.uge(b, be.bv_const(lo, 8)), be.ule(b, be.bv_const(hi, 8)))
            ascii_m = be.bor(ascii_m, cond)
        return be.ite(is_ascii, ascii_m, be.bool_const(pred.non_ascii_match))

    t0 = time.perf_counter()
    bz_overall = "unsat"
    z3_overall = "unsat"
    total_paths = 0
    failing_len: Optional[int] = None
    err_info: Dict[str, str] = {}

    for n in lengths:
        def build_for_n(be: _BVBackend) -> Tuple[Any, int]:
            gprs, saved = _init_gprs(be)
            buf = [be.bv_var(f"ch_{n}_{i}", 8) for i in range(n)]
            mem = {"buf": {i: buf[i] for i in range(n)}}
            bounds = {"buf": n}
            gprs["rdi"] = _PtrVal("buf", 0)
            gprs["rsi"] = be.bv_const(n, 64)

            st0 = _ExecState(
                ip=0,
                gprs=gprs,
                ymms={f"ymm{i}": be.bv_var(f"init_ymm{i}_{n}", 256) for i in range(16)},
                cf=be.bool_var(f"init_cf_{n}"),
                of=be.bool_var(f"init_of_{n}"),
                zf=be.bool_var(f"init_zf_{n}"),
                sf=be.bool_var(f"init_sf_{n}"),
                mem=mem,
                stack={},
                path_cond=be.bool_const(True),
                ymm_dirty=False,
            )
            exe = _SymbolicX86Executor(
                be,
                kernel.code_bytes,
                kernel.metadata.get("code_end", len(kernel.code_bytes)),
                bounds,
                byte_addressed=True,
            )
            terminals = exe.run(st0)
            if not terminals:
                raise RuntimeError(f"no terminal path reached for len={n}")

            if pred.mode == "all_match":
                all_ok = be.bool_const(True)
                for i in range(n):
                    all_ok = be.band(all_ok, _spec_byte_matches(be, buf[i]))
                ref_ret = be.ite(all_ok, be.bv_const(1, 64), be.bv_const(0, 64))
            else:
                ref_ret = be.bv_const(n, 64)
                for i in range(n - 1, -1, -1):
                    ref_ret = be.ite(
                        _spec_byte_matches(be, buf[i]),
                        ref_ret,
                        be.bv_const(i, 64),
                    )

            any_bad = be.bool_const(False)
            for term in terminals:
                ok = be.band(
                    _check_callee_saved(be, term, saved),
                    be.eq(term.gprs["rax"], ref_ret),
                )
                any_bad = be.bor(any_bad, be.band(term.path_cond, be.bnot(ok)))
            return any_bad, len(terminals)

        for cls in (_BitwuzlaBackend, _Z3Backend):
            def _task_avx(be: _BVBackend) -> Dict[str, Any]:
                bad_n, n_paths = build_for_n(be)
                return {"status": be.check_unsat(bad_n), "n_paths": n_paths}

            res = _run_isolated_backend(cls, _task_avx)
            if cls.name == "bitwuzla":
                total_paths += int(res.get("n_paths", 0))
            st = res.get("status", "error")
            if "error" in res:
                err_info[f"{cls.name}_len{n}_error"] = res["error"]
            if cls.name == "bitwuzla" and st != "unsat":
                bz_overall = st
                failing_len = n
            if cls.name == "z3" and st != "unsat":
                z3_overall = st
                failing_len = n
        if bz_overall != "unsat" or z3_overall != "unsat":
            break

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return DualSmtResult(
        property_name=f"avx2_ascii_mask[{kernel.symbol},{pred.mode}]",
        bitwuzla_status=bz_overall,
        z3_status=z3_overall,
        verified=(bz_overall == "unsat" and z3_overall == "unsat"),
        elapsed_ms=round(dt_ms, 2),
        details={
            "lengths": list(lengths),
            "mode": pred.mode,
            "total_paths_verified": total_paths,
            "page_safe": True,
            "failing_len": failing_len,
            "code_sha256": kernel.code_sha256,
            **err_info,
        },
    )
