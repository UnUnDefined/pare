"""Scalar QF_BV semantics. Pointer provenance stays separate from byte offsets.

On defined LLVM executions, no-wrap, exact, inbounds, range and samesign
annotations can only restrict the domain. Never use them as solver premises.
Prove a refinement on the larger domain using ordinary modular arithmetic.
"""
from dataclasses import dataclass
import hashlib
import re
import time

import z3 as z

from .llvm import Reject, require


def bv(n, bits=64):
    return z.BitVecVal(n, bits)


def flag(cond):
    return z.If(cond, bv(1, 1), bv(0, 1))


def width(ty):
    require(ty in ("i1", "i8", "i16", "i32", "i64"), "scalar_type")
    return int(ty[1:])


@dataclass(frozen=True, eq=False)
class Pointer:
    root: object
    offset: z.BitVecRef


def compare(pred, a, b):
    if isinstance(a, Pointer):
        require(a.root is b.root and pred in ("eq", "ne"), "pointer_comparison")
        a, b = a.offset, b.offset
    return {"eq": a == b, "ne": a != b, "ugt": z.UGT(a, b), "uge": z.UGE(a, b),
            "ult": z.ULT(a, b), "ule": z.ULE(a, b), "sgt": a > b, "sge": a >= b,
            "slt": a < b, "sle": a <= b}[pred]


BINARY = {
    "add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
    "and": lambda a, b: a & b, "or": lambda a, b: a | b, "xor": lambda a, b: a ^ b,
    "shl": lambda a, b: a << b, "lshr": z.LShR, "ashr": lambda a, b: a >> b,
}
PURE = set(BINARY) | {"icmp", "select", "trunc", "sext", "zext", "extractvalue",
                      "insertvalue", "bitcast", "gep", "call"}
INTRINSIC = re.compile(
    r"llvm\.([su](?:add|sub)\.with\.overflow|[su]m(?:ax|in)|ctpop|bitreverse|bswap|fsh[lr])\.i(8|16|32|64)"
)


def intrinsic(op, args):
    a = args[0]
    w = a.size()
    if op == "ctpop":
        return sum(z.ZeroExt(w - 1, z.Extract(i, i, a)) for i in range(w))
    if op in ("bitreverse", "bswap"):
        step = 8 if op == "bswap" else 1
        return z.Concat(*[z.Extract(i + step - 1, i, a) for i in range(0, w, step)])
    b = args[1]
    if op.endswith(".with.overflow"):
        ext = z.SignExt if op[0] == "s" else z.ZeroExt
        wide = BINARY[op[1:4]](ext(1, a), ext(1, b))
        result = z.Extract(w - 1, 0, wide)
        return result, flag(wide != ext(1, result))
    if op in ("fshl", "fshr"):
        count = z.ZeroExt(w, z.URem(args[2], bv(w, w)))
        both = z.Concat(a, b)
        if op == "fshl":
            return z.Extract(2*w - 1, w, both << count)
        return z.Extract(w - 1, 0, z.LShR(both, count))
    pred = op[0] + ("gt" if op[1:] == "max" else "lt")
    return z.If(compare(pred, a, b), a, b)


def lift(v, get, check):
    """Evaluate one whitelisted instruction. No default uninterpreted operators."""
    op = v.op
    require(op in PURE, "unsupported_" + op)
    if op == "call":
        key = v.intrinsic
        if key == "llvm.experimental.noalias.scope.decl":
            return
        if key == "llvm.assume":
            check(get(v.args[0]) == 1, "unproved_assume")
            return
        match = INTRINSIC.fullmatch(key)
        require(match, "untrusted_call")
        return intrinsic(match[1], [get(x) for x in v.args[:-1]])
    if op == "gep":
        p = get(v.args[0])
        i = get(v.args[-1])
        require(isinstance(p, Pointer) and v.ty == "ptr", "gep_pointer")
        return Pointer(p.root, p.offset + z.SignExt(64 - i.size(), i) * v.scale)
    a = get(v.args[0])
    if op in BINARY:
        b = get(v.args[1])
        if op in ("shl", "lshr", "ashr"):
            check(z.ULT(b, a.size()), "shift_range")
        return BINARY[op](a, b)
    if op == "icmp":
        return flag(compare(v.pred, a, get(v.args[1])))
    if op == "select":
        x, y = map(get, v.args[1:])
        if isinstance(x, Pointer):
            require(x.root is y.root, "select_provenance")
            return Pointer(x.root, z.If(a == 1, x.offset, y.offset))
        return z.If(a == 1, x, y)
    if op == "extractvalue":
        return a[v.index]
    if op == "insertvalue":
        result = list(a)
        result[v.index] = get(v.args[1])
        return tuple(result)
    if op == "bitcast":
        require(v.ty == v.args[0].ty, "bitcast_type")
        return a
    w = width(v.ty)
    if op == "trunc":
        return z.Extract(w - 1, 0, a)
    return (z.ZeroExt if op == "zext" else z.SignExt)(w - a.size(), a)


# Cache *only* successful solver obligations. CFG, effects, escapes, bindings
# and ABI are always checked again. Include the actual formula so that a
# different guard, LUT, induction seed or external value cannot reuse a proof.
_PROOFS = {}


class Proof:
    def __init__(self, timeout_ms):
        self.limit = timeout_ms
        self.checks = []
        self.ms = 0.0

    def check(self, condition, reason):
        self.checks.append((condition, reason))

    def prove(self, digest, unroll):
        require(self.limit > 0 and self.checks, "solver_budget")
        counterexample = z.Or(*[z.Not(c) for c, _ in self.checks])
        key = digest, hashlib.sha256(counterexample.sexpr().encode()).digest()
        if key not in _PROOFS:
            solver = z.SolverFor("QF_BV")
            solver.add(z.simplify(counterexample))
            solver.set(timeout=self.limit)
            start = time.perf_counter()
            verdict = solver.check()
            self.ms = (time.perf_counter() - start) * 1000
            if verdict == z.sat:
                model = solver.model()
                for cond, why in self.checks:
                    if z.is_false(model.eval(cond, model_completion=True)):
                        raise Reject(why)
                raise Reject("counterexample")
            require(verdict == z.unsat and self.ms <= self.limit, "solver_unknown_or_timeout")
            if len(_PROOFS) >= 4096:
                _PROOFS.clear()
            _PROOFS[key] = self.ms
        return dict(status="proved_unsat", z3_ms=round(_PROOFS[key], 3),
                    unroll_factor=unroll, loop_sha256=digest)
