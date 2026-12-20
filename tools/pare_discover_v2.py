"""Solver-backed discovery for Pare Loop IR v2.

Use Pare trees (also accepting the scanner's JSON arrays) or open Z3 bit-vector
terms. All successful results close a universal counterexample query with unsat.
Unknown and exhausted synthesis budgets raise Inconclusive.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import z3

if __package__:
    from .pare_ir_v2 import Op, Scalar
else:
    from pare_ir_v2 import Op, Scalar

TIMEOUT_MS = 5000
MAX_ROUNDS = 32


class Inconclusive(RuntimeError):
    """No theorem may be consumed for this query."""


def _solver():
    solver = z3.SolverFor("QF_BV")
    solver.set(timeout=TIMEOUT_MS)
    return solver


def _check(solver):
    status = solver.check()
    if status == z3.unknown:
        raise Inconclusive(solver.reason_unknown())
    return status


def _proved(law):
    solver = _solver()
    solver.add(z3.Not(z3.simplify(law, som=True)))
    return _check(solver) == z3.unsat


def _var(v, bits):
    # NUL truncates C strings. Numeric Z3 symbols also cannot round-trip
    # as named parameter witnesses, so reject aliases at the boundary.
    if type(v) is str and v and "\0" not in v:
        return z3.BitVec(v, bits)
    if (
        z3.is_bv(v)
        and v.ctx == z3.main_ctx()
        and z3.is_const(v)
        and v.size() == bits
        and v.decl().kind() == z3.Z3_OP_UNINTERPRETED
        and v.eq(z3.BitVec(v.decl().name(), bits))
    ):
        return v
    raise ValueError(f"expected a u{bits} variable")


def _binders(bits, *names):
    if type(bits) is not int:
        raise ValueError("invalid bit width")
    Scalar(f"u{bits}")
    bindings = tuple(_var(v, bits) for v in names)
    if len(set(bindings)) != len(bindings):
        raise ValueError("binders must be distinct")
    return bindings


def _lower(e, bits):
    """Only the meaning of each primitive belongs here. No property hints."""
    if z3.is_bv(e) and e.ctx == z3.main_ctx() and e.size() == bits:
        return e
    if type(e) is str:
        return _var(e, bits)
    if type(e) is int and 0 <= e < 1 << bits:
        return z3.BitVecVal(e, bits)
    if not isinstance(e, (list, tuple)):
        raise ValueError(f"invalid u{bits} term {e!r}")
    op, left, right = e
    x = _lower(left, bits)
    y = _lower(right, bits)
    match Op(op):
        case Op.ADD:
            return x + y
        case Op.SUB:
            return x - y
        case Op.MUL:
            return x * y
        case Op.AND:
            return x & y
        case Op.OR:
            return x | y
        case Op.XOR:
            return x ^ y
        case Op.SHL:
            return x << (y & (bits - 1))
        case Op.SHR:
            return z3.LShR(x, y & (bits - 1))
        case Op.MIN:
            return z3.If(z3.ULT(x, y), x, y)
        case Op.MAX:
            return z3.If(z3.UGT(x, y), x, y)
        case Op.SAT_ADD:
            return z3.If(z3.ULT(x + y, x), z3.BitVecVal(-1, bits), x + y)
        case Op.SAT_SUB:
            return z3.If(z3.ULT(x, y), z3.BitVecVal(0, bits), x - y)
        case Op.EQ:
            test = x == y
        case Op.UGE:
            test = z3.UGE(x, y)
        case _:
            raise ValueError(f"unsupported operator {op!r}")
    return z3.If(test, z3.BitVecVal(1, bits), z3.BitVecVal(0, bits))


def _variables(term, bits):
    """Require a quantifier-free BV term with same-width free words."""
    stack, seen, variables = [term], set(), []
    while stack:
        t = stack.pop()
        if t.get_id() in seen:
            continue
        seen.add(t.get_id())
        if not z3.is_app(t) or not (z3.is_bv(t) or z3.is_bool(t)):
            raise ValueError("expected QF_BV expression")
        if t.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            variables.append(_var(t, bits))
        stack.extend(t.children())
    return variables


def discover_absorber(expr, acc_var, elem_var, bits) -> int | str | None:
    """Find a literal or invariant parameter z with step(z, x) == z for all x."""
    acc, elem = _binders(bits, acc_var, elem_var)
    law = _lower(expr, bits) == acc
    inputs = [v for v in _variables(law, bits) if not v.eq(acc)]

    # Parameter candidates must work for every setting of all parameters.
    for v in inputs:
        if not v.eq(elem) and _proved(z3.substitute(law, (acc, v))):
            return v.decl().name()

    # CEGIS leaves acc free in the sample solver and fixes it in the verifier.
    # Each counterexample excludes at least the last bad candidate.
    samples = _solver()
    for seed in (0, (1 << bits) - 1):
        substitutions = [(v, z3.BitVecVal(seed, bits)) for v in inputs]
        samples.add(z3.substitute(law, *substitutions))
    for _ in range(MAX_ROUNDS):
        if _check(samples) == z3.unsat:
            return None
        z = samples.model().eval(acc, model_completion=True)
        verifier = _solver()
        verifier.add(z3.Not(z3.substitute(law, (acc, z))))
        if _check(verifier) == z3.unsat:
            return z.as_long()
        model = verifier.model()
        example = [(v, model.eval(v, model_completion=True)) for v in inputs]
        samples.add(z3.substitute(law, *example))
    raise Inconclusive("absorber synthesis budget exhausted")


def discover_associativity(expr, a, b, c, bits) -> bool:
    """Prove associativity for all words and fixed but arbitrary parameters."""
    a, b, c = _binders(bits, a, b, c)
    term = _lower(expr, bits)
    if any(v.eq(c) for v in _variables(term, bits)):
        raise ValueError("third operand would capture an invariant parameter")

    def f(x, y):
        return z3.substitute(term, (a, x), (b, y))

    return _proved(f(f(a, b), c) == f(a, f(b, c)))


Coefficient = int | z3.BitVecRef


@dataclass(frozen=True, slots=True)
class Transition:
    """F(s) = matrix * s + bias modulo 2**bits, in input mapping order."""

    matrix: tuple[tuple[Coefficient, ...], ...]
    bias: tuple[Coefficient, ...]


def discover_affine_or_matrix_recurrence(state_exprs: Mapping, bits: int) -> Transition | None:
    """Infer a scalar affine or 2x2 linear step, then prove all rows together.

    The mapping keys are the state binders. Other free words are invariants.
    Coefficients without parameters return as Python unsigned integers.
    """
    if not isinstance(state_exprs, Mapping) or len(state_exprs) not in (1, 2):
        raise ValueError("pass one or two ordered state bindings")
    states = _binders(bits, *state_exprs)
    terms = tuple(_lower(e, bits) for e in state_exprs.values())
    for term in terms:
        _variables(term, bits)

    def sample(term, basis=None):
        point = [(v, z3.BitVecVal(int(j == basis), bits)) for j, v in enumerate(states)]
        return z3.simplify(z3.substitute(term, *point), som=True)

    # Over Z/(2**w), 0 and the unit vectors determine every affine map.
    # No division or field assumption is needed. For a linear pair F(0) = 0.
    zero = z3.BitVecVal(0, bits)
    bias = (sample(terms[0]),) if len(states) == 1 else (zero, zero)
    matrix = []
    laws = []
    for term, offset in zip(terms, bias):
        row = tuple(z3.simplify(sample(term, j) - offset, som=True) for j in range(len(states)))
        matrix.append(row)
        laws.append(term == sum((a * x for a, x in zip(row, states)), offset))
    if not _proved(z3.And(*laws)):
        return None

    def coeff(value):
        return value.as_long() if z3.is_bv_value(value) else value

    return Transition(
        tuple(tuple(map(coeff, row)) for row in matrix),
        tuple(map(coeff, bias)),
    )
