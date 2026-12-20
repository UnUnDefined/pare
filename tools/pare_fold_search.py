"""Discover stopping and block-combination laws for pure u32 reductions.

Given a step F(state, item) with optional invariant k, seek a value z and
binary expression G with the following independent properties:

    F(z, x) = z
    F(F(s, x), y) = F(s, G(x, y))
    G(G(x, y), z) = G(x, G(y, z))

The latter two laws let a nonempty run of consecutive items be summarized
before applying F once. By induction, applying such blocks in order has the
same final state. No identity, lane permutation, padding, source equivalence
or memory safety follows from these queries. An empty slice returns its seed.
"""

from __future__ import annotations

import time

import z3

if __package__:
    from .pare_discover_v2 import _lower
    from .pare_ir_v2 import Op
else:
    from pare_discover_v2 import _lower
    from pare_ir_v2 import Op


OPS = ("add", "sub", "mul", "and", "or", "xor", "min", "max", "sat_add", "sat_sub")
MAX = 2**32 - 1


def _candidates(step):
    """Validate the JSON tree before introducing any auxiliary solver names."""
    stack = [step]
    literals = {0, MAX}
    has_k = False
    nodes = 0
    while stack:
        term = stack.pop()
        nodes += 1
        if nodes > 255:
            raise ValueError("step exceeds search limit of 255 nodes")
        if type(term) is int and 0 <= term <= MAX:
            literals.add(term)
        elif type(term) is str and term in ("acc", "elem", "k"):
            has_k |= term == "k"
        elif isinstance(term, (list, tuple)) and len(term) == 3 and isinstance(term[0], str):
            Op(term[0])
            stack.extend(term[1:])
        else:
            raise ValueError("expected a u32 literal, acc/elem/k, or [op, left, right]")
    return (["k"] if has_k else []) + sorted(literals)


class _StopSearch(Exception):
    pass


def discover(step, *, timeout_ms=3000) -> dict:
    """Return independently proved absorber and merge, or None for either.

    The solver searches only this finite grammar. A miss makes no claim
    about the existence of outside solutions. The budget covers both
    searches together. An unknown answer cannot admit a candidate.
    """
    if type(timeout_ms) is not int or not 0 <= timeout_ms <= 2**31 - 1:
        raise ValueError("expected a nonnegative integer timeout in milliseconds")
    deadline = time.monotonic_ns() + timeout_ms * 1_000_000
    stops = _candidates(step)
    queries = []
    evidence = {
        "solver": "z3 " + z3.get_version_string(),
        "bits": 32,
        "timeout_ms": timeout_ms,
        "queries": queries,
        "timed_out": False,
    }
    result = {"absorber": None, "merge": None, "evidence": evidence}
    if not timeout_ms:
        evidence["timed_out"] = True
        return result

    def prove(law, candidate, bad, variables, partition="all"):
        record = {"law": law, "candidate": candidate, "partition": partition}
        queries.append(record)
        solver = z3.SolverFor("QF_BV")
        solver.add(bad)
        remaining = (deadline - time.monotonic_ns()) // 1_000_000
        if remaining <= 0:
            evidence["timed_out"] = True
            record.update(result="unknown", reason="budget exhausted")
            raise _StopSearch
        solver.set(timeout=remaining)
        outcome = solver.check()
        if time.monotonic_ns() >= deadline:
            evidence["timed_out"] = True
            record.update(result="unknown", reason="budget exhausted")
            raise _StopSearch
        record["result"] = str(outcome)
        if outcome == z3.unsat:
            return True
        if outcome == z3.sat:
            model = solver.model()
            record["counterexample"] = {
                str(v): model.eval(v, model_completion=True).as_long() for v in variables
            }
        else:
            record["reason"] = solver.reason_unknown()
            if "timeout" in record["reason"]:
                evidence["timed_out"] = True
                raise _StopSearch
        return False

    acc, x, y, z, k = z3.BitVecs("acc elem next last k", 32)
    term = _lower(step, 32)

    def update(state, item):
        return z3.substitute(term, (acc, state), (x, item))

    try:
        for candidate in stops:
            value = _lower(candidate, 32)
            if prove("absorber", candidate, update(value, x) != value, (x, k)):
                result["absorber"] = candidate
                break

        target = update(term, y)
        # Exhaustive, disjoint partitions. The carry split makes bit-vector
        # proofs of some successful merges much cheaper than a single query.
        carry = z3.ULT(x + y, x)
        for op in OPS:
            merged = _lower((op, x, y), 32)
            bad = target != update(acc, merged)
            if not prove("merge", op, z3.And(carry, bad), (acc, x, y, k), "carry"):
                continue
            if not prove("merge", op, z3.And(z3.Not(carry), bad), (acc, x, y, k), "no_carry"):
                continue
            left = _lower((op, merged, z), 32)
            right = _lower((op, x, _lower((op, y, z), 32)), 32)
            if prove("associativity", op, left != right, (x, y, z)):
                result["merge"] = op
                break
    except _StopSearch:
        pass
    return result


def steady_input(step, init, stop):
    """Find a constant slice that cannot trigger our early exit, for timing only.

    If F(s,x)=s and s differs from the stopping value, every nonempty
    prefix of [x,x,...] also ends at s. A miss proves nothing about timing.
    """
    if stop is None:
        return None
    acc, elem, k = z3.BitVecs("acc elem k", 32)
    solver = z3.SolverFor("QF_BV")
    solver.set(timeout=200)
    solver.add(_lower(step, 32) == acc, acc != _lower(stop, 32))
    if type(init) is int:
        solver.add(acc == init)
    if solver.check() != z3.sat:
        return None
    model = solver.model()
    return [model.eval(v, model_completion=True).as_long() for v in (acc, k, elem)]
