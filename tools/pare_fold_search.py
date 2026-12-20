"""Discover stopping and block-combination laws for pure integer reductions.

Given a step F(state, item) with optional invariant k, seek a value z and
binary expression G with the following independent properties:

    F(z, x) = z
    F(F(s, x), y) = F(s, G(x, y))
    G(G(x, y), z) = G(x, G(y, z))

The latter two laws let a nonempty run of consecutive items be summarized
before applying F once. By induction, applying such blocks in order has the
same final state. No identity, lane permutation, padding, source equivalence
or memory safety follows from these queries. An empty slice returns its seed.

In mapped mode also try F(F(s,x),y) = F(s,G(h(x),h(y))) for item-only
subtrees h. Check singleton summaries and the induction step separately.
"""

from __future__ import annotations

import time

import z3

if __package__:
    from .pare_discover_v2 import _lower as _primitive
    from .pare_ir_v2 import Op
else:
    from pare_discover_v2 import _lower as _primitive
    from pare_ir_v2 import Op


OPS = ("add", "sub", "mul", "and", "or", "xor", "min", "max", "sat_add", "sat_sub")

_CMP = {
    "eq": lambda x, y: x == y, "ne": lambda x, y: x != y,
    "slt": lambda x, y: x < y, "sgt": lambda x, y: x > y,
    "sle": lambda x, y: x <= y, "sge": lambda x, y: x >= y,
    "ult": z3.ULT, "ugt": z3.UGT, "ule": z3.ULE, "uge": z3.UGE,
}


def _lower(term, bits):
    """Extend the existing word grammar locally for signed extrema and selects."""
    if not isinstance(term, (tuple, list)):
        return _primitive(term, bits)
    if term[0] == "select":
        _, (pred, x, y), a, b = term
        return z3.If(_CMP[pred](_lower(x, bits), _lower(y, bits)),
                     _lower(a, bits), _lower(b, bits))
    op, x, y = term
    a, b = _lower(x, bits), _lower(y, bits)
    if op in ("smin", "smax"):
        return z3.If(a < b if op == "smin" else a > b, a, b)
    return _primitive((op, a, b), bits)


def _maps(term):
    """Enumerate state-independent subtrees containing the current item."""
    if not isinstance(term, (tuple, list)):
        return

    def leaves(t):
        if isinstance(t, (tuple, list)):
            for child in t[1:]:
                yield from leaves(child)
        else:
            yield t

    args = set(leaves(term))
    if "elem" in args and "acc" not in args:
        yield term
    for child in term[1:]:
        if isinstance(child, (tuple, list)) and child[0] not in _CMP:
            yield from _maps(child)


def _candidates(step, bits=32):
    """Validate the JSON tree before introducing any auxiliary solver names."""
    stack = [step]
    limit = (1 << bits) - 1
    literals = {0, limit}
    has_k = False
    nodes = 0
    while stack:
        term = stack.pop()
        nodes += 1
        if nodes > 255:
            raise ValueError("step exceeds search limit of 255 nodes")
        if type(term) is int and 0 <= term <= limit:
            literals.add(term)
        elif type(term) is str and term in ("acc", "elem", "k"):
            has_k |= term == "k"
        elif isinstance(term, (list, tuple)) and len(term) == 3 and isinstance(term[0], str):
            if term[0] in ("smin", "smax"):
                literals.update({1 << (bits - 1), (1 << (bits - 1)) - 1})
            else:
                Op(term[0])
            stack.extend(term[1:])
        else:
            if (isinstance(term, (list, tuple)) and len(term) == 4 and term[0] == "select"
                    and isinstance(term[1], (list, tuple)) and len(term[1]) == 3
                    and isinstance(term[1][0], str) and term[1][0] in _CMP):
                stack.extend(term[1][1:])
                stack.extend(term[2:])
                continue
            raise ValueError(f"invalid u{bits} fold expression")
    return (["k"] if has_k else []) + sorted(literals)


class _StopSearch(Exception):
    pass


def discover(step, *, timeout_ms=3000, bits=32, pre_map=False) -> dict:
    """Return independently proved absorber and merge, or None for either.

    Pass pre_map=True for the wider IR grammar and mapped summaries.
    The solver searches only this finite grammar. A miss makes no claim
    about the existence of outside solutions. The budget covers both
    searches together. An unknown answer cannot admit a candidate.
    """
    if type(timeout_ms) is not int or not 0 <= timeout_ms <= 2**31 - 1:
        raise ValueError("expected a nonnegative integer timeout in milliseconds")
    deadline = time.monotonic_ns() + timeout_ms * 1_000_000
    if type(bits) is not int or bits not in (8, 16, 32, 64):
        raise ValueError("unsupported word size")
    stops = _candidates(step, bits)
    queries = []
    evidence = {
        "solver": "z3 " + z3.get_version_string(),
        "bits": bits,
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
        solver.add(z3.simplify(bad, som=True) if pre_map else bad)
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

    acc, x, y, z, k = z3.BitVecs("acc elem next last k", bits)
    term = _lower(step, bits)

    def update(state, item):
        return z3.substitute(term, (acc, state), (x, item))

    try:
        for candidate in stops:
            value = _lower(candidate, bits)
            if prove("absorber", candidate, update(value, x) != value, (x, k)):
                result["absorber"] = candidate
                break

        target = update(term, y)
        # Exhaustive, disjoint partitions. The carry split makes bit-vector
        # proofs of some successful merges much cheaper than a single query.
        carry = z3.ULT(x + y, x)
        ops = OPS + (("smin", "smax") if pre_map else ())
        if pre_map and isinstance(step, (tuple, list)) and step[0] in ops:
            ops = (step[0],) + tuple(op for op in ops if op != step[0])
        for op in ops:
            merged = _lower((op, x, y), bits)
            bad = target != update(acc, merged)
            if not prove("merge", op, z3.And(carry, bad), (acc, x, y, k), "carry"):
                continue
            if not prove("merge", op, z3.And(z3.Not(carry), bad), (acc, x, y, k), "no_carry"):
                continue
            left = _lower((op, merged, z), bits)
            right = _lower((op, x, _lower((op, y, z), bits)), bits)
            if prove("associativity", op, left != right, (x, y, z)):
                result["merge"] = op
                break
        if pre_map and result["merge"] is None:
            for h in _maps(step):
                hx = _lower(h, bits)
                hy = z3.substitute(hx, (x, y))
                # Also prove singleton and arbitrary-summary extension.
                # Pair equality plus associativity alone would leave a gap
                # when applying the law to three or more mapped items.
                if not prove("singleton", h, update(acc, hx) != term, (acc, x, k)):
                    continue
                for op in ops:
                    candidate = {"map": h, "merge": op}

                    def combine(a, b):
                        return _lower((op, a, b), bits)

                    if not prove("mapped_merge", candidate, target != update(acc, combine(hx, hy)),
                                 (acc, x, y, k)):
                        continue
                    if not prove("extension", candidate, target != update(acc, combine(x, hy)),
                                 (acc, x, y, k)):
                        continue
                    if prove("associativity", candidate,
                             combine(combine(x, y), z) != combine(x, combine(y, z)), (x, y, z)):
                        result.update(merge=op, pre_map=h)
                        break
                if result["merge"] is not None:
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
