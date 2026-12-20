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

In mapped mode also try F(s,x) = G(s,h(x)), with G combining summaries.
Check singleton summaries and the induction step separately. The fallback
allows applying F itself to already mapped items only for idempotent maps.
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


def _leaves(t):
    if isinstance(t, (tuple, list)):
        for child in t[1:]:
            yield from _leaves(child)
    else:
        yield t


def _maps(term):
    """Enumerate state-independent subtrees containing the current item."""
    if not isinstance(term, (tuple, list)):
        return
    args = set(_leaves(term))
    if "elem" in args and "acc" not in args:
        yield term
    for child in term[1:]:
        if isinstance(child, (tuple, list)) and child[0] not in _CMP:
            yield from _maps(child)


def _mapped_step(step):
    """Propose a summary map, including reassociated wrapping additions."""
    if not isinstance(step, (tuple, list)) or len(step) != 3:
        return None
    op, lhs, rhs = step
    if (op in (*OPS, "smin", "smax") and lhs == "acc"
            and any(term == rhs for term in _maps(rhs))):
        return op, rhs
    # An optimizer can reassociate (s - x) + g(x). Move the subtraction
    # into h only as a proposal. Prove against the original step below.
    if (op == "add" and isinstance(lhs, (tuple, list)) and lhs[0] in ("add", "sub")
            and lhs[1] == "acc" and not any(v == "acc" for v in _leaves([op, lhs[2], rhs]))):
        return op, [lhs[0], rhs, lhs[2]]
    return None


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
        # Reject spurious absorbers with a concrete witness first. Asking
        # a SAT solver to find a witness for wide nonlinear steps can use
        # the entire search budget before the merge proof is attempted.
        # Only an unrestricted UNSAT result can establish a law.
        if pre_map and law == "absorber":
            for item in (0, 1, 2, (1 << bits) - 1):
                values = (item, 0)
                bindings = [(v, z3.BitVecVal(n, bits)) for v, n in zip(variables, values, strict=True)]
                if z3.is_true(z3.simplify(z3.substitute(bad, *bindings))):
                    record.update(result="sat", counterexample={str(v): n for v, n in zip(variables, values)},
                                  witness="constant substitution")
                    return False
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
        # A mapped reduction combines *summaries*, without applying h again.
        # In particular h(x)=x*x need not be idempotent. Verify the original
        # step against the singleton and extension equations, then check G.
        if pre_map and (mapped := _mapped_step(step)):
            op, h = mapped
            hx = _lower(h, bits)
            hy = z3.substitute(hx, (x, y))

            def join(a, b):
                return _lower((op, a, b), bits)

            candidate = {"map": h, "merge": op}
            if (prove("singleton", candidate, join(acc, hx) != term, (acc, x, k))
                    and prove("mapped_merge", candidate, target != join(acc, join(hx, hy)),
                              (acc, x, y, k))
                    and prove("extension", candidate, update(join(acc, x), y) != join(acc, join(x, hy)),
                              (acc, x, y, k))
                    and prove("associativity", candidate, join(join(x, y), z) != join(x, join(y, z)),
                              (x, y, z))):
                result.update(merge=op, pre_map=h)
                return result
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


def discover_tuple(kind, *, bits, timeout_ms):
    """Check singleton, arbitrary-summary extension and associativity for a pair.

    Adler summaries carry a length in addition to the two state differences.
    Verify polynomial identities over the integers before quotienting by
    65521. Each one-byte update fits u32 for reduced input state.
    """
    if kind not in ("adler32", "sum_sq", "min_max", "signed_min_max"):
        raise ValueError(kind)
    if bits not in (8, 16, 32, 64) or kind == "adler32" and bits != 32:
        raise ValueError(bits)
    deadline = time.monotonic() + timeout_ms / 1000
    evidence = dict(solver="z3 " + z3.get_version_string(), bits=bits, timeout_ms=timeout_ms,
                    queries=[], timed_out=False)
    result = dict(absorber=None, merge=None, evidence=evidence)

    if kind == "adler32":
        a, b, x = z3.Ints("a b x")
        left, mid, right = [z3.Ints(f"{s}n {s}a {s}b") for s in "lmr"]
        single = (1, x, x)
        evidence["modulus"] = 65521

        def merge(l, r):
            return l[0] + r[0], l[1] + r[1], l[2] + r[2] + l[1] * r[0]

        def apply(state, s):
            return state[0] + s[1], state[1] + state[0] * s[0] + s[2]

        def step(u, v):
            return u + x, v + (u + x)
    else:
        a, b, x = z3.BitVecs("a b x", bits)
        left, mid, right = [z3.BitVecs(f"{s}a {s}b", bits) for s in "lmr"]
        single = (x, x*x) if kind == "sum_sq" else (x, x)
        less = z3.ULT if kind == "min_max" else lambda u, v: u < v

        def merge(l, r):
            if kind == "sum_sq":
                return l[0] + r[0], l[1] + r[1]
            return (z3.If(less(l[0], r[0]), l[0], r[0]),
                    z3.If(less(l[1], r[1]), r[1], l[1]))

        apply = merge

        def step(u, v):
            if kind == "sum_sq":
                return u + x, v + x*x
            return z3.If(less(x, u), x, u), z3.If(less(x, v), v, x)

    for law, lhs, rhs in (
        ("singleton", step(a, b), apply((a, b), single)),
        ("extension", step(*apply((a, b), left)), apply((a, b), merge(left, single))),
        ("associativity", merge(merge(left, mid), right), merge(left, merge(mid, right))),
    ):
        remaining = int(1000 * (deadline - time.monotonic()))
        if remaining <= 0:
            evidence["timed_out"] = True
            return result
        solver = z3.Solver()
        solver.set(timeout=remaining)
        solver.add(z3.simplify(z3.Or(*(i != j for i, j in zip(lhs, rhs, strict=True))), som=True))
        outcome = solver.check()
        evidence["queries"].append(dict(law=law, candidate=kind, result=str(outcome)))
        if outcome != z3.unsat:
            evidence["timed_out"] = outcome == z3.unknown
            return result
    result["merge"] = kind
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
