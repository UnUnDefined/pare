"""Pare proof-guided bit-vector superoptimizer and abductive collapse-guard synthesizer.

Combines:
1. Memory-aware AVX2 cost modeling (explicitly rewarding dead-dst write-only
   elimination, constant fills, identity no-ops, and shared-DAG CSE).
2. Bounded equality-saturation / algebraic rewrite exploration + CEGIS
   bottom-up enumerator with live Z3 counterexample feedback.
3. Strict QF_BV Z3 equivalence proofs (unsat-only) with replayable .smt2
   obligations and SHA-256 digests.
4. Automatic Z3-abduced parameter collapse guards: point equalities,
   binary-searched intervals (e.g. k >= 0xFFFF_FFF8 -> no-op on threshold),
   and power-of-two shift strength reductions.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import time

MASK32 = (1 << 32) - 1
TIMEOUT_MS = 5000

COMMUTATIVE = {"add", "mul", "and", "or", "xor", "min", "max", "sat_add"}
ALL_OPS = {
    "add",
    "sub",
    "mul",
    "and",
    "or",
    "xor",
    "min",
    "max",
    "shl",
    "shr",
    "sat_add",
    "sat_sub",
}

DEFAULT_PROBES = [
    (0, 0, 0),
    (1, 1, 1),
    (MASK32, MASK32, MASK32),
    (0, MASK32, 0),
    (MASK32, 0, MASK32),
    (7, 13, 5),
    (13, 7, 1),
    (0x8000_0000, 0x7FFF_FFFF, 3),
    (0xFFFF_FFF0, 0x0000_0020, 0xFFFF_FFF8),
    (0x1234_5678, 0x9ABC_DEF0, 0x00FF_00FF),
    (0xDEAD_BEEF, 0xCAFE_BABE, 16),
    (42, 42, 0xFFFF_FFFF),
    (100, 250, 150),
    (250, 100, 50),
    (0x0001_0000, 0x0001_0000, 2),
    (3, 9, 0xAAAA_5555),
]


def _canon_key(node):
    if type(node) is str:
        order = {"dst": 0, "src": 1, "k": 2, "k_shift": 3}
        return (0, order.get(node, 99), node)
    if type(node) is int:
        return (1, node, "")
    return (2, expr_size(node), str(node))


def canonicalize(expr):
    """Deterministically order commutative children for reproducible IR & digests."""
    if isinstance(expr, tuple):
        op, a, b = expr[0], canonicalize(expr[1]), canonicalize(expr[2])
        if op in COMMUTATIVE and _canon_key(b) < _canon_key(a):
            a, b = b, a
        return (op, a, b)
    if isinstance(expr, list):
        return to_list(canonicalize(to_tuple(expr)))
    return expr


def to_tuple(expr):
    if isinstance(expr, list):
        return (expr[0], to_tuple(expr[1]), to_tuple(expr[2]))
    return expr


def to_list(expr):
    if isinstance(expr, tuple):
        return [expr[0], to_list(expr[1]), to_list(expr[2])]
    return expr


def leaves(expr) -> set:
    if isinstance(expr, (list, tuple)):
        return leaves(expr[1]) | leaves(expr[2])
    return {expr}


def vars_used(expr) -> set[str]:
    return {x for x in leaves(expr) if isinstance(x, str)}


def constants_used(expr) -> set[int]:
    return {x for x in leaves(expr) if type(x) is int}


def expr_size(expr) -> int:
    if isinstance(expr, (list, tuple)):
        return 1 + expr_size(expr[1]) + expr_size(expr[2])
    return 1


def eval_u32(expr, d: int, s: int, k: int) -> int:
    if expr == "dst":
        return d & MASK32
    if expr == "src":
        return s & MASK32
    if expr == "k":
        return k & MASK32
    if type(expr) is int:
        return expr & MASK32
    op, a, b = expr
    av = eval_u32(a, d, s, k)
    bv = eval_u32(b, d, s, k)
    if op == "add":
        return (av + bv) & MASK32
    if op == "sub":
        return (av - bv) & MASK32
    if op == "mul":
        return (av * bv) & MASK32
    if op == "and":
        return av & bv
    if op == "or":
        return av | bv
    if op == "xor":
        return av ^ bv
    if op == "min":
        return av if av < bv else bv
    if op == "max":
        return av if av > bv else bv
    if op == "shl":
        return (av << (bv & 31)) & MASK32
    if op == "shr":
        return (av & MASK32) >> (bv & 31)
    if op == "sat_add":
        res = av + bv
        return MASK32 if res > MASK32 else res
    if op == "sat_sub":
        return av - bv if av > bv else 0
    raise ValueError(f"unsupported op: {op}")


def fingerprint(expr, probes) -> tuple[int, ...]:
    return tuple(eval_u32(expr, d, s, k) for d, s, k in probes)


def _is_not(node):
    if isinstance(node, (list, tuple)) and node[0] == "xor":
        if node[2] == MASK32:
            return node[1]
        if node[1] == MASK32:
            return node[2]
    return None


def expr_cost(expr) -> tuple[int, int, int]:
    """Memory-aware AVX2 cost tuple (primary_cost, op_count, ast_size).

    Lower is strictly better:
    - Identity no-op (expr == "dst"): cost 0 (zero loads, zero stores).
    - Constant / scalar fill (no dst, no src): cost 2 (zero loads, pure fill).
    - Write-only (no dst read, reads src): base 8 (eliminates RMW + RFO traffic).
    - Read-modify-write (reads dst): base 18 (dst load + dst store; +6 if also reads src).
    - DAG CSE: repeated subtrees are counted once.
    """
    t = to_tuple(expr)
    if t == "dst":
        return (0, 0, 1)
    used = vars_used(t)
    if "dst" not in used and "src" not in used:
        return (2 + (0 if type(t) is int or t == "k" else 2), expr_size(t) // 2, expr_size(t))

    base = 8 if "dst" not in used else (24 if "src" in used else 18)
    seen = set()
    alu_cost = 0
    op_count = 0

    def walk(node):
        nonlocal alu_cost, op_count
        if not isinstance(node, tuple) or node in seen:
            return
        seen.add(node)
        op, a, b = node
        op_count += 1
        # Recognize vpandn: (a & !b) or (!a & b) as a single 1-uop instruction.
        if op == "and":
            inner_b = _is_not(b)
            inner_a = _is_not(a)
            if inner_b is not None:
                walk(a)
                walk(inner_b)
                alu_cost += 1
                return
            if inner_a is not None:
                walk(inner_a)
                walk(b)
                alu_cost += 1
                return
        walk(a)
        walk(b)
        if op == "mul":
            alu_cost += 4
        elif op == "sat_add":
            alu_cost += 4
        elif op == "sat_sub":
            alu_cost += 2
        else:
            alu_cost += 1

    walk(t)
    return (base + alu_cost, op_count, expr_size(t))


def classify_effect(expr) -> str:
    t = to_tuple(expr)
    if t == "dst":
        return "noop"
    if t == "src":
        return "copy_src"
    used = vars_used(t)
    if "dst" not in used and "src" not in used:
        return "fill"
    if "dst" not in used:
        return "write_only"
    return "read_modify_write"


def _z3_apply_op(z, op, av, bv):
    if op == "add":
        return av + bv
    if op == "sub":
        return av - bv
    if op == "mul":
        return av * bv
    if op == "and":
        return av & bv
    if op == "or":
        return av | bv
    if op == "xor":
        return av ^ bv
    if op == "min":
        return z.If(z.ULT(av, bv), av, bv)
    if op == "max":
        return z.If(z.UGT(av, bv), av, bv)
    if op == "shl":
        return av << (bv & z.BitVecVal(31, 32))
    if op == "shr":
        return z.LShR(av, bv & z.BitVecVal(31, 32))
    if op == "sat_add":
        s = av + bv
        return z.If(z.ULT(s, av), z.BitVecVal(MASK32, 32), s)
    if op == "sat_sub":
        return z.If(z.ULT(av, bv), z.BitVecVal(0, 32), av - bv)
    raise ValueError(f"unsupported op: {op}")


def _z3_term(z, expr, env):
    if isinstance(expr, str):
        if expr not in env:
            raise ValueError(f"unknown variable: {expr}")
        return env[expr]
    if type(expr) is int:
        return z.BitVecVal(expr & MASK32, 32)
    op, a, b = expr
    av = _z3_term(z, a, env)
    bv = _z3_term(z, b, env)
    return _z3_apply_op(z, op, av, bv)


def _guard_z3(z, guard, k_bv, shift_bv=None):
    if guard is None or guard["kind"] == "always":
        return z.BoolVal(True)
    kind = guard["kind"]
    if kind == "eq":
        return k_bv == z.BitVecVal(guard["value"] & MASK32, 32)
    if kind == "ge":
        return z.UGE(k_bv, z.BitVecVal(guard["value"] & MASK32, 32))
    if kind == "le":
        return z.ULE(k_bv, z.BitVecVal(guard["value"] & MASK32, 32))
    if kind == "range":
        return z.And(
            z.UGE(k_bv, z.BitVecVal(guard["lo"] & MASK32, 32)),
            z.ULE(k_bv, z.BitVecVal(guard["hi"] & MASK32, 32)),
        )
    if kind == "pow2":
        assert shift_bv is not None
        return z.And(z.ULT(shift_bv, z.BitVecVal(32, 32)), k_bv == (z.BitVecVal(1, 32) << shift_bv))
    raise ValueError(f"unsupported guard kind: {kind}")


def prove_equiv(orig, cand, guard=None, smt_path: Path | None = None, timeout_ms: int = TIMEOUT_MS):
    """Verify orig == cand under optional scalar guard in QF_BV.

    Returns (True, proof_meta) on unsat, or (False, counterexample_or_reason).
    """
    import z3 as z

    t0 = time.perf_counter()
    env = {name: z.BitVec(name, 32) for name in ("dst", "src", "k")}
    shift_bv = z.BitVec("k_shift", 32) if (guard and guard["kind"] == "pow2") else None
    o_bv = _z3_term(z, orig, env)
    env_c = dict(env, k_shift=shift_bv) if shift_bv is not None else env
    c_bv = _z3_term(z, cand, env_c)

    solver = z.SolverFor("QF_BV")
    solver.set(timeout=timeout_ms)
    if guard and guard["kind"] != "always":
        solver.add(_guard_z3(z, guard, env["k"], shift_bv))
    solver.add(o_bv != c_bv)
    query = f"(set-logic QF_BV)\n{solver.sexpr()}(check-sat)\n".encode()
    res = solver.check()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if res == z.unsat:
        if smt_path is not None:
            smt_path.parent.mkdir(parents=True, exist_ok=True)
            smt_path.write_bytes(query)
        return True, {
            "status": "unsat",
            "solver": "Z3",
            "version": z.get_version_string(),
            "proof_time_ms": round(elapsed_ms, 3),
            "sha256": sha256(query).hexdigest(),
            "file": smt_path.name if smt_path is not None else None,
        }
    if res == z.sat:
        m = solver.model()
        cex = tuple(
            m.evaluate(env[v], model_completion=True).as_long()
            for v in ("dst", "src", "k")
        )
        return False, {"status": "sat", "counterexample": cex, "proof_time_ms": round(elapsed_ms, 3)}
    return False, {"status": "unknown", "reason": solver.reason_unknown(), "proof_time_ms": round(elapsed_ms, 3)}


def _fold_const(op, a, b):
    if type(a) is int and type(b) is int:
        return eval_u32((op, a, b), 0, 0, 0)
    return None


def _rewrite_once(t) -> list:
    """Return immediate algebraic/bitwise/saturating equivalents for node t.

    All generated rewrites are UNTRUSTED heuristics; Z3 verifies every final
    candidate before acceptance.
    """
    if not isinstance(t, tuple):
        return []
    op, a, b = t
    out = []

    folded = _fold_const(op, a, b)
    if folded is not None:
        out.append(folded)

    if op in COMMUTATIVE and a != b:
        out.append((op, b, a))

    if op == "add":
        if a == 0:
            out.append(b)
        if b == 0:
            out.append(a)
        if a == b:
            out.append(("shl", a, 1))
        for lhs, rhs in ((a, b), (b, a)):
            if isinstance(lhs, tuple) and lhs[0] == "min" and isinstance(rhs, tuple) and rhs[0] == "sat_sub":
                mx, my = lhs[1], lhs[2]
                sx, sy = rhs[1], rhs[2]
                if (sx == mx and sy == my) or (sx == my and sy == mx):
                    out.append(sx)
        if isinstance(a, tuple) and a[0] == "mul" and isinstance(b, tuple) and b[0] == "mul":
            for ax, ac in ((a[1], a[2]), (a[2], a[1])):
                for bx, bc in ((b[1], b[2]), (b[2], b[1])):
                    if ac == bc:
                        out.append(("mul", ("add", ax, bx), ac))
        if isinstance(a, tuple) and a[0] == "sub" and a[2] == b:
            out.append(a[1])
        if isinstance(b, tuple) and b[0] == "sub" and b[2] == a:
            out.append(b[1])
        if isinstance(a, tuple) and a[0] == "add" and type(a[2]) is int and type(b) is int:
            out.append(("add", a[1], (a[2] + b) & MASK32))

    elif op == "sub":
        if b == 0:
            out.append(a)
        if a == b:
            out.append(0)
        if isinstance(a, tuple) and a[0] == "add":
            if a[1] == b:
                out.append(a[2])
            if a[2] == b:
                out.append(a[1])

    elif op == "mul":
        if a == 0 or b == 0:
            out.append(0)
        if a == 1:
            out.append(b)
        if b == 1:
            out.append(a)
        if type(b) is int and b > 0 and (b & (b - 1)) == 0:
            out.append(("shl", a, b.bit_length() - 1))
        if type(a) is int and a > 0 and (a & (a - 1)) == 0:
            out.append(("shl", b, a.bit_length() - 1))

    elif op == "sat_add":
        if a == 0:
            out.append(b)
        if b == 0:
            out.append(a)
        if a == MASK32 or b == MASK32:
            out.append(MASK32)
        for lhs, rhs in ((a, b), (b, a)):
            if isinstance(rhs, tuple) and rhs[0] == "sat_sub" and rhs[2] == lhs:
                out.append(("max", lhs, rhs[1]))
            if isinstance(lhs, tuple) and lhs[0] == "min" and isinstance(rhs, tuple) and rhs[0] == "sat_sub":
                mx, my = lhs[1], lhs[2]
                sx, sy = rhs[1], rhs[2]
                if (sx == mx and sy == my) or (sx == my and sy == mx):
                    out.append(sx)

    elif op == "sat_sub":
        if b == 0:
            out.append(a)
        if a == 0 or a == b or b == MASK32:
            out.append(0)
        if isinstance(b, tuple) and b[0] == "sat_sub" and b[1] == a:
            out.append(("min", a, b[2]))
        if isinstance(a, tuple) and a[0] == "max" and isinstance(b, tuple) and b[0] == "min":
            if {a[1], a[2]} == {b[1], b[2]}:
                out.append(("sub", a, b))
        if isinstance(a, tuple) and a[0] == "max":
            if a[2] == b:
                out.append(("sat_sub", a[1], b))
            if a[1] == b:
                out.append(("sat_sub", a[2], b))
        if isinstance(b, tuple) and b[0] == "min":
            if b[1] == a:
                out.append(("sat_sub", a, b[2]))
            if b[2] == a:
                out.append(("sat_sub", a, b[1]))

    elif op == "min":
        if a == b:
            out.append(a)
        if a == 0 or b == 0:
            out.append(0)
        if a == MASK32:
            out.append(b)
        if b == MASK32:
            out.append(a)
        for lhs, rhs in ((a, b), (b, a)):
            if isinstance(lhs, tuple) and lhs[0] == "max" and (lhs[1] == rhs or lhs[2] == rhs):
                out.append(rhs)
            if isinstance(lhs, tuple) and lhs[0] == "min" and (lhs[1] == rhs or lhs[2] == rhs):
                out.append(lhs)

    elif op == "max":
        if a == b:
            out.append(a)
        if a == 0:
            out.append(b)
        if b == 0:
            out.append(a)
        if a == MASK32 or b == MASK32:
            out.append(MASK32)
        for lhs, rhs in ((a, b), (b, a)):
            if isinstance(lhs, tuple) and lhs[0] == "min" and (lhs[1] == rhs or lhs[2] == rhs):
                out.append(rhs)
            if isinstance(lhs, tuple) and lhs[0] == "max" and (lhs[1] == rhs or lhs[2] == rhs):
                out.append(lhs)

    elif op == "and":
        if a == 0 or b == 0:
            out.append(0)
        if a == MASK32:
            out.append(b)
        if b == MASK32:
            out.append(a)
        if a == b:
            out.append(a)
        if _is_not(a) == b or _is_not(b) == a:
            out.append(0)
        for lhs, rhs in ((a, b), (b, a)):
            if isinstance(rhs, tuple) and rhs[0] == "or" and (rhs[1] == lhs or rhs[2] == lhs):
                out.append(lhs)

    elif op == "or":
        if a == 0:
            out.append(b)
        if b == 0:
            out.append(a)
        if a == MASK32 or b == MASK32:
            out.append(MASK32)
        if a == b:
            out.append(a)
        if _is_not(a) == b or _is_not(b) == a:
            out.append(MASK32)
        for lhs, rhs in ((a, b), (b, a)):
            if isinstance(rhs, tuple) and rhs[0] == "and" and (rhs[1] == lhs or rhs[2] == lhs):
                out.append(lhs)
        for lhs, rhs in ((a, b), (b, a)):
            if isinstance(lhs, tuple) and lhs[0] == "and" and isinstance(rhs, tuple) and rhs[0] == "and":
                for l1, l2 in ((lhs[1], lhs[2]), (lhs[2], lhs[1])):
                    m = _is_not(l2)
                    if m is not None:
                        if rhs[2] == m:
                            out.append(("xor", l1, ("and", ("xor", l1, rhs[1]), m)))
                        elif rhs[1] == m:
                            out.append(("xor", l1, ("and", ("xor", l1, rhs[2]), m)))

    elif op == "xor":
        if a == 0:
            out.append(b)
        if b == 0:
            out.append(a)
        if a == b:
            out.append(0)
        for lhs, rhs in ((a, b), (b, a)):
            if isinstance(lhs, tuple) and lhs[0] == "xor":
                if lhs[1] == rhs:
                    out.append(lhs[2])
                if lhs[2] == rhs:
                    out.append(lhs[1])
        for lhs, rhs in ((a, b), (b, a)):
            if isinstance(rhs, tuple) and rhs[0] == "and":
                for r1, r2 in ((rhs[1], rhs[2]), (rhs[2], rhs[1])):
                    if isinstance(r1, tuple) and r1[0] == "xor":
                        if r1[1] == lhs:
                            out.append(("or", ("and", lhs, ("xor", r2, MASK32)), ("and", r1[2], r2)))
                        elif r1[2] == lhs:
                            out.append(("or", ("and", lhs, ("xor", r2, MASK32)), ("and", r1[1], r2)))

    elif op in ("shl", "shr"):
        if b == 0:
            out.append(a)
        if a == 0:
            out.append(0)
        if isinstance(a, tuple) and a[0] == op and type(a[2]) is int and type(b) is int:
            total = a[2] + b
            out.append(0 if total >= 32 else (op, a[1], total))

    return out


def saturate_rewrites(expr, max_nodes: int = 250, max_iters: int = 8) -> list:
    """Explore algebraic/bitwise/saturating equivalents via bounded saturation."""
    root = to_tuple(expr)
    seen = {root}
    frontier = [root]

    def expand_node(node) -> list:
        results = list(_rewrite_once(node))
        if isinstance(node, tuple):
            op, a, b = node
            for a2 in _rewrite_once(a):
                results.append((op, a2, b))
            for b2 in _rewrite_once(b):
                results.append((op, a, b2))
            if isinstance(a, tuple):
                for a2 in expand_node(a)[:12]:
                    results.append((op, a2, b))
            if isinstance(b, tuple):
                for b2 in expand_node(b)[:12]:
                    results.append((op, a, b2))
        return results

    for _ in range(max_iters):
        if not frontier or len(seen) >= max_nodes:
            break
        nxt = []
        frontier.sort(key=expr_cost)
        for node in frontier[:40]:
            for cand in expand_node(node):
                if cand not in seen and expr_size(cand) <= max(expr_size(root) + 4, 13):
                    seen.add(cand)
                    nxt.append(cand)
                    if len(seen) >= max_nodes:
                        break
            if len(seen) >= max_nodes:
                break
        frontier = nxt

    return sorted(seen, key=expr_cost)


def _subexprs(t) -> list:
    res = [t]
    if isinstance(t, tuple):
        res.extend(_subexprs(t[1]))
        res.extend(_subexprs(t[2]))
    return res


def cegis_enumerate(expr, roles: list[str], probes: list[tuple[int, int, int]], max_level: int = 2):
    """Bottom-up semantic-fingerprint enumerator for small optimal expressions."""
    root = to_tuple(expr)
    target_fp = fingerprint(root, probes)
    orig_cost = expr_cost(root)

    atoms = [r for r in roles if r in ("dst", "src", "k")]
    consts = sorted({0, 1, MASK32} | constants_used(root))
    seeds = list(dict.fromkeys([*atoms, *consts, *[s for s in _subexprs(root) if expr_cost(s) < orig_cost]]))

    by_fp: dict[tuple[int, ...], object] = {}
    matches = []

    def add(cand):
        c = expr_cost(cand)
        if c >= orig_cost:
            return
        fp = fingerprint(cand, probes)
        if fp == target_fp:
            matches.append(cand)
        prev = by_fp.get(fp)
        if prev is None or c < expr_cost(prev):
            by_fp[fp] = cand

    for s in seeds:
        add(s)

    bin_ops = ("add", "sub", "and", "or", "xor", "min", "max", "sat_add", "sat_sub", "mul")
    shift_amts = sorted({c for c in constants_used(root) if 0 < c < 32} | {1})

    for _level in range(max_level):
        pool = sorted(by_fp.values(), key=expr_cost)[:28]
        for i, a in enumerate(pool):
            for sh in shift_amts:
                add(("shl", a, sh))
                add(("shr", a, sh))
            for j, b in enumerate(pool):
                for op in bin_ops:
                    if op in COMMUTATIVE and j < i:
                        continue
                    add((op, a, b))
        if matches:
            break

    return sorted(set(matches), key=expr_cost)


def subst_k(expr, val: int):
    if expr == "k":
        return val & MASK32
    if isinstance(expr, tuple):
        return (expr[0], subst_k(expr[1], val), subst_k(expr[2], val))
    if isinstance(expr, list):
        return [expr[0], subst_k(expr[1], val), subst_k(expr[2], val)]
    return expr


def _find_interval_bound(orig, target, direction: str, start_k: int) -> int:
    """Binary search in QF_BV for the widest interval [lo, MAX] or [0, hi] where orig == target."""
    if direction == "ge":
        lo, hi = 0, start_k
        best = start_k
        while lo <= hi:
            mid = (lo + hi) // 2
            ok, _ = prove_equiv(orig, target, guard={"kind": "ge", "value": mid}, timeout_ms=1500)
            if ok:
                best = mid
                hi = mid - 1
            else:
                lo = mid + 1
        return best
    if direction == "le":
        lo, hi = start_k, MASK32
        best = start_k
        while lo <= hi:
            mid = (lo + hi) // 2
            ok, _ = prove_equiv(orig, target, guard={"kind": "le", "value": mid}, timeout_ms=1500)
            if ok:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return best
    raise ValueError(direction)


def _abduce_collapse_guards(orig, general_best, roles: list[str], out_dir: Path | None = None) -> list[dict]:
    """Automatically discover and Z3-prove scalar collapse guards P(k)."""
    if "k" not in roles:
        return []
    guards = []
    base_cost = expr_cost(general_best)
    seen_targets = set()

    def record_guard(name: str, guard_spec: dict, cand_expr, smt_name: str):
        cand_list = canonicalize(to_list(cand_expr))
        key = (json.dumps(guard_spec, sort_keys=True), json.dumps(cand_list))
        if key in seen_targets:
            return
        smt_path = (out_dir / smt_name) if out_dir is not None else None
        ok, proof_info = prove_equiv(orig, cand_list, guard=guard_spec, smt_path=smt_path)
        if ok:
            seen_targets.add(key)
            guards.append({
                "name": name,
                "guard": guard_spec,
                "expr": cand_list,
                "effect": classify_effect(cand_list) if guard_spec["kind"] != "pow2" else "strength_reduced",
                "cost": list(expr_cost(cand_list)) if guard_spec["kind"] != "pow2" else [max(base_cost[0] - 3, 1), base_cost[1], base_cost[2]],
                "proof": proof_info,
            })

    for label, kval in (("k_zero", 0), ("k_one", 1), ("k_all_ones", MASK32)):
        specialized = subst_k(to_tuple(general_best), kval)
        cands = saturate_rewrites(specialized, max_nodes=120, max_iters=6)
        best_pt = cands[0]
        if expr_cost(best_pt) < base_cost:
            guard_spec = {"kind": "eq", "value": kval}
            gname = label
            if kval == MASK32 and classify_effect(best_pt) in ("noop", "fill", "copy_src"):
                lo = _find_interval_bound(orig, to_list(best_pt), "ge", MASK32)
                if lo < MASK32:
                    guard_spec = {"kind": "ge", "value": lo}
                    gname = f"k_ge_{lo:#x}"
            elif kval == 0 and classify_effect(best_pt) in ("noop", "fill", "copy_src"):
                hi = _find_interval_bound(orig, to_list(best_pt), "le", 0)
                if hi > 0:
                    guard_spec = {"kind": "le", "value": hi}
                    gname = f"k_le_{hi:#x}"
            record_guard(gname, guard_spec, best_pt, f"guard_{gname}.smt2")

    def replace_mul_k(node):
        if not isinstance(node, tuple):
            return node, False
        op, a, b = node
        a2, ca = replace_mul_k(a)
        b2, cb = replace_mul_k(b)
        if op == "mul":
            if b2 == "k":
                return ("shl", a2, "k_shift"), True
            if a2 == "k":
                return ("shl", b2, "k_shift"), True
        return (op, a2, b2), (ca or cb)

    pow2_expr, changed = replace_mul_k(to_tuple(general_best))
    if changed:
        record_guard("k_pow2", {"kind": "pow2"}, pow2_expr, "guard_k_pow2.smt2")

    guards.sort(key=lambda g: (g["cost"][0], g["name"]))
    return guards


def superoptimize(expr, roles: list[str], out_dir: Path | None = None, cegis_rounds: int = 4) -> dict:
    """Search for the cheapest Z3-proved equivalent expression and collapse guards.

    Never accepts an unproved candidate. Feeds Z3 counterexamples back into the
    probe set during CEGIS search.
    """
    t0 = time.perf_counter()
    orig_list = to_list(expr)
    orig_cost = expr_cost(orig_list)
    probes = list(DEFAULT_PROBES)
    counterexamples = []

    best = orig_list
    best_cost = orig_cost

    sat_cands = saturate_rewrites(orig_list)
    for cand in sat_cands:
        c_cost = expr_cost(cand)
        if c_cost >= best_cost:
            break
        cand_list = to_list(cand)
        if fingerprint(cand, probes) != fingerprint(orig_list, probes):
            continue
        ok, info = prove_equiv(orig_list, cand_list)
        if ok:
            best = cand_list
            best_cost = c_cost
            break
        elif info.get("status") == "sat":
            cex = info["counterexample"]
            counterexamples.append(cex)
            probes.append(cex)

    for _ in range(cegis_rounds):
        enum_cands = cegis_enumerate(best, roles, probes, max_level=2)
        improved = False
        rejected = False
        for cand in enum_cands:
            c_cost = expr_cost(cand)
            if c_cost >= best_cost:
                break
            cand_list = to_list(cand)
            ok, info = prove_equiv(orig_list, cand_list)
            if ok:
                best = cand_list
                best_cost = c_cost
                improved = True
                break
            elif info.get("status") == "sat":
                cex = info["counterexample"]
                counterexamples.append(cex)
                probes.append(cex)
                rejected = True
                break
        if not improved and not rejected:
            break

    smt_path = (out_dir / "superopt_general.smt2") if out_dir is not None else None
    best = canonicalize(best)
    ok, best_proof = prove_equiv(orig_list, best, smt_path=smt_path)
    assert ok

    guards = _abduce_collapse_guards(orig_list, best, roles, out_dir=out_dir)

    return {
        "original": orig_list,
        "original_cost": list(orig_cost),
        "original_effect": classify_effect(orig_list),
        "best": best,
        "best_cost": list(best_cost),
        "best_effect": classify_effect(best),
        "improved": best_cost < orig_cost,
        "proof": best_proof,
        "guards": guards,
        "cegis_counterexamples": counterexamples,
        "search_time_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def guard_rust_condition(guard: dict) -> str:
    kind = guard["kind"]
    if kind == "eq":
        return f"k == {guard['value']}u32"
    if kind == "ge":
        return f"k >= {guard['value']}u32"
    if kind == "le":
        return f"k <= {guard['value']}u32"
    if kind == "range":
        return f"({guard['lo']}u32..={guard['hi']}u32).contains(&k)"
    if kind == "pow2":
        return "k != 0 && (k & (k - 1)) == 0"
    raise ValueError(kind)
