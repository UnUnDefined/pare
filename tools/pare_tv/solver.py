"""Fail-closed QF_BV backends for the validator's Z3 obligations."""
from dataclasses import dataclass
import hashlib
import os
import platform
import time
from threading import RLock

import z3 as z

from .llvm import Reject, require

try:
    import bitwuzla as bw
except ImportError:
    bw = None


# Bitwuzla 0.11's native timeout uses wall time. WSL clock resynchronization
# can jump by seconds in either direction during a millisecond-scale proof.
_WSL = "microsoft" in platform.release().lower()


class UnsupportedOp(Exception):
    """The complete obligation cannot be represented by this translator."""


VERIFY = ("auto", "verify", "both_on_unsat")
MODES = (*VERIFY, "portfolio", "z3", "bitwuzla", "both")


def mode():
    name = os.getenv("PARE_TV_SOLVER", "auto")
    require(name in MODES, "unsupported_solver")
    return name


def formula_sha256(expr):
    # Z3's benchmark printer emits declarations and shares subterms with
    # let-bindings, without sexpr's expensive pretty-printing. Let names can
    # contain AST IDs, so this is a process-local key. Also check AST equality.
    data = z.Z3_benchmark_to_smtlib_string(expr.ctx_ref(), "", "", "", "", 0, None, expr.as_ast())
    return hashlib.sha256(data.encode()).digest()


_KINDS = {
    z.Z3_OP_BADD: bw.Kind.BV_ADD, z.Z3_OP_BSUB: bw.Kind.BV_SUB,
    z.Z3_OP_BMUL: bw.Kind.BV_MUL, z.Z3_OP_BUREM: bw.Kind.BV_UREM,
    z.Z3_OP_BAND: bw.Kind.BV_AND, z.Z3_OP_BOR: bw.Kind.BV_OR,
    z.Z3_OP_BXOR: bw.Kind.BV_XOR, z.Z3_OP_BNOT: bw.Kind.BV_NOT,
    z.Z3_OP_BNEG: bw.Kind.BV_NEG, z.Z3_OP_BSHL: bw.Kind.BV_SHL,
    z.Z3_OP_BLSHR: bw.Kind.BV_SHR, z.Z3_OP_BASHR: bw.Kind.BV_ASHR,
    z.Z3_OP_ULT: bw.Kind.BV_ULT, z.Z3_OP_ULEQ: bw.Kind.BV_ULE,
    z.Z3_OP_UGT: bw.Kind.BV_UGT, z.Z3_OP_UGEQ: bw.Kind.BV_UGE,
    z.Z3_OP_SLT: bw.Kind.BV_SLT, z.Z3_OP_SLEQ: bw.Kind.BV_SLE,
    z.Z3_OP_SGT: bw.Kind.BV_SGT, z.Z3_OP_SGEQ: bw.Kind.BV_SGE,
    z.Z3_OP_CONCAT: bw.Kind.BV_CONCAT, z.Z3_OP_EXTRACT: bw.Kind.BV_EXTRACT,
    z.Z3_OP_ZERO_EXT: bw.Kind.BV_ZERO_EXTEND, z.Z3_OP_SIGN_EXT: bw.Kind.BV_SIGN_EXTEND,
    z.Z3_OP_EQ: bw.Kind.EQUAL, z.Z3_OP_DISTINCT: bw.Kind.DISTINCT,
    z.Z3_OP_ITE: bw.Kind.ITE, z.Z3_OP_AND: bw.Kind.AND, z.Z3_OP_OR: bw.Kind.OR,
    z.Z3_OP_NOT: bw.Kind.NOT, z.Z3_OP_XOR: bw.Kind.XOR,
    z.Z3_OP_IMPLIES: bw.Kind.IMPLIES, z.Z3_OP_IFF: bw.Kind.IFF,
} if bw else {}


def _term(tm, expr, args):
    op = expr.decl().kind()
    if op == z.Z3_OP_UNINTERPRETED and not args:
        # Allocate one fresh constant per AST identity. Printed names need
        # not be unique (even within one sort).
        sort = tm.mk_bool_sort() if z.is_bool(expr) else tm.mk_bv_sort(expr.size())
        return tm.mk_const(sort)
    if op == z.Z3_OP_BNUM:
        return tm.mk_bv_value(tm.mk_bv_sort(expr.size()), expr.as_long())
    if op == z.Z3_OP_TRUE:
        return tm.mk_true()
    if op == z.Z3_OP_FALSE:
        return tm.mk_false()
    if op in (z.Z3_OP_AND, z.Z3_OP_OR) and len(args) < 2:
        if args:
            return args[0]
        return tm.mk_true() if op == z.Z3_OP_AND else tm.mk_false()
    if op == z.Z3_OP_DISTINCT and len(args) == 1:
        return tm.mk_true()
    # Z3 also represents Boolean equivalence as equality.
    if op == z.Z3_OP_EQ and args[0].sort().is_bool():
        op = z.Z3_OP_IFF
    if op not in _KINDS:
        raise UnsupportedOp(op)
    indices = expr.params() if op in (z.Z3_OP_EXTRACT, z.Z3_OP_ZERO_EXT, z.Z3_OP_SIGN_EXT) else []
    return tm.mk_term(_KINDS[op], args, indices)


def translate(tm, root):
    """Translate the original DAG in postorder. Keep every check for model queries."""
    terms = {}
    pending = [(root, None)]
    while pending:
        expr, children = pending.pop()
        key = expr.get_id()
        if key in terms:
            continue
        if children is None:
            if not z.is_app(expr) or not (z.is_bool(expr) or z.is_bv(expr)):
                raise UnsupportedOp()
            children = expr.children()
            if children:
                pending.append((expr, children))
                pending.extend((c, None) for c in children if c.get_id() not in terms)
                continue
        terms[key] = _term(tm, expr, [terms[c.get_id()] for c in children])
    return terms


@dataclass(frozen=True)
class Result:
    verdict: z.CheckSatResult
    ms: float
    reason: str = "counterexample"


def _z3(expr, checks, limit):
    # Keep unrelated lane and path obligations out of the same SAT
    # instance. Let Z3 itself split the simplified counterexample, with
    # one timeout for all subgoals and model conversion on a SAT result.
    query = z.simplify(expr)
    if z.is_or(query) and query.num_args() > 1:
        solver = z.Then("split-clause", "qfbv").solver()
    else:
        solver = z.SolverFor("QF_BV")
    solver.add(query)
    solver.set(timeout=limit)
    start = time.perf_counter()
    verdict = solver.check()
    ms = (time.perf_counter() - start) * 1000
    if verdict == z.sat:
        model = solver.model()
        for cond, why in checks:
            if z.is_false(model.eval(cond, model_completion=True)):
                return Result(verdict, ms, why)
    return Result(verdict, ms)


def _bitwuzla(expr, checks, limit):
    if bw is None:
        raise UnsupportedOp()
    tm = bw.TermManager()
    # Translate the complete query, including dead branches and all model queries.
    terms = translate(tm, expr)
    # Neither pruning by Z3 nor querying a second solver belongs on the
    # rejection path. Bitwuzla must refute every distinct disjunct itself.
    parts = list(dict.fromkeys(expr.children())) if z.is_or(expr) else [expr]
    if not parts:
        parts = [expr]
    options = bw.Options()
    options.set(bw.Option.PRODUCE_MODELS, True)
    if not _WSL:
        options.set(bw.Option.TIME_LIMIT_PER, limit)

    # An OR is UNSAT iff every disjunct is UNSAT. Separate SAT instances
    # avoid mixing unrelated path guards. Share the DAG and one deadline.
    start = time.perf_counter()
    deadline = start + limit / 1000
    def expired():
        return time.perf_counter() >= deadline

    for part in parts:
        solver = bw.Bitwuzla(tm, options)
        try:
            if _WSL or len(parts) > 1:
                solver.configure_terminator(expired)
            solver.assert_formula(terms[part.get_id()])
            verdict = solver.check_sat()
            ms = (time.perf_counter() - start) * 1000
            if ms > limit:
                return Result(z.unknown, ms)
            if verdict == bw.Result.SAT:
                for cond, why in checks:
                    if solver.get_value(terms[cond.get_id()]).is_false():
                        return Result(z.sat, ms, why)
                return Result(z.sat, ms)
            if verdict != bw.Result.UNSAT:
                return Result(z.unknown, ms)
        finally:
            # Drop the native solver while its callback, DAG, manager and
            # options are all rooted, including on timeout and model errors.
            del solver
    return Result(z.unsat, ms)


# Z3 releases the GIL during native calls. Do not concurrently traverse
# or solve DAGs in the shared default context. Cargo workers are processes.
_solver_lock = RLock()


def solve(name, expr, checks, limit):
    with _solver_lock:
        return _solve(name, expr, checks, limit)


def _solve(name, expr, checks, limit):
    """Only a definitive UNSAT from every required backend can certify a site."""
    require(name in MODES, "unsupported_solver")
    require(limit > 0, "solver_budget")
    if name == "z3":
        result, used = _z3(expr, checks, limit), "z3"
    else:
        # Only the explicit legacy portfolio permits a single-solver fallback.
        budget = min(limit // 2, 200) if name == "portfolio" and limit >= 100 else limit
        try:
            result = _bitwuzla(expr, checks, budget)
        except UnsupportedOp as exc:
            if name != "portfolio":
                raise Reject("unsupported_solver_op") from exc
            result = Result(z.unknown, 0)
        except bw.BitwuzlaException as exc:
            raise Reject("solver_unknown_or_timeout") from exc
        used = "bitwuzla"
        if name == "portfolio" and result.verdict == z.unknown:
            limit = int(limit - result.ms)
            require(limit > 0, "solver_unknown_or_timeout")
            result, used = _z3(expr, checks, limit), "z3"
        elif name == "both" or name in VERIFY and result.verdict == z.unsat:
            # "both" diagnoses disagreements on SAT too and retains its
            # per-backend budget. Default verification shares one budget.
            remaining = limit if name == "both" else int(limit - result.ms)
            require(remaining > 0 and result.ms <= limit, "solver_unknown_or_timeout")
            reference = _z3(expr, checks, remaining)
            require(reference.verdict in (z.sat, z.unsat) and result.verdict in (z.sat, z.unsat),
                    "solver_unknown_or_timeout")
            require(reference.verdict == result.verdict, "solver_disagreement")
            require(reference.ms <= remaining, "solver_unknown_or_timeout")
            require(result.verdict == z.unsat, reference.reason)
            return ("both" if name == "both" else "bitwuzla+z3"), reference.ms + result.ms

    if result.verdict == z.sat:
        raise Reject(result.reason)
    require(result.verdict == z.unsat and result.ms <= limit, "solver_unknown_or_timeout")
    return used, result.ms
