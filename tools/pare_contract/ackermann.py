"""Bounded-memory pure-QF_BV Ackermannizer for Layer-1 SMT queries.

Eliminates bounded `(select M addr)`, `(store M addr val)`, and uninterpreted
bit-vector / boolean functions `(f a1 ... ak)` from `QF_ABV` / `QF_UFBV` /
`QF_AUFBV` queries into **equisatisfiable pure `QF_BV` SMT-LIB2** so that fast
pure-`QF_BV` engines (`pare-bv-sat` + `Bitwuzla`) can decide them without
array-theory overhead.

Mathematical Soundness Proof (Zero False-UNSAT Guarantee)
---------------------------------------------------------
Let `F` be a quantifier-free `QF_AUFBV` formula satisfying the strict
eligibility guard:
  1. Every sort in `F` is `BitVec(w)`, `Bool`, or a 1-D array `(Array I E)`
     where `I, E in {BitVec(w), Bool}`.
  2. No quantifiers (`forall`, `exists`, `lambda`), no `const`/`as-array`/map
     arrays, and no array-sorted equalities or disequalities (`(= A B)`,
     `(distinct A B)` where `A, B` have `Array` sort) occur in `F`.
  3. Every uninterpreted function symbol `f` has domain and range strictly in
     `{BitVec(w), Bool}` (never taking or returning an `Array`).
  4. Every array-sorted subterm occurs strictly as the array argument of
     `select`, `store`, or a bounded `ite` lifted through `select`.

Transformation `Ack(F)`:
  - **Step 1 (Read-Over-Write & Array-ITE Elimination):**
    Repeatedly apply the valid `QF_AUFBV` identities:
      `(select (store A w v) r)  ==  (ite (= r w) v (select A r))`
      `(select (ite c A B) r)    ==  (ite c (select A r) (select B r))`
    In the `store` rule, using exact modular affine arithmetic over `Z / 2^W Z`:
      - if `r - w == 0 (mod 2^W)` identically, simplify directly to `v`;
      - if `r - w == c != 0 (mod 2^W)` identically, simplify directly to
        `(select A r)` (sound because `r == w` is unsatisfiable in `BV_W`,
        including wraparound: in the group `(Z / 2^W Z, +)`, `x + c1 == x + c2`
        iff `c1 == c2 (mod 2^W)`);
      - otherwise retain `(ite (= r w) v (select A r))`.
    Because every array term appears only under `select`/`store`/`ite`, this
    eliminates all `store` and array-`ite` nodes, leaving only `(select M a_i)`
    on base array constants `M`.

  - **Step 2 (Ackermann Replacement + Functional Congruence):**
    For each base array `M` with remaining read sites `(select M a_1), ..., (select M a_k)`,
    introduce fresh `BV`/`Bool` constants `v_1, ..., v_k` (reusing `v_i` when
    `a_j` is provably equal to `a_i` mod `2^W`) and assert for every pair `i < j`:
        `(=> (= a_i a_j) (= v_i v_j))`
    omitting the axiom ONLY when `a_i - a_j` simplifies algebraically to a
    nonzero constant `c != 0 (mod 2^W)` (in which case `(= a_i a_j)` is
    identically `false`, so `(=> false (= v_i v_j))` is a tautology!).
    Analogously, for each uninterpreted function `f` with call sites
    `f(x_{i,1}, ..., x_{i,m}) -> r_i`, assert for every pair `i < j`:
        `(=> (and (= x_{i,1} x_{j,1}) ... (= x_{i,m} x_{j,m})) (= r_i r_j))`
    omitting the axiom ONLY when at least one argument coordinate `k` is
    provably unequal (`x_{i,k} - x_{j,k} == c != 0 mod 2^W`, or complementary
    Booleans).

  - **Equisatisfiability Theorem (`Sat(F) <=> Sat(Ack(F))`):**
    (=>) Every model `M_orig` of `F` satisfies every read-over-write, array-ite,
         and functional congruence theorem of `QF_AUFBV`, so assigning
         `v_i := M_orig(select M a_i)` and `r_i := M_orig(f(x_i))` yields a
         model of `Ack(F)`. Hence:
             **`Ack(F)` `unsat`  ===>  `F` `unsat` (ZERO false-UNSAT!).**
    (<=) Conversely, given any model `M_ack` of `Ack(F)`, because all
         congruence axioms hold (and all omitted axioms had unsatisfiable
         antecedents), defining concrete functions
             `M(addr) := M_ack(v_i)` if `addr == M_ack(a_i)` (else 0),
             `f(args) := M_ack(r_i)` if `args == M_ack(x_i)` (else 0)
         is well-defined and satisfies every assertion in `F` (since no
         extensional array equalities `(= A B)` or quantifiers exist in `F`).
         Hence **`Ack(F)` `sat` ===> `F` `sat`**.

Entry Points
------------
  - `ackermannize_terms(assertions, exact_tables=False, ...)`
      Zero-parse native lowering directly from `pare_contract.terms.Term` DAGs
      (used on the hot path of `solvers.Session.refute`).
  - `ackermannize_z3(assertions, ...)`
      Full Z3 AST lowering supporting `select`, `store`, bounded array-`ite`,
      and multi-argument BV/Bool uninterpreted functions.
  - `ackermannize_smt2(text, ...)`
      Full SMT-LIB2 `QF_ABV`/`QF_UFBV`/`QF_AUFBV` text lowering.
  - `lower(formula, ...)`
      Unified dispatcher accepting `Term` sequences, Z3 `BoolRef`/`Solver`, or
      SMT-LIB2 `str`.
  - `verify_term_model(assertions, exact_tables, ack_res, raw_model)`
      Sub-millisecond concrete model checker certifying that a `sat` model of
      `Ack(F)` extends to a genuine consistent model of the original `Term`
      `QF_AUFBV` formula.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, Hashable, Iterable, List, Optional, Sequence, Tuple, Union

import z3
from z3 import z3core as _zc
from z3.z3 import _to_expr_ref

from . import terms as _terms

VERSION = "ack_v1"

DEFAULT_MAX_SELECTS = 24
DEFAULT_MAX_UF_CALLS = 24
DEFAULT_MAX_AXIOMS = 256
DEFAULT_MAX_STORE_ITES = 64
DEFAULT_MAX_ARRAY_ITES = 4
_AFFINE_MAX_DEPTH = 32

# Fast textual bailout screen for raw SMT-LIB2 strings before parsing.
_UNSUPPORTED_TEXT_RE = re.compile(
    r"(?:FloatingPoint|\(fp\.|\(forall\b|\(exists\b|\(lambda\b|\bas-array\b|\(as\s+const\b|\(push\b|\(pop\b|\(reset\b)"
)
_DECLARE_UF_RE = re.compile(r"\(declare-fun\s+(?:\|[^|]*\||\S+)\s+\(\s*[^)\s]")
_CHECK_SAT_TAIL_RE = re.compile(r"\(\s*check-sat\s*\)\s*$")
_SET_INFO_RE = re.compile(r"^\(set-info\s+[^\n]*\)\n", re.MULTILINE)


class _Bailout(Exception):
    """Internal control flow for cleanly aborting Ackermannization -> return None."""


@dataclass(frozen=True)
class AckermannResult:
    """Pure `QF_BV` SMT-LIB2 output plus telemetry and model-mapping metadata."""

    smt2: str
    num_selects: int
    num_stores: int
    num_uf_calls: int
    num_fresh_vars: int
    total_pairs: int
    pruned_pairs: int
    deduped_sites: int
    emitted_axioms: int
    emitted_store_ites: int
    sym_map: Dict[str, Tuple[str, int]] = field(default_factory=dict)
    select_var_map: Dict[int, Tuple[str, str]] = field(default_factory=dict)  # Term.id -> (mem_name, smt_var)
    uf_var_map: Dict[int, Tuple[str, str]] = field(default_factory=dict)      # Term.id -> (uf_name, smt_var)


# ---------------------------------------------------------------------------
# Exact Modular Affine Arithmetic over Z / 2^W Z
# ---------------------------------------------------------------------------

Affine = Tuple[int, int, Dict[Hashable, int]]


def _affine_relation(a: Affine, b: Affine) -> Optional[bool]:
    """Compare two modular affine BV expressions over `Z / 2^W Z`.

    Returns:
      - `True`  iff `a == b` identically for all assignments (including wraparound).
      - `False` iff `a != b` identically for all assignments (including wraparound).
      - `None`  if aliasing is unknown (must keep congruence / ITE).
    """
    wa, ca, aa = a
    wb, cb, ab = b
    if wa != wb or wa <= 0:
        return None
    if aa != ab:
        return None
    diff = (ca - cb) & ((1 << wa) - 1)
    return True if diff == 0 else False


def _term_affine(t: _terms.Term) -> Affine:
    """Exact modular affine decomposition of a `pare_contract.terms.Term`."""
    w = t.w
    m = _terms.mask(w)
    if t.op == "const":
        return w, t.val & m, {}
    if t.op == "lin":
        c, ks = t.val
        atoms: Dict[Hashable, int] = {}
        for arg, k in zip(t.args, ks):
            km = k & m
            if km:
                atoms[arg.id] = (atoms.get(arg.id, 0) + km) & m
                if atoms[arg.id] == 0:
                    del atoms[arg.id]
        return w, c & m, atoms
    return w, 0, {t.id: 1}


def _z3_affine(e: z3.ExprRef, memo: Dict[int, Affine], depth: int = 0) -> Affine:
    """Exact modular affine decomposition of a pure-BV Z3 AST over `Z / 2^W Z`."""
    eid = e.get_id()
    hit = memo.get(eid)
    if hit is not None:
        return hit

    w = e.size()
    m = (1 << w) - 1
    if depth >= _AFFINE_MAX_DEPTH:
        res: Affine = (w, 0, {eid: 1})
        memo[eid] = res
        return res

    kind = e.decl().kind()
    if kind == z3.Z3_OP_BNUM:
        res = (w, e.as_long() & m, {})
    elif kind == z3.Z3_OP_BADD:
        c = 0
        atoms: Dict[Hashable, int] = {}
        for ch in e.children():
            _, cc, ca = _z3_affine(ch, memo, depth + 1)
            c = (c + cc) & m
            for k, v in ca.items():
                nv = (atoms.get(k, 0) + v) & m
                if nv:
                    atoms[k] = nv
                else:
                    atoms.pop(k, None)
        res = (w, c, atoms)
    elif kind == z3.Z3_OP_BSUB:
        ch = e.children()
        _, c0, a0 = _z3_affine(ch[0], memo, depth + 1)
        _, c1, a1 = _z3_affine(ch[1], memo, depth + 1)
        c = (c0 - c1) & m
        atoms = dict(a0)
        for k, v in a1.items():
            nv = (atoms.get(k, 0) - v) & m
            if nv:
                atoms[k] = nv
            else:
                atoms.pop(k, None)
        res = (w, c, atoms)
    elif kind == z3.Z3_OP_BNEG:
        _, c0, a0 = _z3_affine(e.arg(0), memo, depth + 1)
        c = (-c0) & m
        atoms = {k: (-v) & m for k, v in a0.items() if (-v) & m}
        res = (w, c, atoms)
    elif kind == z3.Z3_OP_BNOT:
        # In two's complement mod 2^w: ~x == (2^w - 1) - x == (-1 - x) mod 2^w.
        _, c0, a0 = _z3_affine(e.arg(0), memo, depth + 1)
        c = (m - c0) & m
        atoms = {k: (-v) & m for k, v in a0.items() if (-v) & m}
        res = (w, c, atoms)
    elif kind == z3.Z3_OP_BMUL:
        const_prod = 1
        non_const: List[z3.ExprRef] = []
        for ch in e.children():
            if ch.decl().kind() == z3.Z3_OP_BNUM:
                const_prod = (const_prod * ch.as_long()) & m
            else:
                non_const.append(ch)
        if const_prod == 0:
            res = (w, 0, {})
        elif not non_const:
            res = (w, const_prod, {})
        elif len(non_const) == 1:
            _, c0, a0 = _z3_affine(non_const[0], memo, depth + 1)
            c = (c0 * const_prod) & m
            atoms = {}
            for k, v in a0.items():
                nv = (v * const_prod) & m
                if nv:
                    atoms[k] = nv
            res = (w, c, atoms)
        else:
            res = (w, 0, {eid: 1})
    elif kind == z3.Z3_OP_BSHL:
        sh_arg = e.arg(1)
        if sh_arg.decl().kind() == z3.Z3_OP_BNUM:
            sh = sh_arg.as_long()
            if sh >= w:
                res = (w, 0, {})
            else:
                scale = (1 << sh) & m
                _, c0, a0 = _z3_affine(e.arg(0), memo, depth + 1)
                c = (c0 * scale) & m
                atoms = {}
                for k, v in a0.items():
                    nv = (v * scale) & m
                    if nv:
                        atoms[k] = nv
                res = (w, c, atoms)
        else:
            res = (w, 0, {eid: 1})
    else:
        res = (w, 0, {eid: 1})

    memo[eid] = res
    return res


def _z3_expr_relation(a: z3.ExprRef, b: z3.ExprRef, affine_memo: Dict[int, Affine]) -> Optional[bool]:
    """Compare two pure BV or Bool Z3 ASTs for tautological equality / disequality."""
    if a.get_id() == b.get_id():
        return True
    sk = a.sort_kind()
    if sk != b.sort_kind():
        return None
    if sk == z3.Z3_BV_SORT:
        return _affine_relation(_z3_affine(a, affine_memo), _z3_affine(b, affine_memo))
    if sk == z3.Z3_BOOL_SORT:
        ka, kb = a.decl().kind(), b.decl().kind()
        if ka in (z3.Z3_OP_TRUE, z3.Z3_OP_FALSE) and kb in (z3.Z3_OP_TRUE, z3.Z3_OP_FALSE):
            return ka == kb
        if ka == z3.Z3_OP_NOT and a.arg(0).get_id() == b.get_id():
            return False
        if kb == z3.Z3_OP_NOT and b.arg(0).get_id() == a.get_id():
            return False
    return None


# ---------------------------------------------------------------------------
# Fast Native `pare_contract.terms.Term` DAG Ackermannizer
# ---------------------------------------------------------------------------

def _bv_lit(v: int, w: int) -> str:
    return f"(_ bv{v & _terms.mask(w)} {w})"


def _in_order(assertions: Sequence[_terms.Term]) -> List[_terms.Term]:
    order: List[_terms.Term] = []
    seen: set = set()
    stack: List[Tuple[_terms.Term, bool]] = [(t, False) for t in reversed(assertions)]
    while stack:
        t, done = stack.pop()
        if done:
            order.append(t)
        elif t.id not in seen:
            seen.add(t.id)
            stack.append((t, True))
            stack.extend((a, False) for a in reversed(t.args))
    return order


def _mux(lines: List[str], name: str, bits: int, values: Sequence[int], w: int, cache: Dict[Any, str], fresh: List[int]) -> str:
    if bits == 0 or len(set(values)) == 1:
        return _bv_lit(values[0], w)
    key = (bits, tuple(values))
    if key not in cache:
        half = len(values) // 2
        a = _mux(lines, name, bits - 1, values[:half], w, cache, fresh)
        b = _mux(lines, name, bits - 1, values[half:], w, cache, fresh)
        fresh[0] += 1
        cache[key] = f"m{fresh[0]}"
        lines.append(f"(define-fun {cache[key]} () (_ BitVec {w}) (ite (= ((_ extract {bits - 1} {bits - 1}) {name}) #b1) {b} {a}))")
    return cache[key]


def _entries(t: _terms.Term):
    data, n, o = t.val[1], t.w // 8, t.args[0]
    c, atoms = (o.val[0], list(zip(o.args, o.val[1]))) if o.op == "lin" else (0, [(o, 1)])
    if len(atoms) != 1 or atoms[0][0].op != "zext" or atoms[0][0].args[0].w > 12:
        return None
    (x, k), = atoms
    y = x.args[0]
    return y, [_terms.table_value(data, n, c + k * i & _terms.mask(o.w)) for i in range(1 << y.w)]


def _xor_of(columns: Sequence[int], i: int) -> int:
    r = 0
    for j, c in enumerate(columns):
        if i >> j & 1:
            r ^= c
    return r


def _linear_table(t: _terms.Term):
    found = _entries(t)
    if found is None:
        return None
    y, values = found
    columns = [values[1 << i] ^ values[0] for i in range(y.w)]
    return columns if all(v == values[0] ^ _xor_of(columns, i) for i, v in enumerate(values)) else None


def ackermannize_terms(
    assertions: Sequence[_terms.Term],
    exact_tables: bool = False,
    *,
    max_selects: int = DEFAULT_MAX_SELECTS,
    max_uf_calls: int = DEFAULT_MAX_UF_CALLS,
    max_axioms: int = DEFAULT_MAX_AXIOMS,
    own_numbers: bool = True,
) -> Optional[AckermannResult]:
    """Lower a `pare_contract.terms.Term` assertion list directly to pure `QF_BV` SMT-LIB2.

    Returns `None` if footprint exceeds `max_selects` / `max_uf_calls` / `max_axioms`,
    or if `exact_tables=True` encounters an unsupported table index (letting the
    caller handle `solvers.Unsupported` identically to baseline).
    """
    order = _in_order(assertions)

    n_select = 0
    n_uf = 0
    for t in order:
        if t.op == "select":
            n_select += 1
            if n_select > max_selects:
                return None
        elif t.op == "lut" and not exact_tables:
            n_uf += 1
            if n_uf > max_uf_calls:
                return None

    decl: List[str] = []
    lines: List[str] = []
    name: Dict[int, str] = {}
    number: Dict[int, int] = {}
    fresh = [0]
    sym_map: Dict[str, Tuple[str, int]] = {}
    select_var_map: Dict[int, Tuple[str, str]] = {}
    uf_var_map: Dict[int, Tuple[str, str]] = {}

    # mem_name -> [(addr_affine, addr_smt, val_smt)]
    mem_reads: Dict[str, List[Tuple[Affine, str, str]]] = {}
    # (tab_name, width) -> [(arg_affine, arg_smt, val_smt)]
    uf_calls: Dict[Tuple[str, int], List[Tuple[Affine, str, str]]] = {}
    deduped = 0
    fresh_vars = 0

    for i, t in enumerate(order):
        w = t.w
        a = [name[x.id] for x in t.args]
        number[t.id] = i if own_numbers else t.id
        me = name[t.id] = f"t{number[t.id]}"

        if t.op == "const":
            name[t.id] = _bv_lit(t.val, w)
            continue
        if t.op == "sym":
            decl.append(f"(declare-const {me} (_ BitVec {w})) ; {ascii(t.val)}")
            sym_map[t.val] = (me, w)
            continue
        if t.op == "select":
            aff = _term_affine(t.args[0])
            bucket = mem_reads.setdefault(t.val, [])
            dup_smt: Optional[str] = None
            for prev_aff, _, prev_val in bucket:
                if _affine_relation(aff, prev_aff) is True:
                    dup_smt = prev_val
                    break
            if dup_smt is not None:
                # Emit an alias define-fun so `t{number[t.id]}` remains defined if referenced by `_mux`!
                lines.append(f"(define-fun {me} () (_ BitVec 8) {dup_smt})")
                select_var_map[t.id] = (t.val, dup_smt)
                deduped += 1
            else:
                decl.append(f"(declare-const {me} (_ BitVec 8)) ; ack_select {t.val}")
                bucket.append((aff, a[0], me))
                select_var_map[t.id] = (t.val, me)
                fresh_vars += 1
            continue
        if t.op == "lut":
            if exact_tables:
                if t.args[0].op == "const":
                    body = _bv_lit(_terms.table_value(t.val[1], w // 8, t.args[0].val), w)
                else:
                    found = _entries(t)
                    if found is None:
                        return None
                    y, values = found
                    columns = _linear_table(t)
                    y_ref = name[y.id]
                    if columns is None:
                        body = _mux(lines, y_ref, y.w, values, w, {}, fresh)
                    else:
                        body = _bv_lit(values[0], w)
                        for bi, v in enumerate(columns):
                            body = f"(bvxor {body} (ite (= ((_ extract {bi} {bi}) {y_ref}) #b1) {_bv_lit(v, w)} {_bv_lit(0, w)}))"
                lines.append(f"(define-fun {me} () (_ BitVec {w}) {body})")
                continue
            tab_name = f"tab_{t.val[0]}_{w // 8}"
            tab_key = (tab_name, w)
            aff = _term_affine(t.args[0])
            ubucket = uf_calls.setdefault(tab_key, [])
            dup_smt = None
            for prev_aff, _, prev_val in ubucket:
                if _affine_relation(aff, prev_aff) is True:
                    dup_smt = prev_val
                    break
            if dup_smt is not None:
                lines.append(f"(define-fun {me} () (_ BitVec {w}) {dup_smt})")
                uf_var_map[t.id] = (tab_name, dup_smt)
                deduped += 1
            else:
                decl.append(f"(declare-const {me} (_ BitVec {w})) ; ack_lut {tab_name}")
                ubucket.append((aff, a[0], me))
                uf_var_map[t.id] = (tab_name, me)
                fresh_vars += 1
            continue
        if t.op == "lin":
            c, ks = t.val
            pos, negs = [], []
            for x, k in zip(a, ks):
                neg = k >> (w - 1) and w > 1
                k_abs = (-k & _terms.mask(w)) if neg else k
                sh = k_abs.bit_length() - 1
                e = x if k_abs == 1 else f"(bvshl {x} {_bv_lit(sh, w)})" if k_abs == 1 << sh else f"(bvmul {_bv_lit(k_abs, w)} {x})"
                (negs if neg else pos).append(e)
            if c or not pos:
                pos.append(_bv_lit(c, w))
            body = pos[0]
            for e in pos[1:]:
                body = f"(bvadd {body} {e})"
            for e in negs:
                body = f"(bvsub {body} {e})"
        elif t.op == "xor":
            body = a[0]
            for x in a[1:]:
                body = f"(bvxor {body} {x})"
            if t.val:
                body = f"(bvnot {body})" if t.val == _terms.mask(w) else f"(bvxor {body} {_bv_lit(t.val, w)})"
        elif t.op == "eq0":
            body = f"(ite (= {a[0]} {_bv_lit(0, t.args[0].w)}) #b1 #b0)"
        elif t.op in ("ult", "slt"):
            body = f"(ite (bv{t.op} {a[0]} {a[1]}) #b1 #b0)"
        elif t.op == "ite":
            body = f"(ite (= {a[0]} #b1) {a[1]} {a[2]})"
        elif t.op in ("zext", "sext"):
            body = f"((_ {'zero' if t.op == 'zext' else 'sign'}_extend {w - t.args[0].w}) {a[0]})"
        elif t.op == "ext":
            body = f"((_ extract {t.val + w - 1} {t.val}) {a[0]})"
        elif t.op == "concat":
            body = a[0]
            for x in a[1:]:
                body = f"(concat {body} {x})"
        else:
            body = f"(bv{t.op} {a[0]} {a[1]})"
        lines.append(f"(define-fun {me} () (_ BitVec {w}) {body})")

    axioms: List[str] = []
    total_pairs = 0
    pruned_pairs = 0
    for group in (*mem_reads.values(), *uf_calls.values()):
        gn = len(group)
        for i in range(gn):
            aff_i, as_i, vs_i = group[i]
            for j in range(i + 1, gn):
                aff_j, as_j, vs_j = group[j]
                total_pairs += 1
                rel = _affine_relation(aff_i, aff_j)
                if rel is False:
                    pruned_pairs += 1
                    continue
                if rel is True:
                    axioms.append(f"(assert (= {vs_i} {vs_j}))")
                else:
                    axioms.append(f"(assert (=> (= {as_i} {as_j}) (= {vs_i} {vs_j})))")
                if len(axioms) > max_axioms:
                    return None

    assert_lines = [f"(assert (= {name[t.id]} #b1))" for t in assertions]
    smt2 = "\n".join(["(set-logic QF_BV)"] + decl + lines + axioms + assert_lines + ["(check-sat)"]) + "\n"
    return AckermannResult(
        smt2=smt2,
        num_selects=n_select,
        num_stores=0,
        num_uf_calls=n_uf,
        num_fresh_vars=fresh_vars,
        total_pairs=total_pairs,
        pruned_pairs=pruned_pairs,
        deduped_sites=deduped,
        emitted_axioms=len(axioms),
        emitted_store_ites=0,
        sym_map=sym_map,
        select_var_map=select_var_map,
        uf_var_map=uf_var_map,
    )


def _parse_model_int(raw: Any) -> Optional[int]:
    if isinstance(raw, bool):
        return 1 if raw else 0
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith(("0x", "0X")):
            return int(s, 16)
        if s.startswith("#x"):
            return int(s[2:], 16)
        if s.startswith("#b"):
            return int(s[2:], 2)
        if s.isdigit():
            return int(s)
    return None


def verify_term_model(
    assertions: Sequence[_terms.Term],
    exact_tables: bool,
    ack: AckermannResult,
    raw_model: Any,
) -> Optional[Dict[str, int]]:
    """Concretely verify that `raw_model` from `Ack(F)` yields a consistent model of original `Term`s.

    Returns `{sym_name: int_val}` iff:
      1. Every symbol value in `assertions` is well-defined within its bit width;
      2. Every `(select M addr)` read maps identical concrete `(M, addr)` to identical bytes;
      3. Every uninterpreted `lut` call (when `not exact_tables`) maps identical `(tab, offset)`
         to identical outputs;
      4. Every assertion in `assertions` evaluates to `1`.
    Otherwise returns `None` (never trusting an unverified `sat` model).
    """
    if not isinstance(raw_model, dict):
        return None
    parsed: Dict[str, int] = {}
    for k, v in raw_model.items():
        iv = _parse_model_int(v)
        if iv is not None:
            parsed[k.strip("|")] = iv

    sym_vals: Dict[str, int] = {}
    for sym_name, (smt_id, w) in ack.sym_map.items():
        # Unconstrained variables may be omitted by SAT simplifiers -> default 0,
        # which is certified only if full concrete evaluation below succeeds!
        sym_vals[sym_name] = parsed.get(smt_id, 0) & _terms.mask(w)

    order = _in_order(assertions)
    memo: Dict[int, int] = {}
    mem_seen: Dict[Tuple[str, int], int] = {}
    uf_seen: Dict[Tuple[str, int], int] = {}

    for t in order:
        op = t.op
        if op == "const":
            memo[t.id] = t.val
        elif op == "sym":
            memo[t.id] = sym_vals[t.val]
        elif op == "select":
            addr = memo[t.args[0].id]
            info = ack.select_var_map.get(t.id)
            if info is None:
                return None
            mem_name, smt_var = info
            byte_val = parsed.get(smt_var, 0) & 0xFF
            key = (mem_name, addr)
            prev = mem_seen.get(key)
            if prev is not None and prev != byte_val:
                return None
            mem_seen[key] = byte_val
            memo[t.id] = byte_val
        elif op == "lut" and not exact_tables:
            offset = memo[t.args[0].id]
            info = ack.uf_var_map.get(t.id)
            if info is None:
                return None
            uf_name, smt_var = info
            out_val = parsed.get(smt_var, 0) & _terms.mask(t.w)
            key = (uf_name, offset)
            prev = uf_seen.get(key)
            if prev is not None and prev != out_val:
                return None
            uf_seen[key] = out_val
            memo[t.id] = out_val
        else:
            vals = [memo[a.id] for a in t.args]
            memo[t.id] = _terms.evaluate(op, t.w, t.val, t.args, vals)

    if not all(memo.get(t.id) == 1 for t in assertions):
        return None
    return sym_vals


# ---------------------------------------------------------------------------
# General Z3 AST & SMT-LIB2 `QF_ABV` / `QF_UFBV` / `QF_AUFBV` Ackermannizer
# ---------------------------------------------------------------------------

# Strict whitelist of pure Bool + pure BV Z3 operator kinds. Any operator not in
# this whitelist (quantifiers, const-array, as-array, array-map, FP, Int, Real,
# Datatypes, etc.) triggers a clean bailout to `None`.
_ALLOWED_PURE_Z3_OPS = frozenset(
    getattr(z3, name)
    for name in (
        # Bool core
        "Z3_OP_TRUE", "Z3_OP_FALSE", "Z3_OP_EQ", "Z3_OP_DISTINCT", "Z3_OP_ITE",
        "Z3_OP_AND", "Z3_OP_OR", "Z3_OP_IFF", "Z3_OP_XOR", "Z3_OP_NOT", "Z3_OP_IMPLIES",
        # BV numerals & arithmetic
        "Z3_OP_BNUM", "Z3_OP_BIT1", "Z3_OP_BIT0",
        "Z3_OP_BNEG", "Z3_OP_BADD", "Z3_OP_BSUB", "Z3_OP_BMUL",
        "Z3_OP_BSDIV", "Z3_OP_BUDIV", "Z3_OP_BSREM", "Z3_OP_BUREM", "Z3_OP_BSMOD",
        "Z3_OP_BSDIV0", "Z3_OP_BUDIV0", "Z3_OP_BSREM0", "Z3_OP_BUREM0", "Z3_OP_BSMOD0",
        "Z3_OP_BSDIV_I", "Z3_OP_BUDIV_I", "Z3_OP_BSREM_I", "Z3_OP_BUREM_I", "Z3_OP_BSMOD_I",
        # BV comparisons
        "Z3_OP_ULEQ", "Z3_OP_SLEQ", "Z3_OP_UGEQ", "Z3_OP_SGEQ",
        "Z3_OP_ULT", "Z3_OP_SLT", "Z3_OP_UGT", "Z3_OP_SGT",
        # BV bitwise & structural
        "Z3_OP_BAND", "Z3_OP_BOR", "Z3_OP_BNOT", "Z3_OP_BXOR",
        "Z3_OP_BNAND", "Z3_OP_BNOR", "Z3_OP_BXNOR",
        "Z3_OP_CONCAT", "Z3_OP_SIGN_EXT", "Z3_OP_ZERO_EXT", "Z3_OP_EXTRACT",
        "Z3_OP_REPEAT", "Z3_OP_BREDOR", "Z3_OP_BREDAND", "Z3_OP_BCOMP",
        "Z3_OP_BSHL", "Z3_OP_BLSHR", "Z3_OP_BASHR",
        "Z3_OP_ROTATE_LEFT", "Z3_OP_ROTATE_RIGHT",
        "Z3_OP_EXT_ROTATE_LEFT", "Z3_OP_EXT_ROTATE_RIGHT",
    )
    if hasattr(z3, name)
)


def _is_bv_or_bool_sort(sort: z3.SortRef) -> bool:
    return sort.kind() in (z3.Z3_BV_SORT, z3.Z3_BOOL_SORT)


def _is_supported_array_sort(sort: z3.SortRef) -> bool:
    if sort.kind() != z3.Z3_ARRAY_SORT:
        return False
    # Reject multi-dimensional arrays (arity != 1) or nested arrays.
    if _zc.Z3_get_array_arity(sort.ctx.ref(), sort.ast) != 1:
        return False
    return _is_bv_or_bool_sort(sort.domain()) and _is_bv_or_bool_sort(sort.range())


def _z3_update_children(ctx: z3.Context, e: z3.ExprRef, new_children: Sequence[z3.ExprRef]) -> z3.ExprRef:
    arr = (z3.Ast * len(new_children))(*[c.as_ast() for c in new_children])
    return _to_expr_ref(_zc.Z3_update_term(ctx.ref(), e.as_ast(), len(new_children), arr), ctx)


def ackermannize_z3(
    assertions: Union[z3.Solver, z3.BoolRef, Sequence[z3.BoolRef]],
    *,
    max_selects: int = DEFAULT_MAX_SELECTS,
    max_uf_calls: int = DEFAULT_MAX_UF_CALLS,
    max_axioms: int = DEFAULT_MAX_AXIOMS,
    max_store_ites: int = DEFAULT_MAX_STORE_ITES,
    max_array_ites: int = DEFAULT_MAX_ARRAY_ITES,
) -> Optional[AckermannResult]:
    """Lower Z3 `QF_ABV`/`QF_UFBV`/`QF_AUFBV` assertions into pure `QF_BV` SMT-LIB2.

    Returns `None` on ANY unsupported construct (quantifiers, array equalities,
    const/as-array/lambda arrays, non-BV/Bool sorts, UF on Arrays, or footprint
    caps exceeded).
    """
    if isinstance(assertions, z3.Solver):
        exprs = list(assertions.assertions())
        ctx = assertions.ctx
    elif isinstance(assertions, z3.ExprRef):
        exprs = [assertions]
        ctx = assertions.ctx
    else:
        exprs = list(assertions)
        if not exprs:
            return AckermannResult(
                smt2="(set-logic QF_BV)\n(check-sat)\n",
                num_selects=0, num_stores=0, num_uf_calls=0, num_fresh_vars=0,
                total_pairs=0, pruned_pairs=0, deduped_sites=0,
                emitted_axioms=0, emitted_store_ites=0,
            )
        ctx = exprs[0].ctx

    if not exprs:
        return AckermannResult(
            smt2="(set-logic QF_BV)\n(check-sat)\n",
            num_selects=0, num_stores=0, num_uf_calls=0, num_fresh_vars=0,
            total_pairs=0, pruned_pairs=0, deduped_sites=0,
            emitted_axioms=0, emitted_store_ites=0,
        )

    # 1. Strict eligibility pre-pass across the entire DAG + symbol-name collection.
    used_names: set = set()
    visited: set = set()
    stack: List[z3.ExprRef] = []
    for ex in exprs:
        if not isinstance(ex, z3.ExprRef) or ex.sort_kind() != z3.Z3_BOOL_SORT:
            return None
        stack.append(ex)

    orig_stores = 0
    orig_selects = 0
    orig_uf_calls = 0
    while stack:
        node = stack.pop()
        nid = node.get_id()
        if nid in visited:
            continue
        visited.add(nid)

        if z3.is_quantifier(node) or z3.is_var(node) or not z3.is_app(node):
            return None

        sort = node.sort()
        decl = node.decl()
        kind = decl.kind()
        nargs = node.num_args()

        if kind == z3.Z3_OP_UNINTERPRETED:
            used_names.add(decl.name())
            if nargs == 0:
                if not (_is_bv_or_bool_sort(sort) or _is_supported_array_sort(sort)):
                    return None
            else:
                orig_uf_calls += 1
                # UF must map strictly BV/Bool -> BV/Bool (no Array arguments or return!).
                if not _is_bv_or_bool_sort(sort):
                    return None
                for k in range(nargs):
                    if not _is_bv_or_bool_sort(decl.domain(k)):
                        return None
        elif kind == z3.Z3_OP_SELECT:
            orig_selects += 1
            if nargs != 2 or not _is_bv_or_bool_sort(sort):
                return None
            if not _is_supported_array_sort(node.arg(0).sort()):
                return None
            if not _is_bv_or_bool_sort(node.arg(1).sort()):
                return None
        elif kind == z3.Z3_OP_STORE:
            orig_stores += 1
            if nargs != 3 or not _is_supported_array_sort(sort):
                return None
            if not _is_supported_array_sort(node.arg(0).sort()):
                return None
            if not (_is_bv_or_bool_sort(node.arg(1).sort()) and _is_bv_or_bool_sort(node.arg(2).sort())):
                return None
        elif kind == z3.Z3_OP_ITE and sort.kind() == z3.Z3_ARRAY_SORT:
            if nargs != 3 or not _is_supported_array_sort(sort):
                return None
            if node.arg(0).sort_kind() != z3.Z3_BOOL_SORT:
                return None
            if not (_is_supported_array_sort(node.arg(1).sort()) and _is_supported_array_sort(node.arg(2).sort())):
                return None
        elif kind in _ALLOWED_PURE_Z3_OPS:
            if not _is_bv_or_bool_sort(sort):
                return None
            # Explicitly reject Array equalities / disequalities (and any Array operand to pure ops)!
            for k in range(nargs):
                if not _is_bv_or_bool_sort(node.arg(k).sort()):
                    return None
        else:
            # Rejects Z3_OP_CONST_ARRAY, Z3_OP_AS_ARRAY, Z3_OP_ARRAY_MAP, Z3_OP_ARRAY_DEFAULT,
            # Z3_OP_ARRAY_EXT, FP ops, Int/Real ops, Datatypes, etc.
            return None

        for k in range(nargs):
            stack.append(node.arg(k))

    # 2. Rewrite DAG bottom-up, eliminating store / array-ite / select / UF.
    affine_memo: Dict[int, Affine] = {}
    rewritten: Dict[int, z3.ExprRef] = {}
    select_memo: Dict[Tuple[int, int], z3.ExprRef] = {}

    # base_arr_decl_id -> [(idx_expr, fresh_const)]
    base_reads: Dict[int, List[Tuple[z3.ExprRef, z3.ExprRef]]] = {}
    # uf_decl_id -> [(arg_tuple, fresh_const)]
    uf_calls: Dict[int, List[Tuple[Tuple[z3.ExprRef, ...], z3.ExprRef]]] = {}

    counters = {
        "fresh_sel": 0,
        "fresh_uf": 0,
        "dedup": 0,
        "store_ites": 0,
        "array_ites": 0,
        "fresh_seq": 0,
    }

    def _mk_fresh(prefix: str, sort: z3.SortRef) -> z3.ExprRef:
        while True:
            idx = counters["fresh_seq"]
            counters["fresh_seq"] += 1
            cand = f"__{prefix}_{idx}"
            if cand not in used_names:
                used_names.add(cand)
                break
        if sort.kind() == z3.Z3_BV_SORT:
            return z3.BitVec(cand, sort.size(), ctx=ctx)
        if sort.kind() == z3.Z3_BOOL_SORT:
            return z3.Bool(cand, ctx=ctx)
        raise _Bailout("unexpected fresh sort")

    def _transform(e: z3.ExprRef) -> z3.ExprRef:
        eid = e.get_id()
        hit = rewritten.get(eid)
        if hit is not None:
            return hit

        decl = e.decl()
        kind = decl.kind()
        nargs = e.num_args()

        if kind == z3.Z3_OP_SELECT:
            idx_p = _transform(e.arg(1))
            res = _resolve_select(e.arg(0), idx_p)
            rewritten[eid] = res
            return res

        if kind == z3.Z3_OP_UNINTERPRETED and nargs >= 1:
            args_p = tuple(_transform(e.arg(k)) for k in range(nargs))
            fid = decl.get_id()
            bucket = uf_calls.setdefault(fid, [])
            for prev_args, prev_var in bucket:
                if all(_z3_expr_relation(a, b, affine_memo) is True for a, b in zip(args_p, prev_args)):
                    counters["dedup"] += 1
                    rewritten[eid] = prev_var
                    return prev_var
            if counters["fresh_uf"] >= max_uf_calls:
                raise _Bailout("max_uf_calls exceeded")
            counters["fresh_uf"] += 1
            fv = _mk_fresh("ack_u", e.sort())
            bucket.append((args_p, fv))
            rewritten[eid] = fv
            return fv

        if nargs == 0:
            rewritten[eid] = e
            return e

        new_ch = [_transform(e.arg(k)) for k in range(nargs)]
        if all(nc.get_id() == e.arg(k).get_id() for k, nc in enumerate(new_ch)):
            rewritten[eid] = e
            return e
        res = _z3_update_children(ctx, e, new_ch)
        rewritten[eid] = res
        return res

    def _resolve_select(arr: z3.ExprRef, idx_p: z3.ExprRef) -> z3.ExprRef:
        key = (arr.get_id(), idx_p.get_id())
        hit = select_memo.get(key)
        if hit is not None:
            return hit

        decl = arr.decl()
        kind = decl.kind()

        if kind == z3.Z3_OP_UNINTERPRETED and arr.num_args() == 0:
            mid = decl.get_id()
            bucket = base_reads.setdefault(mid, [])
            for prev_idx, prev_var in bucket:
                if _z3_expr_relation(idx_p, prev_idx, affine_memo) is True:
                    counters["dedup"] += 1
                    select_memo[key] = prev_var
                    return prev_var
            if counters["fresh_sel"] >= max_selects:
                raise _Bailout("max_selects exceeded")
            counters["fresh_sel"] += 1
            fv = _mk_fresh("ack_s", arr.sort().range())
            bucket.append((idx_p, fv))
            select_memo[key] = fv
            return fv

        if kind == z3.Z3_OP_STORE:
            prev_arr = arr.arg(0)
            w_p = _transform(arr.arg(1))
            v_p = _transform(arr.arg(2))
            rel = _z3_expr_relation(idx_p, w_p, affine_memo)
            if rel is True:
                select_memo[key] = v_p
                return v_p
            if rel is False:
                res = _resolve_select(prev_arr, idx_p)
                select_memo[key] = res
                return res
            counters["store_ites"] += 1
            if counters["store_ites"] > max_store_ites:
                raise _Bailout("max_store_ites exceeded")
            rest = _resolve_select(prev_arr, idx_p)
            res = z3.If(idx_p == w_p, v_p, rest, ctx=ctx)
            select_memo[key] = res
            return res

        if kind == z3.Z3_OP_ITE:
            counters["array_ites"] += 1
            if counters["array_ites"] > max_array_ites:
                raise _Bailout("max_array_ites exceeded")
            c_p = _transform(arr.arg(0))
            t_val = _resolve_select(arr.arg(1), idx_p)
            e_val = _resolve_select(arr.arg(2), idx_p)
            res = z3.If(c_p, t_val, e_val, ctx=ctx)
            select_memo[key] = res
            return res

        raise _Bailout(f"unsupported array term kind {kind}")

    try:
        pure_asserts = [_transform(ex) for ex in exprs]
    except (_Bailout, RecursionError):
        return None

    # 3. Emit exact functional congruence axioms (with sound constant-offset pruning).
    axioms: List[z3.BoolRef] = []
    total_pairs = 0
    pruned_pairs = 0

    for reads in base_reads.values():
        rn = len(reads)
        for i in range(rn):
            idx_i, val_i = reads[i]
            for j in range(i + 1, rn):
                idx_j, val_j = reads[j]
                total_pairs += 1
                rel = _z3_expr_relation(idx_i, idx_j, affine_memo)
                if rel is False:
                    pruned_pairs += 1
                    continue
                if rel is True:
                    axioms.append(val_i == val_j)
                else:
                    axioms.append(z3.Implies(idx_i == idx_j, val_i == val_j, ctx=ctx))
                if len(axioms) > max_axioms:
                    return None

    for calls in uf_calls.values():
        cn = len(calls)
        for i in range(cn):
            args_i, val_i = calls[i]
            for j in range(i + 1, cn):
                args_j, val_j = calls[j]
                total_pairs += 1
                disjoint = False
                eqs: List[z3.BoolRef] = []
                for a_k, b_k in zip(args_i, args_j):
                    rel = _z3_expr_relation(a_k, b_k, affine_memo)
                    if rel is False:
                        disjoint = True
                        break
                    if rel is not True:
                        eqs.append(a_k == b_k)
                if disjoint:
                    pruned_pairs += 1
                    continue
                if not eqs:
                    axioms.append(val_i == val_j)
                elif len(eqs) == 1:
                    axioms.append(z3.Implies(eqs[0], val_i == val_j, ctx=ctx))
                else:
                    axioms.append(z3.Implies(z3.And(*eqs), val_i == val_j, ctx=ctx))
                if len(axioms) > max_axioms:
                    return None

    # 4. Belt-and-suspenders post-check: ZERO Array sorts or non-nullary UFs in output!
    out_exprs = axioms + pure_asserts
    out_seen: set = set()
    out_stack: List[z3.ExprRef] = list(out_exprs)
    while out_stack:
        n = out_stack.pop()
        nid = n.get_id()
        if nid in out_seen:
            continue
        out_seen.add(nid)
        if not z3.is_app(n) or not _is_bv_or_bool_sort(n.sort()):
            return None
        d = n.decl()
        if d.kind() == z3.Z3_OP_UNINTERPRETED and n.num_args() > 0:
            return None
        for k in range(n.num_args()):
            out_stack.append(n.arg(k))

    # 5. Serialize pure QF_BV SMT-LIB2 cleanly via Z3's DAG-sharing printer.
    s = z3.Solver(ctx=ctx)
    s.add(*out_exprs)
    body = _SET_INFO_RE.sub("", s.to_smt2())
    # Strip any Z3 comment header and prepend explicit `(set-logic QF_BV)`.
    body_lines = [ln for ln in body.splitlines() if not ln.lstrip().startswith(";")]
    smt2 = "(set-logic QF_BV)\n" + "\n".join(body_lines) + "\n"
    if "(Array " in smt2 or _DECLARE_UF_RE.search(smt2):
        return None

    return AckermannResult(
        smt2=smt2,
        num_selects=orig_selects,
        num_stores=orig_stores,
        num_uf_calls=orig_uf_calls,
        num_fresh_vars=counters["fresh_sel"] + counters["fresh_uf"],
        total_pairs=total_pairs,
        pruned_pairs=pruned_pairs,
        deduped_sites=counters["dedup"],
        emitted_axioms=len(axioms),
        emitted_store_ites=counters["store_ites"],
    )


def ackermannize_smt2(
    text: str,
    *,
    max_selects: int = DEFAULT_MAX_SELECTS,
    max_uf_calls: int = DEFAULT_MAX_UF_CALLS,
    max_axioms: int = DEFAULT_MAX_AXIOMS,
    max_store_ites: int = DEFAULT_MAX_STORE_ITES,
    max_array_ites: int = DEFAULT_MAX_ARRAY_ITES,
) -> Optional[AckermannResult]:
    """Lower an SMT-LIB2 `QF_ABV`/`QF_UFBV`/`QF_AUFBV` query string into pure `QF_BV`."""
    if not isinstance(text, str) or not text:
        return None
    if _UNSUPPORTED_TEXT_RE.search(text) or text.count("(check-sat") > 1:
        return None
    cleaned = _CHECK_SAT_TAIL_RE.sub("", text.strip())
    ctx = z3.Context()
    try:
        vec = z3.parse_smt2_string(cleaned, ctx=ctx)
    except Exception:
        return None
    return ackermannize_z3(
        list(vec),
        max_selects=max_selects,
        max_uf_calls=max_uf_calls,
        max_axioms=max_axioms,
        max_store_ites=max_store_ites,
        max_array_ites=max_array_ites,
    )


def lower(
    formula: Any,
    *,
    exact_tables: bool = False,
    max_selects: int = DEFAULT_MAX_SELECTS,
    max_uf_calls: int = DEFAULT_MAX_UF_CALLS,
    max_axioms: int = DEFAULT_MAX_AXIOMS,
    max_store_ites: int = DEFAULT_MAX_STORE_ITES,
    max_array_ites: int = DEFAULT_MAX_ARRAY_ITES,
    own_numbers: bool = True,
) -> Optional[AckermannResult]:
    """Unified bounded-memory pure-`QF_BV` Ackermannizer dispatcher.

    Accepts:
      - `str`: SMT-LIB2 `QF_ABV`/`QF_UFBV`/`QF_AUFBV` text
      - `z3.Solver` or `z3.BoolRef` or sequence of `z3.BoolRef`: Z3 ASTs
      - sequence of `pare_contract.terms.Term`: Layer-1 term DAGs
    Returns `AckermannResult` on success or `None` if ineligible (caller falls back
    to original `QF_AUFBV` solvers).
    """
    if isinstance(formula, str):
        return ackermannize_smt2(
            formula,
            max_selects=max_selects,
            max_uf_calls=max_uf_calls,
            max_axioms=max_axioms,
            max_store_ites=max_store_ites,
            max_array_ites=max_array_ites,
        )
    if isinstance(formula, (z3.Solver, z3.ExprRef)):
        return ackermannize_z3(
            formula,
            max_selects=max_selects,
            max_uf_calls=max_uf_calls,
            max_axioms=max_axioms,
            max_store_ites=max_store_ites,
            max_array_ites=max_array_ites,
        )
    if isinstance(formula, Sequence):
        if not formula:
            return ackermannize_terms(
                formula,
                exact_tables=exact_tables,
                max_selects=max_selects,
                max_uf_calls=max_uf_calls,
                max_axioms=max_axioms,
                own_numbers=own_numbers,
            )
        first = formula[0]
        if isinstance(first, _terms.Term):
            return ackermannize_terms(
                formula,
                exact_tables=exact_tables,
                max_selects=max_selects,
                max_uf_calls=max_uf_calls,
                max_axioms=max_axioms,
                own_numbers=own_numbers,
            )
        if isinstance(first, z3.ExprRef):
            return ackermannize_z3(
                formula,
                max_selects=max_selects,
                max_uf_calls=max_uf_calls,
                max_axioms=max_axioms,
                max_store_ites=max_store_ites,
                max_array_ites=max_array_ites,
            )
    return None
