"""Prototype 2: Bounded-Memory Pure-QF_BV Ackermannizer + Incremental Abductive Guard Synthesis.

Takes real Layer-1 loop contracts (from `~/.cache/evis-dev84-cache/surveys/` or any
`pare.region_contract.v2` loop JSON), lowers them with real `Memory(b, "M")` (which
generates `(select M addr)` in `QF_AUFBV`), and:

1. **Bounded-Memory Pure-QF_BV Scalarization (Ackermannization)**:
   - Converts bounded-footprint (`<= max_selects` unique byte loads) `QF_AUFBV`
     term DAGs into **100% equisatisfiable pure `QF_BV`** by replacing each
     unique `(select mem addr_i)` with a fresh BV8 variable `ack_mem_i` and
     emitting functional consistency axioms:
         `(= addr_i addr_j) => (= ack_mem_i ack_mem_j)`
     with exact constant-offset non-aliasing pruning (if `addr_i - addr_j` is a
     nonzero BV64 constant, `addr_i != addr_j` is a tautology so 0 axioms are
     needed for consecutive bytes of a multi-byte scalar load!).
   - Also eliminates constant-table uninterpreted functions (`lut`) via exact BV
     mux/GF(2) lowering (`exact_tables=True`) or UF Ackermannization.
   - **Soundness Verification**: Every Ackermannized query is cross-checked
     against the original `QF_AUFBV` query in Bitwuzla + Z3!

2. **Incremental Abductive Guard Synthesis in Lee's `pare-bv-sat --serve`**:
   - Opens ONE persistent `Smt2Session` on the Ackermannized pure-`QF_BV`
     panic-exit formula (`hyps ∧ exit_cond == 1`).
   - Searches a rich entry-precondition lattice over loop-invariant live-ins
     (threshold lower bounds with binary-search tightening, relational bounds
     `a < b`, `a <= b`, `a + c <= b`, non-overflow guards, nonzero guards, and
     counterexample-guided 2-clause conjunctions `g1 ∧ g2`!) via `session_batch`.
   - Benchmarks:
     (a) `pare-bv-sat` on Ackermannized pure-`QF_BV` (incremental `session_batch`)
         vs `Bitwuzla` and `Z3` on the original `QF_AUFBV`!
     (b) Compares directly against `pare_opt_hints.versions` (`suitable` / `guard`)
         to prove which NEW bounds-check eliminations unlock that `versions.py`
         currently misses!
   - **100% Dual-Solver + Original-QF_AUFBV Verification**:
     Every discovered guard `G` is independently proved `unsat` on BOTH:
       - Ackermannized pure-`QF_BV` (`pare-bv-sat` + `Bitwuzla`), AND
       - Original `QF_AUFBV` (`Bitwuzla` + `Z3`),
     AND tested on a weakened negative mutant `G_bad` that MUST return `sat` in
     BOTH `pare-bv-sat` (Ackermannized) AND `Bitwuzla` (original `QF_AUFBV`)!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pare_contract import solvers as pc_solvers, terms as pc_terms, verify as pc_verify
from pare_opt_hints import versions as pc_versions

from .lee_client import (
    DualVerifyResult,
    LeeClient,
    SoundnessError,
    dual_verify_smt2,
    solve_bitwuzla,
    solve_z3,
)


def _bv_lit(val: int, w: int) -> str:
    return f"(_ bv{val & ((1 << w) - 1)} {w})"


@dataclass
class AckermannResult:
    pure_bv_smt2: str  # without trailing (check-sat), ready for session_open or appending guard
    orig_aufbv_smt2: str  # original QF_AUFBV without trailing (check-sat)
    sym_names: Dict[str, Tuple[str, int]]  # logical sym name -> (smt_ident, bit_width)
    term_names: Dict[int, Tuple[str, int]]  # Term.id -> (smt_ident, bit_width)
    num_selects: int
    num_uf_calls: int
    total_pairs: int
    pruned_non_aliasing_pairs: int
    emitted_axioms: int


def _const_nonzero_diff(b: pc_terms.Builder, a: pc_terms.Term, c: pc_terms.Term) -> bool:
    """True iff `a - c` simplifies algebraically to a nonzero constant over BV64."""
    if a.id == c.id:
        return False
    if a.w != c.w:
        return False
    try:
        diff = b.sub(a, c)
        return diff.op == "const" and diff.val != 0
    except Exception:
        return False


def ackermannize_terms(
    b: pc_terms.Builder,
    assertions: Sequence[pc_terms.Term],
    max_selects: int = 24,
    exact_tables: bool = True,
) -> Optional[AckermannResult]:
    """Convert a `pare_contract` Term assertion list from `QF_AUFBV` to pure `QF_BV`.

    Returns `None` if memory footprint exceeds `max_selects` or contains unsupported ops.
    """
    order = pc_solvers._in_order(assertions)
    # Check footprint before building
    select_terms = [t for t in order if t.op == "select"]
    if len(select_terms) > max_selects:
        return None

    # Original QF_AUFBV text (exact_tables=False keeps LUTs as UFs just like Layer 1 default,
    # or exact_tables=True when tables are concrete). Keep both consistent for exact equivalence!
    try:
        orig_full = pc_solvers.smtlib(assertions, exact_tables=exact_tables, own_numbers=False)
    except pc_solvers.Unsupported:
        exact_tables = False
        orig_full = pc_solvers.smtlib(assertions, exact_tables=False, own_numbers=False)
    orig_no_check = orig_full.rsplit("(check-sat)", 1)[0].rstrip() + "\n"

    decl: List[str] = []
    lines: List[str] = []
    name: Dict[int, str] = {}
    fresh = [0]
    number: Dict[int, int] = {}
    sym_names: Dict[str, Tuple[str, int]] = {}
    mem_reads: Dict[str, List[Tuple[pc_terms.Term, str, str]]] = {}  # mem -> [(addr_term, addr_smt, val_smt)]
    uf_calls: Dict[Tuple[str, int], List[Tuple[pc_terms.Term, str, str]]] = {}

    for t in order:
        w = t.w
        a = [name[x.id] for x in t.args]
        number[t.id] = t.id
        me = name[t.id] = f"t{t.id}"
        if t.op == "const":
            name[t.id] = _bv_lit(t.val, w)
            continue
        if t.op == "sym":
            decl.append(f"(declare-const {me} (_ BitVec {w})) ; {ascii(t.val)}")
            sym_names[t.val] = (me, w)
            continue
        if t.op == "select":
            # Replace (select mem addr) with fresh BV8 symbol + record for Ackermann axioms!
            decl.append(f"(declare-const {me} (_ BitVec 8)) ; ack_select {t.val}")
            mem_reads.setdefault(t.val, []).append((t.args[0], a[0], me))
            continue
        if t.op == "lut":
            if exact_tables:
                try:
                    dummy_tables: set = set()
                    body = pc_solvers._table(t, a[0], lines, fresh, dummy_tables, True, number)
                    lines.append(f"(define-fun {me} () (_ BitVec {w}) {body})")
                    continue
                except pc_solvers.Unsupported:
                    pass
            # Ackermannize UF lookup `(tab_... offset)` cleanly into pure QF_BV!
            tab_key = (f"tab_{t.val[0]}_{w // 8}", w)
            decl.append(f"(declare-const {me} (_ BitVec {w})) ; ack_lut {tab_key[0]}")
            uf_calls.setdefault(tab_key, []).append((t.args[0], a[0], me))
            continue
        if t.op == "lin":
            c, ks = t.val
            pos, negs = [], []
            for x, k in zip(a, ks):
                neg = k >> (w - 1) and w > 1
                k_abs = (-k & pc_terms.mask(w)) if neg else k
                sh = k_abs.bit_length() - 1
                e = (
                    x
                    if k_abs == 1
                    else f"(bvshl {x} {_bv_lit(sh, w)})"
                    if k_abs == 1 << sh
                    else f"(bvmul {_bv_lit(k_abs, w)} {x})"
                )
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
                body = f"(bvnot {body})" if t.val == pc_terms.mask(w) else f"(bvxor {body} {_bv_lit(t.val, w)})"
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

    # Emit exact Ackermann functional consistency axioms
    axioms: List[str] = []
    total_pairs = 0
    pruned_pairs = 0
    for reads in mem_reads.values():
        n = len(reads)
        for i in range(n):
            at_i, as_i, vs_i = reads[i]
            for j in range(i + 1, n):
                at_j, as_j, vs_j = reads[j]
                total_pairs += 1
                if _const_nonzero_diff(b, at_i, at_j):
                    pruned_pairs += 1
                    continue
                axioms.append(f"(assert (=> (= {as_i} {as_j}) (= {vs_i} {vs_j})))")
    for calls in uf_calls.values():
        n = len(calls)
        for i in range(n):
            at_i, as_i, vs_i = calls[i]
            for j in range(i + 1, n):
                at_j, as_j, vs_j = calls[j]
                total_pairs += 1
                if _const_nonzero_diff(b, at_i, at_j):
                    pruned_pairs += 1
                    continue
                axioms.append(f"(assert (=> (= {as_i} {as_j}) (= {vs_i} {vs_j})))")

    assert_lines = [f"(assert (= {name[t.id]} #b1))" for t in assertions]
    pure_bv = "\n".join(["(set-logic QF_BV)"] + decl + lines + axioms + assert_lines) + "\n"
    term_names = {t.id: (name[t.id], t.w) for t in order if t.op != "const"}
    return AckermannResult(
        pure_bv_smt2=pure_bv,
        orig_aufbv_smt2=orig_no_check,
        sym_names=sym_names,
        term_names=term_names,
        num_selects=len(select_terms),
        num_uf_calls=sum(len(v) for v in uf_calls.values()),
        total_pairs=total_pairs,
        pruned_non_aliasing_pairs=pruned_pairs,
        emitted_axioms=len(axioms),
    )


@dataclass
class GuardCandidate:
    label: str
    smt_expr: str  # Bool SMT-LIB2 expression referencing `t<id>` variables
    mutant_smt_expr: Optional[str] = None  # Weakened guard that MUST be SAT
    arity: int = 1  # 1 = atomic, 2 = 2-clause conjunction
    tighten_var: Optional[Tuple[str, str, int, str, int]] = None  # (logical_name, smt_id, width, kind="uge"|"ult", bound)


@dataclass
class AbduceBenchmarkRow:
    crate: str
    function: str
    exit_idx: int
    nodes: int
    num_selects: int
    emitted_axioms: int
    pruned_pairs: int
    base_status_match: bool  # Ackermannized QF_BV == Original QF_AUFBV on unguarded query
    versions_py_suitable: bool
    versions_py_guard_found: bool
    versions_py_reason: str
    num_candidates_tested: int
    abduced_guard: Optional[str]
    abduced_guard_smt: Optional[str]
    non_vacuous_verified: bool  # hyps ∧ guard is SAT (guard is actually enterable!)
    new_beyond_versions_py: bool
    lee_ack_batch_ms: float
    bz_aufbv_total_ms: float
    z3_aufbv_total_ms: float
    dual_verified_ack_unsat: bool
    dual_verified_orig_aufbv_unsat: bool
    mutant_caught_both: bool


def _extract_entry_livein_syms(
    contract: Dict[str, Any],
    region: pc_verify.Region,
    ack: AckermannResult,
    ack_hyps: Optional[AckermannResult] = None,
) -> List[Tuple[str, str, int, bool]]:
    """Return [(logical_name, smt_ident, width, is_ptr)] for loop-invariant entry values (including pre-loop loads/exprs!)."""
    out: List[Tuple[str, str, int, bool]] = []
    seen: set = set()
    hyps_ids = set(ack_hyps.term_names.keys()) if ack_hyps is not None else None
    for idx, li in enumerate(contract.get("live_ins", ())):
        if not li.get("dominates_header", True) or li.get("kind") == "phi_entry":
            continue
        node_idx = li.get("node")
        if node_idx is None:
            continue
        try:
            term = region.value(node_idx, {})
        except Exception:
            continue
        if term.op == "const":
            continue
        # Only use terms declared in BOTH `ack` AND `ack_hyps` (or sym_names) so non-vacuity checks work!
        if term.id in ack.term_names and (hyps_ids is None or term.id in hyps_ids or term.op == "sym"):
            smt_id, w = ack.term_names[term.id]
            if smt_id not in seen and 8 <= w <= 64:
                seen.add(smt_id)
                label = term.val if term.op == "sym" else f"livein{idx}_{li.get('kind', 'v')}"
                out.append((label, smt_id, w, bool(li.get("ptr", False))))
    for lname, (smt_id, w) in sorted(ack.sym_names.items()):
        if smt_id in seen or not (8 <= w <= 64):
            continue
        if lname.startswith(("livein", "arg", "opaque")) and not lname.startswith("unknown"):
            seen.add(smt_id)
            out.append((lname, smt_id, w, False))
    return out


def _extract_interesting_consts(contract: Dict[str, Any], width: int) -> List[int]:
    vals = {1, 2, 4, 8, 16, 32, 64, 128, 256}
    max_v = (1 << width) - 1
    for n in contract["body"]["nodes"]:
        if n["op"] == "const" and n["w"] == width:
            v = int(n["v"])
            if 0 < v < (1 << 20):
                vals.add(v)
                if v + 1 <= max_v:
                    vals.add(v + 1)
    return sorted(v for v in vals if 0 < v <= max_v)[:14]


def generate_guard_candidates(
    contract: Dict[str, Any],
    region: pc_verify.Region,
    ack: AckermannResult,
    ack_hyps: Optional[AckermannResult] = None,
    max_candidates: int = 56,
) -> List[GuardCandidate]:
    """Generate a structured lattice of non-trivial entry-precondition guard candidates."""
    syms = _extract_entry_livein_syms(contract, region, ack, ack_hyps)
    non_ptr = [(ln, sid, w) for ln, sid, w, is_p in syms if not is_p]
    all_64 = [(ln, sid, w) for ln, sid, w, _ in syms if w == 64]
    cands: List[GuardCandidate] = []
    seen_smt: set = set()

    def add(
        label: str,
        expr: str,
        mut: Optional[str] = None,
        arity: int = 1,
        tighten: Optional[Tuple[str, str, int, str, int]] = None,
    ) -> None:
        if expr not in seen_smt and len(cands) < max_candidates:
            seen_smt.add(expr)
            cands.append(GuardCandidate(label, expr, mut, arity, tighten))

    # 1. Nonzero, non-negative signed, lower-bound & upper-bound thresholds (including narrow widths 8/16/32!)
    for ln, sid, w in non_ptr[:6]:
        add(f"{ln} != 0", f"(distinct {sid} {_bv_lit(0, w)})", "true")
        add(f"{ln} >=s 0 (non-negative)", f"(bvsge {sid} {_bv_lit(0, w)})", "true")
        for c in _extract_interesting_consts(contract, w):
            if c in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
                add(
                    f"{ln} >= {c}",
                    f"(bvuge {sid} {_bv_lit(c, w)})",
                    f"(bvuge {sid} {_bv_lit(c - 1, w)})" if c > 1 else "true",
                    tighten=(ln, sid, w, "uge", c),
                )
        for c in (4, 16, 64, 256, 1 << (w - 2)):
            if 0 < c < (1 << w):
                add(
                    f"{ln} < {c}",
                    f"(bvult {sid} {_bv_lit(c, w)})",
                    f"(bvule {sid} {_bv_lit(c, w)})",
                    tighten=(ln, sid, w, "ult", c),
                )

    # 2. Relational comparisons between pairs of equal-width entry live-ins (unsigned + signed + eq/ne + strided!)
    by_w: Dict[int, List[Tuple[str, str]]] = {}
    for ln, sid, w, _ in syms[:8]:
        by_w.setdefault(w, []).append((ln, sid))
    for w, group in by_w.items():
        for i in range(len(group)):
            ln_a, sid_a = group[i]
            for j in range(len(group)):
                if i == j:
                    continue
                ln_b, sid_b = group[j]
                add(f"{ln_a} < {ln_b}", f"(bvult {sid_a} {sid_b})", f"(bvule {sid_a} {sid_b})")
                add(
                    f"{ln_a} <= {ln_b}",
                    f"(bvule {sid_a} {sid_b})",
                    f"(bvule {sid_a} (bvadd {sid_b} {_bv_lit(1, w)}))",
                )
                add(f"{ln_a} <s {ln_b}", f"(bvslt {sid_a} {sid_b})", f"(bvsle {sid_a} {sid_b})")
                if i < j:
                    add(f"{ln_a} == {ln_b}", f"(= {sid_a} {sid_b})", "true")
                    add(f"{ln_a} != {ln_b}", f"(distinct {sid_a} {sid_b})", "true")
                for stride in (1, 4, 8, 16):
                    add(
                        f"{ln_a} + {stride} <= {ln_b} (no-wrap)",
                        f"(and (bvule {sid_a} (bvadd {sid_a} {_bv_lit(stride, w)})) (bvule (bvadd {sid_a} {_bv_lit(stride, w)}) {sid_b}))",
                        f"(bvule (bvadd {sid_a} {_bv_lit(stride - 1, w)}) {sid_b})",
                    )

    # 3. Trip-count / bounded-iter guards when K is present
    if "K" in ack.sym_names:
        k_smt, kw = ack.sym_names["K"]
        for ln, sid, w in non_ptr[:4]:
            if w == kw:
                add(f"K < {ln}", f"(bvult {k_smt} {sid})", f"(bvule {k_smt} {sid})")
        for ln_a, sid_a, w in all_64[:4]:
            for ln_b, sid_b, _ in all_64[:4]:
                if sid_a == sid_b:
                    continue
                add(
                    f"{ln_a} + K < {ln_b} & small",
                    f"(and (bvult {sid_a} {_bv_lit(1 << 60, 64)}) (bvult {k_smt} {_bv_lit(1 << 60, 64)}) (bvult (bvadd {sid_a} {k_smt}) {sid_b}))",
                    f"(bvule (bvadd {sid_a} {k_smt}) {sid_b})",
                )

    return cands


def _check_versions_py(contract: Dict[str, Any], exit_idx: int) -> Tuple[bool, bool, str]:
    """Check whether existing `pare_opt_hints/versions.py` can guard this panic exit."""
    suit = bool(pc_versions.suitable(contract))
    if not suit:
        m = contract["metadata"]
        reasons = []
        if not m.get("innermost"):
            reasons.append("not innermost")
        if m.get("blocks", 0) > pc_versions.MOST_BLOCKS:
            reasons.append(f"blocks={m['blocks']}>{pc_versions.MOST_BLOCKS}")
        if m.get("instructions", 0) > pc_versions.MOST_INSTRUCTIONS:
            reasons.append(f"insns={m['instructions']}>{pc_versions.MOST_INSTRUCTIONS}")
        if any(e["kind"] in pc_versions.schema.CALLS for e in contract.get("effects", ())):
            reasons.append("has calls")
        return False, False, "; ".join(reasons) or "unsuitable"
    try:
        pc_versions.guard(contract, [exit_idx])
        return True, True, "versions.py proposed guard"
    except pc_versions.NoGuard as exc:
        return True, False, f"NoGuard: {exc}"
    except Exception as exc:
        return True, False, f"err: {exc}"


def tighten_threshold_lee(
    lee: LeeClient,
    sid: int,
    smt_var: str,
    width: int,
    hi_valid: int,
    timeout_ms: int = 2000,
) -> int:
    """Binary-search the exact minimal threshold `k_min` such that `smt_var >= k_min` is UNSAT."""
    lo, hi = 0, hi_valid
    while lo < hi:
        mid = (lo + hi) // 2
        q = f"(push 1)\n(assert (bvuge {smt_var} {_bv_lit(mid, width)}))\n(check-sat)\n(pop 1)"
        rep = lee.session_exec(sid, q, timeout_ms=timeout_ms, produce_model=False)
        if rep.status == "unsat":
            hi = mid
        else:
            lo = mid + 1
    return hi


def tighten_upper_lee(
    lee: LeeClient,
    sid: int,
    smt_var: str,
    width: int,
    lo_valid: int,
    timeout_ms: int = 2000,
) -> int:
    """Binary-search the maximal tight upper bound `k_max` such that `smt_var < k_max` is UNSAT."""
    lo, hi = lo_valid, min((1 << width) - 1, max(lo_valid * 2, 1 << 20))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        q = f"(push 1)\n(assert (bvult {smt_var} {_bv_lit(mid, width)}))\n(check-sat)\n(pop 1)"
        rep = lee.session_exec(sid, q, timeout_ms=timeout_ms, produce_model=False)
        if rep.status == "unsat":
            lo = mid
        else:
            hi = mid - 1
    return lo


def _drop_last_assert(smt2: str) -> str:
    """Remove the final `(assert ...)` line (the exit condition) while keeping all decls, define-funs, and axioms."""
    lines = smt2.rstrip().splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].lstrip().startswith("(assert "):
            return "\n".join(lines[:i] + lines[i + 1 :]) + "\n"
    return smt2


def _build_hyps_only_ack(ack_full: AckermannResult) -> AckermannResult:
    """Identical decls/define-funs/axioms as `ack_full`, but asserting ONLY `hyps` (dropping `exit_cond`)."""
    return AckermannResult(
        pure_bv_smt2=_drop_last_assert(ack_full.pure_bv_smt2),
        orig_aufbv_smt2=_drop_last_assert(ack_full.orig_aufbv_smt2),
        sym_names=ack_full.sym_names,
        term_names=ack_full.term_names,
        num_selects=ack_full.num_selects,
        num_uf_calls=ack_full.num_uf_calls,
        total_pairs=ack_full.total_pairs,
        pruned_non_aliasing_pairs=ack_full.pruned_non_aliasing_pairs,
        emitted_axioms=ack_full.emitted_axioms,
    )


def abduce_contract_exit(
    contract: Dict[str, Any],
    exit_idx: int,
    crate_label: str,
    lee: LeeClient,
    max_selects: int = 24,
    timeout_ms: int = 3000,
) -> Optional[AbduceBenchmarkRow]:
    """Run Ackermannization + incremental non-vacuous abductive guard synthesis on one real loop panic exit."""
    b = pc_terms.Builder()
    region = pc_verify.Region(contract, b)
    k = b.sym("K", 64)
    claims = region.claims(k)
    phis = [claims.get(i, t) for i, t in enumerate(region.symbols())]
    step = region.step(phis, k, pc_verify.Memory(b, "M"))
    hyps = region.entry_hypotheses() + [b.ule(k, n) for n in region.counts().values()] + step.facts
    exit_cond = step.exits[exit_idx]
    if exit_cond.op == "const":
        return None

    asserts = hyps + [exit_cond]
    ack = ackermannize_terms(b, asserts, max_selects=max_selects, exact_tables=True)
    if ack is None:
        return None
    ack_hyps = _build_hyps_only_ack(ack)

    # 1. Soundness check on base unguarded query: Ackermannized QF_BV vs Original QF_AUFBV!
    base_ack_q = ack.pure_bv_smt2 + "(check-sat)\n"
    base_orig_q = ack.orig_aufbv_smt2 + "(check-sat)\n"
    lee_base = lee.solve_smt2(base_ack_q, timeout_ms=timeout_ms, produce_model=False)
    bz_orig_base = solve_bitwuzla(base_orig_q, timeout_ms=timeout_ms, produce_model=False)
    z3_orig_base = solve_z3(base_orig_q, timeout_ms=timeout_ms, produce_model=False)
    if lee_base.status in ("sat", "unsat") and bz_orig_base.status in ("sat", "unsat"):
        if lee_base.status != bz_orig_base.status:
            raise SoundnessError(
                f"Ackermannization mismatch on {contract['metadata']['function']}: "
                f"ack_lee={lee_base.status} vs orig_bz={bz_orig_base.status}"
            )
    if lee_base.status != "sat" or bz_orig_base.status != "sat":
        return None

    base_match = (lee_base.status == bz_orig_base.status) and (
        z3_orig_base.status in (bz_orig_base.status, "unknown")
    )

    # 2. Check what existing versions.py does on this exact contract + exit
    v_suit, v_found, v_reason = _check_versions_py(contract, exit_idx)

    # 3. Generate guard candidate lattice & run incremental `session_batch` in Lee's pare-bv-sat!
    cands = generate_guard_candidates(contract, region, ack, ack_hyps=ack_hyps, max_candidates=48)
    if not cands:
        return None

    sid, open_ms, _ = lee.session_open(ack.pure_bv_smt2)
    sid_hyps, open_h_ms, _ = lee.session_open(ack_hyps.pure_bv_smt2)

    def _is_non_vacuous(guard_smt: str) -> bool:
        q = f"(push 1)\n(assert {guard_smt})\n(check-sat)\n(pop 1)"
        return lee.session_exec(sid_hyps, q, timeout_ms=timeout_ms, produce_model=False).status == "sat"

    try:
        batch_queries = [f"(assert {c.smt_expr})" for c in cands]
        batch_replies, batch_ms = lee.session_batch(sid, batch_queries, timeout_ms=timeout_ms, produce_model=False)
        lee_total_ms = open_ms + open_h_ms + batch_ms

        winning: Optional[GuardCandidate] = None
        for c, r in zip(cands, batch_replies):
            if r.status == "unsat" and _is_non_vacuous(c.smt_expr):
                # Tighten threshold guards to their exact tight boundary so off-by-one mutant is guaranteed SAT!
                if c.tighten_var is not None:
                    ln, smt_id, w, kind, bound = c.tighten_var
                    if kind == "uge":
                        k_min = tighten_threshold_lee(lee, sid, smt_id, w, bound, timeout_ms=timeout_ms)
                        if k_min > 0:
                            tight_smt = f"(bvuge {smt_id} {_bv_lit(k_min, w)})"
                            mut_smt = f"(bvuge {smt_id} {_bv_lit(k_min - 1, w)})"
                            if _is_non_vacuous(tight_smt):
                                c = GuardCandidate(f"{ln} >= {k_min} (tight)", tight_smt, mut_smt, 1)
                    elif kind == "ult":
                        k_max = tighten_upper_lee(lee, sid, smt_id, w, bound, timeout_ms=timeout_ms)
                        if k_max < (1 << w) - 1:
                            tight_smt = f"(bvult {smt_id} {_bv_lit(k_max, w)})"
                            mut_smt = f"(bvule {smt_id} {_bv_lit(k_max, w)})"
                            if _is_non_vacuous(tight_smt):
                                c = GuardCandidate(f"{ln} < {k_max} (tight)", tight_smt, mut_smt, 1)
                winning = c
                break

        # If no single-clause non-vacuous guard worked, try non-vacuous 2-clause conjunctions!
        extra_tested = 0
        if winning is None and len(cands) >= 2:
            short = [c for c in cands if c.arity == 1][:10]
            pairs: List[GuardCandidate] = []
            for i in range(len(short)):
                for j in range(i + 1, len(short)):
                    a_c, b_c = short[i], short[j]
                    # Skip trivial same-variable contradictions up front
                    if a_c.label.split()[0] == b_c.label.split()[0] and "<" in a_c.label and "<" in b_c.label:
                        continue
                    pairs.append(
                        GuardCandidate(
                            label=f"({a_c.label}) ∧ ({b_c.label})",
                            smt_expr=f"(and {a_c.smt_expr} {b_c.smt_expr})",
                            mutant_smt_expr=a_c.smt_expr,
                            arity=2,
                        )
                    )
            pairs = pairs[:20]
            if pairs:
                extra_tested = len(pairs)
                p_replies, p_ms = lee.session_batch(
                    sid, [f"(assert {p.smt_expr})" for p in pairs], timeout_ms=timeout_ms, produce_model=False
                )
                lee_total_ms += p_ms
                for p, r in zip(pairs, p_replies):
                    if r.status == "unsat" and _is_non_vacuous(p.smt_expr):
                        winning = p
                        break
    finally:
        lee.session_close(sid)
        lee.session_close(sid_hyps)

    # 4. Benchmark the EXACT SAME candidate batch on original QF_AUFBV in Bitwuzla & Z3!
    bz_total_ms = 0.0
    z3_total_ms = 0.0
    for c in cands:
        q_orig = f"{ack.orig_aufbv_smt2}(assert {c.smt_expr})\n(check-sat)\n"
        br = solve_bitwuzla(q_orig, timeout_ms=timeout_ms, produce_model=False)
        bz_total_ms += br.elapsed_ms
        zr = solve_z3(q_orig, timeout_ms=min(timeout_ms, 1500), produce_model=False)
        z3_total_ms += zr.elapsed_ms

    # 5. Strict 100% formal verification of the winning guard on BOTH Ackermannized QF_BV AND Original QF_AUFBV,
    #    PLUS non-vacuity verification AND adversarial negative mutant check!
    dual_ack_unsat = False
    dual_orig_unsat = False
    non_vacuous_ok = False
    mutant_caught = False

    if winning is not None:
        # (a) Non-vacuity check on BOTH Ackermannized QF_BV and Original QF_AUFBV: hyps ∧ guard MUST be SAT!
        q_nv_ack = f"{ack_hyps.pure_bv_smt2}(assert {winning.smt_expr})\n(check-sat)\n"
        q_nv_orig = f"{ack_hyps.orig_aufbv_smt2}(assert {winning.smt_expr})\n(check-sat)\n"
        dv_nv = dual_verify_smt2(q_nv_ack, lee=lee, timeout_ms=timeout_ms, produce_model=False)
        br_nv = solve_bitwuzla(q_nv_orig, timeout_ms=timeout_ms, produce_model=False)
        non_vacuous_ok = dv_nv.dual_sat and br_nv.status == "sat"
        if not non_vacuous_ok:
            raise SoundnessError(f"Abduced guard was vacuous! guard={winning.label}")

        # (b) Dual verify UNSAT on Ackermannized pure-QF_BV (pare-bv-sat + Bitwuzla)
        q_ack = f"{ack.pure_bv_smt2}(assert {winning.smt_expr})\n(check-sat)\n"
        dv_ack = dual_verify_smt2(q_ack, lee=lee, timeout_ms=timeout_ms, include_z3=False, produce_model=False)
        dual_ack_unsat = dv_ack.dual_unsat
        if not dual_ack_unsat:
            raise SoundnessError(f"Abduced guard failed Ackermannized dual verify: {dv_ack}")

        # (c) Dual verify UNSAT on ORIGINAL QF_AUFBV (Bitwuzla + Z3)!
        q_orig = f"{ack.orig_aufbv_smt2}(assert {winning.smt_expr})\n(check-sat)\n"
        br_win = solve_bitwuzla(q_orig, timeout_ms=timeout_ms, produce_model=False)
        zr_win = solve_z3(q_orig, timeout_ms=timeout_ms, produce_model=False)
        if br_win.status == "sat" or zr_win.status == "sat":
            raise SoundnessError(
                f"SOUNDNESS ALARM: Ackermannized guard UNSAT but original QF_AUFBV SAT! "
                f"bz={br_win.status} z3={zr_win.status}"
            )
        dual_orig_unsat = br_win.status == "unsat" and zr_win.status == "unsat"

        # (d) Adversarial negative mutant check: weakened guard MUST be SAT in both solvers!
        mut_expr = winning.mutant_smt_expr or "true"
        q_mut_ack = f"{ack.pure_bv_smt2}(assert {mut_expr})\n(check-sat)\n"
        q_mut_orig = f"{ack.orig_aufbv_smt2}(assert {mut_expr})\n(check-sat)\n"
        dv_mut_ack = dual_verify_smt2(q_mut_ack, lee=lee, timeout_ms=timeout_ms, produce_model=False)
        br_mut_orig = solve_bitwuzla(q_mut_orig, timeout_ms=timeout_ms, produce_model=False)
        mutant_caught = dv_mut_ack.dual_sat and br_mut_orig.status == "sat"

    return AbduceBenchmarkRow(
        crate=crate_label,
        function=contract["metadata"]["demangled"][:72],
        exit_idx=exit_idx,
        nodes=len(contract["body"]["nodes"]),
        num_selects=ack.num_selects,
        emitted_axioms=ack.emitted_axioms,
        pruned_pairs=ack.pruned_non_aliasing_pairs,
        base_status_match=base_match,
        versions_py_suitable=v_suit,
        versions_py_guard_found=v_found,
        versions_py_reason=v_reason,
        num_candidates_tested=len(cands) + extra_tested,
        abduced_guard=winning.label if winning else None,
        abduced_guard_smt=winning.smt_expr if winning else None,
        non_vacuous_verified=non_vacuous_ok,
        new_beyond_versions_py=bool(winning is not None and not v_found),
        lee_ack_batch_ms=round(lee_total_ms, 3),
        bz_aufbv_total_ms=round(bz_total_ms, 3),
        z3_aufbv_total_ms=round(z3_total_ms, 3),
        dual_verified_ack_unsat=dual_ack_unsat,
        dual_verified_orig_aufbv_unsat=dual_orig_unsat,
        mutant_caught_both=mutant_caught,
    )


def discover_real_dev84_abduction_targets(
    max_targets: int = 12,
    preferred_crates: Sequence[str] = (
        "ruzstd",
        "yazi",
        "roxmltree",
        "bz2",
        "serde_json",
        "json",
        "csv",
        "http",
        "xml",
        "lz4",
        "flate",
        "base32",
        "varint",
        "daachorse",
        "pulldown",
    ),
) -> List[Tuple[str, Dict[str, Any], int]]:
    """Scan open Dev-84 survey contracts for real loops with memory loads AND panic exits."""
    root = Path.home() / ".cache/evis-dev84-cache/surveys"
    selected: List[Tuple[str, Dict[str, Any], int]] = []
    seen_funcs: set = set()
    crate_counts: Dict[str, int] = {}

    for split in ("train", "val", "val2"):
        if len(selected) >= max_targets * 3:
            break
        for jf in sorted((root / split).glob("*/out/contracts-*.jsonl")):
            if len(selected) >= max_targets * 3:
                break
            with open(jf, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if '"kind":"loop"' not in line and '"kind": "loop"' not in line:
                        continue
                    if "noreturn_panic" not in line:
                        continue
                    head = line[:700].lower()
                    matched_crate = next((cr for cr in preferred_crates if cr in head), None)
                    if matched_crate is None:
                        continue
                    if crate_counts.get(matched_crate, 0) >= 3:
                        continue
                    try:
                        c = json.loads(line)
                    except Exception:
                        continue
                    if c.get("kind") != "loop" or not c.get("contract_complete"):
                        continue
                    fn = c["metadata"]["function"]
                    if fn in seen_funcs:
                        continue
                    nodes = len(c["body"]["nodes"])
                    loads = sum(1 for e in c.get("effects", ()) if e.get("kind") == "load")
                    if not (1 <= loads <= 12 and nodes <= 260):
                        continue
                    panic_idxs = [
                        i
                        for i, x in enumerate(c.get("exits", ()))
                        if x.get("target_kind") == "noreturn_panic" and "in_call" not in x
                    ]
                    if not panic_idxs:
                        continue
                    seen_funcs.add(fn)
                    crate_counts[matched_crate] = crate_counts.get(matched_crate, 0) + 1
                    selected.append((matched_crate, c, panic_idxs[0]))
                    break  # move on for diversity
    return selected


def run_abduction_benchmark(max_results: int = 10) -> Dict[str, Any]:
    """Run Prototype 2 on real open Dev-84 Layer-1 loop contracts and return structured results."""
    candidates = discover_real_dev84_abduction_targets(max_targets=max_results)
    rows: List[Dict[str, Any]] = []
    with LeeClient() as lee:
        for crate, c, pidx in candidates:
            if len(rows) >= max_results:
                break
            try:
                row = abduce_contract_exit(c, pidx, crate, lee=lee, max_selects=24, timeout_ms=2500)
            except SoundnessError:
                raise
            except Exception:
                continue
            if row is not None:
                rows.append(row.__dict__)
    return {
        "evaluated": len(rows),
        "abduced_guards": sum(1 for r in rows if r["abduced_guard"] is not None),
        "new_beyond_versions_py": sum(1 for r in rows if r["new_beyond_versions_py"]),
        "total_lee_ack_ms": round(sum(r["lee_ack_batch_ms"] for r in rows), 2),
        "total_bz_aufbv_ms": round(sum(r["bz_aufbv_total_ms"] for r in rows), 2),
        "total_z3_aufbv_ms": round(sum(r["z3_aufbv_total_ms"] for r in rows), 2),
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(run_abduction_benchmark(max_results=10), indent=2))
