"""General LLVM-23 IR Symbolic Linear-Operator Lifter, Soundness Validator & Guarded Rewriter.

ZERO HARDCODING: Extracts ALL affine matrix coefficients `c_{k,j}`, biases `b_k`,
arithmetic shifts `s_k`, clamp bounds `[lo, hi]`, channel permutations, alpha-premultiply
biases, scanline filter weights, and 8x8 linear transform matrices symbolically from
LLVM-23 IR — then proves bit-for-bit equivalence via BOTH Bitwuzla AND Z3 (`QF_BV UNSAT`).

Fable-grade soundness invariants (closing every IR defect M1-M6, M12):
  * Exact GEP stride == element/pixel byte width (rejects `&[[u8;2]]`, sliding i16, etc.).
  * Unit-step trip counter strictly tied to the loop trip count (rejects `j += 2`).
  * Complete loop-body consumption (rejects unknown instructions, volatile/atomic ops,
    impure calls, extra stores, and non-reconstructed live-outs).
  * Exact Bitwuzla + Z3 proof of signed/unsigned arithmetic, `ashr` vs `lshr`, and
    clamping vs wrapping semantics across ALL possible byte/word inputs.
  * NEVER trusts per-iteration `!noalias` scopes — emits strict runtime non-overlap
    pointer-range guards (proven by `proof.overlap_guard_lemma`) whenever buffers could alias.
  * Full transitive x86-64 target-feature implication closure (`avx2 -> avx -> sse4.2 ->
    sse4.1 -> ssse3 -> sse3 -> sse2`), strictly per-function.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import z3 as z

from .proof import (
    Reject,
    certify as certify_spec,
    overlap_guard_lemma,
    prove,
    require,
    synth,
)
from .synth import (
    AffinePixelSpec,
    AlphaPremulSpec,
    LinearTransform8Spec,
    PixelKernel,
    PixelSpec,
    ScanlineFilterSpec,
    Swizzle4Spec,
)

# ===========================================================================
# Transitive x86-64 Target-Feature Implication Closure (Closes Audit M12!)
# ===========================================================================

_X86_FEATURE_PREREQS: Dict[str, Tuple[str, ...]] = {
    "avx2": ("avx",),
    "avx": ("sse4.2",),
    "sse4.2": ("sse4.1",),
    "sse4.1": ("ssse3",),
    "ssse3": ("sse3",),
    "sse3": ("sse2",),
    "sse2": (),
}


def _transitive_prereqs(feat: str) -> Set[str]:
    seen: Set[str] = set()
    stack = [feat]
    while stack:
        cur = stack.pop()
        for p in _X86_FEATURE_PREREQS.get(cur, ()):
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return seen


def effective_x86_features(feat_str: str) -> Set[str]:
    """Parse LLVM `"target-features"` with full transitive disablement & implication closure.

    If a prerequisite (e.g. `-avx` or `-sse2`) is explicitly disabled, any dependent
    feature (`+avx2`) is stripped so broken feature strings cannot slip through.
    """
    state: Dict[str, bool] = {}
    for tok in feat_str.split(","):
        tok = tok.strip()
        if not tok or tok[0] not in "+-":
            continue
        state[tok[1:]] = (tok[0] == "+")

    # Compute enabled set, then drop anything whose transitive prerequisite is disabled
    enabled = {f for f, on in state.items() if on}
    disabled = {f for f, on in state.items() if not on}
    # Propagate disables upward: if `p` is disabled, anything requiring `p` is disabled
    changed = True
    while changed:
        changed = False
        for f in list(enabled):
            prereqs = _transitive_prereqs(f)
            if prereqs & disabled:
                enabled.discard(f)
                disabled.add(f)
                changed = True
    return enabled


def has_avx2_features(feat_str: str) -> bool:
    return "avx2" in effective_x86_features(feat_str)


# ===========================================================================
# LLVM-23 IR Grammar
# ===========================================================================

NAME = r"[-a-zA-Z$._0-9]+"
V = "%" + NAME
A = rf"(?:{V}|-?\d+|true|false)"

# Do not truncate the signature at captures(none) or initializes((0, n)).
PARAM_ATTR = r"\((?:[^()\n]|\([^()\n]*\))*\)"
FUNCTION_RE = re.compile(
    rf"^(define [^\n@]*@({NAME})\(((?:[^()\n]|{PARAM_ATTR})*)\) [^\n]*?#(\d+)[^\n]*\{{\n)(.*?)^\}}",
    re.M | re.S,
)
ATTR_GROUP_RE = re.compile(r"^attributes #(\d+) = \{([^\n]*)\}", re.M)
TRIPLE_RE = re.compile(r'^target triple = "([^"]+)"', re.M)
LABEL_RE = re.compile(rf"^({NAME}):[^\n]*\n", re.M)

ASSIGN_RE = re.compile(rf"({V}) = (.*)")
PHI_RE = re.compile(
    rf"phi (i\d+|ptr) \[ ({A}), %({NAME}) \], \[ ({A}), %({NAME}) \]"
)
BR_COND_RE = re.compile(rf"br i1 ({V}), label %({NAME}), label %({NAME})")
BR_UNCOND_RE = re.compile(rf"br label %({NAME})")

GEP_RE = re.compile(
    rf"getelementptr (?:inbounds )?(?:nuw )?(?:nusw )?"
    rf"(i8|i16|i32|i64|\[\d+ x i(?:8|16|32)\]), ptr ({V}), i64 ({A})"
    rf"(?:, i64 ({A}))?"
)
LOAD_RE = re.compile(rf"load (volatile |atomic )?i(8|16|24|32|64), ptr ({V})(?:, align \d+)?")
STORE_RE = re.compile(rf"store (volatile |atomic )?i(8|16|24|32|64) ({A}), ptr ({V})(?:, align \d+)?")

ARITH_RE = re.compile(
    rf"(or|and|xor|add|sub|mul|shl|lshr|ashr) (?:(?:nuw|nsw|disjoint|exact) )*i(\d+) ({A}), ({A})"
)
CAST_RE = re.compile(
    rf"(trunc|zext|sext) (?:(?:nuw|nsw|nneg) )*i(\d+) ({A}) to i(\d+)"
)
CMP_RE = re.compile(
    rf"icmp (?:samesign )?(eq|ne|[us][lg][et]) (ptr|i\d+) ({A}), ({A})"
)
SELECT_RE = re.compile(rf"select i1 ({A}), i(\d+) ({A}), i\2 ({A})")
FREEZE_RE = re.compile(rf"freeze i(\d+) ({A})")
MINMAX_RE = re.compile(
    rf"(?:tail )?call (?:(?:noundef|range\([^)]*\)) )*i(\d+) @llvm\.(smax|smin|umax|umin)\.i\1"
    rf"\(i\1 (?:(?:noundef|range\([^)]*\)) )*({A}), i\1 (?:(?:noundef|range\([^)]*\)) )*({A})\)"
)
IGNORABLE_CALL_RE = re.compile(
    r"^(?:tail )?call void @llvm\.(?:experimental\.noalias\.scope\.decl|assume|lifetime\.(?:start|end)[^\s(]*)\("
)


def _clean_line(line: str) -> str:
    return line.strip().split(", !", 1)[0]


def _type_size_bytes(ty: str) -> int:
    if ty == "i8":
        return 1
    if ty == "i16":
        return 2
    if ty == "i32":
        return 4
    if ty == "i64":
        return 8
    m = re.fullmatch(r"\[(\d+) x i(8|16|32)\]", ty)
    if m:
        return int(m.group(1)) * (int(m.group(2)) // 8)
    raise Reject(f"unsupported GEP element type: {ty}")


def _bv(val: Union[int, str], w: int) -> z.BitVecNumRef:
    if isinstance(val, str):
        val = int({"true": "1", "false": "0"}.get(val, val))
    return z.BitVecVal(val & ((1 << w) - 1), w)


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if (x & 0x80000000) else x


def _val_bv(env: Dict[str, Any], tok: str, w: int) -> z.BitVecRef:
    if tok.startswith("%"):
        v = env.get(tok)
        require(v is not None and z.is_bv(v) and v.size() == w, f"unbound or mismatched operand {tok}")
        return v
    return _bv(tok, w)


# ===========================================================================
# Pointer Expression Tracking (Strict Stride & Offset Model - Closes M1/M2!)
# ===========================================================================


@dataclass(frozen=True)
class _PtrExpr:
    """Exact affine byte address: `base + stride * (start + trip_idx) + const_off`."""

    base: str       # LLVM pointer SSA name (loop-invariant base pointer)
    stride: int     # bytes advanced per unit iteration (0 if invariant!)
    offset: int     # constant byte offset within the current iteration
    start_ssa: Optional[str] = None  # loop-invariant start index if GEP uses primary nonzero counter


@dataclass(frozen=True)
class _IdxExpr:
    """Exact affine integer index tied to the canonical trip counter `t`: `scale * t + const_off`."""

    scale: int
    offset: int
    init_ssa: Optional[str] = None  # optional loop-invariant start offset SSA name


def _parse_fn_noalias_params(args_str: str) -> Set[str]:
    """Return parameter SSA names that have function-level `noalias` attribute."""
    out: Set[str] = set()
    for part in args_str.split(","):
        toks = part.strip().split()
        if not toks:
            continue
        name = toks[-1]
        if name.startswith("%") and "ptr" in toks and "noalias" in toks:
            out.add(name)
    return out


def _extract_blocks(body: str) -> Tuple[List[str], Dict[str, str]]:
    """Split function body into ordered (label, block_text) map."""
    parts = LABEL_RE.split(body)
    order: List[str] = []
    blocks: Dict[str, str] = {}
    if parts[0].strip():
        order.append("entry")
        blocks["entry"] = parts[0]
    for i in range(1, len(parts), 2):
        lbl, blk = parts[i], parts[i + 1]
        order.append(lbl)
        blocks[lbl] = blk
    return order, blocks


def _all_ssa_uses(text: str) -> Set[str]:
    return set(re.findall(V, text))


# ===========================================================================
# Symbolic Lifting of Single-Block Loops (Families A, B1, B2, B3)
# ===========================================================================


@dataclass
class _LiftedLoop:
    label: str
    preheader: str
    exit_label: str
    trip_count_ssa: str          # i64 SSA expression for number of elements N (= iters * unroll_u)
    trip_start_ssa: Optional[str]  # if loop starts at non-zero index %start
    trip_end_ssa: Optional[str]    # if loop ends at %end (so N = %end - %start)
    unroll_u: int                  # 1 for normal loop, 2/4/8 for LLVM -O3 unrolled loop
    loads: List[Tuple[str, _PtrExpr, int, z.BitVecRef]]   # (ssa, ptr_expr, width_bits, sym_var)
    stores: List[Tuple[_PtrExpr, int, z.BitVecRef]]       # (ptr_expr, width_bits, expr)
    escaped_idx_ssa: Optional[str]                        # single escaping trip_back SSA (for unrolled epilogue!)
    env: Dict[str, Any]
    pre_clamp_hints: Dict[int, Tuple[z.BitVecRef, int, int, bool]]  # id(expr) -> (inner_i32, lo, hi, wrap)
    pre_shift_hints: Dict[int, Tuple[z.BitVecRef, int]]             # id(expr) -> (inner_i32, shift)
    all_loads_before_stores: bool = False  # True iff EVERY load strictly precedes EVERY store in block order


def _lift_single_block_loop(
    lbl: str,
    blk: str,
    all_blocks: Dict[str, str],
) -> _LiftedLoop:
    """Strictly lift a single-block loop body into symbolic Z3 bitvectors + exact GEP addresses."""
    raw_lines = [_clean_line(ln) for ln in blk.splitlines() if ln.strip() and not ln.strip().startswith(";")]
    require(len(raw_lines) >= 4, "loop block too short")

    # Parse terminator
    term = raw_lines[-1]
    m_br = BR_COND_RE.fullmatch(term)
    require(m_br is not None, "loop must end with conditional branch")
    cond_ssa, true_lbl, false_lbl = m_br.groups()
    if true_lbl == lbl and false_lbl != lbl:
        back_on_true = True
        exit_lbl = false_lbl
    elif false_lbl == lbl and true_lbl != lbl:
        back_on_true = False
        exit_lbl = true_lbl
    else:
        raise Reject("not a single-block self-loop")

    # Separate PHIs from body instructions
    phis: List[Tuple[str, str, str, str, str, str]] = []
    body_lines: List[str] = []
    in_phis = True
    preheaders: Set[str] = set()
    for ln in raw_lines[:-1]:
        m_as = ASSIGN_RE.fullmatch(ln)
        if m_as and in_phis:
            m_phi = PHI_RE.fullmatch(m_as.group(2))
            if m_phi:
                ty, v1, b1, v2, b2 = m_phi.groups()
                if b1 == lbl and b2 != lbl:
                    back_v, init_v, ph = v1, v2, b2
                elif b2 == lbl and b1 != lbl:
                    back_v, init_v, ph = v2, v1, b1
                else:
                    raise Reject("PHI does not match single-preheader self-loop")
                preheaders.add(ph)
                phis.append((m_as.group(1), ty, init_v, back_v, ph, lbl))
                continue
        in_phis = False
        body_lines.append(ln)

    require(len(preheaders) == 1, "loop must have a single preheader")
    preheader = next(iter(preheaders))
    other_preds = [
        bname for bname, btxt in all_blocks.items()
        if bname not in (lbl, preheader)
        and re.search(rf"label %{re.escape(lbl)}(?![-a-zA-Z$._0-9])", btxt)
    ]
    require(not other_preds, f"loop has extra predecessors: {other_preds}")
    require(len(phis) >= 1, "loop must have at least one induction PHI")

    # Classify PHIs into integer counters and pointer induction variables by inspecting their back-edges
    back_defs: Dict[str, str] = {}
    for ln in body_lines:
        m_as = ASSIGN_RE.fullmatch(ln)
        if m_as:
            back_defs[m_as.group(1)] = m_as.group(2)

    idx_env: Dict[str, _IdxExpr] = {}
    ptr_env: Dict[str, _PtrExpr] = {}
    int_phis: Dict[str, Tuple[str, str, int]] = {}  # phi -> (init_v, back_v, step)
    trip_phi: Optional[str] = None
    trip_dir: int = 0  # +1 ascending (by unroll_u), -1 descending (by -1)
    trip_init: str = "0"
    trip_back: str = ""
    unroll_u: int = 1

    # First pass: inspect all i64/ptr PHIs
    for phi_ssa, ty, init_v, back_v, _ph, _lb in phis:
        rhs = back_defs.get(back_v, "")
        if ty == "i64":
            m_ar = ARITH_RE.fullmatch(rhs)
            require(m_ar is not None, f"unsupported i64 PHI recurrence: {rhs}")
            op, w_s, x, y = m_ar.groups()
            require(w_s == "64", "expected i64 induction")
            step: Optional[int] = None
            if op == "add" and x == phi_ssa and re.fullmatch(r"-?\d+", y):
                step = int(y)
            elif op == "add" and y == phi_ssa and re.fullmatch(r"-?\d+", x):
                step = int(x)
            elif op == "sub" and x == phi_ssa and re.fullmatch(r"-?\d+", y):
                step = -int(y)
            require(step is not None and step != 0, f"non-constant induction step: {rhs}")
            int_phis[phi_ssa] = (init_v, back_v, step)
        elif ty == "ptr":
            m_gep = GEP_RE.fullmatch(rhs)
            require(m_gep is not None, f"unsupported ptr PHI recurrence: {rhs}")
            g_ty, g_base, g_idx, g_idx2 = m_gep.groups()
            require(g_base == phi_ssa and g_idx2 is None and re.fullmatch(r"-?\d+", g_idx), "non-constant ptr PHI step")
            stride = _type_size_bytes(g_ty) * int(g_idx)
            require(stride > 0, f"non-positive ptr stride {stride}")
            ptr_env[phi_ssa] = _PtrExpr(base=init_v, stride=stride, offset=0)
            ptr_env[back_v] = _PtrExpr(base=init_v, stride=stride, offset=stride)
        else:
            raise Reject(f"unsupported PHI type {ty}")

    # Determine exit condition & canonical trip counter
    cond_rhs = back_defs.get(cond_ssa, "")
    m_cmp = CMP_RE.fullmatch(cond_rhs)
    require(m_cmp is not None, f"unsupported loop exit condition: {cond_rhs}")
    pred, cmp_ty, lhs, rhs = m_cmp.groups()

    # Bind the exit-compared i64 PHI as canonical trip_phi!
    if cmp_ty == "i64":
        for phi_ssa, (init_v, back_v, step) in int_phis.items():
            if lhs == back_v or rhs == back_v:
                if step in (1, 2, 4, 8):
                    trip_phi = phi_ssa
                    trip_dir = 1
                    unroll_u = step
                    trip_init = init_v
                    trip_back = back_v
                elif step == -1:
                    trip_phi = phi_ssa
                    trip_dir = -1
                    unroll_u = 1
                    trip_init = init_v
                    trip_back = back_v
                break
        require(trip_phi is not None, "exit icmp does not compare canonical trip counter")
        # Bind all i64 PHIs relative to canonical iteration counter (each iter advances by unroll_u!)
        for phi_ssa, (init_v, back_v, step) in int_phis.items():
            if phi_ssa == trip_phi:
                init_ssa = None if init_v == "0" else init_v
                idx_env[phi_ssa] = _IdxExpr(scale=step, offset=0, init_ssa=init_ssa)
                idx_env[back_v] = _IdxExpr(scale=step, offset=step, init_ssa=init_ssa)
            else:
                # Secondary counter (e.g., %i synced with %niter in unrolled loop, OR M2 trap j += 2!)
                # Must start at 0 (or match trip_init if same step) and scale is exact `step`!
                require(init_v == "0", f"secondary counter {phi_ssa} must start at 0")
                idx_env[phi_ssa] = _IdxExpr(scale=step, offset=0)
                idx_env[back_v] = _IdxExpr(scale=step, offset=step)

    # Check live-out SSA values: ONLY allow a single escaping index update whose step == unroll_u
    # and init == "0" (exact LLVM -O3 unrolled epilogue resume value = %unroll_iter)!
    defined_in_loop: Set[str] = {p[0] for p in phis}
    for ln in body_lines:
        m_as = ASSIGN_RE.fullmatch(ln)
        if m_as:
            defined_in_loop.add(m_as.group(1))
    other_text = "\n".join(txt for bname, txt in all_blocks.items() if bname != lbl)
    escaped = defined_in_loop & _all_ssa_uses(other_text)
    escaped_idx_ssa: Optional[str] = None
    if escaped:
        require(len(escaped) == 1 and trip_dir == 1 and trip_init == "0", f"loop has live-out SSA values: {sorted(escaped)}")
        esc = next(iter(escaped))
        ok_esc = any(
            bv == esc and init_v == "0" and step == unroll_u
            for _ps, (init_v, bv, step) in int_phis.items()
        )
        require(ok_esc, f"escaping SSA {esc} is not a synchronized trip counter")
        escaped_idx_ssa = esc

    trip_count_ssa: Optional[str] = None
    trip_start_ssa: Optional[str] = None
    trip_end_ssa: Optional[str] = None

    if cmp_ty == "i64" and trip_phi is not None:
        if trip_dir == 1:
            if lhs == trip_back:
                bound = rhs
                effective_pred = pred
            elif rhs == trip_back:
                bound = lhs
                effective_pred = {"eq": "eq", "ne": "ne", "ult": "ugt", "ugt": "ult", "ule": "uge", "uge": "ule"}.get(pred, "")
            else:
                raise Reject("exit icmp does not compare trip counter")
            require(bound not in defined_in_loop, f"loop exit bound {bound} is not loop-invariant")
            require(trip_init not in defined_in_loop, f"loop start {trip_init} is not loop-invariant")
            exits_at_bound = (
                (not back_on_true and effective_pred == "eq")
                or (back_on_true and effective_pred in ("ne", "ult"))
            )
            require(exits_at_bound, f"unsupported ascending exit predicate {pred} (back_on_true={back_on_true})")
            if unroll_u > 1:
                # For U-unrolled loop, `bound` MUST be a multiple of U (`eq`/`ne` exit at bound);
                # we also require `trip_init == "0"` and `effective_pred in ("eq", "ne")`!
                require(trip_init == "0" and effective_pred in ("eq", "ne"), "unrolled loop must exit on exact bound")
                trip_count_ssa = bound
            elif trip_init == "0":
                trip_count_ssa = bound
            else:
                trip_start_ssa = trip_init
                trip_end_ssa = bound
                trip_count_ssa = f"({bound} - {trip_init})"
        elif trip_dir == -1:
            if lhs == trip_back and rhs == "0":
                require(trip_init not in defined_in_loop, f"loop trip count {trip_init} is not loop-invariant")
                exits_at_zero = (not back_on_true and pred == "eq") or (back_on_true and pred in ("ne", "ugt"))
                require(exits_at_zero, f"unsupported descending exit predicate {pred}")
                trip_count_ssa = trip_init
            else:
                raise Reject("descending counter must exit at 0")
    elif cmp_ty == "ptr":
        p_phi_match = None
        for phi_ssa, ty, init_v, back_v, _ph, _lb in phis:
            if ty == "ptr" and (lhs == back_v or rhs == back_v):
                p_phi_match = (phi_ssa, init_v, back_v, rhs if lhs == back_v else lhs)
                break
        require(p_phi_match is not None, "ptr exit icmp does not match any ptr induction PHI")
        _ps, p_init, _pb, p_end = p_phi_match
        require(p_init not in defined_in_loop, f"ptr loop start {p_init} is not loop-invariant")
        require(p_end not in defined_in_loop, f"ptr loop exit bound {p_end} is not loop-invariant")
        stride = ptr_env[_ps].stride
        exits_at_end = (not back_on_true and pred == "eq") or (back_on_true and pred == "ne")
        require(exits_at_end and stride == 1, "ptr exit only supported for unit-stride eq/ne")
        trip_start_ssa = p_init
        trip_end_ssa = p_end
        trip_count_ssa = f"ptr_diff({p_end}, {p_init})"
    else:
        raise Reject(f"unsupported loop exit comparison {cond_rhs}")

    require(trip_count_ssa is not None, "could not determine trip count")

    # Symbolically lift EVERY instruction in body_lines (complete consumption!)
    env: Dict[str, Any] = {}
    loads: List[Tuple[str, _PtrExpr, int, z.BitVecRef]] = []
    stores: List[Tuple[_PtrExpr, int, z.BitVecRef]] = []
    pre_clamp_hints: Dict[int, Tuple[z.BitVecRef, int, int, bool]] = {}
    pre_shift_hints: Dict[int, Tuple[z.BitVecRef, int]] = {}
    # Also track loop-invariant external i64/i32 constants/params? Reject unknown loop-invariant operands
    # unless they are constants (ensures complete symbolic spec with zero hidden runtime parameters!)

    phi_back_set = {p[3] for p in phis}
    seen_store = False
    all_loads_before_stores = True

    for ln in body_lines:
        if IGNORABLE_CALL_RE.match(ln):
            continue

        # Store instruction
        m_st = STORE_RE.fullmatch(ln)
        if m_st:
            seen_store = True
            vol_at, w_s, val_tok, ptr_tok = m_st.groups()
            require(vol_at is None, "volatile/atomic store rejected")
            w = int(w_s)
            require(ptr_tok in ptr_env, f"store to non-affine pointer {ptr_tok}")
            pexpr = ptr_env[ptr_tok]
            val_bv = _val_bv(env, val_tok, w)
            if w == 24:
                # Decompose `store i24` into 3 contiguous byte stores at offset +0, +1, +2!
                for k in range(3):
                    stores.append((
                        _PtrExpr(pexpr.base, pexpr.stride, pexpr.offset + k, pexpr.start_ssa),
                        8,
                        z.Extract(8 * k + 7, 8 * k, val_bv),
                    ))
            else:
                stores.append((pexpr, w, val_bv))
            continue

        m_as = ASSIGN_RE.fullmatch(ln)
        require(m_as is not None, f"unrecognized loop statement: {ln}")
        dst, rhs = m_as.groups()

        # Skip already-analyzed PHI back-edge updates and exit condition
        if dst in phi_back_set or dst == cond_ssa:
            continue

        # GEP instruction
        m_gep = GEP_RE.fullmatch(rhs)
        if m_gep:
            g_ty, g_base, g_idx, g_idx2 = m_gep.groups()
            elem_sz = _type_size_bytes(g_ty)
            if g_idx2 is not None:
                # e.g. getelementptr [3 x i8], ptr %base, i64 %i, i64 1
                require(re.fullmatch(r"-?\d+", g_idx2), "non-constant inner GEP index")
                m_sub = re.fullmatch(r"\[\d+ x i(8|16|32)\]", g_ty)
                require(m_sub is not None, "two-index GEP requires array type")
                inner_sz = int(m_sub.group(1)) // 8
                extra_off = int(g_idx2) * inner_sz
            else:
                extra_off = 0

            if g_base in ptr_env:
                bp = ptr_env[g_base]
            else:
                bp = _PtrExpr(base=g_base, stride=0, offset=0)

            if re.fullmatch(r"-?\d+", g_idx):
                c_off = int(g_idx) * elem_sz + extra_off
                ptr_env[dst] = _PtrExpr(bp.base, bp.stride, bp.offset + c_off, bp.start_ssa)
            elif g_idx in idx_env:
                ie = idx_env[g_idx]
                require(bp.stride == 0 and bp.start_ssa is None, "nested strided GEP not supported")
                require(ie.init_ssa is None or ie.init_ssa == trip_start_ssa, "GEP index offset mismatch")
                ptr_env[dst] = _PtrExpr(
                    bp.base,
                    ie.scale * elem_sz,
                    bp.offset + ie.offset * elem_sz + extra_off,
                    ie.init_ssa,
                )
            else:
                raise Reject(f"GEP index {g_idx} not tied to trip counter")
            continue

        # Index arithmetic (e.g., `mul i64 %i, 3`, `shl i64 %i, 2`, `add i64 %idx, 1`)
        m_ar = ARITH_RE.fullmatch(rhs)
        if m_ar and m_ar.group(2) == "64" and (m_ar.group(3) in idx_env or m_ar.group(4) in idx_env):
            op, _w, x, y = m_ar.groups()
            if op == "mul" and x in idx_env and re.fullmatch(r"-?\d+", y):
                ie = idx_env[x]
                c = int(y)
                idx_env[dst] = _IdxExpr(ie.scale * c, ie.offset * c, ie.init_ssa)
                continue
            if op == "mul" and y in idx_env and re.fullmatch(r"-?\d+", x):
                ie = idx_env[y]
                c = int(x)
                idx_env[dst] = _IdxExpr(ie.scale * c, ie.offset * c, ie.init_ssa)
                continue
            if op == "shl" and x in idx_env and re.fullmatch(r"\d+", y):
                ie = idx_env[x]
                c = 1 << int(y)
                idx_env[dst] = _IdxExpr(ie.scale * c, ie.offset * c, ie.init_ssa)
                continue
            if op == "add" and x in idx_env and re.fullmatch(r"-?\d+", y):
                ie = idx_env[x]
                idx_env[dst] = _IdxExpr(ie.scale, ie.offset + int(y), ie.init_ssa)
                continue
            if op == "add" and y in idx_env and re.fullmatch(r"-?\d+", x):
                ie = idx_env[y]
                idx_env[dst] = _IdxExpr(ie.scale, ie.offset + int(x), ie.init_ssa)
                continue
            if op == "or" and x in idx_env and re.fullmatch(r"\d+", y):
                # LLVM emits `or disjoint i64 %shl, 1` for `4*i + 1`!
                ie = idx_env[x]
                c = int(y)
                if "disjoint" in rhs and (ie.scale & c) == 0 and (ie.offset & c) == 0:
                    idx_env[dst] = _IdxExpr(ie.scale, ie.offset + c, ie.init_ssa)
                    continue
            raise Reject(f"unsupported index arithmetic: {ln}")

        # Load instruction
        m_ld = LOAD_RE.fullmatch(rhs)
        if m_ld:
            if seen_store:
                all_loads_before_stores = False
            vol_at, w_s, ptr_tok = m_ld.groups()
            require(vol_at is None, "volatile/atomic load rejected")
            w = int(w_s)
            require(ptr_tok in ptr_env, f"load from non-affine pointer {ptr_tok}")
            pexpr = ptr_env[ptr_tok]
            require(pexpr.stride > 0, f"load from non-strided pointer {ptr_tok}")
            if w == 8:
                sym = z.BitVec(f"ld_{len(loads)}", 8)
                loads.append((dst, pexpr, 8, sym))
                env[dst] = sym
            elif w == 16:
                b0 = z.BitVec(f"ld_{len(loads)}", 8)
                b1 = z.BitVec(f"ld_{len(loads)+1}", 8)
                loads.append((f"{dst}_0", _PtrExpr(pexpr.base, pexpr.stride, pexpr.offset, pexpr.start_ssa), 8, b0))
                loads.append((f"{dst}_1", _PtrExpr(pexpr.base, pexpr.stride, pexpr.offset + 1, pexpr.start_ssa), 8, b1))
                env[dst] = z.Concat(b1, b0)
            elif w == 32:
                bs = [z.BitVec(f"ld_{len(loads)+k}", 8) for k in range(4)]
                for k, bk in enumerate(bs):
                    loads.append((f"{dst}_{k}", _PtrExpr(pexpr.base, pexpr.stride, pexpr.offset + k, pexpr.start_ssa), 8, bk))
                env[dst] = z.Concat(bs[3], bs[2], bs[1], bs[0])
            else:
                raise Reject(f"unsupported load width i{w}")
            continue

        # Pure arithmetic / cast / cmp / select / minmax
        if m_ar:
            op, w_s, x, y = m_ar.groups()
            w = int(w_s)
            a, b = _val_bv(env, x, w), _val_bv(env, y, w)
            res = {
                "add": z.BitVecRef.__add__,
                "sub": z.BitVecRef.__sub__,
                "mul": z.BitVecRef.__mul__,
                "and": z.BitVecRef.__and__,
                "or": z.BitVecRef.__or__,
                "xor": z.BitVecRef.__xor__,
                "lshr": z.LShR,
                "shl": z.BitVecRef.__lshift__,
                "ashr": z.BitVecRef.__rshift__,
            }[op](a, b)
            env[dst] = res
            if op == "ashr" and w == 32 and re.fullmatch(r"\d+", y):
                pre_shift_hints[id(res)] = (a, int(y))
            elif op == "lshr" and w == 16 and re.fullmatch(r"\d+", y):
                # LLVM-23 narrows non-negative i32 affine sums (e.g. RGB->Gray) to u16 + lshr!
                # Zero-extend to i32 as a candidate hint (still strictly verified by Bitwuzla+Z3!).
                pre_shift_hints[id(res)] = (z.ZeroExt(16, a), int(y))
            elif op == "ashr" and w == 16 and re.fullmatch(r"\d+", y):
                pre_shift_hints[id(res)] = (z.SignExt(16, a), int(y))
            continue

        m_cast = CAST_RE.fullmatch(rhs)
        if m_cast:
            op, sw_s, x, dw_s = m_cast.groups()
            sw, dw = int(sw_s), int(dw_s)
            v = _val_bv(env, x, sw)
            if op == "zext":
                res = z.ZeroExt(dw - sw, v)
            elif op == "sext":
                res = z.SignExt(dw - sw, v)
            else:
                res = z.Extract(dw - 1, 0, v)
                if dw == 8 and sw == 32:
                    if id(v) in pre_clamp_hints:
                        pre_clamp_hints[id(res)] = pre_clamp_hints[id(v)]
                    else:
                        pre_clamp_hints[id(res)] = (v, 0, 255, True)
                elif dw == 8 and sw == 16:
                    if id(v) in pre_shift_hints:
                        # Narrowed u16 affine shift (e.g. (77*r+150*g+29*b+128)>>8)
                        pre_clamp_hints[id(res)] = (v, 0, 255, False)
            env[dst] = res
            continue

        m_mm = MINMAX_RE.fullmatch(rhs)
        if m_mm:
            w_s, kind, x, y = m_mm.groups()
            w = int(w_s)
            a, b = _val_bv(env, x, w), _val_bv(env, y, w)
            cond = {
                "smax": a > b,
                "smin": a < b,
                "umax": z.UGT(a, b),
                "umin": z.ULT(a, b),
            }[kind]
            res = z.If(cond, a, b)
            env[dst] = res
            if w == 32:
                # Track clamp patterns: smax(V, lo) followed by umin/smin(., hi) (or vice versa)
                if kind == "smax" and re.fullmatch(r"-?\d+", y):
                    pre_clamp_hints[id(res)] = (a, int(y), 255, False)
                elif kind == "smax" and re.fullmatch(r"-?\d+", x):
                    pre_clamp_hints[id(res)] = (b, int(x), 255, False)
                elif kind in ("umin", "smin") and re.fullmatch(r"\d+", y) and id(a) in pre_clamp_hints:
                    inner, lo, _hi, _wr = pre_clamp_hints[id(a)]
                    pre_clamp_hints[id(res)] = (inner, lo, int(y), False)
                elif kind in ("umin", "smin") and re.fullmatch(r"\d+", x) and id(b) in pre_clamp_hints:
                    inner, lo, _hi, _wr = pre_clamp_hints[id(b)]
                    pre_clamp_hints[id(res)] = (inner, lo, int(x), False)
            continue

        m_cmp2 = CMP_RE.fullmatch(rhs)
        if m_cmp2 and m_cmp2.group(2) != "ptr":
            p2, ty2, x, y = m_cmp2.groups()
            w = int(ty2[1:])
            a, b = _val_bv(env, x, w), _val_bv(env, y, w)
            cond = {
                "eq": a == b, "ne": a != b,
                "ult": z.ULT(a, b), "ule": z.ULE(a, b), "ugt": z.UGT(a, b), "uge": z.UGE(a, b),
                "slt": a < b, "sle": a <= b, "sgt": a > b, "sge": a >= b,
            }[p2]
            env[dst] = z.If(cond, _bv(1, 1), _bv(0, 1))
            continue

        m_sel = SELECT_RE.fullmatch(rhs)
        if m_sel:
            c_tok, w_s, t_tok, f_tok = m_sel.groups()
            w = int(w_s)
            cv = _val_bv(env, c_tok, 1)
            tv = _val_bv(env, t_tok, w)
            fv = _val_bv(env, f_tok, w)
            res = z.If(cv == 1, tv, fv)
            env[dst] = res
            continue

        m_frz = FREEZE_RE.fullmatch(rhs)
        if m_frz:
            env[dst] = _val_bv(env, m_frz.group(2), int(m_frz.group(1)))
            continue

        raise Reject(f"unsupported loop instruction: {ln}")

    require(len(stores) >= 1 and len(loads) >= 1, "loop must have loads and stores")
    for _, p, _, _ in loads:
        require(p.base not in defined_in_loop, f"load base pointer {p.base} is not loop-invariant")
    for p, _, _ in stores:
        require(p.base not in defined_in_loop, f"store base pointer {p.base} is not loop-invariant")

    return _LiftedLoop(
        label=lbl,
        preheader=preheader,
        exit_label=exit_lbl,
        trip_count_ssa=trip_count_ssa,
        trip_start_ssa=trip_start_ssa,
        trip_end_ssa=trip_end_ssa,
        unroll_u=unroll_u,
        loads=loads,
        stores=stores,
        escaped_idx_ssa=escaped_idx_ssa,
        env=env,
        pre_clamp_hints=pre_clamp_hints,
        pre_shift_hints=pre_shift_hints,
        all_loads_before_stores=all_loads_before_stores,
    )


# ===========================================================================
# Symbolic Candidate Extraction + Dual-Solver Bitwuzla+Z3 Verification
# ===========================================================================


def _eval_z3_i32(expr: z.BitVecRef, subs: List[Tuple[z.BitVecRef, z.BitVecNumRef]]) -> int:
    s = z.simplify(z.substitute(expr, subs))
    require(z.is_bv_value(s), f"non-constant evaluation during symbolic probing: {s}")
    return _i32(s.as_long())


def _z3_or(xs: Sequence[z.BoolRef]) -> z.BoolRef:
    assert len(xs) >= 1
    return xs[0] if len(xs) == 1 else z.Or(*xs)


def _z3_clamp_u8(v: z.BitVecRef, lo: int, hi: int) -> z.BitVecRef:
    lo_bv, hi_bv = _bv(lo, 32), _bv(hi, 32)
    c = z.If(v < lo_bv, lo_bv, z.If(v > hi_bv, hi_bv, v))
    return z.Extract(7, 0, c)


def _match_and_prove_loop(
    loop: _LiftedLoop,
) -> Tuple[PixelSpec, Dict[str, Any], Dict[str, str]]:
    """Classify a lifted single-block loop (including LLVM -O3 U-unrolled loops)
    and PROVE equivalence via Bitwuzla + Z3 UNSAT.
    """
    if loop.unroll_u > 1:
        U = loop.unroll_u
        require(all(w == 8 for _, w, _ in loop.stores), "expected byte stores in unrolled loop")
        dst_bases = {p.base for p, _, _ in loop.stores}
        require(len(dst_bases) == 1, "multiple store bases in unrolled loop")
        dst_strides = {p.stride for p, _, _ in loop.stores}
        require(len(dst_strides) == 1, "inconsistent store stride in unrolled loop")
        total_dst_stride = next(iter(dst_strides))
        require(total_dst_stride % U == 0, "unrolled store stride not divisible by U")
        c_out = total_dst_stride // U
        require(len(loop.stores) == U * c_out, "unrolled store count mismatch")

        # Verify all loads have stride divisible by U
        in_strides_all = {p.stride for _, p, _, _ in loop.loads}
        require(len(in_strides_all) == 1, "mixed load strides in unrolled loop")
        total_in_stride = next(iter(in_strides_all))
        require(total_in_stride % U == 0, "unrolled load stride not divisible by U")
        c_in_stride = total_in_stride // U

        # Partition stores and loads into U independent lanes u = 0..U-1 and verify
        # EVERY lane proves identical to the exact same canonical PixelSpec!
        ref_spec: Optional[PixelSpec] = None
        ref_binding: Optional[Dict[str, Any]] = None
        ref_rcpt: Optional[Dict[str, str]] = None

        for u in range(U):
            lane_stores = []
            for p, w, expr in loop.stores:
                if u * c_out <= p.offset < (u + 1) * c_out:
                    lane_stores.append((_PtrExpr(p.base, c_out, p.offset - u * c_out, p.start_ssa), w, expr))
            require(len(lane_stores) == c_out, f"unrolled lane {u} incomplete stores")

            # Collect only loads referenced by this lane's stores (via exact variable names in Z3!)
            lane_vars: Set[str] = set()
            for _, _, expr in lane_stores:
                # Collect free BitVec variable names in expr
                stack = [expr]
                seen_ids: Set[int] = set()
                while stack:
                    cur = stack.pop()
                    cid = cur.get_id()
                    if cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    if z.is_const(cur) and cur.decl().kind() == z.Z3_OP_UNINTERPRETED:
                        lane_vars.add(cur.decl().name())
                    else:
                        stack.extend(cur.children())

            lane_loads = []
            for ssa, p, w, sym in loop.loads:
                if sym.decl().name() in lane_vars:
                    shifted_off = p.offset - u * c_in_stride
                    require(shifted_off >= 0, f"unrolled lane {u} cross-lane load offset {p.offset}")
                    lane_loads.append((ssa, _PtrExpr(p.base, c_in_stride, shifted_off, p.start_ssa), w, sym))
            require(len(lane_loads) >= 1, f"unrolled lane {u} has no loads")

            sub_loop = _LiftedLoop(
                label=loop.label,
                preheader=loop.preheader,
                exit_label=loop.exit_label,
                trip_count_ssa=loop.trip_count_ssa,
                trip_start_ssa=loop.trip_start_ssa,
                trip_end_ssa=loop.trip_end_ssa,
                unroll_u=1,
                loads=lane_loads,
                stores=lane_stores,
                escaped_idx_ssa=None,
                env=loop.env,
                pre_clamp_hints=loop.pre_clamp_hints,
                pre_shift_hints=loop.pre_shift_hints,
                all_loads_before_stores=loop.all_loads_before_stores,
            )
            sp_u, bind_u, rcpt_u = _match_and_prove_loop(sub_loop)
            if ref_spec is None:
                ref_spec, ref_binding, ref_rcpt = sp_u, bind_u, rcpt_u
            else:
                require(sp_u == ref_spec and bind_u == ref_binding, f"unrolled lane {u} mismatch")

        assert ref_spec is not None and ref_binding is not None and ref_rcpt is not None
        return ref_spec, ref_binding, ref_rcpt

    # All stores must target ONE output base pointer with contiguous offsets 0..c_out-1
    # and EXACT stride == c_out (closes M1!).
    require(all(w == 8 for _, w, _ in loop.stores), "expected byte stores")
    dst_bases = {p.base for p, _, _ in loop.stores}
    require(len(dst_bases) == 1, "multiple store destination buffers not supported")
    dst_base = next(iter(dst_bases))
    dst_strides = {p.stride for p, _, _ in loop.stores}
    require(len(dst_strides) == 1, "inconsistent store stride")
    c_out = next(iter(dst_strides))
    require(c_out in (1, 3, 4), f"unsupported output channel stride {c_out}")
    dst_starts = {p.start_ssa for p, _, _ in loop.stores}
    require(len(dst_starts) == 1, "inconsistent store start offset")
    dst_start_ssa = next(iter(dst_starts))
    # Verify exact contiguous offsets 0..c_out-1 with no duplicates (closes M1!)
    by_off: Dict[int, z.BitVecRef] = {}
    for p, _w, expr in loop.stores:
        require(0 <= p.offset < c_out and p.offset not in by_off, "store offsets not 0..c_out-1")
        by_off[p.offset] = expr
    require(len(by_off) == c_out, "incomplete output channel stores")
    out_exprs = [by_off[k] for k in range(c_out)]

    # Verify per-base consistent start_ssa and deduplicate identical loads
    in_start_by_base: Dict[str, Optional[str]] = {}
    unique_loads: Dict[Tuple[str, int, int], z.BitVecRef] = {}
    load_subs: List[Tuple[z.BitVecRef, z.BitVecRef]] = []
    for _ssa, p, _w, sym in loop.loads:
        if p.base in in_start_by_base:
            require(in_start_by_base[p.base] == p.start_ssa, f"inconsistent load start offset for {p.base}")
        else:
            in_start_by_base[p.base] = p.start_ssa
        key = (p.base, p.stride, p.offset)
        if key in unique_loads:
            load_subs.append((sym, unique_loads[key]))
        else:
            unique_loads[key] = sym
    if load_subs:
        out_exprs = [z.substitute(e, load_subs) for e in out_exprs]

    in_bases = sorted({k[0] for k in unique_loads})
    # If the IR itself already reads and writes the exact same SSA base pointer with
    # any load after a store, reject (cannot treat loads as pre-iteration snapshots!).
    require(
        not (dst_base in in_bases and not loop.all_loads_before_stores),
        "in-place loop has load after store",
    )
    in_strides = {k[1] for k in unique_loads}
    require(len(in_strides) == 1, "mixed input strides not supported")
    in_stride = next(iter(in_strides))

    # -----------------------------------------------------------------------
    # Case 1: 1-byte output, stride 1 -> Family B3 (PNG filters / FIR2) OR Family A (1->1)
    # -----------------------------------------------------------------------
    if c_out == 1 and in_stride == 1:
        offsets = sorted({k[2] for k in unique_loads})
        # B3a: 2 or 3 distinct input streams all at offset 0 (add_wrap, sub_wrap, avg_floor_sub/add)
        if offsets == [0] and len(in_bases) == 2:
            b0, b1 = in_bases[0], in_bases[1]
            v0, v1 = unique_loads[(b0, 1, 0)], unique_loads[(b1, 1, 0)]
            for mode, order, cand in (
                ("add_wrap", (b0, b1), v0 + v1),
                ("sub_wrap", (b0, b1), v0 - v1),
                ("sub_wrap", (b1, b0), v1 - v0),
            ):
                try:
                    rcpt = prove(out_exprs[0] != cand, f"ir_scanline_{mode}")
                    spec = ScanlineFilterSpec(mode)
                    binding = {
                        "dst": dst_base,
                        "dst_start_ssa": dst_start_ssa,
                        "in_ptrs": list(order),
                        "in_start_ssas": [in_start_by_base[b] for b in order],
                        "in_strides": [1, 1],
                        "out_stride": 1,
                        "extra_in_bytes": [0, 0],
                        "inplace_allowed_idx": (
                            0 if (mode in ("add_wrap", "sub_wrap") and loop.all_loads_before_stores) else None
                        ),
                    }
                    return spec, binding, rcpt
                except Reject:
                    continue

        if offsets == [0] and len(in_bases) == 3:
            # Try all 3 choices for which base is `cur` (the other 2 are symmetric in avg)
            for idx_cur in range(3):
                b_cur = in_bases[idx_cur]
                others = [in_bases[j] for j in range(3) if j != idx_cur]
                v_cur = unique_loads[(b_cur, 1, 0)]
                v_a = unique_loads[(others[0], 1, 0)]
                v_b = unique_loads[(others[1], 1, 0)]
                avg = z.Extract(7, 0, z.LShR(z.ZeroExt(8, v_a) + z.ZeroExt(8, v_b), 1))
                for mode, cand in (("avg_floor_sub", v_cur - avg), ("avg_floor_add", v_cur + avg)):
                    try:
                        rcpt = prove(out_exprs[0] != cand, f"ir_scanline_{mode}")
                        spec = ScanlineFilterSpec(mode)
                        binding = {
                            "dst": dst_base,
                            "dst_start_ssa": dst_start_ssa,
                            "in_ptrs": [b_cur, others[0], others[1]],
                            "in_start_ssas": [
                                in_start_by_base[b_cur],
                                in_start_by_base[others[0]],
                                in_start_by_base[others[1]],
                            ],
                            "in_strides": [1, 1, 1],
                            "out_stride": 1,
                            "extra_in_bytes": [0, 0, 0],
                            "inplace_allowed_idx": None,
                        }
                        return spec, binding, rcpt
                    except Reject:
                        continue

        # B3b: 1 input stream at two offsets [0, step] -> FIR2!
        if len(in_bases) == 1 and len(offsets) == 2 and offsets[0] == 0 and 1 <= offsets[1] <= 64:
            step = offsets[1]
            sb = in_bases[0]
            x0, x1 = unique_loads[(sb, 1, 0)], unique_loads[(sb, 1, step)]
            spec_fir, rcpt = _probe_and_prove_fir2(out_exprs[0], x0, x1, step, loop)
            if spec_fir is not None:
                binding = {
                    "dst": dst_base,
                    "dst_start_ssa": dst_start_ssa,
                    "in_ptrs": [sb],
                    "in_start_ssas": [in_start_by_base[sb]],
                    "in_strides": [1],
                    "out_stride": 1,
                    "extra_in_bytes": [step],
                    "inplace_allowed_idx": None,
                }
                return spec_fir, binding, rcpt

    # -----------------------------------------------------------------------
    # Case 2: Interleaved 4-channel -> 4-channel (Family B1 Swizzle4 / Family B2 AlphaPremul)
    # -----------------------------------------------------------------------
    if c_out == 4 and in_stride == 4 and len(in_bases) == 1:
        sb = in_bases[0]
        loaded_offs = {k[2] for k in unique_loads if k[0] == sb}
        # Strict zero-over-read invariant: original loop must read both byte 0 and byte 3
        # of each 4-byte pixel so a 32-byte AVX2 load never reads past the scalar loop's extent!
        if 0 in loaded_offs and 3 in loaded_offs:
            xs = [unique_loads.get((sb, 4, k), z.BitVec(f"_unused_{k}", 8)) for k in range(4)]
            # B1: Check Swizzle4 (channel permutation + optional constant lane)
            perm: List[int] = []
            cvals: List[int] = []
            swz_ok = True
            for k in range(4):
                matched_lane = None
                # Check if constant
                s0 = z.simplify(z.substitute(out_exprs[k], [(v, _bv(0, 8)) for v in xs]))
                if z.is_bv_value(s0):
                    cval = s0.as_long()
                    try:
                        prove(out_exprs[k] != _bv(cval, 8), f"swz_const_{k}")
                        perm.append(-1)
                        cvals.append(cval)
                        matched_lane = -1
                    except Reject:
                        pass
                if matched_lane is None:
                    for j in range(4):
                        if (sb, 4, j) not in unique_loads:
                            continue
                        try:
                            prove(out_exprs[k] != xs[j], f"swz_lane_{k}_{j}")
                            perm.append(j)
                            cvals.append(0)
                            matched_lane = j
                            break
                        except Reject:
                            continue
                if matched_lane is None:
                    swz_ok = False
                    break
            if swz_ok and tuple(perm) != (0, 1, 2, 3):
                spec_swz = Swizzle4Spec(tuple(perm), tuple(cvals))  # type: ignore[arg-type]
                # Full joint proof over all 4 output channels!
                cands = [_bv(cvals[k], 8) if perm[k] == -1 else xs[perm[k]] for k in range(4)]
                rcpt = prove(_z3_or([out_exprs[k] != cands[k] for k in range(4)]), "ir_swizzle4")
                binding = {
                    "dst": dst_base,
                    "dst_start_ssa": dst_start_ssa,
                    "in_ptrs": [sb],
                    "in_start_ssas": [in_start_by_base[sb]],
                    "in_strides": [4],
                    "out_stride": 4,
                    "extra_in_bytes": [0],
                    "inplace_allowed_idx": 0 if loop.all_loads_before_stores else None,
                }
                return spec_swz, binding, rcpt

            # B2: Check AlphaPremul (exact_div255 or shift8 with arbitrary bias)
            if all((sb, 4, k) in unique_loads for k in range(4)):
                premul_res = _probe_and_prove_alpha_premul(out_exprs, xs)
                if premul_res is not None:
                    spec_pm, rcpt = premul_res
                    binding = {
                        "dst": dst_base,
                        "dst_start_ssa": dst_start_ssa,
                        "in_ptrs": [sb],
                        "in_start_ssas": [in_start_by_base[sb]],
                        "in_strides": [4],
                        "out_stride": 4,
                        "extra_in_bytes": [0],
                        "inplace_allowed_idx": 0 if loop.all_loads_before_stores else None,
                    }
                    return spec_pm, binding, rcpt

    # -----------------------------------------------------------------------
    # Case 3: Family A (General Multi-Channel Fixed-Point Affine Pixel Transform)
    #   * Planar input: c_in in {1..4} distinct bases, stride 1, offset 0
    #   * Interleaved input: 1 base, stride c_in in {1..4}, offsets subset of 0..c_in-1
    # -----------------------------------------------------------------------
    planar_in: Optional[bool] = None
    in_ptrs: List[str] = []
    in_vars: List[z.BitVecRef] = []

    if in_stride == 1 and 1 <= len(in_bases) <= 4 and all(k[2] == 0 for k in unique_loads):
        planar_in = True
        in_ptrs = list(in_bases)
        in_vars = [unique_loads[(b, 1, 0)] for b in in_ptrs]
    elif len(in_bases) == 1 and in_stride in (2, 3, 4) and all(0 <= k[2] < in_stride for k in unique_loads):
        sb = in_bases[0]
        loaded_offs = {k[2] for k in unique_loads if k[0] == sb}
        # Strict zero-over-read invariant: original scalar loop must access both the first
        # (offset 0) and last (offset in_stride - 1) byte of every interleaved pixel!
        if 0 in loaded_offs and (in_stride - 1) in loaded_offs:
            planar_in = False
            in_ptrs = [sb]
            in_vars = [unique_loads.get((sb, in_stride, j), z.BitVec(f"_unused_ch{j}", 8)) for j in range(in_stride)]

    if planar_in is not None:
        c_in = len(in_vars)
        aff_res = _probe_and_prove_affine(out_exprs, in_vars, c_in, c_out, planar_in, loop)
        if aff_res is not None:
            spec_aff, rcpt = aff_res
            inplace_ok = 0 if (c_in == 1 and c_out == 1 and loop.all_loads_before_stores) else None
            binding = {
                "dst": dst_base,
                "dst_start_ssa": dst_start_ssa,
                "in_ptrs": in_ptrs,
                "in_start_ssas": [in_start_by_base[b] for b in in_ptrs],
                "in_strides": [1] * c_in if planar_in else [c_in],
                "out_stride": c_out,
                "extra_in_bytes": [0] * len(in_ptrs),
                "inplace_allowed_idx": inplace_ok,
            }
            return spec_aff, binding, rcpt

    raise Reject("lifted loop did not match any verified pixel_math family")


def _probe_affine_channel(
    out_expr: z.BitVecRef,
    in_vars: Sequence[z.BitVecRef],
    loop: _LiftedLoop,
) -> Optional[Tuple[Tuple[int, ...], int, int, int, int, bool]]:
    """Symbolically extract (coeffs, bias, shift, clamp_lo, clamp_hi, wrap_u8) from one channel."""
    c_in = len(in_vars)
    # Strategy 1: Use pre_clamp / pre_shift AST hints recorded during exact IR lifting
    hint = loop.pre_clamp_hints.get(id(out_expr))
    if hint is not None:
        pre_c, lo, hi, wrap = hint
        sh_hint = loop.pre_shift_hints.get(id(pre_c))
        if sh_hint is not None:
            lin_expr, sh = sh_hint
        else:
            lin_expr, sh = pre_c, 0
        # Apply any deduplicated load substitutions
        zeros = [(v, _bv(0, 8)) for v in in_vars]
        try:
            bias = _eval_z3_i32(lin_expr, zeros)
            coeffs = []
            for j in range(c_in):
                subs = [(v, _bv(1 if idx == j else 0, 8)) for idx, v in enumerate(in_vars)]
                val_e = _eval_z3_i32(lin_expr, subs)
                coeffs.append(_i32(val_e - bias))
            if 0 <= sh <= 30 and 0 <= lo <= hi <= 255:
                return tuple(coeffs), bias, sh, lo, hi, wrap
        except Reject:
            pass

    # Strategy 2: Direct unshifted byte expression (e.g. copy / channel projection / linear u8)
    zeros = [(v, _bv(0, 8)) for v in in_vars]
    try:
        z_out = z.ZeroExt(24, out_expr)
        bias = _eval_z3_i32(z_out, zeros)
        coeffs = []
        for j in range(c_in):
            subs = [(v, _bv(1 if idx == j else 0, 8)) for idx, v in enumerate(in_vars)]
            val_e = _eval_z3_i32(z_out, subs)
            coeffs.append(_i32(val_e - bias))
        return tuple(coeffs), bias, 0, 0, 255, False
    except Reject:
        return None


def _probe_and_prove_affine(
    out_exprs: Sequence[z.BitVecRef],
    in_vars: Sequence[z.BitVecRef],
    c_in: int,
    c_out: int,
    planar_in: bool,
    loop: _LiftedLoop,
) -> Optional[Tuple[AffinePixelSpec, Dict[str, str]]]:
    coeffs_rows: List[Tuple[int, ...]] = []
    biases: List[int] = []
    shifts: List[int] = []
    los: Set[int] = set()
    his: Set[int] = set()
    wraps: Set[bool] = set()

    for k in range(c_out):
        probed = _probe_affine_channel(out_exprs[k], in_vars, loop)
        if probed is None:
            return None
        row, bk, sk, lo, hi, wr = probed
        coeffs_rows.append(row)
        biases.append(bk)
        shifts.append(sk)
        los.add(lo)
        his.add(hi)
        wraps.add(wr)

    if len(los) != 1 or len(his) != 1 or len(wraps) != 1:
        # Allow constant channel (all coeffs 0, shift 0, bias in [lo, hi]) to share clamp bounds
        non_const_wraps = {
            w for k, w in enumerate(
                [loop.pre_clamp_hints[id(out_exprs[k])][3] if id(out_exprs[k]) in loop.pre_clamp_hints else False for k in range(c_out)]
            )
            if any(c != 0 for c in coeffs_rows[k])
        }
        if len(non_const_wraps) == 1:
            wrap_u8 = next(iter(non_const_wraps))
            lo, hi = 0, 255
        else:
            return None
    else:
        lo, hi, wrap_u8 = next(iter(los)), next(iter(his)), next(iter(wraps))

    # Avoid matching trivial 1-to-1 memcpy (`c_in == c_out == 1`, `coeff=(1,)`, `bias=0`, `shift=0`)
    if c_in == 1 and c_out == 1 and coeffs_rows == [(1,)] and biases == [0] and shifts == [0]:
        return None

    spec = AffinePixelSpec(
        c_in=c_in,
        c_out=c_out,
        planar_in=planar_in,
        coeffs=tuple(coeffs_rows),
        biases=tuple(biases),
        shifts=tuple(shifts),
        clamp_lo=lo,
        clamp_hi=hi,
        wrap_u8=wrap_u8,
    )

    # MANDATORY SOUNDNESS GATE: Prove bit-exact equality against raw lifted IR via Bitwuzla + Z3!
    in32 = [z.ZeroExt(24, v) for v in in_vars]
    diffs = []
    for k in range(c_out):
        acc = _bv(spec.biases[k], 32)
        for j in range(c_in):
            c = spec.coeffs[k][j]
            if c != 0:
                acc = acc + in32[j] * _bv(c, 32)
        sh_v = (acc >> _bv(spec.shifts[k], 32)) if spec.shifts[k] > 0 else acc
        cand = z.Extract(7, 0, sh_v) if spec.wrap_u8 else _z3_clamp_u8(sh_v, spec.clamp_lo, spec.clamp_hi)
        diffs.append(out_exprs[k] != cand)

    try:
        rcpt: Dict[str, str] = {}
        for k, d in enumerate(diffs):
            rcpt = prove(d, f"ir_{spec.family}_ch{k}")
        return spec, rcpt
    except Reject:
        return None


def _probe_and_prove_fir2(
    out_expr: z.BitVecRef,
    x0: z.BitVecRef,
    x1: z.BitVecRef,
    step: int,
    loop: _LiftedLoop,
) -> Tuple[Optional[ScanlineFilterSpec], Dict[str, str]]:
    probed = _probe_affine_channel(out_expr, [x0, x1], loop)
    if probed is None:
        return None, {}
    (c0, c1), bias, sh, lo, hi, wrap = probed
    if not wrap and (lo, hi) != (0, 255):
        return None, {}
    spec = ScanlineFilterSpec("fir2", coeff0=c0, coeff1=c1, bias=bias, shift=sh, step=step, wrap_u8=wrap)
    acc = _bv(bias, 32) + z.ZeroExt(24, x0) * _bv(c0, 32) + z.ZeroExt(24, x1) * _bv(c1, 32)
    sh_v = (acc >> _bv(sh, 32)) if sh > 0 else acc
    cand = z.Extract(7, 0, sh_v) if wrap else _z3_clamp_u8(sh_v, 0, 255)
    try:
        rcpt = prove(out_expr != cand, "ir_scanline_fir2")
        return spec, rcpt
    except Reject:
        return None, {}


def _probe_and_prove_alpha_premul(
    out_exprs: Sequence[z.BitVecRef],
    xs: Sequence[z.BitVecRef],
) -> Optional[Tuple[AlphaPremulSpec, Dict[str, str]]]:
    for al in range(4):
        try:
            prove(out_exprs[al] != xs[al], f"premul_alpha_{al}")
        except Reject:
            continue
        other = [k for k in range(4) if k != al]
        a16 = z.ZeroExt(8, xs[al])

        # Try exact_div255 first
        diffs = []
        for k in other:
            p = z.ZeroExt(8, xs[k]) * a16
            t = p + _bv(128, 16)
            cand = z.Extract(7, 0, z.LShR(t + z.LShR(t, 8), 8))
            diffs.append(out_exprs[k] != cand)
        try:
            rcpt = prove(_z3_or(diffs), f"ir_premul_div255_a{al}")
            return AlphaPremulSpec(alpha_lane=al, mode="exact_div255", bias=128), rcpt
        except Reject:
            pass

        # Symbolically extract shift8 bias by finding threshold where (1 * a + bias) >> 8 jumps from 0 to 1
        k0 = other[0]
        # Binary search over a in [0..255] with x=1 (exact 8 probes!)
        lo_a, hi_a = 0, 256
        ok_probe = True
        while lo_a < hi_a:
            mid = (lo_a + hi_a) // 2
            subs = [(xs[j], _bv(mid if j == al else (1 if j == k0 else 0), 8)) for j in range(4)]
            sv = z.simplify(z.substitute(out_exprs[k0], subs))
            if not z.is_bv_value(sv):
                ok_probe = False
                break
            if sv.as_long() >= 1:
                hi_a = mid
            else:
                lo_a = mid + 1
        if ok_probe:
            cand_biases = [256 - lo_a] if 1 <= lo_a <= 256 else [0, 128, 255]
            for bval in cand_biases:
                if not (0 <= bval <= 510):
                    continue
                diffs = []
                for k in other:
                    p = z.ZeroExt(8, xs[k]) * a16
                    cand = z.Extract(7, 0, z.LShR(p + _bv(bval, 16), 8))
                    diffs.append(out_exprs[k] != cand)
                try:
                    rcpt = prove(_z3_or(diffs), f"ir_premul_shift8_b{bval}_a{al}")
                    return AlphaPremulSpec(alpha_lane=al, mode="shift8", bias=bval), rcpt
                except Reject:
                    continue
    return None


# ===========================================================================
# Family C: Symbolic 8-Point & 8x8 Separable Fixed-Point Linear Operator Lifter
# ===========================================================================


def lift_linear_transform_8_fn(
    fn_body: str,
    fn_args: str,
) -> Optional[Tuple[LinearTransform8Spec, Dict[str, Any], Dict[str, str]]]:
    """Symbolically lift a straight-line (or fully unrolled) 1D 8-point or 2D 8x8
    fixed-point linear transform function `fn(ptr %out, ptr %in)` from LLVM-23 IR,
    extracting the exact 8x8 matrix M, biases, and shifts, and PROVING bit-exact
    equivalence in Bitwuzla + Z3!
    """
    # Match 2-pointer signature `ptr ... %out, ptr ... %in` (optional 3rd arg n_blocks)
    arg_parts = [p.strip() for p in fn_args.split(",") if p.strip()]
    ptr_args = [p.split()[-1] for p in arg_parts if "ptr" in p.split() and p.split()[-1].startswith("%")]
    if len(ptr_args) != 2:
        return None
    out_arg, in_arg = ptr_args[0], ptr_args[1]

    order, blocks = _extract_blocks(fn_body)
    if len(order) != 1:
        return None
    blk = blocks[order[0]]
    raw_lines = [_clean_line(ln) for ln in blk.splitlines() if ln.strip() and not ln.strip().startswith(";")]
    if not raw_lines or raw_lines[-1] != "ret void":
        return None

    # Symbolically execute the straight-line block with byte-addressed memory for local allocas!
    ptr_map: Dict[str, Tuple[str, int]] = {out_arg: ("out", 0), in_arg: ("in", 0)}
    local_allocas: Set[str] = set()
    env: Dict[str, Any] = {}
    in_syms: Dict[Tuple[int, int], z.BitVecRef] = {}  # (byte_off, bits) -> sym
    mem_temp_bytes: Dict[Tuple[str, int], z.BitVecRef] = {}  # (alloca_base, byte_off) -> 8-bit BV
    out_writes: Dict[int, Tuple[int, z.BitVecRef]] = {}  # byte_off -> (bits, expr)
    pre_clamp: Dict[int, Tuple[z.BitVecRef, int, int, bool]] = {}
    pre_shift: Dict[int, Tuple[z.BitVecRef, int]] = {}
    alloca_re = re.compile(r"alloca (?:\[\d+ x i\d+\]|i\d+)")

    for ln in raw_lines[:-1]:
        if IGNORABLE_CALL_RE.match(ln):
            continue
        m_st = STORE_RE.fullmatch(ln)
        if m_st:
            vol_at, w_s, val_tok, ptr_tok = m_st.groups()
            if vol_at is not None or ptr_tok not in ptr_map:
                return None
            w = int(w_s)
            if w % 8 != 0:
                return None
            base, off = ptr_map[ptr_tok]
            if off < 0:
                return None
            try:
                v = _val_bv(env, val_tok, w)
            except Reject:
                return None
            nbytes = w // 8
            if base == "out":
                # Reject any partial overlapping write to the output buffer.
                for prev_off, (prev_w, _) in out_writes.items():
                    if prev_off == off and prev_w == w:
                        continue
                    prev_end = prev_off + (prev_w // 8)
                    if off < prev_end and prev_off < off + nbytes:
                        return None
                out_writes[off] = (w, v)
            elif base in local_allocas:
                # Model local stack slots strictly by individual little-endian byte offset (Closes P4!).
                for k in range(nbytes):
                    mem_temp_bytes[(base, off + k)] = z.Extract(8 * k + 7, 8 * k, v)
            else:
                # Reject ANY store to "in" or any non-output / non-local-alloca pointer (Closes P3!).
                return None
            continue

        m_as = ASSIGN_RE.fullmatch(ln)
        if not m_as:
            return None
        dst, rhs = m_as.groups()

        if alloca_re.match(rhs):
            ptr_map[dst] = (dst, 0)
            local_allocas.add(dst)
            continue

        m_gep = GEP_RE.fullmatch(rhs)
        if m_gep:
            g_ty, g_base, g_idx, g_idx2 = m_gep.groups()
            if g_base not in ptr_map or not re.fullmatch(r"-?\d+", g_idx):
                return None
            base, off = ptr_map[g_base]
            try:
                delta = _type_size_bytes(g_ty) * int(g_idx)
            except Reject:
                return None
            if g_idx2 is not None:
                if not re.fullmatch(r"-?\d+", g_idx2):
                    return None
                m_sub = re.fullmatch(r"\[\d+ x i(8|16|32)\]", g_ty)
                if not m_sub:
                    return None
                delta += int(g_idx2) * (int(m_sub.group(1)) // 8)
            ptr_map[dst] = (base, off + delta)
            continue

        m_ld = LOAD_RE.fullmatch(rhs)
        if m_ld:
            vol_at, w_s, ptr_tok = m_ld.groups()
            if vol_at is not None or ptr_tok not in ptr_map:
                return None
            w = int(w_s)
            if w % 8 != 0:
                return None
            base, off = ptr_map[ptr_tok]
            if off < 0:
                return None
            if base == "in":
                key = (off, w)
                if key not in in_syms:
                    in_syms[key] = z.BitVec(f"x_{off}", w)
                env[dst] = in_syms[key]
            elif base in local_allocas:
                nbytes = w // 8
                if not all((base, off + k) in mem_temp_bytes for k in range(nbytes)):
                    return None
                bs = [mem_temp_bytes[(base, off + k)] for k in range(nbytes)]
                env[dst] = bs[0] if nbytes == 1 else z.Concat(*reversed(bs))
            else:
                return None
            continue

        m_ar = ARITH_RE.fullmatch(rhs)
        if m_ar:
            op, w_s, x, y = m_ar.groups()
            w = int(w_s)
            try:
                a, b = _val_bv(env, x, w), _val_bv(env, y, w)
            except Reject:
                return None
            res = {
                "add": z.BitVecRef.__add__, "sub": z.BitVecRef.__sub__,
                "mul": z.BitVecRef.__mul__, "and": z.BitVecRef.__and__,
                "or": z.BitVecRef.__or__, "xor": z.BitVecRef.__xor__,
                "lshr": z.LShR, "shl": z.BitVecRef.__lshift__, "ashr": z.BitVecRef.__rshift__,
            }[op](a, b)
            env[dst] = res
            if op == "ashr" and w == 32 and re.fullmatch(r"\d+", y):
                pre_shift[id(res)] = (a, int(y))
            continue

        m_cast = CAST_RE.fullmatch(rhs)
        if m_cast:
            op, sw_s, x, dw_s = m_cast.groups()
            sw, dw = int(sw_s), int(dw_s)
            try:
                v = _val_bv(env, x, sw)
            except Reject:
                return None
            if op == "zext":
                res = z.ZeroExt(dw - sw, v)
            elif op == "sext":
                res = z.SignExt(dw - sw, v)
            else:
                res = z.Extract(dw - 1, 0, v)
                if dw in (8, 16) and sw == 32:
                    if id(v) in pre_clamp:
                        pre_clamp[id(res)] = pre_clamp[id(v)]
                    else:
                        pre_clamp[id(res)] = (v, 0, 255, True)
            env[dst] = res
            continue

        m_mm = MINMAX_RE.fullmatch(rhs)
        if m_mm:
            w_s, kind, x, y = m_mm.groups()
            w = int(w_s)
            try:
                a, b = _val_bv(env, x, w), _val_bv(env, y, w)
            except Reject:
                return None
            cond = {"smax": a > b, "smin": a < b, "umax": z.UGT(a, b), "umin": z.ULT(a, b)}[kind]
            res = z.If(cond, a, b)
            env[dst] = res
            if w == 32:
                if kind == "smax" and re.fullmatch(r"-?\d+", y):
                    pre_clamp[id(res)] = (a, int(y), 255, False)
                elif kind in ("umin", "smin") and re.fullmatch(r"-?\d+", y) and id(a) in pre_clamp:
                    inner, lo, _hi, _wr = pre_clamp[id(a)]
                    pre_clamp[id(res)] = (inner, lo, int(y), False)
            continue

        m_cmp2 = CMP_RE.fullmatch(rhs)
        if m_cmp2 and m_cmp2.group(2) != "ptr":
            p2, ty2, x, y = m_cmp2.groups()
            w = int(ty2[1:])
            try:
                a, b = _val_bv(env, x, w), _val_bv(env, y, w)
            except Reject:
                return None
            cond = {
                "eq": a == b, "ne": a != b, "ult": z.ULT(a, b), "ule": z.ULE(a, b),
                "ugt": z.UGT(a, b), "uge": z.UGE(a, b), "slt": a < b, "sle": a <= b,
                "sgt": a > b, "sge": a >= b,
            }[p2]
            env[dst] = z.If(cond, _bv(1, 1), _bv(0, 1))
            continue

        m_sel = SELECT_RE.fullmatch(rhs)
        if m_sel:
            c_tok, w_s, t_tok, f_tok = m_sel.groups()
            w = int(w_s)
            try:
                res = z.If(_val_bv(env, c_tok, 1) == 1, _val_bv(env, t_tok, w), _val_bv(env, f_tok, w))
            except Reject:
                return None
            env[dst] = res
            continue

        return None

    # Check if 1D 8-point transform (8 inputs of width 16 or 32, 8 outputs of width 8, 16, or 32)
    in_widths = {w for (_o, w) in in_syms}
    out_widths = {w for (w, _e) in out_writes.values()}
    if len(in_widths) != 1 or len(out_widths) != 1:
        return None
    in_bits = next(iter(in_widths))
    out_bits = next(iter(out_widths))
    if in_bits not in (16, 32) or out_bits not in (8, 16, 32):
        return None
    in_eb, out_eb = in_bits // 8, out_bits // 8

    if len(in_syms) == 8 and len(out_writes) == 8:
        if not all((j * in_eb, in_bits) in in_syms for j in range(8)):
            return None
        if not all((k * out_eb) in out_writes for k in range(8)):
            return None
        xs = [in_syms[(j * in_eb, in_bits)] for j in range(8)]
        ys = [out_writes[k * out_eb][1] for k in range(8)]
        zeros = [(v, _bv(0, in_bits)) for v in xs]
        M_rows: List[Tuple[int, ...]] = []
        biases: List[int] = []
        shifts: Set[int] = set()
        clamp_flags: Set[bool] = set()
        for k in range(8):
            e = ys[k]
            if out_bits in (8, 16):
                h = pre_clamp.get(id(e))
                if h is None:
                    return None
                pre_c, lo, hi, wrap = h
                if out_bits == 8 and (wrap or (lo, hi) != (0, 255)):
                    return None
                clamp_out = (not wrap) if out_bits == 16 else True
                if out_bits == 16 and clamp_out and (lo, hi) != (-32768, 32767):
                    return None
            else:
                pre_c = e
                clamp_out = False
            clamp_flags.add(clamp_out)
            sh_h = pre_shift.get(id(pre_c))
            if sh_h is not None:
                lin, sh = sh_h
            else:
                lin, sh = pre_c, 0
            shifts.add(sh)
            try:
                bk = _eval_z3_i32(lin, zeros)
                row = []
                for j in range(8):
                    subs = [(v, _bv(1 if idx == j else 0, in_bits)) for idx, v in enumerate(xs)]
                    row.append(_i32(_eval_z3_i32(lin, subs) - bk))
                M_rows.append(tuple(row))
                biases.append(bk)
            except Reject:
                return None

        if len(shifts) != 1 or len(clamp_flags) != 1:
            return None
        row_shift = next(iter(shifts))
        col_shift = 0
        if not (0 <= row_shift <= 30) or not (0 <= col_shift <= 30):
            return None
        clamp_out = next(iter(clamp_flags))
        spec = LinearTransform8Spec(
            matrix=tuple(M_rows),
            row_bias=tuple(biases),
            row_shift=row_shift,
            col_shift=col_shift,
            separable_2d=False,
            in_bits=in_bits,
            out_bits=out_bits,
            clamp_out=clamp_out,
        )
        # Prove bit-exact equivalence via Bitwuzla + Z3 UNSAT!
        x32 = [z.SignExt(32 - in_bits, v) if in_bits < 32 else v for v in xs]
        diffs = []
        for k in range(8):
            acc = _bv(biases[k], 32)
            for j in range(8):
                c = M_rows[k][j]
                if c != 0:
                    acc = acc + x32[j] * _bv(c, 32)
            v = (acc >> _bv(row_shift, 32)) if row_shift > 0 else acc
            if out_bits == 8:
                cand = _z3_clamp_u8(v, 0, 255)
            elif out_bits == 16:
                if clamp_out:
                    lo16, hi16 = _bv(-32768, 32), _bv(32767, 32)
                    cand = z.Extract(15, 0, z.If(v < lo16, lo16, z.If(v > hi16, hi16, v)))
                else:
                    cand = z.Extract(15, 0, v)
            else:
                cand = v
            diffs.append(ys[k] != cand)
        try:
            rcpt = prove(_z3_or(diffs), "ir_lin8_1d")
            return spec, {"out_arg": out_arg, "in_arg": in_arg}, rcpt
        except Reject:
            return None

    return None


# ===========================================================================
# Guarded LLVM-23 IR Rewriter (Closes Audit M4 — Strict Overlap Guards!)
# ===========================================================================


def _emit_guarded_loop_rewrite(
    fn_text: str,
    loop: _LiftedLoop,
    spec: PixelSpec,
    binding: Dict[str, Any],
    fn_noalias_params: Set[str],
    site_id: int,
) -> Tuple[str, str]:
    """Splice a runtime-guarded fast-path call to `spec.symbol` before `loop.label`.

    NEVER drops overlap guards on per-iteration `!noalias` scopes (closes M4!).
    Only elides runtime overlap guard for `(dst, src)` if BOTH are distinct
    function-level `noalias` parameters.
    """
    sym = spec.symbol
    dst = binding["dst"]
    in_ptrs: List[str] = binding["in_ptrs"]
    in_strides: List[int] = binding["in_strides"]
    out_stride: int = binding["out_stride"]
    extra_ins: List[int] = binding["extra_in_bytes"]
    inplace_idx: Optional[int] = binding.get("inplace_allowed_idx")

    # Determine minimum vector trip count threshold
    if isinstance(spec, ScanlineFilterSpec) and spec.mode in (
        "add_wrap", "sub_wrap", "avg_floor_sub", "avg_floor_add",
    ):
        min_n = 32
    else:
        min_n = 8
    max_n = ((1 << 61) - 1) // max([out_stride] + in_strides)

    # Prove overlap guard lemma via Bitwuzla + Z3
    for st in set(in_strides):
        overlap_guard_lemma(out_stride, st)

    # Build LLVM declaration string
    if isinstance(spec, AffinePixelSpec):
        if spec.planar_in:
            decl_args = ", ".join(["ptr"] * (1 + spec.c_in) + ["i64"])
        else:
            decl_args = "ptr, ptr, i64"
    elif isinstance(spec, (Swizzle4Spec, AlphaPremulSpec)):
        decl_args = "ptr, ptr, i64"
    elif isinstance(spec, ScanlineFilterSpec):
        n_in = 1 if spec.mode == "fir2" else (2 if spec.mode in ("add_wrap", "sub_wrap") else 3)
        decl_args = ", ".join(["ptr"] * (1 + n_in) + ["i64"])
    else:
        decl_args = "ptr, ptr, i64"
    decl = f"declare hidden void @{sym}({decl_args})"

    # Build fast-path preheader dispatch block
    pfx = f"__pare_pm_{site_id}"
    guard_lbl = f"{pfx}_guard"
    fast_lbl = f"{pfx}_fast"

    g_lines: List[str] = [f"{guard_lbl}:"]

    # Compute exact i64 trip count `%n` and guard against start >= end wraparound
    dst_start_ssa: Optional[str] = binding.get("dst_start_ssa")
    in_start_ssas: List[Optional[str]] = binding.get("in_start_ssas", [None] * len(in_ptrs))
    start_lt_ssa: Optional[str] = None

    if loop.trip_start_ssa is None:
        n_ssa = loop.trip_count_ssa
    elif loop.trip_count_ssa.startswith("ptr_diff("):
        g_lines.append(f"  %{pfx}_pi0 = ptrtoint ptr {loop.trip_start_ssa} to i64")
        g_lines.append(f"  %{pfx}_pi1 = ptrtoint ptr {loop.trip_end_ssa} to i64")
        g_lines.append(f"  %{pfx}_slt = icmp ult i64 %{pfx}_pi0, %{pfx}_pi1")
        g_lines.append(f"  %{pfx}_n = sub i64 %{pfx}_pi1, %{pfx}_pi0")
        n_ssa = f"%{pfx}_n"
        start_lt_ssa = f"%{pfx}_slt"
    else:
        g_lines.append(f"  %{pfx}_slt = icmp ult i64 {loop.trip_start_ssa}, {loop.trip_end_ssa}")
        g_lines.append(f"  %{pfx}_n = sub i64 {loop.trip_end_ssa}, {loop.trip_start_ssa}")
        n_ssa = f"%{pfx}_n"
        start_lt_ssa = f"%{pfx}_slt"

    # Offset ONLY buffers whose GEP actually indexed by `start_ssa` (Closes P2!).
    if dst_start_ssa is None:
        adj_dst = dst
    elif out_stride == 1:
        g_lines.append(f"  %{pfx}_dst = getelementptr i8, ptr {dst}, i64 {dst_start_ssa}")
        adj_dst = f"%{pfx}_dst"
    else:
        g_lines.append(f"  %{pfx}_doff = mul i64 {dst_start_ssa}, {out_stride}")
        g_lines.append(f"  %{pfx}_dst = getelementptr i8, ptr {dst}, i64 %{pfx}_doff")
        adj_dst = f"%{pfx}_dst"

    adj_ins: List[str] = []
    for idx_i, (ip, ist, s_ssa) in enumerate(zip(in_ptrs, in_strides, in_start_ssas)):
        if s_ssa is None:
            adj_ins.append(ip)
        elif ist == 1:
            g_lines.append(f"  %{pfx}_in{idx_i} = getelementptr i8, ptr {ip}, i64 {s_ssa}")
            adj_ins.append(f"%{pfx}_in{idx_i}")
        else:
            g_lines.append(f"  %{pfx}_ioff{idx_i} = mul i64 {s_ssa}, {ist}")
            g_lines.append(f"  %{pfx}_in{idx_i} = getelementptr i8, ptr {ip}, i64 %{pfx}_ioff{idx_i}")
            adj_ins.append(f"%{pfx}_in{idx_i}")

    # Trip count bounds check: min_n <= n <= max_n (and start < end when nonzero start)
    g_lines.append(f"  %{pfx}_ge = icmp uge i64 {n_ssa}, {min_n}")
    g_lines.append(f"  %{pfx}_le = icmp ule i64 {n_ssa}, {max_n}")
    g_lines.append(f"  %{pfx}_ok0 = and i1 %{pfx}_ge, %{pfx}_le")
    cur_ok = f"%{pfx}_ok0"
    if start_lt_ssa is not None:
        g_lines.append(f"  %{pfx}_ok_lt = and i1 {cur_ok}, {start_lt_ssa}")
        cur_ok = f"%{pfx}_ok_lt"

    # Strict runtime overlap checks against every input buffer that isn't function-level noalias
    need_dst_int = False
    chk_idx = 0
    dst_bytes_ssa = f"%{pfx}_dst_bytes"
    for idx_i, (ip, orig_ip, ist, extra_b) in enumerate(zip(adj_ins, in_ptrs, in_strides, extra_ins)):
        # Function-level noalias parameters are guaranteed disjoint across the entire call
        if dst in fn_noalias_params and orig_ip in fn_noalias_params and dst != orig_ip:
            continue
        if not need_dst_int:
            need_dst_int = True
            g_lines.append(f"  %{pfx}_di = ptrtoint ptr {adj_dst} to i64")
            if out_stride == 1:
                g_lines.append(f"  {dst_bytes_ssa} = add i64 {n_ssa}, 0")
            else:
                g_lines.append(f"  {dst_bytes_ssa} = mul nuw i64 {n_ssa}, {out_stride}")
            g_lines.append(f"  %{pfx}_de = add i64 %{pfx}_di, {dst_bytes_ssa}")
            g_lines.append(f"  %{pfx}_dnw = icmp uge i64 %{pfx}_de, %{pfx}_di")
            chk_idx += 1
            g_lines.append(f"  %{pfx}_ok{chk_idx} = and i1 {cur_ok}, %{pfx}_dnw")
            cur_ok = f"%{pfx}_ok{chk_idx}"

        g_lines.append(f"  %{pfx}_si{idx_i} = ptrtoint ptr {ip} to i64")
        if ist == 1:
            in_b = f"%{pfx}_ib{idx_i}"
            g_lines.append(f"  {in_b} = add i64 {n_ssa}, {extra_b}")
        else:
            g_lines.append(f"  %{pfx}_im{idx_i} = mul nuw i64 {n_ssa}, {ist}")
            in_b = f"%{pfx}_ib{idx_i}"
            g_lines.append(f"  {in_b} = add i64 %{pfx}_im{idx_i}, {extra_b}")
        g_lines.append(f"  %{pfx}_se{idx_i} = add i64 %{pfx}_si{idx_i}, {in_b}")
        g_lines.append(f"  %{pfx}_snw{idx_i} = icmp uge i64 %{pfx}_se{idx_i}, %{pfx}_si{idx_i}")
        g_lines.append(f"  %{pfx}_d1_{idx_i} = icmp ule i64 %{pfx}_de, %{pfx}_si{idx_i}")
        g_lines.append(f"  %{pfx}_d2_{idx_i} = icmp ule i64 %{pfx}_se{idx_i}, %{pfx}_di")
        g_lines.append(f"  %{pfx}_disj{idx_i} = or i1 %{pfx}_d1_{idx_i}, %{pfx}_d2_{idx_i}")
        if inplace_idx == idx_i:
            g_lines.append(f"  %{pfx}_same{idx_i} = icmp eq i64 %{pfx}_di, %{pfx}_si{idx_i}")
            g_lines.append(f"  %{pfx}_safe{idx_i} = or i1 %{pfx}_disj{idx_i}, %{pfx}_same{idx_i}")
            g_lines.append(f"  %{pfx}_g{idx_i} = and i1 %{pfx}_snw{idx_i}, %{pfx}_safe{idx_i}")
        else:
            g_lines.append(f"  %{pfx}_g{idx_i} = and i1 %{pfx}_snw{idx_i}, %{pfx}_disj{idx_i}")
        chk_idx += 1
        g_lines.append(f"  %{pfx}_ok{chk_idx} = and i1 {cur_ok}, %{pfx}_g{idx_i}")
        cur_ok = f"%{pfx}_ok{chk_idx}"

    g_lines.append(f"  br i1 {cur_ok}, label %{fast_lbl}, label %{loop.label}")
    g_lines.append("")
    g_lines.append(f"{fast_lbl}:")
    call_args = ", ".join([f"ptr {adj_dst}"] + [f"ptr {p}" for p in adj_ins] + [f"i64 {n_ssa}"])
    g_lines.append(f"  tail call void @{sym}({call_args})")
    g_lines.append(f"  br label %{loop.exit_label}")
    g_lines.append("")
    splice = "\n".join(g_lines)

    # 1. Redirect preheader's branch to `loop.label` -> `guard_lbl`
    # 2. Update `loop.label`'s PHIs incoming predecessor from `loop.preheader` -> `guard_lbl`
    # 3. A post-LTO exit may already contain an LCSSA PHI. Its
    # original operand must keep referring to the loop edge. Only the
    # new edge gets the proven final value of the synchronized index.
    order, blocks = _extract_blocks(fn_text)
    exit_blk = blocks.get(loop.exit_label, "")
    lcssa_ssa: Optional[str] = None
    esc = loop.escaped_idx_ssa
    if esc is not None:
        preds = [b for b in order if re.search(
            rf"label %{re.escape(loop.exit_label)}(?![-a-zA-Z$._0-9])", blocks[b])]
        require(preds == [loop.label], "escaping index has a shared exit")

    for ln in exit_blk.splitlines():
        if " = phi " not in ln:
            continue
        require(esc is not None and re.fullmatch(
            rf"  {V} = phi i64 \[ {re.escape(esc)}, %{re.escape(loop.label)} \]", ln),
            "unsupported loop exit PHI")
        exit_blk = exit_blk.replace(ln + "\n", f"{ln}, [ {n_ssa}, %{fast_lbl} ]\n")
        lcssa_ssa = ln.split()[0]
    if esc is not None:
        if lcssa_ssa is None:
            lcssa_ssa = f"%{pfx}_lcssa"
            exit_blk = f"  {lcssa_ssa} = phi i64 [ {esc}, %{loop.label} ], [ {n_ssa}, %{fast_lbl} ]\n" + exit_blk
        exit_blk = "".join(
            line if " = phi " in line else re.sub(
                rf"{re.escape(esc)}(?![-a-zA-Z$._0-9])", lcssa_ssa, line)
            for line in exit_blk.splitlines(keepends=True)
        )

    require(loop.preheader in blocks, "missing loop preheader")
    ph_blk = blocks[loop.preheader]
    new_ph_blk, n_rep = re.subn(rf"label %{re.escape(loop.label)}(?![-a-zA-Z$._0-9])", f"label %{guard_lbl}", ph_blk)
    require(n_rep >= 1, f"could not redirect preheader %{loop.preheader} -> %{loop.label}")

    loop_blk = blocks[loop.label]
    new_loop_blk = re.sub(rf"%{re.escape(loop.preheader)}(?![-a-zA-Z$._0-9])", f"%{guard_lbl}", loop_blk)

    # Reconstruct function body cleanly
    out_parts: List[str] = []
    esc_re = (
        re.compile(rf"(?<![-a-zA-Z$._0-9]){re.escape(loop.escaped_idx_ssa)}(?![-a-zA-Z$._0-9])")
        if (loop.escaped_idx_ssa is not None and lcssa_ssa is not None)
        else None
    )
    for bname in order:
        if bname == "entry" and not fn_text.lstrip().startswith("entry:"):
            txt_b = new_ph_blk if bname == loop.preheader else blocks[bname]
            if esc_re is not None:
                txt_b = esc_re.sub(lcssa_ssa, txt_b)  # type: ignore[arg-type]
            out_parts.append(txt_b)
            continue
        if bname == loop.preheader:
            txt_b = new_ph_blk
            if esc_re is not None:
                txt_b = esc_re.sub(lcssa_ssa, txt_b)  # type: ignore[arg-type]
            out_parts.append(f"{bname}:\n{txt_b}")
        elif bname == loop.label:
            out_parts.append(splice + f"{bname}:\n{new_loop_blk}")
        elif bname == loop.exit_label:
            out_parts.append(f"{bname}:\n{exit_blk}")
        else:
            txt_b = blocks[bname]
            if esc_re is not None:
                txt_b = esc_re.sub(lcssa_ssa, txt_b)  # type: ignore[arg-type]
            out_parts.append(f"{bname}:\n{txt_b}")

    return "".join(out_parts), decl


# ===========================================================================
# Top-Level Module Rewriter Entry Point
# ===========================================================================


VECTOR_TYPE_RE = re.compile(r"<(?:vscale x )?\d+ x ")


def _vectorized_loops(text: str) -> Set[str]:
    # LLVM also marks scalar remainders of vectorized loops. Block names
    # disappear in bitcode builds, so resolve the metadata by ID.
    tags = set(re.findall(r'^(!\d+) = !\{!"llvm\.loop\.isvectorized", i32 1\}', text, re.M))
    return {
        key for key, refs in re.findall(r"^(!\d+) = distinct !\{([^}\n]*)\}", text, re.M)
        if tags.intersection(re.findall(r"!\d+", refs))
    } if tags else set()


def rewrite_specs(
    text: str,
    *,
    reserved: Optional[Set[Tuple[str, str]]] = None,
    certify_kernels: bool = False,
) -> Tuple[str, List[Dict[str, object]], Dict[str, PixelSpec], List[Dict[str, object]]]:
    """Return the exact lifted specs so the driver can certify before publishing IR."""
    vectorized = _vectorized_loops(text)
    m_trip = TRIPLE_RE.search(text)
    if m_trip and not m_trip.group(1).startswith("x86_64"):
        return text, [], {}, [{"reason": f"non-x86_64 target triple: {m_trip.group(1)}"}]

    attr_feats: Dict[str, str] = {}
    for m_at in ATTR_GROUP_RE.finditer(text):
        gid, body = m_at.groups()
        mf = re.search(r'"target-features"="([^"]+)"', body)
        if mf:
            attr_feats[gid] = mf.group(1)

    sites: List[Dict[str, object]] = []
    specs: Dict[str, PixelSpec] = {}
    decls: Dict[str, str] = {}
    rejected: List[Dict[str, object]] = []
    site_counter = 0

    out_chunks: List[str] = []
    last_pos = 0

    for m_fn in FUNCTION_RE.finditer(text):
        header, fn_name, fn_args, attr_id, fn_body = m_fn.groups()
        feat_str = attr_feats.get(attr_id, "")
        if not has_avx2_features(feat_str):
            continue

        # Attributes such as initializes((0, 32)) contain commas.
        fn_args = re.sub(PARAM_ATTR, "", fn_args)
        fn_noalias = _parse_fn_noalias_params(fn_args)
        # Use-list permutations are not SSA users. Added guards invalidate
        # their counts. Only replace the original body if a site succeeds.
        cur_body = re.sub(r"^  uselistorder .*\n", "", fn_body, flags=re.M)
        if not LABEL_RE.match(cur_body):
            # Disassembled rustc bitcode omits the entry label but PHIs
            # still reference its slot, immediately before the first ID.
            first = re.search(r"^  %(\d+) = |^(\d+):", cur_body, re.M)
            if first and int(first[1] or first[2]) > 0:
                cur_body = f"{int(first[1] or first[2]) - 1}:\n" + cur_body
        fn_changed = False

        # 1. Try Family C straight-line 8-point linear transform function first
        try:
            lin8_res = None if VECTOR_TYPE_RE.search(cur_body) else lift_linear_transform_8_fn(cur_body, fn_args)
        except Reject as exc:
            rejected.append({"function": fn_name, "block": "entry", "reason": str(exc)})
            lin8_res = None
        if lin8_res is not None:
            spec, binding, rcpt = lin8_res
            if certify_kernels:
                certify_spec(spec)
            k = synth(spec)
            specs[k.symbol] = spec
            decls[k.symbol] = f"declare hidden void @{k.symbol}(ptr, ptr, i64)"
            out_a, in_a = binding["out_arg"], binding["in_arg"]
            # Emit guarded body (requires strict non-overlap with no-wrap check)
            in_bytes = 8 * (spec.in_bits // 8)
            out_bytes = 8 * (spec.out_bits // 8)
            if out_a in fn_noalias and in_a in fn_noalias and out_a != in_a:
                cur_body = (
                    "entry:\n"
                    f"  tail call void @{k.symbol}(ptr {out_a}, ptr {in_a}, i64 1)\n"
                    "  ret void\n"
                )
            else:
                site_counter += 1
                pfx = f"__pare_pm_lin8_{site_counter}"
                # Rename original entry label
                order_c, blks_c = _extract_blocks(cur_body)
                orig_blk = blks_c[order_c[0]]
                # Keep the unnamed entry slot consumed before any numbered
                # instructions in the original fallback block.
                orig_lbl = order_c[0] if order_c[0].isdigit() else f"{pfx}_orig"
                cur_body = (
                    f"start:\n"
                    f"  %{pfx}_di = ptrtoint ptr {out_a} to i64\n"
                    f"  %{pfx}_si = ptrtoint ptr {in_a} to i64\n"
                    f"  %{pfx}_de = add i64 %{pfx}_di, {out_bytes}\n"
                    f"  %{pfx}_se = add i64 %{pfx}_si, {in_bytes}\n"
                    f"  %{pfx}_dnw = icmp uge i64 %{pfx}_de, %{pfx}_di\n"
                    f"  %{pfx}_snw = icmp uge i64 %{pfx}_se, %{pfx}_si\n"
                    f"  %{pfx}_nw = and i1 %{pfx}_dnw, %{pfx}_snw\n"
                    f"  %{pfx}_d1 = icmp ule i64 %{pfx}_de, %{pfx}_si\n"
                    f"  %{pfx}_d2 = icmp ule i64 %{pfx}_se, %{pfx}_di\n"
                    f"  %{pfx}_disj = or i1 %{pfx}_d1, %{pfx}_d2\n"
                    f"  %{pfx}_ok = and i1 %{pfx}_nw, %{pfx}_disj\n"
                    f"  br i1 %{pfx}_ok, label %{pfx}_fast, label %{orig_lbl}\n"
                    f"{pfx}_fast:\n"
                    f"  tail call void @{k.symbol}(ptr {out_a}, ptr {in_a}, i64 1)\n"
                    f"  ret void\n"
                    f"{orig_lbl}:\n"
                    f"{orig_blk}"
                )
            fn_changed = True
            sites.append({
                "function": fn_name,
                "block": "entry",
                "family": spec.family,
                "symbol": k.symbol,
                "proof": rcpt,
            })

        # 2. Scan all single-block self-loops for Families A, B1, B2, B3
        if not fn_changed:
            order, blocks = _extract_blocks(cur_body)
            # Identify candidate self-loop blocks
            cand_lbls = [
                lbl for lbl in order
                if f"label %{lbl}" in blocks[lbl] and "store " in blocks[lbl] and "load " in blocks[lbl]
            ]
            for lbl in cand_lbls:
                if reserved and (fn_name, lbl) in reserved:
                    rejected.append({"function": fn_name, "block": lbl, "reason": "already rewritten"})
                    continue
                # Reject the vector loop and its scalar epilogue, leaving
                # independent scalar loops in the same function eligible.
                if (VECTOR_TYPE_RE.search(blocks[lbl])
                        or vectorized.intersection(re.findall(r"!llvm\.loop (!\d+)", blocks[lbl]))):
                    rejected.append({"function": fn_name, "block": lbl, "reason": "already vectorized"})
                    continue
                _, cur_blocks = _extract_blocks(cur_body)
                if lbl not in cur_blocks:
                    continue
                try:
                    lifted = _lift_single_block_loop(lbl, cur_blocks[lbl], cur_blocks)
                    spec, binding, rcpt = _match_and_prove_loop(lifted)
                    if certify_kernels:
                        certify_spec(spec)
                    k = synth(spec)
                    site_counter += 1
                    new_body, decl = _emit_guarded_loop_rewrite(
                        cur_body, lifted, spec, binding, fn_noalias, site_counter
                    )
                    cur_body = new_body
                    fn_changed = True
                    specs[k.symbol] = spec
                    decls[k.symbol] = decl
                    sites.append({
                        "function": fn_name,
                        "block": lbl,
                        "family": spec.family,
                        "symbol": k.symbol,
                        "proof": rcpt,
                    })
                except Reject as exc:
                    rejected.append({"function": fn_name, "block": lbl, "reason": str(exc)})

        if fn_changed:
            out_chunks.append(text[last_pos : m_fn.start()])
            out_chunks.append(header + cur_body + "}")
            last_pos = m_fn.end()

    if not sites:
        return text, [], {}, rejected

    out_chunks.append(text[last_pos:])
    new_text = re.sub(r"^uselistorder(?:_bb)? .*\n", "", "".join(out_chunks), flags=re.M)
    # Append declarations not already present in original module
    extra_decls = [d for sym, d in sorted(decls.items()) if f"declare hidden void @{sym}(" not in text]
    if extra_decls:
        new_text = new_text.rstrip() + "\n\n" + "\n".join(extra_decls) + "\n"
    return new_text, sites, specs, rejected


def rewrite(
    text: str,
    *,
    certify_kernels: bool = False,
) -> Tuple[str, List[Dict[str, object]], Dict[str, PixelKernel], List[Dict[str, object]]]:
    """Return the compiled kernels for standalone callers."""
    ir, sites, specs, rejected = rewrite_specs(text, certify_kernels=certify_kernels)
    return ir, sites, {sym: synth(spec) for sym, spec in specs.items()}, rejected
