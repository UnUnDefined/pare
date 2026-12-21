"""Target-independent Sail-formal CFG liveness, Bitwuzla+Z3 verifier, and optimizer.

Implements:
1. Function & basic-block CFG parser for AArch64 and RISC-V assembly modules.
2. Backward fixed-point register + flag liveness analysis (fail-closed on
   indirect jumps, external targets, and ABI return/callee-saved registers).
3. Dual-solver Bitwuzla + Z3 UNSAT equivalence verification over exact live-out
   architectural state, with concrete counterexample extraction on SAT.
4. LLVM-23 MC roundtrip assembly validation and exact ELF .text byte accounting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import platform
import re
import time
from typing import Any, Sequence

import z3

try:
    import bitwuzla as bw
except ImportError:
    bw = None

from . import llvm_mc
from .spec import (
    ArchState,
    BlockOptResult,
    FormalISABackend,
    Instruction,
    ModuleOptResult,
    ProofCertificate,
    RewriteCandidate,
    TargetConfig,
    UnsupportedInstruction,
)


_WSL = "microsoft" in platform.release().lower()

_Z3_TO_BW = (
    {
        z3.Z3_OP_BADD: bw.Kind.BV_ADD,
        z3.Z3_OP_BSUB: bw.Kind.BV_SUB,
        z3.Z3_OP_BMUL: bw.Kind.BV_MUL,
        z3.Z3_OP_BUDIV: bw.Kind.BV_UDIV,
        z3.Z3_OP_BSDIV: bw.Kind.BV_SDIV,
        z3.Z3_OP_BUREM: bw.Kind.BV_UREM,
        z3.Z3_OP_BSREM: bw.Kind.BV_SREM,
        z3.Z3_OP_BAND: bw.Kind.BV_AND,
        z3.Z3_OP_BOR: bw.Kind.BV_OR,
        z3.Z3_OP_BXOR: bw.Kind.BV_XOR,
        z3.Z3_OP_BNOT: bw.Kind.BV_NOT,
        z3.Z3_OP_BNEG: bw.Kind.BV_NEG,
        z3.Z3_OP_BSHL: bw.Kind.BV_SHL,
        z3.Z3_OP_BLSHR: bw.Kind.BV_SHR,
        z3.Z3_OP_BASHR: bw.Kind.BV_ASHR,
        z3.Z3_OP_ULT: bw.Kind.BV_ULT,
        z3.Z3_OP_ULEQ: bw.Kind.BV_ULE,
        z3.Z3_OP_UGT: bw.Kind.BV_UGT,
        z3.Z3_OP_UGEQ: bw.Kind.BV_UGE,
        z3.Z3_OP_SLT: bw.Kind.BV_SLT,
        z3.Z3_OP_SLEQ: bw.Kind.BV_SLE,
        z3.Z3_OP_SGT: bw.Kind.BV_SGT,
        z3.Z3_OP_SGEQ: bw.Kind.BV_SGE,
        z3.Z3_OP_CONCAT: bw.Kind.BV_CONCAT,
        z3.Z3_OP_EXTRACT: bw.Kind.BV_EXTRACT,
        z3.Z3_OP_ZERO_EXT: bw.Kind.BV_ZERO_EXTEND,
        z3.Z3_OP_SIGN_EXT: bw.Kind.BV_SIGN_EXTEND,
        z3.Z3_OP_EQ: bw.Kind.EQUAL,
        z3.Z3_OP_DISTINCT: bw.Kind.DISTINCT,
        z3.Z3_OP_ITE: bw.Kind.ITE,
        z3.Z3_OP_AND: bw.Kind.AND,
        z3.Z3_OP_OR: bw.Kind.OR,
        z3.Z3_OP_NOT: bw.Kind.NOT,
        z3.Z3_OP_XOR: bw.Kind.XOR,
        z3.Z3_OP_IMPLIES: bw.Kind.IMPLIES,
        z3.Z3_OP_IFF: bw.Kind.IFF,
    }
    if bw is not None
    else {}
)


class _BWTranslateError(Exception):
    pass


def _translate_to_bitwuzla(tm, root: z3.ExprRef):
    """Postorder DAG translation from Z3 QF_BV AST to Bitwuzla terms."""
    terms = {}
    stack: list[tuple[z3.ExprRef, list[z3.ExprRef] | None]] = [(root, None)]
    while stack:
        expr, children = stack.pop()
        key = expr.get_id()
        if key in terms:
            continue
        if children is None:
            if not z3.is_app(expr) or not (z3.is_bool(expr) or z3.is_bv(expr)):
                raise _BWTranslateError(f"Unsupported non-QF_BV expr: {expr}")
            ch = expr.children()
            if ch:
                stack.append((expr, ch))
                for c in ch:
                    if c.get_id() not in terms:
                        stack.append((c, None))
                continue
            children = []
        args = [terms[c.get_id()] for c in children]
        op = expr.decl().kind()
        if op == z3.Z3_OP_UNINTERPRETED and not args:
            sort = tm.mk_bool_sort() if z3.is_bool(expr) else tm.mk_bv_sort(expr.size())
            terms[key] = tm.mk_const(sort)
        elif op == z3.Z3_OP_BNUM:
            terms[key] = tm.mk_bv_value(tm.mk_bv_sort(expr.size()), expr.as_long())
        elif op == z3.Z3_OP_TRUE:
            terms[key] = tm.mk_true()
        elif op == z3.Z3_OP_FALSE:
            terms[key] = tm.mk_false()
        elif op in (z3.Z3_OP_AND, z3.Z3_OP_OR) and len(args) < 2:
            if args:
                terms[key] = args[0]
            else:
                terms[key] = tm.mk_true() if op == z3.Z3_OP_AND else tm.mk_false()
        elif op == z3.Z3_OP_DISTINCT and len(args) == 1:
            terms[key] = tm.mk_true()
        else:
            if op == z3.Z3_OP_EQ and args and args[0].sort().is_bool():
                op = z3.Z3_OP_IFF
            if op not in _Z3_TO_BW:
                raise _BWTranslateError(f"Unsupported Z3 op kind: {op}")
            indices = (
                expr.params()
                if op in (z3.Z3_OP_EXTRACT, z3.Z3_OP_ZERO_EXT, z3.Z3_OP_SIGN_EXT)
                else []
            )
            terms[key] = tm.mk_term(_Z3_TO_BW[op], args, indices)
    return terms[root.get_id()]


def dual_solve_unsat(
    mismatch: z3.BoolRef,
    timeout_ms: int = 3000,
    require_dual: bool = True,
) -> tuple[str, str, float, z3.ModelRef | None]:
    """Verify mismatch is UNSAT using BOTH Bitwuzla and Z3 (fail-closed).

    Returns (verdict, solver_label, elapsed_ms, z3_model_if_sat).
    verdict is one of: 'unsat', 'sat', 'unknown', 'disagreement'.
    """
    t0 = time.perf_counter()

    # Fast-path syntactic False check (still run solvers? No, syntactic False is trivially UNSAT,
    # but we can still check if mismatch is literally BoolVal(False) -> 0ms exact UNSAT).
    if z3.is_false(mismatch):
        return ("unsat", "bitwuzla+z3(trivial)", 0.0, None)

    # 1. Bitwuzla check
    bw_verdict: str | None = None
    if bw is not None:
        try:
            tm = bw.TermManager()
            bw_expr = _translate_to_bitwuzla(tm, mismatch)
            opts = bw.Options()
            if not _WSL:
                opts.set(bw.Option.TIME_LIMIT_PER, timeout_ms)
            solver = bw.Bitwuzla(tm, opts)
            deadline = time.perf_counter() + timeout_ms / 1000.0
            if _WSL:
                solver.configure_terminator(lambda: time.perf_counter() >= deadline)
            solver.assert_formula(bw_expr)
            res = solver.check_sat()
            if res == bw.Result.UNSAT:
                bw_verdict = "unsat"
            elif res == bw.Result.SAT:
                bw_verdict = "sat"
            else:
                bw_verdict = "unknown"
        except Exception:
            bw_verdict = "unknown"
    elif require_dual:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ("unknown", "bitwuzla_missing", elapsed, None)

    # 2. Z3 independent check (also provides model on SAT!)
    z3_solver = z3.SolverFor("QF_BV")
    z3_solver.set(timeout=timeout_ms)
    z3_solver.add(mismatch)
    z3_res = z3_solver.check()
    elapsed = (time.perf_counter() - t0) * 1000.0

    if z3_res == z3.unsat:
        z3_verdict = "unsat"
        model = None
    elif z3_res == z3.sat:
        z3_verdict = "sat"
        model = z3_solver.model()
    else:
        z3_verdict = "unknown"
        model = None

    if bw is None:
        return (z3_verdict, "z3", elapsed, model)

    if bw_verdict == "unsat" and z3_verdict == "unsat":
        return ("unsat", "bitwuzla+z3", elapsed, None)
    if bw_verdict == "sat" and z3_verdict == "sat":
        return ("sat", "bitwuzla+z3", elapsed, model)
    if bw_verdict in ("sat", "unsat") and z3_verdict in ("sat", "unsat") and bw_verdict != z3_verdict:
        return ("disagreement", "bitwuzla+z3", elapsed, model)
    if z3_verdict == "sat":
        return ("sat", "z3", elapsed, model)
    return ("unknown", "bitwuzla+z3", elapsed, None)


def _extract_counterexample(
    model: z3.ModelRef | None,
    init_state: ArchState,
    orig_state: ArchState,
    new_state: ArchState,
    live_regs: frozenset[str],
    live_flags: frozenset[str],
) -> dict[str, Any] | None:
    if model is None:
        return None
    cex: dict[str, Any] = {"inputs": {}, "diverging": {}}
    for r in sorted(live_regs):
        vo = model.eval(orig_state.get_reg(r), model_completion=True)
        vn = model.eval(new_state.get_reg(r), model_completion=True)
        if vo.as_long() != vn.as_long():
            cex["diverging"][r] = {
                "orig": hex(vo.as_long()),
                "new": hex(vn.as_long()),
            }
    for f in sorted(live_flags):
        vo = z3.is_true(model.eval(orig_state.get_flag(f), model_completion=True))
        vn = z3.is_true(model.eval(new_state.get_flag(f), model_completion=True))
        if vo != vn:
            cex["diverging"][f"flag_{f}"] = {"orig": vo, "new": vn}
    for r, sym in init_state.regs.items():
        if z3.is_const(sym) and sym.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            val = model.eval(sym, model_completion=False)
            if z3.is_bv_value(val):
                cex["inputs"][r] = hex(val.as_long())
    for f, sym in init_state.flags.items():
        val = model.eval(sym, model_completion=False)
        if z3.is_true(val) or z3.is_false(val):
            cex["inputs"][f"flag_{f}"] = z3.is_true(val)
    return cex


def verify_rewrite(
    backend: FormalISABackend,
    orig_asm: Sequence[str],
    new_asm: Sequence[str],
    live_out_regs: frozenset[str],
    live_out_flags: frozenset[str] = frozenset(),
    config: TargetConfig | None = None,
    rule_name: str = "manual",
    timeout_ms: int = 3000,
    validate_mc: bool = True,
    require_dual_solver: bool = True,
    check_cost: bool = False,
) -> ProofCertificate:
    """Formally verify equivalence of orig_asm vs new_asm over live-out state.

    Performs:
    1. Parsing & target-feature gating.
    2. Symbolic Sail-formal execution of both sequences from shared ArchState.
    3. Dual-solver Bitwuzla + Z3 UNSAT check on all live-out registers & flags.
    4. Optional cost improvement check.
    5. LLVM-23 MC assembly validation and exact ELF .text byte accounting.
    """
    cfg = config or backend.default_config()
    orig_t = tuple(orig_asm)
    new_t = tuple(new_asm)

    orig_insns = [backend.parse_instruction(s) for s in orig_t]
    new_insns = [backend.parse_instruction(s) for s in new_t]

    # 1. Feature gating on every emitted instruction
    for ins in new_insns:
        if not backend.check_features(ins, cfg):
            missing = sorted(ins.required_features - cfg.features)
            return ProofCertificate(
                status="rejected_feature",
                rule_name=rule_name,
                orig_asm=orig_t,
                new_asm=new_t,
                reason=f"missing target features {missing} for '{ins.raw}'",
            )

    # 2. Cost check (if requested)
    orig_cnt, orig_lat = backend.estimate_cost(orig_insns, cfg)
    new_cnt, new_lat = backend.estimate_cost(new_insns, cfg)
    insn_delta = orig_cnt - new_cnt
    lat_delta = orig_lat - new_lat
    if check_cost and (insn_delta < 0 or (insn_delta == 0 and lat_delta <= 0)):
        return ProofCertificate(
            status="rejected_cost",
            rule_name=rule_name,
            orig_asm=orig_t,
            new_asm=new_t,
            insn_delta=insn_delta,
            latency_delta=lat_delta,
            reason="no cost improvement",
        )

    # 3. Symbolic execution under exact Sail semantics
    init_state = backend.fresh_state("s0")
    try:
        s_orig = init_state.copy()
        for ins in orig_insns:
            s_orig = backend.step(s_orig, ins)
        s_new = init_state.copy()
        for ins in new_insns:
            s_new = backend.step(s_new, ins)
    except UnsupportedInstruction as exc:
        return ProofCertificate(
            status="rejected_unsupported",
            rule_name=rule_name,
            orig_asm=orig_t,
            new_asm=new_t,
            reason=str(exc),
        )

    # 4. Build mismatch predicate over live-out registers and live-out flags
    diffs: list[z3.BoolRef] = []
    for r in sorted(live_out_regs):
        if r not in init_state.regs:
            continue
        diffs.append(s_orig.get_reg(r) != s_new.get_reg(r))
    for f in sorted(live_out_flags):
        if f not in init_state.flags:
            continue
        diffs.append(s_orig.get_flag(f) != s_new.get_flag(f))

    mismatch = z3.Or(*diffs) if diffs else z3.BoolVal(False)
    verdict, solver_lbl, solve_ms, model = dual_solve_unsat(
        mismatch, timeout_ms=timeout_ms, require_dual=require_dual_solver
    )
    if verdict != "unsat":
        cex = (
            _extract_counterexample(
                model, init_state, s_orig, s_new, live_out_regs, live_out_flags
            )
            if verdict == "sat"
            else None
        )
        return ProofCertificate(
            status="rejected_smt",
            rule_name=rule_name,
            orig_asm=orig_t,
            new_asm=new_t,
            solver=solver_lbl,
            solve_ms=solve_ms,
            insn_delta=insn_delta,
            latency_delta=lat_delta,
            reason=f"smt_{verdict}",
            counterexample=cex,
        )

    # 5. LLVM-23 MC roundtrip assembly validation
    mc_orig_bytes = 0
    mc_new_bytes = 0
    mc_ok = False
    if validate_mc:
        res_new = llvm_mc.validate_asm(new_t, cfg, wrap_fn=backend.wrap_for_mc)
        if not res_new.ok:
            return ProofCertificate(
                status="rejected_mc",
                rule_name=rule_name,
                orig_asm=orig_t,
                new_asm=new_t,
                solver=solver_lbl,
                solve_ms=solve_ms,
                mc_validated=False,
                insn_delta=insn_delta,
                latency_delta=lat_delta,
                reason=f"mc_failed: {res_new.error}",
            )
        res_orig = llvm_mc.validate_asm(orig_t, cfg, wrap_fn=backend.wrap_for_mc)
        mc_orig_bytes = res_orig.text_size if res_orig.ok else 4 * len(orig_t)
        mc_new_bytes = res_new.text_size
        mc_ok = True

    return ProofCertificate(
        status="proved",
        rule_name=rule_name,
        orig_asm=orig_t,
        new_asm=new_t,
        solver=solver_lbl,
        solve_ms=solve_ms,
        mc_validated=mc_ok,
        mc_bytes_orig=mc_orig_bytes,
        mc_bytes_new=mc_new_bytes,
        insn_delta=insn_delta,
        latency_delta=lat_delta,
        reason="verified",
    )


# ---------------------------------------------------------------------------
# Assembly Function / Basic-Block Parser & CFG Liveness Analysis
# ---------------------------------------------------------------------------


@dataclass
class BasicBlock:
    label: str
    insns: list[Instruction] = field(default_factory=list)
    line_indices: list[int] = field(default_factory=list)
    succs: list[str] = field(default_factory=list)
    has_unknown_succ: bool = False
    ends_with_return: bool = False


@dataclass
class AsmFunction:
    name: str
    blocks: list[BasicBlock] = field(default_factory=list)


_LABEL_RE = re.compile(r"^([A-Za-z0-9_.@$]+):$")
_FUNC_TYPE_RE = re.compile(r"^\.type\s+([^,]+),\s*[@%]function")


def parse_assembly_functions(
    asm_text: str, backend: FormalISABackend
) -> tuple[list[str], list[AsmFunction]]:
    """Parse an assembly module into functions and CFG basic blocks.

    Returns (raw_lines, functions) so rewrites can be spliced back cleanly.
    """
    lines = asm_text.splitlines()
    functions: list[AsmFunction] = []
    in_text = True
    cur_func: AsmFunction | None = None
    cur_block: BasicBlock | None = None
    pending_func_name: str | None = None
    anon_counter = 0

    def finish_block() -> None:
        nonlocal cur_block
        if cur_block is not None and cur_func is not None:
            cur_func.blocks.append(cur_block)
        cur_block = None

    def start_func(name: str) -> None:
        nonlocal cur_func, cur_block
        finish_block()
        cur_func = AsmFunction(name=name)
        functions.append(cur_func)
        cur_block = BasicBlock(label=name)

    for idx, raw_line in enumerate(lines):
        stripped = re.sub(backend.comment_regex, "", raw_line).strip()
        if not stripped:
            continue

        # Section tracking
        if stripped.startswith(".section"):
            in_text = ".text" in stripped
            finish_block()
            cur_func = None
            continue
        if stripped == ".text":
            in_text = True
            continue
        if stripped in (".data", ".rodata", ".bss"):
            in_text = False
            finish_block()
            cur_func = None
            continue

        if not in_text:
            continue

        m_ft = _FUNC_TYPE_RE.match(stripped)
        if m_ft:
            pending_func_name = m_ft.group(1).strip()
            continue

        if stripped.startswith(".size"):
            finish_block()
            cur_func = None
            pending_func_name = None
            continue

        # Check labels BEFORE directives because local basic-block labels
        # (.LBB0_2:, .Ltmp1:) begin with '.'.
        m_lbl = _LABEL_RE.match(stripped)
        if m_lbl:
            lbl = m_lbl.group(1)
            is_local = lbl.startswith(".L") or lbl.startswith("LBB")
            if (pending_func_name and lbl == pending_func_name) or (
                not is_local and not lbl.startswith(".")
            ):
                start_func(lbl)
                pending_func_name = None
            else:
                if cur_func is None:
                    start_func(lbl)
                else:
                    finish_block()
                    cur_block = BasicBlock(label=lbl)
            continue

        if stripped.startswith("."):
            # Directives inside text (.p2align, .cfi_*, .loc, .globl, etc.)
            continue

        # Ordinary instruction
        if cur_func is None:
            anon_counter += 1
            start_func(f"__anon_fn_{anon_counter}")
        if cur_block is None:
            anon_counter += 1
            cur_block = BasicBlock(label=f"__anon_bb_{anon_counter}")

        insn = backend.parse_instruction(stripped)
        cur_block.insns.append(insn)
        cur_block.line_indices.append(idx)

        if insn.is_branch:
            if insn.is_return:
                cur_block.ends_with_return = True
            finish_block()

    finish_block()

    # Build CFG edges per function
    for fn in functions:
        block_map = {b.label: b for b in fn.blocks}
        for bi, blk in enumerate(fn.blocks):
            if not blk.insns:
                if bi + 1 < len(fn.blocks):
                    blk.succs.append(fn.blocks[bi + 1].label)
                continue
            last = blk.insns[-1]
            targets = backend.branch_targets(last)
            for t in targets:
                if t in block_map:
                    blk.succs.append(t)
                elif not t.startswith(".") and backend.is_unconditional_jump(last):
                    # Tail call to external function symbol (e.g. b _RNv...):
                    # ABI live-out is args + callee-saved, flags are dead.
                    blk.ends_with_return = True
                else:
                    blk.has_unknown_succ = True
            if last.is_branch and not targets and not last.is_return:
                # Indirect jump (br/jr/tail) -> conservative unknown successor
                if last.mnemonic == "tail":
                    blk.ends_with_return = True
                else:
                    blk.has_unknown_succ = True
            if not backend.is_unconditional_jump(last):
                if bi + 1 < len(fn.blocks):
                    blk.succs.append(fn.blocks[bi + 1].label)
                else:
                    blk.has_unknown_succ = True

    return lines, functions


def compute_function_liveness(
    fn: AsmFunction, backend: FormalISABackend
) -> dict[str, tuple[list[frozenset[str]], list[frozenset[str]]]]:
    """Backward fixed-point liveness analysis over registers AND flags.

    Returns {block_label: (live_after_regs_per_insn, live_after_flags_per_insn)}.
    """
    all_regs = frozenset(r for r in backend.canonical_regs if r != backend.zero_reg)
    all_flags = frozenset(backend.flag_names)
    ret_live_regs = backend.return_regs | backend.callee_saved_regs

    # Precompute block-level GEN (use before def) and KILL (def)
    use_r: dict[str, set[str]] = {}
    def_r: dict[str, set[str]] = {}
    use_f: dict[str, set[str]] = {}
    def_f: dict[str, set[str]] = {}

    for blk in fn.blocks:
        ur: set[str] = set()
        dr: set[str] = set()
        uf: set[str] = set()
        df: set[str] = set()
        for ins in blk.insns:
            ur |= set(ins.reads) - dr
            dr |= set(ins.writes)
            uf |= set(ins.reads_flags) - df
            df |= set(ins.writes_flags)
        use_r[blk.label] = ur
        def_r[blk.label] = dr
        use_f[blk.label] = uf
        def_f[blk.label] = df

    live_in_r: dict[str, set[str]] = {b.label: set() for b in fn.blocks}
    live_out_r: dict[str, set[str]] = {b.label: set() for b in fn.blocks}
    live_in_f: dict[str, set[str]] = {b.label: set() for b in fn.blocks}
    live_out_f: dict[str, set[str]] = {b.label: set() for b in fn.blocks}

    changed = True
    iters = 0
    max_iters = max(8, len(fn.blocks) * 4 + 4)
    while changed and iters < max_iters:
        changed = False
        iters += 1
        for blk in reversed(fn.blocks):
            lbl = blk.label
            out_r: set[str] = set()
            out_f: set[str] = set()
            if blk.ends_with_return:
                out_r |= set(ret_live_regs)
                # Flags are NOT live across function return
            if blk.has_unknown_succ:
                out_r |= set(all_regs)
                out_f |= set(all_flags)
            for s in blk.succs:
                out_r |= live_in_r[s]
                out_f |= live_in_f[s]

            in_r = use_r[lbl] | (out_r - def_r[lbl])
            in_f = use_f[lbl] | (out_f - def_f[lbl])

            if (
                out_r != live_out_r[lbl]
                or in_r != live_in_r[lbl]
                or out_f != live_out_f[lbl]
                or in_f != live_in_f[lbl]
            ):
                live_out_r[lbl] = out_r
                live_in_r[lbl] = in_r
                live_out_f[lbl] = out_f
                live_in_f[lbl] = in_f
                changed = True

    # Compute per-instruction live-after sets inside each basic block
    result: dict[str, tuple[list[frozenset[str]], list[frozenset[str]]]] = {}
    for blk in fn.blocks:
        n = len(blk.insns)
        la_r: list[frozenset[str]] = [frozenset()] * n
        la_f: list[frozenset[str]] = [frozenset()] * n
        cur_r = set(live_out_r[blk.label])
        cur_f = set(live_out_f[blk.label])
        for i in range(n - 1, -1, -1):
            la_r[i] = frozenset(cur_r)
            la_f[i] = frozenset(cur_f)
            ins = blk.insns[i]
            cur_r = (cur_r - set(ins.writes)) | set(ins.reads)
            cur_f = (cur_f - set(ins.writes_flags)) | set(ins.reads_flags)
        result[blk.label] = (la_r, la_f)
    return result


# ---------------------------------------------------------------------------
# Multi-ISA Optimizer Driver
# ---------------------------------------------------------------------------


class SailOptimizer:
    """Multi-ISA Sail-formal machine-code optimizer with Bitwuzla+Z3 & LLVM-23 MC."""

    def __init__(
        self,
        backend: FormalISABackend,
        config: TargetConfig | None = None,
        timeout_ms: int = 3000,
        validate_mc: bool = True,
        require_dual_solver: bool = True,
        max_rounds: int = 2,
    ) -> None:
        self.backend = backend
        self.config = config or backend.default_config()
        self.timeout_ms = timeout_ms
        self.validate_mc = validate_mc
        self.require_dual_solver = require_dual_solver
        self.max_rounds = max_rounds
        # Memoize (orig_asm, new_asm, live_regs, live_flags) within a run for speed
        self._proof_cache: dict[tuple, ProofCertificate] = {}

    def verify_candidate(self, cand: RewriteCandidate) -> ProofCertificate:
        orig_t = (
            cand.verify_orig_asm
            if cand.verify_orig_asm is not None
            else tuple(i.raw for i in cand.orig_insns)
        )
        new_t = (
            cand.verify_new_asm
            if cand.verify_new_asm is not None
            else cand.new_asm
        )
        cache_key = (
            orig_t,
            new_t,
            cand.live_out_regs,
            cand.live_out_flags,
            self.config.features,
        )
        cached = self._proof_cache.get(cache_key)
        if cached is not None:
            return cached

        cert = verify_rewrite(
            backend=self.backend,
            orig_asm=orig_t,
            new_asm=new_t,
            live_out_regs=cand.live_out_regs,
            live_out_flags=cand.live_out_flags,
            config=self.config,
            rule_name=cand.rule_name,
            timeout_ms=self.timeout_ms,
            validate_mc=self.validate_mc,
            require_dual_solver=self.require_dual_solver,
            check_cost=True,
        )
        self._proof_cache[cache_key] = cert
        return cert

    def optimize_block(
        self,
        block: BasicBlock,
        live_after_regs: list[frozenset[str]],
        live_after_flags: list[frozenset[str]],
        out_live_regs: frozenset[str],
        out_live_flags: frozenset[str],
    ) -> BlockOptResult:
        orig_lines = [i.raw for i in block.insns]
        cur_insns = list(block.insns)
        cur_la_r = list(live_after_regs)
        cur_la_f = list(live_after_flags)
        res = BlockOptResult(
            label=block.label,
            orig_insns=orig_lines,
            new_insns=list(orig_lines),
        )

        for _round in range(self.max_rounds):
            cands = self.backend.propose_rewrites(
                cur_insns, cur_la_r, cur_la_f, self.config
            )
            if not cands:
                break

            # Sort candidates by largest instruction reduction, then smallest span
            cands.sort(
                key=lambda c: (
                    -(len(c.orig_insns) - len(c.new_asm)),
                    c.end_idx - c.start_idx,
                    c.start_idx,
                )
            )

            occupied = [False] * len(cur_insns)
            accepted: list[tuple[RewriteCandidate, ProofCertificate]] = []

            for cand in cands:
                if any(occupied[idx] for idx in range(cand.start_idx, cand.end_idx)):
                    continue
                cert = self.verify_candidate(cand)
                res.certificates.append(cert)
                if cert.status == "proved":
                    for idx in range(cand.start_idx, cand.end_idx):
                        occupied[idx] = True
                    accepted.append((cand, cert))

            if not accepted:
                break

            # Apply accepted non-overlapping rewrites in reverse index order
            accepted.sort(key=lambda pair: pair[0].start_idx, reverse=True)
            for cand, cert in accepted:
                new_parsed = [self.backend.parse_instruction(s) for s in cand.new_asm]
                cur_insns[cand.start_idx : cand.end_idx] = new_parsed
                res.rewrites_applied += 1
                res.insns_saved += cert.insn_delta
                res.latency_saved += cert.latency_delta
                res.bytes_saved += cert.mc_bytes_orig - cert.mc_bytes_new

            # Recompute intra-block live-after sets for the next round
            n = len(cur_insns)
            cur_la_r = [frozenset()] * n
            cur_la_f = [frozenset()] * n
            r_set = set(out_live_regs)
            f_set = set(out_live_flags)
            for k in range(n - 1, -1, -1):
                cur_la_r[k] = frozenset(r_set)
                cur_la_f[k] = frozenset(f_set)
                ins = cur_insns[k]
                r_set = (r_set - set(ins.writes)) | set(ins.reads)
                f_set = (f_set - set(ins.writes_flags)) | set(ins.reads_flags)

        res.new_insns = [i.raw for i in cur_insns]
        return res

    def optimize_assembly(self, asm_text: str) -> ModuleOptResult:
        """Optimize an entire AArch64 or RISC-V assembly module with full proofs."""
        t0 = time.perf_counter()
        raw_lines, functions = parse_assembly_functions(asm_text, self.backend)
        mod_res = ModuleOptResult(arch=self.backend.arch_name, config=self.config)
        mod_res.functions_scanned = len(functions)

        # Map original block line ranges -> replacement lines
        line_replacements: dict[int, tuple[int, list[str]]] = {}

        for fn in functions:
            liveness = compute_function_liveness(fn, self.backend)
            for blk in fn.blocks:
                if not blk.insns:
                    continue
                mod_res.blocks_scanned += 1
                mod_res.insns_scanned += len(blk.insns)
                la_r, la_f = liveness[blk.label]
                blk_res = self.optimize_block(
                    blk,
                    la_r,
                    la_f,
                    out_live_regs=la_r[-1],
                    out_live_flags=la_f[-1],
                )
                for cert in blk_res.certificates:
                    mod_res.candidates_proposed += 1
                    mod_res.solver_ms += cert.solve_ms
                    mod_res.certificates.append(cert)
                    if cert.status == "proved":
                        mod_res.proved_smt += 1
                        if cert.mc_validated:
                            mod_res.mc_validated += 1
                        mod_res.rule_counts[cert.rule_name] = (
                            mod_res.rule_counts.get(cert.rule_name, 0) + 1
                        )
                    elif cert.status == "rejected_smt":
                        mod_res.rejected_smt += 1
                    elif cert.status == "rejected_feature":
                        mod_res.rejected_feature += 1
                    elif cert.status == "rejected_mc":
                        mod_res.rejected_mc += 1
                    else:
                        mod_res.rejected_other += 1

                if blk_res.rewrites_applied > 0:
                    mod_res.rewrites_applied += blk_res.rewrites_applied
                    mod_res.insns_saved += blk_res.insns_saved
                    mod_res.latency_saved += blk_res.latency_saved
                    mod_res.bytes_saved += blk_res.bytes_saved
                    # Splice rewritten instructions back into source lines
                    # (preserve non-instruction lines between first and last insn if any)
                    first_ln = blk.line_indices[0]
                    last_ln = blk.line_indices[-1]
                    # Only splice if block instructions are contiguous (no interleaved directives)
                    if blk.line_indices == list(range(first_ln, last_ln + 1)):
                        line_replacements[first_ln] = (
                            last_ln + 1,
                            [f"\t{s}" for s in blk_res.new_insns],
                        )

        # Reconstruct optimized assembly
        out_lines: list[str] = []
        i = 0
        while i < len(raw_lines):
            if i in line_replacements:
                end_i, repl = line_replacements[i]
                out_lines.extend(repl)
                i = end_i
            else:
                out_lines.append(raw_lines[i])
                i += 1
        mod_res.optimized_asm = "\n".join(out_lines) + ("\n" if asm_text.endswith("\n") else "")
        mod_res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return mod_res
