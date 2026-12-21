"""General Symbolic LLVM-23 IR Loop Lifter (zero hardcoding).

Discovery only. These candidates do not authorize rewriting. The live
validator in ir_rewrite.py consumes every instruction and proves the CFG
and induction constraints independently before constructing a call.

Parses arbitrary LLVM-23 textual IR modules, extracts constant global byte/i1
lookup tables, discovers natural inner byte loops (1..10 blocks, single-block
or multi-block header+diamond+latch CFGs), and symbolically evaluates the
intra-loop DAG over ALL 256 byte values (0..255) to lift exact canonical
``LoopSpec`` objects:

  - ``scan_until`` (arbitrary 256-bit stop predicate or parameterized byte eq/ne)
  - ``all_match`` (derived when scan_until checks full-slice match)
  - ``count_match`` (arbitrary 256-bit match predicate or parameterized eq/ne)
  - ``scan_and_copy`` (early-exit memcpy / scan-and-transform until predicate)
  - ``lane_map`` (arbitrary pure 8-bit lane transform, including branchy if/else)
  - ``lane_reduce`` (add / xor / or / and reductions over pure byte transforms)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .spec import BytePredicate, ByteTransform, LoopSpec


# ---------------------------------------------------------------------------
# Constant Global Table Parsing
# ---------------------------------------------------------------------------

_CSTR_RE = re.compile(r'c"((?:[^"\\]|\\.)*)"')
_HEX_ESC_RE = re.compile(r"\\([0-9A-Fa-f]{2})")


def _decode_llvm_cstr(raw: str) -> bytes:
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            if raw[i + 1] == "\\":
                out.append(0x5C)
                i += 2
                continue
            m = _HEX_ESC_RE.match(raw, i)
            if m:
                out.append(int(m.group(1), 16))
                i += 3
                continue
        out.append(ord(ch) & 0xFF)
        i += 1
    return bytes(out)


def parse_constant_byte_globals(ir_text: str) -> Dict[str, bytes]:
    """Extract all immutable constant ``[N x i8]`` / ``[N x i1]`` globals from LLVM IR.

    Strictly ignores mutable ``global`` definitions (requires ``constant``).
    """
    tables: Dict[str, bytes] = {}
    for line in ir_text.splitlines():
        if not line.startswith("@"):
            continue
        if " constant " not in line:
            continue
        # Reject mutable globals
        eq_idx = line.find("=")
        if eq_idx < 0:
            continue
        name = line[:eq_idx].strip()
        rhs = line[eq_idx + 1 :]
        # Match [N x i8] or [N x i1] (possibly wrapped in a single-field struct <{ [N x i8] }>)
        m_arr = re.search(r"\[(\d+)\s*x\s*i(8|1)\]", rhs)
        if not m_arr:
            continue
        size = int(m_arr.group(1))
        elem_bits = int(m_arr.group(2))
        if size <= 0 or size > 4096:
            continue
        # Search for initializer after the array type occurrence
        tail = rhs[m_arr.end() :]
        # If wrapped in struct type <{ [N x i8] }> <{ [N x i8] c"..." }>, jump to second occurrence if present
        m_arr2 = re.search(r"\[(\d+)\s*x\s*i(8|1)\]", tail)
        if m_arr2 and int(m_arr2.group(1)) == size:
            tail = tail[m_arr2.end() :]
        tail_s = tail.lstrip()
        if tail_s.startswith("zeroinitializer"):
            tables[name] = bytes(size)
            continue
        m_c = _CSTR_RE.match(tail_s)
        if m_c and elem_bits == 8:
            data = _decode_llvm_cstr(m_c.group(1))
            if len(data) == size:
                tables[name] = data
            continue
        if tail_s.startswith("["):
            close = tail_s.find("]")
            if close > 0:
                inner = tail_s[1:close]
                vals: List[int] = []
                ok = True
                for item in inner.split(","):
                    toks = item.strip().split()
                    if len(toks) < 2:
                        ok = False
                        break
                    v_tok = toks[-1]
                    if v_tok == "true":
                        vals.append(1)
                    elif v_tok == "false":
                        vals.append(0)
                    else:
                        try:
                            v = int(v_tok, 0) & (0xFF if elem_bits == 8 else 1)
                            vals.append(v)
                        except ValueError:
                            ok = False
                            break
                if ok and len(vals) == size:
                    tables[name] = bytes(vals)
    return tables


# ---------------------------------------------------------------------------
# Lightweight LLVM-23 Instruction & CFG Parser
# ---------------------------------------------------------------------------

_META_STRIP_RE = re.compile(r",\s*![A-Za-z0-9_.\-]+\s+![0-9]+")
_META_TAIL_RE = re.compile(r",\s*![A-Za-z0-9_.\-]+\s+!\{[^}]*\}")


def _clean_insn_line(line: str) -> str:
    # Strip trailing comment
    sc = line.find(";")
    if sc >= 0:
        line = line[:sc]
    line = line.strip()
    if not line or line.startswith("#dbg_") or line.startswith("call void @llvm.dbg."):
        return ""
    # Strip metadata attachments
    if "!" in line:
        line = _META_STRIP_RE.sub("", line)
        line = _META_TAIL_RE.sub("", line)
    return line.strip()


@dataclass
class BasicBlock:
    label: str
    insns: List[str]
    succs: List[str]


def _extract_succs(insns: Sequence[str]) -> List[str]:
    if not insns:
        return []
    term = insns[-1]
    if term.startswith("br ") or term.startswith("switch "):
        return re.findall(r"label\s+%([^\s,\]]+)", term)
    return []


def parse_function_blocks(fn_body: str) -> Tuple[List[str], Dict[str, BasicBlock]]:
    """Split a function body into ordered basic blocks, collapsing multi-line switch."""
    order: List[str] = []
    blocks: Dict[str, BasicBlock] = {}
    cur_label: Optional[str] = None
    cur_insns: List[str] = []
    in_switch = False
    switch_buf: List[str] = []

    def flush_block() -> None:
        nonlocal cur_label, cur_insns
        if cur_label is not None:
            blocks[cur_label] = BasicBlock(
                label=cur_label,
                insns=cur_insns,
                succs=_extract_succs(cur_insns),
            )
            order.append(cur_label)

    for raw_line in fn_body.splitlines():
        if in_switch:
            cl = _clean_insn_line(raw_line)
            if cl:
                switch_buf.append(cl)
                if "]" in cl:
                    cur_insns.append(" ".join(switch_buf))
                    switch_buf = []
                    in_switch = False
            continue

        # Block header: starts at column 0 and has ':' before any ';'
        if raw_line and not raw_line[0].isspace() and raw_line[0] not in ("}", ";", "{"):
            semi = raw_line.find(";")
            head = raw_line[:semi] if semi >= 0 else raw_line
            if ":" in head:
                flush_block()
                cur_label = head.split(":", 1)[0].strip()
                if cur_label.startswith('"') and cur_label.endswith('"'):
                    cur_label = cur_label[1:-1]
                cur_insns = []
                continue

        if cur_label is None:
            # Implicit entry block before first explicit label
            if raw_line.strip() and not raw_line.strip().startswith("{"):
                cur_label = "entry"
                cur_insns = []
            else:
                continue

        cl = _clean_insn_line(raw_line)
        if not cl or cl == "}":
            continue
        if cl.startswith("switch ") and "]" not in cl:
            in_switch = True
            switch_buf = [cl]
            continue
        cur_insns.append(cl)

    flush_block()
    return order, blocks


def find_natural_inner_loops(
    order: Sequence[str],
    blocks: Dict[str, BasicBlock],
    *,
    max_blocks: int = 10,
) -> List[Tuple[str, str, List[str]]]:
    """Find candidate natural inner loops ``(header, latch, loop_block_labels)``."""
    pos = {lbl: idx for idx, lbl in enumerate(order)}
    preds: Dict[str, List[str]] = {lbl: [] for lbl in order}
    for lbl in order:
        for s in blocks[lbl].succs:
            if s in preds:
                preds[s].append(lbl)

    loops: List[Tuple[str, str, List[str]]] = []
    seen_headers: Set[str] = set()

    for latch in order:
        for hdr in blocks[latch].succs:
            if hdr not in pos or pos[hdr] > pos[latch]:
                continue
            if hdr in seen_headers:
                continue
            # Reverse DFS from latch to header
            body: Set[str] = {hdr, latch}
            stack = [latch] if latch != hdr else []
            aborted = False
            while stack:
                cur = stack.pop()
                for p in preds.get(cur, ()):
                    if p not in body:
                        if pos[p] < pos[hdr]:
                            # Irreducible edge entering before header
                            aborted = True
                            break
                        body.add(p)
                        if len(body) > max_blocks:
                            aborted = True
                            break
                        stack.append(p)
                if aborted:
                    break
            if aborted:
                continue
            # Check for forbidden instructions and nested backedges
            has_bad = False
            for b in body:
                for insn in blocks[b].insns:
                    if (
                        " call " in f" {insn}"
                        or insn.startswith("call ")
                        or " invoke " in f" {insn}"
                        or insn.startswith("invoke ")
                        or "volatile " in insn
                        or "atomicrmw " in insn
                        or "cmpxchg " in insn
                        or insn.startswith("indirectbr ")
                        or insn.startswith("fence ")
                    ):
                        has_bad = True
                        break
                if has_bad:
                    break
                # Check nested backedge to a non-header block inside body
                for s in blocks[b].succs:
                    if s in body and s != hdr and pos[s] <= pos[b]:
                        has_bad = True
                        break
                if has_bad:
                    break
            if has_bad:
                continue
            ordered_body = [lbl for lbl in order if lbl in body]
            seen_headers.add(hdr)
            loops.append((hdr, latch, ordered_body))
    return loops


# ---------------------------------------------------------------------------
# Bitvector Helper Utilities
# ---------------------------------------------------------------------------

def _parse_int_width(ty: str) -> Optional[int]:
    if ty.startswith("i") and ty[1:].isdigit():
        return int(ty[1:])
    return None


def _mask(w: int) -> int:
    return (1 << w) - 1


def _to_signed(v: int, w: int) -> int:
    v &= _mask(w)
    if v >= (1 << (w - 1)):
        return v - (1 << w)
    return v


def _parse_imm(tok: str, w: int) -> Optional[int]:
    tok = tok.strip()
    if tok == "true":
        return 1
    if tok == "false":
        return 0
    if tok in ("undef", "poison", "null"):
        return None
    try:
        return int(tok, 0) & _mask(w)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Instruction Parsers for Header PHIs, IV, Loads, Stores, and DAG Execution
# ---------------------------------------------------------------------------

_PHI_RE = re.compile(r"^(%[^\s=]+)\s*=\s*phi\s+([^\s\[]+)\s+(.+)$")
_PHI_ENTRY_RE = re.compile(r"\[\s*([^,\]]+),\s*%([^\s\]]+)\s*\]")
_LOAD_RE = re.compile(
    r"^(%[^\s=]+)\s*=\s*load\s+(i8|i1),\s*ptr\s+([^\s,]+)"
)
_STORE_RE = re.compile(
    r"^store\s+i8\s+([^,]+),\s*ptr\s+([^\s,]+)"
)
_GEP_RE = re.compile(
    r"^(%[^\s=]+)\s*=\s*getelementptr\s+(?:inbounds\s+)?(?:nuw\s+)?(?:nusw\s+)?(.+?),\s*ptr\s+([^,]+),\s*(.+)$"
)
_ICMP_RE = re.compile(
    r"^(%[^\s=]+)\s*=\s*icmp\s+(?:samesign\s+)?([a-z]+)\s+([^\s]+)\s+([^,]+),\s*(.+)$"
)
_BINOP_RE = re.compile(
    r"^(%[^\s=]+)\s*=\s*(add|sub|mul|udiv|urem|sdiv|srem|and|or|xor|shl|lshr|ashr)\s+"
    r"(?:(?:nuw|nsw|exact|disjoint)\s+)*([^\s]+)\s+([^,]+),\s*(.+)$"
)
_CAST_RE = re.compile(
    r"^(%[^\s=]+)\s*=\s*(trunc|zext|sext|bitcast)\s+(?:(?:nuw|nsw|nneg)\s+)*([^\s]+)\s+([^\s]+)\s+to\s+([^\s]+)$"
)
_SELECT_RE = re.compile(
    r"^(%[^\s=]+)\s*=\s*select\s+i1\s+([^,]+),\s*([^\s]+)\s+([^,]+),\s*([^\s]+)\s+(.+)$"
)
_FREEZE_RE = re.compile(
    r"^(%[^\s=]+)\s*=\s*freeze\s+([^\s]+)\s+(.+)$"
)
_BR_COND_RE = re.compile(
    r"^br\s+i1\s+([^,]+),\s*label\s+%([^,]+),\s*label\s+%(.+)$"
)
_BR_UNCOND_RE = re.compile(r"^br\s+label\s+%(.+)$")
_SWITCH_RE = re.compile(
    r"^switch\s+([^\s]+)\s+([^,]+),\s*label\s+%([^\s\[]+)\s*\[(.*)\]$"
)


@dataclass
class _PhiNode:
    name: str
    ty: str
    incomings: Dict[str, str]  # pred_label -> val_tok


def _parse_header_phis(hdr_block: BasicBlock) -> List[_PhiNode]:
    phis: List[_PhiNode] = []
    for insn in hdr_block.insns:
        m = _PHI_RE.match(insn)
        if not m:
            if not insn.startswith("%") or " = phi " not in insn:
                break
            continue
        name, ty, rest = m.group(1), m.group(2), m.group(3)
        inc = {blk.strip(): val.strip() for val, blk in _PHI_ENTRY_RE.findall(rest)}
        phis.append(_PhiNode(name=name, ty=ty, incomings=inc))
    return phis


def _find_unit_step_def(
    all_insns: Dict[str, str],
    phi_name: str,
    phi_ty: str,
    latch_val: str,
) -> Optional[Tuple[str, int]]:
    """Return ``(kind, step)`` where kind is ``'idx'`` or ``'ptr'`` and step in ``{+1, -1}``."""
    defn = all_insns.get(latch_val)
    if not defn:
        return None
    if phi_ty == "ptr":
        m = _GEP_RE.match(defn)
        if not m:
            return None
        elem_ty = m.group(2).strip()
        base = m.group(3).strip()
        idx_part = m.group(4).strip()
        if elem_ty != "i8" or base != phi_name:
            return None
        parts = [p.strip() for p in idx_part.split(",")]
        if len(parts) != 1:
            return None
        toks = parts[0].split()
        if len(toks) == 2 and toks[1] in ("1", "-1"):
            return ("ptr", int(toks[1]))
        return None
    w = _parse_int_width(phi_ty)
    if w is None or w < 16:
        return None
    m = _BINOP_RE.match(defn)
    if not m:
        return None
    op, op_ty, lhs, rhs = m.group(2), m.group(3), m.group(4).strip(), m.group(5).strip()
    if op_ty != phi_ty:
        return None
    if op == "add":
        if lhs == phi_name and rhs in ("1", "-1"):
            return ("idx", int(rhs))
        if rhs == phi_name and lhs in ("1", "-1"):
            return ("idx", int(lhs))
    elif op == "sub":
        if lhs == phi_name and rhs in ("1", "-1"):
            return ("idx", -int(rhs))
    return None


def _is_iv_derived_ptr(
    ptr_name: str,
    iv_names: Set[str],
    all_insns: Dict[str, str],
) -> Tuple[bool, Optional[str]]:
    """Check whether ``ptr_name`` is a unit-stride byte pointer driven by an IV.

    Returns ``(ok, base_key)`` where ``base_key`` identifies the underlying stream.
    """
    if ptr_name in iv_names:
        return True, ptr_name
    defn = all_insns.get(ptr_name)
    if not defn:
        return False, None
    m = _GEP_RE.match(defn)
    if not m:
        return False, None
    elem_ty = m.group(2).strip()
    base = m.group(3).strip()
    idx_part = m.group(4).strip()
    if elem_ty != "i8":
        return False, None
    parts = [p.strip() for p in idx_part.split(",")]
    if len(parts) != 1:
        return False, None
    toks = parts[0].split()
    if len(toks) != 2:
        return False, None
    idx_tok = toks[1]
    if idx_tok in iv_names:
        # Must not be a global constant table lookup
        if base.startswith("@"):
            return False, None
        return True, base
    # Allow gep i8, ptr %iv_ptr, i64 0 or small constant offset? Only 0 for clean slice base
    if base in iv_names and idx_tok == "0":
        return True, base
    # Allow gep i8, ptr %base, i64 %next_iv (e.g., backward loop %rest = %iv - 1; gep %base, %rest)
    step_def = all_insns.get(idx_tok)
    if step_def:
        mb = _BINOP_RE.match(step_def)
        if mb and mb.group(2) in ("add", "sub") and mb.group(4).strip() in iv_names and mb.group(5).strip() in ("1", "-1"):
            if not base.startswith("@"):
                return True, base
    return False, None


def _is_bound_icmp(
    insn: str,
    iv_related: Set[str],
    loop_defs: Set[str],
) -> bool:
    """Return True if ``insn`` is a loop bound comparison on an IV against a loop-invariant value."""
    m = _ICMP_RE.match(insn)
    if not m:
        return False
    pred, ty, lhs, rhs = m.group(2), m.group(3), m.group(4).strip(), m.group(5).strip()
    if ty == "i8":
        return False
    lhs_iv = lhs in iv_related
    rhs_iv = rhs in iv_related
    if lhs_iv == rhs_iv:
        return False
    other = rhs if lhs_iv else lhs
    # Bound must be loop-invariant (constant or defined outside loop)
    if other in loop_defs:
        return False
    return pred in ("eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge")


def _try_lift_loop(
    hdr: str,
    latch: str,
    body_labels: List[str],
    blocks: Dict[str, BasicBlock],
    global_tables: Dict[str, bytes],
    *,
    crate: str,
    fn_name: str,
) -> Optional[LoopSpec]:
    body_set = set(body_labels)
    hdr_block = blocks[hdr]
    hdr_phis = _parse_header_phis(hdr_block)
    if not hdr_phis:
        return None

    # Map all SSA definitions inside the loop
    all_insns: Dict[str, str] = {}
    for lbl in body_labels:
        for insn in blocks[lbl].insns:
            if insn.startswith("%") and " = " in insn:
                lhs = insn.split(" = ", 1)[0].strip()
                all_insns[lhs] = insn
    loop_defs = set(all_insns.keys())

    # Classify header PHIs into IVs vs candidate accumulators
    iv_phis: Dict[str, Tuple[str, int, str]] = {}  # phi_name -> (kind, step, latch_val)
    other_phis: List[_PhiNode] = []
    for p in hdr_phis:
        lval = p.incomings.get(latch)
        if lval is None:
            return None
        step_info = _find_unit_step_def(all_insns, p.name, p.ty, lval)
        if step_info is not None:
            iv_phis[p.name] = (step_info[0], step_info[1], lval)
        else:
            other_phis.append(p)

    if not iv_phis:
        return None

    # All IVs must move in the same direction (or a down-counter alongside a forward ptr IV)
    steps = {info[1] for info in iv_phis.values()}
    ptr_steps = {info[1] for info in iv_phis.values() if info[0] == "ptr"}
    if ptr_steps:
        if len(ptr_steps) != 1:
            return None
        direction = "forward" if next(iter(ptr_steps)) == 1 else "backward"
    else:
        if len(steps) != 1:
            return None
        direction = "forward" if next(iter(steps)) == 1 else "backward"

    iv_names = set(iv_phis.keys())
    iv_related = set(iv_names)
    for _, (_, _, lval) in iv_phis.items():
        iv_related.add(lval)

    # Reject if >1 non-IV phi (too complex state machine / multi-acc)
    if len(other_phis) > 1:
        return None
    acc_phi: Optional[_PhiNode] = other_phis[0] if len(other_phis) == 1 else None
    if acc_phi is not None:
        w = _parse_int_width(acc_phi.ty)
        if w is None or w > 64:
            return None

    # Collect all loads and stores in loop
    stream_loads: List[Tuple[str, str, str, str]] = []  # (block, dst_ssa, ptr_ssa, base_key)
    lut_loads: Set[str] = set()
    stores: List[Tuple[str, str, str, str]] = []  # (block, val_tok, ptr_ssa, base_key)

    for lbl in body_labels:
        for insn in blocks[lbl].insns:
            if " = load " in insn:
                ml = _LOAD_RE.match(insn)
                if not ml:
                    # Non-i8/i1 load inside loop: reject for soundness
                    return None
                dst_ssa, load_ty, ptr_ssa = ml.group(1), ml.group(2), ml.group(3)
                # Check if global constant LUT load
                ptr_def = all_insns.get(ptr_ssa, "")
                m_gep = _GEP_RE.match(ptr_def) if ptr_def else None
                if m_gep and m_gep.group(3).strip() in global_tables:
                    lut_loads.add(dst_ssa)
                    continue
                if load_ty != "i8":
                    return None
                ok_iv, base_key = _is_iv_derived_ptr(ptr_ssa, iv_names, all_insns)
                if not ok_iv or base_key is None:
                    return None
                stream_loads.append((lbl, dst_ssa, ptr_ssa, base_key))
            elif insn.startswith("store "):
                ms = _STORE_RE.match(insn)
                if not ms:
                    # Non-i8 store inside loop: reject
                    return None
                val_tok, ptr_ssa = ms.group(1).strip(), ms.group(2).strip()
                ok_iv, base_key = _is_iv_derived_ptr(ptr_ssa, iv_names, all_insns)
                if not ok_iv or base_key is None:
                    return None
                stores.append((lbl, val_tok, ptr_ssa, base_key))

    # Must have exactly ONE primary stream byte load and at most ONE stream byte store
    if len(stream_loads) != 1 or len(stores) > 1:
        return None
    primary_load_blk, primary_byte_ssa, _, _ = stream_loads[0]
    has_store = len(stores) == 1
    store_blk, store_val_tok, _, _ = stores[0] if has_store else ("", "", "", "")

    # Cannot combine accumulator AND store in this canonical spec
    if acc_phi is not None and has_store:
        return None

    # Identify bound-check icmp(s)
    bound_icmps: Set[str] = set()
    for lbl in body_labels:
        for insn in blocks[lbl].insns:
            if _is_bound_icmp(insn, iv_related, loop_defs):
                bound_icmps.add(insn.split(" = ", 1)[0].strip())

    if not bound_icmps:
        return None

    # Pre-parse block instructions for fast symbolic execution over 256 byte values
    # Also detect if there is a single loop-invariant i8 external operand (e.g. needle byte)
    inv_i8_vars: Set[str] = set()
    for lbl in body_labels:
        for insn in blocks[lbl].insns:
            m_ic = _ICMP_RE.match(insn)
            if m_ic and m_ic.group(3) == "i8":
                for tok in (m_ic.group(4).strip(), m_ic.group(5).strip()):
                    if tok.startswith("%") and tok not in loop_defs:
                        inv_i8_vars.add(tok)
            m_bo = _BINOP_RE.match(insn)
            if m_bo and m_bo.group(3) == "i8":
                for tok in (m_bo.group(4).strip(), m_bo.group(5).strip()):
                    if tok.startswith("%") and tok not in loop_defs:
                        inv_i8_vars.add(tok)
    if len(inv_i8_vars) > 1:
        return None
    param_var: Optional[str] = next(iter(inv_i8_vars)) if len(inv_i8_vars) == 1 else None

    # Parse every block's instructions once into structured tuples for fast execution
    parsed_blocks: Dict[str, List[Tuple[str, Any]]] = {}
    for lbl in body_labels:
        plist: List[Tuple[str, Any]] = []
        for insn in blocks[lbl].insns:
            if " = phi " in insn:
                if lbl == hdr:
                    continue
                mp = _PHI_RE.match(insn)
                if not mp:
                    return None
                w = _parse_int_width(mp.group(2))
                if w is None:
                    return None
                inc = {b.strip(): v.strip() for v, b in _PHI_ENTRY_RE.findall(mp.group(3))}
                plist.append(("phi", (mp.group(1), w, inc)))
                continue
            if insn.startswith("br "):
                mbc = _BR_COND_RE.match(insn)
                if mbc:
                    plist.append(("br_cond", (mbc.group(1).strip(), mbc.group(2).strip(), mbc.group(3).strip())))
                    continue
                mbu = _BR_UNCOND_RE.match(insn)
                if mbu:
                    plist.append(("br_uncond", mbu.group(1).strip()))
                    continue
                return None
            if insn.startswith("switch "):
                msw = _SWITCH_RE.match(insn)
                if not msw:
                    return None
                w = _parse_int_width(msw.group(1))
                if w is None:
                    return None
                cases: Dict[int, str] = {}
                for cm in re.finditer(r"i\d+\s+(-?\d+),\s*label\s+%([^\s,\]]+)", msw.group(4)):
                    cases[int(cm.group(1)) & _mask(w)] = cm.group(2).strip()
                plist.append(("switch", (w, msw.group(2).strip(), msw.group(3).strip(), cases)))
                continue
            if insn.startswith("store "):
                ms = _STORE_RE.match(insn)
                if not ms:
                    return None
                plist.append(("store", ms.group(1).strip()))
                continue
            if " = load " in insn:
                ml = _LOAD_RE.match(insn)
                if not ml:
                    return None
                dst_ssa, load_ty, ptr_ssa = ml.group(1), ml.group(2), ml.group(3)
                if dst_ssa == primary_byte_ssa:
                    plist.append(("primary_load", dst_ssa))
                elif dst_ssa in lut_loads:
                    ptr_def = all_insns[ptr_ssa]
                    mg = _GEP_RE.match(ptr_def)
                    assert mg is not None
                    gname = mg.group(3).strip()
                    idx_parts = [p.strip() for p in mg.group(4).split(",")]
                    # Handle either [N x i8], ptr @G, i64 0, i64 %idx  OR  i8, ptr @G, i64 %idx
                    idx_tok = idx_parts[-1].split()[-1]
                    plist.append(("lut_load", (dst_ssa, 1 if load_ty == "i1" else 8, gname, idx_tok)))
                else:
                    return None
                continue
            if " = getelementptr " in insn:
                # IV or LUT GEP — handled directly via lut_load or IV analysis
                plist.append(("noop", None))
                continue
            mic = _ICMP_RE.match(insn)
            if mic:
                dst_ssa, pred, ty, lhs, rhs = mic.group(1), mic.group(2), mic.group(3), mic.group(4).strip(), mic.group(5).strip()
                if dst_ssa in bound_icmps:
                    plist.append(("bound_icmp", dst_ssa))
                else:
                    w = _parse_int_width(ty)
                    if w is None:
                        return None
                    plist.append(("icmp", (dst_ssa, pred, w, lhs, rhs)))
                continue
            mbo = _BINOP_RE.match(insn)
            if mbo:
                dst_ssa, op, ty, lhs, rhs = mbo.group(1), mbo.group(2), mbo.group(3), mbo.group(4).strip(), mbo.group(5).strip()
                if dst_ssa in iv_related:
                    plist.append(("noop", None))
                    continue
                w = _parse_int_width(ty)
                if w is None:
                    return None
                plist.append(("binop", (dst_ssa, op, w, lhs, rhs)))
                continue
            mca = _CAST_RE.match(insn)
            if mca:
                dst_ssa, op, src_ty, src_val, dst_ty = mca.group(1), mca.group(2), mca.group(3), mca.group(4).strip(), mca.group(5)
                sw, dw = _parse_int_width(src_ty), _parse_int_width(dst_ty)
                if sw is None or dw is None:
                    return None
                plist.append(("cast", (dst_ssa, op, sw, src_val, dw)))
                continue
            mse = _SELECT_RE.match(insn)
            if mse:
                dst_ssa, cond, ty1, v1, ty2, v2 = (
                    mse.group(1), mse.group(2).strip(), mse.group(3),
                    mse.group(4).strip(), mse.group(5), mse.group(6).strip(),
                )
                w = _parse_int_width(ty1)
                if w is None or ty1 != ty2:
                    return None
                plist.append(("select", (dst_ssa, cond, w, v1, v2)))
                continue
            mfr = _FREEZE_RE.match(insn)
            if mfr:
                w = _parse_int_width(mfr.group(2))
                if w is None:
                    return None
                plist.append(("freeze", (mfr.group(1), w, mfr.group(3).strip())))
                continue
            # Unrecognized instruction inside loop body -> reject soundly!
            return None
        parsed_blocks[lbl] = plist

    # Determine which branch of each bound_icmp stays in the loop (not exhausted)
    # Inspect the br_cond using a bound_icmp: one target stays in body_set (or is hdr), the other exits.
    bound_continue_val: Dict[str, int] = {}
    for lbl in body_labels:
        for kind, arg in parsed_blocks[lbl]:
            if kind == "br_cond":
                cond, t_lbl, f_lbl = arg
                if cond in bound_icmps:
                    t_in = t_lbl in body_set
                    f_in = f_lbl in body_set
                    if t_in and not f_in:
                        bound_continue_val[cond] = 1
                    elif f_in and not t_in:
                        bound_continue_val[cond] = 0
                    else:
                        return None

    def eval_one(byte_val: int, param_val: int = 0, acc_init: int = 0) -> Optional[Tuple[str, Optional[str], Optional[int], Optional[int]]]:
        """Execute one loop iteration symbolically for concrete ``(byte_val, param_val, acc_init)``.

        Returns ``(outcome, exit_label, stored_byte, acc_next)`` where
        ``outcome`` is ``'continue'`` or ``'early_exit'``.
        """
        env: Dict[str, int] = {}
        if param_var is not None:
            env[param_var] = param_val & 0xFF
        if acc_phi is not None:
            env[acc_phi.name] = acc_init
        for bic, cval in bound_continue_val.items():
            env[bic] = cval

        def get_val(tok: str, w: int) -> Optional[int]:
            if tok in env:
                return env[tok] & _mask(w)
            return _parse_imm(tok, w)

        cur = hdr
        prev = ""
        stored_byte: Optional[int] = None
        steps_taken = 0
        while steps_taken <= len(body_labels) + 2:
            steps_taken += 1
            plist = parsed_blocks[cur]
            jumped = False
            for kind, arg in plist:
                if kind == "noop" or kind == "bound_icmp":
                    continue
                elif kind == "primary_load":
                    env[arg] = byte_val & 0xFF
                elif kind == "phi":
                    dst_ssa, w, inc = arg
                    if prev not in inc:
                        return None
                    v = get_val(inc[prev], w)
                    if v is None:
                        return None
                    env[dst_ssa] = v
                elif kind == "lut_load":
                    dst_ssa, elem_w, gname, idx_tok = arg
                    idx = get_val(idx_tok, 64)
                    if idx is None:
                        return None
                    tbl = global_tables.get(gname)
                    if tbl is None or not (0 <= idx < len(tbl)):
                        return None
                    env[dst_ssa] = tbl[idx] & _mask(elem_w)
                elif kind == "icmp":
                    dst_ssa, pred, w, lhs, rhs = arg
                    vl, vr = get_val(lhs, w), get_val(rhs, w)
                    if vl is None or vr is None:
                        return None
                    if pred == "eq":
                        res = vl == vr
                    elif pred == "ne":
                        res = vl != vr
                    elif pred == "ult":
                        res = vl < vr
                    elif pred == "ule":
                        res = vl <= vr
                    elif pred == "ugt":
                        res = vl > vr
                    elif pred == "uge":
                        res = vl >= vr
                    elif pred == "slt":
                        res = _to_signed(vl, w) < _to_signed(vr, w)
                    elif pred == "sle":
                        res = _to_signed(vl, w) <= _to_signed(vr, w)
                    elif pred == "sgt":
                        res = _to_signed(vl, w) > _to_signed(vr, w)
                    elif pred == "sge":
                        res = _to_signed(vl, w) >= _to_signed(vr, w)
                    else:
                        return None
                    env[dst_ssa] = 1 if res else 0
                elif kind == "binop":
                    dst_ssa, op, w, lhs, rhs = arg
                    vl, vr = get_val(lhs, w), get_val(rhs, w)
                    if vl is None or vr is None:
                        return None
                    m = _mask(w)
                    if op == "add":
                        res = (vl + vr) & m
                    elif op == "sub":
                        res = (vl - vr) & m
                    elif op == "mul":
                        res = (vl * vr) & m
                    elif op == "and":
                        res = vl & vr
                    elif op == "or":
                        res = vl | vr
                    elif op == "xor":
                        res = vl ^ vr
                    elif op == "shl":
                        if vr >= w:
                            return None
                        res = (vl << vr) & m
                    elif op == "lshr":
                        if vr >= w:
                            return None
                        res = (vl >> vr) & m
                    elif op == "ashr":
                        if vr >= w:
                            return None
                        res = (_to_signed(vl, w) >> vr) & m
                    elif op == "udiv":
                        if vr == 0:
                            return None
                        res = (vl // vr) & m
                    elif op == "urem":
                        if vr == 0:
                            return None
                        res = (vl % vr) & m
                    elif op == "sdiv":
                        svl, svr = _to_signed(vl, w), _to_signed(vr, w)
                        if svr == 0 or (svl == -(1 << (w - 1)) and svr == -1):
                            return None
                        res = int(svl / svr) & m
                    elif op == "srem":
                        svl, svr = _to_signed(vl, w), _to_signed(vr, w)
                        if svr == 0:
                            return None
                        q = int(svl / svr)
                        res = (svl - q * svr) & m
                    else:
                        return None
                    env[dst_ssa] = res
                elif kind == "cast":
                    dst_ssa, op, sw, src_val, dw = arg
                    sv = get_val(src_val, sw)
                    if sv is None:
                        return None
                    if op in ("trunc", "zext", "bitcast"):
                        env[dst_ssa] = sv & _mask(dw)
                    elif op == "sext":
                        env[dst_ssa] = _to_signed(sv, sw) & _mask(dw)
                    else:
                        return None
                elif kind == "select":
                    dst_ssa, cond, w, v1, v2 = arg
                    vc = get_val(cond, 1)
                    if vc is None:
                        return None
                    vt = get_val(v1 if vc else v2, w)
                    if vt is None:
                        return None
                    env[dst_ssa] = vt
                elif kind == "freeze":
                    dst_ssa, w, src_val = arg
                    sv = get_val(src_val, w)
                    if sv is None:
                        return None
                    env[dst_ssa] = sv
                elif kind == "store":
                    sv = get_val(arg, 8)
                    if sv is None:
                        return None
                    stored_byte = sv & 0xFF
                elif kind == "br_uncond":
                    nxt = arg
                    if cur == latch and nxt == hdr:
                        acc_next = None
                        if acc_phi is not None:
                            w = _parse_int_width(acc_phi.ty)
                            assert w is not None
                            acc_next = get_val(acc_phi.incomings[latch], w)
                            if acc_next is None:
                                return None
                        return ("continue", None, stored_byte, acc_next)
                    if nxt not in body_set:
                        return ("early_exit", nxt, stored_byte, None)
                    prev, cur = cur, nxt
                    jumped = True
                    break
                elif kind == "br_cond":
                    cond, t_lbl, f_lbl = arg
                    vc = get_val(cond, 1)
                    if vc is None:
                        return None
                    nxt = t_lbl if vc else f_lbl
                    if cur == latch and nxt == hdr:
                        acc_next = None
                        if acc_phi is not None:
                            w = _parse_int_width(acc_phi.ty)
                            assert w is not None
                            acc_next = get_val(acc_phi.incomings[latch], w)
                            if acc_next is None:
                                return None
                        return ("continue", None, stored_byte, acc_next)
                    if nxt not in body_set:
                        return ("early_exit", nxt, stored_byte, None)
                    prev, cur = cur, nxt
                    jumped = True
                    break
                elif kind == "switch":
                    w, val_tok, def_lbl, cases = arg
                    vv = get_val(val_tok, w)
                    if vv is None:
                        return None
                    nxt = cases.get(vv, def_lbl)
                    if cur == latch and nxt == hdr:
                        acc_next = None
                        if acc_phi is not None:
                            aw = _parse_int_width(acc_phi.ty)
                            assert aw is not None
                            acc_next = get_val(acc_phi.incomings[latch], aw)
                            if acc_next is None:
                                return None
                        return ("continue", None, stored_byte, acc_next)
                    if nxt not in body_set:
                        return ("early_exit", nxt, stored_byte, None)
                    prev, cur = cur, nxt
                    jumped = True
                    break
            if not jumped:
                return None
        return None

    loc = f"{crate}::{fn_name}@{hdr}" if crate else f"{fn_name}@{hdr}"
    uses_lut = bool(lut_loads)

    # Case A: Parameterized loop (single runtime invariant i8 parameter)
    if param_var is not None:
        # Test across 16 representative param values and all 256 byte values on p in {0, 42, 255}
        # First check scan_until (eq_byte / ne_byte)
        if not has_store and acc_phi is None:
            is_eq = True
            is_ne = True
            for pv in (0, 1, 10, 65, 128, 255):
                for bv in range(256):
                    r = eval_one(bv, pv, 0)
                    if r is None:
                        return None
                    exited = r[0] == "early_exit"
                    if exited != (bv == pv):
                        is_eq = False
                    if exited != (bv != pv):
                        is_ne = False
                    if not is_eq and not is_ne:
                        return None
            pkind = "eq_byte" if is_eq else "ne_byte"
            return LoopSpec(
                kind="scan_until",
                param_kind=pkind,
                direction=direction,
                location=loc,
                crate=crate,
                function=fn_name,
                header_block=hdr,
                loop_blocks=tuple(body_labels),
                uses_global_lut=uses_lut,
            )
        if acc_phi is not None and not has_store:
            is_eq = True
            is_ne = True
            for pv in (0, 10, 65, 255):
                for bv in range(256):
                    r0 = eval_one(bv, pv, 0)
                    r1 = eval_one(bv, pv, 17)
                    if r0 is None or r1 is None or r0[0] != "continue" or r1[0] != "continue":
                        return None
                    d0 = r0[3]
                    d1 = r1[3] - 17
                    if d0 != d1 or d0 not in (0, 1):
                        return None
                    if (d0 == 1) != (bv == pv):
                        is_eq = False
                    if (d0 == 1) != (bv != pv):
                        is_ne = False
                    if not is_eq and not is_ne:
                        return None
            return LoopSpec(
                kind="count_match",
                param_kind="eq_byte" if is_eq else "ne_byte",
                direction=direction,
                location=loc,
                crate=crate,
                function=fn_name,
                header_block=hdr,
                loop_blocks=tuple(body_labels),
                uses_global_lut=uses_lut,
            )
        if has_store and acc_phi is None:
            is_xor = True
            for pv in (0, 0x5A, 0xFF):
                for bv in range(256):
                    r = eval_one(bv, pv, 0)
                    if r is None or r[0] != "continue" or r[2] != (bv ^ pv):
                        is_xor = False
                        break
                if not is_xor:
                    break
            if is_xor:
                return LoopSpec(
                    kind="lane_map",
                    param_kind="xor_byte",
                    direction=direction,
                    location=loc,
                    crate=crate,
                    function=fn_name,
                    header_block=hdr,
                    loop_blocks=tuple(body_labels),
                    uses_global_lut=uses_lut,
                )
        return None

    # Case B: Fully static 256-byte symbolic lifting (evaluate ALL 256 byte inputs!)
    outcomes: List[str] = []
    exit_labels: Set[str] = set()
    stored_vals: List[Optional[int]] = []
    acc_vals_0: List[Optional[int]] = []

    for b in range(256):
        r = eval_one(b, 0, 0)
        if r is None:
            return None
        outcome, ex_lbl, s_byte, a_next = r
        outcomes.append(outcome)
        if ex_lbl is not None:
            exit_labels.add(ex_lbl)
        stored_vals.append(s_byte)
        acc_vals_0.append(a_next)

    n_exit = sum(1 for o in outcomes if o == "early_exit")

    # 1. Pure early-exit scan (scan_until)
    if n_exit > 0 and n_exit < 256 and not has_store and acc_phi is None:
        stop_bits = 0
        for b in range(256):
            if outcomes[b] == "early_exit":
                stop_bits |= 1 << b
        return LoopSpec(
            kind="scan_until",
            predicate=BytePredicate(stop_bits),
            direction=direction,
            location=loc,
            crate=crate,
            function=fn_name,
            header_block=hdr,
            loop_blocks=tuple(body_labels),
            uses_global_lut=uses_lut,
            metadata={
                "single_early_exit": len(exit_labels) == 1,
                "exit_targets": sorted(exit_labels),
                "num_blocks": len(body_labels),
            },
        )

    # 2. Early-exit scan-and-copy / scan-and-transform (scan_and_copy)
    if n_exit > 0 and n_exit < 256 and has_store and acc_phi is None:
        # Soundness: store MUST happen on every continue byte, and MUST NOT happen on early-exit bytes!
        stop_bits = 0
        table = [0] * 256
        for b in range(256):
            if outcomes[b] == "early_exit":
                if stored_vals[b] is not None:
                    return None
                stop_bits |= 1 << b
                table[b] = b
            else:
                if stored_vals[b] is None:
                    return None
                table[b] = stored_vals[b]
        return LoopSpec(
            kind="scan_and_copy",
            predicate=BytePredicate(stop_bits),
            transform=ByteTransform(tuple(table)),
            direction=direction,
            location=loc,
            crate=crate,
            function=fn_name,
            header_block=hdr,
            loop_blocks=tuple(body_labels),
            uses_global_lut=uses_lut,
            metadata={
                "single_early_exit": len(exit_labels) == 1,
                "is_identity_copy": all(table[b] == b for b in range(256) if not ((stop_bits >> b) & 1)),
                "num_blocks": len(body_labels),
            },
        )

    # 3. Pure lane-wise byte transform (lane_map)
    if n_exit == 0 and has_store and acc_phi is None:
        if any(v is None for v in stored_vals):
            return None
        tbl = tuple(int(v) for v in stored_vals)
        return LoopSpec(
            kind="lane_map",
            transform=ByteTransform(tbl),
            direction=direction,
            location=loc,
            crate=crate,
            function=fn_name,
            header_block=hdr,
            loop_blocks=tuple(body_labels),
            uses_global_lut=uses_lut,
            metadata={"num_blocks": len(body_labels)},
        )

    # 4. Count-match or lane-wise reduction (count_match / lane_reduce)
    if n_exit == 0 and not has_store and acc_phi is not None:
        aw = _parse_int_width(acc_phi.ty)
        assert aw is not None
        am = _mask(aw)
        # Verify reduction algebraic law against 3 distinct acc_init values!
        probe_inits = [0x13 & am, 0xA5 & am, 0x55 & am]
        probe_results: List[List[int]] = []
        for a0 in probe_inits:
            row = []
            for b in range(256):
                r = eval_one(b, 0, a0)
                if r is None or r[0] != "continue" or r[3] is None:
                    return None
                row.append(r[3])
            probe_results.append(row)

        # Check ADD: f(a, b) == (a + g(b)) & am
        g_add = [int(v) for v in acc_vals_0]  # since acc_init = 0
        if all(
            probe_results[k][b] == ((probe_inits[k] + g_add[b]) & am)
            for k in range(len(probe_inits))
            for b in range(256)
        ):
            if all(v in (0, 1) for v in g_add):
                bits = 0
                for b, v in enumerate(g_add):
                    if v == 1:
                        bits |= 1 << b
                if 0 < bits < ((1 << 256) - 1):
                    return LoopSpec(
                        kind="count_match",
                        predicate=BytePredicate(bits),
                        direction=direction,
                        location=loc,
                        crate=crate,
                        function=fn_name,
                        header_block=hdr,
                        loop_blocks=tuple(body_labels),
                        uses_global_lut=uses_lut,
                        metadata={"acc_width": aw, "num_blocks": len(body_labels)},
                    )
            elif all(0 <= v <= 255 for v in g_add):
                return LoopSpec(
                    kind="lane_reduce",
                    transform=ByteTransform(tuple(g_add)),
                    reduce_op="add",
                    direction=direction,
                    location=loc,
                    crate=crate,
                    function=fn_name,
                    header_block=hdr,
                    loop_blocks=tuple(body_labels),
                    uses_global_lut=uses_lut,
                    metadata={"acc_width": aw, "num_blocks": len(body_labels)},
                )

        # Check XOR / OR / AND over 8-bit values
        if all(0 <= v <= 255 for v in g_add):
            for op_name, op_fn in (
                ("xor", lambda a, g: (a ^ g) & am),
                ("or", lambda a, g: (a | g) & am),
            ):
                if all(
                    probe_results[k][b] == op_fn(probe_inits[k], g_add[b])
                    for k in range(len(probe_inits))
                    for b in range(256)
                ):
                    return LoopSpec(
                        kind="lane_reduce",
                        transform=ByteTransform(tuple(g_add)),
                        reduce_op=op_name,
                        direction=direction,
                        location=loc,
                        crate=crate,
                        function=fn_name,
                        header_block=hdr,
                        loop_blocks=tuple(body_labels),
                        uses_global_lut=uses_lut,
                        metadata={"acc_width": aw, "num_blocks": len(body_labels)},
                    )

        # Check AND: probe with acc_init = am (all ones) to extract g(b)
        g_and = []
        for b in range(256):
            r = eval_one(b, 0, am)
            if r is None or r[0] != "continue" or r[3] is None:
                return None
            g_and.append(r[3])
        if all(0 <= v <= 255 for v in g_and) and all(
            probe_results[k][b] == (probe_inits[k] & g_and[b])
            for k in range(len(probe_inits))
            for b in range(256)
        ):
            return LoopSpec(
                kind="lane_reduce",
                transform=ByteTransform(tuple(g_and)),
                reduce_op="and",
                direction=direction,
                location=loc,
                crate=crate,
                function=fn_name,
                header_block=hdr,
                loop_blocks=tuple(body_labels),
                uses_global_lut=uses_lut,
                metadata={"acc_width": aw, "num_blocks": len(body_labels)},
            )

    return None


# ---------------------------------------------------------------------------
# Module-Level Entry Points
# ---------------------------------------------------------------------------

_FN_NAME_RE = re.compile(r"@([^\s(]+)\(")


def lift_loops_from_llvm_ir(
    ir_text: str,
    *,
    crate: str = "",
    forward_only: bool = False,
) -> List[LoopSpec]:
    """Lift all canonical byte-loop specifications from an LLVM-23 IR module."""
    global_tables = parse_constant_byte_globals(ir_text)
    lifted: List[LoopSpec] = []

    chunks = ir_text.split("\ndefine ")
    # Also handle IR that starts directly with "define " on line 1
    if chunks[0].lstrip().startswith("define "):
        first = chunks[0].lstrip()[len("define ") :]
        fn_chunks = [first] + chunks[1:]
    else:
        fn_chunks = chunks[1:]

    for fn_txt in fn_chunks:
        if "load i8, ptr" not in fn_txt:
            continue
        brace = fn_txt.find("{")
        if brace < 0:
            continue
        sig = fn_txt[:brace]
        m_fn = _FN_NAME_RE.search(sig)
        fn_name = m_fn.group(1) if m_fn else "<anon>"
        body = fn_txt[brace + 1 :]
        order, blocks = parse_function_blocks(body)
        if not order:
            continue
        loops = find_natural_inner_loops(order, blocks)
        for hdr, latch, body_labels in loops:
            spec = _try_lift_loop(
                hdr,
                latch,
                body_labels,
                blocks,
                global_tables,
                crate=crate,
                fn_name=fn_name,
            )
            if spec is not None:
                if forward_only and spec.direction != "forward":
                    continue
                lifted.append(spec)
    return lifted


def lift_loops_from_ll_file(
    path: Path | str,
    *,
    crate: str = "",
    forward_only: bool = False,
) -> List[LoopSpec]:
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="ignore")
    return lift_loops_from_llvm_ir(text, crate=crate, forward_only=forward_only)
