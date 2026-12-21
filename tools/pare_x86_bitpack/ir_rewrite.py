"""General LLVM-23 IR Symbolic Lifter, Soundness Validator & Guarded Rewriter (`pare_x86_bitpack`).

Matches `tools/pare_x86_math_synth/ir_rewrite.py`:
  * `rewrite(text) -> (new_text, sites, specs, rejected)`
  * Zero hardcoding of crate names, function names, or magic encodings: symbolically
    lifts arbitrary pure `u8 -> Option<k-bit>` maps, `2^k`-entry output alphabets,
    and 8x8 GF(2) affine bit-permutations directly from LLVM-23 SSA IR (including
    LLVM-23 unrolled loops of factor `U in {1, 2, 4, 8}`, SLP `<N x i8>` vectors,
    `xor %i, -k` reversed indexing, and validating 2-block early-exit loops!) and
    PROVES equivalence via dual-solver Bitwuzla+Z3 `UNSAT`!
  * Fable-grade IR soundness hardening (M1, M2, M3, M4, M5, M6, M12, S1L):
      - Exact GEP element size == load/store width; synchronized IV step == unroll
        factor `U` covering every contiguous lane `0..U-1` with zero gaps (M1, M2, M5).
      - Immutable, non-interposable constant LUT globals at exact offset 0 (M3).
      - Explicit runtime overlap guard on every rewrite; never trusts per-iteration
        `!noalias` scopes (M4).
      - Full transitive x86-64 target-feature implication closure per function (M12).
      - Rejects volatile/atomic ops, side-effecting calls, unexpected stores, and
        latch loads that could add reads (S1L).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import z3 as z

from .proof import (
    Reject,
    induction_disjoint,
    prove,
    synth,
)
from .synth import (
    INVALID_CODE,
    BitPackSpec,
    BitPermSpec,
    BitSpec,
    BitUnpackSpec,
    gf2_affine_from_table,
)


# ===========================================================================
# Transitive x86-64 Feature Implication Closure (Fixes Fable M12!)
# ===========================================================================

_FEATURE_IMPLIES: Dict[str, Tuple[str, ...]] = {
    "sse2": ("sse",),
    "sse3": ("sse2",),
    "ssse3": ("sse3",),
    "sse4.1": ("ssse3",),
    "sse4.2": ("sse4.1",),
    "avx": ("sse4.2",),
    "avx2": ("avx",),
    "avx512f": ("avx2",),
    "gfni": ("sse2",),
}

_CPU_DEFAULT_FEATURES: Dict[str, Tuple[str, ...]] = {
    "haswell": ("avx2", "bmi", "bmi2"),
    "broadwell": ("avx2", "bmi", "bmi2"),
    "skylake": ("avx2", "bmi", "bmi2"),
    "icelake-client": ("avx2", "bmi", "bmi2", "gfni"),
    "icelake-server": ("avx2", "bmi", "bmi2", "gfni"),
    "tigerlake": ("avx2", "bmi", "bmi2", "gfni"),
    "alderlake": ("avx2", "bmi", "bmi2", "gfni"),
    "raptorlake": ("avx2", "bmi", "bmi2", "gfni"),
    "sapphirerapids": ("avx2", "bmi", "bmi2", "gfni"),
    "znver4": ("avx2", "bmi", "bmi2", "gfni"),
    "znver5": ("avx2", "bmi", "bmi2", "gfni"),
}


def compute_effective_features(attr_text: str) -> Set[str]:
    """Compute exact effective x86-64 feature set with transitive implication & negation closure (M12)."""
    enabled: Set[str] = set()
    disabled: Set[str] = set()

    m_cpu = re.search(r'"target-cpu"="([^"]+)"', attr_text)
    if m_cpu:
        for f in _CPU_DEFAULT_FEATURES.get(m_cpu.group(1), ()):
            enabled.add(f)

    m_ft = re.search(r'"target-features"="([^"]+)"', attr_text)
    if m_ft:
        for tok in m_ft.group(1).split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok.startswith("+"):
                enabled.add(tok[1:])
                disabled.discard(tok[1:])
            elif tok.startswith("-"):
                disabled.add(tok[1:])
                enabled.discard(tok[1:])

    changed = True
    while changed:
        changed = False
        for f in list(enabled):
            for req in _FEATURE_IMPLIES.get(f, ()):
                if req not in enabled and req not in disabled:
                    enabled.add(req)
                    changed = True

    changed = True
    while changed:
        changed = False
        for a, reqs in _FEATURE_IMPLIES.items():
            if any(r in disabled for r in reqs) and a not in disabled:
                disabled.add(a)
                enabled.discard(a)
                changed = True

    return enabled - disabled


# ===========================================================================
# Constant Global Table Parser (Fable M3 Hardened!)
# ===========================================================================

_INTERPOSABLE_LINKAGES = frozenset({
    "weak", "weak_odr", "linkonce", "linkonce_odr", "common",
    "extern_weak", "available_externally", "appending",
    "external", "externally_initialized", "thread_local",
    "dllimport", "dso_preemptable",
})

_RE_GLOBAL_LINE = re.compile(r"^(@[-a-zA-Z$._0-9]+)\s*=\s*(.+)$", re.MULTILINE)
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _parse_llvm_cstr(escaped: str) -> Optional[bytes]:
    """Parse LLVM IR `c"..."` literal, properly unescaping `\\\\` and `\\XX` (B4 fix)."""
    out = bytearray()
    i = 0
    n = len(escaped)
    while i < n:
        ch = escaped[i]
        if ch == "\\":
            if i + 1 >= n:
                return None
            if escaped[i + 1] == "\\":
                out.append(0x5C)
                i += 2
                continue
            if i + 2 < n and escaped[i + 1] in _HEX_DIGITS and escaped[i + 2] in _HEX_DIGITS:
                out.append(int(escaped[i + 1 : i + 3], 16))
                i += 3
                continue
            return None
        code = ord(ch)
        if code >= 0x80:
            return None
        out.append(code)
        i += 1
    return bytes(out)


def parse_immutable_byte_globals(ir_text: str) -> Dict[str, bytes]:
    """Extract ONLY immutable, non-interposable byte-array constant globals (M3 / B4 / B7 fix)."""
    globals_map: Dict[str, bytes] = {}
    for m in _RE_GLOBAL_LINE.finditer(ir_text):
        gname = m.group(1)
        rhs = m.group(2)
        if " constant " not in f" {rhs} ":
            continue
        prefix = rhs.split("constant", 1)[0]
        tokens = set(prefix.split())
        if tokens & _INTERPOSABLE_LINKAGES:
            continue
        if not (tokens & {"private", "internal", "unnamed_addr", "local_unnamed_addr"}):
            continue
        after = rhs.split("constant", 1)[1].strip()
        m_c = re.match(r"^(?:<\{\s*)?\[(\d+)\s+x\s+i8\]\s+c\"([^\"]*)\"", after)
        if m_c:
            expected_n = int(m_c.group(1))
            data = _parse_llvm_cstr(m_c.group(2))
            if data is not None and len(data) == expected_n and expected_n in (2, 4, 16, 64, 128, 256):
                globals_map[gname] = data
            continue
        m_arr = re.match(r"^\[(\d+)\s+x\s+i8\]\s+\[([^\]]+)\]", after)
        if m_arr:
            expected_n = int(m_arr.group(1))
            if expected_n in (2, 4, 16, 64, 128, 256):
                vals: List[int] = []
                ok = True
                for item in m_arr.group(2).split(","):
                    mi = re.fullmatch(r"\s*i8\s+(-?\d+)\s*", item)
                    if not mi:
                        ok = False
                        break
                    vals.append(int(mi.group(1)) & 0xFF)
                if ok and len(vals) == expected_n:
                    globals_map[gname] = bytes(vals)
            continue
        m_rust = re.match(
            r"^<\{\s*\[(\d+)\s+x\s+i8\]\s*\}>\s*<\{\s*\[\1\s+x\s+i8\]\s+c\"([^\"]*)\"\s*\}>",
            after,
        )
        if m_rust:
            expected_n = int(m_rust.group(1))
            data = _parse_llvm_cstr(m_rust.group(2))
            if data is not None and len(data) == expected_n and expected_n in (2, 4, 16, 64, 128, 256):
                globals_map[gname] = data
            continue
    return globals_map


# ===========================================================================
# LLVM-23 Module / Function / BasicBlock Parser
# ===========================================================================

NAME = r"[-a-zA-Z$._0-9]+"
V = "%" + NAME
G = "@" + NAME
A = rf"(?:{V}|-?\d+|true|false|poison|undef)"


@dataclass
class _Block:
    label: str
    lines: List[str]
    start_line: int
    end_line: int


@dataclass
class _Function:
    name: str
    header: str
    attr_group: Optional[str]
    params: List[Tuple[str, str]]
    blocks: Dict[str, _Block]
    block_order: List[str]
    start_idx: int
    end_idx: int
    raw_lines: List[str]


def _parse_attr_groups(ir_text: str) -> Dict[str, str]:
    groups: Dict[str, str] = {}
    for m in re.finditer(r"^attributes\s+(#\d+)\s*=\s*\{([^}]*)\}", ir_text, re.MULTILINE):
        groups[m.group(1)] = m.group(2)
    return groups


def _parse_functions(lines: List[str]) -> List[_Function]:
    funcs: List[_Function] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if ln.startswith("define "):
            start = i
            j = i + 1
            while j < n and lines[j] != "}":
                j += 1
            if j >= n:
                break
            header = ln
            m_name = re.search(r"@([^( \t]+)\(", header)
            m_attr = re.search(r"(#\d+)\b[^{]*\{", header)
            if m_name:
                p_start = header.find("(", m_name.start())
                p_end = header.rfind(")")
                params: List[Tuple[str, str]] = []
                if p_start != -1 and p_end > p_start:
                    for p in header[p_start + 1 : p_end].split(","):
                        toks = p.strip().split()
                        if len(toks) >= 2 and toks[-1].startswith("%"):
                            params.append((toks[0], toks[-1]))
                blocks: Dict[str, _Block] = {}
                order: List[str] = []
                # An implicit entry consumes the slot immediately preceding
                # the first numbered result or block. PHIs refer to that ID.
                cur_lbl = "entry"
                for raw in lines[start + 1 : j]:
                    slot = re.match(r"^(?:  %(\d+) = |(\d+):)", raw)
                    if slot:
                        cur_lbl = str(int(slot[1] or slot[2]) - 1)
                        break
                cur_lines: List[str] = []
                cur_start = start + 1
                for k in range(start + 1, j):
                    raw_k = lines[k]
                    s = raw_k.strip()
                    # LLVM use-list permutations are serialization directives,
                    # not SSA users. Treating one as a live-out can invent
                    # a bogus i64 exit PHI for a pointer induction variable.
                    if not s or s.startswith((";", "uselistorder ")):
                        continue
                    m_lbl = re.match(rf"^({NAME}):(?:\s*;.*)?$", raw_k)
                    if m_lbl:
                        if cur_lines or cur_lbl in blocks:
                            blocks[cur_lbl] = _Block(cur_lbl, cur_lines, cur_start, k)
                            if cur_lbl not in order:
                                order.append(cur_lbl)
                        cur_lbl = m_lbl.group(1)
                        cur_lines = []
                        cur_start = k + 1
                    else:
                        cur_lines.append(s)
                if cur_lines or cur_lbl not in blocks:
                    blocks[cur_lbl] = _Block(cur_lbl, cur_lines, cur_start, j)
                    if cur_lbl not in order:
                        order.append(cur_lbl)
                funcs.append(
                    _Function(
                        name=m_name.group(1),
                        header=header,
                        attr_group=m_attr.group(1) if m_attr else None,
                        params=params,
                        blocks=blocks,
                        block_order=order,
                        start_idx=start,
                        end_idx=j,
                        raw_lines=lines[start : j + 1],
                    )
                )
            i = j + 1
        else:
            i += 1
    return funcs


def _strip_meta(stmt: str) -> str:
    idx = stmt.find(", !")
    if idx != -1:
        return stmt[:idx].strip()
    return stmt.strip()


# Exact callee-symbol matchers for allowed calls (B5 fix: NEVER substring-match!)
_RE_IGNORABLE_VOID_CALL = re.compile(
    r"^(?:(?:tail|musttail|notail)\s+)?call\s+void\s+"
    r"@llvm\.(?:assume|experimental\.noalias\.scope\.decl|"
    r"lifetime\.(?:start|end)\.[a-zA-Z0-9_.]+|"
    r"dbg\.[a-zA-Z0-9_.]+)\("
)

_RE_PURE_BIT_CALL_RHS_SINGLE = re.compile(
    r"^(?:tail\s+)?call\s+(?:noundef\s+)?(?:i8|<\d+\s+x\s+i8>)\s+"
    r"@llvm\.(?:bitreverse\.(?:i8|v\d+i8)|fshl\.i8|fshr\.i8|vector\.reduce\.(?:or|xor)\.v\d+i8)\("
)

_RE_PURE_BIT_CALL_RHS_SCALAR = re.compile(
    r"^(?:tail\s+)?call\s+(?:noundef\s+)?i8\s+"
    r"@llvm\.(?:bitreverse\.i8|fshl\.i8|fshr\.i8)\("
)


def _is_ignorable_void_call(stmt: str) -> bool:
    return _RE_IGNORABLE_VOID_CALL.match(stmt) is not None


def _is_allowed_call(stmt: str, *, mode: str) -> bool:
    """Verify exact callee symbol for any `call` statement (`invoke` is always rejected)."""
    if _is_ignorable_void_call(stmt):
        return True
    if mode == "none":
        return False
    m_as = re.fullmatch(rf"{V}\s*=\s*(.+)", stmt)
    if not m_as:
        return False
    rhs = m_as.group(1)
    if mode == "single":
        return _RE_PURE_BIT_CALL_RHS_SINGLE.match(rhs) is not None
    if mode == "scalar":
        return _RE_PURE_BIT_CALL_RHS_SCALAR.match(rhs) is not None
    return False


def _z_and(terms: Sequence[z.BoolRef]) -> z.BoolRef:
    """SMT-LIB2-safe conjunction: avoids unary `(and x)` rejected by Bitwuzla (B8 fix)."""
    if not terms:
        return z.BoolVal(True)
    if len(terms) == 1:
        return terms[0]
    return z.And(*terms)


def _z_or(terms: Sequence[z.BoolRef]) -> z.BoolRef:
    """SMT-LIB2-safe disjunction: avoids unary `(or x)` rejected by Bitwuzla (B8 fix)."""
    if not terms:
        return z.BoolVal(False)
    if len(terms) == 1:
        return terms[0]
    return z.Or(*terms)


# ===========================================================================
# Symbolic SSA Evaluator for Pure Scalar & SLP `<N x i8>` Loop Bodies
# ===========================================================================


def _bv_const(tok: str, bits: int) -> Optional[z.BitVecRef]:
    if tok == "true":
        return z.BitVecVal(1, 1)
    if tok == "false":
        return z.BitVecVal(0, 1)
    if re.fullmatch(r"-?\d+", tok):
        return z.BitVecVal(int(tok) & ((1 << bits) - 1), bits)
    return None


def _parse_vec_i8_const(tok: str, n: int) -> Optional[List[z.BitVecRef]]:
    tok = tok.strip()
    if tok == "zeroinitializer":
        return [z.BitVecVal(0, 8)] * n
    m_sp = re.fullmatch(r"splat\s*\(\s*i8\s+(-?\d+)\s*\)", tok)
    if m_sp:
        return [z.BitVecVal(int(m_sp.group(1)) & 0xFF, 8)] * n
    if tok.startswith("<") and tok.endswith(">"):
        parts = tok[1:-1].split(",")
        if len(parts) != n:
            return None
        out = []
        for p in parts:
            mi = re.fullmatch(r"\s*i8\s+(-?\d+)\s*", p)
            if not mi:
                return None
            out.append(z.BitVecVal(int(mi.group(1)) & 0xFF, 8))
        return out
    return None


def _eval_lut_read(table: bytes, idx_bv: z.BitVecRef) -> Tuple[z.BitVecRef, z.BoolRef]:
    tlen = len(table)
    w = idx_bv.size()
    if w > 64 or (1 << w) < tlen:
        raise Reject(f"lut index width i{w} narrower than table size {tlen}")
    # Follow exact LLVM GEP semantics: indices narrower than pointer width (i64) are sign-extended!
    idx64 = idx_bv if w == 64 else z.SignExt(64 - w, idx_bv)
    in_bounds = z.ULT(idx64, z.BitVecVal(tlen, 64))
    by_val: Dict[int, List[int]] = {}
    for i, v in enumerate(table):
        by_val.setdefault(v, []).append(i)
    default_v = max(by_val.keys(), key=lambda v: len(by_val[v]))
    res = z.BitVecVal(default_v, 8)
    for val, keys in by_val.items():
        if val == default_v:
            continue
        cond = _z_or([idx64 == z.BitVecVal(k, 64) for k in keys])
        res = z.If(cond, z.BitVecVal(val, 8), res)
    return res, in_bounds


def _eval_pure_ssa_inst(
    lhs: str,
    rhs: str,
    env: Dict[str, z.BitVecRef],
    vec_env: Dict[str, List[z.BitVecRef]],
    ptr_lut: Dict[str, Tuple[bytes, z.BitVecRef]],
    const_globals: Dict[str, bytes],
) -> Optional[Tuple[Optional[z.BitVecRef], Optional[List[z.BitVecRef]], Optional[z.BoolRef]]]:
    """Symbolically evaluate one pure scalar or `<N x i8>` LLVM SSA op.

    Returns `(scalar_bv_or_None, vec_bvs_or_None, optional_bounds_cond)` or `None`.
    """
    rhs = _strip_meta(rhs)
    if "volatile" in rhs or "atomic" in rhs:
        return None

    def _get(tok: str, bits: int) -> Optional[z.BitVecRef]:
        if tok in env:
            v = env[tok]
            return v if v.size() == bits else None
        return _bv_const(tok, bits)

    def _get_vec(tok: str, n: int) -> Optional[List[z.BitVecRef]]:
        tok = tok.strip()
        if tok in vec_env and len(vec_env[tok]) == n:
            return vec_env[tok]
        return _parse_vec_i8_const(tok, n)

    # 1. Scalar binary ops
    m_bin = re.fullmatch(
        rf"(and|or|xor|shl|lshr|ashr|add|sub|mul)\s+(?:(?:nuw|nsw|exact|disjoint)\s+)*i(\d+)\s+({A}),\s*({A})",
        rhs,
    )
    if m_bin:
        op, bits_s, a_s, b_s = m_bin.groups()
        bits = int(bits_s)
        a, b = _get(a_s, bits), _get(b_s, bits)
        if a is None or b is None:
            return None
        ops = {
            "and": lambda x, y: x & y, "or": lambda x, y: x | y, "xor": lambda x, y: x ^ y,
            "add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y,
            "shl": lambda x, y: x << y, "lshr": lambda x, y: z.LShR(x, y), "ashr": lambda x, y: x >> y,
        }
        return (ops[op](a, b), None, None)

    # 2. Vector `<N x i8>` binary ops (for LLVM SLP-vectorized bit-packing!)
    m_vbin = re.fullmatch(
        r"(and|or|xor|shl|lshr|ashr|add|sub)\s+(?:(?:nuw|nsw|exact|disjoint)\s+)*<(\d+)\s+x\s+i8>\s+([^,]+),\s*(.+)",
        rhs,
    )
    if m_vbin:
        op, n_s, a_s, b_s = m_vbin.groups()
        nv = int(n_s)
        va, vb = _get_vec(a_s, nv), _get_vec(b_s, nv)
        if va is None or vb is None:
            return None
        ops = {
            "and": lambda x, y: x & y, "or": lambda x, y: x | y, "xor": lambda x, y: x ^ y,
            "add": lambda x, y: x + y, "sub": lambda x, y: x - y,
            "shl": lambda x, y: x << y, "lshr": lambda x, y: z.LShR(x, y), "ashr": lambda x, y: x >> y,
        }
        return (None, [ops[op](va[i], vb[i]) for i in range(nv)], None)

    # 3. Vector reduction `@llvm.vector.reduce.{or,xor}.vNi8(<N x i8> %v)`
    m_vred = re.fullmatch(
        rf"(?:tail\s+)?call\s+i8\s+@llvm\.vector\.reduce\.(or|xor)\.v(\d+)i8\(<\2\s+x\s+i8>\s+({V})\)",
        rhs,
    )
    if m_vred:
        op, n_s, v_s = m_vred.groups()
        va = _get_vec(v_s, int(n_s))
        if va is None:
            return None
        acc = va[0]
        for x in va[1:]:
            acc = (acc | x) if op == "or" else (acc ^ x)
        return (acc, None, None)

    # 4. Vector `@llvm.bitreverse.vNi8`
    m_vbrev = re.fullmatch(
        rf"(?:tail\s+)?call\s+(?:noundef\s+)?<(\d+)\s+x\s+i8>\s+@llvm\.bitreverse\.v\1i8\(<\1\s+x\s+i8>\s+({V})\)",
        rhs,
    )
    if m_vbrev:
        n_s, v_s = m_vbrev.groups()
        va = _get_vec(v_s, int(n_s))
        if va is None:
            return None
        out = [z.Concat(*reversed([z.Extract(7 - i, 7 - i, lane) for i in range(8)])) for lane in va]
        return (None, out, None)

    # 5. Casts: `zext`, `sext`, `trunc`
    m_cast = re.fullmatch(rf"(zext|sext|trunc)\s+(?:(?:nneg|nuw|nsw)\s+)*i(\d+)\s+({A})\s+to\s+i(\d+)", rhs)
    if m_cast:
        op, sb_s, a_s, db_s = m_cast.groups()
        sb, db = int(sb_s), int(db_s)
        a = _get(a_s, sb)
        if a is None:
            return None
        if op == "zext" and db > sb:
            return (z.ZeroExt(db - sb, a), None, None)
        if op == "sext" and db > sb:
            return (z.SignExt(db - sb, a), None, None)
        if op == "trunc" and db < sb:
            return (z.Extract(db - 1, 0, a), None, None)
        return None

    # 6. `icmp` & `select`
    m_cmp = re.fullmatch(
        rf"icmp\s+(?:samesign\s+)?(eq|ne|ult|ule|ugt|uge|slt|sle|sgt|sge)\s+i(\d+)\s+({A}),\s*({A})",
        rhs,
    )
    if m_cmp:
        pred, bits_s, a_s, b_s = m_cmp.groups()
        bits = int(bits_s)
        a, b = _get(a_s, bits), _get(b_s, bits)
        if a is None or b is None:
            return None
        cond_map = {
            "eq": a == b, "ne": a != b,
            "ult": z.ULT(a, b), "ule": z.ULE(a, b), "ugt": z.UGT(a, b), "uge": z.UGE(a, b),
            "slt": a < b, "sle": a <= b, "sgt": a > b, "sge": a >= b,
        }
        return (z.If(cond_map[pred], z.BitVecVal(1, 1), z.BitVecVal(0, 1)), None, None)

    m_sel = re.fullmatch(rf"select\s+i1\s+({A}),\s*i(\d+)\s+({A}),\s*i\2\s+({A})", rhs)
    if m_sel:
        c_s, bits_s, t_s, f_s = m_sel.groups()
        bits = int(bits_s)
        c, tv, fv = _get(c_s, 1), _get(t_s, bits), _get(f_s, bits)
        if c is None or tv is None or fv is None:
            return None
        return (z.If(c == z.BitVecVal(1, 1), tv, fv), None, None)

    # 7. Scalar bit intrinsics: `bitreverse.i8`, `fshl.i8`, `fshr.i8`
    m_brev = re.fullmatch(rf"(?:tail\s+)?call\s+(?:noundef\s+)?i8\s+@llvm\.bitreverse\.i8\(i8\s+({A})\)", rhs)
    if m_brev:
        a = _get(m_brev.group(1), 8)
        if a is None:
            return None
        bits = [z.Extract(7 - i, 7 - i, a) for i in range(8)]
        return (z.Concat(*reversed(bits)), None, None)

    m_fsh = re.fullmatch(
        rf"(?:tail\s+)?call\s+(?:noundef\s+)?i8\s+@llvm\.(fshl|fshr)\.i8\(i8\s+({A}),\s*i8\s+({A}),\s*i8\s+({A})\)",
        rhs,
    )
    if m_fsh:
        kind, a_s, b_s, sh_s = m_fsh.groups()
        a, b, sh = _get(a_s, 8), _get(b_s, 8), _get(sh_s, 8)
        if a is None or b is None or sh is None:
            return None
        cat = z.Concat(a, b)
        sh_mod = z.ZeroExt(8, sh & z.BitVecVal(7, 8))
        res = z.Extract(15, 8, cat << sh_mod) if kind == "fshl" else z.Extract(7, 0, z.LShR(cat, sh_mod))
        return (res, None, None)

    # 8. Immutable constant LUT GEP (STRICT offset 0 & full index width — M3 / B6!)
    m_lut1 = re.fullmatch(
        rf"getelementptr\s+(?:inbounds\s+)?(?:nuw\s+)?(?:nusw\s+)?i8,\s*ptr\s+({G}),\s*i(\d+)\s+({A})",
        rhs,
    )
    if m_lut1:
        gname, iw_s, idx_s = m_lut1.groups()
        iw = int(iw_s)
        if gname in const_globals and 1 <= iw <= 64 and (1 << iw) >= len(const_globals[gname]):
            idx_bv = _get(idx_s, iw)
            if idx_bv is not None:
                ptr_lut[lhs] = (const_globals[gname], idx_bv)
                return (z.BitVecVal(0, 1), None, None)
        return None

    m_lut2 = re.fullmatch(
        rf"getelementptr\s+(?:inbounds\s+)?(?:nuw\s+)?(?:nusw\s+)?\[(\d+)\s+x\s+i8\],\s*ptr\s+({G}),\s*i64\s+0,\s*i(\d+)\s+({A})",
        rhs,
    )
    if m_lut2:
        n_arr_s, gname, iw_s, idx_s = m_lut2.groups()
        iw = int(iw_s)
        if (
            gname in const_globals
            and len(const_globals[gname]) == int(n_arr_s)
            and 1 <= iw <= 64
            and (1 << iw) >= len(const_globals[gname])
        ):
            idx_bv = _get(idx_s, iw)
            if idx_bv is not None:
                ptr_lut[lhs] = (const_globals[gname], idx_bv)
                return (z.BitVecVal(0, 1), None, None)
        return None

    # 9. Load `i8` from verified immutable constant LUT pointer
    m_ld_lut = re.fullmatch(rf"load\s+i8,\s*ptr\s+({V}),\s*align\s+\d+", rhs)
    if m_ld_lut and m_ld_lut.group(1) in ptr_lut:
        tbl, idx_bv = ptr_lut[m_ld_lut.group(1)]
        val_bv, in_bnd = _eval_lut_read(tbl, idx_bv)
        return (val_bv, None, in_bnd)

    return None


# ===========================================================================
# Single-Block (Unit-Step OR Unrolled U in {1,2,4,8}) & Validating Loop Lifters
# ===========================================================================


@dataclass
class _MatchedLoop:
    func: _Function
    header_lbl: str
    latch_lbl: str
    preheader_lbl: str
    exit_lbl: str
    iv_var: str
    n_var: str
    dst_ptr: str
    src_ptr: str
    spec: BitSpec
    in_stride: int
    out_stride: int
    allow_equal_ptrs: bool
    err_exit_lbl: Optional[str] = None
    iv_next_var: Optional[str] = None
    src_is_end_ptr: bool = False  # True when `src_ptr` is `base + n` (reversed unrolled loop!)
    ptr_iv_mode: Optional[str] = None  # None | "inplace_ptr" | "idx_and_dst_ptr"
    ptr_end_var: Optional[str] = None  # `%end` for pointer-IV or nonzero-start idx
    idx_init_var: Optional[str] = None  # `%start` for nonzero-start idx
    min_trip: int = 8
    step_factor: int = 1


def _parse_single_loop_header(
    fn: _Function,
    header_lbl: str,
    rejected: Counter,
) -> Optional[Tuple[str, str, str, str, Optional[str], str, int, List[str]]]:
    """Parse canonical counted loop `i = 0, U, 2U, ... < n_var` (`U in {1, 2, 4, 8}`).

    Supports BOTH single-IV (`i += U`, `i_next == n`) AND LLVM-23 unrolled dual-IV
    (`iter += U`, `niter += U`, `niter_next == unroll_iter`), STRICTLY requiring
    `step(iter) == step(niter) == U` (closes Fable M2!).
    Returns `(preheader, exit_lbl, iv_var, iv_next, niter_next_or_None, n_var, U, body_lines)`.
    """
    blk = fn.blocks[header_lbl]
    phis: List[Tuple[str, str, str, str, str]] = []
    body_start = 0
    for idx, ln in enumerate(blk.lines):
        m_phi = re.fullmatch(
            rf"({V})\s*=\s*phi\s+i64\s+\[\s*({A}),\s*%({NAME})\s*\],\s*\[\s*({A}),\s*%({NAME})\s*\]",
            _strip_meta(ln),
        )
        if m_phi:
            phis.append(m_phi.groups())
            body_start = idx + 1
        elif "= phi " in ln:
            return None
        else:
            break

    if len(phis) not in (1, 2):
        return None

    # Normalize each PHI to `(var, init_val, preheader, next_var)`
    norm_phis: List[Tuple[str, str, str, str]] = []
    for var, v1, p1, v2, p2 in phis:
        if p1 == header_lbl:
            norm_phis.append((var, v2, p2, v1))
        elif p2 == header_lbl:
            norm_phis.append((var, v1, p1, v2))
        else:
            return None

    preheaders = {x[2] for x in norm_phis}
    if len(preheaders) != 1:
        return None
    preheader = next(iter(preheaders))
    if any(x[1] != "0" for x in norm_phis):
        rejected["nonzero_iv_init"] += 1
        return None

    if not blk.lines:
        return None
    term = _strip_meta(blk.lines[-1])
    m_br = re.fullmatch(rf"br\s+i1\s+({V}),\s*label\s+%({NAME}),\s*label\s+%({NAME})", term)
    if not m_br:
        return None
    cond_var, t_lbl, f_lbl = m_br.groups()
    if t_lbl == header_lbl:
        exit_lbl, cont_on_true = f_lbl, True
    elif f_lbl == header_lbl:
        exit_lbl, cont_on_true = t_lbl, False
    else:
        return None

    body_lines = blk.lines[body_start:-1]

    # Find step for every PHI and find the exit comparison variable
    steps: Dict[str, int] = {}
    exit_iv_next: Optional[str] = None
    exit_pred: Optional[str] = None
    n_var: Optional[str] = None
    phi_next_set = {x[3] for x in norm_phis}

    for ln in body_lines:
        s = _strip_meta(ln)
        for var, _init, _pre, nxt in norm_phis:
            m_st = re.fullmatch(
                rf"{re.escape(nxt)}\s*=\s*add\s+(?:(?:nuw|nsw)\s+)*i64\s+{re.escape(var)},\s*(\d+)",
                s,
            )
            if m_st:
                steps[var] = int(m_st.group(1))
        m_ec = re.fullmatch(
            rf"{re.escape(cond_var)}\s*=\s*icmp\s+(?:samesign\s+)?(eq|ne|ult)\s+i64\s+({V}),\s*({A})",
            s,
        )
        if m_ec:
            pred, lhs_c, rhs_c = m_ec.groups()
            if pred == "eq" and not cont_on_true:
                if lhs_c in phi_next_set:
                    exit_iv_next, n_var, exit_pred = lhs_c, rhs_c, pred
                elif rhs_c in phi_next_set:
                    exit_iv_next, n_var, exit_pred = rhs_c, lhs_c, pred
            elif pred == "ne" and cont_on_true:
                if lhs_c in phi_next_set:
                    exit_iv_next, n_var, exit_pred = lhs_c, rhs_c, pred
                elif rhs_c in phi_next_set:
                    exit_iv_next, n_var, exit_pred = rhs_c, lhs_c, pred
            elif pred == "ult" and cont_on_true and lhs_c in phi_next_set:
                exit_iv_next, n_var, exit_pred = lhs_c, rhs_c, pred

    if len(steps) != len(norm_phis) or exit_iv_next is None or n_var is None:
        rejected["non_unit_step_or_exit"] += 1
        return None

    # STRICT Fable M2 check: ALL IVs MUST have identical step U in {1, 2, 4, 8}!
    unique_steps = set(steps.values())
    if len(unique_steps) != 1:
        rejected["mismatched_dual_iv_steps"] += 1
        return None
    u_factor = next(iter(unique_steps))
    if u_factor not in (1, 2, 4, 8):
        rejected["unsupported_step_factor"] += 1
        return None
    # B3 fix: `i_next < n` with step U > 1 executes ceil(n / U) iterations and exits at ceil(n / U) * U!
    if exit_pred == "ult" and u_factor != 1:
        rejected["ult_exit_with_unroll"] += 1
        return None

    # Pick the primary data-indexing IV (if 2 PHIs, the one that is NOT the exit-only niter, or first)
    if len(norm_phis) == 1:
        iv_var, _, _, iv_next = norm_phis[0]
        niter_next = None
    else:
        p0, p1 = norm_phis
        if p1[3] == exit_iv_next:
            iv_var, _, _, iv_next = p0
            niter_next = p1[3]
        else:
            iv_var, _, _, iv_next = p1
            niter_next = p0[3]

    return (preheader, exit_lbl, iv_var, iv_next, niter_next, n_var, u_factor, body_lines)


def _try_lift_single_block_loop(
    fn: _Function,
    header_lbl: str,
    const_globals: Dict[str, bytes],
    feats: Set[str],
    rejected: Counter,
) -> Optional[_MatchedLoop]:
    """Symbolically lift a single-block loop (unit-step OR unrolled U in {1,2,4,8}) into Family A/B/C."""
    parsed = _parse_single_loop_header(fn, header_lbl, rejected)
    if parsed is None:
        return None
    preheader, exit_lbl, iv_var, iv_next, niter_next, n_var, u_factor, body_lines = parsed

    if "avx2" not in feats and "bmi2" not in feats:
        rejected["missing_target_features"] += 1
        return None

    for ln in body_lines:
        s = _strip_meta(ln)
        if "volatile" in s or "atomic" in s:
            rejected["volatile_or_atomic"] += 1
            return None
        if " call " in f" {s} " or " invoke " in f" {s} ":
            if not _is_allowed_call(s, mode="single"):
                rejected["unsupported_call"] += 1
                return None

    # Scan preheader (and its immediate predecessors) for `%nm1 = n - 1` and `%end = gep i8, ptr %src, i64 %n`
    n_minus_1_vars: Set[str] = set()
    end_ptr_bases: Dict[str, str] = {}  # end_ptr -> orig_base_ptr
    for blk_l in fn.block_order:
        if blk_l == header_lbl:
            break
        for pln in fn.blocks[blk_l].lines:
            ps = _strip_meta(pln)
            m_nm1 = re.fullmatch(
                rf"({V})\s*=\s*(?:add\s+(?:(?:nuw|nsw)\s+)*i64\s+{re.escape(n_var)},\s*-1|sub\s+(?:(?:nuw|nsw)\s+)*i64\s+{re.escape(n_var)},\s*1)",
                ps,
            )
            if m_nm1:
                n_minus_1_vars.add(m_nm1.group(1))
            m_ep = re.fullmatch(
                rf"({V})\s*=\s*getelementptr\s+(?:inbounds\s+)?(?:nuw\s+)?(?:nusw\s+)?i8,\s*ptr\s+({V}),\s*i64\s+({V})",
                ps,
            )
            if m_ep:
                end_ptr_bases[m_ep.group(1)] = m_ep.group(2)

    # Track index expressions relative to `iv_var`:
    #   ("fwd", scale, off) -> `scale * iv_var + off`
    #   ("rev", 1, neg_off) -> `n - neg_off - iv_var` (so neg_off = 1 means `n - 1 - iv`, 2 means `n - 2 - iv`, ...)
    idx_exprs: Dict[str, Tuple[str, int, int]] = {iv_var: ("fwd", 1, 0)}
    buf_ptrs: Dict[str, Tuple[str, str, int, int, bool]] = {}  # ptr -> (base, kind, scale, off, is_end_ptr)
    # src_loads: (val_var, base_ptr, kind, scale, off, vec_width, is_end_ptr)
    src_loads: List[Tuple[str, str, str, int, int, int, bool]] = []
    # dst_stores: (val_tok, base_ptr, scale, off, width_bytes)
    dst_stores: List[Tuple[str, str, int, int, int]] = []
    pure_stmts: List[Tuple[str, str]] = []

    skip_assigns = {iv_next}
    if niter_next is not None:
        skip_assigns.add(niter_next)

    saw_store = False
    load_after_store = False

    for ln in body_lines:
        s = _strip_meta(ln)
        if _is_ignorable_void_call(s):
            continue

        # Store instruction (i8/i16/i32/i64)
        m_st = re.fullmatch(rf"store\s+i(8|16|32|64)\s+({A}),\s*ptr\s+({V}),\s*align\s+\d+", s)
        if m_st:
            w_bits, val_tok, ptr_v = m_st.groups()
            if ptr_v not in buf_ptrs:
                rejected["untracked_store_ptr"] += 1
                return None
            base_p, kind, sc, off, _is_ep = buf_ptrs[ptr_v]
            if kind != "fwd":
                rejected["reversed_store_unsupported"] += 1
                return None
            saw_store = True
            dst_stores.append((val_tok, base_p, sc, off, int(w_bits) // 8))
            continue

        m_assign = re.fullmatch(rf"({V})\s*=\s*(.+)", s)
        if not m_assign:
            rejected["unrecognized_stmt"] += 1
            return None
        lhs, rhs = m_assign.groups()

        if lhs in skip_assigns:
            continue
        if re.fullmatch(rf"icmp\s+(?:samesign\s+)?(?:eq|ne|ult)\s+i64\s+({V}),\s*({A})", rhs):
            m_ic = re.fullmatch(rf"icmp\s+(?:samesign\s+)?(?:eq|ne|ult)\s+i64\s+({V}),\s*({A})", rhs)
            if m_ic and (m_ic.group(1) in skip_assigns or m_ic.group(2) in skip_assigns):
                continue

        # Index scaling: `shl i64 %idx, {1,2,3}` or `mul i64 %idx, {2,4,8}`
        m_shl = re.fullmatch(rf"shl\s+(?:(?:nuw|nsw)\s+)*i64\s+({V}),\s*([123])", rhs)
        if m_shl and m_shl.group(1) in idx_exprs:
            knd, sc, off = idx_exprs[m_shl.group(1)]
            mul = 1 << int(m_shl.group(2))
            if knd == "fwd":
                idx_exprs[lhs] = ("fwd", sc * mul, off * mul)
                continue
        m_mul = re.fullmatch(rf"mul\s+(?:(?:nuw|nsw)\s+)*i64\s+({V}),\s*([248])", rhs)
        if m_mul and m_mul.group(1) in idx_exprs:
            knd, sc, off = idx_exprs[m_mul.group(1)]
            mul = int(m_mul.group(2))
            if knd == "fwd":
                idx_exprs[lhs] = ("fwd", sc * mul, off * mul)
                continue

        # Index constant offset: `or disjoint i64 %idx, C` or `add i64 %idx, C`
        m_off = re.fullmatch(rf"(?:or\s+disjoint\s+|add\s+(?:(?:nuw|nsw)\s+)*)i64\s+({V}),\s*(\d+)", rhs)
        if m_off and m_off.group(1) in idx_exprs:
            knd, sc, off = idx_exprs[m_off.group(1)]
            if knd == "fwd":
                idx_exprs[lhs] = ("fwd", sc, off + int(m_off.group(2)))
                continue

        # Reversed index form 1: `sub i64 %nm1, %iv` or `sub i64 %n, %iv_next`
        m_rev = re.fullmatch(rf"sub\s+(?:(?:nuw|nsw)\s+)*i64\s+({V}),\s*({V})", rhs)
        if m_rev:
            a_r, b_r = m_rev.groups()
            if (a_r in n_minus_1_vars and b_r == iv_var) or (a_r == n_var and b_r == iv_next):
                idx_exprs[lhs] = ("rev", 1, 1)
                continue

        # Reversed index form 2 (LLVM-23 canonical!): `xor i64 %iv, -K` (1 <= K <= U)
        # Since %iv is a multiple of power-of-2 U, `%iv ^ (-K) == -(iv + K)`!
        m_xor_rev = re.fullmatch(rf"xor\s+i64\s+{re.escape(iv_var)},\s*-(\d+)", rhs)
        if m_xor_rev:
            k_neg = int(m_xor_rev.group(1))
            if 1 <= k_neg <= u_factor:
                idx_exprs[lhs] = ("rev_end", 1, k_neg)
                continue

        # Buffer GEP `i8`
        m_gep_i8 = re.fullmatch(
            rf"getelementptr\s+(?:inbounds\s+)?(?:nuw\s+)?(?:nusw\s+)?i8,\s*ptr\s+({V}),\s*i64\s+({V}|\d+)",
            rhs,
        )
        if m_gep_i8:
            base_p, idx_tok = m_gep_i8.groups()
            if idx_tok in idx_exprs and base_p not in buf_ptrs:
                knd, sc, off = idx_exprs[idx_tok]
                if knd == "rev_end":
                    # Must be indexing off an end-pointer `%end = gep i8, ptr %src, i64 %n`!
                    if base_p in end_ptr_bases:
                        buf_ptrs[lhs] = (base_p, "rev", 1, off - 1, True)
                        continue
                else:
                    buf_ptrs[lhs] = (base_p, knd, sc, off if knd == "fwd" else off - 1, False)
                    continue
            if base_p in buf_ptrs and re.fullmatch(r"\d+", idx_tok):
                bp, knd, sc, off, is_ep = buf_ptrs[base_p]
                if knd == "fwd":
                    buf_ptrs[lhs] = (bp, knd, sc, off + int(idx_tok), is_ep)
                    continue

        # Buffer GEP `[G x i8]` or `i16/i32/i64` (strictly checked against contiguous byte coverage!)
        m_gep_arr = re.fullmatch(
            rf"getelementptr\s+(?:inbounds\s+)?(?:nuw\s+)?(?:nusw\s+)?(?:\[([248])\s+x\s+i8\]|i(16|32|64)),\s*ptr\s+({V}),\s*i64\s+({V})",
            rhs,
        )
        if m_gep_arr:
            arr_g, int_w, base_p, idx_tok = m_gep_arr.groups()
            if idx_tok in idx_exprs and base_p not in buf_ptrs:
                knd, sc, off = idx_exprs[idx_tok]
                elem_bytes = int(arr_g) if arr_g else (int(int_w) // 8)
                if knd == "fwd":
                    buf_ptrs[lhs] = (base_p, "fwd", sc * elem_bytes, off * elem_bytes, False)
                    continue

        # Scalar `load i8` from buffer pointer
        m_ld = re.fullmatch(rf"load\s+i8,\s*ptr\s+({V}),\s*align\s+\d+", rhs)
        if m_ld and m_ld.group(1) in buf_ptrs:
            if saw_store:
                load_after_store = True
            bp, knd, sc, off, is_ep = buf_ptrs[m_ld.group(1)]
            src_loads.append((lhs, bp, knd, sc, off, 1, is_ep))
            continue

        # SLP vector `load <N x i8>` from buffer pointer (N in {2, 4, 8})
        m_vld = re.fullmatch(rf"load\s+<([248])\s+x\s+i8>,\s*ptr\s+({V}),\s*align\s+\d+", rhs)
        if m_vld and m_vld.group(2) in buf_ptrs:
            if saw_store:
                load_after_store = True
            nv = int(m_vld.group(1))
            bp, knd, sc, off, is_ep = buf_ptrs[m_vld.group(2)]
            if knd == "fwd":
                src_loads.append((lhs, bp, knd, sc, off, nv, is_ep))
                continue

        # Reject non-i8 scalar loads (M1 protection against i16/i32 sliding loads!)
        m_ld_other = re.fullmatch(rf"load\s+i(16|32|64),\s*ptr\s+({V}),\s*align\s+\d+", rhs)
        if m_ld_other and m_ld_other.group(2) in buf_ptrs:
            rejected["mismatched_load_width"] += 1
            return None

        pure_stmts.append((lhs, rhs))

    if not src_loads or not dst_stores:
        return None

    # Validate single src stream and single dst stream
    src_bases = {x[1] for x in src_loads}
    src_kinds = {x[2] for x in src_loads}
    src_scales = {x[3] for x in src_loads}
    src_is_eps = {x[6] for x in src_loads}
    dst_bases = {x[1] for x in dst_stores}
    dst_scales = {x[2] for x in dst_stores}
    if len(src_bases) != 1 or len(src_kinds) != 1 or len(src_scales) != 1 or len(src_is_eps) != 1:
        rejected["multi_src_stream"] += 1
        return None
    if len(dst_bases) != 1 or len(dst_scales) != 1:
        rejected["multi_dst_stream"] += 1
        return None

    src_ptr = next(iter(src_bases))
    src_kind = next(iter(src_kinds))
    in_stride = next(iter(src_scales))   # bytes read per SINGLE logical iteration!
    src_is_end_ptr = next(iter(src_is_eps))
    dst_ptr = next(iter(dst_bases))
    out_stride = next(iter(dst_scales))  # bytes written per SINGLE logical iteration!

    total_in_bytes = u_factor * in_stride
    total_out_bytes = u_factor * out_stride

    # Build symbolic input byte map (must cover EVERY offset 0..total_in_bytes-1 contiguously — M1!)
    env: Dict[str, z.BitVecRef] = {}
    vec_env: Dict[str, List[z.BitVecRef]] = {}
    ptr_lut: Dict[str, Tuple[bytes, z.BitVecRef]] = {}
    in_by_off: Dict[int, z.BitVecRef] = {}

    for vname, _bp, _knd, _sc, off, vw, _iep in src_loads:
        if vw == 1:
            if off in in_by_off:
                # Duplicate load of exact same byte -> share symbolic variable
                env[vname] = in_by_off[off]
            else:
                bv = z.BitVec(f"in_{off}", 8)
                in_by_off[off] = bv
                env[vname] = bv
        else:
            lanes = []
            for j in range(vw):
                pos = off + j
                if pos not in in_by_off:
                    in_by_off[pos] = z.BitVec(f"in_{pos}", 8)
                lanes.append(in_by_off[pos])
            vec_env[vname] = lanes

    if sorted(in_by_off.keys()) != list(range(total_in_bytes)):
        rejected["non_contiguous_src_stride"] += 1
        return None
    in_syms = [in_by_off[i] for i in range(total_in_bytes)]

    # Symbolically execute all pure SSA statements
    lut_bounds_checks: List[z.BoolRef] = []
    for lhs, rhs in pure_stmts:
        res = _eval_pure_ssa_inst(lhs, rhs, env, vec_env, ptr_lut, const_globals)
        if res is None:
            rejected["unsupported_ssa_op"] += 1
            return None
        sbv, vbvs, in_bnd = res
        if sbv is not None:
            env[lhs] = sbv
        if vbvs is not None:
            vec_env[lhs] = vbvs
        if in_bnd is not None:
            lut_bounds_checks.append(in_bnd)

    if lut_bounds_checks:
        try:
            prove(z.Not(_z_and(lut_bounds_checks)), "lut_in_bounds")
        except Reject:
            rejected["lut_index_oob"] += 1
            return None

    # Collect stored output bytes (must cover EVERY offset 0..total_out_bytes-1 contiguously — M1!)
    out_by_off: Dict[int, z.BitVecRef] = {}
    for val_tok, _bp, _sc, off, w_bytes in dst_stores:
        v = env.get(val_tok) if val_tok in env else _bv_const(val_tok, w_bytes * 8)
        if v is None or v.size() != w_bytes * 8:
            rejected["store_val_unresolved"] += 1
            return None
        for b_i in range(w_bytes):
            pos = off + b_i
            if pos in out_by_off:
                rejected["duplicate_store_offset"] += 1
                return None
            out_by_off[pos] = v if w_bytes == 1 else z.Extract(b_i * 8 + 7, b_i * 8, v)

    if sorted(out_by_off.keys()) != list(range(total_out_bytes)):
        rejected["non_contiguous_dst_stride"] += 1
        return None
    out_syms = [out_by_off[i] for i in range(total_out_bytes)]

    # ------------------------------------------------------------------
    # Classify & Symbolically Prove Equivalence Across ALL `u_factor` Lanes!
    # ------------------------------------------------------------------

    # CASE 1: Family C — 1-to-1 GF(2) Byte-Bit Affine Permutation (in_stride == out_stride == 1)
    if in_stride == 1 and out_stride == 1:
        y0, x0 = out_syms[0], in_syms[0]
        table256 = []
        for xv in range(256):
            val = z.simplify(z.substitute(y0, (x0, z.BitVecVal(xv, 8))))
            if not z.is_bv_value(val):
                rejected["non_pure_perm"] += 1
                return None
            table256.append(val.as_long())
        aff = gf2_affine_from_table(table256)
        if aff is None:
            rejected["not_gf2_affine"] += 1
            return None
        mat_q, imm8 = aff
        is_rev = (src_kind == "rev")
        if not is_rev and table256 == list(range(256)):
            rejected["trivial_identity"] += 1
            return None

        # Dual-solver Bitwuzla+Z3 proof across ALL `u_factor` unrolled lanes simultaneously!
        from .smt_verify import _bv_gf2p8affine_byte
        mat_bv = z.BitVecVal(mat_q, 64)
        mismatches = [out_syms[u] != _bv_gf2p8affine_byte(in_syms[u], mat_bv, imm8) for u in range(u_factor)]
        try:
            prove(_z_or(mismatches), "ir_bitperm_equiv")
        except Reject:
            rejected["bitperm_smt_failed"] += 1
            return None

        use_gfni = ("gfni" in feats and "avx2" in feats)
        if not use_gfni and "avx2" not in feats:
            rejected["missing_avx2_for_bitperm"] += 1
            return None
        spec = BitPermSpec(matrix_qword=mat_q, imm8=imm8, reverse_bytes=is_rev, use_gfni=use_gfni)
        # B2 fix: grant `dst == src` equal-pointer exemption ONLY when every source load
        # strictly precedes every destination store in program order!
        allow_eq = (not is_rev) and (not load_after_store)
        if dst_ptr == src_ptr and not allow_eq:
            rejected["inplace_load_after_store"] += 1
            return None
        induction_disjoint(1, 1, allow_equal=allow_eq)
        return _MatchedLoop(
            func=fn,
            header_lbl=header_lbl,
            latch_lbl=header_lbl,
            preheader_lbl=preheader,
            exit_lbl=exit_lbl,
            iv_var=iv_var,
            n_var=n_var,
            dst_ptr=dst_ptr,
            src_ptr=src_ptr,
            spec=spec,
            in_stride=1,
            out_stride=1,
            allow_equal_ptrs=allow_eq,
            iv_next_var=iv_next,
            src_is_end_ptr=src_is_end_ptr,
            min_trip=32,
            step_factor=u_factor,
        )

    # CASE 2: Family A — k-bit-per-byte Bit-Packing (in_stride in {2, 4, 8}, out_stride == 1, forward)
    if src_kind == "fwd" and in_stride in (2, 4, 8) and out_stride == 1:
        g = in_stride
        k = 8 // g
        k_mask = (1 << k) - 1
        y0 = out_syms[0]
        zero_rest = [(in_syms[m], z.BitVecVal(0, 8)) for m in range(1, g)]

        from .smt_verify import _bv_lut256
        for bit_order in ("lsb", "msb"):
            shift0 = 0 if bit_order == "lsb" else (8 - k)
            lut_cand: List[int] = []
            ok_eval = True
            for b in range(256):
                v = z.simplify(z.substitute(y0, (in_syms[0], z.BitVecVal(b, 8)), *zero_rest))
                if not z.is_bv_value(v):
                    ok_eval = False
                    break
                lut_cand.append((v.as_long() >> shift0) & k_mask)
            if not ok_eval:
                continue

            # Prove ALL `u_factor` unrolled output bytes simultaneously via Bitwuzla+Z3!
            mismatches = []
            for u in range(u_factor):
                ref_acc = z.BitVecVal(0, 8)
                for m in range(g):
                    sh = (k * m) if bit_order == "lsb" else (8 - k * (m + 1))
                    code_bv = _bv_lut256(lut_cand, in_syms[u * g + m]) & z.BitVecVal(k_mask, 8)
                    if sh > 0:
                        code_bv = code_bv << z.BitVecVal(sh, 8)
                    ref_acc = ref_acc | code_bv
                mismatches.append(out_syms[u] != ref_acc)

            try:
                prove(_z_or(mismatches), f"ir_bitpack_k{k}_{bit_order}")
                cand_spec = BitPackSpec(
                    k=k,
                    bit_order=bit_order,
                    lut=tuple(lut_cand),
                    has_validation=False,
                    use_bmi2=("bmi2" in feats),
                    use_gfni=("gfni" in feats),
                )
                ks = synth(cand_spec)
                if set(ks.required_features) <= feats:
                    induction_disjoint(g, 1, allow_equal=False)
                    return _MatchedLoop(
                        func=fn,
                        header_lbl=header_lbl,
                        latch_lbl=header_lbl,
                        preheader_lbl=preheader,
                        exit_lbl=exit_lbl,
                        iv_var=iv_var,
                        n_var=n_var,
                        dst_ptr=dst_ptr,
                        src_ptr=src_ptr,
                        spec=cand_spec,
                        in_stride=g,
                        out_stride=1,
                        allow_equal_ptrs=False,
                        iv_next_var=iv_next,
                        min_trip=32 // g,
                        step_factor=u_factor,
                    )
            except Reject:
                continue
        rejected["bitpack_smt_mismatch"] += 1
        return None

    # CASE 3: Family B — k-bit-per-byte Bit-Unpacking (in_stride == 1, out_stride in {2, 4, 8}, forward)
    if src_kind == "fwd" and in_stride == 1 and out_stride in (2, 4, 8):
        g = out_stride
        k = 8 // g
        n_alpha = 1 << k
        x0 = in_syms[0]

        from .smt_verify import _bv_lut_small
        for bit_order in ("lsb", "msb"):
            shift0 = 0 if bit_order == "lsb" else (8 - k)
            alpha: List[int] = []
            ok_eval = True
            for code in range(n_alpha):
                v = z.simplify(z.substitute(out_syms[0], (x0, z.BitVecVal(code << shift0, 8))))
                if not z.is_bv_value(v):
                    ok_eval = False
                    break
                alpha.append(v.as_long())
            if not ok_eval:
                continue

            # Prove ALL `u_factor * g` output bytes simultaneously via Bitwuzla+Z3!
            mismatches = []
            for u in range(u_factor):
                xu = in_syms[u]
                for m in range(g):
                    sh = (k * m) if bit_order == "lsb" else (8 - k * (m + 1))
                    field_bv = z.Extract(sh + k - 1, sh, xu)
                    exp_bv = _bv_lut_small(alpha, field_bv)
                    mismatches.append(out_syms[u * g + m] != exp_bv)

            try:
                prove(_z_or(mismatches), f"ir_bitunpack_k{k}_{bit_order}")
                if "avx2" not in feats:
                    continue
                cand_spec = BitUnpackSpec(
                    k=k, bit_order=bit_order, alphabet=tuple(alpha), use_bmi2=("bmi2" in feats)
                )
                ks = synth(cand_spec)
                if set(ks.required_features) <= feats:
                    induction_disjoint(1, g, allow_equal=False)
                    return _MatchedLoop(
                        func=fn,
                        header_lbl=header_lbl,
                        latch_lbl=header_lbl,
                        preheader_lbl=preheader,
                        exit_lbl=exit_lbl,
                        iv_var=iv_var,
                        n_var=n_var,
                        dst_ptr=dst_ptr,
                        src_ptr=src_ptr,
                        spec=cand_spec,
                        in_stride=1,
                        out_stride=g,
                        allow_equal_ptrs=False,
                        iv_next_var=iv_next,
                        min_trip=32 // g,
                        step_factor=u_factor,
                    )
            except Reject:
                continue
        rejected["bitunpack_smt_mismatch"] += 1
        return None

    return None


def _try_lift_validating_pack_loop(
    fn: _Function,
    header_lbl: str,
    const_globals: Dict[str, bytes],
    feats: Set[str],
    rejected: Counter,
) -> Optional[_MatchedLoop]:
    """Symbolically lift a 2-block counted bit-packing loop with an invalid-byte early exit."""
    if "avx2" not in feats:
        return None
    hdr = fn.blocks[header_lbl]
    if not hdr.lines:
        return None

    phis = []
    body_start = 0
    for idx, ln in enumerate(hdr.lines):
        m_phi = re.fullmatch(
            rf"({V})\s*=\s*phi\s+i64\s+\[\s*({A}),\s*%({NAME})\s*\],\s*\[\s*({A}),\s*%({NAME})\s*\]",
            _strip_meta(ln),
        )
        if m_phi:
            phis.append(m_phi.groups())
            body_start = idx + 1
        elif "= phi " in ln:
            return None
        else:
            break
    if len(phis) != 1:
        return None

    iv_var, v1, p1, v2, p2 = phis[0]
    hdr_term = _strip_meta(hdr.lines[-1])
    m_hbr = re.fullmatch(rf"br\s+i1\s+({V}),\s*label\s+%({NAME}),\s*label\s+%({NAME})", hdr_term)
    if not m_hbr:
        return None
    ok_cond_var, h_t, h_f = m_hbr.groups()

    if p1 in (h_t, h_f) and v2 == "0":
        latch_lbl, iv_next, preheader = p1, v1, p2
    elif p2 in (h_t, h_f) and v1 == "0":
        latch_lbl, iv_next, preheader = p2, v2, p1
    else:
        return None
    if latch_lbl == header_lbl or latch_lbl not in fn.blocks:
        return None

    valid_when_true = (latch_lbl == h_t)
    err_exit_lbl = h_f if valid_when_true else h_t

    latch = fn.blocks[latch_lbl]
    if not latch.lines:
        return None
    l_term = _strip_meta(latch.lines[-1])
    m_lbr = re.fullmatch(rf"br\s+i1\s+({V}),\s*label\s+%({NAME}),\s*label\s+%({NAME})", l_term)
    if not m_lbr:
        return None
    l_cond_var, l_t, l_f = m_lbr.groups()
    if l_t == header_lbl:
        ok_exit_lbl, cont_on_true = l_f, True
    elif l_f == header_lbl:
        ok_exit_lbl, cont_on_true = l_t, False
    else:
        return None

    found_step = False
    n_var: Optional[str] = None
    for ln in latch.lines[:-1]:
        s = _strip_meta(ln)
        if re.fullmatch(rf"{re.escape(iv_next)}\s*=\s*add\s+(?:(?:nuw|nsw)\s+)*i64\s+{re.escape(iv_var)},\s*1", s):
            found_step = True
        m_ec = re.fullmatch(
            rf"{re.escape(l_cond_var)}\s*=\s*icmp\s+(?:samesign\s+)?(eq|ne|ult)\s+i64\s+({V}),\s*({A})",
            s,
        )
        if m_ec:
            pred, lhs_c, rhs_c = m_ec.groups()
            if pred == "eq" and not cont_on_true and lhs_c == iv_next:
                n_var = rhs_c
            elif pred == "ne" and cont_on_true and lhs_c == iv_next:
                n_var = rhs_c
            elif pred == "ult" and cont_on_true and lhs_c == iv_next:
                n_var = rhs_c
    if not found_step or n_var is None:
        return None

    hdr_body = hdr.lines[body_start:-1]
    latch_body = latch.lines[:-1]
    for ln in hdr_body:
        if _strip_meta(ln).startswith("store "):
            rejected["store_before_validation"] += 1
            return None

    combined = hdr_body + latch_body
    for ln in combined:
        s = _strip_meta(ln)
        if "volatile" in s or "atomic" in s:
            return None
        if " call " in f" {s} " or " invoke " in f" {s} ":
            if not _is_allowed_call(s, mode="none"):
                return None

    idx_exprs: Dict[str, Tuple[int, int]] = {iv_var: (1, 0)}
    buf_ptrs: Dict[str, Tuple[str, int, int]] = {}
    src_loads: List[Tuple[str, str, int, int]] = []
    dst_stores: List[Tuple[str, str, int, int]] = []
    pure_stmts: List[Tuple[str, str]] = []
    hdr_count = len(hdr_body)

    for ln_idx, ln in enumerate(combined):
        in_latch = ln_idx >= hdr_count
        s = _strip_meta(ln)
        if _is_ignorable_void_call(s) or s.startswith(f"{iv_next} =") or s.startswith(f"{l_cond_var} ="):
            continue
        m_st = re.fullmatch(rf"store\s+i8\s+({A}),\s*ptr\s+({V}),\s*align\s+\d+", s)
        if m_st:
            val_tok, ptr_v = m_st.groups()
            if ptr_v not in buf_ptrs:
                return None
            bp, sc, off = buf_ptrs[ptr_v]
            dst_stores.append((val_tok, bp, sc, off))
            continue
        m_assign = re.fullmatch(rf"({V})\s*=\s*(.+)", s)
        if not m_assign:
            return None
        lhs, rhs = m_assign.groups()
        m_shl = re.fullmatch(rf"shl\s+(?:(?:nuw|nsw)\s+)*i64\s+({V}),\s*([123])", rhs)
        if m_shl and m_shl.group(1) in idx_exprs:
            sc, off = idx_exprs[m_shl.group(1)]
            if off == 0:
                idx_exprs[lhs] = (sc * (1 << int(m_shl.group(2))), 0)
                continue
        m_off = re.fullmatch(rf"(?:or\s+disjoint\s+|add\s+(?:(?:nuw|nsw)\s+)*)i64\s+({V}),\s*(\d+)", rhs)
        if m_off and m_off.group(1) in idx_exprs:
            sc, off = idx_exprs[m_off.group(1)]
            idx_exprs[lhs] = (sc, off + int(m_off.group(2)))
            continue
        m_gep = re.fullmatch(
            rf"getelementptr\s+(?:inbounds\s+)?(?:nuw\s+)?(?:nusw\s+)?i8,\s*ptr\s+({V}),\s*i64\s+({V}|\d+)",
            rhs,
        )
        if m_gep:
            bp, itok = m_gep.groups()
            if itok in idx_exprs and bp not in buf_ptrs:
                sc, off = idx_exprs[itok]
                buf_ptrs[lhs] = (bp, sc, off)
                continue
            if bp in buf_ptrs and re.fullmatch(r"\d+", itok):
                base0, sc, off = buf_ptrs[bp]
                buf_ptrs[lhs] = (base0, sc, off + int(itok))
                continue
        m_ld = re.fullmatch(rf"load\s+i8,\s*ptr\s+({V}),\s*align\s+\d+", rhs)
        if m_ld and m_ld.group(1) in buf_ptrs:
            if in_latch:
                rejected["src_load_in_latch"] += 1
                return None
            bp, sc, off = buf_ptrs[m_ld.group(1)]
            src_loads.append((lhs, bp, sc, off))
            continue
        pure_stmts.append((lhs, rhs))

    if len(dst_stores) != 1 or not src_loads:
        return None
    src_bases = {x[1] for x in src_loads}
    src_strides = {x[2] for x in src_loads}
    if len(src_bases) != 1 or len(src_strides) != 1:
        return None
    src_ptr = next(iter(src_bases))
    g = next(iter(src_strides))
    if g not in (2, 4, 8):
        return None
    val_tok, dst_ptr, dst_sc, dst_off = dst_stores[0]
    if dst_sc != 1 or dst_off != 0:
        return None
    src_loads_sorted = sorted(src_loads, key=lambda x: x[3])
    if [x[3] for x in src_loads_sorted] != list(range(g)):
        return None

    env: Dict[str, z.BitVecRef] = {}
    vec_env: Dict[str, List[z.BitVecRef]] = {}
    ptr_lut: Dict[str, Tuple[bytes, z.BitVecRef]] = {}
    in_syms = []
    for idx_m, (vname, _bp, _sc, _off) in enumerate(src_loads_sorted):
        bv = z.BitVec(f"in_{idx_m}", 8)
        env[vname] = bv
        in_syms.append(bv)

    for lhs, rhs in pure_stmts:
        res = _eval_pure_ssa_inst(lhs, rhs, env, vec_env, ptr_lut, const_globals)
        if res is None:
            return None
        sbv, vbvs, in_bnd = res
        if sbv is not None:
            env[lhs] = sbv
        if vbvs is not None:
            vec_env[lhs] = vbvs
        if in_bnd is not None:
            try:
                prove(z.Not(in_bnd), "val_pack_lut_bounds")
            except Reject:
                return None

    if ok_cond_var not in env or val_tok not in env:
        return None
    ok_bv = env[ok_cond_var]
    y_bv = env[val_tok]
    if ok_bv.size() != 1 or y_bv.size() != 8:
        return None
    ir_valid = (ok_bv == z.BitVecVal(1, 1)) if valid_when_true else (ok_bv == z.BitVecVal(0, 1))

    s_wit = z.SolverFor("QF_BV")
    s_wit.set(timeout=3000)
    s_wit.add(ir_valid)
    for m in range(1, g):
        s_wit.add(in_syms[m] == in_syms[0])
    if s_wit.check() != z.sat:
        return None
    wit_b = s_wit.model().eval(in_syms[0], model_completion=True).as_long()
    wit_rest = [(in_syms[m], z.BitVecVal(wit_b, 8)) for m in range(1, g)]

    k = 8 // g
    k_mask = (1 << k) - 1
    from .smt_verify import _bv_lut256

    for bit_order in ("lsb", "msb"):
        shift0 = 0 if bit_order == "lsb" else (8 - k)
        lut_cand: List[int] = []
        ok_eval = True
        for b in range(256):
            v_ok = z.simplify(z.substitute(ir_valid, (in_syms[0], z.BitVecVal(b, 8)), *wit_rest))
            if z.is_false(v_ok):
                lut_cand.append(INVALID_CODE)
            elif z.is_true(v_ok):
                v_y = z.simplify(z.substitute(y_bv, (in_syms[0], z.BitVecVal(b, 8)), *wit_rest))
                if not z.is_bv_value(v_y):
                    ok_eval = False
                    break
                lut_cand.append((v_y.as_long() >> shift0) & k_mask)
            else:
                ok_eval = False
                break
        if not ok_eval or INVALID_CODE not in lut_cand:
            continue

        ref_valid_terms = []
        ref_acc = z.BitVecVal(0, 8)
        for m in range(g):
            code_bv = _bv_lut256(lut_cand, in_syms[m])
            ref_valid_terms.append(code_bv != z.BitVecVal(INVALID_CODE, 8))
            sh = (k * m) if bit_order == "lsb" else (8 - k * (m + 1))
            f_bv = code_bv & z.BitVecVal(k_mask, 8)
            if sh > 0:
                f_bv = f_bv << z.BitVecVal(sh, 8)
            ref_acc = ref_acc | f_bv
        ref_valid = _z_and(ref_valid_terms)
        mismatch = z.Or(ir_valid != ref_valid, z.And(ref_valid, y_bv != ref_acc))
        try:
            prove(mismatch, f"ir_val_bitpack_k{k}_{bit_order}")
            cand_spec = BitPackSpec(
                k=k,
                bit_order=bit_order,
                lut=tuple(lut_cand),
                has_validation=True,
                use_bmi2=("bmi2" in feats),
                use_gfni=("gfni" in feats),
            )
            ks = synth(cand_spec)
            if set(ks.required_features) <= feats:
                induction_disjoint(g, 1, allow_equal=False)
                return _MatchedLoop(
                    func=fn,
                    header_lbl=header_lbl,
                    latch_lbl=latch_lbl,
                    preheader_lbl=preheader,
                    exit_lbl=ok_exit_lbl,
                    iv_var=iv_var,
                    n_var=n_var,
                    dst_ptr=dst_ptr,
                    src_ptr=src_ptr,
                    spec=cand_spec,
                    in_stride=g,
                    out_stride=1,
                    allow_equal_ptrs=False,
                    err_exit_lbl=err_exit_lbl,
                    iv_next_var=iv_next,
                    min_trip=32 // g,
                )
        except Reject:
            continue

    return None


def _try_lift_ptr_iv_loop(
    fn: _Function,
    header_lbl: str,
    const_globals: Dict[str, bytes],
    feats: Set[str],
    rejected: Counter,
) -> Optional[_MatchedLoop]:
    """Symbolically lift general single-block pointer-IV byte-transform loops (Family C).

    Handles two canonical Rust slice-iterator LLVM-23 shapes (zero hardcoding!):
      * Shape P1 (in-place `slice.iter_mut()`):
          %p = phi ptr [ %p_init, %pre ], [ %p_next, %loop ]
          %p_next = getelementptr [inbounds] [nuw] i8, ptr %p, i64 1
          %b = load i8, ptr %p, align 1
          ... pure GF(2)-affine byte transform -> %y ...
          store i8 %y, ptr %p, align 1
          %done = icmp eq ptr %p_next, %p_end
          br i1 %done, label %exit, label %loop
      * Shape P2 (indexed `src` + stepping `dst` pointer, e.g. `zip`/`from_iter`):
          %idx = phi i64 [ %idx_init, %pre ], [ %idx_next, %loop ]
          %out = phi ptr [ %out_init, %pre ], [ %out_next, %loop ]
          %sp = getelementptr [inbounds] [nuw] i8, ptr %src_base, i64 %idx
          %b = load i8, ptr %sp, align 1
          ... pure GF(2)-affine byte transform -> %y ...
          store i8 %y, ptr %out, align 1
          %idx_next = add [nuw] [nsw] i64 %idx, 1
          %out_next = getelementptr [inbounds] [nuw] i8, ptr %out, i64 1
          %done = icmp eq i64 %idx_next, %idx_end
          br i1 %done, label %exit, label %loop
    """
    if "avx2" not in feats:
        return None
    blk = fn.blocks[header_lbl]
    if not blk.lines or len(blk.lines) > 60:
        return None

    term = _strip_meta(blk.lines[-1])
    m_br = re.fullmatch(rf"br\s+i1\s+({V}),\s*label\s+%({NAME}),\s*label\s+%({NAME})", term)
    if not m_br:
        return None
    cond_var, t_lbl, f_lbl = m_br.groups()
    if t_lbl == header_lbl:
        exit_lbl, cont_on_true = f_lbl, True
    elif f_lbl == header_lbl:
        exit_lbl, cont_on_true = t_lbl, False
    else:
        return None

    # Parse all PHIs at top of block
    phis: List[Tuple[str, str, str, str, str]] = []  # (var, ty, init_val, preheader, next_val)
    body_start = 0
    for idx, ln in enumerate(blk.lines):
        m_phi = re.fullmatch(
            rf"({V})\s*=\s*phi\s+(i64|ptr)\s+\[\s*({A}),\s*%({NAME})\s*\],\s*\[\s*({A}),\s*%({NAME})\s*\]",
            _strip_meta(ln),
        )
        if m_phi:
            var, ty, v1, p1, v2, p2 = m_phi.groups()
            if p1 == header_lbl:
                phis.append((var, ty, v2, p2, v1))
            elif p2 == header_lbl:
                phis.append((var, ty, v1, p1, v2))
            else:
                return None
            body_start = idx + 1
        elif "= phi " in ln:
            return None
        else:
            break

    if not phis or len({x[3] for x in phis}) != 1:
        return None
    preheader = phis[0][3]
    body_lines = blk.lines[body_start:-1]

    for ln in body_lines:
        s = _strip_meta(ln)
        if "volatile" in s or "atomic" in s:
            return None
        if " call " in f" {s} " or " invoke " in f" {s} ":
            if not _is_allowed_call(s, mode="scalar"):
                return None

    # --- Shape P1: Single `phi ptr` in-place byte loop ---
    if len(phis) == 1 and phis[0][1] == "ptr":
        p_var, _, p_init, _, p_next = phis[0]
        found_step = False
        p_end: Optional[str] = None
        src_val_var: Optional[str] = None
        dst_val_tok: Optional[str] = None
        pure_stmts: List[Tuple[str, str]] = []
        loads_seen = 0
        stores_seen = 0

        for ln in body_lines:
            s = _strip_meta(ln)
            if _is_ignorable_void_call(s):
                continue
            if re.fullmatch(
                rf"{re.escape(p_next)}\s*=\s*getelementptr\s+(?:inbounds\s+)?(?:nuw\s+)?(?:nusw\s+)?i8,\s*ptr\s+{re.escape(p_var)},\s*i64\s+1",
                s,
            ):
                found_step = True
                continue
            m_ec = re.fullmatch(
                rf"{re.escape(cond_var)}\s*=\s*icmp\s+(eq|ne)\s+ptr\s+({V}),\s*({V})",
                s,
            )
            if m_ec:
                pred, a_c, b_c = m_ec.groups()
                if (pred == "eq" and not cont_on_true) or (pred == "ne" and cont_on_true):
                    if a_c == p_next:
                        p_end = b_c
                    elif b_c == p_next:
                        p_end = a_c
                continue
            m_ld = re.fullmatch(rf"({V})\s*=\s*load\s+i8,\s*ptr\s+{re.escape(p_var)},\s*align\s+\d+", s)
            if m_ld:
                if stores_seen > 0:
                    return None
                loads_seen += 1
                src_val_var = m_ld.group(1)
                continue
            m_st = re.fullmatch(rf"store\s+i8\s+({A}),\s*ptr\s+{re.escape(p_var)},\s*align\s+\d+", s)
            if m_st:
                stores_seen += 1
                dst_val_tok = m_st.group(1)
                continue
            m_as = re.fullmatch(rf"({V})\s*=\s*(.+)", s)
            if not m_as:
                return None
            pure_stmts.append(m_as.groups())

        if not (found_step and p_end and loads_seen == 1 and stores_seen == 1 and src_val_var and dst_val_tok):
            return None

        x_bv = z.BitVec("in_0", 8)
        env: Dict[str, z.BitVecRef] = {src_val_var: x_bv}
        vec_env: Dict[str, List[z.BitVecRef]] = {}
        ptr_lut: Dict[str, Tuple[bytes, z.BitVecRef]] = {}
        for lhs, rhs in pure_stmts:
            res = _eval_pure_ssa_inst(lhs, rhs, env, vec_env, ptr_lut, const_globals)
            if res is None:
                return None
            sbv, vbvs, in_bnd = res
            if sbv is not None:
                env[lhs] = sbv
            if vbvs is not None:
                vec_env[lhs] = vbvs
            if in_bnd is not None:
                try:
                    prove(z.Not(in_bnd), "ptr_iv_lut_bounds")
                except Reject:
                    return None
        y_bv = env.get(dst_val_tok) if dst_val_tok in env else _bv_const(dst_val_tok, 8)
        if y_bv is None or y_bv.size() != 8:
            return None
        table256 = []
        for xv in range(256):
            val = z.simplify(z.substitute(y_bv, (x_bv, z.BitVecVal(xv, 8))))
            if not z.is_bv_value(val):
                return None
            table256.append(val.as_long())
        aff = gf2_affine_from_table(table256)
        if aff is None or table256 == list(range(256)):
            return None
        mat_q, imm8 = aff
        from .smt_verify import _bv_gf2p8affine_byte
        try:
            prove(y_bv != _bv_gf2p8affine_byte(x_bv, z.BitVecVal(mat_q, 64), imm8), "ir_ptr_iv_perm")
        except Reject:
            return None
        spec = BitPermSpec(matrix_qword=mat_q, imm8=imm8, reverse_bytes=False, use_gfni=("gfni" in feats))
        return _MatchedLoop(
            func=fn,
            header_lbl=header_lbl,
            latch_lbl=header_lbl,
            preheader_lbl=preheader,
            exit_lbl=exit_lbl,
            iv_var=p_var,
            n_var=p_end,
            dst_ptr=p_init,
            src_ptr=p_init,
            spec=spec,
            in_stride=1,
            out_stride=1,
            allow_equal_ptrs=True,
            iv_next_var=p_next,
            ptr_iv_mode="inplace_ptr",
            ptr_end_var=p_end,
            min_trip=32,
        )

    # --- Shape P2: 1 `phi i64` (%idx) + 1 `phi ptr` (%out_ptr) unit-step byte transform ---
    if len(phis) == 2 and {phis[0][1], phis[1][1]} == {"i64", "ptr"}:
        idx_phi = phis[0] if phis[0][1] == "i64" else phis[1]
        ptr_phi = phis[0] if phis[0][1] == "ptr" else phis[1]
        idx_var, _, idx_init, _, idx_next = idx_phi
        out_var, _, out_init, _, out_next = ptr_phi

        found_idx_step = False
        found_ptr_step = False
        idx_end: Optional[str] = None
        src_base: Optional[str] = None
        src_ptr_var: Optional[str] = None
        src_val_var: Optional[str] = None
        dst_val_tok: Optional[str] = None
        pure_stmts = []
        loads_seen = 0
        stores_seen = 0
        load_after_store_p2 = False

        for ln in body_lines:
            s = _strip_meta(ln)
            if _is_ignorable_void_call(s):
                continue
            if re.fullmatch(
                rf"{re.escape(idx_next)}\s*=\s*add\s+(?:(?:nuw|nsw)\s+)*i64\s+{re.escape(idx_var)},\s*1",
                s,
            ):
                found_idx_step = True
                continue
            if re.fullmatch(
                rf"{re.escape(out_next)}\s*=\s*getelementptr\s+(?:inbounds\s+)?(?:nuw\s+)?(?:nusw\s+)?i8,\s*ptr\s+{re.escape(out_var)},\s*i64\s+1",
                s,
            ):
                found_ptr_step = True
                continue
            m_ec = re.fullmatch(
                rf"{re.escape(cond_var)}\s*=\s*icmp\s+(?:samesign\s+)?(eq|ne|ult)\s+i64\s+({V}),\s*({A})",
                s,
            )
            if m_ec:
                pred, a_c, b_c = m_ec.groups()
                if pred == "eq" and not cont_on_true and a_c == idx_next:
                    idx_end = b_c
                elif pred == "ne" and cont_on_true and a_c == idx_next:
                    idx_end = b_c
                elif pred == "ult" and cont_on_true and a_c == idx_next:
                    idx_end = b_c
                continue
            m_sg = re.fullmatch(
                rf"({V})\s*=\s*getelementptr\s+(?:inbounds\s+)?(?:nuw\s+)?(?:nusw\s+)?i8,\s*ptr\s+({V}),\s*i64\s+{re.escape(idx_var)}",
                s,
            )
            if m_sg and src_ptr_var is None:
                src_ptr_var, src_base = m_sg.groups()
                continue
            m_ld = re.fullmatch(rf"({V})\s*=\s*load\s+i8,\s*ptr\s+({V}),\s*align\s+\d+", s)
            if m_ld and m_ld.group(2) == src_ptr_var:
                if stores_seen > 0:
                    load_after_store_p2 = True
                loads_seen += 1
                src_val_var = m_ld.group(1)
                continue
            m_st = re.fullmatch(rf"store\s+i8\s+({A}),\s*ptr\s+{re.escape(out_var)},\s*align\s+\d+", s)
            if m_st:
                stores_seen += 1
                dst_val_tok = m_st.group(1)
                continue
            m_as = re.fullmatch(rf"({V})\s*=\s*(.+)", s)
            if not m_as:
                return None
            pure_stmts.append(m_as.groups())

        if not (found_idx_step and found_ptr_step and idx_end and src_base and loads_seen == 1 and stores_seen == 1 and src_val_var and dst_val_tok):
            return None

        x_bv = z.BitVec("in_0", 8)
        env = {src_val_var: x_bv}
        vec_env = {}
        ptr_lut = {}
        for lhs, rhs in pure_stmts:
            res = _eval_pure_ssa_inst(lhs, rhs, env, vec_env, ptr_lut, const_globals)
            if res is None:
                return None
            sbv, vbvs, in_bnd = res
            if sbv is not None:
                env[lhs] = sbv
            if vbvs is not None:
                vec_env[lhs] = vbvs
            if in_bnd is not None:
                try:
                    prove(z.Not(in_bnd), "ptr_iv2_lut_bounds")
                except Reject:
                    return None
        y_bv = env.get(dst_val_tok) if dst_val_tok in env else _bv_const(dst_val_tok, 8)
        if y_bv is None or y_bv.size() != 8:
            return None
        table256 = []
        for xv in range(256):
            val = z.simplify(z.substitute(y_bv, (x_bv, z.BitVecVal(xv, 8))))
            if not z.is_bv_value(val):
                return None
            table256.append(val.as_long())
        aff = gf2_affine_from_table(table256)
        if aff is None or table256 == list(range(256)):
            return None
        mat_q, imm8 = aff
        from .smt_verify import _bv_gf2p8affine_byte
        try:
            prove(y_bv != _bv_gf2p8affine_byte(x_bv, z.BitVecVal(mat_q, 64), imm8), "ir_ptr_iv2_perm")
        except Reject:
            return None
        spec = BitPermSpec(matrix_qword=mat_q, imm8=imm8, reverse_bytes=False, use_gfni=("gfni" in feats))
        allow_eq_p2 = not load_after_store_p2
        induction_disjoint(1, 1, allow_equal=allow_eq_p2)
        return _MatchedLoop(
            func=fn,
            header_lbl=header_lbl,
            latch_lbl=header_lbl,
            preheader_lbl=preheader,
            exit_lbl=exit_lbl,
            iv_var=idx_var,
            n_var=idx_end,
            dst_ptr=out_init,
            src_ptr=src_base,
            spec=spec,
            in_stride=1,
            out_stride=1,
            allow_equal_ptrs=allow_eq_p2,
            iv_next_var=idx_next,
            ptr_iv_mode="idx_and_dst_ptr",
            ptr_end_var=idx_end,
            idx_init_var=idx_init,
            min_trip=32,
        )

    return None


# ===========================================================================
# Guarded LLVM-23 IR Rewriter (Runtime Overlap Guard + LCSSA Live-Out Repair!)
# ===========================================================================


def _rewrite_function_with_match(
    fn: _Function,
    match: _MatchedLoop,
    site_id: int,
) -> Optional[List[str]]:
    """Insert guarded fast-path preheader + exact SSA/LCSSA repair for `%iv_next` live-outs."""
    exit_blk = fn.blocks.get(match.exit_lbl)
    pre_blk = fn.blocks.get(match.preheader_lbl)
    hdr_blk = fn.blocks.get(match.header_lbl)
    if exit_blk is None or pre_blk is None or hdr_blk is None or not pre_blk.lines:
        return None

    # Check if any loop-internal SSA def (other than `iv_next_var`) is used outside the loop
    loop_blocks = {match.header_lbl, match.latch_lbl}
    loop_defs: Set[str] = set()
    for lbl in loop_blocks:
        for ln in fn.blocks[lbl].lines:
            m_d = re.match(rf"({V})\s*=", _strip_meta(ln))
            if m_d:
                loop_defs.add(m_d.group(1))

    # For validating loops, err_exit_lbl can still use `iv_var` because error path always comes from header!
    used_outside: Set[str] = set()
    for lbl in fn.block_order:
        if lbl in loop_blocks:
            continue
        if match.err_exit_lbl and lbl == match.err_exit_lbl:
            continue
        for ln in fn.blocks[lbl].lines:
            # An existing exit PHI consumes its incoming value on the
            # latch edge. Extend it below, never redirect it to a definition
            # in its own block (invalid dominance under LTO).
            if lbl == match.exit_lbl and "= phi " in ln:
                incoming = re.search(rf"\[\s*({A}),\s*%{re.escape(match.latch_lbl)}\s*\]", ln)
                if incoming and incoming[1] == match.iv_next_var:
                    ln = ln[:incoming.start()] + ln[incoming.end():]
            for v in loop_defs:
                if re.search(rf"{re.escape(v)}(?![-a-zA-Z$._0-9])", ln):
                    used_outside.add(v)

    # Only `iv_next_var` (whose exit value is provably `n_var`) may escape into normal post-loop blocks!
    bad_escapes = used_outside - ({match.iv_next_var} if match.iv_next_var else set())
    if bad_escapes:
        return None

    # Check exit_lbl PHIs referencing latch_lbl
    for ln in exit_blk.lines:
        if "= phi " in ln and f"%{match.latch_lbl}" in ln:
            m_inc = re.search(rf"\[\s*({A}),\s*%{re.escape(match.latch_lbl)}\s*\]", ln)
            if not m_inc or m_inc.group(1) not in (match.n_var, match.iv_next_var, "true", "false"):
                if not (m_inc and re.fullmatch(r"-?\d+", m_inc.group(1))):
                    return None

    pre_term = _strip_meta(pre_blk.lines[-1])
    if f"label %{match.header_lbl}" not in pre_term:
        return None

    pfx = f"pare_bp_{site_id}"
    guard_lbl = f"{pfx}.guard"
    call_lbl = f"{pfx}.call"
    resume_lbl = f"{pfx}.resume"

    sym = match.spec.symbol
    in_s = match.in_stride
    out_s = match.out_stride
    max_n = ((1 << 62) - 1) // max(in_s, out_s)

    # If `src_is_end_ptr` or pointer-IV mode, compute exact `(actual_src, actual_n, extra_ok)`!
    guard_lines = [f"{guard_lbl}:"]
    extra_ok: Optional[str] = None
    if match.ptr_iv_mode == "inplace_ptr":
        assert match.ptr_end_var is not None
        guard_lines.extend([
            f"  %{pfx}.p0_i = ptrtoint ptr {match.dst_ptr} to i64",
            f"  %{pfx}.p1_i = ptrtoint ptr {match.ptr_end_var} to i64",
            f"  %{pfx}.p_ord = icmp uge i64 %{pfx}.p1_i, %{pfx}.p0_i",
            f"  %{pfx}.n_cnt = sub i64 %{pfx}.p1_i, %{pfx}.p0_i",
        ])
        actual_src = match.dst_ptr
        actual_n = f"%{pfx}.n_cnt"
        extra_ok = f"%{pfx}.p_ord"
    elif match.ptr_iv_mode == "idx_and_dst_ptr":
        assert match.ptr_end_var is not None and match.idx_init_var is not None
        guard_lines.extend([
            f"  %{pfx}.i_ord = icmp uge i64 {match.ptr_end_var}, {match.idx_init_var}",
            f"  %{pfx}.n_cnt = sub i64 {match.ptr_end_var}, {match.idx_init_var}",
            f"  %{pfx}.src_base = getelementptr i8, ptr {match.src_ptr}, i64 {match.idx_init_var}",
        ])
        actual_src = f"%{pfx}.src_base"
        actual_n = f"%{pfx}.n_cnt"
        extra_ok = f"%{pfx}.i_ord"
    elif match.src_is_end_ptr:
        guard_lines.extend([
            f"  %{pfx}.neg_n = sub i64 0, {match.n_var}",
            f"  %{pfx}.src_base = getelementptr i8, ptr {match.src_ptr}, i64 %{pfx}.neg_n",
        ])
        actual_src = f"%{pfx}.src_base"
        actual_n = match.n_var
    else:
        actual_src = match.src_ptr
        actual_n = match.n_var

    if match.step_factor > 1:
        guard_lines.extend([
            f"  %{pfx}.step_rem = and i64 {actual_n}, {match.step_factor - 1}",
            f"  %{pfx}.step_ok = icmp eq i64 %{pfx}.step_rem, 0",
        ])
        if extra_ok is not None:
            guard_lines.append(f"  %{pfx}.extra_ok = and i1 {extra_ok}, %{pfx}.step_ok")
            extra_ok = f"%{pfx}.extra_ok"
        else:
            extra_ok = f"%{pfx}.step_ok"

    guard_lines.extend([
        f"  %{pfx}.ge_min = icmp uge i64 {actual_n}, {match.min_trip}",
        f"  %{pfx}.le_max = icmp ule i64 {actual_n}, {max_n}",
        f"  %{pfx}.len_ok0 = and i1 %{pfx}.ge_min, %{pfx}.le_max",
        f"  %{pfx}.len_ok = and i1 %{pfx}.len_ok0, {extra_ok if extra_ok else 'true'}",
        f"  %{pfx}.dst_i = ptrtoint ptr {match.dst_ptr} to i64",
        f"  %{pfx}.src_i = ptrtoint ptr {actual_src} to i64",
        f"  %{pfx}.in_b = mul i64 {actual_n}, {in_s}",
        f"  %{pfx}.out_b = mul i64 {actual_n}, {out_s}",
        f"  %{pfx}.dst_e = add i64 %{pfx}.dst_i, %{pfx}.out_b",
        f"  %{pfx}.src_e = add i64 %{pfx}.src_i, %{pfx}.in_b",
        f"  %{pfx}.nw1 = icmp uge i64 %{pfx}.dst_e, %{pfx}.dst_i",
        f"  %{pfx}.nw2 = icmp uge i64 %{pfx}.src_e, %{pfx}.src_i",
        f"  %{pfx}.nw = and i1 %{pfx}.nw1, %{pfx}.nw2",
        f"  %{pfx}.d1 = icmp ule i64 %{pfx}.dst_e, %{pfx}.src_i",
        f"  %{pfx}.d2 = icmp ule i64 %{pfx}.src_e, %{pfx}.dst_i",
        f"  %{pfx}.disj0 = or i1 %{pfx}.d1, %{pfx}.d2",
    ])
    if match.allow_equal_ptrs:
        guard_lines.extend([
            f"  %{pfx}.eqp = icmp eq i64 %{pfx}.dst_i, %{pfx}.src_i",
            f"  %{pfx}.disj = or i1 %{pfx}.disj0, %{pfx}.eqp",
        ])
    else:
        guard_lines.append(f"  %{pfx}.disj = or i1 %{pfx}.disj0, false")

    is_pack = isinstance(match.spec, BitPackSpec)
    is_val = is_pack and match.spec.has_validation
    if is_val:
        # B1 fix: page-safe 4 KiB chunking loop around validating leaf calls so 32-byte
        # vector loads NEVER cross into a following PROT_NONE page past an invalid byte!
        page_lbl = f"{pfx}.page"
        cont_lbl = f"{pfx}.cont"
        in_sh = in_s.bit_length() - 1
        guard_lines.extend([
            f"  %{pfx}.ok1 = and i1 %{pfx}.len_ok, %{pfx}.nw",
            f"  %{pfx}.ok = and i1 %{pfx}.ok1, %{pfx}.disj",
            f"  br i1 %{pfx}.ok, label %{page_lbl}, label %{match.header_lbl}",
            "",
            f"{page_lbl}:",
            f"  %{pfx}.cur_i = phi i64 [ 0, %{guard_lbl} ], [ %{pfx}.next_i, %{cont_lbl} ]",
            f"  %{pfx}.rem = sub i64 {actual_n}, %{pfx}.cur_i",
            f"  %{pfx}.src_off = mul i64 %{pfx}.cur_i, {in_s}",
            f"  %{pfx}.cur_src_i = add i64 %{pfx}.src_i, %{pfx}.src_off",
            f"  %{pfx}.pg_off = and i64 %{pfx}.cur_src_i, 4095",
            f"  %{pfx}.pg_rem_b = sub i64 4096, %{pfx}.pg_off",
            f"  %{pfx}.pg_rem_g = lshr i64 %{pfx}.pg_rem_b, {in_sh}",
            f"  %{pfx}.use_pg = icmp ult i64 %{pfx}.pg_rem_g, %{pfx}.rem",
            f"  %{pfx}.chunk = select i1 %{pfx}.use_pg, i64 %{pfx}.pg_rem_g, i64 %{pfx}.rem",
            f"  %{pfx}.chunk_ok = icmp uge i64 %{pfx}.chunk, {match.min_trip}",
            f"  br i1 %{pfx}.chunk_ok, label %{call_lbl}, label %{resume_lbl}",
            "",
            f"{call_lbl}:",
            f"  %{pfx}.cur_dst = getelementptr i8, ptr {match.dst_ptr}, i64 %{pfx}.cur_i",
            f"  %{pfx}.cur_src = getelementptr i8, ptr {actual_src}, i64 %{pfx}.src_off",
            f"  %{pfx}.done = call i64 @{sym}(ptr %{pfx}.cur_dst, ptr %{pfx}.cur_src, i64 %{pfx}.chunk)",
            f"  %{pfx}.next_i = add i64 %{pfx}.cur_i, %{pfx}.done",
            f"  %{pfx}.chunk_all_ok = icmp eq i64 %{pfx}.done, %{pfx}.chunk",
            f"  %{pfx}.all_ok = icmp eq i64 %{pfx}.next_i, {actual_n}",
            f"  %{pfx}.go_exit = and i1 %{pfx}.chunk_all_ok, %{pfx}.all_ok",
            f"  br i1 %{pfx}.go_exit, label %{match.exit_lbl}, label %{cont_lbl}",
            "",
            f"{cont_lbl}:",
            f"  br i1 %{pfx}.chunk_all_ok, label %{page_lbl}, label %{resume_lbl}",
            "",
            f"{resume_lbl}:",
            f"  %{pfx}.resume_i = phi i64 [ %{pfx}.cur_i, %{page_lbl} ], [ %{pfx}.next_i, %{cont_lbl} ]",
            f"  br label %{match.header_lbl}",
        ])
    elif is_pack:
        guard_lines.extend([
            f"  %{pfx}.ok1 = and i1 %{pfx}.len_ok, %{pfx}.nw",
            f"  %{pfx}.ok = and i1 %{pfx}.ok1, %{pfx}.disj",
            f"  br i1 %{pfx}.ok, label %{call_lbl}, label %{match.header_lbl}",
            "",
            f"{call_lbl}:",
            f"  %{pfx}.done = call i64 @{sym}(ptr {match.dst_ptr}, ptr {actual_src}, i64 {actual_n})",
            f"  br label %{match.exit_lbl}",
        ])
    else:
        guard_lines.extend([
            f"  %{pfx}.ok1 = and i1 %{pfx}.len_ok, %{pfx}.nw",
            f"  %{pfx}.ok = and i1 %{pfx}.ok1, %{pfx}.disj",
            f"  br i1 %{pfx}.ok, label %{call_lbl}, label %{match.header_lbl}",
            "",
            f"{call_lbl}:",
            f"  call void @{sym}(ptr {match.dst_ptr}, ptr {actual_src}, i64 {actual_n})",
            f"  br label %{match.exit_lbl}",
        ])

    out_lines = list(fn.raw_lines)
    term_rel = None
    for k in range(pre_blk.start_line - fn.start_idx, pre_blk.end_line - fn.start_idx):
        if f"label %{match.header_lbl}" in out_lines[k]:
            term_rel = k
    if term_rel is None:
        return None
    out_lines[term_rel] = re.sub(
        rf"label\s+%{re.escape(match.header_lbl)}(?![-a-zA-Z$._0-9])",
        f"label %{guard_lbl}",
        out_lines[term_rel],
    )

    # Update header PHIs: `%preheader` -> `%guard_lbl` (+ resume edge for validating!)
    for k in range(hdr_blk.start_line - fn.start_idx, hdr_blk.end_line - fn.start_idx):
        ln = out_lines[k]
        if "= phi " in ln:
            new_ln = re.sub(
                rf"(,\s*)%{re.escape(match.preheader_lbl)}(\s*\])",
                rf"\1%{guard_lbl}\2",
                ln,
            )
            if is_val and ln.strip().startswith(f"{match.iv_var} ="):
                new_ln = new_ln.rstrip() + f", [ %{pfx}.resume_i, %{resume_lbl} ]"
            out_lines[k] = new_ln

    # Update existing exit_lbl PHIs referencing latch_lbl
    for k in range(exit_blk.start_line - fn.start_idx, exit_blk.end_line - fn.start_idx):
        ln = out_lines[k]
        if "= phi " in ln and f"%{match.latch_lbl}" in ln:
            m_inc = re.search(rf"\[\s*({A}),\s*%{re.escape(match.latch_lbl)}\s*\]", ln)
            if m_inc:
                val_s = match.n_var if m_inc.group(1) == match.iv_next_var else m_inc.group(1)
                out_lines[k] = ln.rstrip() + f", [ {val_s}, %{call_lbl} ]"

    # If `iv_next_var` is used outside the loop (e.g. unrolled epilogue `%epil.init = phi [ 0, ... ], [ %9, %unr-lcssa ]`),
    # insert LCSSA merge PHI at the top of `exit_lbl` and rewrite all post-loop uses of `iv_next_var`!
    if match.iv_next_var and match.iv_next_var in used_outside:
        # A new two-input PHI must cover every incoming edge. Pointer
        # live-outs may carry provenance, so decline rather than substitute.
        if match.ptr_iv_mode == "inplace_ptr" or any(
            re.search(rf"label %{re.escape(match.exit_lbl)}(?![-a-zA-Z$._0-9])", ln)
            for lbl, block in fn.blocks.items() if lbl != match.latch_lbl for ln in block.lines
        ):
            return None
        iv_end_var = f"%{pfx}.iv_end"
        # Replace uses of `iv_next_var` in all non-loop blocks!
        for lbl in fn.block_order:
            if lbl in loop_blocks:
                continue
            b = fn.blocks[lbl]
            for k in range(b.start_line - fn.start_idx, b.end_line - fn.start_idx):
                if lbl == match.exit_lbl and "= phi " in out_lines[k]:
                    continue
                out_lines[k] = re.sub(
                    rf"{re.escape(match.iv_next_var)}(?![-a-zA-Z$._0-9])",
                    iv_end_var,
                    out_lines[k],
                )
        # Insert `iv_end_var = phi i64 [ %iv_next, %latch_lbl ], [ %n_var, %call_lbl ]` at top of exit_lbl!
        exit_insert_pos = exit_blk.start_line - fn.start_idx
        phi_line = f"  {iv_end_var} = phi i64 [ {match.iv_next_var}, %{match.latch_lbl} ], [ {match.n_var}, %{call_lbl} ]"
        out_lines.insert(exit_insert_pos, phi_line)

    # Adding consumers invalidates the original use counts in this function.
    body = [ln for ln in out_lines[:-1] if not ln.lstrip().startswith("uselistorder ")]
    return body + [""] + guard_lines + [out_lines[-1]]


# ===========================================================================
# Top-Level `rewrite(text) -> (new_text, sites, specs, rejected)`
# ===========================================================================


def rewrite(
    text: str, *, reserved: Optional[Set[Tuple[str, str]]] = None
) -> Tuple[str, List[Dict[str, object]], Dict[str, BitSpec], Counter]:
    """Scan LLVM-23 IR module, symbolically lift & prove bit-level loops, and emit guarded rewrites."""
    rejected: Counter = Counter()
    sites: List[Dict[str, object]] = []
    specs: Dict[str, BitSpec] = {}

    m_triple = re.search(r'^target\s+triple\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if m_triple and not m_triple.group(1).startswith("x86_64"):
        rejected["non_x86_64_triple"] += 1
        return text, sites, specs, rejected

    attr_groups = _parse_attr_groups(text)
    const_globals = parse_immutable_byte_globals(text)
    lines = text.splitlines()
    funcs = _parse_functions(lines)

    replacements: Dict[Tuple[int, int], List[str]] = {}
    site_counter = 0

    for fn in funcs:
        attr_txt = attr_groups.get(fn.attr_group, "") if fn.attr_group else ""
        feats = compute_effective_features(attr_txt)
        if not ("avx2" in feats or "bmi2" in feats):
            continue

        matched: Optional[_MatchedLoop] = None
        for blk_lbl in fn.block_order:
            if reserved and (fn.name, blk_lbl) in reserved:
                rejected["already_rewritten"] += 1
                continue
            m: Optional[_MatchedLoop] = None
            for lifter in (
                _try_lift_single_block_loop,
                _try_lift_validating_pack_loop,
                _try_lift_ptr_iv_loop,
            ):
                try:
                    m = lifter(fn, blk_lbl, const_globals, feats, rejected)
                except Reject:
                    rejected["lifter_rejected"] += 1
                    m = None
                except Exception:
                    rejected["lifter_exception"] += 1
                    m = None
                if m is not None:
                    break
            if m is not None:
                matched = m
                break

        if matched is None:
            continue

        new_fn_lines = _rewrite_function_with_match(fn, matched, site_counter)
        if new_fn_lines is None:
            rejected["rewrite_phi_guard_declined"] += 1
            continue

        site_counter += 1
        replacements[(fn.start_idx, fn.end_idx)] = new_fn_lines
        sym = matched.spec.symbol
        specs[sym] = matched.spec
        sites.append({
            "function": fn.name,
            "header": matched.header_lbl,
            "symbol": sym,
            "family": (
                "bitpack" if isinstance(matched.spec, BitPackSpec)
                else ("bitunpack" if isinstance(matched.spec, BitUnpackSpec) else "bitperm")
            ),
            "in_stride": matched.in_stride,
            "out_stride": matched.out_stride,
            "allow_equal_ptrs": matched.allow_equal_ptrs,
        })

    if not replacements:
        return text, sites, specs, rejected

    out_lines: List[str] = []
    idx = 0
    for start, end in sorted(replacements.keys()):
        out_lines.extend(lines[idx:start])
        out_lines.extend(replacements[(start, end)])
        idx = end + 1
    out_lines.extend(lines[idx:])

    decl_lines: List[str] = []
    for sym, sp in sorted(specs.items()):
        if f"@{sym}(" in text:
            continue
        if isinstance(sp, BitPackSpec):
            decl_lines.append(f"declare hidden i64 @{sym}(ptr, ptr, i64) nounwind")
        else:
            decl_lines.append(f"declare hidden void @{sym}(ptr, ptr, i64) nounwind")

    if decl_lines:
        out_lines.append("")
        out_lines.extend(decl_lines)

    result = "\n".join(out_lines) + "\n"
    result = re.sub(r"^uselistorder(?:_bb)? .*\n", "", result, flags=re.M)
    return result, sites, specs, rejected
