"""General LLVM-23 IR Rewriter & Dual-Solver Translation Validator for `pare_x86_math_synth`.

Mirrors `tools/pare_x86_loopsynth/ir_tv.py`:
  * `rewrite(text) -> (new_text, sites, kernels, rejected)`
  * Strictly per-function `"target-features"` gated (zero module-wide union).
  * Complete loop-body consumption + dual-solver `Bitwuzla+Z3` `UNSAT` equivalence
    proofs (zero heuristics, zero hardcoded crate/function names or CRC polynomials).
  * Supports all 4 highest-impact real-Rust math families:
      1. Arbitrary CRC32 (reflected & normal MSB-first; single-table, slice-by-4/8/16
         scalar & `llvm.masked.gather`, and bit-by-bit loops) -> `VPCLMULQDQ` (128B)
         or `PCLMULQDQ` (64B)
      2. `adx_sub_borrow_u64` (`dst[i] -= src[i] + borrow`)
      3. `adx_mul_acc_u32` & `adx_add_carry_u32` (32-bit multi-limb arithmetic)
      4. `avx2_dot_i16_i32` & `avx2_dot_{u8,i8}_{u8,i8}_i32` (bit-exact mod-2^32 dot)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import re
import struct
from typing import Dict, List, Optional, Sequence, Tuple, Union

import z3 as z

from .gf2_math import (
    crc32_normal_reference,
    crc32_reflected_reference,
)
from .ir_lifter import (
    _RE_GLOBAL_CSTR,
    _RE_GLOBAL_INT_ARR,
    _RE_GLOBAL_NESTED_INT_ARR,
    _nested_entries,
    _typed_entries,
    parse_llvm_cstr,
    verify_crc_table_entries,
)
from .proof import (
    Crc32Spec,
    DotSpec,
    MathSpec,
    Reject,
    WideMathSpec,
    induction,
    prove,
    require,
    synth,
)
from .smt_verify import verify_crc_table_gf2

# ===========================================================================
# LLVM-23 IR Regex Grammar
# ===========================================================================

NAME = r"[-a-zA-Z$._0-9]+"
V = "%" + NAME
G = "@" + NAME
A = rf"(?:{V}|-?\d+|true|false)"

ASSIGN = re.compile(rf"({V}) = (.*)")
PHI = re.compile(
    rf"phi (i\d+|ptr) \[ ({A}), %({NAME}) \], \[ ({A}), %({NAME}) \]"
)
BR_COND = re.compile(rf"br i1 ({V}), label %({NAME}), label %({NAME})")
BR_UNCOND = re.compile(rf"br label %({NAME})")

GEP_SCALAR = re.compile(
    rf"getelementptr (?:inbounds )?(?:nuw )?(?:nusw )?"
    rf"(i8|i16|i32|i64|\[2 x i8\]|\[4 x i8\]|\[8 x i8\]), ptr ({V}), i64 ({A})"
)
GEP_TABLE_1 = re.compile(
    rf"getelementptr (?:inbounds )?(?:nuw )?(?:nusw )?"
    rf"(i32|\[4 x i8\]), ptr ({G}), i64 ({A})"
)
GEP_TABLE_CONST_OFF = re.compile(
    rf"getelementptr (?:inbounds )?(?:nuw )?(?:nusw )?"
    rf"(i32|\[4 x i8\]), ptr getelementptr (?:inbounds )?(?:nuw )?(?:nusw )?"
    rf"\(i8, ptr ({G}), i64 (\d+)\), i64 ({A})"
)
GEP_TABLE_2D = re.compile(
    rf"getelementptr (?:inbounds )?(?:nuw )?(?:nusw )?"
    rf"\[256 x i32\], ptr ({G}), i64 0, i64 ({A})"
)
GEP_TABLE_3D = re.compile(
    rf"getelementptr (?:inbounds )?(?:nuw )?(?:nusw )?"
    rf"\[\d+ x \[256 x i32\]\], ptr ({G}), i64 0, i64 (\d+), i64 ({A})"
)
GEP_VEC_GATHER = re.compile(
    rf"getelementptr (?:inbounds )?(?:nuw )?(?:nusw )?"
    rf"(?:i32|\[4 x i8\]), <(\d+) x ptr> <([^>]+)>, <\1 x i64> ({V})"
)

LOAD_SCALAR = re.compile(rf"load i(1|8|16|32|64), ptr ({V}), align \d+")
LOAD_VEC_I8 = re.compile(rf"load <(\d+) x i8>, ptr ({V}), align \d+")
LOAD_VEC_I16 = re.compile(rf"load <(\d+) x i16>, ptr ({V}), align \d+")
STORE_SCALAR = re.compile(rf"store i(32|64) ({A}), ptr ({V}), align \d+")

PHI_VEC = re.compile(
    rf"phi <(\d+) x i(\d+)> \[ (zeroinitializer|{V}), %({NAME}) \], \[ (zeroinitializer|{V}), %({NAME}) \]"
)
VEC_CAST = re.compile(
    rf"(zext|sext) (?:nneg )?<(\d+) x i(\d+)> ({V}) to <\2 x i(\d+)>"
)
VEC_MUL = re.compile(
    rf"mul (?:(?:nuw|nsw) )*<(\d+) x i(\d+)> ({V}), ({V})"
)
VEC_ADD = re.compile(
    rf"add (?:(?:nuw|nsw) )*<(\d+) x i(\d+)> ({V}), ({V})"
)
VEC_REDUCE_ADD = re.compile(
    rf"(?:tail )?call i32 @llvm\.vector\.reduce\.add\.v(\d+)i32\(<\1 x i32> ({V})\)"
)

CMP = re.compile(
    rf"icmp (?:samesign )?(eq|ne|[us][lg][et]) (ptr|i\d+) ({A}), ({A})"
)
ARITH = re.compile(
    rf"(or|and|xor|add|sub|mul|shl|lshr|ashr) (?:(?:nuw|nsw|disjoint|exact) )*i(\d+) ({A}), ({A})"
)
CAST = re.compile(
    rf"(trunc|zext|sext) (?:(?:nuw|nsw|nneg) )*i(\d+) ({A}) to i(\d+)"
)
SELECT = re.compile(rf"select i1 ({A}), i(\d+) ({A}), i\2 ({A})")
FREEZE = re.compile(rf"freeze i(\d+) ({A})")

OV = re.compile(
    rf"(?:tail )?call \{{ i(32|64|128), i1 \}} @llvm\.u(add|sub|mul)\.with\.overflow\.i\1"
    rf"\(i\1 ({A}), i\1 ({A})\)"
)
ADC_SBB = re.compile(
    rf"(?:tail )?call \{{ i8, i(32|64) \}} @llvm\.x86\.(addcarry|subborrow)\.\1"
    rf"\(i8 ({A}), i\1 ({A}), i\1 ({A})\)"
)
EXTRACT = re.compile(rf"extractvalue \{{ i\d+, i\d+ \}} ({V}), ([01])")

# Vector ops for LLVM-23 slice-by-N CRC32 lowering
INSERTELEMENT = re.compile(
    rf"insertelement <(\d+) x i(\d+)> (poison|undef|{V}), i\2 ({A}), i\d+ (\d+)"
)
SHUFFLEVECTOR = re.compile(
    rf"shufflevector <(\d+) x i(\d+)> ({V}), <\1 x i\2> (?:poison|undef|({V})), "
    rf"<(\d+) x i32> (zeroinitializer|<[^>]+>)"
)
VEC_ZEXT = re.compile(
    rf"zext (?:nneg )?<(\d+) x i(\d+)> ({V}) to <\1 x i(\d+)>"
)
VEC_BINOP_CONST = re.compile(
    rf"(lshr|shl|and|xor|or) (?:(?:nuw|nsw|disjoint|exact) )*<(\d+) x i(\d+)> ({V}), <([^>]+)>"
)
VEC_BINOP_REG = re.compile(
    rf"(lshr|shl|and|xor|or) (?:(?:nuw|nsw|disjoint|exact) )*<(\d+) x i(\d+)> ({V}), ({V})"
)
MASKED_GATHER = re.compile(
    rf"(?:tail )?call <(\d+) x i32> @llvm\.masked\.gather\.v\1i32\.v\1p0"
    rf"\(<\1 x ptr> (?:align \d+ )?({V}), <\1 x i1> (?:splat \(i1 true\)|<[^>]+>), <\1 x i32> (?:poison|undef)\)"
)
VEC_REDUCE_XOR = re.compile(
    rf"(?:tail )?call i32 @llvm\.vector\.reduce\.xor\.v(\d+)i32\(<\1 x i32> ({V})\)"
)

IGNORABLE_CALL = re.compile(
    r"^(?:tail )?call void @llvm\.(?:experimental\.noalias\.scope\.decl|assume|lifetime\.(?:start|end)[^\s(]*)\("
)

FUNCTION = re.compile(
    rf"^(define [^\n@]*@({NAME})\([^\n]*?\) [^\n]*?#(\d+)[^\n]*\{{\n)(.*?)^\}}",
    re.M | re.S,
)
LABEL = re.compile(rf"^({NAME}):[^\n]*\n", re.M)


# ===========================================================================
# Z3 Bitvector Helpers
# ===========================================================================


def clean(line: str) -> str:
    return line.strip().split(", !", 1)[0]


def names(s: str) -> set:
    return set(re.findall(V, s))


def bv(n: Union[int, str], w: int) -> z.BitVecNumRef:
    if isinstance(n, str):
        n = int({"true": "1", "false": "0"}.get(n, n))
    return z.BitVecVal(n & ((1 << w) - 1), w)


def bit(p: z.BoolRef) -> z.BitVecRef:
    return z.If(p, bv(1, 1), bv(0, 1))


def resize(x: z.BitVecRef, w: int) -> z.BitVecRef:
    if x.size() == w:
        return x
    return z.ZeroExt(w - x.size(), x) if w > x.size() else z.Extract(w - 1, 0, x)


def sresize(x: z.BitVecRef, w: int) -> z.BitVecRef:
    if x.size() == w:
        return x
    return z.SignExt(w - x.size(), x) if w > x.size() else z.Extract(w - 1, 0, x)


def value(env: Dict[str, object], x: str, w: int) -> z.BitVecRef:
    if x.startswith("%"):
        require(x in env and z.is_bv(env[x]) and env[x].size() == w, "unbound operand")
        return env[x]  # type: ignore[return-value]
    return bv(x, w)


def lift(rhs: str, env: Dict[str, object]) -> object:
    """Lift side-effect-free total bit/vector operations into Z3 bitvectors."""
    if m := ARITH.fullmatch(rhs):
        op, w_s, x, y = m.groups()
        w = int(w_s)
        a, b = value(env, x, w), value(env, y, w)
        return {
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
    if m := CAST.fullmatch(rhs):
        op, src_w, x, dst_w = m[1], int(m[2]), m[3], int(m[4])
        v = value(env, x, src_w)
        if op == "sext":
            return sresize(v, dst_w)
        return resize(v, dst_w)
    if (m := CMP.fullmatch(rhs)) and m[2] != "ptr":
        w = int(m[2][1:])
        a, b = value(env, m[3], w), value(env, m[4], w)
        return bit(
            {
                "eq": a == b,
                "ne": a != b,
                "ult": z.ULT(a, b),
                "ule": z.ULE(a, b),
                "ugt": z.UGT(a, b),
                "uge": z.UGE(a, b),
                "slt": a < b,
                "sle": a <= b,
                "sgt": a > b,
                "sge": a >= b,
            }[m[1]]
        )
    if m := SELECT.fullmatch(rhs):
        w = int(m[2])
        return z.If(value(env, m[1], 1) == 1, value(env, m[3], w), value(env, m[4], w))
    if m := FREEZE.fullmatch(rhs):
        return value(env, m[2], int(m[1]))
    if m := OV.fullmatch(rhs):
        w = int(m[1])
        op = m[2]
        x, y = value(env, m[3], w), value(env, m[4], w)
        if op == "add":
            a, b = resize(x, w + 1), resize(y, w + 1)
            s = a + b
            return x + y, bit(z.LShR(s, w) != 0)
        if op == "sub":
            return x - y, bit(z.ULT(x, y))
        a, b = resize(x, 2 * w), resize(y, 2 * w)
        s = a * b
        return x * y, bit(z.LShR(s, w) != 0)
    if m := ADC_SBB.fullmatch(rhs):
        w = int(m[1])
        op = m[2]
        cin = resize(bit(value(env, m[3], 8) != 0), w + 1)
        a = resize(value(env, m[4], w), w + 1)
        b = resize(value(env, m[5], w), w + 1)
        if op == "addcarry":
            s = a + b + cin
            return resize(z.LShR(s, w), 8), resize(s, w)
        # subborrow: a - b - cin
        s = a - b - cin
        return resize(z.LShR(s, w), 8), resize(s, w)
    if m := EXTRACT.fullmatch(rhs):
        require(isinstance(env.get(m[1]), tuple), "extractvalue non-tuple")
        return env[m[1]][int(m[2])]  # type: ignore[index]
    if m := INSERTELEMENT.fullmatch(rhs):
        n, w, base_s, val_s, idx_s = int(m[1]), int(m[2]), m[3], m[4], int(m[5])
        require(0 <= idx_s < n, "insertelement OOB")
        if base_s.startswith("%"):
            prev_v = env.get(base_s)
            require(isinstance(prev_v, tuple) and len(prev_v) == n, "insertelement base vec")
            base_v: List[object] = list(prev_v)
        else:
            base_v = [None] * n
        base_v[idx_s] = value(env, val_s, w)
        return tuple(base_v)
    if m := SHUFFLEVECTOR.fullmatch(rhs):
        n, w, a_s, b_s, out_n_s, mask_s = (
            int(m[1]),
            int(m[2]),
            m[3],
            m[4],
            int(m[5]),
            m[6],
        )
        va = env.get(a_s)
        require(isinstance(va, tuple) and len(va) == n, "shuffle operand a")
        vb = env.get(b_s) if b_s else tuple([None] * n)
        require(isinstance(vb, tuple) and len(vb) == n, "shuffle operand b")
        combined = list(va) + list(vb)
        if mask_s == "zeroinitializer":
            idxs: List[Optional[int]] = [0] * out_n_s
        else:
            idxs = []
            for tok in mask_s[1:-1].split(","):
                tok = tok.strip()
                parts = tok.split()
                if len(parts) == 2 and parts[1] in ("poison", "undef"):
                    idxs.append(None)
                elif len(parts) == 2 and parts[0] == "i32":
                    idxs.append(int(parts[1]))
                else:
                    raise Reject("shuffle mask parse")
        require(len(idxs) == out_n_s, "shuffle mask length")
        out = []
        for idx in idxs:
            if idx is None:
                out.append(None)
            else:
                require(0 <= idx < len(combined), "shuffle index OOB")
                out.append(combined[idx])
        return tuple(out)
    if m := VEC_ZEXT.fullmatch(rhs):
        n, src_w, v_s, dst_w = int(m[1]), int(m[2]), m[3], int(m[4])
        vv = env.get(v_s)
        require(isinstance(vv, tuple) and len(vv) == n, "vec zext operand")
        return tuple(
            resize(el, dst_w) if el is not None else None  # type: ignore[arg-type]
            for el in vv
        )
    if m := VEC_BINOP_CONST.fullmatch(rhs):
        op, n, w, v_s, consts_s = m[1], int(m[2]), int(m[3]), m[4], m[5]
        vv = env.get(v_s)
        require(isinstance(vv, tuple) and len(vv) == n, "vec binop operand")
        cs = []
        for tok in consts_s.split(","):
            parts = tok.strip().split()
            require(len(parts) == 2 and parts[0] == f"i{w}", "vec const element")
            cs.append(bv(parts[1], w))
        require(len(cs) == n, "vec const length")
        fn = {
            "lshr": z.LShR,
            "shl": z.BitVecRef.__lshift__,
            "and": z.BitVecRef.__and__,
            "xor": z.BitVecRef.__xor__,
            "or": z.BitVecRef.__or__,
        }[op]
        return tuple(
            fn(el, c) if el is not None else None  # type: ignore[arg-type]
            for el, c in zip(vv, cs)
        )
    if m := VEC_BINOP_REG.fullmatch(rhs):
        op, n, w, a_s, b_s = m[1], int(m[2]), int(m[3]), m[4], m[5]
        va, vb = env.get(a_s), env.get(b_s)
        require(
            isinstance(va, tuple) and isinstance(vb, tuple) and len(va) == len(vb) == n,
            "vec reg binop",
        )
        fn = {
            "lshr": z.LShR,
            "shl": z.BitVecRef.__lshift__,
            "and": z.BitVecRef.__and__,
            "xor": z.BitVecRef.__xor__,
            "or": z.BitVecRef.__or__,
        }[op]
        return tuple(
            fn(x, y) if (x is not None and y is not None) else None  # type: ignore[arg-type]
            for x, y in zip(va, vb)
        )
    if m := VEC_REDUCE_XOR.fullmatch(rhs):
        n, v_s = int(m[1]), m[2]
        vv = env.get(v_s)
        require(isinstance(vv, tuple) and len(vv) == n, "vec reduce operand")
        acc = bv(0, 32)
        for el in vv:
            require(el is not None and z.is_bv(el) and el.size() == 32, "vec reduce lane")
            acc = acc ^ el  # type: ignore[operator]
        return acc
    raise Reject("unmodelled instruction")


# ===========================================================================
# Block Parsing & CFG Edit Engine (mirrors loopsynth/ir_tv.py)
# ===========================================================================


def parse_block(body: str) -> Tuple[List[Tuple[Optional[str], str]], Tuple[str, str, str]]:
    lines = []
    for raw in body.splitlines():
        s = raw.strip()
        if not s or s.startswith(";") or s.startswith("#dbg_"):
            continue
        c = clean(s)
        if IGNORABLE_CALL.match(c):
            continue
        lines.append(c)
    require(bool(lines), "empty block")
    br = BR_COND.fullmatch(lines.pop())
    require(br is not None, "non-conditional loop branch")
    ops: List[Tuple[Optional[str], str]] = []
    for line in lines:
        if m := ASSIGN.fullmatch(line):
            ops.append((m[1], m[2]))
        else:
            require(STORE_SCALAR.fullmatch(line) is not None, "unmodelled side effect")
            ops.append((None, line))
    return ops, br.groups()  # type: ignore[return-value]


def phis(
    ops: List[Tuple[Optional[str], str]], latch: str
) -> Tuple[Dict[str, Tuple[str, str, str, str]], str]:
    result: Dict[str, Tuple[str, str, str, str]] = {}
    while ops and ops[0][0] is not None and (m := PHI.fullmatch(ops[0][1])):
        name, _ = ops.pop(0)
        assert name is not None
        ty, x, a, y, b = m.groups()
        if a == latch:
            x, a, y, b = y, b, x, a
        require(a != latch and b == latch, "multi-entry or malformed phi")
        result[name] = (ty, x, y, a)
    require(bool(result), "no loop phis")
    preds = {a for _, _, _, a in result.values()}
    require(len(preds) == 1, "multiple preheaders")
    return result, next(iter(preds))


def inc_i64(rhs: str, iv: str, step: int) -> bool:
    m = ARITH.fullmatch(rhs)
    if not m or m[2] != "64":
        return False
    if m[1] == "add" and m[3] == iv and m[4] == str(step):
        return True
    if m[1] == "sub" and m[3] == iv and m[4] == str(-step):
        return True
    return False


def gep_step(rhs: str, iv: str, elem_ty: str, step: int) -> bool:
    m = GEP_SCALAR.fullmatch(rhs)
    return bool(m and m[1] == elem_ty and m[2] == iv and m[3] == str(step))


class Edit:
    def __init__(self, blocks: Dict[str, str], h: str, pre: str, seq: int):
        self.blocks, self.h, self.pre = blocks, h, pre
        self.prefix = f"ms.{seq}."
        self.guard = self.prefix + "guard"
        self.fast = self.prefix + "fast"
        self.before: List[str] = []
        self.after: List[str] = []
        self.changes: Dict[str, str] = {}
        self.proofs: List[Dict[str, object]] = []
        self.guards: List[str] = []
        self.dest = ""
        self.spec: Optional[MathSpec] = None
        self.k = None
        self.decl = ""
        self.meta: Dict[str, object] = {}

    def emit(self, op: str, fast: bool = False) -> str:
        name = "%" + self.prefix + str(len(self.before) + len(self.after))
        (self.after if fast else self.before).append(f"  {name} = {op}\n")
        return name

    def check(self, op: str) -> None:
        self.guards.append(self.emit(op))

    def call(self, spec: MathSpec, args: Sequence[str], ret_ty: str, read_only: bool) -> str:
        self.spec = spec
        self.k = synth(spec)
        params = ", ".join(
            "ptr captures(none)" if x.startswith("ptr ") else x.split()[0]
            for x in args
        )
        effects = "read" if read_only else "readwrite"
        self.decl = (
            f"declare hidden {ret_ty} @{self.k.symbol}({params}) "
            f"nounwind nofree nosync willreturn memory(argmem: {effects})"
        )
        return self.emit(f"call {ret_ty} @{self.k.symbol}(" + ", ".join(args) + ")", True)

    def apply(self) -> None:
        lines = self.blocks[self.pre].splitlines(True)
        j = max(
            i
            for i, l in enumerate(lines)
            if l.strip() and not l.lstrip().startswith((";", "#dbg_"))
        )
        edge = rf"label %{re.escape(self.h)}(?![-\w$.])"
        require(
            clean(lines[j]).startswith("br ") and len(re.findall(edge, lines[j])) == 1,
            "preheader branch edge",
        )
        lines[j] = re.sub(edge, "label %" + self.guard, lines[j])
        self.blocks[self.pre] = "".join(lines)
        require(bool(self.guards), "missing guards")
        ok = self.guards[0]
        for cond in self.guards[1:]:
            ok = self.emit(f"and i1 {ok}, {cond}")
        self.blocks[self.guard] = (
            "".join(self.before)
            + f"  br i1 {ok}, label %{self.fast}, label %{self.h}\n"
        )
        self.blocks[self.fast] = "".join(self.after) + f"  br label %{self.dest}\n"
        self.blocks.update(self.changes)

    def header(self) -> None:
        def incoming(m: re.Match) -> str:
            return m[0].replace(f", %{self.pre} ]", f", %{self.guard} ]")

        self.changes[self.h] = re.sub(
            rf"^  ({V}) = phi [^\n]*?\], \[ [^\]]+\]",
            incoming,
            self.blocks[self.h],
            flags=re.M,
        )

    def merge(
        self,
        exit_lbl: str,
        results: Dict[str, Tuple[str, str]],
        local: set,
    ) -> None:
        self.dest = self.prefix + "merge"
        join = ""
        renames: Dict[str, str] = {}
        for old, (ty, new) in results.items():
            name = "%" + self.prefix + "out" + str(len(renames))
            renames[old] = name
            join += (
                f"  {name} = phi {ty} [ {old}, %{self.h} ], [ {new}, %{self.fast} ]\n"
            )
        for label, body in self.blocks.items():
            if label == self.h:
                continue
            used = names(body) & local
            require(used <= results.keys(), "unexpected live-out")
            if used:
                body = re.sub(
                    r'"[^"\n]*"|' + V, lambda m: renames.get(m[0], m[0]), body
                )
            if label == exit_lbl:
                body = re.sub(
                    rf", %{re.escape(self.h)} \]", f", %{self.dest} ]", body
                )
            if body != self.blocks[label]:
                self.changes[label] = body
        require(self.pre not in self.changes, "preheader uses loop local")
        self.header()
        self.changes[self.h] = re.sub(
            rf"label %{re.escape(exit_lbl)}(?![-\w$.])",
            "label %" + self.dest,
            self.changes[self.h],
        )
        self.changes[self.dest] = join + f"  br label %{exit_lbl}\n"


# ===========================================================================
# Verified Symbolic CRC32 Table Extraction (Bitwuzla + Z3 UNSAT)
# ===========================================================================


@dataclass(frozen=True)
class VerifiedCrc32Table:
    symbol: str
    poly: int
    reflected: bool
    slices: Tuple[Tuple[int, ...], ...]
    proof: Dict[str, object]


@lru_cache(128)
def _prove_crc32_table_cached(
    poly: int, reflected: bool, slices: Tuple[Tuple[int, ...], ...]
) -> Dict[str, object]:
    """Dual-solver Bitwuzla+Z3 UNSAT proof of T[0] and all higher slice-by-K tables."""
    t0 = slices[0]
    res = verify_crc_table_gf2(t0, poly, reflected=reflected, bits=32)
    require(
        res.verified and res.bitwuzla_status == "unsat" and res.z3_status == "unsat",
        "CRC table GF(2) verification failed",
    )
    # Verify exact GF(2) linearity of every slice and higher-slice recurrence.
    for s_idx, tbl in enumerate(slices):
        require(len(tbl) == 256 and tbl[0] == 0, "CRC slice linearity")
        for x in range(256):
            lin = 0
            for j in range(8):
                if (x >> j) & 1:
                    lin ^= tbl[1 << j]
            require(tbl[x] == lin, "CRC slice non-linear")
        if s_idx > 0:
            prev = slices[s_idx - 1]
            for x in range(256):
                if reflected:
                    exp = ((prev[x] >> 8) ^ t0[prev[x] & 0xFF]) & 0xFFFFFFFF
                else:
                    exp = (((prev[x] << 8) & 0xFFFFFFFF) ^ t0[(prev[x] >> 24) & 0xFF]) & 0xFFFFFFFF
                require(tbl[x] == exp, "CRC higher slice mismatch")
    # Prove the basis-vector recurrence for higher slices in Bitwuzla+Z3 as well.
    if len(slices) > 1:
        x_bv = z.BitVec("idx", 8)
        errs = []
        for s_idx in range(1, len(slices)):
            prev_val = _gf2_table_lookup(x_bv, slices[s_idx - 1])
            cur_val = _gf2_table_lookup(x_bv, slices[s_idx])
            if reflected:
                step = z.LShR(prev_val, 8) ^ _gf2_table_lookup(z.Extract(7, 0, prev_val), t0)
            else:
                step = (prev_val << 8) ^ _gf2_table_lookup(z.Extract(31, 24, prev_val), t0)
            errs.append(cur_val != step)
        bad_rec = errs[0] if len(errs) == 1 else z.Or(*errs)
        prove(bad_rec, f"CRC32 slice-by-{len(slices)} recurrence", fixed=True)
    return dict(
        property=f"crc32_table_gf2(poly=0x{poly:08x},ref={reflected},slices={len(slices)})",
        bitwuzla=res.bitwuzla_status,
        z3=res.z3_status,
        table_sha256=sha256(b"".join(struct.pack("<256I", *s) for s in slices)).hexdigest(),
    )


def _gf2_table_lookup(idx8: z.BitVecRef, table_vals: Sequence[int]) -> z.BitVecRef:
    """Exact GF(2)-linear 8-bit lookup into a verified 256-entry CRC32 table."""
    acc = bv(0, 32)
    for j in range(8):
        basis = table_vals[1 << j]
        if basis:
            acc = acc ^ z.If(z.Extract(j, j, idx8) == 1, bv(basis, 32), bv(0, 32))
    return acc


def _extract_verified_crc32_tables(text: str) -> Dict[str, VerifiedCrc32Table]:
    tables: Dict[str, VerifiedCrc32Table] = {}

    if ' x i8] c"' in text:
        for m in _RE_GLOBAL_CSTR.finditer(text):
            sym = m.group(1)
            sz = int(m.group(2))
            if sz < 1024 or (sz % 1024) != 0 or sz > 65536:
                continue
            raw = parse_llvm_cstr(m.group(3))
            if len(raw) != sz:
                continue
            t0 = struct.unpack_from("<256I", raw, 0)
            res = verify_crc_table_entries(t0, 32)
            if res is None:
                continue
            poly, reflected = res
            max_slices = sz // 1024
            slice_list: List[Tuple[int, ...]] = [t0]
            for s in range(1, max_slices):
                ts = struct.unpack_from("<256I", raw, s * 1024)
                prev = slice_list[-1]
                ok = True
                for i in range(256):
                    if reflected:
                        exp = ((prev[i] >> 8) ^ t0[prev[i] & 0xFF]) & 0xFFFFFFFF
                    else:
                        exp = (((prev[i] << 8) & 0xFFFFFFFF) ^ t0[(prev[i] >> 24) & 0xFF]) & 0xFFFFFFFF
                    if ts[i] != exp:
                        ok = False
                        break
                if ok:
                    slice_list.append(ts)
                else:
                    break
            slices = tuple(slice_list)
            try:
                pf = _prove_crc32_table_cached(poly, reflected, slices)
            except Reject:
                continue
            tables[sym] = VerifiedCrc32Table(sym, poly, reflected, slices, pf)

    if "[256 x i32]" in text:
        for m in _RE_GLOBAL_INT_ARR.finditer(text):
            sym, bits_s = m.group(1), m.group(2)
            if sym in tables or bits_s != "32":
                continue
            vals = _typed_entries(m[3], 32)
            if len(vals) != 256:
                continue
            res = verify_crc_table_entries(vals, 32)
            if res is None:
                continue
            poly, reflected = res
            try:
                pf = _prove_crc32_table_cached(poly, reflected, (vals,))
            except Reject:
                continue
            tables[sym] = VerifiedCrc32Table(sym, poly, reflected, (vals,), pf)

        for m in _RE_GLOBAL_NESTED_INT_ARR.finditer(text):
            sym, k_s, bits_s = m.group(1), int(m.group(2)), m.group(3)
            if sym in tables or bits_s != "32" or k_s > 16:
                continue
            slices = _nested_entries(text, m)
            if not slices:
                continue
            res = verify_crc_table_entries(slices[0], 32)
            if res is None:
                continue
            poly, reflected = res
            try:
                pf = _prove_crc32_table_cached(poly, reflected, slices)
            except Reject:
                continue
            tables[sym] = VerifiedCrc32Table(sym, poly, reflected, slices, pf)

    return tables


# ===========================================================================
# Reference Symbolic GF(2) CRC32 Step (Exact 8-bit/byte Bit-Level Spec)
# ===========================================================================


def _bv_crc32_bytes(
    crc_in: z.BitVecRef, byte_bvs: Sequence[z.BitVecRef], poly: int, reflected: bool
) -> z.BitVecRef:
    """Bit-exact symbolic CRC32 over `len(byte_bvs)` symbolic bytes."""
    c = crc_in
    p = bv(poly, 32)
    zero = bv(0, 32)
    for b in byte_bvs:
        if reflected:
            c = c ^ z.ZeroExt(24, b)
            for _ in range(8):
                c = z.LShR(c, 1) ^ z.If(z.Extract(0, 0, c) == 1, p, zero)
        else:
            c = c ^ (z.ZeroExt(24, b) << 24)
            for _ in range(8):
                c = (c << 1) ^ z.If(z.Extract(31, 31, c) == 1, p, zero)
    return c


@lru_cache(128)
def _prove_crc32_1byte_linear_basis(poly: int, reflected: bool) -> Dict[str, object]:
    """Prove via Bitwuzla+Z3 UNSAT that 1-byte bit-level CRC32 equals its GF(2) linear basis map.

    Because the 8-step bit-level CRC32 recurrence uses only XOR, constant shifts, and
    1-bit constant-poly conditional XOR, it is strictly GF(2)-linear in `(c, b)`.
    We verify agreement at 0, on all 4 byte coordinates of `c`, and on the 8-bit input `b`
    (each an 8-bit symbolic Bitwuzla+Z3 UNSAT query taking ~2 ms for ANY 32-bit polynomial!).
    """
    c_bv = z.BitVec("c", 32)
    b_bv = z.BitVec("b", 8)
    bit_spec = _bv_crc32_bytes(c_bv, [b_bv], poly, reflected)
    ref_fn = crc32_reflected_reference if reflected else crc32_normal_reference

    zero_pf = prove(
        z.simplify(z.substitute(bit_spec, (c_bv, bv(0, 32)), (b_bv, bv(0, 8)))) != bv(0, 32),
        f"crc32_1byte_zero(0x{poly:08x})",
        fixed=True,
    )
    sv = z.BitVec("v8", 8)
    sub_proofs = []
    # Check all 4 byte coordinates of c (each 8 symbolic bits -> ~2 ms!)
    for bi in range(4):
        c_sub = z.ZeroExt(24, sv) << (8 * bi)
        lhs = z.simplify(z.substitute(bit_spec, (c_bv, c_sub), (b_bv, bv(0, 8))))
        rhs = bv(0, 32)
        for j in range(8):
            m = ref_fn(1 << (8 * bi + j), b"\x00", poly)
            if m:
                rhs = rhs ^ z.If(z.Extract(j, j, sv) == 1, bv(m, 32), bv(0, 32))
        sub_proofs.append(
            prove(lhs != rhs, f"crc32_1byte_c{bi}(0x{poly:08x},ref={reflected})", fixed=True)
        )
    # Check 8-bit input byte b (8 symbolic bits -> ~2 ms!)
    lhs_b = z.simplify(z.substitute(bit_spec, (c_bv, bv(0, 32)), (b_bv, sv)))
    rhs_b = bv(0, 32)
    for j in range(8):
        m = ref_fn(0, bytes([1 << j]), poly)
        if m:
            rhs_b = rhs_b ^ z.If(z.Extract(j, j, sv) == 1, bv(m, 32), bv(0, 32))
    b_pf = prove(lhs_b != rhs_b, f"crc32_1byte_b(0x{poly:08x},ref={reflected})", fixed=True)
    return dict(zero=zero_pf, c_bytes=sub_proofs, b_byte=b_pf)


def _prove_crc32_gf2_subspaces(
    lifted_next: z.BitVecRef,
    crc_in_bv: z.BitVecRef,
    ordered_bytes: Sequence[z.BitVecRef],
    poly: int,
    reflected: bool,
) -> List[Dict[str, object]]:
    """Zero-axiom GF(2) coordinate-subspace proof in Bitwuzla+Z3 (all 4 crc bytes + all S input bytes).

    Soundness: Caller has already verified every executed op in `lifted_next` is strictly
    GF(2)-linear over `(crc_in_bv, ordered_bytes)`. Agreement at 0 and on every 8-bit
    coordinate subspace implies `forall crc_in, buf[0..S]: lifted_next == crc32_ref`.
    """
    stride = len(ordered_bytes)
    ref_fn = crc32_reflected_reference if reflected else crc32_normal_reference
    proofs: List[Dict[str, object]] = [_prove_crc32_1byte_linear_basis(poly, reflected)]

    zero_b = [(b, bv(0, 8)) for b in ordered_bytes]
    # 1. Zero offset: M(0, 0) == 0
    g0 = z.simplify(z.substitute(lifted_next, (crc_in_bv, bv(0, 32)), *zero_b))
    proofs.append(prove(g0 != bv(0, 32), f"crc32_zero_offset(S={stride})"))

    # 2. All 4 byte coordinate subspaces of crc_in (symbolic BV8 each -> <3 ms!)
    sv = z.BitVec("coord_byte", 8)
    zeros_n = bytes(stride)
    for bi in range(4):
        c_sub = z.ZeroExt(24, sv) << (8 * bi)
        gc = z.simplify(z.substitute(lifted_next, (crc_in_bv, c_sub), *zero_b))
        rc = bv(0, 32)
        for bit_k in range(8):
            m = ref_fn(1 << (8 * bi + bit_k), zeros_n, poly)
            if m:
                rc = rc ^ z.If(z.Extract(bit_k, bit_k, sv) == 1, bv(m, 32), bv(0, 32))
        proofs.append(prove(gc != rc, f"crc32_crc_byte_{bi}(S={stride})"))

    # 3. Every input byte coordinate subspace j in 0..stride-1 (symbolic BV8 each -> <3 ms!)
    for j in range(stride):
        subs = [(crc_in_bv, bv(0, 32))] + [
            (ordered_bytes[k], sv if k == j else bv(0, 8)) for k in range(stride)
        ]
        gb = z.simplify(z.substitute(lifted_next, *subs))
        rb = bv(0, 32)
        for bit_k in range(8):
            buf_unit = bytearray(stride)
            buf_unit[j] = 1 << bit_k
            m = ref_fn(0, bytes(buf_unit), poly)
            if m:
                rb = rb ^ z.If(z.Extract(bit_k, bit_k, sv) == 1, bv(m, 32), bv(0, 32))
        proofs.append(prove(gb != rb, f"crc32_buf_byte_{j}(S={stride})"))

    return proofs


def _is_gf2_linear_op(rhs: str, env: Dict[str, object], linear_1bit: set) -> Tuple[bool, bool]:
    """Check one SSA node in definition order, returning linearity and one-bit support.

    Only already audited inputs enter env. A masked word has at most one
    possible set bit, but XOR of two such words may have two. Never infer
    a one-bit projection from the number of operands or their ancestry.
    The independent zero-input proof removes any constant affine offset.
    """
    if not names(rhs) <= env.keys():
        return False, False
    if m := ARITH.fullmatch(rhs):
        op, w_s, x, y = m.groups()
        width = int(w_s)
        if op == "xor":
            return True, width == 1
        if op == "and":
            if x.startswith("%") and y.startswith("%"):
                return False, False
            mask = bv(y if x.startswith("%") else x, width).as_long()
            return True, mask.bit_count() == 1
        if op in ("lshr", "shl", "ashr") and y.isdigit() and int(y) < width:
            return True, op == "lshr" and int(y) == width - 1
        if op == "sub" and x == "0" and y in linear_1bit:
            # Negating 0 or 2^k broadcasts the selected bit to bits k..W-1.
            return True, False
        return False, False
    if m := CAST.fullmatch(rhs):
        op, src_w, x, dst_w = m[1], int(m[2]), m[3], int(m[4])
        if op == "trunc":
            return True, dst_w == 1
        if op == "zext":
            return True, src_w == 1 or x in linear_1bit
        if op == "sext" and src_w == 1:
            return True, False
        return False, False
    if (m := CMP.fullmatch(rhs)) and m[2] != "ptr":
        pred, _, x, y = m.groups()
        if pred in ("eq", "ne") and x == "0":
            x, y = y, x
        if pred in ("eq", "ne", "slt", "sge") and y == "0" and x in linear_1bit:
            return True, True
        return False, False
    if m := SELECT.fullmatch(rhs):
        cond_s, w_s, t_s, f_s = m[1], int(m[2]), m[3], m[4]
        if cond_s not in linear_1bit:
            return False, False
        t_v, f_v = value(env, t_s, w_s), value(env, f_s, w_s)
        # `select(b, y ^ C, y) == y ^ (b * C)` is strictly GF(2)-linear iff `t ^ f` is constant!
        # Check direct AST `a ^ C == b` first (O(1), handles deep nested ITE chains cleanly).
        for lhs_e, rhs_e in ((t_v, f_v), (f_v, t_v)):
            if z.is_app_of(lhs_e, z.Z3_OP_BXOR) and lhs_e.num_args() == 2:
                a0, a1 = lhs_e.arg(0), lhs_e.arg(1)
                if (a0.eq(rhs_e) and z.is_bv_value(a1)) or (a1.eq(rhs_e) and z.is_bv_value(a0)):
                    return True, False
        diff = z.simplify(t_v ^ f_v)
        return z.is_bv_value(diff), False
    if m := FREEZE.fullmatch(rhs):
        return True, (m[2] in linear_1bit)
    if any(
        p.fullmatch(rhs)
        for p in (
            INSERTELEMENT,
            SHUFFLEVECTOR,
            VEC_ZEXT,
            VEC_BINOP_CONST,
            VEC_REDUCE_XOR,
        )
    ):
        return True, False
    if m := VEC_BINOP_REG.fullmatch(rhs):
        return (m[1] == "xor"), False
    return False, False


def _parse_gather_ptrs(
    ptr_list_str: str, tables: Dict[str, VerifiedCrc32Table]
) -> List[Tuple[VerifiedCrc32Table, int]]:
    """Parse `<N x ptr> <ptr @T, ptr getelementptr ... (i8, ptr @T, i64 1024), ...>`."""
    # Split on ", ptr " carefully since gep contains commas inside parentheses.
    items: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in ptr_list_str:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            items.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        items.append("".join(cur).strip())

    out: List[Tuple[VerifiedCrc32Table, int]] = []
    for item in items:
        m_plain = re.fullmatch(rf"ptr ({G})", item)
        if m_plain:
            sym = m_plain[1]
            require(sym in tables, "unknown gather table")
            out.append((tables[sym], 0))
            continue
        m_off = re.fullmatch(
            rf"ptr getelementptr (?:inbounds )?(?:nuw )?(?:nusw )?\(i8, ptr ({G}), i64 (\d+)\)",
            item,
        )
        require(m_off is not None, "unsupported gather ptr expr")
        sym, off = m_off[1], int(m_off[2])
        require(sym in tables and off % 1024 == 0, "unaligned gather table offset")
        s_idx = off // 1024
        tbl = tables[sym]
        require(s_idx < len(tbl.slices), "gather slice OOB")
        out.append((tbl, s_idx))
    return out


def _crc32_loop(
    blocks: Dict[str, str],
    h: str,
    defs: Dict[str, str],
    seq: int,
    tables: Dict[str, VerifiedCrc32Table],
    width: int,
) -> Edit:
    ops, br = parse_block(blocks[h])
    require(all(name is not None for name, _ in ops), "store in CRC loop")
    local = {n for n, _ in ops if n}
    phi, pre = phis(ops, h)
    cond, t_lbl, f_lbl = br
    require((h == t_lbl) != (h == f_lbl), "not self-loop")
    loop_on_true = h == t_lbl
    exit_lbl = f_lbl if loop_on_true else t_lbl
    require(ops and ops[-1][0] == cond, "branch cond not last op")
    cmp_m = CMP.fullmatch(ops.pop()[1])
    require(cmp_m is not None, "non-icmp loop bound")
    cmp_pred, cmp_ty, cmp_lhs, cmp_rhs = cmp_m.groups()

    # Classify PHIs: exactly one i32 CRC state PHI, plus IV PHIs (ptr/i64).
    crc_phis = [(n, p) for n, p in phi.items() if p[0] == "i32"]
    require(len(crc_phis) == 1, "CRC state phi count")
    crc_phi, (_, crc_init, crc_next, _) = crc_phis[0]
    require(crc_init not in local and crc_next in local, "CRC phi endpoints")

    # Classify IV PHIs: ptr step +S, i64 index step +S, i64 countdown step -S, or i64 niter step +K.
    ptr_ivs: Dict[str, Tuple[str, str, int]] = {}  # phi -> (init, next, stride_bytes)
    idx_ivs: Dict[str, Tuple[str, str, int]] = {}  # phi -> (init, next, step)
    dec_ivs: Dict[str, Tuple[str, str, int]] = {}  # phi -> (init, next, dec_step)

    for iv, (ty, start, out, _) in phi.items():
        if iv == crc_phi:
            continue
        require(start not in local and out in local, "IV phi endpoints")
        rhs = defs.get(out, "")
        if ty == "ptr":
            gm = GEP_SCALAR.fullmatch(rhs)
            require(
                gm is not None and gm[1] == "i8" and gm[2] == iv and gm[3].isdigit(),
                "non-unit ptr IV",
            )
            step = int(gm[3])
            require(1 <= step <= 64, "CRC ptr stride range")
            ptr_ivs[iv] = (start, out, step)
        elif ty == "i64":
            am = ARITH.fullmatch(rhs)
            require(am is not None and am[2] == "64" and am[3] == iv, "non-affine i64 IV")
            if am[1] == "add" and re.fullmatch(r"-?\d+", am[4]):
                d = int(am[4])
                if d > 0:
                    idx_ivs[iv] = (start, out, d)
                elif d < 0:
                    dec_ivs[iv] = (start, out, -d)
                else:
                    raise Reject("zero IV step")
            elif am[1] == "sub" and am[4].isdigit() and int(am[4]) > 0:
                dec_ivs[iv] = (start, out, int(am[4]))
            else:
                raise Reject("unsupported i64 IV op")
        else:
            raise Reject("unexpected CRC PHI type")

    # Determine the active byte buffer base and byte stride S.
    # Track pointer expressions: var -> (kind, base_sym, offset_bytes)
    # where kind == "buf" for data slice, or ("table", VerifiedCrc32Table, slice_idx, idx_bv).
    buf_base_phi: Optional[str] = None
    buf_base_ptr: Optional[str] = None
    stride_bytes: Optional[int] = None

    if ptr_ivs:
        require(len(ptr_ivs) == 1, "multiple ptr IVs in CRC")
        buf_base_phi, (buf_init, _, stride_bytes) = next(iter(ptr_ivs.items()))
        buf_base_ptr = buf_init
    else:
        require(len(idx_ivs) >= 1, "no buffer IV in CRC")

    # Symbolic execution environment
    crc_in_bv = z.BitVec("crc_in", 32)
    env: Dict[str, object] = {crc_phi: crc_in_bv}
    # Map ptr SSA name -> integer offset from current iteration buffer pointer
    buf_ptrs: Dict[str, int] = {}
    if buf_base_phi is not None:
        buf_ptrs[buf_base_phi] = 0
    # Map i64 SSA name -> (iv_phi, const_offset)
    idx_offs: Dict[str, Tuple[str, int]] = {iv: (iv, 0) for iv in idx_ivs}
    # Map table ptr SSA name -> (VerifiedCrc32Table, slice_idx, idx_bv)
    table_ptrs: Dict[str, Tuple[VerifiedCrc32Table, int, z.BitVecRef]] = {}
    # Map vector gather ptr SSA name -> List[(VerifiedCrc32Table, slice_idx, idx_bv)]
    gather_ptrs: Dict[str, List[Tuple[VerifiedCrc32Table, int, z.BitVecRef]]] = {}

    byte_bvs: Dict[int, z.BitVecRef] = {}
    used_tables: List[VerifiedCrc32Table] = []
    idx_buf_iv: Optional[str] = None
    idx_buf_base: Optional[str] = None

    def get_byte(off: int) -> z.BitVecRef:
        require(0 <= off < 64, "CRC byte offset OOB")
        if off not in byte_bvs:
            byte_bvs[off] = z.BitVec(f"b_{off}", 8)
        return byte_bvs[off]

    # Skip IV update instructions from arithmetic lifting while tracking addresses.
    iv_next_names = (
        {out for _, out, _ in ptr_ivs.values()}
        | {out for _, out, _ in idx_ivs.values()}
        | {out for _, out, _ in dec_ivs.values()}
    )

    # Track which SSA values hold a single GF(2)-linear bit (0 or 1 / single power-of-2 bit)
    linear_1bit: set = set()

    for name, rhs in ops:
        assert name is not None
        if name in iv_next_names:
            # Also record ptr_iv + k if used as intermediate load address inside unrolled loop
            if m := GEP_SCALAR.fullmatch(rhs):
                if m[1] == "i8" and m[2] in buf_ptrs and m[3].isdigit():
                    buf_ptrs[name] = buf_ptrs[m[2]] + int(m[3])
            continue

        # 1. Vector gather GEP into CRC table
        if m := GEP_VEC_GATHER.fullmatch(rhs):
            vn = int(m[1])
            ptrs_info = _parse_gather_ptrs(m[2], tables)
            require(len(ptrs_info) == vn, "gather ptr count")
            idx_vec = env.get(m[3])
            require(isinstance(idx_vec, tuple) and len(idx_vec) == vn, "gather idx vec")
            entries = []
            for (tbl, s_idx), idx_el in zip(ptrs_info, idx_vec):
                require(idx_el is not None and z.is_bv(idx_el) and idx_el.size() == 64, "gather idx")
                prove(z.UGE(idx_el, 256), "CRC gather table bounds")
                entries.append((tbl, s_idx, z.Extract(7, 0, idx_el)))  # type: ignore[arg-type]
                used_tables.append(tbl)
            gather_ptrs[name] = entries
            continue

        # 2. Scalar GEP into verified CRC table
        if m := GEP_TABLE_CONST_OFF.fullmatch(rhs):
            sym, off_b, idx_s = m[2], int(m[3]), m[4]
            require(sym in tables and off_b % 1024 == 0, "CRC table const off")
            tbl = tables[sym]
            s_idx = off_b // 1024
            require(s_idx < len(tbl.slices), "CRC table slice OOB")
            idx_bv = value(env, idx_s, 64)
            prove(z.UGE(idx_bv, 256), "CRC table bounds")
            table_ptrs[name] = (tbl, s_idx, z.Extract(7, 0, idx_bv))
            used_tables.append(tbl)
            continue
        if m := GEP_TABLE_1.fullmatch(rhs):
            sym, idx_s = m[2], m[3]
            require(sym in tables, "unknown CRC table global")
            tbl = tables[sym]
            idx_bv = value(env, idx_s, 64)
            prove(z.UGE(idx_bv, 256), "CRC table bounds")
            table_ptrs[name] = (tbl, 0, z.Extract(7, 0, idx_bv))
            used_tables.append(tbl)
            continue
        if m := GEP_TABLE_2D.fullmatch(rhs):
            sym, idx_s = m[1], m[2]
            require(sym in tables, "unknown 2D CRC table global")
            tbl = tables[sym]
            idx_bv = value(env, idx_s, 64)
            prove(z.UGE(idx_bv, 256), "CRC table bounds")
            table_ptrs[name] = (tbl, 0, z.Extract(7, 0, idx_bv))
            used_tables.append(tbl)
            continue
        if m := GEP_TABLE_3D.fullmatch(rhs):
            sym, s_idx, idx_s = m[1], int(m[2]), m[3]
            require(sym in tables, "unknown 3D CRC table global")
            tbl = tables[sym]
            require(s_idx < len(tbl.slices), "3D CRC slice OOB")
            idx_bv = value(env, idx_s, 64)
            prove(z.UGE(idx_bv, 256), "CRC table bounds")
            table_ptrs[name] = (tbl, s_idx, z.Extract(7, 0, idx_bv))
            used_tables.append(tbl)
            continue

        # 3. Buffer pointer GEP
        if m := GEP_SCALAR.fullmatch(rhs):
            elem_ty, base_v, off_s = m[1], m[2], m[3]
            require(elem_ty == "i8", "CRC buffer GEP must be i8")
            if base_v in buf_ptrs and off_s.isdigit():
                buf_ptrs[name] = buf_ptrs[base_v] + int(off_s)
                continue
            if base_v not in local and off_s in idx_offs:
                iv_p, const_o = idx_offs[off_s]
                if buf_base_phi is not None:
                    # Both expressions must denote the active pointer on
                    # every iteration, including the very first byte.
                    start, _, step = idx_ivs[iv_p]
                    require(base_v == buf_base_ptr and start == "0" and step == stride_bytes,
                            "CRC byte address differs from pointer IV")
                require(idx_buf_base is None or idx_buf_base == base_v, "multiple CRC bases")
                require(idx_buf_iv is None or idx_buf_iv == iv_p, "multiple CRC idx IVs")
                idx_buf_base = base_v
                idx_buf_iv = iv_p
                buf_ptrs[name] = const_o
                continue
            raise Reject("unrecognized CRC GEP")

        # 4. Index offset arithmetic (e.g. `or disjoint i64 %iv, 1` or `add i64 %iv, 1`)
        if (m := ARITH.fullmatch(rhs)) and m[2] == "64" and m[1] in ("add", "or"):
            if m[3] in idx_offs and m[4].isdigit():
                iv_p, base_o = idx_offs[m[3]]
                if m[1] == "or":
                    iv_step = idx_ivs[iv_p][2]
                    require(
                        idx_ivs[iv_p][0] == "0" and (iv_step & (iv_step - 1)) == 0
                        and int(m[4]) < iv_step and base_o == 0,
                        "non-disjoint index or",
                    )
                idx_offs[name] = (iv_p, base_o + int(m[4]))
                continue

        # 5. Loads (data byte / i32 / <N x i8>, OR verified CRC table i32)
        if m := LOAD_SCALAR.fullmatch(rhs):
            lw, ptr_v = int(m[1]), m[2]
            if ptr_v in table_ptrs:
                require(lw == 32, "CRC table load must be i32")
                tbl, s_idx, idx8 = table_ptrs[ptr_v]
                env[name] = _gf2_table_lookup(idx8, tbl.slices[s_idx])
                continue
            if ptr_v in buf_ptrs:
                off = buf_ptrs[ptr_v]
                if lw == 8:
                    env[name] = get_byte(off)
                elif lw == 32:
                    env[name] = z.Concat(
                        get_byte(off + 3),
                        get_byte(off + 2),
                        get_byte(off + 1),
                        get_byte(off),
                    )
                else:
                    raise Reject("unsupported CRC load width")
                continue
            raise Reject("untracked CRC load")

        if m := LOAD_VEC_I8.fullmatch(rhs):
            vn, ptr_v = int(m[1]), m[2]
            require(ptr_v in buf_ptrs and vn in (4, 8, 16), "untracked CRC vec load")
            off = buf_ptrs[ptr_v]
            env[name] = tuple(get_byte(off + k) for k in range(vn))
            continue

        # 6. Masked gather from verified CRC table
        if m := MASKED_GATHER.fullmatch(rhs):
            vn, gptr = int(m[1]), m[2]
            require(gptr in gather_ptrs and len(gather_ptrs[gptr]) == vn, "unknown gather")
            env[name] = tuple(
                _gf2_table_lookup(idx8, tbl.slices[s_idx])
                for tbl, s_idx, idx8 in gather_ptrs[gptr]
            )
            continue

        # 7. Pure scalar/vector arithmetic (strictly audited for GF(2)-linearity!)
        is_lin, is_1b = _is_gf2_linear_op(rhs, env, linear_1bit)
        require(is_lin, "non-GF(2)-linear CRC op")
        env[name] = lift(rhs, env)
        if is_1b:
            linear_1bit.add(name)

    # Determine stride S and verify contiguous byte coverage [0..S-1].
    if buf_base_phi is None:
        require(idx_buf_iv is not None and idx_buf_base is not None, "no CRC buffer read")
        stride_bytes = idx_ivs[idx_buf_iv][2]
    assert stride_bytes is not None
    require(1 <= stride_bytes <= 64 and stride_bytes & (stride_bytes - 1) == 0, "CRC byte stride")
    require(set(byte_bvs.keys()) == set(range(stride_bytes)), "non-contiguous CRC byte reads")
    ordered_bytes = [byte_bvs[k] for k in range(stride_bytes)]

    require(crc_next in env and z.is_bv(env[crc_next]) and env[crc_next].size() == 32, "CRC next value")
    lifted_next: z.BitVecRef = env[crc_next]  # type: ignore[assignment]

    # Extract polynomial & bit-order symbolically (ZERO hardcoding!).
    proofs: List[Dict[str, object]] = []
    if used_tables:
        polys = {(t.poly, t.reflected) for t in used_tables}
        require(len(polys) == 1, "mixed CRC tables")
        poly, reflected = next(iter(polys))
        seen_t = set()
        for t in used_tables:
            if t.symbol not in seen_t:
                seen_t.add(t.symbol)
                proofs.append(t.proof)
    else:
        # Bit-by-bit CRC32: symbolically extract candidate (poly, reflected) by evaluating
        # on the unit impulse at the final byte!
        def eval_concrete(c_val: int, b_vals: Sequence[int]) -> int:
            subs = [(crc_in_bv, bv(c_val, 32))] + [
                (ordered_bytes[k], bv(b_vals[k], 8)) for k in range(stride_bytes)
            ]
            val = z.simplify(z.substitute(lifted_next, *subs))
            require(z.is_bv_value(val), "non-constant bit-CRC evaluation")
            return val.as_long()

        zeros = [0] * stride_bytes
        ref_in = zeros[:-1] + [0x80]
        norm_in = zeros[:-1] + [0x01]
        cand_ref = eval_concrete(0, ref_in)
        cand_norm = eval_concrete(0, norm_in)
        # Quick concrete filter on a second impulse before invoking dual SMT
        poly_found = None
        for cand_poly, cand_is_ref in ((cand_ref, True), (cand_norm, False)):
            if cand_poly == 0:
                continue
            test_in = zeros[:-1] + [0xA5]
            got = eval_concrete(0x12345678, test_in)
            # Compute reference concretely
            c_ref = 0x12345678
            for b_val in test_in:
                if cand_is_ref:
                    c_ref ^= b_val
                    for _ in range(8):
                        c_ref = (c_ref >> 1) ^ (cand_poly if (c_ref & 1) else 0)
                else:
                    c_ref ^= b_val << 24
                    for _ in range(8):
                        c_ref = ((c_ref << 1) & 0xFFFFFFFF) ^ (cand_poly if (c_ref & 0x80000000) else 0)
            if got == c_ref:
                poly_found = (cand_poly, cand_is_ref)
                break
        require(poly_found is not None, "not a bit-by-bit CRC32")
        poly, reflected = poly_found

    # Dual-solver Bitwuzla+Z3 UNSAT zero-axiom GF(2) coordinate-subspace proof of exact S-byte CRC32!
    proofs.extend(
        _prove_crc32_gf2_subspaces(lifted_next, crc_in_bv, ordered_bytes, poly, reflected)
    )
    proofs.append(induction(stride_bytes, 1, read_only=True))

    # =========================================================================
    # Loop Trip-Count & Live-Out Resolution (Exact Soundness!)
    # =========================================================================
    e = Edit(blocks, h, pre, seq)
    e.proofs = proofs

    # Helper to check if a value is already guaranteed to be a multiple of stride_bytes.
    def is_multiple_of_stride(val_name: str, step: int) -> bool:
        if step == 1:
            return True
        mask = re.fullmatch(rf"and i64 {V}, (-?\d+)", defs.get(val_name, ""))
        return bool(mask and (int(mask[1]) & (step - 1)) == 0)

    # Canonicalize comparison so we know the exact exit condition (`continue_if` -> `exit_if`).
    neg_pred = {
        "eq": "ne",
        "ne": "eq",
        "ult": "uge",
        "uge": "ult",
        "ule": "ugt",
        "ugt": "ule",
        "slt": "sge",
        "sge": "slt",
        "sle": "sgt",
        "sgt": "sle",
    }
    cont_pred = cmp_pred if loop_on_true else neg_pred[cmp_pred]

    # Case A: Pointer-end loop (`icmp ne ptr %p_next, %end`)
    total_bytes: Optional[str] = None
    ptr_start: Optional[str] = None
    final_vals: Dict[str, Tuple[str, str]] = {}

    if cmp_ty == "ptr" and cont_pred == "ne":
        require(buf_base_phi is not None, "ptr cmp without ptr IV")
        buf_init, buf_next, _ = ptr_ivs[buf_base_phi]
        if cmp_lhs == buf_next and cmp_rhs not in local:
            end_ptr = cmp_rhs
        elif cmp_rhs == buf_next and cmp_lhs not in local:
            end_ptr = cmp_lhs
        else:
            raise Reject("CRC ptr exit operand")
        ptr_start = buf_init
        # Fast path if %end_ptr = gep i8, ptr %buf_init, i64 %len
        eg = GEP_SCALAR.fullmatch(defs.get(end_ptr, ""))
        if eg and eg[1] == "i8" and eg[2] == buf_init and eg[3] not in local:
            n_val = e.emit(f"freeze i64 {eg[3]}")
            total_bytes = n_val
        else:
            p0 = e.emit(f"ptrtoint ptr {buf_init} to i64")
            p1 = e.emit(f"ptrtoint ptr {end_ptr} to i64")
            total_bytes = e.emit(f"sub i64 {p1}, {p0}")
        if stride_bytes > 1 and not is_multiple_of_stride(total_bytes, stride_bytes):
            rem = e.emit(f"and i64 {total_bytes}, {stride_bytes - 1}")
            e.check(f"icmp eq i64 {rem}, 0")

    # Case B: Countdown remaining-length loop (`rem_next = rem - stride_bytes`)
    elif cmp_ty == "i64" and any(out in (cmp_lhs, cmp_rhs) for _, out, _ in dec_ivs.values()):
        matched_dec = [
            (iv, info)
            for iv, info in dec_ivs.items()
            if info[1] in (cmp_lhs, cmp_rhs) and info[2] == stride_bytes
        ]
        require(len(matched_dec) == 1, "CRC countdown IV match")
        dec_iv, (dec_init, dec_next, dec_step) = matched_dec[0]
        other = cmp_rhs if cmp_lhs == dec_next else cmp_lhs
        # Normalize if RHS was dec_next
        if cmp_rhs == dec_next:
            swap = {"eq": "eq", "ne": "ne", "ult": "ugt", "ugt": "ult", "ule": "uge", "uge": "ule"}
            require(cont_pred in swap, "signed countdown cmp")
            cont_pred = swap[cont_pred]
        require(other.isdigit(), "non-constant CRC countdown bound")
        bound_k = int(other)

        # Exact countdown semantics:
        #   - `ne 0` -> executes dec_init / stride_bytes times (exact multiple)
        #   - `ugt (K-1)` or `uge K` where K == stride_bytes (and stride_bytes is power of 2):
        #       each iter decrements by S while rem_next >= S, so stops when rem_next < S!
        #       Total bytes = dec_init & ~(S - 1), final rem = dec_init & (S - 1)!
        dec_frozen = e.emit(f"freeze i64 {dec_init}")
        if cont_pred == "ne" and bound_k == 0:
            total_bytes = dec_frozen
            if stride_bytes > 1 and not is_multiple_of_stride(dec_init, stride_bytes):
                rem = e.emit(f"and i64 {total_bytes}, {stride_bytes - 1}")
                e.check(f"icmp eq i64 {rem}, 0")
        elif (
            (stride_bytes & (stride_bytes - 1)) == 0
            and cont_pred in ("ugt", "uge")
        ):
            # Unified power-of-2 countdown formula for 1x/2x/4x/8x-unrolled slice-by-K loops:
            # Loop continues while `rem_next >= K` (where K is a power of 2 dividing stride_bytes).
            # When `(r0 & (stride_bytes - K)) == 0` (guaranteed after unroll prologue),
            # `r0 % stride_bytes < K`, so the loop processes `r0 - (r0 & (stride_bytes - 1))` bytes
            # and exits with `rem_final = r0 & (stride_bytes - 1) < K`!
            stop_k = (bound_k + 1) if cont_pred == "ugt" else bound_k
            require(
                stop_k >= 1
                and stop_k <= stride_bytes
                and (stop_k & (stop_k - 1)) == 0,
                f"unsupported CRC countdown bound {cont_pred} {bound_k}",
            )
            align_mask = stride_bytes - stop_k
            r0 = z.BitVec("r0", 64)
            rem_f = r0 & (stride_bytes - 1)
            done_b = r0 - rem_f
            pre_cond = z.And(
                z.UGE(r0, stride_bytes),
                z.ULT(r0, 1 << 60),
                (r0 & align_mask) == 0 if align_mask else z.BoolVal(True),
            )
            prove(
                z.And(
                    pre_cond,
                    z.Or(
                        done_b + rem_f != r0,
                        z.UGE(rem_f, stop_k),
                        (done_b & (stride_bytes - 1)) != 0,
                        done_b == 0,
                    ),
                ),
                f"CRC32 countdown stride-{stride_bytes} stop-{stop_k} rounding",
                fixed=True,
            )
            if align_mask:
                align_bits = e.emit(f"and i64 {dec_frozen}, {align_mask}")
                e.check(f"icmp eq i64 {align_bits}, 0")
            rem_mask = e.emit(f"and i64 {dec_frozen}, {stride_bytes - 1}")
            total_bytes = e.emit(f"sub i64 {dec_frozen}, {rem_mask}")
        else:
            raise Reject(f"unsupported CRC countdown bound {cont_pred} {bound_k}")

        if buf_base_phi is not None:
            ptr_start = ptr_ivs[buf_base_phi][0]
        else:
            assert idx_buf_iv is not None and idx_buf_base is not None
            i0 = idx_ivs[idx_buf_iv][0]
            ptr_start = (
                idx_buf_base
                if i0 == "0"
                else e.emit(f"getelementptr i8, ptr {idx_buf_base}, i64 {i0}", True)
            )

    # Case C: Index / niter ascending counter (`icmp ne i64 %iv_next, %bound`)
    elif cmp_ty == "i64" and cont_pred in ("ne", "ult"):
        matched_idx = [
            (iv, info) for iv, info in idx_ivs.items() if info[1] in (cmp_lhs, cmp_rhs)
        ]
        require(len(matched_idx) == 1, "CRC index IV match")
        cnt_iv, (cnt_init, cnt_next, cnt_step) = matched_idx[0]
        bound_v = cmp_rhs if cmp_lhs == cnt_next else cmp_lhs
        if cmp_rhs == cnt_next and cont_pred == "ult":
            raise Reject("reversed CRC ult")
        require(bound_v not in local, "CRC bound is loop local")
        # Reject tiny residual prologue/epilogue loops (bound masked to < 64 bytes)
        m_tiny = re.fullmatch(rf"and i64 {V}, (\d+)", defs.get(bound_v, ""))
        if m_tiny and int(m_tiny[1]) * (stride_bytes // max(cnt_step, 1)) < 64:
            raise Reject("CRC tiny prologue/epilogue")
        bound_frozen = e.emit(f"freeze i64 {bound_v}")
        delta_cnt = (
            bound_frozen
            if cnt_init == "0"
            else e.emit(f"sub i64 {bound_frozen}, {cnt_init}")
        )
        # If cnt_iv is an iteration counter (step == 1) while stride_bytes > 1, scale by stride_bytes!
        if cnt_step == stride_bytes:
            total_bytes = delta_cnt
            if stride_bytes > 1:
                if cont_pred == "ne":
                    if not is_multiple_of_stride(bound_v, stride_bytes) or cnt_init != "0":
                        rem = e.emit(f"and i64 {total_bytes}, {stride_bytes - 1}")
                        e.check(f"icmp eq i64 {rem}, 0")
                else:
                    raise Reject("CRC unrolled ult bound")
        elif cnt_step == 1 and (stride_bytes & (stride_bytes - 1)) == 0:
            require(cont_pred == "ne", "scaled niter must be ne")
            shift = stride_bytes.bit_length() - 1
            total_bytes = e.emit(f"shl i64 {delta_cnt}, {shift}")
            # Guard no overflow in shift
            e.check(f"icmp ult i64 {delta_cnt}, {1 << (60 - shift)}")
        elif stride_bytes % cnt_step == 0 and ((stride_bytes // cnt_step) & ((stride_bytes // cnt_step) - 1)) == 0:
            require(cont_pred == "ne", "scaled niter must be ne")
            if cnt_step > 1 and (not is_multiple_of_stride(bound_v, cnt_step) or cnt_init != "0"):
                rem = e.emit(f"and i64 {delta_cnt}, {cnt_step - 1}")
                e.check(f"icmp eq i64 {rem}, 0")
            scale = stride_bytes // cnt_step
            shift = scale.bit_length() - 1
            total_bytes = e.emit(f"shl i64 {delta_cnt}, {shift}")
            e.check(f"icmp ult i64 {delta_cnt}, {1 << (60 - shift)}")
        else:
            raise Reject("incompatible CRC counter step")

        if buf_base_phi is not None:
            ptr_start = ptr_ivs[buf_base_phi][0]
        else:
            assert idx_buf_iv is not None and idx_buf_base is not None
            i0 = idx_ivs[idx_buf_iv][0]
            ptr_start = (
                idx_buf_base
                if i0 == "0"
                else e.emit(f"getelementptr i8, ptr {idx_buf_base}, i64 {i0}", True)
            )
    else:
        raise Reject("unsupported CRC loop exit")

    assert total_bytes is not None and ptr_start is not None

    # Preheader length guard: total_bytes >= 64 and total_bytes < 1<<60
    threshold = 64
    small = e.emit(f"sub i64 {total_bytes}, {threshold}")
    e.check(f"icmp ult i64 {small}, {(1 << 60) - threshold}")

    # Emit fast-path call to certified hidden PCLMUL/VPCLMUL leaf!
    spec = Crc32Spec(poly=poly, reflected=reflected, width=width)
    crc_fast = e.call(
        spec,
        [f"i32 {crc_init}", f"ptr {ptr_start}", f"i64 {total_bytes}"],
        "i32",
        read_only=True,
    )

    # Compute exact live-out values for all loop IVs + CRC state
    final_vals[crc_next] = ("i32", crc_fast)
    for iv, (p0, p_next, p_step) in ptr_ivs.items():
        if p_next in local:
            p_end = e.emit(f"getelementptr i8, ptr {p0}, i64 {total_bytes}", True)
            final_vals[p_next] = ("ptr", p_end)
    for iv, (d0, d_next, d_step) in dec_ivs.items():
        if d_next in local:
            if d_step == stride_bytes:
                d_end = e.emit(f"sub i64 {d0}, {total_bytes}", True)
                final_vals[d_next] = ("i64", d_end)
    for iv, (i0, i_next, i_step) in idx_ivs.items():
        if i_next in local:
            if i_step == stride_bytes:
                i_end = (
                    total_bytes
                    if i0 == "0"
                    else e.emit(f"add i64 {i0}, {total_bytes}", True)
                )
                final_vals[i_next] = ("i64", i_end)
            elif stride_bytes % i_step == 0 and ((stride_bytes // i_step) & ((stride_bytes // i_step) - 1)) == 0:
                shift = (stride_bytes // i_step).bit_length() - 1
                scaled = e.emit(f"lshr i64 {total_bytes}, {shift}", True)
                i_end = scaled if i0 == "0" else e.emit(f"add i64 {i0}, {scaled}", True)
                final_vals[i_next] = ("i64", i_end)

    e.merge(exit_lbl, final_vals, local)
    e.meta = dict(
        threshold=threshold,
        stride_bytes=stride_bytes,
        poly_hex=f"0x{poly:08x}",
        reflected=reflected,
        width=width,
        source_kind="table" if used_tables else "bit_loop",
    )
    return e


# ===========================================================================
# Family 2 & 3: Wide-Math Multi-Limb Rewriter (`adx_sub_borrow_u64`,
#               `adx_mul_acc_u32`, `adx_add_carry_u32`)
# ===========================================================================


def _noalias_parameters(sig: str) -> set:
    """Only attribute tokens on actual pointer arguments can cover all iterations."""
    # Accept simple named arguments and ordinary nested attributes such as
    # captures(none). A quoted string or unfamiliar syntax keeps the guard.
    args = re.match(r"[^@]*@" + NAME + r"\(((?:[^()\";]|\([^()\";]*\))*)\)", sig)
    if not args:
        return set()
    result = set()
    for arg in args[1].split(","):
        m = re.fullmatch(rf"ptr ((?:[a-z_0-9]+(?:\([^()]*\))? )*)({V})", arg.strip())
        if m and "noalias" in m[1].split():
            result.add(m[2])
    return result


def _wide_math_lane_proof(
    ops: Sequence[Tuple[Optional[str], str]],
    loads: Sequence[Tuple[str, str]],
    stores: Sequence[str],
    carry: str,
    cout: str,
    carry_in_width: int,
    limb_bits: int,
    op_kind: str,  # "sub_borrow" | "add_carry" | "mul_acc"
    factor: Optional[str],
    factor_wide: bool,
) -> List[Dict[str, object]]:
    """Cut the SSA graph at each cross-lane carry/borrow and prove exact semantics in Bitwuzla+Z3."""
    byname = {n: rhs for n, rhs in ops if n is not None}
    a, b, c, k = z.BitVecs("a b c k", limb_bits)
    mac = op_kind == "mul_acc"
    wide_w = 2 * limb_bits if mac else limb_bits + 1
    if op_kind == "sub_borrow":
        spec = resize(a, wide_w) - resize(b, wide_w) - resize(k, wide_w)
        cond = z.ULE(k, 1)
    elif op_kind == "add_carry":
        spec = resize(a, wide_w) + resize(b, wide_w) + resize(k, wide_w)
        cond = z.ULE(k, 1)
    else:
        spec = resize(a, wide_w) + resize(b, wide_w) * resize(c, wide_w) + resize(k, wide_w)
        cond = z.BoolVal(True)

    proofs: List[Dict[str, object]] = []
    carry_width = carry_in_width
    for idx, (dst_val, src_val) in enumerate(loads):
        env: Dict[str, object] = {
            dst_val: a,
            src_val: b,
            carry: resize(k, carry_width),
        }
        if mac and factor is not None:
            env[factor] = resize(c, 2 * limb_bits if factor_wide else limb_bits)

        def visit(name: str) -> object:
            if name not in env:
                require(name in byname, "external data dependency")
                rhs = byname[name]
                require(not rhs.startswith(("load", "phi", "getelementptr")), "bad data dep")
                for dep in names(rhs):
                    visit(dep)
                env[name] = lift(rhs, env)
            return env[name]

        out = cout
        if idx + 1 < len(loads):
            old = set()
            for nm, rhs in ops:
                if nm in loads[idx + 1]:
                    break
                if nm in (dst_val, src_val, carry) or (names(rhs) & old):
                    if nm is not None:
                        old.add(nm)
            cross = set()

            def frontier(nm: str) -> None:
                if nm in old:
                    cross.add(nm)
                elif nm in byname and not byname[nm].startswith(("load", "phi")):
                    for dep in names(byname[nm]):
                        frontier(dep)

            frontier(stores[idx + 1])
            require(len(cross) == 1, "carry cut")
            (out,) = cross

        low = visit(stores[idx])
        high = visit(out)
        require(z.is_bv(low) and low.size() == limb_bits and z.is_bv(high), "lane result types")
        carry_width = high.size()  # type: ignore[union-attr]
        highspec = z.LShR(spec, limb_bits)
        cmp_w = max(wide_w, carry_width)
        bad = z.Or(
            low != resize(spec, limb_bits),
            resize(high, cmp_w) != resize(highspec, cmp_w),  # type: ignore[arg-type]
        )
        if mac:
            pw = 2 * limb_bits
            left, right = resize(b, pw), resize(c, pw)
            product = z.BitVec("wide_product", pw)
            bad = z.substitute(bad, (left * right, product), (right * left, product))
        pf = prove(z.And(cond, bad), f"exact {op_kind}_u{limb_bits} limb and carry/borrow")
        if pf not in proofs:
            proofs.append(pf)
        carry = out
    return proofs


def _wide_math_loop(
    blocks: Dict[str, str],
    h: str,
    defs: Dict[str, str],
    seq: int,
    noalias_params: set,
    limb_bits: int,
) -> Edit:
    elem_bytes = limb_bits // 8
    allowed_gep_tys = ("i64", "[8 x i8]") if limb_bits == 64 else ("i32", "[4 x i8]")

    ops, br = parse_block(blocks[h])
    local = {n for n, _ in ops if n}
    phi, pre = phis(ops, h)
    cond, t_lbl, f_lbl = br
    require((h == t_lbl) != (h == f_lbl), "not self-loop")
    require(ops and ops[-1][0] == cond, "branch cond not last")
    cmp_m = CMP.fullmatch(ops.pop()[1])
    require(
        cmp_m is not None and cmp_m[1] == ("ne" if h == t_lbl else "eq"),
        "wide math loop bound cmp",
    )
    cmp_ty, next_iv, n_sym = cmp_m[2], cmp_m[3], cmp_m[4]
    exit_lbl = f_lbl if h == t_lbl else t_lbl
    stride = sum(name is None for name, _ in ops)
    require(
        cmp_ty == "i64"
        and stride in (1, 2, 4, 8)
        and n_sym not in local
        and n_sym.startswith("%"),
        "wide math bound shape",
    )
    # Reject tiny residual epilogue loops whose bound is `and %n, 7`
    require(not re.fullmatch(r"and i64 .*?, [0-7]", defs.get(n_sym, "")), "tiny epilogue")

    ivs = {
        iv: out
        for iv, (ty, start, out, _) in phi.items()
        if ty == "i64" and start == "0" and inc_i64(defs.get(out, ""), iv, stride)
    }
    require(next_iv in ivs.values() and len(phi) == len(ivs) + 1, "wide math IV phis")
    (carry,) = phi.keys() - ivs.keys()
    carry_ty, initial, cout, _ = phi[carry]
    allowed_carry_tys = ("i128", "i64", "i8", "i1") if limb_bits == 64 else ("i64", "i32", "i8", "i1")
    require(
        carry_ty in allowed_carry_tys and cout in local and initial not in local,
        "wide math carry phi",
    )
    carry_width = int(carry_ty[1:])

    addresses: Dict[str, int] = {iv: 0 for iv in ivs}
    ptrs: Dict[str, Tuple[str, int]] = {}
    reads: List[Tuple[str, str]] = []
    pairs: List[Tuple[str, str]] = []
    stores: List[str] = []
    base: Optional[Tuple[str, str]] = None
    has_mul = False
    has_sub = False
    has_add = False

    for name, rhs in ops:
        if m := GEP_SCALAR.fullmatch(rhs):
            require(
                m[1] in allowed_gep_tys and m[2] not in local and m[3] in addresses,
                "wide math GEP",
            )
            ptrs[name] = (m[2], addresses[m[3]])  # type: ignore[index]
        elif m := LOAD_SCALAR.fullmatch(rhs):
            require(int(m[1]) == limb_bits and m[2] in ptrs, "wide math load")
            reads.append((name, m[2]))  # type: ignore[arg-type]
        elif m := STORE_SCALAR.fullmatch(rhs):
            require(int(m[1]) == limb_bits and len(reads) == 2, "wide math store")
            ptr_to_val = {p: v for v, p in reads}
            require(m[3] in ptr_to_val, "wide math store addr")
            if reads[1][1] == m[3]:
                reads.reverse()
            (dst_v, dp), (src_v, sp) = reads
            require(ptrs[dp][1] == ptrs[sp][1] == len(stores), "wide math lane index")
            current = (ptrs[dp][0], ptrs[sp][0])
            require(base is None or current == base, "wide math base ptrs")
            base = current
            pairs.append((dst_v, src_v))
            stores.append(m[2])
            reads = []
        elif m := ARITH.fullmatch(rhs):
            if m[1] == "mul":
                has_mul = True
            elif m[1] == "sub":
                has_sub = True
            elif m[1] == "add":
                has_add = True
            if m[1] in ("add", "or") and m[3] in ivs and m[4].isdigit():
                addresses[name] = int(m[4])  # type: ignore[index]
        elif m := OV.fullmatch(rhs):
            if m[2] == "mul":
                has_mul = True
            elif m[2] == "sub":
                has_sub = True
            elif m[2] == "add":
                has_add = True
        elif m := ADC_SBB.fullmatch(rhs):
            if m[2] == "subborrow":
                has_sub = True
            else:
                has_add = True
        else:
            require(
                any(p.fullmatch(rhs) for p in (CAST, CMP, SELECT, EXTRACT, FREEZE)),
                "unmodelled wide math op",
            )

    require(not reads and len(pairs) == stride and base is not None, "wide math pairs")
    assert base is not None

    # Determine target family:
    #   limb_bits == 64 -> ONLY adx_sub_borrow_u64 (add_carry_u64/mul_acc_u64 are owned by loopsynth!)
    #   limb_bits == 32 -> adx_mul_acc_u32 (if mul) or adx_add_carry_u32 (if add)
    factor: Optional[str] = None
    factor_wide = False
    factor_narrow: Optional[str] = None

    if limb_bits == 64:
        require(has_sub and not has_mul, "u64 wide math is not sub_borrow")
        op_kind = "sub_borrow"
        family = "adx_sub_borrow_u64"
    else:
        if has_mul:
            op_kind = "mul_acc"
            family = "adx_mul_acc_u32"
            outside = set().union(*(names(rhs) for _, rhs in ops)) - local - set(base)
            require(len(outside) == 1, "u32 MAC factor")
            (factor,) = outside
            ext = CAST.fullmatch(defs.get(factor, ""))
            if ext and ext[1] == "zext" and ext[2] == "32" and ext[4] == "64":
                factor_wide = True
                factor_narrow = ext[3]
            else:
                factor_wide = False
                factor_narrow = factor
        else:
            require(has_add and not has_sub, "u32 wide math not add_carry")
            op_kind = "add_carry"
            family = "adx_add_carry_u32"

    e = Edit(blocks, h, pre, seq)
    e.proofs = _wide_math_lane_proof(
        ops,
        pairs,
        stores,
        carry,
        cout,
        carry_width,
        limb_bits,
        op_kind,
        factor,
        factor_wide,
    )
    e.proofs.append(induction(stride, elem_bytes, read_only=False))

    mask = re.fullmatch(rf"and i64 {V}, (-?\d+)", defs.get(n_sym, ""))
    multiple = bool(mask and (int(mask[1]) & (stride - 1)) == 0)
    n_val = e.emit(f"freeze i64 {n_sym}")

    # Preheader length guard: n >= 8 and n < 1<<60
    threshold = 8
    small = e.emit(f"sub i64 {n_val}, {threshold}")
    e.check(f"icmp ult i64 {small}, {(1 << 60) - threshold}")
    if stride > 1 and not multiple:
        remainder = e.emit(f"and i64 {n_val}, {stride - 1}")
        e.check(f"icmp eq i64 {remainder}, 0")

    # Non-overlapping aliasing guard (allows dst == src OR disjoint [dst, dst+span) / [src, src+span))
    dst, src = base
    # An inlined scope can be declared afresh on each iteration, even
    # when today's store aliases tomorrow's load.
    disjoint = dst != src and {dst, src} <= noalias_params
    if not disjoint:
        left = e.emit(f"ptrtoint ptr {dst} to i64")
        right = e.emit(f"ptrtoint ptr {src} to i64")
        shift = 3 if elem_bytes == 8 else 2
        span = e.emit(f"shl i64 {n_val}, {shift}")
        diff = e.emit(f"sub i64 {left}, {right}")
        back = e.emit(f"sub i64 {right}, {left}")
        ge = e.emit(f"icmp uge i64 {diff}, {span}")
        le = e.emit(f"icmp uge i64 {back}, {span}")
        separate = e.emit(f"and i1 {ge}, {le}")
        same = e.emit(f"icmp eq i64 {diff}, 0")
        e.guards.append(e.emit(f"or i1 {same}, {separate}"))

    # Initial carry/borrow range guard
    max_cin = ((1 << limb_bits) - 1) if op_kind == "mul_acc" else 1
    if initial not in ("0", "1", "true", "false") and carry_width > (
        limb_bits if op_kind == "mul_acc" else 1
    ):
        e.check(f"icmp ule {carry_ty} {initial}, {max_cin}")

    ret_bits = 64 if limb_bits == 64 else 32
    ret_ty = f"i{ret_bits}"
    if initial in ("0", "1", "true", "false"):
        cin = {"true": "1", "false": "0"}.get(initial, initial)
    elif carry_width == ret_bits:
        cin = initial
    else:
        cast_op = "trunc" if carry_width > ret_bits else "zext"
        cin = e.emit(f"{cast_op} {carry_ty} {initial} to {ret_ty}", True)

    args = [f"ptr {dst}", f"ptr {src}"]
    if op_kind == "mul_acc":
        assert factor_narrow is not None
        args.append(f"i32 {factor_narrow}")
    args.extend([f"i64 {n_val}", f"{ret_ty} {cin}"])

    spec = WideMathSpec(family)
    result = e.call(spec, args, ret_ty, read_only=False)
    if carry_width != ret_bits:
        cast_op = "zext" if carry_width > ret_bits else "trunc"
        result = e.emit(f"{cast_op} {ret_ty} {result} to {carry_ty}", True)

    require(cout not in ivs.values(), "carry aliases IV")
    e.merge(
        exit_lbl,
        {cout: (carry_ty, result), **{x: ("i64", n_val) for x in ivs.values()}},
        local,
    )
    e.meta = dict(
        stride=stride,
        limb_bits=limb_bits,
        op=op_kind,
        threshold=threshold,
        noalias_scope=None,  # Retain the report field, never use a loop-local scope.
        noalias_parameters=disjoint,
    )
    return e


# ===========================================================================
# Family 4: Bit-Exact Integer SIMD Dot Product Rewriter (`avx2_dot_*`)
# ===========================================================================


# Allocation widths in bits for the supported x86-64 GEP element types.
# rustc commonly spells an i16 element as [2 x i8].
_DOT_ELEMENT_BITS = {"i8": 8, "i16": 16, "[2 x i8]": 16}


def _int_dot_loop(
    blocks: Dict[str, str],
    h: str,
    defs: Dict[str, str],
    seq: int,
) -> Edit:
    ops, br = parse_block(blocks[h])
    require(all(name is not None for name, _ in ops), "store in dot loop")
    local = {n for n, _ in ops if n}
    phi, pre = phis(ops, h)
    cond, t_lbl, f_lbl = br
    require((h == t_lbl) != (h == f_lbl), "not self-loop")
    require(ops and ops[-1][0] == cond, "dot branch cond not last")
    cmp_m = CMP.fullmatch(ops.pop()[1])
    require(
        cmp_m is not None and cmp_m[1] == ("ne" if h == t_lbl else "eq"),
        "dot loop bound cmp",
    )
    cmp_ty, cmp_lhs, cmp_rhs = cmp_m[2], cmp_m[3], cmp_m[4]
    exit_lbl = f_lbl if h == t_lbl else t_lbl

    acc_phis = [(n, p) for n, p in phi.items() if p[0] == "i32"]
    require(len(acc_phis) == 1, "dot accumulator phi count")
    acc_phi, (_, acc_init, acc_next, _) = acc_phis[0]
    require(acc_init not in local and acc_next in local, "dot acc endpoints")

    # Support either i64 index IV(s) OR two ptr IVs (or 1 ptr IV + 1 index IV)
    idx_ivs: Dict[str, Tuple[str, str, int]] = {}
    ptr_ivs: Dict[str, Tuple[str, str, str, int]] = {}  # phi -> (init, next, elem_ty, step)

    for iv, (ty, start, out, _) in phi.items():
        if iv == acc_phi:
            continue
        require(start not in local and out in local, "dot IV endpoints")
        rhs = defs.get(out, "")
        if ty == "i64":
            am = ARITH.fullmatch(rhs)
            require(
                am is not None and am[1] == "add" and am[2] == "64" and am[3] == iv and am[4].isdigit(),
                "dot i64 IV",
            )
            step = int(am[4])
            require(step in (1, 2, 4, 8, 16), "dot i64 step")
            idx_ivs[iv] = (start, out, step)
        elif ty == "ptr":
            gm = GEP_SCALAR.fullmatch(rhs)
            require(
                gm is not None
                and gm[1] in _DOT_ELEMENT_BITS
                and gm[2] == iv
                and gm[3].isdigit(),
                "dot ptr IV",
            )
            step = int(gm[3])
            require(step in (1, 2, 4, 8, 16), "dot ptr step")
            ptr_ivs[iv] = (start, out, gm[1], step)
        else:
            raise Reject("dot unexpected PHI type")

    # Lift all loads and track the two input arrays (base_a, base_b) + element width (8 or 16)
    acc_in_bv = z.BitVec("acc_in", 32)
    env: Dict[str, object] = {acc_phi: acc_in_bv}
    iv_next_names = (
        {out for _, out, _ in idx_ivs.values()}
        | {out for _, out, _, _ in ptr_ivs.values()}
    )

    # Track array base + element offset for each GEP
    idx_offs: Dict[str, Tuple[str, int]] = {iv: (iv, 0) for iv in idx_ivs}
    ptr_offs: Dict[str, Tuple[str, int]] = {iv: (iv, 0) for iv in ptr_ivs}  # ptr -> (base_key, elem_off)

    elem_bits: Optional[int] = None
    gep_widths = {_DOT_ELEMENT_BITS[ty] for _, _, ty, _ in ptr_ivs.values()}
    array_bases: List[str] = []  # ordered distinct base keys (len 1 if dot(x, x), len 2 if dot(a, b))
    array_reads: Dict[Tuple[str, int], z.BitVecRef] = {}
    array_base_to_ptr: Dict[str, str] = {}  # base_key -> initial pointer SSA in preheader
    index_iv_used: Optional[str] = None

    for name, rhs in ops:
        assert name is not None
        if name in iv_next_names:
            continue
        if (m := ARITH.fullmatch(rhs)) and m[2] == "64" and m[1] in ("add", "or"):
            if m[3] in idx_offs and m[4].isdigit():
                iv_p, base_o = idx_offs[m[3]]
                if m[1] == "or":
                    st = idx_ivs[iv_p][2]
                    require((st & (st - 1)) == 0 and int(m[4]) < st and base_o == 0, "dot or off")
                idx_offs[name] = (iv_p, base_o + int(m[4]))
                continue
        if m := GEP_SCALAR.fullmatch(rhs):
            gep_ty, base_v, off_s = m[1], m[2], m[3]
            require(gep_ty in _DOT_ELEMENT_BITS, "dot GEP elem type")
            gep_widths.add(_DOT_ELEMENT_BITS[gep_ty])
            if base_v in ptr_offs and off_s.isdigit():
                bkey, boff = ptr_offs[base_v]
                ptr_offs[name] = (bkey, boff + int(off_s))
                continue
            if base_v not in local and off_s in idx_offs:
                iv_p, off_i = idx_offs[off_s]
                require(index_iv_used is None or index_iv_used == iv_p, "dot multiple idx IVs")
                index_iv_used = iv_p
                ptr_offs[name] = (base_v, off_i)
                array_base_to_ptr[base_v] = base_v
                continue
            raise Reject("unrecognized dot GEP")
        if m := LOAD_SCALAR.fullmatch(rhs):
            lw, pv = int(m[1]), m[2]
            require(lw in (8, 16) and pv in ptr_offs, "dot load")
            require(elem_bits is None or elem_bits == lw, "mixed dot load widths")
            elem_bits = lw
            bkey, eoff = ptr_offs[pv]
            if bkey in ptr_ivs:
                array_base_to_ptr[bkey] = ptr_ivs[bkey][0]
            if bkey not in array_bases:
                array_bases.append(bkey)
            require(len(array_bases) <= 2, "dot > 2 input slices")
            key = (bkey, eoff)
            if key not in array_reads:
                tag = "a" if bkey == array_bases[0] else "b"
                array_reads[key] = z.BitVec(f"{tag}_{eoff}", lw)
            env[name] = array_reads[key]
            continue
        env[name] = lift(rhs, env)

    require(elem_bits in (8, 16) and len(array_bases) in (1, 2), "dot inputs")
    assert elem_bits is not None
    elem_bytes = elem_bits // 8
    base_a = array_bases[0]
    base_b = array_bases[1] if len(array_bases) == 2 else array_bases[0]

    # Determine stride and verify contiguous loads [0..stride-1] from both slices
    offs_a = sorted(off for (bk, off) in array_reads if bk == base_a)
    offs_b = sorted(off for (bk, off) in array_reads if bk == base_b)
    stride = len(offs_a)
    require(
        stride in (1, 2, 4, 8, 16)
        and offs_a == list(range(stride))
        and offs_b == list(range(stride)),
        "dot non-contiguous loads",
    )
    # All address offsets above were counted in elements. Every GEP,
    # including both pointer backedges, must advance in that same unit.
    require(gep_widths == {elem_bits}, "dot GEP stride differs from load width")
    # The contiguous lanes cover [0, stride) each iteration. An equivalent
    # counter is safe only if it starts at zero and advances by exactly that
    # many elements, including when a different IV controls the exit.
    require(all(start == "0" and step == stride for start, _, step in idx_ivs.values()),
            "dot index differs from trip counter")
    require(all(step == stride for _, _, _, step in ptr_ivs.values()), "dot pointer stride")
    require(acc_next in env and z.is_bv(env[acc_next]) and env[acc_next].size() == 32, "dot acc next")
    lifted_acc: z.BitVecRef = env[acc_next]  # type: ignore[assignment]

    # Test sign combinations with Bitwuzla+Z3 UNSAT!
    sign_candidates = (
        [(True, True)]
        if elem_bits == 16
        else [(False, True), (True, False), (True, True), (False, False)]
    )
    matched_signs: Optional[Tuple[bool, bool]] = None
    dot_proof: Optional[Dict[str, object]] = None
    for sa, sb in sign_candidates:
        spec_acc = acc_in_bv
        for j in range(stride):
            va = array_reads[(base_a, j)]
            vb = array_reads[(base_b, j)]
            ea = sresize(va, 32) if sa else resize(va, 32)
            eb = sresize(vb, 32) if sb else resize(vb, 32)
            spec_acc = spec_acc + (ea * eb)
        try:
            dot_proof = prove(
                lifted_acc != spec_acc,
                f"exact mod-2^32 dot ({'i' if sa else 'u'}{elem_bits}*{'i' if sb else 'u'}{elem_bits}, stride={stride})",
            )
            matched_signs = (sa, sb)
            break
        except Reject:
            continue
    require(matched_signs is not None and dot_proof is not None, "dot arithmetic mismatch")
    assert matched_signs is not None and dot_proof is not None
    sa, sb = matched_signs

    # Resolve loop length `n` in elements
    e = Edit(blocks, h, pre, seq)
    e.proofs = [dot_proof, induction(stride, elem_bytes, read_only=True)]

    n_val: Optional[str] = None
    if cmp_ty == "i64":
        matched_idx = [
            (iv, info) for iv, info in idx_ivs.items() if info[1] in (cmp_lhs, cmp_rhs)
        ]
        require(len(matched_idx) == 1, "dot index exit IV")
        cnt_iv, (cnt_init, cnt_next, cnt_step) = matched_idx[0]
        bound_v = cmp_rhs if cmp_lhs == cnt_next else cmp_lhs
        require(bound_v not in local and cnt_init == "0" and cnt_step == stride, "dot index bound")
        require(not re.fullmatch(r"and i64 .*?, [0-7]", defs.get(bound_v, "")), "dot tiny epilogue")
        n_val = e.emit(f"freeze i64 {bound_v}")
        mask = re.fullmatch(rf"and i64 {V}, (-?\d+)", defs.get(bound_v, ""))
        if stride > 1 and not (mask and (int(mask[1]) & (stride - 1)) == 0):
            rem = e.emit(f"and i64 {n_val}, {stride - 1}")
            e.check(f"icmp eq i64 {rem}, 0")
    elif cmp_ty == "ptr":
        matched_ptr = [
            (iv, info) for iv, info in ptr_ivs.items() if info[1] in (cmp_lhs, cmp_rhs)
        ]
        require(len(matched_ptr) == 1, "dot ptr exit IV")
        piv, (p_init, p_next, p_ety, p_step) = matched_ptr[0]
        end_p = cmp_rhs if cmp_lhs == p_next else cmp_lhs
        require(end_p not in local and p_step == stride, "dot ptr bound")
        eg = GEP_SCALAR.fullmatch(defs.get(end_p, ""))
        if eg and eg[1] == p_ety and eg[2] == p_init and eg[3] not in local:
            n_val = e.emit(f"freeze i64 {eg[3]}")
        else:
            p0 = e.emit(f"ptrtoint ptr {p_init} to i64")
            p1 = e.emit(f"ptrtoint ptr {end_p} to i64")
            bdiff = e.emit(f"sub i64 {p1}, {p0}")
            if elem_bytes == 1:
                n_val = bdiff
            else:
                # Must be aligned to 2 bytes
                unaligned = e.emit(f"and i64 {bdiff}, 1")
                e.check(f"icmp eq i64 {unaligned}, 0")
                n_val = e.emit(f"lshr i64 {bdiff}, 1")
        if stride > 1:
            rem = e.emit(f"and i64 {n_val}, {stride - 1}")
            e.check(f"icmp eq i64 {rem}, 0")
    else:
        raise Reject("dot unsupported bound type")

    assert n_val is not None
    # Preheader length guard: n >= 32 and n < 1<<60
    threshold = 32
    small = e.emit(f"sub i64 {n_val}, {threshold}")
    e.check(f"icmp ult i64 {small}, {(1 << 60) - threshold}")

    ptr_a = array_base_to_ptr[base_a]
    ptr_b = array_base_to_ptr[base_b]
    # Canonicalize (i8, u8) -> swap pointers to call u8_i8 kernel (zero redundant kernel code!)
    if elem_bits == 8 and sa and not sb:
        spec = DotSpec(8, 8, False, True)
        call_args = [f"ptr {ptr_b}", f"ptr {ptr_a}", f"i64 {n_val}"]
    else:
        spec = DotSpec(elem_bits, elem_bits, sa, sb)
        call_args = [f"ptr {ptr_a}", f"ptr {ptr_b}", f"i64 {n_val}"]

    dot_val = e.call(spec, call_args, "i32", read_only=True)
    final_acc = (
        dot_val if acc_init == "0" else e.emit(f"add i32 {acc_init}, {dot_val}", True)
    )

    results: Dict[str, Tuple[str, str]] = {acc_next: ("i32", final_acc)}
    for iv, (i0, i_next, i_step) in idx_ivs.items():
        if i_step == stride:
            results[i_next] = ("i64", n_val)
    for iv, (p0, p_next, p_ety, p_step) in ptr_ivs.items():
        if p_step == stride:
            p_end = e.emit(f"getelementptr {p_ety}, ptr {p0}, i64 {n_val}", True)
            results[p_next] = ("ptr", p_end)

    e.merge(exit_lbl, results, local)
    e.meta = dict(
        threshold=threshold,
        stride=stride,
        a_bits=elem_bits,
        b_bits=elem_bits,
        a_signed=sa,
        b_signed=sb,
    )
    return e


def _vec_int_dot_loop(
    blocks: Dict[str, str],
    h: str,
    defs: Dict[str, str],
    seq: int,
) -> Edit:
    """Prove and upgrade LLVM-23's slow `vpmulld` auto-vectorized dot loop (`vector.body`)
    to AnTT-certified `vpmaddwd + vpaddd` AVX2 dot kernel."""
    ops, br = parse_block(blocks[h])
    require(all(name is not None for name, _ in ops), "store in vec dot")
    local = {n for n, _ in ops if n}
    cond, t_lbl, f_lbl = br
    require((h == t_lbl) != (h == f_lbl), "vec dot not self-loop")
    require(ops and ops[-1][0] == cond, "vec dot cond not last")
    cmp_m = CMP.fullmatch(ops.pop()[1])
    require(
        cmp_m is not None and cmp_m[1] == ("ne" if h == t_lbl else "eq") and cmp_m[2] == "i64",
        "vec dot bound cmp",
    )
    next_iv, n_vec = cmp_m[3], cmp_m[4]
    exit_lbl = f_lbl if h == t_lbl else t_lbl
    require(n_vec not in local and n_vec.startswith("%"), "vec dot n_vec")

    # Separate scalar i64 index PHI and vector <V x i32> accumulator PHIs
    idx_phi: Optional[Tuple[str, str, str, str]] = None
    vec_phis: List[Tuple[str, int, str, str]] = []  # (phi_name, V, next_val, pre)
    pre_set = set()
    while ops and ops[0][0] is not None:
        nm, rhs = ops[0]
        if m := PHI.fullmatch(rhs):
            ops.pop(0)
            ty, x, a, y, b = m.groups()
            if a == h:
                x, a, y, b = y, b, x, a
            require(a != h and b == h and ty == "i64" and x == "0", "vec dot idx phi")
            require(idx_phi is None, "multiple scalar phis in vec dot")
            idx_phi = (nm, x, y, a)
            pre_set.add(a)
        elif m := PHI_VEC.fullmatch(rhs):
            ops.pop(0)
            vn_s, bw_s, x, a, y, b = m.groups()
            if a == h:
                x, a, y, b = y, b, x, a
            require(
                a != h and b == h and bw_s == "32" and x == "zeroinitializer" and y in local,
                "vec dot acc phi",
            )
            vec_phis.append((nm, int(vn_s), y, a))
            pre_set.add(a)
        else:
            break

    require(idx_phi is not None and len(vec_phis) in (1, 2, 4) and len(pre_set) == 1, "vec dot phis")
    assert idx_phi is not None
    pre = next(iter(pre_set))
    iv_name, _, iv_next, _ = idx_phi
    require(iv_next == next_iv, "vec dot iv match")
    vn = vec_phis[0][1]
    require(vn in (4, 8, 16) and all(v == vn for _, v, _, _ in vec_phis), "vec dot width")
    k_unroll = len(vec_phis)
    stride = k_unroll * vn
    require(inc_i64(defs.get(iv_next, ""), iv_name, stride), "vec dot iv step")

    # Verify middle.block consumes ALL vec_phi outputs ONLY through an `add` + `vector.reduce.add` tree!
    require(exit_lbl in blocks, "vec dot exit missing")
    vec_outs = {nxt for _, _, nxt, _ in vec_phis}
    for lbl, bbody in blocks.items():
        if lbl in (h, exit_lbl):
            continue
        require(not (names(bbody) & local), "vec dot local escapes beyond exit")

    # Trace middle.block reduction tree
    exit_lines = [
        clean(s)
        for s in blocks[exit_lbl].splitlines()
        if s.strip() and not s.lstrip().startswith((";", "#dbg_"))
    ]
    reduced_set = set(vec_outs)
    reduce_consumed = set()
    found_reduce = False
    for ln in exit_lines:
        if m := ASSIGN.fullmatch(ln):
            enm, erhs = m[1], m[2]
            used_here = names(erhs) & reduced_set
            if not used_here:
                require(not (names(erhs) & (local - vec_outs)), "vec dot other local in exit")
                continue
            if ma := VEC_ADD.fullmatch(erhs):
                require(
                    int(ma[1]) == vn and int(ma[2]) == 32 and ma[3] in reduced_set and ma[4] in reduced_set,
                    "vec dot exit add",
                )
                reduce_consumed.add(ma[3])
                reduce_consumed.add(ma[4])
                reduced_set.add(enm)
            elif mr := VEC_REDUCE_ADD.fullmatch(erhs):
                require(int(mr[1]) == vn and mr[2] in reduced_set and not found_reduce, "vec dot exit reduce")
                reduce_consumed.add(mr[2])
                found_reduce = True
            else:
                raise Reject("vec dot exit non-reduction use")
        else:
            require(not (names(ln) & reduced_set), "vec dot exit side effect")
    require(found_reduce and vec_outs <= reduce_consumed, "vec dot incomplete reduction")

    # Symbolically lift lane 0 of every vector op in `vector.body`!
    # Track pointer GEPs: ptr -> (base_sym, byte_offset_from_index)
    elem_bits: Optional[int] = None
    ptr_map: Dict[str, Tuple[str, int, int]] = {}  # base, byte offset, index stride in bits
    array_bases: List[str] = []
    lane_reads: Dict[Tuple[str, int], z.BitVecRef] = {}  # (base_sym, chunk_k) -> BVw

    acc_in_bvs = {pnm: z.BitVec(f"vacc_{i}", 32) for i, (pnm, _, _, _) in enumerate(vec_phis)}
    env: Dict[str, z.BitVecRef] = dict(acc_in_bvs)

    for nm, rhs in ops:
        assert nm is not None
        if nm == iv_next:
            continue
        if m := GEP_SCALAR.fullmatch(rhs):
            gty, base_v, off_s = m[1], m[2], m[3]
            if base_v not in local and off_s == iv_name:
                require(gty in _DOT_ELEMENT_BITS, "vec dot base GEP type")
                ptr_map[nm] = (base_v, 0, _DOT_ELEMENT_BITS[gty])
                continue
            if base_v in ptr_map and gty == "i8" and off_s.isdigit():
                bsym, boff, index_bits = ptr_map[base_v]
                ptr_map[nm] = (bsym, boff + int(off_s), index_bits)
                continue
            raise Reject("vec dot GEP")
        if m := LOAD_VEC_I16.fullmatch(rhs):
            lv, pv = int(m[1]), m[2]
            require(lv == vn and pv in ptr_map and (elem_bits is None or elem_bits == 16), "vec dot load i16")
            elem_bits = 16
            bsym, boff, index_bits = ptr_map[pv]
            require(index_bits == elem_bits, "vec dot GEP stride differs from load width")
            require(boff % (vn * 2) == 0, "vec dot i16 alignment")
            chunk = boff // (vn * 2)
            require(0 <= chunk < k_unroll, "vec dot chunk OOB")
            if bsym not in array_bases:
                array_bases.append(bsym)
            require(len(array_bases) <= 2, "vec dot >2 bases")
            tag = "a" if bsym == array_bases[0] else "b"
            key = (bsym, chunk)
            if key not in lane_reads:
                lane_reads[key] = z.BitVec(f"{tag}_{chunk}", 16)
            env[nm] = lane_reads[key]
            continue
        if m := LOAD_VEC_I8.fullmatch(rhs):
            lv, pv = int(m[1]), m[2]
            require(lv == vn and pv in ptr_map and (elem_bits is None or elem_bits == 8), "vec dot load i8")
            elem_bits = 8
            bsym, boff, index_bits = ptr_map[pv]
            require(index_bits == elem_bits, "vec dot GEP stride differs from load width")
            require(boff % vn == 0, "vec dot i8 alignment")
            chunk = boff // vn
            require(0 <= chunk < k_unroll, "vec dot chunk OOB")
            if bsym not in array_bases:
                array_bases.append(bsym)
            require(len(array_bases) <= 2, "vec dot >2 bases")
            tag = "a" if bsym == array_bases[0] else "b"
            key = (bsym, chunk)
            if key not in lane_reads:
                lane_reads[key] = z.BitVec(f"{tag}_{chunk}", 8)
            env[nm] = lane_reads[key]
            continue
        if m := VEC_CAST.fullmatch(rhs):
            cop, lv, sw, v_s, dw = m[1], int(m[2]), int(m[3]), m[4], int(m[5])
            require(lv == vn and sw == elem_bits and dw == 32 and v_s in env, "vec dot cast")
            env[nm] = sresize(env[v_s], 32) if cop == "sext" else resize(env[v_s], 32)
            continue
        if m := VEC_MUL.fullmatch(rhs):
            lv, bw, a_s, b_s = int(m[1]), int(m[2]), m[3], m[4]
            require(lv == vn and bw == 32 and a_s in env and b_s in env, "vec dot mul")
            env[nm] = env[a_s] * env[b_s]
            continue
        if m := VEC_ADD.fullmatch(rhs):
            lv, bw, a_s, b_s = int(m[1]), int(m[2]), m[3], m[4]
            require(lv == vn and bw == 32 and a_s in env and b_s in env, "vec dot add")
            env[nm] = env[a_s] + env[b_s]
            continue
        raise Reject("unmodelled vec dot op")

    require(elem_bits in (8, 16) and len(array_bases) in (1, 2), "vec dot bases")
    assert elem_bits is not None
    base_a = array_bases[0]
    base_b = array_bases[1] if len(array_bases) == 2 else array_bases[0]
    require(
        all((base_a, c) in lane_reads and (base_b, c) in lane_reads for c in range(k_unroll)),
        "vec dot missing chunk",
    )

    # Prove every accumulator chunk via Bitwuzla+Z3 UNSAT!
    sign_candidates = (
        [(True, True)]
        if elem_bits == 16
        else [(False, True), (True, False), (True, True), (False, False)]
    )
    matched_signs: Optional[Tuple[bool, bool]] = None
    proofs: List[Dict[str, object]] = []
    for sa, sb in sign_candidates:
        try:
            # Match each vec_phi to its exact chunk (in any order)
            chunk_proofs = []
            used_chunks = set()
            for pnm, _, nxt, _ in vec_phis:
                require(nxt in env, "vec dot nxt missing")
                acc_bv = acc_in_bvs[pnm]
                found_c = None
                for c in range(k_unroll):
                    if c in used_chunks:
                        continue
                    va, vb = lane_reads[(base_a, c)], lane_reads[(base_b, c)]
                    ea = sresize(va, 32) if sa else resize(va, 32)
                    eb = sresize(vb, 32) if sb else resize(vb, 32)
                    try:
                        pf = prove(
                            env[nxt] != acc_bv + (ea * eb),
                            f"exact vec dot chunk ({'i' if sa else 'u'}{elem_bits}*{'i' if sb else 'u'}{elem_bits})",
                        )
                        found_c = (c, pf)
                        break
                    except Reject:
                        continue
                require(found_c is not None, "vec dot chunk mismatch")
                assert found_c is not None
                used_chunks.add(found_c[0])
                if found_c[1] not in chunk_proofs:
                    chunk_proofs.append(found_c[1])
            require(len(used_chunks) == k_unroll, "vec dot chunk coverage")
            matched_signs = (sa, sb)
            proofs = chunk_proofs
            break
        except Reject:
            continue
    require(matched_signs is not None, "vec dot arithmetic mismatch")
    assert matched_signs is not None
    sa, sb = matched_signs

    e = Edit(blocks, h, pre, seq)
    e.proofs = proofs + [induction(stride, elem_bits // 8, read_only=True)]

    n_val = e.emit(f"freeze i64 {n_vec}")
    threshold = 32
    small = e.emit(f"sub i64 {n_val}, {threshold}")
    e.check(f"icmp ult i64 {small}, {(1 << 60) - threshold}")
    mask = re.fullmatch(rf"and i64 {V}, (-?\d+)", defs.get(n_vec, ""))
    if not (mask and (int(mask[1]) & (stride - 1)) == 0):
        rem = e.emit(f"and i64 {n_val}, {stride - 1}")
        e.check(f"icmp eq i64 {rem}, 0")

    if elem_bits == 8 and sa and not sb:
        spec = DotSpec(8, 8, False, True)
        call_args = [f"ptr {base_b}", f"ptr {base_a}", f"i64 {n_val}"]
    else:
        spec = DotSpec(elem_bits, elem_bits, sa, sb)
        call_args = [f"ptr {base_a}", f"ptr {base_b}", f"i64 {n_val}"]

    dot_val = e.call(spec, call_args, "i32", read_only=True)
    vec_ty = f"<{vn} x i32>"
    v0 = e.emit(f"insertelement {vec_ty} zeroinitializer, i32 {dot_val}, i64 0", True)

    results: Dict[str, Tuple[str, str]] = {}
    for idx_k, (_, _, nxt, _) in enumerate(vec_phis):
        results[nxt] = (vec_ty, v0 if idx_k == 0 else "zeroinitializer")
    e.merge(exit_lbl, results, local)
    e.meta = dict(
        threshold=threshold,
        stride=stride,
        vectorized_source=True,
        a_bits=elem_bits,
        b_bits=elem_bits,
        a_signed=sa,
        b_signed=sb,
    )
    return e


# ===========================================================================
# Top-Level Drop-In Rewriter Entrypoint
# ===========================================================================


# Dependencies needed by the emitted x86 instructions. A 256-bit VPCLMUL
# leaf additionally requires AVX2. Never infer AVX2 from VPCLMUL alone.
_X86_REQUIRES = {
    "sse2": {"sse"}, "sse3": {"sse2"}, "ssse3": {"sse3"},
    "sse4.1": {"ssse3"}, "sse4.2": {"sse4.1"}, "avx": {"sse4.2"},
    "avx2": {"avx"}, "pclmul": {"sse2"}, "vpclmulqdq": {"avx", "pclmul"},
}


def _target_features(raw: str) -> set:
    """Resolve prerequisites per function. Explicit exclusions win conflicts."""
    enabled, disabled = set(), set()
    for token in raw.split(","):
        token = token.strip()
        if token.startswith(("+", "-")):
            feat = token[1:]
            (enabled if token[0] == "+" else disabled).add("pclmul" if feat == "pclmulqdq" else feat)
    # The graph above is ordered from prerequisites to dependents.
    for feat, deps in _X86_REQUIRES.items():
        if deps & disabled:
            disabled.add(feat)
    if "avx2" in disabled:
        disabled.add("vpclmulqdq")
    enabled -= disabled
    for feat, deps in reversed(_X86_REQUIRES.items()):
        if feat in enabled:
            enabled.update(deps)
    return enabled


def _supports_layout(text: str) -> bool:
    """GEP uses allocation size, including ABI padding, and the pointer index width."""
    for layout in re.findall(r'^target\s+datalayout\s*=\s*"([^"]*)"', text, re.M):
        for field in layout.split("-"):
            if field == "E" or "\\" in field:
                return False
            if m := re.fullmatch(r"i(8|16|32|64):(\d+)(?::\d+)?", field):
                if int(m[2]) > int(m[1]):
                    return False
            if m := re.fullmatch(r"p0?:(\d+):\d+(?::\d+)?(?::(\d+))?", field):
                if m[1] != "64" or m[2] not in (None, "64"):
                    return False
    return True


def rewrite(
    text: str,
) -> Tuple[str, List[Dict[str, object]], Dict[str, MathSpec], Counter]:
    """Rewrite proved CRC32, wide-math, and bit-exact dot loops in LLVM-23 IR.

    Matches `pare_x86_loopsynth.ir_tv.rewrite` contract exactly:
      `(new_text, sites, kernels, rejected) = rewrite(ir_text)`
    """
    sites: List[Dict[str, object]] = []
    kernels: Dict[str, MathSpec] = {}
    declarations: Dict[str, str] = {}
    rejected: Counter = Counter()

    if ('target triple = "x86_64-unknown-linux-gnu"' not in text
            or "__pare_ms_" in text or not _supports_layout(text)):
        return text, sites, kernels, rejected

    attrs = dict(re.findall(r"^attributes #(\d+) = \{ (.*) \}$", text, re.M))
    crc_tables = (
        _extract_verified_crc32_tables(text)
        if (' x i8] c"' in text or "[256 x i32]" in text)
        else {}
    )

    def function(match: re.Match) -> str:
        sig, fn, group, body = match.groups()
        if " = phi " not in body or ("ms." in body and re.search(r"\bms\.\d+\.", body)):
            return match[0]
        feat_matches = re.findall(r'"target-features"="([^"]*)"', attrs.get(group, ""))
        if len(feat_matches) != 1 or '"target-features"' in sig:
            return match[0]
        noalias_params = _noalias_parameters(sig)
        enabled = _target_features(feat_matches[0])
        allow_vpclmul = {"vpclmulqdq", "avx2"} <= enabled
        allow_pclmul = {"pclmul", "sse4.1"} <= enabled
        allow_pclmul_norm = allow_pclmul and "ssse3" in enabled
        allow_crc = allow_vpclmul or allow_pclmul
        allow_adx = {"adx", "bmi2"} <= enabled
        allow_avx2 = "avx2" in enabled

        if not (allow_crc or allow_adx or allow_avx2):
            return match[0]

        body = re.sub(r"^  uselistorder .*\n", "", body, flags=re.M)
        marks = list(LABEL.finditer(body))
        if marks and marks[0].start():
            first = re.search(r"^  %(\d+) = |^(\d+):", body, re.M)
            if not first:
                return match[0]
            entry = int(first[1] or first[2]) - 1
            if entry < 0:
                return match[0]
            body = f"{entry}:\n" + body
            marks = list(LABEL.finditer(body))
        if not marks or marks[0].start() or "blockaddress(" in body:
            return match[0]

        blocks = {
            m[1]: body[
                m.end() : marks[i + 1].start() if i + 1 < len(marks) else len(body)
            ]
            for i, m in enumerate(marks)
        }
        defs = {
            m[1]: clean(m[2]) for m in re.finditer(rf"^  ({V}) = (.*)$", body, re.M)
        }
        initial = len(sites)

        for h in list(blocks):
            block = blocks[h]
            if " = phi " not in block or f"label %{h}" not in block:
                continue

            e: Optional[Edit] = None
            req_feats: List[str] = []

            # 1. Try Wide-Math (requires +adx, +bmi2, and store i64 / store i32)
            if allow_adx and ("store i64 " in block or "store i32 " in block):
                if "store i64 " in block and "load i64," in block:
                    try:
                        cand = _wide_math_loop(blocks, h, defs, len(sites), noalias_params, 64)
                        e = cand
                        req_feats = ["adx", "bmi2"]
                    except Reject as ex:
                        rejected[f"wide64:{ex}"] += 1
                if e is None and "store i32 " in block and "load i32," in block:
                    try:
                        cand = _wide_math_loop(blocks, h, defs, len(sites), noalias_params, 32)
                        e = cand
                        req_feats = ["adx", "bmi2"]
                    except Reject as ex:
                        rejected[f"wide32:{ex}"] += 1

            # 2. Try Arbitrary CRC32 (no stores; gated on vpclmulqdq+avx2 or pclmulqdq+sse4.1)
            if e is None and allow_crc and "store " not in block and "xor " in block:
                has_crc_signal = (
                    any(sym in block for sym in crc_tables)
                    or "lshr i32 " in block
                    or "shl i32 " in block
                )
                if has_crc_signal:
                    crc_width = 128 if allow_vpclmul else 64
                    try:
                        cand = _crc32_loop(blocks, h, defs, len(sites), crc_tables, crc_width)
                        assert isinstance(cand.spec, Crc32Spec)
                        # Verify normal MSB-first PCLMUL64 also doesn't have -ssse3
                        if cand.spec.width == 64 and not cand.spec.reflected:
                            require(allow_pclmul_norm, "normal PCLMUL64 requires ssse3")
                        e = cand
                        req_feats = (
                            ["avx2", "vpclmulqdq"]
                            if crc_width == 128
                            else (["ssse3", "sse4.1", "pclmulqdq"] if not cand.spec.reflected else ["sse4.1", "pclmulqdq"])
                        )
                    except Reject as ex:
                        rejected[f"crc32:{ex}"] += 1

            # 3. Try Bit-Exact AVX2 Dot Product (scalar OR LLVM-23 auto-vectorized; gated on +avx2)
            if (
                e is None
                and allow_avx2
                and "store " not in block
                and "mul " in block
                and "add " in block
            ):
                if "load <" in block and ("x i16>," in block or "x i8>," in block):
                    try:
                        cand = _vec_int_dot_loop(blocks, h, defs, len(sites))
                        e = cand
                        req_feats = ["avx2"]
                    except Reject as ex:
                        rejected[f"vdot:{ex}"] += 1
                if e is None and ("load i16," in block or "load i8," in block):
                    try:
                        cand = _int_dot_loop(blocks, h, defs, len(sites))
                        e = cand
                        req_feats = ["avx2"]
                    except Reject as ex:
                        rejected[f"dot:{ex}"] += 1

            if e is None:
                continue
            try:
                e.apply()
            except Reject as ex:
                rejected[f"apply:{ex}"] += 1
                continue

            assert e.spec is not None and e.k is not None
            kernels[e.k.symbol] = e.spec
            declarations[e.k.symbol] = e.decl
            sites.append(
                dict(
                    function=fn,
                    header=h,
                    preheader=e.pre,
                    family=e.k.family,
                    symbol=e.k.symbol,
                    features=req_feats,
                    proofs=e.proofs,
                    **e.meta,
                )
            )

        if len(sites) == initial:
            return match[0]
        updated = "".join(label + ":\n" + s + "\n" for label, s in blocks.items())
        updated = re.sub(r"^  uselistorder .*\n", "", updated, flags=re.M)
        return sig + updated + "}"

    result = FUNCTION.sub(function, text)
    if sites:
        result += "\n" + "\n".join(declarations.values()) + "\n"
    return result, sites, kernels, rejected
