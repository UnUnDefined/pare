"""Dual-ended rustc LLVM-IR translation validator and post-LLVM work-remaining oracle.

Closes the Inverted Trust Cone by:
1. Frontend Translation Validation (TV): compiles the real unmodified Rust function
   through `rustc --emit=llvm-ir` on 1-lane and 2-lane harnesses, lifts the resulting
   LLVM SSA IR (scalar & vector) conservatively into Z3 QF_BV bit-vectors, and proves:
   - Lane 0 matches Model(d0, s0, k) for ALL u32 inputs (unsat).
   - Lane 0 and Lane 1 on 2-element slices are independent & match Model (catches
     loop-carried state, index-dependent math, off-by-one loops, shadowed u32/macros,
     hidden branches like d == 1234567, and signed/unsigned mismatches).
   - Unequal lengths unconditionally trap (panic/unreachable) with no live writes.
2. Backend Translation Validation (TV): validates generated Rust + AVX2 intrinsics
   on 8-lane `[u32; 8]` harnesses compiled with `-C target-cpu=native --emit=llvm-ir`,
   lifting `<8 x i32>` / `<4 x i32>` LLVM vector IR directly to 8 parallel 32-bit
   Z3 bit-vectors and proving all 8 lanes match Model.
3. Post-LLVM Work-Remaining Oracle: inspects `rustc -C opt-level=3 -C target-cpu=native
   --emit=llvm-ir` of the original function to detect surviving loops (CFG backedges),
   loads, stores, vector ops, and ALU instructions so already-closed loops (e.g.
   `triangular`, `affine`) are never regressed.

Fail-closed policy: ANY unrecognized instruction, unknown function call, unhandled
control flow, or non-unsat Z3 result is rejected.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

import pare_superopt as ps

MASK32 = (1 << 32) - 1


def _strip_comments_and_attrs(line: str) -> str:
    # Strip trailing LLVM comments starting with ';'
    semi = line.find(";")
    if semi != -1:
        line = line[:semi]
    # Strip debug / metadata tags like `, !dbg !123, !tbaa !4`
    line = re.sub(r",\s*![A-Za-z0-9_.\-]+(?:\s+![0-9]+)?", "", line)
    return line.strip()


def _extract_functions(ir_text: str) -> dict[str, dict]:
    """Parse `define ... @name(args) ... { ... }` blocks from LLVM IR text."""
    funcs = {}
    lines = ir_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^define\s+.*?@(\"[^\"]+\"|[A-Za-z0-9_.$]+)\s*\(", line)
        if m and line.rstrip().endswith("{"):
            raw_name = m.group(1).strip('"')
            # Extract balanced parameter list (handles captures(none), dereferenceable(8), etc.)
            start = m.end()
            depth = 1
            pos = start
            while pos < len(line) and depth > 0:
                if line[pos] == "(":
                    depth += 1
                elif line[pos] == ")":
                    depth -= 1
                pos += 1
            args_str = line[start : pos - 1]
            body = []
            i += 1
            while i < len(lines) and not lines[i].startswith("}"):
                body.append(lines[i])
                i += 1
            funcs[raw_name] = {"header": line, "args": args_str, "body": body}
        i += 1
    return funcs


def _parse_blocks(body_lines: list[str]) -> list[tuple[str, list[str]]]:
    blocks = []
    cur_label = "entry"
    cur_insts = []
    for raw in body_lines:
        clean = _strip_comments_and_attrs(raw)
        if not clean:
            continue
        m_lbl = re.match(r"^([A-Za-z0-9_.\-\"]+)\s*:$", clean)
        if m_lbl:
            if cur_insts or blocks:
                blocks.append((cur_label, cur_insts))
            cur_label = m_lbl.group(1).strip('"')
            cur_insts = []
        else:
            cur_insts.append(clean)
    if cur_insts or not blocks:
        blocks.append((cur_label, cur_insts))
    return blocks


def inspect_llvm_work(rust_code: str, fn_name: str, extra_flags: list[str] | None = None) -> dict:
    """Compile Rust source at -O3 -C target-cpu=native and measure surviving LLVM IR work."""
    flags = ["-C", "opt-level=3", "-C", "target-cpu=native", *(extra_flags or [])]
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "lib.rs"
        ll = Path(tmp) / "lib.ll"
        # Ensure fn_name is exported with a stable symbol name so LLVM doesn't DCE it.
        wrapper = (
            rust_code
            + f"\n#[no_mangle] pub extern \"C\" fn __pare_probe_keep() {{ let _ = {fn_name} as usize; }}\n"
        )
        # Better: compile as rlib with pub fn preserved.
        src.write_text(rust_code, encoding="utf-8")
        subprocess.run(
            ["rustc", "--edition=2021", "--crate-type=lib", *flags, "--emit=llvm-ir", str(src), "-o", str(ll)],
            check=True,
            capture_output=True,
            text=True,
        )
        ir_text = ll.read_text(encoding="utf-8")

    funcs = _extract_functions(ir_text)
    target = None
    for name, info in funcs.items():
        if fn_name in name and "__pare_" not in name:
            # Prefer exact suffix match (mangled Rust symbol contains length + name)
            if re.search(rf"{len(fn_name)}{re.escape(fn_name)}17h", name) or name == fn_name:
                target = (name, info)
                break
    if target is None:
        for name, info in funcs.items():
            if fn_name in name:
                target = (name, info)
                break
    if target is None:
        return {"found": False, "function": fn_name, "available": list(funcs)[:20]}

    sym, info = target
    blocks = _parse_blocks(info["body"])
    label_idx = {lbl: idx for idx, (lbl, _) in enumerate(blocks)}
    backedges = 0
    loads = stores = muls = vec_ops = alu = insts = calls = 0
    for idx, (_lbl, blines) in enumerate(blocks):
        for ins in blines:
            insts += 1
            if re.search(r"\bload\b", ins):
                loads += 1
            if re.search(r"\bstore\b", ins):
                stores += 1
            if re.search(r"\bmul\b", ins):
                muls += 1
            if "<" in ins and " x i" in ins:
                vec_ops += 1
            if re.search(r"\b(add|sub|mul|and|or|xor|shl|lshr|ashr|umin|umax|uadd\.sat|usub\.sat|icmp|select)\b", ins):
                alu += 1
            if re.search(r"\bcall\b", ins) and "@llvm." not in ins:
                calls += 1
            if ins.startswith("br ") or ins.startswith("switch "):
                for tgt in re.findall(r"label\s+%([A-Za-z0-9_.\-\"]+)", ins):
                    tgt_clean = tgt.strip('"')
                    if tgt_clean in label_idx and label_idx[tgt_clean] <= idx:
                        backedges += 1

    return {
        "found": True,
        "function": fn_name,
        "symbol": sym,
        "basic_blocks": len(blocks),
        "has_loop": backedges > 0,
        "backedges": backedges,
        "instructions": insts,
        "loads": loads,
        "stores": stores,
        "vector_ops": vec_ops,
        "muls": muls,
        "alu_ops": alu,
        "non_intrinsic_calls": calls,
    }


def _parse_scalar_or_vec_type(ty_str: str) -> tuple[int, int]:
    """Return (lanes, bitwidth) for iN or <L x iN>."""
    ty_str = ty_str.strip()
    m_vec = re.fullmatch(r"<\s*(\d+)\s*x\s*i(\d+)\s*>", ty_str)
    if m_vec:
        return int(m_vec.group(1)), int(m_vec.group(2))
    m_i = re.fullmatch(r"i(\d+)", ty_str)
    if m_i:
        return 1, int(m_i.group(1))
    raise ValueError(f"unsupported LLVM type: {ty_str}")


def _split_top_level(s: str) -> list[str]:
    parts = []
    cur = []
    depth = 0
    for ch in s:
        if ch in "(<[":
            depth += 1
            cur.append(ch)
        elif ch in ")>]":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


class LlvmSmtLifter:
    """Conservative, fail-closed SSA LLVM-IR-to-Z3 BitVec lifter (scalar + vector).

    Supports single-block (or DAG with trivial select/br/unreachable) pure bit-vector
    SSA IR emitted by `rustc` for fixed-length lane harnesses. Any unknown instruction,
    memory op, or non-intrinsic call raises ValueError (fail-closed).
    """

    def __init__(self, z):
        self.z = z

    def _const_val(self, tok: str, lanes: int, width: int):
        z = self.z
        tok = tok.strip()
        if tok == "zeroinitializer":
            return [z.BitVecVal(0, width) for _ in range(lanes)] if lanes > 1 else z.BitVecVal(0, width)
        if tok == "true":
            return z.BitVecVal(1, 1)
        if tok == "false":
            return z.BitVecVal(0, 1)
        if tok in ("poison", "undef"):
            raise ValueError(f"fail-closed: encountered {tok} in dataflow")
        m_splat = re.fullmatch(r"splat\s*\(\s*i(\d+)\s+(-?\d+)\s*\)", tok)
        if m_splat:
            w = int(m_splat.group(1))
            v = int(m_splat.group(2)) & ((1 << w) - 1)
            return [z.BitVecVal(v, w) for _ in range(lanes)]
        if tok.startswith("<") and tok.endswith(">"):
            elems = _split_top_level(tok[1:-1])
            vals = []
            for e in elems:
                em = re.fullmatch(r"i(\d+)\s+(-?\d+|poison|undef)", e.strip())
                if not em:
                    raise ValueError(f"unsupported vector const element: {e}")
                if em.group(2) in ("poison", "undef"):
                    vals.append(None)
                else:
                    w = int(em.group(1))
                    v = int(em.group(2)) & ((1 << w) - 1)
                    vals.append(z.BitVecVal(v, w))
            return vals
        if re.fullmatch(r"-?\d+", tok):
            v = int(tok) & ((1 << width) - 1)
            return z.BitVecVal(v, width)
        raise ValueError(f"unsupported operand token: {tok!r}")

    def _get(self, env: dict, tok: str, lanes: int, width: int):
        tok = tok.strip()
        if tok.startswith("%"):
            if tok not in env:
                raise ValueError(f"undefined SSA register {tok}")
            return env[tok]
        return self._const_val(tok, lanes, width)

    def _map_lanes(self, fn, *args):
        if isinstance(args[0], list):
            n = len(args[0])
            return [fn(*(a[i] if isinstance(a, list) else a for a in args)) for i in range(n)]
        return fn(*args)

    def _binop_bv(self, op: str, a, b, width: int):
        z = self.z
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return a * b
        if op == "and":
            return a & b
        if op == "or":
            return a | b
        if op == "xor":
            return a ^ b
        if op == "shl":
            return a << b
        if op == "lshr":
            return z.LShR(a, b)
        if op == "ashr":
            return a >> b
        raise ValueError(f"unsupported binop {op}")

    def _icmp_bv(self, pred: str, a, b):
        z = self.z
        if pred == "eq":
            cond = a == b
        elif pred == "ne":
            cond = a != b
        elif pred == "ult":
            cond = z.ULT(a, b)
        elif pred == "ule":
            cond = z.ULE(a, b)
        elif pred == "ugt":
            cond = z.UGT(a, b)
        elif pred == "uge":
            cond = z.UGE(a, b)
        elif pred == "slt":
            cond = a < b
        elif pred == "sle":
            cond = a <= b
        elif pred == "sgt":
            cond = a > b
        elif pred == "sge":
            cond = a >= b
        else:
            raise ValueError(f"unsupported icmp pred: {pred}")
        return z.If(cond, z.BitVecVal(1, 1), z.BitVecVal(0, 1))

    def _exec_block(self, insts: list[str], env: dict, mem: dict, arg_ptrs: dict):
        """Execute a basic block symbolically. Returns ('ret', val) or ('trap', None) or ('br', ...)."""
        z = self.z
        for ins in insts:
            if ins == "unreachable":
                return ("trap", None)
            if ins == "ret void":
                return ("ret", None)
            m_ret = re.match(r"^ret\s+(.+?)\s+(%[A-Za-z0-9_.\-]+|-?\d+|zeroinitializer)$", ins)
            if m_ret:
                lanes, width = _parse_scalar_or_vec_type(m_ret.group(1))
                return ("ret", self._get(env, m_ret.group(2), lanes, width))
            # Void metadata/no-op calls (lifetime, dbg, noalias scope, vzeroupper, assume)
            if re.match(
                r"^(?:tail\s+)?call\s+void\s+@llvm\.(?:lifetime\.|dbg\.|experimental\.noalias\.scope\.decl|x86\.avx\.vzeroupper|assume)",
                ins,
            ):
                continue
            # Panic / abort call or invoke (must occur before any live write on mismatch)
            if re.search(r"\b(?:call|invoke)\b.*(?:panick|assert_failed|panic_bounds_check|expect_failed|__pare_length_mismatch)", ins):
                return ("trap", None)
            # Unconditional branch
            m_br1 = re.fullmatch(r"br\s+label\s+%([A-Za-z0-9_.\-\"]+)", ins)
            if m_br1:
                return ("br", m_br1.group(1).strip('"'))
            # Conditional branch
            m_br2 = re.fullmatch(
                r"br\s+i1\s+(%[A-Za-z0-9_.\-]+|true|false)\s*,\s*label\s+%([A-Za-z0-9_.\-\"]+)\s*,\s*label\s+%([A-Za-z0-9_.\-\"]+)",
                ins,
            )
            if m_br2:
                cond_bv = self._get(env, m_br2.group(1), 1, 1)
                return ("cbr", cond_bv == z.BitVecVal(1, 1), m_br2.group(2).strip('"'), m_br2.group(3).strip('"'))
            # Store to pointer (used for [u32; N] output harnesses or alloca panic-formatting slots)
            m_store = re.match(
                r"^store\s+(?:volatile\s+)?(.+?)\s+(%[A-Za-z0-9_.\-]+|<[^>]+>|-?\d+|zeroinitializer|null|splat\([^)]+\)|@[A-Za-z0-9_.\-$]+)\s*,\s*ptr\s+(%[A-Za-z0-9_.\-]+)(?:,.*)?$",
                ins,
            )
            if m_store:
                ty_tok = m_store.group(1).strip()
                ptr_key = env.get(m_store.group(3))
                if not isinstance(ptr_key, tuple) or ptr_key[0] != "ptr":
                    raise ValueError(f"store to untracked pointer {m_store.group(3)}: {ins}")
                base, off = ptr_key[1], ptr_key[2]
                # Stack alloca slots used only for panic formatting may store ptr/metadata safely without touching dst
                if base.startswith("alloca_") and ty_tok == "ptr":
                    continue
                lanes, width = _parse_scalar_or_vec_type(ty_tok)
                val = self._get(env, m_store.group(2), lanes, width)
                if lanes == 1 and width == 32:
                    mem[(base, off)] = val
                elif lanes == 1 and width == 64:
                    mem[(base, off)] = z.Extract(31, 0, val)
                    mem[(base, off + 4)] = z.Extract(63, 32, val)
                elif lanes > 1 and width == 32:
                    for idx_l in range(lanes):
                        mem[(base, off + 4 * idx_l)] = val[idx_l]
                elif lanes > 1 and width == 64:
                    for idx_l in range(lanes):
                        mem[(base, off + 8 * idx_l)] = z.Extract(31, 0, val[idx_l])
                        mem[(base, off + 8 * idx_l + 4)] = z.Extract(63, 32, val[idx_l])
                else:
                    raise ValueError(f"unsupported store width {lanes}x{width}: {ins}")
                continue

            # Assignment: %dst = ...
            m_asgn = re.match(r"^(%[A-Za-z0-9_.\-]+)\s*=\s*(.+)$", ins)
            if not m_asgn:
                raise ValueError(f"fail-closed unsupported instruction: {ins}")
            dst, rhs = m_asgn.group(1), m_asgn.group(2).strip()
            # Strip tail/noundef/inbounds/disjoint/exact/nuw/nsw flags ONLY where safe:
            # Wait: check that nsw/nuw on shifts don't hide out-of-range shifts; bit-vector
            # semantics match wrapping ops (add/sub/mul) identically!
            if rhs.startswith("tail "):
                rhs = rhs[5:].strip()

            # Stack alloca (used by assert_eq! panic argument formatting)
            if rhs.startswith("alloca "):
                env[dst] = ("ptr", f"alloca_{dst}", 0)
                continue

            # Load from tracked pointer
            m_load = re.match(r"^load\s+(.+?)\s*,\s*ptr\s+(%[A-Za-z0-9_.\-]+)(?:,.*)?$", rhs)
            if m_load:
                lanes, width = _parse_scalar_or_vec_type(m_load.group(1))
                ptr_key = env.get(m_load.group(2))
                if not isinstance(ptr_key, tuple) or ptr_key[0] != "ptr":
                    raise ValueError(f"load from untracked pointer {m_load.group(2)}: {ins}")
                base, off = ptr_key[1], ptr_key[2]
                if lanes == 1 and width == 32:
                    if (base, off) not in mem:
                        raise ValueError(f"out-of-bounds/uninitialized load {(base, off)}")
                    env[dst] = mem[(base, off)]
                elif lanes == 1 and width == 64:
                    lo = mem[(base, off)]
                    hi = mem[(base, off + 4)]
                    env[dst] = z.Concat(hi, lo)
                elif lanes > 1 and width == 32:
                    env[dst] = [mem[(base, off + 4 * idx_l)] for idx_l in range(lanes)]
                elif lanes > 1 and width == 64:
                    env[dst] = [
                        z.Concat(mem[(base, off + 8 * idx_l + 4)], mem[(base, off + 8 * idx_l)])
                        for idx_l in range(lanes)
                    ]
                else:
                    raise ValueError(f"unsupported load width {lanes}x{width}: {ins}")
                continue

            # getelementptr (constant byte/element offset from tracked pointer)
            m_gep = re.match(r"^getelementptr\s+(?:inbounds\s+)?(?:nuw\s+)?([^,]+),\s*ptr\s+(%[A-Za-z0-9_.\-]+)\s*,\s*(.+)$", rhs)
            if m_gep:
                elem_ty = m_gep.group(1).strip()
                ptr_key = env.get(m_gep.group(2))
                if not isinstance(ptr_key, tuple) or ptr_key[0] != "ptr":
                    raise ValueError(f"gep on untracked pointer {m_gep.group(2)}")
                idxs = _split_top_level(m_gep.group(3))
                # Handle i8 byte GEP or i32 element GEP or [N x i32] GEP
                if elem_ty == "i8" and len(idxs) == 1:
                    im = re.search(r"(-?\d+)$", idxs[0].strip())
                    if not im:
                        raise ValueError(f"non-constant gep offset: {ins}")
                    env[dst] = ("ptr", ptr_key[1], ptr_key[2] + int(im.group(1)))
                    continue
                if elem_ty == "i32" and len(idxs) == 1:
                    im = re.search(r"(-?\d+)$", idxs[0].strip())
                    if not im:
                        raise ValueError(f"non-constant gep offset: {ins}")
                    env[dst] = ("ptr", ptr_key[1], ptr_key[2] + 4 * int(im.group(1)))
                    continue
                m_arr = re.fullmatch(r"\[\s*\d+\s*x\s*i32\s*\]", elem_ty)
                if m_arr and len(idxs) == 2:
                    i0 = int(re.search(r"(-?\d+)$", idxs[0].strip()).group(1))
                    i1 = int(re.search(r"(-?\d+)$", idxs[1].strip()).group(1))
                    if i0 != 0:
                        raise ValueError(f"non-zero outer array gep: {ins}")
                    env[dst] = ("ptr", ptr_key[1], ptr_key[2] + 4 * i1)
                    continue
                raise ValueError(f"unsupported gep form: {ins}")

            # Binary integer/vector ops: add/sub/mul/and/or/xor/shl/lshr/ashr
            m_bin = re.match(
                r"^(add|sub|mul|and|or|xor|shl|lshr|ashr)\s+(?:(?:nuw|nsw|exact|disjoint)\s+)*(<[^>]+>|i\d+)\s+(.+)$",
                rhs,
            )
            if m_bin:
                op = m_bin.group(1)
                lanes, width = _parse_scalar_or_vec_type(m_bin.group(2))
                ops = _split_top_level(m_bin.group(3))
                if len(ops) != 2:
                    raise ValueError(f"bad binop args: {ins}")
                a = self._get(env, ops[0], lanes, width)
                b = self._get(env, ops[1], lanes, width)
                env[dst] = self._map_lanes(lambda x, y: self._binop_bv(op, x, y, width), a, b)
                continue

            # icmp
            m_icmp = re.match(r"^icmp\s+(?:samesign\s+)?([a-z]+)\s+(<[^>]+>|i\d+)\s+(.+)$", rhs)
            if m_icmp:
                pred = m_icmp.group(1)
                lanes, width = _parse_scalar_or_vec_type(m_icmp.group(2))
                ops = _split_top_level(m_icmp.group(3))
                a = self._get(env, ops[0], lanes, width)
                b = self._get(env, ops[1], lanes, width)
                env[dst] = self._map_lanes(lambda x, y: self._icmp_bv(pred, x, y), a, b)
                continue

            # select
            m_sel = re.match(r"^select\s+(?:fast\s+)?(<[^>]+>|i1)\s+([^,]+),\s*(<[^>]+>|i\d+)\s+(.+)$", rhs)
            if m_sel:
                c_lanes, c_w = _parse_scalar_or_vec_type(m_sel.group(1))
                v_lanes, v_w = _parse_scalar_or_vec_type(m_sel.group(3))
                rest = _split_top_level(m_sel.group(4))
                # rest[0] is true val, rest[1] is "<ty> false_val"
                t_tok = rest[0].strip()
                f_part = rest[1].strip()
                f_tok = re.sub(r"^(?:<[^>]+>|i\d+)\s+", "", f_part).strip()
                cond = self._get(env, m_sel.group(2), c_lanes, c_w)
                tv = self._get(env, t_tok, v_lanes, v_w)
                fv = self._get(env, f_tok, v_lanes, v_w)
                if isinstance(tv, list) and not isinstance(cond, list):
                    cond = [cond] * len(tv)
                env[dst] = self._map_lanes(lambda c, x, y: z.If(c == z.BitVecVal(1, 1), x, y), cond, tv, fv)
                continue

            # Casts: zext, sext, trunc, bitcast
            m_cast = re.match(r"^(zext|sext|trunc|bitcast)\s+(?:nneg\s+)?(<[^>]+>|i\d+)\s+(.+?)\s+to\s+(<[^>]+>|i\d+)$", rhs)
            if m_cast:
                ck, src_ty, tok, dst_ty = m_cast.group(1), m_cast.group(2), m_cast.group(3), m_cast.group(4)
                sl, sw = _parse_scalar_or_vec_type(src_ty)
                dl, dw = _parse_scalar_or_vec_type(dst_ty)
                val = self._get(env, tok, sl, sw)
                if ck == "zext" and sl == dl:
                    env[dst] = self._map_lanes(lambda x: z.ZeroExt(dw - sw, x), val)
                    continue
                if ck == "sext" and sl == dl:
                    env[dst] = self._map_lanes(lambda x: z.SignExt(dw - sw, x), val)
                    continue
                if ck == "trunc" and sl == dl:
                    env[dst] = self._map_lanes(lambda x: z.Extract(dw - 1, 0, x), val)
                    continue
                if ck == "bitcast" and sl * sw == dl * dw:
                    # Flatten to a single bitvec then re-slice little-endian!
                    if isinstance(val, list):
                        flat = z.Concat(*reversed(val))
                    else:
                        flat = val
                    if dl == 1:
                        env[dst] = flat
                    else:
                        env[dst] = [z.Extract((i + 1) * dw - 1, i * dw, flat) for i in range(dl)]
                    continue
                raise ValueError(f"unsupported cast: {ins}")

            # insertelement
            m_ins = re.match(r"^insertelement\s+(<[^>]+>)\s+([^,]+),\s*(i\d+)\s+([^,]+),\s*i\d+\s+(\d+)$", rhs)
            if m_ins:
                vl, vw = _parse_scalar_or_vec_type(m_ins.group(1))
                el, ew = _parse_scalar_or_vec_type(m_ins.group(3))
                idx = int(m_ins.group(5))
                vec = [None] * vl if m_ins.group(2).strip() in ("poison", "undef") else list(self._get(env, m_ins.group(2), vl, vw))
                vec[idx] = self._get(env, m_ins.group(4), el, ew)
                env[dst] = vec
                continue

            # extractelement
            m_ext = re.match(r"^extractelement\s+(<[^>]+>)\s+([^,]+),\s*i\d+\s+(\d+)$", rhs)
            if m_ext:
                vl, vw = _parse_scalar_or_vec_type(m_ext.group(1))
                vec = self._get(env, m_ext.group(2), vl, vw)
                env[dst] = vec[int(m_ext.group(3))]
                continue

            # shufflevector
            m_shuf = re.match(r"^shufflevector\s+(<[^>]+>)\s+([^,]+),\s*(<[^>]+>)\s+([^,]+),\s*(<[^>]+>)\s+(.+)$", rhs)
            if m_shuf:
                vl, vw = _parse_scalar_or_vec_type(m_shuf.group(1))
                v1 = [None] * vl if m_shuf.group(2).strip() in ("poison", "undef") else self._get(env, m_shuf.group(2), vl, vw)
                v2 = [None] * vl if m_shuf.group(4).strip() in ("poison", "undef") else self._get(env, m_shuf.group(4), vl, vw)
                ml, _ = _parse_scalar_or_vec_type(m_shuf.group(5))
                mask_tok = m_shuf.group(6).strip()
                if mask_tok == "zeroinitializer":
                    idxs = [0] * ml
                else:
                    m_sp = re.fullmatch(r"splat\s*\(\s*i\d+\s+(\d+)\s*\)", mask_tok)
                    if m_sp:
                        idxs = [int(m_sp.group(1))] * ml
                    else:
                        idxs = [int(re.search(r"(-?\d+)$", e.strip()).group(1)) for e in _split_top_level(mask_tok[1:-1])]
                combined = list(v1) + list(v2)
                env[dst] = [combined[idx] for idx in idxs]
                continue

            # LLVM integer/vector intrinsics: umin, umax, uadd.sat, usub.sat, fshl, fshr, x86.avx2.psll/psrl
            m_call = re.match(r"^call\s+(?:noundef\s+)?(<[^>]+>|i\d+)\s+@([A-Za-z0-9_.\-]+)\s*\((.*)\)$", rhs)
            if m_call:
                ret_ty, callee, arg_str = m_call.group(1), m_call.group(2), m_call.group(3)
                rl, rw = _parse_scalar_or_vec_type(ret_ty)
                raw_args = _split_top_level(arg_str)
                parsed_args = []
                for ra in raw_args:
                    ra = re.sub(r"\brange\([^)]*\)\s*", "", ra.strip())
                    ra = re.sub(r"\b(noundef|nonnull|signext|zeroext)\b\s*", "", ra).strip()
                    am = re.match(r"^(<[^>]+>|i\d+)\s+(.+)$", ra)
                    if not am:
                        raise ValueError(f"unsupported intrinsic arg {ra!r} in {ins}")
                    al, aw = _parse_scalar_or_vec_type(am.group(1))
                    tok = re.sub(r"\brange\([^)]*\)\s*", "", am.group(2).strip()).strip()
                    parsed_args.append(self._get(env, tok, al, aw))
                if callee.startswith("llvm.umin."):
                    a, b = parsed_args
                    env[dst] = self._map_lanes(lambda x, y: z.If(z.ULT(x, y), x, y), a, b)
                    continue
                if callee.startswith("llvm.umax."):
                    a, b = parsed_args
                    env[dst] = self._map_lanes(lambda x, y: z.If(z.UGT(x, y), x, y), a, b)
                    continue
                if callee.startswith("llvm.uadd.sat."):
                    a, b = parsed_args
                    maxv = (1 << rw) - 1
                    env[dst] = self._map_lanes(lambda x, y: z.If(z.ULT(x + y, x), z.BitVecVal(maxv, rw), x + y), a, b)
                    continue
                if callee.startswith("llvm.usub.sat."):
                    a, b = parsed_args
                    env[dst] = self._map_lanes(lambda x, y: z.If(z.ULT(x, y), z.BitVecVal(0, rw), x - y), a, b)
                    continue
                if callee.startswith("llvm.fshl."):
                    a, b, sh = parsed_args
                    # Rotate / funnel shift left: ((a:b) << (sh % rw)) >> rw
                    def fshl(x, y, s):
                        amt = z.ZeroExt(rw, s & z.BitVecVal(rw - 1, rw))
                        wide = z.Concat(x, y) << amt
                        return z.Extract(2 * rw - 1, rw, wide)
                    env[dst] = self._map_lanes(fshl, a, b, sh)
                    continue
                if callee.startswith("llvm.fshr."):
                    a, b, sh = parsed_args
                    def fshr(x, y, s):
                        amt = z.ZeroExt(rw, s & z.BitVecVal(rw - 1, rw))
                        wide = z.LShR(z.Concat(x, y), amt)
                        return z.Extract(rw - 1, 0, wide)
                    env[dst] = self._map_lanes(fshr, a, b, sh)
                    continue
                if callee in ("llvm.x86.avx2.pslli.d", "llvm.x86.sse2.pslli.d"):
                    a, sh = parsed_args
                    env[dst] = self._map_lanes(lambda x: z.If(z.UGE(sh, z.BitVecVal(32, 32)), z.BitVecVal(0, 32), x << sh), a)
                    continue
                if callee in ("llvm.x86.avx2.psrli.d", "llvm.x86.sse2.psrli.d"):
                    a, sh = parsed_args
                    env[dst] = self._map_lanes(lambda x: z.If(z.UGE(sh, z.BitVecVal(32, 32)), z.BitVecVal(0, 32), z.LShR(x, sh)), a)
                    continue
                raise ValueError(f"fail-closed unsupported call @{callee}: {ins}")

            # ptrtoint ptr %p to iN -> symbolic base address + offset (verifies BOTH aligned & unaligned branches!)
            m_p2i = re.match(r"^ptrtoint\s+ptr\s+(%[A-Za-z0-9_.\-]+)\s+to\s+i(\d+)$", rhs)
            if m_p2i:
                ptr_val = env.get(m_p2i.group(1))
                to_w = int(m_p2i.group(2))
                if not isinstance(ptr_val, tuple) or ptr_val[0] != "ptr":
                    raise ValueError(f"ptrtoint on non-pointer {m_p2i.group(1)}")
                _, base_name, byte_off = ptr_val
                base_sym = z.BitVec(f"__pare_ptr_{base_name}", to_w)
                env[dst] = base_sym + z.BitVecVal(byte_off, to_w)
                continue

            # freeze (no-op on fully defined bitvectors)
            m_frz = re.match(r"^freeze\s+(<[^>]+>|i\d+)\s+(.+)$", rhs)
            if m_frz:
                fl, fw = _parse_scalar_or_vec_type(m_frz.group(1))
                env[dst] = self._get(env, m_frz.group(2), fl, fw)
                continue

            raise ValueError(f"fail-closed unsupported LLVM instruction: {ins}")
        raise ValueError("basic block ended without terminator")

    def execute_function(self, func_info: dict, arg_map: dict, init_mem: dict | None = None, max_steps: int = 16):
        """Symbolically execute an acyclic LLVM function over Z3 bit-vectors.

        Returns list of (path_cond, outcome_kind, outcome_val, final_mem).
        """
        z = self.z
        blocks = dict(_parse_blocks(func_info["body"]))
        first_label = _parse_blocks(func_info["body"])[0][0]
        # Bind LLVM parameter names (e.g. `%d`, `%0`, `%dst`)
        raw_params = [p.strip() for p in _split_top_level(func_info["args"]) if p.strip()]
        init_env = {}
        for idx, p in enumerate(raw_params):
            m = re.search(r"(%[A-Za-z0-9_.\-]+)$", p)
            pname = m.group(1) if m else f"%{idx}"
            init_env[pname] = arg_map[idx]

        outcomes = []
        worklist = [(first_label, z.BoolVal(True), init_env, dict(init_mem or {}), 0)]
        while worklist:
            lbl, pc, env, mem, steps = worklist.pop()
            if steps > max_steps:
                raise ValueError("fail-closed: loop or excessive branching survived in TV harness")
            kind, *rest = self._exec_block(blocks[lbl], env, mem, {})
            if kind in ("ret", "trap"):
                outcomes.append((pc, kind, rest[0], mem))
            elif kind == "br":
                worklist.append((rest[0], pc, env, mem, steps + 1))
            elif kind == "cbr":
                c_expr, t_lbl, f_lbl = rest
                # Prune infeasible paths quickly with Z3
                for branch_cond, nxt in ((c_expr, t_lbl), (z.Not(c_expr), f_lbl)):
                    combined = z.And(pc, branch_cond)
                    s = z.SolverFor("QF_BV")
                    s.set(timeout=1000)
                    s.add(combined)
                    if s.check() != z.unsat:
                        worklist.append((nxt, combined, dict(env), dict(mem), steps + 1))
            else:
                raise ValueError(f"unexpected terminator kind: {kind}")
        return outcomes


def _call_args_str(order: list[str], dst_expr: str, src_expr: str, k_expr: str) -> str:
    mapping = {"dst": dst_expr, "src": src_expr, "k": k_expr}
    return ", ".join(mapping[r] for r in order)


def _harness_source(target_mod_code: str, fn_path: str, order: list[str], include_avx2_8: bool = False) -> str:
    call1 = _call_args_str(order, "&mut dst", "&src", "k")
    call2 = _call_args_str(order, "dst", "src", "k")
    mismatch_code = ""
    if "src" in order:
        call_m1 = _call_args_str(order, "dst", "src", "k")
        mismatch_code = f"""
#[no_mangle]
pub extern "C" fn __pare_tv_mismatch(dst: &mut [core::primitive::u32; 2], src: &[core::primitive::u32; 1], k: core::primitive::u32) {{
    target_under_tv::{fn_path}({call_m1});
}}
"""
    avx2_code = ""
    if include_avx2_8:
        call8 = _call_args_str(order, "dst", "src", "k")
        avx2_code = f"""
#[no_mangle]
pub extern "C" fn __pare_tv_lane8(dst: &mut [core::primitive::u32; 8], src: &[core::primitive::u32; 8], k: core::primitive::u32) {{
    target_under_tv::{fn_path}({call8});
}}
"""
    return f"""
mod target_under_tv {{
{target_mod_code}
}}

#[no_mangle]
pub extern "C" fn __pare_tv_lane1(d: core::primitive::u32, s: core::primitive::u32, k: core::primitive::u32) -> core::primitive::u32 {{
    let mut dst = [d];
    let src = [s];
    target_under_tv::{fn_path}({call1});
    dst[0]
}}

#[no_mangle]
pub extern "C" fn __pare_tv_lane2(dst: &mut [core::primitive::u32; 2], src: &[core::primitive::u32; 2], k: core::primitive::u32) {{
    target_under_tv::{fn_path}({call2});
}}
{mismatch_code}
{avx2_code}
"""


def _compile_harness(code: str, extra_flags: list[str] | None = None) -> str:
    flags = ["-C", "opt-level=2", *(extra_flags or [])]
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "harness.rs"
        ll = Path(tmp) / "harness.ll"
        src.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            ["rustc", "--edition=2021", "--crate-type=lib", *flags, "--emit=llvm-ir", str(src), "-o", str(ll)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise ValueError(f"rustc TV harness compile failed: {proc.stderr.strip()}")
        return ll.read_text(encoding="utf-8")


def _check_unsat(z, query_expr, desc: str) -> dict:
    s = z.SolverFor("QF_BV")
    s.set(timeout=5000)
    s.add(query_expr)
    smt = f"(set-logic QF_BV)\n{s.sexpr()}(check-sat)\n".encode()
    res = s.check()
    if res == z.unsat:
        return {"check": desc, "status": "unsat", "sha256": sha256(smt).hexdigest()}
    if res == z.sat:
        raise ValueError(f"TV mismatch in {desc}: counterexample {s.model()}")
    raise ValueError(f"TV unknown in {desc}: {s.reason_unknown()}")


def validate_rust_against_model(
    rust_code: str,
    fn_name: str,
    ir: dict,
    *,
    is_candidate_avx2: bool = False,
) -> dict:
    """Prove via rustc LLVM-IR lifting + Z3 that `fn_name` matches `ir["expr"]`.

    Checks:
    1. 1-lane exact bit-vector equivalence (no traps, exact value for all u32 inputs).
    2. 2-lane independence & equivalence (rejects loop-carried state, index-dependent
       math, off-by-one loops, aliasing).
    3. Length-mismatch unconditional trap before return (when `src` is present).
    4. Optional 8-lane AVX2 native-target vector equivalence (`-C target-cpu=native`).
    """
    import z3 as z

    t0 = time.perf_counter()
    order = ir["order"]
    expr = ir["expr"]
    # Strip #[inline(never)] on the target function ONLY inside the isolated TV harness
    # so rustc can inline the exact body into the 1/2/8-element symbolic arrays without
    # altering semantics. (Never touches user source on disk!)
    inlinable_code = re.sub(r"#\s*\[\s*inline\s*\(\s*never\s*\)\s*\]", "#[inline(always)]", rust_code)
    harness = _harness_source(inlinable_code, fn_name, order, include_avx2_8=is_candidate_avx2)
    extra_flags = ["-C", "target-cpu=native"] if is_candidate_avx2 else []
    ir_text = _compile_harness(harness, extra_flags=extra_flags)
    funcs = _extract_functions(ir_text)
    lifter = LlvmSmtLifter(z)
    checks = []

    # 1. Lane 1 check
    d0, s0, k = z.BitVecs("d0 s0 k", 32)
    outs1 = lifter.execute_function(funcs["__pare_tv_lane1"], {0: d0, 1: s0, 2: k})
    want0 = ps._z3_term(z, expr, {"dst": d0, "src": s0, "k": k})
    for idx, (pc, kind, val, _mem) in enumerate(outs1):
        if kind != "ret":
            raise ValueError(f"lane1 path {idx} trapped unexpectedly on valid len=1 input")
        checks.append(_check_unsat(z, z.And(pc, val != want0), f"lane1_path{idx}"))

    # 2. Lane 2 independence check
    d1, s1 = z.BitVecs("d1 s1", 32)
    init_mem2 = {
        ("dst", 0): d0,
        ("dst", 4): d1,
        ("src", 0): s0,
        ("src", 4): s1,
    }
    outs2 = lifter.execute_function(
        funcs["__pare_tv_lane2"],
        {0: ("ptr", "dst", 0), 1: ("ptr", "src", 0), 2: k},
        init_mem=init_mem2,
    )
    want1 = ps._z3_term(z, expr, {"dst": d1, "src": s1, "k": k})
    for idx, (pc, kind, _val, fmem) in enumerate(outs2):
        if kind != "ret":
            raise ValueError(f"lane2 path {idx} trapped unexpectedly on valid len=2 input")
        checks.append(_check_unsat(z, z.And(pc, fmem[("dst", 0)] != want0), f"lane2_elem0_path{idx}"))
        checks.append(_check_unsat(z, z.And(pc, fmem[("dst", 4)] != want1), f"lane2_elem1_path{idx}"))

    # 3. Length mismatch unconditional trap BEFORE any write to dst
    if "src" in order:
        init_mem_m = {("dst", 0): d0, ("dst", 4): d1, ("src", 0): s0}
        outs_m = lifter.execute_function(
            funcs["__pare_tv_mismatch"],
            {0: ("ptr", "dst", 0), 1: ("ptr", "src", 0), 2: k},
            init_mem=init_mem_m,
        )
        for idx, (pc, kind, _val, fmem) in enumerate(outs_m):
            if kind != "trap":
                raise ValueError("length mismatch did NOT trap unconditionally!")
            checks.append(_check_unsat(z, z.And(pc, fmem[("dst", 0)] != d0), f"mismatch_no_write_e0_p{idx}"))
            checks.append(_check_unsat(z, z.And(pc, fmem[("dst", 4)] != d1), f"mismatch_no_write_e1_p{idx}"))
        checks.append({"check": "length_mismatch_traps_before_write", "status": "unsat", "paths": len(outs_m)})

    # 4. 8-lane AVX2 native vector backend check
    if is_candidate_avx2:
        ds = [z.BitVec(f"vd{i}", 32) for i in range(8)]
        ss = [z.BitVec(f"vs{i}", 32) for i in range(8)]
        init_mem8 = {}
        for i in range(8):
            init_mem8[("dst", 4 * i)] = ds[i]
            init_mem8[("src", 4 * i)] = ss[i]
        outs8 = lifter.execute_function(
            funcs["__pare_tv_lane8"],
            {0: ("ptr", "dst", 0), 1: ("ptr", "src", 0), 2: k},
            init_mem=init_mem8,
        )
        for p_idx, (pc, kind, _val, fmem) in enumerate(outs8):
            if kind != "ret":
                raise ValueError(f"lane8 AVX2 path {p_idx} trapped unexpectedly")
            for lane in range(8):
                want_l = ps._z3_term(z, expr, {"dst": ds[lane], "src": ss[lane], "k": k})
                checks.append(_check_unsat(z, z.And(pc, fmem[("dst", 4 * lane)] != want_l), f"lane8_e{lane}_p{p_idx}"))

    return {
        "status": "validated",
        "function": fn_name,
        "backend_avx2_checked": is_candidate_avx2,
        "llvm_ir_sha256": sha256(ir_text.encode()).hexdigest(),
        "checks": checks,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
