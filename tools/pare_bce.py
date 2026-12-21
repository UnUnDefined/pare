#!/usr/bin/env python3
"""Prove unreachable Rust panic edges in LLVM 23 IR.

Only the final modular QF_BV counterexample query can authorize a rewrite.
Loop guards are evaluated on the unique entry edge. As with any speculative
LLVM test, the consumer must freeze potentially poison SSA inputs individually
before combining comparisons (freezing just the final conjunction is unsafe).
"""
from __future__ import annotations

import argparse
import ctypes as ct
from dataclasses import dataclass
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import z3 as z

if __package__:
    from .pare_tv import bv, llvm, solver
else:
    from pare_tv import bv, llvm, solver

Reject, require = llvm.Reject, llvm.require
TYPES = ("i8", "i16", "i32", "i64")
PANICS = ("panic_bounds_check", "slice_end_index_len_fail", "slice_start_index_len_fail",
          "slice_index_order_fail", "panic_const_div_by_zero", "panic_const_rem_by_zero",
          "panic_const_div_overflow", "panic_const_rem_overflow")
INVERSE = dict(zip(llvm.PRED, "ne eq ule ult uge ugt sle slt sge sgt".split()))
SWAP = dict(zip(llvm.PRED, "eq ne ult ule ugt uge slt sle sgt sge".split()))
# LLVMOpcode names not needed by the existing loop validator.
SDIV, SREM, UNREACHABLE, FREEZE = "opcode_15", "opcode_18", "opcode_7", "opcode_68"
PURE = (bv.PURE - {"call"}) | {"udiv", "urem", SDIV, SREM, FREEZE}
ERRORS = (Reject, ValueError, TypeError, AttributeError, IndexError, KeyError,
          RecursionError, OverflowError, z.Z3Exception)


@cache
def api():
    """Extra read-only C bindings. Keep the shared validator unchanged."""
    # This checkout can have the pinned rustup toolchain installed without
    # a default. Limit the fallback to shared library discovery.
    pin = "nightly-2026-08-15"
    root = Path(os.getenv("RUSTUP_HOME", Path.home() / ".rustup"))
    fallback = ("RUSTUP_TOOLCHAIN" not in os.environ
                and (root / "toolchains" / (pin + "-x86_64-unknown-linux-gnu")).is_dir())
    if fallback:
        os.environ["RUSTUP_TOOLCHAIN"] = pin
    try:
        a = llvm.library()
    finally:
        if fallback:
            del os.environ["RUSTUP_TOOLCHAIN"]
    p, u, size = llvm.P, llvm.U, ct.c_uint64

    def bind(names, result, *args):
        for name in names.split():
            f = getattr(a, "LLVM" + name)
            f.restype, f.argtypes = result, args
            setattr(a, name, f)

    bind("GetFirstFunction GetNextFunction GetFirstUse GetNextUse GetUser "
         "GetInstructionParent GetBasicBlockParent IsACallInst IsAInvokeInst "
         "IsAConstantExpr IsAInlineAsm GetComdat GetElementType "
         "GetModuleDataLayout", p, p)
    bind("GetConstOpcode GetTypeKind CountStructElementTypes TypeIsSized "
         "IsThreadLocal GetDLLStorageClass", u, p)
    bind("GetArrayLength2", size, p)
    bind("StructGetTypeAtIndex", p, p, u)
    bind("ABISizeOfType", size, p, p)
    bind("OffsetOfElement", size, p, p, u)
    bind("GetCallSiteEnumAttribute", p, p, u, u)
    return a


def users(ref):
    a = api()
    for use in llvm.walk(a.GetFirstUse(ref), a.GetNextUse):
        yield a.GetUser(use)


def panic_callers(mod):
    """Walk actual uses, including invokes, without scanning unrelated bodies."""
    a = api()
    callers = set()
    for callee in llvm.walk(a.GetFirstFunction(mod), a.GetNextFunction):
        name = llvm.name(callee)
        if any(k in name for k in PANICS):
            for user in users(callee):
                if ((a.IsACallInst(user) or a.IsAInvokeInst(user))
                        and a.GetCalledValue(user) == callee):
                    callers.add(llvm.name(a.GetBasicBlockParent(a.GetInstructionParent(user))))
    return sorted(callers)


def intrinsic(v):
    if v.op == "call":
        try:
            return v.intrinsic
        except Reject:
            # LLVM 23 requires i1 true for bundled assumes. Allow them in
            # a panic prefix without inferring anything from the bundles.
            a = api()
            target = a.GetCalledValue(v.ref)
            if a.IsAFunction(target) and a.GetIntrinsicID(target) and llvm.name(target) == "llvm.assume":
                return "llvm.assume"
    return ""


def panic_blocks(fn):
    a = api()
    targets = {}
    for b, body in fn.blocks.items():
        for i, v in enumerate(body):
            if v.op != "call" and not a.IsAInvokeInst(v.ref):
                continue
            callee = a.GetCalledValue(v.ref)
            if not a.IsAFunction(callee):
                continue
            name = llvm.name(callee)
            kind = next((k for k in PANICS if k in name), None)
            if not kind:
                continue
            # An invoke always has successors. Even a normal edge to a
            # separate unreachable block doesn't satisfy this contract.
            clean = (v.op == "call" and i == len(body) - 2 and body[-1].op == UNREACHABLE
                     and not a.GetNumOperandBundles(v.ref)
                     and all(x.op in PURE or x.op == "phi" or intrinsic(x) == "llvm.assume"
                             or intrinsic(x).startswith(("llvm.lifetime.", "llvm.dbg."))
                             for x in body[:i]))
            targets[b] = kind if clean else None
            break
    return targets


def signed(v):
    w = bv.width(v.ty)
    require(v.num is not None, "nonconstant_index")
    return v.num - (1 << w) if v.num >> (w - 1) else v.num


class Layout:
    """Resolve bytes individually, never filling padding or relocation slots."""
    INTEGER, STRUCT, ARRAY, POINTER = 8, 10, 11, 12

    def __init__(self, mod, raw):
        # LLVM 23 blockaddress constants need not appear in a block's use
        # list. Conservatively disable cloning for such modules and bitcode.
        self.address_taken = b"blockaddress" in raw or raw.startswith((b"BC", b"\xde\xc0\x17\x0b"))
        self.dl = api().GetModuleDataLayout(mod)
        self.sizes = {}

    def size(self, ty):
        if ty not in self.sizes:
            a = api()
            kind = a.GetTypeKind(ty)
            require(a.TypeIsSized(ty), "unsized")
            if kind == self.STRUCT:
                require(a.CountStructElementTypes(ty) <= 1024, "large_struct")
                for i in range(a.CountStructElementTypes(ty)):
                    self.size(a.StructGetTypeAtIndex(ty, i))
            elif kind == self.ARRAY:
                self.size(a.GetElementType(ty))
            else:
                require(kind in (self.INTEGER, self.POINTER), "unsupported_layout")
            self.sizes[ty] = a.ABISizeOfType(self.dl, ty)
        return self.sizes[ty]

    def address(self, v):
        a = api()
        off = 0
        while v.ty == "ptr" and (v.op == "gep" or
                a.IsAConstantExpr(v.ref) and a.GetConstOpcode(v.ref) == 29):
            ty = a.GetGEPSourceElementType(v.ref)
            base, *indices = v.args
            self.size(ty)
            for i, idx in enumerate(indices):
                if i == 0:
                    off += signed(idx) * self.size(ty)
                elif a.GetTypeKind(ty) == self.STRUCT:
                    require(idx.num is not None and idx.num < a.CountStructElementTypes(ty),
                            "struct_index")
                    off += a.OffsetOfElement(self.dl, ty, idx.num)
                    ty = a.StructGetTypeAtIndex(ty, idx.num)
                else:
                    require(a.GetTypeKind(ty) == self.ARRAY, "gep_type")
                    ty = a.GetElementType(ty)
                    off += signed(idx) * self.size(ty)
                require(-(1 << 63) <= off < 1 << 63, "offset_range")
            v = base
        g = v.ref
        require(v.ty == "ptr" and a.IsAGlobalVariable(g) and a.IsGlobalConstant(g)
                and a.GetLinkage(g) in (0, 8, 9) and not a.IsExternallyInitialized(g)
                and not a.IsThreadLocal(g) and not a.GetComdat(g)
                and not a.GetDLLStorageClass(g) and a.GetInitializer(g), "mutable_or_external")
        return v.fn.value(a.GetInitializer(g)), off

    def byte(self, v, off):
        a = api()
        ty = a.TypeOf(v.ref)
        require(0 <= off < self.size(ty), "out_of_range")
        if v.ty in TYPES:
            require(v.num is not None and off < bv.width(v.ty) // 8, "unknown_byte")
            return (v.num >> (8 * off)) & 255
        if a.GetTypeKind(ty) == self.ARRAY:
            stride = self.size(a.GetElementType(ty))
            require(stride > 0, "empty_array")
            idx, off = divmod(off, stride)
            require(idx < min(a.GetArrayLength2(ty), 1 << 32), "array_index")
        else:
            require(a.GetTypeKind(ty) == self.STRUCT, "relocation")
            for idx in range(a.CountStructElementTypes(ty)):
                start = a.OffsetOfElement(self.dl, ty, idx)
                if start <= off < start + self.size(a.StructGetTypeAtIndex(ty, idx)):
                    off -= start
                    break
            else:
                raise Reject("padding")
        field = a.GetAggregateElement(v.ref, idx)
        require(field, "opaque_initializer")
        return self.byte(v.fn.value(field), off)

    def load(self, v):
        v.memory_check()
        require(v.ty in TYPES, "load_width")
        init, off = self.address(v.args[0])
        w = bv.width(v.ty)
        return bv.bv(sum(self.byte(init, off + i) << (8 * i) for i in range(w // 8)), w)


class CFG:
    """Immediate dominators in reverse postorder, then exact edge dominators."""
    def __init__(self, fn):
        self.fn = fn
        seen, post, stack = set(), [], [(fn.entry, False)]
        while stack:
            b, done = stack.pop()
            if done:
                post.append(b)
            elif b not in seen:
                seen.add(b)
                stack.append((b, True))
                stack.extend((s, False) for s in fn.succ[b])
        order = post[::-1]
        rank = {b: i for i, b in enumerate(order)}
        parent = {fn.entry: fn.entry}
        changed = True
        while changed:
            changed = False
            for b in order[1:]:
                p, *others = (u for u in fn.pred[b] if u in parent)
                for q in others:
                    while q != p:
                        if rank[p] > rank[q]:
                            p = parent[p]
                        else:
                            q = parent[q]
                if parent.get(b) != p:
                    parent[b] = p
                    changed = True
        self.dom = {fn.entry: {fn.entry}}
        for b in order[1:]:
            self.dom[b] = self.dom[parent[b]] | {b}
        # (u,v) dominates b iff v dominates b and u is v's sole reachable
        # predecessor on first entry. Parallel switch edges form ONE disjunction.
        self.entry_edge = {}
        for v in order[1:]:
            incoming = {u for u in fn.pred[v] if u in seen and v not in self.dom[u]}
            if len(incoming) == 1:
                self.entry_edge[v] = next(iter(incoming))
        self.assumes = {b: [v.args[0] for v in fn.blocks[b] if intrinsic(v) == "llvm.assume"]
                        for b in order}

    def available(self, v, pre):
        return (v.num is not None or v.op == "param" or
                v.bb in self.dom[pre] and not api().IsAInvokeInst(v.ref)
                and v is not self.fn.blocks[v.bb][-1])

    def loops(self):
        loops = []
        for h in self.entry_edge:
            pre = self.entry_edge[h]
            latches = sorted({p for p in self.fn.pred[h] if h in self.dom.get(p, ())})
            if (not latches or self.fn.succ[pre].count(h) != 1
                    or self.fn.blocks[pre][-1].op != "br"):
                continue
            body, stack = {h}, latches.copy()
            while stack:
                b = stack.pop()
                if b not in body:
                    body.add(b)
                    stack.extend(self.fn.pred[b])
            if (any(h not in self.dom.get(b, ()) for b in body)
                    or set(self.fn.pred[h]) != {pre, *latches}):
                continue
            # One symbolic transition spans a DAG. Skip outer/nested or
            # irreducible cycles instead of merging separate iterations.
            order, rest = [h], body - {h}
            while rest:
                ready = sorted(b for b in rest if not rest.intersection(self.fn.pred[b]))
                if not ready:
                    break
                order.extend(ready)
                rest.difference_update(ready)
            if not rest:
                loops.append(Loop(h, pre, order, latches))
        return sorted(loops, key=lambda loop: len(loop.blocks))


@dataclass
class Loop:
    header: str
    pre: str
    blocks: list[str]
    latches: list[str]


class Model:
    """SSA values at one arbitrary visit. PHIs cut all recurrences.

    A distinct opaque leaf per instruction permits every possible load/call
    result. Nothing carries between iterations except the proven invariant.
    Partial operators return an unconstrained value outside their domains.
    """
    def __init__(self, cfg, layout, timeout):
        self.cfg, self.fn, self.layout, self.timeout = cfg, cfg.fn, layout, timeout
        self.values, self.paths, self.defs = {}, {}, []
        self.folded = set()
        self.opaque = set()
        self.count = 0

    def fresh(self, w):
        self.count += 1
        return z.BitVec(f"v{self.count}", w)

    def quotient(self, x, y):
        # The shared Bitwuzla translator has UREM but no UDIV. Specify the
        # unique unsigned quotient by widened inequalities (no product wrap).
        w = x.size()
        if z.is_bv_value(y) and (d := y.as_long()) and not d & (d - 1):
            return z.LShR(x, d.bit_length() - 1)
        q = self.fresh(w)
        a, b = z.ZeroExt(w, x), z.ZeroExt(w, y)
        p = z.ZeroExt(w, q) * b
        self.defs.append(z.Or(y == 0, z.And(z.ULE(p, a), z.ULT(a, p + b))))
        return q

    def division(self, op, x, y):
        w = x.size()
        valid = y != 0
        if x.eq(y) and op in ("udiv", "urem"):
            return z.If(valid, bv.bv(int(op == "udiv"), w), self.fresh(w))
        if op in (SDIV, SREM):
            valid = z.And(valid, z.Or(x != 1 << (w-1), y != -1))
            a, b = z.If(x < 0, -x, x), z.If(y < 0, -y, y)
            if op == SDIV:
                q = self.quotient(a, b)
                result = z.If((x < 0) != (y < 0), -q, q)
            else:
                r = z.URem(a, b)
                result = z.If(x < 0, -r, r)
        else:
            result = self.quotient(x, y) if op == "udiv" else z.URem(x, y)
        return z.If(valid, result, self.fresh(w))

    def get(self, v):
        if v not in self.values:
            w = bv.width(v.ty)
            if v.num is not None:
                value = bv.bv(v.num, w)
            else:
                require(v.local, "undef_or_poison")
                value = self.fresh(w) if v in self.opaque else self.lift(v, w)
            self.values[v] = value
        return self.values[v]

    def extract(self, agg, index, w):
        if agg.op == "call":
            m = re.fullmatch(r"llvm\.([us](?:add|sub)\.with\.overflow)\.i(8|16|32|64)", intrinsic(agg))
            if m:
                return bv.intrinsic(m[1], [self.get(x) for x in agg.args[:2]])[index]
        elif agg.op == "insertvalue":
            if agg.index == index:
                return self.get(agg.args[1])
            return self.extract(agg.args[0], index, w)
        elif agg.op == "constant":
            item = api().GetAggregateElement(agg.ref, index)
            if item:
                return self.get(self.fn.value(item))
        return self.fresh(w)

    def lift(self, v, w):
        op = v.op
        if op == "load":
            try:
                result = self.layout.load(v)
                self.folded.add(v)
                return result
            except Reject:
                return self.fresh(w)
        if op in ("udiv", "urem", SDIV, SREM):
            return self.division(op, *map(self.get, v.args))
        if op == "extractvalue":
            return self.extract(v.args[0], v.index, w)
        if op == "call":
            key = intrinsic(v)
            if bv.INTRINSIC.fullmatch(key):
                return bv.lift(v, self.get, None)
            m = re.fullmatch(r"llvm\.(cttz|ctlz|uadd\.sat|usub\.sat)\.i(8|16|32|64)", key)
            if m:
                x, y = map(self.get, v.args[:2])
                if m[1] == "uadd.sat":
                    return z.If(z.ULT(x + y, x), bv.bv(-1, w), x + y)
                if m[1] == "usub.sat":
                    return z.If(z.ULT(x, y), bv.bv(0, w), x - y)
                result = bv.bv(w, w)
                for i in reversed(range(w)):
                    j = i if m[1] == "cttz" else w - 1 - i
                    result = z.If(z.Extract(j, j, x) == 1, bv.bv(i, w), result)
                return z.If(z.Or(y == 0, x != 0), result, self.fresh(w))
        if op in bv.BINARY or op in ("trunc", "sext", "zext", "select") or (
                op == "icmp" and v.args[0].ty.startswith("i")):
            guards = []
            val = bv.lift(v, self.get, lambda cond, why: guards.append(cond))
            return z.If(z.And(*guards), val, self.fresh(w)) if guards else val
        # Includes freeze. Reusing the unfrozen expression could constrain
        # an arbitrary choice made when its operand was poison.
        return self.fresh(w)

    def edge(self, b, dst):
        term, succ = self.fn.blocks[b][-1], self.fn.succ[b]
        require(dst in succ, "invalid_edge")
        if term.op == "br" and len(set(succ)) == 2:
            return self.get(term.args[0]) == int(succ[0] == dst)
        if term.op == "switch":
            x = self.get(term.args[0])
            cases = [x == self.get(k) for k in term.cases]
            tests = [z.Not(z.Or(*cases)), *cases]
            return z.Or(*[t for v, t in zip(succ, tests) if v == dst])
        return z.BoolVal(True)

    def facts(self, b):
        if b not in self.paths:
            facts = []
            for d in sorted(self.cfg.dom[b]):
                u = self.cfg.entry_edge.get(d)
                if u is not None:
                    try:
                        facts.append(self.edge(u, d))
                    except Reject:
                        pass  # dropping a premise only weakens the query
                for cond in self.cfg.assumes[d]:
                    try:
                        facts.append(self.get(cond) == 1)
                    except Reject:
                        pass
            self.paths[b] = z.And(*facts)
        return self.paths[b]

    def prove(self, bad):
        require(self.timeout > 0, "solver_budget")
        query = z.And(*self.defs, bad) if self.defs else bad
        used, ms = solver.solve(solver.mode(), query, [], self.timeout)
        # The validator's cache key contains process-local AST numbers.
        # Hash a reproducible assertion with its sort declarations instead.
        smt = z.SolverFor("QF_BV")
        smt.add(query)
        return dict(status="proved_unsat", solver=used, z3_ms=round(ms, 3),
                    formula_sha256=hashlib.sha256(smt.sexpr().encode()).hexdigest())

    def direct(self, check):
        b = check["block"]
        bad = self.edge(b, check["drop_block"])
        proof = self.prove(z.And(self.facts(b), bad))
        reason = "dom_guard"
        todo, seen = [self.fn.blocks[b][-1].args[0]], set()
        while todo:
            v = todo.pop()
            if v in seen:
                continue
            seen.add(v)
            if v in self.folded:
                reason = "const_global"
                break
            if v.op in ("and", "lshr", "urem", "zext", "trunc") and v.ty != "i1":
                reason = "bitmask"
            if v.op in PURE:
                todo.extend(x for x in v.args if x.local)
        return dict(kind="eliminate", function=self.fn.symbol, **check,
                    check_reason=reason, proof=proof)


def comparison(fn, block, take):
    term = fn.blocks[block][-1]
    require(term.op == "br" and len(set(fn.succ[block])) == 2, "non_branch")
    cond = term.args[0]
    require(cond.op == "icmp" and cond.args[0].ty in TYPES, "non_integer_comparison")
    pred = cond.pred if fn.succ[block][0] == take else INVERSE[cond.pred]
    return pred, *cond.args


def literal(n, ty):
    return dict(op="const", ty=ty, val=n % (1 << bv.width(ty)))


def binary(op, lhs, rhs):
    require(lhs["ty"] == rhs["ty"], "mixed_widths")
    return dict(op=op, ty=lhs["ty"], lhs=lhs, rhs=rhs)


def cmp(pred, lhs, rhs):
    return dict(binary("icmp", lhs, rhs), pred=pred)


def conjunction(atoms):
    unique = []
    for a in atoms:
        if a not in unique:
            unique.append(a)
    require(1 <= len(unique) <= 12, "guard_budget")
    return unique[0] if len(unique) == 1 else dict(op="and", args=unique)


class Guard:
    """Build and independently replay the JSON that the rewriter will see."""
    def __init__(self, model, loop):
        self.model, self.pre = model, loop.pre
        self.names = {}

    def leaf(self, v):
        require(v.ty in TYPES and self.model.cfg.available(v, self.pre), "variant_guard")
        if v.num is not None:
            return literal(v.num, v.ty)
        self.names[v.token()] = v
        return dict(op="ssa", name=v.token(), ty=v.ty)

    def evaluate(self, node):
        op, ty = node["op"], node.get("ty")
        if op in ("and", "or") and "args" in node:
            require(node["args"], "empty_guard")
            return (z.And if op == "and" else z.Or)(*map(self.evaluate, node["args"]))
        if op == "not":
            return z.Not(self.evaluate(node["arg"]))
        if op == "const_bool":
            return z.BoolVal(node["val"])
        require(ty in TYPES, "guard_width")
        w = bv.width(ty)
        if op == "ssa":
            v = self.names[node["name"]]
            require(self.leaf(v) == node, "invalid_guard_leaf")
            return self.model.get(v)
        if op == "const":
            require(0 <= node["val"] < (1 << w), "constant_range")
            return bv.bv(node["val"], w)
        if op == "select":
            return z.If(self.evaluate(node["cond"]), self.evaluate(node["t"]), self.evaluate(node["f"]))
        if op in ("trunc", "sext", "zext"):
            arg = self.evaluate(node["arg"])
            if op == "trunc":
                return z.Extract(w-1, 0, arg)
            return (z.ZeroExt if op == "zext" else z.SignExt)(w - arg.size(), arg)
        x, y = self.evaluate(node["lhs"]), self.evaluate(node["rhs"])
        require(x.size() == w == y.size(), "guard_sort")
        if op == "icmp":
            return bv.compare(node["pred"], x, y)
        if op == "udiv":
            require(node["rhs"]["op"] == "const" and node["rhs"]["val"], "guard_divisor")
            return self.model.quotient(x, y)
        if op in ("shl", "lshr"):
            require(node["rhs"]["op"] == "const" and node["rhs"]["val"] < w, "guard_shift")
        require(op in bv.BINARY and op != "ashr", "guard_op")
        return bv.BINARY[op](x, y)


@dataclass
class IV:
    phi: llvm.Value
    init: llvm.Value
    updates: dict
    step: int | None
    down: bool


def inductions(cfg, loop):
    for p in cfg.fn.blocks[loop.header]:
        if p.op != "phi" or p.ty not in TYPES:
            continue
        init = p.incoming[loop.pre]
        updates = {b: p.incoming[b] for b in loop.latches}
        if not cfg.available(init, loop.pre):
            continue
        steps = []
        for update in updates.values():
            if update.op not in ("add", "sub"):
                break
            a, b = update.args
            if b is p and update.op == "add":
                a, b = b, a
            if a is not p or b.num == 0 or not cfg.available(b, loop.pre):
                break
            steps.append((update.op, b))
        if len(steps) != len(updates) or len(set(steps)) != 1:
            continue
        op, delta = steps[0]
        step = None if delta.num is None else signed(delta) * (-1 if op == "sub" else 1)
        yield IV(p, init, updates, step, op == "sub" if step is None else step < 0)


def exits(cfg, loop, iv, exclude=()):
    """Untrusted bound hints, oriented towards the continuing successor."""
    fn = cfg.fn
    for b in loop.blocks:
        inside = set(fn.succ[b]).intersection(loop.blocks)
        if b in exclude or len(inside) != 1 or len(set(fn.succ[b])) != 2:
            continue
        try:
            pred, x, y = comparison(fn, b, next(iter(inside)))
        except Reject:
            continue
        if y is iv.phi or y in iv.updates.values():
            pred, x, y = SWAP[pred], y, x
        if (x is iv.phi or x in iv.updates.values()) and cfg.available(y, loop.pre):
            yield b, x, pred, y


def cloneable(fn, loop):
    require(len(loop.blocks) <= 16 and sum(len(fn.blocks[b]) for b in loop.blocks) <= 160,
            "loop_size")
    a = api()
    for b in loop.blocks:
        require(fn.blocks[b][-1].op in ("br", "switch"), "loop_terminator")
        for v in fn.blocks[b]:
            require(v.op in PURE | {"phi", "load", "store", "br", "switch", "call"},
                    "loop_instruction")
            if v.op == "call":
                callee = a.GetCalledValue(v.ref)
                require(a.IsAFunction(callee) and not a.IsAInlineAsm(callee)
                        and not a.GetNumOperandBundles(v.ref), "loop_call")
                for tag in (b"noduplicate", b"convergent", b"returns_twice"):
                    attr = a.GetEnumAttributeKindForName(tag, len(tag))
                    require(attr and not a.GetCallSiteEnumAttribute(v.ref, -1, attr)
                            and not a.GetEnumAttributeAtIndex(callee, -1, attr), "unsafe_clone")
            for user, j in fn.users[v]:
                if user.bb not in loop.blocks:
                    require(user.op == "phi" and user.sources[j] in loop.blocks, "non_lcssa")


def small_trip(model, loop, ivs):
    """Constant-fold up to three backedges and the fourth header test."""
    for iv in ivs:
        if iv.step is None:
            continue
        for b, x, pred, limit in exits(model.cfg, loop, iv):
            if any(b not in model.cfg.dom[l] for l in loop.latches):
                continue
            at_head = b == loop.header and x is iv.phi and b not in loop.latches
            for i in range(4 if at_head else 3):
                value = model.get(iv.init) + (i + int(x is not iv.phi)) * iv.step
                if z.is_false(z.simplify(bv.compare(pred, value, model.get(limit)))):
                    return True
    return False


def affine(guard, iv, value):
    """Return (scale, +/- offset, operand), or decline the proposal."""
    scale, op, offset = 1, "add", literal(0, value.ty)
    x = value
    if x.op in ("add", "sub"):
        a, b = x.args
        if x.op == "add" and guard.model.cfg.available(a, guard.pre):
            a, b = b, a
        op, x = x.op, a
        if b.num is not None and signed(b) < 0:
            op = "sub" if op == "add" else "add"
            offset = literal(-signed(b), b.ty)
        else:
            offset = guard.leaf(b)
    if x.op in ("mul", "shl"):
        a, b = x.args
        if x.op == "mul" and b is iv.phi:
            a, b = b, a
        require(b.num is not None, "nonconstant_stride")
        if x.op == "shl":
            require(b.num < bv.width(x.ty), "invalid_stride")
            scale = 1 << b.num
        else:
            scale = b.num
        require(scale > 0, "invalid_stride")
        x = a
    require(x is iv.phi, "non_affine")
    return scale, op, offset


class Induction:
    def __init__(self, model, loop, checks):
        self.m, self.loop = model, loop
        self.ivs = list(inductions(model.cfg, loop))
        self.checks = {c["block"] for c in checks}
        self.guard = Guard(model, loop)
        self.pre = z.And(model.facts(loop.pre), model.edge(loop.pre, loop.header))

    def invariants(self):
        """Proposals only. Even simple ranges must survive every transition."""
        m, loop = self.m, self.loop
        yield z.BoolVal(True)
        lockstep, ranges = [], []
        for i, iv in enumerate(self.ivs):
            x, init = m.get(iv.phi), m.get(iv.init)
            for prev in self.ivs[:i]:
                if prev.phi.ty == iv.phi.ty and iv.step == prev.step:
                    lockstep.append(x - init == m.get(prev.phi) - m.get(prev.init))
            if iv.down:
                ranges.extend([z.ULE(x, init), z.And(z.ULE(x, init), x != 0)])
            else:
                for _, _, pred, limit in exits(m.cfg, loop, iv):
                    if pred not in ("ult", "ule", "ne"):
                        continue
                    high = m.get(limit)
                    for hi in (z.ULT(x, high), z.ULE(x, high)):
                        ranges.append(hi)
                        if iv.init.num != 0:
                            ranges.append(z.And(z.UGE(x, init), hi))
                if iv.init.num != 0:
                    ranges.append(z.UGE(x, init))
        if lockstep:
            same = z.And(*lockstep)
            yield same
            for inv in ranges:
                yield z.And(same, inv)
        yield from ranges

    def prove(self, checks, guard=None):
        m, loop = self.m, self.loop
        pre = self.pre
        if guard is not None:
            pre = z.And(pre, self.guard.evaluate(guard))
            # An impossible guard would prove everything and optimize nothing.
            feasible = z.SolverFor("QF_BV")
            feasible.set(timeout=m.timeout)
            feasible.add(*m.defs, pre)
            require(feasible.check() == z.sat, "dead_guard")
            # A speculative leaf may be poison on paths where the original
            # check wasn't reached. Allow an arbitrary frozen value, even for
            # computed inputs. Rebuild *all* facts in that same abstraction.
            replay = Model(m.cfg, m.layout, m.timeout)
            replay.opaque.update(self.guard.names.values())
            engine = Induction(replay, loop, [])
            engine.guard.names = self.guard.names.copy()
            return engine.obligations(checks, z.And(engine.pre, engine.guard.evaluate(guard)), True)
        return self.obligations(checks, pre, False)

    def obligations(self, checks, pre, version):
        m, loop = self.m, self.loop
        panic = z.Or(*[z.And(m.facts(c["block"]), m.edge(c["block"], c["drop_block"]))
                       for c in checks])
        base = [(m.get(iv.phi), m.get(iv.init)) for iv in self.ivs]
        steps = [(z.And(m.facts(b), m.edge(b, loop.header)),
                  [(m.get(iv.phi), m.get(iv.updates[b])) for iv in self.ivs])
                 for b in loop.latches]
        seen = set()
        for inv in self.invariants():
            # Direct mode already failed the invariant-free safety query.
            if inv in seen or (not version and z.is_true(inv)):
                continue
            if len(seen) >= 24:
                break
            seen.add(inv)
            # Simultaneous substitution. No body load, non-IV PHI or other
            # iteration-local term appears in the invariant's free variables.
            bad = [z.Not(z.substitute(inv, *base)), z.And(inv, panic)]
            bad.extend(z.And(inv, path, z.Not(z.substitute(inv, *update)))
                       for path, update in steps)
            try:
                return m.prove(z.And(pre, z.Or(*bad)))
            except Reject as exc:
                if str(exc) != "counterexample":
                    raise
        raise Reject("no_inductive_proof")

    def proposals(self, check):
        g = self.guard
        fn, cfg = self.m.fn, self.m.cfg
        pred, x, y = comparison(fn, check["block"], check["keep_block"])
        if not cfg.available(y, g.pre):
            pred, x, y = SWAP[pred], y, x
        length = g.leaf(y)
        if cfg.available(x, g.pre):
            yield [cmp(pred, g.leaf(x), length)]
            return
        # LLVM often strength-reduces a range comparison to != at a
        # particular exit count. Try the stronger unsigned guard, but
        # replay the original equality edge in every proof.
        if pred == "ne":
            pred = "ult"
        require(pred in ("ult", "ule"), "index_predicate")
        ty = x.ty
        zero, one = literal(0, ty), literal(1, ty)
        for iv in self.ivs:
            if iv.phi.ty != ty:
                continue
            try:
                scale, op, offset = affine(g, iv, x)
            except Reject:
                continue
            init = g.leaf(iv.init)
            if iv.down:
                if scale == 1 and op == "sub" and offset == one and pred == "ult":
                    yield [cmp("ule", init, length)]
                elif scale == 1 and offset == zero:
                    yield [cmp(pred, init, length)]
                continue
            for _, _, relation, end in exits(cfg, self.loop, iv, self.checks):
                if relation not in ("ult", "ule", "ne"):
                    continue
                limit = g.leaf(end)
                atoms = []
                if init != zero or len(fn.succ[g.pre]) == 1:
                    atoms.append(cmp("ult" if relation == "ne" else "ule", init, limit))
                entry_atoms = atoms.copy()
                if op == "sub":
                    if scale != 1:
                        continue
                    atoms.append(cmp("uge", init, offset))
                    if offset["op"] == "const":
                        limit = binary("sub", limit, offset)
                elif offset != zero and (scale == 1 or pred != "ult"):
                    atoms.append(cmp("ule", offset, length))
                room = length if op == "sub" or offset == zero else binary("sub", length, offset)
                if scale == 1:
                    if op == "add" and offset["op"] == "ssa" and ty == "i64":
                        # A pair of half-width operands makes the end sum
                        # carry-free and keeps the modular proof inexpensive.
                        # Larger slices retain the original slow path.
                        half = literal((1 << (bv.width(ty) // 2)) - 1, ty)
                        end_sum = binary("add", limit, offset)
                        yield entry_atoms + [cmp("ule", limit, half), cmp("ule", offset, half),
                                             cmp(pred if relation == "ule" else "ule", end_sum, length)]
                        continue
                    # Prefer the tight half-open range. A second proposal
                    # covers inclusive endpoints and unguarded first visits.
                    if relation != "ule":
                        yield atoms + [cmp("ule", limit, room)]
                    yield atoms + [cmp(pred, limit, room)]
                elif op == "add":
                    # max_i <= floor((len - 1 - offset) / stride)
                    if pred == "ult":
                        atoms.append(cmp("ugt", length, offset))
                        room = binary("sub", room, one)
                    last = limit if relation == "ule" else binary("sub", limit, one)
                    stride = literal(scale, ty)
                    if scale & (scale - 1):
                        # Bound the product explicitly for non-power-of-two
                        # strides to avoid a costly quotient witness.
                        cap = literal(min((1 << 32) - 1,
                                          ((1 << bv.width(ty)) - 1) // scale), ty)
                        if (relation != "ule" and offset["op"] == "const"
                                and offset["val"] < scale):
                            yield entry_atoms + [cmp("ule", limit, cap),
                                                 cmp("ule", binary("mul", limit, stride), length)]
                        else:
                            yield atoms + [cmp("ule", last, cap),
                                           cmp("ule", binary("mul", last, stride), room)]
                    else:
                        yield atoms + [cmp("ule", last, binary("udiv", room, stride))]

    def version(self, checks, strict_profitability=True):
        require(not self.m.layout.address_taken, "address_taken")
        cloneable(self.m.fn, self.loop)
        require(not small_trip(self.m, self.loop, self.ivs), "short_loop")
        if strict_profitability:
            fn, loop = self.m.fn, self.loop
            body = [v for b in loop.blocks for v in fn.blocks[b]]
            require(all(v.op != "call" or intrinsic(v) for v in body), "loop_call")
            large = len(loop.blocks) > 6 or len(body) > 48
            # Tiny cursor loops can still be poor clones. A switch or
            # direct load-and-exit with a repeated write to a fixed address
            # remains scalar. Leave ordinary indexed stores alone.
            state = any(v.op == "store" and v.args[1].bb not in loop.blocks for v in body)
            if state:
                for b in loop.blocks:
                    if b in self.checks or not any(d not in loop.blocks for d in fn.succ[b]):
                        continue
                    term = fn.blocks[b][-1]
                    cond = term.args[0]
                    dispatch = term.op == "switch" or (
                        cond.op == "icmp" and any(x.op == "load" and x.bb in loop.blocks
                                                  for x in cond.args))
                    require(not dispatch, "version_state_machine")
        accepted, atoms, site = [], [], None
        for check in checks:
            if check["panic_kind"] not in PANICS[:4]:
                continue
            try:
                for proposal in self.proposals(check):
                    try:
                        guard = conjunction(atoms + proposal)
                        proof = self.prove(accepted + [check], guard)
                    except Reject as exc:
                        if str(exc) in ("dead_guard", "no_inductive_proof"):
                            continue
                        raise
                    atoms.extend(proposal)
                    accepted.append(check)
                    site = dict(kind="version_loop", function=self.m.fn.symbol,
                                preheader=self.loop.pre, header=self.loop.header,
                                blocks=self.loop.blocks, guard=guard,
                                eliminations=accepted, proof=proof)
                    break
            except Reject as exc:
                if str(exc) in ("solver_disagreement", "solver_unknown_or_timeout",
                                "unsupported_solver_op"):
                    raise
        require(site, "no_version_guard")
        if strict_profitability and large:
            require(len(accepted) >= 3, "version_size")
        return site


def newly_nounwind(fn, sites):
    """Traverse the CFG after unconditional eliminations only.

    A version's fallback can still unwind. A shared panic block may also
    have unchecked incoming edges. Neither is evidence of panic freedom.
    """
    a = api()
    attr = a.GetEnumAttributeKindForName(b"nounwind", 8)
    keep = {s["block"]: s["keep_block"] for s in sites if s["kind"] == "eliminate"}
    if not keep or not attr or a.GetEnumAttributeAtIndex(fn.ref, -1, attr):
        return False
    seen, stack = set(), [fn.entry]
    while stack:
        b = stack.pop()
        if b in seen:
            continue
        seen.add(b)
        # Exclude invoke, resume, callbr and all EH terminators.
        if fn.blocks[b][-1].op not in ("br", "switch", "ret", UNREACHABLE):
            return False
        for v in fn.blocks[b]:
            if v.op != "call":
                continue
            callee = a.GetCalledValue(v.ref)
            direct = a.IsAFunction(callee)
            if direct:
                name = llvm.name(callee)
                if "panic" in name or any(kind in name for kind in PANICS):
                    return False
            if not (a.GetCallSiteEnumAttribute(v.ref, -1, attr)
                    or direct and a.GetEnumAttributeAtIndex(callee, -1, attr)):
                return False
        stack.extend([keep[b]] if b in keep else fn.succ[b])
    return True


def analyze(fn, layout, timeout, version, budget, strict_profitability=True):
    cfg = CFG(fn)
    targets = panic_blocks(fn)
    pending, reasons, sites = {}, {}, []
    for b, succ in fn.succ.items():
        if b not in cfg.dom or fn.blocks[b][-1].op != "br" or len(set(succ)) != 2:
            continue
        drops = [d for d in succ if d in targets]
        if not drops:
            continue
        if len(drops) != 1 or not targets[drops[0]]:
            reasons[b] = "unclean_panic_edge"
            continue
        drop = drops[0]
        keep = next(d for d in succ if d != drop)
        pending[b] = dict(block=b, keep_block=keep, drop_block=drop, panic_kind=targets[drop])
    count = len(pending) + len(reasons)
    for b, check in list(pending.items()):
        if len(sites) >= budget:
            break
        try:
            site = Model(cfg, layout, timeout).direct(check)
            sites.append(site)
            del pending[b]
        except ERRORS as exc:
            reasons[b] = str(exc)
            if str(exc) != "counterexample":
                del pending[b]

    eliminated = {s["block"] for s in sites}
    claimed = set()
    versions = 0
    if pending and len(sites) < budget:
        for loop in cfg.loops():
            blocks = [b for b in loop.blocks if b in pending]
            if not blocks or len(sites) >= budget:
                continue
            try:
                engine = Induction(Model(cfg, layout, timeout), loop,
                                   [pending[b] for b in blocks])
                for b in blocks:
                    if len(sites) >= budget:
                        break
                    check = pending[b]
                    try:
                        if not engine.ivs:
                            break
                        proof = engine.prove([check])
                    except Reject as exc:
                        # An inconclusive unconditional proof authorizes
                        # nothing. Versioning starts a separate guarded proof,
                        # including fresh base, step and safety obligations.
                        if str(exc) not in ("no_inductive_proof", "solver_unknown_or_timeout"):
                            raise
                        reasons[b] = str(exc)
                        continue
                    sites.append(dict(kind="eliminate", function=fn.symbol, **check,
                                      check_reason="inductive", proof=proof))
                    eliminated.add(b)
                    del pending[b], reasons[b]
                remaining = [pending[b] for b in blocks if b in pending]
                if (version and remaining and len(sites) < budget
                        and loop.pre not in eliminated
                        and not claimed.intersection([loop.pre, *loop.blocks])):
                    require(not strict_profitability or versions < 4, "version_budget")
                    site = engine.version(remaining, strict_profitability)
                    versions += 1
                    sites.append(site)
                    claimed.update([loop.pre, *loop.blocks])
                    for check in site["eliminations"]:
                        b = check["block"]
                        del pending[b], reasons[b]
            except ERRORS as exc:
                for b in blocks:
                    if b in pending:
                        reasons[b] = str(exc)
    for b in pending:
        reasons.setdefault(b, "max_sites")
    return count, sites, [dict(function=fn.symbol, block=b, reason=r) for b, r in reasons.items()]


def discover_bce_bytes(raw: bytes, *, timeout_ms=250, allow_version_loop=True,
                       strict_profitability=True, max_sites=None):
    """Return a module-bound JSON plan. A timeout or unsupported input proves nothing."""
    start = time.perf_counter()
    sites, diagnostics, total, nounwind = [], [], 0, []
    limit = sys.maxsize if max_sites is None else max(0, max_sites)
    try:
        require(timeout_ms > 0, "solver_budget")
        api()
        with llvm.module(raw) as mod:
            layout = Layout(mod, raw)
            for symbol in panic_callers(mod):
                if len(sites) >= limit:
                    break
                try:
                    fn = llvm.Function(mod, symbol)
                    count, found, rejected = analyze(fn, layout, timeout_ms, allow_version_loop,
                                                     limit - len(sites), strict_profitability)
                    if newly_nounwind(fn, found):
                        nounwind.append(symbol)
                    sites.extend(found)
                    diagnostics.extend(rejected)
                    total += count
                except ERRORS as exc:
                    diagnostics.append(dict(function=symbol, reason=str(exc)))
    except ERRORS as exc:
        sites, diagnostics, total, nounwind = [], [dict(reason=str(exc))], 0, []
    direct = sum(s["kind"] == "eliminate" for s in sites)
    versioned = sum(len(s.get("eliminations", [])) for s in sites)
    stats = dict(total_checks=total, eliminated=direct, versioned_loops=len(sites)-direct,
                 versioned_checks=versioned, rejected=total-direct-versioned,
                 newly_nounwind_functions=len(nounwind), nounwind_functions=nounwind,
                 ms=round(1000 * (time.perf_counter() - start), 3))
    return dict(schema="pare.bce.v1", input_sha256=hashlib.sha256(raw).hexdigest(),
                sites=sites, diagnostics=diagnostics, stats=stats)


def discover_bce(ir_path_or_bytes, *, timeout_ms=250, allow_version_loop=True,
                 strict_profitability=True, max_sites=None):
    raw = ir_path_or_bytes if isinstance(ir_path_or_bytes, bytes) else Path(ir_path_or_bytes).read_bytes()
    return discover_bce_bytes(raw, timeout_ms=timeout_ms, allow_version_loop=allow_version_loop,
                              strict_profitability=strict_profitability, max_sites=max_sites)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ir", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--no-version-loop", action="store_true")
    parser.add_argument("--no-strict-profitability", action="store_true",
                        help="try every structurally legal loop version (for experiments)")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--timeout-ms", type=int, default=250)
    parser.add_argument("--max-sites", type=int)
    args = parser.parse_args()
    plan = discover_bce(args.ir, timeout_ms=args.timeout_ms,
                        allow_version_loop=not args.no_version_loop,
                        strict_profitability=not args.no_strict_profitability, max_sites=args.max_sites)
    data = json.dumps(plan, indent=2) + "\n"
    if args.output:
        args.output.write_text(data)
    else:
        sys.stdout.write(data)
    if args.stats:
        print(json.dumps(plan["stats"]), file=sys.stderr)


if __name__ == "__main__":
    main()
