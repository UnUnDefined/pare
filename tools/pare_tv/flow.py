"""Control flow over the read-only LLVM view: dominators, natural loops, induction
variables, integer comparisons on branch edges, and the layout of constant globals.

Everything here is structural. It reads the verified module through LLVM's C API and
never matches printed IR. Loop bounds are hints: a caller still has to prove them.
"""
import ctypes as ct
from dataclasses import dataclass
from functools import cache
import os
from pathlib import Path

import z3 as z

from . import bv, llvm
from .llvm import Reject, require

TYPES = ("i8", "i16", "i32", "i64")
INVERSE = dict(zip(llvm.PRED, "ne eq ule ult uge ugt sle slt sge sgt".split()))
SWAP = dict(zip(llvm.PRED, "eq ne ult ule ugt uge slt sle sgt sge".split()))
# LLVMOpcode names that llvm.OPS leaves opaque.
SDIV, SREM, FREEZE = "opcode_15", "opcode_18", "opcode_68"
PURE = (bv.PURE - {"call"}) | {"udiv", "urem", SDIV, SREM, FREEZE}
ERRORS = (Reject, ValueError, TypeError, AttributeError, IndexError, KeyError,
          RecursionError, OverflowError, z.Z3Exception)


@cache
def api():
    """llvm.library() with the extra bindings that control flow and layout need."""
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

    bind("GetFirstFunction GetNextFunction IsAInvokeInst "
         "IsAConstantExpr GetComdat GetElementType GetModuleDataLayout", p, p)
    bind("GetConstOpcode GetTypeKind CountStructElementTypes "
         "TypeIsSized IsThreadLocal GetDLLStorageClass", u, p)
    bind("StructGetTypeAtIndex", p, p, u)
    bind("ABISizeOfType", size, p, p)
    bind("OffsetOfElement", size, p, p, u)
    return a


def intrinsic(v):
    if v.op == "call":
        try:
            return v.intrinsic
        except Reject:
            # LLVM 23 requires i1 true for bundled assumes. Name them
            # without inferring anything from the bundles.
            a = api()
            target = a.GetCalledValue(v.ref)
            if a.IsAFunction(target) and a.GetIntrinsicID(target) and llvm.name(target) == "llvm.assume":
                return "llvm.assume"
    return ""


def signed(v):
    w = bv.width(v.ty)
    require(v.num is not None, "nonconstant_index")
    return v.num - (1 << w) if v.num >> (w - 1) else v.num


class Layout:
    """Type sizes, and addresses inside immutable globals of this module."""
    INTEGER, STRUCT, ARRAY, POINTER = 8, 10, 11, 12

    def __init__(self, mod):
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


def comparison(fn, block, take):
    term = fn.blocks[block][-1]
    require(term.op == "br" and len(set(fn.succ[block])) == 2, "non_branch")
    cond = term.args[0]
    require(cond.op == "icmp" and cond.args[0].ty in TYPES, "non_integer_comparison")
    pred = cond.pred if fn.succ[block][0] == take else INVERSE[cond.pred]
    return pred, *cond.args


@dataclass
class IV:
    phi: llvm.Value
    init: llvm.Value
    updates: dict
    step: int | None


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
        yield IV(p, init, updates, step)


def exits(cfg, loop, iv):
    """Untrusted bound hints, oriented towards the continuing successor."""
    fn = cfg.fn
    for b in loop.blocks:
        inside = set(fn.succ[b]).intersection(loop.blocks)
        if len(inside) != 1 or len(set(fn.succ[b])) != 2:
            continue
        try:
            pred, x, y = comparison(fn, b, next(iter(inside)))
        except Reject:
            continue
        if y is iv.phi or y in iv.updates.values():
            pred, x, y = SWAP[pred], y, x
        if (x is iv.phi or x in iv.updates.values()) and cfg.available(y, loop.pre):
            yield b, x, pred, y
