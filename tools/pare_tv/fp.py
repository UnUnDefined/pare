"""Ordered FP graphs over the same QF_BV loop and byte proofs as integer TV.

No FP equality is inferred from real arithmetic. The exact tier matches the
ordered operands of the archived leaf, including its NaN and signed-zero
behavior. Reductions implement the leaf's explicit tree only by permission.
"""

import hashlib
import os
import re

import z3 as z

from . import bounds
from .bv import Pointer
from .llvm import library, printed, require
from .region import Region as BaseRegion

ABIS = {}
REDUCTIONS = set()
for ty in ("f32", "f64"):
    src, dst = "*const " + ty, "*mut " + ty
    for op, params in (
        ("add_inplace", []),
        ("scale", [ty]),
        ("axpy_exact", [ty]),
        ("fma_saxpy", [ty]),
        ("fma_relu", [ty, ty]),
        ("fma_affine", [ty, ty]),
    ):
        if op != "fma_affine" or ty == "f64":
            ABIS[f"fp:{op}_{ty}"] = ([dst, src, "usize", *params], "")
    for op, inputs in (("sum", [src]), ("dot", [src, src])):
        key = f"fp:{op}_{ty}"
        REDUCTIONS.add(key)
        ABIS[key] = ([*inputs, "usize"], ty)

# LLVMFastMathAllowReassoc and LLVMFastMathAllowContract.
REASSOC, CONTRACT = 1, 32
FP_OPS = {"fadd", "fmul", "fcmp", "select", "call"}
CONTROL = {"add", "sub", "mul", "or", "and", "shl", "gep", "icmp", "br", "phi"}


def data(v):
    return v.op in FP_OPS or v.op in ("load", "store")


class Region(BaseRegion):
    """Single-block FP specialization. Keep the integer region whitelist closed."""

    def __init__(self, fn, head):
        self.fn = fn
        require(head in fn.blocks and head in fn.reachable(), "missing_header")
        require(len(fn.pred[head]) == 2 and fn.pred[head].count(head) == 1, "loop_entry")
        self.pre = next(p for p in fn.pred[head] if p != head)
        self.head = self.latch = head
        self.blocks, self.order = {head}, [head]
        self.code = fn.blocks[head]
        require(fn.blocks[self.pre][-1].op == self.code[-1].op == "br", "preheader_branch")
        require(len(fn.succ[head]) == 2 and fn.succ[head].count(head) == 1, "latch_branch")
        self.normal = next(s for s in fn.succ[head] if s != head)
        require(self.pre != self.normal, "exit_reentry")
        self.exits = {self.normal: [(head, None)]}
        self.dag = self.split = False
        self.hit = None
        self.bridge, self.early = {}, {}
        self.phis = [v for v in self.code if v.op == "phi"]
        self.initial = {v: v.incoming[self.pre] for v in self.phis}
        self.update = {v: v.incoming[head] for v in self.phis}
        self.loads = [v for v in self.code if v.op == "load"]
        self.stores = [v for v in self.code if v.op == "store"]
        for v in self.code:
            require(data(v) or v.op in CONTROL, "unsupported_" + v.op)
            if v.op in ("load", "store"):
                v.memory_check()
            elif v.op == "call":
                require(
                    re.fullmatch(r"llvm\.(fma|fmuladd)\.(?:v[248])?f(32|64)", v.intrinsic),
                    "untrusted_call",
                )

    def digest(self, cert):
        # Include exact constant bits, comparison predicates and fast-math flags.
        return hashlib.sha256(
            (cert + "\n" + "\n".join(printed(v.ref) for v in self.code)).encode()
        ).hexdigest()


def shape(tv):
    r = tv.r
    require(r.loads and bool(r.stores) != tv.reduce, "fp_access")
    ty = r.loads[0].ty
    tv.lanes = 1
    if not tv.reduce and ty.startswith("<"):
        widths = {f"<{w // tv.bits} x {tv.fp_ty}>": w // tv.bits for w in (128, 256)}
        require(ty in widths, "element_width")
        tv.lanes = widths[ty]
    else:
        require(ty == tv.fp_ty, "element_width")
    require(
        all(x.ty == ty for x in r.loads) and all(s.args[0].ty == ty for s in r.stores), "element_width"
    )
    if tv.reduce:
        return len(r.loads) // (2 if tv.cert.startswith("fp:dot_") else 1)
    return len(r.stores) * tv.lanes


def mask_guard(tv):
    # rustc commonly tests n >= U and iterates to n & -U, clearing
    # high bits proven zero by a range attribute on the original length.
    entry = bounds.Entry(tv)
    n = entry.get(tv.length)
    facts = entry.facts()
    source = tv.length.args[0]

    def upper_limit(x):
        if x.op == "param":
            decl = printed(tv.fn.ref).splitlines()
            header = next((s for s in decl if s.startswith("define ")), "")
            if '"' not in header:
                return re.search(
                    r"\bi64 (?:noundef )?range\(i64 0, (\d+)\) " + re.escape(x.local) + r"(?=[,)])",
                    header,
                )
        elif x.op == "call":
            return re.search(r"= (?:tail )?call (?:noundef )?range\(i64 0, (\d+)\) i64 ", printed(x.ref))

    limits = [source]
    if source.op == "call" and source.intrinsic == "llvm.umin.i64":
        limits.extend(source.args[:2])
    for value in limits:
        upper = upper_limit(value)
        if upper:
            facts = z.And(facts, z.ULT(entry.get(source), int(upper[1])))
    require(not tv.no_underflow, "adjusted_length")
    tv.proof.check(z.Implies(facts, n != 0), "length_guard")


def available(tv, value):
    return value.fp_bits is not None or bounds.available(tv, value)


def parameter(tv, x):
    if tv.lanes > 1:
        if x.op == "shufflevector":
            ins = x.args[0]
            require(
                x.mask == [0] * tv.lanes and ins.op == "insertelement" and ins.args[2].num == 0,
                "fp_splat",
            )
            x = ins.args[1]
        else:
            require(x.op == "constant", "fp_splat")
            refs = [library().GetAggregateElement(x.ref, j) for j in range(tv.lanes)]
            require(refs[0] and len(set(refs)) == 1, "fp_splat")
            x = tv.fn.value(refs[0])
    require(x.ty == tv.fp_ty and available(tv, x), "fp_invariant")
    return x


def prove(tv):
    r, key = tv.r, tv.cert
    op = key.removeprefix("fp:").rsplit("_", 1)[0]
    opt_in = os.environ.get("PARE_FP_REASSOC") == "1"
    tv.fp_policy = "exact"
    seen = set()
    order = {v: i for i, v in enumerate(r.code)}
    sources = {}

    def node(x, opcode):
        require(x.bb == r.head and x.op == opcode, "fp_graph")
        seen.add(x)
        return x.args

    def address(x, j):
        ptr = tv.get(x.args[-1])
        require(isinstance(ptr, Pointer), "fp_address")
        tv.address(ptr, ptr.root, tv.k + j)
        if tv.lanes > 1:
            last = tv.lanes - 1
            end = Pointer(ptr.root, ptr.offset + last * tv.size)
            tv.address(end, ptr.root, tv.k + j + last)
        return ptr.root

    def read(x, stream, j):
        node(x, "load")
        base = address(x, j)
        require(sources.setdefault(stream, base) is base, "fp_stream")
        if not tv.reduce:
            require(order[x] < order[r.stores[j // tv.lanes]], "read_after_write")
        return base

    def fused(x):
        a, b, c, _ = node(x, "call")
        suffix = ("v" + str(tv.lanes) if tv.lanes > 1 else "") + f"f{tv.bits}"
        require(
            x.intrinsic == f"llvm.fma.{suffix}"
            or x.intrinsic == f"llvm.fmuladd.{suffix}"
            and x.fast_math & CONTRACT,
            "fp_contract_disabled",
        )
        return a, b, c

    if tv.reduce:
        tv.fp_policy = "opt_in" if opt_in else "ir_reassoc"
        (carry,) = tv.carry
        x = r.update[carry]
        for j in reversed(range(tv.u)):
            if x.op == "call" and op == "dot":
                require(opt_in or x.fast_math & REASSOC, "fp_reassoc_disabled")
                a, b, x = fused(x)
            else:
                require(x.op == "fadd", "fp_graph")
                require(opt_in or x.fast_math & REASSOC, "fp_reassoc_disabled")
                prev, term = node(x, "fadd")
                if prev.op in ("load", "fmul"):
                    prev, term = term, prev
                if op == "dot":
                    # Reassociation alone cannot authorize a fused multiply.
                    require(
                        opt_in
                        or (x.fast_math & CONTRACT and term.op == "fmul" and term.fast_math & CONTRACT),
                        "fp_contract_disabled",
                    )
                    a, b = node(term, "fmul")
                else:
                    a = term
                x = prev
            read(a, 0, j)
            if op == "dot":
                read(b, 1, j)
        require(x is carry, "fp_recurrence")
        tv.inputs = list(sources.values())
        tv.args = [*tv.inputs, tv.length]
        require(available(tv, tv.seed), "fp_seed")
        if tv.seed.fp_bits != 0:
            tv.site["post_add"] = tv.seed.token()
    else:
        params = None
        for idx, store in enumerate(r.stores):
            j = idx * tv.lanes
            dst = address(store, j)
            require(sources.setdefault("dst", dst) is dst, "fp_destination")
            value, _ = node(store, "store")
            args = []
            if op == "fma_relu":
                cmp, value, otherwise = node(value, "select")
                left, right = node(cmp, "fcmp")
                if cmp.pred == "olt":
                    left, right = right, left
                require(
                    cmp.pred in ("ogt", "olt")
                    and left is value
                    and parameter(tv, right).fp_bits == parameter(tv, otherwise).fp_bits == 0,
                    "fp_relu",
                )
            if op.startswith("fma_"):
                if value.op == "call":
                    src, alpha, bias = fused(value)
                else:
                    require(opt_in and op in ("fma_saxpy", "fma_affine"), "fp_contract_disabled")
                    tv.fp_policy = "opt_in"
                    product, bias = node(value, "fadd")
                    if bias.op == "fmul":
                        product, bias = bias, product
                    src, alpha = node(product, "fmul")
                    if alpha.op == "load" and alpha.bb == r.head:
                        src, alpha = alpha, src
                args.append(parameter(tv, alpha))
                if op == "fma_saxpy":
                    require(read(bias, "dst", j) is dst, "fp_addend")
                else:
                    args.append(parameter(tv, bias))
            else:
                if op != "scale":
                    old, value = node(value, "fadd")
                    require(read(old, "dst", j) is dst, "fp_addend")
                if op == "add_inplace":
                    src = value
                else:
                    src, alpha = node(value, "fmul")
                    args.append(parameter(tv, alpha))
            base = read(src, "src", j)
            if base is dst:
                require(not op.startswith("fma_"), "fp_alias_contract")
            else:
                require(
                    base.op == dst.op == "param" and (base.noalias or dst.noalias), "fp_missing_noalias"
                )
            require(params is None or params == args, "fp_varying_parameters")
            params = args
        tv.dst, tv.inputs = dst, [base]
        tv.args = [dst, base, tv.length, *params]

    require(all(v in seen for v in r.code if data(v)), "fp_extra_effect")
    require(all(available(tv, v) for v in tv.args), "argument_dominance")
    tv.site["args"] = [v.token() for v in tv.args]
