#!/usr/bin/env python3
"""Synthesize and dual-check pure x86-64 SysV slice maps from optimized LLVM IR.

The trusted translation boundary is the LLVM-C lifter and the fixed-width
interpretation of the generated scalar Spec. Bitwuzla checks that boundary.
Rattle checks the complete program, including the exact linked byte literal.
Only defined executions on valid Rust slices are in scope.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import cache, lru_cache
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import bitwuzla as bw
import z3 as z

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import kernel
import pare_series_rattle as shared
import pare_tune as tune
from pare_tv import bv, llvm, solver
from pare_tv.llvm import Reject, require


def sha(data):
    return hashlib.sha256(data).hexdigest()


# Tuple DAGs have integer constants, input 'x' and positional scalar leaves.
# Internal nodes have a fixed opcode and two (select: three) arguments.
@dataclass(frozen=True)
class Loop:
    bits: int
    separate: bool
    count: int
    expr: object
    reference: z.BitVecRef

    @property
    def keys(self):
        return [f"k{i}" for i in range(self.count)]

    @property
    def abi_sig(self):
        t = f"u{self.bits}"
        args = [f"dst: *mut {t}"]
        if self.separate:
            args.append(f"src: *const {t}")
        return ", ".join([*args, "len: usize", *(f"{k}: {t}" for k in self.keys)])

    @property
    def loop_sha256(self):
        return sha(json.dumps([self.abi_sig, self.expr], separators=(",", ":")).encode())

    @property
    def symbol(self):
        return "p" + self.loop_sha256


# AVX2 spelling in Rattle notation and corresponding *scalar* operation.
OPS = {
    "add": ("vpadd", "sum"),
    "sub": ("vpsub", "difference"),
    "xor": ("vxor", "differing_bits"),
    "and": ("vand", "both_bits"),
    "andn": ("vandn", "only_second_bits"),
    "or": ("vor", "any_bits"),
    "eq": ("vpcmpeq", "are_equal"),
    "sgt": ("vpcmpgt", "is_greater"),
    "umin": ("vpminu", "(least false)"),
    "umax": ("vpmaxu", "(greatest false)"),
    "smin": ("vpmins", "(least true)"),
    "smax": ("vpmaxs", "(greatest true)"),
    "shl": ("vpsll", "left"),
    "lshr": ("vpsrl", "right"),
    "ashr": ("vpsra", "right_signed"),
}
SHIFTS = {"shl", "lshr", "ashr"}


def order(root):
    nodes = {}

    def visit(x):
        if x in nodes:
            return
        if isinstance(x, tuple):
            for v in x[1:]:
                visit(v)
        nodes[x] = len(nodes)

    visit(root)
    return nodes


def spec_module(loop, root):
    w = loop.bits
    nodes = order(root)
    lines = []
    names = {}
    for x, index in nodes.items():
        if not isinstance(x, tuple):
            names[x] = f"(x % 2 ^ {w})" if x == "x" else str(x)
            continue
        op, a, b = x
        cmd = "shifted" if op in SHIFTS else "on_integers"
        names[x] = f"v{index}"
        lines.append(f"    let {names[x]} = {cmd} {OPS[op][1]} size{w} {names[a]} {names[b]} % 2 ^ {w} in")
    return f"""from Prim.Native.Nat use ℕ, ◌%◌, ◌^◌
from RattleAssembly.State use size{w}
from RattleAssembly.Vector use on_integers, sum, difference, differing_bits, both_bits, only_second_bits, any_bits, are_equal, is_greater, least, greatest
from RattleAssembly.Operands use shifted, left, right, right_signed
from std.Bool use true, false

abbrev pub Spec : {"ℕ → " * (loop.count + 1)}ℕ
Spec {" ".join(["x", *loop.keys])} =
{chr(10).join(lines)}
    {names[root]}
"""


def operands(root):
    return root[1:2] if root[0] in SHIFTS else root[1:]


def schedule(loop, root, unroll):
    """Keep splats live across both loops. Recycle temporaries at last use."""
    require(unroll in (1, 2), "unsupported_schedule")
    w = loop.bits
    size = f"size{w}"
    lanes = 256 // w
    src, length = ("rsi", "rdx") if loop.separate else ("rdi", "rsi")
    regs = ["rdx", "rcx", "r8", "r9", None][int(loop.separate) :]
    bindings = dict(zip(loop.keys, regs))
    nodes = [x for x in order(root) if isinstance(x, tuple)]
    uses = Counter(v for node in nodes for v in operands(node))
    uses[root] += 1
    splats = {v: i for i, v in enumerate(v for v in uses if v != "x" and not isinstance(v, tuple))}
    ops = ["mov rax (imm 0)"]
    for v, reg in splats.items():
        if isinstance(v, int):
            ops.append(f"mov r10 (imm {v})")
        elif bindings[v] is None:
            ops.append("mov r10 (mem (at rsp 8))")
        ops += [f"vmovd {reg} {bindings.get(v) or 'r10'}", f"vpbroadcast {size} {reg} (vreg {reg})"]

    def body(copies, scalar):
        remaining = [uses.copy() for _ in range(copies)]
        live = [dict(splats) for _ in range(copies)]
        free = set(range(len(splats), 16))

        def alloc():
            require(free, "register_pressure")
            r = min(free)
            free.remove(r)
            return r

        for j in range(copies):
            r = live[j]["x"] = alloc()
            addr = f"(indexed {src} rax {size} {32*j})"
            if scalar:
                ops.extend([f"movzx {size} r10 (mem {addr})", f"vmovd {r} r10"])
            else:
                ops.append(f"vmov {r} (vaddress {addr})")
        for node in nodes:
            op, a, b = node
            for j, regs in enumerate(live):
                for arg in operands(node):
                    remaining[j][arg] -= 1
                    if not remaining[j][arg] and arg not in splats:
                        free.add(regs[arg])
                out = regs[node] = alloc()
                rhs = str(b) if op in SHIFTS else f"(vreg {regs[b]})"
                ops.append(f"{OPS[op][0]} {size} {out} {regs[a]} {rhs}")
        for j, regs in enumerate(live):
            addr = f"(indexed rdi rax {size} {32*j})"
            if scalar:
                ops.extend([f"vmovd_out r10 {regs[root]}", f"store {size} {addr} r10"])
            else:
                ops.append(f"vstore {addr} {regs[root]}")

    step = unroll * lanes
    tail = 3 if unroll == 2 else 1
    ops += [f"cmp {length} (imm {step})", f"jcc below {tail}", "label 0"]
    body(unroll, False)
    ops += [
        f"add rax (imm {step})",
        f"lea r10 (at rax {step})",
        f"cmp {length} (reg r10)",
        "jcc above_or_equal 0",
    ]
    if unroll == 2:
        ops += ["label 3", f"lea r10 (at rax {lanes})", f"cmp {length} (reg r10)", "jcc below 1"]
        body(1, False)
        ops.append(f"add rax (imm {lanes})")
    ops += ["label 1", f"cmp rax (reg {length})", "jcc above_or_equal 2"]
    body(1, True)
    ops += ["inc rax", "jmp 1", "label 2", "vzeroupper", "ret"]
    return ops, splats


def proof_modules(loop, root, unroll):
    ops, splats = schedule(loop, root, unroll)
    w = loop.bits
    size, width, lanes = f"size{w}", w // 8, 256 // w
    step = lanes * unroll
    out = loop.separate
    area, length = (1, "rdx") if out else (0, "rsi")
    inputs = "dst src" if out else "dst"
    source = "src" if out else "dst"
    params = " ".join(["n", *loop.keys])
    args = f"{inputs} {params}"
    bind = f"({inputs} : ℕ → ℕ) ({params} : ℕ)"
    ptrs = [f"pointer {size} n before (some wanted)"]
    if out:
        ptrs.append(f"pointer {size} n (λ j. src j % 2 ^ {w}) none")
    passed = ", ".join([*ptrs, "scalar (word size64 n)", *(f"scalar (word {size} {k})" for k in loop.keys)])
    extra = " × (s.general rsi ≡ e.general rsi)" if out else ""
    bounds = f"(e.general rdi + {width} * n < 2 ^ 64)"
    if out:
        bounds += f" × (e.general rsi + {width} * n < 2 ^ 64)"
    fields = [
        f"    b{r} : (j : ℕ) → j < {lanes} → lane {size} j (s.vector {r}) ≡ {v}" for v, r in splats.items()
    ]
    init = [f"b{r} = λ j h. simp (lane-joined, low) omega;" for r in splats.values()]
    keep = [f"b{r} = p.b{r};" for r in splats.values()]
    if out:
        fields.append(f"    source : (j : ℕ) → c 1 j ≡ src j % 2 ^ {w}")
        init.append("source = λ _. refl;")
        keep.append("source = p.source;")

    def progress(filled, first=False):
        return (
            "(record { kept = "
            + ("refl" if first else "p.kept")
            + "; regs = omega; "
            + " ".join(init if first else keep)
            + f" filled = {filled} }})"
        )

    def lane_proof(idx, scalar):
        at = "i" if scalar else idx + " + j"
        rewrite = ["lane-joined", *(f"p.b{r}" for r in splats.values())]
        if scalar:
            rewrite.append("low")
        rewrite.extend(["p.source" if out else f"p.filled.above ({at}) omega", "mod-mod"])
        start = (
            f"let z : 0 < {lanes} = omega in let first : i + j ≡ i = omega in rw (cut _ j h, first) ("
            if scalar
            else ""
        )
        end = ")" if scalar else ""
        return f"(λ j h. {start}simp ({', '.join(rewrite)}) omega{end})"

    filled = "p.filled"
    indices = ["i" + f" + {lanes}" * j for j in range(unroll)]
    for idx in indices:
        filled = f"fills ({filled}) {lane_proof(idx, False)}"
    access = "".join(f"within {a} ({idx}) omega (" for a in [area, 0] for idx in indices)
    nxt = indices[-1] + f" + {lanes}"
    initial = progress("unfilled", True)
    stack = out and loop.count == 4 and loop.keys[-1] in splats
    cleanup = ""
    finish = "singles"
    if unroll == 2:
        finish = "cleanup"
        cleanup = f"""
    cleanup : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → From this 3 s c
    cleanup fuel i s c enough p =
        let regs = p.regs in
        run (λ short. singles fuel i _ _ enough {progress("p.filled")},
          λ more.
            let room : i + {lanes} ≤ n = grind_qf in
            within {area} i omega (within 0 i omega (
              singles fuel (i + {lanes}) _ _ omega {progress("fills p.filled " + lane_proof("i", False))})))
"""
    proof = f"""from Prim.Native.Nat use suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Calls use Computes, Entry, Passed, pointer, registers_at, saved, scalar, word
from RattleAssembly.Proofs.Filling use IsFilled, fills, unfilled
from RattleAssembly.Proofs.Lanes use lane-joined, lane-first
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, lane, rax, rdi, rsi, rdx, size8, size32, size64
from Rattle.Code use code
from Rattle.Spec use Spec
from native.Nat use mod-mod
from std.List use List, [], ◌∷◌
from std.Option use none, some
from std.Path use refl, ◌≡◌

low : (x : ℕ) → lane {size} 0 (x % 2 ^ 32) ≡ x % 2 ^ {w}
low x = rw (lane-first {size} 0 _ omega) omega

cut : (x j : ℕ) → j < 1 → lane {size} j (lane size32 0 x % 2 ^ {w}) ≡ lane {size} 0 x
cut x j h = rw (lane-first {size} j _ h, lane-first size32 0 _ omega{', lane-first size8 0 _ omega' if w == 8 else ''}) omega

mod _ {bind} where
  abbrev before : ℕ → ℕ
  before j = dst j % 2 ^ {w}

  abbrev wanted : ℕ → ℕ
  wanted j = Spec ({source} j) {" ".join(loop.keys)}

  abbrev pub call : List Passed
  call = [ {passed} ]

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi){extra}
        × (s.general {length} ≡ n) × (s.general rax ≡ i) × i ≤ n
{chr(10).join(fields)}
    filled : IsFilled i before wanted (c 0)

  mod _ (e : Entry) (bounds : {bounds} × {width} * n < 2 ^ 63) where
    abbrev this : Job
    this = job code call none e

    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → From this 1 s c
    singles zero i s c fuel p = absurd (omega p.regs)
    singles (suc left) i s c fuel p =
        let regs = p.regs in
        run (λ done. run (p.kept, tt, (λ j h. p.filled.below j grind_qf, tt)),
          λ more.
            let room : i < n = grind_qf in
            within {area} i omega (within 0 i omega (
              singles left (i + 1) _ _ omega {progress("fills p.filled " + lane_proof("i", True))})))

{cleanup}
    blocks : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → i + {step} ≤ n → Progress e i s c → From this 0 s c
    blocks zero i s c fuel room p = absurd omega
    blocks (suc left) i s c fuel room p =
        let regs = p.regs in
        run ({access}
          λ more. blocks left ({nxt}) _ _ omega grind_qf {progress(filled)},
          λ done. {finish} left ({nxt}) _ _ omega {progress(filled)}{')' * (2*unroll+1)}

  pub implements : Computes code call none
  implements = begin omega λ e known.
      let passes = known.passes in
      {"within 3 0 omega (" if stack else ""}(λ short. {finish} e omega (suc n) 0 _ _ omega {initial},
       λ long. blocks e omega (suc n) 0 _ _ omega grind_qf {initial}){")" if stack else ""}
"""
    return dict(Code=shared.code_module(ops), Spec=spec_module(loop, root), Proof=proof, Export=shared.EXPORT)


def bridge(loop):
    inputs = "dst src" if loop.separate else "dst"
    params = " ".join(["n", *loop.keys])
    args = f"{inputs} {params}"
    w = loop.bits
    stride = w // 8
    source = "src" if loop.separate else "dst"
    scalars = [f"scalar (word size{w} {k})" for k in loop.keys]
    pointers = [
        f"pointer size{w} n (λ j. dst j % 2 ^ {w}) " f"(some (λ j. Spec ({source} j) {' '.join(loop.keys)}))"
    ]
    if loop.separate:
        pointers.append(f"pointer size{w} n (λ j. src j % 2 ^ {w}) none")
    call = ", ".join([*pointers, "scalar (word size64 n)", *scalars])
    layout, parts = [], []
    for i, buf in enumerate(inputs.split()):
        layout.append(f"  end_{buf} : word_at e {i} + {stride} * n < 2 ^ 64")
        parts.append(f"(h.end_{buf}, h.size)")
    layout.append(f"  count : word_at e {len(pointers)} ≡ n")
    parts.append("h.count")
    for i, k in enumerate(loop.keys, len(pointers) + 1):
        layout.append(f"  arg{i} : word_at e {i} % 2 ^ {w} ≡ {k}")
        parts.append(f"h.arg{i}")
    stack = 8 + 8 * max(len(parts) - 6, 0)
    witness = "(h.alignment, h.frame, (omega h.stack_end, omega))"
    for part in reversed(parts):
        witness = f"({part}, {witness})"
    return f"""from Prim.Native.Nat use ℕ, ◌%◌, ◌*◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from Rattle.Code use body
from Rattle.Linked use linked_bytes
from Rattle.Proof use implements
from Rattle.Spec use Spec
from RattleAssembly.Encoding use assemble
from RattleAssembly.Calls use Computes, Entry, Passes, pointer, scalar, word, word_at
from RattleAssembly.State use rsp, size{w}, size64
from std.Bool use false
from std.List use [], ◌∷◌
from std.Option use some, none
from std.Path use refl, ◌≡◌
{shared.ENCODING}
pub record Layout (e : Entry) ({params} : ℕ) : Type 0 where
{chr(10).join(layout)}
  size : {stride} * n < 2 ^ 63
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + {stack} < 2 ^ 64

pub bridge : ({inputs} : ℕ → ℕ) ({params} : ℕ)
    → (assemble false body.code ≡ some [ LINKED_BYTES ])
    × ((e : Entry) → Layout e {params} → Passes e [ {call} ] 0 0)
    × Computes body.code [ {call} ] none
bridge {args} = (encoding, (λ e h. {witness}), implements {args})
"""


def _function(mod, symbol):
    api = llvm.library()
    for name, result in (
        ("GetFirstFunction", llvm.P),
        ("GetNextFunction", llvm.P),
        ("GetFunctionCallConv", llvm.U),
        ("IsFunctionVarArg", llvm.U),
    ):
        fn = getattr(api, "LLVM" + name)
        fn.restype, fn.argtypes = result, [llvm.P]
    if symbol is None:
        defs = [
            llvm.name(f)
            for f in llvm.walk(api.LLVMGetFirstFunction(mod), api.LLVMGetNextFunction)
            if api.GetFirstBasicBlock(f)
        ]
        require(len(defs) == 1, "choose_one_definition")
        symbol = defs[0]
    fn = llvm.Function(mod, symbol)
    ref = api.GetNamedFunction(mod, symbol.encode())
    require(
        not api.LLVMGetFunctionCallConv(ref) and not api.LLVMIsFunctionVarArg(api.GlobalGetValueType(ref)),
        "unsupported_abi",
    )
    # These attributes change register assignment or the meaning of a
    # pointer argument. The generated ABI accepts ordinary thin pointers.
    for attr in (
        b"byval",
        b"byref",
        b"inreg",
        b"sret",
        b"nest",
        b"inalloca",
        b"preallocated",
        b"swiftself",
        b"swifterror",
        b"swiftasync",
    ):
        kind = api.GetEnumAttributeKindForName(attr, len(attr))
        require(
            not any(api.GetEnumAttributeAtIndex(ref, i, kind) for i in range(1, len(fn.params) + 1)),
            "unsupported_abi",
        )
    return fn


# The shared LLVM-C view leaves LLVMInsertElement opaque.
INSERT_ELEMENT = "opcode_51"


def _shape(ty):
    m = re.fullmatch(r"(?:<(\d+) x i(1|8|32)>|i(1|8|32))", ty)
    require(m and int(m[1] or 1) <= 64, "lane_type")
    return int(m[1] or 1), int(m[2] or m[3])


def _intrinsic(v):
    # A true assume with pointer attributes only restricts defined executions.
    api = llvm.library()
    callee = api.GetCalledValue(v.ref)
    if (
        api.IsAFunction(callee)
        and api.GetIntrinsicID(callee)
        and llvm.name(callee) == "llvm.assume"
        and v.args[0].num == 1
    ):
        return None
    match = re.fullmatch(r"llvm\.([us]m(?:in|ax))\.(?:v\d+)?i(?:8|32)", v.intrinsic)
    require(match, "unsupported_call")
    return match[1]


def _body(value, load, keys, bits):
    """Lift a uniform vector or scalar store. Each lane sees only its own x."""

    @cache
    def visit(v):
        lanes, w = _shape(v.ty)
        require(w in (1, bits), "mixed_width")
        if v is load:
            return "x", z.BitVec("x", bits)
        if v in keys:
            return keys[v], z.BitVec(keys[v], bits)
        if v.op == "constant":
            ns = v.vector_constant(lanes) if v.ty.startswith("<") else [v.num]
            require(ns[0] is not None and len(set(ns)) == 1, "non_splat_or_poison")
            return ns[0], bv.bv(ns[0], w)
        if v.op == "shufflevector":
            seed = v.args[0]
            require(
                seed.op == INSERT_ELEMENT and seed.args[2].num == 0 and v.mask == [0] * lanes,
                "cross_lane_shuffle",
            )
            return visit(seed.args[1])
        if v.op == "call":
            op, args = _intrinsic(v), v.args[:-1]
        else:
            op, args = (v.pred if v.op == "icmp" else v.op), v.args
        require(op in OPS or op in llvm.PRED or op == "select", "unsupported_body_" + str(op))
        if v.op == "icmp":
            require(_shape(args[0].ty)[1] == bits, "predicate_width")
        if op == "select":
            require(_shape(args[0].ty)[0] == lanes, "nonuniform_condition")
        if w == 1 and v.op != "icmp":
            require(op in ("and", "or", "xor", "select"), "boolean_op")
        terms, vals = zip(*(visit(a) for a in args))
        if op in SHIFTS:
            require(isinstance(terms[1], int) and terms[1] < bits, "shift_range")
        if lanes == 1 and not v.ty.startswith("<"):
            ref = bv.lift(
                v, dict(zip(args, vals)).__getitem__, lambda ok, why: require(z.is_true(z.simplify(ok)), why)
            )
        elif v.op == "call":
            ref = bv.intrinsic(op, vals)
        elif v.op == "icmp":
            ref = bv.flag(bv.compare(op, *vals))
        elif op == "select":
            ref = z.If(vals[0] == 1, *vals[1:])
        else:
            ref = bv.BINARY[op](*vals)
        if op in ("xor", "and", "or", "add", "umin", "umax", "smin", "smax", "eq", "ne"):
            terms = sorted(terms, key=lambda a: (isinstance(a, int), repr(a)))
        return (op, *terms), ref

    return visit(value)


def _check_all(checks):
    require(checks, "empty_obligations")
    solver.solve("bitwuzla", z.Or(*(z.Not(c) for c, _ in checks)), checks, 10000)


def _lift(fn):
    params = fn.params
    require(len(params) >= 2 and params[0].ty == "ptr", "signature")
    out = params[1].ty == "ptr"
    dst, src = params[0], params[int(out)]
    require(not out or dst.noalias or src.noalias, "missing_noalias")
    require(len(params) >= 2 + out and params[1 + out].ty == "i64", "length")
    count = params[1 + out]
    scalars = params[2 + out :]
    blocks = {b for b in fn.blocks if b in fn.succ[b]}
    require(blocks and len(fn.blocks) <= 128 and fn.reachable() == set(fn.blocks), "loop_cfg")
    stores = []
    for b, body in fn.blocks.items():
        for v in body:
            require(
                v.op
                in {
                    "add",
                    "sub",
                    "and",
                    "or",
                    "xor",
                    "shl",
                    "lshr",
                    "ashr",
                    "phi",
                    "gep",
                    "load",
                    "store",
                    "call",
                    "icmp",
                    "select",
                    "br",
                    "ret",
                    "shufflevector",
                    INSERT_ELEMENT,
                },
                "unsupported_" + v.op,
            )
            if v.op in ("load", "store"):
                v.memory_check()
                require(b in blocks, "outside_memory")
                if v.op == "store":
                    stores.append(v)
            elif v.op == "ret":
                require(not v.args, "nonvoid")
            elif v.op == "call":
                _intrinsic(v)
            elif v.op in SHIFTS:
                m, w = (1, 64) if v.ty == "i64" else _shape(v.ty)
                rhs = v.args[1]
                amounts = rhs.vector_constant(m) if m > 1 else [rhs.num]
                require(all(k is not None and k < w for k in amounts), "shift_range")
    require(stores, "no_stores")
    bits = _shape(stores[0].args[0].ty)[1]
    require(
        bits in (8, 32) and len(scalars) <= 4 and all(k.ty == f"i{bits}" for k in scalars), "scalar_signature"
    )
    keys = {v: f"k{i}" for i, v in enumerate(scalars)}
    width = bits // 8
    checks = []
    n, index = z.BitVecs("length index", 64)
    loops = {}

    # Summarize one iteration at an arbitrary index. All vector lanes must
    # be uniform and load/store matching contiguous, non-overlapping ranges.
    for b in blocks:
        body = fn.blocks[b]
        loads = [v for v in body if v.op == "load"]
        writes = [v for v in body if v.op == "store"]
        phis = [v for v in body if v.op == "phi"]
        require(len(loads) == len(writes) > 0 and phis, "access_count")
        require(len(fn.succ[b]) == 2 and fn.succ[b].count(b) == 1, "loop_edges")
        test = body[-1].args[0]
        require(test.op == "icmp" and test.pred == ("ne" if fn.succ[b][0] == b else "eq"), "latch")
        updates = [v.incoming[b] for v in phis]
        require(sum(v in updates for v in test.args) == 1, "latch_induction")
        stop = next(v for v in test.args if v not in updates)
        require(stop.bb != b, "varying_bound")
        step = 0
        bodies = []
        for read, write in zip(loads, writes):
            require(read.ty == write.args[0].ty and body.index(read) < body.index(write), "memory_order")
            lanes, w = _shape(read.ty)
            require(w == bits, "mixed_access")
            dag, ref = _body(write.args[0], read, keys, bits)
            bodies.append((read, write, step, dag, ref, lanes))
            step += lanes
        require(step & (step - 1) == 0, "stride")
        loops[b] = phis, stop, step, bodies

    # Prefer the scalar epilogue. Compare every other lifted store to it.
    _, _, _, expr, ref, _ = min(
        (row for *_, rows in loops.values() for row in rows), key=lambda row: (row[-1], repr(row[3]))
    )
    for *_, rows in loops.values():
        for _, _, _, _, other, _ in rows:
            checks.append((ref == other, "inconsistent_lanes"))

    def control(env):
        @cache
        def get(v):
            if v in env:
                return env[v]
            if v.num is not None:
                return bv.bv(v.num, bv.width(v.ty))
            require(
                v.op in ("gep", "add", "sub", "and", "or", "xor", "icmp", "select", *SHIFTS),
                "unsupported_control",
            )
            return bv.lift(v, get, lambda cond, why: checks.append((cond, why)))

        return get

    def address(p, root, offset):
        require(isinstance(p, bv.Pointer) and p.root is root, "pointer_root")
        checks.append((p.offset == offset * width, "cross_lane"))

    # Traverse the acyclic graph with each natural self-loop contracted.
    # At every edge exactly [0, cursor) has been transformed once.
    env = {p: bv.Pointer(p, bv.bv(0)) for p in {dst, src}}
    env[count] = n
    pending = [(fn.entry, None, env, bv.bv(0), z.ULT(n, (1 << 63) // width), set())]
    for _ in range(2048):
        if not pending:
            break
        b, prev, env, cursor, path, seen = pending.pop()
        require(b not in seen, "nested_cycle")
        seen = seen | {b}
        get = control(env)
        edges = fn.succ[b]
        if b in blocks:
            phis, stop, step, rows = loops[b]
            limit = get(stop)
            if isinstance(limit, bv.Pointer):
                require(limit.root in (dst, src), "end_provenance")
                checks.append((z.Implies(path, limit.offset & (width - 1) == 0), "end_alignment"))
                end = z.LShR(limit.offset, width.bit_length() - 1)
            else:
                require(limit.size() == 64, "end_width")
                end = limit
            checks.append(
                (
                    z.Implies(
                        path, z.And(z.ULT(cursor, end), z.ULE(end, n), (end - cursor) & (step - 1) == 0)
                    ),
                    "trip_count",
                )
            )
            induction = {}
            for phi in phis:
                initial = get(phi.incoming[prev])
                if phi.ty == "ptr":
                    require(isinstance(initial, bv.Pointer) and initial.root in (dst, src), "pointer_seed")
                    checks.append((z.Implies(path, initial.offset == cursor * width), "loop_seed"))
                    induction[phi] = bv.Pointer(initial.root, index * width)
                else:
                    require(phi.ty == "i64", "loop_carried_data")
                    checks.append((z.Implies(path, initial == cursor), "loop_seed"))
                    induction[phi] = index
            at = control({**env, **induction})
            for phi, val in induction.items():
                following = at(phi.incoming[b])
                if phi.ty == "ptr":
                    address(following, val.root, index + step)
                    if phi.incoming[b] in fn.blocks[b][-1].args[0].args:
                        require(isinstance(limit, bv.Pointer) and val.root is limit.root, "pointer_latch")
                else:
                    checks.append((following == index + step, "index_step"))
            for read, write, off, *_ in rows:
                address(at(read.args[0]), src, index + off)
                address(at(write.args[1]), dst, index + off)
            # Do not let per-iteration SSA values escape through another block.
            for v in fn.blocks[b]:
                require(all(user.bb == b for user, _ in fn.users[v]), "loop_escape")
            pending.append((next(k for k in edges if k != b), b, env, end, path, seen))
            continue
        env = {**env, **{v: get(v.incoming[prev]) for v in fn.blocks[b] if v.op == "phi"}}
        if not edges:
            checks.append((z.Implies(path, cursor == n), "incomplete_coverage"))
        elif len(edges) == 1:
            pending.append((edges[0], b, env, cursor, path, seen))
        else:
            condition = control(env)(fn.blocks[b][-1].args[0])
            for i, dest in enumerate(edges):
                pending.append((dest, b, env, cursor, z.And(path, condition == 1 - i), seen))
    require(not pending, "path_budget")
    _check_all(checks)
    return Loop(bits, out, len(keys), expr, ref)


@lru_cache(maxsize=128)
def lift_loop(raw, symbol=None):
    """Parse one definition, or a named definition in a larger module."""
    with llvm.module(raw.encode() if isinstance(raw, str) else raw) as mod:
        return _lift(_function(mod, symbol))


# This decoder is intentionally independent of the instruction selector.
# Interpret the actual scalar let-bindings sent to the checker. No name or
# control-flow data from the input IR can enter AnTT source.
def spec_bv(loop, text):
    w = loop.bits
    header, sep, body = text.partition(f'Spec {" ".join(["x", *loop.keys])} =\n')
    require(sep and header == spec_module(loop, "x").split(sep)[0], "spec_header")
    values = {f"(x % 2 ^ {w})": z.BitVec("x", w), **{k: z.BitVec(k, w) for k in loop.keys}}
    ops = {
        "sum": "add",
        "difference": "sub",
        "both_bits": "and",
        "any_bits": "or",
        "differing_bits": "xor",
        "only_second_bits": "andn",
        "are_equal": "eq",
        "is_greater": "sgt",
        "(least false)": "umin",
        "(greatest false)": "umax",
        "(least true)": "smin",
        "(greatest true)": "smax",
        "left": "shl",
        "right": "lshr",
        "right_signed": "ashr",
    }

    def read(s):
        if s.isdecimal() and int(s) < 1 << w:
            return bv.bv(int(s), w)
        require(s in values, "spec_operand")
        return values[s]

    atom = rf"(\(x % 2 \^ {w}\)|[vk]\d+|\d+)"
    lines = body.strip().splitlines()
    require(lines, "spec_missing")
    for row in lines[:-1]:
        match = re.fullmatch(
            r"let (v\d+) = (on_integers|shifted) (.+?) " rf"size{w} {atom} {atom} % 2 \^ {w} in", row.strip()
        )
        require(match and match[1] not in values and match[3] in ops, "spec_syntax")
        name, cmd, kind, a, b = match.groups()
        op = ops[kind]
        require((op in SHIFTS) == (cmd == "shifted"), "spec_opcode")
        x, y = read(a), read(b)
        if op in bv.BINARY:
            result = bv.BINARY[op](x, y)
        elif op in ("eq", "sgt"):
            result = z.If(bv.compare(op, x, y), bv.bv(-1, w), bv.bv(0, w))
        elif op == "andn":
            result = ~x & y
        else:
            result = bv.intrinsic(op, (x, y))
        values[name] = result
    return read(lines[-1].strip())


def verify_spec(loop, text):
    _check_all([(loop.reference == spec_bv(loop, text), "spec_counterexample")])


def _candidates(loop):
    """Lower predicates to full-lane masks. Enumerate endpoints and polarity.

    The cheaper masked delta and comparison sketches can be wrong. Only the
    full store equivalence query is allowed to accept a completion.
    """
    w = loop.bits
    full, sign = (1 << w) - 1, 1 << (w - 1)

    def binary(op, a, b):
        if op in ("add", "xor", "or") and a == 0:
            return b
        if op in ("add", "sub", "xor", "or") and b == 0:
            return a
        if op in ("and", "or") and a == b:
            return a
        if op in ("sub", "xor") and a == b:
            return 0
        if op == "and":
            if a == full or b == 0:
                return b
            if b == full or a == 0:
                return a
            for p, q in ((a, b), (b, a)):
                if isinstance(p, tuple) and p[0] == "xor" and p[2] == full:
                    return ("andn", p[1], q)
        if op == "sub" and isinstance(b, int):
            return binary("add", a, -b & full)
        if (
            op == "add"
            and isinstance(b, int)
            and isinstance(a, tuple)
            and a[0] == op
            and isinstance(a[2], int)
        ):
            return binary("add", a[1], (a[2] + b) & full)
        return (op, a, b)

    def bias(a):
        if isinstance(a, int):
            return a ^ sign
        return binary("add", a, sign)

    def compare(op, a, b, mode):
        if op == "eq":
            return ("eq", a, b)
        if op == "ne":
            return ("xor", ("eq", a, b), full)
        if op[0] == "s":
            base = ("sgt", a, b) if op in ("sgt", "sle") else ("sgt", b, a)
            return ("xor", base, full) if op in ("sge", "sle") else base
        if op in ("ugt", "uge"):
            a, b = b, a
            op = "ult" if op == "ugt" else "ule"
        if mode == "bias":
            if op == "ult":
                return ("sgt", bias(b), bias(a))
            if isinstance(b, int) and b < full:
                return ("sgt", bias(b + 1), bias(a))
            return ("xor", ("sgt", bias(a), bias(b)), full)
        if op == "ult":
            if isinstance(b, int) and b > 0:
                b -= 1
            else:
                return ("xor", ("eq", ("umax", a, b), a), full)
        return ("eq", ("umax", a, b), b)

    def interval(a, b):
        # Intersect lower/upper bounds on a common value, without assuming
        # the two constants are in order. The solver checks wraparound.
        for lo, hi in ((a, b), (b, a)):
            if (
                isinstance(lo, tuple)
                and isinstance(hi, tuple)
                and lo[0] in ("uge", "ugt")
                and hi[0] in ("ule", "ult")
                and lo[1] == hi[1]
                and isinstance(lo[2], int)
                and isinstance(hi[2], int)
            ):
                start, end = lo[2] + (lo[0] == "ugt"), hi[2] - (hi[0] == "ult")
                if 0 <= start <= end <= full:
                    return ("ule", ("add", lo[1], -start & full), end - start)

    @cache
    def lower(node, mask, mode, delta):
        if not isinstance(node, tuple):
            return full if mask and node == 1 else node
        op, *args = node
        if op == "and" and mask:
            fused = interval(*args)
            if fused:
                return lower(fused, True, mode, delta)
        if op == "select":
            m = lower(args[0], True, mode, delta)
            t, f = [lower(a, mask, mode, delta) for a in args[1:]]
            if t == f:
                return t
            if delta and isinstance(t, tuple) and t[0] in ("add", "sub", "xor", "and", "or"):
                a, b = t[1:]
                if a == f or (b == f and t[0] != "sub"):
                    return binary(delta, f, binary("and", m, b if a == f else a))
            return binary("or", binary("and", m, t), ("andn", m, f))
        a, b = (lower(v, mask and op not in llvm.PRED, mode, delta) for v in args)
        if op in llvm.PRED:
            return compare(op, a, b, mode)
        if op in SHIFTS and w == 8:
            if op == "shl":
                for _ in range(b):
                    a = ("add", a, a)
                return a
            # There is no byte right shift. Recover one bit at a time with
            # comparison masks; for arithmetic shift replicate the high bit.
            value = 0
            for i in range(b, w):
                bit = 1 << i
                weight = bit >> b
                if op == "ashr" and i == w - 1:
                    weight = -weight & full
                value = binary("or", value, ("and", ("eq", ("and", a, bit), bit), weight))
            return value
        return binary(op, a, b)

    yield "x"
    for mode in ("bias", "max"):
        for delta in ("xor", "add", "sub", "or", None):
            yield lower(loop.expr, False, mode, delta)


def synthesize_avx2_dag(loop, stats=None):
    """Counterexample-guided finite sketch search, ordered by DAG cost."""

    def cost(root):
        nodes = order(root)
        return sum(isinstance(x, tuple) for x in nodes), len(nodes)

    samples = []
    symbols = [z.BitVec(k, loop.bits) for k in ["x", *loop.keys]]
    for candidate in sorted(dict.fromkeys(_candidates(loop)), key=cost):
        text = spec_module(loop, candidate)
        diff = loop.reference != spec_bv(loop, text)
        if any(z.is_true(z.simplify(z.substitute(diff, *row))) for row in samples):
            continue
        tm, options = bw.TermManager(), bw.Options()
        options.set(bw.Option.PRODUCE_MODELS, True)
        terms = solver.translate(tm, diff)
        query = bw.Bitwuzla(tm, options)
        deadline = time.monotonic() + 10
        query.configure_terminator(lambda: time.monotonic() >= deadline)
        query.assert_formula(terms[diff.get_id()])
        verdict = query.check_sat()
        if verdict == bw.Result.UNSAT:
            if stats is not None:
                stats.update(counterexamples=len(samples), verdict="UNSAT")
            return candidate
        require(verdict == bw.Result.SAT, "cegis_unknown")
        row = []
        for var in symbols:
            term = terms.get(var.get_id())
            num = int(query.get_value(term).value(10)) if term is not None else 0
            row.append((var, bv.bv(num, loop.bits)))
        require(z.is_true(z.simplify(z.substitute(diff, *row))), "invalid_counterexample")
        samples.append(row)
    raise Reject("no_equivalent_completion")


def _rank(loop, dag):
    def model(unroll):
        ops, _ = schedule(loop, dag, unroll)
        code = tune.assemble(ops)
        # tune.loop locates the ADD by its immediate (elements here).
        # Normalize the simulated cycles by actual 32-byte stores.
        cand = tune.Candidate(str(unroll), code, unroll * (256 // loop.bits))
        return tune.predict(cand, "RKL")["cycles"] / unroll, unroll, code

    choices = [1]
    try:
        schedule(loop, dag, 2)
    except Reject as exc:
        if str(exc) != "register_pressure":
            raise
    else:
        choices.append(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        return sorted(pool.map(model, choices))


def _certify(out, loop, dag, unroll, code):
    modules = proof_modules(loop, dag, unroll)
    shared.project(shared.UPSTREAM, out, modules)
    spec = (out / "src/Spec.antt").read_text()
    verify_spec(loop, spec)
    symbol = loop.symbol
    asm = f""".text
.p2align 6
.globl {symbol}
.hidden {symbol}
.type {symbol}, @function
{symbol}:
.byte {",".join(map(str, code))}
.size {symbol}, .-{symbol}
.section .note.GNU-stack,"",@progbits
"""
    subprocess.run(["as", "--64", "-o", "kernel.o"], cwd=out, input=asm, text=True, check=True)
    tune.wave4.check_object(out, code)
    subprocess.run(["ld", "-e", symbol, "kernel.o", "-o", "bench"], cwd=out, check=True)
    start = time.perf_counter()
    with redirect_stdout(sys.stderr):
        found = shared.check_linked(out, shared.UPSTREAM, symbol, code, bridge(loop), both=True)
    ms = (time.perf_counter() - start) * 1000
    front = (out / "antt.log").read_text()
    for name in ("Code", "Spec", "Proof", "Bridge"):
        require(
            re.search(
                rf"src/{name}\.antt: [1-9]\d* declaration\(s\) admitted, 0 rejected, 0 with holes", front
            ),
            "incomplete_" + name,
        )
    log = (out / "antt-core.log").read_text()
    verdicts = re.findall(r"axioms:\s*([^\n]+)", log)
    require(verdicts and all(x.strip() == "none" for x in verdicts), "untrusted_axioms")
    require(found.code == code and found.address % 64 == 0, "elf_mismatch")
    return dict(
        antt_ms=ms,
        axioms="none",
        spec_sha256=sha(spec.encode()),
        bridge_sha256=sha((out / "cache/Rattle.Bridge.oantt").read_bytes()),
        bridge_statement=json.loads((out / "verification.json").read_text())["bridge_statement"],
    )


def _build(out, loop):
    stats = {}
    start = time.perf_counter()
    dag = synthesize_avx2_dag(loop, stats)
    ranking = _rank(loop, dag)
    elapsed = (time.perf_counter() - start) * 1000
    cycles, unroll, code = ranking[0]
    proof = _certify(out, loop, dag, unroll, code)
    return dict(
        loop_sha256=loop.loop_sha256,
        abi_sig=loop.abi_sig,
        symbol=loop.symbol,
        bytes_hex=code.hex(),
        bytes_sha256=sha(code),
        unroll=unroll,
        synth_ms=elapsed,
        uica_rkl_cycles_per_32b=cycles,
        candidates={str(u): c for c, u, _ in ranking},
        cegis=stats,
        rattle=shared.proof.REV,
        **proof,
    )


# The private cache key authenticates metadata as well as bytes. A writer
# with access to the key or the verifier itself is outside this trust model.
def _private_key(directory, create):
    path = directory / ".key"
    if create and not path.exists():
        with tempfile.NamedTemporaryFile(dir=directory) as f:
            f.write(os.urandom(32))
            f.flush()
            try:
                os.link(f.name, path)
            except FileExistsError:
                pass
    require(path.is_file() and not path.is_symlink() and path.stat().st_mode & 0o077 == 0, "cache_key")
    key = path.read_bytes()
    require(len(key) == 32, "cache_key")
    return key


def _seal(entry, key):
    data = json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hmac.digest(key, data, "sha256").hex()


def _read_entry(path, loop):
    try:
        require(path.is_file() and not path.is_symlink(), "cache_file")
        entry = json.loads(path.read_bytes())
        require(isinstance(entry, dict), "cache_json")
        tag = entry.pop("tag")
        code = bytes.fromhex(entry["bytes_hex"])
        require(
            code
            and sha(code) == entry["bytes_sha256"]
            and entry["axioms"] == "none"
            and entry["loop_sha256"] == loop.loop_sha256
            and entry["symbol"] == loop.symbol
            and entry["abi_sig"] == loop.abi_sig
            and entry["rattle"] == shared.proof.REV
            and entry["cegis"]["verdict"] == "UNSAT"
            and hmac.compare_digest(tag, _seal(entry, _private_key(path.parent, False))),
            "cache_integrity",
        )
        return entry
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise Reject("cache_integrity") from exc


def synthesize(raw, symbol=None, *, cache_dir=None, artifacts=None):
    """Return a verified entry. A fresh optional artifacts directory retains cold proof files."""
    loop = lift_loop(raw, symbol)
    directory = Path(cache_dir or os.getenv("PARE_SYNTH_CACHE", "~/.cache/pare/synth")).expanduser()
    path = directory / (loop.loop_sha256 + ".json")
    if path.exists() or path.is_symlink():
        return _read_entry(path, loop)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if artifacts is None:
        with tempfile.TemporaryDirectory() as tmp:
            entry = _build(Path(tmp), loop)
    else:
        out = Path(artifacts).resolve()
        out.mkdir(parents=True)
        entry = _build(out, loop)
    tag = _seal(entry, _private_key(directory, True))
    with tempfile.NamedTemporaryFile(dir=directory) as f:
        f.write(json.dumps(dict(entry, tag=tag), indent=2).encode())
        f.flush()
        try:
            os.link(f.name, path)
        except FileExistsError:
            return _read_entry(path, loop)
    return entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ir", type=Path)
    parser.add_argument("--symbol", help="select a definition when the module contains several")
    parser.add_argument("--artifacts", type=Path, help="new output directory for a cold build")
    args = parser.parse_args()
    print(json.dumps(synthesize(args.ir.read_bytes(), args.symbol, artifacts=args.artifacts), indent=2))
