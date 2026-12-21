#!/usr/bin/env python3
"""LLVM 23 slice facts and speculative Vec capacity guards for x86-64 Rust.

A manifest is trusted input from the *same compilation*, never a type inferred
from a ptr/i64 pair. Entries are (zero-based pointer and length indices or
exact SSA names, element bytes). Only the dereferenceability pass mutates IR.
Capacity discovery describes a guarded fast path, never an unconditional edit.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import ctypes as ct
from functools import cache
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import z3 as z

if __package__:
    from . import pare_bce as bce
else:
    import pare_bce as bce

llvm, require, Reject = bce.llvm, bce.require, bce.Reject
ISIZE_MAX = (1 << 63) - 1
PASSES = "loop-vectorize,instcombine,simplifycfg"


def _read(source):
    return source if isinstance(source, bytes) else Path(source).read_bytes()


@cache
def _api():
    a = bce.api()
    p, u, s, size, u64 = llvm.P, llvm.U, ct.c_char_p, ct.c_size_t, ct.c_uint64

    def bind(names, result, *args):
        for name in names.split():
            f = getattr(a, "LLVM" + name)
            f.restype, f.argtypes = result, args
            setattr(a, name, f)

    bind("GetAllocatedType IsAAllocaInst GetModuleContext PrintModuleToString "
         "CreateBuilderInContext GetErrorMessage", p, p)
    bind("GetEnumAttributeValue", u64, p)
    bind("CreateStringAttribute", p, p, s, u, s, u)
    bind("AddAttributeAtIndex", None, p, u, p)
    bind("LookupIntrinsicID", u, s, size)
    bind("GetIntrinsicDeclaration", p, p, u, p, size)
    bind("ConstInt", p, p, u64, u)
    bind("PositionBuilderBefore", None, p, p)
    bind("BuildMul", p, p, p, p, s)
    bind("CreateOperandBundle", p, s, size, p, u)
    bind("BuildCallWithOperandBundles", p, p, p, p, p, u, p, u, s)
    bind("DisposeBuilder DisposeOperandBundle DisposeErrorMessage DisposeTargetMachine "
         "DisposePassBuilderOptions", None, p)
    bind("InitializeX86TargetInfo InitializeX86Target InitializeX86TargetMC "
         "InitializeX86AsmPrinter InitializeX86AsmParser", None)
    bind("GetHostCPUName GetHostCPUFeatures CreatePassBuilderOptions", p)
    bind("GetTargetFromTriple", u, s, p, p)
    bind("CreateTargetMachine", p, p, s, s, s, u, u, u)
    bind("RunPassesOnFunction", p, p, s, p, p)
    return a


def _attr(fn, arg, key):
    a = _api()
    kind = a.GetEnumAttributeKindForName(key.encode(), len(key))
    require(kind, "unknown_attribute")
    return a.GetEnumAttributeAtIndex(fn.ref, fn.params.index(arg) + 1, kind)


def _pair(fn, pi, ni, size):
    def index(key):
        if type(key) is int:
            require(0 <= key < len(fn.params), "argument_index")
            return key
        require(isinstance(key, str), "argument_name")
        return [v.local for v in fn.params].index("%" + key.removeprefix("%"))

    i, j = index(pi), index(ni)
    ptr, length = fn.params[i], fn.params[j]
    require(j == i + 1 and ptr.ty == "ptr" and length.ty == "i64", "slice_abi")
    require(type(size) is int and size in (1, 2, 4, 8), "element_size")
    require(_attr(fn, ptr, "nonnull") and _attr(fn, ptr, "noundef")
            and _attr(fn, length, "noundef") and not _attr(fn, ptr, "sret"), "slice_attrs")
    align = _attr(fn, ptr, "align")
    require((_api().GetEnumAttributeValue(align) if align else 1) >= size, "alignment")
    return ptr, length, size


def _manifest(fn, rows):
    pairs, seen = [], set()
    for row in rows:
        require(isinstance(row, (tuple, list)) and len(row) == 3, "manifest_entry")
        p, n, size = _pair(fn, *row)
        require(p not in seen and n not in seen, "ambiguous_slice")
        seen.update((p, n))
        pairs.append((p, n, size))
    return pairs


def _prove(bad, timeout):
    require(timeout > 0, "solver_budget")
    used, ms = bce.solver.solve("both", bad, [], timeout)
    smt = z.SolverFor("QF_BV")
    smt.add(bad)
    return dict(status="proved_unsat", solver=used, ms=round(ms, 3),
                formula_sha256=hashlib.sha256(smt.sexpr().encode()).hexdigest())


def _fixed_extent(fn, layout, ptr):
    a = _api()
    if ptr.op == "param":
        attr = _attr(fn, ptr, "dereferenceable")
        require(attr, "unproved_pointer")
        return "parameter", a.GetEnumAttributeValue(attr)
    if a.IsAAllocaInst(ptr.ref):
        require(ptr.bb == fn.entry and ptr.args[0].num == 1, "dynamic_alloca")
        # An alloca with lifetime markers can be dead at the insertion point.
        for body in fn.blocks.values():
            for v in body:
                if v.op == "call" or a.IsAInvokeInst(v.ref):
                    name = llvm.name(a.GetCalledValue(v.ref))
                    require(not name.startswith(("llvm.lifetime.", "llvm.stackrestore")), "lifetime")
        kind, ty = "alloca", a.GetAllocatedType(ptr.ref)
    else:
        require(a.IsAGlobalVariable(ptr.ref) and a.GetLinkage(ptr.ref) in (8, 9),
                "nonlocal_global")
        layout.address(ptr)  # Reject external, mutable, TLS and comdat storage.
        kind, ty = "global", a.GlobalGetValueType(ptr.ref)
    require(a.GetTypeKind(ty) == layout.ARRAY, "not_array")
    return kind, layout.size(ty)


def _extent_proof(fn, layout, p, n, size, pairs, timeout):
    """Place at entry, just after an alloca, or on a checked entry edge.

    Never move a parameter fact past a possibly freeing call. The widened
    product must fit isize and equal the *actual* wrapping i64 bundle operand.
    """
    require(p.ty == "ptr" and type(size) is int and size in (1, 2, 4, 8), "pointer_or_size")
    entry = fn.blocks[fn.entry]
    before = entry[entry.index(p) + 1] if p.bb == fn.entry else entry[0]
    while before.op == "phi":
        before = entry[entry.index(before) + 1]
    if type(n) is int:
        require(0 <= n <= ISIZE_MAX, "length_range")
        length = z.BitVecVal(n, 64)
    else:
        require(n in fn.params and n.ty == "i64" and _attr(fn, n, "noundef"), "length_abi")
        length = z.BitVec("len", 64)
    product = z.ZeroExt(64, length) * size
    premises = []
    if (p, n, size) in pairs:
        source = "mir_slice"
        # The extractor provides both Rust validity premises. The solver
        # checks the conversion to the LLVM operand, including overflow.
        extent = z.BitVec("valid_bytes", 128)
        premises.extend([z.ULE(length, ISIZE_MAX // size), z.ULE(product, extent)])
    else:
        source, extent = _fixed_extent(fn, layout, p)
        require(0 < extent <= ISIZE_MAX, "invalid_extent")
        if type(n) is not int:
            # Accept a direct unsigned entry test with a unique success edge.
            require(not any(v.op == "call" for v in entry), "entry_call")
            for dst in fn.succ[fn.entry]:
                if fn.pred[dst] != [fn.entry]:
                    continue
                pred, x, y = bce.comparison(fn, fn.entry, dst)
                if y is n:
                    pred, x, y = bce.SWAP[pred], y, x
                if x is n and y.num is not None and pred in ("ult", "ule"):
                    premises.append(bce.bv.compare(pred, length, z.BitVecVal(y.num, 64)))
                    before = next(v for v in fn.blocks[dst] if v.op != "phi")
                    break
            require(premises, "unbounded_length")
    bad = z.Or(z.UGT(product, extent), z.UGT(product, ISIZE_MAX),
               z.ZeroExt(64, length * size) != product)
    proof = _prove(z.And(*premises, bad), timeout)
    site = dict(function=fn.symbol, pointer=p.local or "@" + llvm.name(p.ref),
                length=n if type(n) is int else n.local, elem_size=size,
                block=before.bb, source=source, proof=proof)
    return site, before, p, n


def _resolve(fn, token):
    if token.startswith("@"):
        # Only globals actually used by the function are candidates.
        for body in fn.blocks.values():
            for v in body:
                for arg in v.args:
                    if _api().IsAGlobalVariable(arg.ref) and llvm.name(arg.ref) == token[1:]:
                        return arg
    else:
        for v in fn.values.values():
            if v.local == "%" + token.removeprefix("%"):
                return v
    raise Reject("unknown_value")


def _candidates(fn, pairs):
    """Use loop shape only to select work. It never establishes a memory fact."""
    cfg = bce.CFG(fn)
    seen = set()
    for loop in cfg.loops():
        exits = [b for b in loop.blocks if any(d not in loop.blocks for d in fn.succ[b])]
        if len(exits) < 2:
            continue
        body = [v for b in loop.blocks for v in fn.blocks[b]]
        for v in body:
            if v.op != "load" or v.ty not in bce.TYPES:
                continue
            addr = v.args[0]
            base = addr.args[0] if addr.op == "gep" else addr
            if base.op == "phi" and base.bb == loop.header:
                base = base.incoming[loop.pre]
            for p, n, size in pairs:
                if base is p and p not in seen:
                    seen.add(p)
                    yield p, n, size
            if base in seen or addr.op != "gep" or len(addr.args) not in (2, 3):
                continue
            for iv in bce.inductions(cfg, loop):
                if iv.phi is not addr.args[-1] or iv.step != 1 or iv.init.num != 0:
                    continue
                for _, _, pred, n in bce.exits(cfg, loop, iv):
                    if pred in ("ne", "ult") and n.ty == "i64":
                        yield base, n.num if n.num is not None else n, bce.bv.width(v.ty) // 8


def _discover(mod, raw, function, ptr, length, elem_size, mir_slices, timeout_ms):
    a, layout = _api(), bce.Layout(mod, raw)
    todo, rejected = [], []
    if isinstance(mir_slices, (Path, str)):
        mir_slices = json.loads(Path(mir_slices).read_text())
    digest = hashlib.sha256(raw).hexdigest()
    if isinstance(mir_slices, dict) and mir_slices.get("schema") == "pare.mir_slices.v1":
        require(mir_slices.get("input_sha256") == digest, "stale_manifest")
        mir_slices = mir_slices["mir_slices"]
    if mir_slices is None:
        mir_slices = {}
    require(isinstance(mir_slices, dict), "manifest_format")
    if function:
        symbols = [function]
    elif mir_slices:
        symbols = sorted(mir_slices)
    else:
        symbols = [llvm.name(f) for f in llvm.walk(a.GetFirstFunction(mod), a.GetNextFunction)
                   if a.GetFirstBasicBlock(f)]
    for symbol in symbols:
        try:
            fn = llvm.Function(mod, symbol)
            pairs = _manifest(fn, mir_slices.get(symbol, ()))
            if ptr is not None:
                require(function and length is not None, "explicit_function_required")
                items = [(_resolve(fn, ptr), length if type(length) is int else _resolve(fn, length),
                          elem_size)]
            else:
                items = _candidates(fn, pairs)
            seen = set()
            for p, n, size in items:
                if (p, n, size) in seen:
                    continue
                seen.add((p, n, size))
                try:
                    todo.append(_extent_proof(fn, layout, p, n, size, pairs, timeout_ms))
                except bce.ERRORS as e:
                    rejected.append(dict(function=symbol, reason=str(e)))
        except bce.ERRORS as e:
            rejected.append(dict(function=symbol, reason=str(e)))
    return dict(schema="pare.inline_vec.v1", input_sha256=digest,
                sites=[site for site, *_ in todo], diagnostics=rejected), todo


def prove_deref_inline_vec(ir_path_or_bytes, function=None, ptr=None, length=None, elem_size=1,
                           *, mir_slices=None, timeout_ms=500):
    """Return a JSON plan. Specify a named pointer/length or scan early-exit loops."""
    raw = _read(ir_path_or_bytes)
    with llvm.module(raw) as mod:
        return _discover(mod, raw, function, ptr, length, elem_size, mir_slices, timeout_ms)[0]


def _inject(mod, todo):
    a, p = _api(), llvm.P
    ctx = a.GetModuleContext(mod)
    i64 = a.IntTypeInContext(ctx, 64)
    true = a.ConstInt(a.IntTypeInContext(ctx, 1), 1, 0)
    assume = a.GetIntrinsicDeclaration(mod, a.LookupIntrinsicID(b"llvm.assume", 11), None, 0)
    builder = a.CreateBuilderInContext(ctx)
    try:
        for site, before, ptr, n in todo:
            a.PositionBuilderBefore(builder, before.ref)
            length = a.ConstInt(i64, n, 0) if type(n) is int else n.ref
            if site["elem_size"] != 1:
                length = a.BuildMul(builder, length, a.ConstInt(i64, site["elem_size"], 0),
                                    b"pare.bytes")
            tag = b"dereferenceable"
            bundle = a.CreateOperandBundle(tag, len(tag), (p * 2)(ptr.ref, length), 2)
            try:
                a.BuildCallWithOperandBundles(builder, a.GlobalGetValueType(assume), assume,
                                              (p * 1)(true), 1, (p * 1)(bundle), 1, b"")
            finally:
                a.DisposeOperandBundle(bundle)
    finally:
        a.DisposeBuilder(builder)
    _verify(mod)


def _verify(mod):
    a, err = _api(), llvm.P()
    try:
        if a.VerifyModule(mod, 2, ct.byref(err)):
            raise Reject(ct.string_at(err).decode())
    finally:
        if err:
            a.DisposeMessage(err)


def _text(ref):
    try:
        return ct.string_at(ref)
    finally:
        _api().DisposeMessage(ref)


def _host_machine():
    a, target, err = _api(), llvm.P(), llvm.P()
    triple = b"x86_64-unknown-linux-gnu"
    a.InitializeX86TargetInfo()
    a.InitializeX86Target()
    a.InitializeX86TargetMC()
    a.InitializeX86AsmPrinter()
    a.InitializeX86AsmParser()
    if a.GetTargetFromTriple(triple, ct.byref(target), ct.byref(err)):
        raise Reject(_text(err).decode())
    machine = a.CreateTargetMachine(target, triple, _text(a.GetHostCPUName()),
                                    _text(a.GetHostCPUFeatures()), 3, 2, 0)
    require(machine, "target_machine")
    return machine


def _small_switches(fn):
    # The vectorizer can predicate a few comparisons, but not a switch.
    # lower-switch runs on a whole function. Avoid expanding unrelated
    # dispatch tables, even when one exit happens to fit.
    switches = [body[-1] for body in fn.blocks.values() if body[-1].op == "switch"]
    return bool(switches) and all(
        v.args[0].ty == "i8" and 2 <= len(v.cases) <= 4
        and len(set(fn.succ[v.bb][1:])) == 1 for v in switches)


def _optimize(mod, functions, passes, prefer_width=None):
    a, machine = _api(), _host_machine()
    options = a.CreatePassBuilderOptions()
    try:
        for symbol in sorted(functions):
            fn = a.GetNamedFunction(mod, symbol.encode())
            if prefer_width is not None:
                require(prefer_width in (128, 256), "vector_width")
                key, width = b"prefer-vector-width", str(prefer_width).encode()
                attr = a.CreateStringAttribute(a.GetModuleContext(mod), key, len(key),
                                               width, len(width))
                a.AddAttributeAtIndex(fn, -1, attr)
            pipeline = passes
            if passes == PASSES and _small_switches(llvm.Function(mod, symbol)):
                pipeline = "lower-switch," + passes
            error = a.RunPassesOnFunction(fn, pipeline.encode(), machine, options)
            if error:
                msg = a.GetErrorMessage(error)
                try:
                    raise Reject(ct.string_at(msg).decode())
                finally:
                    a.DisposeErrorMessage(msg)
        _verify(mod)
    finally:
        a.DisposePassBuilderOptions(options)
        a.DisposeTargetMachine(machine)


def apply_inline_vec(ir_path_or_bytes, function=None, ptr=None, length=None, elem_size=1, *,
                     mir_slices=None, timeout_ms=500, passes=PASSES, prefer_width=None):
    """Return (verified IR bytes, plan). Reprove on this module before inserting."""
    raw = _read(ir_path_or_bytes)
    with llvm.module(raw) as mod:
        plan, todo = _discover(mod, raw, function, ptr, length, elem_size, mir_slices, timeout_ms)
        if not todo:
            return raw, plan
        _inject(mod, todo)
        functions = {site["function"] for site in plan["sites"]}
        if passes:
            _optimize(mod, functions, passes, prefer_width)
        return _text(_api().PrintModuleToString(mod)), plan


def compile_mir(crate_dir_or_rs):
    """Produce MIR and IR together, with argument identity recorded by rustc.

    Cargo builds use a disposable target directory, offline and locked. A
    workspace member can be selected by passing its directory or Cargo.toml.
    """
    path = Path(crate_dir_or_rs).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        mir, ir = Path(tmp) / "input.mir", Path(tmp) / "input.ll"
        if path.suffix == ".rs":
            cmd = ["rustc", "--crate-type=lib", "--edition=2021", str(path)]
        else:
            manifest = path if path.name == "Cargo.toml" else path / "Cargo.toml"
            cmd = ["cargo", "rustc", "--offline", "--locked", "--release", "--lib",
                   "--manifest-path", str(manifest), "--target-dir", tmp, "--"]
        subprocess.run(cmd + ["-Copt-level=3", "-Ccodegen-units=1", "-Ctarget-cpu=native",
                              "-Cdebuginfo=2", f"--emit=mir={mir},llvm-ir={ir}"],
                       check=True, cwd=tmp)
        return mir.read_text(), ir.read_bytes()


def _slice_size(ty):
    m = re.fullmatch(r"&(?:mut )?(?:str|\[[ui](8|16|32|64|size)\])", ty)
    if m:
        return 8 if m[1] == "size" else int(m[1] or 8) // 8


def _signatures(mir):
    result = defaultdict(list)
    for match in re.finditer(r"^fn (.+?)\((.*)\) -> .* \{$", mir, re.M):
        name, args = match.groups()
        # Keep even unsupported overloads when checking for ambiguity.
        result[name.split("::")[-1]].append(args.split(", "))
    return result


def _match_signature(fn, args, body, scope, variables):
    """Only the full flattened ABI. Never guess offsets past elided arguments."""
    index = int(bool(fn.params and _attr(fn, fn.params[0], "sret")))
    rows = []
    for pos, arg in enumerate(args, 1):
        require(arg.startswith(f"_{pos}: "), "mir_parameter")
        ty = arg.split(": ", 1)[1]
        size = _slice_size(ty)
        if size:
            p, n, _ = _pair(fn, index, index + 1, size)
            # Both fragments must refer to the same formal of this definition,
            # not an inlined frame, another slice, a local, or a raw pointer.
            entries = variables[scope, pos]
            require(len(entries) == 1, "ambiguous_debug_argument")
            var, dtype = entries[0]
            require(dtype == ty, "debug_type")
            for v, offset in [(p, 0), (n, 64)]:
                marker = (f"#dbg_value({v.ty} {v.local}, !{var}, "
                          f"!DIExpression(DW_OP_LLVM_fragment, {offset}, 64),")
                require(marker in body, "debug_fragment")
            rows.append((index, index + 1, size))
            index += 2
        else:
            scalar = re.fullmatch(r"[iu](8|16|32|64|size)|bool", ty)
            require(scalar, "unsupported_mir_type")
            width = "64" if scalar[1] == "size" else scalar[1] or "1"
            require(fn.params[index].ty == "i" + width, "scalar_abi")
            index += 1
    require(index == len(fn.params), "abi_arity")
    return rows


def match_mir_slice_facts(mir, raw):
    """Match paired, compiler-generated artifacts. Ambiguity loses coverage.

    Debug records corroborate parameter identity, they do not confer validity.
    Text MIR alone has no reliable LLVM linkage or ABI-lowering information.
    """
    signatures = _signatures(mir)
    text = raw.decode()
    # Require an integer primitive of the right size behind data_ptr.
    # A user-defined type may have the same short name as a Rust primitive.
    primitives = dict(re.findall(r'^!(\d+) = !DIBasicType\(name: "[ui](?:size|8|16|32|64)", '
                                 r'size: (\d+),', text, re.M))
    pointers = dict(re.findall(r'^!(\d+) = !DIDerivedType\(tag: DW_TAG_pointer_type, '
                               r'baseType: !(\d+), size: 64,', text, re.M))
    elements = dict(re.findall(r'^!\d+ = !DIDerivedType\(tag: DW_TAG_member, name: "data_ptr", '
                               r'scope: !(\d+), .*?baseType: !(\d+), size: 64,', text, re.M))
    types = dict(re.findall(r'^!(\d+) = !DICompositeType\(tag: DW_TAG_structure_type, '
                            r'name: "([^"]+)", .*?size: 128, align: 64,', text, re.M))
    variables = defaultdict(list)
    for var, pos, scope, ty in re.findall(
            r'^!(\d+) = !DILocalVariable\(name: "[^"]+", arg: (\d+), scope: !(\d+), '
            r'.*?type: !(\d+)[,)]', text, re.M):
        dtype = types.get(ty)
        bits = primitives.get(pointers.get(elements.get(ty)))
        if not dtype or not bits or _slice_size(dtype) != int(bits) // 8:
            dtype = None
        variables[scope, int(pos)].append((var, dtype))
    names = dict(re.findall(r'^!(\d+) = distinct !DISubprogram\(name: "(\w+)"', text, re.M))
    result = {}
    with llvm.module(raw) as mod:
        for match in re.finditer(r"^define [^\n]*?@([-\w.$]+)\([^\n]*!dbg !(\d+)[^\n]* \{$",
                                 text, re.M):
            symbol, scope = match.groups()
            candidates = signatures.get(names.get(scope), [])
            if len(candidates) != 1 or not any("&" in arg for arg in candidates[0]):
                continue
            try:
                fn = llvm.Function(mod, symbol)
                end = text.index("\n}", match.end())
                rows = _match_signature(fn, candidates[0], text[match.end():end], scope, variables)
                if rows:
                    result[symbol] = rows
            except bce.ERRORS:
                continue
    return result


def extract_mir_slice_facts(crate_dir_or_rs):
    """Return a manifest scoped to this build. Do not reuse across compilations."""
    return match_mir_slice_facts(*compile_mir(crate_dir_or_rs))


# Only direct symbols are hints. The proof does not trust the callee's name
# or semantics. It shows that the *whole edge* to that block is dead.
_GROW = re.compile(r"(?:RawVec(?:Inner)?|raw_vec).*grow_one|^grow_one$")
_PUSH = re.compile(r"(?:alloc.*vec.*Vec|^Vec)(?:.*4push(?:17h|[A-Z]|$)|::push$)")


def _grow_calls(fn):
    a = _api()
    for b, body in fn.blocks.items():
        for v in body:
            if v.op == "call" or a.IsAInvokeInst(v.ref):
                name = llvm.name(a.GetCalledValue(v.ref))
                if _GROW.search(name) or _PUSH.search(name):
                    yield b, v, name


def _capacity_test(fn, cold):
    require(len(fn.pred[cold]) == 1, "shared_grow")
    check, = fn.pred[cold]
    pred, x, y = bce.comparison(fn, check, cold)
    require(pred == "eq" and x.ty == "i64", "capacity_test")
    return check, x, y


def _capacity_proof(init, cap, count, timeout):
    """Induct over k completed iterations. At most k pushes could have run."""
    start, limit, n, k, length = z.BitVecs("initial cap n k length", 64)
    assumptions = [z.ULE(start, limit), n != 0, z.ULE(n, limit - start)]
    for value, symbol in [(init, start), (cap, limit), (count, n)]:
        if value.num is not None:
            assumptions.append(symbol == value.num)
    guard = z.And(*assumptions)
    # Reject an impossible specialization, including overflowing literals.
    feasible = z.SolverFor("QF_BV")
    feasible.set(timeout=timeout)
    feasible.add(guard)
    require(feasible.check() == z.sat, "dead_capacity_guard")

    # Use remaining iterations as the induction variable. This avoids
    # ever forming initial + count in wrapping arithmetic. At k < n,
    # remaining = n-k is positive and decrements on every backedge.
    left, room = z.BitVecs("remaining room", 64)
    # Invariant: current <= limit, remaining <= room = limit-current.
    # Prove the subtraction identity and the order step independently.
    base = z.And(guard, z.Or(z.UGT(start, limit), z.UGT(n, limit - start)))
    safety = z.And(z.ULE(length, limit), limit - length != 0,
                   z.Or(z.UGE(length, limit), z.ULE(length + 1, length),
                        z.UGT(length + 1, limit), limit - (length + 1) != (limit - length) - 1))
    step = z.And(z.ULE(left, room), left != 0,
                 z.Or(room == 0, z.UGT(left - 1, room - 1), z.UGT(left - 1, room)))
    trip = z.And(z.ULT(k, n),
                 z.Or(z.ULE(k + 1, k), n - k == 0,
                      n - (k + 1) != (n - k) - 1,
                      (k + 1 != n) != z.ULT(k + 1, n)))
    return _prove(z.Or(base, safety, step, trip), timeout)


def _push_site(cfg, loop, call, timeout):
    fn = cfg.fn
    cold, grow, _ = call
    check, x, y = _capacity_test(fn, cold)
    require(check in loop.blocks and len(loop.latches) == 1, "noncanonical_loop")
    latch, = loop.latches
    require(check in cfg.dom[latch] and grow.op == "call", "conditional_or_opaque_push")
    fast, = [b for b in fn.succ[check] if b != cold]
    require(fn.succ[cold] == [fast] and fast in loop.blocks, "grow_join")
    for b in loop.blocks:
        for v in fn.blocks[b]:
            if v is grow:
                continue
            if v.op == "call":
                require(bce.intrinsic(v).startswith(("llvm.dbg.", "llvm.lifetime.",
                                                     "llvm.assume")), "possible_mutator")
            else:
                require(v.op in bce.PURE | {"phi", "br", "load", "store"}, "loop_effect")
                if v.op in ("load", "store"):
                    v.memory_check()

    ivs = list(bce.inductions(cfg, loop))
    lengths = [iv for iv in ivs if iv.phi in (x, y) and iv.step == 1]
    require(len(lengths) == 1, "length_recurrence")
    length, = lengths
    cap = x if y is length.phi else y
    require(cfg.available(cap, loop.pre), "non_dominating_capacity")
    trials = []
    for iv in ivs:
        if iv is length or iv.step != 1 or iv.init.num != 0 or iv.phi.ty != "i64":
            continue
        for b, value, pred, bound in bce.exits(cfg, loop, iv):
            if b == latch and value is iv.updates[latch] and pred in ("ult", "ne"):
                trials.append(bound)
    require(len(trials) == 1, "trip_count")
    count, = trials
    # No inferred Vec layout, speculative reloads or unstated alias facts.
    # Restrict the fast path to stable SSA inputs and a single item write.
    for v in (length.init, cap, count):
        require(v.num is not None or v.op == bce.FREEZE or
                v.op == "param" and _attr(fn, v, "noundef"), "unstable_guard")
    require(len({v for v in (length.init, cap, count) if v.num is None}) ==
            sum(v.num is None for v in (length.init, cap, count)), "correlated_guard")
    stores = [v for b in loop.blocks for v in fn.blocks[b] if v.op == "store"]
    require(len(stores) <= 1, "multiple_stores")
    if stores:
        addr = stores[0].args[1]
        require(addr.op == "gep" and addr.args[-1] is length.phi and
                fast in cfg.dom[stores[0].bb], "unrecognized_store")

    def token(v):
        return v.local if v.num is None else v.num

    proof = _capacity_proof(length.init, cap, count, timeout)
    return dict(kind="vec_push_guard", function=fn.symbol, header=loop.header,
                preheader=loop.pre, check=check, grow=cold, keep=fast,
                guard=dict(initial=token(length.init), capacity=token(cap), count=token(count),
                           predicate="count != 0 && initial <= capacity && count <= capacity - initial"),
                proof=proof)


def discover_vec_push_loops(ir_path_or_bytes, *, timeout_ms=1000):
    """Count raw calls, single-entry innermost loops, and certified guards separately."""
    raw = _read(ir_path_or_bytes)
    a = _api()
    sites, diagnostics = [], []
    stats = dict(calls=0, loops=0, capacity_loops=0, proved=0, skipped_functions=0)
    with llvm.module(raw) as mod:
        for f in llvm.walk(a.GetFirstFunction(mod), a.GetNextFunction):
            if not a.GetFirstBasicBlock(f):
                continue
            symbol = llvm.name(f)
            try:
                fn = llvm.Function(mod, symbol)
                calls = list(_grow_calls(fn))
                if not calls:
                    continue
                stats["calls"] += len(calls)
                cfg = bce.CFG(fn)
                for loop in cfg.loops():
                    found = [c for c in calls if c[0] in loop.blocks]
                    if not found:
                        continue
                    stats["loops"] += 1
                    for cold, _, _ in found:
                        try:
                            if _capacity_test(fn, cold)[0] in loop.blocks:
                                stats["capacity_loops"] += 1
                                break
                        except Reject:
                            pass
                    try:
                        require(len(found) == 1, "multiple_pushes")
                        sites.append(_push_site(cfg, loop, found[0], timeout_ms))
                    except bce.ERRORS as exc:
                        diagnostics.append(dict(function=symbol, header=loop.header, reason=str(exc)))
            except bce.ERRORS as exc:
                stats["skipped_functions"] += 1
                diagnostics.append(dict(function=symbol, reason=str(exc)))
    stats["proved"] = len(sites)
    return dict(schema="pare.vec_push.v1", input_sha256=hashlib.sha256(raw).hexdigest(),
                stats=stats, sites=sites, diagnostics=diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--mode", choices=["mir", "push", "prove", "apply"], default="prove")
    parser.add_argument("--mir-slices", type=Path, help="trusted manifest from this exact build")
    parser.add_argument("--output", "-o", type=Path, help="paired IR (mir) or verified IR (apply)")
    parser.add_argument("--prefer-width", type=int, choices=(128, 256),
                        help="optional LLVM vector width preference in bits")
    parser.add_argument("--function")
    parser.add_argument("--ptr")
    parser.add_argument("--length")
    parser.add_argument("--elem-size", type=int, default=1)
    args = parser.parse_args()
    if args.output and args.output.resolve() == args.source.resolve():
        parser.error("choose a separate output path")
    if args.mode == "mir":
        mir, raw = compile_mir(args.source)
        result = dict(schema="pare.mir_slices.v1", input_sha256=hashlib.sha256(raw).hexdigest(),
                      mir_slices=match_mir_slice_facts(mir, raw))
        if args.output:
            args.output.write_bytes(raw)
    elif args.mode == "push":
        result = discover_vec_push_loops(args.source)
    else:
        length = int(args.length) if args.length and args.length.isdecimal() else args.length
        opts = dict(function=args.function, ptr=args.ptr, length=length,
                    elem_size=args.elem_size, mir_slices=args.mir_slices)
        if args.mode == "apply":
            if not args.output:
                parser.error("apply requires a separate output path")
            out, result = apply_inline_vec(args.source, prefer_width=args.prefer_width, **opts)
            args.output.write_bytes(out)
        else:
            result = prove_deref_inline_vec(args.source, **opts)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
