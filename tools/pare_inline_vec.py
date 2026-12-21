#!/usr/bin/env python3
"""LLVM 23 slice facts and speculative Vec capacity guards for x86-64 Rust.

A manifest is trusted input from the *same compilation*, never a type inferred
from a ptr/i64 pair. Entries are (zero-based pointer and length indices or
exact SSA names, element bytes). Only the dereferenceability pass mutates IR.
Capacity discovery describes a guarded fast path, never an unconditional edit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import ctypes as ct
from functools import cache, lru_cache
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from time import perf_counter_ns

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
    bind("StripModuleDebugInfo", u, p)
    bind("SetValueName2", None, p, s, size)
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


def _slice_proof(size, timeout):
    # Rust slice validity supplies the extent and isize bound. The two
    # solvers check that the wrapping i64 bundle expresses it exactly.
    length = z.BitVec("len", 64)
    product = z.ZeroExt(64, length) * size
    extent = z.BitVec("valid_bytes", 128)
    bad = z.Or(z.UGT(product, extent), z.UGT(product, ISIZE_MAX),
               z.ZeroExt(64, length * size) != product)
    return _prove(z.And(z.ULE(length, ISIZE_MAX // size), z.ULE(product, extent), bad), timeout)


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
        proof = _slice_proof(size, timeout)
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


def bind_mir_slice_manifest(ir_path_or_bytes, mir_slices):
    """Bind a MIR slice-fact dict to the exact SHA-256 digest of its LLVM IR."""
    raw = _read(ir_path_or_bytes)
    require(isinstance(mir_slices, dict), "manifest_format")
    return dict(
        schema="pare.mir_slices.v1",
        input_sha256=hashlib.sha256(raw).hexdigest(),
        mir_slices=mir_slices,
    )


def _discover(mod, raw, function, ptr, length, elem_size, mir_slices, timeout_ms):
    a, layout = _api(), bce.Layout(mod, raw)
    todo, rejected = [], []
    digest = hashlib.sha256(raw).hexdigest()
    if mir_slices is None:
        mir_slices = {}
    else:
        if isinstance(mir_slices, (Path, str)):
            mir_slices = json.loads(Path(mir_slices).read_text())
        # I1 soundness: NEVER accept an unbound plain-dict manifest; ALWAYS
        # require schema + exact IR SHA-256 binding to prevent cross-build reuse.
        require(
            isinstance(mir_slices, dict) and mir_slices.get("schema") == "pare.mir_slices.v1",
            "unbound_manifest",
        )
        require(
            isinstance(mir_slices.get("input_sha256"), str)
            and mir_slices.get("input_sha256") == digest,
            "stale_manifest",
        )
        mir_slices = mir_slices.get("mir_slices")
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


def _host_machine(*, live=False):
    a, target, err = _api(), llvm.P(), llvm.P()
    triple = b"x86_64-unknown-linux-gnu"
    a.InitializeX86TargetInfo()
    a.InitializeX86Target()
    a.InitializeX86TargetMC()
    a.InitializeX86AsmPrinter()
    a.InitializeX86AsmParser()
    if a.GetTargetFromTriple(triple, ct.byref(target), ct.byref(err)):
        raise Reject(_text(err).decode())
    # Live IR carries rustc's per-function features. Never add host features.
    cpu = b"x86-64" if live else _text(a.GetHostCPUName())
    features = b"" if live else _text(a.GetHostCPUFeatures())
    machine = a.CreateTargetMachine(target, triple, cpu, features, 3, 2, 0)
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


def _optimize(mod, functions, passes, prefer_width=None, *, live=False, audit=None):
    a, machine = _api(), _host_machine(live=live)
    options = a.CreatePassBuilderOptions()
    try:
        for symbol in sorted(functions):
            start = perf_counter_ns()
            fn = a.GetNamedFunction(mod, symbol.encode())
            if audit is not None:
                prefer_width = audit[symbol]["prefer_width"]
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
            if audit is not None:
                audit[symbol]["inline_vec_ns"] += perf_counter_ns() - start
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
        functions = {site["function"] for site in plan["sites"]}

        def counts(symbol):
            return _vectors(llvm.printed(_api().GetNamedFunction(mod, symbol.encode())))

        before = {f: counts(f) for f in functions}
        _inject(mod, todo)
        if passes:
            _optimize(mod, functions, passes, prefer_width)
            winners = {f for f in functions if all(y > x for x, y in zip(before[f], counts(f)))}
            if winners != functions:
                plan["sites"] = [s for s in plan["sites"] if s["function"] in winners]
                if not winners:
                    return raw, plan
                # Replay only successful functions on the pristine input.
                with llvm.module(raw) as clean:
                    _, items = _discover(clean, raw, function, ptr, length, elem_size,
                                         mir_slices, timeout_ms)
                    items = [item for item in items if item[0]["function"] in winners]
                    require(len(items) == len(plan["sites"]), "incomplete_replay")
                    _inject(clean, items)
                    _optimize(clean, winners, passes, prefer_width)
                    return _text(_api().PrintModuleToString(clean)), plan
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
                              "-Cdebuginfo=2", "-Zmir-include-spans=yes", f"--emit=mir={mir},llvm-ir={ir}"],
                       check=True, cwd=tmp)
        return mir.read_text(), ir.read_bytes()


def _slice_size(ty):
    m = re.fullmatch(r"&(?:mut )?(?:str|\[([ui](?:8|16|32|64|size)|f(?:32|64))\])", ty)
    if m:
        return 8 if (m[1] or "").endswith("size") else int((m[1] or "u8")[1:]) // 8


@lru_cache(maxsize=1)
def _signatures(mir):
    """MIR sometimes shortens paths or prints <impl at file:span>. Retain
    the path, receiver and rustc source locations of the original bindings.
    """
    result = defaultdict(list)
    for m in re.finditer(r"^fn (.+?)\((_[1-9]\d*: .*?)?\) -> .* \{$", mir, re.M):
        path, args = m.groups()
        end = mir.find("\n}", m.end())
        body = mir[m.end():end] if end != -1 else ""
        args = dict(re.findall(r"(?:^|, )_(\d+): (.*?)(?=, _\d+: |$)", args or ""))
        names = defaultdict(list)
        for name, slot, file, line in re.findall(
                r"^ +debug (\w+) => _(\d+);(?: +// in scope \d+ at (.*?):(\d+):\d+: .*)?$",
                body, re.M):
            names[name].append((slot, file, line))
        result[path.rsplit("::", 1)[-1]].append((path, args, names, body))
    return result


def _field(node, key, default=None):
    m = re.search(r"(?:\(|, )" + key + r': (?:"([^"]*)"|!?([^,)]+))', node)
    return (m[1] if m[1] is not None else m[2]) if m else default


def _debug_info(text):
    nodes = dict(re.findall(r"^!(\d+) = ((?:distinct )?![^\n]+)", text, re.M))

    def node(idx):
        return nodes.get(idx, "")

    def root(scope):
        for _ in range(64):
            if "DILexicalBlock" not in node(scope):
                return scope
            scope = _field(node(scope), "scope")

    types, variables = {}, defaultdict(list)
    for k, desc in nodes.items():
        if desc.removeprefix("distinct ").startswith("!DICompositeType(tag: DW_TAG_structure_type, name: \"&"):
            ty = _field(desc, "name", "")
            size = _slice_size(ty)
            if not size or "size: 128, align: 64," not in desc:
                continue
            pair = re.fullmatch(r"!\{!(\d+), !(\d+)\}", node(_field(desc, "elements")))
            if not pair:
                continue
            ptr, length = map(node, pair.groups())
            if not all(d.startswith("!DIDerivedType(tag: DW_TAG_member,")
                       and _field(d, "scope") == k and _field(d, "size") == "64"
                       and _field(d, "align") == "64" for d in (ptr, length)):
                continue
            base = node(_field(ptr, "baseType"))
            primitive = node(_field(base, "baseType"))
            count = node(_field(length, "baseType"))
            elem = ty.split("[")[-1][:-1] if "[" in ty else "u8"
            if (_field(ptr, "name") == "data_ptr" and _field(ptr, "offset", "0") == "0"
                    and _field(length, "name") == "length" and _field(length, "offset") == "64"
                    and base.startswith("!DIDerivedType(tag: DW_TAG_pointer_type,")
                    and _field(base, "size") == "64"
                    and primitive.startswith(f'!DIBasicType(name: "{elem}", size: {8*size},')
                    and count.startswith('!DIBasicType(name: "usize", size: 64,')):
                types[k] = ty
    for k, desc in nodes.items():
        if desc.startswith("!DILocalVariable("):
            scope = _field(desc, "scope")
            variables[root(scope)].append((k, _field(desc, "name"), _field(desc, "arg"),
                                           types.get(_field(desc, "type"))))
    return node, variables, root, types


def _source_matches(file, line, node, var):
    loc = node(var)
    source = node(_field(loc, "file"))
    name = _field(source, "filename")
    directory = _field(source, "directory", "")
    return (file and name and _field(loc, "line") == line
            and Path(directory, name) == Path(directory, file))


def _signature(symbol, scope, signatures, node, variables):
    sub = node(scope)
    name = _field(sub, "name", "").partition("<")[0]
    require(sub.startswith("distinct !DISubprogram(") and "DISPFlagDefinition" in sub
            and _field(sub, "linkageName", name) == symbol, "linkage")
    parent = node(_field(sub, "scope"))
    owner = _field(parent, "name", "").partition("<")[0]
    namespace = []
    for _ in range(64):
        if not parent.startswith("!DINamespace("):
            break
        namespace.insert(0, _field(parent, "name"))
        parent = node(_field(parent, "scope"))
    candidates = signatures.get(name, [])
    matches = []
    for path, args, names, body in candidates:
        if len(candidates) > 1 and not body:
            raise Reject("incomplete_mir")
        if "<impl at " in path:
            receiver = re.sub(r"^&(?:mut )?", "", args.get("1", "")).partition("<")[0]
            if "self" in names and owner and "DICompositeType" in parent and (
                    receiver.rsplit("::", 1)[-1] != owner):
                continue
        elif "::" in path and namespace and not "::".join([*namespace, name]).endswith("::" + path):
            continue
        # Source coordinates are especially important when short names,
        # generic instantiations or trait impls share a leaf and receiver.
        for var, param, pos, _ in variables:
            if pos and (pos, "", "") not in names.get(param, ()):
                if param in names and not any(slot == pos and _source_matches(f, line, node, var)
                                              for slot, f, line in names[param]):
                    break
        else:
            matches.append((args, names, body))
    require(len(matches) == 1, "ambiguous_path")
    return matches[0]


_FRAGMENT = re.compile(
    r"^ +#dbg_value\((ptr|i64) (%[-\w.$]+), !(\d+), "
    r"!DIExpression\(DW_OP_LLVM_fragment, (0|64), 64\), !(\d+)\)$", re.M)


def _fragments(fn, body, scope, node, root):
    """One unambiguous fragment pair at a single program point. Poison,
    reassignment, inline frames and fragments separated by code fail closed.
    """
    values = {v.local: v for v in fn.values.values() if v.local}
    entries = defaultdict(list)
    counts = Counter(re.findall(r"^ +#dbg_\w+\(.*?, !(\d+), !DIExpression", body, re.M))
    for m in _FRAGMENT.finditer(body):
        ty, token, var, offset, loc = m.groups()
        v = values.get(token)
        where = node(loc)
        if (v and v.ty == ty and counts[var] == 2 and "inlinedAt:" not in where
                and root(_field(where, "scope")) == scope):
            entries[var].append((int(offset), v, m))
    for var, fragments in entries.items():
        if len(fragments) != 2:
            continue
        first, last = fragments
        if re.search(r"^(?! +#dbg_| *$).", body[first[2].end():last[2].start()], re.M):
            continue
        parts = {k: v for k, v, _ in fragments}
        p, n = parts.get(0), parts.get(64)
        if p and n and p.ty == "ptr" and n.ty == "i64":
            yield var, (p, n, last[2].end(), first[2][5], last[2][5])


def _field_slice(fn, mir, slot, args, ty, body, p, n, end, receiver):
    """A direct, immutable borrowed slice field. Check the actual two loads
    against the receiver's DWARF layout as well as the MIR copy. Restrict
    this local case to functions without writes or possible invalidators.
    """
    require(args.get("1", "").startswith("&") and not ty.startswith("&mut "), "borrow")
    assignments = list(re.finditer(r"^ +_" + slot + r" = (.*?);", mir, re.M))
    require(len(assignments) == 1, "local_definition")
    assign = assignments[0]
    source_ty = ty
    # str::as_bytes lowers to a width-preserving shared reborrow.
    # Follow precisely one &str field copy, never a raw pointer cast.
    convert = re.fullmatch(r"copy _(\d+) as &\[u8\] \(Transmute\)", assign[1])
    if convert and ty == "&[u8]":
        source_ty = "&str"
        assign, = re.finditer(r"^ +_" + convert[1] + r" = (.*?);", mir, re.M)
    require(re.fullmatch(r"(?:no_retag )?copy \(\(\*_1\)\.\d+: " + re.escape(source_ty)
                         + r"\)", assign[1]), "local_origin")
    require(re.search(r"^ +let _" + slot + ": " + re.escape(ty) + ";", mir, re.M), "mir_type")
    require(p.op == n.op == "load" and p.bb == n.bb, "local_load")
    block = fn.blocks[p.bb]
    last = max(block.index(p), block.index(n))
    # Both records immediately follow the second load, with no branch or
    # intervening instruction. Insert before its successor, after records.
    prefix = body[:end].splitlines()
    anchor = next(line for line in reversed(prefix) if "#dbg_" not in line and line.strip())
    require(anchor.strip().startswith(block[last].local + " = load ")
            and block[last + 1].has_debug_records, "local_point")
    if re.findall(r"^    (bb\d+): \{", mir[:assign.start()], re.M)[-1:] != ["bb0"]:
        require(p.bb != fn.entry, "conditional_hoist")
    for v in (p, n):
        v.memory_check()
        require("!noundef " in llvm.printed(v.ref), "undefined_load")
    require("!nonnull " in llvm.printed(p.ref), "nullable_load")
    for v in list(fn.values.values()):
        if v.op == "call":
            require(bce.intrinsic(v).startswith(("llvm.assume", "llvm.expect.", "llvm.ct")),
                    "possible_invalidation")
        else:
            require(v.op in bce.PURE | {"br", "phi", "load", "switch", "ret", "param"},
                    "local_effect")

    def offset(v):
        if v is receiver:
            return 0
        require(v.op == "gep" and len(v.args) == 2 and v.scale == 1 and v.args[0] is receiver
                and v.args[1].num is not None, "field_address")
        return v.args[1].num

    at = offset(p.args[0])
    require(receiver.noalias and at + 16 <= receiver.dereferenceable
            and offset(n.args[0]) == at + 8, "receiver_extent")
    return at, block[last + 1], source_ty


def _match_signature(fn, signature, body, scope, info, locals_ok):
    args, names, mir = signature
    node, variables, root, types = info
    fragments = dict(_fragments(fn, body, scope, node, root))
    formals = Counter(pos for _, _, pos, _ in variables[scope] if pos)
    rows, seen = [], set()
    for var, name, pos, ty in variables[scope]:
        bindings = [item for item in names.get(name, ()) if not pos or item[0] == pos]
        if not ty or var not in fragments or len(bindings) != 1:
            continue
        slot, file, line = bindings[0]
        p, n, end, start_loc, end_loc = fragments[var]
        size = _slice_size(ty)
        try:
            if pos:
                require(pos == slot and formals[pos] == 1 and args.get(pos) == ty
                        and _field(node(var), "scope") == scope, "debug_argument")
                # Corroborate the *original* binding. A later assignment
                # to a mutable argument is never an entry validity premise.
                sub = node(_field(node(scope), "type"))
                abi = node(_field(sub, "types"))[2:-1].split(", ")
                require(abi[int(pos)] == "!" + _field(node(var), "type")
                        and start_loc == end_loc and _field(node(start_loc), "line") == "0"
                        and not re.search(r"^ +_" + pos + r" = ", mir, re.M)
                        and len(re.findall(r"^[-\w.$]+:", body[:end], re.M)) <= 1
                        and any(v.has_debug_records for v in fn.blocks[fn.entry]),
                        "argument_origin")
                i, j = fn.params.index(p), fn.params.index(n)
                _pair(fn, i, j, size)
                require(p.noalias, "alias")
                row = (i, j, size)
            elif locals_ok:
                require(_source_matches(file, line, node, var) and start_loc == end_loc
                        and _field(node(start_loc), "scope") == _field(node(var), "scope"),
                        "local_span")
                owner, = [k for k, nm, arg, _ in variables[scope] if nm == "self" and arg == "1"]
                this, = re.findall(r"^ +#dbg_value\(ptr (%[-\w.$]+), !" + owner +
                                   r", !DIExpression\(\), !\d+\)$", body, re.M)
                receiver, = [v for v in fn.params if v.local == this]
                at, before, source_ty = _field_slice(fn, mir, slot, args, ty, body,
                                                      p, n, end, receiver)
                ptr = node(_field(node(owner), "type"))
                require(ptr.startswith("!DIDerivedType(tag: DW_TAG_pointer_type, name: \"&"),
                        "receiver_type")
                struct = node(_field(ptr, "baseType"))
                require(struct.removeprefix("distinct ").startswith("!DICompositeType(tag: DW_TAG_structure_type,"),
                        "struct")
                fields = re.findall(r"!(\d+)", node(_field(struct, "elements")))
                field, = [node(k) for k in fields if _field(node(k), "offset", "0") == str(at * 8)]
                require(types.get(_field(field, "baseType")) == source_ty
                        and _field(field, "size") == "128", "field_type")
                row = (p.local, n.local, size, before.bb, fn.blocks[before.bb].index(before), var)
            else:
                continue
        except bce.ERRORS:
            continue
        require(p not in seen and n not in seen, "ambiguous_slice")
        seen.update((p, n))
        rows.append(row)
    return rows


def _matches(mod, mir, text, locals_ok=False):
    # LLVM upgrades legacy llvm.dbg.value intrinsics into records.
    if "@llvm.dbg.value(" in text:
        text = _text(_api().PrintModuleToString(mod)).decode()
    signatures = _signatures(mir)
    info = _debug_info(text)
    node, variables, _, _ = info
    for match in re.finditer(r"^define [^\n]*?@([-\w.$]+)\([^\n]*!dbg !(\d+)[^\n]* \{$",
                             text, re.M):
        symbol, scope = match.groups()
        if not any(v[3] for v in variables[scope]):
            continue
        try:
            signature = _signature(symbol, scope, signatures, node, variables[scope])
            body = text[match.end():text.index("\n}", match.end())]
            fn = llvm.Function(mod, symbol)
            rows = _match_signature(fn, signature, body, scope, info, locals_ok)
            if rows:
                yield fn, rows
        except bce.ERRORS:
            continue


def match_mir_slice_facts(mir, raw):
    """Export only parameter facts. Local handles never leave their module."""
    with llvm.module(raw) as mod:
        return {fn.symbol: rows for fn, rows in _matches(mod, mir, raw.decode())}


def extract_mir_slice_facts(crate_dir_or_rs):
    """Return a manifest scoped to this build. Do not reuse across compilations."""
    return match_mir_slice_facts(*compile_mir(crate_dir_or_rs))


def _vectors(body):
    loops = len(re.findall(r"^vector\.body\d*:", body, re.M))
    instructions = len(re.findall(r"^  [^;\n]* <\d+ x (?:i\d+|float|double|ptr)>", body, re.M))
    return loops, instructions


def _loop_uses(fn, pairs, stats):
    """A load selects a trial, never a premise. Include single-exit loops."""
    cfg = bce.CFG(fn)
    candidates = set()
    for loop in cfg.loops():
        exits = sum(any(d not in loop.blocks for d in fn.succ[b]) for b in loop.blocks)
        bases = set()
        for block in loop.blocks:
            for v in fn.blocks[block]:
                if v.op != "load" or v.ty not in (*bce.TYPES, "float", "double"):
                    continue
                addr = v.args[0]
                if addr.op == "gep":
                    addr = addr.args[0]
                if addr.op == "phi" and addr.bb == loop.header:
                    addr = addr.incoming[loop.pre]
                bases.add(addr)
        used = {p for p, n, size in pairs if p in bases and cfg.available(p, loop.pre)
                and cfg.available(n, loop.pre)}
        if used:
            candidates.update(used)
            stats["early_exit_loops" if exits > 1 else "single_exit_loops"] += 1
    return candidates


def _trial(mod, raw, mir, audit, timeout, width=128):
    plans = []
    for fn, rows in _matches(mod, mir, raw.decode(), True):
        start = perf_counter_ns()
        stats = dict(function=fn.symbol, mir_slices_matched=len(rows),
                     prefer_width=128 if width == "auto" else width, functions_vectorized=0,
                     locals_matched=sum(len(row) > 3 for row in rows),
                     single_exit_loops=0, early_exit_loops=0, assumes_proved_unsat=0,
                     vector_loops_added=0, sites=[])
        audit.append(stats)
        try:
            pairs, points = [], {}
            for row in rows:
                if len(row) == 3:
                    pairs.append(_pair(fn, *row))
                else:
                    ptr, length, size, block, index, var = row
                    p, n = _resolve(fn, ptr), _resolve(fn, length)
                    pairs.append((p, n, size))
                    points[p] = fn.blocks[block][index], var
            used = _loop_uses(fn, pairs, stats)
            # Keep the minimum profitable trip count small on early exits.
            # Single-exit throughput loops can use a wider register. This
            # is only a hint, the subtarget still determines legal widths.
            if width == "auto" and stats["single_exit_loops"] and not stats["early_exit_loops"]:
                stats["prefer_width"] = 256
            for p, n, size in pairs:
                if p not in used:
                    continue
                if p in points:
                    before, var = points[p]
                    site = dict(function=fn.symbol, pointer=p.local, length=n.local,
                                block=before.bb, instruction=fn.blocks[before.bb].index(before),
                                variable=var, elem_size=size, source="mir_field",
                                proof=_slice_proof(size, timeout))
                    item = (site, before, p, n)
                else:
                    item = _extent_proof(fn, None, p, n, size, pairs, timeout)
                plans.append(item)
                stats["sites"].append(item[0])
                stats["assumes_proved_unsat"] += 1
        except bce.ERRORS as exc:
            stats["rejected"] = str(exc)
        finally:
            stats["inline_vec_ns"] = perf_counter_ns() - start
    return plans


# Import only successful *definitions* from the private paired compilation.
# This keeps the original object on a miss and native IR for every other
# function in a mixed CGU. Never apply facts recovered in one compiler
# invocation to SSA values from a second one.
_DEFINITION = re.compile(r"^define [^\n]*?@([-\w.$]+)\([^\n]* \{\n.*?^\}", re.M | re.S)
_REF = re.compile(r'"[^"\n]*"|(?:!\d+|#\d+)\b')


class _IR:
    def __init__(self, text, symbols):
        self.text = text
        self.defs = {m[1]: m for m in _DEFINITION.finditer(text) if m[1] in symbols}
        self.meta = dict(re.findall(r"^(?:attributes )?([#!]\d+) = (.*)$", text, re.M))
        self.decls = {m[1]: m[0] for m in re.finditer(
            r"^declare [^\n]*?@(llvm\.[-\w.$]+)\(.*$", text, re.M)}

    def canonical(self, symbol):
        # Compare definitions including the complete reachable metadata
        # graph, modulo numbering, before accepting a replacement.
        ids, graph = {}, []

        def visit(m):
            key = m[0]
            if key.startswith('"'):
                return key
            if key not in ids:
                idx = len(graph)
                ids[key] = key[0] + str(idx)
                graph.append(None)
                graph[idx] = _REF.sub(visit, self.meta[key])
            return ids[key]

        body = _REF.sub(visit, self.defs[symbol][0])
        # Debug preservation can change predecessor iteration order.
        # Sort whole (value, predecessor) pairs, never their components.
        body = re.sub(r"(?m)^(\d+:) +; preds = .*", r"\1", body)
        body = re.sub(r"(?m)(^  %\d+ = phi (?:i\d+|ptr) )(\[ [^][\n]+ \](?:, \[ [^][\n]+ \])*)",
                      lambda m: m[1] + ", ".join(sorted(re.findall(r"\[ [^][]+ \]", m[2]))),
                      body)
        if "!prof " not in body:
            body = re.sub(r"(?m)(^    i\d+ -?\d+, label %\d+\n)+",
                          lambda m: "".join(sorted(m[0].splitlines(True))), body)
        return body, graph


def _normalized(data, symbols):
    # llvm names temporary values differently with debug info enabled.
    # Ask LLVM to number slots, including the implicit entry block.
    a = _api()
    with llvm.module(data) as mod:
        for sym in symbols:
            ref = a.GetNamedFunction(mod, sym.encode())
            if not ref:
                continue
            for arg in llvm.walk(a.GetFirstParam(ref), a.GetNextParam):
                a.SetValueName2(arg, b"", 0)
            for bb in llvm.walk(a.GetFirstBasicBlock(ref), a.GetNextBasicBlock):
                a.SetValueName2(a.BasicBlockAsValue(bb), b"", 0)
                for inst in llvm.walk(a.GetFirstInstruction(bb), a.GetNextInstruction):
                    if llvm.name(inst):
                        a.SetValueName2(inst, b"", 0)
        return _IR(_text(a.PrintModuleToString(mod)).decode(), symbols)


def _import_winners(native, before, after, winners):
    # LLVM's printer drops stale use-list directives, which must not be
    # copied across edits that create new uses of existing values.
    with llvm.module(native) as mod:
        base = _IR(_text(_api().PrintModuleToString(mod)).decode(), winners)
    original, changed = _normalized(before.encode(), winners), _IR(after, winners)
    compare = _normalized(native, winners)
    mapping, extra, patches = {}, [], []
    next_id = {c: 1 + max((int(k[1:]) for k in base.meta if k[0] == c), default=-1)
               for c in ("#", "!")}

    def rename(m):
        key = m[0]
        if key.startswith('"'):
            return key
        if key not in mapping:
            c = key[0]
            mapping[key] = c + str(next_id[c])
            next_id[c] += 1
            definition = _REF.sub(rename, changed.meta[key])
            prefix = "attributes " if c == "#" else ""
            extra.append(f"{prefix}{mapping[key]} = {definition}")
        return mapping[key]

    for symbol, stats in winners.items():
        if symbol not in base.defs or original.canonical(symbol) != compare.canonical(symbol):
            stats["rejected"] = "native_definition_differs"
            continue
        body = _REF.sub(rename, changed.defs[symbol][0])
        for name in sorted(set(re.findall(r"@(llvm\.[-\w.$]+)\(", body))):
            if name not in base.decls:
                decl = _REF.sub(rename, changed.decls[name])
                base.decls[name] = decl
                extra.append(decl)
        m = base.defs[symbol]
        patches.append((m.start(), m.end(), body))
        stats["vector_loops_added"] = stats["loops_after"] - stats["loops_before"]
        stats["functions_vectorized"] = 1
    if not patches:
        return native
    parts, pos = [], 0
    for start, end, replacement in sorted(patches):
        parts.extend((base.text[pos:start], replacement))
        pos = end
    parts.extend((base.text[pos:], "\n", "\n".join(extra), "\n"))
    data = "".join(parts).encode()
    with llvm.module(data) as mod:
        _verify(mod)
    return data


def live_inline_vec(native, paired, mir, record, *, prefer_width="auto", timeout_ms=500):
    """Trial on debug + MIR from one rustc. Only import verified vector wins."""
    require(prefer_width in ("auto", 128, 256), "vector_width")
    audit = []
    record.update(inline_vec_functions=audit, prefer_width=prefer_width,
                  inline_vec_input_sha256=hashlib.sha256(paired).hexdigest(),
                  inline_vec_mir_sha256=hashlib.sha256(mir.encode()).hexdigest())
    result = native
    with llvm.module(paired) as mod:
        todo = _trial(mod, paired, mir, audit, timeout_ms, prefer_width)
        if todo:
            a = _api()
            functions = {site["function"] for site, *_ in todo}
            a.StripModuleDebugInfo(mod)
            before = _text(a.PrintModuleToString(mod)).decode()
            _inject(mod, todo)
            _optimize(mod, functions, PASSES, live=True,
                      audit={s["function"]: s for s in audit})
            after = _text(a.PrintModuleToString(mod)).decode()
            baseline = {m[1]: _vectors(m[0]) for m in _DEFINITION.finditer(before)
                        if m[1] in functions}
            trials = {m[1]: m[0] for m in _DEFINITION.finditer(after) if m[1] in functions}
            winners = {}
            for stats in audit:
                sym = stats["function"]
                if sym not in functions:
                    continue
                loops, ops = baseline[sym]
                body = trials[sym]
                new, count = _vectors(body)
                stats.update(loops_before=loops, loops_after=new, vector_ops_before=ops,
                             vector_ops_after=count)
                if new > loops and count > ops:
                    stats["loads"] = re.findall(r"load <(\d+ x \w+)>", body)
                    winners[sym] = stats
                else:
                    stats["rejected"] = "no_new_vector_loop"
            if winners:
                result = _import_winners(native, before, after, winners)
    for key in ("mir_slices_matched", "locals_matched", "assumes_proved_unsat",
                "vector_loops_added", "single_exit_loops", "early_exit_loops"):
        record[key] = sum(s[key] for s in audit)
    record["functions_vectorized"] = sum(s["functions_vectorized"] for s in audit)
    widths = {s["prefer_width"] for s in audit if s["sites"]}
    if len(widths) == 1:
        record["prefer_width"] = widths.pop()
    return result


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
        result = bind_mir_slice_manifest(raw, match_mir_slice_facts(mir, raw))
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
