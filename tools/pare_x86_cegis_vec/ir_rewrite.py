"""Translation validation for live, forward byte loops in rustc's printed LLVM 23.

Use the census lifter only for discovery statistics. Independently consume a
closed CFG and reconstruct its byte expression, induction and memory effects.
For scans, re-enter the original loop at the first failure or last byte.
This preserves arbitrary exit uses, including the loaded byte and pointer.
"""

from collections import Counter, defaultdict
import fcntl
from functools import cache
import os
import re
import tempfile

import z3 as z

if __package__.startswith("tools."):
    from ..pare_x86_loopsynth import ir_tv as ir
    from ..pare_x86_loopsynth.proof import Reject, dual, require
else:
    from pare_x86_loopsynth import ir_tv as ir
    from pare_x86_loopsynth.proof import Reject, dual, require
from .proof import digest, encode, kernel, store, verifier
from .spec import BytePredicate, ByteTransform, LoopSpec

STORE = re.compile(rf"store i8 ({ir.V}), ptr ({ir.V}), align 1")
LOOKUP = re.compile(
    rf"getelementptr inbounds (?:nuw )?(?:\[256 x i8\], ptr @({ir.NAME}), i64 0,|i8, ptr @({ir.NAME}),) i64 ({ir.V})"
)
SWITCH = re.compile(rf"switch i8 ({ir.V}), label %({ir.NAME}) \[")
CASE = re.compile(rf"i8 (-?\d+), label %({ir.NAME})")
EDGE = re.compile(rf"label %({ir.NAME})")


def prove(bad, name, *, fixed=False):
    """Only exact successful SMT queries are cached, never shape matches."""
    solver = z.Solver()
    solver.add(bad)
    query = "(set-logic QF_BV)\n" + solver.sexpr()
    sha = digest(query.encode())
    result = dict(bitwuzla="unsat", z3="unsat", smt2_sha256=sha)
    evidence = encode(dict(result, verifier_sha256=verifier()))
    root = store() / "ir"
    root.mkdir(parents=True, exist_ok=True)
    path = root / (digest(evidence) + ".json")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if path.read_bytes() != evidence:
                raise ValueError("invalid CEGIS IR proof cache")
        else:
            require(dual(query, fixed) == result, name)
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
                out.write(evidence)
            os.replace(out.name, path)
    return dict(property=name, **result)


@cache
def induction(pointer):
    start, bound, n, i, base = z.BitVecs("start bound length index base", 64)
    # For a pointer IV the end must be the same-root GEP by n.
    # For an integer IV the guard excludes wrapped trip counts.
    span = z.And(bound == start + n, z.UGT(n, 0), z.ULT(n, 1 << 63))
    if not pointer:
        span = z.And(span, z.ULT(start, bound))
    return prove(
        z.And(
            span,
            z.ULT(i, n),
            z.Or(
                ((start + i + 1) == bound) != (i + 1 == n),
                z.ULE(i + 1, i),
                base + (start + i) != (base + start) + i,
                z.And(z.ULT(i + 1, n), start + i + 1 == bound),
            ),
        ),
        "unit induction, addressing and exact terminal comparison",
        fixed=True,
    )


@cache
def disjoint():
    # If src+x == dst+y then dst-src == x-y, even with modular
    # addresses. Both unsigned distances cannot cover the full span.
    x, y, n = z.BitVecs("x y n", 64)
    return prove(
        z.And(z.UGE(x - y, n), z.UGE(y - x, n), z.ULT(x, n), z.ULT(y, n)),
        "no shifted overlap",
        fixed=True,
    )


@cache
def schedule(write, scan):
    """One step of the preheader's group loop at arbitrary i and n."""
    i, n, j, off, x = z.BitVecs("i n j off x", 64)
    nxt = i + 32
    more = z.ULE(nxt, n - 32)
    pre = z.And(z.UGE(n, 64 if write else 32), z.ULT(n, 1 << 63), z.ULE(i, n - 32), z.ULE(j, 32))
    bad = [
        z.ULE(nxt, i),
        z.UGT(nxt, n),
        more != z.ULE(nxt + 32, n),
        z.And(z.ULT(x, 32), z.Or(z.UGE(i + x, n), off + (i + x) != off + i + x)),
    ]
    if scan:
        resume = z.If(i + j == n, n - 1, i + j)
        bad.extend(
            [
                z.UGE(resume, n),
                z.And(z.ULT(j, 32), resume != i + j),
                z.And(i + j == n, resume + 1 != n),
                z.And(z.ULE(off & 4095, 4096 - 32), z.ULT(x, 32), z.UGE((off & 4095) + x, 4096)),
            ]
        )
    if write and scan:
        # The copy loop reserves a final scalar byte, so replay
        # cannot duplicate any store even for in-place operation.
        pre = z.And(pre, z.ULT(i, n - 32))
        bad.extend([z.UGE(i + j, n), z.And(z.ULT(nxt, n - 32), z.UGE(nxt + 32, n))])
    return prove(
        z.And(pre, z.Or(*bad)),
        "32-byte groups, progress, bounds and replay",
        fixed=True,
    )


def lines(body):
    return [ir.clean(s) for s in body.splitlines() if s.strip() and not s.lstrip().startswith(";")]


def split(body):
    ops = []
    seq = lines(body)
    for pos, rhs in enumerate(seq):
        if m := ir.ASSIGN.fullmatch(rhs):
            ops.append(m.groups())
        elif STORE.fullmatch(rhs):
            ops.append((None, rhs))
        else:
            return ops, seq[pos:]
    raise Reject("missing terminator")


def continuing(term, successor, env):
    if len(term) == 1 and (m := ir.BR.fullmatch(term[0])):
        require((m[2] == successor) != (m[3] == successor), "invalid branch")
        return ir.value(env, m[1], 1) == int(m[2] == successor)
    if term == [f"br label %{successor}"]:
        return z.BoolVal(True)
    m = SWITCH.fullmatch(term[0])
    require(m and term[-1] == "]", "unsupported terminator")
    b = ir.value(env, m[1], 8)
    take = z.BoolVal(m[2] == successor)
    for row in term[1:-1]:
        case = CASE.fullmatch(row)
        require(case, "malformed switch")
        take = z.If(b == int(case[1]), case[2] == successor, take)
    return take


def truth(expr, byte, width):
    # Enumeration proposes a candidate only. Both backends must refute
    # inequivalence to a separate symbolic packed-table lookup.
    vals = []
    for i in range(256):
        v = z.simplify(z.substitute(expr, (byte, ir.bv(i, 8))))
        require(z.is_bv_value(v) and v.size() == width, "external dependency")
        vals.append(v.as_long())
    return vals, prove(expr != ir.table(byte, vals, width), "IR lane vs full 256-entry table")


def plan(blocks, path, defs, tables, params, enabled, seq):
    h, latch = path[0], path[-1]
    chunks = [split(blocks[l]) for l in path]
    ops = [op for body, _ in chunks for op in body]
    local = {v for v, _ in ops if v}
    phi, pre = ir.phis(chunks[0][0], latch)
    require(pre in blocks and pre not in path and len(phi) <= 3)
    # Restrict the latch to a unique next-IV equality test. Any remaining
    # control dependence must be proved to be the byte predicate.
    tail, term = chunks[-1]
    require(len(term) == 1 and (br := ir.BR.fullmatch(term[0])))
    require((br[2] == h) != (br[3] == h))
    tests = [
        (v, m)
        for v, rhs in tail
        if (m := ir.CMP.fullmatch(rhs))
        and m[1] in ("eq", "ne")
        and m[2] in ("ptr", "i64")
        and m[3] in {p[2] for p in phi.values()}
        and m[4] not in local
    ]
    require(len(tests) == 1, "ambiguous bound")
    cond, test = tests[0]
    ty, nxt, end = test[2], test[3], test[4]
    require(end.startswith("%"))
    ivs, acc = {}, None
    for iv, (kind, start, out, _) in phi.items():
        require(start not in local and out in local and out not in ivs)
        rhs = defs[out]
        if kind == "ptr":
            step = ir.GEP.fullmatch(rhs)
            require(step and step.groups() == ("i8", iv, "1"), "pointer stride")
        elif kind == "i64" and not ir.inc(rhs, iv, 1):
            require(acc is None and len(path) == 1, "unexpected loop state")
            acc = iv
            continue
        else:
            require(kind == "i64", "unsupported IV")
        ivs[out] = iv
    require(nxt in ivs)
    bound = ivs[nxt]
    start = phi[bound][1]
    edit = ir.Edit(blocks, h, pre, seq)
    edit.prefix = f"cv.{seq}."
    edit.guard = edit.prefix + "guard"
    edit.fast = edit.prefix + "fast"
    if ty == "ptr":
        gep = ir.GEP.fullmatch(defs.get(end, ""))
        require(gep and gep[1] == "i8" and gep[2] == start)
        n = gep[3]
    else:
        n = end
    require(n not in local)
    byte = z.BitVec("byte", 8)
    last = z.BitVec("last", 1)
    param = z.BitVec("parameter", 8)
    count = z.BitVec("count", 64)
    env = {acc: count} if acc else {}
    addresses = {v: (phi[v][1], "0") for v in ivs.values() if phi[v][0] == "ptr"}
    lookups = {}
    src = dst = stored = arg = None
    proceed = z.BoolVal(True)
    for idx, (body, term) in enumerate(chunks):
        for name, rhs in body:
            if name in ivs:
                continue
            if name == cond:
                env[name] = last if test[1] == "eq" else ~last
            elif m := ir.GEP.fullmatch(rhs):
                require(m[1] == "i8" and m[2] not in local and m[3] in ivs.values())
                require(phi[m[3]][0] == "i64")
                addresses[name] = (m[2], phi[m[3]][1])
            elif m := LOOKUP.fullmatch(rhs):
                w, vals = tables.get(m[1] or m[2], (None, []))
                require(w == 8 and len(vals) == 256, "nonconstant table")
                index = ir.value(env, m[3], 64)
                edit.proofs.append(prove(z.UGE(index, 256), "LUT index bounds"))
                lookups[name] = ir.table(index, vals, 8)
            elif m := ir.LOAD.fullmatch(rhs):
                require(m[1] == "8" and rhs.endswith("align 1"))
                if m[2] in lookups:
                    env[name] = lookups[m[2]]
                else:
                    require(
                        src is None and idx == 0 and m[2] in addresses, "extra or conditional load"
                    )
                    src = addresses[m[2]]
                    env[name] = byte
            elif m := STORE.fullmatch(rhs):
                require(
                    dst is None and idx == len(path) - 1 and m[2] in addresses and src,
                    "store before exit or unexpected write",
                )
                dst = addresses[m[2]]
                stored = ir.value(env, m[1], 8)
            else:
                for operand in ir.names(rhs) & params:
                    require(arg in (None, operand), "multiple parameters")
                    arg = operand
                    env[arg] = param
                if m := re.fullmatch(rf"(?:tail )?call i8 @llvm.bitreverse.i8\(i8 ({ir.V})\)", rhs):
                    x = ir.value(env, m[1], 8)
                    env[name] = z.Concat(*[z.Extract(i, i, x) for i in range(8)])
                else:
                    env[name] = ir.lift(rhs, env)
        if idx + 1 < len(path):
            proceed = z.And(proceed, continuing(term, path[idx + 1], env))
    require(src and (not dst or not acc))
    repeat = continuing(term, h, env)
    normal = z.simplify(z.substitute(repeat, (last, ir.bv(0, 1))))
    edit.proofs.append(prove(repeat != z.And(last == 0, normal), "latch and exact final iteration"))
    if len(path) > 1 or dst or acc:
        edit.proofs.append(prove(z.Not(normal), "unconditional latch progress"))
    else:
        proceed = normal
    if acc:
        out = phi[acc][2]
        delta = ir.value(env, out, 64) - count
        predicate = z.simplify(delta == 1)
        edit.proofs.append(
            prove(
                delta != z.If(predicate, ir.bv(1, 64), ir.bv(0, 64)), "arbitrary accumulator step"
            )
        )
        kind = "count_match"
    elif dst and len(path) == 1:
        require(not arg)
        vals, proof = truth(stored, byte, 8)
        edit.proofs.append(proof)
        spec = LoopSpec("lane_map", transform=ByteTransform(tuple(vals)))
        kind = spec.kind
    else:
        predicate = z.Not(proceed)
        kind = "scan_and_copy" if dst else "scan_until"
        if dst:
            edit.proofs.append(prove(stored != byte, "identity copy after predicate"))
    if kind != "lane_map":
        if arg:
            require(not dst)
            equal = z.simplify(z.substitute(predicate, (byte, ir.bv(0, 8)), (param, ir.bv(0, 8))))
            eq = z.is_true(equal)
            edit.proofs.append(
                prove(
                    predicate != (byte == param if eq else byte != param), "parameterized predicate"
                )
            )
            spec = LoopSpec(kind, param_kind="eq_byte" if eq else "ne_byte")
        else:
            vals, proof = truth(ir.bit(predicate), byte, 1)
            edit.proofs.append(proof)
            require(len(set(vals)) == 2, "constant predicate")
            spec = LoopSpec(
                kind, predicate=BytePredicate.from_bytes([i for i, v in enumerate(vals) if v])
            )
    require(
        "avx2" in enabled
        and (kind != "count_match" or "popcnt" in enabled)
        and (kind != "scan_until" or "bmi1" in enabled),
        "CPU features",
    )
    edit.k = kernel(spec, enabled)
    scan = kind in ("scan_until", "scan_and_copy")
    edit.proofs.extend([induction(ty == "ptr"), schedule(bool(dst), scan)])
    if dst:
        edit.proofs.append(disjoint())
    edit.meta = dict(
        kind=kind,
        threshold=64 if dst else 32,
        group=32,
        combined_exit=len(path) == 1 and scan,
        loop_blocks=path,
    )
    size = edit.emit(f"freeze i64 {n}")
    if ty == "i64" and start != "0":
        init = edit.emit(f"freeze i64 {start}")
        edit.check(f"icmp ult i64 {init}, {size}")
        size = edit.emit(f"sub i64 {size}, {init}")
    edit.check(f"icmp uge i64 {size}, {edit.meta['threshold']}")
    edit.check(f"icmp sge i64 {size}, 0")
    emit_groups(edit, src, dst, size, scan, arg, phi, acc, local, br)
    return edit


def emit_groups(e, src, dst, n, scan, arg, phi, acc, local, br):
    def base(address):
        root, index = address
        if index != "0":
            root = e.emit(f"getelementptr i8, ptr {root}, i64 {index}")
        return e.emit(f"freeze ptr {root}")

    source = base(src)
    a = e.emit(f"ptrtoint ptr {source} to i64")
    if dst:
        dest = base(dst)
        b = e.emit(f"ptrtoint ptr {dest} to i64")
        same = e.emit(f"icmp eq i64 {a}, {b}")
        ab = e.emit(f"sub i64 {a}, {b}")
        ba = e.emit(f"sub i64 {b}, {a}")
        left = e.emit(f"icmp uge i64 {ab}, {n}")
        right = e.emit(f"icmp uge i64 {ba}, {n}")
        apart = e.emit(f"and i1 {left}, {right}")
        e.check(f"or i1 {same}, {apart}")
    if scan:
        # Do not speculate into an unreadable page beyond an early stop.
        offset = e.emit(f"and i64 {a}, 4095")
        e.check(f"icmp ule i64 {offset}, 4064")
    limit = e.emit(f"sub i64 {n}, 32")
    at = "%" + e.prefix + "at"
    nxt = "%" + e.prefix + "next"
    total = "%" + e.prefix + "total"
    updated = "%" + e.prefix + "updated"
    join = e.prefix + "resume"
    e.after.append(f"  {at} = phi i64 [ 0, %{e.guard} ], [ {nxt}, %{e.fast} ]\n")
    if acc:
        e.after.append(
            f"  {total} = phi i64 [ {phi[acc][1]}, %{e.guard} ], [ {updated}, %{e.fast} ]\n"
        )

    def fast(op):
        return e.emit(op, True)

    p = fast(f"getelementptr i8, ptr {source}, i64 {at}")
    args = [f"ptr {p}", "i64 32"]
    if dst:
        d = fast(f"getelementptr i8, ptr {dest}, i64 {at}")
        args.insert(0, f"ptr {d}")
    if arg:
        args.append(f"i8 zeroext {arg}")
    ret = "void" if dst and not scan else "i64"
    types = ", ".join(
        "ptr captures(none)" if x.startswith("ptr") else x.rsplit(" ", 1)[0] for x in args
    )
    effects = "readwrite" if dst else "read"
    e.decl = f"declare hidden {ret} @{e.k.symbol}({types}) nounwind nofree nosync willreturn memory(argmem: {effects})"
    call = f"call {ret} @{e.k.symbol}(" + ", ".join(args) + ")"
    if ret == "void":
        e.after.append(f"  {call}\n")
    else:
        answer = fast(call)
    if acc:
        e.after.append(f"  {updated} = add i64 {total}, {answer}\n")
    e.after.append(f"  {nxt} = add i64 {at}, 32\n")
    again = fast(f"icmp ule i64 {nxt}, {limit}")
    off = nxt
    if scan:
        full = fast(f"icmp eq i64 {answer}, 32")
        more = fast(f"and i1 {again}, {full}")
        end = fast(f"add i64 {offset}, {nxt}")
        page = fast(f"and i64 {end}, 4095")
        safe = fast(f"icmp ule i64 {page}, 4064")
        again = fast(f"and i1 {more}, {safe}")
        hit = fast(f"add i64 {at}, {answer}")
        finished = fast(f"icmp eq i64 {hit}, {n}")
        prev = fast(f"sub i64 {n}, 1")
        off = fast(f"select i1 {finished}, i64 {prev}, i64 {hit}")
        if dst:
            # Never replay a completed store. Always reserve a scalar byte.
            room = fast(f"icmp ult i64 {nxt}, {limit}")
            again = fast(f"and i1 {again}, {room}")
    else:
        finished = fast(f"icmp eq i64 {nxt}, {n}")
    extra = {}
    for v, (ty, init, _, _) in phi.items():
        if v == acc:
            extra[v] = updated
        else:
            extra[v] = fast(
                f"getelementptr i8, ptr {init}, i64 {off}"
                if ty == "ptr"
                else f"add i64 {init}, {off}"
            )
    if scan:
        e.dest = e.h
        e.header(extra)
    else:
        # A full final group has no scalar epilogue. Only the verified
        # count recurrence may escape. Redirect its uses through one PHI.
        exit = br[3] if br[2] == e.h else br[2]
        results = {phi[acc][2]: ("i64", updated)} if acc else {}
        e.merge(exit, results, local)
        merge = e.dest
        e.header(extra)
        e.changes[e.h] = re.sub(
            rf"label %{re.escape(exit)}(?![-\w$.])", "label %" + merge, e.changes[e.h]
        )
        e.changes[merge] = e.changes[merge].replace(f", %{e.fast} ]", f", %{join} ]")
    e.changes[e.h] = e.changes[e.h].replace(f", %{e.fast} ]", f", %{join} ]")
    e.changes[join] = (
        f"  br label %{e.h}\n" if scan else f"  br i1 {finished}, label %{merge}, label %{e.h}\n"
    )
    e.dest = join
    e.apply()
    e.blocks[e.fast] = "".join(e.after) + f"  br i1 {again}, label %{e.fast}, label %{join}\n"


def rewrite(text):
    sites, kernels, decls, rejected = [], {}, {}, Counter()
    if (
        'target triple = "x86_64-unknown-linux-gnu"' not in text
        or "__pare_cv_" in text
        or "load i8," not in text
        or " = phi " not in text
    ):
        return text, sites, kernels, rejected
    attrs = dict(re.findall(r"^attributes #(\d+) = \{ (.*) \}$", text, re.M))
    tables = ir.lut_data(text) if "constant [256 x i8]" in text else {}

    # LLVM attaches the marker to scalar epilogues as well as the vector
    # loop. Anonymous bitcode blocks have no useful vector.body label.
    vector_tags = set(re.findall(r'^(!\d+) = !\{!"llvm\.loop\.isvectorized"', text, re.M))
    vector_loops = (
        {
            key
            for key, refs in re.findall(r"^(!\d+) = distinct !\{([^}\n]*)\}", text, re.M)
            if vector_tags.intersection(re.findall(r"!\d+", refs))
        }
        if vector_tags
        else set()
    )

    def function(match):
        sig, fn, group, body = match.groups()
        if (
            "load i8," not in body
            or " = phi " not in body
            or "blockaddress(" in body
            or re.search(r"\bcv\.\d+\.|\bls\.\d+\.", body)
            or '"target-features"' in sig
        ):
            return match[0]
        features = re.findall(r'"target-features"="([^"]*)"', attrs.get(group, ""))
        if len(features) != 1:
            return match[0]
        flags = features[0].split(",")
        enabled = {f[1:] for f in flags if f.startswith("+") and "-" + f[1:] not in flags}
        if "bmi" in enabled:
            enabled.add("bmi1")
        if "avx2" not in enabled or "-avx" in flags:
            return match[0]
        params = set(
            re.findall(rf"(?:\(|, )i8 (?:[a-z]+ )*noundef (?:[a-z]+ )*({ir.V})(?=[,)])", sig)
        )
        body = re.sub(r"^  uselistorder .*\n", "", body, flags=re.M)
        marks = list(ir.LABEL.finditer(body))
        if marks and marks[0].start():
            first = re.search(r"^  %(\d+) = |^(\d+):", body, re.M)
            if not first or int(first[1] or first[2]) < 1:
                return match[0]
            body = f"{int(first[1] or first[2])-1}:\n" + body
            marks = list(ir.LABEL.finditer(body))
        if not marks or marks[0].start():
            return match[0]
        blocks = {
            m[1]: body[m.end() : marks[i + 1].start() if i + 1 < len(marks) else len(body)]
            for i, m in enumerate(marks)
        }
        defs = {m[1]: ir.clean(m[2]) for m in re.finditer(rf"^  ({ir.V}) = (.*)$", body, re.M)}
        preds = defaultdict(set)
        for label, block in blocks.items():
            for target in EDGE.findall(block):
                preds[target].add(label)
        initial = len(sites)
        consumed = set()
        for h in list(blocks):
            if h in consumed or " = phi " not in blocks[h] or "load i8," not in blocks[h]:
                continue
            if len(preds[h]) != 2:
                continue
            for latch in sorted(preds[h]):
                path = [latch]
                while path[0] != h and len(preds[path[0]]) == 1 and len(path) < 10:
                    prev = next(iter(preds[path[0]]))
                    if prev in path:
                        break
                    path.insert(0, prev)
                if path[0] != h or consumed.intersection(path):
                    continue
                try:
                    # Skip vectorized loops and their scalar cleanup paths.
                    require(
                        not vector_loops.intersection(
                            re.findall(r"!llvm\.loop (!\d+)", blocks[latch])
                        ),
                        "vectorized loop metadata",
                    )
                    entry = next(x for x in preds[h] if x != latch)
                    nearby = [entry, *preds[entry], *(x for p in preds[entry] for x in preds[p])]
                    require(
                        not any(
                            re.search(r"<\d+ x |\bvector\.(?:body|ph)\b", blocks.get(p, ""))
                            for p in nearby
                        ),
                        "vectorized predecessor",
                    )
                    e = plan(blocks, path, defs, tables, params, enabled, len(sites))
                except Reject as exc:
                    rejected[str(exc)] += 1
                    continue
                consumed.update(path)
                kernels[e.k.symbol] = e.k
                decls[e.k.symbol] = e.decl
                sites.append(
                    dict(
                        function=fn,
                        header=h,
                        preheader=e.pre,
                        symbol=e.k.symbol,
                        features=list(e.k.required_features),
                        proofs=e.proofs,
                        **e.meta,
                    )
                )
                break
        if len(sites) == initial:
            return match[0]
        return sig + "".join(label + ":\n" + s + "\n" for label, s in blocks.items()) + "}"

    result = ir.FUNCTION.sub(function, text)
    if sites:
        # New constant uses invalidate module-level use-list permutations.
        result = re.sub(r"^uselistorder(?:_bb)? .*\n", "", result, flags=re.M)
        result += "\n" + "\n".join(decls.values()) + "\n"
    return result, sites, kernels, rejected
