"""Translation validation for a closed subset of rustc's printed LLVM IR.

Only single-entry natural loops with a completely consumed instruction list
are eligible. Never infer a recurrence from a matching instruction subset.
Numeric SSA names stay in their original order. The native LLVM verifier
checks the resulting dominance, PHIs and types before object emission.
"""

from collections import Counter
import re
import z3 as z

from .proof import Reject, induction, prove, require, synth
from .detector import AsciiPredicate
from .synth import compile_ascii_nibble_luts

NAME = r"[-a-zA-Z$._0-9]+"
V = "%" + NAME
A = rf"(?:{V}|-?\d+|true|false)"
ASSIGN = re.compile(rf"({V}) = (.*)")
PHI = re.compile(rf"phi (i\d+|ptr) \[ ({A}), %({NAME}) \], \[ ({A}), %({NAME}) \]")
BR = re.compile(rf"br i1 ({V}), label %({NAME}), label %({NAME})")
GEP = re.compile(
    rf"getelementptr inbounds (?:nuw )?(i8|i64|\[8 x i8\]), ptr ({V}), i64 ({A})"
)
LOAD = re.compile(rf"load i(1|8|64), ptr ({V}), align \d+")
STORE = re.compile(rf"store i64 ({V}), ptr ({V}), align \d+")
CMP = re.compile(rf"icmp (?:samesign )?(eq|ne|[us][lg][et]) (ptr|i\d+) ({A}), ({A})")
ARITH = re.compile(
    rf"(or|and|xor|add|sub|mul|shl|lshr) (?:(?:nuw|nsw|disjoint|exact) )*i(\d+) ({A}), ({A})"
)
CAST = re.compile(rf"(trunc|zext) (?:(?:nuw|nsw|nneg) )*i(\d+) ({A}) to i(\d+)")
SELECT = re.compile(rf"select i1 ({A}), i(\d+) ({A}), i\2 ({A})")
OV = re.compile(
    rf"(?:tail )?call \{{ i(64|128), i1 \}} @llvm.u(add|mul).with.overflow.i\1\(i\1 ({A}), i\1 ({A})\)"
)
ADC = re.compile(
    rf"(?:tail )?call \{{ i8, i64 \}} @llvm.x86.addcarry.64\(i8 ({A}), i64 ({A}), i64 ({A})\)"
)
EXTRACT = re.compile(rf"extractvalue \{{ i\d+, i\d+ \}} ({V}), ([01])")
FUNCTION = re.compile(
    rf"^(define [^\n@]*@({NAME})\([^\n]*?\) [^\n]*?#(\d+)[^\n]*\{{\n)(.*?)^\}}",
    re.M | re.S,
)
LABEL = re.compile(rf"^({NAME}):[^\n]*\n", re.M)


def clean(line):
    return line.strip().split(", !", 1)[0]


def names(s):
    return set(re.findall(V, s))


def bv(n, w):
    return z.BitVecVal(int({"true": "1", "false": "0"}.get(n, n)), w)


def bit(p):
    return z.If(p, bv(1, 1), bv(0, 1))


def resize(x, w):
    if x.size() == w:
        return x
    return z.ZeroExt(w - x.size(), x) if w > x.size() else z.Extract(w - 1, 0, x)


def value(env, x, w):
    if x.startswith("%"):
        require(x in env and z.is_bv(env[x]) and env[x].size() == w, "unbound operand")
        return env[x]
    return bv(x, w)


def lift(rhs, env):
    """Lift only side-effect-free, total bit operations. Dropping a poison
    flag is a refinement. Masked out-of-range shifts have SMT-LIB semantics
    on the poison arm and select discards that arm."""
    if m := ARITH.fullmatch(rhs):
        op, w, x, y = m.groups()
        w = int(w)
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
        }[op](a, b)
    if m := CAST.fullmatch(rhs):
        return resize(value(env, m[3], int(m[2])), int(m[4]))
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
    if m := OV.fullmatch(rhs):
        w = int(m[1])
        x, y = value(env, m[3], w), value(env, m[4], w)
        a, b = resize(x, 2 * w), resize(y, 2 * w)
        s = a + b if m[2] == "add" else a * b
        low = x + y if m[2] == "add" else x * y
        return low, bit(z.LShR(s, w) != 0)
    if m := ADC.fullmatch(rhs):
        s = (
            resize(value(env, m[2], 64), 65)
            + resize(value(env, m[3], 64), 65)
            + resize(bit(value(env, m[1], 8) != 0), 65)
        )
        return resize(z.LShR(s, 64), 8), resize(s, 64)
    if m := EXTRACT.fullmatch(rhs):
        require(isinstance(env.get(m[1]), tuple))
        return env[m[1]][int(m[2])]
    raise Reject("unmodelled instruction")


def parse_block(body):
    lines = [
        clean(s)
        for s in body.splitlines()
        if s.strip() and not s.lstrip().startswith(";")
    ]
    require(lines and (br := BR.fullmatch(lines.pop())))
    ops = []
    for line in lines:
        if m := ASSIGN.fullmatch(line):
            ops.append(m.groups())
        else:
            require(STORE.fullmatch(line))
            ops.append((None, line))
    return ops, br.groups()


def phis(ops, latch):
    result = {}
    while ops and (m := PHI.fullmatch(ops[0][1])):
        name, _ = ops.pop(0)
        ty, x, a, y, b = m.groups()
        if a == latch:
            x, a, y, b = y, b, x, a
        require(a != latch and b == latch)
        result[name] = (ty, x, y, a)
    require(len({a for _, _, _, a in result.values()}) == 1)
    return result, next(iter(result.values()))[3]


def bound(ops, br, h):
    cond, t, f = br
    require((h == t) != (h == f))
    require(ops and ops[-1][0] == cond)
    m = CMP.fullmatch(ops.pop()[1])
    require(m and m[1] == ("ne" if h == t else "eq"))
    return m[2], m[3], m[4], f if h == t else t


def inc(rhs, iv, step):
    m = ARITH.fullmatch(rhs)
    return m and m.groups()[:2] == ("add", "64") and m[3] == iv and m[4] == str(step)


class Edit:
    def __init__(self, blocks, h, pre, seq):
        self.blocks, self.h, self.pre = blocks, h, pre
        self.prefix = f"ls.{seq}."
        self.guard = self.prefix + "guard"
        self.fast = self.prefix + "fast"
        self.before = []
        self.after = []
        self.changes = {}
        self.proofs = []
        self.guards = []

    def emit(self, op, fast=False):
        name = "%" + self.prefix + str(len(self.before) + len(self.after))
        (self.after if fast else self.before).append(f"  {name} = {op}\n")
        return name

    def check(self, op):
        self.guards.append(self.emit(op))

    def call(self, spec, args):
        self.spec = spec
        self.k = synth(spec)
        ret = "i8" if self.k.metadata.get("mode") == "all_match" else "i64"
        params = ", ".join(
            x.split()[0] + " captures(none)" if x.startswith("ptr ") else "i64"
            for x in args
        )
        effects = "read" if isinstance(spec, AsciiPredicate) else "readwrite"
        self.decl = f"declare hidden {ret} @{self.k.symbol}({params}) nounwind nofree nosync willreturn memory(argmem: {effects})"
        return self.emit(f"call {ret} @{self.k.symbol}(" + ", ".join(args) + ")", True)

    def split_edge(self, entry):
        # Split only a unique ordinary branch edge. The old preheader may
        # still branch elsewhere, e.g. to a zero-length or short epilogue.
        lines = self.blocks[self.pre].splitlines(True)
        j = max(i for i, l in enumerate(lines) if l.strip() and not l.startswith(";"))
        edge = rf"label %{re.escape(self.h)}(?![-\w$.])"
        require(
            clean(lines[j]).startswith("br ") and len(re.findall(edge, lines[j])) == 1
        )
        lines[j] = re.sub(edge, "label %" + entry, lines[j])
        self.blocks[self.pre] = "".join(lines)

    def apply(self):
        self.split_edge(self.guard)
        ok = self.guards[0]
        for cond in self.guards[1:]:
            ok = self.emit(f"and i1 {ok}, {cond}")
        self.blocks[self.guard] = (
            "".join(self.before)
            + f"  br i1 {ok}, label %{self.fast}, label %{self.h}\n"
        )
        self.blocks[self.fast] = "".join(self.after) + f"  br label %{self.dest}\n"
        self.blocks.update(self.changes)

    def header(self, extra=None):
        def incoming(m):
            name = m[1]
            s = m[0].replace(f", %{self.pre} ]", f", %{self.guard} ]")
            if extra:
                s += f", [ {extra[name]}, %{self.fast} ]"
            return s

        self.changes[self.h] = re.sub(
            rf"^  ({V}) = phi [^\n]*?\], \[ [^\]]+\]",
            incoming,
            self.blocks[self.h],
            flags=re.M,
        )

    def merge(self, exit, results, local):
        # Live-outs are limited to the proved recurrence and final IV.
        # Rename only outside the original loop, keeping unnamed SSA numbers.
        self.dest = self.prefix + "merge"
        join = ""
        renames = {}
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
                # LLVM inline assembly may itself contain %N tokens.
                body = re.sub(
                    r'"[^"\n]*"|' + V, lambda m: renames.get(m[0], m[0]), body
                )
            if label == exit:
                body = re.sub(rf", %{re.escape(self.h)} \]", f", %{self.dest} ]", body)
            if body != self.blocks[label]:
                self.changes[label] = body
        require(self.pre not in self.changes)
        self.header()
        self.changes[self.h] = re.sub(
            rf"label %{re.escape(exit)}(?![-\w$.])",
            "label %" + self.dest,
            self.changes[self.h],
        )
        self.changes[self.dest] = join + f"  br label %{exit}\n"


def lane_proof(ops, loads, stores, carry, cout, width, factor, wide):
    """Cut the SSA graph at every unique cross-lane carry. A stray dependency
    from another lane (including a second carry) cannot be lifted."""
    byname = dict(ops)
    a, b, c, k = z.BitVecs("a b c k", 64)
    mac = factor is not None
    w = 128 if mac else 65
    spec = (
        resize(a, w)
        + resize(k, w)
        + (resize(b, w) * resize(c, w) if mac else resize(b, w))
    )
    cond = z.BoolVal(True) if mac else z.ULE(k, 1)
    proofs = []
    for idx, (dst, src) in enumerate(loads):
        env = {dst: a, src: b, carry: resize(k, width if idx == 0 else carry_width)}
        if mac:
            env[factor] = resize(c, 128 if wide else 64)

        def visit(name):
            if name not in env:
                require(name in byname, "external data dependency")
                rhs = byname[name]
                require(not rhs.startswith(("load", "phi", "getelementptr")))
                for dep in names(rhs):
                    visit(dep)
                env[name] = lift(rhs, env)
            return env[name]

        # Identify the sole computed value crossing this cut by tracing
        # the next output back to the current pair of input loads.
        out = cout
        if idx + 1 < len(loads):
            old = set()
            for name, rhs in ops:
                if name in loads[idx + 1]:
                    break
                if name in (dst, src, carry) or names(rhs) & old:
                    old.add(name)
            cross = set()

            def frontier(name):
                if name in old:
                    cross.add(name)
                elif name in byname and not byname[name].startswith(("load", "phi")):
                    for dep in names(byname[name]):
                        frontier(dep)

            frontier(stores[idx + 1])
            require(len(cross) == 1, "carry cut")
            (out,) = cross
        low, high = visit(stores[idx]), visit(out)
        require(z.is_bv(low) and low.size() == 64 and z.is_bv(high))
        carry_width = high.size()
        # The spec's high word must fit in the outgoing SSA type as well.
        highspec = z.LShR(spec, 64)
        bad = z.Or(
            low != resize(spec, 64),
            resize(high, max(w, carry_width)) != resize(highspec, max(w, carry_width)),
        )
        if mac:
            # Abstract only identical full products on both sides. This
            # strengthens the obligation to every possible 128-bit product.
            left, right = resize(b, 128), resize(c, 128)
            product = z.BitVec("wide_product", 128)
            bad = z.substitute(bad, (left * right, product), (right * left, product))
        proof = prove(z.And(cond, bad), "exact limb and carry")
        if proof not in proofs:
            proofs.append(proof)
        carry = out
    return proofs


def disjoint_scope(block, pairs, metadata):
    """Every source load must exclude every store in a common scope.

    No scope declaration (or any effectful call) is allowed inside the
    loop, so the promise spans groups as well as lanes of an unroll.
    """
    sources = {src for _, src in pairs}
    loads, stores = [], []
    for line in block.splitlines():
        if line.startswith("  store "):
            stores.append(line)
        elif line.strip().partition(" = ")[0] in sources:
            loads.append(line)

    def common(lines, tag):
        ids = [re.search(rf", !{tag} !(\d+)(?:,|$)", line) for line in lines]
        if not ids or not all(ids):
            return None
        return ids[0][1] if all(m[1] == ids[0][1] for m in ids) else None

    for a, b in ((loads, stores), (stores, loads)):
        scope = common(a, r"alias\.scope")
        if scope in metadata and common(b, "noalias") == scope:
            return scope
    return None


def adx(blocks, h, defs, seq, metadata):
    ops, br = parse_block(blocks[h])
    local = {n for n, _ in ops if n}
    phi, pre = phis(ops, h)
    ty, next_iv, n, exit = bound(ops, br, h)
    stride = sum(name is None for name, _ in ops)
    require(
        ty == "i64" and stride in (1, 2, 4, 8) and n not in local and n.startswith("%")
    )
    require(not re.fullmatch(r"and i64 .*?, [0-7]", defs.get(n, "")))
    e = Edit(blocks, h, pre, seq)
    ivs = {
        iv: out
        for iv, (ty, start, out, _) in phi.items()
        if ty == "i64" and start == "0" and inc(defs.get(out, ""), iv, stride)
    }
    require(next_iv in ivs.values() and len(phi) == len(ivs) + 1)
    (carry,) = phi.keys() - ivs.keys()
    ty, initial, cout, _ = phi[carry]
    require(
        ty in ("i128", "i64", "i8", "i1") and cout in local and initial not in local
    )
    width = int(ty[1:])
    addresses = {}
    for iv in ivs:
        addresses[iv] = 0
    ptrs = {}
    reads = []
    pairs = []
    stores = []
    base = None
    mul = False
    for name, rhs in ops:
        if m := GEP.fullmatch(rhs):
            require(m[1] != "i8" and m[2] not in local and m[3] in addresses)
            ptrs[name] = (m[2], addresses[m[3]])
        elif m := LOAD.fullmatch(rhs):
            require(m[1] == "64" and m[2] in ptrs)
            reads.append((name, m[2]))
        elif m := STORE.fullmatch(rhs):
            require(len(reads) == 2 and m[2] in dict((p, v) for v, p in reads))
            if reads[1][1] == m[2]:
                reads.reverse()
            (dst, dp), (src, sp) = reads
            require(ptrs[dp][1] == ptrs[sp][1] == len(stores))
            current = ptrs[dp][0], ptrs[sp][0]
            require(base is None or current == base)
            base = current
            pairs.append((dst, src))
            stores.append(m[1])
            reads = []
        elif m := ARITH.fullmatch(rhs):
            mul |= m[1] == "mul"
            if m[1] in ("add", "or") and m[3] in ivs and m[4].isdigit():
                addresses[name] = int(m[4])
        elif m := OV.fullmatch(rhs):
            mul |= m[2] == "mul"
        else:
            require(any(p.fullmatch(rhs) for p in (CAST, CMP, SELECT, ADC, EXTRACT)))
    require(not reads and len(pairs) == stride)
    factor = None
    wide = False
    if mul:
        outside = set().union(*(names(rhs) for _, rhs in ops)) - local - set(base)
        require(len(outside) == 1, "MAC factor")
        (factor,) = outside
        ext = CAST.fullmatch(defs.get(factor, ""))
        wide = bool(ext and ext[1] == "zext" and ext[2] == "64" and ext[4] == "128")
    e.proofs = lane_proof(ops, pairs, stores, carry, cout, width, factor, wide)
    e.proofs.append(induction(stride, False))
    mask = re.fullmatch(rf"and i64 {V}, (-?\d+)", defs.get(n, ""))
    multiple = mask and (int(mask[1]) & (stride - 1)) == 0
    n = e.emit(f"freeze i64 {n}")
    # Already unrolled hardware carry chains amortize a call more slowly.
    threshold = 32 if stride == 8 and any(ADC.fullmatch(rhs) for _, rhs in ops) else 8
    small = e.emit(f"sub i64 {n}, {threshold}")
    e.check(f"icmp ult i64 {small}, {(1<<60)-threshold}")
    if stride > 1 and not multiple:
        remainder = e.emit(f"and i64 {n}, {stride-1}")
        e.check(f"icmp eq i64 {remainder}, 0")
    dst, src = base
    scope = disjoint_scope(blocks[h], pairs, metadata)
    if dst != src and not scope:
        left = e.emit(f"ptrtoint ptr {dst} to i64")
        right = e.emit(f"ptrtoint ptr {src} to i64")
        span = e.emit(f"shl i64 {n}, 3")
        diff = e.emit(f"sub i64 {left}, {right}")
        back = e.emit(f"sub i64 {right}, {left}")
        ge = e.emit(f"icmp uge i64 {diff}, {span}")
        le = e.emit(f"icmp uge i64 {back}, {span}")
        separate = e.emit(f"and i1 {ge}, {le}")
        same = e.emit(f"icmp eq i64 {diff}, 0")
        e.guards.append(e.emit(f"or i1 {same}, {separate}"))
    if initial not in ("0", "1", "true", "false") and width > (64 if mul else 1):
        e.check(f"icmp ule {ty} {initial}, {(1<<64)-1 if mul else 1}")
    if initial in ("0", "1", "true", "false"):
        cin = {"true": "1", "false": "0"}.get(initial, initial)
    elif width == 64:
        cin = initial
    else:
        op = "trunc" if width > 64 else "zext"
        cin = e.emit(f"{op} {ty} {initial} to i64", True)
    args = [f"ptr {dst}", f"ptr {src}"]
    if mul:
        args.append(f"i64 {ext[3] if wide else factor}")
    result = e.call(
        "adx_mul_acc" if mul else "adx_add_carry", args + [f"i64 {n}", f"i64 {cin}"]
    )
    if width != 64:
        op = "zext" if width > 64 else "trunc"
        result = e.emit(f"{op} i64 {result} to {ty}", True)
    require(cout not in ivs.values())
    e.merge(exit, {cout: (ty, result), **{x: ("i64", n) for x in ivs.values()}}, local)
    e.meta = dict(
        stride=stride,
        threshold=threshold,
        alias=("scoped-noalias" if scope else "equal-or-disjoint"),
        alias_scope=scope,
        length=n,
        carry=initial,
    )
    return e


def lut_data(text):
    result = {}
    for m in re.finditer(
        rf"^@({NAME}) = (?:private|internal) (?:unnamed_addr )?constant \[(128|256) x i(1|8)\] (.*)$",
        text,
        re.M,
    ):
        size, w, raw = int(m[2]), int(m[3]), m[4]
        if raw.startswith('c"') and w == 8:
            data = raw[2:].split('"')[0]
            vals = [
                int(c[1:], 16) if c.startswith("\\") else ord(c)
                for c in re.findall(r"\\[0-9A-Fa-f]{2}|[^\\]", data)
            ]
        elif raw.startswith("["):
            items = raw[1:].split("]")[0].split(", ")
            if not all(re.fullmatch(rf"i{w} (?:true|false|-?\d+)", s) for s in items):
                continue
            vals = [bv(x.split()[1], w).as_long() for x in items]
        else:
            continue
        if len(vals) == size:
            result[m[1]] = (w, vals)
    return result


def table(idx, vals, w):
    # A single constant bitvector avoids arrays and quantified axioms.
    packed = sum(v << (w * i) for i, v in enumerate(vals))
    bits = len(vals) * w
    return resize(z.LShR(bv(packed, bits), resize(idx, bits) * w), w)


def predicate(expr, byte, mode):
    require(z.is_bv(expr) and expr.size() == 1)
    bits = sum(
        z.simplify(z.substitute(expr, (byte, bv(i, 8)))).as_long() << i
        for i in range(129)
    )
    spec = AsciiPredicate(bits & ((1 << 128) - 1), bool(bits >> 128), mode)
    lo, hi, invert = compile_ascii_nibble_luts(spec)
    x = table(byte & 15, lo, 8) & table(z.LShR(byte, 4), hi, 8)
    proof = prove(
        expr != bit(x == 0 if invert else x != 0), "IR byte predicate vs nibble tables"
    )
    return spec, proof


def scan(blocks, h, latch, defs, seq, tables, enabled, sig=""):
    # rustc canonicalizes small unions of byte equalities into a switch.
    # Only the two-successor form is an ASCII scan. Keep the header intact
    # for scalar replay and consume *every* case in the SMT predicate.
    cases = None
    if "switch i8" in blocks[h]:
        if __package__.startswith("tools."):
            from ..pare_x86_cegis_vec.ir_rewrite import split, SWITCH, CASE
        else:
            from pare_x86_cegis_vec.ir_rewrite import split, SWITCH, CASE
        ops, term = split(blocks[h])
        match = SWITCH.fullmatch(term[0])
        require(latch != h and match and term[-1] == "]")
        items = [CASE.fullmatch(row) for row in term[1:-1]]
        require(items and all(items))
        require(all(item[2] == items[0][2] for item in items))
        br = (match[1], items[0][2], match[2])
        cases = [int(item[1]) for item in items]
    else:
        ops, br = parse_block(blocks[h])
    local = {v for v, _ in ops}
    phi, pre = phis(ops, latch)
    header_ops = list(ops)
    header_len = len(header_ops)
    e = Edit(blocks, h, pre, seq)
    single = latch == h
    if not single:
        require((br[1] == latch) != (br[2] == latch))
        tail, test = parse_block(blocks[latch])
        local.update(v for v, _ in tail)
        ty, nxt, end, exit = bound(tail, test, h)
        ops += tail
    else:
        require((br[1] == h) != (br[2] == h))
        exit = br[2] if br[1] == h else br[1]
        tests = [
            (v, m)
            for v, r in ops
            if (m := CMP.fullmatch(r))
            and m[2] in ("ptr", "i64")
            and m[3] in {p[2] for p in phi.values()}
        ]
        require(len(tests) == 1)
        cond, m = tests[0]
        ty, nxt, end = m[2], m[3], m[4]
        require(m[1] in ("eq", "ne"))
        test_is_end = m[1] == "eq"
    require(end not in local and end.startswith("%"))
    ivs = {}
    for iv, (kind, start, out, _) in phi.items():
        require(start not in local and out in local)
        rhs = defs.get(out, "")
        if kind == "ptr":
            step = GEP.fullmatch(rhs)
            require(step and step.groups() == ("i8", iv, "1"))
        elif kind == "i64":
            require(inc(rhs, iv, 1))
        else:
            raise Reject("non-IV scan state")
        ivs[out] = iv
    require(nxt in ivs)
    base_iv = ivs[nxt]
    start = phi[base_iv][1]
    if ty == "ptr":
        gep = GEP.fullmatch(defs.get(end, ""))
        require(gep and gep[1] == "i8" and gep[2] == start)
        base, n = start, gep[3]
        addr = base_iv
    else:
        require(ty == "i64")
        candidates = [
            (name, m[2])
            for name, r in header_ops
            if (m := GEP.fullmatch(r)) and m[1] == "i8" and m[3] == base_iv
        ]
        require(len(candidates) == 1)
        addr, base = candidates[0]
        n = end
    require(base not in local and n not in local)
    byte = z.BitVec("byte", 8)
    env = {}
    lookups = {}
    read = False
    last = z.BitVec("is_last", 1)
    for idx, (name, rhs) in enumerate(ops):
        require(name is not None)
        if name in ivs or (name == addr and ty == "i64"):
            continue
        if single and name == cond:
            env[name] = last if test_is_end else ~last
        elif m := LOAD.fullmatch(rhs):
            # S1L soundness: every memory load must reside in the loop header and
            # dominate the header's conditional exit branch so rewriting NEVER
            # introduces a speculative read the original loop would not perform.
            require(idx < header_len, "load must dominate header exit")
            if m[2] == addr and m[1] == "8":
                require(not read)
                env[name] = byte
                read = True
            else:
                require(m[2] in lookups)
                w, vals, lut_idx = lookups[m[2]]
                require(w == int(m[1]))
                e.proofs.append(prove(z.UGE(lut_idx, len(vals)), "constant table bounds"))
                env[name] = table(lut_idx, vals, w)
        elif m := re.fullmatch(
            rf"getelementptr inbounds (?:nuw )?i(1|8), ptr @({NAME}), i64 ({V})", rhs
        ):
            require(m[2] in tables)
            w, vals = tables[m[2]]
            lookups[name] = w, vals, value(env, m[3], 64)
        else:
            env[name] = lift(rhs, env)
    require(read)
    if cases:
        tested = value(env,br[0],8)
        more = bit(z.Or(*(tested==v for v in cases)))
    else:
        more = value(env, br[0], 1)
    if br[1] != latch:
        more = ~more
    if single:
        p = z.simplify(z.substitute(more, (last, bv(0, 1))))
        e.proofs.append(prove(more != (p & ~last), "combined exit test"))
        # Single-block all/any returns the last predicate (or its inverse).
        uses = (
            set().union(*(names(b) for label, b in blocks.items() if label != h))
            & local
        )
        require(len(uses) == 1)
        (out,) = uses
        answer = value(env, out, 1)
        try:
            proof = prove(z.And(more == 0, answer != p), "boolean result")
        except Reject:
            proof = prove(z.And(more == 0, answer == p), "inverted boolean result")
        e.proofs.append(proof)
        mode = "all_match"
    else:
        p = more
        mode = "find_first_mismatch"
    spec, proof = predicate(p, byte, mode)
    e.proofs.extend([proof, induction(1, True)])
    short = short_groups()
    stop = short.BytePredicate.from_callable(lambda x: not spec.eval_byte(x))
    e.spec = spec
    e.k = synth(spec) if {"avx2", "bmi1"} <= enabled else None
    e.meta = dict(
        mode=mode, non_ascii_match=spec.non_ascii_match, loop_blocks=[h] if single else [h, latch]
    )
    if e.k:
        e.meta.update(lo_lut_hex=e.k.metadata["lo_lut_hex"], hi_lut_hex=e.k.metadata["hi_lut_hex"])
    start = start if ty == "i64" else "0"
    groups = short.Groups(e, short.LoopSpec("scan_until", predicate=stop), enabled, None, phi, None)
    groups.apply(n, start, (base, start), None, local, exit, sig)
    return e


def short_groups():
    # Imported lazily because CEGIS also uses the shared LLVM parser here.
    if __package__.startswith("tools."):
        from ..pare_x86_cegis_vec import shortstr
    else:
        from pare_x86_cegis_vec import shortstr
    return shortstr


def rewrite(text):
    sites = []
    kernels = {}
    declarations = {}
    rejected = Counter()
    if 'target triple = "x86_64-unknown-linux-gnu"' not in text or "__pare_ls_" in text:
        return text, sites, kernels, rejected
    attrs = dict(re.findall(r"^attributes #(\d+) = \{ (.*) \}$", text, re.M))
    tables = lut_data(text) if "constant [" in text else {}

    metadata = set(re.findall(r"^!(\d+) = !\{!\d+(?:, !\d+)*\}$", text, re.M))

    helpers = []
    reserved = set(re.findall(r"@__short_long\.([-a-zA-Z$._0-9]+)\(", text))

    def function(match):
        sig, fn, group, body = match.groups()
        if fn in reserved or " = phi " not in body or re.search(r"\b(?:cv|ls)\.\d+\.", body):
            return match[0]
        features = re.findall(r'"target-features"="([^"]*)"', attrs.get(group, ""))
        if len(features) > 1 or '"target-features"' in sig:
            return match[0]
        enabled = short_groups().features(features[0] if features else "")
        allow_adx = {"adx", "bmi2"} <= enabled and "store i64 " in body
        allow_scan = "load i8," in body
        if not (allow_adx or allow_scan):
            return match[0]
        body = re.sub(r"^  uselistorder .*\n", "", body, flags=re.M)
        marks = list(LABEL.finditer(body))
        if marks and marks[0].start():
            # Disassembled bitcode often drops local names. LLVM numbers
            # the implicit entry block immediately before its first result.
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
            m[1]: body[m.end() : marks[i + 1].start() if i + 1 < len(marks) else len(body)]
            for i, m in enumerate(marks)
        }
        defs = {m[1]: clean(m[2]) for m in re.finditer(rf"^  ({V}) = (.*)$", body, re.M)}
        initial = len(sites)
        for h in list(blocks):
            block = blocks[h]
            if " = phi " not in block:
                continue
            if allow_adx and "store i64 " in block and "load i64," in block:
                candidates = [None]
            elif allow_scan and "load i8," in block and "store " not in block:
                candidates = [
                    l
                    for l in re.findall(rf"label %({NAME})", block)
                    if l in blocks and h in re.findall(rf"label %({NAME})", blocks[l])
                ]
            else:
                continue
            for latch in candidates:
                try:
                    if latch is None:
                        e = adx(blocks, h, defs, len(sites), metadata)
                        e.apply()
                    else:
                        e = scan(blocks, h, latch, defs, len(sites), tables, enabled, sig)
                except Reject as ex:
                    rejected[str(ex)] += 1
                    continue
                if e.k:
                    kernels[e.k.symbol] = e.spec
                    declarations[e.k.symbol] = e.decl
                if latch:
                    declarations.update(e.intrinsics)
                if hasattr(e, "helper"):
                    helpers.append(e.helper)
                sites.append(
                    dict(
                        function=fn,
                        header=h,
                        preheader=e.pre,
                        family=e.k.family if e.k else "inline_ascii_mask",
                        symbol=e.k.symbol if e.k else None,
                        features=(
                            (["avx2", "bmi1"] if e.k else e.meta.get("inline_features", []))
                            if latch
                            else ["adx", "bmi2"]
                        ),
                        proofs=e.proofs,
                        **e.meta,
                    )
                )
                break
        if len(sites) == initial:
            return match[0]
        updated = "".join(label + ":\n" + s + "\n" for label, s in blocks.items())
        updated = re.sub(r"^  uselistorder .*\n", "", updated, flags=re.M)
        return sig + updated + "}"

    result = FUNCTION.sub(function, text)
    if sites:
        # The added uses of shared constants invalidate module permutations.
        result = re.sub(r"^uselistorder(?:_bb)? .*\n", "", result, flags=re.M)
        result += "\n"+"\n".join(helpers)+"\n"
        result += "\n" + short_groups().declarations(result,declarations) + "\n"
    return result, sites, kernels, rejected
