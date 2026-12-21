"""Shared short byte groups. The straight-line emitter constructs the SMT
interpretation of each operation as it emits it. All loads are align 1.
An arbitrary byte suffices for lane-local operations (no horizontal shifts).
"""

from copy import deepcopy
from functools import cache
import re
import z3 as z

from . import cegis_synth
from .proof import inline_certificate, store
from .spec import BytePredicate, LoopSpec
from .ir_rewrite import ir, prove, require, disjoint, split, SWITCH, CASE

V = "<16 x i8>"
H = 0x8080808080808080
ONES = 0x0101010101010101
LO = H - ONES
PAGE = 4096
WORD_BYTES = 64 // 8
LONG = 2 * 32


def features(flags):
    flags = set(flags.split(","))
    off = {f[1:] for f in flags if f.startswith("-")}
    on = {f[1:] for f in flags if f.startswith("+")} - off
    # LLVM target features are not necessarily printed with implied bits.
    # An explicit negative wins even if the input list is contradictory.
    chain = ("sse2", "sse3", "ssse3", "sse4.1", "sse4.2", "avx", "avx2")
    on.add("sse2")
    if "sse" in off or "soft-float" in on:
        off.add("sse2")
    for i, f in enumerate(chain):
        if f in off:
            on.difference_update(chain[i:])
            break
    for i, f in enumerate(chain):
        if f in on:
            on.update(chain[:i])
    if "bmi" in on and "bmi1" not in off:
        on.add("bmi1")
    if "bmi" in off:
        on.discard("bmi1")
    return on


def declarations(text, decls):
    """LLVM disallows a second declaration even when the types agree."""
    return "\n".join(
        d
        for name, d in decls.items()
        if not re.search(r"^declare [^\n]*@" + re.escape(name) + r"\(", text, re.M)
    )


def cttz(x):
    w = x.size()
    out = ir.bv(w, w)
    for i in reversed(range(w)):
        out = z.If(z.Extract(i, i, x) == 1, ir.bv(i, w), out)
    return out


def ctpop(x):
    return sum(ir.resize(z.Extract(i, i, x), x.size()) for i in range(x.size()))


@cache
def reduction(count, invert):
    # Even a mask with arbitrary non-MSB bits must work (e.g. raw ASCII).
    v = z.BitVec("vector", 128)
    signs = [z.Extract(i * 8 + 7, i * 8 + 7, v) for i in range(16)]
    mask = z.ZeroExt(16, z.Concat(*reversed(signs)))
    if invert:
        mask = mask ^ 0xFFFF
    ref = ir.bv(0 if count else 16, 32)
    for i in reversed(range(16)):
        b = z.Extract(i * 8 + 7, i * 8, v)
        ref = z.If((b < 0) != invert, ref + 1 if count else ir.bv(i, 32), ref)
    got = ctpop(mask) if count else cttz(mask | (1 << 16))
    return prove(
        z.Or(got != ref, (mask == 0) != (ref == (0 if count else 16))),
        "pmovmskb + " + ("ctpop" if count else "sentinel cttz"),
        fixed=True,
    )


@cache
def bounds(width, overlap):
    """Induction step with the same width, advance and page test as the CFG."""
    n, i, j, x, p = z.BitVecs("n at first lane base", 64)
    limit = n - width
    nxt = i + width
    off = i + j
    pre = z.And(
        z.UGE(n, width),
        z.ULT(n, 1 << 63),
        z.ULE(i, limit),
        z.ULE(j, width),
        z.ULT(x, width),
        z.ULE((p + i) & (PAGE - 1), PAGE - width),
    )
    resume = z.If(off == n, n - 1, off)
    step = z.If(z.UGT(nxt, limit), limit, nxt) if overlap else nxt
    more = z.ULT(nxt, n) if overlap else z.ULE(nxt, limit)
    bad = z.Or(
        z.UGE(i + x, n),
        ((p + i + x) >> 12) != ((p + i) >> 12),
        z.UGE(resume, n),
        z.And(z.ULT(j, width), resume != off),
        z.And(more, z.Or(z.ULE(step, i), z.UGT(step, limit), z.UGT(step, nxt))),
        z.And(z.Not(more), z.ULT(nxt, n) if overlap else z.UGE(n - nxt, width)),
    )
    return prove(
        z.And(pre, bad),
        f"{width}B progress, replay, length and page bounds (overlap={overlap})",
        fixed=True,
    )


@cache
def whole_page():
    p, n, x = z.BitVecs("base length lane", 64)
    valid = z.And(z.ULE(n, PAGE - (p & (PAGE - 1))), z.ULT(x, n))
    return prove(
        z.And(valid, z.Or(z.UGT(n, PAGE), (p >> 12) != ((p + x) >> 12))),
        "whole span within initial page",
        fixed=True,
    )


class Unsupported(Exception):
    """No compact lane implementation for these features."""


class Body:
    def __init__(self, prefix, decls, spec, arg, enabled):
        self.prefix, self.decls, self.spec = prefix, decls, spec
        self.arg, self.enabled = arg, enabled
        self.proofs = []
        self.lines = []
        self.ssse3 = False
        self.count = spec.kind == "count_match"
        self.param = z.BitVec("needle", 8)

    def op(self, rhs):
        name = "%" + self.prefix + str(len(self.lines))
        self.lines.append(f"  {name} = {rhs}\n")
        return name

    def intrinsic(self, name, ty, args):
        signature = ", ".join(t for t, _ in args)
        values = ", ".join(t + " " + v for t, v in args)
        self.decls[name] = f"declare {ty} @{name}({signature})"
        return self.op(f"call {ty} @{name}({values})")

    def expect(self, x):
        if self.arg:
            return x == self.param if self.spec.param_kind == "eq_byte" else x != self.param
        return ir.table(x, self.spec.predicate.to_lut256(), 1) == 1

    def swar(self, ptr):
        """Prove the *first* hit. A subtract-borrow can mark later bytes.
        Counting and complementing require a borrow-free per-byte mask.
        """
        p = self.spec.predicate
        inv = self.spec.param_kind == "ne_byte"
        ascii_bit = p and p.bits256 in ((1 << 128) - 1, ((1 << 128) - 1) << 128)
        if not self.arg and not ascii_bit:
            if p.popcount() >= 254:
                inv, p = True, p.complement()
            if not 1 <= p.popcount() <= 2:
                raise Unsupported
        x = self.op(f"load i64, ptr {ptr}, align 1"), z.BitVec("word", 64)

        def binary(op, a, b):
            if isinstance(b, int):
                b = (str(b), ir.bv(b, 64))
            rhs = f"{op} i64 {a[0]}, {b[0]}"
            return self.op(rhs), ir.lift(f"{op} i64 %x, %y", {"%x": a[1], "%y": b[1]})

        if ascii_bit:
            mask = binary("and", x, H)
            inv = bool(p.bits256 & 1)
        else:
            if self.arg:
                val = self.op(f"zext i8 {self.arg} to i64"), z.ZeroExt(56, self.param)
                needles = [binary("mul", val, ONES)]
            else:
                needles = [c * ONES for c in p.matching_bytes()]
            mask = None
            for c in needles:
                y = binary("xor", x, c)
                if inv or self.count:
                    t = binary("add", binary("and", y, LO), LO)
                    m = binary("xor", binary("and", binary("or", t, y), H), H)
                else:
                    m = binary(
                        "and", binary("and", binary("sub", y, ONES), binary("xor", y, -1)), H
                    )
                mask = m if mask is None else binary("or", mask, m)
        if inv:
            mask = binary("xor", mask, H)
        ref = ir.bv(0 if self.count else 8, 64)
        for i in reversed(range(8)):
            b = z.Extract(i * 8 + 7, i * 8, x[1])
            match = self.expect(b)
            ref = z.If(match, ref + 1 if self.count else ir.bv(i, 64), ref)
        if self.count:
            result = self.intrinsic("llvm.ctpop.i64", "i64", [("i64", mask[0])])
            got = ctpop(mask[1])
        else:
            self.mask = mask[0]
            n = self.intrinsic("llvm.cttz.i64", "i64", [("i64", mask[0]), ("i1", "false")])
            result = self.op(f"lshr i64 {n}, 3")
            got = z.LShR(cttz(mask[1]), 3)
        self.proofs.append(
            prove(
                z.Or(got != ref, (mask[1] == 0) != (ref == (0 if self.count else 8))),
                "SWAR u64 vs eight scalar bytes",
            )
        )
        return result, x[0]

    def const(self, c):
        return f"splat (i8 {c})", ir.bv(c, 8)

    def binary(self, op, a, b):
        text = self.op(f"{op} {V} {a[0]}, {b[0]}")
        return text, ir.lift(f"{op} i8 %x, %y", {"%x": a[1], "%y": b[1]})

    def compare(self, op, a, b):
        v = self.op(f"icmp {op} {V} {a[0]}, {b[0]}")
        bit = ir.lift(f"icmp {op} i8 %x, %y", {"%x": a[1], "%y": b[1]})
        return self.op(f"sext <16 x i1> {v} to {V}"), z.SignExt(7, bit)

    def lut(self, table, index):
        if "ssse3" not in self.enabled:
            raise Unsupported
        self.ssse3 = True
        data = "<" + ", ".join(f"i8 {v}" for v in table) + ">"
        v = self.intrinsic("llvm.x86.ssse3.pshuf.b.128", V, [(V, data), (V, index[0])])
        return v, z.If(index[1] < 0, ir.bv(0, 8), ir.table(index[1] & 15, table, 8))

    def predicate(self, x, p):
        if self.arg:
            one = self.op(f"insertelement {V} poison, i8 {self.arg}, i64 0")
            needle = self.op(f"shufflevector {V} {one}, {V} poison, <16 x i32> zeroinitializer")
            return self.compare("eq", x, (needle, self.param)), self.spec.param_kind == "ne_byte"
        if p.is_constant():
            return self.const(0), bool(p.bits256)
        if p.bits256 in ((1 << 128) - 1, ((1 << 128) - 1) << 128):
            return x, bool(p.bits256 & 1)
        # Prefer single equality over the complementary wrapping range.
        inv = p.popcount() > 128
        q = p.complement() if inv else p
        runs = cegis_synth._circular_runs(q)
        if len(runs) <= 4:
            mask = None
            for lo, w in runs:
                if w == 1:
                    v = self.compare("eq", x, self.const(lo))
                else:
                    shifted = self.binary("sub", x, self.const(lo)) if lo else x
                    v = self.compare("ult", shifted, self.const(w))
                mask = v if mask is None else self.binary("or", mask, v)
            return mask, inv
        # Two 8-row banks cover arbitrary 256-entry predicates. A uniform
        # upper half needs only one bank, using PSHUFB's zeroing sign bit.
        if p.is_uniform_high():
            inv = bool(p.high_128)
            q = p.complement() if inv else p
        hi = self.binary("lshr", x, self.const(4))
        lo = self.binary("and", x, self.const(15)) if q.high_128 else x

        def bank(offset):
            cols = [
                sum(int(q.eval_byte(offset + 16 * h + c)) << h for h in range(8)) for c in range(16)
            ]
            rows = [1 << (r % 8) if (r >> 3) == (offset >> 7) else 0 for r in range(16)]
            return self.binary("and", self.lut(cols, lo), self.lut(rows, hi))

        v = bank(0)
        if q.high_128:
            v = self.binary("or", v, bank(128))
        return self.compare("eq", v, self.const(0)), not inv

    def transform(self, x):
        t = self.spec.transform.table
        for op, fn, c in (
            ("xor", int.__xor__, t[0]),
            ("and", int.__and__, t[255]),
            ("or", int.__or__, t[0]),
            ("add", int.__add__, t[0]),
        ):
            if all(v == fn(i, c) & 255 for i, v in enumerate(t)):
                return self.binary(op, x, self.const(c))
        delta = {(v - i) & 255 for i, v in enumerate(t) if v != i}
        if len(delta) == 1:
            change = BytePredicate.from_callable(lambda i: t[i] != i)
            mask, inv = self.predicate(x, change)
            if inv:
                mask = self.binary("xor", mask, self.const(255))
            # A sign-only predicate is not a full mask.
            if change.popcount() == 128:
                mask = self.compare("slt", mask, self.const(0))
            return self.binary("add", x, self.binary("and", mask, self.const(delta.pop())))
        hi = [t[i << 4] ^ t[0] for i in range(16)]
        if all(v == t[i & 15] ^ hi[i >> 4] for i, v in enumerate(t)):
            return self.binary(
                "xor",
                self.lut(t[:16], self.binary("and", x, self.const(15))),
                self.lut(hi, self.binary("lshr", x, self.const(4))),
            )
        raise Unsupported

    def vector(self, ptr):
        if "sse2" not in self.enabled:
            raise Unsupported
        x = self.op(f"load {V}, ptr {ptr}, align 1"), z.BitVec("lane", 8)
        if self.spec.transform:
            v, value = self.transform(x)
            ref = ir.table(x[1], self.spec.transform.table, 8)
            self.proofs.append(prove(value != ref, "inline transform vs scalar byte"))
            return None, v
        v, inv = self.predicate(x, self.spec.predicate)
        self.proofs.append(
            prove((v[1] < 0) != (self.expect(x[1]) != inv), "inline predicate MSB vs scalar byte")
        )
        self.proofs.append(reduction(self.count, inv))
        mask = self.intrinsic("llvm.x86.sse2.pmovmskb.128", "i32", [(V, v[0])])
        if inv:
            mask = self.op(f"xor i32 {mask}, 65535")
        if self.count:
            result = self.intrinsic("llvm.ctpop.i32", "i32", [("i32", mask)])
        else:
            self.mask = mask
            mask = self.op(f"or i32 {mask}, 65536")
            result = self.intrinsic("llvm.cttz.i32", "i32", [("i32", mask), ("i1", "false")])
        return self.op(f"zext i32 {result} to i64"), x[0]


def tail_version(sig, blocks, pre):
    """Only clone small C ABI leaves with a pure, replayable entry.
    The long version has the same arguments and scalar exits. A tail
    transfer keeps caller-saved state dead across the long-path boundary.
    """
    if pre != next(iter(blocks)) or len(blocks) > 8 or "!dbg" in sig:
        return
    m = re.fullmatch(
        rf"define (?:dso_local |internal |private )?(?:noundef )?(?:range\(i64 -?\d+, -?\d+\) )?"
        rf"(zeroext i1|i64|ptr|void) @({ir.NAME})\(([^@]*)\) (?:unnamed_addr )?#(\d+)"
        rf"(?: personality ptr @{ir.NAME})?(?: !guid !\d+)? \{{\n",
        sig,
    )
    if not m:
        return
    ret, fn, args, group = m.groups()
    vals = []
    for a in re.split(r", (?=(?:i64|i8|ptr) )", args):
        arg = re.fullmatch(
            rf"(i64|ptr|i8) (?:(?:noalias|nofree|nonnull|noundef|readonly|writeonly|"
            rf"captures\([^()]*\)|range\(i64 -?\d+, -?\d+\)) )*({ir.V})",
            a,
        )
        if not arg or "noundef" not in a:
            return
        vals.append(" ".join(arg.groups()))
    entry = [
        ir.clean(l)
        for l in blocks[pre].splitlines()
        if l.strip() and not l.lstrip().startswith(";")
    ]
    if not entry or not ir.BR.fullmatch(entry[-1]):
        return
    for row in entry[:-1]:
        a = ir.ASSIGN.fullmatch(row)
        if not a or not (ir.CMP.fullmatch(a[2]) or ir.GEP.fullmatch(a[2])):
            return
    if any(re.search(r"\b(?:ls|cv)\.\d+\.", b) for b in blocks.values()):
        return
    if not all("call " not in l or "@llvm." in l for b in blocks.values() for l in b.splitlines()):
        return
    name = "@__short_long." + fn
    define = f"define internal {ret} {name}({args}) #{group} {{\n"
    call = f"tail call {ret} {name}(" + ", ".join(vals) + ")"
    return define, call, ret.split()[-1]


class Groups:
    """Build the dispatch tree only after validation. The single resume
    block supplies every original induction variable to the scalar loop.
    """

    def __init__(self, e, spec, enabled, arg, phi, acc):
        self.e, self.spec, self.arg, self.phi, self.acc = e, spec, arg, phi, acc
        self.scan = spec.kind in ("scan_until", "scan_and_copy")
        self.copy = spec.kind == "scan_and_copy"
        self.paths = {}
        self.masks = {}
        self.exits = []
        self.code = {}
        self.serial = 0
        self.tail = None
        e.intrinsics = {}
        for width in (8, 16):
            if width == 8 and spec.transform:
                continue
            prefix = e.prefix + f"w{width}."
            body = Body(prefix, {}, spec, arg, enabled)
            try:
                result, data = (body.swar if width == 8 else body.vector)("%" + prefix + "ptr")
            except Unsupported:
                continue
            if width == 8:
                self.word = body
            self.paths[width] = (body.lines, result, data)
            if self.scan:
                self.masks[width] = body.mask
            e.intrinsics.update(body.decls)
            e.proofs.extend(body.proofs)
            if width == 16:
                e.meta["inline_antt"] = inline_certificate(store())
                e.meta["inline_features"] = ["sse2"] + (["ssse3"] if body.ssse3 else [])
        e.meta["inline_widths"] = list(self.paths)
        if e.k:
            self.paths[32] = None
        require(self.paths, "no supported byte group")
        e.meta["threshold"] = min(self.paths)
        self.long = LONG if 16 in self.paths or self.copy or spec.transform else 32
        if e.k:
            e.meta["leaf_threshold"] = self.long
            if len(self.paths) == 1:
                e.meta["threshold"] = self.long
        self.label = e.prefix + "entry"
        self.code[self.label] = ""

    def line(self, text):
        self.code[self.label] += "  " + text + "\n"

    def op(self, text):
        name = "%" + self.e.prefix + "g" + str(self.serial)
        self.serial += 1
        self.line(name + " = " + text)
        return name

    def block(self, name):
        self.label = name
        self.code[name] = ""

    def br(self, cond, yes, no, cold=False):
        # Prefer the first successor when the other is a cold exit or leaf.
        md = ', !prof !{!"branch_weights", i32 16, i32 1}' if cold else ""
        self.line(f"br i1 {cond}, label %{yes}, label %{no}" + md)

    def resume(self, off, total=None):
        self.exits.append((self.label, off, total))

    def length(self, n):
        # Avoid even an IR freeze on noundef arguments and integer literals.
        if not n.startswith("%") or n in self.defined:
            return n
        return self.op(f"freeze i64 {n}")

    def address(self, addr):
        base, index = addr
        if index != "0":
            base = self.op(f"getelementptr i8, ptr {base}, i64 {index}")
        return self.op(f"freeze ptr {base}")

    def room(self, ptr, width):
        a = self.op(f"ptrtoint ptr {ptr} to i64")
        low = self.op(f"and i64 {a}, {PAGE-1}")
        return self.op(f"icmp ule i64 {low}, {PAGE-width}")

    def leaf(self, p, d):
        args = [f"ptr {p}", "i64 32"]
        if d:
            args.insert(0, f"ptr {d}")
        if self.arg:
            args.append(f"i8 zeroext {self.arg}")
        ret = "void" if self.spec.transform else "i64"
        types = ", ".join(
            "ptr captures(none)" if x.startswith("ptr") else x.rsplit(" ", 1)[0] for x in args
        )
        effects = "readwrite" if d else "read"
        sym = self.e.k.symbol
        self.e.decl = f"declare hidden {ret} @{sym}({types}) nounwind nofree nosync willreturn memory(argmem: {effects})"
        call = f"call {ret} @{sym}(" + ", ".join(args) + ")"
        if ret == "void":
            self.line(call)
        else:
            return self.op(call)

    def ascii_leaf(self, base, n):
        # LoopSynth's pinned leaf consumes the entire span including tails.
        self.e.proofs.append(whole_page())
        a = self.op(f"ptrtoint ptr {base} to i64")
        off = self.op(f"and i64 {a}, {PAGE-1}")
        left = self.op(f"sub i64 {PAGE}, {off}")
        self.br(self.op(f"icmp ule i64 {n}, {left}"), self.e.prefix + "call", self.e.guard)
        self.block(self.e.prefix + "call")
        result = self.e.call(self.e.spec, [f"ptr {base}", f"i64 {n}"])
        self.code[self.label] += "".join(self.e.after)
        if self.e.spec.mode == "all_match":
            # The boolean leaf has no mismatch index. On failure rediscover
            # the original exit, with all of its live values, from the start.
            ok = self.op(f"icmp ne i8 {result}, 0")
            result = self.op(f"select i1 {ok}, i64 {n}, i64 0")
        self.resume(result)
        self.line(f"br label %{self.e.fast}")

    def group(self, w, n, source, dest):
        e = self.e
        if w == 32 and self.tail:
            call, ret = self.tail
            if ret == "void":
                self.line(call)
                self.line("ret void")
            else:
                result = self.op(call)
                self.line(f"ret {ret} {result}")
            return
        if w == 32 and hasattr(e, "spec"):
            self.ascii_leaf(source, n)
            return
        if w == 8 and 16 in self.paths:
            # At most seven trailing bytes remain. Keep the scalar loop
            # available without a second word loop or live mask constants.
            e.proofs.append(bounds(w, False))
            body = e.prefix + "word"
            safe = self.room(source, w)
            if dest:
                valid = self.room(dest, w)
                safe = self.op(f"and i1 {safe}, {valid}")
            self.br(safe, body, e.guard)
            self.block(body)
            lines, result, data = self.paths[w]
            self.code[body] += "".join(lines).replace("%" + e.prefix + "w8.ptr,", source + ",")
            if self.copy:
                self.br(self.op(f"icmp eq i64 {result}, 8"), body + "store", e.guard)
                self.block(body + "store")
                self.line(f"store i64 {data}, ptr {dest}, align 1")
            if self.acc:
                count = self.op(f"add i64 {self.phi[self.acc][1]}, {result}")
                self.resume("8", count)
            else:
                self.resume(result)
            self.line(f"br label %{e.fast}")
            return
        overlap = self.scan and not dest and w != 32
        e.proofs.append(bounds(w, overlap))
        prefix = e.prefix + f"w{w}."
        limit = self.op(f"sub i64 {n}, {w}")
        pre = self.label
        self.line(f"br label %{prefix}check")
        self.block(prefix + "check")
        body = prefix + "body"
        latch = prefix + "store" if self.copy and w != 32 else body
        at, step, updated = ("%" + prefix + s for s in ("at", "step", "updated"))
        self.line(f"{at} = phi i64 [ 0, %{pre} ], [ {step}, %{latch} ]")
        total = None
        if self.acc:
            total = self.op(f"phi i64 [ {self.phi[self.acc][1]}, %{pre} ], [ {updated}, %{latch} ]")
        p = "%" + prefix + "ptr"
        self.line(f"{p} = getelementptr i8, ptr {source}, i64 {at}")
        safe = self.room(p, w)
        d = None
        if dest:
            d = self.op(f"getelementptr i8, ptr {dest}, i64 {at}")
            valid = self.room(d, w)
            safe = self.op(f"and i1 {safe}, {valid}")
        self.resume(at, total)
        self.br(safe, body, e.fast)
        self.block(body)
        if w == 32:
            result = self.leaf(p, d)
        else:
            lines, result, data = self.paths[w]
            self.code[body] += "".join(lines)
            if self.copy:
                # No speculative writes before a stop. A partial group is
                # replayed entirely by the original scalar loop.
                self.resume(at)
                self.br(self.op(f"icmp eq i64 {result}, {w}"), latch, e.fast)
                self.block(latch)
            if d:
                ty = V if w == 16 else "i64"
                self.line(f"store {ty} {data}, ptr {d}, align 1")
        if self.acc:
            self.line(f"{updated} = add i64 {total}, {result}")
            total = updated
        nxt = self.op(f"add i64 {at}, {w}")
        if overlap:
            # Cover a final short suffix with a second, overlapping group.
            # Only reads are repeated, and the previous group had no hit.
            more = self.op(f"icmp ult i64 {nxt}, {n}")
            last = self.op(f"icmp ugt i64 {nxt}, {limit}")
            self.line(f"{step} = select i1 {last}, i64 {limit}, i64 {nxt}")
        else:
            cmp = "ult" if self.copy and w == 32 else "ule"
            more = self.op(f"icmp {cmp} i64 {nxt}, {limit}")
            self.line(f"{step} = add i64 {at}, {w}")
        end = nxt
        if self.scan and (w == 32 or not self.copy):
            full = self.op(f"icmp eq i64 {result}, {w}")
            more = self.op(f"and i1 {more}, {full}")
            end = self.op(f"add i64 {at}, {result}")
        self.resume(end, total)
        self.br(more, prefix + "check", e.fast)

    def returns_index(self, n, exit):
        """A two-block scan may return its offset directly iff every
        failure edge returns an IV starting at zero and success returns n.
        Only a pure comparison/assume block may intervene on failure.
        """
        e = self.e
        path = e.meta.get("loop_blocks", [])
        if len(path) != 2 or exit not in e.blocks:
            return False
        h, latch = path

        def ops(label):
            return [
                ir.clean(s)
                for s in e.blocks[label].splitlines()
                if s.strip() and not s.lstrip().startswith(";")
            ]

        _, term = split(e.blocks[h])
        if br := ir.BR.fullmatch(term[0]):
            targets = {br[2], br[3]}
        elif switch := SWITCH.fullmatch(term[0]):
            targets = {switch[2], *(CASE.fullmatch(row)[2] for row in term[1:-1])}
        else:
            return False
        if len(targets) != 2 or latch not in targets:
            return False
        hit = (targets - {latch}).pop()
        pred = h
        if hit != exit:
            if hit not in e.blocks or hit in path:
                return False
            rows = ops(hit)
            if not rows or rows[-1] != f"br label %{exit}":
                return False
            for row in rows[:-1]:
                a = ir.ASSIGN.fullmatch(row)
                if not (a and ir.CMP.fullmatch(a[2])) and not re.fullmatch(
                    rf"(?:tail )?call void @llvm\.assume\(i1 {ir.V}\)", row
                ):
                    return False
            pred = hit
        rows = ops(exit)
        if len(rows) != 2 or not (a := ir.ASSIGN.fullmatch(rows[0])):
            return False
        if rows[1] != "ret i64 " + a[1] or not a[2].startswith("phi i64 "):
            return False
        incoming = dict((b, x) for x, b in re.findall(rf"\[ ({ir.A}), %({ir.NAME}) \]", a[2]))
        index = incoming.get(pred)
        return (
            incoming.get(latch) == n and index in self.phi and self.phi[index][:2] == ("i64", "0")
        )

    def tiny(self, n, src):
        """Unroll up to one word minus one byte only for an equality test
        with a proved nonempty entry. Each load follows the previous
        continue and length checks, even across a page boundary.
        """
        e = self.e
        if 8 not in self.paths or src[1] != "0":
            return e.guard
        seq = [ir.clean(s) for s in e.blocks[e.pre].splitlines() if s.strip()]
        if len(seq) < 2 or not (br := ir.BR.fullmatch(seq[-1])):
            return e.guard
        cond = ir.ASSIGN.fullmatch(seq[-2])
        if not cond or br[1] != cond[1] or not (cmp := ir.CMP.fullmatch(cond[2])):
            return e.guard
        if cmp.groups() != ("eq", "i64", n, "0") or br[3] != e.h or br[2] == e.h:
            return e.guard
        p = self.spec.predicate
        if self.arg:
            op, needle = ("eq" if self.spec.param_kind == "eq_byte" else "ne"), self.arg
        elif p.popcount() in (1, 255):
            op = "eq" if p.popcount() == 1 else "ne"
            needle = (p if op == "eq" else p.complement()).matching_bytes()[0]
        else:
            return e.guard
        # Use symbolic bytes and a symbolic length. Track the actual
        # fallthrough conditions and compare to the first scalar hit.
        length = z.BitVec("tiny_length", 64)
        live = z.And(z.UGT(length, 0), z.ULT(length, WORD_BYTES))
        errors = []
        got = length
        ref = length
        compare = "ne" if op == "eq" else "eq"
        value = self.word.param if self.arg else ir.bv(needle, 8)
        label = self.label
        prefix = e.prefix + "tiny"
        for i in range(WORD_BYTES - 1):
            b = z.BitVec(f"tiny_byte_{i}", 8)
            continues = ir.lift(f"icmp {compare} i8 %a, %b", {"%a": b, "%b": value}) == 1
            errors.append(z.And(live, z.UGE(i, length)))
            got = z.If(z.And(live, z.Not(continues)), ir.bv(i, 64), got)
            ref = z.If(z.And(z.UGT(ref, i), self.word.expect(b)), ir.bv(i, 64), ref)
            live = z.And(live, continues, length != i + 1)
            self.block(prefix + str(i))
            addr = self.op(f"getelementptr i8, ptr {src[0]}, i64 {i}")
            byte = self.op(f"load i8, ptr {addr}, align 1")
            cont = self.op(f"icmp {compare} i8 {byte}, {needle}")
            self.br(cont, prefix + "next" + str(i), prefix + "hit" + str(i), True)
            self.block(prefix + "hit" + str(i))
            self.line(f"ret i64 {i}")
            self.block(prefix + "next" + str(i))
            if i + 1 < WORD_BYTES - 1:
                self.br(
                    self.op(f"icmp ne i64 {n}, {i+1}"), prefix + str(i + 1), prefix + "end", True
                )
            else:
                self.line(f"br label %{prefix}end")
        errors.extend([live, z.And(z.ULT(length, WORD_BYTES), got != ref)])
        e.proofs.append(prove(z.Or(*errors), "ordered scalar short scan and exact length"))
        e.meta["scalar_unroll"] = WORD_BYTES - 1
        self.block(prefix + "end")
        self.line(f"ret i64 {n}")
        self.label = label
        return prefix + "0"

    def direct(self, n, src):
        """No scalar re-entry for complete index scans within one page.
        Preserve the original scalar IVs on page-edge and fallback paths.
        """
        e = self.e
        entry = self.label
        e.meta["direct_index"] = True
        n = self.length(n)
        small = self.op(f"icmp ult i64 {n}, {e.meta['threshold']}")
        self.br(small, self.tiny(n, src), e.prefix + "dispatch", True)
        self.block(e.guard)
        self.line(f"br label %{e.h}")
        self.block(e.prefix + "dispatch")
        if self.tail:
            self.br(
                self.op(f"icmp ult i64 {n}, {self.long}"),
                e.prefix + "page",
                e.prefix + "large",
                True,
            )
            self.block(e.prefix + "large")
            self.group(32, n, None, None)
            self.block(e.prefix + "page")
        base = self.address(src)
        a = self.op(f"ptrtoint ptr {base} to i64")
        offset = self.op(f"and i64 {a}, {PAGE-1}")
        left = self.op(f"sub i64 {PAGE}, {offset}")
        e.proofs.append(whole_page())
        self.br(self.op(f"icmp ule i64 {n}, {left}"), e.prefix + "size", e.guard, True)
        self.block(e.prefix + "size")
        if 8 in self.paths:
            self.br(self.op(f"icmp ult i64 {n}, 16"), e.prefix + "word", e.prefix + "vector")
            self.block(e.prefix + "word")
            e.proofs.append(bounds(8, True))
            lines, result, _ = self.paths[8]
            prefix = "%" + e.prefix + "w8."
            self.code[self.label] += "".join(lines).replace(prefix + "ptr,", base + ",")
            more = self.op(f"icmp ne i64 {n}, 8")
            full = self.op(f"icmp eq i64 {self.masks[8]}, 0")
            self.br(self.op(f"and i1 {more}, {full}"), e.prefix + "last", e.prefix + "found")
            self.block(e.prefix + "found")
            self.line(f"ret i64 {result}")
            self.block(e.prefix + "last")
            off = self.op(f"sub i64 {n}, 8")
            p = self.op(f"getelementptr i8, ptr {base}, i64 {off}")
            last = "%" + e.prefix + "last."
            self.code[self.label] += (
                "".join(lines).replace(prefix + "ptr,", p + ",").replace(prefix, last)
            )
            index = self.op(f"add i64 {off}, {result.replace(prefix,last)}")
            self.line(f"ret i64 {index}")
            self.block(e.prefix + "vector")
        e.proofs.append(bounds(16, True))
        limit = self.op(f"sub i64 {n}, 16")
        pre = self.label
        body = e.prefix + "loop"
        advance = e.prefix + "advance"
        step = "%" + e.prefix + "step"
        self.line(f"br label %{body}")
        self.block(body)
        at = self.op(f"phi i64 [ 0, %{pre} ], [ {step}, %{advance} ]")
        self.line(f"%{e.prefix}w16.ptr = getelementptr i8, ptr {base}, i64 {at}")
        lines, result, _ = self.paths[16]
        self.code[body] += "".join(lines)
        full = self.op(f"icmp eq i32 {self.masks[16]}, 0")
        more = self.op(f"icmp ult i64 {at}, {limit}")
        self.br(self.op(f"and i1 {full}, {more}"), advance, e.prefix + "return")
        self.block(advance)
        nxt = self.op(f"add i64 {at}, 16")
        last = self.op(f"icmp ugt i64 {nxt}, {limit}")
        self.line(f"{step} = select i1 {last}, i64 {limit}, i64 {nxt}")
        self.line(f"br label %{body}")
        self.block(e.prefix + "return")
        index = self.op(f"add i64 {at}, {result}")
        self.line(f"ret i64 {index}")
        e.header()
        e.split_edge(entry)
        e.blocks.update(e.changes)
        e.blocks.update(self.code)

    def apply(self, n, start, src, dst, local, exit_label, sig=""):
        e = self.e
        self.defined = set(
            re.findall(rf"i64 noundef (?:range\(i64 -?\d+, -?\d+\) )?({ir.V})(?=[,)])", sig)
        )
        if sig and start == "0":
            # A statically unreachable fast path only adds branch and
            # register pressure. LLVM range upper bounds are exclusive.
            limit = e.meta["threshold"]
            if n.startswith("%"):
                r = re.search(rf"i64 noundef range\(i64 0, (\d+)\) {re.escape(n)}(?=[,)])", sig)
                require(not r or int(r[1]) > limit, "statically short trip count")
            elif n.isdigit():
                require(int(n) >= limit, "statically short trip count")
        if sig and len(self.paths) > 1 and e.k and (version := tail_version(sig, e.blocks, e.pre)):
            define, call, ret = version
            long = deepcopy(self)
            long.paths = {32: None}
            long.e.meta["threshold"] = self.long
            long.apply(n, start, src, dst, local, exit_label)
            e.helper = (
                define + "".join(k + ":\n" + v + "\n" for k, v in long.e.blocks.items()) + "}"
            )
            e.decl = long.e.decl
            e.proofs.extend(p for p in long.e.proofs if p not in e.proofs)
            self.tail = call, ret
            e.meta["tail_version"] = True
        if (
            self.spec.kind == "scan_until"
            and start == "0"
            and 16 in self.paths
            and (not e.k or self.tail)
            and self.returns_index(n, exit_label)
        ):
            return self.direct(n, src)
        entry = self.label
        minimum = e.meta["threshold"]
        n = self.length(n)
        if start != "0":
            # For nonzero IVs the guarded quantity is end-start.
            init = self.op(f"freeze i64 {start}")
            valid = self.op(f"icmp ult i64 {init}, {n}")
            n = self.op(f"sub i64 {n}, {init}")
        short = self.op(f"icmp ult i64 {n}, {minimum}")
        self.br(short, e.guard, e.prefix + "setup", True)
        self.block(e.prefix + "setup")
        good = self.op(f"icmp sge i64 {n}, 0")
        if start != "0":
            good = self.op(f"and i1 {good}, {valid}")
        source = self.address(src)
        dest = None
        if dst:
            e.proofs.append(disjoint())
            dest = self.address(dst)
            a = self.op(f"ptrtoint ptr {source} to i64")
            b = self.op(f"ptrtoint ptr {dest} to i64")
            same = self.op(f"icmp eq i64 {a}, {b}")
            ab = self.op(f"sub i64 {a}, {b}")
            ba = self.op(f"sub i64 {b}, {a}")
            left = self.op(f"icmp uge i64 {ab}, {n}")
            right = self.op(f"icmp uge i64 {ba}, {n}")
            apart = self.op(f"and i1 {left}, {right}")
            alias = self.op(f"or i1 {same}, {apart}")
            good = self.op(f"and i1 {good}, {alias}")
        self.br(good, e.prefix + "select", e.guard)
        self.block(e.prefix + "select")
        widths = list(self.paths)
        for i, w in enumerate(widths):
            target = e.prefix + f"w{w}"
            if i + 1 < len(widths):
                nxt = widths[i + 1]
                cut = self.long if nxt == 32 else nxt
                small = self.op(f"icmp ult i64 {n}, {cut}")
                other = e.prefix + f"select{nxt}"
                self.br(small, target, other, nxt == 32)
                self.block(other)
            else:
                self.line(f"br label %{target}")
        for w in widths:
            self.block(e.prefix + f"w{w}")
            self.group(w, n, source, dest)
        self.block(e.guard)
        self.line(f"br label %{e.h}")
        self.block(e.fast)

        def joined(index):
            return self.op(
                "phi i64 " + ", ".join(f"[ {edge[index]}, %{edge[0]} ]" for edge in self.exits)
            )

        off = joined(1)
        updated = joined(2) if self.acc else None
        done = self.op(f"icmp eq i64 {off}, {n}")
        if self.scan:
            # Re-enter on the stop byte or the last byte. A complete inline
            # identity copy can repeat the last store: same-base or disjoint,
            # ordinary non-volatile i8, same value, no intervening effects.
            prev = self.op(f"sub i64 {n}, 1")
            off = self.op(f"select i1 {done}, i64 {prev}, i64 {off}")
        extra = {}
        for v, (ty, init, _, _) in self.phi.items():
            if v == self.acc:
                extra[v] = updated
            else:
                extra[v] = self.op(
                    f"getelementptr i8, ptr {init}, i64 {off}"
                    if ty == "ptr"
                    else f"add i64 {init}, {off}"
                )
        if self.scan:
            self.line(f"br label %{e.h}")
        else:
            results = {self.phi[self.acc][2]: ("i64", updated)} if self.acc else {}
            e.merge(exit_label, results, local)
            self.br(done, e.dest, e.h)
        e.header(extra)
        if not self.scan:
            e.changes[e.h] = re.sub(
                rf"label %{re.escape(exit_label)}(?![-\w$.])", "label %" + e.dest, e.changes[e.h]
            )
        e.split_edge(entry)
        e.blocks.update(e.changes)
        e.blocks.update(self.code)
