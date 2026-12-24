"""One turn of a loop as the plugin describes it: numbered formulas over the turn number, values from before the loop and what the
turn loads. The same description is read in three ways: as Z3 terms for machine code (`OnZ3`), as terms of the contract checker
(`OnTerms`), and on plain integers (`OnNumbers`, for the tests).

Floating point is never computed here. An operation is a function that nothing is known about but its name: whatever holds then
holds for every input, for both zeros, infinities, subnormals and NaNs, and for every rounding.

LLVM writes x * 2.0 as x + x and moves the sign of a factor. Those are other functions, so an encoder that is `loose` writes every operation in
the one way of `evis_contract.fp_lemmas.canonical_fp_node`: x - y as x + (-y), signs of factors in front of the product, and so on. Bitwuzla and
Z3 both prove each of these steps with real rounding. The two sides are the same number or a NaN each, but not always the same NaN. So this is
only allowed where nobody looks at the bits of a NaN that arithmetic made: `turn_observes_nan_payload` for the turn, `nan_bits_decide` for
machine code. A sign that is put on or taken off is a real change of one bit in both ways of writing, so that -(-x) is x needs nobody's leave.
The order of two factors is such a lemma too: of two NaNs the processor hands on the first one. Whoever is not loose keeps it.

The operations of `evis_vec_bitops.cpp` stand at the end: bitreverse, ctlz, cttz, sums and differences that saturate, and divisions by a constant. For machine
code a division is the formula with the multiplier, and only after `bitops_proofs.theorem` has shown that this is the division.
"""
import contextlib
import fractions
import json
import math
import struct

import z3 as z
from evis_contract.fp_lemmas import COMMUTES, canonical_fp_node, product_sign
from pare_x86_core.solver import bv, extract, require

# LLVM's predicates by number, in terms of three relations: (less x y | less y x | equal | unordered), a sum of 1, 2, 4, 8
FCMP = {0: 0, 1: 4, 2: 2, 3: 6, 4: 1, 5: 5, 6: 3, 7: 7, 8: 8, 9: 12, 10: 10, 11: 14, 12: 9, 13: 13, 14: 11, 15: 15}
FCMP_NAMES = dict(zip("false oeq ogt oge olt ole one ord uno ueq ugt uge ult ule une true".split(), range(16)))


# The result may be a NaN, and then LLVM does not say which one. A comparison and an integer that becomes a number are not like that.
ARITHMETIC = frozenset(("fadd", "fsub", "fmul", "fdiv", "fsqrt", "fma", "fpext", "fptrunc"))
SPELLED = ("fadd", "fsub", "fmul", "fdiv", "fma")  # what the lemmas are about


def spelled(on, name, w, args):
    """(operator, operands, is the product of an fma negated, is the result negated), equal to name(args) but for the bits of a NaN."""
    base, minus, known = zip(*(on.unsigned(a, w) for a in args))
    op, out, used = canonical_fp_node(name, w, [("fneg", w, i) if s else i for i, s in enumerate(minus)], known.__getitem__, allow_arith_nan=True)
    on.lemmas.update(used)
    negative, product = op == "fneg", False
    if negative:
        op, _, *out = out[0]
    if op == "fma":
        x, y, product = product_sign(*out[:2], w)
        out = x, y, out[2]

    def term(x):
        if type(x) is int:
            return base[x]
        return on.const(w, x[2]) if x[0] == "const" else on.xor(term(x[2]), on.const(w, 1 << w - 1))
    return op, [term(x) for x in out], product, negative


def signed(v, w):
    v &= (1 << w) - 1
    return v - (1 << w) if v >> (w - 1) else v


class OnZ3:
    """Bit vectors; a truth value is a vector of one bit. `made`, if `loose`: the calls of functions by the id of the term, with what they were
    given before anything was written in another way.

    The lemma that x * y is y * x needs an order of the operands, and each is as good as any other: they are the same two operands. `loose` is True:
    the order of the terms. Two sides that do the same then are the same term, also with a dozen products inside of each other. "value": the smaller
    number goes first, which is a choice for the solver. That finds equal operands which are written in different ways, and is slow."""
    functions = {}

    def __init__(self, loose=False):
        self.loose, self.made, self.lemmas = loose, {}, set()

    @contextlib.contextmanager
    def being(self, loose):
        """The encoder is loose, or is not, for a while. The meaning of all instructions shares one."""
        before = self.loose, self.made, self.lemmas
        self.loose, self.made, self.lemmas = loose, {}, set()
        try:
            yield self
        finally:
            self.loose, self.made, self.lemmas = before

    def unsigned(self, x, w):
        """(x without the signs that were put on it, is it the negative of that?, its bits if it is a constant). A lane of a vector is looked for in
        what the whole vector was combined with."""
        top, minus = 1 << w - 1, False
        while True:
            kind, hi, lo = x.decl().kind(), w - 1, 0
            whole = x
            if kind == z.Z3_OP_EXTRACT:
                (hi, lo), whole = x.decl().params(), x.arg(0)
            if whole.decl().kind() != z.Z3_OP_BXOR or whole.num_args() != 2:
                return x, minus, constant(x)
            for a, b in (whole.children(), reversed(whole.children())):
                k = constant(extract(hi, lo, b))
                if k in (0, top):
                    x, minus = extract(hi, lo, a), minus != (k == top)
                    break
            else:
                return x, minus, None

    def const(self, w, v): return z.BitVecVal(v, w)
    def bit(self, x): return z.If(x, z.BitVecVal(1, 1), z.BitVecVal(0, 1))
    def add(self, a, b): return a + b
    def sub(self, a, b): return a - b
    def mul(self, a, b): return a * b
    def and_(self, a, b): return a & b
    def or_(self, a, b): return a | b
    def xor(self, a, b): return a ^ b
    def inv(self, a): return ~a
    def shl(self, a, b): return a << b
    def lshr(self, a, b): return z.LShR(a, b)
    def ashr(self, a, b): return a >> b
    def zext(self, a, w): return z.ZeroExt(w - a.size(), a)
    def sext(self, a, w): return z.SignExt(w - a.size(), a)
    def ext(self, a, lo, w): return z.Extract(lo + w - 1, lo, a)
    def concat(self, low_first): return low_first[0] if len(low_first) == 1 else z.Concat(*reversed(low_first))
    def eq(self, a, b): return self.bit(a == b)
    def ult(self, a, b): return self.bit(z.ULT(a, b))
    def slt(self, a, b): return self.bit(a < b)
    def ite(self, c, a, b): return z.If(c == z.BitVecVal(1, 1), a, b)

    def ieee(self, name, w, args):
        """An operation on floating-point numbers: a function of which nothing is known but its name, and if the encoder is loose that some do
        not care about the order of their first two operands. One of them goes first, see `call`; every such function can be written like that."""
        if not self.loose:
            return self.call(name, w, args)
        given, asked, product, negative = args, name, False, False
        if name in SPELLED:
            name, args, product, negative = spelled(self, name, w, args)
        r = self.call(name, w, args, product)
        self.made.setdefault(r.get_id(), (r, asked, []))[2].append(given)
        return self.xor(r, self.const(w, 1 << w - 1)) if negative else r

    def call(self, name, w, args, product=False):
        """`product`: the first two factors are put in order without a sign, and then the first one gets it."""
        if self.loose and name in COMMUTE:
            a, b = args[:2]
            if not a.eq(b):
                self.lemmas.add(COMMUTES[name])
            if self.loose == "value":
                args = [z.If(z.ULE(a, b), a, b), z.If(z.ULE(a, b), b, a), *args[2:]]
            else:  # by what the term is made of, which is the same in every process, and by its number if two should agree in that. `made` keeps both alive
                args = [*sorted((a, b), key=lambda x: (x.hash(), x.get_id())), *args[2:]]
        if product:
            args[0] = self.xor(args[0], self.const(w, 1 << w - 1))
        if name == "fma":  # `solver.as_text` does not see functions with a declaration longer than a line
            args = [z.Concat(*args[:2]), args[2]]
        sorts = [a.sort() for a in args] + [z.BitVecSort(w)]
        key = f"{name}:{','.join(str(s.size()) for s in sorts)}"
        f = self.functions.get(key)
        if f is None or f.ctx != sorts[0].ctx:  # the contract checker starts over with a fresh context now and then
            f = self.functions[key] = z.Function("ieee_" + key.replace(":", "_").replace(",", "_"), *sorts)
        return f(*args)


class OnTerms:
    """Terms of `pare_contract.terms.Builder`."""

    def __init__(self, b, loose=False):
        self.b, self.loose, self.lemmas = b, loose, set()
        self.const, self.add, self.mul, self.and_, self.or_, self.inv = b.const, b.add, b.mul, b.and_, b.or_, b.inv
        self.zext, self.sext, self.ext, self.eq, self.ult, self.slt, self.ite = b.zext, b.sext, b.ext, b.eq, b.ult, b.slt, b.ite

    def sub(self, a, b): return self.b.add(a, self.b.mul(b, self.b.const(b.w, -1)))
    def xor(self, a, b): return self.b.xor(a, b)
    def shl(self, a, b): return self.b.apply("shl", a.w, [a, b])
    def lshr(self, a, b): return self.b.apply("lshr", a.w, [a, b])
    def ashr(self, a, b): return self.b.apply("ashr", a.w, [a, b])
    def concat(self, low_first): return self.b.concat(*reversed(low_first))

    def unsigned(self, x, w):
        minus = x.op == "xor" and len(x.args) == 1 and x.val == 1 << w - 1
        x = self.b.xor(x, self.b.const(w, 1 << w - 1)) if minus else x
        return x, minus, x.val if x.op == "const" else None

    def ieee(self, name, w, args):
        product = negative = False
        if self.loose and name in SPELLED:
            name, args, product, negative = spelled(self, name, w, args)
        if self.loose and name in COMMUTE:
            if args[0] is not args[1]:
                self.lemmas.add(COMMUTES[name])
            args = [*order(self, *args[:2]), *args[2:]]
        sign = self.b.const(w, 1 << w - 1) if product or negative else None
        if product:
            args[0] = self.xor(args[0], sign)
        r = self.b.sym(f"ieee_{name}.{w}:" + ":".join(str(a.id) for a in args), w)
        return self.xor(r, sign) if negative else r


def constant(x):
    """The bits of a term that is put together from numbers only, else None."""
    if z.is_bv_value(x):
        return x.as_long()
    if x.decl().kind() != z.Z3_OP_CONCAT:
        return None
    v = 0
    for part in x.children():
        k = constant(part)
        if k is None:
            return None
        v = v << part.size() | k
    return v


class Observed(Exception):
    """Something other than arithmetic, a sign or a copy uses the bits of a NaN."""


def _choice(when, a, b):
    """What a byte is that is a or b."""
    if a == b:
        return a
    if a and b and a[1:] != b[1:]:
        raise Observed("a choice between different bytes of two numbers")
    return ("choice", when, a and a[0], b and b[0]), *(a or b)[1:]


def _masked(kind, k, mark):
    """What a byte is after xor, and, or with the number k."""
    if mark is None or k == (255 if kind == z.Z3_OP_BAND else 0):
        return mark
    if k == (0 if kind == z.Z3_OP_BAND else 255 if kind == z.Z3_OP_BOR else None):
        return None  # a constant
    if mark[1] == mark[2] - 1 and k == {z.Z3_OP_BXOR: 128, z.Z3_OP_BAND: 127}.get(kind):
        return mark  # -x or |x| of the number that it is the last byte of
    raise Observed("bits of a NaN are changed")


def _whole(marks):
    """Are these the bytes of one number, or of none at all?"""
    return not any(marks) or None not in marks and len({m[0] for m in marks}) == 1 and [m[1:] for m in marks] == [(i, len(marks)) for i in range(len(marks))]


def nan_marks(roots, made):
    """For each of the roots, for each of its bytes: None, or (a name for a result of arithmetic, which of its bytes this is, how many it has). The
    result may have got another sign on the way. `made` is that of the encoder that made the terms. Raises `Observed` if bits of such a result go
    into anything but arithmetic, a comparison of numbers, a sign, a choice that they do not decide, or a copy."""
    known, stack = {}, [(r, False) for r in reversed(roots)]
    while stack:
        x, ready = stack.pop()
        i = x.get_id()
        if i in known:
            continue
        call = made.get(i)
        args = [a for given in call[2] for a in given] if call else x.children()
        if not ready:
            stack.append((x, True))
            stack += [(a, False) for a in args if a.get_id() not in known]
            continue
        marks = [known[a.get_id()] for a in args]
        size = x.size() if z.is_bv(x) else 0
        n = (size + 7) // 8
        if call:
            if not all(map(_whole, marks)) or call[1] == "sitofp" and any(map(any, marks)):
                raise Observed("arithmetic with a part of a number, or with its bits as an integer")
            known[i] = [(i, k, n) for k in range(n)] if call[1] in ARITHMETIC else [None] * n
            continue
        if not any(map(any, marks)):
            known[i] = [None] * n
            continue
        kind, out = x.decl().kind(), None
        if kind == z.Z3_OP_ITE and not any(marks[0]):
            out = [_choice(x.arg(0).get_id(), a, b) for a, b in zip(*marks[1:])]
        elif kind in (z.Z3_OP_BXOR, z.Z3_OP_BAND, z.Z3_OP_BOR) and len(args) == 2:
            for a, b in ((0, 1), (1, 0)):
                k = constant(args[b])
                if k is not None:
                    out = [_masked(kind, k >> 8 * j & 255, m) for j, m in enumerate(marks[a])]
        elif kind == z.Z3_OP_EXTRACT:
            hi, lo = x.decl().params()
            out = marks[0][lo // 8:hi // 8 + 1]
            if any(out) and (lo % 8 or hi % 8 != 7):
                raise Observed("a few bits of a NaN are taken")
            out = out if any(out) else [None] * n
        elif kind == z.Z3_OP_ZERO_EXT and args[0].size() % 8 == 0:
            out = marks[0] + [None] * (n - len(marks[0]))
        elif kind == z.Z3_OP_CONCAT:
            out, at = [None] * n, 0
            for a, m in zip(reversed(args), reversed(marks)):
                if any(m):
                    if at % 8 or a.size() % 8:
                        raise Observed("bits of a NaN are moved")
                    out[at // 8:at // 8 + len(m)] = m
                at += a.size()
        if out is None:
            raise Observed(f"a NaN goes into {x.decl().name()}")
        known[i] = out
    return [known[r.get_id()] for r in roots]


def nan_bits_decide(stored, others, made):
    """Do bits of a NaN that arithmetic made decide anything here? `stored`: {(area, first byte): term}; whoever stores such a number has to store
    all of it. `others`: terms that must not contain any of it."""
    try:
        marks = nan_marks([*stored.values(), *others], made)
    except Observed:
        return True
    bytes_ = {(area, at + k): m for ((area, at), ms) in zip(stored, marks) for k, m in enumerate(ms)}
    return any(map(any, marks[len(stored):])) or not all(
        m is None or m[1] == 0 and _whole([bytes_.get((area, at + k)) for k in range(m[2])]) or m[1] and bytes_.get((area, at - 1), None) == (m[0], m[1] - 1, m[2])
        for (area, at), m in bytes_.items())


def turn_observes_nan_payload(turn):
    """May the bits of a NaN that this turn calculates decide anything but how that NaN looks? Whatever is not clear counts as yes: numbers that are
    carried from turn to turn, that decide where memory is or whether the loop goes on, and all that `nan_marks` does not know. A stream that
    gets such numbers may be read by a later turn, so what is loaded from it is one of them too."""
    d, on = turn.d, OnZ3(loose=True)
    if not any(n["op"] in ARITHMETIC for n in turn.nodes):
        return False
    plain = [g["node"] for k in ("once", "count", "stop") for g in d[k]] + [*d["late"]] + [s[k] for s in d["slots"] for k in ("first", "form", "now")]
    plain += [x[k] for x in d["kept"] for k in x if k in ("now", "first", "form")] + [x["root"] for k in ("streams", "tables", "blocks", "scratch") for x in d[k]]
    plain += [n["a"][0] for n in turn.nodes if n["op"] == "load"]
    dirty, memo = set(), {}

    def leaf(j, n):
        if n["op"] not in ("load", "sym", "init", "start", "turn"):
            return None
        x = z.BitVec(f"node{j}", n["w"])
        if n["op"] == "load" and turn.place(j)[0] != "table" and turn.place(j)[1] in dirty:
            on.made[x.get_id()] = x, "fadd", []
        return x
    while True:
        value = lambda i: turn.value(on, i, leaf, memo)  # noqa: E731
        try:
            stored = {(o["stream"], at): value(i) for o in d["outs"] for at, i in o["elements"]}
            others = [value(i) for i in dict.fromkeys(plain)]
            if nan_bits_decide(stored, others, on.made):
                return True
            now = {area for (area, _), m in zip(stored, nan_marks(list(stored.values()), on.made)) if any(m)}
        except (KeyError, ValueError):
            return True
        if now <= dirty:
            return False
        dirty |= now
        memo.clear()
        on.made.clear()


class OnNumbers:
    """Python integers with a width, (value, bits)."""

    def const(self, w, v): return v & ((1 << w) - 1), w
    def _two(self, f, a, b): return f(a[0], b[0]) & ((1 << a[1]) - 1), a[1]
    def add(self, a, b): return self._two(lambda x, y: x + y, a, b)
    def sub(self, a, b): return self._two(lambda x, y: x - y, a, b)
    def mul(self, a, b): return self._two(lambda x, y: x * y, a, b)
    def and_(self, a, b): return self._two(lambda x, y: x & y, a, b)
    def or_(self, a, b): return self._two(lambda x, y: x | y, a, b)
    def xor(self, a, b): return self._two(lambda x, y: x ^ y, a, b)
    def inv(self, a): return ~a[0] & ((1 << a[1]) - 1), a[1]
    def shl(self, a, b): return self._two(lambda x, y: x << y if y < a[1] else 0, a, b)
    def lshr(self, a, b): return self._two(lambda x, y: x >> y if y < a[1] else 0, a, b)
    def ashr(self, a, b): return self._two(lambda x, y: signed(x, a[1]) >> min(y, a[1] - 1), a, b)
    def zext(self, a, w): return a[0], w
    def sext(self, a, w): return signed(*a) & ((1 << w) - 1), w
    def ext(self, a, lo, w): return a[0] >> lo & ((1 << w) - 1), w
    def eq(self, a, b): return int(a[0] == b[0]), 1
    def ult(self, a, b): return int(a[0] < b[0]), 1
    def slt(self, a, b): return int(signed(*a) < signed(*b)), 1
    def ite(self, c, a, b): return a if c[0] else b

    def concat(self, low_first):
        v = at = 0
        for x, w in low_first:
            v, at = v | x << at, at + w
        return v, at

    def ieee(self, name, w, args):
        """Calculated in double precision. For the operations with one rounding that gives the right number in single precision too."""
        real = lambda a: struct.unpack("<f" if a[1] == 32 else "<d", a[0].to_bytes(a[1] // 8, "little"))[0]  # noqa: E731
        if name == "sitofp":
            return number(signed(*args[0]), w), w
        x, y, *t = [*map(real, args), 0.0][:3]
        if name in ("less", "equal", "unordered"):
            return int({"less": x < y, "equal": x == y, "unordered": x != x or y != y}[name]), 1
        if name == "fma":
            return number(fused(x, y, t[0], w), w), w
        if name == "fdiv" and not y:
            return number(math.nan if x != x or not x else math.copysign(math.inf, x) * math.copysign(1, y), w), w
        return number({"fadd": lambda: x + y, "fsub": lambda: x - y, "fmul": lambda: x * y, "fdiv": lambda: x / y, "fsqrt": lambda: math.sqrt(x) if not x < 0 else math.nan,
                       "fpext": lambda: x, "fptrunc": lambda: x}[name](), w), w


def number(x, w):
    """The bits of x, rounded to the nearest number of this size."""
    try:
        return int.from_bytes(struct.pack("<f" if w == 32 else "<d", x), "little")
    except OverflowError:
        return number(math.copysign(math.inf, x), w)


def fused(x, y, t, w):
    """x * y + t, rounded once to a number of w bits."""
    if not all(map(math.isfinite, (x, y, t))):
        return t if math.isinf(t) and math.isfinite(x) and math.isfinite(y) else x * y + t
    exact = fractions.Fraction(x) * fractions.Fraction(y) + fractions.Fraction(t)
    if not exact:  # the sign of a zero is that of the sum of zeros
        return -0.0 if not (x and y) and math.copysign(1, x) * math.copysign(1, y) < 0 and math.copysign(1, t) < 0 else 0.0
    bits, least, most = (24, -149, 128) if w == 32 else (53, -1074, 1024)
    size, two = abs(exact), fractions.Fraction(2)
    top = size.numerator.bit_length() - size.denominator.bit_length()
    top -= size < two ** top  # 2^top <= size < 2^(top + 1)
    unit = two ** max(top - bits + 1, least)
    whole = round(size / unit) * unit  # to the nearest, a tie to the even one
    return (math.inf if whole >= two ** most else float(whole)) * (1 if exact > 0 else -1)


COMMUTE = ("fadd", "fmul", "fma")  # except for the choice between two NaNs. LLVM leaves it open and the processor does not, so only for `loose`


def compare(on, relation, x, y):
    """The result of a floating-point comparison, one bit."""
    out = on.const(1, 0)
    if relation == 15:
        return on.const(1, 1)
    for k, (name, p, q) in enumerate((("less", x, y), ("less", y, x), ("equal", x, y), ("unordered", x, y))):
        if relation >> k & 1:
            if name in ("equal", "unordered"):  # these do not care about the order
                p, q = order(on, p, q)
            out = on.or_(out, on.ieee(name, 1, [p, q]))
    return out


def order(on, p, q):
    if isinstance(on, OnTerms):
        return (p, q) if p.id <= q.id else (q, p)
    return p, q


class Turn:
    """The JSON of a turn. `nodes` are listed with what they are made of first."""

    def __init__(self, text):
        self.d = json.loads(text) if isinstance(text, str) else text
        self.nodes = self.d["nodes"]
        self.streams, self.tables, self.blocks, self.slots = (self.d[k] for k in ("streams", "tables", "blocks", "slots"))
        self.moving = []  # does it depend on the turn or on data?
        for n in self.nodes:
            self.moving.append(n["op"] in ("turn", "load") or any(self.moving[a] for a in n["a"]))
        self._lin = {}

    def lin(self, i):
        """Node i as (constant, {node: factor}) modulo 2 ** its width."""
        if i not in self._lin:
            n, top = self.nodes[i], (1 << self.nodes[i]["w"]) - 1
            if n["op"] == "const":
                self._lin[i] = int(n["c"][0]), {}
            elif n["op"] == "sum":
                c, out = int(n["c"][0]), {}
                for a, k in zip(n["a"], n["c"][1:]):
                    c1, more = self.lin(a)
                    c += c1 * int(k)
                    for x, f in more.items():
                        out[x] = out.get(x, 0) + f * int(k) & top
                self._lin[i] = c & top, {x: f for x, f in out.items() if f}
            else:
                self._lin[i] = 0, {i: 1}
        return self._lin[i]

    def apart(self, i, root):
        """Node i minus a root: (constant, {node: factor})."""
        (c, x), (d, y) = self.lin(i), self.lin(root)
        out = {k: x.get(k, 0) - y.get(k, 0) & (1 << 64) - 1 for k in {*x, *y}}
        return signed(c - d, 64), {k: f for k, f in out.items() if f}

    def place(self, i):
        """Where load i reads: ("stream", number, offset), ("table", number, node of the index), or ("first", number, offset) for
        what turn 0 reads of a stream."""
        at = self.nodes[i]["a"][0]
        for k, s in enumerate(self.streams):
            off, rest = self.apart(at, s["root"])
            if not rest:
                return "first", k, off
            if len(rest) == 1:
                (x, f), = rest.items()
                if self.nodes[x]["op"] == "turn" and self.nodes[x]["w"] == 64 and signed(f, 64) == s["stride"]:
                    return "stream", k, off
        for k, t in enumerate(self.tables):
            off, rest = self.apart(at, t["root"])
            if off == 0 and len(rest) == 1 and list(rest.values()) == [1]:
                return "table", k, next(iter(rest))
        raise ValueError(f"load {i} is neither in a stream nor in a table")

    def below(self, roots):
        """All nodes that these are made of."""
        seen, todo = set(), list(roots)
        while todo:
            i = todo.pop()
            if i not in seen:
                seen.add(i)
                todo += self.nodes[i]["a"]
        return seen

    def always(self, root):
        """The nodes that a value needs whatever the data is. What only one of two ways needs is left out: both sides of a `select`, and
        what goes into `and` and `or` of single bits, because that is how a choice between two truth values is written."""
        seen, todo = set(), [root]
        while todo:
            i = todo.pop()
            if i not in seen:
                seen.add(i)
                n = self.nodes[i]
                todo += n["a"][:1] if n["op"] == "select" else [] if n["op"] in ("and", "or") and n["w"] == 1 else n["a"]
        return seen

    def counts(self, nodes):
        """Those of these nodes that shift by a number which is not a constant"""
        return [j for j in nodes if self.nodes[j]["op"] in ("shl", "lshr", "ashr") and self.nodes[self.nodes[j]["a"][1]]["op"] != "const"]

    def calculates(self):
        """Does a turn compute anything from what it loads, or look it up? If not it only moves numbers from one place to another, or
        fills memory with something that was known before."""
        data, moves = [], ("ext", "concat", "zext", "sext")
        for n in self.nodes:
            data.append(n["op"] == "load" or any(data[a] for a in n["a"]))
        below = self.below([n for out in self.d["outs"] for _, n in out["elements"]])
        return any(self.nodes[i]["op"] not in moves and any(data[a] for a in self.nodes[i]["a"]) for i in below)

    def value(self, on, i, leaf, memo):
        """Node i. `leaf(i, node)` gives what is not computed: symbols, memory, the turn. It may also give any other node, or None.
        Loads get their address for nothing: `leaf` looks it up by itself."""
        todo = [i]
        while todo:
            j = todo[-1]
            if j in memo:
                todo.pop()
                continue
            n = self.nodes[j]
            got = leaf(j, n)
            if got is not None:
                memo[j] = got
                continue
            left = [a for a in n["a"] if a not in memo]
            if left:
                todo += left
                continue
            memo[j] = self.compute(on, n, [memo[a] for a in n["a"]])
        return memo[i]

    def compute(self, on, n, a):
        op, w, c = n["op"], n["w"], [int(x) for x in n["c"]]
        if op == "const":
            return on.const(w, c[0])
        if op == "sum":
            out = on.const(w, c[0])
            for x, k in zip(a, c[1:]):
                k = signed(k, w)
                far = x if abs(k) == 1 else on.mul(x, on.const(w, abs(k)))
                out = on.add(out, far) if k > 0 else on.sub(out, far)
            return out
        if op in ("mul", "xor", "shl", "lshr", "ashr", "eq", "ult", "slt"):
            return getattr(on, op)(*a)
        if op in ("and", "or"):
            return getattr(on, op + "_")(*a)
        if op == "not":
            return on.inv(a[0])
        if op in ("zext", "sext"):
            return getattr(on, op)(a[0], w)
        if op == "ext":
            return on.ext(a[0], c[0], w)
        if op == "concat":
            return on.concat(a)
        if op == "select":
            return on.ite(*a)
        if op in ("umin", "umax", "smin", "smax"):
            less = on.ult(a[0], a[1]) if op[0] == "u" else on.slt(a[0], a[1])
            return on.ite(less, a[0], a[1]) if op[1:] == "min" else on.ite(less, a[1], a[0])
        if op == "fcmp":
            return compare(on, FCMP[c[0]], *a)
        if op in ("fadd", "fsub", "fmul", "fdiv", "fsqrt", "fma", "fpext", "fptrunc", "sitofp"):
            return on.ieee(op, w, a)
        if op in OPS:
            return operation(on, op, w, c, a)
        raise ValueError(f"node {op}")


# -- bits, saturated sums and divisions ---------------------------------------------------------------------------------------------

UNARY = ("bitreverse", "ctlz", "cttz")
PAIRS = ("uadd_sat", "usub_sat", "sadd_sat", "ssub_sat")
DIVISIONS = ("udiv", "urem", "sdiv", "srem")
OPS = UNARY + PAIRS + DIVISIONS


def on_numbers(op, w, a, b=0):
    """The operation on integers from 0 to 2^w - 1, as the language reference of LLVM has it. `b` of a signed division: with its sign."""
    top = (1 << w) - 1
    if op == "bitreverse":
        return int(f"{a:0{w}b}"[::-1], 2)
    if op == "ctlz":
        return w - a.bit_length()
    if op == "cttz":
        return (a & -a).bit_length() - 1 if a else w
    if op == "uadd_sat":
        return min(a + b, top)
    if op == "usub_sat":
        return max(a - b, 0)
    if op in ("sadd_sat", "ssub_sat"):
        r = signed(a, w) + signed(b, w) * (1 if op == "sadd_sat" else -1)
        return max(-(1 << w - 1), min(r, (1 << w - 1) - 1)) & top
    require(op in DIVISIONS and b, f"no operation: {op} by {b}")
    if op in ("udiv", "urem"):
        return a // b if op == "udiv" else a % b
    x = signed(a, w)
    q = abs(x) // abs(b) * (1 if (x < 0) == (b < 0) else -1)
    return (q if op == "sdiv" else x - q * b) & top


def on_bits(op, x, y=None):
    """All but the divisions, as a formula: what the operation is by definition, without anything clever"""
    w = x.size()
    if op == "bitreverse":
        return z.Concat(*(extract(i, i, x) for i in range(w)))
    if op in ("ctlz", "cttz"):  # the first one that is found wins, so it is asked last
        out = bv(w, w)
        for n in reversed(range(w)):
            at = w - 1 - n if op == "ctlz" else n
            out = z.If(extract(at, at, x) == bv(1, 1), bv(n, w), out)
        return out
    top, least = bv((1 << w) - 1, w), bv(1 << w - 1, w)
    if op == "uadd_sat":
        return z.If(z.ULT(x + y, x), top, x + y)
    if op == "usub_sat":
        return z.If(z.ULT(x, y), bv(0, w), x - y)
    require(op in ("sadd_sat", "ssub_sat"), f"no operation: {op}")
    a, b = z.SignExt(1, x), z.SignExt(1, y)
    r = a + b if op == "sadd_sat" else a - b
    return z.If(r > z.SignExt(1, ~least), ~least, z.If(r < z.SignExt(1, least), least, extract(w - 1, 0, r)))


def operation(on, op, w, c, a):
    """A node of the plugin for one of `OPS`: c[0] is the divisor, as a number without a sign"""
    if isinstance(on, OnTerms):  # the contract knows all of them
        return on.b.apply(op, w, [*a, on.const(w, c[0])] if op in DIVISIONS else list(a))
    d = (c[0] if op in ("udiv", "urem") else signed(c[0], w)) if op in DIVISIONS else None
    if isinstance(on, OnNumbers):
        return on_numbers(op, w, a[0][0], d if d is not None else a[1][0] if len(a) > 1 else 0), w
    if d is None:
        return on_bits(op, *a)
    from pare_opt_x86_ext import bitops_proofs  # which needs this module
    return bitops_proofs.proved(op, w, d)(a[0])


def same(about, text):
    """Is the description with names the one that was hashed? `about` lists the live values behind everything else."""
    names, plain = dict(about), json.loads(text)
    names.pop("live")
    nodes, count = [], 0
    for n in names["nodes"][:len(plain["nodes"])]:
        n = dict(n)
        if "of" in n:
            n["of"], count = count, count + 1
        nodes.append(n)
    names["nodes"] = nodes
    return names == plain
