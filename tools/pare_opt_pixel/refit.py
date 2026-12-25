#!/usr/bin/env python3
"""What a pixel or audio loop computes, and how to compute the same in lanes of 16 bits.

    python3 -B tools/pare_opt_pixel/refit.py '<formula text>'      show the refitted form of a formula

Three parts, none of which knows the constants of any codec:

  Forms       Exact integer formulas: sums with integer factors over inputs (`u8`, `i16`), `floor(form / d)` and
              `clamp(form, lo, hi)`. Every form has one spelling, so that `(y << 20) + c * x >> 20` and
              `y + (c * x >> 20)` are the same text. `Word` is a form modulo 2^w together with the rules by which the
              integer instructions of LLVM act on it. A value is only taken for signed or unsigned when its interval
              says that this is right.
  recognize   A `Kernel` (formulas and memory layout) from a loop contract of layer 1.
  Refit       Each `floor` becomes one of these, whichever takes the fewest instructions:
                narrow      the whole sum fits in 16 bits
                mulhrs      p x + q + vpmulhrsw((x + o) << l, m)
                mulhi       p x + q + (vpmulh(u)w((x + o) << l, m) + r >> t)
                madd        vpmaddwd per two inputs, multipliers rounded to 16 bits, rounding constant solved for
                split       vpmaddwd twice, multiplier = h * 2^14 + l. Always exact
              Multipliers and rounding constants are solved for, as the intersection of one interval per input. Nothing is
              tried out. What comes back is then compared with the formula on all inputs, if there are at most 2^24.
"""
import dataclasses
import functools
import itertools
import math
import random
import re
import sys

I16, U8 = (-32768, 32767), (0, 255)
KINDS = {"u8": U8, "i16": I16}
WIDTH = {"u8": 1, "i16": 2}


class No(Exception):
    """Not a loop, or not a formula, that this package can do. The text says why."""


def need(ok, why):
    if not ok:
        raise No(why)


# -- forms ----------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Var:
    """One element that a turn reads: number `at` of a turn in input `group`."""
    group: int
    at: int
    kind: str

    def __str__(self):
        return f"{self.kind}:{self.group}.{self.at}"

    span = property(lambda self: KINDS[self.kind])


@dataclasses.dataclass(frozen=True)
class Floor:
    form: "Form"
    d: int

    def __str__(self):
        return f"[{self.form}]/{self.d}"

    @functools.cached_property
    def span(self):
        lo, hi = self.form.span
        return lo // self.d, hi // self.d


@dataclasses.dataclass(frozen=True)
class Clamp:
    form: "Form"
    lo: int
    hi: int

    def __str__(self):
        return f"<{self.form}|{self.lo}|{self.hi}>"

    @functools.cached_property
    def span(self):
        lo, hi = self.form.span
        return min(max(lo, self.lo), self.hi), min(max(hi, self.lo), self.hi)


@dataclasses.dataclass(frozen=True)
class Form:
    """c + the sum of k * atom"""
    c: int
    terms: tuple = ()  # ((atom, k), ...) without zeros, sorted by the text of the atoms

    def __str__(self):
        return " + ".join([str(self.c)] + [f"{k}*{a}" for a, k in self.terms])

    @functools.cached_property
    def span(self):
        lo = hi = self.c
        for a, k in self.terms:
            x, y = a.span
            lo, hi = lo + min(k * x, k * y), hi + max(k * x, k * y)
        return lo, hi

    @functools.cached_property
    def vars(self):
        """The inputs, sorted by text"""
        out = set()
        for a, _ in self.terms:
            out |= {a} if isinstance(a, Var) else set(a.form.vars)
        return tuple(sorted(out, key=str))

    def plus(self, o, k=1):
        return form(self.c + k * o.c, [*self.terms, *((a, k * x) for a, x in o.terms)])

    def times(self, k):
        return form(self.c * k, [(a, k * x) for a, x in self.terms])


def form(c, terms=()):
    got = {}
    for a, k in terms:
        got[a] = got.get(a, 0) + k
    return Form(c, tuple(sorted(((a, k) for a, k in got.items() if k), key=lambda t: str(t[0]))))


def of(atom):
    return Form(0, ((atom, 1),))


def floor(f, d):
    """floor(f / d) in its one spelling: whole multiples of d in front, no common factor, no floor alone in a floor."""
    if d == 1:
        return f
    inner = [a for a, k in f.terms if isinstance(a, Floor)]
    if len(inner) == 1 and dict(f.terms)[inner[0]] == 1:
        rest = Form(f.c, tuple((a, k) for a, k in f.terms if a is not inner[0]))
        return floor(inner[0].form.plus(rest, inner[0].d), inner[0].d * d)
    out = form(f.c // d, [(a, k // d) for a, k in f.terms if k % d == 0])
    left = form(f.c % d, [(a, k) for a, k in f.terms if k % d])
    if not left.terms:
        return out
    g = math.gcd(d, *(k for _, k in left.terms))
    left = Form(left.c // g, tuple((a, k // g) for a, k in left.terms))
    lo, hi = left.span[0] // (d // g), left.span[1] // (d // g)
    return Form(out.c + lo, out.terms) if lo == hi else out.plus(of(Floor(left, d // g)))


def clamp(f, lo, hi):
    """min(max(f, lo), hi), lo <= hi"""
    if len(f.terms) == 1 and f.terms[0][1] == 1 and isinstance(f.terms[0][0], Clamp):
        a = f.terms[0][0]  # clamp(clamp(g, a, b) + c, lo, hi)
        x, y = a.lo + f.c, a.hi + f.c
        return clamp(Form(a.form.c + f.c, a.form.terms), min(max(x, lo), hi), max(min(y, hi), lo))
    x, y = f.span
    if x >= lo and y <= hi:
        return f
    if y <= lo or x >= hi:
        return Form(lo if y <= lo else hi)
    return of(Clamp(f, lo, hi))


_TOKEN = re.compile(r"\s*(\+ |-?\d+\*?|(?:u8|i16):\d+\.\d+|\]/\d+|[\[<|>])")


def parse(text):
    """The inverse of str() for a form."""
    at = 0

    def take():
        nonlocal at
        m = _TOKEN.match(text, at)
        need(m, f"not a formula: {text[at:at + 20]!r}")
        at = m.end()
        return m[1]

    def peek():
        m = _TOKEN.match(text, at)
        return m and m[1]

    def number():
        t = take()
        need(t.lstrip("-").isdigit(), f"not a formula: {t!r} is not a number")
        return int(t)

    def sum_(deep=0):
        need(deep < 50, "not a formula: too many brackets inside of each other")
        c, terms = number(), []
        while peek() == "+ ":
            take()
            k, t = take(), take()
            need(k[-1] == "*", "not a formula: a factor is missing")
            if t == "[":
                f = sum_(deep + 1)
                end = take()
                need(end[:2] == "]/", "not a formula: ']/d' is missing")
                need(int(end[2:]) > 1, "not a formula: a division by less than 2")
                a = Floor(f, int(end[2:]))
            elif t == "<":
                f = sum_(deep + 1)
                need(take() == "|", "not a formula: the lower bound is missing")
                lo = number()
                need(take() == "|", "not a formula: the upper bound is missing")
                a = Clamp(f, lo, number())
                need(take() == ">", "not a formula: '>' is missing")
                need(a.lo <= a.hi, "not a formula: a clamp with its bounds the wrong way round")
            else:
                need(":" in t, f"not a formula: {t!r} is no input")
                kind, _, place = t.partition(":")
                g, _, i = place.partition(".")
                a = Var(int(g), int(i), kind)
            terms.append((a, int(k[:-1])))
        return form(c, terms)
    out = sum_()
    need(at == len(text), f"not a formula: {text[at:]!r} is left over")
    return out


# -- words: forms modulo 2^w -----------------------------------------------------------------------------------------------

def reduced(f, m):
    """f modulo m, with factors around 0. k * floor(g / d) stays the same modulo m if g changes by multiples of d * m / gcd(k, m)."""
    near = lambda k: (k + m // 2) % m - m // 2  # noqa: E731
    out = Form(near(f.c))
    for a, k in f.terms:
        k = near(k)
        if k and isinstance(a, Floor):
            out = out.plus(floor(reduced(a.form, a.d * m // math.gcd(k, m)), a.d), k)
        else:
            out = out.plus(of(a), k)
    return form(near(out.c), [(a, near(k)) for a, k in out.terms])


@dataclasses.dataclass(frozen=True)
class Word:
    """w bits, of which the lowest v are the form modulo 2^v. Nothing is known about the others."""
    w: int
    f: Form
    v: int = None

    def __post_init__(self):
        v = self.w if self.v is None else min(self.v, self.w)
        need(v > 0, "no bit of the value is known")
        object.__setattr__(self, "v", v)
        object.__setattr__(self, "f", reduced(self.f, 1 << v))

    def within(self, lo, hi):
        """The form whose value is this word, read as a number between lo and hi = lo + 2^w - 1."""
        need(self.v == self.w, "the value may wrap around")
        a, b = self.f.span
        move = (a - lo) // (1 << self.w) << self.w
        need(b - move <= hi, "the value may wrap around")
        return Form(self.f.c - move, self.f.terms)

    signed = property(lambda self: self.within(-(1 << self.w - 1), (1 << self.w - 1) - 1))
    unsigned = property(lambda self: self.within(0, (1 << self.w) - 1))
    constant = property(lambda self: None if self.f.terms or self.v < self.w else self.f.c % (1 << self.w))


def _low(x, bits):
    """x mod 2^bits, in the width of x"""
    return x if bits >= x.w else _read(x.w, Word(bits, x.f, x.v), "unsigned")


def _read(w, x, how, d=1):
    """floor(x / d) in w bits, for x read as signed or unsigned. If it may wrap around, only the bits that this leaves alone."""
    try:
        return Word(w, floor(getattr(x, how), d))
    except No:
        return Word(w, floor(x.f, d), x.v - (d.bit_length() - 1))


def _select(p, a, b, x, y):
    """`x if p(a, b) else y` where this is a clamp"""
    signed = p[0] == "s"
    g = a.signed if signed else a.unsigned
    c = b.constant
    need(c is not None, "a choice that is not a clamp")
    c = b.signed.c if signed else c
    if p[1:] in ("gt", "ge"):  # turn it around: x if g < c' else y
        x, y, c = y, x, c + (p[1:] == "gt")
    elif p[1:] == "le":
        c += 1
    low, high = x.signed, y.signed  # below c, from c on
    shape = lambda f: (f.terms[0][0].form.plus(Form(f.c)), f.terms[0][0].lo + f.c, f.terms[0][0].hi + f.c) if len(f.terms) == 1 and f.terms[0][1] == 1 and isinstance(f.terms[0][0], Clamp) else (f, -math.inf, math.inf)  # noqa: E731,E501
    for const, other, upper in ((low, high, False), (high, low, True)):
        if const.terms:
            continue
        h, lo, hi = shape(other)
        need(h.terms == g.terms, "a choice between different things")
        move, k = h.c - g.c, const.c
        # Below c the constant, from c on clamp(g + move): the same as clamp(g + move, k, hi) if it fits together at c.
        if not upper and c - 1 + move <= k <= c + move and lo <= k <= hi:
            return Word(x.w, clamp(h, k, hi if hi < math.inf else max(k, h.span[1])))
        if upper and c - 1 + move <= k <= c + move and lo <= k <= hi:
            return Word(x.w, clamp(h, lo if lo > -math.inf else min(k, h.span[0]), k))
    raise No("a choice that is not a clamp")


def apply(op, w, a, flags=()):
    """The word that an integer instruction of LLVM makes of words. `a` may hold a comparison (predicate, x, y) for `ite`."""
    x = a[0]
    y = a[1] if len(a) > 1 else None
    v = min(x.v, y.v) if isinstance(x, Word) and isinstance(y, Word) else x.v if isinstance(x, Word) else None
    if op in ("add", "gep"):
        return Word(w, x.f.plus(y.f), v)
    if op == "sub":
        return Word(w, x.f.plus(y.f, -1), v)
    if op == "mul":
        if x.constant is not None:
            x, y = y, x
        need(y.constant is not None, "a product of two inputs")
        return Word(w, x.f.times(y.constant), x.v)
    if op == "not":
        return Word(w, Form(-1).plus(x.f, -1), v)
    if op == "or":
        if "disjoint" in flags:
            return Word(w, x.f.plus(y.f), v)
        u, v = x.unsigned, y.unsigned
        for u, v in ((u, v), (v, u)):
            s = v.span[1].bit_length()
            if u.c % (1 << s) == 0 and all(k % (1 << s) == 0 for _, k in u.terms):
                return Word(w, u.plus(v))
        raise No("an `or` of bits that overlap")
    if op == "xor":
        if x.constant is not None:
            x, y = y, x
        c = y.constant
        need(c is not None, "an `xor` of two inputs")
        if c == (1 << w) - 1:
            return Word(w, Form(-1).plus(x.f, -1), x.v)
        need(c == 1 << w - 1, "an `xor` with bits in the middle")
        return Word(w, x.f.plus(Form(c)), x.v)
    if op == "and":
        if x.constant is not None:
            x, y = y, x
        c = y.constant
        need(c is not None, "an `and` of two inputs")
        need(c, "an `and` with nothing")
        s = c & -c
        need(c & c + s == 0, "an `and` with holes")
        x = _low(x, c.bit_length())
        return x if s == 1 else Word(w, floor(x.f, s).times(s), x.v)
    if op in ("shl", "lshr", "ashr"):
        s = y.constant
        need(s is not None and s < w, "a shift by an amount that is not constant")
        return Word(w, x.f.times(1 << s), x.v + s) if op == "shl" else _read(w, x, "unsigned" if op == "lshr" else "signed", 1 << s)
    if op == "udiv":
        need(y.constant, "a division by an input")
        return Word(w, floor(x.unsigned, y.constant))
    if op == "sdiv":
        need(y.constant is not None and y.signed.c > 0 and x.signed.span[0] >= 0, "a division that rounds towards zero")
        return Word(w, floor(x.signed, y.constant))
    if op == "trunc":
        return Word(w, x.f, x.v)
    if op in ("zext", "sext"):
        return _read(w, x, "unsigned" if op == "zext" else "signed")
    if op in ("smax", "smin", "umax", "umin"):
        if x.constant is not None:
            x, y = y, x
        need(y.constant is not None, "the larger or smaller of two inputs")
        f = x.signed if op[0] == "s" else x.unsigned
        c, (lo, hi) = (y.signed if op[0] == "s" else y.unsigned).c, f.span
        return Word(w, clamp(f, c, max(c, hi)) if op.endswith("max") else clamp(f, min(c, lo), c))
    if op in ("sadd_sat", "ssub_sat"):
        return Word(w, clamp(x.signed.plus(y.signed, 1 if op == "sadd_sat" else -1), -(1 << w - 1), (1 << w - 1) - 1))
    if op in ("uadd_sat", "usub_sat"):
        return Word(w, clamp(x.unsigned.plus(y.unsigned, 1 if op == "uadd_sat" else -1), 0, (1 << w) - 1))
    if op == "ite":
        if y == a[2]:
            return y
        need(isinstance(x, tuple), "a choice by something that is not a comparison")
        return _select(x[0], x[1], x[2], y, a[2])
    raise No(f"the operation {op}")


# -- the loop ---------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Side:
    """Memory that moves on by `step` elements per turn. A turn uses the elements `at`, the first of which is 0."""
    kind: str
    step: int
    at: tuple

    def __str__(self):
        return f"{self.kind}*{self.step}[{','.join(map(str, self.at))}]"


@dataclasses.dataclass(frozen=True)
class Kernel:
    """What one turn does. `outputs[(group, at)]` is the formula of an element."""
    sources: tuple
    targets: tuple
    outputs: tuple  # (((group, at), Form), ...) sorted

    def __str__(self):
        return " ".join(map(str, self.sources)) + " -> " + " ".join(map(str, self.targets)) + " ; " + " ; ".join(f"{g}.{i} = {f}" for (g, i), f in self.outputs)


def renamed(f, order):
    """The form with input group g called order[g]"""
    def atom(a):
        return Var(order[a.group], a.at, a.kind) if isinstance(a, Var) else dataclasses.replace(a, form=renamed(a.form, order))
    return form(f.c, [(atom(a), k) for a, k in f.terms])


def canonical(sources, targets, outputs):
    """(kernel, order of sources, order of targets): the numbering of the groups that has the smallest text. Position i of an
    order is the old number of the group that is now called i."""
    need(sources and targets and len(sources) + len(targets) <= 6, "more than six pointers")
    best = None
    for s in itertools.permutations(range(len(sources))):
        back = {old: new for new, old in enumerate(s)}
        forms = {k: renamed(f, back) for k, f in outputs.items()}
        for t in itertools.permutations(range(len(targets))):
            there = {old: new for new, old in enumerate(t)}
            k = Kernel(tuple(sources[i] for i in s), tuple(targets[i] for i in t), tuple(sorted((((there[g], i), f) for (g, i), f in forms.items()), key=lambda x: x[0])))
            if best is None or str(k) < str(best[0]):
                best = k, s, t
    return best


def parse_kernel(text):
    """The inverse of str() for a kernel. It has a formula for every element of its targets, and the formulas read nothing that its sources do not have."""
    need(isinstance(text, str), "not a formula: expected text")
    limit = sys.get_int_max_str_digits()
    if limit:
        need(not re.search(rf"\d{{{limit + 1}}}", text), "not a formula: too many digits in a number")
    head, *rows = text.split(" ; ")
    left, _, right = head.partition(" -> ")

    def side(t):
        m = re.fullmatch(r"(u8|i16)\*(-?\d+)\[(\d+(?:,\d+)*)\]", t)
        need(m, f"not a pointer: {t!r}")
        return Side(m[1], int(m[2]), tuple(map(int, m[3].split(","))))
    out = []
    for r in rows:
        m = re.match(r"(\d+)\.(\d+) = ", r)
        need(m, f"not an output: {r[:40]!r}")
        out.append(((int(m[1]), int(m[2])), parse(r[m.end():])))
    k = Kernel(tuple(map(side, left.split())), tuple(map(side, right.split())), tuple(out))
    need(all(list(s.at) == sorted(set(s.at)) for s in (*k.sources, *k.targets)), "the elements of a pointer are not in order")
    need([p for p, _ in k.outputs] == [(g, i) for g, t in enumerate(k.targets) for i in t.at], "the outputs are not the elements of the targets")
    for v in {v for _, f in k.outputs for v in f.vars}:
        need(v.group < len(k.sources) and v.kind == k.sources[v.group].kind and v.at in k.sources[v.group].at, f"no source has {v}")
    need(str(k) == text, "the text is not in its one spelling")
    return k


def fits(k):
    """Raises unless this kernel is one that the code generator can lay out."""
    for s in k.sources:
        need(0 < s.step * WIDTH[s.kind] <= 8, "an input that moves on by more than 8 bytes per turn")
        need(s.at[-1] < s.step or s.step == 1, "a turn reads ahead in interleaved data")
        need(s.at[-1] < 64, "a turn reads far ahead")
    for t in k.targets:
        need(t.at == tuple(range(t.step)), "a turn leaves gaps in what it writes")
        need(0 < t.step * WIDTH[t.kind] <= 8, "an output that moves on by more than 8 bytes per turn")
    need(any(a.vars for _, a in k.outputs), "nothing depends on the input")
    for (g, _), f in k.outputs:
        lo, hi = f.span
        x, y = KINDS[k.targets[g].kind]
        need(x <= lo and hi <= y, "an output that wraps around")


# -- reading a contract -----------------------------------------------------------------------------------------------------

class Reader:
    """One turn of a loop contract, in which `known` says what some places hold in every turn: node of a phi -> number, or
    (object, offset) -> number. The code that the plugin makes compares them before it does anything."""

    COMPARE = {"eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge"}

    def __init__(self, contract, known=None):
        self.c, self.nodes = contract, contract["body"]["nodes"]
        self.known, self.memo, self.places, self.facts = known or {}, {}, {}, {}
        self.effects = contract["effects"]
        self.groups = {}
        need(any(e["kind"] == "store" and not self._private(e) and e["bytes"] <= 8 for e in self.effects), "a turn writes nothing")
        # What was stored last into each place on the stack, before each effect: (object, offset) -> (node, bytes). Which
        # stores happen depends on the conditions that hold, and those may depend on what is on the stack.
        self.before = [{} for _ in self.effects]
        while True:
            self.places, self.tried = {}, {}
            self._learn(contract["body"]["backedge"], True)
            before, now = [], {}
            for e in self.effects:
                before.append(dict(now))
                if e["kind"] == "store" and self._private(e) and self.holds(e.get("guard")) is not False:
                    now[e["object"], self._offset(e)] = e["value"], e["bytes"]
            settled, self.before, self.after = before == self.before, before, now
            if settled:
                break
            need(len(now) < 100, "too much on the stack")
            self.facts = {}

    # -- addresses, conditions and what is on the stack ---------------------------------------------------------------------

    def address(self, i):
        """A 64-bit node as {symbol: factor}, None for the constant. Symbols: nodes, and ("cell", object, offset) for what a
        place on the stack held when the turn began."""
        if i in self.places:
            return self.places[i]
        n, op = self.nodes[i], self.nodes[i]["op"]
        if op == "const":
            r = {None: int(n["v"])}
        elif i in self.known:
            r = {None: self.known[i]}
        elif op == "load":
            r = self._load(n["x"], self.address, lambda key: {None: self.known[key]} if key in self.known else {("cell", *key): 1}) or {i: 1}
        elif op == "ite":
            r = self.address(self._chosen(n))
        elif op in ("add", "gep") or op == "or" and "disjoint" in n.get("f", ()):
            r = _less(self.address(n["a"][0]), self.address(n["a"][1]), 1)
        elif op == "sub":
            r = _less(self.address(n["a"][0]), self.address(n["a"][1]))
        elif op in ("mul", "shl"):
            a, b = (self.address(k) for k in n["a"])
            if op == "mul" and set(a) <= {None}:
                a, b = b, a
            need(set(b) <= {None}, "an address that is a product")
            k = b.get(None, 0)
            r = {s: v * (k if op == "mul" else 1 << k) for s, v in a.items()}
        else:
            r = {i: 1}
        self.places[i] = r = {s: v % (1 << 64) for s, v in r.items() if v % (1 << 64)}
        return r

    def _load(self, i, read, first):
        """What a load from the stack gives: `read` of the node that was stored there, or `first` of (object, offset)."""
        e = self.effects[i]
        need(e["kind"] == "load", "a value that is read in some other way")
        if not self._private(e):
            return None
        key, n = (e["object"], self._offset(e)), e["bytes"]
        for (o, k), (_, m) in self.before[i].items():
            need(o != key[0] or k == key[1] and m == n or k + m <= key[1] or key[1] + n <= k, "a load of part of what was stored")
        return read(self.before[i][key][0]) if key in self.before[i] else first(key)

    def _chosen(self, n):
        c, a, b = n["a"]
        v = self.holds(c)
        need(v is not None, "a choice that the turn does not settle")
        return a if v else b

    def holds(self, i):
        """Is this condition true in the turn that is looked at? None if that is not known."""
        if i is None or i in self.facts:
            return i is None or self.facts[i]
        if i not in self.tried:
            self.tried[i] = self._holds(i)
        return self.tried[i]

    def _holds(self, i):
        n = self.nodes[i]
        if n["op"] == "const":
            return n["v"] != "0"
        if n["op"] == "not":
            v = self.holds(n["a"][0])
            return None if v is None else not v
        if n["op"] in ("and", "or") and n["w"] == 1:
            v = [self.holds(k) for k in n["a"]]
            stop = n["op"] == "or"
            return stop if stop in v else None if None in v else not stop
        if n["op"] in ("eq", "ne") and self.nodes[n["a"][0]]["w"] == 64:
            try:
                d = _less(*(self.address(k) for k in n["a"]))
            except No:
                return None
            if set(d) <= {None}:
                return (not d) == (n["op"] == "eq")
        return None

    def _learn(self, i, value):
        """This condition has this value, and so do those that follow from it."""
        n = self.nodes[i]
        if self.facts.get(i) == value or n["op"] == "const":
            return
        self.facts[i], self.tried = value, {}
        if n["op"] == "not":
            self._learn(n["a"][0], not value)
        elif n["op"] in ("and", "or") and n["w"] == 1:
            if value == (n["op"] == "and"):
                for k in n["a"]:
                    self._learn(k, value)
            else:  # all but one are known to have the other value
                left = [k for k in n["a"] if self.holds(k) is None]
                if len(left) == 1 and all(self.holds(k) != value for k in n["a"] if k != left[0]):
                    self._learn(left[0], value)
        elif n["op"] in ("eq", "ne") and value == (n["op"] == "ne"):  # x != k, where x is a choice whose other side is k
            for x, k in (n["a"], n["a"][::-1]):
                if self.nodes[x]["op"] == "ite" and self.nodes[k]["op"] == "const" and self.holds(self.nodes[x]["a"][0]) is None:
                    c = self.nodes[x]["a"][0]
                    kept = dict(self.facts), dict(self.places)
                    self._learn(c, False)
                    other = self.holds_equal(self.nodes[x]["a"][2], k)
                    (self.facts, self.places), self.tried = kept, {}
                    if other:
                        self._learn(c, True)

    def holds_equal(self, a, b):
        try:
            return not _less(self.address(a), self.address(b))
        except No:
            return False

    def _private(self, e):
        o = e.get("object", -1)
        return o >= 0 and self.c["objects"][o]["kind"] == "alloca"

    def _offset(self, e):
        at = e.get("object_offset")
        n = self.nodes[at] if at is not None else {"op": None}
        need(n["op"] == "const", "a place on the stack that is not constant")
        return int(n["v"])

    # -- values -------------------------------------------------------------------------------------------------------------

    def word(self, i):
        if i not in self.memo:
            n = self.nodes[i]
            if n["op"] == "const":
                r = Word(n["w"], Form(int(n["v"])))
            elif n["op"] == "load":
                r = self._load(n["x"], self.word, lambda key: need(False, "data that an earlier turn left on the stack"))
                r = r or self._input(self.effects[n["x"]])
            elif n["op"] == "ite" and self.holds(n["a"][0]) is not None:
                r = self.word(self._chosen(n))
            elif n["op"] == "ite":
                c = self.nodes[n["a"][0]]
                need(c["op"] in self.COMPARE, "a choice by something that is not a comparison")
                r = apply("ite", n["w"], [(c["op"], *map(self.word, c["a"])), *map(self.word, n["a"][1:])])
            else:
                need("a" in n, "a value that is the same in every turn" if n["op"] in ("livein", "arg", "opaque") else f"the operation {n['op']}")
                r = apply(n["op"], n["w"], [self.word(k) for k in n["a"]], n.get("f", ()))
            self.memo[i] = r
        return self.memo[i]

    def _input(self, e):
        """One i16, or as many u8 as were read"""
        base = self.address(e["addr"])
        need(0 < e["bytes"] <= 8, "a load of another width")
        rest, c = {s: v for s, v in base.items() if s is not None}, base.get(None, 0)
        g = self.groups.setdefault((tuple(sorted(rest.items(), key=str)), "i16" if e["bytes"] == 2 else "u8"), len(self.groups))
        if e["bytes"] == 2:
            return Word(16, of(Var(g, c, "i16")))
        return Word(8 * e["bytes"], form(0, [(Var(g, c + k, "u8"), 1 << 8 * k) for k in range(e["bytes"])]))

    # -- the turn ---------------------------------------------------------------------------------------------------------------

    def step(self, terms):
        """How much an address with these terms moves on per turn"""
        total = 0
        for s, k in terms:
            if isinstance(s, tuple):
                key = s[1:]
                d = _less(self.address(self.after[key][0]), {s: 1}) if key in self.after else {}
            elif self.nodes[s]["op"] == "phi":
                d = _less(self.address(self.c["body"]["phis"][self.nodes[s]["x"]]["next"]), {s: 1})
            else:
                need(self.nodes[s]["op"] != "load", "an address that a turn reads")
                d = {}
            need(set(d) <= {None}, "a pointer that does not move on by the same number of bytes in every turn")
            total += k * d.get(None, 0)
        return total % (1 << 64)

    def kernel(self):
        """(kernel, order of sources, order of targets)"""
        for key, v in self.known.items():  # what is known now is also true in the next turn
            if isinstance(key, tuple):
                then = self.address(self.after[key][0]) if key in self.after else {None: v} if v else {}
            else:
                then = self.address(self.c["body"]["phis"][self.nodes[key]["x"]]["next"])
            need(then == ({None: v} if v else {}), "something that was taken for constant changes")
        targets, outputs, made = {}, {}, {}
        for e in self.effects:
            if self.holds(e.get("guard")) is False:
                continue
            need(e["kind"] in ("load", "store") and not e["volatile"] and not e["atomic"], f"a turn does something else: {e['kind']}")
            if e["kind"] == "load" or self._private(e):
                continue
            need(self.holds(e.get("guard")), "a store that not every turn does")
            at, x, n = self.address(e["addr"]), self.word(e["value"]), e["bytes"]
            rest, c = tuple(sorted(((s, v) for s, v in at.items() if s is not None), key=str)), at.get(None, 0)
            try:
                need(n == 2, "")
                kind, parts = "i16", [(c, x.signed)]
            except No:
                need(0 < n <= 8, "a store of another width")
                kind, parts = "u8", [(c + j, Word(8, floor(x.f, 1 << 8 * j), x.v - 8 * j).unsigned) for j in range(n)]
            g = targets.setdefault((rest, kind), len(targets))
            for j, (k, f) in enumerate(parts):
                need((g, k) not in outputs, "a turn writes the same place twice")
                outputs[g, k] = f
                made[g, k] = e["value"], j, WIDTH[kind]
        need(outputs, "a turn writes nothing")
        used = {v for f in outputs.values() for v in f.vars}
        sources = [k for k, g in self.groups.items() if any(v.group == g for v in used)]
        number = {self.groups[k]: i for i, k in enumerate(sources)}
        need(len(number) == len(self.groups), "a turn reads something that it does not use")
        sides = []
        for groups, places in ((sources, [sorted({v.at for v in used if number[v.group] == i}) for i in range(len(sources))]),
                               (list(targets), [sorted(k for h, k in outputs if h == i) for i in range(len(targets))])):
            for (rest, kind), at in zip(groups, places):
                near = [(a + (1 << 63)) % (1 << 64) - (1 << 63) for a in at]
                first, size, step = min(near), WIDTH[kind], self.step(rest)
                need(step and step % size == 0 and all((a - first) % size == 0 for a in near), "data that is not aligned to its elements")
                sides.append((Side(kind, step // size, tuple(sorted((a - first) // size for a in near))), {a: (n - first) // size for a, n in zip(at, near)}))
        ins, outs = sides[:len(sources)], sides[len(sources):]

        def atom(a):
            if isinstance(a, Var):
                return Var(number[a.group], ins[number[a.group]][1][a.at], a.kind)
            return dataclasses.replace(a, form=moved(a.form))

        def moved(f):
            return form(f.c, [(atom(a), k) for a, k in f.terms])
        best = canonical([s for s, _ in ins], [s for s, _ in outs], {(g, outs[g][1][k]): moved(f) for (g, k), f in outputs.items()})
        there = {old: new for new, old in enumerate(best[2])}
        back = {old: new for new, old in enumerate(best[1])}
        self.stored = {(there[g], outs[g][1][k]): v for (g, k), v in made.items()}  # output -> (node, byte in it, bytes)
        self.names = {g: (back[i], ins[i][1]) for g, i in number.items()}
        return best

    def placed(self, e):
        """The (group, element) of the kernel for each element that a load reads"""
        base = self.address(e["addr"])
        g = self.groups[tuple(sorted(((s, v) for s, v in base.items() if s is not None), key=str)), "i16" if e["bytes"] == 2 else "u8"]
        name, at = self.names[g]
        return [(name, at.get(base.get(None, 0) + j, -1)) for j in range(1 if e["bytes"] == 2 else e["bytes"])]


def _less(a, b, sign=-1):
    out = dict(a)
    for s, v in b.items():
        out[s] = (out.get(s, 0) + sign * v) % (1 << 64)
    return {s: v for s, v in out.items() if v}


def recognize(contract, known=None):
    """The kernel of a loop contract of layer 1, or `No`."""
    need(contract["kind"] == "loop" and contract["contract_complete"], "not the complete contract of a loop")
    k = Reader(contract, known).kernel()[0]
    fits(k)
    return k


# -- lanes ------------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Op:
    """An operation on 16 lanes of 16 bits, or (`wide`) on 16 lanes of 32 bits. `k` are its constants."""
    name: str
    a: tuple = ()
    k: tuple = ()

    WIDE = {"madd", "dadd", "dsub", "dconst", "dsll", "dsra"}
    wide = property(lambda self: self.name in self.WIDE)

    @functools.cached_property
    def cost(self):
        """Instructions for 16 lanes, counting everything below once"""
        seen, stack, total = set(), [self], 0
        while stack:
            x = stack.pop()
            if x not in seen:
                seen.add(x)
                stack += x.a
                total += {"in": 0, "const": 0, "dconst": 0, "madd": 2}.get(x.name, 2 if x.wide else 1)
                if x.name == "madd" and ("unpack", x.a) not in seen:
                    seen.add(("unpack", x.a))
                    total += 2
        return total

    def __str__(self):
        return self.name + "(" + ", ".join([*map(str, self.a), *map(str, self.k)]) + ")"


def s16(x):
    return (x + 32768 & 65535) - 32768


def s32(x):
    return (x + (1 << 31) & (1 << 32) - 1) - (1 << 31)


# What each operation does to one lane, as text for eval.
MEANS = {
    "add": "s16({0} + {1})", "sub": "s16({0} - {1})", "sll": "s16({0} << {k0})", "sra": "({0} >> {k0})", "srl": "(({0} & 65535) >> {k0})",
    "mullo": "s16({0} * {k0})", "mulhrs": "s16(({0} * {k0} >> 14) + 1 >> 1)", "mulhi": "({0} * {k0} >> 16)", "mulhu": "s16(({0} & 65535) * {k0} >> 16)",
    "max": "max({0}, {k0})", "min": "min({0}, {k0})", "adds": "max(-32768, min(32767, {0} + {1}))", "subs": "max(-32768, min(32767, {0} - {1}))",
    "madd": "s32({0} * {k0} + {1} * {k1})", "dadd": "s32({0} + {1})", "dsub": "s32({0} - {1})", "dsll": "s32({0} << {k0})", "dsra": "({0} >> {k0})",
    "packs": "max(-32768, min(32767, {0}))", "const": "{k0}", "dconst": "{k0}"}


def code(x):
    """An Op as a Python expression over inputs named i<group>_<at>"""
    if x.name == "in":
        return f"i{x.k[0]}_{x.k[1]}"
    return MEANS[x.name].format(*map(code, x.a), **{f"k{i}": f"({k})" for i, k in enumerate(x.k)})


def formula(f):
    """A form as a Python expression over the same names"""
    def atom(a):
        if isinstance(a, Var):
            return f"i{a.group}_{a.at}"
        return f"({formula(a.form)}) // {a.d}" if isinstance(a, Floor) else f"max({a.lo}, min({a.hi}, {formula(a.form)}))"
    return " + ".join([f"({f.c})", *(f"({k}) * ({atom(a)})" for a, k in f.terms)])


def names(f):
    return [f"i{v.group}_{v.at}" for v in f.vars]


def const(k):
    return Op("const", (), (k,))


def add(a, b):
    """a + b, where None is nothing"""
    return b if a is None else a if b is None else Op("add", (a, b))


@dataclasses.dataclass(frozen=True)
class Fit:
    """floor(E / d) = extra + core. `how` says which way it was found, `free` the intervals the constants may lie in."""
    how: str
    extra: Form
    core: Op
    free: tuple = ()


class Refit:
    """Lanes for the outputs of a kernel. `fits`: those of a plan, to get the same lanes again."""

    def __init__(self, fits=None):
        self.fits, self.lanes = {} if fits is None else fits, {}
        self.settled = set(self.fits)  # floors that some lane has already. Another fit for one of them would leave that lane without its lemmas

    # one input: floor(k x + c, d) for all x of an interval

    @staticmethod
    def around(k, c, d, lo, hi, o, r, scale):
        """The interval of M with floor((u M + r) / scale) + q = floor((k x + c) / d) for u = x + o and all x from lo to hi, where
        0 <= r < scale and q = the value at u = 0. One interval per x, and their intersection."""
        q = (c - k * o) // d
        low, high = -math.inf, math.inf
        for x in range(lo, hi + 1):
            u = x + o
            if not u:
                continue
            a = scale * ((k * x + c) // d - q) - r  # a <= u M <= b
            b = a + scale - 1
            x, y = (-(-a // u), b // u) if u > 0 else (-(b // -u), -a // -u)
            if x > low:
                low = x
            if y < high:
                high = y
            if low > high:
                return None
        return q, low, high

    def offsets(self, k, c, d, lo, hi, near):
        """Offsets o for which floor(k (x + o) + c - k o, d) has its constant close to `near` of d, best first. Without that
        the interval is empty: near u = 0 the constant decides alone."""
        if hi - lo > 255:
            return [0] if lo <= 0 <= hi else []
        ranked = sorted((abs((c - k * o) % d - near), abs(o), o) for o in range(-hi, -lo + 1))
        return [o for far, _, o in ranked[:6]]

    def single(self, x, span, k, c, d):
        """Ways to compute floor((k x + c) / d) for the lane x: (how, p, q, op, free)"""
        lo, hi = span
        if hi - lo > 65535:
            return
        tries = [("mulhrs", 1 << 14, 1 << 15, 0, 0)]
        tries += [("mulhi", r << 16, 1 << 16 + t, t, r) for t in range(0, 7) for r in sorted({0, 1 << t >> 1})]
        for how, r, scale, t, bias in tries:
            for o in self.offsets(k, c, d, lo, hi, r * d // scale):
                got = self.around(k, c, d, lo, hi, o, r, scale)
                if got is None:
                    continue
                q, low, high = got
                a, b = lo + o, hi + o
                for p in sorted(range(-4, 5), key=abs):
                    if p and abs((low + high) // 2 - p * scale) >= abs((low + high) // 2):
                        continue
                    for l in range(0, 16):
                        x0, x1 = -(-(low - p * scale) // (1 << l)), (high - p * scale) // (1 << l)
                        unsigned = how == "mulhi" and a >= 0 and (b << l > 32767 or x0 > 32767)
                        top = 65535 if unsigned else 32767
                        if x0 > x1 or a << l < (0 if unsigned else -32768) or b << l > top:
                            break
                        x0, x1 = max(x0, 0 if unsigned else -32767), min(x1, top)
                        if x0 > x1:
                            continue
                        m = min(max((x0 + x1) // 2, x0), x1)
                        u = Op("add", (x, const(o))) if o else x
                        u = Op("sll", (u,), (l,)) if l else u
                        u = Op("mulhu" if unsigned else how, (u,), (m,))
                        u = Op("add", (u, const(bias))) if bias else u
                        yield Fit(how, None, Op("sra", (u,), (t,)) if t else u, (("multiplier", x0, m, x1), ("offset", o), ("shift", l), ("carry", p, p * o + q)))
                        break

    # several inputs

    def pairs(self, parts, c):
        """The sum of k * lane plus c, as 32 bits. Every k fits in 16 bits."""
        parts, out = list(parts), None
        if len(parts) % 2:
            r = c if I16[0] <= c <= I16[1] else 0
            parts.append((const(1), r))
            c -= r
        for (a, x), (b, y) in zip(parts[::2], parts[1::2]):
            m = Op("madd", (a, b), (x, y))
            out = m if out is None else Op("dadd", (out, m))
        return Op("dadd", (out, Op("dconst", (), (c,)))) if c else out

    def product(self, parts, c):
        """The same for any k of 32 bits"""
        high, low = [], []
        for a, k in parts:
            h = 0 if I16[0] <= k <= I16[1] else k + (1 << 13) >> 14
            need(abs(h) <= 32767, "a factor of more than 29 bits")
            if h:
                high.append((a, h))
            if k - (h << 14):
                low.append((a, k - (h << 14)))
        if not high:
            return self.pairs(low, c), "madd"
        top = Op("dsll", (self.pairs(high, 0),), (14,))
        return Op("dadd", (top, self.pairs(low, c))) if low or c else top, "split"

    def several(self, F):
        """Ways to compute the floor of a sum with vpmaddwd"""
        f, d = F.form, F.d
        if d & d - 1:
            return
        s = d.bit_length() - 1
        extra, parts = [], []
        for a, k in f.terms:
            p = 0 if I16[0] <= k <= I16[1] else (k + (d >> 1)) // d
            if p and not I16[0] <= k - p * d <= I16[1]:
                p = 0
            extra += [(a, p)]
            parts += [(a, k - p * d)]
        extra = form(0, extra)
        rest = form(f.c, parts)
        lo, hi = rest.span
        if lo < -(1 << 31) or hi >= 1 << 31 or lo // d < I16[0] or hi // d > I16[1]:
            return
        lanes = [(self.atom(a), k) for a, k in rest.terms]
        x, how = self.product(lanes, rest.c)
        yield Fit(how, extra, Op("packs", (Op("dsra", (x,), (s,)),)))
        if how == "split" and math.prod(b - a + 1 for a, b in (a.span for a, _ in rest.terms)) <= 1 << 16:
            got = self.rounded(rest, s)
            if got:
                j, m, r, free = got
                yield Fit("madd", extra, Op("packs", (Op("dsra", (self.pairs([(a, k) for (a, _), k in zip(lanes, m)], r),), (s - j,)),)), free)

    @staticmethod
    def rounded(f, s):
        """Multipliers of 16 bits and a rounding constant with floor((sum m a + r) / 2^(s-j)) = floor(f / 2^s), for all inputs"""
        values = list(itertools.product(*(range(a.span[0], a.span[1] + 1) for a, _ in f.terms)))
        ks = [k for _, k in f.terms]
        j = max(0, max(abs(k) for k in ks).bit_length() - 15)
        thin = values[::max(1, len(values) // 997)] + values[:1] + values[-1:]
        for j in range(j, min(j + 2, s)):
            for near in itertools.product((0, -1, 1), repeat=len(ks)):
                m = [(k + (1 << j >> 1) >> j) + e for k, e in zip(ks, near)]
                if any(abs(x) > 32767 for x in m):
                    continue
                low, high, d = -math.inf, math.inf, 1 << s - j
                for some in (thin, values):
                    for v in some:
                        lowest = (f.c + sum(map(int.__mul__, ks, v)) >> s) * d - sum(map(int.__mul__, m, v))
                        low, high = max(low, lowest), min(high, lowest + d - 1)
                        if low > high:
                            break
                    if low > high:
                        break
                if low <= high:
                    return j, m, (low + high) // 2, (("rounding", low, (low + high) // 2, high),)
        return None

    # choosing

    def fit(self, F):
        """The cheapest way to compute a floor"""
        if F not in self.fits:
            f, d, found = F.form, F.d, []
            lo, hi = f.span
            if d & d - 1 == 0 and all(I16[0] <= k <= 65535 for _, k in f.terms):  # narrow
                if I16[0] <= lo and hi <= I16[1]:
                    found.append(Fit("narrow", Form(0), Op("sra", (self.word(f),), (d.bit_length() - 1,))))
                elif 0 <= lo and hi <= 65535:
                    found.append(Fit("narrow", Form(0), Op("srl", (self.word(f, True),), (d.bit_length() - 1,))))
            if len(f.terms) == 1:
                (a, k), = f.terms
                found += self.spread(self.single(self.atom(a), a.span, k, f.c, d), of(a))
            else:
                g = math.gcd(*(k for _, k in f.terms))
                z = Form(0, tuple((a, k // g) for a, k in f.terms))
                if I16[0] <= z.span[0] and z.span[1] <= I16[1] and max(abs(k) for _, k in z.terms) < 256:
                    found += self.spread(self.single(self.word(z), z.span, g, f.c, d), z)
            try:
                found += self.several(F)
            except No:
                pass
            need(found, f"no way to compute floor(({f}) / {d}) in 16 bits")
            self.fits[F] = min(found, key=lambda x: x.core.cost + len(x.extra.terms))
        return self.fits[F]

    @staticmethod
    def spread(fits, z):
        for x in fits:
            _, p, q = x.free[-1]
            yield Fit(x.how, z.times(p).plus(Form(q)), x.core, x.free)

    def atom(self, a):
        """The lane of an atom, whose values fit in 16 bits"""
        if a not in self.lanes:
            lo, hi = a.span
            need(I16[0] <= lo and hi <= I16[1], "a value that does not fit in 16 bits")
            self.lanes[a] = Op("in", (), (a.group, a.at)) if isinstance(a, Var) else self.word(of(a)) if isinstance(a, Floor) else self.clamped(a)
        return self.lanes[a]

    def word(self, f, wraps=False):
        """A sum modulo 2^16. It is the sum itself if the interval says so."""
        lo, hi = f.span
        need(wraps or I16[0] <= lo and hi <= I16[1], "a sum that does not fit in 16 bits")
        sums = Form(f.c)
        cores = []
        for a, k in f.terms:
            if isinstance(a, Floor):
                x = self.fit(a)
                if x.how in ("madd", "split") and sums.c and k == 1 and a not in self.settled:  # the constant goes along with the one that rounds
                    more = min(self.several(Floor(a.form.plus(Form(sums.c * a.d)), a.d)), key=lambda x: x.core.cost, default=None)
                    if more and more.core.cost <= x.core.cost:
                        x = self.fits[a] = dataclasses.replace(more, extra=more.extra.plus(Form(-sums.c)))
                self.settled.add(a)
                sums = sums.plus(x.extra, k)
                cores.append((x.core, k))
            else:
                sums = sums.plus(of(a), k)
        out, less = None, []
        parts = [(self.atom(a), k) for a, k in sums.terms] + cores
        for x, k in sorted(parts, key=lambda t: t[1] < 0):
            m = s16(k)
            if m < 0 and out is not None and (m == -1 or -m & -m - 1 == 0):
                less.append(self.scaled(x, -m))
            else:
                out = add(out, self.scaled(x, m))
        if out is None:
            return const(s16(sums.c))
        for x in less:
            out = Op("sub", (out, x))
        return add(out, const(s16(sums.c)) if s16(sums.c) else None)

    @staticmethod
    def scaled(x, k):
        if k == 1:
            return x
        return Op("sll", (x,), (k.bit_length() - 1,)) if k > 0 and k & k - 1 == 0 else Op("mullo", (x,), (k,))

    def wide(self, f):
        """A sum of 32 bits"""
        lo, hi = f.span
        need(-(1 << 31) <= lo and hi < 1 << 31, "a sum that does not fit in 32 bits")
        plain, deep = [], []
        for a, k in f.terms:
            if isinstance(a, Floor) and abs(k) == 1 and not (I16[0] <= a.span[0] and a.span[1] <= I16[1]):
                need(a.d & a.d - 1 == 0, "a division of 32 bits")
                deep.append((Op("dsra", (self.wide(a.form),), (a.d.bit_length() - 1,)), k))
            else:
                plain.append((self.atom(a), k))
        deep.sort(key=lambda t: -t[1])
        out = self.product(plain, f.c)[0] if plain else None if deep and deep[0][1] > 0 else Op("dconst", (), (f.c,))
        rest = f.c if out is None else 0
        for x, k in deep:
            out = x if out is None else Op("dadd" if k > 0 else "dsub", (out, x))
        return Op("dadd", (out, Op("dconst", (), (rest,)))) if rest else out

    def clamped(self, a, stop=I16):
        """The lane of a clamp. Bounds outside `stop` are left to the instruction that packs the result."""
        f = a.form
        lo, hi = f.span
        if I16[0] <= lo and hi <= I16[1]:
            x = self.word(f)
        else:
            need(I16[0] <= a.lo and a.hi <= I16[1], "a clamp to more than 16 bits")
            both = [self.atom(b) for b, k in f.terms] if len(f.terms) == 2 and not f.c else ()
            ks = sorted(k for _, k in f.terms)
            if both and ks in ([1, 1], [-1, 1]):
                if f.terms[0][1] < 0:
                    both.reverse()
                x = Op("adds" if ks == [1, 1] else "subs", tuple(both))
            else:
                x = Op("packs", (self.wide(f),))
            lo, hi = max(lo, I16[0]), min(hi, I16[1])
        x = Op("max", (x,), (a.lo,)) if lo < a.lo and a.lo != stop[0] else x
        return Op("min", (x,), (a.hi,)) if hi > a.hi and a.hi != stop[1] else x

    def output(self, f, kind):
        """The lane that `vpackuswb` or a store turns into an output"""
        if len(f.terms) == 1 and f.terms[0][1] == 1 and not f.c and isinstance(f.terms[0][0], Clamp):
            return self.clamped(f.terms[0][0], U8 if kind == "u8" else I16)
        return self.word(f)


@dataclasses.dataclass(frozen=True)
class Plan:
    """A kernel and the lane of each of its outputs"""
    kernel: Kernel
    lanes: tuple
    fits: tuple  # ((Floor, Fit), ...)


def refit(kernel):
    fits(kernel)
    r = Refit()
    lanes = tuple(r.output(f, kernel.targets[g].kind) for (g, _), f in kernel.outputs)
    used = lambda f: {a for a, _ in f.terms} | {x for a, _ in f.terms if not isinstance(a, Var) for x in used(a.form)}  # noqa: E731
    atoms = set().union(*(used(f) for _, f in kernel.outputs))
    p = Plan(kernel, lanes, tuple(sorted(((F, x) for F, x in r.fits.items() if F in atoms), key=lambda t: str(t[0]))))
    for ((g, _), f), x in zip(kernel.outputs, lanes):
        compare(f, x, kernel.targets[g].kind)
    return p


def pack(x, kind):
    return max(0, min(255, x)) if kind == "u8" else x


def compare(f, x, kind="i16", limit=1 << 16):
    """Raises unless lane and formula agree, or for the kind "word" their lowest 16 bits: on all inputs if there are at most `limit`, otherwise on `limit` random ones and
    on combinations of extreme and middle values, all of them or `limit`. Returns how many were compared, and whether these were all."""
    vs = f.vars
    count = math.prod(v.span[1] - v.span[0] + 1 for v in vs)
    every = count <= limit
    low = "s16" if kind == "word" else ""
    test = eval(f"lambda {', '.join(names(f))}: {low}(pack({code(x)}, {kind!r})) == {low}({formula(f)})", {"s16": s16, "s32": s32, "pack": pack})
    if every:
        rows = itertools.product(*(range(v.span[0], v.span[1] + 1) for v in vs))
    else:
        rng = random.Random(str(f))
        edge = [sorted({v.span[0], v.span[0] + 1, (v.span[0] + v.span[1]) // 2, (v.span[0] + v.span[1]) // 2 + 1, v.span[1] - 1, v.span[1]}) for v in vs]
        corners = itertools.product(*edge) if 6 ** len(vs) <= limit else (tuple(map(rng.choice, edge)) for _ in range(limit))
        rows = itertools.chain(corners, (tuple(rng.randint(*v.span) for v in vs) for _ in range(limit)))
        count = limit
    for row in rows:
        if not test(*row):
            raise No(f"the lanes differ from the formula at {dict(zip(names(f), row))}")
    return count, every


def show(p):
    """What was found, in words"""
    out = [str(p.kernel)]
    for F, x in p.fits:
        out.append(f"  {F}\n    = {x.extra} + {x.core}   by {x.how}" + (f", {x.free}" if x.free else ""))
    for ((g, i), _), x in zip(p.kernel.outputs, p.lanes):
        out.append(f"  {g}.{i} = {x}")
    return "\n".join(out)


def main(argv):
    for text in argv:
        print(show(refit(parse_kernel(text))))


if __name__ == "__main__":
    main(sys.argv[1:])
