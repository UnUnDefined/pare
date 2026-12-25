#!/usr/bin/env python3
"""Proofs that a pixel kernel computes its formula. Bitwuzla and Z3 both have to say `unsat` to every query.

    python3 -B tools/pare_opt_pixel/proofs.py '<formula text>' ...     proofs, wrong versions, instructions on this processor
    python3 -B tools/pare_opt_pixel/proofs.py --model                  the instructions in x86-model (AnTT)

The way from the source to the machine code has three parts:

  agree     contract = formula. The values that the loop stores, node by node as the contract of layer 1 has them, against
            the text of the formula. Only for loops with a contract. The plugin reads the formula out of LLVM IR by itself.
  lemmas    formula = lanes, for every output. Five kinds, over inputs and intermediate values that are held apart:
              sum      the sum in 16-bit factors, with its shifts, is the wide sum
              offset   taking an offset off and shifting left means the same in 16 bits as in 32
              base     whole multiples of 2^s come out of the shift to the right, or of the product
              pack     vpackssdw, vpackuswb and the min/max in front of them are the clamp, for values in the interval
              range    every sum stays inside its interval, and nothing wraps around in 32 bits
            Each lemma replaces the values below it by fresh ones, about which it only takes what another lemma says.
            Putting them together is an argument in this file and not a query.
  walk      lanes = machine code. The bytes of the kernel run in `x86sem`, from the entry to the head of the loop, once
            around, and out. Every byte that a round writes is the lane of its turn, every access is inside the windows, all
            loads come before all stores, the pointers and the counter move on by one round, and the constants stay.

What is taken for granted: the plugin's checks in front of the call (windows exist, targets are apart from everything else or
the same as a source), the calling convention, and the semantics in `x86sem.py`. The latter are compared with this processor
(`against_cpu`) and with x86-model (`against_model`).
"""
import argparse
import ctypes
import dataclasses
import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import random
import re
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402
from pare_opt_pixel import codegen, refit  # noqa: E402
from pare_opt_pixel.refit import Clamp, Floor, Form, Op, Var, WIDTH, need  # noqa: E402
from pare_x86_audit import binary_check  # noqa: E402
from pare_x86_core import elf, solver  # noqa: E402
from pare_x86_core.solver import bv, conj, extract, from_bytes, require  # noqa: E402

X = binary_check.private("pare_x86_audit.binary_check").X  # x86sem with more instructions. A copy of its own: what is put into it below is for nobody else
M = iced.Mnemonic
_spec = importlib.util.spec_from_file_location("pare_x86_core.inductive_for_pixels", ROOT / "tools/pare_x86_core/inductive.py")
I = sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)  # noqa: E741
_spec.loader.exec_module(I)
I.X = X


# -- five more instructions -------------------------------------------------------------------------------------------------

def rounded(p):
    """((p >> 14) + 1) >> 1 of an exact product"""
    return extract(16, 1, z.Extract(31, 14, p) + bv(1, 18))


def mulhrs(a, b):
    return rounded(z.SignExt(16, a) * z.SignExt(16, b))


def mulhi(a, b):
    return extract(31, 16, z.SignExt(16, a) * z.SignExt(16, b))


def mulhu(a, b):
    return extract(31, 16, z.ZeroExt(16, a) * z.ZeroExt(16, b))


def saturated(x):
    """32 bits to 16, as vpackssdw does it"""
    return z.If(x > bv(32767, 32), bv(32767, 16), z.If(x < bv(-32768, 32), bv(-32768, 16), extract(15, 0, x)))


def adds(a, b):
    return saturated(z.SignExt(16, a) + z.SignExt(16, b))


def subs(a, b):
    return saturated(z.SignExt(16, a) - z.SignExt(16, b))


def byte_or(a, b):
    """So that putting bytes together that are zero elsewhere leaves nothing to prove"""
    zero = lambda x: z.is_bv_value(x) and x.as_long() == 0  # noqa: E731
    return b if zero(a) else a if zero(b) else a | b


for _name, _width, _op in (("PMULHRSW", 16, mulhrs), ("PMULHW", 16, mulhi), ("PMULHUW", 16, mulhu), ("PADDSW", 16, adds), ("PSUBSW", 16, subs), ("POR", 8, byte_or)):
    X._EXEC[getattr(M, "V" + _name)] = X._binary(X._each(_width, _op))


# -- lanes and formulas as terms ----------------------------------------------------------------------------------------------

def lane(x, memo):
    """The term of an Op: 16 bits, or 32 if it is wide. `memo` has the terms of its inputs, and of anything else that is held apart."""
    if x in memo:
        return memo[x]
    a = [lane(y, memo) for y in x.a]
    k = x.k
    n, wide = x.name, x.wide
    if n in ("const", "dconst"):
        r = bv(k[0], 32 if wide else 16)
    elif n in ("add", "dadd"):
        r = a[0] + a[1]
    elif n in ("sub", "dsub"):
        r = a[0] - a[1]
    elif n in ("sll", "dsll"):
        r = a[0] << bv(k[0], a[0].size())
    elif n in ("sra", "dsra"):
        r = a[0] >> bv(k[0], a[0].size())
    elif n == "srl":
        r = z.LShR(a[0], bv(k[0], 16))
    elif n == "mullo":
        r = a[0] * bv(k[0], 16)
    elif n in ("mulhrs", "mulhi", "mulhu"):
        r = {"mulhrs": mulhrs, "mulhi": mulhi, "mulhu": mulhu}[n](a[0], bv(k[0], 16))
    elif n == "max":
        r = z.If(a[0] > bv(k[0], 16), a[0], bv(k[0], 16))
    elif n == "min":
        r = z.If(a[0] < bv(k[0], 16), a[0], bv(k[0], 16))
    elif n in ("adds", "subs"):
        r = {"adds": adds, "subs": subs}[n](*a)
    elif n == "madd":
        r = z.SignExt(16, a[0]) * bv(k[0], 32) + z.SignExt(16, a[1]) * bv(k[1], 32)
    elif n == "packs":
        r = saturated(a[0])
    else:
        raise solver.Reject(f"no meaning for {n}")
    memo[x] = r
    return r


def to_byte(x):
    """16 bits to 8, as vpackuswb does it"""
    return z.If(x > bv(255, 16), bv(255, 8), z.If(x < bv(0, 16), bv(0, 8), extract(7, 0, x)))


def times(x, k):
    """k x for claims about intervals. If k is negative, Bitwuzla needs seconds for the interval of `x * k` and milliseconds for `-(x * -k)`."""
    return x * bv(k, x.size()) if k >= 0 else -(x * bv(-k, x.size()))


def wide(f, value, bits=32):
    """A sum of `bits` bits. `value` gives the atoms in 32 bits."""
    up = lambda t: t if bits == 32 else z.SignExt(bits - 32, t)  # noqa: E731
    out = bv(f.c, bits)
    for a, k in f.terms:
        out = out + (up(value(a)) * bv(k, bits) if bits == 32 else times(up(value(a)), k))
    return out


def within(x, span):
    return conj(x >= bv(span[0], x.size()), x <= bv(span[1], x.size()))


def clamped(x, lo, hi):
    n = x.size()
    return z.If(x < bv(lo, n), bv(lo, n), z.If(x > bv(hi, n), bv(hi, n), x))


def divided(x, d):
    if d & d - 1 == 0:
        return x >> bv(d.bit_length() - 1, x.size())
    return z.UDiv(x, bv(d, x.size()))  # of a number that is not negative, which is asked for where this is used


# -- lemmas -------------------------------------------------------------------------------------------------------------------

class Lemmas:
    """The lemmas for the outputs of a plan. `fits` may hold other ways to compute some of the floors: wrong ones, to see
    that the solvers refuse them."""

    def __init__(self, plan, fits=None):
        self.plan, self.rows = plan, {}
        self.fits = {**dict(plan.fits), **(fits or {})}
        self.r = refit.Refit(self.fits)  # finds the same lanes again

    def claim(self, kind, what, hyps, goal):
        """The same claim twice is one. Another one under a name that is taken gets a number: nothing that has to be proved is left out."""
        query, name, n = conj(*hyps, z.Not(goal)), str(what), 1
        while not z.eq(self.rows.setdefault((kind, name), query), query):
            n += 1
            name = f"{what} ({n})"

    def apart(self, f):
        """(atom -> 32 bits, lanes that are known, what may be taken for granted) with a fresh value for each atom of f"""
        value, memo, hyps = {}, {}, []

        def give(a):
            if a in value:
                return
            if isinstance(a, Var):
                v = z.BitVec(f"v{a.group}_{a.at}", 8 * WIDTH[a.kind])
                value[a] = z.ZeroExt(24, v) if a.kind == "u8" else z.SignExt(16, v)
                memo[Op("in", (), (a.group, a.at))] = z.ZeroExt(8, v) if a.kind == "u8" else v
                return
            v = value[a] = z.BitVec(f"x{len(value)}", 32)
            hyps.append(within(v, a.span))
            if isinstance(a, Clamp):
                memo[self.r.atom(a)] = extract(15, 0, v)
                return
            x = self.fits[a]  # its lane is what the lemmas about it say: the value without the extra part
            for b, _ in x.extra.terms:
                give(b)
            memo[x.core] = extract(15, 0, v - wide(x.extra, value.get))
        for a, _ in f.terms:
            give(a)
        return value, memo, hyps

    def range(self, f, value, hyps):
        """The sum does not wrap around in 32 bits and stays in its interval"""
        exact = wide(f, value.get, 48)
        require(-(1 << 31) <= f.span[0] and f.span[1] < 1 << 31, "a sum of more than 32 bits")
        self.claim("range", f, hyps, within(exact, f.span))
        self.claim("range", f"{f} in 32 bits", hyps, extract(31, 0, exact) == wide(f, value.get))

    def below(self, f, but=()):
        """The lemmas about everything inside of f"""
        for a, _ in f.terms:
            if a in but:
                continue
            if isinstance(a, Floor):
                self.floor(a)
            elif isinstance(a, Clamp):
                self.clamp(a, self.r.atom(a))

    def word(self, f, x):
        """The lane x holds f modulo 2^16"""
        value, memo, hyps = self.apart(f)
        self.range(f, value, hyps)
        self.claim("offset", f, hyps, lane(x, memo) == extract(15, 0, wide(f, value.get)))

    def floor(self, F):
        """core + extra = floor(E / d)"""
        f, x, d = F.form, self.fits[F], F.d
        self.below(f)
        value, memo, hyps = self.apart(f)
        self.range(f, value, hyps)
        total = wide(f, value.get)
        require(d & d - 1 == 0 or f.span[0] >= 0, "a division of something negative")
        if x.how in ("madd", "split"):
            whole = Form(0, tuple((a, k) for a, k in x.extra.terms))
            top = x.core.a[0]  # packs(dsra(sum, s))
            require(x.core.name == "packs" and top.name == "dsra", "another shape")
            rest = f.plus(whole, -d)
            exact = (d == 1 << top.k[0]) and not x.free
            more = x.extra.c * -d  # a constant that went along
            given = lane(top.a[0], memo)
            t, e = z.BitVecs("t e", 32)
            span = tuple(k + more for k in rest.span)
            if exact:
                self.claim("sum", F, hyps, given == wide(rest, value.get) + bv(more, 32))
            else:
                self.claim("sum", F, hyps, given >> bv(top.k[0], 32) == wide(rest, value.get) + bv(more, 32) >> bv(d.bit_length() - 1, 32))
            self.range(rest, value, hyps)
            s = bv(d.bit_length() - 1, 32)
            self.claim("base", F, [within(t, span), within(e, whole.plus(Form(x.extra.c)).span)], (e * bv(d, 32) + t) >> s == e + (t >> s))
            self.claim("pack", F, [within(t, span)], z.SignExt(16, saturated(t >> s)) == t >> s)
            return
        if x.how == "narrow":
            self.word(f, x.core.a[0])
            v = z.BitVec("v", 32)
            self.claim("sum", F, [within(v, f.span)], extract(15, 0, divided(v, d)) == lane(x.core, {x.core.a[0]: extract(15, 0, v)}))
            return
        # One input u, which may itself be a sum of 16 bits.
        core, chain = x.core, []
        while core.name not in ("mulhrs", "mulhi", "mulhu"):
            chain.append(core)
            core = core.a[0]
        info = dict((k[0], k[1:]) for k in x.free)
        o, l = info["offset"][0], info["shift"][0]
        if len(f.terms) == 1:
            z_form, k = Form(0, ((f.terms[0][0], 1),)), f.terms[0][1]
        else:
            k = math.gcd(*(k for _, k in f.terms))
            z_form = Form(0, tuple((a, q // k) for a, q in f.terms))
        first = inner = core.a[0]
        if l:
            inner = inner.a[0]
        if o:
            inner = inner.a[0]
        self.word(z_form, inner)
        lo, hi = z_form.span
        small = refit.I16[0] <= lo and hi <= refit.I16[1]
        v = z.BitVec("v", 8 if (lo, hi) == refit.U8 else 16 if small else 32)
        v32 = z.ZeroExt(24, v) if v.size() == 8 else z.SignExt(16, v) if small else v
        own = [] if (lo, hi) in (refit.U8, refit.I16) else [within(v, (lo, hi))]
        start = {inner: extract(15, 0, v32)}
        up = z.ZeroExt if core.name == "mulhu" else z.SignExt
        self.claim("offset", F, own, up(16, lane(first, dict(start))) == (v32 + bv(o, 32)) << bv(l, 32))
        p, q = x.extra.terms[0][1] // z_form.terms[0][1] if x.extra.terms else 0, x.extra.c
        # Modulo 2^16. The interval of the floor says which number it is.
        whole, m = 1 << (15 if core.name == "mulhrs" else 16), core.k[0]
        v2, less = z.BitVec("v", 48), k - p * d
        if whole % d == 0 and m << l == whole // d * less and not chain and self.steps_alike(f.c, o * less + (d // 2 if core.name == "mulhrs" else 0) + q * d, d, (lo * less, hi * less)):
            # The multiplier is not an approximation: the product is a = less * v, times a power of two. Then multiplying and shifting are apart:
            # what is multiplied are identities of two terms, and the lemma about the shifts has a fresh a.
            shifted = lambda a: a * bv(whole // d, 32) + bv(o * (m << l), 32)  # noqa: E731
            self.claim("base", f"{F}, whole parts", own, v32 * bv(k, 32) == v32 * bv(p * d, 32) + v32 * bv(less, 32))
            self.claim("base", f"{F}, its product", own, (v32 + bv(o, 32) << bv(l, 32)) * bv(m, 32) == shifted(v32 * bv(less, 32)))
            span = tuple(sorted((lo * less, hi * less)))
            require(-(1 << 31) <= span[0] and span[1] < 1 << 31, "a product of more than 32 bits")
            self.claim("range", f"{F}, its product", [within(v2, (lo, hi))], within(times(v2, less), span))
            a = z.BitVec("a", 32)
            high = rounded(shifted(a)) if core.name == "mulhrs" else extract(31, 16, shifted(a))
            self.claim("sum", F, [*own, within(a, span)], lane(x.core, {core: high}) + extract(15, 0, v32 * bv(p, 32)) + bv(q, 16) == extract(15, 0, divided(v32 * bv(p * d, 32) + a + bv(f.c, 32), d)))
        else:
            self.claim("sum", F, own, lane(x.core, dict(start)) + extract(15, 0, v32 * bv(p, 32)) + bv(q, 16) == extract(15, 0, divided(v32 * bv(k, 32) + bv(f.c, 32), d)))
        self.claim("range", f"{F} from one input", [within(v2, (lo, hi))], within(times(v2, k) + bv(f.c, 48), (-(1 << 31), (1 << 31) - 1)))

    @staticmethod
    def steps_alike(c, e, d, span):
        """floor((a + c) / d) = floor((a + e) / d) for all a between the two ends. If not, it may still be so for the multiples of a factor, and a lemma with a fresh a is false."""
        (lo, hi), (c, e) = sorted(span), sorted((c, e))
        return c == e or -(-(lo + c + 1) // d) > (hi + e) // d  # no multiple of d in what lies between a + c and a + e

    def clamp(self, a, x, kind=None):
        """The lane x is clamp(form). With `kind`, it is so after it was packed into an output of that kind."""
        f = a.form
        done = (lambda t: to_byte(t)) if kind == "u8" else (lambda t: t)
        v = z.BitVec("v", 32)
        size = 7 if kind == "u8" else 15
        inner = x
        while inner.name in ("max", "min"):
            inner = inner.a[0]
        lo, hi = f.span
        far = [] if refit.I16[0] <= lo and hi <= refit.I16[1] else self.far(f)  # `deep` has the lemmas about these
        self.below(f, far)
        if inner.name in ("adds", "subs") and not (refit.I16[0] <= lo and hi <= refit.I16[1]):
            value, memo, hyps = self.apart(f)
            self.range(f, value, hyps)
            self.claim("pack", a, hyps, done(lane(x, memo)) == extract(size, 0, clamped(wide(f, value.get), a.lo, a.hi)))
            return
        if refit.I16[0] <= lo and hi <= refit.I16[1]:
            self.word(f, inner)
            memo = {inner: extract(15, 0, v)}
        else:
            require(inner.name == "packs", "another shape")
            total = inner.a[0]
            if far:
                self.deep(f, total, far)
            else:
                value, memo, hyps = self.apart(f)
                self.range(f, value, hyps)
                self.claim("sum", a, hyps, lane(total, memo) == wide(f, value.get))
            memo = {total: v}
        self.claim("pack", f"{a} as {kind}", [within(v, f.span)], done(lane(x, memo)) == extract(size, 0, clamped(v, a.lo, a.hi)))

    @staticmethod
    def far(f):
        """The floors in a wide sum that are more than 16 bits, as `refit.wide` chooses them"""
        return [a for a, k in f.terms if isinstance(a, Floor) and abs(k) == 1 and not (refit.I16[0] <= a.span[0] and a.span[1] <= refit.I16[1])]

    def deep(self, f, total, far):
        """A sum of 32 bits with floors that were never packed"""
        value, memo, hyps = {}, {}, []
        for i, (a, k) in enumerate(f.terms):
            if a in far:
                inner = self.r.wide(a.form)
                self.below(a.form)
                v2, m2, h2 = self.apart(a.form)
                self.range(a.form, v2, h2)
                self.claim("sum", a, h2, lane(inner, m2) == wide(a.form, v2.get))
                v = value[a] = z.BitVec(f"d{i}", 32)
                hyps.append(within(v, a.form.span))
                memo[inner] = v
        others = Form(f.c, tuple((a, k) for a, k in f.terms if a not in value))
        v3, m3, h3 = self.apart(others)
        shifted = {a: divided(v, a.d) for a, v in value.items()}
        self.claim("sum", f, hyps + h3, lane(total, {**m3, **memo}) == wide(f, {**v3, **shifted}.get))
        w = {a: z.BitVec(f"w{i}", 32) for i, a in enumerate(value)}
        self.range(f, {**v3, **w}, h3 + [within(x, a.span) for a, x in w.items()])

    def output(self, i):
        ((g, _), f), x = self.plan.kernel.outputs[i], self.plan.lanes[i]
        kind = self.plan.kernel.targets[g].kind
        if len(f.terms) == 1 and f.terms[0][1] == 1 and not f.c and isinstance(f.terms[0][0], Clamp):
            self.clamp(f.terms[0][0], x, kind)
            return
        self.below(f)
        self.word(f, x)
        if kind == "u8":
            v = z.BitVec("v", 32)
            self.claim("pack", f"{f} as u8", [within(v, f.span)], to_byte(extract(15, 0, v)) == extract(7, 0, v))

    def queries(self, i=None):
        self.rows = {}
        for k in range(len(self.plan.lanes)) if i is None else [i]:
            self.output(k)
        return [(f"{kind}: {what}", q) for (kind, what), q in self.rows.items()]


# -- both solvers, with a clock --------------------------------------------------------------------------------------------------

_CLOCK = """
import json, time
import bitwuzla as bz
import z3 as z
budget = int(sys.argv[1])
out = []
for name, query in json.load(sys.stdin):
    a = time.process_time()  # seconds of work. On a crowded machine the clock on the wall counts the others too
    s = z.Solver()
    s.set(timeout=budget)
    s.from_string(query)
    third = str(s.check())
    b = time.process_time()
    o = bz.Options()
    o.set(bz.Option.TIME_LIMIT_PER, budget)
    p = bz.Parser(bz.TermManager(), o, "smt2")
    p.parse(query, True, False)
    first = str(p.bitwuzla().check_sat())
    out.append([name, first, third, time.process_time() - b, b - a])
json.dump(out, sys.stdout)
"""


def ask(queries, budget_ms=20000):
    """[(name, Bitwuzla's answer, Z3's answer, seconds of each)]"""
    texts = solver.as_text(queries)
    try:
        out, _ = solver.in_child(_CLOCK, json.dumps(texts).encode(), "solver", (str(budget_ms),), timeout=60 + 3 * len(texts) * budget_ms / 1000)
    except subprocess.TimeoutExpired as late:  # the solvers read a query without looking at their clock
        raise solver.Reject(f"no answers to {len(texts)} queries after {late.timeout:.0f} s") from late
    try:
        rows = json.loads(out)
    except ValueError as why:
        raise solver.Reject("the solver returned invalid JSON") from why
    require(isinstance(rows, list) and len(rows) == len(texts) and
            all(isinstance(r, list) and len(r) == 5 and r[0] == name and all(type(t) in (int, float) and 0 <= t < math.inf for t in r[3:])
                for r, (name, _) in zip(rows, texts)), "the answers are not those to the questions")
    return [tuple(r) for r in rows]


def failures(rows):
    return [r[:3] for r in rows if (r[1], r[2]) != ("unsat", "unsat")]


# -- the machine code --------------------------------------------------------------------------------------------------------------

class Order(I.RegionEnv):
    """Memory that also writes down in which order it was used"""

    def fork(self):
        o = Order(self.ctx, (), self.cursor, self.hyps, self.tag)
        o.regions, o.written, o.log = self.regions, dict(self.written), list(getattr(self, "log", ()))
        return o

    def load(self, st, addr, n, align, ip):
        found = self.place(addr, n)
        if found is None or found[0].name != "code":
            self.log = [*getattr(self, "log", ()), "load"]
        return super().load(st, addr, n, align, ip)

    def store(self, st, addr, n, value, align, ip):
        self.log = [*getattr(self, "log", ()), "store"]
        super().store(st, addr, n, value, align, ip)


class Walk(I.Obligations):
    """The three pieces of a kernel: to the head of the loop, once around, and out."""

    def __init__(self, c, code=None):
        self.c, self.k = c, c.plan.kernel
        made, labels = elf.assemble("kernel", c.text)
        self.bytes, self.head = code or made, labels[".Lround"]
        super().__init__(I.Program(self.bytes), "walk")
        self.shape = codegen.windows(self.k)
        self.pointers = [getattr(X, r.upper()) for r in codegen.POINTERS[:len(self.shape)]]
        self.counter = getattr(X, codegen.POINTERS[len(self.shape)].upper())
        self.sides = [*self.k.sources, *self.k.targets]

    def queries(self):
        prog = self.prog
        prog.require_cut([self.head])
        base = z.BitVec("code_base", 64)
        code = I.code_region(self.bytes, base)
        # In front of the loop: only constants are loaded.
        st = X.State.symbolic("init_", Order(self, [code]))
        first = st.fork()
        ends = list(self.explore(0, st, [self.head])) if self.head else [(self.head, st)]
        require([e for e, _ in ends] == [self.head], "the entry does not lead to the loop")
        st = ends[0][1]
        require(all(z.eq(a, b) for a, b in zip(st.gpr, first.gpr)), "a register changes in front of the loop")
        held = {i: v for i, v in enumerate(st.vec) if z.is_bv_value(v)}
        require("load" not in getattr(st.env, "log", ()), "data is read in front of the loop")

        # Once around. The counter is what is left: a multiple of 16, not 0.
        p = [z.BitVec(f"p{i}", 64) for i in range(len(self.shape))]
        n = z.BitVec("n", 64)
        regions = [code]
        for i, (s, (size, _)) in enumerate(zip(self.sides, self.shape)):
            regions.append(I.Region(f"m{i}", p[i], size, word=WIDTH[s.kind], writable=i >= len(self.k.sources), unset=(lambda d: True) if i >= len(self.k.sources) else None))
        st = X.State.symbolic("head_", Order(self, regions, hyps=[n & bv(15) == bv(0), n != bv(0)]))
        for r, v in zip(self.pointers, p):
            st.gpr[r] = v
        st.gpr[self.counter] = n
        for i, v in held.items():
            st.vec[i] = v
        st.dirty = True
        start = st.fork()
        seen = []
        for end, st in self.explore(self.head, st, [self.head]):
            self.path, given = "again" if end == self.head else "out", st.env.hyps + st.pc
            seen.append(self.path)
            log = "".join(x[0] for x in st.env.log)
            require(re.fullmatch("l*s+", log), "a load after a store")
            moved = [st.gpr[r] == v + bv(step) for r, v, (_, step) in zip(self.pointers, p, self.shape)]
            left = st.gpr[self.counter]
            same = [st.gpr[r] == start.gpr[r] for r in X.CALLEE_SAVED if r != X.RSP] + ([st.gpr[X.RSP] == start.gpr[X.RSP]] if end == self.head else [])
            self.emit("registers", given, conj(*moved, *same, left == n - bv(16)))
            if end == self.head:
                self.emit("counter", given, conj(left & bv(15) == bv(0), left != bv(0), z.ULT(left, n)))
                require(all(z.eq(st.vec[i], v) for i, v in held.items()), "a constant changes")
            else:
                self.emit("counter", given, left == bv(0))
                require(not st.dirty, "vzeroupper is missing")
            self.values(st, given)
        require(sorted(seen) == ["again", "out"], "not one loop")
        return super().queries()

    def values(self, st, given):
        """Every byte of the targets"""
        k, base = self.k, len(self.k.sources)
        for t in range(codegen.TURNS):
            memo = {}
            for g, s in enumerate(k.sources):
                for at in s.at:
                    v = st.env.initial(f"m{g}", (t * s.step + at) * WIDTH[s.kind], WIDTH[s.kind])
                    memo[Op("in", (), (g, at))] = z.ZeroExt(8, v) if s.kind == "u8" else v
            goals = []
            for ((g, at), _), x in zip(k.outputs, self.c.plan.lanes):
                w = WIDTH[k.targets[g].kind]
                got = st.env.read(f"m{base + g}", (t * k.targets[g].step + at) * w, w)
                want = lane(x, memo)
                goals.append(got == (to_byte(want) if w == 1 else want))
            self.emit(f"turn {t}", given, conj(*goals))


# -- the contract ----------------------------------------------------------------------------------------------------------------------

def term(reader, i, inputs, memo):
    """The value of a node of a contract, as LLVM defines its operation"""
    if i in memo:
        return memo[i]
    n = reader.nodes[i]
    op, w = n["op"], n["w"]
    if op == "const":
        r = bv(int(n["v"]), w)
    elif op == "load":
        r = reader._load(n["x"], lambda k: term(reader, k, inputs, memo), lambda key: need(False, "an earlier turn"))
        if r is None:
            r = inputs(reader.effects[n["x"]])
    elif op == "ite" and (reader.holds(n["a"][0]) is not None):
        r = term(reader, reader._chosen(n), inputs, memo)
    else:
        a = [term(reader, k, inputs, memo) for k in n["a"]]
        x, y = a[0], a[1] if len(a) > 1 else None
        signed = lambda f: f(x, y)  # noqa: E731
        r = {"add": lambda: x + y, "gep": lambda: x + y, "sub": lambda: x - y, "mul": lambda: x * y, "or": lambda: x | y, "and": lambda: x & y, "xor": lambda: x ^ y,
             "not": lambda: ~x, "shl": lambda: x << y, "lshr": lambda: z.LShR(x, y), "ashr": lambda: x >> y, "udiv": lambda: z.UDiv(x, y), "sdiv": lambda: x / y,
             "trunc": lambda: extract(w - 1, 0, x), "zext": lambda: z.ZeroExt(w - x.size(), x), "sext": lambda: z.SignExt(w - x.size(), x),
             "smax": lambda: z.If(x > y, x, y), "smin": lambda: z.If(x < y, x, y), "umax": lambda: z.If(z.UGT(x, y), x, y), "umin": lambda: z.If(z.ULT(x, y), x, y),
             "ite": lambda: z.If(x if z.is_bool(x) else x == bv(1, 1), y, a[2]),
             "eq": lambda: x == y, "ne": lambda: x != y, "slt": lambda: x < y, "sle": lambda: x <= y, "sgt": lambda: x > y, "sge": lambda: x >= y,
             "ult": lambda: z.ULT(x, y), "ule": lambda: z.ULE(x, y), "ugt": lambda: z.UGT(x, y), "uge": lambda: z.UGE(x, y),
             "sadd_sat": lambda: signed(lambda p, q: _sat(z.SignExt(w, p) + z.SignExt(w, q), w)), "ssub_sat": lambda: signed(lambda p, q: _sat(z.SignExt(w, p) - z.SignExt(w, q), w)),
             "uadd_sat": lambda: z.If(z.ULT(x + y, x), bv(-1, w), x + y), "usub_sat": lambda: z.If(z.ULT(x, y), bv(0, w), x - y)}[op]()
    memo[i] = r
    return r


def _sat(x, w):
    lo, hi = -(1 << w - 1), (1 << w - 1) - 1
    return extract(w - 1, 0, clamped(x, lo, hi))


def exact(f, values, bits=48):
    """A form over exact numbers, which `bits` bits are enough for"""
    def atom(a):
        if isinstance(a, Var):
            v = values[a]
            return (z.ZeroExt if a.kind == "u8" else z.SignExt)(bits - v.size(), v)
        x = exact(a.form, values, bits)
        return divided(x, a.d) if isinstance(a, Floor) else clamped(x, a.lo, a.hi)
    out = bv(f.c, bits)
    for a, k in f.terms:
        out = out + bv(k, bits) * atom(a)
    return out


def agree(contract, known=None):
    """(kernel, queries): every output of the contract is the formula that was read out of it"""
    r = refit.Reader(contract, known)
    kernel, stored = r.kernel()[0], r.stored
    values, memo, out = {}, {}, []

    def inputs(e):
        place = r.placed(e)
        if e["bytes"] == 2:
            return values.setdefault(Var(*place[0], "i16"), z.BitVec("i%d_%d" % place[0], 16))
        return from_bytes([values.setdefault(Var(*p, "u8"), z.BitVec("i%d_%d" % p, 8)) for p in place])
    for (key, f) in kernel.outputs:
        node, j, size = stored[key]
        got = term(r, node, inputs, memo)
        got = extract(8 * j + 8 * size - 1, 8 * j, got)
        for v in f.vars:
            values.setdefault(v, z.BitVec(f"i{v.group}_{v.at}", 8 * WIDTH[v.kind]))
        out.append((f"contract {key[0]}.{key[1]}", got != extract(8 * size - 1, 0, exact(f, values))))
    return kernel, out


# -- wrong versions ----------------------------------------------------------------------------------------------------------------------

def changed(x, old, new):
    """The Op with one Op in it replaced"""
    return new if x == old else dataclasses.replace(x, a=tuple(changed(y, old, new) for y in x.a))


def spoiled(plan, limit=100):
    """(what, floor, wrong fit): every constant of every fit, off by one. Those that are still right on all inputs, because the
    constant had some room, are taken to the edge of their interval and one beyond."""
    out, r = [], refit.Refit(dict(plan.fits))
    for F, x in plan.fits:
        ops, stack = [], [x.core]
        skip = {r.fits[a].core if isinstance(a, Floor) else r.atom(a) for a, _ in F.form.terms}  # these have lemmas of their own
        while stack:
            y = stack.pop()
            if y not in ops and y not in skip and y.name != "in":
                ops.append(y)
                stack += y.a
        beyond = {k[1] - 1 for k in x.free if k[0] in ("multiplier", "rounding")} | {k[3] + 1 for k in x.free if k[0] in ("multiplier", "rounding")}
        for y in ops:
            for i, k in enumerate(y.k):
                steps = [e for e in beyond if y.name in ("mulhrs", "mulhi", "mulhu")] if x.free and y.name in ("mulhrs", "mulhi", "mulhu") else [k - 1, k + 1]
                for e in steps:
                    if y.name in ("sll", "sra", "srl", "dsll", "dsra") and not 0 < e < 16 or y.name.startswith("mulh") and not -32768 <= e <= (65535 if y.name == "mulhu" else 32767):
                        continue
                    wrong = dataclasses.replace(y, k=(*y.k[:i], e, *y.k[i + 1:]))
                    out.append((f"{y.name} {k} -> {e} in {F}", F, dataclasses.replace(x, core=changed(x.core, y, wrong))))
    return out[:limit]


def really_wrong(F, x):
    """An input at which this fit is not the floor, or None"""
    f = Form(0, ((F, 1),))
    try:
        refit.compare(f.plus(x.extra, -1), x.core, "word")
    except refit.No as why:
        return str(why)
    return None


# -- instructions ----------------------------------------------------------------------------------------------------------------------

def instructions(codes):
    out = {}
    for c in codes:
        code, _ = elf.assemble("kernel", c.text)
        for ip in I.Program(code).reachable:
            i = iced.Decoder(64, code[ip:ip + 15], ip=ip).decode()
            out.setdefault(code[ip:ip + i.len])
    return list(out)


def against_cpu(codes, trials=60):
    mc = binary_check.private("pare_x86_core.model_check")
    mc.X = X
    return mc.check_instructions(instructions(codes), trials)


# The instructions of the kernels on the registers that the template for x86-model has. In the kernels, most take a constant or data from memory;
# what they do with it is the same, and the reading itself was compared with this processor only.
FORMAL = """vpmulhrsw ymm1, ymm2, ymm3 | vpmulhw ymm1, ymm2, ymm3 | vpmulhuw ymm1, ymm2, ymm3 | vpmullw ymm1, ymm2, ymm3 | vpmaddwd ymm1, ymm2, ymm3
vpaddw ymm1, ymm2, ymm3 | vpsubw ymm1, ymm2, ymm3 | vpaddsw ymm1, ymm2, ymm3 | vpsubsw ymm1, ymm2, ymm3 | vpaddd ymm1, ymm2, ymm3 | vpsubd ymm1, ymm2, ymm3
vpsllw ymm1, ymm2, 3 | vpsraw ymm1, ymm2, 6 | vpsrlw ymm1, ymm2, 8 | vpslld ymm1, ymm2, 14 | vpsrad ymm1, ymm2, 20 | vpmaxsw ymm1, ymm2, ymm3 | vpminsw ymm1, ymm2, ymm3
vpunpcklwd ymm1, ymm2, ymm3 | vpunpckhwd ymm1, ymm2, ymm3 | vpackssdw ymm1, ymm2, ymm3 | vpackuswb ymm1, ymm2, ymm3 | vpackuswb xmm1, xmm2, xmm3
vpshufb ymm1, ymm2, ymm3 | vpor ymm1, ymm2, ymm3 | vpmovzxbw ymm1, xmm2 | vinserti128 ymm1, ymm2, xmm3, 1 | vextracti128 xmm1, ymm2, 1
add rcx, 48 | sub rcx, 16; setne al"""
MEMORY_OR_CONTROL = {"ret", "nop", "vmovdqu", "vmovdqa", "vzeroupper", "jne"}  # compared with the processor only


def model_cases():
    from pare_x86_audit import isa_x86model_check as formal
    return [formal.Case(t.strip(), formal.SINGLE, [p.strip() for p in t.split(";")], [], []) for t in FORMAL.replace("\n", "|").split("|")]


def uncovered(codes):
    """Instructions of the kernels that no case for x86-model covers"""
    known = {part.split()[0] for t in FORMAL.replace("\n", "|").split("|") for part in t.split(";")}
    show = iced.Formatter(iced.FormatterSyntax.INTEL)
    used = {show.format(iced.Decoder(64, b, ip=0).decode()).split()[0] for b in instructions(codes) if b != bytes.fromhex("6690")}  # a nop, though it is spelled `xchg ax, ax`
    return sorted(used - known - MEMORY_OR_CONTROL)


def against_model(part=(0, 1), count=2, seed=0, timeout=280):
    """({case: None or the complaint}, {case: was a wrong claim refused}). The claims are what this processor does. AnTT decodes the
    bytes, runs them in x86-model and accepts the result by `refl` or not. `antt-core` checks again."""
    from pare_x86_audit import isa_x86model_check as formal
    from pare_x86_core import model_check
    from pare_x86_core.antt_runner import run_antt_project
    cases, machine, good, bad = model_cases()[part[0]::part[1]], model_check.Machine(), {}, {}
    try:
        for i, c in enumerate(cases):
            rng, claims = random.Random(f"{seed}:{c.spec}"), []
            for _ in range(count):
                state = {**model_check._random_state(rng), "rsp": machine.data + 2048}
                claims.append((state, formal.trace(machine, c, state)))
            good[f"Case{i}"] = formal.module(c, claims)
            state, after = claims[0]
            r = "rcx" if "gpr rcx" in good[f"Case{i}"] else f"ymm{re.search(r't.vec .(\d+) # 5', good[f'Case{i}'])[1]}"
            bad[f"Case{i}"] = formal.module(c, [(state, after[:-1] + [{**after[-1], r: after[-1][r] ^ 1}])])
    finally:
        machine.close()
    ok = run_antt_project("ParePixelForms", good, verify_core=True, jobs=1, timeout=timeout)
    control = run_antt_project("ParePixelControl", bad, verify_core=False, jobs=1, timeout=timeout)
    return ({c.spec: ok.errors.get(f"Case{i}") if ok.errors else (None if ok.passed else "not checked: " + ok.antt_output[-600:]) for i, c in enumerate(cases)},
            {c.spec: "agrees0" in control.errors.get(f"Case{i}", "") for i, c in enumerate(cases)})


# -- the plugin's check in front of the call -----------------------------------------------------------------------------------------------

def apart_claims():
    """`apart` of the plugin: if (c - a) mod 2^64 >= size of a and (a - c) mod 2^64 >= size of c, then no byte is in both."""
    a, c, sa, sc, i, j = z.BitVecs("a c sa sc i j", 64)
    given = [z.UGE(c - a, sa), z.UGE(a - c, sc), z.ULT(i, sa), z.ULT(j, sc)]
    t, n = z.BitVecs("turns n", 64)
    return [("apart", conj(*given, a + i == c + j)),
            ("turns", conj(n == (t - bv(1)) & bv(-16), z.UGT(t, bv(16)), z.Not(conj(n & bv(15) == bv(0), n != bv(0), z.ULT(n, t)))))]


# -- all of it -------------------------------------------------------------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent
_FILES = b"".join(hashlib.sha256(f.read_bytes()).digest() for f in  # read when this starts, not when somebody has changed them since
                  (_HERE / "refit.py", _HERE / "codegen.py", _HERE / "proofs.py", *sorted((ROOT / "tools/pare_x86_core").glob("*.py")), ROOT / "tools/pare_x86_audit/binary_check.py"))


_PLAIN = (type(None), type(...), bool, int, float, complex, str, bytes)


def _made_of(x, above=()):
    """What a rule is made of, as text that is the same in every process: its code, what it was given when it was made, its defaults. Never an address."""
    if isinstance(x, _PLAIN):
        return repr(x)
    if id(x) in above:
        return f"above {len(above) - above.index(id(x))}"
    more = lambda y: _made_of(y, (*above, id(x)))  # noqa: E731
    if isinstance(x, types.CodeType):
        return more((x.co_name, x.co_code, x.co_exceptiontable, x.co_flags, x.co_argcount, x.co_kwonlyargcount, x.co_names, x.co_varnames, x.co_freevars, x.co_cellvars, x.co_consts))
    if isinstance(x, types.FunctionType):
        return f"function {x.__module__} {x.__qualname__} " + more((x.__code__, tuple(c.cell_contents for c in x.__closure__ or ()), x.__defaults__, x.__kwdefaults__))
    if isinstance(x, functools.partial):
        return "partial " + more((x.func, x.args, x.keywords))
    if isinstance(x, (tuple, list)):
        return f"{type(x).__name__}({', '.join(map(more, x))})"
    if isinstance(x, (set, frozenset)):
        return f"set({', '.join(sorted(map(more, x)))})"
    if isinstance(x, dict):
        return f"dict({', '.join(sorted(more(k) + ': ' + more(v) for k, v in x.items()))})"
    if isinstance(x, types.ModuleType):
        return f"module {x.__name__}"
    if isinstance(x, (type, types.BuiltinFunctionType)):
        return f"{type(x).__name__} {x.__module__} {x.__qualname__}"
    if isinstance(x, types.MethodType):
        return "method " + more((x.__func__, x.__self__))
    if z.is_expr(x):
        return f"term {x.sexpr()}"
    if hasattr(x, "__dict__"):
        return f"object {type(x).__module__} {type(x).__qualname__} " + more(vars(x))
    raise TypeError(f"a rule that is made of a {type(x).__name__}")


def rules_digest():
    """What all instructions mean, right now: each rule in `X._EXEC` with what it was made from, and the functions of `x86sem` that they call. The files alone do not say it,
    because anybody may put another rule there while the program runs. The decoder says which rule an instruction gets, so its version is in it too."""
    rules = sorted(f"{X.MNEMONIC.get(m, m)} {_made_of(f)}" for m, f in X._EXEC.items())
    helpers = sorted(f"{name} {_made_of(f)}" for name, f in vars(X).items() if isinstance(f, types.FunctionType))
    return hashlib.sha256("\n".join([f"iced_x86 {importlib.metadata.version('iced-x86')}", *rules, *helpers]).encode()).hexdigest()


@functools.lru_cache(None)
def _assembler():
    """The kernels are proved as the bytes that this program makes of their text"""
    return subprocess.run(["as", "--version"], capture_output=True, text=True, check=True).stdout.split("\n")[0]


def key(text):
    """What a proof depends on"""
    return hashlib.sha256(_FILES + f"{rules_digest()}\n{_assembler()}\n{text}".encode()).hexdigest()


def prove(plan, code=None):
    """{"proved", "why", "outputs": seconds of both solvers for the lemmas of each output, "walk": seconds, "queries"}"""
    code = code or codegen.generate(plan)
    require(code.plan == plan, "the code of another plan")  # its machine code would be compared with other lanes than the lemmas are about
    lemmas = Lemmas(plan)
    asked, per = [], []
    for i in range(len(plan.lanes)):
        q = lemmas.queries(i)
        require(q, f"output {i} has no lemmas")
        per.append(len(q))
        asked += [(f"{i} {name}", x) for name, x in q]
    walk = Walk(code).queries()
    require(per and walk, "there is nothing to prove")
    rows = ask(asked + walk)
    out, at = [], 0
    for n in per:
        part = rows[at:at + n]
        out.append({"lemmas": n, "bitwuzla": round(sum(r[3] for r in part), 4), "z3": round(sum(r[4] for r in part), 4)})
        at += n
    part = rows[at:]
    bad = failures(rows)
    return {"proved": not bad, "why": bad[:5], "outputs": out, "queries": len(rows),
            "walk": {"queries": len(part), "bitwuzla": round(sum(r[3] for r in part), 4), "z3": round(sum(r[4] for r in part), 4)}}


def inside(x, skip=()):
    """The Ops that x is made of"""
    out, stack = [], [x]
    while stack:
        y = stack.pop()
        if y not in out and y not in skip:
            out.append(y)
            stack += y.a
    return out


def spoiled_lanes(plan):
    """(what, output, wrong lane): the constants of the lanes outside of the fits, off by one"""
    cores = {x.core for _, x in plan.fits}
    for i, x in enumerate(plan.lanes):
        for y in inside(x, cores):
            for j, k in enumerate(y.k if y.name != "in" else ()):
                for e in (k - 1, k + 1):
                    if y.name in ("sll", "sra", "srl", "dsll", "dsra") and e < 1 or not y.name[0] == "d" and not -32768 <= e <= 32767:
                        continue
                    yield f"{y.name} {k} -> {e} in output {i}", i, changed(x, y, dataclasses.replace(y, k=(*y.k[:j], e, *y.k[j + 1:])))


def direct(f, x, kind="i16"):
    """The whole claim in one query, from the inputs to the output, without lemmas"""
    values = {v: z.BitVec(f"i{v.group}_{v.at}", 8 * WIDTH[v.kind]) for v in f.vars}
    memo = {Op("in", (), (v.group, v.at)): z.ZeroExt(8, t) if v.kind == "u8" else t for v, t in values.items()}
    got = lane(x, memo)
    return (to_byte(got) if kind == "u8" else got) != extract(8 * WIDTH[kind] - 1, 0, exact(f, values))


def refuse(plan, limit=100):
    """Wrong versions of the plan. How many are wrong on some input, how many of these both solvers refuse with `sat`, and the rest.
    `whole`: how many are so different that the lemmas cannot be stated for them. The solvers get the claim in one piece then."""
    asked, names, whole = [], [], 0

    def one(what, lemmas, run, claim):
        nonlocal whole
        names.append(what)
        try:
            run(lemmas)
        except solver.Reject:
            whole += 1
            asked.append((f"{len(names) - 1} direct", claim()))
            return
        asked.extend((f"{len(names) - 1} {k}: {w}", q) for (k, w), q in lemmas.rows.items())
    for what, F, x in spoiled(plan, limit):
        if really_wrong(F, x):
            one(what, Lemmas(plan, {F: x}), lambda l: l.floor(F), lambda: direct(Form(0, ((F, 1),)).plus(x.extra, -1), x.core))  # noqa: B023,E741
    for what, i, x in list(spoiled_lanes(plan))[:limit]:
        ((g, _), f) = plan.kernel.outputs[i]
        kind = plan.kernel.targets[g].kind
        try:
            refit.compare(f, x, kind)
        except refit.No:
            one(what, Lemmas(dataclasses.replace(plan, lanes=(*plan.lanes[:i], x, *plan.lanes[i + 1:]))), lambda l: l.output(i), lambda: direct(f, x, kind))  # noqa: B023,E741
    rows = ask(asked) if asked else []
    refused = {int(r[0].split()[0]) for r in rows if (r[1], r[2]) == ("sat", "sat")}
    split = [r for r in rows if r[1] != r[2]]
    return {"wrong": len(names), "refused": len(refused), "whole": whole, "missed": [n for i, n in enumerate(names) if i not in refused], "disagree": split[:3]}


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("kernels", nargs="*")
    a.add_argument("--model", action="store_true")
    p, a = a, a.parse_args(argv)
    if not a.kernels and not a.model:
        p.error("a formula, or --model")
    good, codes = True, []
    for text in a.kernels:
        plan = refit.refit(refit.parse_kernel(text))
        codes.append(codegen.generate(plan))
        r, w = prove(plan, codes[-1]), refuse(plan)
        good &= r["proved"] and not w["missed"]
        print(json.dumps({"kernel": text, **r, "wrong versions": w}, indent=1))
    if codes:
        cpu = against_cpu(codes)
        good &= not cpu["mismatches"]
        print("this processor:", cpu)
    if a.model:
        began = time.time()
        agreed, refused = against_model()
        good &= all(v is None for v in agreed.values()) and all(refused.values())
        print(f"x86-model agrees on {sum(v is None for v in agreed.values())} of {len(agreed)} cases and refuses {sum(refused.values())} wrong claims, {time.time() - began:.0f} s")
        for k, v in agreed.items():
            if v or not refused[k]:
                print(f"  {k}: {v or 'a wrong claim was not refused'}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
