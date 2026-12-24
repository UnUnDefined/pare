"""Proofs behind the operations of llvm-plugin/evis/evis_vec_bitops.cpp. Bitwuzla and Z3 both have to agree to everything.

  theorem   D0. x / d and x % d by a constant are the formula with a multiplier and shifts, for all x. One theorem for each width and each divisor.
            `theorem`
  sample    D1. The machine code that the plugin and LLVM make of one operation on a vector does in every lane what the operation means, for
            all inputs. `sample`
  operator  D2. What D0 takes for a division is the operator bvudiv (bvsdiv, ..) of the solvers. `operator`, for the divisors that are asked for

Blocks of a loop are proved in `proofs.block`, where the nodes have the meaning that `bitops_isa.compute` gives them. For a division that is the
formula of D0, and `proved` hands it out only after its theorem.

THE MULTIPLIER IS NOT TRUSTED. `magic` guesses the numbers that LLVM's generator finds. If either of the two is wrong, or they differ, a proof
fails and the loop stays as it was. No divisor is mentioned in this file.

D0, 8 BITS AND POWERS OF TWO: both solvers are asked for an x with another result than bvudiv (bvurem, bvsdiv, bvsrem), and there is none.

D0, 16 AND 32 BITS: that question takes seconds with 16 bits and has no answer with 32. They answer smaller ones, and `whole` puts these together. A division is what Euclid says: for each x
there is one q <= (2^W - 1) / d and one r < d with x = q * d + r. (That is how SMT-LIB defines bvudiv as well, and D2 asks the solvers about it.) Let
m be the whole multiplier, K = W + the shift, e = m * d - 2^K, all numbers wide enough for what comes. Then

  ring    x * m = (q * d + r) * m = q * 2^K + low, with low = q * e + r * m
  low     low < 2^K for all these q and r. This is where a wrong multiplier fails
  width   the product of 2 W bits that the processor makes is x * m, or x * (m - 2^W) where m has a bit more than W
  whole   the shifts and sums of the machine code make q of any product for which all of this holds. Products are free symbols here

With an even d the code may shift x first; `first` says that this divides q * d + r by that power of two. With a sign, a = |x| = q * |d| + r stands for x, the lines
with `signs` say that x * m is a * |m| or its negative, and for a negative one 0 < low <= 2^K, so that rounding down gives -q - 1, to which the code adds 1.
The rest is x - q * d = r, with the sign of x (`rest`), whatever the sign of d is.
"""
import functools
import hashlib
import re
import tempfile
from pathlib import Path

import z3 as z
from pare_opt_x86_ext import bitops_isa, kernels, machine, proofs, turns
from pare_opt_x86_ext.machine import I, X, Z3
from pare_x86_core import solver
from pare_x86_core.solver import Reject, bv, conj, extract, require

HERE = (*proofs.HERE, Path(__file__), Path(proofs.__file__), Path(bitops_isa.__file__))
BUDGET_MS = 40000
WIDTHS = (8, 16, 32, 64)


# -- the multiplier: a guess ----------------------------------------------------------------------------------------------------------

def magic(w, d, zeros=0):
    """(multiplier, shift of x, shift K of the product) for x / d without a sign, x with that many zeros on top. Granlund and Montgomery, with the
    least K >= w; an even d is made odd first if the multiplier would need another bit."""
    many = 1 << w - zeros
    last = many - 1 - (many - d) % d  # the largest x with the largest rest
    k = next(k for k in range(w, 2 * w + 1) if 1 << k > last * (d - (1 << k) % d))
    m = -(-(1 << k) // d)
    if m >> w and d % 2 == 0 and not zeros:
        pre = (d & -d).bit_length() - 1
        m, _, k = magic(w, d >> pre, pre)
        return m, pre, k
    return m, 0, k


def signed_magic(w, d):
    """(multiplier without a sign, K) for x / d with a sign"""
    size, many = abs(d), (1 << w - 1) + (d < 0)
    last = many - 1 - many % size
    k = next(k for k in range(w, 2 * w + 1) if 1 << k > last * (size - (1 << k) % size))
    return -(-(1 << k) // size), k


# -- the formulas: what the machine code calculates -------------------------------------------------------------------------------------

def _high(p):
    w = p.size() // 2
    return extract(2 * w - 1, w, p)


def _finish(w, d, signed, high, x):
    """From the upper half of the product to the quotient"""
    n = lambda k: bv(k, w)  # noqa: E731
    if not signed:
        m, _, k = magic(w, d)
        return z.LShR(z.LShR(x - high, n(1)) + high, n(k - w - 1)) if m >> w else z.LShR(high, n(k - w))
    m, k = signed_magic(w, d)
    if m >> w - 1:  # it does not fit into w bits with a sign: 2^w times x is missing
        high = high + x if d > 0 else high - x
    q = high >> n(k - w)
    return q + z.LShR(q, n(w - 1))


def _factor(w, d, signed):
    """The multiplier as the instruction gets it, w bits"""
    if signed:
        m = signed_magic(w, d)[0]
        return (m if d > 0 else -m) & (1 << w) - 1
    return magic(w, d)[0] & (1 << w) - 1


def _power(d):
    return abs(d) & abs(d) - 1 == 0


def _quotient(w, d, signed, x):
    n = lambda k: bv(k, w)  # noqa: E731
    if d == 1:
        return x
    if _power(d):
        k = abs(d).bit_length() - 1
        if not signed:
            return z.LShR(x, n(k))
        q = (x + z.LShR(x >> n(w - 1), n(w - k))) >> n(k)
        return -q if d < 0 else q
    wide = functools.partial(z.SignExt if signed else z.ZeroExt, w)
    if w == 8:  # in a lane of 16 bits, where the next number above 2^16 / |d| is good enough
        high = _high(z.Concat(bv(0, 16), wide(x)) * bv(-(-(1 << 16) // abs(d)), 32) if not signed else z.SignExt(24, x) * bv(-(-(1 << 16) // abs(d)), 32))
        q = extract(7, 0, high + z.ZeroExt(15, extract(7, 7, x))) if signed else extract(7, 0, high)
        return -q if d < 0 else q
    x = x if signed else z.LShR(x, n(magic(w, d)[1]))
    return _finish(w, d, signed, _high(wide(x) * wide(bv(_factor(w, d, signed), w))), x)


def formula(op, w, d):
    """x -> what the machine code makes of it. For `srem` the sign of d does not matter, and the code leaves it out."""
    signed, rest = op[0] == "s", op.endswith("rem")
    if not rest:
        return lambda x: _quotient(w, d, signed, x)
    d = abs(d)
    if _power(d) and signed and d > 1:
        k = d.bit_length() - 1
        return lambda x: x - ((x + z.LShR(x >> bv(w - 1, w), bv(w - k, w))) & bv(-d, w))
    if _power(d):
        return lambda x: x & bv(d - 1, w)
    return lambda x: _quotient(w, d, signed, x) * bv(-d, w) + x  # LLVM writes it like that, and two ways to multiply are a hard question


# -- D0 -------------------------------------------------------------------------------------------------------------------------------

def plain(op, x, d):
    """The operator of the solvers"""
    d = bv(d, x.size())
    return {"udiv": z.UDiv, "urem": z.URem, "sdiv": lambda a, b: a / b, "srem": z.SRem}[op](x, d)


def ring(wide, d, m, k, e):
    """For all numbers of so many bits, not only for those that have zeros above them: said like that it is easy"""
    q, r = z.BitVecs("q r", wide)
    n = lambda v: bv(v, wide)  # noqa: E731
    return (q * n(d) + r) * n(m) != (q << n(k)) + (q * n(e) + r * n(m))


def euclid(q, r, d, last):
    """q and r of a number up to `last`: the largest q comes with some r only"""
    w, most = q.size(), last // d
    return conj(z.ULT(r, bv(d, w)), solver.disj(z.ULT(q, bv(most, w)), conj(q == bv(most, w), z.ULE(r, bv(last % d, w)))))


def unsigned_queries(w, d, multiplier=None):
    """The lemmas for 16 and 32 bits. `multiplier`: another one than that of `magic`, for the tests"""
    (m, pre, k), wide = magic(w, d), 2 * w + 4
    m = m if multiplier is None else multiplier
    odd, last, e, much = d >> pre, (1 << w) - 1 >> pre, m * (d >> pre) - (1 << k), m >> w
    # All of these are whole numbers, and none of the sums below is cut off:
    require(e >= 0 and much < 2 and last // odd * e + (odd - 1) * m < 1 << wide and (last // odd + 1 << k) < 1 << wide and pre < w, "a multiplier that is far off")
    y, q, r = z.BitVecs("y q r", w)
    up, n = lambda v: z.ZeroExt(wide - v.size(), v), lambda v: bv(v, wide)
    if pre:  # x = q * d + r is q * odd + (r shifted) after the shift
        yield "first", conj(euclid(q, r, d, (1 << w) - 1), z.LShR(q * bv(d, w) + r, bv(pre, w)) != q * bv(odd, w) + z.LShR(r, bv(pre, w)))
        yield "first, rest", conj(euclid(q, r, d, (1 << w) - 1), z.Not(euclid(q, z.LShR(r, bv(pre, w)), odd, last)))
    low = up(q) * n(e) + up(r) * n(m)
    yield "ring", ring(wide, odd, m, k, e)
    yield "low", conj(euclid(q, r, odd, last), z.Not(z.ULT(low, n(1 << k))))
    factor = m & (1 << w) - 1
    product = z.ZeroExt(w, y) * bv(factor, 2 * w)
    yield "width", up(product) != up(y) * n(factor)
    if much:
        yield "width, one bit more", up(y) * n(m) != up(y) * n(factor) + (up(y) << n(w))
        yield "width, no more than x", z.UGT(_high(product), y)
    p, whole, low = z.BitVec("p", 2 * w), z.BitVec("whole", wide), z.BitVec("low", wide)
    given = [whole == up(p) + (up(y) << n(w)) if much else whole == up(p), whole == (up(q) << n(k)) + low, z.ULT(low, n(1 << k)), z.ULE(q, bv(last // odd, w))]
    yield "whole", conj(*given, *([z.ULE(_high(p), y)] if much else []), _finish(w, d, False, _high(p), y) != q)
    yield "rest", q * bv(d, w) + r + q * bv(-d, w) != r


def signed_queries(w, d, multiplier=None):
    """The same with a sign. Here 2 W bits are enough for everything."""
    (m, k), wide, size = signed_magic(w, d), 2 * w, abs(d)
    m = m if multiplier is None else multiplier
    least, e = 1 << w - 1, m * size - (1 << k)
    require(e >= 0 and m < 1 << w and least // size * e + (size - 1) * m < 1 << wide and (least // size + 1 << k) < 1 << wide, "a multiplier that is far off")
    x, q, r, v = *z.BitVecs("x q r", w), z.BitVec("v", wide)
    up, n, signs = lambda v: z.ZeroExt(wide - v.size(), v), lambda v: bv(v, wide), lambda v: z.SignExt(wide - v.size(), v)
    negative = x < bv(0, w)
    a, minus = z.If(negative, -x, x), negative if d > 0 else z.Not(negative)  # is the product below zero, or zero?
    turned = lambda v: z.If(minus, -v, v)  # noqa: E731
    low = up(q) * n(e) + up(r) * n(m)
    yield "size", conj(z.Not(z.ULE(a, bv(least, w))))
    yield "size, positive", conj(z.Not(negative), z.Not(z.ULE(a, bv(least - 1, w))))
    yield "ring", ring(wide, size, m, k, e)
    up_to, down_to = (least - 1, least) if d > 0 else (least, least - 1)  # the largest |x| with a product above and below zero
    yield "low, above zero", conj(euclid(q, r, size, up_to), z.Not(z.ULT(low, n(1 << k))))
    yield "low, below zero", conj(euclid(q, r, size, down_to), (q | r) != bv(0, w), z.Not(conj(low != n(0), z.ULE(low, n(1 << k)))))
    yield "bound", conj(z.ULE(q, bv(least, w)), z.Not(z.ULT(up(q) * n(m), n(1 << wide - 1))))
    factor = (m if d > 0 else -m) & (1 << w) - 1
    more = 0 if not m >> w - 1 else 1 if d > 0 else -1  # what the instruction leaves out: so many times x * 2^w
    missing = lambda p, v: p if not more else p + (v << n(w)) if more > 0 else p - (v << n(w))  # noqa: E731
    yield "width", missing(v * signs(bv(factor, w)), v) != v * n((m if d > 0 else -m) % (1 << wide))
    yield "signs", signs(x) != z.If(negative, -up(a), up(a))
    yield "signs of products", z.Or(-v * n(m) != -(v * n(m)), v * n(-m % (1 << wide)) != -(v * n(m)))
    p, whole, low = z.BitVecs("p whole low", wide)
    yield "whole", conj(missing(p, signs(x)) == turned(whole), whole == (up(q) << n(k)) + low, z.ULE(q, bv(least // size, w)), z.ULT(whole, n(1 << wide - 1)),
                        z.If(x == bv(0, w), conj(q == bv(0, w), low == n(0)), z.If(minus, conj(low != n(0), z.ULE(low, n(1 << k))), z.ULT(low, n(1 << k)))), _finish(w, d, True, _high(p), x) != turned(q))
    if d > 0:  # `formula` takes the rest by |d|
        by = bv(size, w)
        yield "rest", solver.disj(q * by + r + q * -by != r, -(q * by + r) + -q * -by != -r)
        yield "rest, sign", x != z.If(negative, -a, a)


def theorem_queries(op, w, d):
    x, signed = z.BitVec("x", w), op[0] == "s"
    if w == 8 or _power(d):
        yield "all x", formula(op, w, d)(x) != plain(op, x, d)
        return
    if op == "srem":  # by |d|, see `formula`
        d = abs(d)
    yield from (signed_queries if signed else unsigned_queries)(w, d)


def known(op, w, d):
    """Every way in here asks this first."""
    require(op in bitops_isa.DIVISIONS and w in (8, 16, 32), f"no division: {op} of {w} bits")
    require(-(1 << w - 1) <= d < 1 << w - 1 if op[0] == "s" else 0 < d < 1 << w, f"no divisor of {w} bits: {d}")
    require(d != 0 and (op[0] == "u" or d != -1), f"a division by {d} is not one for every number")


def theorem(op, w, d):
    known(op, w, d)
    return proofs.remembered(f"{op} {w} by {d}", [op, w, d], lambda: solver.conclude(op, lambda: list(theorem_queries(op, w, d)), {}, budget_ms=BUDGET_MS), HERE)


@functools.lru_cache(None)
def proved(op, w, d):
    """x -> x / d or x % d as the formula of the machine code, if both solvers have proved that it is that"""
    said = theorem(op, w, d)
    require(said["proved"], f"{op} of {w} bits by {d} is not proved: {said['why']}")
    return formula(op, w, d)


# -- D2 -------------------------------------------------------------------------------------------------------------------------------

def operator_queries(op, w, d):
    """The formula is the operator of the solvers. Where that is too much for them: bvudiv and bvurem are what Euclid says, for all q and r, and
    bvsdiv and bvsrem are the same of |x| and |d|, with a sign"""
    q, r, x = z.BitVecs("q r x", w)
    if w < 32 or _power(d):
        yield op, formula(op, w, d)(x) != plain(op, x, d)
    elif op[0] == "u":
        both = q * bv(d, w) + r
        yield "udiv and urem", conj(euclid(q, r, d, (1 << w) - 1), z.Or(plain("udiv", both, d) != q, plain("urem", both, d) != r))
    else:
        for below in (False, True):  # the sign stands in x itself: then Z3 sees that both sides are the same circuit
            x = z.Concat(bv(int(below), 1), z.BitVec("x", w - 1))
            size = plain("udiv" if op == "sdiv" else "urem", -x if below else x, abs(d))
            yield f"{op}, x {'below' if below else 'not below'} 0", plain(op, x, d) != (-size if below != (op == "sdiv" and d < 0) else size)


def operator(op, w, d):
    known(op, w, d)
    if w == 32 and op != "udiv" and not _power(d):
        said = operator("udiv", w, abs(d))
        if op == "urem" or not said["proved"]:
            return said
    return proofs.remembered(f"operator {op} {w} by {d}", [op, w, d], lambda: solver.conclude(op, lambda: list(operator_queries(op, w, d)), {}, budget_ms=3 * BUDGET_MS), HERE)


# -- D1 -------------------------------------------------------------------------------------------------------------------------------

def label(op, w, lanes, d=0):
    """The name that `bitopsSamples` gives to a sample"""
    return f"evis_bitop_{op}_{w}_{lanes}" + (f"_{'m' if d < 0 else ''}{abs(d)}" if op in bitops_isa.DIVISIONS else "")


def asked(rows, cpu="x86-64-v3"):
    """A module that asks the plugin for a sample of each (operation, width, lanes, divisor or 0)"""
    out = ['target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"', 'target triple = "x86_64-unknown-linux-gnu"',
           "!evis.bitops = !{" + ", ".join(f"!{i}" for i in range(len(rows))) + "}"]
    return "\n".join(out + [f'!{i} = !{{!"{op}", i64 {w}, i64 {n}, i64 {d}, !"{cpu}"}}' for i, (op, w, n, d) in enumerate(rows)]) + "\n"


def samples(rows, library, cpu="x86-64-v3"):
    """The IR that the plugin makes of them"""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "in.ll").write_text(asked(rows, cpu))
        machine.run(kernels.LLVM / "opt", f"-load-pass-plugin={library}", "-passes=evis-vec-kernels", Path(d) / "in.ll", "-S", "-o", Path(d) / "out.ll")
        return (Path(d) / "out.ll").read_text()


def compiled(ir):
    """({function: machine code with its constants behind it}, the object file), made in the way of `machine.compiled`"""
    out = {}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "k.ll").write_text(ir)
        machine.run(kernels.LLVM / "opt", "-passes=default<O3>", d / "k.ll", "-o", d / "k.bc")
        machine.run(kernels.LLVM / "llc", "-O3", "-function-sections", "-filetype=obj", d / "k.bc", "-o", d / "k.o")
        for n in re.findall(r"^define [^@]*@(evis_bitop_\w+)\(", ir, re.M):
            (d / "one.ld").write_text("SECTIONS { .text 0 : SUBALIGN(32) { *(.text.%s) *(.rodata*) } /DISCARD/ : { *(*) } }" % n)
            machine.run("ld", "-T", d / "one.ld", "-e", n, d / "k.o", "-o", d / "k.elf")
            machine.run("objcopy", "-O", "binary", "--only-section=.text", d / "k.elf", d / "k.bin")
            out[n] = (d / "k.bin").read_bytes()
        return out, (d / "k.o").read_bytes()


def meaning_of(op, w, d, x, y):
    return proved(op, w, d)(x) if op in bitops_isa.DIVISIONS else bitops_isa.on_bits(op, x, *([y] if op in bitops_isa.PAIRS else []))


def lanes_of(op, w, lanes, code, name="sample"):
    """[(x, y, what the machine code stores)] for each lane, and the queries of the executor: that it reads and writes nothing else"""
    require(lanes > 0, "at least one lane")  # without any there is nothing to ask, and nothing asked would count as proved
    if strange := bitops_isa.unknown(code):
        raise Reject(f"instructions that nothing was verified about: {', '.join(strange)}")
    size, one = lanes * w // 8, w // 8
    pointers = z.BitVecs("stream0 stream1 stream2", 64)
    areas = [I.Region("stream0", pointers[0], size, word=one), I.Region("stream1", pointers[1], size, word=one, reads=((0, size if op in bitops_isa.PAIRS else 0),)),
             I.Region("stream2", pointers[2], size, writable=True, reads=((0, 0),))]
    proof = I.Bounded(I.Program(code), name, dict(zip(proofs.ARGS, pointers)), areas)
    proof.start.env.regions["stack"] = I.Region("stack", proof.entry[X.RSP] - bv(1016), 1016, writable=True, align=16, unset=lambda d: True)
    (st,) = proof.paths()
    require({at for at in st.env.written if at[0] != "stack"} == {("stream2", i) for i in range(size)}, "the code writes something else than one vector")
    got = proofs.narrow([st.env.read("stream2", i * one, one) for i in range(lanes)])
    return [(st.env.initial("stream0", i * one, one), st.env.initial("stream1", i * one, one), g) for i, g in enumerate(got)], proof


def sample_queries(op, w, lanes, d, code):
    some, proof = lanes_of(op, w, lanes, code)
    out, seen = list(proof.queries()), set()
    for i, (x, y, got) in enumerate(some):
        question = proofs.renamed(got != meaning_of(op, w, d, x, y))  # lanes that ask the same are asked once
        if question.get_id() not in seen:
            seen.add(question.get_id())
            out.append((f"lane {i}", question))
    return out


def sample(op, w, lanes, d, code):
    """D1 for one of them"""
    require(op in bitops_isa.OPS and w in WIDTHS, f"no operation: {op} of {w} bits")
    require(lanes > 0, "at least one lane")
    about = {"code": hashlib.sha256(code).hexdigest()}
    return proofs.remembered(f"sample {label(op, w, lanes, d)}", [op, w, lanes, d, about["code"]], lambda: solver.conclude(label(op, w, lanes, d), lambda: sample_queries(op, w, lanes, d, code), about, budget_ms=BUDGET_MS), HERE)


# -- mistakes that have to be found -----------------------------------------------------------------------------------------------------

def refuted(op, w, lanes, d, code, near=False):
    """What both solvers say to "is there an x for which lane 0 of this machine code is wrong?", and the x (and y) of an answer. `near`: only x one
    below a multiple of d are looked at, which is where a multiplier that is too large fails first."""
    some, _ = lanes_of(op, w, lanes, code)
    x, y, got = some[0]
    if op in bitops_isa.DIVISIONS:
        q, r = z.BitVecs("q r", w)
        if near:
            require(op == "udiv", "only without a sign")
            r = bv(d - 1, w)
            bad = conj(z.ULE(q, bv(((1 << w) - 1 - (d - 1)) // d, w)), x == q * bv(d, w) + r, got != q)
        else:
            bad = got != formula(op, w, d)(x)
    else:
        bad = got != meaning_of(op, w, d, x, y)
    text = solver.as_text([("wrong", bad)])[0][1]
    answers = solver._judge(text, BUDGET_MS)["answers"]
    s = z.Solver()
    s.set("timeout", BUDGET_MS)
    s.add(bad)
    found = None
    if s.check() == z.sat:
        m = s.model()
        found = tuple(m.eval(v, model_completion=True).as_long() for v in (x, y))
    return answers, found


assert Z3 is machine.Z3 and turns.Turn is not None
