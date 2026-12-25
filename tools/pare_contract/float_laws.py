"""What code with floating point computes, bit for bit, proved by Bitwuzla and Z3.

verify.py takes the result of every IEEE-754 operation for any value at all. This file knows what the operations are.
It adds five claims and a plug-in that writes them:

  FloatLaw        everything a region does, as formulas: how each carried value moves in one turn, what is stored, when
                  it leaves, what it returns. A chain of additions is a `fold`, and its order is part of the claim.
  FloatNest       a FloatLaw about a region that runs others as single steps, with a claim about each of those
  FloatIdentity   one node equals a formula over other nodes
  FloatDeadGuard  a condition never goes the other way (x * x < 0.0, x == x where x is no NaN, a bounds check)
  FloatEqual      two formulas over free inputs are equal, whatever the inputs are

A claim is plain data and nothing in it is believed. `verify_extra_claim` is the gate: the JSON is valid
(schema.validate), what it says about itself is proved (verify.check_self), and both solvers refute that the claim is
wrong. Each solver gets the question from an encoder of its own, written twice from the JSON on: OnBitwuzla works with
floating-point terms and asks for bits where it needs them, OnZ3 works with bit patterns and calls Z3's floating point
for rounding only. They share nothing but the reader that checks widths.

What "equal" means. Every bit pattern counts: subnormals, both zeros, both infinities. Rounding is to nearest, ties to
even, which is all that LLVM's plain instructions do. The one freedom is the one LLVM has: the result of an arithmetic
operation that is a NaN is some NaN, sign and payload unspecified. So two NaNs are the same only if both are results
of arithmetic. A NaN that was loaded, negated or copied keeps its bits, and there equal means equal bits. A claim never
says which NaN it is, or that two of them are the same one.

Fast-math flags. A node is always read as the strict operation, which every flag allows. `reassoc` and `nsz` on all
additions of a chain are reported (`order_sensitive` is False then), and nothing is ever proved with them.

A question is asked in up to three forms, and unsat in one of them implies unsat in all that follow.
  quick   every rounding operation is some unknown function of its operands: enough for all claims that only regroup lanes
          and names, and fast at any size
  lemma   the same, with what `lemmas` says about such functions: which operations are one and the same (x - y and x + (-y),
          a sum and the sum turned around), when a result is a NaN and which sign it has. No rounding is computed.
  exact   the real operations of SMT-LIB. The slow one, so both solvers get it at the same time (solver_pool.py), and evis_cache keeps what
          they agree on, under the texts of both encodings.
What was proved says which it was: `fp` is "structural" if no solver had to know how anything is rounded, and "two encoders"
if the answer rests on real rounding, each solver with its own terms. float_independent.py is a second opinion on all of it.

    from pare_contract import float_laws, region
    for r in region.load("contracts/"):
        for p in float_laws.discover(r):
            print(r.name, p.summary)
"""
import dataclasses
import functools
import json
import struct
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bitwuzla  # noqa: E402
import z3  # noqa: E402

from evis_contract import blackboard  # noqa: E402
from evis_contract.fp_lemmas import COMMUTES, canonical_fp_node, halves  # noqa: E402,F401
from pare_contract import branches, fast_filter, hacks, laws, region as regions, schema, solver_pool, solvers, verify  # noqa: E402
from pare_contract.claims import FLOATS, FloatDeadGuard, FloatEqual, FloatIdentity, FloatLaw, FloatNest  # noqa: E402

LIMIT, TOTAL = laws.LIMIT, laws.TOTAL  # the same measure of "short" as for integers
QUICK_MS = 5000  # for a question with unknown functions. Those that hold take milliseconds.
EXACT_MS = 8000  # for one question about real floating-point operations
DEAD_MS = 3000  # for one solver to show that a condition never changes, or that something stays true
GUESS_MS = 200  # for the plug-in to find out if a condition is worth a claim
GUESSES = 24  # conditions per region
SPELLED = 600  # parts of one formula at most
FORMAT = {16: (5, 11), 32: (8, 24), 64: (11, 53)}  # bits of the exponent, precision

SIGN = {"fneg", "fabs", "copysign"}  # copy bits, NaN or not
CHOOSE = {"minnum", "maxnum", "minimum", "maximum", "minimumnum", "maximumnum"}
FEW = 8  # nodes that a formula is compared with where none has the very same operands
OPEN = {"fmuladd", "minnum", "maxnum"}  # LLVM may carry these out in more than one way, and each instruction in another one: rounded once or twice,
# which of two zeros, whether a signaling NaN wins. So two of them with the same operands need not give the same, see `may`
TO_INT = {"fptosi", "fptoui", "fptosi_sat", "fptoui_sat"}
ROUND = set(schema.IEEE) - SIGN - CHOOSE - {"fcmp"}  # these become unknown functions in the first question
NEVER_EXACT = {"frem"}  # SMT-LIB's fp.rem rounds the quotient to nearest, frem cuts it off: always an unknown function
ARITHMETIC = (ROUND | CHOOSE) - TO_INT - {"sitofp", "uitofp"}  # a NaN from here is any NaN
SELECT = {"xmin", "xmax"}  # x86 minss and maxss: a < b ? a : b and a > b ? a : b
BITWISE = {"and", "or", "xor", "not"}

LOG = []  # (solver, "quick", "lemma" or "exact", answer, seconds) of every question asked


class Refused(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Refused(why)


# -- claims ----------------------------------------------------------------------------------------------------

CLAIMS = FLOATS  # claims.py says what is in them
INVARIANTS = ("not negative", "not nan")


# -- formulas --------------------------------------------------------------------------------------------------
#
#   ("node", i)  ("const", w, v)  ("in", w, name)  ("acc", w)        leaves
#   ("bits", w, lo, x)  ("concat", w, low, ..., high)                parts of a value
#   (op, w, x, ...)                                                  schema.OPS, schema.IEEE, xmin and xmax
#   ("fcmp", 1, predicate, x, y)
#   ("fold", w, start, step, ...)                                    each step is a formula with ("acc", w) in it once,
#                                                                    where the result of the one before goes

def parts(f):
    """The formulas inside a formula."""
    return () if f[0] in ("node", "const", "in", "acc") else f[3:] if f[0] in ("bits", "fcmp") else f[2:]


def rebuilt(f, inside):
    return f[:len(f) - len(parts(f))] + tuple(inside)


def widths(f, nodes, leaf, acc=None):
    """The width of a formula. Refuses everything that is not one. `leaf` says which nodes may stand in it."""
    is_int = lambda x: type(x) is int  # noqa: E731
    need(isinstance(f, (tuple, list)) and f and isinstance(f[0], str), "not a formula")
    op = f[0]
    if op == "node":
        need(len(f) == 2 and is_int(f[1]) and 0 <= f[1] < len(nodes) and leaf(f[1]), "a node that a formula cannot name")
        return nodes[f[1]]["w"]
    need(len(f) >= 2 and is_int(f[1]) and 0 < f[1] <= 256, "width")
    w = f[1]
    if op == "const":
        need(len(f) == 3 and is_int(f[2]) and 0 <= f[2] < 1 << w, "constant")
    elif op == "in":
        need(len(f) == 3 and isinstance(f[2], str) and leaf(f), "free input")
    elif op == "acc":
        need(len(f) == 2 and acc == w, "acc outside a fold")
    elif op == "fold":
        need(len(f) >= 4 and widths(f[2], nodes, leaf, acc) == w, "fold")
        for step in f[3:]:
            need(step[0] != "fold" and widths(step, nodes, leaf, w) == w and holes(step) == 1, "step of a fold")
    elif op == "bits":
        need(len(f) == 4 and is_int(f[2]) and 0 <= f[2] and f[2] + w <= widths(f[3], nodes, leaf, acc), "bits")
    else:
        got = [widths(x, nodes, leaf, acc) for x in parts(f)]
        if op == "concat":
            need(got and sum(got) == w, "concat")
        elif op in SELECT:
            need(got == [w, w] and w in FORMAT, op)
        elif op in schema.IEEE:
            need(op != "fcmp" or f[2] in schema.PREDICATES, "predicate")
            need(len(got) == len(schema.IEEE[op]) and all(g == w for s, g in zip(schema.IEEE[op], got) if s == "W"), f"{op} operands")
            need(op != "fcmp" or w == 1 and got[0] == got[1], "fcmp widths")
            need(op in ("sitofp", "uitofp") or got[0] in FORMAT, "no such format")
            need(op == "fcmp" or op in TO_INT or w in FORMAT, "no such format")
            need(op != "fpext" or got[0] < w, "fpext must widen")
            need(op != "fptrunc" or got[0] > w, "fptrunc must narrow")
        else:
            need(op in schema.OPS and len(got) == len(schema.OPS[op]), f"operator {op}")
            try:
                schema.check_operator(op, w, got, "formula")
            except schema.SchemaError as e:
                raise Refused(str(e))
    return w


def holes(f):
    return 1 if f[0] == "acc" else holes(f[2]) if f[0] == "fold" else sum(holes(x) for x in parts(f))


def filled(f, value):
    """f with `value` in place of ("acc", w)."""
    if f[0] == "acc":
        return value
    if f[0] == "fold":
        return (*f[:2], filled(f[2], value), *f[3:])
    return rebuilt(f, [filled(x, value) for x in parts(f)]) if holes(f) else f


def as_tuple(f):
    return tuple(map(as_tuple, f)) if isinstance(f, (list, tuple)) else f


# -- lemmas ----------------------------------------------------------------------------------------------------
#
# What the second form of a question may use about an operation that is an unknown function in it. All of it holds for every
# bit pattern and none of it is fast-math: sums are not reordered, nothing is distributed, -0.0 and NaN are numbers like
# others. Which operations are one and the same is read from evis_contract/fp_lemmas.py, by `normal` for Bitwuzla and `one_spelling` for
# Z3. What is known about a result each of them states in its own code, `classify` and `state_class`. test_pare_float_laws.py has every
# lemma proved with real rounding in f16, f32 and f64, as it is written here and as each encoder applies it. What the encoders state about
# conversions is not repeated here, and proved there as well.
#
# Those that are equal but for the bits of a NaN are not used for a region that may look at such bits (`Check.numbers`), and those in ALONE
# only if it does not work without them (`Check.all_equal`).

ALONE = {("x + y is y + x", 32), ("x + y is y + x", 64), ("x * y is y * x", 64), ("fma(x, y, z) is fma(y, x, z)", 16), ("fma(x, y, z) is fma(y, x, z)", 32), ("fma(x, y, z) is fma(y, x, z)", 64)}  # Z3 gives no answer, so a proof that needs one of them says so


def lemmas(w):
    """name -> (left, right, assumptions, what it says about NaNs). Formulas over free inputs."""
    e, p = FORMAT[w]
    bias = (1 << e - 1) - 1
    x, y, z, k = ("in", w, "x"), ("in", w, "y"), ("in", w, "z"), ("in", e, "k")
    f = lambda op, *a: (op, w, *a)  # noqa: E731
    bit = lambda op, *a: (op, 1, *a)  # noqa: E731
    is_nan, sign = lambda v: bit("fcmp", "uno", v, v), lambda v: ("bits", 1, w - 1, v)
    zero, inf = lambda v: bit("fcmp", "oeq", v, ("const", w, 0)), lambda v: bit("fcmp", "oeq", f("fabs", v), ("const", w, (1 << e) - 1 << p - 1))
    neg, one, two, yes = lambda v: f("fneg", v), ("const", w, bias << p - 1), ("const", w, bias + 1 << p - 1), ("const", 1, 1)
    power = lambda e_: ("concat", w, ("const", p - 1, 0), e_, ("const", 1, 0))  # noqa: E731
    any_nan, bits = "a NaN on one side is a NaN on the other, its bits stay open", "the same bits, NaN or not"
    same = f("fmul", x, one)  # x itself may be a NaN whose bits are known, so what is said about them has to be said here
    out = {
        "x - y is x + (-y)": (f("fsub", x, y), f("fadd", x, neg(y)), (), any_nan),
        "(-x) * y is -(x * y)": (f("fmul", neg(x), y), neg(f("fmul", x, y)), (), any_nan),
        "x * (-y) is -(x * y)": (f("fmul", x, neg(y)), neg(f("fmul", x, y)), (), any_nan),
        "(-x) * (-y) is x * y": (f("fmul", neg(x), neg(y)), f("fmul", x, y), (), any_nan),
        "(-x) / y is -(x / y)": (f("fdiv", neg(x), y), neg(f("fdiv", x, y)), (), any_nan),
        "x / (-y) is -(x / y)": (f("fdiv", x, neg(y)), neg(f("fdiv", x, y)), (), any_nan),
        "x * 2 is x + x": (f("fmul", x, two), f("fadd", x, x), (), any_nan),
        "x * 1 is x": (bit("and", bit("eq", is_nan(same), is_nan(x)), bit("or", is_nan(same), bit("eq", same, x))), yes, (), any_nan),
        "x / 2^k is x * 2^-k": (f("fdiv", x, power(k)), f("fmul", x, power(("sub", e, ("const", e, 2 * bias), k))), (("uge", 1, k, ("const", e, 1)), ("ule", 1, k, ("const", e, 2 * bias - 1))), any_nan),
        "x + y is y + x": (f("fadd", x, y), f("fadd", y, x), (), any_nan),
        "x * y is y * x": (f("fmul", x, y), f("fmul", y, x), (), any_nan),
        "fma(x, y, z) is fma(y, x, z)": (f("fma", x, y, z), f("fma", y, x, z), (), any_nan),
        "-(-x) is x": (neg(neg(x)), x, (), bits),
        "|-x| is |x|": (f("fabs", neg(x)), f("fabs", x), (), bits),
    }

    def results(name, r, bad, kept):
        """When r is a NaN, and what holds if it is none."""
        out[f"class of {name}: NaN"] = is_nan(r), bad, (), any_nan
        out[f"class of {name}: sign"] = bit("or", is_nan(r), kept), yes, (), any_nan
    any_of = lambda *a: a[0] if len(a) == 1 else bit("or", a[0], any_of(*a[1:]))  # noqa: E731
    apart = bit("xor", sign(x), sign(y))
    for op, clash in (("fadd", apart), ("fsub", bit("not", apart))):
        r = f(op, x, y)
        results(op, r, any_of(is_nan(x), is_nan(y), bit("and", bit("and", inf(x), inf(y)), clash)), bit("or", clash, bit("eq", sign(r), sign(x))))
    for op, clash in (("fmul", bit("or", bit("and", zero(x), inf(y)), bit("and", inf(x), zero(y)))), ("fdiv", bit("or", bit("and", zero(x), zero(y)), bit("and", inf(x), inf(y))))):
        r = f(op, x, y)
        results(op, r, any_of(is_nan(x), is_nan(y), clash), bit("eq", sign(r), apart))
    r = f("sqrt", x)
    results("sqrt", r, bit("or", is_nan(x), bit("and", sign(x), bit("not", zero(x)))), bit("eq", sign(r), sign(x)))
    for op in ("ffloor", "fceil", "ftrunc", "fround", "froundeven"):
        r = f(op, x)
        results(op, r, is_nan(x), bit("and", bit("eq", sign(r), sign(x)), bit("eq", inf(r), inf(x))))
    return out


def one_way(op, w, signs, known, numbers):
    """(operator, operands, is the result negated, lemmas used). The operands are numbered, `signs` says which of them are the negative of
    something, `known(i)` is what number i is without that sign if it is a constant. An operand that comes out is the number of one, a
    constant, or the negative of either, as in fp_lemmas.py. The operator "copy" says that nothing is left to do: the result is the only operand, or some NaN if that is
    one. The sign of a product inside an fma stays where it is: nobody needs that here so far, and Z3 cannot confirm it for f64 with the whole question at once, as
    test_as_applied asks it."""
    op, x, used = canonical_fp_node(op, w, [("fneg", w, i) if s else i for i, s in enumerate(signs)], known, allow_arith_nan=numbers, fma_sign=False)
    if op == "fneg":
        inside = x[0]
        op, x = (inside[0], inside[2:]) if type(inside) is tuple and inside[0] not in ("const", "fneg") else ("copy", x)
        return op, [*x], True, set(used)
    return op, x, False, set(used)


# -- the question for Bitwuzla ---------------------------------------------------------------------------------

K = bitwuzla.Kind
RM = bitwuzla.RoundingMode


class OnBitwuzla:
    """A value is a pattern of bits, a floating-point number, or both once somebody asks for the other. Bits of a
    computed number are a new unknown that reads as that number: for a NaN that is any NaN."""
    name = "bitwuzla"
    numbers, alone = True, True  # may lemmas be used that keep a NaN but not its bits, and those that only Bitwuzla confirms? See `Check.open`
    BV2 = {"add": K.BV_ADD, "gep": K.BV_ADD, "sub": K.BV_SUB, "mul": K.BV_MUL, "udiv": K.BV_UDIV, "sdiv": K.BV_SDIV, "urem": K.BV_UREM, "srem": K.BV_SREM,
           "shl": K.BV_SHL, "lshr": K.BV_SHR, "ashr": K.BV_ASHR, "and": K.BV_AND, "or": K.BV_OR, "xor": K.BV_XOR}
    TEST = {"eq": K.EQUAL, "ne": K.DISTINCT, "ult": K.BV_ULT, "ule": K.BV_ULE, "ugt": K.BV_UGT, "uge": K.BV_UGE, "slt": K.BV_SLT, "sle": K.BV_SLE, "sgt": K.BV_SGT, "sge": K.BV_SGE,
            "uadd_ov": K.BV_UADD_OVERFLOW, "usub_ov": K.BV_USUB_OVERFLOW, "umul_ov": K.BV_UMUL_OVERFLOW, "sadd_ov": K.BV_SADD_OVERFLOW, "ssub_ov": K.BV_SSUB_OVERFLOW, "smul_ov": K.BV_SMUL_OVERFLOW}
    ROUNDED = {"fadd": K.FP_ADD, "fsub": K.FP_SUB, "fmul": K.FP_MUL, "fdiv": K.FP_DIV, "sqrt": K.FP_SQRT, "fma": K.FP_FMA}
    NEAREST = {"ffloor": RM.RTN, "fceil": RM.RTP, "ftrunc": RM.RTZ, "fround": RM.RNA, "froundeven": RM.RNE}
    ORDER = {"eq": K.FP_EQUAL, "lt": K.FP_LT, "le": K.FP_LEQ, "gt": K.FP_GT, "ge": K.FP_GEQ}

    class Value:
        __slots__ = ("w", "bits", "number", "free", "tainted", "loose", "late", "pieces", "minus")

        def __init__(self, w, bits=None, number=None, free=None, tainted=False, loose=False, late=None, pieces=()):
            self.w, self.bits, self.number = w, bits, number
            self.free = free  # which bits are unspecified, as a term, None for none
            self.tainted = tainted  # does it depend on the bits of an unspecified NaN?
            self.loose = loose  # if it is a NaN, can it be any?
            self.late = late  # makes the bits, for one whose number is known
            self.pieces = pieces  # the values it is glued together from, the lowest first
            self.minus = None  # the value that this one is with the other sign

    def __init__(self, contract=None, exact=(), lemmas=0):
        """`exact`: the nodes whose rounding operation is the real one, True for all of them and those in formulas.
        `lemmas`: 1 to state what LEMMAS say about each result, 2 to write equal operations in one way as well."""
        self.t, self.c, self.exact, self.unsure = bitwuzla.TermManager(), contract, exact, schema.unsure(contract) if contract else ()
        self.lemmas, self.used, self.agnostic = lemmas, set(), False
        self.nodes = contract["body"]["nodes"] if contract else []
        self.memo, self.inputs, self.count, self.functions, self.formulas = {}, {}, 0, {}, {}
        self.side, self.inside = {}, {}  # id of a term -> what is known about it, id of a term -> the terms it is made of
        self.shared = {}  # see `where`
        self.who, self.takers = None, {}  # the node that is being computed, and (operator, width) -> the nodes with it, see `may`

    # terms
    def mk(self, kind, *a, i=()):
        return self.t.mk_term(kind, list(a), list(i))

    def sort(self, w):
        return self.t.mk_bv_sort(w)

    def num(self, w, v):
        return self.t.mk_bv_value(self.sort(w), v & (1 << w) - 1)

    def unknown(self, w, name=None):
        self.count += 1
        t = self.t.mk_const(self.sort(w), name or f"any{self.count}")
        if name:
            self.inputs[name] = t
        return t

    def bit(self, condition):
        return self.mk(K.ITE, condition, self.num(1, 1), self.num(1, 0))

    def true(self, t):
        return self.mk(K.EQUAL, t, self.num(1, 1))

    def cut(self, t, lo, w):
        return t if lo == 0 and t.sort().bv_size() == w else self.mk(K.BV_EXTRACT, t, i=(lo + w - 1, lo))

    def widen(self, t, w, signed=False):
        n = w - t.sort().bv_size()
        return self.mk(K.BV_SIGN_EXTEND if signed else K.BV_ZERO_EXTEND, t, i=(n,)) if n else t

    def rm(self, how=RM.RNE):
        return self.t.mk_rm_value(how)

    def real(self, bits, w):
        return self.mk(K.FP_TO_FP_FROM_BV, bits, i=FORMAT[w])

    def power(self, k, w):
        """2 to the k as a number."""
        e, p = FORMAT[w]
        return self.real(self.num(w, (k + (1 << e - 1) - 1) << p - 1), w)

    def know(self, t, *facts):
        self.side.setdefault(t.id(), []).extend(facts)

    def about(self, asserts):
        """What is known about the terms in these statements, and about those that this brings in. A question about one lane has
        nothing to do with the thousands of others, and leaving something out can only make it harder to prove."""
        out, seen, stack = [], set(), list(asserts)
        while stack:
            t = stack.pop()
            i = t.id()
            if i not in seen:
                seen.add(i)
                if i not in self.inside:
                    self.inside[i] = t.children()
                stack += self.inside[i]
                for fact in self.side.get(i, ()):
                    out.append(fact)
                    stack.append(fact)
        return out

    # the two sides of a value
    def bits(self, v):
        if v.bits is None and v.late is not None:
            v.bits = v.late()
        if v.bits is None:
            v.bits = self.unknown(v.w)
            self.know(v.bits, self.mk(K.EQUAL, self.real(v.bits, v.w), v.number))
        return v.bits

    def number(self, v):
        if v.number is None:
            v.number = self.real(self.bits(v), v.w)
        return v.number

    def computed(self, w, number):
        nan = self.mk(K.FP_IS_NAN, number)
        return self.Value(w, None, number, self.mk(K.ITE, nan, self.t.mk_bv_ones(self.sort(w)), self.num(w, 0)), True, True)

    def of_bits(self, w, t, *a, free=None):
        return self.Value(w, t, None, free, any(x.tainted for x in a))

    def constant(self, v):
        return int(v.bits.value(10)) if v.bits is not None and v.bits.is_value() else None

    def zeros(self, w):
        return self.of_bits(w, self.num(w, 0))

    def glued(self, values):
        """One value from several, the lowest first. Whoever cuts one of them out again gets that very value."""
        flat = [q for v in values for q in v.pieces or (v,)]
        if len(flat) == 1:
            return flat[0]
        free = None
        if any(v.free is not None for v in flat):
            free = self.joined([v.free if v.free is not None else self.num(v.w, 0) for v in flat])
        return self.Value(sum(v.w for v in flat), None, None, free, any(v.tainted for v in flat), False, lambda: self.joined([self.bits(v) for v in flat]), tuple(flat))

    def slice(self, v, lo, w):
        if w == v.w:
            return v
        if v.pieces:
            out, at = [], 0
            for q in v.pieces:
                first, last = max(lo, at), min(lo + w, at + q.w)
                if first < last:
                    out.append(self.slice(q, first - at, last - first))
                at += q.w
            return self.glued(out)
        if self.constant(v) is not None:
            return self.of_bits(w, self.num(w, self.constant(v) >> lo))
        return self.of_bits(w, self.cut(self.bits(v), lo, w), v, free=None if v.free is None else self.cut(v.free, lo, w))

    def together(self, x, y):
        """Two values of one width cut at the same places: [(slice of x, slice of y)]."""
        edges = {0, x.w}
        for v in (x, y):
            at = 0
            for q in v.pieces:
                at += q.w
                edges.add(at)
        edges = sorted(edges)
        return [(self.slice(x, lo, hi - lo), self.slice(y, lo, hi - lo)) for lo, hi in zip(edges, edges[1:])]

    def packed(self, op, w, a):
        """Operations that only move lanes around. None if it is not one of them."""
        x, k = a[0], self.constant(a[1]) if len(a) == 2 else None
        if op == "trunc":
            return self.slice(x, 0, w)
        if op == "zext":
            return self.glued([x, self.zeros(w - x.w)])
        if op in ("shl", "lshr") and k is not None:
            if k == 0 or k >= w:
                return self.zeros(w) if k else x
            return self.glued([self.zeros(k), self.slice(x, 0, w - k)] if op == "shl" else [self.slice(x, k, w - k), self.zeros(k)])
        if op in ("or", "xor") and (x.pieces or a[1].pieces):
            out = [q if self.constant(p) == 0 else p if self.constant(q) == 0 else None for p, q in self.together(x, a[1])]
            return None if None in out else self.glued(out)
        if op == "ite" and (a[1].pieces or a[2].pieces):
            return self.glued([self.compute("ite", p.w, [x, p, q], None, False) for p, q in self.together(a[1], a[2])])
        return None

    def node(self, i):
        stack = [i]
        while stack:
            j = stack[-1]
            if j in self.memo:
                stack.pop()
                continue
            n = self.nodes[j]
            below = [k for k in n.get("a", ()) if k not in self.memo]
            if n["op"] == "livein" and self.c["live_ins"][n["x"]]["def"] is not None:
                d = self.c["live_ins"][n["x"]]["def"]
                if d in self.memo:
                    self.memo[j] = self.memo[d]
                else:
                    stack.append(d)
                continue
            if below:
                stack += below
                continue
            if n["op"] == "const":
                self.memo[j] = self.of_bits(n["w"], self.num(n["w"], int(n["v"])))
            elif n["op"] == "freeze" and j not in self.unsure:
                self.memo[j] = self.memo[n["a"][0]]
            elif "a" not in n or n["op"] == "freeze":  # any value, if there may be none to freeze
                key = f"{n['op']}{n.get('x', '')}" if n["op"] not in ("undef", "call_exit", "call_out", "loopout", "freeze") else f"{n['op']}{j}"
                self.memo[j] = self.of_bits(n["w"], self.inputs[key] if key in self.inputs else self.unknown(n["w"], key))
            else:
                a = [self.memo[k] for k in n["a"]]
                exact = self.exact is True or j in self.exact
                self.who = j
                try:
                    self.memo[j] = self.compute(n["op"], n["w"], a, n.get("pred"), exact)
                except NotImplementedError:
                    self.memo[j] = self.of_bits(n["w"], self.unknown(n["w"]), *a)
                finally:
                    self.who = None
            stack.pop()
        return self.memo[i]

    def formula(self, f, acc=None):
        key = id(f), id(acc)
        if key not in self.formulas:
            self.formulas[key] = self._formula(f, acc), f, acc  # the last two only so that their ids stay taken
        return self.formulas[key][0]

    def _formula(self, f, acc):
        op = f[0]
        if op == "node":
            return self.node(f[1])
        if op == "const":
            return self.of_bits(f[1], self.num(f[1], f[2]))
        if op == "in":
            return self.of_bits(f[1], self.inputs[f[2]] if f[2] in self.inputs else self.unknown(f[1], f[2]))
        if op == "acc":
            return acc
        if op == "fold":
            value = self.formula(f[2], acc)
            for step in f[3:]:
                value = self.formula(step, value)
            return value
        a = [self.formula(x, acc) for x in parts(f)]
        if op == "bits":
            return self.slice(a[0], f[2], f[1])
        if op == "concat":
            return self.glued(a)
        if op in SELECT:
            test = self.mk(K.FP_LT if op == "xmin" else K.FP_GT, self.number(a[0]), self.number(a[1]))
            return self.choice(test, a[0], a[1])
        try:
            return self.compute(op, f[1], a, f[2] if op == "fcmp" else None, self.exact is True)
        except NotImplementedError:
            raise Refused(f"{op} has no meaning here")

    def joined(self, ts):
        out = ts[0]
        for t in ts[1:]:
            out = self.mk(K.BV_CONCAT, t, out)
        return out

    def choice(self, test, x, y):
        """`test` must not depend on the bits of an unspecified NaN, else no bit of the result counts as unspecified."""
        free = None
        if x.free is not None or y.free is not None:
            free = self.mk(K.ITE, test, *(v.free if v.free is not None else self.num(v.w, 0) for v in (x, y)))
        number = self.mk(K.ITE, test, self.number(x), self.number(y)) if x.number is not None or y.number is not None else None
        return self.Value(x.w, None, number, free, x.tainted or y.tainted, x.loose and y.loose, lambda: self.mk(K.ITE, test, self.bits(x), self.bits(y)))

    def compute(self, op, w, a, pred, exact):
        if op in schema.IEEE:
            return self.ieee(op, w, a, pred, exact)
        x = a[0]
        if op == "freeze":  # only `node` can say what it gives
            raise NotImplementedError
        r = self.packed(op, w, a)
        if r is not None:
            return r
        if op == "ite":
            r = self.choice(self.true(self.bits(x)), a[1], a[2])
            if x.tainted:
                r.free, r.loose, r.tainted = None, False, True
            return r
        b = [self.bits(v) for v in a]
        free, two = None, len(a) == 2
        fixed = two and b[1].is_value()
        if x.free is not None or two and a[1].free is not None:  # follow unspecified bits through code that packs lanes
            p, q = (v.free if v.free is not None else self.num(v.w, 0) for v in (a if two else (x, x)))
            no = lambda t: self.mk(K.BV_NOT, t)  # noqa: E731
            if op == "xor" and fixed or op == "not":
                free = p
            elif op in ("or", "xor"):  # one side unspecified, the other known to be 0
                free = self.mk(K.BV_OR, self.mk(K.BV_AND, p, no(self.mk(K.BV_OR, q, b[1]))), self.mk(K.BV_AND, q, no(self.mk(K.BV_OR, p, b[0]))))
            elif op == "and":  # the other known to be 1
                free = self.mk(K.BV_OR, self.mk(K.BV_AND, p, no(q), b[1]), self.mk(K.BV_AND, q, no(p), b[0]))
        return self.of_bits(w, self.integer(op, w, b), *a, free=free)

    def integer(self, op, w, a):
        x, y, n = a[0], a[1] if len(a) > 1 else None, a[0].sort().bv_size()
        if op in self.BV2:
            return self.mk(self.BV2[op], x, y)
        if op in self.TEST:
            return self.bit(self.mk(self.TEST[op], x, y))
        if op == "not":
            return self.mk(K.BV_NOT, x)
        if op == "sext":
            return self.widen(x, w, True)
        if op in ("umin", "umax", "smin", "smax"):
            return self.mk(K.ITE, self.mk({"umin": K.BV_ULE, "umax": K.BV_UGE, "smin": K.BV_SLE, "smax": K.BV_SGE}[op], x, y), x, y)
        if op == "abs":
            return self.mk(K.ITE, self.mk(K.BV_SLT, x, self.num(n, 0)), self.mk(K.BV_NEG, x), x)
        if op in ("uadd_sat", "usub_sat", "sadd_sat", "ssub_sat"):
            r, over = self.mk(K.BV_ADD if "add" in op else K.BV_SUB, x, y), self.mk(self.TEST[op[:5] + "ov"], x, y)
            if op[0] == "u":
                end = self.num(w, -1 if "add" in op else 0)
            else:
                end = self.mk(K.ITE, self.mk(K.BV_SLT, x, self.num(w, 0)), self.num(w, 1 << w - 1), self.num(w, (1 << w - 1) - 1))
            return self.mk(K.ITE, over, end, r)
        if op == "ctpop":
            total = self.num(max(w, 9), 0)
            for i in range(n):
                total = self.mk(K.BV_ADD, total, self.widen(self.cut(x, i, 1), max(w, 9)))
            return self.cut(total, 0, w)
        if op in ("ctlz", "cttz"):
            r = self.num(w, n)
            for i in range(n) if op == "ctlz" else reversed(range(n)):
                r = self.mk(K.ITE, self.true(self.cut(x, i, 1)), self.num(w, n - 1 - i if op == "ctlz" else i), r)
            return r
        if op in ("bswap", "bitreverse"):
            size = 8 if op == "bswap" else 1
            return self.joined([self.cut(x, i, size) for i in reversed(range(0, n, size))])
        if op in ("fshl", "fshr"):
            by = self.mk(K.BV_UREM, a[2], self.num(w, w)) if w & w - 1 or w > 1 else self.num(w, 0)
            wide = self.mk(K.BV_SHL if op == "fshl" else K.BV_SHR, self.mk(K.BV_CONCAT, x, y), self.widen(by, 2 * w))
            return self.cut(wide, w if op == "fshl" else 0, w)
        raise NotImplementedError(op)

    def function(self, name, a, result):
        """An unknown function of numbers (or bits, for sitofp and uitofp)."""
        if name not in self.functions:
            self.functions[name] = self.t.mk_const(self.t.mk_fun_sort([x.sort() for x in a], result), name)
        return self.mk(K.APPLY, self.functions[name], *a)

    def may(self, name, op, w, x, result):
        """An unknown function that stands for what is open about an operation (see OPEN): each node has one of its own. A formula says what
        nodes give, so it goes with the node that has the same operands. One that no node has can go either way."""
        if self.who is not None:
            return self.function(f"{name}@{self.who}", x, result)
        r = self.function(name, x, result)
        if (op, w) not in self.takers:
            self.takers[op, w] = [(j, [self.number(self.node(k)) for k in n["a"]]) for j, n in enumerate(self.nodes) if (n["op"], n["w"]) == (op, w)]
        some = self.takers[op, w]
        for j, y in some:
            if all(p.id() == q.id() for p, q in zip(x, y)):
                return self.function(f"{name}@{j}", x, result)
        for j, y in reversed(some[:FEW]):
            r = self.mk(K.ITE, self.mk(K.AND, *(self.mk(K.EQUAL, p, q) for p, q in zip(x, y))), self.function(f"{name}@{j}", x, result), r)
        return r

    def ieee(self, op, w, a, pred, exact):
        if op == "fcmp":
            x, y = self.number(a[0]), self.number(a[1])
            unordered = self.mk(K.OR, self.mk(K.FP_IS_NAN, x), self.mk(K.FP_IS_NAN, y))
            if pred in ("ord", "uno"):
                t = unordered if pred == "uno" else self.mk(K.NOT, unordered)
            elif pred[1:] == "ne":
                t = self.mk(K.NOT, self.mk(K.FP_EQUAL, x, y))
                t = t if pred == "une" else self.mk(K.AND, t, self.mk(K.NOT, unordered))
            else:
                t = self.mk(self.ORDER[pred[1:]], x, y)
                t = self.mk(K.OR, unordered, t) if pred[0] == "u" else t
            return self.Value(1, self.bit(t))
        if op in SIGN:
            top, known = self.num(w, 1 << w - 1), a[0].number is not None
            rest = lambda: self.mk(K.BV_AND, self.bits(a[0]), self.mk(K.BV_NOT, top))  # noqa: E731
            free = a[0].free
            if self.lemmas > 1 and op != "copysign" and a[0].minus is not None:
                self.used.add("-(-x) is x" if op == "fneg" else "|-x| is |x|")
                return a[0].minus if op == "fneg" else self.ieee(op, w, [a[0].minus], pred, exact)
            if op == "fneg":
                r = lambda: self.mk(K.BV_XOR, self.bits(a[0]), top)  # noqa: E731
                v = self.Value(w, None, self.mk(K.FP_NEG, a[0].number), free, a[0].tainted, a[0].loose, r) if known else self.of_bits(w, r(), *a, free=free)
                v.minus = a[0]
                return v
            if op == "fabs":
                r, free = rest, None if free is None else self.mk(K.BV_AND, free, self.mk(K.BV_NOT, top))
                return self.Value(w, None, self.mk(K.FP_ABS, a[0].number), free, a[0].tainted, False, r) if known else self.of_bits(w, r(), *a, free=free)
            else:
                r, sign = self.mk(K.BV_OR, rest(), self.mk(K.BV_AND, self.bits(a[1]), top)), a[1].free
                if free is not None or sign is not None:
                    free, sign = (self.num(w, 0) if s is None else s for s in (free, sign))
                    free = self.mk(K.BV_OR, self.mk(K.BV_AND, free, self.mk(K.BV_NOT, top)), self.mk(K.BV_AND, sign, top))
                if a[0].tainted and a[1].tainted:
                    free = None  # the sign could come from the NaN whose payload this is
            return self.of_bits(w, r, *a, free=free)
        if op in CHOOSE:
            return self.computed(w, self.extreme(op, w, self.number(a[0]), self.number(a[1])))
        result = self.sort(w) if op in TO_INT else self.t.mk_fp_sort(*FORMAT[w])
        x = [self.bits(v) if op in ("sitofp", "uitofp") else self.number(v) for v in a]
        name = f"{op}.{a[0].w}.{w}"
        if not exact or op in NEVER_EXACT:
            flip = False
            if self.lemmas > 1 and op in ("fadd", "fsub", "fmul", "fdiv", "fma"):
                op, x, flip = self.normal(op, w, a)
                name = f"{op}.{w}.{w}"
            r = x[0] if op == "copy" else self.may(name, op, w, x, result) if op in OPEN else self.function(name, x, result)
            if self.lemmas and op != "copy":  # that one says itself what it is
                self.classify(op, w, x, r)
            r = self.mk(K.FP_NEG, r) if flip else r
            if op in ("sitofp", "uitofp"):  # an integer is a number
                self.know(r, self.mk(K.NOT, self.mk(K.FP_IS_NAN, r)))
        elif op in self.ROUNDED:
            r = self.mk(self.ROUNDED[op], self.rm(), *x)
        elif op == "fmuladd":  # one rounding or two, nobody says which
            once = self.may("fused?" + name, op, w, x, self.t.mk_bool_sort())
            r = self.mk(K.ITE, once, self.mk(K.FP_FMA, self.rm(), *x), self.mk(K.FP_ADD, self.rm(), self.mk(K.FP_MUL, self.rm(), x[0], x[1]), x[2]))
        elif op in self.NEAREST:
            r = self.mk(K.FP_RTI, self.rm(self.NEAREST[op]), x[0])
        elif op in ("fpext", "fptrunc"):
            r = self.mk(K.FP_TO_FP_FROM_FP, self.rm(), x[0], i=FORMAT[w])
        elif op in ("sitofp", "uitofp"):
            r = self.mk(K.FP_TO_FP_FROM_SBV if op == "sitofp" else K.FP_TO_FP_FROM_UBV, self.rm(), x[0], i=FORMAT[w])
        else:
            r = self.to_integer(op, w, x[0], a[0].w, name)
        if exact and self.lemmas:
            self.classify(op, w, x, r)
        return self.Value(w, r) if op in TO_INT else self.Value(w, None, r) if op in ("sitofp", "uitofp") else self.computed(w, r)

    def normal(self, op, w, a):
        """(operator, numbers, is the result negated): the one way to write everything that the lemmas say is equal to this."""
        inside, signs = [], []
        for v in a:
            flip = False
            while v.minus is not None:
                v, flip = v.minus, not flip
            inside.append(v)
            signs.append(flip)
        op, x, out, used = one_way(op, w, signs, lambda i: self.constant(inside[i]), self.numbers)
        self.used |= used

        def number(v):
            if type(v) is int:
                return self.number(inside[v])
            return self.number(self.of_bits(w, self.num(w, v[2]))) if v[0] == "const" else self.mk(K.FP_NEG, number(v[2]))
        x = [number(v) for v in x]
        if self.alone and self.numbers and op in COMMUTES and x[0].id() > x[1].id():
            self.used.add(COMMUTES[op])
            x[:2] = x[1], x[0]
        return op, x, out

    def classify(self, op, w, x, r):
        """States when the result r of an operation is a NaN, and which sign it has if it is none."""
        nan, neg, inf, zero = (lambda t, k=k: self.mk(k, t) for k in (K.FP_IS_NAN, K.FP_IS_NEG, K.FP_IS_INF, K.FP_IS_ZERO))
        same, both, some, no = (lambda *t, k=k: self.mk(k, *t) for k in (K.EQUAL, K.AND, K.OR, K.NOT))
        if op in ("sitofp", "uitofp"):
            nothing = self.num(x[0].sort().bv_size(), 0)
            out = [no(nan(r)), same(zero(r), same(x[0], nothing)), same(neg(r), self.mk(K.BV_SLT, x[0], nothing)) if op == "sitofp" else no(neg(r))]
        elif op in self.NEAREST or op in ("fpext", "fptrunc"):
            out = [same(nan(r), nan(x[0])), same(neg(r), neg(x[0]))] + ([] if op == "fptrunc" else [same(inf(r), inf(x[0]))])
        elif op == "sqrt":
            out = [same(nan(r), some(nan(x[0]), both(neg(x[0]), no(zero(x[0]))))), some(nan(r), same(neg(r), neg(x[0])))]
        elif op in ("fadd", "fsub", "fmul", "fdiv"):
            a, b = x
            apart = self.mk(K.DISTINCT, neg(a), neg(b))
            if op in ("fmul", "fdiv"):
                bad = some(both(zero(a), inf(b)), both(inf(a), zero(b))) if op == "fmul" else some(both(zero(a), zero(b)), both(inf(a), inf(b)))
                sign = same(neg(r), apart)
            else:
                alike = no(apart) if op == "fadd" else apart
                bad = both(inf(a), inf(b), no(alike))
                sign = some(no(alike), same(neg(r), neg(a)))
            out = [same(nan(r), some(nan(a), nan(b), bad)), some(nan(r), sign)]
        else:
            return
        self.used.add(f"class of {op}")
        self.know(r, *out)

    def to_integer(self, op, w, x, got, name):
        signed, whole = "tosi" in op, self.mk(K.FP_RTI, self.rm(RM.RTZ), x)
        k, zero = w - 1 if signed else w, self.real(self.num(got, 0), got)
        # 2^k is the first number too large. A format that does not reach it has only infinity up there.
        high = self.mk(K.FP_LT, whole, self.power(k, got)) if k < 1 << FORMAT[got][0] - 1 else self.mk(K.NOT, self.mk(K.AND, self.mk(K.FP_IS_INF, x), self.mk(K.FP_IS_POS, x)))
        if not signed:
            low = self.mk(K.FP_GEQ, whole, zero)
        elif k < 1 << FORMAT[got][0] - 1:
            low = self.mk(K.FP_GEQ, whole, self.mk(K.FP_NEG, self.power(k, got)))
        else:
            low = self.mk(K.NOT, self.mk(K.AND, self.mk(K.FP_IS_INF, x), self.mk(K.FP_IS_NEG, x)))
        nan = self.mk(K.FP_IS_NAN, x)
        r = self.mk(K.FP_TO_SBV if signed else K.FP_TO_UBV, self.rm(RM.RTZ), x, i=(w,))
        if op.endswith("_sat"):
            top, bottom = self.num(w, (1 << k) - 1), self.num(w, 1 << w - 1 if signed else 0)
            return self.mk(K.ITE, nan, self.num(w, 0), self.mk(K.ITE, self.mk(K.NOT, high), top, self.mk(K.ITE, self.mk(K.NOT, low), bottom, r)))
        fits = self.mk(K.AND, self.mk(K.NOT, nan), high, low)
        return self.mk(K.ITE, fits, r, self.function("poison." + name, [x], self.sort(w)))

    def extreme(self, op, w, x, y):
        less = K.FP_LT if op.startswith("min") else K.FP_GT
        nx, ny = self.mk(K.FP_IS_NAN, x), self.mk(K.FP_IS_NAN, y)
        # equal numbers are the same number, or two zeros: then the sign decides
        first = self.mk(K.FP_IS_NEG if op.startswith("min") else K.FP_IS_POS, x)
        if op in ("minnum", "maxnum"):  # either zero
            first = self.may(f"{op}.zero.{w}", op, w, [x, y], self.t.mk_bool_sort())
        r = self.mk(K.ITE, self.mk(less, x, y), x, self.mk(K.ITE, self.mk(less, y, x), y, self.mk(K.ITE, first, x, y)))
        nan = self.t.mk_fp_nan(self.t.mk_fp_sort(*FORMAT[w]))
        if op in ("minimum", "maximum"):
            return self.mk(K.ITE, self.mk(K.OR, nx, ny), nan, r)
        one_nan = self.mk(K.ITE, nx, y, x)
        if op in ("minnum", "maxnum"):  # with a signaling NaN the result may be a NaN as well
            one_nan = self.mk(K.ITE, self.may(f"{op}.nan.{w}", op, w, [x, y], self.t.mk_bool_sort()), one_nan, nan)
        return self.mk(K.ITE, self.mk(K.OR, nx, ny), one_nan, r)

    # questions
    def differ(self, x, lo, f):
        """The lane of x from bit lo on is not the value f."""
        x = self.slice(x, lo, f.w)
        self.agnostic |= x.free is not None and f.free is not None
        if x.loose and f.loose:
            return self.mk(K.DISTINCT, self.number(x), self.number(f))  # two results of arithmetic: equal, or a NaN each
        off = self.mk(K.BV_XOR, self.bits(x), self.bits(f))
        if x.free is not None and f.free is not None:
            off = self.mk(K.BV_AND, off, self.mk(K.BV_NOT, self.mk(K.BV_AND, x.free, f.free)))
        return self.mk(K.DISTINCT, off, self.num(f.w, 0))

    def is_bit(self, v, value):
        return self.mk(K.EQUAL, self.bits(v), self.num(1, value))

    def invariant(self, v, kind):
        x = self.number(v)
        nan = self.mk(K.FP_IS_NAN, x)
        return self.mk(K.NOT, nan) if kind == "not nan" else self.mk(K.OR, nan, self.mk(K.FP_GEQ, x, self.real(self.num(v.w, 0), v.w)))

    def facts(self, turn=True):
        """What holds on entry, and with `turn` what holds in every turn: all of it was proved or is LLVM's word."""
        c, out = self.c, []
        fn = c.get("function", {})
        true = lambda i: self.true(self.bits(self.node(i)))  # noqa: E731

        def within(v, r):
            lo, hi = int(r[0]), int(r[1])
            return self.mk(K.BV_ULT, self.mk(K.BV_SUB, self.bits(v), self.num(v.w, lo)), self.num(v.w, hi - lo))
        out += [true(i) for i in c["body"]["entry_conditions"]]
        if c["kind"] == "loop" and fn.get("complete") and fn["enter"] is not None:
            out.append(true(fn["enter"]))
        given = c.get("args") or fn.get("args", ())
        for j, n in enumerate(self.nodes):
            if n["op"] == "arg":
                if n["x"] >= len(given):
                    continue
                a, v = given[n["x"]], self.node(j)
                out += [within(v, a["range"])] if "range" in a else []
                out += [self.mk(K.DISTINCT, self.bits(v), self.num(v.w, 0))] if a["nonnull"] else []
        out += [within(self.node(v["node"]), v["range"]) for v in c.get("live_ins", ()) if "range" in v]
        if not turn:
            return out
        for i, g in c["body"]["no_poison_facts"]:
            out += [self.mk(K.IMPLIES, true(g), f) for f in self.kept(i, self.nodes[i])]
        out += [self.mk(K.IMPLIES, true(g), true(i)) for i, g in c["body"]["assumes"]]
        if c["kind"] != "loop":
            return out
        turn = self.turn()
        for p in c["body"]["phis"]:
            if p["affine"]:
                phi, start, step = (self.node(p[k] if k == "node" else p["affine"][k]) for k in ("node", "start", "step"))
                k = self.cut(turn, 0, phi.w) if phi.w <= 64 else self.widen(turn, phi.w)
                out.append(self.mk(K.EQUAL, self.bits(phi), self.mk(K.BV_ADD, self.bits(start), self.mk(K.BV_MUL, k, self.bits(step)))))
        for x in c["trip"]["counted_exits"]:
            if x["requires"] is None and self.nodes[x["count"]]["w"] <= 64:
                out.append(self.mk(K.BV_ULE, turn, self.widen(self.bits(self.node(x["count"])), 64)))
        return out

    def turn(self):
        x = next((j for j, n in enumerate(self.nodes) if n["op"] == "iter" and n["w"] == 64), None)
        return self.bits(self.node(x)) if x is not None else self.inputs.get("turn") or self.unknown(64, "turn")

    def kept(self, i, n):
        """What the flags of a node promise, for those flags that are used here."""
        a, w, out = [self.node(j) for j in n["a"]], n["w"], []
        for flag in n.get("fmf", ()) if n["op"] in schema.IEEE else ():
            test = {"nnan": K.FP_IS_NAN, "ninf": K.FP_IS_INF}.get(flag)
            if test and n["op"] in ARITHMETIC:
                out += [self.mk(K.NOT, self.mk(test, self.number(v))) for v in (*a, self.node(i))]
        if n["op"] in schema.IEEE:
            return out
        b = [self.bits(v) for v in a]
        for flag in n.get("f", ()):
            if n["op"] in ("add", "sub", "mul") and flag in ("nuw", "nsw"):
                over = {"add": (K.BV_UADD_OVERFLOW, K.BV_SADD_OVERFLOW), "sub": (K.BV_USUB_OVERFLOW, K.BV_SSUB_OVERFLOW), "mul": (K.BV_UMUL_OVERFLOW, K.BV_SMUL_OVERFLOW)}[n["op"]]
                out.append(self.mk(K.NOT, self.mk(over[flag == "nsw"], *b)))
            elif n["op"] == "gep" and flag == "nuw":
                out.append(self.mk(K.NOT, self.mk(K.BV_UADD_OVERFLOW, *b)))
            elif n["op"] == "zext" and flag == "nneg":
                out.append(self.mk(K.BV_SGE, b[0], self.num(a[0].w, 0)))
            elif n["op"] == "or" and flag == "disjoint":
                out.append(self.mk(K.EQUAL, self.mk(K.BV_AND, *b), self.num(w, 0)))
        return out

    def any_of(self, ts):
        return self.mk(K.OR, *ts) if len(ts) > 1 else ts[0]

    def all_of(self, ts):
        return self.mk(K.AND, *ts) if len(ts) > 1 else ts[0]

    def no(self, t):
        return self.mk(K.NOT, t)

    ANSWERS = {bitwuzla.Result.SAT: "sat", bitwuzla.Result.UNSAT: "unsat"}

    def posed(self, asserts, limit, model=False):
        """A solver that has been told all of it, and not been asked yet."""
        o = bitwuzla.Options()
        o.set(bitwuzla.Option.TIME_LIMIT_PER, limit)
        o.set(bitwuzla.Option.PRODUCE_MODELS, model)
        s = bitwuzla.Bitwuzla(self.t, o)
        for t in (*asserts, *self.about(asserts)):
            s.assert_formula(t)
        return s

    def ask(self, asserts, limit, model=False):
        """'unsat', 'sat' or 'unknown', and with `model` the inputs of a run that shows it."""
        s = self.posed(asserts, limit, model)
        r = self.ANSWERS.get(s.check_sat(), "unknown")
        return r, {k: int(s.get_value(t).value(10)) for k, t in self.inputs.items()} if model and r == "sat" else None


# -- the question for Z3 ---------------------------------------------------------------------------------------

class Pattern(tuple):
    """What OnZ3 knows about a number that was computed: (bits, unspecified bits, depends on them), the number itself, and
    whether it can be any NaN if it is one."""

    def __new__(cls, three, number, loose):
        self = super().__new__(cls, three)
        self.number, self.loose = number, loose
        return self


class Row(tuple):
    """The same three for a pattern made of `lanes`, highest first as z3.Concat has them."""

    def __new__(cls, lanes):
        zero = lambda v: z3.BitVecVal(0, v[0].size()) if v[1] is None else v[1]  # noqa: E731
        self = super().__new__(cls, (z3.Concat(*(v[0] for v in lanes)), None if all(v[1] is None for v in lanes) else z3.Concat(*map(zero, lanes)), any(v[2] for v in lanes)))
        self.lanes = lanes
        return self


class OnZ3:
    """Everything is a pattern of bits. A number is a pattern in which every NaN is the same one, and comparisons and signs
    are done on the pattern. Only what comes out of a real rounding operation is a floating-point term of Z3, and stays one
    through signs, choices, comparisons and the next operation: `native` knows which pattern stands for which term. Its bits
    are taken where the program looks at bits."""
    name = "z3"
    numbers, alone = True, True  # as for OnBitwuzla
    TESTS = {"eq": lambda x, y: x == y, "ne": lambda x, y: x != y, "ult": z3.ULT, "ule": z3.ULE, "ugt": z3.UGT, "uge": z3.UGE,
             "slt": lambda x, y: x < y, "sle": lambda x, y: x <= y, "sgt": lambda x, y: x > y, "sge": lambda x, y: x >= y}
    PLAIN = {"add": lambda x, y: x + y, "gep": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y, "udiv": z3.UDiv, "urem": z3.URem, "sdiv": lambda x, y: x / y,
             "srem": z3.SRem, "and": lambda x, y: x & y, "or": lambda x, y: x | y, "xor": lambda x, y: x ^ y, "shl": lambda x, y: x << y, "lshr": z3.LShR, "ashr": lambda x, y: x >> y}

    def __init__(self, contract=None, exact=(), lemmas=0):
        self.contract, self.exact, self.unsure = contract, exact, schema.unsure(contract) if contract else ()
        self.known, self.given, self.names, self.fresh, self.seen = {}, [], {}, 0, {}
        self.lemmas, self.used, self.agnostic = lemmas, set(), False
        self.native, self.opposite = {}, {}  # id of a pattern -> (pattern, its term), id of a value -> (value, the one with the other sign)
        self.shared = {}  # see `where`
        self.mine, self.alike = None, {}  # the node whose meaning is worked out, and (operator, width) -> the nodes with it: see `left_open`

    # patterns
    @staticmethod
    def layout(w):
        """(bits of the fraction, pattern of infinity, the NaN that stands for all, sign bit)"""
        e, p = FORMAT[w]
        inf = (1 << e) - 1 << p - 1
        return p - 1, inf, inf | 1 << p - 2, 1 << w - 1

    def magnitude(self, x):
        return x & ((1 << x.size() - 1) - 1)

    def term(self, x):
        """The floating-point term that a number stands for, None if it did not come out of a real operation."""
        return self.native[x.get_id()][1] if x.get_id() in self.native else None

    def as_float(self, x):
        r = self.term(x)
        return z3.fpBVToFP(x, z3.FPSort(*FORMAT[x.size()])) if r is None else r

    def standing_for(self, r, x):
        """x, the pattern of the floating-point term r."""
        self.native[x.get_id()] = x, r
        return x

    def is_nan(self, x):
        r = self.term(x)
        return z3.UGT(self.magnitude(x), z3.BitVecVal(self.layout(x.size())[1], x.size())) if r is None else z3.fpIsNaN(r)

    def negative(self, x):
        r = self.term(x)
        return z3.Extract(x.size() - 1, x.size() - 1, x) == 1 if r is None else z3.fpIsNegative(r)

    def is_inf(self, x):
        r = self.term(x)
        return self.magnitude(x) == z3.BitVecVal(self.layout(x.size())[1], x.size()) if r is None else z3.fpIsInf(r)

    def no_size(self, x):
        r = self.term(x)
        return self.magnitude(x) == 0 if r is None else z3.fpIsZero(r)

    def number(self, x):
        return z3.If(self.is_nan(x), z3.BitVecVal(self.layout(x.size())[2], x.size()), x)

    def read(self, v):
        """A value as a number."""
        return v.number if isinstance(v, Pattern) else self.number(v[0])

    def below(self, x, y):
        """x < y for two that are no NaN. Patterns with the same sign are in the order of the numbers, or the reverse."""
        both_zero = self.magnitude(x | y) == 0
        return z3.And(z3.Not(both_zero), z3.If(self.negative(x), z3.Or(z3.Not(self.negative(y)), z3.ULT(y, x)), z3.And(z3.Not(self.negative(y)), z3.ULT(x, y))))

    def symbol(self, w, name=None):
        self.fresh += 1
        s = z3.BitVec(name or f"any!{self.fresh}", w)
        if name:
            self.names[name] = s
        return s

    # lanes
    @staticmethod
    def lanes(v):
        return v.lanes if isinstance(v, Row) else [v]

    def row(self, *values):
        lanes = [x for v in values for x in self.lanes(v)]
        return lanes[0] if len(lanes) == 1 else Row(lanes)

    def nothing(self, w):
        return z3.BitVecVal(0, w), None, False

    def out_of(self, v, hi, lo):
        """Bits hi to lo, both included."""
        size = v[0].size()
        if (hi, lo) == (size - 1, 0):
            return v
        if not isinstance(v, Row):
            return z3.simplify(z3.Extract(hi, lo, v[0])), None if v[1] is None else z3.Extract(hi, lo, v[1]), v[2]
        out, top = [], size - 1
        for x in v.lanes:
            low = top - x[0].size() + 1
            if low <= hi and lo <= top:
                out.append(self.out_of(x, min(hi, top) - low, max(lo, low) - low))
            top = low - 1
        return self.row(*out)

    def side_by_side(self, x, y):
        cuts = set()
        for v in (x, y):
            low = v[0].size()
            for lane in self.lanes(v):
                low -= lane[0].size()
                cuts.add(low)
        cuts, top, out = sorted(cuts, reverse=True), x[0].size() - 1, []
        for low in cuts:
            out.append((self.out_of(x, top, low), self.out_of(y, top, low)))
            top = low - 1
        return out

    @staticmethod
    def is_zero(v):
        return z3.is_bv_value(v[0]) and v[0].as_long() == 0

    def moved(self, op, w, a):
        """The result if the operation only moves bits around, else None."""
        size = a[0][0].size()
        if op == "trunc":
            return self.out_of(a[0], w - 1, 0)
        if op == "zext":
            return self.row(self.nothing(w - size), a[0])
        if op in ("shl", "lshr"):
            by = z3.simplify(a[1][0])
            if not z3.is_bv_value(by):
                return None
            by = by.as_long()
            if by == 0 or by >= w:
                return self.nothing(w) if by else a[0]
            return self.row(self.out_of(a[0], w - 1 - by, 0), self.nothing(by)) if op == "shl" else self.row(self.nothing(by), self.out_of(a[0], w - 1, by))
        if op == "ite" and (isinstance(a[1], Row) or isinstance(a[2], Row)):
            return self.row(*(self.apply("ite", x[0].size(), [a[0], x, y], None, False) for x, y in self.side_by_side(a[1], a[2])))
        if op in ("or", "xor") and (isinstance(a[0], Row) or isinstance(a[1], Row)):
            lanes = self.side_by_side(*a)
            if all(self.is_zero(x) or self.is_zero(y) for x, y in lanes):
                return self.row(*(y if self.is_zero(x) else x for x, y in lanes))
        return None

    def one_bit(self, t):
        return z3.If(t, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))

    def result(self, number):
        """(bits, unspecified bits, depends on them) of a computed number: a NaN gets a pattern that nobody knows."""
        w, some = number.size(), self.symbol(number.size())
        fraction, inf, _, _ = self.layout(w)
        some = some | inf | z3.If(z3.Extract(fraction - 1, 0, some) == 0, z3.BitVecVal(1, w), z3.BitVecVal(0, w))  # all of them, and nothing else
        nan = self.is_nan(number)
        return Pattern((z3.If(nan, some, number), z3.If(nan, z3.BitVecVal(-1, w), z3.BitVecVal(0, w)), True), number, True)

    # a value is (bits, unspecified bits or None, does it depend on the bits of an unspecified NaN)
    def node(self, i):
        c = self.contract
        order, todo = set(), [i]
        while todo:  # everything below i that is not known yet, then from the leaves up
            j = todo.pop()
            if j in self.known or j in order:
                continue
            order.add(j)
            n = c["body"]["nodes"][j]
            todo += n.get("a", [])
            if n["op"] == "livein":
                d = c["live_ins"][n["x"]]["def"]
                todo += [] if d is None else [d]
        waiting = sorted(order, key=lambda j: (c["body"]["nodes"][j]["op"] == "livein", j))
        while waiting:
            later = []
            for j in waiting:
                n = c["body"]["nodes"][j]
                needs = list(n.get("a", []))
                if n["op"] == "livein" and c["live_ins"][n["x"]]["def"] is not None:
                    needs = [c["live_ins"][n["x"]]["def"]]
                if all(k in self.known for k in needs):
                    self.known[j] = self.meaning(j, n, [self.known[k] for k in needs])
                else:
                    later.append(j)
            if len(later) == len(waiting):
                raise Refused("nodes that define each other")
            waiting = later
        return self.known[i]

    def meaning(self, j, n, a):
        op, w = n["op"], n["w"]
        if op == "const":
            return z3.BitVecVal(int(n["v"]), w), None, False
        if op == "livein" and a:
            return a[0]
        if op == "freeze" and j not in self.unsure:
            return a[0]
        if "a" not in n or op == "freeze":
            own = op in ("undef", "call_exit", "call_out", "loopout", "freeze")  # one of its own for each node
            name = f"{op}{j}" if own else f"{op}{n.get('x', '')}"
            return self.names.get(name, None) if name in self.names else self.symbol(w, name), None, False
        self.mine = j
        try:
            return self.apply(op, w, a, n.get("pred"), self.exact is True or j in self.exact)
        except NotImplementedError:
            return self.symbol(w), None, any(x[2] for x in a)
        finally:
            self.mine = None

    def formula(self, f, acc=None):
        key = id(f), None if acc is None else id(acc)
        if key in self.seen:
            return self.seen[key][0]
        kind, inner = f[0], parts(f)
        if kind == "node":
            v = self.node(f[1])
        elif kind == "acc":
            v = acc
        elif kind == "const":
            v = z3.BitVecVal(f[2], f[1]), None, False
        elif kind == "in":
            v = self.names[f[2]] if f[2] in self.names else self.symbol(f[1], f[2]), None, False
        elif kind == "fold":
            v = self.formula(inner[0], acc)
            for step in inner[1:]:
                v = self.formula(step, v)
        elif kind == "bits":
            v = self.out_of(self.formula(inner[0], acc), f[2] + f[1] - 1, f[2])
        elif kind == "concat":
            v = self.row(*[self.formula(x, acc) for x in inner][::-1])
        elif kind in SELECT:
            p, q = (self.formula(x, acc) for x in inner)
            x, y = self.read(p), self.read(q)
            test = z3.And(z3.Not(self.is_nan(x)), z3.Not(self.is_nan(y)), self.below(x, y) if kind == "xmin" else self.below(y, x))
            v = self.either(test, p, q)
        else:
            try:
                v = self.apply(kind, f[1], [self.formula(x, acc) for x in inner], f[2] if kind == "fcmp" else None, self.exact is True)
            except NotImplementedError:
                raise Refused(f"{kind} has no meaning here")
        self.seen[key] = v, f, acc
        return v

    def either(self, test, p, q):
        zero = z3.BitVecVal(0, p[0].size())
        free = None if p[1] is None and q[1] is None else z3.If(test, zero if p[1] is None else p[1], zero if q[1] is None else q[1])
        three = z3.If(test, p[0], q[0]), free, p[2] or q[2]
        if not isinstance(p, Pattern) and not isinstance(q, Pattern):
            return three
        x, y = self.read(p), self.read(q)
        number = z3.If(test, x, y)
        if self.term(x) is not None or self.term(y) is not None:
            self.standing_for(z3.If(test, self.as_float(x), self.as_float(y)), number)
        return Pattern(three, number, getattr(p, "loose", False) and getattr(q, "loose", False))

    def apply(self, op, w, a, pred, exact):
        x = a[0][0]
        if op == "fcmp":
            return self.one_bit(self.compare(pred, self.read(a[0]), self.read(a[1]))), None, False
        if op in ("fneg", "fabs", "copysign"):
            before = self.opposite.get(id(a[0])) if self.lemmas > 1 and op != "copysign" else None
            if before:
                self.used.add("-(-x) is x" if op == "fneg" else "|-x| is |x|")
                return before[1] if op == "fneg" else self.apply(op, w, [before[1]], pred, exact)
            v = self.signs(op, w, a)
            if op == "fneg":
                self.opposite[id(v)] = v, a[0]
            return v
        if op in CHOOSE:
            return self.result(self.extreme(op, self.read(a[0]), self.read(a[1])))
        if op in schema.IEEE:
            r = self.rounded(op, w, a, exact)
            if op in TO_INT:
                return r, None, False
            if op in ("sitofp", "uitofp"):
                return (r, None, False) if self.term(r) is None else Pattern((r, None, False), r, False)
            return self.result(r)
        if op == "freeze":  # only `meaning` can say what it gives
            raise NotImplementedError
        tainted = any(v[2] for v in a)
        r = self.moved(op, w, a)
        if r is not None:
            return r
        if op == "ite":
            v = self.either(x == 1, a[1], a[2])
            if not a[0][2]:
                return v
            return Pattern((v[0], None, True), v.number, False) if isinstance(v, Pattern) else (v[0], None, True)
        return self.whole(op, w, [v[0] for v in a]), self.unspecified(op, w, a), tainted

    def unspecified(self, op, w, a):
        """Which bits of an integer operation are unspecified. Known for what works bit by bit, else none are."""
        if all(v[1] is None for v in a):
            return None
        free = [z3.BitVecVal(0, v[0].size()) if v[1] is None else v[1] for v in a]
        number = z3.simplify(a[1][0]).as_long() if len(a) == 2 and z3.is_bv_value(z3.simplify(a[1][0])) else None
        if op == "not" or op == "xor" and number is not None:
            return free[0]
        if op in ("or", "xor"):
            return free[0] & ~free[1] & ~a[1][0] | free[1] & ~free[0] & ~a[0][0]
        if op == "and":
            return free[0] & ~free[1] & a[1][0] | free[1] & ~free[0] & a[0][0]
        return None

    def whole(self, op, w, a):
        """Integer operators."""
        x, y, n = a[0], a[1] if len(a) > 1 else None, a[0].size()
        if op in self.PLAIN:
            return self.PLAIN[op](x, y)
        if op in self.TESTS:
            return self.one_bit(self.TESTS[op](x, y))
        if op == "not":
            return ~x
        if op == "sext":
            return z3.SignExt(w - n, x)
        if op in ("umin", "umax", "smin", "smax"):
            less = z3.ULT(x, y) if op[0] == "u" else x < y
            return z3.If(less, x, y) if op[1:] == "min" else z3.If(less, y, x)
        if op == "abs":
            return z3.If(x < 0, -x, x)
        if op.endswith("_ov") or op in ("uadd_sat", "usub_sat", "sadd_sat", "ssub_sat"):  # with enough bits nothing overflows
            wide = 2 * n if "mul" in op else n + 1
            more = (lambda t: z3.SignExt(wide - n, t)) if op[0] == "s" else (lambda t: z3.ZeroExt(wide - n, t))
            r = {"add": lambda p, q: p + q, "sub": lambda p, q: p - q, "mul": lambda p, q: p * q}[op[1:4]](more(x), more(y))
            low = z3.Extract(n - 1, 0, r)
            if op.endswith("_ov"):
                return self.one_bit(more(low) != r)
            if op[0] == "u":
                return z3.If(more(low) != r, z3.BitVecVal(-1 if op == "uadd_sat" else 0, n), low)
            return z3.If(more(low) != r, z3.If(r < 0, z3.BitVecVal(1 << n - 1, n), z3.BitVecVal((1 << n - 1) - 1, n)), low)
        if op == "ctpop":
            size = max(w, 9)
            return z3.Extract(w - 1, 0, sum((z3.ZeroExt(size - 1, z3.Extract(i, i, x)) for i in range(1, n)), z3.ZeroExt(size - 1, z3.Extract(0, 0, x))))
        if op == "cttz":
            r = z3.BitVecVal(n, w)
            for i in range(n - 1, -1, -1):
                r = z3.If(z3.Extract(i, i, x) == 1, z3.BitVecVal(i, w), r)
            return r
        if op == "ctlz":
            r = z3.BitVecVal(n, w)
            for i in range(n):
                r = z3.If(z3.Extract(i, i, x) == 1, z3.BitVecVal(n - 1 - i, w), r)
            return r
        if op in ("bswap", "bitreverse"):
            k = 8 if op == "bswap" else 1
            return z3.Concat(*(z3.Extract(i + k - 1, i, x) for i in range(0, n, k))) if n > k else x
        if op in ("fshl", "fshr") and w > 1:
            by = z3.ZeroExt(w, z3.URem(a[2], z3.BitVecVal(w, w)))
            both = z3.Concat(x, y)
            return z3.Extract(2 * w - 1, w, both << by) if op == "fshl" else z3.Extract(w - 1, 0, z3.LShR(both, by))
        raise NotImplementedError(op)

    def compare(self, pred, x, y):
        unordered = z3.Or(self.is_nan(x), self.is_nan(y))
        if pred == "uno" or pred == "ord":
            return unordered if pred == "uno" else z3.Not(unordered)
        if self.term(x) is not None or self.term(y) is not None:
            p, q = self.as_float(x), self.as_float(y)
            same, less, more = z3.fpEQ(p, q), z3.fpLT(p, q), z3.fpLT(q, p)
        else:
            same, less, more = z3.Or(x == y, self.magnitude(x | y) == 0), self.below(x, y), self.below(y, x)
        holds = {"eq": same, "ne": z3.Not(same), "lt": less, "gt": more, "le": z3.Or(less, same), "ge": z3.Or(more, same)}[pred[1:]]
        return z3.Or(unordered, holds) if pred[0] == "u" else z3.And(z3.Not(unordered), holds)

    def signs(self, op, w, a):
        x, free, tainted = a[0]
        top, low = z3.BitVecVal(1 << w - 1, w), z3.BitVecVal((1 << w - 1) - 1, w)
        if op in ("fneg", "fabs"):
            three = (x ^ top, free, tainted) if op == "fneg" else (x & low, None if free is None else free & low, tainted)
            if not isinstance(a[0], Pattern):
                return three
            return Pattern(three, self.signed(op, a[0].number), op == "fneg" and a[0].loose)
        y, sign, other = a[1]
        if (free is not None or sign is not None) and not (tainted and other):
            zero = z3.BitVecVal(0, w)
            free = (zero if free is None else free) & low | (zero if sign is None else sign) & top
        else:
            free = None
        return x & low | y & top, free, tainted or other

    def signed(self, op, number):
        """-x or |x| of a number."""
        w, r = number.size(), self.term(number)
        x = z3.If(self.is_nan(number), number, number ^ z3.BitVecVal(1 << w - 1, w) if op == "fneg" else number & z3.BitVecVal((1 << w - 1) - 1, w))
        return x if r is None else self.standing_for(z3.fpNeg(r) if op == "fneg" else z3.fpAbs(r), x)

    def unknown(self, name, a, result):
        return z3.Function(name, *(x.sort() for x in a), result)(*a)

    def left_open(self, name, op, a, result):
        """What LLVM decides anew for each instruction (OPEN), as `OnBitwuzla.may`: a function that belongs to the node. Outside of any node
        it is the one of the first node that was given these operands."""
        if self.mine is not None:
            return self.unknown(f"{name}@{self.mine}", a, result)
        key = op, a[0].size()
        if key not in self.alike:
            nodes = self.contract["body"]["nodes"] if self.contract else ()
            self.alike[key] = [(j, [self.read(self.node(k)) for k in n["a"]]) for j, n in enumerate(nodes) if (n["op"], n["w"]) == key]
        for j, given in self.alike[key]:
            if all(x.eq(y) for x, y in zip(a, given)):
                return self.unknown(f"{name}@{j}", a, result)
        out = self.unknown(name, a, result)
        for j, given in self.alike[key][:FEW][::-1]:
            out = z3.If(z3.And(*[x == y for x, y in zip(a, given)]), self.unknown(f"{name}@{j}", a, result), out)
        return out

    def extreme(self, op, x, y):
        w, small = x.size(), op.startswith("min")
        nan = z3.BitVecVal(self.layout(w)[2], w)
        x_first = self.below(x, y) if small else self.below(y, x)
        y_first = self.below(y, x) if small else self.below(x, y)
        tie = self.left_open(f"{op}.zero", op, [x, y], z3.BoolSort()) if op in ("minnum", "maxnum") else self.negative(x) == z3.BoolVal(small)
        r = z3.If(x_first, x, z3.If(y_first, y, z3.If(tie, x, y)))
        some = z3.Or(self.is_nan(x), self.is_nan(y))
        if op in ("minimum", "maximum"):
            return z3.If(some, nan, r)
        other = z3.If(self.is_nan(x), y, x)
        if op in ("minnum", "maxnum"):
            other = z3.If(self.left_open(f"{op}.nan", op, [x, y], z3.BoolSort()), other, nan)
        return z3.If(some, other, r)

    def rounded(self, op, w, values, exact):
        """The number that comes out, for an integer its bits."""
        whole = op in ("sitofp", "uitofp")
        x = [v[0] if whole else self.read(v) for v in values]
        got = x[0].size()
        if not exact or op == "frem":
            flip = False
            if self.lemmas > 1 and op in ("fadd", "fsub", "fmul", "fdiv", "fma"):
                op, x, flip = self.one_spelling(op, w, values)
            if op == "copy":  # `apply` makes any NaN of it if it is one, as of every result
                return self.signed("fneg", x[0]) if flip else x[0]
            r = self.left_open(f"{op}.{got}.{w}", op, x, z3.BitVecSort(w)) if op in OPEN else self.unknown(f"{op}.{got}.{w}", x, z3.BitVecSort(w))
            if op in TO_INT:
                return r
            if whole:  # the only thing known about it here: it is no NaN
                self.given.append(z3.Not(self.is_nan(r)))
            else:
                r = self.number(r)
            if self.lemmas:
                self.state_class(op, w, x, r)
            return self.signed("fneg", r) if flip else r
        if op in TO_INT:
            return self.cut_off(op, w, x[0], f"{op}.{got}.{w}")
        into, near = z3.FPSort(*FORMAT[w]), z3.RNE()
        if whole:
            r = (z3.fpSignedToFP if op == "sitofp" else z3.fpUnsignedToFP)(near, x[0], into)
        else:
            v = [self.as_float(t) for t in x]
            if op in ("fpext", "fptrunc"):
                r = z3.fpFPToFP(near, v[0], into)
            elif op == "fmuladd":
                once = self.left_open("fused?", op, x, z3.BoolSort())
                r = z3.If(once, z3.fpFMA(near, *v), z3.fpAdd(near, z3.fpMul(near, v[0], v[1]), v[2]))
            elif op in ("ffloor", "fceil", "ftrunc", "fround", "froundeven"):
                r = z3.fpRoundToIntegral({"ffloor": z3.RTN(), "fceil": z3.RTP(), "ftrunc": z3.RTZ(), "fround": z3.RNA(), "froundeven": near}[op], v[0])
            else:
                r = {"fadd": z3.fpAdd, "fsub": z3.fpSub, "fmul": z3.fpMul, "fdiv": z3.fpDiv, "sqrt": z3.fpSqrt, "fma": z3.fpFMA}[op](near, *v)
        r = self.standing_for(r, z3.If(z3.fpIsNaN(r), z3.BitVecVal(self.layout(w)[2], w), z3.fpToIEEEBV(r)))
        if self.lemmas:
            self.state_class(op, w, x, r)
        return r

    def one_spelling(self, op, w, values):
        """The operation, its operands and whether the sign of the result is flipped, after everything that the lemmas say is
        the same was written in one way. As `OnBitwuzla.normal`, and written for patterns."""
        inside, signs, bits = [], [], []  # what the operands are without their signs, and that as a number if it is a constant
        for v in values:
            minus = False
            while id(v) in self.opposite:
                v, minus = self.opposite[id(v)][1], not minus
            pattern = z3.simplify(v[0])
            inside.append(v)
            signs.append(minus)
            bits.append(pattern.as_long() if z3.is_bv_value(pattern) else None)
        op, operands, flip, used = one_way(op, w, signs, bits.__getitem__, self.numbers)
        self.used |= used
        read = {}

        def number(v):
            if v not in read:
                read[v] = self.read(inside[v]) if type(v) is int else self.number(z3.BitVecVal(v[2], w)) if v[0] == "const" else self.signed("fneg", number(v[2]))
            return read[v]
        out = [number(v) for v in operands]
        out = [z3.simplify(x) if z3.is_bv_value(z3.simplify(x)) else x for x in out]
        self.native.setdefault("alive", []).append(out)  # so that no other term gets their ids
        if self.alone and self.numbers and op in COMMUTES and out[0].get_id() > out[1].get_id():
            self.used.add(COMMUTES[op])
            out[0], out[1] = out[1], out[0]
        return op, out, flip

    def state_class(self, op, w, x, r):
        """As `OnBitwuzla.classify`: when is r a NaN, and what is its sign if not?"""
        nan, minus = self.is_nan(r), self.negative(r)
        if op in ("sitofp", "uitofp"):
            facts = [z3.Not(nan), self.no_size(r) == (x[0] == 0), minus == (x[0] < 0 if op == "sitofp" else z3.BoolVal(False))]
        elif op in ("ffloor", "fceil", "ftrunc", "fround", "froundeven", "fpext", "fptrunc"):
            facts = [nan == self.is_nan(x[0]), z3.Implies(z3.Not(nan), minus == self.negative(x[0]))]
            if op != "fptrunc":
                facts.append(self.is_inf(r) == self.is_inf(x[0]))
        elif op == "sqrt":
            facts = [nan == z3.Or(self.is_nan(x[0]), z3.And(self.negative(x[0]), z3.Not(self.no_size(x[0])))), z3.Implies(z3.Not(nan), minus == self.negative(x[0]))]
        elif op in ("fadd", "fsub"):
            p, q = self.negative(x[0]), self.negative(x[1])
            q = z3.Not(q) if op == "fsub" else q
            facts = [nan == z3.Or(self.is_nan(x[0]), self.is_nan(x[1]), z3.And(self.is_inf(x[0]), self.is_inf(x[1]), p != q)), z3.Implies(z3.And(z3.Not(nan), p == q), minus == p)]
        elif op in ("fmul", "fdiv"):
            (z, i), (y, j) = ((self.no_size(t), self.is_inf(t)) for t in x)
            clash = z3.Or(z3.And(z, j), z3.And(i, y)) if op == "fmul" else z3.Or(z3.And(z, y), z3.And(i, j))
            facts = [nan == z3.Or(self.is_nan(x[0]), self.is_nan(x[1]), clash), z3.Implies(z3.Not(nan), minus == (self.negative(x[0]) != self.negative(x[1])))]
        else:
            return
        self.used.add(f"class of {op}")
        self.given += facts

    def cut_off(self, op, w, x, name):
        """To an integer, toward zero. Whether it fits is read off the pattern: the size of a number grows with it."""
        got, signed = x.size(), "tosi" in op
        size, negative, nan = self.magnitude(x), self.negative(x), self.is_nan(x)

        def under(limit):  # is |x| < limit? By the pattern of the smallest number that is not
            p, bias = FORMAT[got][1], (1 << FORMAT[got][0] - 1) - 1
            e = limit.bit_length() - 1
            fraction = -(-limit * (1 << p - 1) // (1 << e))
            if fraction == 1 << p:
                fraction, e = fraction >> 1, e + 1
            return z3.ULT(size, z3.BitVecVal(min((e + bias - 1 << p - 1) + fraction, self.layout(got)[1]), got))
        fits_up, fits_down = under(1 << (w - 1 if signed else w)), under((1 << w - 1) + 1 if signed else 1)
        v = self.as_float(x)
        r = z3.fpToSBV(z3.RTZ(), v, z3.BitVecSort(w)) if signed else z3.fpToUBV(z3.RTZ(), v, z3.BitVecSort(w))
        if not signed:
            r = z3.If(negative, z3.BitVecVal(0, w), r)  # -0.5 becomes 0
        fits = z3.And(z3.Not(nan), z3.If(negative, fits_down, fits_up))
        if op.endswith("_sat"):
            lowest, highest = (1 << w - 1, (1 << w - 1) - 1) if signed else (0, (1 << w) - 1)
            return z3.If(nan, z3.BitVecVal(0, w), z3.If(fits, r, z3.If(negative, z3.BitVecVal(lowest, w), z3.BitVecVal(highest, w))))
        return z3.If(fits, r, self.unknown("poison." + name, [x], z3.BitVecSort(w)))

    # questions
    def differ(self, x, lo, f):
        x = self.out_of(x, lo + f[0].size() - 1, lo)
        self.agnostic |= x[1] is not None and f[1] is not None
        if getattr(x, "loose", False) and getattr(f, "loose", False):  # two results of arithmetic: equal, or a NaN each
            p, q = x.number, f.number
            return p != q if self.term(p) is None and self.term(q) is None else self.as_float(p) != self.as_float(q)
        off = x[0] ^ f[0]
        return (off if x[1] is None or f[1] is None else off & ~(x[1] & f[1])) != 0

    def is_bit(self, v, value):
        return v[0] == value

    def invariant(self, v, kind):
        x = v.number if isinstance(v, Pattern) else v[0]
        if kind == "not nan":
            return z3.Not(self.is_nan(x))
        return z3.Or(self.is_nan(x), z3.Not(self.negative(x)), self.no_size(x))

    def facts(self, turn=True):
        c, nodes, out = self.contract, self.contract["body"]["nodes"], []
        loop, function = c["kind"] == "loop", c.get("function", {})
        holds = lambda i: self.node(i)[0] == 1  # noqa: E731
        in_range = lambda x, r: z3.ULT(x - z3.BitVecVal(int(r[0]), x.size()), z3.BitVecVal(int(r[1]) - int(r[0]), x.size()))  # noqa: E731
        for i in c["body"]["entry_conditions"]:
            out.append(holds(i))
        if loop and function.get("complete") and function["enter"] is not None:
            out.append(holds(function["enter"]))
        arguments = c.get("args") or function.get("args", ())
        for i, n in enumerate(nodes):
            if n["op"] == "arg" and n["x"] < len(arguments):
                said = arguments[n["x"]]
                if "range" in said:
                    out.append(in_range(self.node(i)[0], said["range"]))
                if said["nonnull"]:
                    out.append(self.node(i)[0] != 0)
        for v in c.get("live_ins", ()):
            if "range" in v:
                out.append(in_range(self.node(v["node"])[0], v["range"]))
        if turn:
            for i, guard in c["body"]["no_poison_facts"]:
                out += [z3.Implies(holds(guard), t) for t in self.promised(i, nodes[i])]
            for i, guard in c["body"]["assumes"]:
                out.append(z3.Implies(holds(guard), holds(i)))
        if turn and loop:
            k = self.iteration(nodes)
            for p in c["body"]["phis"]:
                if p["affine"]:
                    x, start, step = self.node(p["node"])[0], self.node(p["affine"]["start"])[0], self.node(p["affine"]["step"])[0]
                    n = x.size()
                    out.append(x == start + step * (k if n == 64 else z3.Extract(n - 1, 0, k) if n < 64 else z3.ZeroExt(n - 64, k)))
            for x in c["trip"]["counted_exits"]:
                if x["requires"] is None:
                    count = self.node(x["count"])[0]
                    if count.size() <= 64:
                        out.append(z3.ULE(k, count if count.size() == 64 else z3.ZeroExt(64 - count.size(), count)))
        return out

    def iteration(self, nodes):
        for i, n in enumerate(nodes):
            if n["op"] == "iter" and n["w"] == 64:
                return self.node(i)[0]
        return self.names["turn"] if "turn" in self.names else self.symbol(64, "turn")

    def promised(self, i, n):
        """nuw, nsw, nneg, disjoint, nnan and ninf. A flag that is not read here is one fact less."""
        out, a = [], [self.node(j)[0] for j in n["a"]]
        if n["op"] in schema.IEEE:
            if n["op"] in ARITHMETIC:
                for x in (*a, self.node(i)[0]):
                    if "nnan" in n["fmf"]:
                        out.append(z3.Not(self.is_nan(x)))
                    if "ninf" in n["fmf"]:
                        out.append(self.magnitude(x) != z3.BitVecVal(self.layout(x.size())[1], x.size()))
            return out
        for flag in n.get("f", ()):
            if flag in ("nuw", "nsw") and n["op"] in ("add", "sub", "mul") or flag == "nuw" and n["op"] == "gep":
                name = ("s" if flag == "nsw" else "u") + n["op"].replace("gep", "add") + "_ov"
                out.append(self.whole(name, 1, a) == 0)
            elif flag == "nneg" and n["op"] == "zext":
                out.append(a[0] >= 0)
            elif flag == "disjoint" and n["op"] == "or":
                out.append(a[0] & a[1] == 0)
        return out

    def any_of(self, ts):
        return z3.Or(*ts)

    def all_of(self, ts):
        return z3.And(*ts)

    def no(self, t):
        return z3.Not(t)

    def ask(self, asserts, limit, model=False):
        s = z3.Solver()
        s.set("timeout", limit)
        s.add(*asserts, *self.given)
        r = str(s.check())
        if r != "sat" or not model:
            return r, None
        m = s.model()
        return r, {k: m.eval(t, model_completion=True).as_long() for k, t in self.names.items()}

    def posed(self, asserts, limit):
        """A solver that has been told all of it, in a context of its own: nobody else may touch that one while a thread is in it."""
        c = z3.Context()
        s = z3.SolverFor(LOGIC, ctx=c)
        s.set("timeout", limit)
        s.add(*(t.translate(c) for t in (*asserts, *self.given)))
        return s


SOLVERS = (OnBitwuzla, OnZ3)
LOGIC = "QF_FPBV"
MODE = "pare_float_laws"  # in evis_cache


# -- the checker -----------------------------------------------------------------------------------------------

CLOCK = solvers.CLOCK


def _spelled(first, second):
    """The question as it was put to Bitwuzla and to Z3, or None if the text does not say which unknown is which."""
    texts = first.print_formula(), second.to_smt2()
    for text in texts:
        names = [line.split(" ", 2)[1] for line in text.splitlines() if line.startswith("(declare-")]
        if len(set(names)) < len(names) or any(n.startswith(("_let", "?x", "$x", "a!")) for n in names):  # the last ones are what the solvers call parts of a question
            return None
    return "".join(texts)


NANS = "a NaN from arithmetic is any NaN, its bits are not part of the claim"


def where(e, here):
    """The statement of an encoder that these nodes have these values, as a list. Thousands of goals have the same ones."""
    here = tuple(here)
    if here not in e.shared:
        e.shared[here] = [e.all_of([e.is_bit(e.node(n), v) for n, v in here])] if here else []
    return e.shared[here]


class Check:
    """Asks both solvers and keeps count. Bitwuzla goes first, as it is mostly the faster one."""

    def __init__(self, contract=None):
        self.c, self.stats = contract, verify.Stats()
        self.rounded, self.agnostic, self.lemmas = False, False, set()  # what the proof rests on, see `trust`
        self.used_alone = set()  # lemmas of ALONE that were tried after everything else had failed

    @functools.cached_property
    def numbers(self):
        """Does nothing in the region look at the bits of a NaN that arithmetic made? Then any such NaN is as good as another."""
        return self.c is None or not blackboard.build_blackboard(self.c).fp.nan_payload_observed

    @functools.cached_property
    def reader(self):
        """The one that tries a question on concrete numbers, None if it is switched off."""
        return fast_filter.reader(self.c)

    def trust(self, contract):
        """In words for the summary: who answers for the rounding, what is said about NaNs, and which lemmas were at hand."""
        widths = {f for f in FORMAT if any(n["w"] == f for n in contract["body"]["nodes"])} if contract else set(FORMAT)
        alone = sorted(x for x in self.lemmas if any((x, w) in ALONE for w in widths))
        out = {"fp": "two encoders" if self.rounded else "structural", "nan": NANS if self.agnostic else "bit for bit"}
        return {**out, **({"lemmas": sorted(self.lemmas)} if self.lemmas else {}), **({"used_alone": sorted(self.used_alone)} if self.used_alone else {})}, tuple(f"IEEE-754: {x} (Bitwuzla alone, Z3 {'confirms it for 16 bits and gives no answer for more' if (x, 16) not in ALONE else 'gives no answer for any width'})" for x in alone)

    def open(self, builds, exact, limit, lemmas=0, alone=False):
        """Which of the questions stay open: {number: the first answer that was not unsat}. A question is a function that
        gives an encoder's statements, and it is closed if both solvers say that these cannot all be true. `alone`: with the lemmas that
        only Bitwuzla confirms."""
        left, used, agnostic = {}, set(), False
        at_once = exact and len(builds) == 1 and SOLVERS == (OnBitwuzla, OnZ3) and solver_pool.side_by_side(limit)
        encoders = [solver(self.c, exact, lemmas) for solver in SOLVERS]
        for e in encoders:
            e.alone = alone
            if lemmas > 1:
                e.numbers = self.numbers
        if at_once:
            r = self.at_once(builds[0], *encoders, limit)
            if r != "unsat":
                left[0] = r
        for solver, e in zip(SOLVERS, encoders):
            for i, build in enumerate(() if at_once else builds):
                if i not in left:
                    start = time.perf_counter()
                    r, _ = e.ask(build(e), limit)
                    LOG.append((solver.name, "exact" if exact else "lemma" if lemmas else "quick", r, time.perf_counter() - start))
                    if r != "unsat":
                        left[i] = r
            used |= e.used
            agnostic |= e.agnostic
        if len(left) < len(builds):
            self.rounded |= bool(exact)
            self.lemmas |= used
            self.used_alone |= used & set(COMMUTES.values())
            self.agnostic |= agnostic
        self.stats.failed += len(left)
        self.stats.queries += len(builds) - len(left)
        return left

    def at_once(self, build, e, z, limit):
        """What `open` finds out about one question, with Z3 at work in a thread while Bitwuzla is. The same is said and the same steps are paid for as one
        after the other. If both once gave the same answer to these two texts, nobody is asked."""
        first, second = e.posed(build(e), limit), z.posed(build(z), limit)
        text = _spelled(first, second) if solvers._shared() else None
        counted = hasattr(second, "measured")
        how = text and solvers.shared_config.solver_fingerprint({"logic": LOGIC, "counted": counted})
        hit = text and solvers.smt_cache.lookup_many([text], MODE, how).get(0)
        if hit and (limit >= hit.note[0] or counted and limit >= hit.ms):
            CLOCK.spend(hit.ms)
            return hit.bz_res
        start, ms = time.perf_counter(), CLOCK.ms
        a, b = solver_pool.DualRunner(strict=False).run(
            lambda: (e.ANSWERS.get(first.check_sat(), "unknown"), CLOCK.ms - ms, time.perf_counter() - start),
            second.measured if counted else lambda started: (started(), str(second.check()), 0)[1:], second.ctx.interrupt)
        LOG.append(("bitwuzla", "exact", a[0], a[2]))
        if b is None:
            return a[0]
        if counted:
            second.pay(b)
        LOG.append(("z3", "exact", b[0], time.perf_counter() - start - a[2]))  # what it took longer than the other one
        if text and b[0] == "unsat":
            solvers.smt_cache.put_many([(text, "unsat", "unsat", a[1], b[1], [limit])], MODE, how)
        return b[0]

    def all_equal(self, goals, assume=lambda e: []):
        """Each goal is (name, value of an encoder, first bit, formula, nodes and their values where it matters). Refused
        unless all hold."""
        wrong = lambda value, lo, f, here=(): lambda e: [*assume(e), *where(e, here), e.differ(value(e), lo, e.formula(f))]  # noqa: E731
        quick = self.reader
        for g in goals:  # one input on which a goal is wrong ends it here. No such input proves nothing
            if fast_filter.refuted(quick, wrong(*g[1:])):
                self.stats.failed += 1
                self.stats.sampled += 1
                raise Refused(f"{g[0]}: the formula is something else")
        left = self.open([wrong(*g[1:]) for g in goals], (), QUICK_MS)
        for i in left:
            goal = [wrong(*goals[i][1:])]
            r = self.open(goal, (), QUICK_MS, 2).get(0) and self.numbers and self.open(goal, (), QUICK_MS, 2, alone=True).get(0)
            r = r if r is None else self.open(goal, True, EXACT_MS).get(0)
            need(r is None, f"{goals[i][0]}: " + ("no answer in time" if r == "unknown" else "the formula is something else"))


def counterexample(left, right, assume=(), limit=EXACT_MS):
    """Inputs for which the two formulas differ, from Bitwuzla, or None. For people and tests, nothing rests on it."""
    left, right, assume = as_tuple(left), as_tuple(right), as_tuple(assume)
    e = OnBitwuzla(None, True)
    r, model = e.ask([*(e.is_bit(e.formula(a), 1) for a in assume), e.differ(e.formula(left), 0, e.formula(right))], limit, True)
    return model


def check_equal(contract, claim):
    free = {}

    def leaf(f):
        return isinstance(f, tuple) and free.setdefault(f[2], f[1]) == f[1]
    k = Check()
    need(widths(claim.left, [], leaf) == widths(claim.right, [], leaf), "two widths")
    need(all(widths(a, [], leaf) == 1 for a in claim.assume), "an assumption is one bit")
    assume = lambda e: [e.is_bit(e.formula(a), 1) for a in claim.assume]  # noqa: E731
    if claim.assume:
        e = OnBitwuzla(None, True)
        need(e.ask(assume(e), EXACT_MS)[0] != "unsat", "no input meets the assumptions")
    k.all_equal([("equality", lambda e: e.formula(claim.left), 0, claim.right)], assume)
    return k, {"inputs": free, "text": f"{text(claim.left)} = {text(claim.right)}"}, ()


def check_identity(contract, claim):
    nodes, k = contract["body"]["nodes"], Check(contract)
    need(type(claim.node) is int and 0 <= claim.node < len(nodes), "no such node")
    need(widths(claim.formula, nodes, lambda i: type(i) is int and i != claim.node) == nodes[claim.node]["w"], "another width")
    k.all_equal([("identity", lambda e: e.node(claim.node), 0, claim.formula)])
    return k, {"node": claim.node, "text": text(claim.formula)}, ()


def written(nodes, i, deep=5):
    """Node i as the formula it is, down to some depth. Only to be read."""
    n = nodes[i]
    if "a" not in n or not deep or n["op"] not in schema.OPS and n["op"] not in schema.IEEE:
        return ("const", n["w"], int(n["v"])) if n["op"] == "const" else ("node", i)
    return (n["op"], n["w"], *([n["pred"]] if n["op"] == "fcmp" else []), *(written(nodes, a, deep - 1) for a in n["a"]))


def near(nodes, roots, depth):
    """The rounding operations at most `depth` of them away from the roots."""
    out, front = set(), set(roots)
    for _ in range(depth):
        reached, stack, seen = set(), list(front), set()
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            if nodes[i]["op"] in ROUND and i not in out:
                reached.add(i)
            else:
                stack += nodes[i].get("a", ())
        out |= reached
        front = {a for i in reached for a in nodes[i]["a"]}
    return out


def check_dead(contract, claim):
    nodes, k = contract["body"]["nodes"], Check(contract)
    phis = contract["body"].get("phis", ())
    size = {"exit": len(contract["exits"]), "effect": len(contract["effects"]), "node": len(nodes)}.get(claim.what, 0)
    need(type(claim.index) is int and 0 <= claim.index < size and claim.value in (0, 1), "no such condition")
    n = {"exit": lambda i: contract["exits"][i]["cond"], "effect": lambda i: contract["effects"][i]["guard"], "node": lambda i: i}[claim.what](claim.index)
    need(nodes[n]["w"] == 1 and nodes[n]["op"] != "const", "not a condition that could go either way")
    for i, kind in claim.invariants:
        need(type(i) is int and 0 <= i < len(phis) and kind in INVARIANTS and nodes[phis[i]["node"]]["w"] in FORMAT, "no such invariant")

    def closed(build, roots, why):
        """Unknown functions first, then with what is known about their results, then the real operations next to the
        question, then more of them."""
        tried = None
        if fast_filter.refuted(k.reader, build):
            k.stats.failed += 1
            k.stats.sampled += 1
            raise Refused(why)
        for depth, lemmas in ((0, 0), (0, 1), (2, 1), (5, 1)):
            exact = near(nodes, roots, depth)
            if (exact, lemmas) != tried:
                left, tried = k.open([build], exact, DEAD_MS, lemmas), (exact, lemmas)
                if not left:
                    return
        raise Refused(why)
    known = lambda e: [e.invariant(e.node(phis[i]["node"]), kind) for i, kind in claim.invariants]  # noqa: E731
    for i, kind in claim.invariants:
        p = phis[i]
        closed(lambda e: [*e.facts(False), e.no(e.invariant(e.node(p["init"]), kind))], [p["init"]], f"carried value {i} may start as something else than {kind}")
        closed(lambda e: [*e.facts(), *known(e), e.is_bit(e.node(contract["body"]["backedge"]), 1), e.no(e.invariant(e.node(p["next"]), kind))], [p["next"]],
               f"carried value {i} may not stay {kind}")
    e = OnBitwuzla(contract)
    need(e.ask([*e.facts(), *known(e)], DEAD_MS)[0] != "unsat", "no run gets here at all")
    closed(lambda e: [*e.facts(), *known(e), e.is_bit(e.node(n), 1 - claim.value)], [n], "the condition can go the other way")
    out = {"condition": claim.what, "index": claim.index, "text": cut(text(written(nodes, n), Shape(contract)), 160), "always": bool(claim.value), "about": "numbers" if touches(nodes, n) else "integers",
           "invariants": [f"s{i} {kind}" for i, kind in claim.invariants]}
    if claim.what == "exit":
        out["panic"] = contract["exits"][claim.index]["target_kind"] == "noreturn_panic"
    return k, out, ()


def touches(nodes, n):
    """Is there floating point below node n?"""
    seen, stack = set(), [n]
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            if nodes[i]["op"] in schema.IEEE:
                return True
            stack += nodes[i].get("a", ())
    return False


class Shape:
    """What there is to describe in a region, read off the JSON."""
    VARY = {"phi", "load", "iter", "mem_result", "call_exit", "call_out", "exit", "loopout", "undef"}

    def __init__(self, contract):
        self.c, self.nodes = contract, contract["body"]["nodes"]
        self.loop = contract["kind"] == "loop"
        self.phis = contract["body"].get("phis", [])
        self.state = {p["node"]: i for i, p in enumerate(self.phis)}
        self.vary = []  # does it change from turn to turn? Without a loop: is it computed from anything but constants?
        self.unsure = schema.unsure(contract)
        for i, n in enumerate(self.nodes):
            own = n["op"] in self.VARY or n["op"] == "phi" or not self.loop and n["op"] == "arg" or i in self.unsure
            self.vary.append(own or any(self.vary[a] for a in n.get("a", ())))

    def leaf(self, i):
        """What a formula of a FloatLaw may name: where data comes in, and what is the same in every turn."""
        return type(i) is int and ("a" not in self.nodes[i] or i in self.unsure or not self.vary[i])

    def moving(self):
        """Carried values that are not known already: start + turn * step is proved by verify.check_self."""
        return [i for i, p in enumerate(self.phis) if not p["affine"]]

    def outputs(self):
        """(what, i, j) -> node, for everything the region does besides moving its carried values. The first operands of
        effects whose address is an affine range are left out: check_self proved where they go."""
        c, out = self.c, {}
        dead = lambda n: self.nodes[n]["op"] == "const" and self.nodes[n]["v"] == "0"  # noqa: E731
        for i, (e, r) in enumerate(zip(c["effects"], c["footprint"]["ranges"])):
            if dead(e["guard"]):
                continue
            if e["kind"] in schema.CALLS:
                out["guard", i, 0] = e["guard"]
                out.update({("argument", i, j): n for j, n in enumerate(e["args"])})
                continue
            if schema.writes(e):
                out["guard", i, 0] = e["guard"]
            for j, s in enumerate(schema.streams(e, r)):
                if r["kind"] != "lut" and (not self.loop or s.range["kind"] not in ("affine", "invariant")):
                    out["address", i, j] = s.addr
            if "len" in e:
                out["length", i, 0] = e["len"]
            if e["kind"] == "store":
                out["value", i, 0] = e["value"]
            elif "val" in e:
                out["value", i, 0] = e["val"]
        known = {p["node"] for p in self.phis} | {p["next"] for p in self.phis} | {e["value"] for e in c["effects"] if e["kind"] in ("load", "store")}
        for i, x in enumerate(c["exits"]):
            if dead(x["cond"]):
                continue
            out["exit", i, 0] = x["cond"]
            out.update({("result", i, j): n for j, n in enumerate(x.get("values", ()))})
            for j, n in enumerate(n for some in x.get("live_outs", ()) for n in some):
                if n not in known:
                    out["after", i, j] = n
        return {k: n for k, n in out.items() if self.nodes[n]["op"] != "const" or k[0] in ("value", "result")}


def when(contract, key):
    """What holds whenever an output matters, as (node, value): a stored value is there only if the store happens, a result
    only if the function returns there, and no way out that comes earlier was taken. `key` is ("next",) for the next
    value of a carried value, which matters if there is another turn."""
    exits, effects = contract["exits"], contract["effects"]
    if key[0] == "next":
        return [(contract["body"]["backedge"], 1), *((x["cond"], 0) for x in exits)]
    out, i = [], key[1]
    if key[0] in ("exit", "result", "after"):
        before, out = exits[i]["ord"], [] if key[0] == "exit" else [(exits[i]["cond"], 1)]
    else:
        before, out = effects[i]["ord"], [] if key[0] == "guard" else [(effects[i]["guard"], 1)]
    return out + [(x["cond"], 0) for x in exits if x["ord"] < before]


ORDERED = {"fadd", "fsub", "fmul", "fdiv", "fma", "fmuladd"}  # a chain of these gives another number in another order
SUMS = {"fadd", "fsub", "fma", "fmuladd"}


class Law:
    """Proves a FloatLaw, then says in its own words what was proved."""

    def __init__(self, contract, claim):
        self.s, self.k, self.claim = Shape(contract), Check(contract), claim
        self.c, self.nodes = contract, self.s.nodes

    def check(self):
        s, goals = self.s, []
        states = dict((i, lanes) for i, lanes in self.claim.states)
        outputs = {(what, i, j): lanes for what, i, j, lanes in self.claim.outputs}
        need(sorted(states) == s.moving() and len(states) == len(self.claim.states), "not every carried value has a law, or one has two")
        want = s.outputs()
        need(outputs.keys() == want.keys() and len(outputs) == len(self.claim.outputs), "not everything the region does is described, or something else is")
        named = [(f"carried value {i}", s.phis[i]["next"], lanes, when(self.c, ("next",))) for i, lanes in states.items()]
        named += [(" ".join(map(str, key)), want[key], lanes, when(self.c, key)) for key, lanes in outputs.items()]
        for name, n, lanes, here in named:
            w, lo = self.nodes[n]["w"], 0
            need(isinstance(lanes, tuple) and lanes, f"{name}: no formula")
            for f in lanes:
                width = widths(f, self.nodes, s.leaf)
                need(lo + width <= w, f"{name}: too many bits")
                goals.append((name, lambda e, n=n: e.node(n), lo, f, here))
                lo += width
            need(lo == w, f"{name}: too few bits")
        self.k.all_equal(goals)
        self.states, self.outputs = states, outputs
        return self.k, *self.describe()

    # -- in words. Everything from here on is computed from the proved formulas.
    def reaches(self, f):
        """The carried values in a formula that are not affine."""
        if f[0] == "node":
            i = self.s.state.get(f[1])
            return {i} if i is not None and i in self.states else set()
        return set().union(*(self.reaches(x) for x in parts(f)))

    def describe(self):
        uses = {i: set().union(*(self.reaches(f) for f in lanes)) for i, lanes in self.states.items()}
        self.late = set()  # values that only wait a turn or more: nothing goes around in a circle
        while True:
            more = {i for i, u in uses.items() if i not in self.late and u <= self.late}
            if not more:
                break
            self.late |= more
        said, kinds, all_kinds, requires = [], [], set(), []
        for i, lanes in self.states.items():
            cost = set().union(*(self.shape(f, i)[1] for f in lanes))
            all_kinds |= cost
            kind, ordered, steps = self.move(i, lanes)
            kinds.append(kind)
            said.append({"state": i, "kind": kind, "order_sensitive": ordered, "steps": steps, "cost": len(cost), "text": cut(" | ".join(text(f, self.s) for f in lanes))})
        texts, ordered = {}, any(x["order_sensitive"] for x in said)
        for key, lanes in self.outputs.items():
            each = [self.shape(f) for f in lanes]
            cost = set().union(*(x[1] for x in each))
            all_kinds |= cost
            ordered |= any(self.ordered(f) for f in lanes)
            texts[" ".join(map(str, key))] = {"cost": len(cost), "lanes": len(lanes), "alike": len({x[0] for x in each}) == 1, "text": cut(text(lanes[0], self.s) if len({x[0] for x in each}) == 1 else " | ".join(text(f, self.s) for f in lanes))}
        costs = [x["cost"] for x in (*said, *texts.values())]
        nested = any(e["kind"] in schema.CALLS for e in self.c["effects"])
        short = all(c <= LIMIT for c in costs) and len(all_kinds) <= TOTAL
        feedback, apart = self.feedback()
        around = [x["state"] for x in said if x["state"] not in self.late]
        parallel = self.s.loop and not said and apart and not nested
        ordered |= self.s.loop and (not apart or nested)  # a turn may need what an earlier one left in memory
        if self.s.loop and not self.c["trip"]["trip_bounded"]:
            requires.append("the loop ends: the contract has no bound on the number of turns")
        if feedback != "no":
            requires.append({"yes": "each turn is described as it finds memory: it can load what an earlier turn stored" if self.s.loop else "each load is described as it finds memory: it may see an earlier store",
                             "possible": "each turn is described as it finds memory: whether it can load what an earlier turn stored is not decided" if self.s.loop else
                             "each load is described as it finds memory: whether it sees an earlier store is not decided"}[feedback])
        if self.trusted_apart:
            requires.append("LLVM's alias analysis: the memory written is not the memory read")
        return {"tier": "identified" if short and not nested else "shape", "short": short, "property": self.property(said, kinds, feedback), "kinds": sorted(set(kinds)), "states": said, "outputs": texts, "operations": len(all_kinds),
                "largest_formula": max(costs, default=0), "nested": nested, "order_sensitive": ordered, "loads_own_stores": feedback, "independent_turns": parallel}, tuple(requires)

    def shape(self, f, own=None):
        """(name, kinds of operations), counted as laws.Reader.size does: operations that differ only in constants or in which
        load they use are of one kind, moving bits around is none, and what is fixed before the loop is a number."""
        none, op = frozenset(), f[0]
        if op == "node":
            i, n = f[1], self.nodes[f[1]]
            if not self.s.vary[i]:
                return "fixed", none
            if n["op"] == "phi":
                p = self.s.state[i]
                return ("turn" if p not in self.states else "self" if p == own else "late" if p in self.late else f"s{p}"), none
            return "turn" if n["op"] == "iter" else "fresh", none
        if op in ("const", "in", "acc"):
            return {"const": "fixed", "in": "fresh", "acc": "acc"}[op], none
        each = [self.shape(x, own) for x in parts(f)]
        inside = none.union(*(k for _, k in each))
        names = frozenset(name for name, _ in each)
        if names == {"fixed"}:
            return "fixed", none
        if op == "fold" and self.goes_on("sum", f[3]) or op == "fold" and f[3][0] in self.CHAINED:
            whole, atoms = "sum" if self.goes_on("sum", f[3]) else f[3][0], self.atoms("sum" if self.goes_on("sum", f[3]) else f[3][0], f)
            if atoms != [f]:
                each = [self.shape(x, own) for x in atoms]
                kind = whole, frozenset(name for name, _ in each)
                return kind, none.union({kind}, *(k for _, k in each))
        if op == "fold":
            return each[-1][0], inside
        if op in ("bits", "concat", "zext", "sext", "trunc", "not", "freeze"):
            return min(names, key=str), inside
        if op in self.LINEAR | self.CHAINED | {"eq", "ne"}:
            op, atoms = ("eq", [a for x in parts(f) for a in self.atoms("sum", x)]) if op in ("eq", "ne") else ("sum" if op in self.LINEAR else op, self.atoms("sum" if op in self.LINEAR else op, f))
            if atoms != [f]:
                each = [self.shape(x, own) for x in atoms]
                names, inside = frozenset(name for name, _ in each), none.union(*(k for _, k in each))
        kind = op + (f" {f[2]}" if op == "fcmp" else ""), names
        return kind, inside | {kind}

    LINEAR, CHAINED = {"add", "sub", "gep", "mul", "shl"}, {"and", "or", "xor", "umin", "umax", "smin", "smax"}

    def atoms(self, op, f):
        """What a sum adds up, constant factors left out, or the operands of a chain of one operator, whatever their order."""
        fixed = lambda x: x[0] == "const" or x[0] == "node" and self.nodes[x[1]]["op"] == "const"  # noqa: E731
        if f[0] == "fold" and all(self.skeleton(x)[1] is not None and self.goes_on(op, x) for x in f[3:]):
            return [*self.atoms(op, f[2]), *(a for x in f[3:] for y in parts(x) if y[0] != "acc" for a in self.atoms(op, y))]
        if op == "sum" and f[0] in ("mul", "shl"):
            if fixed(f[3]) or f[0] == "mul" and fixed(f[2]):
                return self.atoms(op, f[2] if fixed(f[3]) else f[3])
            return [f]
        return [a for x in parts(f) for a in self.atoms(op, x)] if self.goes_on(op, f) else [f]

    def goes_on(self, op, f):
        return f[0] in ("add", "sub", "gep") if op == "sum" else f[0] == op

    def ordered(self, f):
        """Is there a chain of float operations whose order may matter? However it is spelled, as claims are not trusted: a
        sum below a sum, a product right below a product, a choice right below a choice."""
        def chained(x, group, through):
            return x[0] in group or (through is None or x[0] in through) and any(chained(y, group, through) for y in parts(x))
        for group, through in ((SUMS, None), ({"fmul", "fdiv"}, {"fneg", "fabs", "fold"}), (CHOOSE | SELECT, {"fold"})):
            if f[0] in group and any(chained(x, group, through) for x in parts(f)):
                return True
        if f[0] == "fold" and len(f) > 4 and any(self.skeleton(x)[0] in ORDERED | CHOOSE | SELECT for x in f[3:]):
            return True
        if f[0] == "fold" and any(chained(f[2], group, through) and any(chained(x, group, through) for x in f[3:]) for group, through in ((SUMS, None), ({"fmul", "fdiv"}, {"fneg", "fabs", "fold"}), (CHOOSE | SELECT, {"fold"}))):
            return True
        return any(self.ordered(x) for x in parts(f))

    def skeleton(self, step):
        """(operator at the root of a step, place of acc below it, None if it is deeper)"""
        return step[0], next((i for i, x in enumerate(parts(step)) if x[0] == "acc"), None)

    def move(self, i, lanes):
        """(name of the law, does the order of the turns matter, steps in one turn)"""
        me = ("node", self.s.phis[i]["node"])
        if i in self.late:
            return "late value", False, 0
        f = lanes[0]
        if len(lanes) > 1 or f[0] != "fold" or f[2] != me or any(self.mentions(x, me) for x in f[3:]):
            return ("coupled recurrence" if not any(self.mentions(x, me) for x in lanes) else "recurrence"), True, 1
        steps, roots = f[3:], {self.skeleton(x) for x in f[3:]}
        ops = {op for op, _ in roots}
        depends = any(self.reaches(x) - self.late for x in steps)
        if None in {place for _, place in roots}:
            linear = all(self.horner(x) for x in steps)
            return "polynomial" if linear and not depends else "recurrence", True, len(steps)
        if ops <= SUMS and not any(op in ("fma", "fmuladd") and place != 2 or op == "fsub" and place == 1 for op, place in roots):
            allowed = self.may_reorder(i)
            each = [self.product(x) for x in steps]
            if all(each):
                squares = all(x[0] == x[1] for x in each)
                return "sum of squares" if squares else "dot product", not allowed, len(steps)
            return "sum", not allowed, len(steps)
        if ops == {"fmul"}:
            return "product", not self.may_reorder(i), len(steps)
        if ops <= {"fma", "fmuladd"}:
            return "polynomial" if not depends else "recurrence", True, len(steps)
        if len(ops) == 1 and ops <= CHOOSE | SELECT:
            op = next(iter(ops))
            return ("min" if "min" in op else "max"), not self.commutes(op, f[1], {place for _, place in roots}), len(steps)
        if len(ops) == 1 and ops <= {"add", "xor", "or", "and", "umin", "umax", "smin", "smax", "mul"}:
            return "integer " + next(iter(ops)), False, len(steps)
        return "recurrence", True, len(steps)

    def mentions(self, f, leaf):
        return f == leaf or any(self.mentions(x, leaf) for x in parts(f))

    def horner(self, step):
        """acc * x + c in two operations"""
        inner = next((x for x in parts(step) if holes(x)), None)
        return step[0] in ("fadd", "fsub") and inner is not None and inner[0] == "fmul" and any(x[0] == "acc" for x in parts(inner))

    def product(self, step):
        """The two factors that a step adds, if at least one changes from turn to turn. None if it adds something else."""
        if step[0] in ("fma", "fmuladd"):
            a, b = step[2:4]
        else:
            other = next(x for x in parts(step) if x[0] != "acc")
            other = other[2] if other[0] == "fneg" else other
            if other[0] != "fmul":
                return None
            a, b = other[2:]
        return a, b

    def may_reorder(self, i):
        """Did whoever wrote the code allow another order? Only if every addition and multiplication of the chain says so."""
        seen, stack, ops = set(), [self.s.phis[i]["next"]], []
        while stack:
            j = stack.pop()
            if j not in seen:
                seen.add(j)
                if self.nodes[j]["op"] in ORDERED:
                    ops.append(self.nodes[j])
                stack += self.nodes[j].get("a", ())
        return bool(ops) and all({"reassoc", "nsz"} <= set(n["fmf"]) for n in ops)

    def commutes(self, op, w, places):
        """Can two steps with a minimum or maximum change places? Both solvers have to prove it."""
        if len(places) != 1:
            return False
        s, x, y = (("in", w, n) for n in "sxy")
        step = lambda acc, v: (op, w, acc, v) if 0 in places else (op, w, v, acc)  # noqa: E731
        try:
            check_equal(None, FloatEqual(step(step(s, x), y), step(step(s, y), x)))
        except Refused:
            return False
        return True

    def feedback(self):
        """Can a turn load what an earlier turn stored, or without a loop, a load see an earlier store? 'no', 'yes' or
        'possible'. And: is it sure that no turn touches what another one stores?"""
        ranges, effects, out, apart, self.trusted_apart = self.c["footprint"]["ranges"], self.c["effects"], "no", True, False
        for d in self.c["footprint"]["dependences"]:
            for i in d["stores"]:
                for j in d["others"]:
                    a, z, load = ranges[i], ranges[j], effects[j]["kind"] != "store"
                    if z["kind"] == "lut" or not self.s.loop and (not load or effects[j]["ord"] < effects[i]["ord"]):
                        continue
                    if d["relation"] == "no_alias":
                        self.trusted_apart = True
                        continue
                    known = effects[i]["kind"] == "store" and effects[j]["kind"] in ("load", "store") and a["kind"] == z["kind"] == "affine" and a["base"] == z["base"] and a.get("stride_bytes") \
                        and a["stride_bytes"] == z.get("stride_bytes")
                    off = None if not known else 0 if a["start"] == z["start"] else None if None in (a.get("start_bytes"), z.get("start_bytes")) else z["start_bytes"] - a["start_bytes"]
                    if off is None:
                        apart, out = False, "possible" if load and out == "no" else out
                        continue
                    lo, hi, stride = 1 - effects[j]["bytes"] - off, effects[i]["bytes"] - off - 1, a["stride_bytes"]
                    turns = [t for n in range(1, max(abs(lo), abs(hi)) // abs(stride) + 1) for t in (n, -n) if lo <= t * stride <= hi]  # from the store to the other access
                    apart = apart and not turns
                    if load and any(t > 0 for t in turns):
                        out = "yes"
        return out, apart

    HEADS = ("polynomial", "recurrence", "coupled recurrence", "dot product", "sum of squares", "sum", "product", "min", "max")

    def property(self, said, kinds, feedback):
        if not self.s.loop:
            values = [f for (what, _, _), lanes in self.outputs.items() if what in ("value", "result") for f in lanes]
            alike, busy = {self.shape(f)[0] for f in values if self.shape(f)[1]}, sum(bool(self.shape(f)[1]) for f in values)
            sums = [f for f in values if self.sum_of_products(f)]
            if busy >= 4 and len(sums) == busy:
                return "sums of products"
            return "unrolled map" if busy >= 4 and len(alike) <= 2 else "formula" if any(self.shape(f)[1] for lanes in self.outputs.values() for f in lanes) else "trivial"
        head = next((k for k in self.HEADS if k in kinds), None)
        if head:
            n = kinds.count(head)
            return ("independent " if n > 1 and not any(self.reaches(f) - self.late - {x} for x in self.states for f in self.inner(x)) else "") + (f"{head}s" if n > 1 and not head.endswith("s") and head != "sum of squares" else head)
        stores = {i: lanes for (what, i, _), lanes in self.outputs.items() if what == "value"}
        if stores:
            name = "axpy" if all(self.axpy(i, f) for i, lanes in stores.items() for f in lanes) else "map" if any(self.shape(f)[1] for lanes in stores.values() for f in lanes) else "copy"
            return "recurrence through memory" if feedback == "yes" else name if not kinds else name if set(kinds) <= {"late value"} else "map with " + ", ".join(sorted(set(kinds)))
        return next((k for k in kinds if k != "late value"), "search" if any(what == "exit" and self.fresh(f) for (what, _, _), lanes in self.outputs.items() for f in lanes) else "counting only")

    def inner(self, i):
        f = self.states[i][0]
        return f[3:] if f[0] == "fold" and f[2] == ("node", self.s.phis[i]["node"]) else self.states[i]

    def fresh(self, f):
        return f[0] == "node" and self.nodes[f[1]]["op"] in ("load", "mem_result") or any(self.fresh(x) for x in parts(f))

    def sum_of_products(self, f):
        if f[0] == "fold":
            start = f[2]
            return start[0] in ("fmul", "const") and all(self.skeleton(x)[1] is not None and x[0] in SUMS and self.product(x) for x in f[3:])
        return f[0] in ("fma", "fmuladd") or f[0] in ("fadd", "fsub") and all(x[0] == "fmul" for x in parts(f))

    def axpy(self, i, f):
        """y[k] = y[k] + a * x[k], with the old value of the same cell as the start of the sum. a is fixed."""
        if f[0] in ("fadd", "fma", "fmuladd", "fsub"):
            old = [x for x in parts(f) if self.old(i, x)]
            f = ("fold", f[1], old[0], rebuilt(f, [("acc", f[1]) if x is old[0] else x for x in parts(f)])) if len(old) == 1 else f
        if f[0] != "fold" or not self.old(i, f[2]):
            return False
        each = [self.product(x) if self.skeleton(x)[1] is not None and x[0] in SUMS else None for x in f[3:]]
        return all(p and "fixed" in (self.shape(p[0])[0], self.shape(p[1])[0]) for p in each)

    def old(self, i, x):
        x = x[3] if x[0] == "bits" else x
        if x[0] != "node" or self.nodes[x[1]]["op"] != "load":
            return False
        return self.c["effects"][self.nodes[x[1]]["x"]].get("addr") == self.c["effects"][i].get("addr")


def cut(t, most=300):
    return t if len(t) <= most else t[:most - 3] + "..."


SIGNS = {"fadd": "+", "fsub": "-", "fmul": "*", "fdiv": "/", "add": "+", "gep": "+", "sub": "-", "mul": "*", "and": "&", "or": "|", "xor": "^", "eq": "==", "ne": "!=", "shl": "<<", "lshr": ">>"}


def text(f, shape=None, deep=0):
    """A formula for people. Float constants are shown as numbers where an operation reads them as such."""
    def show(x, number):
        if number and x[0] == "const" and x[1] in (32, 64):
            return repr(struct.unpack("<f" if x[1] == 32 else "<d", x[2].to_bytes(x[1] // 8, "little"))[0])
        return text(x, shape, deep + 1)
    op = f[0]
    if op == "node":
        if shape is None:
            return f"n{f[1]}"
        n = shape.nodes[f[1]]
        return f"s{n['x']}" if n["op"] == "phi" else f"x{n['x']}" if n["op"] == "load" else "K" if n["op"] == "iter" else f"arg{n['x']}" if n["op"] == "arg" else n["v"] if n["op"] == "const" else f"c{f[1]}" if "a" not in n or not shape.vary[f[1]] else f"n{f[1]}"
    if op == "const":
        return str(f[2])
    if op in ("in", "acc"):
        return f[2] if op == "in" else "acc"
    if deep > 12:
        return "..."
    a = [show(x, op in schema.IEEE and op not in ("sitofp", "uitofp") or op in SELECT) for x in parts(f)]
    if op == "bits":
        return f"{a[0]}[{f[2] // f[1]}]" if f[2] % f[1] == 0 else f"{a[0]}[{f[2]}:{f[2] + f[1]}]"
    if op == "fold":
        return f"in order from {a[0]}: " + "; ".join(a[1:])
    if op == "fcmp":
        return f"({a[0]} {f[2]} {a[1]})"
    return f"({a[0]} {SIGNS[op]} {a[1]})" if op in SIGNS else f"{op}({', '.join(a)})"


CHECKS = {FloatLaw: lambda c, claim: Law(c, claim).check(), FloatIdentity: check_identity, FloatDeadGuard: check_dead, FloatEqual: check_equal}


def verify_float_claim(contract, claim):
    """laws.Proof for one claim of this file. The contract has to be valid and proved, which `verify_extra_claim` sees to."""
    try:
        with laws.deep():
            if type(claim) not in CHECKS:
                return laws.Proof(False, "unknown kind of claim")
            claim = type(claim)(**{k: as_tuple(v) for k, v in vars(claim).items()})
            k, summary, requires = CHECKS[type(claim)](contract, claim)
            trust, more = k.trust(contract)
            return laws.Proof(True, "proved", {**summary, **trust}, (*requires, *more), k.stats)
    except Refused as e:
        return laws.Proof(False, str(e))
    except TimeoutError:  # the caller's clock, not an answer
        raise
    except Exception as e:  # whatever goes wrong here, nothing was proved
        return laws.Proof(False, f"malformed claim: {e!r}")


def verify_extra_claim(region, claim):
    """The gate for the claims of this file, as `hacks.gate` is for the others. `claim` may come in a hacks.Candidate."""
    candidate = claim if isinstance(claim, hacks.Candidate) else hacks.Candidate(FloatLawHack.name, claim)
    c = region.contract

    def result(proved, reason, p=None):
        requires = (*(p.requires if p else ()), *([hacks.FAST_PATH] if proved and schema.guarded(c) else ()))
        return hacks.ProofResult(proved, reason, region.id, region.digest, candidate, requires, p.stats.queries if p else 0, 0, p.summary if p else {})
    try:
        schema.validate(c)
        if not c["contract_complete"]:
            return result(False, "the region is not complete")
        checked = region.check()
    except (schema.SchemaError, KeyError, TypeError, IndexError, ValueError, AttributeError, verify.Unsupported) as e:
        return result(False, f"the region is not valid: {e!r}")
    if not checked.ok:
        return result(False, f"the region makes claims that are not proved: {'; '.join(checked.problems[:3])}")
    if type(candidate.claim) is not FloatNest:
        p = verify_float_claim(c, candidate.claim)
        return result(p.ok, p.reason, p)
    # A region that runs others, as the gate in hacks.py does it for CompositionalLaw: every one of them has a claim that
    # says all about it, proved by its own gate, and the code around them is short.
    parts, known, requires, queries, trust = {}, [], [], 0, set()
    try:
        parts = {i: x for i, x in candidate.claim.parts}
        children = dict(zip((i for i, e in enumerate(c["effects"]) if e["kind"] in schema.CALLS), region.children))
        if not parts or parts.keys() != children.keys() or len(parts) != len(candidate.claim.parts) or type(candidate.claim.outer) is not FloatLaw:
            return result(False, "not every region that this one runs has a claim, or something else has")
    except (TypeError, ValueError):
        return result(False, "malformed claim")
    p = verify_float_claim(c, candidate.claim.outer)
    if not p.ok or not p.summary["short"]:
        return result(False, p.reason if not p.ok else "the code around the parts is not short", p)
    for i, inner in parts.items():
        child = children[i]
        if child is None:
            return result(False, f"effect {i} runs no region with a contract")
        q = proved_part(child, inner)
        if not q.proved or q.summary.get("tier") == "shape":
            return result(False, f"effect {i}: {'not known in full' if q.proved else q.reason}")
        queries += q.queries
        trust |= {q.summary.get("fp"), q.summary.get("nan")}
        known.append({"effect": i, "region": child.id, "digest": q.digest, "says": type(inner).__name__, "tier": q.summary.get("tier", "identified"), "property": q.summary.get("property") or getattr(inner, "family", None)})
        requires += [f"{child.id}: {x}" for x in q.requires if f"{child.id}: {x}" not in requires]
    out = result(True, "proved", p)
    return dataclasses.replace(out, requires=(*out.requires, *requires), queries=out.queries + queries, summary={**p.summary, "tier": "composed", "order_sensitive": True, "composed_of": known,
                               "fp": "two encoders" if "two encoders" in trust else p.summary["fp"], "nan": NANS if NANS in trust else p.summary["nan"]})


def proved_part(child, claim):
    """The gate that fits a claim about a region that another one runs. Asked once for the same claim about the same code."""
    key = child.deep(), repr(claim)
    if key not in _parts:
        ours = type(claim) in (FloatLaw, FloatNest)
        if not ours and (type(claim) not in hacks.WHOLE or child.has_float):
            return hacks.ProofResult(False, "a claim that does not say everything", child.id, child.digest, hacks.Candidate(FloatLawHack.name, claim))
        _parts[key] = verify_extra_claim(child.settled(), claim) if ours else hacks.gate(child.settled(), hacks.Candidate(FloatLawHack.name, claim))
    return _parts[key]


_parts = {}


# -- the plug-in -----------------------------------------------------------------------------------------------

class TooLong(Exception):
    pass


class Speller:
    """Writes the formula of a node. Lanes that were packed into a wide value are taken out again, tricks with the sign
    bit and selections get their names, chains become folds. Nothing here is trusted."""
    FAMILY = {**dict.fromkeys(SUMS, "sum"), "fmul": "product", "add": "add", "gep": "add", **{op: op for op in ("xor", "or", "and", "mul", "umin", "umax", "smin", "smax", *CHOOSE, *SELECT)}}
    PLACES = {"fsub": (0,), "gep": (0,), "fma": (2,), "fmuladd": (2,)}

    def __init__(self, contract):
        self.s = Shape(contract)
        self.nodes, self.memo, self.sizes, self.cuts_memo = self.s.nodes, {}, {}, {}
        self.known, self.memos = {}, {}

    def assume(self, facts):
        """From now on these conditions have these values, and so have those that follow from them."""
        known, stack, open_ = {}, list(facts), []
        while stack:
            i, v = stack.pop()
            if i in known:
                continue
            known[i] = v
            n = self.nodes[i]
            op, a = n["op"], n.get("a", ())
            if op == "not" or op == "freeze" and i not in self.s.unsure:
                stack.append((a[0], v ^ (op == "not")))
            elif op in ("and", "or"):
                if v == (op == "and"):
                    stack += [(x, v) for x in a]
                else:
                    open_.append((i, op))
            if not stack:
                for i, op in open_:  # x and y is false, x is true: y is false
                    x, y = self.nodes[i]["a"]
                    for p, q in ((x, y), (y, x)):
                        if known.get(p) == (op == "and") and q not in known:
                            stack.append((q, int(op == "or")))
        self.known = known
        self.memo = self.memos.setdefault(frozenset(known.items()), {})

    def constant(self, i):
        n = self.nodes[i]
        return int(n["v"]) if n["op"] == "const" else None

    def cuts(self, i):
        """Where a value is glued together from parts."""
        if i in self.cuts_memo:
            return self.cuts_memo[i]
        n, w = self.nodes[i], self.nodes[i]["w"]
        op, a, out = n["op"], n.get("a", ()), set()
        if self.s.leaf(i):
            pass
        elif op == "trunc":
            out = {p for p in self.cuts(a[0]) if p < w}
        elif op == "zext":
            out = self.cuts(a[0]) | {self.nodes[a[0]]["w"]}
        elif op in ("shl", "lshr") and self.constant(a[1]) is not None:
            k = self.constant(a[1]) if op == "shl" else -self.constant(a[1])
            out = {p + k for p in self.cuts(a[0]) if 0 < p + k < w} | ({k} if op == "shl" and 0 < k < w else {w + k} if 0 < w + k < w else set())
        elif op in ("or", "xor", "and", "ite", "not", "freeze"):
            out = set().union(*(self.cuts(x) for x in (a[1:] if op == "ite" else a)))
            if op == "and" and (self.constant(a[1]) is not None or self.constant(a[0]) is not None):
                mask = self.constant(a[1]) if self.constant(a[1]) is not None else self.constant(a[0])
                edges = {p for p in range(1, w) if (mask >> p ^ mask >> p - 1) & 1}
                out |= edges if all(p % 8 == 0 for p in edges) else set()
        self.cuts_memo[i] = frozenset(out)
        return self.cuts_memo[i]

    def lanes(self, i, own=None):
        w = self.nodes[i]["w"]
        edges = [0, *sorted(self.cuts(i)), w]
        if len(edges) > 65 or w == 1:
            edges = [0, w]
        out = [self.lane(i, lo, hi - lo) for lo, hi in zip(edges, edges[1:])]
        floats = [f for f in out if f[0] in schema.IEEE or f[0] in SELECT]
        if not floats and len(out) > 1:  # nothing gained, unless one part is worth a name
            whole = self.lane(i, 0, w)
            out = [whole] if self.size(whole) <= sum(map(self.size, out)) else out
        out = tuple(self.folded(f, own) for f in out)
        if sum(map(self.size, out)) > SPELLED * max(1, len(out)):
            raise TooLong
        return out

    def size(self, f):
        key = id(f)
        if key not in self.sizes:
            self.sizes[key] = 1 + sum(self.size(x) for x in parts(f)), f
        return self.sizes[key][0]

    def lane(self, i, lo, w, number=False):
        """Bits lo to lo + w of node i. `number`: whoever reads them takes them for a floating-point number."""
        key = i, lo, w, number
        if key not in self.memo:
            f = self._lane(i, lo, w, number)
            if self.size(f) > SPELLED:
                raise TooLong
            self.memo[key] = f
        return self.memo[key]

    def _lane(self, i, lo, w, number):
        n, zero = self.nodes[i], ("const", w, 0)
        op, a, full = n["op"], n.get("a", ()), n["w"]
        if op == "const":
            return "const", w, int(n["v"]) >> lo & (1 << w) - 1
        if full == 1 and i in self.known:
            return "const", 1, self.known[i]
        if self.s.leaf(i):
            return ("node", i) if w == full else ("bits", w, lo, ("node", i))
        if op == "freeze":
            return self.lane(a[0], lo, w, number)
        if op == "trunc":
            return self.lane(a[0], lo, w, number)
        if op == "zext":
            inner = self.nodes[a[0]]["w"]
            if lo >= inner:
                return zero
            if lo + w <= inner:
                return self.lane(a[0], lo, w, number)
        if op in ("shl", "lshr") and self.constant(a[1]) is not None:
            at = lo - self.constant(a[1]) if op == "shl" else lo + self.constant(a[1])
            if at + w <= 0 or at >= full:
                return zero
            if at >= 0 and at + w <= full:
                return self.lane(a[0], at, w, number)
        if op in ("and", "or", "xor"):
            return self.bitwise(op, w, *(self.lane(x, lo, w, number) for x in a))
        if op == "not":
            x = self.lane(a[0], lo, w)
            return x[2] if x[0] == "not" else ("const", w, x[2] ^ (1 << w) - 1) if x[0] == "const" else ("not", w, x)
        if op == "ite":
            test = self.lane(a[0], 0, 1)
            if test[0] == "const":
                return self.lane(a[1 if test[2] else 2], lo, w, number)
            return self.chosen(w, test, *(self.lane(x, lo, w, number) for x in a[1:]))
        reads = op in schema.IEEE and op not in ("sitofp", "uitofp")
        args = [self.lane(x, 0, self.nodes[x]["w"], reads) for x in a]
        f = (op, full, n["pred"], *args) if op == "fcmp" else (op, full, *args)
        return f if w == full else ("bits", w, lo, f)

    def bitwise(self, op, w, x, y):
        ones, top = (1 << w) - 1, 1 << w - 1
        x, y = (y, x) if x[0] == "const" else (x, y)
        k = y[2] if y[0] == "const" else None
        if k == 0:
            return y if op == "and" else x
        if k == ones and op in ("and", "or"):
            return x if op == "and" else y
        if x == y:
            return x if op != "xor" else ("const", w, 0)
        if op == "xor" and k == ones:
            return "not", w, x
        if w in (32, 64) and k == top - 1 and op == "and":
            return "fabs", w, x
        if w in (32, 64) and k == top and op == "xor":
            return "fneg", w, x
        if w in (32, 64) and op == "or":  # a sign and a size from two places
            for p, q in ((x, y), (y, x)):
                if p[0] == "fabs" and q[0] == "and" and q[3] == ("const", w, top):
                    return "copysign", w, p[2], q[2]
                if p[0] == "fabs" and q == ("const", w, top):
                    return "fneg", w, p
        return op, w, x, y

    def chosen(self, w, test, x, y):
        if test[0] == "not":
            test, x, y = test[2], y, x
        if x == y:
            return x
        if w == 1 and "const" in (x[0], y[0]):  # a condition: written with and, or, not
            no = test[2] if test[0] == "not" else ("not", 1, test)
            if x[0] == "const":
                return self.bitwise("or", 1, test, y) if x[2] else self.bitwise("and", 1, no, y)
            return self.bitwise("or", 1, no, x) if y[2] else self.bitwise("and", 1, test, x)
        if test[0] == "fcmp" and w in FORMAT:
            p, q, how = test[3], test[4], test[2]
            if how in ("ule", "uge", "ugt", "ult"):  # the same with the other two exchanged
                how, x, y = {"ule": "ogt", "uge": "olt", "ugt": "ole", "ult": "oge"}[how], y, x
                test = ("fcmp", 1, how, p, q)
            if how in ("olt", "ogt"):
                if (x, y) == (p, q):
                    return "xmin" if how == "olt" else "xmax", w, p, q
                if (x, y) == (q, p):
                    return "xmax" if how == "olt" else "xmin", w, q, p
        return "ite", w, test, x, y

    # -- chains
    def folded(self, f, own=None):
        """f with every chain as a fold. With `own`, the leaf of a carried value, the chain that leads there."""
        me = None if own is None else ("node", own)
        if me and self.within(f, me) == 1:
            return self.around(f, me)
        steps = []
        while True:
            place = self.place(f)
            if place is None and not steps:
                pairs = self.horner(f)
                if len(pairs) >= 2:
                    start = parts(parts(pairs[-1][0])[pairs[-1][1]])[pairs[-1][2]]
                    for g, j, k in reversed(pairs):
                        inner = rebuilt(parts(g)[j], [("acc", g[1]) if m == k else self.folded(x) for m, x in enumerate(parts(parts(g)[j]))])
                        steps.append(rebuilt(g, [inner if m == j else self.folded(x) for m, x in enumerate(parts(g))]))
                    return "fold", f[1], self.folded(start), *steps
            if place is None:
                break
            inner = parts(f)
            steps.append(rebuilt(f, [("acc", f[1]) if j == place else self.folded(x) for j, x in enumerate(inner)]))
            f = inner[place]
        if len(steps) >= 2:
            return "fold", f[1] if f[0] != "node" else self.nodes[f[1]]["w"], self.folded(f), *reversed(steps)
        if steps:
            return filled(steps[0], self.folded(f))
        return rebuilt(f, [self.folded(x) for x in parts(f)]) if parts(f) else f

    def horner(self, f):
        """[(sum, place of the product in it, place of the next sum in that)] from the outside in."""
        out, family = [], lambda x: self.FAMILY.get(x[0])
        while family(f) == "sum" and f[0] in ("fadd", "fsub"):
            found = next(((j, k) for j, x in enumerate(parts(f)) if family(x) == "product" for k, y in enumerate(parts(x)) if family(y) == "sum" and y[0] in ("fadd", "fsub")), None)
            if found is None:  # the innermost sum may start with a product as well
                break
            out.append((f, *found))
            f = parts(parts(f)[found[0]])[found[1]]
        return out

    def place(self, f):
        """Which operand the chain goes on in: one with an operator of the same family, the first of two."""
        family = self.FAMILY.get(f[0])
        if family is None:
            return None
        inner = parts(f)
        return next((j for j in self.PLACES.get(f[0], range(len(inner))) if self.FAMILY.get(inner[j][0]) == family), None)

    def within(self, f, leaf):
        return 1 if f == leaf else sum(self.within(x, leaf) for x in parts(f))

    def around(self, f, me):
        """A carried value that comes back once: everything around it, cut into steps that look alike."""
        levels = []
        w = f[1] if f[0] != "node" else self.nodes[f[1]]["w"]
        while f != me:
            inner = parts(f)
            j = next(j for j, x in enumerate(inner) if self.within(x, me))
            levels.append((f, j))
            f = inner[j]
        levels.reverse()
        if not levels:
            return f
        look = [(self.FAMILY.get(g[0], g[0]), g[1] if g[0] != "node" else 0) for g, _ in levels]
        size = next((n for n in range(1, len(levels)) if len(levels) % n == 0 and look == look[:n] * (len(levels) // n)), len(levels))
        steps = []
        for k in range(0, len(levels), size):
            step = ("acc", w)
            for g, j in levels[k:k + size]:
                step = rebuilt(g, [step if m == j else self.folded(x) for m, x in enumerate(parts(g))])
            steps.append(step)
        if any((parts(g)[j][1] if parts(g)[j][0] != "node" else self.nodes[parts(g)[j][1]]["w"]) != w for g, j in levels[::size]):
            return rebuilt(levels[-1][0], [self.folded(x) for x in parts(levels[-1][0])])
        return "fold", w, me, *steps


class FloatLawHack(hacks.RegionHack):
    """Floating point: exact formulas for what a region does, and conditions about numbers that never change."""
    name = "float_laws"
    floats = True

    def accepts(self, region):
        return region.usable and region.has_float

    def propose(self, region):
        s, c = Speller(region.contract), region.contract
        try:
            with laws.deep():
                states, outputs = [], []
                for i in s.s.moving():
                    s.assume(when(c, ("next",)))
                    states.append((i, s.lanes(s.s.phis[i]["next"], s.s.phis[i]["node"])))
                for key, n in s.s.outputs().items():
                    s.assume(when(c, key))
                    outputs.append((*key, s.lanes(n)))
        except (TooLong, RecursionError):
            return None
        return hacks.Candidate(self.name, FloatLaw(tuple(states), tuple(outputs)), {"kind": c["kind"]})

    def nest(self, region, law):
        """For a region that runs others: the same law, and what is known about each of them."""
        if law is None or not region.children or None in region.children:
            return None
        parts = []
        for i, child in zip((i for i, e in enumerate(region.contract["effects"]) if e["kind"] in schema.CALLS), region.children):
            claim = branches.in_full(child)  # which asks `in_full` below if the child computes with floating point
            if claim is None:
                return None
            parts.append((i, claim))
        return hacks.Candidate(self.name, FloatNest(law.claim, tuple(parts)), law.note)

    def in_full(self, region):
        """The claim that says all about a region with floating point, or None."""
        key = region.deep()
        if key not in self.known:
            self.known[key] = None  # a function that calls itself is not explained by itself
            r = region.settled()
            law = self.propose(r) if region.usable and r.check().ok else None
            for x in (law, self.nest(r, law)):
                if x is not None and self.known[key] is None:
                    p = verify_extra_claim(r, x)
                    self.known[key] = x.claim if p.proved and p.summary["tier"] != "shape" else None
        return self.known[key]

    known = {}

    def propose_all(self, region):
        law = self.propose(region)
        nest = self.nest(region, law)
        return [x for x in (nest, law) if x is not None] + self.dead(region)

    def dead(self, region):
        """Conditions that a quick look by one solver could not see going one of the two ways."""
        c, out = region.contract, []
        nodes, phis = c["body"]["nodes"], c["body"].get("phis", ())
        asked = [("exit", i, x["cond"]) for i, x in enumerate(c["exits"])] + [("effect", i, e["guard"]) for i, e in enumerate(c["effects"])]
        s = Speller(c)  # comparisons that something in here depends on, and that are not just what is known on entry
        s.assume([(i, 1) for i in c["body"]["entry_conditions"]])
        used, stack = set(), [*s.s.outputs().values(), *(p["next"] for p in phis)]
        while stack:
            i = stack.pop()
            if i not in used:
                used.add(i)
                stack += nodes[i].get("a", ())
        asked += [("node", i, i) for i, n in enumerate(nodes) if n["op"] == "fcmp" and i in used and i not in s.known]
        seen, some = set(), []
        for what, i, n in asked:
            if n not in seen and nodes[n]["op"] != "const" and nodes[n]["w"] == 1:
                seen.add(n)
                some.append((what, i, n))
        quick = fast_filter.reader(c)
        known = self.invariants(c, phis, quick) if any(touches(nodes, n) for _, _, n in some) else ()
        for what, i, n in some[:GUESSES]:
            for used in ((), known) if known and touches(nodes, n) else ((),):
                about = lambda e, used=used: [*e.facts(), *(e.invariant(e.node(phis[j]["node"]), kind) for j, kind in used)]  # noqa: E731
                left = [v for v in (0, 1) if not fast_filter.refuted(quick, lambda e: [*about(e), e.is_bit(e.node(n), 1 - v)])]
                if not left:  # it was seen going both ways
                    continue
                e = OnBitwuzla(c, near(nodes, [n], 2))
                facts = about(e)
                value = None
                for v in left:
                    r, model = e.ask([*facts, e.is_bit(e.node(n), 1 - v)], GUESS_MS, quick is not None)
                    if r == "unsat":
                        value = v
                        break
                    if quick is not None:
                        quick.learn(model)
                if value is not None:
                    out.append(hacks.Candidate(self.name, FloatDeadGuard(what, i, value, used)))
                    break
        return out

    def invariants(self, c, phis, quick=None):
        """Carried numbers that never get negative or never become a NaN, as far as one solver can tell quickly."""
        nodes = c["body"]["nodes"]
        some = {(i, kind) for i, p in enumerate(phis) if not p["affine"] and nodes[p["node"]]["w"] in (32, 64) and nodes[p["next"]]["op"] in schema.IEEE for kind in INVARIANTS}
        if not some or len(some) > 16:
            return ()

        def holds(i, kind, node, used, turn):
            def broken(e):
                facts = [*e.facts(turn), *(e.invariant(e.node(phis[j]["node"]), k) for j, k in used)]
                facts += [e.is_bit(e.node(c["body"]["backedge"]), 1)] if turn else []
                return [*facts, e.no(e.invariant(e.node(node), kind))]
            if fast_filter.refuted(quick, broken):
                return False
            e = OnBitwuzla(c, near(nodes, [node], 2))
            r, model = e.ask(broken(e), GUESS_MS, quick is not None)
            if quick is not None:
                quick.learn(model)
            return r == "unsat"
        some = {(i, kind) for i, kind in some if holds(i, kind, phis[i]["init"], (), False)}
        while some:
            bad = {(i, kind) for i, kind in some if not holds(i, kind, phis[i]["next"], some, True)}
            if not bad:
                break
            some -= bad
        return tuple(sorted(some))


PLUGINS = (FloatLawHack(),)


def discover(region):
    """Every proof the plug-in here gets through its gate, about the region without the claims that nobody could prove."""
    if not PLUGINS[0].accepts(region):
        return []
    region = region.settled()
    return [p for p in (verify_extra_claim(region, x) for x in PLUGINS[0].propose_all(region)) if p.proved] if region.check().ok else []


def main(argv):
    for path in argv:
        for r in regions.load(path):
            for p in discover(r):
                print(r.name, r.metadata.get("source", r.metadata["header"]), type(p.candidate.claim).__name__, json.dumps(p.summary), *p.requires, f"solver goals {p.queries}")


if __name__ == "__main__":
    main(sys.argv[1:])
