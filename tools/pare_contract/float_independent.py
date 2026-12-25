"""A second opinion on the claims of float_laws.py, from the raw JSON of a contract to SMT-LIB2 text and two solvers.

    python3 -B tools/pare_contract/float_independent.py [--workers N] [--every N] [--out FILE] <discovered.json> <directory of contracts> ...

float_laws.py asks Bitwuzla and Z3 with two encoders, but one person wrote both, with one idea of what equal means, and the
lemmas are shared. This file imports nothing of it and reuses none of its text. It stands on independent_smt.py, which has
the integers, the turns of a loop and the induction, and adds what an IEEE-754 operation is. The answers are the same words:
agreed, refuted, undecided, unsupported. `Floats(contract).check(kind, claim)` is all that independent_smt.py would have to
call for the kinds in SAYS.

How a question looks. Each rounding operation is a function of floating-point numbers with a name, fadd_32. In the first
question it is only declared, so nothing is known about it. In the second it is defined, as the operation of SMT-LIB with
rounding to nearest, ties to even. Everything else in the text is the same. There are no lemmas here: what float_laws.py
proves with one has to come out of the definitions.

What equal means. An operation that gives a NaN may give any NaN. The program picks one: its bits are a symbol of which only
the number is known. The formula of a claim is a description, and it is right if SOME way to pick its NaNs gives the bits
that the program has. So no bits are computed for a formula and compared. `Formula.gives` goes down the formula with the
bits that have to come out: a rounding operation can give them if they read as its number, a negation if its operand can
give them with the other sign, a choice if the side that is taken can. Where the bits of a NaN of the formula go into
integer arithmetic they are symbols too, and then a failure is no refutation.

What cannot be asked is not agreed on. `frem` is never defined, since the remainder of SMT-LIB is another one. For minnum and
maxnum with two zeros or a signaling NaN, and for fmuladd, LLVM leaves a choice: a function that nothing is known about makes it.
"""
import argparse
import collections
import ctypes
import json
import os
import re
import sys
import time
from pathlib import Path

import bitwuzla
import z3

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import independent_smt as S
else:
    from . import independent_smt as S

SAYS = ("FloatLaw", "FloatNest", "FloatIdentity", "FloatDeadGuard", "FloatEqual")
QUICK_MS, REAL_MS = 4000, 10000
SHAPES = {16: (5, 11), 32: (8, 24), 64: (11, 53)}
ONE = ("fneg", "fabs", "sqrt", "ffloor", "fceil", "ftrunc", "fround", "froundeven", "fpext", "fptrunc")
TWO = {"fadd": "fp.add", "fsub": "fp.sub", "fmul": "fp.mul", "fdiv": "fp.div"}
WHOLE = {"ffloor": "RTN", "fceil": "RTP", "ftrunc": "RTZ", "fround": "RNA", "froundeven": "RNE"}
PICKS = ("minnum", "maxnum", "minimum", "maximum", "minimumnum", "maximumnum")
TO_INT = ("fptosi", "fptoui", "fptosi_sat", "fptoui_sat")
FROM_INT = ("sitofp", "uitofp")
UNDECIDED = ("fmuladd", "minnum", "maxnum")  # LLVM can do more than one thing here, and something else in the next instruction with the same operands
COPIES = ("fneg", "fabs", "copysign", "xmin", "xmax", "fcmp", *TO_INT)  # what comes out of these is not a new NaN
LEAVES = ("node", "const", "in", "acc")


# -- text ----------------------------------------------------------------------------------------

def sort(w):
    S.need(w in SHAPES, f"no format with {w} bits")
    return f"(_ FloatingPoint {SHAPES[w][0]} {SHAPES[w][1]})"


def read(x):
    """The number that a pattern of bits stands for. Every NaN is the one NaN of SMT-LIB."""
    S.need(x.w in SHAPES, f"no format with {x.w} bits")
    return f"((_ to_fp {SHAPES[x.w][0]} {SHAPES[x.w][1]}) {x.s})"


def is_nan(x):
    return f"(fp.isNaN {x})"


def meaning(name):
    """(parameters, result, body) of a function by its name, or no body where nobody says what it gives."""
    op, w, *more = name.split("_")
    w = int(w)
    own = "".join(f"_{x}" for x in more)  # of UNDECIDED: the node whose choice it is
    got = int(more[0]) if more else w
    f, bv = sort(w) if w in SHAPES else "", f"(_ BitVec {w})"
    if op in TWO:
        return f"(x {f}) (y {f})", f, f"({TWO[op]} RNE x y)"
    if op == "frem":
        return f"(x {f}) (y {f})", f, None
    if op == "sqrt":
        return f"(x {f})", f, "(fp.sqrt RNE x)"
    if op in WHOLE:
        return f"(x {f})", f, f"(fp.roundToIntegral {WHOLE[op]} x)"
    if op == "fma":
        return f"(x {f}) (y {f}) (z {f})", f, "(fp.fma RNE x y z)"
    if op == "fmuladd":
        return f"(x {f}) (y {f}) (z {f})", f, f"(ite (fused_{w}{own} x y z) (fp.fma RNE x y z) (fp.add RNE (fp.mul RNE x y) z))"
    if op in ("fpext", "fptrunc"):
        return f"(x {sort(got)})", f, f"((_ to_fp {SHAPES[w][0]} {SHAPES[w][1]}) RNE x)"
    if op in FROM_INT:
        return f"(x (_ BitVec {got}))", f, f"((_ to_fp{'' if op == 'sitofp' else '_unsigned'} {SHAPES[w][0]} {SHAPES[w][1]}) RNE x)"
    if op == "fused":
        return f"(x {f}) (y {f}) (z {f})", "Bool", None
    if op in ("tie", "quiet"):
        return f"(x {f}) (y {f}) (large Bool)", "Bool", None
    if op == "outside":
        return f"(x {sort(got)}) (signed Bool)", bv, None
    signed = op.startswith("fptosi")
    S.need(op.replace("Sat", "") in ("fptosi", "fptoui"), op)
    return f"(x {sort(got)})", bv, to_integer(w, got, signed, op.endswith("Sat"))


def to_integer(w, got, signed, saturates):
    """Toward zero. Whether the whole number is in range is seen in the format with 128 bits, where it and powers of two are exact."""
    wide = "(_ to_fp 15 113)"
    end = 1 << (w - 1 if signed else w)
    whole = f"({wide} RNE (fp.roundToIntegral RTZ x))"
    low = f"(fp.neg ({wide} RNE {end}.0))" if signed else f"({wide} RNE 0.0)"
    inside = f"(and (fp.leq {low} {whole}) (fp.lt {whole} ({wide} RNE {end}.0)))"
    value = f"((_ fp.to_{'s' if signed else 'u'}bv {w}) RTZ x)"
    if not saturates:
        return f"(ite {inside} {value} (outside_{w}_{got} x {'true' if signed else 'false'}))"  # LLVM: no value at all
    low, high = (S.num(w, n).s for n in (-end if signed else 0, end - 1))
    return f"(ite (fp.isNaN x) {S.num(w, 0).s} (ite {inside} {value} (ite (fp.isNegative x) {low} {high})))"


class Script(S.Script):
    """Text with functions of numbers, and with facts that belong to a name: they are part of a question if the name is."""
    FUNCTION = re.compile(r"\((" + "|".join((*TWO, *WHOLE, *FROM_INT, "frem", "sqrt", "fma", "fmuladd", "fpext", "fptrunc", "fused", "tie", "quiet", "outside", "fptosi", "fptoui", "fptosiSat", "fptouiSat")) + r")_\d+(?:_\d+)?(?= )")

    def __init__(self):
        super().__init__()
        self.facts, self.count = {}, 0

    def fresh(self, name):
        self.count += 1
        return f"{name}__{self.count}"

    def number(self, text, w):
        """A number under a short name."""
        name = self.fresh("r")
        return self._add(name, f"(define-fun {name} () {sort(w)} {text})", text)

    def some_bits(self, number, w):
        """Bits that read as this number. For a NaN these are the bits of any NaN."""
        x = self.free(self.fresh("b"), w)
        self.facts[x.s] = f"(= {read(x)} {number})"
        return x

    def text(self, facts, real=False):
        used, asserts, stack = set(), [], list(facts)
        while stack:
            f = stack.pop()
            asserts.append(f)
            todo = [x for x in S.WORD.findall(f) if x in self.lines]
            while todo:
                x = todo.pop()
                if x not in used:
                    used.add(x)
                    todo += self.uses[x]
                    if x in self.facts:
                        stack.append(self.facts[x])
        body = [*(line for name, line in self.lines.items() if name in used), *(f"(assert {f})" for f in asserts)]
        head, known, todo = [], set(), sorted({m.group(0)[1:] for line in body for m in self.FUNCTION.finditer(line)})
        while todo:
            name = todo.pop()
            if name not in known:
                known.add(name)
                given, result, does = meaning(name)
                if real and does is not None:
                    head.append(f"(define-fun {name} ({given}) {result} {does})")
                    todo += [m.group(0)[1:] for m in self.FUNCTION.finditer(does)]
                else:
                    head += unknown(name, given, result)
        head.sort(key=lambda line: (line.startswith("(define"), " (any_" not in line))  # what a definition uses comes before it
        return "\n".join(["(set-logic ALL)", *head, *body]) + "\n"


def unknown(name, given, result):
    """A function of which nothing is known. SMT-LIB has one NaN, so a function gives one thing for it. Z3 says "sat" when two NaNs
    that were read from different bits go into such a function, so the NaN is written out for it."""
    a = parameters(given)
    shape = [re.search(r"FloatingPoint (\d+ \d+)", sort_) for _, sort_ in a]
    clean = [f"(ite (fp.isNaN {x}) (_ NaN {m[1]}) {x})" if m else x for (x, _), m in zip(a, shape)]
    return [f"(declare-fun any_{name} ({' '.join(sort_ for _, sort_ in a)}) {result})", f"(define-fun {name} ({given}) {result} (any_{name} {' '.join(clean)}))"]


def parameters(given):
    """'(x A) (y B)' as pairs."""
    out, depth, start = [], 0, 0
    for i, c in enumerate(given):
        if c == "(":
            depth += 1
            start = i if depth == 1 else start
        elif c == ")":
            depth -= 1
            if depth == 0:
                out.append(tuple(given[start + 1:i].split(" ", 1)))
    return out


def ask_z3(text, ms):
    solver = z3.Solver(ctx=z3.Context())
    solver.set("timeout", ms)
    solver.from_string(text)
    return str(solver.check())


# -- numbers -------------------------------------------------------------------------------------

def operation(s, op, w, a, pred=None, own=""):
    """What an operation gives, from operands that have .bits() and .number(): ('number', text) for one that is rounded or picked,
    else ('bits', T). `own`: "_" and the number of the node that decides what is open about one of UNDECIDED."""
    top = S.num(w, 1 << w - 1)
    if op == "fneg":
        return "bits", S.app("bvxor", a[0].bits(), top)
    if op == "fabs":
        return "bits", S.app("bvand", a[0].bits(), S.app("bvnot", top))
    if op == "copysign":
        return "bits", S.app("bvor", S.app("bvand", a[0].bits(), S.app("bvnot", top)), S.app("bvand", a[1].bits(), top))
    if op in ("xmin", "xmax"):
        return "bits", S.pick(f"(fp.{'lt' if op == 'xmin' else 'gt'} {a[0].number()} {a[1].number()})", a[0].bits(), a[1].bits())
    if op == "fcmp":
        return "bits", S.bit(compared(pred, a[0].number(), a[1].number()))
    if op in FROM_INT:
        return "number", f"({op}_{w}_{a[0].w} {a[0].bits().s})"
    x = [v.number() for v in a]
    if op in TO_INT:
        return "bits", S.T(f"({op.replace('_sat', 'Sat')}_{w}_{a[0].w} {x[0]})", w)
    if op in ("fpext", "fptrunc"):
        return "number", f"({op}_{w}_{a[0].w} {x[0]})"
    if op in PICKS:
        return "number", picked(op, w, *x, own)
    S.need(op in S.FLOATS, f"operator {op}")
    return "number", f"({op}_{w}{own} {' '.join(x)})"


def fits(op, w, got):
    """Do the widths of the operands belong to this operation? A claim that does not even fit is nothing to ask about."""
    same = all(g == got[0] for g in got)
    if op in ("fcmp", *S.TESTS) or op.endswith("_ov"):
        return w == 1 and same and len(got) == 2 and (op != "fcmp" or got[0] in SHAPES)
    if op == "ite":
        return len(got) == 3 and got == [1, w, w]
    if op in TO_INT:
        return len(got) == 1 and got[0] in SHAPES
    if op in FROM_INT:
        return len(got) == 1 and w in SHAPES
    if op in ("fpext", "fptrunc"):
        return len(got) == 1 and w in SHAPES and got[0] in SHAPES and (got[0] < w) == (op == "fpext") and got[0] != w
    if op in ("zext", "sext", "trunc"):
        return len(got) == 1 and (got[0] > w if op == "trunc" else got[0] < w)
    count = 3 if op in ("fma", "fmuladd", "fshl", "fshr") else 1 if op in ONE or op in ("not", "freeze", "abs", "ctpop", "ctlz", "cttz", "bswap", "bitreverse") else 2
    return len(got) == count and (all(g == w for g in got) or op == "crc32c") and (w in SHAPES or op not in S.FLOATS and op not in ("xmin", "xmax"))


def compared(pred, x, y):
    ordered = f"(not (or {is_nan(x)} {is_nan(y)}))"
    if pred in ("ord", "uno"):
        return ordered if pred == "ord" else f"(not {ordered})"
    how = pred[1:]
    test = f"(not (fp.eq {x} {y}))" if how == "ne" else f"(fp.{ {'eq': 'eq', 'lt': 'lt', 'le': 'leq', 'gt': 'gt', 'ge': 'geq'}[how]} {x} {y})"
    return f"(and {ordered} {test})" if pred[0] == "o" else f"(or (not {ordered}) {test})"


def picked(op, w, x, y, own=""):
    """The smaller or larger of two. They are the same number if neither is smaller, or zeros with different signs."""
    small = op.startswith("min")
    less, more = ("fp.lt", "fp.gt") if small else ("fp.gt", "fp.lt")
    first = f"(tie_{w}{own} {x} {y} {'false' if small else 'true'})" if op in ("minnum", "maxnum") else f"(fp.is{'Negative' if small else 'Positive'} {x})"
    both = f"(ite ({less} {x} {y}) {x} (ite ({more} {x} {y}) {y} (ite {first} {x} {y})))"
    nan = f"(_ NaN {SHAPES[w][0]} {SHAPES[w][1]})"
    if op in ("minimum", "maximum"):
        return f"(ite (or {is_nan(x)} {is_nan(y)}) {nan} {both})"
    other = f"(ite {is_nan(x)} {y} {x})"
    if op in ("minnum", "maxnum"):  # a signaling NaN may win
        other = f"(ite (quiet_{w}{own} {x} {y} {'false' if small else 'true'}) {other} {nan})"
    return f"(ite (or {is_nan(x)} {is_nan(y)}) {other} {both})"


class Value:
    """Bits, a number, or one made from the other when it is asked for."""

    def __init__(self, s, w, bits=None, number=None, when_made=None):
        self.s, self.w, self._bits, self._number, self.when_made = s, w, bits, number, when_made

    def bits(self):
        if self._bits is None:
            self._bits = self.s.some_bits(self._number, self.w)
            if self.when_made:
                self.when_made()
        return self._bits

    def number(self):
        if self._number is None:
            self._number = self.s.number(read(self._bits), self.w)
        return self._number


class Turn(S.Turn):
    """A turn in which the numbers are known. Every arithmetic node picks its own NaN."""

    def __init__(self, *a, **more):
        super().__init__(*a, **more)
        self.numbers = {}

    def of(self, j):
        """Node j as a Value."""
        x = self.value(j)
        if j not in self.numbers:
            self.numbers[j] = Value(self.s, x.w, x)
        return self.numbers[j]

    def node(self, j, n):
        op, w = n["op"], n["w"]
        if op not in S.FLOATS:
            if op == "ite" and w in SHAPES and any(self.nodes[k]["op"] in S.FLOATS for k in n["a"][1:]):  # so that nobody has to look through the bits
                c, x, y = (self.of(k) for k in n["a"])
                out = Value(self.s, w, S.pick(S.on(c.bits()), x.bits(), y.bits()), self.s.number(f"(ite {S.on(c.bits())} {x.number()} {y.number()})", w))
                self.numbers[j] = out
                return self.named_bits(j, out)
            return super().node(j, n)
        a = [self.of(k) for k in n["a"]]
        kind, x = operation(self.s, op, w, a, n.get("pred"), f"_{j}" if op in UNDECIDED else "")
        if kind == "bits":
            number = f"(fp.neg {a[0].number()})" if op == "fneg" else f"(fp.abs {a[0].number()})" if op == "fabs" else None
            self.numbers[j] = Value(self.s, w, x, number and self.s.number(number, w))
        else:
            self.numbers[j] = Value(self.s, w, None, self.s.number(x, w))
        return self.named_bits(j, self.numbers[j])

    def named_bits(self, j, v):
        x = v.bits()
        if x.s[0] == "(" and not x.s.startswith("(_ bv"):
            v._bits = x = self.s.call(x, self.s.fresh(f"n{j}x"))
        return x

    def facts(self):
        """And what the flags nnan and ninf promise, where the source has no value otherwise."""
        out = super().facts()
        for i, guard in self.c["body"]["no_poison_facts"]:
            n = self.nodes[i]
            if n["op"] in S.FLOATS and n["op"] not in COPIES + FROM_INT:
                for flag, test in (("nnan", "fp.isNaN"), ("ninf", "fp.isInfinite")):
                    if flag in n.get("fmf", ()):
                        out += [S.when(S.on(self.value(guard)), f"(not ({test} {self.of(k).number()}))") for k in (*n["a"], i)]
        return out


class Formula:
    """A formula of a claim. `at`: the turn whose nodes it names."""

    def __init__(self, s, at=None):
        self.s, self.at = s, at
        self.guessed = False  # did the bits of a NaN that the formula could pick go into something else?
        self.kept, self.inputs, self.chains = {}, {}, {}

    def chain(self, f, acc):
        """The last step of a fold, as a pair of a formula and what its `acc` stands for."""
        key = id(f), id(acc)
        if key not in self.chains:
            pair = f[2], acc
            for step in f[3:]:
                self.value(*pair)  # from the start on, so that no recursion gets deep
                pair = step, pair
            self.chains[key] = pair, f, acc
        return self.chains[key][0]

    def width(self, f, acc=None):
        return self.at.nodes[f[1]]["w"] if f[0] == "node" else f[1]

    def value(self, f, acc=None):
        """f as a Value. `acc` is what ("acc", w) stands for: a pair of a formula and its own `acc`."""
        key = id(f), id(acc)
        if key not in self.kept:
            self.kept[key] = self._value(f, acc), f, acc  # keeps the ids taken
        return self.kept[key][0]

    def _value(self, f, acc):
        op = f[0]
        if op == "node":
            return self.at.of(f[1])
        if op == "in":
            if f[2] not in self.inputs:
                self.inputs[f[2]] = Value(self.s, f[1], self.s.free(f"in_{len(self.inputs)}_{re.sub('[^A-Za-z0-9]', '_', f[2])}", f[1]))
            return self.inputs[f[2]]
        if op == "acc":
            return self.value(*acc)
        w = f[1]
        if op == "const":
            return Value(self.s, w, S.num(w, f[2]))
        if op == "fold":
            return self.value(*self.chain(f, acc))
        if op == "bits":
            return Value(self.s, w, self.s.call(S.cut(self.value(f[3], acc).bits(), f[2], w)))
        a = [self.value(x, acc) for x in (f[3:] if op == "fcmp" else f[2:])]
        S.need(sum(v.w for v in a) == w if op == "concat" else fits(op, w, [v.w for v in a]), f"{op} with operands of other widths")
        if op == "concat":
            return Value(self.s, w, self.s.call(S.cat(*(v.bits() for v in reversed(a)))))
        if op == "ite" and w in SHAPES:
            test = S.on(a[0].bits())
            if self.computed(f, acc):
                both = f"(ite {test} {a[1].number()} {a[2].number()})"
                return Value(self.s, w, None, self.s.number(both, w), self.pick)
        if op in S.FLOATS or op in ("xmin", "xmax"):
            kind, x = self.as_in_the_code(op, w, a) if op in UNDECIDED else operation(self.s, op, w, a, f[2] if op == "fcmp" else None)
            if kind == "bits":
                return Value(self.s, w, self.s.call(x))
            return Value(self.s, w, None, self.s.number(x, w), None if op in FROM_INT else self.pick)
        r = S.operator(self.s, op, w, [v.bits() for v in a])
        S.need(r.w == w, "a formula of another width")
        return Value(self.s, w, self.s.call(r))

    def as_in_the_code(self, op, w, a):
        """One of UNDECIDED, decided as the node with the same operands does it, if there is one."""
        mine = [v.number() for v in a]
        near = [(j, [self.at.of(k).number() for k in n["a"]]) for j, n in enumerate(self.at.nodes) if (n["op"], n["w"]) == (op, w)] if self.at else []
        for j, given in near:
            if given == mine:
                return operation(self.s, op, w, a, None, f"_{j}")
        kind, out = operation(self.s, op, w, a)
        for j, given in near[7::-1]:
            out = f"(ite (and {' '.join(f'(= {x} {y})' for x, y in zip(mine, given))}) {operation(self.s, op, w, a, None, f'_{j}')[1]} {out})"
        return kind, out

    def computed(self, f, acc):
        """Does this formula come out of floating-point arithmetic? Only then are the bits of a NaN open. An integer of 32 bits looks
        like a NaN as well when it is negative, and is none."""
        op = f[0]
        if op in ("fold", "acc"):
            return self.computed(*(self.chain(f, acc) if op == "fold" else acc))
        if op == "ite":
            return any(self.computed(x, acc) for x in f[3:])
        return op in S.FLOATS and op != "fcmp" and op not in TO_INT

    def pick(self):
        self.guessed = True

    def gives(self, f, t, number=None, acc=None):
        """Can this formula give the bits t, with the right NaNs? `number`: what t reads as, if that has a name."""
        op, w = f[0], self.width(f)
        S.need(t.w == w, "a formula of another width")
        top = S.num(w, 1 << w - 1)
        if op == "acc":
            return self.gives(acc[0], t, number, acc[1])
        if op == "fold":
            last, before = self.chain(f, acc)
            return self.gives(last, t, number, before)
        if op == "fneg":
            return self.gives(f[2], self.s.call(S.app("bvxor", t, top)), number and self.s.number(f"(fp.neg {number})", w), acc)
        if op == "fabs":
            return S.both(S.off(S.cut(t, w - 1, 1)), S.either(self.gives(f[2], t, number, acc), self.gives(f[2], self.s.call(S.app("bvor", t, top)), None, acc)))
        if op == "ite":
            c = S.on(self.value(f[2], acc).bits())
            return f"(ite {c} {self.gives(f[3], t, number, acc)} {self.gives(f[4], t, number, acc)})"
        if op in ("xmin", "xmax"):
            x, y = (self.value(x, acc).number() for x in f[2:])
            return f"(ite (fp.{'lt' if op == 'xmin' else 'gt'} {x} {y}) {self.gives(f[2], t, number, acc)} {self.gives(f[3], t, number, acc)})"
        if op == "concat":
            out, lo = [], 0
            for x in f[2:]:
                out.append(self.gives(x, self.s.call(S.cut(t, lo, self.width(x))), None, acc))
                lo += self.width(x)
            return S.both(*out)
        if op in S.FLOATS and op not in COPIES:
            return f"(= {number or read(t)} {self.value(f, acc).number()})"
        return S.eq(t, self.value(f, acc).bits())


# -- one contract --------------------------------------------------------------------------------

EMPTY = {"kind": "acyclic_function", "body": {"nodes": [], "no_poison_facts": [], "assumes": [], "entry_conditions": []}, "effects": [], "exits": [], "footprint": {"ranges": [], "dependences": []}}


class Floats(S.Claims):
    """S.Claims with numbers in it. `others`: region id -> contract, for the claims about regions that this one runs."""

    def __init__(self, contract=None, others=None, quick=QUICK_MS, real=REAL_MS):
        self.others, self.real_ms = others or {}, real
        self.how = set()  # which question settled each part of a claim, and with which solvers
        self.clashes = 0  # questions with unknown functions on which one solver said sat and the other unsat
        c = contract or EMPTY
        # as S.Claims sets itself up, with turns and text of this file
        self.c, self.s, self.quick, self.long = c, Script(), quick, real
        self.asked, self.solver_ms, self.note = 0, 0.0, ""
        self.loop = c["kind"] == "loop"
        self.k = self.s.free("K", 64) if self.loop else None
        self.affine, self.counts, self.tags, self.kept, self.did = set(), [], 0, {}, []
        self.start = self.first = Turn(self, "_a")
        self.entry = self.at_entry()
        if self.loop:
            self.induct()
        self.first = Turn(self, self.tag())

    # -- questions -------------------------------------------------------------------------------
    def put(self, facts, goal, real, ms):
        """What Bitwuzla says, what Z3 says, and the values from Bitwuzla if it says sat. If one says sat and the other unsat, one of them
        is wrong. With unknown functions neither answer counts then and it is written down, with real operations it is an error."""
        text, start = self.s.text([*facts, f"(not {goal})"], real), time.monotonic()
        said, model = S.ask_bitwuzla(text, ms)
        other = ask_z3(text, ms)
        self.asked += 2
        self.solver_ms += 1000 * (time.monotonic() - start)
        if {said, other} == {"sat", "unsat"}:
            if real:
                raise RuntimeError("one solver says sat and the other unsat")
            self.clashes += 1
            return "unknown", "unknown", {}
        return said, other, model

    def solve(self, facts, goal):
        """For the induction and the other questions of S.Claims: unsat if one solver says so, first without the meaning of the
        operations."""
        asked, start = set(), time.monotonic()
        for real in (False, True):
            text = self.s.text([*facts, f"(not {goal})"], real)
            if text not in asked:
                asked.add(text)
                said, model = S.ask_bitwuzla(text, S.QUICK_MS)
                self.asked += 1
                if said == "unknown":
                    said, model = ask_z3(text, S.QUICK_MS), {}
                if said == "unsat":
                    break
        self.solver_ms += 1000 * (time.monotonic() - start)
        return said, model

    def holds(self, goals, why, sure=True):
        """All goals, each (goal, facts, what it is about). At once first, since most of them hold."""
        if not goals:
            return
        shared = goals[0][1]
        if all(g[1] is shared for g in goals) and len(goals) > 1:
            said, other, _ = self.put(shared, S.both(*(g[0] for g in goals)), False, self.quick)
            if (said, other) == ("unsat", "unsat"):
                self.how.add("structural")
                return
        for goal, facts, about in goals:
            for real in (False, True):
                said, other, model = self.put(facts, goal, real, self.real_ms if real else self.quick)
                if "unsat" in (said, other):
                    self.how.add(("real rounding" if real else "structural") + ("" if said == other else ", Bitwuzla alone" if said == "unsat" else ", Z3 alone"))
                    break
            else:
                if "sat" in (said, other) and sure:
                    raise S.Refuted(f"{why} {about}: false for " + ", ".join(f"{k} = {v:#x}" for k, v in sorted(model.items()))[:600])
                raise S.Undecided(f"{why} {about}: " + ("only with NaNs that this file cannot pick" if "sat" in (said, other) else "no answer in time"))

    # -- claims ----------------------------------------------------------------------------------
    def check(self, kind, claim, what=None, requires=None):
        self.note, self.how = "", set()
        try:
            if kind == "FloatEqual":
                self.equal(claim)
            else:
                self.possible(self.known(self.first))
                {"FloatLaw": self.law, "FloatNest": self.nest, "FloatIdentity": self.identity, "FloatDeadGuard": self.never}[kind](claim)
        except S.Refuted as e:
            return "refuted", str(e)
        except S.Undecided as e:
            return "undecided", str(e)
        except KeyError as e:
            return "unsupported", f"nothing here for {e}"
        except (S.Unsupported, RecursionError) as e:
            return "unsupported", str(e) or "too deep"
        except AssertionError:
            return "unsupported", "the claim puts numbers of different widths together"
        return "agreed", "; ".join(sorted(self.how)) + (f"; {self.note}" if self.note else "")

    def equal(self, claim):
        """Two formulas over free inputs: each can give what the other gives."""
        f = Formula(self.s)
        facts = [S.on(f.value(x).bits()) for x in claim.get("assume", ())]
        for a, b in ((claim["left"], claim["right"]), (claim["right"], claim["left"])):
            x = f.value(a)
            t = x.bits()
            f.guessed = False
            goal = f.gives(b, t, x._number)
            self.holds([(goal, facts, "")], "the two formulas", not f.guessed)

    def identity(self, claim):
        f = Formula(self.s, self.first)
        x = self.first.of(claim["node"])
        self.holds([(f.gives(claim["formula"], x.bits(), x._number), [], f"node {claim['node']}")], "the formula for", not f.guessed)

    def never(self, claim):
        """A condition that is the same in every turn, with invariants that are shown by induction first."""
        i, what, c, phis = claim["index"], claim["what"], self.c, self.c["body"].get("phis", ())
        n = i if what == "node" else c["exits"][i]["cond"] if what == "exit" else c["effects"][i]["guard"]
        S.need(c["body"]["nodes"][n]["w"] == 1, "not a condition")

        def fine(v, kind):
            S.need(kind in ("not nan", "not negative"), kind)
            return f"(not {is_nan(v.number())})" if kind == "not nan" else f"(not (fp.lt {v.number()} {read(S.num(v.w, 0))}))"
        for j, kind in claim["invariants"]:
            self.holds([(fine(self.start.of(phis[j]["init"]), kind), self.entry, f"at the start, {kind}")], f"carried value {j}")
        t = self.first
        kept = [fine(t.of(phis[j]["node"]), kind) for j, kind in claim["invariants"]]
        for j, kind in claim["invariants"]:
            self.holds([(fine(t.of(phis[j]["next"]), kind), [*self.known(t), *kept, S.on(t.value(c["body"]["backedge"]))], f"in the next turn, {kind}")], f"carried value {j}")
        self.possible([*self.known(t), *kept], "no run gets here")
        self.holds([(S.eq(t.value(n), S.num(1, claim["value"])), [*self.known(t), *kept], f"{i} is always {claim['value']}")], what)

    def goes_on(self, t):
        """What holds in a turn that is followed by another one. That no way out is taken then is shown, not believed."""
        c = self.c
        around, stays = S.on(t.value(c["body"]["backedge"])), [S.off(t.value(x["cond"])) for x in c["exits"]]
        if "alone" not in self.kept:
            self.kept["alone"] = self.follows(S.both(*stays), [*self.known(t), around])
        return [around, *(stays if self.kept["alone"] else ())]

    def law(self, claim):
        """Everything the region does, and nothing left out."""
        c, t = self.c, self.first
        nodes, phis, exits, effects = c["body"]["nodes"], c["body"].get("phis", []), c["exits"], c["effects"]
        states = {i: lanes for i, lanes in claim["states"]}
        outputs = {(what, i, j): lanes for what, i, j, lanes in claim["outputs"]}
        if len(states) != len(claim["states"]) or len(outputs) != len(claim["outputs"]):
            raise S.Refuted("something is described twice")
        silent = set(range(len(phis))) - set(states) - self.affine
        if silent:
            raise S.Undecided(f"carried values {sorted(silent)} have no law, and that they go up in equal steps is not proved here")
        goals = []
        known = self.known(t)

        def ask(name, n, lanes, when_):
            f, x, lo = Formula(self.s, t), t.of(n), 0
            for lane in lanes:
                w = f.width(lane)
                if lo + w > x.w:
                    raise S.Refuted(f"{name}: too many bits")
                whole = w == x.w
                goal = f.gives(lane, x.bits() if whole else self.s.call(S.cut(x.bits(), lo, w)), x._number if whole else None)
                goals.append((goal, when_, f"{name}, bit {lo}", not f.guessed))
                lo += w
            if lo != x.w:
                raise S.Refuted(f"{name}: too few bits")
        for i, lanes in states.items():
            ask(f"carried value {i}", phis[i]["next"], lanes, self.goes_on(t))
        wanted = self.does()
        for key, lanes in outputs.items():
            if key not in wanted:
                raise S.Refuted(f"{key} is nothing that the region does")
            what, i, _ = key
            n, own, at = wanted[key]
            earlier = [S.off(t.value(x["cond"])) for x in exits if x["ord"] < at]
            ask(" ".join(map(str, key)), n, lanes, [*earlier, *([] if own is None else [S.on(t.value(own))])])
        for key, (n, *_) in wanted.items():
            if key not in outputs and not self.free_of(key, nodes[n]):
                raise S.Refuted(f"{' '.join(map(str, key))} is not described")
        # First without the facts about a turn, which most formulas do not need. All of one condition are asked together.
        groups = collections.defaultdict(list)
        for goal, when_, name, sure in goals:
            groups[tuple(when_)].append((goal, name, sure))
        for when_, some in groups.items():
            shared = list(when_)
            try:
                self.holds([(goal, shared, name) for goal, name, _ in some], "the formula for", all(sure for *_, sure in some))
            except (S.Refuted, S.Undecided):
                shared = [*known, *when_]
                self.holds([(goal, shared, name) for goal, name, _ in some], "the formula for", all(sure for *_, sure in some))

    def free_of(self, key, n):
        """What a law need not mention: a constant that is no stored value and no result. It can be read off the contract."""
        return n["op"] == "const" and key[0] not in ("value", "result")

    def does(self):
        """(what, i, j) -> (node, the condition under which it matters or None, its place in the order of the turn): all that
        a run of the region leaves behind or shows to others."""
        c, nodes, out = self.c, self.c["body"]["nodes"], {}
        never = lambda n: nodes[n]["op"] == "const" and int(nodes[n]["v"]) == 0  # noqa: E731
        for i, (e, r) in enumerate(zip(c["effects"], c["footprint"]["ranges"])):
            guard, at, kind = e["guard"], e["ord"], e["kind"]
            if never(guard):
                continue
            if kind in S.CALLS:
                out["guard", i, 0] = guard, None, at
                for j, n in enumerate(e["args"]):
                    out["argument", i, j] = n, guard, at
                continue
            changes = kind in ("store", "bulk_fill", "bulk_copy_disjoint", "bulk_copy_overlap")
            if changes:
                out["guard", i, 0] = guard, None, at
            places = {"load": ["addr"], "store": ["addr"], "bulk_fill": ["dst"], "mem_compare": ["lhs", "rhs"], "mem_find": ["ptr"]}.get(kind, ["dst", "src"])
            for j, (place, range_) in enumerate(zip(places, (r, r.get("second")))):
                if r["kind"] != "lut" and not (self.loop and range_["kind"] in ("affine", "invariant")):  # those are start + turn * stride, which is another claim
                    out["address", i, j] = e[place], guard, at
            if "len" in e:
                out["length", i, 0] = e["len"], guard, at
            if kind == "store":
                out["value", i, 0] = e["value"], guard, at
            elif "val" in e:
                out["value", i, 0] = e["val"], guard, at
        # What a value is that was carried, loaded or stored is said elsewhere, so it need not be said again where it leaves the loop.
        said = {n for p in c["body"].get("phis", ()) for n in (p["node"], p["next"])} | {e["value"] for e in c["effects"] if e["kind"] in ("load", "store")}
        for i, x in enumerate(c["exits"]):
            if never(x["cond"]):
                continue
            out["exit", i, 0] = x["cond"], None, x["ord"]
            for j, n in enumerate(x.get("values", ())):
                out["result", i, j] = n, x["cond"], x["ord"]
            for j, n in enumerate(n for some in x.get("live_outs", ()) for n in some):
                if n not in said:
                    out["after", i, j] = n, x["cond"], x["ord"]
        return out

    def nest(self, claim):
        self.law(claim["outer"])
        calls = {i: e for i, e in enumerate(self.c["effects"]) if e["kind"] in S.CALLS}
        parts = {i: inner for i, inner in claim["parts"]}
        if parts.keys() != calls.keys():
            raise S.Refuted("not every region that this one runs is described")
        for i, inner in parts.items():
            e = calls[i]
            child = self.others.get(e["child" if e["kind"] == "loop_call" else "callee"])
            S.need(child is not None, f"no contract for what effect {i} runs")
            kind = inner["claim"]
            floats = kind in SAYS
            S.need(floats or kind in S.SAYS, f"no translation of {kind}")
            said, why = (Floats(child, self.others) if floats else S.Claims(child)).check(kind, inner)
            if said != "agreed":
                raise {"refuted": S.Refuted, "undecided": S.Undecided}.get(said, S.Unsupported)(f"effect {i}: {why}")
            self.how |= {x for x in why.split("; ") if x}


# -- many claims at once -------------------------------------------------------------------------

_near = {}


def near(path, contract):
    """Region id -> contract, for all regions of the same module in the same file."""
    if path not in _near:
        _near.clear()  # one file at a time stays in memory
        _near[path] = collections.defaultdict(dict)
        with open(path, "rb") as f:
            for line in f:
                c = json.loads(line)
                if "kind" in c and "body" in c:
                    _near[path][c["metadata"].get("module")][c["metadata"].get("region_id")] = c
    return _near[path][contract["metadata"].get("module")]


def look(job):
    row, (path, at) = job
    with open(path, "rb") as f:
        f.seek(at)
        contract = json.loads(f.readline())
    out, region = [], None
    for k, p in enumerate(row["proofs"]):
        if p["says"] not in SAYS:
            continue
        start, before, clashes = time.process_time(), region.asked if region else 0, region.clashes if region else 0
        try:
            region = region or Floats(contract)
            region.others = near(path, contract) if p["says"] == "FloatNest" else {}
            answer, why = region.check(p["says"], p["claim"], p.get("what"), p.get("requires"))
        except Exception as e:  # a mistake in this file, or a contract unlike all others. Never an agreement
            answer, why = "error", repr(e)
        out.append({"crate": row["crate"], "digest": row["digest"], "region": row["region"], "proof": k, "says": p["says"], "answer": answer, "why": why,
                    "asked": region.asked - before if region else 0, "clashes": region.clashes - clashes if region else 0, "seconds": round(time.process_time() - start, 3)})
    return out


def main(argv):
    p = argparse.ArgumentParser(description="Asks a second, separate translator about the floating-point claims in a discovered.json.")
    p.add_argument("discovered")
    p.add_argument("contracts", nargs="+")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--every", type=int, default=1, help="only each n-th region that has such a claim")
    p.add_argument("--first", type=int, default=0, help="where to begin")
    p.add_argument("--out")
    args = p.parse_args(argv)
    rows = [r for r in json.loads(Path(args.discovered).read_text()) if any(x["says"] in SAYS for x in r["proofs"])][args.first::args.every]
    places = S.find(args.contracts, {r["digest"] for r in rows})
    jobs = [(r, places[r["digest"]]) for r in rows if r["digest"] in places]
    lost, start, answers = len(rows) - len(jobs), time.monotonic(), []
    with open(args.out or os.devnull, "w", buffering=1) as out:
        for (row, _), some in S.each(look, jobs, args.workers):
            for a in some if some is not None else [{"region": row["region"], "says": "?", "answer": "error", "why": "the worker died three times", "asked": 0, "clashes": 0, "seconds": 0}]:
                answers.append(a)
                out.write(json.dumps(a) + "\n")
                if a["answer"] in ("refuted", "error"):
                    print(f"{a['answer'].upper()} {a['region']} {a['says']}: {a['why']}", flush=True)
    names = ("agreed", "refuted", "undecided", "unsupported", "error")
    print(f"{'claims':16}{'all':>7}" + "".join(f"{n:>13}" for n in names))
    for says in (*SAYS, "?"):
        count = collections.Counter(a["answer"] for a in answers if a["says"] == says)
        if count:
            print(f"{says:16}{sum(count.values()):7}" + "".join(f"{count[n]:13}" for n in names))
    how = collections.Counter(a["why"] for a in answers if a["answer"] == "agreed")
    for why, n in how.most_common(12):
        print(f"  {n:6} agreed: {why}")
    print(f"{len(jobs)} regions, {sum(a['asked'] for a in answers)} questions, {sum(a['clashes'] for a in answers)} on which the solvers contradict each other, {sum(a['seconds'] for a in answers):.0f} CPU s, {time.monotonic() - start:.0f} s" + (f", {lost} CONTRACTS NOT FOUND" if lost else ""))
    return 1 if lost or any(a["answer"] in ("refuted", "error") for a in answers) else 0


if __name__ == "__main__":
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
    sys.setrecursionlimit(20000)
    sys.exit(main(sys.argv[1:]))
