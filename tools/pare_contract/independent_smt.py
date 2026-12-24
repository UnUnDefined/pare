"""A second opinion on proved claims, from the raw JSON of a contract to SMT-LIB2 text and a solver.

    python3 -B tools/pare_contract/independent_smt.py [--workers N] [--out FILE] <discovered.json> <directory of contracts> ...

The checker (verify.py, laws.py) sends Bitwuzla and Z3 the same terms, built and simplified by terms.py. When a term is
wrong, both solvers agree on the wrong question: the table read at T[i - 1] was such a case. So this file shares nothing
with it. It imports no module of this package, has no term rewriter, and says in its own words what every operator, every
x86 instruction and every law means. All that both sides have in common is the JSON.

`Claims(contract).check(kind, claim)` answers

  agreed      every question about the claim is unsat
  refuted     a solver found values for which the claim is false. They are in `why`
  undecided   a solver gave up, or this file has only a sufficient test for that claim and it failed
  unsupported something here is not translated
  empty       the claim says nothing that could be false (a function without loops, described by its own terms)

What a turn is. Every value a loop carries is a free symbol, except those that go up by the same step in each turn
(`affine`): these are start + K * step, if that is proved here by induction. K is the number of the turn. A load, the
result of a call and an undefined value are free symbols, new in every turn. A dead guard that cannot be shown that way is
tried again with memory as an array of bytes, so that a load sees what the turn has stored.

What a law means. "s' = s + e, where e does not depend on s" says that such an e exists. For most laws that can be asked
without a quantifier: take the same turn twice, with the same data and two different values of s, and the two results have
to fit one e. No e has to be guessed, and none is taken from the claim or from the checker.

Values that the source leaves open (a flag that does not hold, a shift by too much) are what SMT-LIB says they are, with two
exceptions. A `freeze` of such a value is a free symbol. And an instruction may differ from the expression it covers where that
has no value: such claims are agreed on with a note, because the checker does not say what they rest on. Reading a table outside
its bounds gives an unknown value.

What comes from outside. An argument, a loaded value or the result of a call may be undef or poison unless the contract says
`noundef`, and silence is no promise. Then its `range` and `nonnull` are not used, since LLVM only makes the value poison where
they do not hold. A freeze of anything made from it is a free symbol, one for every freeze and never one for two. A
freeze of a value that may be missing has to carry a number of its own (`x`) if it is used more than once: without one, two freezes
of the source may have become one node, and the claim is not looked at. `needs` lists, after `check`, what an agreed claim takes for granted and the
contract does not promise: that a value used more than once is one value, and that the two sides of an `or disjoint` are disjoint.
"""
import argparse
import collections
import ctypes
import hashlib
import json
import multiprocessing.connection
import os
import re
import sys
import time
from pathlib import Path
from typing import NamedTuple

import bitwuzla
import z3

QUICK_MS, LONG_MS = 1000, 10000
LARGEST_TABLE = 1 << 16
LARGEST_COPY = 64  # bytes of a block copy that are written out one by one
WORKERS = 3
WORD = re.compile(r"[A-Za-z_]\w*")


class Unsupported(Exception):
    pass


class Undecided(Exception):
    pass


class Refuted(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Unsupported(why)


# -- text ----------------------------------------------------------------------------------------

class T(NamedTuple):
    """SMT-LIB2 text of a bit-vector, and its width. A condition is plain text of sort Bool."""
    s: str
    w: int


def num(w, v):
    return T(f"(_ bv{v % (1 << w)} {w})", w)


def app(op, *a):
    return T(f"({op} {' '.join(x.s for x in a)})", a[0].w)


def cut(x, lo, w):
    assert 0 <= lo and 0 < w and lo + w <= x.w
    return T(f"((_ extract {lo + w - 1} {lo}) {x.s})", w)


def wide(x, w, how="zero"):
    assert w >= x.w
    return T(f"((_ {how}_extend {w - x.w}) {x.s})", w) if w > x.w else x


def fit(x, w):
    return cut(x, 0, w) if w < x.w else wide(x, w)


def cat(*high_first):
    return T(f"(concat {' '.join(x.s for x in high_first)})", sum(x.w for x in high_first)) if len(high_first) > 1 else high_first[0]


def test(op, x, y):
    assert x.w == y.w
    return f"({op} {x.s} {y.s})"


def eq(x, y):
    return test("=", x, y)


def on(x):
    assert x.w == 1
    return f"(= {x.s} #b1)"


def off(x):
    return f"(not {on(x)})"


def bit(c):
    return T(f"(ite {c} #b1 #b0)", 1)


def pick(c, x, y):
    assert x.w == y.w
    return T(f"(ite {c} {x.s} {y.s})", x.w)


def both(*cs):
    return "true" if not cs else cs[0] if len(cs) == 1 else f"(and {' '.join(cs)})"


def either(*cs):
    return "false" if not cs else cs[0] if len(cs) == 1 else f"(or {' '.join(cs)})"


def when(c, x):
    return f"(=> {c} {x})"


def bits_of(x):
    return [cut(x, i, 1) for i in range(x.w)]


def bytes_of(x):
    assert x.w % 8 == 0
    return [cut(x, i, 8) for i in range(0, x.w, 8)]


class Script:
    """Declarations and definitions by name, in the order they were asked for."""

    def __init__(self):
        self.lines, self.uses = {}, {}  # name -> its line, -> the names in it

    def _add(self, name, line, text=""):
        assert name not in self.lines, name
        self.lines[name], self.uses[name] = line, set(WORD.findall(text)) & self.lines.keys()
        return name

    def free(self, name, w):
        if name not in self.lines:
            self._add(name, f"(declare-const {name} (_ BitVec {w}))")
        return T(name, w)

    def memory(self, name):
        if name not in self.lines:
            self._add(name, f"(declare-const {name} (Array (_ BitVec 64) (_ BitVec 8)))")
        return name

    def call(self, x, name=None):
        """The same value under a short name, so that text does not grow with every use."""
        return T(self._add(name or f"t{len(self.lines)}", f"(define-fun {name or f't{len(self.lines)}'} () (_ BitVec {x.w}) {x.s})", x.s), x.w)

    def call_memory(self, text):
        name = f"m{len(self.lines)}"
        return self._add(name, f"(define-fun {name} () (Array (_ BitVec 64) (_ BitVec 8)) {text})", text)

    def text(self, facts):
        """A whole question: only the definitions that the facts use."""
        used, stack = set(), [x for f in facts for x in WORD.findall(f) if x in self.lines]
        while stack:
            x = stack.pop()
            if x not in used:
                used.add(x)
                stack += self.uses[x]
        return "\n".join(["(set-logic QF_ABV)", *(line for name, line in self.lines.items() if name in used), *(f"(assert {f})" for f in facts)]) + "\n"


# -- solvers -------------------------------------------------------------------------------------

def ask_bitwuzla(text, ms):
    """('sat', 'unsat' or 'unknown', values of the symbols if sat)."""
    options = bitwuzla.Options()
    options.set(bitwuzla.Option.TIME_LIMIT_PER, ms)
    options.set(bitwuzla.Option.PRODUCE_MODELS, True)
    parser = bitwuzla.Parser(bitwuzla.TermManager(), options)
    parser.parse(text, True, False)
    solver = parser.bitwuzla()
    said = solver.check_sat()
    if said == bitwuzla.Result.UNSAT:
        return "unsat", {}
    if said != bitwuzla.Result.SAT:
        return "unknown", {}
    return "sat", {str(t.symbol()): int(solver.get_value(t).value(10)) for t in parser.get_declared_funs() if t.sort().is_bv()}


def ask_z3(text, ms):
    context = z3.Context()
    solver = z3.SolverFor("QF_ABV", ctx=context)
    solver.set("timeout", ms)
    solver.from_string(text)
    return str(solver.check())


# -- what an operator of the contract computes ---------------------------------------------------

def table_read(s, data, n, at, outside):
    """n bytes from a constant table at a 64-bit byte offset, lowest byte first, as a tree of comparisons with one leaf for
    each offset. Any offset that does not leave room for n bytes gives `outside`."""
    last = len(data) - n
    need(at.w == 64 and last < LARGEST_TABLE, "a very large table")
    if last < 0:
        return outside

    def tree(lo, hi):
        if lo == hi:
            return num(8 * n, int.from_bytes(data[lo:lo + n], "little")).s
        middle = (lo + hi + 1) // 2
        return f"(ite (bvult {at.s} {num(64, middle).s}) {tree(lo, middle - 1)} {tree(middle, hi)})"
    return s.call(T(f"(ite (bvule {at.s} {num(64, last).s}) {tree(0, last)} {outside.s})", 8 * n))


def first_set(x, w, from_top):
    """Zeros before the first set bit, counted from one end. All of them if there is none."""
    out = num(w, x.w)
    for i in range(x.w) if from_top else reversed(range(x.w)):  # the test that is written last is asked first
        out = pick(on(cut(x, i, 1)), num(w, x.w - 1 - i if from_top else i), out)
    return out


def crc32c(s, crc, data):
    """Bit by bit, reflected, polynomial 0x1EDC6F41."""
    for byte in bytes_of(data):
        crc = s.call(app("bvxor", crc, wide(byte, 32)))
        for _ in range(8):
            half = app("bvlshr", crc, num(32, 1))
            crc = s.call(pick(on(cut(crc, 0, 1)), app("bvxor", half, num(32, 0x82F63B78)), half))
    return crc


PLAIN = {"add": "bvadd", "gep": "bvadd", "sub": "bvsub", "mul": "bvmul", "udiv": "bvudiv", "urem": "bvurem", "sdiv": "bvsdiv", "srem": "bvsrem",
         "shl": "bvshl", "lshr": "bvlshr", "ashr": "bvashr", "and": "bvand", "or": "bvor", "xor": "bvxor"}
TESTS = {"eq": "=", "ne": "distinct", "ult": "bvult", "ule": "bvule", "ugt": "bvugt", "uge": "bvuge", "slt": "bvslt", "sle": "bvsle", "sgt": "bvsgt", "sge": "bvsge"}
FLOATS = set("fadd fsub fmul fdiv frem minnum maxnum minimum maximum minimumnum maximumnum copysign fneg fabs sqrt ffloor fceil ftrunc fround froundeven "
             "sitofp uitofp fptosi fptoui fptosi_sat fptoui_sat fpext fptrunc fma fmuladd fcmp".split())


def exact(op, x, y):
    """The sum, difference or product in twice the width, where nothing is lost. The first letter of op says how to read x and y."""
    how, big = "sign" if op[0] == "s" else "zero", 2 * x.w + 1
    return app({"add": "bvadd", "sub": "bvsub", "mul": "bvmul"}[op[1:4]], wide(x, big, how), wide(y, big, how))


def in_bounds(op, r, w):
    """Does the exact result fit w bits?"""
    return eq(wide(cut(r, 0, w), r.w, "sign" if op[0] == "s" else "zero"), r)


def operator(s, op, w, a):
    """One operator of the contract's expression graph."""
    x, y = a[0], a[1] if len(a) > 1 else None
    if op in PLAIN:
        return app(PLAIN[op], x, y)
    if op in TESTS:
        return bit(test(TESTS[op], x, y))
    if op == "not":
        return app("bvnot", x)
    if op == "freeze":
        return x
    if op == "ite":
        return pick(on(x), y, a[2])
    if op == "zext":
        return wide(x, w)
    if op == "sext":
        return wide(x, w, "sign")
    if op == "trunc":
        return cut(x, 0, w)
    if op in ("umin", "umax", "smin", "smax"):
        return pick(test(f"bv{op[0]}l{'e' if op[1:] == 'min' else 't'}", *((x, y) if op[1:] == "min" else (y, x))), x, y)
    if op == "abs":
        return pick(test("bvslt", x, num(w, 0)), app("bvneg", x), x)
    if op == "ctpop":
        return app("bvadd", num(w, 0), *(fit(b, w) for b in bits_of(x)))
    if op in ("ctlz", "cttz"):
        return first_set(x, w, op == "ctlz")
    if op == "bswap":
        return cat(*bytes_of(x))
    if op == "bitreverse":
        return cat(*bits_of(x))
    if op in ("fshl", "fshr"):
        by = wide(app("bvurem", a[2], num(w, w)), 2 * w)
        return cut(app("bvshl", cat(x, y), by), w, w) if op == "fshl" else cut(app("bvlshr", cat(x, y), by), 0, w)
    if op == "crc32c":
        return crc32c(s, x, y)
    least, most = num(w, 1 << w - 1), num(w, (1 << w - 1) - 1)
    if op in ("ushl_sat", "sshl_sat"):
        r = app("bvshl", x, y)
        fits = eq(app("bvlshr" if op[0] == "u" else "bvashr", r, y), x)
        return pick(fits, r, num(w, -1) if op[0] == "u" else pick(test("bvslt", x, num(w, 0)), least, most))
    if op.endswith("_ov"):
        return bit(f"(not {in_bounds(op, s.call(exact(op, x, y)), x.w)})")
    if op.endswith("_sat"):
        r = s.call(exact(op, x, y))
        top = pick(on(cut(r, r.w - 1, 1)), least, most) if op[0] == "s" else num(w, -1 if op[1:4] == "add" else 0)
        return pick(in_bounds(op, r, w), cut(r, 0, w), top)
    raise Unsupported(f"operator {op}")


def flag_holds(op, flag, w, a):
    """The condition under which this flag of the source does not make the result undefined, or None if that is not used."""
    x, y = a[0], a[1] if len(a) > 1 else None
    if op in ("add", "sub", "mul") and flag in ("nuw", "nsw"):
        kind = flag[1] + op
        return in_bounds(kind, exact(kind, x, y), w)
    if op == "gep":  # an unsigned address plus an offset, signed unless it says nuw
        big = w + 2
        r = app("bvadd", wide(x, big), wide(y, big, "zero" if flag == "nuw" else "sign"))
        return eq(cut(r, w, 2), num(2, 0))
    if op == "shl" and flag in ("nuw", "nsw"):
        return both(test("bvult", y, num(w, w)), eq(app("bvlshr" if flag == "nuw" else "bvashr", app("bvshl", x, y), y), x)) if w > 1 else None
    if op == "or" and flag == "disjoint":
        return eq(app("bvand", x, y), num(w, 0))
    if flag == "exact" and op in ("lshr", "ashr"):  # no set bit is lost
        return both(test("bvult", y, num(w, w)), eq(app("bvshl", app("bvlshr", x, y), y), x)) if w > 1 else None
    if flag == "exact" and op in ("udiv", "sdiv"):
        return eq(app("bvurem" if op == "udiv" else "bvsrem", x, y), num(w, 0))
    if op == "zext" and flag == "nneg":
        return test("bvsge", x, num(x.w, 0))
    if op == "trunc" and flag in ("nuw", "nsw"):
        return eq(wide(cut(x, 0, w), x.w, "zero" if flag == "nuw" else "sign"), x)
    return None


# -- one turn ------------------------------------------------------------------------------------

CALLS = ("loop_call", "fn_call")
OPEN = "equal wherever the source has a value, and only there"
SAME = ""  # the tag of what all copies of a turn share


class Turn:
    """One turn of a loop or one run of a function without loops. `vary`: carried values that are other symbols here than in
    the first copy. `data`: a tag for everything the turn takes in. `values`: numbers for carried values."""

    def __init__(self, region, tag, vary=(), data=SAME, values=None, arrays=False):
        self.r, self.c, self.s = region, region.c, region.s
        self.tag, self.vary, self.data, self.values, self.arrays = tag, set(vary), data, values or {}, arrays
        self.memo, self.nodes = {}, self.c["body"]["nodes"]
        self.open = {}, {}  # node -> one bit: does the source leave its value open? None: never. In doubt no, and in doubt yes
        self.before = [self.s.memory(f"M{data}")] if arrays else None  # memory before effect i
        self.rough = False  # was something about memory left open?
        self.named = False  # two contracts are compared: a global is known by its name and not by its number

    def value(self, i):
        stack = [i]
        while stack:
            j = stack[-1]
            if j in self.memo:
                stack.pop()
                continue
            todo = [k for k in self.nodes[j].get("a", ()) if k not in self.memo]
            if todo:
                stack += todo
                continue
            n = self.nodes[j]
            x = self.node(j, n) if n.get("a") else self.leaf(j, n)
            assert x.w == n["w"], (n, x.w)
            self.memo[j] = self.s.call(x, f"n{j}{self.tag}") if x.s[0] == "(" and not x.s.startswith("(_ bv") else x
            stack.pop()
        return self.memo[i]

    def node(self, j, n):
        if n["op"] in FLOATS:  # nothing is known about the number
            return self.s.free(f"float{j}{self.data}", n["w"])
        if n["op"] == "freeze":  # any value will do if there is none, but the same one for everybody
            x, left = self.memo[n["a"][0]], self.undefined(n["a"][0], True)
            if left is None:
                return x
            need(n.get("x") is not None or self.uses(j) < 2, "a freeze without a number that is used more than once: it may be two of them")
            return pick(on(left), self.s.free(f"frozen{j}{self.data}", n["w"]), x)
        return operator(self.s, n["op"], n["w"], [self.memo[k] for k in n["a"]])

    def undefined(self, i, doubt=False):
        """Does the source leave the value of a node open, because a flag does not hold or a shift goes too far, there or below?
        One bit, or None if that cannot happen. What enters a turn has a value. The answer errs on the side of no, which is
        the careful one for whoever is excused where there is no value. With `doubt` it errs on the side of yes, for a `freeze`."""
        self.value(i)
        stack, known = [i], self.open[doubt]
        while stack:
            j = stack[-1]
            n = self.nodes[j]
            d = self.c["live_ins"][n["x"]]["def"] if doubt and n["op"] == "livein" and not self.c["live_ins"][n["x"]].get("noundef") else None
            below = [d] if d is not None else [] if n["op"] == "freeze" or n["op"] in FLOATS else n.get("a", [])
            todo = [k for k in below if k not in known]
            if j in known or not todo:
                if j not in known:
                    if d is not None:
                        known[j] = known[d]
                    else:
                        some = (self.breaks(n, [self.memo[k] for k in below], [known[k] for k in below], doubt) if below else []) or ["true"] * (doubt and (n["op"] in FLOATS or not below and self.missing(n)))
                        known[j] = self.s.call(bit(either(*some)), f"{'doubt' if doubt else 'open'}{j}{self.tag}") if some else None
                stack.pop()
            stack += todo if j not in known else []
        return known[i]

    def uses(self, i):
        """In how many places is node i looked at, by other nodes or by what the turn does?"""
        c = self.c
        out = [k for n in self.nodes for k in n.get("a", ())] + [p["next"] for p in c["body"].get("phis", ())]
        for e in c["effects"]:
            out += [e.get(k) for k in ("guard", "addr", "value", "val", "len", "dst", "src", "ptr", "lhs", "rhs")] + e.get("args", []) + e.get("exits", [])
        for x in c["exits"]:
            out += [x["cond"], *x.get("values", ()), *(k for ks in x.get("live_outs", ()) for k in (ks if isinstance(ks, list) else [ks]))]
        return out.count(i)

    def missing(self, n):
        """May this value from outside the turn be undef or poison, as far as the contract says?"""
        op, x, c = n["op"], n.get("x"), self.c
        if op in ("arg", "livein", "load", "mem_result"):
            of = {"arg": c.get("args") or (c.get("function") or {}).get("args") or [], "livein": c.get("live_ins", [])}.get(op, c["effects"])[x:x + 1]
            if op == "load" and c["footprint"]["ranges"][x]["kind"] == "lut" and c["globals"][of[0]["global"]]["bytes"] is not None:
                return False  # the bytes are there to see, and a read outside them has a symbol of its own already
            return not (of and of[0].get("noundef"))
        if op == "oload":
            return not c["function"]["effects"][x].get("noundef")
        if op == "phi":
            return not c["body"]["phis"][x].get("noundef")
        if op == "call_out":
            return not any(e.get("noundef") for e in c["effects"] if any(c["body"]["nodes"][k] is n for k in e.get("returns", ())))
        if op == "freeze":
            return False  # that is what it is for
        if op == "opaque":
            return c["body"]["opaque"][x] != "alloca"
        return op not in ("const", "global", "iter", "call_exit")

    @staticmethod
    def breaks(n, a, left, doubt):
        """The conditions, one of which is enough. `left`: the same for each input of the node."""
        op, w = n["op"], n["w"]
        if op == "ite":  # only the side that is taken counts
            return [on(x) for x in left[:1] if x is not None] + [both(side(a[0]), on(x)) for side, x in ((on, left[1]), (off, left[2])) if x is not None]
        out = [on(x) for x in left if x is not None]
        if op in ("and", "or") and w == 1 and out and not doubt:  # it may stand for a choice: where the other input decides, there is a value
            decides = off if op == "and" else on
            return [both(on(x), either(f"(not {decides(y)})", *([] if z is None else [on(z)]))) for x, y, z in ((left[0], a[1], left[1]), (left[1], a[0], left[0])) if x is not None]
        if op in ("shl", "lshr", "ashr", "ushl_sat", "sshl_sat"):
            out.append(test("bvuge", a[1], num(w, w))) if not re.fullmatch(r"#b[01]+|\(_ bv\d+ \d+\)", a[1].s) else None
        if not doubt:
            return out + [f"(not {f})" for f in (flag_holds(op, flag, w, a) for flag in n.get("f", ())) if f]
        if op in ("ctlz", "cttz", "abs"):  # LLVM has forms of these that promise not to see this input, and the contract does not tell them apart
            out.append(eq(a[0], num(a[0].w, 1 << w - 1 if op == "abs" else 0)))
        for flag in n.get("f", ()):
            f = None if flag == "inbounds" else flag_holds(op, flag, w, a)  # which object it stays in is not in the graph
            if flag == "samesign":
                f = eq(cut(a[0], a[0].w - 1, 1), cut(a[1], a[1].w - 1, 1))
            out.append(f"(not {f})" if f else "true")
        return out

    def leaf(self, j, n):
        op, w, x = n["op"], n["w"], n.get("x")
        if op == "const":
            return num(w, int(n["v"]))
        if op == "phi":
            return self.phi(x)
        if op == "iter":
            return self.r.k
        if op == "global" and self.named:
            g = self.c["globals"][x]
            return self.s.free("global_" + hashlib.sha256(json.dumps([g["name"], g["size"], g["bytes"], None if g["name"] else [self.tag, x]]).encode()).hexdigest()[:24], w)
        if op in ("arg", "global", "opaque", "oload"):  # the same during the whole loop
            return self.s.free(f"{op}{x}", w)
        if op == "livein":
            d = self.c["live_ins"][x]["def"]
            return self.value(d) if d is not None else self.s.free(f"livein{x}", w)
        if op == "load":
            return self.load(x, w)
        if op == "undef":
            return self.s.free(f"undef{j}{self.data}", w)
        if op in ("mem_result", "call_exit", "call_out"):
            return self.s.free(f"{op}{x}{self.data}", w)
        raise Unsupported(f"{op} inside a turn")

    def phi(self, x):
        w = self.nodes[self.c["body"]["phis"][x]["node"]]["w"]
        if x in self.r.affine:
            return self.r.after(x, self.r.k)
        return num(w, self.values[x]) if x in self.values else self.s.free(f"s{x}{self.tag if x in self.vary else SAME}", w)

    def load(self, i, w):
        e = self.c["effects"][i]
        if self.c["footprint"]["ranges"][i]["kind"] == "lut":
            g = self.c["globals"][e["global"]]
            outside = self.s.free(f"outside{i}{self.data}", w)
            return outside if g["bytes"] is None else table_read(self.s, bytes.fromhex(g["bytes"]), e["bytes"], self.value(e["object_offset"]), outside)
        return self.read(self.memory(i), self.value(e["addr"]), e["bytes"]) if self.arrays else self.s.free(f"load{i}{self.data}", w)

    # -- memory as an array ----------------------------------------------------------------------
    def read(self, m, at, n):
        return cat(*(T(f"(select {m} {app('bvadd', at, num(64, i)).s})", 8) for i in reversed(range(n))))

    def write(self, m, guard, at, parts):
        """parts: bytes, or None for what is not known."""
        new = m
        for i, x in enumerate(parts):
            new = f"(store {new} {app('bvadd', at, num(64, i)).s} {x.s})"
        return self.s.call_memory(f"(ite {on(guard)} {new} {m})")

    def length(self, e):
        n = self.nodes[e["len"]]
        return int(n["v"]) if n["op"] == "const" and int(n["v"]) <= LARGEST_COPY else None

    def memory(self, i):
        while len(self.before) <= i:
            j = len(self.before) - 1
            e, m = self.c["effects"][j], self.before[-1]
            kind = e["kind"]
            if kind == "store":
                m = self.write(m, self.value(e["guard"]), self.value(e["addr"]), bytes_of(self.value(e["value"])))
            elif kind.startswith("bulk") and self.length(e) is not None:
                n = self.length(e)
                parts = [self.value(e["val"])] * n if kind == "bulk_fill" else [self.read(m, app("bvadd", self.value(e["src"]), num(64, k)), 1) for k in range(n)]
                m = self.write(m, self.value(e["guard"]), self.value(e["dst"]), parts)
            elif kind.startswith("bulk") or kind in CALLS and e["writes"]:
                self.rough, m = True, self.r.unknown_memory(self, j, e, m) if self.named else self.s.memory(f"M{j}after{self.data}{self.tag}")
            self.before.append(m)
        return self.before[i]

    # -- what is known ---------------------------------------------------------------------------
    def facts(self):
        """What holds in every turn, because the source would be undefined otherwise or the C library says so."""
        out, body = [], self.c["body"]
        for i, guard in body["no_poison_facts"]:
            n = self.nodes[i]
            if n["op"] not in FLOATS:
                a = [self.value(k) for k in n["a"]]
                out += [when(on(self.value(guard)), f) for f in (flag_holds(n["op"], flag, n["w"], a) for flag in n.get("f", ())) if f]
        out += [when(on(self.value(guard)), on(self.value(i))) for i, guard in body["assumes"]]
        for i, e in enumerate(self.c["effects"]):
            kind = e["kind"]
            if kind == "bulk_copy_disjoint":
                p, q, n = (self.value(e[k]) for k in ("dst", "src", "len"))
                out.append(when(on(self.value(e["guard"])), either(eq(p, q), both(test("bvule", n, app("bvsub", p, q)), test("bvule", n, app("bvsub", q, p))))))
            elif kind == "mem_compare":
                p, q, n, r = (self.value(e[k]) for k in ("lhs", "rhs", "len", "value"))
                out.append(when(both(on(self.value(e["guard"])), either(eq(p, q), eq(n, num(64, 0)))), eq(r, num(r.w, 0))))
            elif kind == "mem_find":
                p, n, r = (self.value(e[k]) for k in ("ptr", "len", "value"))
                out.append(when(on(self.value(e["guard"])), either(eq(r, num(64, 0)), test("bvult", app("bvsub", r, p), n))))
        return out

    def formula(self, x):
        """A formula of a claim: nested lists over the nodes of the contract."""
        op = x[0]
        if op == "node":
            return self.value(x[1])
        if op == "turn":
            return self.r.k
        if op == "next":
            return self.next(x[1])
        w = x[1]
        if op == "const":
            return num(w, x[2])
        if op == "table":
            y = self.s.call(self.formula(x[3]))
            need(y.w <= 12 and len(x[2]) == 1 << y.w, "a table of another size")
            out = num(w, x[2][0])
            for i, v in enumerate(x[2][1:], 1):
                out = pick(eq(y, num(y.w, i)), num(w, v), out)
            return self.s.call(out)
        if op == "matrix":
            return self.s.call(xor_of_columns(x[2], self.s.call(self.formula(x[3])), w))
        if op == "bits":
            return cut(self.formula(x[3]), x[2], w)
        a = [self.s.call(self.formula(y)) for y in x[2:]]
        return cat(*a) if op == "concat" else operator(self.s, op, w, a)

    def next(self, i):
        return self.value(self.c["body"]["phis"][i]["next"])


def xor_of_columns(columns, x, w):
    need(len(columns) == x.w, "a matrix of another size")
    return app("bvxor", num(w, 0), *(pick(on(cut(x, j, 1)), num(w, c), num(w, 0)) for j, c in enumerate(columns)))


# -- one contract --------------------------------------------------------------------------------

class Claims:
    """A contract, and what is proved here about each of its turns before any claim is looked at."""

    def __init__(self, contract, quick=QUICK_MS, long=LONG_MS):
        self.c, self.s, self.quick, self.long = contract, Script(), quick, long
        self.asked, self.solver_ms = 0, 0.0
        self.loop = contract["kind"] == "loop"
        self.k = self.s.free("K", 64) if self.loop else None
        self.affine, self.counts, self.tags, self.kept = set(), [], 0, {}
        self.did = []  # effects that are not written out: what they were given, and the memory after them
        self.needs = []  # what the last claim takes for granted
        self.start = self.first = Turn(self, "_a")  # `start` is only asked for what the turn does not change
        self.entry = self.at_entry()
        if self.loop:
            self.induct()

    # -- questions -------------------------------------------------------------------------------
    def valid(self, goal, facts, why="", exactly=True):
        """Does the goal follow from the facts? Raises if it does not. Not `exactly`: then nothing is known, as the goal says
        more than the claim does."""
        said, model = self.solve(facts, goal)
        if said == "unsat":
            return
        if said == "sat" and exactly:
            raise Refuted(f"{why}: false for " + ", ".join(f"{k} = {v:#x}" for k, v in sorted(model.items()) if k[0] != "t")[:600])
        raise Undecided(why + (": the witness tried here does not work" if said == "sat" else ": no answer in time"))

    def follows(self, goal, facts):
        return self.solve(facts, goal)[0] == "unsat"

    def solve(self, facts, goal):
        wrong, start = f"(not {goal})", time.monotonic()
        self.asked += 1
        try:
            said, model = ask_bitwuzla(self.s.text([*facts, wrong]), self.quick)
            if said == "unknown" and facts and ask_bitwuzla(self.s.text([wrong]), self.quick)[0] == "unsat":
                return "unsat", {}  # many facts can be in the way where none is needed
            if said == "unknown":
                text = self.s.text([*facts, wrong])
                said = ask_z3(text, self.long)
                if said != "unsat":
                    said, model = ask_bitwuzla(text, self.long)
            elif said == "sat" and ask_z3(self.s.text([*facts, wrong]), self.quick) == "unsat":
                raise RuntimeError("Bitwuzla says sat and Z3 says unsat")
            return said, model
        finally:
            self.solver_ms += 1000 * (time.monotonic() - start)

    def tag(self):
        self.tags += 1
        return f"_{self.tags}"

    # -- induction -------------------------------------------------------------------------------
    def at_entry(self):
        """What the contract says about the state before the region. Nodes used here do not depend on the turn."""
        c, v = self.c, self.start.value
        out = [on(v(i)) for i in c["body"]["entry_conditions"]]
        f = c.get("function") or {}
        if self.loop and f.get("complete") and f.get("enter") is not None:
            out.append(on(v(f["enter"])))
        for i, a in enumerate(c.get("args") or f.get("args") or ()):
            if a["w"] and any(n["op"] == "arg" and n["x"] == i for n in c["body"]["nodes"]):
                x = self.s.free(f"arg{i}", a["w"])
                if a.get("noundef"):  # else it is poison where that does not hold, and nobody has to notice
                    out += [f"(not {eq(x, num(x.w, 0))})"] if a["nonnull"] else []
                    out += self.within(x, a.get("range"))
        for live in c.get("live_ins", ()):
            out += self.within(v(live["node"]), live.get("range")) if live.get("noundef") else []
        return out

    def within(self, x, r):
        """lo <= x < hi, where the range may go around."""
        if r is None or int(r[0]) == int(r[1]):
            return []
        lo = num(x.w, int(r[0]))
        return [test("bvult", app("bvsub", x, lo), num(x.w, int(r[1]) - int(r[0])))]

    def after(self, i, k):
        """start + k * step."""
        p = self.c["body"]["phis"][i]["affine"]
        start, step = self.start.value(p["start"]), self.start.value(p["step"])
        return app("bvadd", start, app("bvmul", step, fit(k, start.w)))

    def induct(self):
        """Keeps the steps and counts that hold in every turn: at the start, and in the next turn if in this one."""
        body, v = self.c["body"], self.start.value
        phis = body["phis"]
        wanted = {i for i, p in enumerate(phis) if p["affine"] and self.follows(eq(self.after(i, num(64, 0)), v(p["init"])), self.entry)}
        counts = [n for x in self.c["trip"]["counted_exits"] if x["requires"] is None for n in [v(x["count"])] if n.w <= 64]
        while True:
            self.affine, self.counts = wanted, counts
            t = Turn(self, self.tag())
            facts = [*self.known(t), on(t.value(body["backedge"]))]
            up = app("bvadd", self.k, num(64, 1))
            bad = {i for i in wanted if not self.follows(eq(t.next(i), self.after(i, up)), facts)}
            left = [n for n in counts if self.follows(test("bvult", self.k, wide(n, 64)), facts)]
            if not bad and len(left) == len(counts):
                self.first = t
                return
            wanted, counts = wanted - bad, left

    def known(self, t):
        """Everything that is true in a turn."""
        return [*self.entry, *(test("bvule", self.k, wide(n, 64)) for n in self.counts), *t.facts()]

    # -- claims ----------------------------------------------------------------------------------
    def check(self, kind, claim, what=None, requires=None):
        """(answer, why). `what` and `requires` are what the checker wrote next to its proof, if there is one."""
        self.note, self.needs = "", []
        try:
            self.possible(self.known(self.first))
            if kind == "DeadGuard":
                self.dead(claim)
            elif kind == "Cover":
                self.cover(claim)
            elif kind == "Law":
                return Laws(self, claim, what or {}, requires).check()
            elif kind == "SameAs":
                self.same_as(claim["contract"])
            elif kind in ("FloatLaw", "FloatNest", "FloatIdentity", "FloatDeadGuard", "FloatEqual"):
                here = str(Path(__file__).resolve().parent)
                if here not in sys.path:
                    sys.path.insert(0, here)
                import float_independent
                return float_independent.Floats(self.c).check(kind, claim, what, requires)
            else:
                raise Unsupported(f"no translation of {kind}")
        except Refuted as e:
            return "refuted", str(e)
        except Undecided as e:
            return "undecided", str(e)
        except (Unsupported, RecursionError) as e:
            return "unsupported", str(e) or "too deep"
        except AssertionError:
            return "unsupported", "the claim puts numbers of different widths together"
        return "agreed", self.note

    def possible(self, facts, why="what the contract says about a turn contradicts itself, and then everything follows"):
        key = tuple(facts)
        if key not in self.kept:
            self.kept[key] = self.solve(facts, "false")[0]
        if self.kept[key] == "unsat":
            raise Refuted(why)

    def dead(self, claim):
        i, what = claim["index"], claim["what"]
        n = i if what == "node" else self.c["exits"][i]["cond"] if what == "exit" else self.c["effects"][i]["guard"]
        need(self.c["body"]["nodes"][n]["w"] == 1, "not a condition")
        ask = lambda t: self.valid(eq(t.value(n), num(1, claim["value"])), self.known(t), f"{what} {i} always {claim['value']}")  # noqa: E731
        try:
            ask(self.first)
        except (Refuted, Undecided):  # perhaps the turn reads back what it stored
            t = Turn(self, self.tag(), arrays=True)
            ask(t)

    def cover(self, claim):
        nodes, leaves = self.c["body"]["nodes"], claim["leaves"]
        t = Piece(self, self.tag())
        a = [self.s.free(f"leaf{j}{t.tag}", nodes[i]["w"]) for j, i in enumerate(leaves)]
        t.memo.update(zip(leaves, a))
        for known in t.open:
            known.update((i, None) for i in leaves)
        if claim["root"] in leaves:
            raise Refuted("the expression is one of its own inputs")
        got = t.value(claim["root"])
        need(claim["op"] in X86, f"instruction {claim['op']}")
        try:
            want = X86[claim["op"]](self.s, got.w, a, **claim["params"])
        except (TypeError, ValueError, IndexError) as e:
            raise Unsupported(f"{claim['op']} with other inputs: {e}")
        need(want.w == got.w, "an instruction with a result of another width")
        try:
            self.valid(eq(got, want), t.inside, claim["op"])
        except Refuted:  # where the source has no value, the instruction may give any
            left = t.undefined(claim["root"])
            if left is None:
                raise
            self.valid(either(on(left), eq(got, want)), t.inside, claim["op"])
            self.note = OPEN
            self.overlaps(claim["root"], leaves)

    def overlaps(self, root, leaves=()):
        """`or disjoint` below a node: is it shown that the two sides have no bit in common? If not, the claim needs it."""
        nodes, t = self.c["body"]["nodes"], self.first
        for i in sorted(below(nodes, root, leaves)):
            if nodes[i]["op"] == "or" and "disjoint" in nodes[i].get("f", ()):
                a = [t.value(k) for k in nodes[i]["a"]]
                if not self.follows(flag_holds("or", "disjoint", nodes[i]["w"], a), self.known(t)):
                    self.needs.append(f"node {i}: nodes {nodes[i]['a'][0]} and {nodes[i]['a'][1]} have no bit in common")

    def looked_at_twice(self, c, roots):
        """What may be undef, and is used more than once below these nodes of contract c. Each use may see another value."""
        nodes, uses = c["body"]["nodes"], collections.Counter()
        cone = set().union(*(below(nodes, i) for i in roots)) if roots else set()
        for i in roots:
            uses[i] += 1
        for i in cone:
            uses.update(nodes[i].get("a", ()))
        t = Turn(self, self.tag())
        t.c, t.nodes = c, nodes
        return [f"{nodes[i]['op']} {nodes[i].get('x')} is initialized" for i in sorted(cone) if uses[i] > 1 and "a" not in nodes[i] and nodes[i]["op"] != "undef" and t.missing(nodes[i])]

    def lets_through(self, a, b, facts):
        """What may be poison and spoils a result of the second function where it does not spoil the first: a `select` does not mind what
        the side that it does not take is, and the same thing written as an `and` does."""
        out, nodes = [], b.nodes
        for i in sorted(set().union(*(below(nodes, k) for e in b.c["returns"] for k in b.c["exits"][e]["values"]))):
            n = nodes[i]
            said = f"{n['op']} {n.get('x')} is initialized"
            if "a" in n or said in self.needs or not b.missing(n):
                continue
            here = next((j for j, m in enumerate(a.nodes) if (m["op"], m.get("x")) == (n["op"], n.get("x"))), None)
            old = self.spoiled(a, here, True) if here is not None else ["false"] * len(self.c["exits"][self.c["returns"][0]]["values"])
            if not all(self.follows(when(y, x), facts) for x, y in zip(old, self.spoiled(b, i, False))):
                out.append(said)
        return out

    def spoiled(self, t, leaf, careful):
        """For each result: is it poison if this leaf is, or does the function branch on poison before? `careful`: an `and` or `or` of
        conditions may have been a select, so one side is not enough."""
        bad = {}

        def of(i):
            for j in sorted(below(t.nodes, i)):
                n = t.nodes[j]
                p = [bad[k] for k in n.get("a", ())]
                if j in bad:
                    continue
                if j == leaf:
                    now = "true"
                elif n["op"] == "freeze" or all(x == "false" for x in p):
                    now = "false"
                elif n["op"] == "ite":
                    now = either(p[0], f"(ite {on(t.value(n['a'][0]))} {p[1]} {p[2]})")
                else:
                    now = both(*p) if careful and n["w"] == 1 and n["op"] in ("and", "or") else either(*p)
                bad[j] = now if now in ("true", "false") else on(self.s.call(bit(now)))
            return bad[i]
        exits = [t.c["exits"][i] for i in t.c["returns"]]
        return [either(*(both(on(t.value(x["cond"])), either(of(x["cond"]), of(x["values"][k]))) for x in exits)) for k in range(len(exits[0]["values"]))]

    def unknown_memory(self, t, j, e, before):
        """Memory after an effect that is not written out, for example a copy whose length is not a constant. If the other function
        was proved to do the same with the same memory, it is the same."""
        a = [t.value(e[k]) for k in ("guard", "dst", "src", "val", "len") if k in e]
        at = self.s.free("somewhere", 64)
        for kind, b, old, after in self.did:
            if kind == e["kind"] and len(a) == len(b) and self.follows(both(*map(eq, a, b), eq(t.read(before, at, 1), t.read(old, at, 1))), self.entry):
                return after
        after = self.s.memory(f"M{j}after{t.data}{t.tag}")
        self.did.append((e["kind"], a, before, after))
        return after

    def same_as(self, other):
        """Two functions without loops: the same way out, the same results, the same memory after it, the same bytes read. Where
        this one returns an undefined value, the other one may return anything."""
        need(not self.loop and not any(e["kind"] in CALLS for c in (self.c, other) for e in c["effects"]), "a function that runs others")
        need(not any(x.get("effects_on_the_way") for c in (self.c, other) for x in c["exits"]), "a panic path that does more than panic")
        if self.c["args"] != other["args"]:
            raise Refuted("other arguments")
        if any(n["op"] in ("undef", "opaque") or n["op"] in FLOATS for n in other["body"]["nodes"]):
            raise Refuted("the replacement contains an unknown value")
        need(not any(n["op"] == "opaque" or n["op"] in FLOATS for n in self.c["body"]["nodes"]), "places on the stack")
        self.needs = self.looked_at_twice(other, [n for i in other["returns"] for n in other["exits"][i]["values"]])
        b = Turn(self, self.tag(), arrays=True)
        b.c, b.nodes, b.named = other, other["body"]["nodes"], True
        back_b, results_b = self.returned(b)
        a = Turn(self, self.tag(), arrays=True)
        a.named = True
        for j, x in enumerate(results_b):  # it may choose what an undefined value is, once for every use of it
            for i in self.c["returns"]:
                for n in below(a.nodes, self.c["exits"][i]["values"][j]):
                    if a.nodes[n]["op"] == "undef" and a.nodes[n]["w"] == x.w:
                        a.memo.setdefault(n, x)
        back_a, results_a = self.returned(a)
        if [x.w for x in results_a] != [x.w for x in results_b]:
            raise Refuted("other results")
        facts = [*self.entry, *a.facts()]
        mine = self.c, self.start
        try:  # whatever the other one takes for granted has to follow
            self.c, self.start = other, b
            theirs = [*self.at_entry(), *b.facts()]
        finally:
            self.c, self.start = mine
        for f in theirs:
            self.valid(f, facts, "the replacement assumes more")
        self.valid(f"(= {back_a} {back_b})", facts, "it returns when the other does not")
        for x, y in zip(results_a, results_b):
            self.valid(eq(x, y), [*facts, back_a], "another result", exactly=not (a.rough or b.rough))
        self.needs += self.lets_through(a, b, [*facts, back_a])
        at = self.s.free("somewhere", 64)
        after = [t.memory(len(t.c["effects"])) for t in (a, b)]
        self.valid(f"(= (select {after[0]} {at.s}) (select {after[1]} {at.s}))", facts, "other memory afterwards", not (a.rough or b.rough))
        read = [either(*(both(on(t.value(e["guard"])), test("bvult", app("bvsub", at, p), n)) for e, r in zip(t.c["effects"], t.c["footprint"]["ranges"]) if r["kind"] != "lut" for p, n in reading(t, e))) for t in (a, b)]
        free = [test("bvult", app("bvsub", at, self.s.free(f"arg{i}", 64)), num(64, p["dereferenceable"])) for i, p in enumerate(self.c["args"]) if p.get("dereferenceable")]
        self.valid(f"(= {read[0]} {read[1]})", [*facts, *(f"(not {f})" for f in free)], "other bytes are read")

    def returned(self, t):
        """(does it return, with what)."""
        exits = [t.c["exits"][i] for i in t.c["returns"]]
        values = [t.value(n) for n in exits[-1]["values"]]
        for x in reversed(exits[:-1]):
            values = [pick(on(t.value(x["cond"])), t.value(n), y) for n, y in zip(x["values"], values)]
        return either(*(on(t.value(x["cond"])) for x in exits)), values


def below(nodes, i, leaves=()):
    """All nodes that node i is computed from, itself included. Not what the leaves are made of."""
    out, stack = set(), [i]
    while stack:
        j = stack.pop()
        if j not in out:
            out.add(j)
            stack += nodes[j].get("a", ()) if j not in leaves else ()
    return out


def reading(t, e):
    """(address, number of bytes) of everything an effect reads."""
    kind = e["kind"]
    if kind == "load":
        return [(t.value(e["addr"]), num(64, e["bytes"]))]
    return [(t.value(e[k]), t.value(e["len"])) for k in {"mem_compare": ("lhs", "rhs"), "mem_find": ("ptr",)}.get(kind, ("src",) if kind.startswith("bulk_copy") else ())]


class Piece(Turn):
    """An expression between a root and the leaves of a claim. Constants and constant tables may be in it, and nothing else."""

    def __init__(self, region, tag):
        super().__init__(region, tag)
        self.inside = []  # the reads of tables are in bounds: the source would be undefined otherwise

    def node(self, j, n):
        if n["op"] in FLOATS:
            raise Refuted("floating point in the expression")
        return super().node(j, n)

    def leaf(self, j, n):
        if n["op"] == "load" and self.c["footprint"]["ranges"][n["x"]]["kind"] == "lut":
            e = self.c["effects"][n["x"]]
            data = self.c["globals"][e["global"]]["bytes"]
            if data is not None:
                self.inside.append(test("bvule", self.value(e["object_offset"]), num(64, len(data) // 2 - e["bytes"])))
                return super().leaf(j, n)
        if n["op"] != "const":
            raise Refuted(f"{n['op']} enters the expression, which is not one of the inputs")
        return super().leaf(j, n)


# -- laws ----------------------------------------------------------------------------------------

def one_step(s, op, x, y, u, v):
    """Is there an e with y = x op e and v = u op e? Without a quantifier, or None if it takes a witness."""
    w = x.w
    if op in ("add", "xor"):
        undo = "bvsub" if op == "add" else "bvxor"
        return eq(app(undo, y, x), app(undo, v, u))
    if op in ("or", "and"):  # where x and u both have the unit, the bit of e is the bit of the result
        left = [app("bvand", app("bvnot", x), app("bvnot", u)) if op == "or" else app("bvand", x, u)][0]
        name = PLAIN[op]
        return both(eq(app(name, y, x), y), eq(app(name, v, u), v), eq(app("bvand", app("bvxor", y, v), left), num(w, 0)))
    if op[1:] in ("min", "max"):  # y is x, or else e is y
        far = lambda p, q: eq(operator(s, op, w, [p, q]), q)  # noqa: E731
        return both(far(x, y), far(u, v), either(eq(y, x), eq(v, operator(s, op, w, [u, y]))), either(eq(v, u), eq(y, operator(s, op, w, [x, v]))))
    if op in ("uadd_sat", "usub_sat"):  # until it stops at the end, e is the difference
        end, side = num(w, -1 if op == "uadd_sat" else 0), "bvuge" if op == "uadd_sat" else "bvule"
        by = lambda p, q: app("bvsub", q, p) if op == "uadd_sat" else app("bvsub", p, q)  # noqa: E731
        return both(test(side, y, x), test(side, v, u), either(eq(y, end), eq(v, operator(s, op, w, [u, by(x, y)]))), either(eq(v, end), eq(y, operator(s, op, w, [x, by(u, v)]))))
    return None


class Laws:
    """Checks that each carried value moves the way the claim says. `pair` is the same turn twice, with other values of every
    carried value that has no law yet: a part that must not depend on them is the same in both."""

    def __init__(self, region, claim, what, requires):
        self.r, self.s, self.claim, self.what, self.requires = region, region.s, claim, what, requires
        self.more, self.done = [], set()
        self.states = {i for p in claim["states"] for i in p["states"]}

    def width(self, i):
        c = self.r.c
        return c["body"]["nodes"][c["body"]["phis"][i]["node"]]["w"]

    def turn(self, vary=(), **more):
        return Turn(self.r, self.r.tag(), vary, **more)

    def known(self, t):
        return [*self.r.known(t), *(f(t) for f in self.more)]

    def goes_on(self, t):
        """What holds in a turn that is followed by another one."""
        c, r = self.r.c, self.r
        if "alone" not in r.kept:
            a = r.first
            r.kept["alone"] = r.follows(both(*(off(a.value(x["cond"])) for x in c["exits"])), [*r.known(a), on(a.value(c["body"]["backedge"]))])
        return [*self.known(t), on(t.value(c["body"]["backedge"])), *(off(t.value(x["cond"])) for x in c["exits"] if r.kept["alone"])]

    def pair(self, also=()):
        """The turn twice, and what is known about both when they go on."""
        a, b = self.turn(), self.turn((self.states - self.done) | set(also))
        return a, b, [*self.goes_on(a), *self.goes_on(b)]

    def starts(self, test_, what):
        """True at the start of the loop, or listed among the things the proof takes for granted."""
        if not self.r.follows(test_, self.r.entry) and self.requires is not None and not any("start" in x for x in self.requires):
            raise Refuted(f"{what} need not hold at the start, and the proof does not say so")

    def init(self, i):
        return self.r.start.value(self.r.c["body"]["phis"][i]["init"])

    def check(self):
        r, claim = self.r, self.claim
        r_affine = r.affine
        try:
            if r.loop:
                left = set(range(len(r.c["body"]["phis"]))) - self.states - r.affine
                if left:
                    raise Undecided(f"carried values {sorted(left)} have no law, and that they go up in equal steps is not proved here")
                if len([i for p in claim["states"] for i in p["states"]]) != len(self.states):
                    raise Refuted("a carried value with two laws")
                r.affine = r.affine - self.states
                self.bounds()
                for p in claim["states"]:
                    getattr(self, "law_" + p["law"])(p, *p["states"])
                    self.done |= set(p["states"])
                r.possible(self.goes_on(self.turn()), "with these carried values the loop never goes on")
            asked = self.formulas()
            return ("agreed", "") if claim["states"] or claim["bounds"] or asked else ("empty", "")
        finally:
            r.affine = r_affine

    def bounds(self):
        for i, most in self.claim["bounds"]:
            self.more.append(lambda t, i=i, most=most: test("bvule", t.phi(i), num(self.width(i), most)))
        a = self.turn() if self.claim["bounds"] else None
        for i, most in self.claim["bounds"]:
            self.r.valid(test("bvule", a.next(i), num(self.width(i), most)), self.goes_on(a), f"the bound of carried value {i}")
            self.starts(test("bvule", self.init(i), num(self.width(i), most)), f"the bound of carried value {i}")

    # -- one method per law ----------------------------------------------------------------------
    def law_lag(self, p, i):
        a, b, facts = self.pair()
        self.r.valid(eq(a.next(i), b.next(i)), facts, f"state {i} depends on its last value")

    def law_reduce(self, p, i):
        a, b, facts = self.pair()
        op = p["op"]
        goal = one_step(self.s, op, a.phi(i), a.next(i), b.phi(i), b.next(i))
        if goal is not None:
            self.r.valid(goal, facts, f"state {i} is not a reduction by {op}")
            return
        need(op == "mul", f"no reduction by {op}")
        e = self.turn(values={i: 1}).next(i)
        self.r.valid(eq(b.next(i), app("bvmul", b.phi(i), e)), facts, f"state {i} is not a product", exactly=False)

    def law_affine(self, p, *ids):
        a, b, facts = self.pair()
        if "matrix" in p:
            need(len(p["matrix"]) == len(ids), "a matrix of another size")
            for i, row in zip(ids, p["matrix"]):
                rest = [app("bvsub", t.next(i), app("bvadd", num(self.width(i), 0), *(app("bvmul", t.phi(j), num(self.width(i), k)) for j, k in zip(ids, row)))) for t in (a, b)]
                self.r.valid(eq(*rest), facts, f"state {i} is not a row of that matrix")
            return
        i, = ids
        w = self.width(i)
        need(p["cases"][-1][0] is None, "no last case")
        for condition, factor in p["cases"]:
            here = facts
            if condition is not None:
                c = [t.formula(condition) for t in (a, b)]
                self.r.valid(eq(*c), facts, f"the case of state {i} depends on it")
                here, facts = [*facts, on(c[0])], [*facts, off(c[0])]
            if factor is None:  # what the state is multiplied by is found by putting in 1 and 0
                one, zero = (self.turn(values={i: v}).next(i) for v in (1, 0))
                self.r.valid(eq(b.next(i), app("bvadd", app("bvmul", app("bvsub", one, zero), b.phi(i)), zero)), here, f"state {i} has no such factor", exactly=False)
                continue
            f = [num(w, factor)] * 2 if isinstance(factor, int) else [t.formula(factor) for t in (a, b)]
            if not isinstance(factor, int):
                self.r.valid(eq(*f), here, f"the factor of state {i} depends on it")
            self.r.valid(eq(*(app("bvsub", t.next(i), app("bvmul", x, t.phi(i))) for t, x in zip((a, b), f))), here, f"state {i} has another factor")

    def law_bitwise(self, p, i):
        a, b, facts = self.pair()
        alike = app("bvnot", app("bvxor", a.phi(i), b.phi(i)))  # any function of one bit is (s & m) ^ c
        self.r.valid(eq(app("bvand", app("bvxor", a.next(i), b.next(i)), alike), num(self.width(i), 0)), facts, f"the bits of state {i} mix")

    def law_gf2(self, p, *ids):
        a, b, facts = self.pair()
        low = 0
        for i in ids:
            w, rest = self.width(i), []
            for t in (a, b):
                state = self.s.call(cat(*(t.phi(j) for j in reversed(ids))))
                rest.append(app("bvxor", t.next(i), xor_of_columns([c >> low & (1 << w) - 1 for c in p["columns"]], state, w)))
            self.r.valid(eq(*rest), facts, f"state {i} is not that matrix over GF(2)")
            low += w

    def law_fsm(self, p, *ids):
        rows, to = [tuple(x) for x in p["set"]], p.get("next")
        among = lambda ts: either(*(both(*(eq(t, num(t.w, v)) for t, v in zip(ts, row))) for row in rows))  # noqa: E731
        if "input" in p:
            a, b = self.turn(), self.turn(self.states)
            self.r.valid(eq(a.formula(p["input"]), b.formula(p["input"])), [*self.known(a), *self.known(b)], "the input of the machine depends on carried values")
        for k, row in enumerate(rows):
            t = self.turn(values=dict(zip(ids, row)))
            after, facts = [t.next(i) for i in ids], self.goes_on(t)
            if "input" not in p:
                self.r.valid(among(after), facts, f"from {row} it can leave the set")
                continue
            x = self.s.call(t.formula(p["input"]))
            need(len(to[k]) == 1 << x.w, "a table of another size")
            goal = "false"
            for v in set(to[k]) - {-1}:  # these inputs lead to state v
                goal = f"(ite {either(*(eq(x, num(x.w, u)) for u, y in enumerate(to[k]) if y == v))} {both(*(eq(y, num(y.w, z)) for y, z in zip(after, rows[v])))} {goal})"
            self.r.valid(goal, facts, f"from {row} it goes somewhere else")
        self.starts(among([self.init(i) for i in ids]), "a state of the machine")
        self.more.append(lambda t: among([t.phi(i) for i in ids]))
        self.done |= set(ids)
        if "input" not in p and len(rows) > 1 and self.states - self.done:
            a, b, facts = self.pair()
            self.r.valid(both(*(eq(a.next(i), b.next(i)) for i in ids)), facts, "the machine depends on a value without a law")

    def law_rounds(self, p, *ids):
        a, b, facts = self.pair()
        w, results = self.width(ids[0]), []
        for t in (a, b):
            regs, inputs = [t.phi(i) for i in ids], []
            for op, d, x in p["steps"]:
                if op == "rot":
                    regs[d] = cat(cut(regs[d], 0, w - x), cut(regs[d], w - x, x))
                elif op in ("add in", "xor in"):
                    inputs.append(self.s.call(t.formula(x)))
                    regs[d] = app(PLAIN[op[:3]], regs[d], inputs[-1])
                else:
                    need(op in ("add", "sub", "xor") and d != x, "a step that cannot be undone")
                    regs[d] = app(PLAIN[op], regs[d], regs[x])
                regs[d] = self.s.call(regs[d])
            results.append((regs, inputs))
        need(sorted(p["out"]) == list(range(len(ids))), "not every register is used")
        for x, y in zip(results[0][1], results[1][1]):
            self.r.valid(eq(x, y), facts, "what enters depends on the state")
        self.r.valid(both(*(eq(a.next(i), results[0][0][k]) for i, k in zip(ids, p["out"]))), facts, "the steps give something else")

    def law_carry(self, p, i):
        a, b, _ = self.pair()
        e, minus = self.r.c["effects"][p["store"]], bool(p.get("minus"))
        w = 8 * e["bytes"]
        both_known = [*self.known(a), *self.known(b)]
        x, y = (self.s.call(t.formula(p["total"])) for t in (a, b))
        need(x.w == 2 * w and e["kind"] == "store", "no sum of two words")
        without = lambda t, total: app("bvadd" if minus else "bvsub", total, wide(t.phi(i), 2 * w))  # noqa: E731
        self.r.valid(eq(without(a, x), without(b, y)), both_known, "the carry is not simply added")
        self.r.valid(test("bvsle", x, without(a, x)) if minus else test("bvuge", x, wide(a.phi(i), 2 * w)), self.known(a), "the sum does not fit two words")
        self.r.valid(eq(a.value(e["value"]), cut(x, 0, w)), [*self.known(a), on(a.value(e["guard"]))], "the stored value is not the low word")
        high = cut(x, w, w)
        self.r.valid(eq(a.next(i), cut(app("bvneg", high) if minus else high, 0, self.width(i))), self.goes_on(a), "the next carry is not the high word")

    def law_iterate(self, p, i):
        a, b = self.turn(), self.turn(self.states - {i}, data=self.r.tag())
        self.r.valid(eq(a.next(i), b.next(i)), [*self.goes_on(a), *self.goes_on(b)], f"state {i} depends on data")

    def law_bit_buffer(self, p, i, j=None):
        n = p["count"]
        need(j is None or j == n, "the count is another carried value")
        self.done |= {i, n}
        a, b, facts = self.pair()
        one = self.goes_on(a)
        results = []
        for t in (a, b):
            reg, count, parts = t.phi(i), t.phi(n), []
            for step in p["steps"]:
                if "take" in step:
                    by = self.s.call(t.formula(step["take"]))
                    parts.append((by, None))
                    reg = {"lsb": lambda: self.shift("bvlshr", reg, by, p), "msb": lambda: self.shift("bvshl", reg, by, p), "msb_right": lambda: reg}[p["order"]]()
                    count = app("bvsub", count, fit(by, count.w))
                else:
                    x, by = self.s.call(t.formula(step["value"])), self.s.call(t.formula(step["bits"]))
                    c = t.formula(step["when"]) if "when" in step else num(1, 1)
                    parts += [(c, None), (x, c), (by, c)]
                    big = max(reg.w, count.w)
                    if p["order"] == "msb_right":
                        new = app("bvor", self.shift("bvshl", reg, by, p), wide(x, reg.w))
                    else:
                        place = count if p["order"] == "lsb" else app("bvsub", num(big, reg.w), app("bvadd", wide(count, big), wide(by, big)))
                        new = app("bvor", self.shift("bvshl", wide(x, reg.w), place, p), reg)
                    reg, count = pick(on(c), new, reg), pick(on(c), app("bvadd", count, wide(by, count.w)), count)
                reg, count = self.s.call(reg), self.s.call(count)
            results.append((reg, count, parts))
        self.r.valid(eq(a.next(n), results[0][1]), one, "the count does something else")
        self.r.valid(eq(a.next(i), results[0][0]), one, "the register does something else")
        if self.states - self.done:
            for (x, c), (y, _) in zip(results[0][2], results[1][2]):
                self.r.valid(eq(x, y), [*facts, *([on(c)] if c else [])], "a step depends on a value without a law")

    def shift(self, op, x, by, p):
        """Shifts of the register. With `wrap` only the low bits of the amount count, as in the machine."""
        big = max(x.w, by.w)
        by = wide(by, big)
        by = app("bvand", by, num(big, x.w - 1)) if p.get("wrap") else by
        return cut(app(op, wide(x, big), by), 0, x.w)

    # -- formulas --------------------------------------------------------------------------------
    def formulas(self):
        """The formulas of the claim that the checker needed and proved: each equals the value it is about."""
        c, asked = self.r.c, 0
        for name, out in self.what.get("outputs", {}).items():
            if "proved_formula" not in out:
                continue
            t = self.turn()
            what, _, at = name.partition(" ")
            place = self.place(t, what, at)
            need(place, f"the formula of {name}")
            x, facts, exits = place
            before = [off(t.value(y["cond"])) for y in c["exits"] if exits is not None and y["ord"] < exits]
            self.r.valid(eq(x, t.formula(out["proved_formula"])), [*self.known(t), *before, *facts], f"the formula of {name}")
            asked += 1
        return asked

    def place(self, t, what, at):
        """(value of an output, what holds where it is used, its place in the order of events), or None."""
        c = self.r.c
        if what == "exit":
            x = c["exits"][int(at)]
            return t.value(x["cond"]), [], x["ord"]
        if what in ("result", "after"):
            i, j = map(int, at.split("."))
            x = c["exits"][i]
            values = x.get("values", []) if what == "result" else [n for nodes in x.get("live_outs", ()) for n in nodes]
            return t.value(values[j]), [on(t.value(x["cond"]))], x["ord"]
        if what in ("guard", "value", "length", "address") and at.isdigit():
            e = c["effects"][int(at)]
            if what == "guard":
                return t.value(e["guard"]), [], e["ord"]
            key = {"length": "len", "address": "addr"}.get(what) or ("val" if e["kind"] == "bulk_fill" else "value")
            return (t.value(e[key]), [on(t.value(e["guard"]))], e["ord"]) if key in e else None
        if what == "state" and at.isdigit():
            law = next(p for p in self.claim["states"] if int(at) in p["states"])
            return (t.next(int(at)), self.goes_on(t), None) if law["law"] in ("lag", "iterate", "gf2") else None
        return None


# -- x86 instructions, from Intel's description ---------------------------------------------------

def lanes(x, n):
    need(x.w % n == 0, "a whole number of lanes")
    return [cut(x, i, n) for i in range(0, x.w, n)]


def join(low_first):
    return cat(*reversed(low_first))


def each_lane(op):
    """A two-operand operator on every lane."""
    def spec(s, w, a, lane=None, signed=None):
        name = op if signed is None else ("s" if signed else "u") + op
        name = "u" + op if name in ("min", "max", "add_sat", "sub_sat") else name
        return join([operator(s, name, lane or w, [x, y]) for x, y in zip(lanes(a[0], lane or w), lanes(a[1], lane or w))])
    return spec


def bytewise(op):
    spec = each_lane(op)
    return lambda s, w, a, lane=8: spec(s, w, a, lane)


def x86_count(op):
    return lambda s, w, a: fit(operator(s, op, max(a[0].w, 8), [wide(a[0], max(a[0].w, 8))]), w)


def x86_tzcnt(s, w, a):
    x = a[0] if a[0].w >= 8 else wide(a[0], 32)
    return fit(first_set(x, x.w, False), w)


def x86_popcnt(s, w, a):
    big = max(a[0].w, 8)
    return fit(app("bvadd", num(big, 0), *(wide(x, big) for x in bits_of(a[0]))), w)


def x86_rol(s, w, a, count=None):
    x, n = a[0], num(w, count) if count is not None else fit(a[1], w)
    need(w in (8, 16, 32, 64) and x.w == w, "a whole register")
    left = app("bvand", n, num(w, w - 1))
    right = app("bvand", app("bvneg", left), num(w, w - 1))
    return app("bvor", app("bvshl", x, left), app("bvlshr", x, right))


def x86_bzhi(s, w, a):
    x, n = a[0], fit(a[1], 8)
    big = max(x.w, 8)
    mask = app("bvsub", app("bvshl", num(big, 1), wide(n, big)), num(big, 1))
    return fit(pick(test("bvult", n, num(8, x.w)), app("bvand", wide(x, big), mask), wide(x, big)), w) if x.w < 256 else None


def x86_pext(s, w, a, mask):
    return fit(join([cut(a[0], i, 1) for i in range(a[0].w) if mask >> i & 1]), w)


def x86_pdep(s, w, a, mask):
    x, out, j = wide(a[0], 64), [], 0
    for i in range(64):
        out.append(cut(x, j, 1) if mask >> i & 1 else num(1, 0))
        j += mask >> i & 1
    return fit(join(out), w)


def x86_mulx(s, w, a):
    n = 64 if max(x.w for x in a) > 32 else 32
    return fit(app("bvmul", *(wide(x, 2 * n) for x in a)), w)


def x86_carry(op, part):
    def spec(s, w, a):
        x, y, c = (wide(t, a[0].w + 1) for t in a)
        r = app(op, app(op, x, y), c)
        return fit(cut(r, a[0].w, 1) if part else cut(r, 0, a[0].w), w)
    return spec


def x86_clmul(s, w, a, by=None):
    x, y, out = wide(a[0], 128), a[1] if by is None else num(64, by), num(128, 0)
    for i in range(y.w):
        if by is None or by >> i & 1:
            row = app("bvshl", x, num(128, i))
            out = app("bvxor", out, pick(on(cut(y, i, 1)), row, num(128, 0)) if by is None else row)
    return fit(out, w)


def x86_affine(s, w, a, matrix, constant=0):
    out = []
    for x in bytes_of(a[0]):
        out += [app("bvxor", num(1, constant >> i), *(cut(x, j, 1) for j in range(8) if row >> j & 1)) if row else num(1, constant >> i) for i, row in enumerate(matrix)]
    return fit(join(out), w)


def of_sixteen(s, table, x):
    out = num(8, table[0])
    for i in range(1, 16):
        out = pick(eq(x, num(4, i)), num(8, table[i]), out)
    return s.call(out)


def x86_pshufb(s, w, a, table, nibble=None):
    x = wide(a[0], -(-a[0].w // 8) * 8)
    if nibble:
        return fit(join([of_sixteen(s, table, cut(p, {"low": 0, "high": 4}[nibble], 4)) for p in bytes_of(x)]), w)
    return fit(join([pick(on(cut(p, 7, 1)), num(8, 0), of_sixteen(s, table, cut(p, 0, 4))) for p in bytes_of(x)]), w)


def x86_pshufb_pair(s, w, a, low, high, test=False, hit=None):
    found = [app("bvand", of_sixteen(s, low, cut(p, 0, 4)), of_sixteen(s, high, cut(p, 4, 4))) for p in bytes_of(a[0])]
    if test:
        return fit(join([bit(f"(not {eq(p, num(8, 0))})") for p in found]), w)
    return fit(join(found if hit is None else [pick(eq(p, num(8, 0)), num(8, 0), num(8, hit)) for p in found]), w)


def x86_ternlog(s, w, a, imm):
    return join([pick(on(z), pick(on(y), pick(on(x), num(1, imm >> 7), num(1, imm >> 3)), pick(on(x), num(1, imm >> 5), num(1, imm >> 1))),
                      pick(on(y), pick(on(x), num(1, imm >> 6), num(1, imm >> 2)), pick(on(x), num(1, imm >> 4), num(1, imm)))) for x, y, z in zip(*map(bits_of, a))])


def x86_weighted_bytes(s, w, a, weights):
    """pmaddubsw and pmaddwd with ones. The weights are too small for a 16-bit sum to saturate."""
    need(all(-64 <= k < 64 for k in weights) and len(weights) == len(a) and all(x.w == 8 for x in a), "weights that could saturate")
    return fit(app("bvadd", num(32, 0), *(app("bvmul", wide(x, 32), num(32, k)) for x, k in zip(a, weights))), w)


def x86_pmaddwd(s, w, a):
    return fit(app("bvadd", num(32, 0), *(app("bvmul", wide(x, 32, "sign"), wide(y, 32, "sign")) for x, y in zip(a[::2], a[1::2]))), w)


def distance(x, y):
    return pick(test("bvuge", x, y), app("bvsub", x, y), app("bvsub", y, x))


def x86_psadbw(s, w, a):
    return fit(app("bvadd", num(16, 0), *(wide(distance(x, y), 16) for x, y in zip(a[::2], a[1::2]))), w)


def x86_pavg(s, w, a, down=False):
    x, y = (wide(t, w + 1) for t in a)
    return cut(app("bvadd", x, y, num(w + 1, 0 if down else 1)), 1, w)


def x86_any_byte(high):
    def spec(s, w, a, byte=0):
        if high:
            return bit(either(*(on(cut(p, 7, 1)) for p in bytes_of(a[0]))))
        return bit(either(*(eq(p, a[1] if len(a) > 1 else num(8, byte)) for p in bytes_of(a[0]))))
    return spec


def x86_in_range(s, w, a, lo, hi, inside=True):
    c = both(test("bvuge", a[0], num(a[0].w, lo)), test("bvule", a[0], num(a[0].w, hi)))
    return bit(c if inside else f"(not {c})")


def x86_bt(s, w, a, mask):
    return bit(either(*(eq(a[0], num(a[0].w, i)) for i in range(min(64, 1 << a[0].w)) if mask >> i & 1)))


def simple(f):
    """Of the operand size, then cut or zero-extended."""
    return lambda s, w, a: fit(f(*a), w)


def x86_bextr(s, w, a, start, length):
    return fit(cut(a[0], start, length), w)


X86 = {
    "popcnt": x86_popcnt, "tzcnt": x86_tzcnt, "lzcnt": lambda s, w, a: fit(first_set(a[0], max(a[0].w, 8), True), w), "bswap": x86_count("bswap"), "rol": x86_rol,
    "andn": simple(lambda x, y: app("bvand", app("bvnot", x), y)), "blsi": simple(lambda x: app("bvand", x, app("bvneg", x))),
    "blsr": simple(lambda x: app("bvand", x, app("bvsub", x, num(x.w, 1)))), "blsmsk": simple(lambda x: app("bvxor", x, app("bvsub", x, num(x.w, 1)))),
    "bzhi": x86_bzhi, "bextr": x86_bextr, "pext": x86_pext, "pdep": x86_pdep, "mulx": x86_mulx,
    "adc": x86_carry("bvadd", 0), "adc_carry": x86_carry("bvadd", 1), "sbb": x86_carry("bvsub", 0), "sbb_borrow": x86_carry("bvsub", 1),
    "add_sat": each_lane("add_sat"), "sub_sat": each_lane("sub_sat"), "min": each_lane("min"), "max": each_lane("max"),
    "abs": lambda s, w, a: fit(operator(s, "abs", a[0].w, a), w), "cmov": lambda s, w, a: pick(on(a[0]), a[1], a[2]),
    "pclmulqdq": x86_clmul, "gf2p8affineqb": x86_affine, "pshufb": x86_pshufb, "pshufb_pair": x86_pshufb_pair, "vpternlog": x86_ternlog,
    "pmaddubsw": x86_weighted_bytes, "pmaddwd": x86_pmaddwd, "psadbw": x86_psadbw,
    "psadbw_zero": lambda s, w, a: fit(app("bvadd", num(16, 0), *(wide(p, 16) for p in bytes_of(a[0]))), w), "pavg": x86_pavg,
    "absdiff": lambda s, w, a: distance(*a), "paddb": bytewise("add"), "psubb": bytewise("sub"),
    "any_byte_equal": x86_any_byte(False), "any_byte_high": x86_any_byte(True), "pmovmskb": lambda s, w, a: fit(join([cut(p, 7, 1) for p in bytes_of(a[0])]), w),
    "in_range": x86_in_range, "bt": x86_bt, "crc32": lambda s, w, a: crc32c(s, *a),
}


# -- many claims at once -------------------------------------------------------------------------

SAYS = ("DeadGuard", "Cover", "Law", "SameAs")


def digest(contract):
    """The name census.py gives a contract: everything but its metadata."""
    return hashlib.sha256(json.dumps({k: v for k, v in contract.items() if k != "metadata"}, sort_keys=True).encode()).hexdigest()


def find(paths, wanted):
    """digest -> (file, offset) of the contracts that are wanted."""
    out = {}
    for path in sorted(f for p in map(Path, paths) for f in (p.rglob("*.jsonl") if p.is_dir() else [p])):
        with open(path, "rb") as f:
            at = 0
            for line in f:
                c = json.loads(line)
                if "kind" in c and "body" in c:
                    key = digest(c)
                    if key in wanted:
                        out.setdefault(key, (str(path), at))
                at += len(line)
    return out


def quiet():
    """Runs first in every worker: a crash leaves no core file."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
    sys.setrecursionlimit(20000)


def each(work, jobs, workers, rounds=200):
    """(job, work(job)) for all jobs, in any order, each worker a process that is replaced after some rounds. A worker that dies
    has its job done again by another one. If that happens three times, the answer is None. (multiprocessing.Pool would wait for ever.)"""
    def serve(pipe):
        quiet()
        while True:
            pipe.send(work(pipe.recv()))

    def give(pipe):
        try:
            pipe.send(live[pipe][1])
        except OSError:  # dead already: reading from it will say so
            pass

    fork = multiprocessing.get_context("fork")
    waiting, live = [(job, 1) for job in reversed(jobs)], {}
    while waiting or live:
        while waiting and len(live) < workers:
            mine, theirs = fork.Pipe()
            process = fork.Process(target=serve, args=(theirs,), daemon=True)
            process.start()
            theirs.close()
            live[mine] = [process, *waiting.pop(), 1]
            give(mine)
        for pipe in multiprocessing.connection.wait(list(live)):
            process, job, tries, done = live[pipe]
            try:
                answer = pipe.recv()
            except (EOFError, ConnectionResetError):
                process.join()
                del live[pipe]
                if tries < 3:
                    waiting.append((job, tries + 1))
                else:
                    yield job, None
                continue
            if waiting and done < rounds:
                live[pipe][1:] = *waiting.pop(), done + 1
                give(pipe)
            else:
                process.terminate()
                process.join()
                del live[pipe]
            yield job, answer


def look(job):
    row, (path, at), says = job
    with open(path, "rb") as f:
        f.seek(at)
        contract = json.loads(f.readline())
    out, region = [], None
    for k, p in enumerate(row["proofs"]):
        if p["says"] not in says:
            continue
        start = time.process_time()
        before = region.asked if region else 0
        try:
            region = region or Claims(contract)
            answer, why = region.check(p["says"], p["claim"], p.get("what"), p.get("requires"))
        except Exception as e:  # a mistake in this file, or a contract unlike all others. Never an agreement
            answer, why = "error", repr(e)
        out.append({"crate": row["crate"], "digest": row["digest"], "region": row["region"], "kind": row["kind"], "proof": k, "by": p["by"], "says": p["says"], "answer": answer, "why": why,
                    "asked": region.asked - before if region else 0, "seconds": round(time.process_time() - start, 3)})
    return out


def main(argv):
    p = argparse.ArgumentParser(description="Asks a second, separate translator about the claims in a discovered.json.")
    p.add_argument("discovered")
    p.add_argument("contracts", nargs="+")
    p.add_argument("--workers", type=int, default=WORKERS)
    p.add_argument("--says", action="append", choices=SAYS)
    p.add_argument("--every", type=int, default=1, help="only each n-th region that has a claim")
    p.add_argument("--out")
    args = p.parse_args(argv)
    says = args.says or SAYS
    rows = [r for r in json.loads(Path(args.discovered).read_text()) if any(x["says"] in says for x in r["proofs"])][::args.every]
    places = find(args.contracts, {r["digest"] for r in rows})
    lost = [r for r in rows if r["digest"] not in places]
    jobs = [(r, places[r["digest"]], says) for r in rows if r["digest"] in places]
    start, answers = time.monotonic(), []
    out = open(args.out or os.devnull, "w", buffering=1)  # written as it goes: a run that is stopped still says how far it came
    with out:
        for (row, *_), some in each(look, jobs, args.workers):
            if some is None:
                some = [{"crate": row["crate"], "digest": row["digest"], "region": row["region"], "kind": row["kind"], "proof": k, "by": p["by"], "says": p["says"], "answer": "error",
                         "why": "the worker died three times", "asked": 0, "seconds": 0} for k, p in enumerate(row["proofs"]) if p["says"] in says]
            answers += some
            out.write("".join(json.dumps(a) + "\n" for a in some))
            for a in some:
                if a["answer"] in ("refuted", "error"):
                    print(f"{a['answer'].upper()} {a['crate']} {a['region']} {a['says']} #{a['proof']} by {a['by']}: {a['why']}", flush=True)
    names = ("agreed", "refuted", "undecided", "unsupported", "empty", "error")
    print(f"{'claims':10}{'all':>8}" + "".join(f"{n:>13}" for n in names))
    for s in says:
        count = collections.Counter(a["answer"] for a in answers if a["says"] == s)
        print(f"{s:10}{sum(count.values()):8}" + "".join(f"{count[n]:13}" for n in names))
    some = sum(a["why"] == OPEN for a in answers)
    if some:
        print(f"{some} of the claims agreed on are {OPEN}")
    print(f"{len(jobs)} regions, {sum(a['asked'] for a in answers)} questions, {sum(a['seconds'] for a in answers):.0f} CPU s, {time.monotonic() - start:.0f} s" + (f", {len(lost)} CONTRACTS NOT FOUND" if lost else ""))
    return 1 if lost or any(a["answer"] in ("refuted", "error") for a in answers) else 0


if __name__ == "__main__":
    quiet()
    sys.exit(main(sys.argv[1:]))
