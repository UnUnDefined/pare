"""Is the second function a refinement of the first? Asked about LLVM IR as text, before and after a rewrite.

    python3 -B tools/pare_alive2/ir_refine.py [--turns 4] [--seconds 60] before.ll after.ll [function ...]

Knows nothing about contracts, plugins or laws: it reads both files (ll_text.py), runs both functions on symbols, path by path, with
every block at most 1, 2, .. `--turns` + 1 times, and asks Bitwuzla on every path of the first function whether the second one can

  * be undefined where the first is not (a bad address, a branch on poison, a division by zero, a broken noundef, `unreachable`)
  * call something else, with other arguments, or see other memory at a call
  * return, unwind or stop where the first does something else
  * return poison or undef where the first has a value, or another value, or leave another byte of memory behind

Every "no" is asked again in Z3. A value is a number, a poison bit, and the undefined numbers in it: whoever looks at it again sees
new ones, unless a freeze has settled them. What the first function may choose (a freeze, a look at undef) is chosen like the
second one does it, and if that does not fit, the choice is searched for before anything is called wrong.

  refines      no path of up to that many turns shows a difference. Says nothing about longer ones, so a second function that hangs
               where the first returns can pass, unless `parts.py` says that all ways were covered
  wrong        with an input on which the two differ
  undecided    out of time, or the two solvers do not agree
  unsupported  an instruction, a type or a call that is not modelled, by name

An undefined value that is stored stays undefined: whoever loads the byte sees a new number each time. If it can be some numbers and not others,
like `x | 1`, memory keeps two looks at it, which have to fit both. To load such a byte again is `undecided` where it matters.

A value that breaks `dereferenceable` is poison, unless it is also noundef. LLVM 23 itself goes further and takes that for undefined
behaviour. So where the second function says this about a load or a call, both ways of reading it have to refine.

What is not modelled. Pointers are numbers: two objects may be neighbours, and `inbounds` only says that the sum does not wrap.
A byte is readable or it is not, there is no writable. noalias, readonly and TBAA are ignored. What is in a stack slot of more than 512
bytes before anything is stored there is one number, and what was in memory at the start is a number, poison or any number. That a slot
is dead after lifetime.end is ignored. Floating point is an unknown function of its operands, so another order of additions is called wrong,
and for which operands `nnan`, `ninf` or a conversion to an integer gives poison is unknown too, but the same in both functions.
Where the first function had to choose, memory is compared bit by bit, so what it left undefined has to be undefined in the second. A
call may do anything to all memory unless it is declared to read only, and the same call does the same in both functions. An integer that is loaded where
a pointer was stored is that pointer's address.
"""
import argparse
import itertools
import re
import sys
import time
from pathlib import Path
from typing import NamedTuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bitwuzla  # noqa: E402
import z3  # noqa: E402
from bitwuzla import Kind, Result  # noqa: E402
from pare_alive2 import ll_text  # noqa: E402
from pare_alive2.ll_text import Unsupported, need, width  # noqa: E402

QUERY_MS = 10000
MOST_PATHS = 400
CELL = 10  # of memory: 8 bits, bit 8 poison, bit 9 undef: every look at it may give any number
PARTLY = 9  # next to it: bit 8 is 1 if looks may differ but cannot give any number, and then the other bits are a second look
MAY_CHANGE = {"fast", "nsz", "arcp", "contract", "afn", "reassoc"}  # flags that allow another result
NO_NAN = {"fast", "nnan", "ninf"}  # flags that make some results poison
SMALL = 512  # bytes of a stack slot that is followed byte by byte
LARGEST = 4096  # bytes of a constant, of a stack slot


class Undecided(Exception):
    pass


class Wrong(Exception):
    pass


class Answer(NamedTuple):
    verdict: str
    why: str = ""
    turns: int = 0
    paths: int = 0
    queries: int = 0
    seconds: float = 0.0


class Val(NamedTuple):
    t: object  # bit-vector
    p: object = None  # Bool: is it poison? None: never
    u: tuple = ()  # the undefined numbers in it
    base: tuple = ()  # (name of a constant global, offset) if that is where it points
    free: object = None  # Bool: when this holds, each look at it may give any number at all. None: nobody knows


class Terms:
    """Terms, simplified as far as constants go."""

    def __init__(self):
        self.m = bitwuzla.TermManager()
        self.true, self.false = self.m.mk_true(), self.m.mk_false()
        self.names, self.simple = {}, bitwuzla.Bitwuzla(self.m)
        self.byte, self.word = self.m.mk_bv_sort(CELL), self.m.mk_bv_sort(64)

    def num(self, w, v):
        return self.m.mk_bv_value(self.m.mk_bv_sort(w), v % (1 << w))

    def sym(self, name, w):
        return self.const(name, self.m.mk_bv_sort(w))

    def flag(self, name):
        return self.const(name, self.m.mk_bool_sort())

    def const(self, name, sort):
        if name not in self.names:
            self.names[name] = self.m.mk_const(sort, name)
        return self.names[name]

    def op(self, kind, *a, at=()):
        t = self.m.mk_term(kind, list(a), list(at))
        return self.simple.simplify_term(t) if all(x.is_value() for x in a) else t

    def array(self, name, w):
        return self.const(name, self.m.mk_array_sort(self.word, self.m.mk_bv_sort(w)))

    def inv(self, x):
        return self.false if x is self.true or x.is_value() and x == self.true else self.true if x.is_value() else self.op(Kind.NOT, x)

    def all(self, *xs):
        xs = [x for x in xs if x is not None and x != self.true]
        return self.false if any(x == self.false for x in xs) else self.true if not xs else xs[0] if len(xs) == 1 else self.op(Kind.AND, *xs)

    def any(self, *xs):
        xs = [x for x in xs if x is not None and x != self.false]
        return self.true if any(x == self.true for x in xs) else self.false if not xs else xs[0] if len(xs) == 1 else self.op(Kind.OR, *xs)

    def eq(self, a, b):
        return self.true if a == b else self.op(Kind.EQUAL, a, b)

    def ite(self, c, a, b):
        return a if c == self.true or a == b else b if c == self.false else self.op(Kind.ITE, c, a, b)

    def cut(self, x, lo, w):
        return x if w == x.sort().bv_size() else self.op(Kind.BV_EXTRACT, x, at=(lo + w - 1, lo))

    def wide(self, x, w, signed=False):
        more = w - x.sort().bv_size()
        return self.op(Kind.BV_SIGN_EXTEND if signed else Kind.BV_ZERO_EXTEND, x, at=(more,)) if more else x

    def cat(self, low_first):
        out = low_first[0]
        for x in low_first[1:]:
            out = self.op(Kind.BV_CONCAT, x, out)
        return out

    def plus(self, a, n):
        return self.op(Kind.BV_ADD, a, self.num(64, n)) if n else a

    def known(self, x, terms):
        """Does one of them depend on the symbol x?"""
        other = self.const("another", x.sort())
        return any(self.swap(t, [x], [other]) != t for t in terms)

    def swap(self, t, old, new):
        return self.m.substitute_term(t, dict(zip(old, new))) if old else t


class Event(NamedTuple):
    what: str
    args: tuple  # of Val
    memory: object  # and what is only partly undefined in it
    counts: dict  # how often each undefined value had been looked at by then


class End(NamedTuple):
    kind: str  # "return", "unwind", "stop", "cut" (more turns than asked for) or "undefined"
    values: tuple
    path: "Path_"
    why: str = ""  # the block where it was cut


class Path_:
    """One way through a function, as far as it went."""

    def __init__(self):
        self.facts, self.memory, self.valid = [], None, None
        self.partly = None  # an array of PARTLY bits next to the memory. None: no such byte anywhere
        self.vague = False  # was something stored that may be undef?
        self.env, self.seen, self.events, self.slots, self.counts = {}, {}, [], [], {}
        self.looked = {}  # name: the value it had when somebody looked at it
        self.broken = []  # promises about the arguments that only the second function makes, if they do not hold
        self.given = []  # everything that was stored or handed to a call, for who knows the address of a stack slot
        self.chosen, self.undefined = [], []  # symbols this function chose; (facts so far, condition) under which it is undefined

    def fork(self):
        p = Path_()
        p.facts, p.memory, p.valid, p.env, p.seen, p.events, p.slots, p.counts = list(self.facts), self.memory, self.valid, dict(self.env), dict(self.seen), list(self.events), list(self.slots), dict(self.counts)
        p.chosen, p.undefined, p.looked, p.given = list(self.chosen), list(self.undefined), dict(self.looked), list(self.given)
        p.partly, p.vague = self.partly, self.vague
        return p


class Machine:
    """Runs one function. `other` is the path of the first function that this one has to follow, if it is the second."""

    def __init__(self, job, module, f, side):
        self.job, self.b, self.m, self.f, self.side = job, job.b, module, f, side
        self.other = None

    # -- the start -------------------------------------------------------------------------------
    def start(self, first=None):
        """`first`: the function whose arguments these are, if it is not this one. What only this one promises about them has to be true: `broken`."""
        b, p = self.b, Path_()
        p.memory, p.valid, p.broken = b.array("memory", CELL), b.array("valid", 1), []
        for i, (name, t, a) in enumerate(self.f.params):
            parts = [(n, u) for n, u in enumerate(self.leaves(t))]
            before, same = len(p.facts), first is None or first.params[i][2] == a
            p.env[name] = self.shape(t, iter([self.argument(p, f"arg{i}.{n}", u, a) for n, u in parts]))
            if not same and a.get("noundef"):
                p.broken += [b.inv(x) for x in p.facts[before:]] + [b.flag(f"arg{i}.{n}.{k}") for n, _ in parts for k in ("poison", "undef") if not first.params[i][2].get("noundef")]
                del p.facts[before:]
        return p

    def argument(self, p, name, t, a):
        b, w = self.b, width(t)
        x = b.sym(name, w)
        poison, is_undef = b.flag(f"{name}.poison"), b.flag(f"{name}.undef")
        if a.get("noundef"):
            p.facts.append(self.kept(p, x, t, a))
            return Val(x)
        if a.get("number"):  # perhaps poison, but not undef
            return Val(x, b.any(poison, b.inv(self.kept(p, x, t, a))))
        u = b.sym(f"{name}.look", w)
        p.chosen.append(u)
        v = b.ite(is_undef, u, x)
        return Val(v, b.any(poison, b.inv(self.kept(p, v, t, a))), (u,), (), is_undef)

    def kept(self, p, x, t, a):
        """Does a value keep the promises that come with it? Of what `dereferenceable` says, the first 64 bytes count."""
        b, out = self.b, []
        for key in ("dereferenceable", "dereferenceable_or_null") if t == ll_text.PTR else ():
            size = a.get(key) or 0
            size = int(size.split()[-1]) if isinstance(size, str) else size  # as metadata: "i64 8"
            if size:
                out.append(b.any(b.eq(x, b.num(64, 0)) if key[-4:] == "null" else None, self.readable(p, x, min(size, 64))))
        if a.get("nonnull") or a.get("dereferenceable"):
            out.append(b.inv(b.eq(x, b.num(x.sort().bv_size(), 0))))
        if isinstance(a.get("range"), list):
            w = x.sort().bv_size()
            out.append(b.any(*(b.op(Kind.BV_ULT, b.op(Kind.BV_SUB, x, b.num(w, lo)), b.num(w, hi - lo)) for lo, hi in a["range"])))
        if t == ll_text.PTR and isinstance(a.get("align"), int) and a["align"] > 1:
            low = a["align"].bit_length() - 1
            out.append(b.eq(b.cut(x, 0, low), b.num(low, 0)))
        return b.all(*out)

    # -- values ----------------------------------------------------------------------------------
    def leaves(self, t):
        if t[0] == "struct":
            return [x for u in t[1] for x in self.leaves(u)]
        if t[0] in ("arr", "vec"):
            return self.leaves(t[2]) * t[1]
        need(t[0] in ("int", "ptr", "float"), f"a value of type {t[-1]}")
        return [t]

    def shape(self, t, it):
        """A value of type t from its scalars: nested lists."""
        if t[0] == "struct":
            return [self.shape(u, it) for u in t[1]]
        if t[0] in ("arr", "vec"):
            return [self.shape(t[2], it) for _ in range(t[1])]
        return next(it)

    def scalars(self, v):
        return [v] if isinstance(v, Val) else [x for y in v for x in self.scalars(y)]

    def fresh(self, p, what, w, key):
        """A number this function may choose. Both sides call the same choice by the same name, so the first one chooses like the second."""
        n = p.counts[key] = p.counts.get(key, 0) + 1
        x = self.b.sym(f"{what}!{self.job.number(key)}!{n}", w)
        p.chosen.append(x)
        return x

    def look(self, p, v):
        """Another look at an undefined value sees other numbers."""
        if not isinstance(v, Val):
            return [self.look(p, x) for x in v]
        if not v.u:
            return v
        new = [self.fresh(p, "look", u.sort().bv_size(), ("look", u.id())) for u in v.u]
        return Val(self.b.swap(v.t, v.u, new), v.p if v.p is None else self.b.swap(v.p, v.u, new), tuple(new), v.base, v.free if v.free is None else self.b.swap(v.free, v.u, new))

    def constant(self, p, t, v):
        b = self.b
        if v[0] == "zero":
            return self.shape(t, iter([Val(b.num(width(x), 0)) for x in self.leaves(t)]))
        if v[0] == "poison":
            return self.shape(t, iter([Val(b.num(width(x), 0), b.true) for x in self.leaves(t)]))
        if v[0] == "undef":
            xs = [self.fresh(p, "undef", width(x), ("undef", i)) for i, x in enumerate(self.leaves(t))]
            return self.shape(t, iter([Val(x, None, (x,), (), b.true) for x in xs]))
        if v[0] == "int":
            return Val(b.num(width(t), v[1]))
        if v[0] == "bytes":
            return [Val(b.num(8, x)) for x in v[1]]
        if v[0] == "list":
            return [self.constant(p, u, x) for u, x in v[1]]
        if v[0] == "global":
            x = b.sym(v[1], 64)
            p.facts.append(b.inv(b.eq(x, b.num(64, 0))))
            g = self.m.globals.get(v[1])
            return Val(x, None, (), (v[1], b.num(64, 0)) if g and g["constant"] and g["data"] is not None and len(g["data"]) <= LARGEST else ())
        if v[0] == "gep":
            return self.address(p, v[1], [self.constant(p, u, x) for u, x, _ in v[2]], [u for u, _, _ in v[2]], v[3])
        if v[0] == "cast":
            need(v[1] in ("ptrtoint", "inttoptr", "bitcast", "ptrtoaddr"), f"a constant {v[1]}")
            x = self.constant(p, v[2], v[3])
            return self.resized(x, width(v[4]))
        raise Unsupported(f"constant {v[0]}")

    def resized(self, x, w):
        have = x.t.sort().bv_size()
        return x._replace(t=self.b.cut(x.t, 0, w)) if w < have else x._replace(t=self.b.wide(x.t, w), free=x.free if w == have else None)

    def operand(self, p, a):
        t, v = a[0], a[1]
        if v[0] != "local":
            return self.constant(p, t, v)
        need(v[1] in p.env, f"{v[1]} has no value")
        x, again = p.env[v[1]], p.looked.get(v[1]) is p.env[v[1]]
        p.looked[v[1]] = x
        return self.look(p, x) if again else x  # nobody else sees the numbers of the first look

    # -- undefined behaviour ---------------------------------------------------------------------
    def undefined(self, p, condition):
        """The program is undefined if this holds."""
        if condition is None or condition == self.b.false:
            return
        self.job.undefined(self, p, condition)
        p.facts.append(self.b.inv(condition))

    def settled(self, p, v):
        """A value that decides something, or has to be one: poison is undefined behaviour, and so is undef that makes a difference."""
        for x in self.scalars(v):
            self.undefined(p, x.p)
            if x.u:
                self.undefined(p, self.b.inv(self.b.eq(x.t, self.look(p, x).t)))
        return v

    # -- memory ----------------------------------------------------------------------------------
    def readable(self, p, at, n, align=1):
        """All in one stack slot, or all in memory that was there. The two never overlap, which is said here for the bytes in question."""
        b, there, low = self.b, [], (align or 1).bit_length() - 1
        for i in range(n):
            x = b.plus(at, i)
            there.append(b.eq(b.op(Kind.ARRAY_SELECT, p.valid, x), b.num(1, 1)))
            p.facts += [b.inv(b.all(there[-1], b.op(Kind.BV_ULT, b.op(Kind.BV_SUB, x, s), b.num(64, size)))) for s, size in p.slots]
        where = b.any(b.all(*there), *(b.op(Kind.BV_ULE, b.op(Kind.BV_SUB, at, s), b.num(64, size - n)) for s, size in p.slots if size >= n))
        return b.all(where, b.eq(b.cut(at, 0, low), b.num(low, 0)) if low else None)

    def load(self, p, at, t, more, check=True):
        """A scalar or a vector. Its bytes, and what `!range` and the like say about it."""
        align, says = more.get("align"), str(more.get("aligned")).split()  # where it is, and what the pointer that comes back is
        more = {**more, "align": int(says[1]) if says[0] == "i64" else 1}
        b, n = self.b, ll_text.size_of(t) if t[0] != "vec" else (t[1] * width(t[2]) + 7) // 8
        w = width(t) if t[0] != "vec" else t[1] * width(t[2])
        need(w % 8 == 0 or w == 1, f"a load of {w} bits")
        if at.base:
            name, off = at.base
            data = self.m.globals[name]["data"]
            if len(data) < n:
                self.undefined(p, b.true)
                return None
            self.undefined(p, b.inv(b.op(Kind.BV_ULE, off, b.num(64, len(data) - n))))
            cells = [b.op(Kind.ARRAY_SELECT, self.job.table(name, data), b.plus(off, i)) for i in range(n)]
            return self.lanes(Val(b.cut(b.cat(cells), 0, w)), t)
        if check:
            self.undefined(p, b.inv(self.readable(p, at.t, n, align)))
        cells = [b.op(Kind.ARRAY_SELECT, p.memory, b.plus(at.t, i)) for i in range(n)]
        partly = [b.op(Kind.ARRAY_SELECT, p.partly, b.plus(at.t, i)) for i in range(n)] if p.partly is not None else [b.num(PARTLY, 0)] * n
        if len(p.facts) < 60:
            cells, partly = ([b.simple.simplify_term(x) for x in xs] for xs in (cells, partly))
        if t[0] == "vec" and width(t[2]) % 8 == 0:  # each lane has bytes of its own
            k = width(t[2]) // 8
            return [self.number(p, cells[i:i + k], partly[i:i + k], t[2], 8 * k, more) for i in range(0, n, k)]
        return self.lanes(self.number(p, cells, partly, t, w, more), t)

    def number(self, p, cells, partly, t, w, more):
        """What these bytes of memory are as a number of w bits."""
        b, one = self.b, b_one(self.b)
        bits = b.cat([b.cut(c, 0, 8) for c in cells])
        bad = b.any(*(b.eq(b.cut(c, 8, 1), one) for c in cells))
        any_, some = [b.eq(b.cut(c, 9, 1), one) for c in cells], [b.eq(b.cut(c, 8, 1), one) for c in partly]
        if any(x != b.false for x in some):  # which numbers it may be is lost. So the first function gets one of them, and the second any
            self.job.blurred = True
        if more.get("noundef") or more.get("dereferenceable") and self.job.harsh:
            self.undefined(p, b.any(bad, *any_, *some))
            bits = b.cut(bits, 0, w)
            self.undefined(p, b.inv(self.kept(p, bits, t, more)))
            return Val(bits)
        odd = any_ if self is self.job.f else [b.any(x, y) for x, y in zip(any_, some)]
        u = ()
        if any(x != b.false for x in odd):
            x = self.fresh(p, "bytes", 8 * len(cells), ("bytes", bits.id()))
            bits, u = b.cat([b.ite(o, b.cut(x, 8 * i, 8), b.cut(bits, 8 * i, 8)) for i, o in enumerate(odd)]), (x,)
        bits = b.cut(bits, 0, w)
        return Val(bits, b.any(bad, b.inv(self.kept(p, bits, t, more))), u, (), b.all(*odd) if u else None)

    def lanes(self, v, t):
        if t[0] != "vec":
            return v
        w = width(t[2])
        return [v._replace(t=self.b.cut(v.t, i * w, w)) for i in range(t[1])]

    def packed(self, v):
        """A vector as one number."""
        if isinstance(v, Val):
            return v
        us = [u for x in v for u in x.u]
        free = self.b.all(*(x.free or self.b.false for x in v)) if us and len(us) == len(set(us)) else None  # nothing that two lanes have in common
        return Val(self.b.cat([x.t for x in v]), self.b.any(*(x.p for x in v)), tuple(dict.fromkeys(us)), (), free)

    def cells(self, p, x):
        """The bytes of a value for memory, the lowest one first: [(cell, what stands next to it)]."""
        b, w = self.b, x.t.sort().bv_size()
        n = (w + 7) // 8
        bits, poison = b.wide(x.t, 8 * n), self.bit(b.any(x.p))
        if not x.u:
            return [(b.op(Kind.BV_CONCAT, b.num(1, 0), poison, b.cut(bits, 8 * i, 8)), b.num(PARTLY, 0)) for i in range(n)]
        p.vague = True
        free, other, out = b.any(x.free) if w % 8 == 0 else b.false, b.wide(self.look(p, x).t, 8 * n), []
        for i in range(n):
            here, there = b.cut(bits, 8 * i, 8), b.cut(other, 8 * i, 8)
            several = b.all(b.inv(free), b.inv(b.eq(here, there)))
            out.append((b.op(Kind.BV_CONCAT, self.bit(free), poison, here), b.ite(several, b.op(Kind.BV_CONCAT, b.num(1, 1), there), b.num(PARTLY, 0))))
        return out

    def put(self, p, at, cells):
        b = self.b
        if p.partly is None and any(x != b.num(PARTLY, 0) for _, x in cells):
            p.partly = self.job.nothing()
        for i, (cell, partly) in enumerate(cells):
            p.memory = b.op(Kind.ARRAY_STORE, p.memory, b.plus(at, i), cell)
            if p.partly is not None:
                p.partly = b.op(Kind.ARRAY_STORE, p.partly, b.plus(at, i), partly)

    def store(self, p, at, v, t, align=1):
        b = self.b
        us = [] if isinstance(v, Val) else [u for x in v for u in x.u]
        alone = len(us) == len(set(us)) and not isinstance(v, Val) and all(x.t.sort().bv_size() % 8 == 0 for x in v)
        xs = v if alone else [self.packed(v)]  # each lane for itself, if no two are undefined in the same way
        w = sum(x.t.sort().bv_size() for x in xs)
        need(w % 8 == 0 or w == 1, f"a store of {w} bits")
        self.undefined(p, b.inv(self.readable(p, at.t, (w + 7) // 8, align)))
        for x in xs:
            p.given += [x.t, x.p] if x.p is not None else [x.t]
        self.put(p, at.t, [c for x in xs for c in self.cells(p, x)])

    def address(self, p, element, ops, types, flags):
        """getelementptr. Its sums must not wrap as the flags say."""
        b = self.b
        at, t = ops[0], element
        need(isinstance(at, Val), "a vector of pointers")
        off, bad, u = b.num(64, 0), [at.p], list(at.u)
        for k, (i, it) in enumerate(zip(ops[1:], types[1:])):
            need(isinstance(i, Val), "a vector of indexes")
            if k and t[0] == "struct":
                need(i.t.is_value(), "a variable field")
                n = int(i.t.value(10))
                off, t = b.plus(off, ll_text.offsets(t)[n]), t[1][n]
                continue
            t = t[2] if k else t
            size, w = ll_text.size_of(t), width(it)
            x = b.wide(i.t, 64, True) if w < 64 else b.cut(i.t, 0, 64)
            bad.append(i.p)
            u += i.u
            if size != 1:
                y = b.num(64, size)
                if flags & {"inbounds", "nusw"}:
                    bad.append(b.op(Kind.BV_SMUL_OVERFLOW, x, y))
                if "nuw" in flags:
                    bad.append(b.op(Kind.BV_UMUL_OVERFLOW, x, y))
                x = b.op(Kind.BV_MUL, x, y)
            off = x if off.is_value() and int(off.value(10)) == 0 else b.op(Kind.BV_ADD, off, x)
        to = at.t if off.is_value() and int(off.value(10)) == 0 else b.op(Kind.BV_ADD, at.t, off)
        if flags & {"inbounds", "nusw"}:  # an unsigned address and a signed offset
            down = b.op(Kind.BV_SLT, off, b.num(64, 0))
            bad.append(b.ite(down, b.op(Kind.BV_UGT, to, at.t), b.op(Kind.BV_ULT, to, at.t)))
        if "nuw" in flags:
            bad.append(b.op(Kind.BV_ULT, to, at.t))
        return Val(to, b.any(*bad), tuple(dict.fromkeys(u)), (at.base[0], b.op(Kind.BV_ADD, at.base[1], off)) if at.base else ())

    # -- instructions ----------------------------------------------------------------------------
    KINDS = {"add": Kind.BV_ADD, "sub": Kind.BV_SUB, "mul": Kind.BV_MUL, "udiv": Kind.BV_UDIV, "sdiv": Kind.BV_SDIV, "urem": Kind.BV_UREM, "srem": Kind.BV_SREM,
             "shl": Kind.BV_SHL, "lshr": Kind.BV_SHR, "ashr": Kind.BV_ASHR, "and": Kind.BV_AND, "or": Kind.BV_OR, "xor": Kind.BV_XOR}
    TESTS = {"eq": Kind.EQUAL, "ne": Kind.DISTINCT, "ult": Kind.BV_ULT, "ule": Kind.BV_ULE, "ugt": Kind.BV_UGT, "uge": Kind.BV_UGE,
             "slt": Kind.BV_SLT, "sle": Kind.BV_SLE, "sgt": Kind.BV_SGT, "sge": Kind.BV_SGE}
    WRAPS = {("add", "nuw"): Kind.BV_UADD_OVERFLOW, ("add", "nsw"): Kind.BV_SADD_OVERFLOW, ("sub", "nuw"): Kind.BV_USUB_OVERFLOW, ("sub", "nsw"): Kind.BV_SSUB_OVERFLOW,
             ("mul", "nuw"): Kind.BV_UMUL_OVERFLOW, ("mul", "nsw"): Kind.BV_SMUL_OVERFLOW}

    def bit(self, c):
        return self.b.ite(c, self.b.num(1, 1), self.b.num(1, 0))

    def true(self, x):
        return self.b.eq(x, self.b.num(1, 1))

    def join(self, t, *vs, bad=()):
        return Val(t, self.b.any(*(v.p for v in vs), *bad), tuple(dict.fromkeys(u for v in vs for u in v.u)))

    def each(self, f, *vs):
        """f on every lane."""
        return f(*vs) if all(isinstance(v, Val) for v in vs) else [self.each(f, *xs) for xs in zip(*vs)]

    def binary(self, p, op, flags, x, y):
        b, w = self.b, x.t.sort().bv_size()
        zero = b.num(w, 0)
        if op in ("udiv", "sdiv", "urem", "srem"):
            self.settled(p, y)
            self.undefined(p, b.eq(y.t, zero))
            if op[0] == "s":  # poison may be the least number, and so may another look at undef
                least = b.num(w, 1 << w - 1)
                self.undefined(p, b.all(b.eq(y.t, b.num(w, -1)), b.any(b.eq(x.t, least), x.p, b.eq(self.look(p, x).t, least) if x.u else None)))
        r, bad = b.op(self.KINDS[op], x.t, y.t), []
        for f in sorted(flags):
            if (op, f) in self.WRAPS:
                bad.append(b.op(self.WRAPS[op, f], x.t, y.t))
            elif op == "shl" and f in ("nuw", "nsw"):
                bad.append(b.inv(b.eq(b.op(Kind.BV_SHR if f == "nuw" else Kind.BV_ASHR, r, y.t), x.t)))
            elif f == "disjoint":
                bad.append(b.inv(b.eq(b.op(Kind.BV_AND, x.t, y.t), zero)))
            elif f == "exact":
                bad.append(b.inv(b.eq(b.op(Kind.BV_SHL if op in ("lshr", "ashr") else Kind.BV_MUL, r, y.t), x.t)))
        if op in ("shl", "lshr", "ashr"):
            bad.append(b.op(Kind.BV_UGE, y.t, b.num(w, w)))
        r = self.join(r, x, y, bad=bad)
        if op in ("add", "sub", "xor") and not flags and not set(x.u) & set(y.u):  # any number and one that is not undef in the same way: any number
            r = r._replace(free=b.any(x.free, y.free))
        return r

    def unknown(self, name, w, vs, poison=False):
        """An unknown function of its operands, for floating point and instructions of the machine. `poison`: the result may be that although no operand
        is. For which operands is another unknown function."""
        b, x = self.b, self.packed(vs) if len(vs) > 1 else vs[0]
        have = x.t.sort().bv_size()
        apply = lambda name, to: b.op(Kind.APPLY, b.const(name, b.m.mk_fun_sort([b.m.mk_bv_sort(have)], to)), x.t)  # noqa: E731
        return self.join(apply(f"{name}:{have}:{w}", b.m.mk_bv_sort(w)), x, bad=[apply(f"{name}:{have}: poison", b.m.mk_bool_sort())] if poison else ())

    def finite(self, i, v, *of):
        """What a `select` or a `phi` gives if it promises that there is no NaN or no infinity."""
        if not i.flags & NO_NAN:
            return v
        if not isinstance(v, Val):
            return [self.finite(i, *xs) for xs in zip(v, *of)]
        return v._replace(p=self.b.any(v.p, self.unknown(" ".join([i.op, *sorted(i.flags)]), 1, (v, *of), True).p), free=None)

    def execute(self, p, i):
        """An instruction in the middle of a block. Gives its value."""
        b, op, args = self.b, i.op, lambda: [self.operand(p, a) for a in i.args]
        if op in self.KINDS:
            return self.each(lambda x, y: self.binary(p, op, i.flags, x, y), *args())
        if op == "icmp":
            def test(x, y):
                same = b.inv(b.eq(b.cut(x.t, x.t.sort().bv_size() - 1, 1), b.cut(y.t, y.t.sort().bv_size() - 1, 1))) if "samesign" in i.flags else None
                return self.join(self.bit(b.op(self.TESTS[i.more["how"]], x.t, y.t)), x, y, bad=[same])
            return self.each(test, *args())
        if op in ll_text.BINARY or op in ("fneg", "fcmp") or op in ("fptoui", "fptosi", "uitofp", "sitofp", "fptrunc", "fpext"):
            to = i.type[2] if i.type[0] == "vec" else i.type
            name, poison = " ".join([op, i.more.get("how", ""), *sorted(i.flags)]), op in ("fptoui", "fptosi") or bool(i.flags & NO_NAN)

            def real(*xs):
                r = self.unknown(name, width(to), xs, poison)
                return self.join(r.t, r, bad=[b.eq(b.cut(xs[0].t, xs[0].t.sort().bv_size() - 1, 1), b.num(1, 1))]) if "nneg" in i.flags else r
            return self.each(real, *args())
        if op in ("zext", "sext", "trunc", "ptrtoint", "inttoptr", "ptrtoaddr"):
            w = width(i.type[2] if i.type[0] == "vec" else i.type)

            def cast(x):
                have, bad = x.t.sort().bv_size(), []
                if op == "trunc":
                    r = b.cut(x.t, 0, w)
                    bad = [b.inv(b.eq(b.wide(r, have, f == "nsw"), x.t)) for f in i.flags & {"nuw", "nsw"}]
                elif op in ("zext", "sext"):
                    r = b.wide(x.t, w, op == "sext")
                    bad = [b.eq(b.cut(x.t, have - 1, 1), b.num(1, 1))] if "nneg" in i.flags else []
                else:
                    r = self.resized(x, w).t
                r = self.join(r, x, bad=bad)
                return r._replace(free=x.free) if w <= have and not i.flags else r
            return self.each(cast, *args())
        if op == "bitcast":
            return self.lanes(self.packed(args()[0]), i.type)
        if op == "freeze":
            def freeze(x):
                if x.p is None and not x.u:
                    return x
                pick = self.fresh(p, "freeze", x.t.sort().bv_size(), ("freeze", x.t.id()))
                return Val(b.ite(b.any(x.p), pick, x.t), None, ())  # one look, and that is what it stays
            return self.each(freeze, *args())
        if op == "select":
            c, x, y = args()

            def choose(c, x, y):
                if not isinstance(x, Val):
                    return [choose(c, v, w) for v, w in zip(x, y)]
                t = self.true(c.t)
                return Val(b.ite(t, x.t, y.t), b.any(c.p, b.ite(t, b.any(x.p), b.any(y.p))), tuple(dict.fromkeys(c.u + x.u + y.u)), (), None if c.u else b.ite(t, b.any(x.free), b.any(y.free)))
            if isinstance(c, Val) and not isinstance(x, Val) and i.flags & NO_NAN:
                c = [c] * len(x)
            return self.finite(i, choose(c, x, y), c, x, y) if isinstance(c, Val) else self.finite(i, [choose(*v) for v in zip(c, x, y)], c, x, y)
        if op == "extractelement":
            v, at = args()
            out = v[-1]
            for k in range(len(v) - 1):
                here = b.eq(at.t, b.num(at.t.sort().bv_size(), k))
                out = Val(b.ite(here, v[k].t, out.t), b.ite(here, b.any(v[k].p), b.any(out.p)), tuple(dict.fromkeys(v[k].u + out.u)), (), b.ite(here, b.any(v[k].free), b.any(out.free)))
            return self.join(out.t, out, at, bad=[self.outside(at, len(v))])._replace(free=None if at.u else out.free)
        if op == "insertelement":
            v, x, at = args()
            far = b.any(at.p, self.outside(at, len(v)))
            out = []
            for k, y in enumerate(v):
                here = b.eq(at.t, b.num(at.t.sort().bv_size(), k))
                out.append(Val(b.ite(here, x.t, y.t), b.any(far, b.ite(here, b.any(x.p), b.any(y.p))), tuple(dict.fromkeys(x.u + y.u + at.u)), (), None if at.u else b.ite(here, b.any(x.free), b.any(y.free))))
            return out
        if op == "shufflevector":
            x, y = self.operand(p, i.args[0]), self.operand(p, i.args[1])
            mask = i.args[2][1]
            lanes = [0] * i.type[1] if mask[0] == "zero" else [None] * i.type[1] if mask[0] in ("poison", "undef") else [None if v[0] in ("poison", "undef") else 0 if v[0] == "zero" else v[1] for _, v in mask[1]]
            return [Val(b.num(width(i.type[2]), 0), b.true) if k is None else (x + y)[k] for k in lanes]
        if op == "extractvalue":
            v = args()[0]
            for k in i.more["path"]:
                v = v[k]
            return v
        if op == "insertvalue":
            v, x = args()

            def put(v, path):
                return x if not path else [put(y, path[1:]) if k == path[0] else y for k, y in enumerate(v)]
            return put(v, i.more["path"])
        if op == "getelementptr":
            return self.address(p, i.more["element"], args(), [t for t, _ in i.args], i.flags)
        if op == "alloca":
            return self.slot(p, i)
        if op == "load":
            need("atomic" not in i.flags and "volatile" not in i.flags, "an atomic or volatile load")
            at = self.settled(p, args()[0])
            out = []
            for off, t in ll_text.parts(i.type):
                here = at._replace(t=b.plus(at.t, off), base=(at.base[0], b.plus(at.base[1], off)) if at.base else ())
                v = self.load(p, here, t, i.more if off == 0 else {**i.more, "align": 1})
                if v is None:
                    return None
                out += self.scalars(v)
            return self.shape(i.type, iter(out))
        if op == "store":
            need("atomic" not in i.flags and "volatile" not in i.flags, "an atomic or volatile store")
            v, at = args()
            at = self.settled(p, at)
            values = iter(self.scalars(v))
            for off, t in ll_text.parts(i.args[0][0]):
                self.store(p, at._replace(t=b.plus(at.t, off)), self.shape(t, values), t, i.more.get("align") if off == 0 else 1)
            return None
        raise Unsupported(i.more.get("why") or f"instruction {op}")

    def outside(self, at, n):
        w = at.t.sort().bv_size()
        return self.b.op(Kind.BV_UGE, at.t, self.b.num(w, n)) if n < 1 << w else None

    def slot(self, p, i):
        b, size = self.b, ll_text.size_of(i.more["element"])
        need(size <= 1 << 16, f"a stack slot of {size} bytes")
        x = b.sym(f"slot{len(p.slots)}:{size}", 64)
        p.facts += [b.inv(b.eq(x, b.num(64, 0))), b.op(Kind.BV_ULE, x, b.num(64, -size - 1))]
        align = (i.more.get("align") or 1).bit_length() - 1
        p.facts += [b.eq(b.cut(x, 0, align), b.num(align, 0))] if align else []
        p.facts += [b.any(b.op(Kind.BV_ULE, b.plus(x, size), y), b.op(Kind.BV_ULE, b.plus(y, n), x)) for y, n in p.slots]
        p.slots.append((x, size))
        self.put(p, x, [(b.num(CELL, 1 << 9), b.num(PARTLY, 0))] * (size if size <= SMALL else 0))
        return Val(x)

    # -- calls -----------------------------------------------------------------------------------
    PURE = {"umin": Kind.BV_ULE, "smin": Kind.BV_SLE, "umax": Kind.BV_UGE, "smax": Kind.BV_SGE}
    IGNORED = ("lifetime.start", "lifetime.end", "experimental.noalias.scope.decl", "dbg.value", "dbg.declare", "dbg.label", "dbg.assign", "donothing", "sideeffect", "prefetch", "var.annotation")

    def intrinsic(self, p, i, name):
        """(done?, value) of an intrinsic that is not a call in the end."""
        b, kind = self.b, name.split(".")
        base = kind[0]
        if any(name.startswith(x) for x in self.IGNORED):
            return True, None
        if base == "assume":
            self.settled(p, self.operand(p, i.args[0]))
            self.undefined(p, b.inv(self.true(self.operand(p, i.args[0]).t)))
            return True, None
        if base == "expect":
            return True, self.operand(p, i.args[0])
        args = [self.operand(p, a) for a in i.args]
        out = None
        if base in self.PURE:
            out = self.each(lambda x, y: self.join(b.ite(b.op(self.PURE[base], x.t, y.t), x.t, y.t), x, y), *args)
        elif kind[1:2] == ["with"]:
            how = {"uadd": ("add", "nuw"), "sadd": ("add", "nsw"), "usub": ("sub", "nuw"), "ssub": ("sub", "nsw"), "umul": ("mul", "nuw"), "smul": ("mul", "nsw")}[base]
            pair = self.each(lambda x, y: self.join(b.op(self.KINDS[how[0]], x.t, y.t), x, y), *args), self.each(lambda x, y: self.join(self.bit(b.op(self.WRAPS[how], x.t, y.t)), x, y), *args)
            out = list(pair)
        elif kind[1:2] == ["sat"] and base in ("uadd", "usub", "sadd", "ssub"):
            def saturate(x, y):
                w, op = x.t.sort().bv_size(), base[1:]
                over = b.op(self.WRAPS[op, "nuw" if base[0] == "u" else "nsw"], x.t, y.t)
                least, most = b.num(w, 1 << w - 1), b.num(w, (1 << w - 1) - 1)
                end = b.num(w, -1 if op == "add" else 0) if base[0] == "u" else b.ite(b.op(Kind.BV_SLT, x.t, b.num(w, 0)), least, most)
                return self.join(b.ite(over, end, b.op(self.KINDS[op], x.t, y.t)), x, y)
            out = self.each(saturate, *args)
        elif base in ("ctpop", "ctlz", "cttz", "bswap", "bitreverse", "abs"):
            closed = len(args) > 1 and args[1].t.is_value() and int(args[1].t.value(10)) == 1
            out = self.each(lambda x: self.counted(base, x, closed), args[0])
        elif base in ("fshl", "fshr"):
            def funnel(x, y, z):
                w = x.t.sort().bv_size()
                by, both = b.wide(b.op(Kind.BV_UREM, z.t, b.num(w, w)), 2 * w), b.op(Kind.BV_CONCAT, x.t, y.t)
                return self.join(b.cut(b.op(Kind.BV_SHL, both, by), w, w) if base == "fshl" else b.cut(b.op(Kind.BV_SHR, both, by), 0, w), x, y, z)
            out = self.each(funnel, *args)
        elif base == "vector" and kind[1:2] == ["reduce"] and kind[2] in ("add", "or", "and", "xor", "umax", "umin", "smax", "smin", "mul"):
            out = args[0][0]
            for x in args[0][1:]:
                t = b.op(self.KINDS[kind[2]], out.t, x.t) if kind[2] in self.KINDS else b.ite(b.op(self.PURE[kind[2]], out.t, x.t), out.t, x.t)
                out = self.join(t, out, x)
        elif base in ("memcpy", "memmove", "memset") and args[2].t.is_value() and int(args[2].t.value(10)) <= 256:
            n = int(args[2].t.value(10))
            for a in args[:2 - (base == "memset")]:
                self.settled(p, a)
            for a in args[:2 - (base == "memset")]:
                self.undefined(p, b.inv(self.readable(p, a.t, n)))
            if base == "memset":
                self.put(p, args[0].t, self.cells(p, args[1]) * n)
            else:
                from_ = [b.plus(args[1].t, k) for k in range(n)]
                self.put(p, args[0].t, [(b.op(Kind.ARRAY_SELECT, p.memory, x), b.op(Kind.ARRAY_SELECT, p.partly, x) if p.partly is not None else b.num(PARTLY, 0)) for x in from_])
            return True, None
        elif base in ("x86", "sqrt", "fabs", "floor", "ceil", "trunc", "rint", "nearbyint", "round", "roundeven", "copysign", "minnum", "maxnum", "minimum", "maximum", "minimumnum", "maximumnum", "fma", "fmuladd", "fptoui", "fptosi", "is") and i.type != ll_text.VOID:
            need(all(t != ll_text.PTR for t, _ in i.args) and i.type[0] != "struct", f"llvm.{name}")
            t, poison = i.type, bool(i.flags & NO_NAN)
            name = " ".join([name, *sorted(i.flags & MAY_CHANGE)])
            if t[0] == "vec" and base != "x86" and all(isinstance(x, list) and len(x) == t[1] for x in args):  # lane by lane
                return True, self.each(lambda *xs: self.unknown(name, width(t[2]), xs, poison), *args)
            need(not poison or t[0] != "vec", f"llvm.{name} with a promise about its lanes")
            w = width(t) if t[0] != "vec" else t[1] * width(t[2])
            return True, self.lanes(self.unknown(name, w, [y for x in args for y in self.scalars(x)], poison), t)
        if out is None:
            return False, None
        ret = i.more["ret"]
        if "range" in ret or i.more.get("range"):
            promise = {"range": ret.get("range") or i.more["range"]}
            out = self.each(lambda x: x._replace(p=b.any(x.p, b.inv(self.kept(p, x.t, ("int", 0), promise)))), out) if not isinstance(out, list) or i.type[0] == "vec" else out
        if ret.get("noundef"):
            self.settled(p, out)
        return True, out

    def counted(self, base, x, closed):
        b, w = self.b, x.t.sort().bv_size()
        bits = [b.cut(x.t, k, 1) for k in range(w)]
        zero = b.num(w, 0)
        if base == "abs":
            return self.join(b.ite(b.op(Kind.BV_SLT, x.t, zero), b.op(Kind.BV_NEG, x.t), x.t), x, bad=[b.eq(x.t, b.num(w, 1 << w - 1))] if closed else [])
        if base == "bswap":
            return self.join(b.cat([b.cut(x.t, k, 8) for k in reversed(range(0, w, 8))]), x)
        if base == "bitreverse":
            return self.join(b.cat(bits[::-1]), x)
        if base == "ctpop":
            out = zero
            for k in bits:
                out = b.op(Kind.BV_ADD, out, b.wide(k, w))
            return self.join(out, x)
        out = b.num(w, w)
        for k in reversed(range(w)) if base == "cttz" else range(w):
            out = b.ite(self.true(bits[k]), b.num(w, k if base == "cttz" else w - 1 - k), out)
        return self.join(out, x, bad=[b.eq(x.t, zero)] if closed else [])

    def call(self, p, i):
        """A real call: something others can see. Everything it does is unknown, and the same in both functions. Gives its value."""
        b, n = self.b, len(p.events)
        need(not i.more["metadata"], f"a call of {i.more['callee']} with metadata")
        args = [self.operand(p, a) for a in i.args]
        for v, a in zip(args, i.more["params"]):
            if a.get("noundef"):
                self.settled(p, v)
                for x in self.scalars(v):
                    self.undefined(p, b.inv(self.kept(p, x.t, self.kind(a), a)))
        args = [self.shape_like(v, lambda x, a=a: self.promised(p, x, self.kind(a), a)) for v, a in zip(args, i.more["params"])]
        name = i.more["callee"]
        if name[0] == "%":
            args.append(self.settled(p, self.operand(p, (ll_text.PTR, ("local", name)))))
            name = "indirect"
        event = Event(name, tuple(x for v in args for x in self.scalars(v)), (p.memory, p.partly), dict(p.counts))
        p.given += [t for x in event.args for t in x[:2] if t is not None]
        self.job.event(self, p, event)
        p.events.append(event)
        old, partly = p.memory, p.partly
        if not i.more["reads"]:
            p.memory, p.partly, p.valid = b.array(f"memory after {n}", CELL), None, b.array(f"valid after {n}", 1)
        for x, size in p.slots if not i.more["reads"] else ():
            if size <= SMALL and not b.known(x, p.given):  # nobody else can have changed it
                self.put(p, x, [tuple(b.op(Kind.ARRAY_SELECT, m, b.plus(x, k)) if m is not None else b.num(PARTLY, 0) for m in (old, partly)) for k in range(size)])
        if not i.more["willreturn"] and not i.more["noreturn"]:
            self.aside(p, "stop")
        if i.type == ll_text.VOID:
            return None
        out, ret = [], {**i.more["ret"], **{k: v for k, v in i.more.items() if k in ("range", "noundef", "nonnull")}}
        for k, t in enumerate(self.leaves(i.type)):
            x = b.sym(f"result {n}.{k}:{width(t)}", width(t))
            if ret.get("noundef") or ret.get("dereferenceable") and self.job.harsh:
                self.undefined(p, b.inv(self.kept(p, x, t, ret)))
                out.append(Val(x))
            else:
                u = b.sym(f"result {n}.{k}.look:{width(t)}", width(t))
                p.chosen.append(u)
                is_undef = b.flag(f"result {n}.{k}.undef")
                x = b.ite(is_undef, u, x)
                out.append(Val(x, b.any(b.flag(f"result {n}.{k}.poison"), b.inv(self.kept(p, x, t, ret))), (u,), (), is_undef))
        return self.shape(i.type, iter(out))

    @staticmethod
    def kind(a):
        """Only pointers have these promises."""
        return ll_text.PTR if any(a.get(k) for k in ("nonnull", "align", "dereferenceable", "dereferenceable_or_null")) else ("int", 0)

    def shape_like(self, v, f):
        return f(v) if isinstance(v, Val) else [self.shape_like(x, f) for x in v]

    def promised(self, p, x, t, a):
        """The value after it was handed over with these promises: poison if it breaks one."""
        fits = self.kept(p, x.t, t, a)
        return x if a.get("noundef") or fits == self.b.true else x._replace(p=self.b.any(x.p, self.b.inv(fits)))

    # -- paths -----------------------------------------------------------------------------------
    def run(self, turns, p, first=None, cuts=()):
        """Every way through the function that is possible, one after the other, each with how it ends. `first` and `cuts`: see parts.py."""
        stack = [(p, first or self.f.entry, None)]
        while stack:
            p, block, last = stack.pop()
            self.job.tick()
            if block in cuts and last is not None:
                yield self.arrived(p, block, last, cuts[block])
                continue
            seen = p.seen[block] = p.seen.get(block, 0) + 1
            if seen > turns + 1:
                yield End("cut", (), p, block)
                continue
            new = {}
            for i in self.f.blocks[block]:
                if i.op != "phi" or last is None:
                    break
                need(last in i.more["ways"], "a phi without this edge")
                new[i.name] = self.finite(i, self.operand(p, (i.type, i.more["ways"][last])))
            p.env.update(new)
            end = None
            for i in self.f.blocks[block]:
                if i.op == "phi":
                    continue
                if i.op in ("br", "switch", "ret", "unreachable", "resume", "invoke", "?") or i.op == "call":
                    end = self.leave(p, i, block, stack) if i.op != "call" else self.plain_call(p, i)
                    if end is not None:
                        break
                    continue
                if i.op == "landingpad":
                    p.env[i.name] = self.shape(i.type, iter([Val(self.b.sym(f"landing {len(p.events)}.{k}", width(t))) for k, t in enumerate(self.leaves(i.type))]))
                    continue
                v = self.execute(p, i)
                if i.name and v is not None:
                    p.env[i.name] = v
                if p.facts and p.facts[-1] == self.b.false:
                    end = ()
                    break
            if isinstance(end, End):
                yield end

    def arrived(self, p, block, last, names):
        """At a cut, with the values that go on from there."""
        phis = {i.name: self.finite(i, self.operand(p, (i.type, i.more["ways"][last]))) for i in self.f.blocks[block] if i.op == "phi"}
        need(all(n in phis or n in p.env for n in names), "a value that is not there yet")
        return End(f"at {block}", tuple(x for n in names for x in self.scalars(phis[n] if n in phis else p.env[n])), p)

    def plain_call(self, p, i):
        name = i.more["callee"]
        if name.startswith("@llvm."):
            done, v = self.intrinsic(p, i, name[6:])
            if done:
                if i.name and v is not None:
                    p.env[i.name] = v
                return () if p.facts and p.facts[-1] == self.b.false else None
        v = self.call(p, i)
        if i.name and v is not None:
            p.env[i.name] = v
        if not i.more["nounwind"]:
            self.aside(p, "unwind")
        return End("stop", (), p) if i.more["noreturn"] else None

    def aside(self, p, kind):
        """The last call may also throw, or never come back. Goes on with p as if it does not."""
        q, does = p.fork(), self.b.flag(f"{kind} at call {len(p.events) - 1}")
        q.facts.append(does)
        p.facts.append(self.b.inv(does))
        self.job.aside(self, End(kind, (), q))

    def leave(self, p, i, block, stack):
        """The end of a block. Puts the ways on into the stack, or gives an End. () for a way that nothing takes."""
        b = self.b
        if i.op == "?":
            raise Unsupported(i.more["why"])
        if i.op == "ret":
            v = self.operand(p, i.args[0]) if i.args else []
            if self.f.ret_attrs.get("noundef"):
                self.settled(p, v)
                for x in self.scalars(v):
                    self.undefined(p, b.inv(self.kept(p, x.t, i.args[0][0], self.f.ret_attrs)))
            return End("return", tuple(self.promised(p, x, i.args[0][0], self.f.ret_attrs) for x in self.scalars(v)), p)
        if i.op == "unreachable":
            self.undefined(p, b.true)
            return ()
        if i.op == "resume":
            return End("unwind", (), p)
        if i.op == "invoke":
            v = self.call(p, i)
            if i.name and v is not None:
                p.env[i.name] = v
            threw = b.flag(f"unwind at call {len(p.events) - 1}")
            ways = [(b.inv(threw), i.more["to"][0]), (threw, i.more["to"][1])]
        elif not i.args:
            stack.append((p, i.more["to"][0], block))
            return ()
        else:
            v = self.settled(p, self.operand(p, i.args[0]))
            if i.op == "br":
                c = self.true(v.t)
                ways = [(c, i.more["to"][0]), (b.inv(c), i.more["to"][1])]
            else:
                w = v.t.sort().bv_size()
                tests = [(b.eq(v.t, b.num(w, k)), to) for k, to in i.more["cases"]]
                ways = tests + [(b.inv(b.any(*(c for c, _ in tests))), i.more["other"])]
        ways = [(c, to) for c, to in ways if c != b.false]
        for c, to in reversed(ways):
            q = p.fork() if len(ways) > 1 else p
            q.facts += [c] if c != b.true else []
            if len(ways) == 1 or self.job.possible(q.facts):
                stack.append((q, to, block))
        return ()


def b_one(b):
    return b.num(1, 1)


def readings(g):
    """How `dereferenceable` without noundef has to be read, given the second function: False, a value that breaks it is poison. True, it is undefined
    behaviour, as LLVM 23 has it. The second is asked only if this function promises that about what it loads or gets from a call."""
    says = lambda i: {**i.more.get("ret", {}), **i.more}  # noqa: E731
    return (False, True) if any(i.op in ("load", "call", "invoke") and says(i).get("dereferenceable") and not says(i).get("noundef") for x in g.blocks.values() for i in x) else (False,)


class Refinement:
    """One question about two functions. `harsh`: see `readings`."""

    def __init__(self, before, after, name, seconds=60, other=None, part=None, harsh=False):
        self.harsh = harsh
        self.blurred = False  # was a byte loaded of which too little is known? Then a difference need not be one
        need(name in before.functions and (other or name) in after.functions, "the function is not in both files")
        self.b, self.numbers = Terms(), {}
        self.f, self.g = Machine(self, before, before.functions[name], 0), Machine(self, after, after.functions[other or name], 1)
        self.solver = bitwuzla.Bitwuzla(self.b.m, self.options())
        self.deadline, self.queries, self.paths, self.tables = time.monotonic() + seconds, 0, 0, {}
        self.ways, self.goals, self.part, self.apart = [], [], part, set()

    def start(self, machine):
        """Where a function starts and stops, and in which state."""
        return (self.part.begin(self.f), self.part.start, self.part.cuts) if self.part else (machine.start(None if machine is self.f else self.f.f),)

    @staticmethod
    def options():
        o = bitwuzla.Options()
        o.set(bitwuzla.Option.PRODUCE_MODELS, True)
        o.set(bitwuzla.Option.PRODUCE_UNSAT_ASSUMPTIONS, True)
        o.set(bitwuzla.Option.TIME_LIMIT_PER, QUERY_MS)
        return o

    def number(self, key):
        return self.numbers.setdefault(key, len(self.numbers))

    def tick(self):
        if time.monotonic() > self.deadline:
            raise Undecided("out of time")

    def nothing(self):
        """No byte is partly undefined."""
        m = self.b.m
        return m.mk_const_array(m.mk_array_sort(self.b.word, m.mk_bv_sort(PARTLY)), self.b.num(PARTLY, 0))

    def wrong(self, what):
        return Undecided(f"{what}: perhaps, a number that is only partly undefined is loaded again") if self.blurred else Wrong(what)

    def table(self, name, data):
        if name not in self.tables:
            b = self.b
            t = b.m.mk_const_array(b.m.mk_array_sort(b.word, b.m.mk_bv_sort(8)), b.num(8, 0))
            for i, x in enumerate(data):
                t = b.op(Kind.ARRAY_STORE, t, b.num(64, i), b.num(8, x)) if x else t
            self.tables[name] = t
        return self.tables[name]

    # -- solvers ---------------------------------------------------------------------------------
    def ask(self, facts):
        self.tick()
        self.queries += 1
        return self.solver.check_sat(*facts) if facts else Result.SAT

    def possible(self, facts):
        return self.ask(facts) != Result.UNSAT

    # -- what the machines report -----------------------------------------------------------------
    def undefined(self, machine, p, condition):
        if machine is self.f:
            p.undefined.append((list(p.facts), condition))
        else:
            self.never(p, condition, "undefined behaviour that the original does not have")

    def event(self, machine, p, e):
        if machine is self.f:
            return
        n, theirs = len(p.events), self.path.events
        if n >= len(theirs):
            self.never(p, self.b.true, f"a call of {e.what} that the original does not make", None, e)
            return
        want = theirs[n]
        if want.what != e.what or len(want.args) != len(e.args):
            self.never(p, self.b.true, f"a call of {e.what} where the original calls {want.what}", None, e)
            return
        self.lost(p, e.memory[1], want.memory[0], True)
        self.never(p, self.b.any(*(self.worse(p, x, y, want.counts) for x, y in zip(want.args, e.args))), f"other arguments of {e.what}", None, e)
        self.never(p, self.other_memory(p, want.memory, e.memory, True), f"other memory when {e.what} is called", None, e)
        if any(size > SMALL for _, size in self.private(p, True)) and want.memory != e.memory and self.possible([*p.facts, self.b.inv(self.same(want.memory, e.memory))]):
            raise Undecided(f"a stack slot of more than {SMALL} bytes that is not the same when {e.what} is called")

    def aside(self, machine, end):
        """A call threw and nobody here catches it, or it never came back."""
        if machine is self.f:
            self.thrown.append(end)
        elif self.possible(end.path.facts):
            self.compare(end)

    def worse(self, p, x, y, counts=None):
        """Is y something that x cannot be? `counts`: of the first function when it had x, if that was not at its end."""
        b = self.b
        if x.t.sort() != y.t.sort():
            return b.true
        differ = b.any(y.p, b.inv(b.eq(x.t, y.t)))
        if y.u:  # it may be seen as another number the next time, and the original's may not
            new = self.g.look(p, y)
            q = self.path.fork()
            q.counts = dict(q.counts if counts is None else counts)
            old = self.f.look(q, x) if x.u else x  # the same look, if it can be
            differ = b.any(differ, b.inv(b.eq(old.t, new.t)))
        return b.all(b.inv(x.p) if x.p is not None else None, differ)

    def private(self, p, at_a_call, end=None):
        """The stack slots that nobody else sees: at the end all of them, at a call those whose address the second function kept to
        itself. At a cut none, it goes on from there."""
        if end is not None and end.kind[:3] == "at ":
            return []
        slots = list(dict.fromkeys([*self.path.slots, *p.slots]))
        return [x for x in slots if not at_a_call or not self.b.known(x[0], p.given)]

    def same(self, old, new, of=lambda m, w: m):
        """Are two memories equal, bit by bit, and what is partly undefined too?"""
        partly = [self.nothing() if m is None else m for m in (old[1], new[1])]
        return self.b.all(self.b.eq(of(old[0], CELL), of(new[0], CELL)), self.b.eq(*(of(m, PARTLY) for m in partly)))

    def lost(self, p, partly, old, at_a_call, end=None):
        """After a call or a cut nobody knows that a byte is partly undefined. So there must be none, or the original does not care about it."""
        if partly is None:
            return
        b, at = self.b, self.b.sym("somewhere", 64)
        own = [b.op(Kind.BV_ULT, b.op(Kind.BV_SUB, at, s), b.num(64, size)) for s, size in self.private(p, at_a_call, end)]
        any_, one = b.op(Kind.BV_UGE, b.cut(b.op(Kind.ARRAY_SELECT, old, at), 8, 2), b.num(2, 1)), b_one(b)
        if self.possible([*p.facts, b.eq(b.cut(b.op(Kind.ARRAY_SELECT, partly, at), 8, 1), one), b.inv(b.any(any_, *own))]):
            raise Undecided("a number that is only partly undefined is still in memory where nothing is followed: perhaps")

    def other_memory(self, p, old, new, at_a_call=False, end=None):
        b = self.b
        if old == new:
            return b.false
        at = b.sym("somewhere", 64)
        x, y = (b.op(Kind.ARRAY_SELECT, m[0], at) for m in (old, new))
        r, s = (b.num(PARTLY, 0) if m[1] is None else b.op(Kind.ARRAY_SELECT, m[1], at) for m in (old, new))  # what stands next to them
        own = [b.op(Kind.BV_ULT, b.op(Kind.BV_SUB, at, s), b.num(64, size)) for s, size in self.private(p, at_a_call, end)]
        poison = lambda c: b.eq(b.cut(c, 8, 1), b.num(1, 1))  # noqa: E731
        undef = lambda c: b.eq(b.cut(c, 9, 1), b.num(1, 1))  # noqa: E731
        # Of a byte that may be several numbers there are two looks, here and in s and r. The original has to be able to give both.
        several = lambda c: b.eq(b.cut(c, 8, 1), b.num(1, 1))  # noqa: E731
        more = b.all(several(s), b.any(b.inv(several(r)), b.inv(b.eq(b.cut(r, 0, 8), b.cut(s, 0, 8)))))
        return b.all(b.inv(b.any(*own)), b.inv(poison(x)), b.any(poison(y), b.all(b.inv(undef(x)), b.any(undef(y), more, b.inv(b.eq(b.cut(x, 0, 8), b.cut(y, 0, 8)))))))

    def without(self, memory, slots, w=CELL):
        """The same memory, with nothing in these stack slots."""
        for x, size in slots:
            for k in range(size):
                memory = self.b.op(Kind.ARRAY_STORE, memory, self.b.plus(x, k), self.b.num(w, 0))
        return memory

    def never(self, p, condition, what, end=None, event=None):
        """The second function must not get here. If it can, is there another choice for the first one that allows it?"""
        if condition == self.b.false:
            return
        facts = [*p.facts, condition]
        said = self.ask(facts)
        if said == Result.UNSAT:
            self.goals.append((self.solver.get_unsat_assumptions() or facts, facts))  # those that it takes. If they contradict each other, all of them do
            return
        if said != Result.SAT:
            raise Undecided(f"no answer in time: {what}")
        shown = self.input()
        if not any(e.path.chosen for e in self.ways):
            raise self.wrong(f"{what}, for {shown}")
        self.other_choice(p, condition, what, end, shown, [*p.events, event] if event else p.events if end else None)

    def input(self):
        out = []
        for name, t in sorted(self.b.names.items()):
            if re.match(r"arg\d+\.\d+(\.undef|\.poison)?$|result |at the start ", name) and (t.sort().is_bv() or t.sort().is_bool()):
                v = self.solver.get_value(t)
                if t.sort().is_bv():
                    out.append(f"{name} = {int(v.value(10)):#x}")
                elif v == self.b.true:
                    out.append(name)
        return ", ".join(out)[:400] or "every input"

    def other_choice(self, p, condition, what, end, shown, events):
        """The first function may choose what a freeze gives and what undef looks like. So: is there an input, and a run of the
        second function, that no choice of the first one matches?"""
        b = self.b
        mine = list(dict.fromkeys(x for e in self.ways for x in e.path.chosen))
        renamed = [b.const(f"{x.symbol()} (original)", x.sort()) for x in mine]
        own = lambda t: None if t is None else b.swap(t, mine, renamed)  # noqa: E731  (the second function chose the others)
        value = lambda v: v._replace(t=own(v.t), p=own(v.p), u=tuple(own(u) for u in v.u), free=None)  # noqa: E731
        again = []  # what the first function chooses when somebody looks at a value for a second time

        def looks(n, x, y):
            """Is y something that x can be, and if y is undefined, are two looks at y two looks at x, with all else that was chosen the same?"""
            fits = b.inv(self.worse_than(x, y))
            if not y.u or not x.u:
                return fits
            old, new = ([b.const(f"{u.symbol()} (again {n})", u.sort()) for u in v.u] for v in (x, y))
            again.extend(old)
            return b.all(fits, b.any(x.p, b.eq(b.swap(x.t, x.u, old), b.swap(y.t, y.u, new))))
        match, loose, slots = [], [], self.private(p, end is None, end)
        big = any(size > SMALL for _, size in slots)
        outside = lambda m, w: self.without(m, [x for x in slots if x[1] <= SMALL], w)  # noqa: E731
        for e in self.ways:
            for facts, bad in e.path.undefined:
                match.append(own(b.all(*facts, bad)))
            if e.kind == "cut":
                match.append(own(b.all(*e.path.facts)))
            elif events is not None and [x.what for x in e.path.events[:len(events)]] == [x.what for x in events] and (end is None or end.kind == e.kind and len(events) == len(e.path.events)):
                pairs = [(x, y) for old, new in zip(e.path.events, events) for x, y in zip(old.args, new.args)] + (list(zip(e.values, end.values)) if end else [])
                memory = [(old.memory, new.memory) for old, new in zip(e.path.events, events)] + ([((e.path.memory, e.path.partly), (end.path.memory, end.path.partly))] if end and e.kind != "stop" else [])
                fits = [*map(own, e.path.facts), *(looks(n, value(x), y) for n, (x, y) in enumerate(pairs))]
                match.append(b.all(*fits, *(b.true if m == n else self.same(tuple(map(own, m)), n, outside) for m, n in memory)))
                loose += [b.all(*fits)] if e.path.vague and memory else []
        renamed = [*renamed, *dict.fromkeys(again)]

        def no_choice(match):
            bound = [b.m.mk_var(x.sort(), x.symbol()) for x in renamed]
            none = b.inv(b.any(*match))
            return b.op(Kind.FORALL, *bound, b.swap(none, renamed, bound)) if bound else none
        none, facts = b.inv(b.any(*match)), [*p.facts, condition]
        no_choice_, said = no_choice(match), None
        said = self.ask([*facts, no_choice_])
        if said == Result.UNSAT:
            self.goals.append((self.solver.get_unsat_assumptions() or facts, [*facts, no_choice_]))
            return
        if big:
            raise Undecided(f"{what}: perhaps, there is a stack slot of more than {SMALL} bytes")
        if said == Result.SAT:
            shown = self.input()
        if loose and self.ask([*facts, no_choice([*match, *loose])]) != Result.SAT:  # is it only that memory is compared bit by bit?
            raise Undecided(f"{what}: perhaps, the original stored something undefined, for {shown}")
        if said == Result.SAT:
            raise self.wrong(f"{what}, for {shown}")
        free = [t for name, t in b.names.items() if t not in renamed and not t.sort().is_fun()]
        tried = []
        for _ in range(24):  # one input after the other
            said = self.ask([*facts, *tried])
            if said != Result.SAT:
                break
            shown = self.input()
            fixed = [b.eq(t, self.solver.get_value(t)) for t in free]
            said = self.ask([*fixed, b.inv(none)])
            if said == Result.UNSAT:
                raise self.wrong(f"{what}, for {shown}")
            if said != Result.SAT:
                break
            tried.append(b.swap(none, renamed, [self.solver.get_value(x) for x in renamed]))
        raise Undecided(f"{what}: perhaps, for {shown}")

    def worse_than(self, x, y):
        b = self.b
        return b.all(b.inv(x.p) if x.p is not None else None, b.any(y.p, b.true if y.u and not x.u else None, b.inv(b.eq(x.t, y.t))))

    # -- the question ----------------------------------------------------------------------------
    def compare(self, end):
        """The second function has come to an end on this path of the first one."""
        p, want = end.path, self.end
        self.paths += 1
        if self.paths > MOST_PATHS:
            raise Undecided(f"more than {MOST_PATHS} paths")
        if end.kind == "cut":
            self.cut += 1
            return
        if end.kind != want.kind or len(p.events) != len(want.path.events):
            self.apart = {k[3:] for k in (end.kind, want.kind) if k[:3] == "at "}
            self.never(p, self.b.true, f"it ends with {end.kind} after {len(p.events)} calls, the original with {want.kind} after {len(want.path.events)}", end)
            return
        self.never(p, self.b.any(*(self.worse(p, x, y) for x, y in zip(want.values, end.values))), "another result", end)
        if end.kind[:3] == "at ":
            self.lost(p, p.partly, want.path.memory, False, end)
        if end.kind != "stop":
            self.never(p, self.other_memory(p, (want.path.memory, want.path.partly), (p.memory, p.partly), False, end), "other memory afterwards", end)

    def turn(self, turns):
        self.thrown, self.never_ends = [], ""
        self.ways = [e for e in itertools.islice(self.f.run(turns, *self.start(self.f)), MOST_PATHS + 1)] + self.thrown
        if len(self.ways) > MOST_PATHS:
            raise Undecided(f"more than {MOST_PATHS} paths")
        done = 0
        over = set().union(*(e.path.seen for e in self.ways if e.kind != "cut"))
        stuck = [e.why for e in self.ways if e.kind == "cut" and e.why not in over and self.possible(e.path.facts)]
        if stuck:
            self.never_ends = f"the loop at {stuck[0]} never ends within {turns} turns, so nothing is known about what comes after it"
        for self.end in self.ways:
            self.path = self.end.path
            if self.end.kind == "cut" or not self.possible(self.path.facts):
                continue
            done += 1
            p, *where = self.start(self.g)
            p.facts = [*self.path.facts, *p.facts]
            for x in () if self.part else p.broken:
                self.g.undefined(p, x)
            for end in self.g.run(2 * turns + 1, p, *where):  # a second copy of a loop may need its first turn again
                if end.kind == "cut" or self.possible(end.path.facts):
                    self.compare(end)
        return done

    def second_opinion(self):
        """Everything that must not happen, once more, in Z3. First only what Bitwuzla needed of it, then all of it, and with other seeds."""
        for few, everything in self.goals:
            said = z3.unknown
            for facts, seed in ((few, 0), (everything, 0), (few, 1), (few, 2), (everything, 1)):
                self.tick()
                s = bitwuzla.Bitwuzla(self.b.m)
                for f in facts:
                    s.assert_formula(f)
                z = z3.Solver()
                z.set("timeout", QUERY_MS // 2)
                z.set("random_seed", seed)
                z.from_string(s.print_formula("smt2").replace("(check-sat)", "").replace("(exit)", ""))
                said = z.check()
                if said != z3.unknown:
                    break
            if said == z3.sat:
                raise Undecided("Bitwuzla says it cannot happen and Z3 says it can")
            if said != z3.unsat:
                raise Undecided("no answer from Z3 in time")

    def answer(self, turns):
        start, done, loops, k, partly, endless = time.monotonic(), 0, 0, 0, "", ""
        say = lambda verdict, why, k: Answer(verdict, why, k, self.paths, self.queries, round(time.monotonic() - start, 2))  # noqa: E731
        try:
            need(len(self.f.f.params) == len(self.g.f.params) and [t for _, t, _ in self.f.f.params] == [t for _, t, _ in self.g.f.params], "another signature")
            loops = 0
            for k in range(1, turns + 1):
                self.goals, self.cut = [], 0  # the last round has all that the shorter ones had
                ways = self.turn(k)
                self.second_opinion()
                done, loops, endless = ways, k, self.never_ends
                if not any(e.kind == "cut" for e in self.ways):
                    break  # nothing goes round
        except Wrong as e:
            return say("wrong", str(e), k)
        except Undecided as e:
            if not loops or "Z3 says it can" in str(e):
                return say("undecided", str(e), 0)
            partly = f", and with {k} turns it is undecided: {e}"
        except (Unsupported, bitwuzla.BitwuzlaException, RecursionError) as e:
            return say("unsupported", str(e)[:200], 0)
        if endless:
            return say("undecided", endless + partly, loops)
        return say("refines", f"{done} ways through the original" + (partly or ", all of them" * (not any(e.kind == "cut" for e in self.ways))), loops)


def check(before, after, name, turns=4, seconds=60, other=None):
    """before, after: text or ll_text.Module."""
    before, after = (x if isinstance(x, ll_text.Module) else ll_text.Module(x) for x in (before, after))
    try:
        need((other or name) in after.functions, "the function is not in both files")
        for harsh in readings(after.functions[other or name]):
            a = Refinement(before, after, name, seconds, other, harsh=harsh).answer(turns)
            if a.verdict != "refines":
                break
        return a
    except Unsupported as e:
        return Answer("unsupported", str(e))


def changed(before, after):
    """The functions that are not the same. Numbers of metadata do not count, and what they stand for does if it is a plain value."""
    before, after = (x if isinstance(x, ll_text.Module) else ll_text.Module(x) for x in (before, after))
    plain = lambda f: (f.params, f.ret_attrs, {k: [ll_text.meaning(i) for i in b] for k, b in f.blocks.items()})  # noqa: E731
    return [n for n, f in before.functions.items() if n in after.functions and plain(f) != plain(after.functions[n])]


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--turns", type=int, default=4)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--parts", action="store_true", help="part by part, see parts.py")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("names", nargs="*")
    a = p.parse_args(argv)
    from pare_alive2 import parts
    before, after = ll_text.Module(a.before.read_text()), ll_text.Module(a.after.read_text())
    worst = 0
    for name in [x if x[0] == "@" else "@" + x for x in a.names] or changed(before, after):
        r = (parts.check if a.parts else check)(before, after, name, a.turns, a.seconds)
        worst = max(worst, {"refines": 0, "unsupported": 2, "undecided": 2, "wrong": 3}[r.verdict])
        print(f"{r.verdict:12}{name}  turns {r.turns}, paths {r.paths}, queries {r.queries}, {r.seconds} s. {r.why}", flush=True)
    return worst


if __name__ == "__main__":
    import ctypes
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
    sys.exit(main(sys.argv[1:]))
