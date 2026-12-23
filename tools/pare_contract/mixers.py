"""Loops that stir data into lanes: accumulators that go through a short program in every turn. Hash functions, checksums, random
number generators and running sums of several columns look like that once they are compiled.

laws.py knows carried values that move by one operation. Here a carried value goes through a short program that mixes it with
what the turn has loaded. No algorithm, name or constant is looked for: the program is read off the expression graph.

  MixerLaw   Everything one turn of a loop does. The carried values fall into lanes, and none of them has a say in another one.
             What becomes of a lane is a program of a few steps on registers that are overwritten in place, the way a machine
             does it:
                 add sub xor mul mulhi  r[d] = r[d] op r[x]            addc xorc mulc   r[d] = r[d] op constant
                 rot                    r[d] = r[d] rotated left       shrx shlx        r[d] ^= r[d] >> k, r[d] ^= r[d] << k
                 psx                    r[d] ^= (r[d] >> a) >> (r[d] >> b)              copy     r[d] = r[x], d is new
             Its registers are the values of the lane and then the words that go in, each of which has a short formula. All
             other carried values, stores, exits and results are described as in a `laws.Law`, or case by case as in a
             `cases.PiecewiseLaw`. `reads` says where the data comes from: how far apart the loads are and by how much they move
             per turn.

A program has a limit of its own, STEPS for each carried value and LANE for a lane. It is not counted among the operations that a
`Law` may have (`laws.TOTAL`), so "explained by a mixer" is a weaker word than "explained by a law". The summary says how many steps
there are.

How it is proved. Every equation is put to Bitwuzla and Z3, and both have to refute its opposite. That is done twice, on two
translations that share nothing: on the terms of terms.py, with what `verify.prove` knows, and on the nodes of the contract as they
stand in the JSON, built in each solver by the definitions in `Raw`. The rewriter of terms.py may close a goal on the first way.
On the second there is no rewriter, so no equation of a lane rests on it.

`verify_extra_claim` is the gate for these claims. It asks for all that `hacks.gate` asks for, in the same order. The classes that
end in "Hack" and everything below the line "finding" are not trusted.
"""
import collections
import contextlib
import dataclasses
import itertools
import json
import random
import time
from dataclasses import dataclass

from . import algebra, cases, laws, schema, verify
from .hacks import FAST_PATH, FLOAT, Candidate, ProofResult, RegionHack, in_words
from .laws import LIMIT, Law, Refused, Stats, need
from .solvers import CORE_MS, InBitwuzla, InZ3, Unsupported
from .terms import Inputs, mask, signed
from .verify import closure, falsified, prove

STEPS = 10  # of a lane, for each carried value in it
LANE = 40  # steps of a lane
EACH = 64  # values of a number that are gone through one by one
RAW_MS = 5000  # for one question about the nodes themselves, for each solver


@dataclass(frozen=True)
class MixerLaw:
    states: tuple = ()  # one dict per law: those of laws.py, and {"law": "mix", "states", "words", "steps", "out", "each"?}
    forms: tuple = ()
    bounds: tuple = ()
    cases: tuple = ()  # instead of the three above: dicts with `when`, `laws`, `forms` as in a PiecewiseLaw, and `reads`
    reads: dict = dataclasses.field(default_factory=dict)  # {"from": effect, "stride": formula, "at": [[effect, offset], ...]}


# -- words that formulas may use here ------------------------------------------------------------

class Terms:
    """The operations of terms.py."""

    def __init__(self, b):
        self.b, self.const = b, b.const

    def op(self, op, w, *a):
        return self.b.apply(op, w, list(a))

    width = staticmethod(lambda t: t.w)


def partial(to, w, args, _):
    """The first `count` of some bytes as a little-endian number, zeros above."""
    *data, count = args
    need(data and 8 * len(data) <= w and all(to.width(x) == 8 for x in data) and len(data) <= mask(to.width(count)), "bytes that fit the word")
    zero, n = to.const(8, 0), to.width(count)
    parts = [to.op("ite", 8, to.op("ult", 1, to.const(n, i), count), x, zero) for i, x in enumerate(data)]
    return widen(to, join(to, parts), w)


def join(to, parts):
    """Numbers side by side, the lowest one first."""
    w, at = sum(map(to.width, parts)), 0
    out = to.const(w, 0)
    for x in parts:
        out, at = to.op("or", w, out, to.op("shl", w, widen(to, x, w), to.const(w, at))), at + to.width(x)
    return out


def widen(to, x, w):
    return x if to.width(x) == w else to.op("zext", w, x)


def high(to, w, args, _):
    """The high half of a product."""
    x, y = args
    need(to.width(x) == to.width(y) == w <= 128, "two factors of that width")
    return to.op("trunc", w, to.op("lshr", 2 * w, to.op("mul", 2 * w, widen(to, x, 2 * w), widen(to, y, 2 * w)), to.const(2 * w, w)))


def fold(to, w, args, _):
    """Both halves of a product, one xor'ed onto the other."""
    x, y = args
    need(to.width(x) == to.width(y) == w <= 128, "two factors of that width")
    both = to.op("mul", 2 * w, widen(to, x, 2 * w), widen(to, y, 2 * w))
    return to.op("xor", w, to.op("trunc", w, to.op("lshr", 2 * w, both, to.const(2 * w, w))), to.op("trunc", w, both))


WORDS = {"partial": partial, "mulhi": high, "fold": fold}  # name -> f(operations, width, operands, constants)


class Worded:
    """For a checker of laws.py: formulas may use more words. ["partial", w, [constants], operand, ...]"""
    words = WORDS

    def __init__(self, *args, **more):
        super().__init__(*args, **more)
        self.whole = dict(self.whole)  # what is written down here is not seen by other claims about the same contract

    def formula(self, x):
        if x[0] not in self.words:
            return super().formula(x)
        need(type(x[1]) is int and 0 < x[1] <= 256, "formula: width")
        args = [self.formula(y) for y in x[3:]]
        t = self.words[x[0]](Terms(self.b), x[1], args, x[2])
        if t.args and all(a.id < t.id for a in args):  # one operation to the reader, like all others that the checker writes out
            self.whole.setdefault(t.id, (self.label(x), tuple(args)))
        return t

    def label(self, x):
        """How a reader sees the word."""
        return x[0] + ("<" + ",".join(map(str, x[2])) + ">" if x[2] else "")


# -- the second translation ----------------------------------------------------------------------

class Raw:
    """A contract in one solver, node by node and by the book. Every load, carried value and value from outside is unknown, a
    constant table included, and nothing is rewritten on the way. A value is a pair: what the solver has for it, and its width."""
    DIRECT = {"add", "sub", "mul", "and", "or", "xor", "udiv", "urem", "sdiv", "srem", "shl", "lshr", "ashr"}
    TESTS = {"eq": ("eq", 0, 0), "ne": ("eq", 0, 1), "ult": ("ult", 0, 0), "ugt": ("ult", 1, 0), "uge": ("ult", 0, 1), "ule": ("ult", 1, 1),
             "slt": ("slt", 0, 0), "sgt": ("slt", 1, 0), "sge": ("slt", 0, 1), "sle": ("slt", 1, 1)}  # (test, operands swapped, turned around)

    def __init__(self, contract, kind, words=WORDS):
        self.c, self.nodes, self.to, self.words = contract, contract["body"]["nodes"], kind(), words
        self.syms, self.now, self.frame, self.unsure = {}, {}, None, schema.unsure(contract)

    width = staticmethod(lambda x: x[1])

    def const(self, w, v):
        x = self.to.const(v & mask(w), w)
        return self._keep(x, w, v & mask(w))

    def _keep(self, x, w, v):
        out = Value((x, w))
        out.number = v
        return out

    def sym(self, key, w):
        if key not in self.syms:
            self.syms[key] = Value((self.to.sym("raw " + " ".join(map(str, key)), w), w))
        return self.syms[key]

    def _leaf(self, i, n, phis):
        op, x, w = n["op"], n.get("x"), n["w"]
        if op == "const":
            return self.const(w, int(n["v"]))
        if op == "phi" and phis is not None:
            return phis[x]
        if op == "livein" and self.c["live_ins"][x]["def"] is not None:
            return self.value(self.c["live_ins"][x]["def"])
        return self.sym((op, i if op == "undef" or x is None else x), w)

    def value(self, i, memo=None, phis=None):
        """Node i. `phis`: other numbers for the carried values, with a `memo` of its own."""
        memo, phis = self.now if memo is None else memo, phis or self.frame
        todo, stack = set(), [i]
        while stack:
            j = stack.pop()
            if j not in memo and j not in todo:
                todo.add(j)
                stack += self.nodes[j].get("a", ())
        for j in sorted(todo):
            n = self.nodes[j]
            if "a" in n:
                need(n["op"] in schema.OPS, "floating point")
                if n["op"] == "freeze":  # any value, if there may be none to freeze
                    memo[j] = self.sym(("freeze", j), n["w"]) if j in self.unsure else memo[n["a"][0]]
                    continue
                memo[j] = self.op(n["op"], n["w"], *(memo[k] for k in n["a"]))
            else:
                memo[j] = self._leaf(j, n, phis)
        return memo[i]

    @contextlib.contextmanager
    def where(self, values, cut):
        """Expressions built in here have constants for some carried values, and unknowns for some nodes: {number: value}, {node: name}."""
        old, phis = (self.now, self.frame), [n for n in self.c["body"]["phis"]]
        self.now = {n: self.sym(("cut", self.nodes[n]["w"], name), self.nodes[n]["w"]) for n, name in cut.items()}
        self.frame = [self.const(self.nodes[x["node"]]["w"], values[i]) if i in values else self.sym(("phi", i), self.nodes[x["node"]]["w"]) for i, x in enumerate(phis)]
        try:
            yield
        finally:
            self.now, self.frame = old

    def test(self, op, x, y):
        name, swap, turn = self.TESTS[op]
        x, y = (y, x) if swap else (x, y)
        t = Value((self.to.test(name, x[0], y[0]), 1))
        return self.op("not", 1, t) if turn else t

    def op(self, op, w, *a):
        to, x, n = self.to, a[0], a[0][1]
        y = a[1] if len(a) > 1 else None
        const = lambda v, w=n: self.const(w, v)  # noqa: E731
        if op in self.DIRECT or op == "gep":
            return Value((to.binary("add" if op == "gep" else op, x[0], y[0]), w))
        if op in self.TESTS:
            return self.test(op, x, y)
        if op == "not":
            return Value((to.binary("xor", x[0], const(-1)[0]), w))
        if op == "ite":
            return Value((to.choose(x[0], y[0], a[2][0]), w))
        if op in ("zext", "sext"):
            return Value((getattr(to, op)(x[0], w - n), w))
        if op == "trunc":
            return Value((to.extract(x[0], 0, w), w))
        if op == "bits":  # (number, lowest bit)
            return Value((to.extract(x[0], y, w), w))
        if op in ("umin", "umax", "smin", "smax"):
            return self.op("ite", w, self.test(op[0] + ("lt" if op[1:] == "min" else "gt"), x, y), x, y)
        if op == "abs":
            return self.op("ite", w, self.test("slt", x, const(0)), self.op("sub", w, const(0), x), x)
        if op in ("fshl", "fshr"):
            left = op == "fshl"
            if a[2].number is not None:
                k = a[2].number % w
                k = k if left else (w - k) % w
                if not k:
                    return x if left else y
                return self.op("or", w, self.op("shl", w, x, self.const(w, k)), self.op("lshr", w, y, self.const(w, w - k)))
            k = self.op("urem", w, a[2], self.const(w, w))
            wide = Value((to.binary("concat", x[0], y[0]), 2 * w))
            moved = self.op("shl" if left else "lshr", 2 * w, wide, self.op("zext", 2 * w, k))
            return Value((to.extract(moved[0], w if left else 0, w), w))
        if op == "bswap":
            return join(self, [self.op("bits", 8, x, i) for i in reversed(range(0, n, 8))])
        if op == "bitreverse":
            return join(self, [self.op("bits", 1, x, i) for i in reversed(range(n))])
        if op == "ctpop":
            out = self.const(w, 0)
            for i in range(n):
                out = self.op("add", w, out, widen(self, self.op("bits", 1, x, i), w))
            return out
        if op in ("cttz", "ctlz"):
            out = self.const(w, n)
            for i in range(n) if op == "ctlz" else reversed(range(n)):
                out = self.op("ite", w, self.op("bits", 1, x, i), self.const(w, n - 1 - i if op == "ctlz" else i), out)
            return out
        if op[1:] in ("add_ov", "sub_ov", "mul_ov", "add_sat", "sub_sat", "mul_sat"):  # with room for the exact result
            wide, up = 2 * n + 1, "sext" if op[0] == "s" else "zext"
            r = self.op(op[1:4], wide, self.op(up, wide, x), self.op(up, wide, y))
            low = self.op("trunc", n, r)
            over = self.test("ne", self.op(up, wide, low), r)
            if op.endswith("_ov"):
                return over
            below = self.test("slt", r, self.const(wide, 0))
            top, bottom = (mask(n), 0) if op[0] == "u" else (mask(n) >> 1, 1 << n - 1)
            return self.op("ite", n, over, self.op("ite", n, below, const(bottom), const(top)), low)
        raise Refused(f"the second translation does not know {op}")

    def formula(self, x):
        """`laws.Model.formula`, once more."""
        op, w = x[0], x[1]
        if op == "node":
            return self.value(x[1])
        if op == "turn":
            return self.sym(("iter", 0), 64)
        if op == "const":
            return self.const(w, x[2])
        if op == "bits":
            return self.op("bits", w, self.formula(x[3]), x[2])
        if op in self.words:
            return self.words[op](self, w, [self.formula(y) for y in x[3:]], x[2])
        need(op in schema.OPS, f"the second translation does not know {op}")
        return self.op(op, w, *(self.formula(y) for y in x[2:]))

    def refutes(self, facts):
        """Is there no way for all of these conditions to hold?"""
        some = [self.to.holds(f[0]) for f in facts if f.number != 1]
        if type(self.to) is InBitwuzla:
            return self.to.check(some, RAW_MS) == "unsat"
        return self.to.check(some, CORE_MS) == "unsat" or self.to.check(some, RAW_MS, True) == "unsat"


def below(nodes, n):
    """Node n and all it is computed from."""
    seen, stack = set(), [n]
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack += nodes[i].get("a", ())
    return seen


class Value(tuple):
    """(what a solver has for it, bits). `number`: its value, if that is a constant of the contract."""
    number = None


def promised(raw):
    """What the source promises about the numbers of a turn: the two sides of an `or` that is marked disjoint have no bit in common."""
    out = []
    for n, g in raw.c["body"]["no_poison_facts"]:
        if raw.nodes[n]["op"] == "or" and "disjoint" in raw.nodes[n].get("f", ()):
            x, y = (raw.value(k) for k in raw.nodes[n]["a"])
            out.append(raw.op("or", 1, raw.op("not", 1, raw.value(g)), raw.test("eq", raw.op("and", x[1], x, y), raw.const(x[1], 0))))
    return out


class Second:
    """Both solvers on the nodes themselves. A goal is proved if both refute its opposite."""

    def __init__(self, contract, stats, words=WORDS):
        self.solvers, self.stats = [Raw(contract, kind, words) for kind in (InBitwuzla, InZ3)], stats

    def proves(self, goal, why, facts=lambda raw: ()):
        """goal(raw) and facts(raw) give conditions in the one solver or the other."""
        for raw in self.solvers:
            need(raw.refutes([*facts(raw), raw.op("not", 1, goal(raw))]), f"{why} (not proved from the nodes by {type(raw.to).__name__[2:]})")
        self.stats.queries += 1

    def equal(self, x, y, why, facts=lambda raw: ()):
        self.proves(lambda raw: raw.test("eq", x(raw), y(raw)), why, facts)


# -- programs ------------------------------------------------------------------------------------

BINARY = ("add", "sub", "xor", "mul", "mulhi")
CONSTANT = {"addc": "add", "xorc": "xor", "mulc": "mul"}


def execute(to, regs, steps, w):
    """The registers after the steps. The same for terms and for the second translation."""
    regs = list(regs)
    for s in steps:
        need(len(s) == (4 if s[0] == "psx" else 3) and all(type(v) is int for v in s[1:]), "a step is an operation and two or three numbers")
        op, d, x = s[:3]
        need(0 <= d < len(regs) + (op == "copy"), "no such register")
        r = regs[d] if op != "copy" else None
        if op in BINARY:
            need(0 <= x < len(regs), "no such register")
            regs[d] = to.op(op, w, r, regs[x]) if op != "mulhi" else high(to, w, [r, regs[x]], None)
        elif op in CONSTANT:
            need(0 <= x <= mask(w), "a constant of that width")
            regs[d] = to.op(CONSTANT[op], w, r, to.const(w, x))
        elif op == "rot":
            need(0 < x < w, "rotation")
            regs[d] = to.op("fshl", w, r, r, to.const(w, x))
        elif op in ("shrx", "shlx"):
            need(0 < x < w, "shift")
            regs[d] = to.op("xor", w, r, to.op("lshr" if op == "shrx" else "shl", w, r, to.const(w, x)))
        elif op == "psx":
            need(0 < x < w and 0 < s[3] < w, "shift")
            regs[d] = to.op("xor", w, r, to.op("lshr", w, to.op("lshr", w, r, to.const(w, x)), to.op("lshr", w, r, to.const(w, s[3]))))
        elif op == "copy":
            need(d == len(regs) and 0 <= x < d, "a copy goes to a new register")
            regs.append(regs[x])
        else:
            raise Refused(f"no such step {op}")
    return regs


def undoable(steps, n, out, w):
    """Can the n carried values be told from what becomes of them, whatever words go in? Then a turn loses nothing."""
    tainted, loose = set(range(n)), set(range(n))  # registers with something of the state in them, and those that are carried values still
    for s in steps:
        op, d, x = s[:3]
        if op == "copy" or op in BINARY and x in tainted and d not in loose:
            if x in tainted:
                return False  # a register outside the state depends on it: not followed any further
            continue
        if d in loose:
            fine = op in ("rot", "shrx", "shlx", "addc", "xorc") or op == "mulc" and x & 1 or op in ("add", "sub", "xor") and x != d or op == "psx" and 0 < w - s[3] <= x
            if not fine:
                return False
    return sorted(out) == list(range(n))


def in_text(steps, names):
    """The steps as a person would write them."""
    names, sign = list(names), {"add": "+=", "sub": "-=", "xor": "^=", "mul": "*=", "addc": "+=", "xorc": "^=", "mulc": "*="}
    out = []
    for s in steps:
        op, d, x = s[:3]
        if op == "copy":
            names.append(f"t{len(names)}")
        r = names[d]
        out.append(f"{r} {sign[op]} {names[x] if op in BINARY else laws.number(x)}" if op in sign else f"{r} = high({r} * {names[x]})" if op == "mulhi" else f"{r} = rotl({r}, {x})" if op == "rot" else
                   f"{r} ^= {r} {'>>' if op == 'shrx' else '<<'} {x}" if op in ("shrx", "shlx") else f"{r} ^= ({r} >> {x}) >> ({r} >> {s[3]})" if op == "psx" else f"{r} = {names[x]}")
    return out


# -- checking a MixerLaw -------------------------------------------------------------------------

class Mixing(Worded):
    """What a checker of laws.py needs to judge the law "mix" and `reads`."""

    def __init__(self, contract, claim, sure=True, *more):
        super().__init__(contract, claim, sure, *more)
        self.second, self.whens, self.lanes = Second(contract, self.stats, self.words) if sure else None, [], []

    def here(self, raw):
        """What holds in a turn that goes on, for the second translation."""
        c = self.c
        out = [raw.value(c["body"]["backedge"]), *(raw.op("not", 1, raw.value(x["cond"])) for x in c["exits"]), *map(raw.formula, self.whens)]
        for i, most in self.claim.bounds:
            phi = raw.sym(("phi", i), self.nodes[self.region.phis[i]["node"]]["w"])
            out.append(raw.test("ule", phi, raw.const(phi[1], most)))
        return out + promised(raw)

    def mix(self, p, *ids):
        """The lane `ids` becomes what a program makes of it and of some words."""
        b, w, n = self.b, self.states[ids[0]].w, len(ids)
        need(set(p) <= {"law", "states", "words", "nodes", "steps", "out", "each"} and w >= 8 and all(self.states[i].w == w for i in ids), "words of one width")
        need(1 <= len(p["steps"]) <= min(LANE, STEPS * n), "a lane takes at least one step, and not many")
        own, texts, words = {self.states[i].id for i in ids}, [], []
        for j, x in enumerate(p["words"]):
            t, name = self.formula(x), f"word {ids[0]}.{j}"
            need(t.w == w, "a word is as wide as the lane")
            need(not own & self.reach([t]), "a word depends on the lane it goes into")
            self.say(name, t, self.on)
            need(self.outputs[name]["cost"] <= LIMIT, f"{name} is not short")
            texts.append(self.outputs[name]["text"])
            words.append(t)
        used = {s[2] for s in p["steps"] if s[0] in (*BINARY, "copy")} | {s[1] for s in p["steps"] if s[0] != "copy"} | set(p["out"])
        need(set(range(n, n + len(words))) <= used, "a word that nobody needs")
        regs = execute(Terms(b), [*(self.states[i] for i in ids), *words], p["steps"], w)
        need(len(p["out"]) == n and all(type(r) is int and 0 <= r < len(regs) for r in p["out"]), "one register per carried value")
        nodes = p.get("nodes") or [x[1] if x[0] == "node" else None for x in p["words"]]
        need(len(nodes) == len(words) and all(m is None or type(m) is int and 0 <= m < len(self.nodes) and self.nodes[m]["w"] == w for m in nodes), "a node for each word, or none")
        met = set().union(*(self.same(p, ids, words, nodes, fix, facts) for fix, facts in self.one_by_one(p.get("each"))))
        need(not p.get("nodes") or {m for m in nodes if m is not None} <= met, "a node that is never the word it is given for")
        loads = sorted({self.loads[s][0] for t in words for s in b.symbols(t) if s in self.loads})
        feeds = sorted(j for j, s in self.states.items() if j not in ids and any(s.id in b.symbols(t) for t in words))
        self.lanes.append({"states": list(ids), "loads": loads, "program": (w, tuple(map(tuple, p["steps"])), tuple(p["out"]), len(words))})
        return "mixer", {"bits": w, "program": in_text(p["steps"], [*(f"s{i}" for i in ids), *(f"w{j}" for j in range(len(words)))]), "words": texts, "becomes": list(p["out"]), "steps": len(p["steps"]),
                         "loads": loads, "other_states": feeds, "reversible": undoable(p["steps"], n, p["out"], w)}

    def same(self, p, ids, words, nodes, fix, facts):
        """The program gives what the body gives. First, a word equals a node of the body, which nobody has to multiply for. Then the
        rest is the same for every value that this node could have. Returns the nodes that were such words."""
        b, w = self.b, self.states[ids[0]].w
        hyps, cut = [self.put(h, fix) for h in (*self.hyps, *self.on)], {}
        for j, m in enumerate(nodes):
            if m is not None and m not in cut.values():
                cut |= {j: m} if self.agree(hyps, self.put(self.value(m), fix), self.put(words[j], fix), laws.FORM_MS) else {}
        unknown = {j: b.sym(f"new_word{j}", w) for j in cut}
        regs = execute(Terms(b), [*(self.states[i] for i in ids), *(unknown.get(j, self.put(t, fix)) for j, t in enumerate(words))], p["steps"], w)
        need(len(p["out"]) == len(ids) and all(type(r) is int and 0 <= r < len(regs) for r in p["out"]), "one register per carried value")
        after = self.after({m: unknown[j] for j, m in cut.items()}, ids)
        for i, r in zip(ids, p["out"]):
            t = self.put(after[i], fix) if fix else self.given(after[i], self.on)
            need(self.agree(hyps, t, self.put(regs[r], fix)), f"the program does not give carried value {i}")
        if not self.sure:
            return set(cut.values())
        fixed = {i: v for i, s in self.states.items() for t, v in fix.items() if t is s}

        def side(raw, make, cut=()):
            with raw.where(fixed, {m: j for j, m in dict(cut).items()}):
                return make(raw)
        for j, m in cut.items():
            if p["words"][j] != ["node", m]:
                self.second.equal(lambda raw, m=m: side(raw, lambda raw: raw.value(m)), lambda raw, j=j: side(raw, lambda raw: raw.formula(p["words"][j])), f"word {j}", facts)

        def steps(raw):
            regs = [*(raw.sym(("phi", i), w) for i in ids), *(raw.sym(("cut", w, j), w) if j in cut else side(raw, lambda raw, x=x: raw.formula(x)) for j, x in enumerate(p["words"]))]
            return execute(raw, regs, p["steps"], w)
        for i, r in zip(ids, p["out"]):
            self.second.equal(lambda raw, i=i: side(raw, lambda raw: raw.value(self.c["body"]["phis"][i]["next"]), cut), lambda raw, r=r: steps(raw)[r], f"carried value {i}", facts)
        return set(cut.values())

    def after(self, cut, ids):
        """What becomes of these carried values, with an unknown value for some nodes."""
        lost = set(cut)
        for i, n in enumerate(self.nodes):
            if any(a in lost for a in n.get("a", ())):
                lost.add(i)
        memo = {i: t for i, t in self.step.memo.items() if i not in lost} | cut
        return {i: self.region.value(self.region.phis[i]["next"], memo, self.region.frame) for i in ids}

    def agree(self, hyps, x, y, guess=None):
        goal = self.b.eq(x, y)
        return prove(self.b, hyps, goal, self.stats, guess=guess) if self.sure else not falsified(self.b, hyps, goal)

    def one_by_one(self, each):
        """[(values for symbols, the same as facts for the second translation)]. With `each` = [carried value, n], it is below n
        in a turn that goes on, and every value of it is a question of its own."""
        if each is None:
            return [({}, self.here)]
        i, n = each
        need(i in self.states and type(n) is int and 1 <= n <= EACH, "one of a few values")
        s = self.states[i]
        need(self.holds(self.b.ult(s, self.b.const(s.w, n)), self.on), f"carried value {i} has more values")
        phi = lambda raw: raw.sym(("phi", i), s.w)  # noqa: E731
        if self.sure:
            self.second.proves(lambda raw: raw.test("ult", phi(raw), raw.const(s.w, n)), f"range of carried value {i}", self.here)
        never = lambda v: self.sure and prove(self.b, [self.put(h, {s: v}) for h in (*self.hyps, *self.on)], self.b.const(1, 0), self.stats, guess=laws.FORM_MS)  # noqa: E731
        return [({s: v}, lambda raw, v=v: [*self.here(raw), raw.test("eq", phi(raw), raw.const(s.w, v))]) for v in range(n) if not never(v)]

    def footprint(self, reads):
        """Where the data of a turn lies, and by how much that moves until the next one."""
        b, c = self.b, self.c
        need(set(reads) == {"from", "stride", "at"} and reads["at"] and len({e for e, _ in reads["at"]}) == len(reads["at"]), "one place per load")
        effects = c["effects"]
        need(all(type(e) is int and 0 <= e < len(effects) and effects[e]["kind"] == "load" for e, _ in reads["at"]) and reads["from"] in {e for e, _ in reads["at"]}, "no such load")
        first = effects[reads["from"]]["addr"]
        here, out = self.value(first), []
        for e, at in reads["at"]:
            need(type(at) is int and self.holds(b.eq(self.value(effects[e]["addr"]), b.add(here, b.const(64, at))), self.on), f"load {e} is not {at} bytes from the first")
            if self.sure:
                self.second.equal(lambda raw, e=e: raw.value(effects[e]["addr"]), lambda raw, at=at: raw.op("add", 64, raw.value(first), raw.const(64, at)), f"place of load {e}", self.here)
            always = self.holds(self.value(effects[e]["guard"]), self.on)
            out.append((at, effects[e]["bytes"], e, always))
        listed = {e for e, _ in reads["at"]}
        for i, (e, r) in enumerate(zip(effects, c["footprint"]["ranges"])):
            if i not in listed and r["kind"] != "lut" and (e["kind"] in schema.CALLS or any(not s.write for s in schema.streams(e, r))):
                need(e["kind"] not in schema.CALLS and self.holds(b.inv(self.value(e["guard"])), self.on), f"effect {i} reads as well")
        stride = self.formula(reads["stride"])
        need(stride.w == 64 and not any(self.kind(x) == "fresh" for x in closure([here]) if x.op == "sym"), "an address that depends on what was loaded")
        need(not {"iter", "load", "undef"} & {self.nodes[i]["op"] for i in below(self.nodes, first)}, "an address that is not a formula over carried values")
        moved = b.rebuild(here, {self.k.id: b.add(self.k, b.const(64, 1)), **{s.id: self.next[i] for i, s in self.states.items()}}, {})
        need(self.holds(b.eq(moved, b.add(here, stride)), self.on), "the data moves by another distance")
        if self.sure:
            phis = c["body"]["phis"]
            self.second.equal(lambda raw: raw.value(first, {}, [raw.value(p["next"]) for p in phis]), lambda raw: raw.op("add", 64, raw.value(first), raw.formula(reads["stride"])), "stride", self.here)
        out.sort()
        ends = [at + n for at, n, _, _ in out]
        fixed = signed(stride.val, 64) if stride.op == "const" else None
        apart = all(e <= at for e, (at, *_) in zip(ends, out[1:]))
        return {"stride": fixed if fixed is not None else self.text(stride), "loads": [{"effect": e, "offset": at, "bytes": n, "always": always} for at, n, e, always in out], "bytes_per_turn": sum(n for _, n, *_ in out),
                "disjoint": apart, "dense": apart and fixed is not None and abs(fixed) == ends[-1] - out[0][0] == sum(n for _, n, *_ in out)}

    def together(self):
        """What the lanes have in common, for whoever wants to put them side by side in one register."""
        programs, shared = collections.Counter(x["program"] for x in self.lanes), collections.Counter(e for x in self.lanes for e in x["loads"])
        return {"lanes": len(self.lanes), "programs": len(programs), "values_per_lane": sorted({len(x["states"]) for x in self.lanes}), "no_shared_loads": max(shared.values(), default=1) == 1}


class Lanes(Mixing, laws.Turn):
    """Checks a MixerLaw without cases."""
    LAWS = (*laws.Turn.LAWS, "mix")

    def check(self):
        out = super().check()
        need(self.lanes, "nothing is mixed")
        need(out["tier"] == "identified", "the rest of the turn is not short")
        rest = {"reads": self.footprint(self.claim.reads)} if self.claim.reads else {}
        return {**out, "tier": "mixer", "property": "mixer", **self.together(), **rest}


class LaneCases(Mixing, cases.Cases):
    """Checks a MixerLaw with cases."""

    def check(self):
        out = super().check()
        need(any(x["lanes"] for x in out["branches"]), "nothing is mixed")
        return {**out, "tier": "mixer", "property": "mixer by cases"}

    def case(self, i, facts, claim):
        need(set(claim) <= {"when", "laws", "forms", "reads"}, "a case")
        self.mixes = [p for p in claim.get("laws", ()) if p["law"] == "mix"]
        self.whens, self.lanes, self.mixed = claim["when"], [], set()
        out = super().case(i, facts, {**claim, "laws": [p for p in claim.get("laws", ()) if p["law"] != "mix"]})
        return {**out, **self.together(), **({"reads": self.footprint(claim["reads"])} if claim.get("reads") else {})}

    def enter(self, facts):
        goes_on = super().enter(facts)
        need(goes_on or not self.mixes, "nothing is carried on in this case")
        for p in self.mixes:
            ids = tuple(p["states"])
            need(ids and len(set(ids)) == len(ids) and set(ids) <= set(self.next) - self.mixed, "every carried value has one law")
            kind, detail = self.mix(p, *ids)
            self.mixed |= set(ids)
            self.laws.append({"law": "mix", "kind": kind, "states": list(ids), **detail})
        return goes_on

    def move(self, i):
        return "mixer" if i in self.mixed else super().move(i)


def check_mixer(contract, claim, sure=True):
    need(contract["kind"] == "loop" and not any(e["kind"] in schema.CALLS for e in contract["effects"]), "a loop that runs nothing else")
    need(not (claim.cases and (claim.states or claim.forms or claim.reads)), "either cases or one law for all turns")
    t = (LaneCases if claim.cases else Lanes)(contract, claim if not claim.cases else _Cased(claim.cases, bounds=claim.bounds), sure)
    summary = t.check()
    return laws.Proof(True, "proved", summary, tuple(dict.fromkeys(t.requires)), t.stats)


class _Cased(cases.PiecewiseLaw):
    """The cases of a MixerLaw, for `cases.Cases`."""


# -- the gate ------------------------------------------------------------------------------------

CHECKS = {MixerLaw: check_mixer}


def judge(contract, claim, sure=True, checks=CHECKS):
    """A `laws.Proof`, whatever the claim looks like. The contract has to be valid and proved, which is up to the gate."""
    try:
        with laws.deep():
            return checks[type(claim)](contract, claim, sure)
    except TimeoutError:  # the caller's clock, not an answer
        raise
    except Refused as e:
        return laws.Proof(False, str(e))
    except Exception as e:  # whatever goes wrong here, nothing was proved
        return laws.Proof(False, f"malformed claim: {e!r}")


def verify_extra_claim(region, claim):
    """The only way to a proved MixerLaw. `claim` can be a `hacks.Candidate` too."""
    return decide(region, claim, CHECKS)


def decide(region, claim, checks, parts=None):
    """What `hacks.gate` does, for the kinds of claims in `checks`. `parts(region, claim, hack)` proves what the claim says about the
    regions that this one runs, and returns (what is known about them, what that requires, the work it took)."""
    candidate = claim if type(claim) is Candidate else Candidate("extra", claim)
    c, claim, stats, known, needs = region.contract, candidate.claim, [], [], ()
    guarded = c.get("contract_complete") is True and schema.guarded(c)

    def result(proved, reason, requires=(), summary=None):
        requires = tuple(dict.fromkeys((*requires, *([FAST_PATH] if guarded else ()))))
        return ProofResult(proved, reason, region.id, region.digest, candidate, requires, sum(s.queries for s in stats), sum(s.rewritten for s in stats), summary or {})
    if type(claim) not in checks:
        return result(False, "unknown kind of claim")
    try:
        schema.validate(c)
    except (schema.SchemaError, KeyError, TypeError, IndexError, ValueError) as e:
        return result(False, f"the region is not valid: {e!r}")
    if not c["contract_complete"]:
        return result(False, "the region is not complete")
    if schema.has_float(c):
        return result(False, FLOAT)
    try:
        json.dumps(in_words(claim))  # plain data, and nothing that acts like data
        checked = region.check()  # verify.check_self, and what is said about regions that this one runs
    except (KeyError, IndexError, ValueError, TypeError, verify.Unsupported) as e:
        return result(False, f"the region cannot be evaluated: {e!r}")
    stats.append(checked.stats)
    if not checked.ok:
        return result(False, f"the region makes claims that are not proved: {'; '.join(checked.problems[:3])}")
    if parts is not None:
        try:
            known, needs, work = parts(region, claim, candidate.hack)
        except Refused as e:
            return result(False, str(e))
        except (KeyError, IndexError, ValueError, TypeError, AttributeError) as e:
            return result(False, f"malformed claim: {e!r}")
        stats += work
    with verify.one_builder():
        p = judge(c, claim, checks=checks)
    stats.append(p.stats)
    more = {"scope": "fast path" if guarded or FAST_PATH in needs else "whole region", **({"composed_of": known} if known else {})}
    return result(p.ok, p.reason, (*p.requires, *needs), {**p.summary, **more} if p.ok else None)


# -- finding -------------------------------------------------------------------------------------
# Nothing below is trusted.

class NoProgram(Exception):
    """`split`: a condition that decides which way it goes."""

    def __init__(self, why, split=None):
        super().__init__(why)
        self.split = split


class Extract:
    """Reads the program of a lane off the nodes, where some facts hold."""
    SIDES = {"add": ("add", True), "gep": ("add", True), "xor": ("xor", True), "sub": ("sub", False), "mul": ("mul", True)}

    def __init__(self, t, ids, facts, hints):
        self.t, self.nodes, self.ids, self.facts, self.hints = t, t.nodes, list(ids), facts, hints
        self.phis = t.c["body"]["phis"]
        self.w = t.states[ids[0]].w
        self.own = {self.phis[i]["node"]: k for k, i in enumerate(ids)}
        self.known, self.exprs, self.order, self.masked, self.words = {}, {}, [], False, []
        self.dependent = self._dependent()

    def _dependent(self):
        out = set(self.own)
        for i, n in enumerate(self.nodes):
            if any(a in out for a in n.get("a", ())):
                out.add(i)
        return out

    def number(self, n):
        x = self.t.value(n)
        return x.val if x.op == "const" else None

    def decided(self, c):
        x = self.t.given(self.t.value(c), self.facts)
        if x.op != "const" and self.t.sure is False:
            x = self.t.bit_here(x, self.facts)
        return x.val if x.op == "const" else None

    def make(self, op, *a):
        key = (op, *a)
        if key not in self.exprs:
            self.exprs[key] = len(self.order)
            self.order.append(key)
        return self.exprs[key]

    def expr(self, n):
        if n not in self.known:
            self.known[n] = self._expr(n)
        return self.known[n]

    def word(self, n):
        return self.make("word", n)

    def _expr(self, n):
        x = self.nodes[n]
        op, a, w = x["op"], x.get("a", ()), x["w"]
        if n in self.own:
            return self.make("state", self.own[n])
        if op == "freeze":
            return self.expr(a[0])
        if op == "ite":
            way = self.decided(a[0])
            if way is not None:
                return self.expr(a[1] if way else a[2])
            if n in self.dependent:
                for keep, go in ((a[1], a[2]), (a[2], a[1])):  # a step that is left out is a step with a zero word
                    if self.lands(keep) in self.own.values() and self.hints.get("mask"):
                        self.masked = True
                        return self.expr(go)
                raise NoProgram("a choice", a[0])
        if w != self.w:
            if n in self.dependent:
                raise NoProgram(f"{op} of another width")
            raise NoProgram("a narrow number")
        if n not in self.dependent and op in ("load", "arg", "livein", "phi", "oload", "opaque", "zext", "sext", "trunc", "lshr", "and", "or", "bswap", "ite"):
            return self.word(n)
        if n not in self.dependent and self.hints.get("mask") and op in ("xor", "or", "add") and self.choices(n):
            return self.word(n)
        rot = self.rotation(n)
        if rot:
            return self.make("rot", self.expr(rot[0]), rot[1])
        if op == "xor":
            for p, q in (a, a[::-1]):
                s = self.nodes[q]
                if s["op"] in ("lshr", "shl") and s["a"][0] == p and self.number(s["a"][1]) is not None:
                    return self.make("shrx" if s["op"] == "lshr" else "shlx", self.expr(p), self.number(s["a"][1]))
                if s["op"] == "lshr" and all(self.nodes[k]["op"] == "lshr" and self.nodes[k]["a"][0] == p and self.number(self.nodes[k]["a"][1]) for k in s["a"]):
                    return self.make("psx", self.expr(p), *(self.number(self.nodes[k]["a"][1]) for k in s["a"]))
        if op in ("trunc", "lshr"):
            wide = self.product(a[0]) if op == "trunc" else None
            if wide:
                return self.make(wide[0], self.expr(wide[1]), self.expr(wide[2]))
        if op == "shl" and self.number(a[1]) is not None:
            return self.make("mulc", self.expr(a[0]), 1 << self.number(a[1]) & mask(self.w))
        if op == "or" and "disjoint" in x.get("f", ()):
            op = "add"
        if op in self.SIDES:
            name, both = self.SIDES[op]
            for p, q in ((a[0], a[1]), (a[1], a[0]))[:2 if both else 1]:
                v = self.number(q)
                if v is not None:
                    return self.make(("add" if name == "sub" else name) + "c", self.expr(p), v if name != "sub" else -v & mask(self.w))
            return self.make(name, self.expr(a[0]), self.expr(a[1]))
        if n not in self.dependent:
            return self.word(n)
        raise NoProgram(f"no step for {op}")

    def choices(self, n):
        """Is something in node n left to choose, in this case?"""
        return any(self.nodes[k]["op"] == "ite" and self.decided(self.nodes[k]["a"][0]) is None for k in below(self.nodes, n))

    def lands(self, n):
        """The carried value of the lane that node n is, if it is one."""
        while self.nodes[n]["op"] == "ite" and self.decided(self.nodes[n]["a"][0]) is not None:
            n = self.nodes[n]["a"][1 if self.decided(self.nodes[n]["a"][0]) else 2]
        return self.own.get(n)

    def rotation(self, n):
        x, w = self.nodes[n], self.w
        a = x.get("a", ())
        if x["op"] in ("fshl", "fshr") and a[0] == a[1] and self.number(a[2]) is not None:
            k = self.number(a[2]) % w
            return (a[0], k if x["op"] == "fshl" else w - k) if k else None
        if x["op"] in ("or", "add", "xor"):
            for p, q in (a, a[::-1]):
                l, r = self.nodes[p], self.nodes[q]
                if l["op"] == "shl" and r["op"] == "lshr" and l["a"][0] == r["a"][0]:
                    i, j = self.number(l["a"][1]), self.number(r["a"][1])
                    if i and j and i + j == w:
                        return l["a"][0], i
        return None

    def product(self, n):
        """("mul" | "mulhi", factor, factor) for a node of which the low word is taken."""
        x, op = self.nodes[n], "mul"
        if x["op"] == "lshr" and self.number(x["a"][1]) == self.w:
            x, op = self.nodes[x["a"][0]], "mulhi"
        if x["op"] == "mul" and x["w"] == 2 * self.w and all(self.nodes[k]["op"] == "zext" and self.nodes[self.nodes[k]["a"][0]]["w"] == self.w for k in x["a"]):
            return (op, *(self.nodes[k]["a"][0] for k in x["a"]))
        return None

    def program(self):
        """The law, with registers assigned so that as little as possible is copied."""
        ends = [self.expr(self.phis[i]["next"]) for i in self.ids]
        kinds, live, stack = self.order, set(), list(ends)
        inputs = {"state": 0, "word": 0, "mul": 2, "mulhi": 2, "add": 2, "sub": 2, "xor": 2}
        below = lambda e: kinds[e][1:1 + inputs.get(kinds[e][0], 1)]  # noqa: E731
        while stack:
            e = stack.pop()
            if e not in live:
                live.add(e)
                stack += below(e)
        uses = collections.Counter(x for e in live for x in below(e)) + collections.Counter(ends)
        words = [e for e in sorted(live) if kinds[e][0] == "word"]
        reg = {e: kinds[e][1] for e in live if kinds[e][0] == "state"}
        reg |= {e: len(self.ids) + j for j, e in enumerate(words)}
        state = {e: kinds[e][0] == "state" for e in live}
        steps, count = [], len(self.ids) + len(words)
        for e in sorted(live):
            op, *a = kinds[e]
            if op in ("state", "word"):
                continue
            args = below(e)
            state[e] = any(state[x] for x in args)
            free = [x for x in args if uses[x] == args.count(x) == 1]
            free = [x for x in free if op in ("add", "xor", "mul", "mulhi") or x == args[0]]
            for x in args:
                uses[x] -= 1
            d = max(free, key=lambda x: (state[x], x == args[0]), default=None)
            if d is None:
                d = args[0]
                steps.append(["copy", count, reg[d]])
                r, count = count, count + 1
            else:
                r = reg[d]
            if len(args) == 2:
                other = args[1] if d == args[0] else args[0]
                steps.append([op, r, reg[other]])
            else:
                steps.append([op, r, *a[1:]])
            reg[e] = r
        self.words = [kinds[e][1] for e in words]
        return {"law": "mix", "states": self.ids, "words": [["node", n] for n in self.words], "steps": steps, "out": [reg[e] for e in ends]}


class Looking(algebra.Phrases, Mixing):
    """A checker that goes by samples, looks for shorter formulas, and is asked by `Extract`."""

    def bit_here(self, x, facts):
        """What a condition always is on the samples where these facts hold, if there are enough of them."""
        rows = self.b.where([*self.hyps, *facts])
        if rows.bit_count() < 8:
            return x
        yes = rows & self.b.truth(x)
        return self.b.const(1, 0) if not yes else self.b.const(1, 1) if yes == rows else x


class LookingLanes(Looking, laws.Turn):
    LAWS = Lanes.LAWS
    check_all = Lanes.check


class LookingCases(Looking, LaneCases):
    pass


def lane_groups(graph, hard):
    """The carried values without a law, those that have a say in each other together."""
    groups = []
    for i in sorted(hard):
        near = [g for g in groups if any(j in graph[i] or i in graph[j] for j in g)]
        groups = [g for g in groups if g not in near] + [sorted({i, *itertools.chain(*near)})]
    return groups


def find_mixer(contract):
    """MixerLaws that no sample contradicts, the simplest one first."""
    finder = algebra.Finder(contract)
    graph = {i: finder.s.needs(i) for i in finder.s.carried}
    tried, states, hard = algebra.Partial(contract, Law()), [], set()
    parts = algebra.components(graph)
    for part in parts:
        before = len(states)
        if not finder._law_for(part, graph, tried, states):
            hard |= set(part)
            tried.done |= set(part)
        else:
            states[before:] = [{**p, "at": max(parts.index(part), 0)} for p in states[before:]]
    if not hard or any(contract["body"]["nodes"][contract["body"]["phis"][i]["node"]]["w"] < 8 for i in hard):
        return
    bounds = tuple(sorted(finder.bounds.items()))
    t = LookingLanes(contract, MixerLaw(bounds=bounds), False)
    t.look()
    groups = lane_groups(graph, hard)
    place = {i: k for k, part in enumerate(parts) for i in part}
    try:
        mixes = [{**lane(t, ids, t.on, {}), "at": max(place[i] for i in ids)} for ids in groups]
        out = [{k: v for k, v in p.items() if k != "at"} for p in sorted([*states, *mixes], key=lambda p: p["at"])]
        yield finish(contract, MixerLaw(tuple(out), (), bounds, (), reads_of(t, mixes, t.on)))
    except NoProgram as e:
        if e.split is not None:
            yield from by_cases(contract, bounds, groups, e.split)


def finish(contract, claim):
    """The claim with the shorter formulas it needs."""
    t = LookingLanes(contract, claim, False)
    t.look()
    t.check()
    return dataclasses.replace(claim, forms=tuple(sorted(t.found.items())))


def lane(t, ids, facts, hints):
    x = Extract(t, ids, facts, hints)
    p = x.program()
    if x.masked:
        p = with_partial_words(t, x, p, facts)
    return p


def reads_of(t, mixes, facts):
    """Where the loads of this turn lie, if they are all a fixed distance apart."""
    b, c, out = t.b, t.c, []
    for i, (e, r) in enumerate(zip(c["effects"], c["footprint"]["ranges"])):
        if r["kind"] == "lut" or e["kind"] == "store" or e["kind"] == "bulk_fill":
            continue
        guard = t.bit_here(t.given(t.value(e["guard"]), facts), facts)
        if guard.op == "const" and not guard.val:
            continue
        if e["kind"] != "load":
            return {}
        out.append(i)
    if not out:
        return {}
    at = {i: b.sub(t.value(c["effects"][i]["addr"]), t.value(c["effects"][out[0]]["addr"])) for i in out}
    if any(x.op != "const" for x in at.values()):
        return {}
    first = min(out, key=lambda i: signed(at[i].val, 64))
    here = t.value(c["effects"][first]["addr"])
    if any(t.kind(x) == "fresh" for x in closure([here]) if x.op == "sym"):
        return {}
    moved = b.rebuild(here, {t.k.id: b.add(t.k, b.const(64, 1)), **{s.id: t.next[i] for i, s in t.states.items()}}, {})
    stride = t.given(b.sub(moved, here), facts)
    if stride.op != "const":
        rows = [v for j, v in enumerate(b.column(stride)) if b.where([*t.hyps, *facts]) >> j & 1]
        if len(rows) >= 8 and len(set(rows)) == 1:
            stride = b.const(64, rows[0])
    formula = ["const", 64, stride.val] if stride.op == "const" else ["node", t.node_of[stride.id]] if stride.id in t.node_of else None
    if formula is None:
        formula = next((["node", n] for i, n in t.node_of.items() if t.nodes[n]["w"] == 64 and same_here(t, t.value(n), stride, facts)), None)
    return {"from": first, "stride": formula, "at": [[i, signed(at[i].val, 64) - signed(at[first].val, 64)] for i in out]} if formula else {}


def same_here(t, x, y, facts, fewest=8):
    rows = t.b.where([*t.hyps, *facts])
    return rows.bit_count() >= fewest and all(p == q for j, (p, q) in enumerate(zip(t.b.column(x), t.b.column(y))) if rows >> j & 1)


# -- a last block that is not full -------------------------------------------------------------------

def stock(t, facts, i, values, want=6):
    """More samples on which these facts hold, with every one of a few values for carried value i."""
    b, rng, name = t.b, random.Random(11), t.states[i].val
    some = [dict(row) for row in b.samples.rows]
    for v in values:
        rows = [{**{k: x for k, x in rng.choice(some).items()}, "*": 10 ** 6 + 1000 * v + j, name: v} for j in range(8 * want)]
        good = Inputs(rows).where([*t.hyps, *facts])
        b.samples.rows += [row for j, row in enumerate(rows) if good >> j & 1][:want]


def with_partial_words(t, x, p, facts):
    """Words of which only the first few bytes were there: each becomes the first `count` of its bytes."""
    words, c = [], t.c
    each = None
    for n in x.words:
        loads = sorted({y for y in (t.nodes[k]["x"] for k in below(t.nodes, n) if t.nodes[k]["op"] == "load") if c["effects"][y]["bytes"] == 1})
        at = {e: t.b.sub(t.value(c["effects"][e]["addr"]), t.value(c["effects"][loads[0]]["addr"])) for e in loads}
        if len(loads) < 2 or any(v.op != "const" for v in at.values()):
            raise NoProgram("a word that is not made of bytes")
        loads.sort(key=lambda e: signed(at[e].val, 64))
        data = [["node", c["effects"][e]["value"]] for e in loads]
        base = _distance(t, c["effects"][loads[0]]["addr"])
        for i, s in t.states.items() if base is not None else ():
            count = ["node", x.phis[i]["node"]]
            formula = ["partial", x.w, [], *data, ["usub_sat", s.w, count, ["const", s.w, base]] if base else count]
            if s.w >= 8 and i not in x.ids and t.holds(t.b.eq(t.value(n), t.formula(formula)), [*facts, t.b.ult(t.b.const(s.w, base), s)]):  # else it is not looked at
                words.append(formula)
                each = [i, max(base + len(data), each[1] if each else 0)]
                break
        else:
            raise NoProgram("nobody counts the bytes")
    top = each[1] + 1
    limit = next((n for n in range(1, EACH + 1) if n >= top and _below(t, each[0], n, facts)), None)
    if limit is None:
        raise NoProgram("a word that has more bytes than that")
    return {**p, "words": words, "nodes": x.words, "each": [each[0], limit]}


def _below(t, i, n, facts):
    s = t.states[i]
    return verify.prove(t.b, [*t.hyps, *facts], t.b.ult(s, t.b.const(s.w, n)), Stats(), guess=500)


def _distance(t, n):
    """How far an address is from the carried value that points to the data."""
    c, atoms = t.b._parts(t.value(n))
    states = [x for x in atoms if x.op == "sym" and x.id in {s.id for s in t.states.values()}]
    return c if len(atoms) == 1 and len(states) == 1 and c < 256 else None


def by_cases(contract, bounds, groups, split, most=4):
    """Split on the conditions that choose between programs, until each case has one."""
    t = LookingCases(contract, _Cased((), bounds=bounds), False)
    t.look()
    t.done, t.plain, t.decided = set(t.states), (t.leave, t.next), {}
    t.introduce(())
    todo, done, tries = [[["node", split]], [["not", 1, ["node", split]]]], [], 0
    while todo:
        tries += 1
        if len(todo) + len(done) > most or tries > 3 * most:
            return
        when = todo.pop(0)
        facts = [t.formula(x) for x in when]
        if not verify.satisfiable(t.b, [*t.hyps, *facts]):
            continue
        for i, s in t.states.items():
            if s.w >= 32 and not any(i in g for g in groups) and any(s.id in t.b.symbols(f) for f in facts):
                stock(t, facts, i, range(0, 34))
        try:
            goes_on = cases.Cases.enter(t, facts)
        except Refused:
            return
        if not goes_on:
            done.append({"when": when})
            continue
        try:
            try:
                mixes = [lane(t, ids, t.on, {}) for ids in groups]
            except NoProgram as e:
                try:
                    mixes = [lane(t, ids, t.on, {"mask": True}) for ids in groups]
                except NoProgram:
                    raise e from None
        except NoProgram as e:
            if e.split is None:
                return
            todo += [[*when, ["node", e.split]], [*when, ["not", 1, ["node", e.split]]]]
            continue
        done.append({"when": when, "laws": mixes, "reads": reads_of(t, mixes, t.on)})
    done = [{**x, "when": [plainer(t, y) for y in x["when"]]} for x in done]
    for i, x in enumerate(done):
        t.found, t.start = {}, time.monotonic()
        t.case(i, [t.formula(y) for y in x["when"]], x)
        done[i] = {**x, "forms": sorted(t.found.items())}
    if len(done) >= 2:
        yield MixerLaw(bounds=bounds, cases=tuple(done))


def plainer(t, x):
    """A carried value compared with a constant of the loop, if that says the same in all turns that go on."""
    b = t.b
    truth, rows = b.truth(t.formula(x)), b.where([*t.hyps, *(b.inv(leave) for leave, _ in t.plain[0].values()), t.back])
    numbers = {int(n["v"]) + d for n in t.nodes if n["op"] == "const" for d in (0, 1)}
    for i, s in t.states.items():
        column = [(v, truth >> j & 1) for j, v in enumerate(b.column(s)) if rows >> j & 1]
        yes, no = [v for v, y in column if y], [v for v, y in column if not y]
        for low, high in ((yes, no), (no, yes)):
            if low and high and max(low) < min(high):
                c = min((c for c in numbers if max(low) < c <= min(high)), default=None)
                if c is not None:
                    return ["ult" if low is yes else "uge", 1, ["node", t.c["body"]["phis"][i]["node"]], ["const", s.w, c]]
    return x


class MixerHack(RegionHack):
    """Loops whose carried values are stirred together with loaded data."""
    name = "mixers"
    one = whole = True
    MOST = 4000  # nodes

    def accepts(self, region):
        c = region.contract
        if not region.is_loop or not region.usable or region.has_float or len(c["body"]["nodes"]) > self.MOST or any(e["kind"] in schema.CALLS for e in c["effects"]):
            return False
        return any(not p["affine"] for p in c["body"]["phis"]) and bool({n["op"] for n in c["body"]["nodes"]} & {"mul", "xor", "fshl", "fshr", "lshr", "shl"})

    def propose(self, region):
        return next(iter(self.propose_all(region)), None)

    def propose_all(self, region):
        try:
            with laws.deep():
                for claim in find_mixer(region.contract):
                    yield Candidate(self.name, claim)
        except (Refused, NoProgram, Unsupported, KeyError, ValueError, RecursionError):
            return


PLUGINS = (MixerHack(),)
