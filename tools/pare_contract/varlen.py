"""Loops that take a different amount of data in every turn: decoders, matchers, readers of records with fields.

Such a loop looks at some bytes to learn how many belong together, puts them together, and moves on by that many. After inlining
and unrolling, one turn is a long chain of the same few steps, and every output repeats the chain. Said byte by byte it is far
too long for `cases.PiecewiseLaw`. With one word for "how many" and one for "put together" it is short.

  VarlenLaw  Everything one turn of a loop does, as in a PiecewiseLaw: 1 to 12 cases that are proved to cover all turns and not to
             overlap, and in each a short formula for every carried value, store, exit and result. The limits are the same, LIMIT
             kinds of operations per formula and TOTAL per case. What is new:
               * One case is enough, if everything is short without telling turns apart.
               * `readings` gives a shorter formula for a node of the contract. Once it is proved, everything that contains the
                 node is read that way. Names can have a shorter formula of their own (`forms`), as outputs can.
               * Formulas may use the words below. Each counts as one operation, and so "explained by a VarlenLaw" is a weaker
                 word than "explained by a PiecewiseLaw".
               * `codes` says which loads are the units of one code, when each is read, and what moves by their number.
               * `parts` has a claim for each region that the loop runs, as in a CompositionalLaw.

  run<m, v>(x0, x1, ...)        how many of these, from the first on, have x & m == v
  class<t1, t2, ...>(x)         how many of these rising limits are at most x
  among<a-b, c-d, ...>(x)       is x in one of these ranges
  item(c, x0, x1, ...)          number c of these, or the last one if there are not that many
  decode<layouts>(c, x0, ...)   layout number c says which bits of which x go where: a list of (which x, mask, how far left)
  partial, mulhi, fold          as in mixers.py

How it is proved: as in mixers.py. Everything goes through `verify.prove`, where Bitwuzla and Z3 both have to agree. Whatever rests on
a formula that the claim gives, and all that `codes` says, is proved a second time on the nodes of the contract, by both solvers and
without the term rewriter. A formula that turns out not to be needed makes the claim fail, so nothing in a proved claim is idle.

A guarded region is the fast path of a loop. A claim about it says so in `requires` and in its `scope`, and so does a claim about a loop
that runs such a region. `verify_extra_claim` is the gate. The class that ends in "Hack" and everything below the line "finding" are
not trusted.
"""
import collections
import contextlib
import dataclasses
import functools
import itertools
import time
from dataclasses import dataclass

from . import branches, cases, hacks, laws, mixers, schema, verify
from .cases import MOST
from .hacks import FAST_PATH, WHOLE, Candidate, RegionHack
from .laws import LIMIT, Refused, need
from .mixers import Second, Worded, join, promised, widen
from .solvers import Unsupported
from .terms import Inputs, mask
from .verify import closure, falsified

UNITS = 16  # of one code
MORE = 20  # seconds for a claim, on top of what a Law has: there are two proofs


@dataclass(frozen=True)
class VarlenLaw:
    cases: tuple  # one dict each: `when` formulas that all hold, optional `laws` and `forms`
    names: tuple = ()  # formulas for values that are given a name first
    forms: tuple = ()  # ("v0", shorter formula for that name)
    readings: tuple = ()  # (node, shorter formula for it). Each may use the ones before.
    bounds: tuple = ()
    codes: tuple = ()  # {"loads", "more": [mask, value] or "starts": [limits], "cursor"?: carried value}
    parts: tuple = ()  # (number of the effect, claim about the region it runs)


# -- words ---------------------------------------------------------------------------------------

def run(to, w, args, constants):
    """How many operands in a row have these bits."""
    m, v = constants
    need(0 < len(args) <= min(UNITS, mask(w)) and len({to.width(x) for x in args}) == 1 and 0 <= v <= mask(to.width(args[0])) and 0 < m <= mask(to.width(args[0])) and not v & ~m, "run: a mask and what is left under it")
    n = to.width(args[0])
    out = to.const(w, len(args))
    for i, x in reversed(list(enumerate(args))):
        out = to.op("ite", w, to.op("eq", 1, to.op("and", n, x, to.const(n, m)), to.const(n, v)), out, to.const(w, i))
    return out


def classed(to, w, args, limits):
    """How many of the limits are at most x."""
    x, = args
    n = to.width(x)
    need(0 < len(limits) <= UNITS and list(limits) == sorted(set(limits)) and 0 < limits[0] and limits[-1] <= mask(n) and len(limits) <= mask(w), "class: rising limits")
    out = to.const(w, len(limits))
    for i, t in reversed(list(enumerate(limits))):
        out = to.op("ite", w, to.op("ult", 1, x, to.const(n, t)), to.const(w, i), out)
    return out


def among(to, w, args, ranges):
    """Is x in one of these ranges?"""
    x, = args
    n, last = to.width(x), -1
    need(w == 1 and 0 < len(ranges) <= UNITS, "among: a few ranges")
    out = to.const(1, 0)
    for a, z in ranges:
        need(last < a <= z <= mask(n), "among: rising ranges")
        last = z + 1  # two ranges side by side are one
        out = to.op("or", 1, out, to.op("ule", 1, to.op("sub", n, x, to.const(n, a)), to.const(n, z - a)))
    return out


def item(to, w, args, constants):
    c, *xs = args
    need(not constants and 2 <= len(xs) <= UNITS + 1 and all(to.width(x) == w for x in xs) and len(xs) - 1 <= mask(to.width(c)), "item: a number and what to choose from")
    out = xs[-1]
    for i, x in reversed(list(enumerate(xs[:-1]))):
        out = to.op("ite", w, to.op("eq", 1, c, to.const(to.width(c), i)), x, out)
    return out


def decode(to, w, args, layouts):
    c, *xs = args
    need(1 <= len(layouts) <= UNITS + 1 and xs and len(layouts) - 1 <= mask(to.width(c)), "decode: a layout for each class")
    out = None
    for i, fields in reversed(list(enumerate(layouts))):
        here = to.const(w, 0)
        for j, m, up in fields:
            need(0 <= j < len(xs) and 0 < m <= mask(to.width(xs[j])) and 0 <= up < w and to.width(xs[j]) <= w, "decode: a field")
            n = to.width(xs[j])
            here = to.op("or", w, here, to.op("shl", w, widen(to, to.op("and", n, xs[j], to.const(n, m)), w), to.const(w, up)))
        out = here if out is None else to.op("ite", w, to.op("eq", 1, c, to.const(to.width(c), i)), here, out)
    return out


WORDS = {**mixers.WORDS, "run": run, "class": classed, "among": among, "item": item, "decode": decode}


def layout_text(layouts):
    """Layouts as a person would say them, if there is a rule to them."""
    first = {(j, m, up) for fields in layouts for j, m, up in fields if j == 0}
    bits = {m.bit_length() for fields in layouts for _, m, _ in fields if m & m + 1 == 0}
    if len(layouts) > 1 and all([j for j, *_ in fields] == list(range(k + 1)) for k, fields in enumerate(layouts)):
        for p in sorted(bits):
            if len(first) == 1 and all(m == mask(p) and up == p * j for fields in layouts for j, m, up in fields):
                return f"{p} bits each, lowest first"
            if all((m == mask(p) or j == 0) and up == p * (len(fields) - 1 - j) for fields in layouts for j, m, up in fields):
                return f"{p} bits each, highest first, of the first one {'/'.join(hex(fields[0][1]) for fields in layouts)}"
    return "; ".join(" ".join(f"x{j}&{m:#x}<<{up}" for j, m, up in fields) or "0" for fields in layouts)


# -- checking ------------------------------------------------------------------------------------

class Raw(mixers.Raw):
    """The second translation, with the other operators that a formula can have."""

    def formula(self, x):
        op, w = x[0], x[1]
        if op == "next":
            return self.value(self.c["body"]["phis"][x[1]]["next"])
        if op == "concat":  # highest first
            return join(self, [self.formula(y) for y in reversed(x[2:])])
        if op == "matrix":
            y, out = self.formula(x[3]), self.const(w, 0)
            for i, column in enumerate(x[2]):
                out = self.op("xor", w, out, self.op("ite", w, self.op("bits", 1, y, i), self.const(w, column), self.const(w, 0)))
            return out
        if op == "table":
            y, layer = self.formula(x[3]), [self.const(w, v) for v in x[2]]
            for i in range(y[1]):  # halves the table with each bit
                layer = [u if u.number is not None and u.number == v.number else self.op("ite", w, self.op("bits", 1, y, i), v, u) for u, v in zip(layer[::2], layer[1::2])]
            return layer[0]
        return super().formula(x)


def nodes_in(x):
    """The nodes of the contract that a formula is about."""
    return {x[1]} if x[0] == "node" else set().union(*(nodes_in(y) for y in x[1:] if isinstance(y, (list, tuple)) and y and isinstance(y[0], str)))


class Both(Second):
    def __init__(self, contract, stats, words):
        self.solvers, self.stats = [Raw(contract, kind, words) for kind in (mixers.InBitwuzla, mixers.InZ3)], stats


class Coded(Worded):
    """For a checker of cases.py: the words of this file, and nodes that are read in another way."""
    words, second = WORDS, None

    def label(self, x):
        if x[0] == "among":
            return "among<" + " ".join(f"{a:#x}" if a == z else f"{a:#x}-{z:#x}" for a, z in x[2]) + ">"
        return f"decode<{layout_text(x[2])}>" if x[0] == "decode" else super().label(x)

    def read_as(self, n, x):
        """Node n is what this formula says, in every turn."""
        need(type(n) is int and 0 <= n < len(self.nodes) and n not in self.reread, "a node, and one reading of it")
        t = self.value(n)
        before = len(self.size([t]))
        u = self.formula(x)
        need(t.args and u.args and t.w == u.w, "a reading is a formula of the same width")
        op, a = self.operands(u)
        if x[0] in schema.OPS and x[0] not in ("zext", "sext", "trunc", "freeze", "not"):  # as it is written, and not what the rewriter makes of it
            op, a = x[0], tuple(self.formula(y) for y in x[2:])
        need(op is not None, "a reading starts with an operator")
        seen, stack = set(), list(a)
        while stack:
            y = stack.pop()
            need(y is not t, "a reading that goes in a circle")
            if y.id not in seen:
                seen.add(y.id)
                stack += self.operands(y)[1]
        old, self.whole[t.id] = self.whole.get(t.id), (op, a)
        try:
            need(len(self.size([t])) < before, f"node {n}: a reading that does not make it shorter")
            need(self.holds(self.b.eq(t, u), (), laws.FORM_MS), f"node {n} is something else")
            if self.sure:
                self.twice(lambda raw: raw.value(n), x, f"node {n}", self.always_so, set(self.reread))
        except Refused:
            self.whole.pop(t.id)
            self.whole |= {t.id: old} if old else {}
            raise
        self.reread[n] = t

    def twice(self, what, x, name, facts, known):
        """The second proof: what(raw) is what the formula x says. First with unknowns in the place of some nodes: what holds for any
        value holds for theirs, and it is mostly enough and far easier. These are the nodes that have a name already, or else the
        products below the nodes that x is about."""
        low = set().union(*(mixers.below(self.nodes, n) for n in nodes_in(x)))
        products = {n for n in low if self.nodes[n]["op"] == "mul"}
        for cut in dict.fromkeys(map(frozenset, (known, products, ()))):
            def apart(raw, make, cut=cut):
                with raw.where({}, {n: f"node {n}" for n in cut}):
                    return make(raw)
            try:
                return self.second.equal(lambda raw: apart(raw, what), lambda raw: apart(raw, lambda raw: raw.formula(x)), name, lambda raw: apart(raw, facts))
            except Refused:
                if not cut:
                    raise

    def say(self, name, t, extra=()):
        u = super().say(name, t, extra)
        self.note([u] if " " in name else self.operands(u)[1])  # that a name is there does not mean that it is used
        return u

    def note(self, ts):
        """Which readings and names a reader comes across in these terms."""
        stack = list(ts)
        while stack:
            x = stack.pop()
            if x.id not in self.met:
                self.met.add(x.id)
                stack += self.operands(x)[1]

    def settle(self, ts, facts, whole):
        """That a byte is a digit or a letter from a to f decides `it is a digit, or it is not and it is a letter from a to f`. Each half
        stays open, so the condition is asked as a whole."""
        ts = super().settle(ts, facts, whole)
        if not hasattr(self, "plain") or not self.sets:
            return ts
        facts = [f for f in facts if f.op != "const"]
        about = set().union(*map(self.b.symbols, facts)) & self.sets
        while about:
            known = {}
            for c in closure(ts):
                if c.w == 1 and c.op in ("and", "or", "xor", "ite") and c.id not in whole and 1 <= len(self.b.symbols(c)) <= 2 and self.b.symbols(c) <= about:
                    way = self.way(c, facts)
                    if way is not None:
                        known[c.id] = self.b.const(1, way)
            if not known:
                break
            before, memo = ts, {i: t for i, t in whole.items() if i not in known}
            ts = super().settle([self.b.rebuild(t, known, memo) for t in ts], facts, whole)
            if all(t is u for t, u in zip(before, ts)):
                break
        return ts

    def formula(self, x):
        t = super().formula(x)
        if x[0] == "among":
            self.sets |= {i for i in self.b.symbols(t) if len(self.b.symbols(t)) == 1}
        return t

    def introduce(self, formulas):
        out = super().introduce(formulas)
        self.intact |= {t.id: t for t in self.reread.values() if t.id not in self.intact}  # facts of a case leave these as they are
        return out


class Reading(Coded, cases.Cases):
    """Checks a VarlenLaw. Anything that is not proved raises Refused."""

    def __init__(self, contract, claim, sure=True, parts=()):
        super().__init__(contract, claim, sure, False, parts)
        self.start += MORE
        self.second, self.whens, self.used, self.reread, self.met, self.sets = Both(contract, self.stats, self.words) if sure else None, [], set(), {}, set(), set()

    def check(self):
        b, claim = self.b, self.claim
        need(1 <= len(claim.cases) <= MOST and all(set(c) <= {"when", "laws", "forms"} for c in claim.cases), f"1 to {MOST} cases")
        need(all(len({n for n, _ in some}) == len(some) for some in (claim.forms, *(c.get("forms", ()) for c in claim.cases))), "one formula for each output")
        self._bounds()
        self.done = set(self.states)
        for n, x in claim.readings:
            self.read_as(n, x)
        named = self.introduce(claim.names)
        need(self.used == set(self.forms), "a formula for a name that is not needed")
        codes = [self.code(p) for p in claim.codes]
        self.plain, self.decided = (self.leave, self.next), {}
        whens = [[self.formula(x) for x in c["when"]] for c in claim.cases]
        need(all(t.w == 1 for w in whens for t in w), "a condition has one bit")
        each = [b.all(w) for w in whens]
        need(self.holds(b.any(each)), "the cases leave something out")
        for i, x in enumerate(each):
            for j, y in enumerate(each[:i]):
                need(self.holds(b.inv(b.and_(x, y))), f"cases {j} and {i} overlap")
        self.said = dict(self.known_as)
        self.note(t for w in whens for t in w)
        out = [self.case(i, w or [b.const(1, 1)], c) for i, (w, c) in enumerate(zip(whens, claim.cases))]
        need(all(t.id in self.met for t in self.reread.values()), "a reading that is not needed")
        need(len(self.known_as) == len(claim.names) and self.known_as.keys() <= self.met, "a name that is not needed")
        feedback = self._feedback()
        self._notes(feedback)
        return {"tier": "varlen", "property": "variable-length code" if codes else "cases" if len(out) > 1 else "one case", "branch_count": len(out), "names": named, "named_ops": self.named_ops, "readings": len(self.reread), "codes": codes,
                "branches": out, "kinds": sorted({k for x in out for k in x["kinds"]}), "max_branch_ops": max(x["operations"] for x in out), "largest_formula": max(x["largest_formula"] for x in out),
                "nested": False, "loads_own_stores": feedback}

    def case(self, i, facts, claim):
        self.whens, self.used = claim["when"], set()
        out = super().case(i, facts, claim)
        need(self.used == set(self.forms), f"case {i}: a formula that is not needed")
        return out

    # -- the second proof ------------------------------------------------------------------------
    def say(self, name, t, extra=()):
        u = super().say(name, t, extra)
        form = self.outputs[name].get("proved_formula")
        if form is not None:
            self.used.add(name)
            if self.sure:
                self.once_more(name, t, form)
        return u

    def always_so(self, raw):
        """What holds in every turn, for the second translation."""
        out = promised(raw)
        for i, most in self.claim.bounds:
            phi = raw.value(self.c["body"]["phis"][i]["node"])
            out.append(raw.test("ule", phi, raw.const(phi[1], most)))
        return out

    def reached(self, raw, order=None):
        """The case, and that no exit before this place was taken. No place: the turn is followed by another."""
        c = self.c
        out = [*self.always_so(raw), *map(raw.formula, self.whens), *(raw.op("not", 1, raw.value(x["cond"])) for x in c["exits"] if order is None or x["ord"] < order)]
        return out if order is not None else [*out, raw.value(c["body"]["backedge"])]

    def once_more(self, name, t, form):
        """The formula gives what the nodes give."""
        c, (kind, _, at) = self.c, name.partition(" ")
        if not at:
            j = int(name[1:])
            what, facts = lambda raw: raw.formula(self.claim.names[j]), self.always_so
        elif kind == "state":
            what, facts = lambda raw: raw.value(c["body"]["phis"][int(at)]["next"]), self.reached
        elif kind in ("exit", "result", "after"):
            i, _, j = at.partition(".")
            x = c["exits"][int(i)]
            node = x["cond"] if kind == "exit" else (x["values"] if kind == "result" else [n for nodes in x["live_outs"] for n in nodes])[int(j)]
            what = lambda raw: raw.value(node)  # noqa: E731
            facts = lambda raw: [*self.reached(raw, x["ord"]), *([raw.value(x["cond"])] if kind != "exit" else [])]  # noqa: E731
        else:
            i, _, j = at.rstrip("b").partition(".")
            e, r = c["effects"][int(i)], c["footprint"]["ranges"][int(i)]
            if kind == "address":
                node = schema.streams(e, r)[1 if at.endswith("b") else 0].addr
            else:
                node = e["args"][int(j)] if kind == "argument" else e["guard"] if kind == "guard" else e["len"] if kind == "length" else e["val"] if e["kind"] == "bulk_fill" else e["value"]
            need(kind != "value" or self.value(node) is t, f"{name}: a formula for a part of what is stored")
            what = lambda raw: raw.value(node)  # noqa: E731
            facts = lambda raw: [*self.reached(raw, e["ord"]), *([raw.value(e["guard"])] if kind != "guard" else [])]  # noqa: E731
        most = int(name[1:]) if " " not in name else len(self.claim.names)
        self.twice(what, form, name, facts, {*self.reread, *(x[1] for x in self.claim.names[:most] if x[0] == "node")})

    # -- codes -----------------------------------------------------------------------------------
    def code(self, p):
        """These loads are the units of one code: they lie side by side, and each is read exactly if the units before say so."""
        b, c, effects = self.b, self.c, self.c["effects"]
        need(set(p) <= {"loads", "more", "starts", "cursor"} and ("more" in p) != ("starts" in p), "a code goes on by a test of each unit or by limits for the first")
        loads = list(p["loads"])
        need(2 <= len(loads) <= UNITS and all(type(e) is int and 0 <= e < len(effects) and effects[e]["kind"] == "load" for e in loads) and len({effects[e]["bytes"] for e in loads}) == 1, "loads of one size")
        size, w = effects[loads[0]]["bytes"], self.nodes[effects[loads[0]]["value"]]["w"]
        need([effects[e]["ord"] for e in loads] == sorted({effects[e]["ord"] for e in loads}), "loads in order")
        if "more" in p:
            m, v = p["more"]
            need(0 < m <= mask(w) and 0 <= v <= m and not v & ~m, "a mask and what is left under it")
            goes = lambda to, xs, j: to.op("eq", 1, to.op("and", w, xs[j - 1], to.const(w, m)), to.const(w, v))  # noqa: E731
        else:
            limits = p["starts"]
            need(len(limits) == len(loads) - 1 and list(limits) == sorted(set(limits)) and 0 < limits[0] and limits[-1] <= mask(w), "rising limits, one for each unit but the first")
            goes = lambda to, xs, j: to.op("not", 1, to.op("ult", 1, xs[0], to.const(w, limits[j - 1])))  # noqa: E731
        terms = mixers.Terms(b)
        units = [self.value(effects[e]["value"]) for e in loads]
        first = effects[loads[0]]
        for j, e in enumerate(loads[1:], 1):
            e, last = effects[e], effects[loads[j - 1]]
            stayed = [b.inv(self.leave[i][0]) for i, x in enumerate(c["exits"]) if x["ord"] < e["ord"]]
            need(self.holds(b.eq(self.value(e["addr"]), b.add(self.value(first["addr"]), b.const(64, j * size))), [*stayed, self.value(e["guard"])]), f"unit {j} is not next to the one before")
            need(self.holds(b.eq(self.value(e["guard"]), b.and_(self.value(last["guard"]), goes(terms, units, j))), stayed), f"unit {j} is read at other times")
            need(self.possible([*stayed, self.value(e["guard"])]), f"unit {j} is never read")
            if self.sure:
                facts = lambda raw, e=e: self.reached(raw, e["ord"])  # noqa: E731
                self.second.equal(lambda raw, e=e: raw.value(e["addr"]), lambda raw, j=j: raw.op("add", 64, raw.value(first["addr"]), raw.const(64, j * size)), f"place of unit {j}", lambda raw, e=e, facts=facts: [*facts(raw), raw.value(e["guard"])])
                self.second.equal(lambda raw, e=e: raw.value(e["guard"]), lambda raw, j=j, last=last: raw.op("and", 1, raw.value(last["guard"]), goes(raw, [raw.value(effects[k]["value"]) for k in loads], j)), f"when unit {j} is read", facts)
        out = {"loads": loads, "unit_bytes": size, "units": [1, len(loads)], "goes_on": f"while x & {p['more'][0]:#x} == {p['more'][1]:#x}" if "more" in p else "by the first unit, from " + ", ".join(map(hex, p["starts"])), "cursor": None}
        if "cursor" in p:
            i = p["cursor"]
            need(type(i) is int and i in self.next, "cursor: no such carried value")
            count = ["run", 64, p["more"], *(["node", effects[e]["value"]] for e in loads[:-1])] if "more" in p else ["class", 64, p["starts"], ["node", first["value"]]]
            word, node = self.words[count[0]], self.region.phis[i]["node"]
            step = lambda to, s, n: to.op("add", 64, s, to.op("mul", 64, to.op("add", 64, n, to.const(64, 1)), to.const(64, size)))  # noqa: E731
            need(self.states[i].w == 64, "a cursor has 64 bits")
            on = [*self.on, self.value(first["guard"])]
            need(self.possible(on), "the code is never read in a turn that goes on")
            need(self.holds(b.eq(self.next[i], step(terms, self.states[i], word(terms, 64, [self.formula(x) for x in count[3:]], count[2]))), on), "the cursor moves by something else")
            if self.sure:
                self.second.equal(lambda raw: raw.value(c["body"]["phis"][i]["next"]), lambda raw: step(raw, raw.value(node), raw.formula(count)), "how far the cursor moves", lambda raw: [*self.reached(raw), raw.value(first["guard"])])
            out["cursor"] = i
        return out


def check_varlen(contract, claim, sure=True):
    need(contract["kind"] == "loop", "a loop")
    calls = [i for i, e in enumerate(contract["effects"]) if e["kind"] in schema.CALLS]
    need([i for i, _ in claim.parts] == calls, "one claim for each region that the loop runs")
    t = Reading(contract, claim, sure, calls)
    summary = t.check()
    return laws.Proof(True, "proved", summary, tuple(dict.fromkeys(t.requires)), t.stats)


# -- the gate ------------------------------------------------------------------------------------

CHECKS = {**mixers.CHECKS, VarlenLaw: check_varlen}


def verify_extra_claim(region, claim):
    """The only way to a proved VarlenLaw. Takes a MixerLaw or a `hacks.Candidate` too."""
    return mixers.decide(region, claim, CHECKS, parts)


def parts(region, claim, hack):
    """The claims about the regions that a loop runs, each through its own gate."""
    known, requires, stats, inside = [], [], [], getattr(claim, "parts", ())
    effects = [i for i, e in enumerate(region.contract["effects"]) if e["kind"] in schema.CALLS]
    children = dict(zip(effects, region.children)) if inside else {}
    for i, inner in inside:
        child = children.get(i)
        need(child is not None, f"effect {i} runs no region with a contract")
        need(type(inner) in WHOLE or type(inner) in CHECKS, f"effect {i}: not a claim about everything")
        gate = hacks.gate if type(inner) in WHOLE else verify_extra_claim
        p = gate(child.settled(), Candidate(hack, inner))
        need(p.proved, f"effect {i}: {p.reason}")
        need(p.summary.get("tier") != "shape", f"effect {i}: not known in full")
        known.append({"effect": i, "region": child.id, "digest": p.digest, "says": type(inner).__name__, "tier": p.summary.get("tier", "identified"), "property": p.summary.get("property") or getattr(inner, "family", None)})
        requires += [f"{child.id}: {x}" for x in p.requires] + [FAST_PATH] * any(FAST_PATH in x for x in p.requires)
        stats.append(verify.Stats(queries=p.queries, rewritten=p.rewritten))
    return known, tuple(dict.fromkeys(requires)), stats


KINDS = {**hacks.CLAIMS, "MixerLaw": mixers.MixerLaw, "VarlenLaw": VarlenLaw}


def from_words(x):
    """`hacks.from_words`, for these claims as well."""
    if isinstance(x, dict):
        inner = {k: from_words(v) for k, v in x.items() if k != "claim"}
        return KINDS[x["claim"]](**inner) if "claim" in x else inner
    return tuple(from_words(y) for y in x) if isinstance(x, list) else x


# -- finding -------------------------------------------------------------------------------------
# Nothing below is trusted.

SECONDS = 40  # for the claims about one region, all tries together
PLENTY = 96  # rows that a formula is fitted to
LARGE = 4000  # nodes


class Scout(Coded, branches.Wording):
    """The checker as a finder uses it: samples decide, and there is an eye for codes."""

    def __init__(self, contract, parts):
        self.reread, self.met, self.spoken, self.sets = {}, set(), {}, set()
        super().__init__(contract, parts)
        self.codes, self.extra, self.fitted, self.readings, self.asked_for = [], (), {}, [], set()

    def shorter(self, t, form, extra=()):
        self.extra = extra
        return super().shorter(t, form, extra)

    def suggestions(self, t):
        about = [c for c in self.codes if self.b.symbols(t) & c["ids"]]
        if about:
            facts = [x for x in self.extra if x.op != "const"]
            for c in about:
                key = frozenset(f.id for f in facts), c["loads"][0]
                if key not in self.asked_for:
                    self.asked_for.add(key)
                    self.show(c, facts)
            yield from (self.conditions if t.w == 1 else self.sums)(t, facts)
        yield from super().suggestions(t)
        if t.w > 1:
            facts = [x for x in self.extra if x.op != "const"]
            yield from self.each_byte(self.given(t, facts))

    def spell(self, t, known):
        """As in `algebra.Phrases`, but with a node wherever there is one."""
        if t.id not in known and t.args and t.id in self.node_of:
            return ["node", self.node_of[t.id]]
        if t.id not in known and t.op == "ite":
            inner = [self.spell(x, known) for x in t.args]
            return None if None in inner else ["ite", t.w, *inner]
        return super().spell(t, known)

    def say(self, name, t, extra=()):
        self.spoken[name] = u = super().say(name, t, extra)
        return u

    # -- readings --------------------------------------------------------------------------------
    def read(self):
        """Nodes that one word says better."""
        for n, node in enumerate(self.nodes):
            if n in self.step.memo and self.value(n).args:
                for x in (self.folded(n), self.chosen(n), self.needless(n)) if node["w"] >= 8 else (self.sorted_out(n),) if node["w"] == 1 else ():
                    if x is not None:
                        try:
                            self.read_as(n, x)
                            self.readings.append((n, x))
                            break
                        except Refused:
                            pass

    def at(self, n, op, *more):
        """The operands of node n, if that is its operator. Words on the way that change nothing are skipped."""
        x = self.nodes[n]
        while x["op"] == "freeze":
            x = self.nodes[x["a"][0]]
        return x["a"] if x["op"] == op else None

    def number(self, n):
        t = self.value(n)
        return t.val if t.op == "const" else None

    def folded(self, n):
        """Both halves of a product of two numbers of w bits, one xor'ed onto the other."""
        w = self.nodes[n]["w"]
        for both, wide in ((self.at(n, "xor"), False), ((self.at(n, "trunc") or [None])[0], True)):
            if wide and both is not None:
                both = self.at(both, "xor")
            for hi, lo in (both, both[::-1]) if both else ():
                if not wide:
                    hi, lo = (self.at(hi, "trunc") or [None])[0], (self.at(lo, "trunc") or [None])[0]
                up = self.at(hi, "lshr") if hi is not None else None
                if up and lo == up[0] and self.number(up[1]) == w and self.nodes[lo]["w"] == 2 * w and self.at(lo, "mul"):
                    factors = [self.narrow(f, w) for f in self.at(lo, "mul")]
                    if None not in factors:
                        return ["fold", w, (), *factors]
        return None

    def narrow(self, n, w):
        """A formula of w bits for a node that has no bits above them."""
        v = self.number(n)
        if v is not None:
            return ["const", w, v] if v <= mask(w) else None
        a = self.at(n, "zext")
        if a:
            return ["node", a[0]] if self.nodes[a[0]]["w"] == w else ["zext", w, ["node", a[0]]] if self.nodes[a[0]]["w"] < w else None
        t = self.value(n)
        low = self.b.ext(t, 0, w)
        if self.b.zext(low, t.w) is not t:
            return None
        m = self.node_of.get(low.id)
        return ["node", m] if m is not None else ["bits", w, 0, ["node", n]]

    def chosen(self, n):
        """A tree of choices that all go by one number, as a choice by the size of that number."""
        if self.nodes[n]["op"] != "ite":
            return None
        b, t, leaves, tests, stack = self.b, self.value(n), {}, {}, [self.value(n)]
        while stack:
            x = stack.pop()
            if x.op == "ite":
                tests[x.args[0].id] = x.args[0]
                stack += x.args[1:]
            else:
                leaves[x.id] = x
        on = set().union(*(b.symbols(c) for c in tests.values()))
        if len(on) != 1 or not 2 <= len(tests) or t.op != "ite":
            return None
        x = next(y for y in closure(list(tests.values())) if y.op == "sym")
        points = {0}
        for c in closure(list(tests.values())):
            if c.op in ("const", "lin") and c.w >= min(8, x.w):
                points |= {v + d & mask(x.w) for v in ([c.val] if c.op == "const" else [-c.val[0]]) for d in (-1, 0, 1, 2)}
        points |= {1 << x.w - 1, (1 << x.w - 1) - 1} | {1 << i for i in range(x.w)}
        points, picks = sorted(points), []
        ways = {c.id: self.run_on(c, x, points) for c in tests.values()}
        for i, v in enumerate(points):
            y = t
            while y.op == "ite":
                y = y.args[1] if ways[y.args[0].id][i] else y.args[2]
            if not picks or picks[-1][1] is not y:
                picks.append((v, y))
        if not 3 <= len(picks) <= UNITS:
            return None
        place, what = self.node_of.get(x.id), [self.spell(y, {}) for _, y in picks]
        return None if place is None or None in what else ["item", t.w, (), ["class", 8, tuple(v for v, _ in picks[1:]), ["node", place]], *what]

    def needless(self, n):
        """A choice between x and something that x is anyway whenever that is chosen: `if n == 0 { 0 } else { x & mask(n) }`."""
        node = self.nodes[n]
        if node["op"] != "ite":
            return None
        t = self.value(n)
        for k in node["a"][1:]:
            u = self.value(k)
            if u.args and u is not t and not falsified(self.b, self.hyps, self.b.eq(t, u)):
                x = self.nodes[k]
                while x["op"] in ("zext", "freeze", "trunc") and self.value(x["a"][0]).args and self.nodes[x["a"][0]]["w"] == node["w"]:
                    x = self.nodes[x["a"][0]]
                if x["op"] == "zext" and self.nodes[x["a"][0]]["op"] == "and":  # said in the width of the choice
                    return ["and", node["w"], *(["zext", node["w"], ["node", y]] for y in self.nodes[x["a"][0]]["a"])]
                if x["op"] in schema.OPS:
                    return [x["op"], node["w"], *(["node", y] for y in x["a"])]
        return None

    def sets_of(self, x, outputs):
        """Sets of values of a byte: conditions and choices in these terms come out the same for all of a set."""
        b, inside = self.b, closure(outputs)
        tests = [c for c in inside if c.w == 1 and c.args and b.symbols(c) == {x.id}]
        if not 2 <= len(tests) <= 40 or any(x.id in c["ids"] for c in self.codes):  # the units of a code have a word of their own
            return
        ways = list(zip(*(self.run_on(c, x, range(256)) for c in tests)))
        kinds = {w: i for i, w in enumerate(dict.fromkeys(ways))}
        if len(kinds) > 8:
            return
        about = [t for t in outputs if t.w in (1, 64) and x.id in b.symbols(t)]
        groups = collections.defaultdict(list)
        for w in kinds:
            sample = ways.index(w)
            groups[tuple(b.rebuild(t, {x.id: b.const(8, sample)}, {}).id for t in about)].append(w)
        if 2 <= len(groups) <= 3 and len(groups) < len(kinds):
            for some in list(groups.values())[:-1]:
                yield self.ranges_of([v for v in range(256) if ways[v] in some])

    @staticmethod
    def ranges_of(values):
        out = []
        for v in values:
            if out and out[-1][1] == v - 1:
                out[-1][1] = v
            else:
                out.append([v, v])
        return out

    def each_byte(self, t):
        """t as a sum of one table for each byte that it is made of."""
        b, w = self.b, t.w
        xs = [y for y in closure([t]) if y.op == "sym"]
        if not 1 <= len(xs) <= 4 or any(x.w != 8 or x.id not in self.node_of for x in xs) or w > 64:
            return
        rng, rest = self.rng, {x.val: 0 for x in xs}
        lone = [Inputs([{"*": 1, **rest, x.val: v} for v in range(256)]).column(t) for x in xs]
        base = lone[0][0]
        for op in ("or", "add", "xor"):
            if op == "or" and base:
                continue
            tables = [column if op == "or" else [v - base & mask(w) if op == "add" and i else v ^ base if i else v for v in column] for i, column in enumerate(lone)]
            rows = [{"*": 1, **{x.val: rng.getrandbits(8) for x in xs}} for _ in range(64)]
            want = Inputs(rows).column(t)
            put = {"or": lambda p, q: p | q, "xor": lambda p, q: p ^ q, "add": lambda p, q: p + q & mask(w)}[op]
            if all(functools.reduce(put, (table[row[x.val]] for x, table in zip(xs, tables))) == v for row, v in zip(rows, want)):
                out = None
                for x, table in zip(xs, tables):
                    one = ["table", w, table, ["node", self.node_of[x.id]]]
                    out = one if out is None else [op, w, out, one]
                yield out
                return

    def sorted_out(self, n):
        """A condition that asks several things about some bytes, as `this byte is in this set, and that one in that set, and ...`."""
        b, t, out = self.b, self.value(n), []
        if len(self.size([t])) < 3 or b.large(t):
            return None
        turned = False
        for _ in range(4):
            found = None
            for x in [y for y in closure([t]) if y.op == "sym" and y.w == 8 and y.id in self.node_of]:
                tests = [c for c in self.conditions_on([x]) if c.id in {y.id for y in closure([t])}]
                if len(tests) < 2 and not (out and t.id in {c.id for c in tests}):
                    continue
                ways = list(zip(*(self.run_on(c, x, range(256)) for c in tests)))
                left = {w: b.rebuild(t, {x.id: b.const(8, ways.index(w))}, {}) for w in set(ways)}
                for v in (0, 1):
                    rest = {y.id: y for y in left.values() if not (y.op == "const" and y.val == v)}
                    if len(rest) == 1 and len(left) > 1 and (v == 0 or not out):
                        some = [k for k in range(256) if (left[ways[k]].op != "const" or left[ways[k]].val != v)]
                        if len(some) < 256:
                            found = x, some, next(iter(rest.values())), v
                if found:
                    break
            if not found:
                break
            x, some, t, v = found
            if v:
                turned, t = True, b.inv(t)
            out.append(["among", 1, self.ranges_of(some), ["node", self.node_of[x.id]]])
        if not out:
            return None
        if t.op != "const":
            rest = self.spell(t, {})
            if rest is None:
                return None
            out.append(rest)
        formula = out[0]
        for x in out[1:]:
            formula = ["and", 1, formula, x]
        return ["not", 1, formula] if turned else formula

    # -- codes -----------------------------------------------------------------------------------
    def find_codes(self):
        """Runs of loads side by side, of which each is read if the units before it say so."""
        b, effects, used = self.b, self.c["effects"], set()
        loads = [i for i, e in sorted(enumerate(effects), key=lambda x: x[1]["ord"]) if e["kind"] == "load" and self.c["footprint"]["ranges"][i]["kind"] != "lut" and self.value(e["value"]).op == "sym"]
        for i in loads:
            if i in used:
                continue
            first, chain = effects[i], [i]
            for k in loads[loads.index(i) + 1:]:
                e, apart = effects[k], b.sub(self.value(effects[k]["addr"]), self.value(first["addr"]))
                if k not in used and e["bytes"] == first["bytes"] and apart.op == "const" and apart.val == len(chain) * first["bytes"] and len(chain) < UNITS:
                    chain.append(k)
            code = self.code_of(chain) if len(chain) > 1 else None
            if code:
                used |= set(code["loads"])
                self.codes.append(code)

    def code_of(self, chain):
        b, effects = self.b, self.c["effects"]
        units = [self.value(effects[k]["value"]) for k in chain]
        w = units[0].w
        if w > 16 or len({x.id for x in units}) < len(units):
            return None
        lead = effects[chain[0]]
        there = [b.inv(self.leave[i][0]) for i, x in enumerate(self.c["exits"]) if x["ord"] < lead["ord"]] + [self.value(lead["guard"])]
        there = [t for t in there if t.op != "const"]
        self.vary(units, there)
        rows = {}
        for j, k in enumerate(chain[1:], 1):
            stayed = [b.inv(self.leave[i][0]) for i, x in enumerate(self.c["exits"]) if x["ord"] < effects[k]["ord"]]
            here = b.where([*self.hyps, *stayed, self.value(effects[chain[j - 1]]["guard"])])
            read, value, lead = b.truth(self.value(effects[k]["guard"])), b.column(units[j - 1]), b.column(units[0])
            rows[j] = [(value[r], lead[r], read >> r & 1) for r in range(b.many) if here >> r & 1]
        tests = [(1 << i, v << i) for i in range(w) for v in (0, 1)] + self.tests_of(units)
        best = None
        for m, v in dict.fromkeys(tests):
            n = next((j for j in rows if not rows[j] or any((x & m == v) != bool(read) for x, _, read in rows[j])), len(chain))
            while n > 1 and len({read for _, _, read in rows[n - 1]}) < 2:
                n -= 1
            if n > 1 and (best is None or n > len(best["loads"])):
                best = {"loads": chain[:n], "more": (m, v)}
        points, limits = self.limits_of(units[0]), []
        for j in rows:
            no, yes = [x for _, x, read in rows[j] if not read], [x for _, x, read in rows[j] if read]
            fits = [t for t in points if (not no or max(no) < t) and yes and t <= min(yes) and (not limits or t > limits[-1])]
            if not fits or not no:
                break
            limits.append(min(fits))
        if limits and (best is None or len(limits) + 1 > len(best["loads"])):
            best = {"loads": chain[:len(limits) + 1], "starts": tuple(limits)}
        if best is None:
            return None
        nodes = [["node", effects[k]["value"]] for k in best["loads"]]
        count = ["run", 64, best["more"], *nodes[:-1]] if "more" in best else ["class", 64, best["starts"], nodes[0]]
        n = len(nodes)
        out = {**best, "ids": {x.id for x in units[:n]}, "units": units[:n], "nodes": nodes, "count": count, "last": ["item", w, (), count, *nodes]}
        self.show(out, there)
        return out

    def tests_of(self, units):
        """Masks and values that the contract compares one of these units with."""
        out = []
        for t in self.conditions_on(units):
            x = next(u for u in units if self.b.symbols(t) == {u.id})
            if x.w == 8:
                table = [v for v, y in enumerate(self.run_on(t, x, range(256))) if y]
                for some in (table, [v for v in range(256) if v not in set(table)]):
                    if some:
                        m = 255 & ~(self._or(some) ^ self._and(some))
                        if m and len(some) == 1 << 8 - m.bit_count():
                            out.append((m, some[0] & m))
        return out

    @staticmethod
    def _or(xs):
        out = 0
        for x in xs:
            out |= x
        return out

    @staticmethod
    def _and(xs):
        out = -1
        for x in xs:
            out &= x
        return out

    def conditions_on(self, units):
        ids, seen = {x.id for x in units}, {}
        for i in self.step.memo:
            t = self.value(i)
            if t.w == 1 and t.args and len(self.b.symbols(t)) == 1 and self.b.symbols(t) <= ids:
                seen[t.id] = t
        return list(seen.values())

    def run_on(self, t, x, values):
        return Inputs([{"*": 1, x.val: v} for v in values]).column(t)

    def limits_of(self, x):
        """Where the conditions on this unit change."""
        out = set()
        for t in self.conditions_on([x]):
            points = sorted({c + d & mask(x.w) for y in closure([t]) for c in ([y.val] if y.op == "const" else [-y.val[0]] if y.op == "lin" else []) for d in (-1, 0, 1)} | {0, mask(x.w)} | ({1 << x.w - 1, (1 << x.w - 1) - 1}))
            points = range(256) if x.w == 8 else points
            got = self.run_on(t, x, points)
            out |= {q for (_, a), (q, c) in itertools.pairwise(zip(points, got)) if a != c}
        return sorted(out - {0})

    def add(self, rows, facts=()):
        """More samples, of these the ones that can happen."""
        good = Inputs(rows).where([*self.hyps, *facts]) if rows else 0
        self.b.samples.rows += [{**row, "*": self.b.many + i} if "*" not in row else row for i, row in enumerate(rows) if good >> i & 1]

    def vary(self, units, there, many=240):
        """Samples in which these units are read and have all kinds of values."""
        rng, b = self.rng, self.b
        self.meet_facts(there)
        base = b.where([*self.hyps, *there])
        rows = [b.samples.rows[j] for j in range(b.many) if base >> j & 1]
        some = {u.id: self.limits_of(u) for u in units}
        out = []
        for _ in range(many if rows else 0):
            row = dict(rng.choice(rows))
            for u in units:
                row[u.val] = rng.choice(some[u.id]) if some[u.id] and rng.random() < 0.3 else rng.getrandbits(u.w)
            out.append(self.roomy(row) if rng.random() < 0.5 else row)
        self.add(out)

    def meet_facts(self, facts):
        """See to it that there are samples in which these hold."""
        if not self.b.where([*self.hyps, *facts]):
            self.ask([*self.hyps, *facts], 20 * branches.LOOK_MS)
        self.populate(facts)

    def roomy(self, row):
        """Carried values that let a turn go on, more often than chance does."""
        for s in self.states.values():
            if self.rng.random() < 0.7:
                row[s.val] = self.rng.choice((self.rng.randrange(40), self.rng.randrange(1 << 20), self.rng.randrange(1 << 20))) & mask(s.w)
        return row

    def show(self, code, facts, each=12):
        """Samples of every length of a code in which these facts hold."""
        rng, b, units = self.rng, self.b, code["units"]
        self.meet_facts(facts)
        base = b.where([*self.hyps, *facts])
        rows, out = [b.samples.rows[j] for j in range(b.many) if base >> j & 1], []
        for k in range(len(units)):
            for _ in range(each if rows else 0):
                row = dict(rng.choice(rows))
                for j, u in enumerate(units):
                    v = rng.getrandbits(u.w)
                    if "more" in code and j < len(units) - 1:
                        m, want = code["more"]
                        v = v & ~m | want if j < k else v ^ (m & -m) if j == k and v & m == want else v
                    row[u.val] = v
                if "starts" in code:
                    limits = (0, *code["starts"], mask(units[0].w) + 1)
                    row[units[0].val] = rng.randrange(limits[k], limits[k + 1])
                out.append(self.roomy(row) if rng.random() < 0.5 else row)
        self.add(out, facts)

    # -- fitting formulas to samples -------------------------------------------------------------
    def rows_where(self, facts, most=PLENTY):
        """Samples in which these facts hold, of every length of every code."""
        b = self.b
        some = b.where([*self.hyps, *facts])
        rows = [j for j in range(b.many) if some >> j & 1]
        if len(rows) > most:
            kinds = collections.defaultdict(list)
            columns = [b.column(self.formula(c["count"])) for c in self.codes]
            for j in rows:
                kinds[tuple(c[j] for c in columns)].append(j)
            share = max(2, most // len(kinds))
            rows = sorted(j for part in kinds.values() for j in part[:share])
        return [b.samples.rows[j] for j in rows]

    def sums(self, t, facts):
        """t as a sum: carried values with constant factors, a constant, and either how many units there are or what they say."""
        b, w = self.b, t.w
        for _ in range(3):  # each time a solver knew an input for which it is wrong
            rows = self.rows_where(facts)
            if len(rows) < 8:
                return
            factors, base = [], Inputs(rows).column(t)
            for i, s in self.states.items():
                if s.id in b.symbols(t) and s.w <= w:
                    up = Inputs([{**row, s.val: Inputs([row]).symbol(row, s) + 1} for row in rows])
                    good = up.where([*self.hyps, *facts])
                    steps = {x - y & mask(w) for k, (x, y) in enumerate(zip(up.column(t), base)) if good >> k & 1 and Inputs([rows[k]]).symbol(rows[k], s) != mask(s.w)}
                    if len(steps) != 1:
                        continue
                    if steps != {0}:
                        factors.append((i, s, steps.pop()))
            out = None
            rest = t
            for i, s, k in factors:
                rest = b.sub(rest, b.scale(b.zext(s, w), k))
                x = ["node", self.region.phis[i]["node"]] if s.w == w else ["zext", w, ["node", self.region.phis[i]["node"]]]
                one = x if k == 1 else ["mul", w, x, ["const", w, k]]
                out = one if out is None else ["add", w, out, one]
            tail = self.tail(rest, facts, rows)
            if tail is None:
                return
            formula = tail if out is None else out if tail == ["const", w, 0] else ["add", w, out, tail]
            before = b.many
            yield formula
            if b.many == before:
                return

    def tail(self, rest, facts, rows):
        b, w = self.b, rest.w
        want = Inputs(rows).column(rest)
        if len(set(want)) == 1:
            return ["const", w, want[0]]
        for c in self.codes:
            if not b.symbols(rest) & c["ids"]:
                continue
            n = Inputs(rows).column(self.formula(c["count"]))
            seen = dict(zip(n, want))
            if len(seen) > 1 and all(seen[x] == y for x, y in zip(n, want)) and w >= 8:
                (x0, y0), (x1, y1) = sorted(seen.items())[:2]
                k = (y1 - y0) * pow(x1 - x0, -1, 1 << w) & mask(w) if x1 - x0 & 1 else None
                if k is not None and all(y0 + k * (x - x0) & mask(w) == y for x, y in seen.items()):
                    count = [c["count"][0], w, *c["count"][2:]]
                    one = count if k == 1 else ["mul", w, count, ["const", w, k]]
                    at = y0 - k * x0 & mask(w)
                    return one if not at else ["add", w, one, ["const", w, at]]
            formula = self.layouts(rest, facts, c)
            if formula is not None:
                return formula
        return None

    def layouts(self, t, facts, code):
        """Which bits of which unit go where, for each length of the code."""
        b, w, units, count = self.b, t.w, code["units"], self.formula(code["count"])
        key = t.id, frozenset(f.id for f in facts), b.many
        if key in self.fitted:
            return self.fitted[key]
        self.fitted[key] = None
        rows, out = self.rows_where(facts, 4 * PLENTY), []
        here = Inputs(rows)
        lengths, values = here.column(count), here.column(t)
        for k in range(len(units)):
            base = [row for row, n in zip(rows, lengths) if n == k][:4]
            if not base:
                return None
            tried = [(r, j, i, {**row, u.val: Inputs([row]).symbol(row, u) ^ 1 << i}) for r, row in enumerate(base) for j, u in enumerate(units) for i in range(u.w)]
            some = Inputs([row for *_, row in tried])
            good, n, got, was = some.where([*self.hyps, *facts]), some.column(count), some.column(t), Inputs(base).column(t)
            moves = collections.defaultdict(set)
            for x, (r, j, i, _) in enumerate(tried):
                if good >> x & 1 and n[x] == k:
                    moves[j, i].add(got[x] ^ was[r])
            fields = collections.defaultdict(int)
            for (j, i), to in moves.items():
                if len(to) != 1 or (d := next(iter(to))) & d - 1:
                    return None
                if d:
                    if d.bit_length() - 1 < i:
                        return None
                    fields[j, d.bit_length() - 1 - i] |= 1 << i
            for row, n_, value in zip(rows, lengths, values):  # and bits that cannot change alone
                if n_ == k:
                    xs = [some.symbol(row, u) for u in units]
                    left = value ^ self._or([(xs[j] & m) << up & mask(w) for (j, up), m in fields.items()])
                    for j, up in fields:
                        for i in range(units[j].w):
                            if (j, i) not in moves and xs[j] >> i & 1 and left >> i + up & 1:
                                fields[j, up] |= 1 << i
                                left ^= 1 << i + up
                    if left:
                        return None
            most = max(fields.values(), default=0)
            out.append([[j, most if m == most & mask(max(0, w - up)) else m, up] for (j, up), m in sorted(fields.items())])
        self.fitted[key] = formula = ["decode", w, out, code["count"], *code["nodes"]]
        code["value"] = formula
        return formula

    def conditions(self, t, facts):
        """t as a comparison of carried values, constants, lengths and units, or as two or three of these."""
        b, said = self.b, set()
        for _ in range(4):
            some = b.where([*self.hyps, *facts])
            want, atoms = b.truth(t) & some, self.atoms(some)
            found = self.meet(atoms, want, some)
            if found is None:
                other = self.meet(atoms, some & ~want, some)
                found = other and ["not", 1, other]
            if found is None or repr(found) in said:
                return
            said.add(repr(found))
            yield found

    def atoms(self, some):
        """(rows for which it holds, how long it is, formula) of comparisons that can go both ways."""
        b, numbers = self.b, []
        for i, s in self.states.items():
            numbers.append((["node", self.region.phis[i]["node"]], s.w))
        for c in self.codes:
            numbers += [(c["count"], 64), (c["last"], c["units"][0].w)]
        columns, out = [b.column(self.formula(f)) for f, _ in numbers], {}
        rows = [j for j in range(b.many) if some >> j & 1]

        def note(test, size, formula):
            bits = 0
            for j in rows:
                if test(j):
                    bits |= 1 << j
            if bits and bits != some and (bits not in out or size < out[bits][0]):
                out[bits] = size, formula
        for (f, w), x in zip(numbers, columns):
            for v in sorted({0, 1} | set(self.numbers.get(w, ())[:8])):
                note(lambda j: x[j] == v, 1, ["eq", 1, f, ["const", w, v]])
                if v:
                    note(lambda j: x[j] < v, 2, ["ult", 1, f, ["const", w, v]])
        for (f, w), x in zip(numbers, columns):
            for (g, n), y in zip(numbers, columns):
                if w == n and f is not g:
                    note(lambda j: x[j] < y[j], 2, ["ult", 1, f, g])
                    note(lambda j: x[j] == y[j], 1, ["eq", 1, f, g])
        for c in self.codes:  # x < number of units
            n = b.column(self.formula(c["count"]))
            for (f, w), x in zip(numbers[:len(self.states)], columns):
                if w == 64:
                    units = ["add", 64, c["count"], ["const", 64, 1]]
                    note(lambda j: x[j] == n[j] + 1, 1, ["eq", 1, f, units])
        for bits, (size, f) in list(out.items()):
            if some & ~bits not in out:
                out[some & ~bits] = size + 1, ["not", 1, f]
        return [(bits, size, f) for bits, (size, f) in out.items()]

    @staticmethod
    def meet(atoms, want, some):
        """The fewest atoms that hold together exactly where `want` has a bit."""
        if not want or want == some:
            return None
        able, have, picked = [a for a in atoms if not want & ~a[0]], some, []
        while have != want and len(picked) < 3:
            best = min(able, key=lambda a: ((have & a[0]).bit_count(), a[1]), default=None)
            if best is None or have & best[0] == have:
                return None
            have &= best[0]
            picked.append(best[2])
        if have != want:
            return None
        out = picked[0]
        for f in picked[1:]:
            out = ["and", 1, out, f]
        return out


class Rehearsal(Reading):
    """The checker on samples. `kept` are the cases with only those formulas that it has a use for."""

    def __init__(self, contract, claim, parts):
        super().__init__(contract, claim, False, parts)
        self.kept = []

    def case(self, i, facts, claim):
        self.whens, self.used = claim["when"], set()
        out = cases.Cases.case(self, i, facts, claim)
        self.kept.append({**claim, "forms": [x for x in claim.get("forms", ()) if x[0] in self.used]})
        return out


class Search(branches.Splitter):
    """Finds the cases, as `branches.Splitter` does, with the words that are known here."""

    def __init__(self, contract, calls=(), until=float("inf")):
        self.t, self.until, self.calls = Scout(contract, calls), until, calls
        t = self.t
        t.done, t.plain, t.decided = set(t.states), (t.leave, t.next), {}
        self.names, self.stuck, self.lone, self.name_forms = [], None, False, {}
        self.told, self.sets, self.wide = {}, set(), False  # id of a value -> its formula, conditions about sets of bytes, look at more than the nodes
        t.read()
        t.introduce(())
        self.b, self.c, self.node = t.b, contract, {}
        for i, n in enumerate(contract["body"]["nodes"]):
            if n["w"] == 1 and n["op"] != "const" and i in t.step.memo:
                c = t.value(i)
                self.node.setdefault(c.id, ["node", i])
                self.node.setdefault(self.b.inv(c).id, ["not", 1, ["node", i]])
        effects = [(t.value(e["guard"]), e) for e in contract["effects"]]
        self.outputs = [t.back, *t.next.values(), *(x for x, _ in t.leave.values()), *(g for g, _ in effects)]
        self.outputs += [t.value(e[k]) for _, e in effects for k in ("value", "addr", "len", "val") if k in e and e["kind"] != "load"]
        self.outputs += [t.value(n) for _, e in effects if e["kind"] in schema.CALLS for n in e["args"]]
        self.outputs += [t.value(n) for x in contract["exits"] for n in x.get("values", ())]
        t.stock(self.outputs)
        t.find_codes()

    def split(self, few=branches.FEW):
        done = super().split(few)
        return [([], self.short([]))] if done is None and self.lone else done

    def in_one(self):
        """Everything in one case, with names for what comes up again and again."""
        while len(self.names) <= cases.NAMES:
            forms = self.short([])
            if forms is not None:
                return [([], forms)]
            self.stuck = [], None
            if not self.give_name():
                break
        self.name(())
        return None

    def name(self, names):
        """Start over with these names. False if they are not short."""
        self.t.found = {}
        try:
            self.t.introduce(tuple(names))
        except Refused:
            self.t.found = {}
            self.t.introduce(tuple(self.names))
            return False
        self.names, self.name_forms = list(names), {k: v for k, v in self.t.found.items() if k.startswith("v")}
        return True

    def said_in(self, facts):
        """All that has to be said in a case, as far as it is short by now."""
        t, t.strict, t.found, t.spoken, t.start = self.t, False, {}, {}, time.monotonic()
        try:
            t.case(0, facts or [self.b.const(1, 1)], {})
        except Refused:
            pass
        finally:
            t.strict, t.said = True, dict(t.known_as)  # `new s0` is short only because it was said before
        return list(t.spoken.values())

    def give_name(self):
        """As in `branches.Splitter`, but it looks at what is said in the end, and if there is no room for the best name, the next
        best will do."""
        left = self.said_in(self.stuck[0])
        before, some = self.length(left), []
        for x in self.nameable(left):
            if 1 <= len(self.t.size([x])) <= LIMIT:
                after = self.without(x, left)
                if after < before - 1:
                    some.append((after, x.id, x))
        return any(self.give_names([x]) for *_, x in sorted(some)[:branches.FEW])

    def nameable(self, ts):
        """Values below these terms that have no name yet, and a formula: a node, or what is left of one where some facts hold."""
        found = super().nameable(ts)
        if self.wide:
            seen = {x.id for x in found}
            for x in {x.id: x for o in ts for x in closure([o])}.values():
                if x.args and x.id not in seen and x.id not in self.t.known_as and self.t.operands(x)[1]:
                    formula = self.t.spell(x, {})
                    try:
                        if formula is not None and self.t.formula(formula) is x:
                            self.told[x.id] = formula
                            found.append(x)
                    except Refused:
                        pass
        return found

    def give_names(self, xs):
        return bool(xs) and self.name([*self.names, *(["node", self.t.node_of[x.id]] if x.id in self.t.node_of else self.told[x.id] for x in xs)])

    def tests(self, outputs):
        """The conditions as they are, and for bytes that are asked several things, whether they are in a set that settles it."""
        out = []
        for x in [y for y in closure(outputs) if y.op == "sym" and y.w == 8 and y.id in self.t.node_of] if self.wide else ():
            for ranges in self.t.sets_of(x, outputs):
                formula = ["among", 1, ranges, ["node", self.t.node_of[x.id]]]
                c = self.t.formula(formula)
                self.node.setdefault(c.id, formula)
                self.node.setdefault(self.b.inv(c).id, ["not", 1, formula])
                self.sets.add(c.id)
                out.append(c)
        return out + super().tests(outputs)

    def best(self, left, facts, tests, few):
        """As in `branches.Splitter`, but what a set settles is only seen when it is looked at."""
        sets = [x for x in tests if x.id in self.sets]
        ordered = super().best(left, facts, [x for x in tests if x.id not in self.sets], few)
        if not sets:
            return ordered
        return sorted([*sets, *ordered[:few]], key=lambda x: sum(self.length(self.t.given_all(left, [*facts, y])) for y in (x, self.b.inv(x)))) + ordered[few:]

    def claim(self):
        need(self.length(self.rest([])) <= branches.HOPELESS, "too much to say")
        for self.wide in (False, True):
            self.name(())
            self.stuck, self.lone = None, False
            found = self.search()
            if found:
                return self.words(found)
        return None

    def search(self):
        found = self.within(branches.STEP, self.split) or self.within(branches.AGAIN, self.in_one)
        for more in ("count", "value"):  # a name for how many units there are, and one for what they say
            if not found:
                names = [c[more] for c in self.t.codes if more in c and c[more] not in self.names]
                if names and self.name([*self.names, *names]):
                    found = self.within(branches.AGAIN, self.split)
        if not found:
            self.within(branches.STEP, self.name_steps)
            for few in (0, branches.FEW) if self.names else ():
                found = found or self.within(branches.AGAIN, self.split, few)
            while not found and self.stuck and self.within(branches.STEP, self.give_name):
                found = self.within(branches.STEP, self.split)
        return found

    def words(self, found):
        t, codes = self.t, []
        for _ in range(cases.NAMES + 1):
            t.met = set()
            self.name(self.names)
            t.said = dict(t.known_as)
            t.note(x for facts, _ in found for x in facts)
            found = [(facts, forms if now is None else now) for facts, forms in found for now in [self.short(facts)]]
            needed = [i in t.met for i in t.known_as]
            if all(needed):
                break
            self.names = [n for n, yes in zip(self.names, needed) if yes]
        need(all(needed), "a name that is not needed")
        told = tuple({"when": [self.node[x.id] for x in facts], **self.telling(facts, forms)} for facts, forms in found)
        for c in t.codes:
            on, cursor = t.b.where([*t.hyps, t.back, t.value(self.c["effects"][c["loads"][0]]["guard"])]), {}
            n = t.b.column(t.formula(c["count"]))
            rows, size = [j for j in range(t.b.many) if on >> j & 1], self.c["effects"][c["loads"][0]]["bytes"]
            for i, s in t.plain[1].items():
                now, new = t.b.column(t.states[i]), t.b.column(s)
                if t.states[i].w == 64 and len(rows) >= 8 and all(new[j] - now[j] & mask(64) == (n[j] + 1) * size for j in rows):
                    cursor = {"cursor": i}
                    break
            codes.append({k: c[k] for k in ("loads", "more", "starts") if k in c} | cursor)
        claim = VarlenLaw(told, tuple(self.names), tuple(sorted(self.name_forms.items())), tuple(r for r in t.readings if t.reread[r[0]].id in t.met), codes=tuple(codes))
        again = Rehearsal(self.c, claim, self.calls)
        with contextlib.suppress(Refused):  # then the checker has something to say about it
            again.check()
            claim = dataclasses.replace(claim, cases=tuple(again.kept))
        return claim


def explain(contract, calls=(), until=float("inf")):
    """A VarlenLaw without parts that nothing speaks against so far, or None."""
    try:
        with laws.deep():
            return Search(contract, calls, until).claim()
    except (Refused, Unsupported, KeyError, ValueError, RecursionError):
        return None


def in_full(region):
    """A proved claim about everything that a region does, or None: from the plug-ins there are, or from here."""
    key = region.deep()
    if key not in _known:
        _known[key] = None  # what runs itself is not explained by itself
        claim = branches.in_full(region)
        if claim is None and region.is_loop:
            r = region.settled()
            found = (verify_extra_claim(r, c) for h in (*mixers.PLUGINS, *PLUGINS) if h.accepts(r) for c in h.propose_all(r)) if r.check().ok else ()
            claim = next((p.candidate.claim for p in found if p.proved), None)
        _known[key] = claim
    return _known[key]


_known = {}


class VarlenHack(RegionHack):
    """A loop whose turns take a varying amount of data."""
    name = "varlen"
    whole = last = one = True

    def accepts(self, region):
        return region.usable and region.is_loop and not region.has_float and None not in region.children and len(region.contract["body"]["nodes"]) <= LARGE

    def propose(self, region):
        return next(iter(self.propose_all(region)), None)

    def propose_all(self, region):
        calls, inside = [i for i, e in enumerate(region.contract["effects"]) if e["kind"] in schema.CALLS], []
        for i, child in zip(calls, region.children):
            claim = in_full(child)
            if claim is None:
                return
            inside.append((i, claim))
        said, until = [], time.process_time() + SECONDS
        for _ in range(branches.TRIES):
            claim = explain(region.contract, calls, until)
            if claim is None or claim in said:
                return
            said.append(claim)
            for one in (claim, dataclasses.replace(claim, codes=())) if claim.codes else (claim,):
                yield Candidate(self.name, dataclasses.replace(one, parts=tuple(inside)))


PLUGINS = (VarlenHack(),)
