"""Checks a rewritten function part by part, because a whole real function has too many paths.

A cut is a block that both functions have, with the same name and the same phis. Both start at a cut with the same values, about
which nothing is assumed but what the code above it says for certain, and run until they come to a cut again, or to an end. There the
second function has to have the same values, or better defined ones, and the same memory. All that is not between two cuts is the
same text in both. So if every part refines, the whole function does.

Loops without a cut are followed for a few turns, as in ir_refine.py. But they start from any state, not only from one that is few
turns away from the start of the function.

If a part is wrong on its own, that need not mean anything: perhaps what makes it right stands further up. Then the part is made
larger, until it starts where the function starts. Only a difference at the end of the whole function is called wrong.
"""
import re
import time

from pare_alive2 import ir_refine, ll_text
from pare_alive2.ll_text import Unsupported, need, width

KNOWN = {"noundef", "range", "nonnull"}  # what a load or a call says about its value
OPAQUE = {"phi", "load", "call", "invoke", "freeze", "alloca", "landingpad", "atomicrmw", "cmpxchg", "?"}  # of these only the result is known
FROM_OUTSIDE = {"load", "call", "invoke", "landingpad", "atomicrmw", "cmpxchg", "?"}
MOST_FACTS = 40
DEEPEST = 60
WHOLE = 8  # times as long for all parts together as for one


def names_in(x):
    """The local values that something mentions."""
    if isinstance(x, tuple) and len(x) == 2 and x[0] == "local":
        yield x[1]
    elif isinstance(x, (tuple, list)):
        for y in x:
            yield from names_in(y)
    elif isinstance(x, dict):
        yield from names_in(list(x.values()))


def after(i):
    if i.op in ("br", "invoke"):
        return i.more["to"]
    if i.op == "switch":
        return [i.more["other"], *(to for _, to in i.more["cases"])]
    need(i.op in ("ret", "unreachable", "resume"), f"a block that ends with {i.op}")
    return []


class Graph:
    """Blocks, dominators, loops, and what is alive where. Only what can be reached."""

    def __init__(self, f):
        self.f, self.succ, self.pred, order, stack = f, {}, {f.entry: []}, [], [(f.entry, None)]
        while stack:  # depth first, a block goes into the list after all that follow it
            b, rest = stack.pop()
            if rest is None:
                if b in self.succ:
                    continue
                self.succ[b] = list(dict.fromkeys(after(f.blocks[b][-1])))
                for s in self.succ[b]:
                    self.pred.setdefault(s, []).append(b)
                rest = iter(self.succ[b])
            following = next(rest, None)
            if following is None:
                order.append(b)
            else:
                stack += [(b, rest), (following, None)]
        order.reverse()
        place, self.idom = {b: n for n, b in enumerate(order)}, {f.entry: None}

        def common(a, b):
            while a != b:
                while place[a] > place[b]:
                    a = self.idom[a]
                while place[b] > place[a]:
                    b = self.idom[b]
            return a
        moved = True
        while moved:
            moved = False
            for b in order[1:]:
                known = [p for p in self.pred[b] if p in self.idom]
                d = known[0]
                for p in known[1:]:
                    d = common(d, p)
                moved, self.idom[b] = moved or self.idom.get(b) != d, d
        self.loops = {}  # header: its blocks
        for b in order:
            for h in self.succ[b]:
                if self.dominates(h, b):
                    inside, work = self.loops.setdefault(h, {h}), [b]
                    while work:
                        x = work.pop()
                        if x not in inside:
                            inside.add(x)
                            work += self.pred[x]
        self.defined = {i.name: (b, i) for b in order for i in f.blocks[b] if i.name}
        there = {name for name, _, _ in f.params} | set(self.defined)
        self.used = lambda i: [n for n in dict.fromkeys(re.findall(r'%(?:"[^"]*"|[-\w.$]+)', i.text)) if n in there and n != i.name]  # from the text, so that nothing is forgotten
        self.phis = {b: {i.name: i for i in f.blocks[b] if i.op == "phi"} for b in order}
        self.numbers = self.never_undef()
        use, own = {}, {}
        for b in order:
            use[b], own[b] = set(), set(self.phis[b])
            for i in f.blocks[b]:
                if i.op != "phi":
                    use[b] |= set(self.used(i)) - own[b]
                    own[b].add(i.name)
        self.live, moved = {b: use[b] for b in order}, True
        while moved:
            moved = False
            for b in reversed(order):
                out = set().union(*(self.live[s] | {n for i in self.phis[s].values() for n in names_in(i.more["ways"][b])} for s in self.succ[b]))
                new = use[b] | out - own[b]
                moved, self.live[b] = moved or new != self.live[b], new

    def never_undef(self):
        """The values that are never undef, though perhaps poison: undef comes from outside or from the word itself, and goes through everything
        but a freeze."""
        bad = {name for name, _, a in self.f.params if not a.get("noundef")}
        for name, (_, i) in self.defined.items():
            says = {**i.more.get("ret", {}), **i.more}
            if i.op in FROM_OUTSIDE and not says.get("noundef") or i.op != "freeze" and re.search(r"(?<![%@\w.$-])undef\b", i.text):
                bad.add(name)
        moved = True
        while moved:
            more = {name for name, (_, i) in self.defined.items() if name not in bad and i.op not in FROM_OUTSIDE | {"freeze", "alloca"} and any(n in bad for n in self.used(i))}
            bad, moved = bad | more, bool(more)
        return ({name for name, _, _ in self.f.params} | set(self.defined)) - bad

    def dominates(self, a, b):
        while b is not None and b != a:
            b = self.idom[b]
        return b is not None

    def loop(self, b):
        """The header of the smallest loop around b."""
        return min((h for h, inside in self.loops.items() if b in inside), key=lambda h: len(self.loops[h]), default=None)


class Part:
    """From one cut to the next ones."""

    def __init__(self, whole, start, cuts):
        self.whole, self.start, self.cuts, self.first = whole, start, cuts, None

    def begin(self, machine):
        """The state at the start, the same one for both functions."""
        if self.first is None:
            self.first = machine.start() if self.start == self.whole.f.f.entry else self.anything(machine)
        return self.first.fork()

    def anything(self, m):
        g, b, start = self.whole.f, m.b, self.start
        p = ir_refine.Path_()
        p.memory, p.valid = b.array("memory", ir_refine.CELL), b.array("valid", 1)
        params = {name: (t, a) for name, t, a in g.f.params}

        def symbol(name, t, says):
            says = {**says, "number": name in g.numbers}
            p.env[name] = m.shape(t, iter([m.argument(p, f"at the start {name}.{n}", u, says) for n, u in enumerate(m.leaves(t))]))

        def value(name, depth=0):
            if name in p.env:
                return
            if name in params:
                t, a = params[name]
                sure = {"nonnull": True} if a.get("dereferenceable") else {}  # the memory may be gone by now, and without noundef it may be poison
                return symbol(name, t, {**{k: v for k, v in a.items() if k != "dereferenceable"}, **sure})
            i = g.defined[name][1]
            if i.op not in OPAQUE and depth < DEEPEST:
                try:
                    for n in g.used(i):
                        value(n, depth + 1)
                    v = m.execute(p, i)
                    if v is not None:
                        p.env[name] = v
                        return
                except Unsupported:
                    pass
            says = {k: v for k, v in {**i.more.get("ret", {}), **i.more}.items() if k in KNOWN}
            symbol(name, i.type, {"noundef": True, "nonnull": i.op == "alloca"} if i.op in ("alloca", "freeze") else says)

        for name in sorted(self.whole.known(start)):
            value(name)
        facts, x = 0, start
        while g.idom[x] is not None and facts < MOST_FACTS:  # the tests that were passed on the way here
            d = g.idom[x]
            end = g.f.blocks[d][-1]
            tests = [(i, None) for i in g.f.blocks[d] if i.op == "call" and i.more["callee"] == "@llvm.assume"]
            if g.pred[x] == [d] and end.op in ("br", "switch") and end.args:
                tests.append((end, x))
            for i, to in tests:
                for n in g.used(i):
                    value(n)
                v = m.settled(p, m.operand(p, i.args[0])).t
                if to is None:
                    p.facts.append(m.true(v))
                elif i.op == "br" and i.more["to"][0] != i.more["to"][1]:
                    p.facts.append(m.true(v) if i.more["to"][0] == to else b.inv(m.true(v)))
                elif i.op == "switch":
                    these = [b.eq(v, b.num(width(i.args[0][0]), k)) for k, there in i.more["cases"] if there == to]
                    others = [b.eq(v, b.num(width(i.args[0][0]), k)) for k, there in i.more["cases"] if there != to]
                    p.facts.append(b.inv(b.any(*others)) if to == i.more["other"] else b.any(*these))
                facts += 1
            x = d
        p.undefined, p.given, p.looked, p.slots = [], [], {}, []  # all that is over
        return p


class Whole:
    """Two functions and where to cut them."""

    def __init__(self, before, after_, name):
        self.f, self.g = Graph(before.functions[name]), Graph(after_.functions[name])
        plain = lambda h, b: [ll_text.meaning(i) for i in h.f.blocks[b] if i.op != "phi"]  # noqa: E731
        f, g = self.f, self.g
        self.both = [b for b in f.idom if b in g.idom]
        self.changed = set()
        for b in self.both:
            x, y = f.phis[b], g.phis[b]
            if plain(f, b) != plain(g, b) or [(n, i.type) for n, i in x.items()] != [(n, i.type) for n, i in y.items()]:
                self.changed.add(b)
            else:  # what a phi gets on an edge belongs to the block that the edge comes from
                self.changed |= {p for p in f.pred[b] if p in g.pred[b] and any(i.more["ways"][p] != y[n].more["ways"][p] for n, i in x.items())}
        self.alone = (set(f.idom) | set(g.idom)) - set(self.both)
        self.skip = {}  # start: blocks that are no cuts for its part, because only one of the functions came there
        self.start = {b: self.usable(self.outside(b)) for b in sorted(self.changed)}  # changed block: where its part starts

    def known(self, b):
        """What has to be the same at a cut."""
        return set(self.f.phis[b]) | self.f.live[b] | self.g.live[b]

    def outside(self, b):
        """b, or if it is in a loop the first block of the loop. What holds for one turn from any state holds for all of them."""
        h = self.f.loop(b)
        return b if h is None else h

    def usable(self, b):
        while b != self.f.f.entry:
            f, g = self.f, self.g
            there = lambda n: n in {p[0] for p in f.f.params} or n in f.defined and f.defined[n][0] != b and f.dominates(f.defined[n][0], b)  # noqa: E731
            if b in g.idom and list(f.phis[b]) == list(g.phis[b]) and all(map(there, self.known(b) - set(f.phis[b]))):
                return b
            b = f.idom[b]
        return b

    def larger(self, start):
        for b, s in self.start.items():
            if s == start:
                self.start[b] = self.usable(self.f.idom[s])

    def stops(self, start, cuts):
        """The cuts for the part that begins at this start. Where the second function goes through blocks of its own, the first one goes
        through others until both meet again. What lies on the way to the last such place is no cut."""
        starts = set(self.start.values())

        def ahead(h):
            seen, work = set(), list(h.succ[start])
            while work:
                b = work.pop()
                if b not in seen and b not in starts:
                    seen.add(b)
                    work += h.succ[b]
            return seen
        meet = {s for h in (self.f, self.g) for b in ahead(h) & self.alone for s in h.succ[b]} - self.alone
        between = set()
        for h in (self.f, self.g):
            here, seen, work = ahead(h), set(), [p for b in meet for p in h.pred.get(b, ())]
            while work:
                b = work.pop()
                if b in here and b not in seen:
                    seen.add(b)
                    work += h.pred[b]
            between |= seen
        return cuts - between - self.skip.get(start, set())

    def cuts(self):
        """The starts, and every block from which no change can be reached without passing a start."""
        while True:
            starts, target = set(self.start.values()), self.changed | self.alone
            near = set()
            for h in (self.f, self.g):
                work, seen = [b for b in target if b in h.idom and b not in starts], set()
                while work:
                    b = work.pop()
                    if b not in seen:
                        seen.add(b)
                        work += [p for p in h.pred[b] if p not in starts]
                near |= seen
            if self.f.f.entry in starts or self.f.f.entry not in near:
                return starts, {b for b in self.both if b not in near}
            ahead = set()  # a change that can be reached past its start: let that start further up
            for h in (self.f, self.g):
                work = [h.f.entry]
                while work:
                    b = work.pop()
                    if b not in ahead and b not in starts:
                        ahead.add(b)
                        work += h.succ[b]
            for b in ahead & self.changed:
                self.start[b] = self.usable(self.f.idom[self.start[b]]) if self.f.idom[self.start[b]] else self.start[b]


def check(before, after_, name, turns=4, seconds=60):
    """Like ir_refine.check. The seconds are for one part."""
    before, after_ = (x if isinstance(x, ll_text.Module) else ll_text.Module(x) for x in (before, after_))
    for harsh in ir_refine.readings(after_.functions[name]):
        a = _check(before, after_, name, turns, seconds, harsh)
        if a.verdict != "refines":
            break
    return a


def _check(before, after_, name, turns, seconds, harsh):
    begun = time.monotonic()
    say = lambda verdict, why, turns=0: ir_refine.Answer(verdict, why, turns, paths, queries, round(time.monotonic() - begun, 2))  # noqa: E731
    paths = queries = 0
    f, g = before.functions[name], after_.functions[name]
    if (f.params, f.ret_attrs, f.entry) != (g.params, g.ret_attrs, g.entry):
        return ir_refine.check(before, after_, name, turns, seconds)
    try:
        whole = Whole(before, after_, name)
        done, wrong = {}, ""
        while True:
            starts, cuts = whole.cuts()
            keys = [(s, frozenset(whole.stops(s, cuts))) for s in sorted(starts)]
            todo = [k for k in keys if k not in done]
            if not todo:
                break
            start, here = todo[0]
            left = min(seconds, WHOLE * seconds - (time.monotonic() - begun))
            if left <= 0:
                return say("undecided", "out of time" + wrong)
            stops = {b: [*whole.g.phis[b], *sorted(whole.g.live[b])] for b in here}
            job = ir_refine.Refinement(before, after_, name, left, part=Part(whole, start, stops), harsh=harsh)
            a = job.answer(turns)
            paths, queries = paths + a.paths, queries + a.queries
            if a.verdict == "refines":
                done[todo[0]] = a
            elif a.verdict == "undecided" and "perhaps" not in a.why and "never ends" not in a.why:
                return say(a.verdict, a.why + wrong, a.turns)
            elif a.verdict == "wrong" and job.apart & here:
                whole.skip.setdefault(start, set()).update(job.apart)
            elif start == f.entry:  # another value at a cut can still come to the same: only the ends of the function count
                a = ir_refine.check(before, after_, name, turns, left) if here - {start} else a
                paths, queries = paths + a.paths, queries + a.queries
                return say(a.verdict, a.why + wrong, a.turns)
            else:
                wrong = f" (the part from {start} on its own: {a.verdict}, {a.why[:200]})"
                whole.larger(start)
    except Unsupported as e:
        return say("unsupported", str(e))
    last = [done[k] for k in keys]
    whole_loops = all("all of them" in a.why for a in last)
    entry = starts == {f.entry}
    return say("refines", f"{len(last)} parts, {sum(int(a.why.split()[0]) for a in last)} ways through them" + (", all of them" if whole_loops else "") + (", from the start of the function" if entry else ", from any state") + ("" if whole_loops else wrong), min(a.turns for a in last))
