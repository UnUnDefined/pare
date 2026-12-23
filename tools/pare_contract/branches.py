"""Finds the cases a region consists of, and how it puts together what the regions it runs compute.

Nothing here is trusted. The cases are found from the contract's own conditions: whatever output is still too long to say
is split on the condition nearest to it that makes both halves shortest, until every case is short or there are too many.
Which conditions can tell inputs apart is seen from the samples: they fall into groups that take the same way, and a
condition that never splits a group is of no use there.
"""
import itertools
import collections
import random
import time

from . import algebra, bits, fingerprint, laws, proof_cache, schema, verify
from .algebra import Phrases
from .cases import MOST, Cases, CompositionalLaw, PiecewiseLaw
from .hacks import WHOLE, Candidate, RegionHack, everything, from_words, gate, in_words
from .laws import LIMIT, Refused, need
from .solvers import InBitwuzla
from .terms import Inputs, mask
from .verify import Unsupported, _literals, closure, session

LOOK_MS = 25
FEW = 4
ALIKE = 3  # samples made from one answer
ENOUGH = 32  # samples of a case
MOST_INPUTS = 600  # samples of a region
TRIES = 3
TRIED = 12  # conditions looked at for one split
LARGE = 4000  # nodes
SECONDS = 9  # for finding the cases of one region, all tries together
STEP = 3  # for the first attempt
AGAIN = 5  # for one with names. There are few of them, and the end should not depend on how busy the machine is
PATIENCE = 60  # unanswered questions in one attempt, after that nobody will see through it
HOPELESS = 2000  # how much there may be to say at the start, as `Splitter.length` counts. No region with more was ever taken apart


class Wording(Phrases, Cases):
    """The checker with one solver and little patience, and with an eye for shorter formulas. Samples come first, but they
    overlook what is rare, so whatever they do not contradict is put to the solver."""
    asks, until = True, float("inf")

    def __init__(self, contract, parts):
        super().__init__(contract, PiecewiseLaw(()), False, False, parts)
        self.look(all_or_nothing=True)
        self.answers, self.unknown, self.example, self.rng = {}, 0, None, random.Random(1)
        self.stock(())

    def hurry(self):
        need(time.process_time() < self.until, "takes too long to find")

    def settle(self, ts, facts, whole):
        self.hurry()
        return super().settle(ts, facts, whole)

    def ask(self, ts, ms=LOOK_MS):
        """Can these conditions hold together? If they can, an input for which they do is added to the samples."""
        self.hurry()
        need(self.unknown < PATIENCE, "too hard to see through")
        ts = [t for t in ts if t.op != "const" or not t.val]
        key = frozenset(t.id for t in ts)
        if key not in self.answers:
            exact = any(t.uses("lut") for t in ts)
            self.answers[key] = session(self.b).ask(InBitwuzla, ts, exact, ms)
            self.unknown += self.answers[key] == "unknown"
            self.example = session(self.b).example(ts, exact) if self.answers[key] == "sat" else None
            if self.example:
                self.b.seed([self.example])
        return self.answers[key]

    def mutate(self, row):
        """An input like this one, with one to three values changed: to a number that the contract compares with, to what another
        value is, or to something new."""
        rng = self.rng
        for t in rng.sample(self.syms, min(len(self.syms), rng.choice((1, 1, 2, 3)))):
            how, some, peers = rng.random(), self.numbers.get(t.w), self.peers[t.w]
            if how < 0.4 and some:
                v = rng.choice(some)
            elif how < 0.65 and len(peers) > 1:
                v = self.b.samples.symbol(row, rng.choice(peers)) + rng.choice((0, 0, 1, -1))
            else:
                v = fingerprint.interesting(rng, t.w, rng.randrange(14))
            row[t.val] = v & mask(t.w)
        return row

    def populate(self, facts):
        """See to it that there are enough inputs of a case. They save questions: one example of a rare case refutes little."""
        key = frozenset(f.id for f in facts)
        if key not in self.full and self.b.many < MOST_INPUTS:
            self.full.add(key)
            self.b.breed([*self.hyps, *facts], ENOUGH, self.mutate)

    def stock(self, outputs):
        """What inputs are made of: the symbols in these terms, and the numbers these are compared with, by width."""
        self.syms, self.peers, self.numbers, self.full = [], collections.defaultdict(list), collections.defaultdict(set), set()
        for t in closure([*self.hyps, *outputs]):
            if t.op == "sym":
                self.syms.append(t)
                self.peers[t.w].append(t)
            for v in ([t.val] if t.op == "const" else [-t.val[0]] if t.op == "lin" else [t.val] if t.op == "xor" else ()):
                self.numbers[t.w] |= {x & mask(t.w) for x in (v, v + 1, v - 1)}
        self.syms.sort(key=lambda t: t.id)
        self.numbers = {w: sorted(some) for w, some in self.numbers.items()}

    def way(self, c, facts):
        self.populate(facts)
        return super().way(c, facts)

    def holds(self, goal, extra=(), guess=None):
        return super().holds(goal, extra, guess) and (goal.op == "const" or self.ask([*self.hyps, *extra, self.b.inv(goal)]) != "sat")

    def implied(self, x, facts):
        return self.ask([*self.hyps, *facts, self.b.inv(x)]) == "unsat"

    def follows(self, goal, facts):
        about, b, n = self.b.symbols(goal), self.b, len(self.answers)  # mostly it is what is said about the same values that decides
        r = self.ask([*(h for h in (*self.hyps, *facts) if b.symbols(h) & about), b.inv(goal)])
        if r == "sat" and len(self.answers) > n and self.example:  # an input of this case with these values shows it for good
            values = {t.val: self.example[t.val] for t in closure([goal]) if t.op == "sym" and t.val in self.example}
            self.graft(values, [*self.hyps, *facts], b.inv(goal))
        return r == "unsat"

    def graft(self, values, facts, goal):
        some = self.b.where(facts)
        rows = [{**row, **values} for j, row in enumerate(self.b.samples.rows) if some >> j & 1][:ENOUGH]
        good = Inputs(rows).where([*facts, goal]) if rows else 0
        self.b.samples.rows += [row for i, row in enumerate(rows) if good >> i & 1][:ALIKE]


class Splitter:
    """The turn of a contract as the checker reads it, without proofs: samples decide."""

    def __init__(self, contract, parts=(), until=float("inf")):
        self.t, self.until = Wording(contract, parts), until
        t = self.t
        t.done, t.plain, t.decided = set(t.states), (t.leave, t.next), {}
        self.names, self.stuck, self.lone = [], None, False  # lone: everything is short without any cases
        t.introduce(())
        self.b, self.c = t.b, contract
        self.node = {}  # id of a condition -> formula
        for i, n in enumerate(contract["body"]["nodes"]):
            if n["w"] == 1 and n["op"] != "const" and i in t.step.memo:
                c = t.value(i)
                self.node.setdefault(c.id, ["node", i])
                self.node.setdefault(self.b.inv(c).id, ["not", 1, ["node", i]])
        effects = [(self.t.value(e["guard"]), e) for e in contract["effects"]]
        self.outputs = [t.back, *t.next.values(), *(x for x, _ in t.leave.values()), *(g for g, _ in effects)]
        self.outputs += [t.value(e[k]) for _, e in effects for k in ("value", "addr", "len", "val") if k in e and e["kind"] != "load"]
        self.outputs += [t.value(n) for _, e in effects if e["kind"] in schema.CALLS for n in e["args"]]
        self.outputs += [t.value(n) for x in contract["exits"] for n in x.get("values", ())]
        t.stock(self.outputs)

    def ways(self, facts, x, ms=LOOK_MS):
        """Are there inputs in this case for which condition x holds, and some for which it does not? If the samples all go the
        same way, a solver is asked for one that goes the other."""
        here = [*self.t.hyps, *facts]
        self.t.populate(facts)
        return [bool(self.b.where([*here, y])) or self.t.ask([*here, y], ms) == "sat" for y in (x, self.b.inv(x))]

    def rest(self, facts):
        """What is left of the outputs where these facts hold."""
        self.t.said = dict(self.t.known_as)
        return self.t.given_all(self.outputs, facts)

    def length(self, outputs, known=None):
        """How much there is to say, too long formulas first. With `known`, after these terms are replaced."""
        self.t.hurry()
        seen, memo = {}, {}
        sizes = [self.t.size([self.b.rebuild(x, known, memo) if known else x], seen) for x in outputs]
        return sum(max(0, len(s) - LIMIT) for s in sizes) * 4 + len(set().union(*sizes))

    def tests(self, outputs):
        """Conditions that choose between values, nearest to the outputs first."""
        out, layer, seen, sizes = {}, [x for x in outputs if x.args], set(), {}
        while layer and len(out) < 2 * TRIED:
            below = []
            for x in layer:
                if x.id in seen:
                    continue
                seen.add(x.id)
                if x.w == 1 and x.id in self.node and self.b.inv(x).id not in out and len(self.t.size([x], sizes)) <= LIMIT:
                    out.setdefault(x.id, x)
                below += [x.args[0]] if x.op == "ite" and x.args[0].op != "const" else []
                below += x.args
            layer = below
        return list(out.values())

    def split(self, few=FEW):
        """The conditions of each case as terms, or None."""
        todo, done = [[]], []
        while todo:
            facts = todo.pop()
            forms = self.short(facts)
            if forms is None and len(todo) + len(done) + 2 > MOST:
                self.stuck = facts, None
                return None
            left = self.rest(facts)
            tests = self.tests(left)[:TRIED]
            if forms is not None:  # and still, once samples show everything that can happen here?
                for k, x in enumerate([*left, *tests]):
                    if x.w == 1 and x.op != "const":
                        self.ways(facts, x, LOOK_MS if k else 10 * LOOK_MS)  # the first: does the loop go on
                forms = self.short(facts)
            if forms is not None:
                done.append((facts, forms))
                continue
            unclear = None
            for x in self.best(left, facts, tests, few):
                yes, no = self.ways(facts, x)
                if yes and no:
                    break
                if unclear is None and self.t.ask([*self.t.hyps, *facts, self.b.inv(x) if yes else x]) == "unknown":
                    unclear = x
            else:
                if unclear is None:
                    self.stuck = facts, left
                    return None
                x = unclear  # nobody knows if both can happen. The checker will tell.
            todo += [[*facts, self.b.inv(x)], [*facts, x]]
        self.lone = len(done) == 1
        return None if self.lone else done

    def best(self, left, facts, tests, few):
        """The conditions, those first that make both halves shortest. What follows from a condition is only looked at for the
        most promising ones."""
        halves = lambda say: lambda x: say(x) + say(self.b.inv(x))  # noqa: E731
        tests = sorted(tests, key=halves(lambda y: self.length(left, _literals(self.b, [y])[1])))
        return sorted(tests[:few], key=halves(lambda y: self.length(self.t.given_all(left, [*facts, y])))) + tests[few:]

    def short(self, facts):
        """The shorter formulas with which the checker would accept this case, or None."""
        self.t.found, self.t.start = {}, time.monotonic()
        try:
            self.t.case(0, facts or [self.b.const(1, 1)], {})
            return tuple(sorted(self.t.found.items()))
        except Refused:
            return None

    def nameable(self, ts):
        """Values below these terms that have a place in the contract, no name yet, and a formula."""
        return [x for x in {x.id: x for o in ts for x in closure([o])}.values() if x.id not in self.t.known_as and x.id in self.t.node_of and x.args]

    def without(self, x, ts):
        """How much there is to say if x has a name."""
        said, self.t.said = self.t.said, {**self.t.said, x.id: "v"}
        try:
            return self.length(ts)
        finally:
            self.t.said = said

    def give_names(self, xs):
        names = [*self.names, *(["node", self.t.node_of[x.id]] for x in xs)]
        try:
            self.t.introduce(tuple(names))
        except Refused:  # too many
            self.t.introduce(tuple(self.names))
            return False
        self.names = names
        return bool(xs)

    def name_steps(self):
        """Name what comes out of optional steps: everything after a step can be said once, whether it was taken or not.
        If such a value is itself too long to say, what it is made of gets a name first."""
        while True:
            left, best = self.rest([]), None
            before = self.length(left)
            for x in self.nameable(left):
                if x.op == "ite" and x.w > 1 and 1 < len(self.t.size([x])) <= 2 * LIMIT:
                    after = self.without(x, left)
                    if after < before - 1 and (best is None or after < best[0]):
                        best = after, x
            if best is None:
                return
            x, first = best[1], []
            while len(self.t.size([x])) > LIMIT:
                size = len(self.t.size([x]))
                parts = [(self.without(y, [x]), y.id, y) for y in self.nameable(x.args) if 1 < len(self.t.size([y])) <= LIMIT]
                if not parts or min(parts)[0] >= self.length([x]):
                    return
                first.append(min(parts)[2])
                self.t.said = {**self.t.said, first[-1].id: "v"}
                if len(self.t.size([x])) >= size:
                    return
            if not self.give_names([*first, x]):
                return

    def give_name(self):
        """Give a name to the value that shortens most what could not be split any further."""
        left, best = self.rest(self.stuck[0]), None
        before = self.length(left)
        for x in self.nameable(left):
            if 1 < len(self.t.size([x])) <= LIMIT:
                after = self.without(x, left)
                if after < before - 1 and (best is None or after < best[0]):
                    best = after, x
        return best is not None and self.give_names([best[1]])

    def within(self, seconds, find, *args):
        """What `find` returns, or None if that takes longer."""
        self.t.until, self.t.unknown = min(time.process_time() + seconds, self.until), 0
        try:
            return find(*args)
        except Refused:
            return None
        finally:
            self.t.until = float("inf")

    def claim(self):
        need(self.length(self.rest([])) <= HOPELESS, "too much to say")
        found = self.within(STEP, self.split)
        if not found and not self.lone:
            self.within(STEP, self.name_steps)
            for few in (0, FEW) if self.names else ():
                found = found or self.within(AGAIN, self.split, few)
            while not found and self.stuck and self.within(STEP, self.give_name):
                found = self.within(STEP, self.split)
        return self.words(found) if found else None

    def words(self, found):
        return PiecewiseLaw(names=tuple(self.names), cases=tuple({"when": [self.node[x.id] for x in facts], **self.telling(facts, forms)} for facts, forms in found))

    def retell(self, claim):
        """The same cases, and the bit buffers in them that no sample speaks against by now."""
        self.names = list(claim.names)
        self.t.introduce(claim.names)
        return self.words([([self.t.formula(x) for x in c["when"]], c["forms"]) for c in claim.cases])

    def telling(self, facts, forms):
        """Short formulas say what becomes of each carried value. If two of them are a bit buffer, that says more."""
        plain, laws_ = {"forms": forms}, []
        if self.short(facts) is None or not self.t.goes_on:
            return plain
        for p in list(bits.find(self.t, self.t.on, sorted(self.t.next), lambda x: self.t.given(x, self.t.on))):
            if not {i for q in laws_ for i in q["states"]} & set(p["states"]):
                try:
                    self.t.case(0, facts, {"forms": forms, "laws": (*laws_, p)})
                    laws_.append(p)
                except Refused:
                    pass
        return {**plain, "laws": tuple(laws_)} if laws_ else plain


def explain(contract, parts=(), until=float("inf"), known=None):
    """A PiecewiseLaw that nothing speaks against so far, or None. `known`: one with the right cases, to be told once more."""
    try:
        with laws.deep():
            s = Splitter(contract, parts, until)
            return s.claim() if known is None else s.retell(known)
    except (Refused, Unsupported, KeyError, ValueError, RecursionError):
        return None


def in_full(region):
    """The claim that says all about a region, among everything the plug-ins find, or None. Many regions run the same few, so
    it is remembered, and with a proof cache other processes know it too."""
    key = region.deep(), verify.TIMEOUT_MS
    if key not in _known:
        def find():
            _known[key] = None  # a function that calls itself is not explained by itself
            r = region.settled()
            return next(whole(p for h in everything() if h.whole and h.accepts(r) for p in (gate(r, c) for c in h.propose_all(r))), None) if r.check().ok else None
        _known[key] = proof_cache.answer(find, "in full", *key, write=in_words, read=from_words)
    return _known[key]


_known = {}


def whole(proofs):
    """The claims among these results that say everything about their region."""
    return (p.candidate.claim for p in proofs if p.proved and type(p.candidate.claim) in WHOLE and p.summary.get("tier") != "shape")


def remember(region, proofs):
    """For whoever runs this region: what `in_full` would find, now that every plug-in had its say."""
    cache = proof_cache.current()
    if cache is not None:
        cache.put({"is": in_words(next(whole(proofs), None))}, "in full", region.deep(), verify.TIMEOUT_MS)


def again(contract, parts=()):
    """Candidates until one repeats. The gate leaves the inputs that refuted a claim among the samples of the region,
    so the next claim is made with them in mind. Whoever asks stops at the first proof."""
    said, until = [], time.process_time() + SECONDS
    for _ in range(TRIES):
        claim = explain(contract, parts, until)
        if claim is None or claim in said:
            return
        said.append(claim)
        yield claim
        if any("laws" in c for c in claim.cases):  # it can be that only a bit buffer was wrong, and the cases took long to find
            plain = PiecewiseLaw(tuple({k: v for k, v in c.items() if k != "laws"} for c in claim.cases), claim.ordered, claim.bounds, claim.names)
            for other in (explain(contract, parts, until, claim), plain):
                if other is not None and other not in said:
                    said.append(other)
                    yield other


class Composed(RegionHack):
    """A region that runs others which are known in full."""
    name = "composed"
    whole = last = one = True

    def accepts(self, region):
        return region.usable and bool(region.children) and None not in region.children and len(region.contract["body"]["nodes"]) <= LARGE

    def propose(self, region):
        return next(iter(self.propose_all(region)), None)

    def propose_all(self, region):
        c = region.contract
        calls = [i for i, e in enumerate(c["effects"]) if e["kind"] in schema.CALLS]
        parts = []
        for i, child in zip(calls, region.children):
            claim = in_full(child)
            if claim is None:
                return
            parts.append((i, claim))
        simple = algebra.explain(c, calls)
        for outer in itertools.chain([simple] if simple else (), again(c, calls)):  # the second only if the first is refused
            yield Candidate(self.name, CompositionalLaw(outer, tuple(parts)))


class Branches(RegionHack):
    """A region that is a few short cases."""
    name = "branches"
    whole = last = one = True

    def accepts(self, region):
        return region.usable and len(region.contract["body"]["nodes"]) <= LARGE and all(e["kind"] not in schema.CALLS for e in region.contract["effects"])

    def propose(self, region):
        return next(iter(self.propose_all(region)), None)

    def propose_all(self, region):
        return (Candidate(self.name, law) for law in again(region.contract))
