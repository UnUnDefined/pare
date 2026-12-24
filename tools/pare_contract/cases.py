"""Claims that take a region apart: into cases, and into the regions it runs.

Part of the checker, like laws.py, and judged by the same gate. Nothing in a claim is believed.

  PiecewiseLaw      One turn of a loop, or a function without loops, is one of 2 to 12 cases. Proved in this order:
                      1. every turn is in one of them                       exhaustive
                      2. and in no other                                    disjoint, or `ordered`: the first that applies counts
                      3. every one of them happens                          else it would say nothing
                      4. in each case, everything the turn does is short    every carried value, store, exit and result
                    Short means what it means for a `Law`: at most LIMIT kinds of operations per formula, TOTAL per case.
                    One case that is not short, or that runs a region nobody explains, and the claim is refused.
                    A formula speaks about the carried values as they were before the turn (s0), or, once their own formulas
                    are given, about what they become (new s0). It may use values that were given a name before the cases
                    (v0): each has a short formula of its own, and together they need at most TOTAL kinds of operations,
                    reported as `named_ops`.
  CompositionalLaw  A `Law` or `PiecewiseLaw` about a region that runs others as single steps, with a claim about each
                    of those. The outer claim describes when each is run and on what values, and what becomes of its results.
                    `hacks.gate` sends the inner claims through itself. It says how known parts are wired, and never that the
                    region as a whole equals something.
"""
from dataclasses import dataclass

from . import laws, schema
from .laws import LIMIT, TOTAL, Law, Proof, Refused, need
from .verify import Stats, _literals, closure, falsified, prove

MOST = 12  # cases
NAMES = 8
DECIDE_MS = 100  # for whether a condition follows from the case
IN_A_CASE = ("reduce", "affine", "bitwise", "gf2", "rounds", "bit_buffer")  # laws that say something about one turn alone


@dataclass(frozen=True)
class PiecewiseLaw:
    cases: tuple  # one dict each: `when` formulas that all hold, optional `laws` and `forms` as in `Law`
    ordered: bool = False
    bounds: tuple = ()
    names: tuple = ()  # formulas for values that are given a name first


@dataclass(frozen=True)
class CompositionalLaw:
    outer: object  # Law or PiecewiseLaw
    parts: tuple = ()  # (number of the effect, claim about the region it runs)


def known_parts(region):
    """{number of the effect: claim that says all about the region it runs}, as far as the summaries in `region.child_summaries` have one. They were
    made from proofs about these very contracts, but nobody has to believe that: the gate proves them again, here and as parts of a CompositionalLaw.
    A claim that only describes the shape of a region is no part of one."""
    from . import hacks
    whole, out = {c.__name__ for c in hacks.WHOLE}, {}
    for i, e in enumerate(region.contract["effects"]):
        name = e.get("child" if e["kind"] == "loop_call" else "callee") if e["kind"] in schema.CALLS else None
        s, child = region.child_summaries.get(name), region.regions.get(name)
        if s is not None and child is not None and s.digest == child.digest and s.proved_claim_kind in whole:
            claim = hacks.from_words(s.proved_claim_json)
            p = hacks.gate(child, hacks.Candidate("summary", claim))
            if p.proved and p.summary.get("tier") != "shape":
                out[i] = claim
    return out


class Cases(laws.Turn):
    """Checks a PiecewiseLaw. Anything that is not proved raises Refused."""

    def __init__(self, *args, **more):
        self.fixes = {}
        super().__init__(*args, **more)

    intact = {}  # id -> term of the values that have a name

    def fixed(self, facts):
        """Term id -> the truth value that these facts give it. The same few sets of facts are asked about again and again."""
        key = tuple(f.id for f in facts)
        if key not in self.fixes:
            self.fixes[key] = _literals(self.b, facts)[1]
        return self.fixes[key]

    def check(self):
        b, claim = self.b, self.claim
        need(2 <= len(claim.cases) <= MOST, f"2 to {MOST} cases")
        self._bounds()
        self.done = set(self.states)
        named = self.introduce(claim.names)
        self.plain, self.decided = (self.leave, self.next), {}
        whens = [[self.formula(x) for x in c["when"]] for c in claim.cases]
        need(all(t.w == 1 for w in whens for t in w), "a condition has one bit")
        each = [b.all(w) for w in whens]
        need(self.holds(b.any(each)), "the cases leave something out")
        for i, x in enumerate(each):
            for j, y in enumerate(each[:i]):
                need(claim.ordered or self.holds(b.inv(b.and_(x, y))), f"cases {j} and {i} overlap")
        branches = [self.case(i, [*w, *(b.inv(x) for x in each[:i])] if claim.ordered else w, c) for i, (w, c) in enumerate(zip(whens, claim.cases))]
        feedback = self._feedback()
        self._notes(feedback)
        self.requires = list(dict.fromkeys(self.requires))
        return {"tier": "piecewise", "property": "cases", "branch_count": len(branches), "ordered": claim.ordered, "names": named, "named_ops": self.named_ops, "branches": branches, "kinds": sorted({k for x in branches for k in x["kinds"]}),
                "max_branch_ops": max(x["operations"] for x in branches), "largest_formula": max(x["largest_formula"] for x in branches), "nested": False, "loads_own_stores": feedback}

    def introduce(self, formulas):
        """Describe some values and let everything said later refer to them."""
        need(len(formulas) <= NAMES, f"at most {NAMES} names")
        self.known_as, self.intact, self.shapes, out = {}, {}, set(), {}
        for j, x in enumerate(formulas):
            t, v = self.formula(x), f"v{j}"
            self.said = dict(self.known_as)
            self.say(v, t)
            need(self.outputs[v]["cost"] <= LIMIT, f"{v} is not short")
            self.known_as[t.id], self.intact[t.id], out[v] = v, t, self.outputs[v]["text"]
        self.named_ops = len(self.shapes)
        need(self.named_ops <= TOTAL, "the named values are too many different operations")
        return out

    def given(self, t, facts):
        return self.given_all([t], facts)[0]

    def given_all(self, ts, facts):
        """The terms without the choices that these facts decide. Values that have a name are also tried as they are, since
        inside them there may be something to decide and then the name is lost."""
        plain = self.settle(ts, facts, {})
        if not self.intact:
            return plain
        seen = {}
        return [min(t, u, key=lambda x: len(self.size([x], seen))) if t is not u else t for t, u in zip(plain, self.settle(ts, facts, self.intact))]

    def settle(self, ts, facts, whole):
        """Which way a choice goes is proved, also when only looking for claims: a byte above 0xc0 is not below 0x40."""
        known = self.fixed(facts)
        memo = {i: t for i, t in whole.items() if i not in known}
        ts, facts = [self.b.rebuild(t, known, memo) for t in ts], [f for f in facts if f.op != "const"]
        if not hasattr(self, "plain") or not facts:
            return ts
        about = set().union(*map(self.b.symbols, facts))
        while True:
            known = {}
            for c in closure(ts):
                if (c.op in ("ult", "slt", "eq0") or c.w == 1 and c.id in self.intact) and c.id not in known and self.b.symbols(c) & about:
                    way = self.way(c, facts)
                    if way is not None:
                        known[c.id] = self.b.const(1, way)
            if not known:
                return ts
            memo = {i: t for i, t in whole.items() if i not in known}
            before, ts = ts, [self.b.rebuild(t, known, memo) for t in ts]
            if all(t is u for t, u in zip(before, ts)):  # what is left is inside a named value
                return ts

    def way(self, c, facts):
        """The value a condition has wherever these facts hold, or None. Fewer facts may have decided it before."""
        key, before = frozenset(f.id for f in facts), self.decided.setdefault(c.id, {})
        known = next((v for k, v in before.items() if v is not None and k <= key), None)
        if known is None and key not in before:
            ways = [v for v in (0, 1) if not falsified(self.b, self.hyps + facts, c if v else self.b.inv(c))]
            known = before[key] = next((v for v in ways if self.follows(c if v else self.b.inv(c), facts)), None)
        return known

    def follows(self, goal, facts):
        return prove(self.b, self.hyps + facts, goal, self.stats, guess=DECIDE_MS)

    def enter(self, facts):
        """Look at the turn in the case that these facts hold: which exits are left, does it go on, and with what."""
        b, (leave, after) = self.b, self.plain
        self.outputs, self.shapes, self.laws, self.nested, self.leave, self.said = {}, set(), [], False, {}, dict(self.known_as)
        stay = list(facts)
        for j, (t, _) in leave.items():
            t = self.bit(self.given(t, stay), stay)
            self.leave[j] = t, list(stay)
            stay.append(b.inv(t))
        on = self.bit(self.given(self.back, stay), stay) if self.is_loop else b.const(1, 0)
        self.on, goes_on = [*stay, on], on.op != "const" or bool(on.val)
        need(not goes_on or self.possible(self.on), "it is not known whether the loop goes on")
        self.next = {i: self.given(t, self.on) for i, t in after.items()} if goes_on else {}
        return goes_on

    def case(self, i, facts, claim):
        need(self.possible(facts), f"case {i} never happens")
        goes_on, self.forms, covered = self.enter(facts), dict(claim.get("forms", ())), set()
        self.goes_on = goes_on
        kinds = []
        for p in claim.get("laws", ()):
            ids = tuple(p["states"])
            need(goes_on and p["law"] in IN_A_CASE and ids and len(set(ids)) == len(ids) and set(ids) <= set(self.next) - covered, f"case {i}: no such law")
            try:
                kind, detail = getattr(self, p["law"])(p, *ids)
            except TypeError as e:
                raise Refused(f"malformed law {p['law']}: {e}")
            covered |= set(ids)
            self.laws.append({"law": p["law"], "kind": kind, "states": list(ids), **detail})
            kinds.append(kind)
        kinds += [self.move(j) for j in self.next if j not in covered]
        for j in self.next:  # the new value of a carried value is described now, and so what is left can refer to it
            for t in (self.next[j], self.given(self.plain[1][j], facts)):
                if t.args and self.b.symbols(t) & self.kinds.keys():
                    self.said.setdefault(t.id, f"new s{j}")
        kinds += self._effects(facts) + self._exits()
        self._after()
        need(not self.nested, f"case {i} runs a region that nobody explains")
        costs = {name: o["cost"] for name, o in self.outputs.items()}
        longest = max(costs, key=costs.get, default=None)
        need(longest is None or costs[longest] <= LIMIT, f"case {i}: {longest} is not short")
        need(len(self.shapes) <= TOTAL, f"case {i}: too many different operations")
        for o in self.outputs.values():
            del o["shape"]
        return {"when": laws.cut(self.text(self.b.all(facts))), "goes_on": goes_on, "kinds": sorted(set(kinds)), "laws": self.laws, "outputs": self.outputs, "operations": len(self.shapes),
                "largest_formula": max(costs.values(), default=0)}

    def move(self, i):
        """What becomes of a carried value in this case, in one word."""
        b, s, n, name = self.b, self.states[i], self.next[i], f"state {i}"
        if n is not s and self.holds(b.eq(n, s), self.on, laws.GUESS_MS):
            n = s
        step = b.sub(n, s)
        u = self.say(name, n, self.on)
        if u is s:
            return "unchanged"
        if u.op == "const":
            return "const_set"
        if step.op == "const":
            return "cursor_step"
        while u.op in ("zext", "sext", "ext"):
            u = u.args[0]
        if u.op == "sym":
            return "bit_shift" if u is s else "copy"
        if u.op == "lut":
            return "lookup"
        if u.op in ("lshr", "ashr", "shl") or u.op == "lin" and len(u.args) == 1 and not u.val[0] and not u.val[1][0] & u.val[1][0] - 1:
            return "bit_shift"
        return "affine" if u.op == "lin" and s in u.args else "short_formula"


def check_cases(contract, claim, sure=True, parts=()):
    t = Cases(contract, claim, sure, False, parts)
    try:
        summary = t.check()
    except Refused as e:
        return Proof(False, str(e), stats=t.stats)
    return Proof(True, "proved", summary, tuple(t.requires), t.stats)


def check_wiring(contract, claim, sure=True):
    """The outer half of a CompositionalLaw. The gate has proved the claims in `parts`."""
    if type(claim.outer) not in (Law, PiecewiseLaw) or not claim.parts:
        return Proof(False, "nothing is put together", stats=Stats())
    outer = (laws.check_law if type(claim.outer) is Law else check_cases)(contract, claim.outer, sure, [i for i, _ in claim.parts])
    if not outer.ok:
        return outer
    if outer.summary["tier"] == "shape":
        return Proof(False, "the code around the parts is not short", stats=outer.stats)
    return Proof(True, "proved", {**outer.summary, "tier": "composed", "outer": outer.summary["tier"]}, outer.requires, outer.stats)


laws.CHECKS |= {PiecewiseLaw: check_cases, CompositionalLaw: check_wiring}
