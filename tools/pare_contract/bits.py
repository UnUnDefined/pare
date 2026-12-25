"""Finds a register of bits and the count of how many of them are good: decoders shift bits out and refill it now and then, encoders
put codes in and flush it.

Nothing here is trusted. The steps are read off the shifts between a carried value and what it becomes. Which other carried value
counts the bits, and how many a refill brings, is seen from the samples. `laws.Turn.bit_buffer` judges the result.
"""
from . import schema
from .terms import mask

FEWEST = 3  # samples in which the turn goes on
STEPS = 6
SIZES = 400  # nodes looked at for the number of bits a refill brings
PARTS = 256  # of one sum. More than there are bits to fill


class Steps:
    """How one carried value is shifted and filled on the way to its next value."""

    def __init__(self, t, root, given):
        self.t, self.nodes, self.root, self.given, self.memo = t, t.nodes, root, given, {}

    def decided(self, c):
        x = self.given(self.t.value(c))
        return x.val if x.op == "const" else None

    def to(self, n):
        """[step] from the carried value to this node, the first one first, or None. A step is ("down" | "up", by) or
        ("add", when, value, place), with None for no condition and for the lowest place."""
        if n not in self.memo:
            self.memo[n] = None
            self.memo[n] = self._to(n)
        return self.memo[n]

    def _to(self, n):
        if n == self.root:
            return []
        x = self.nodes[n]
        op = x["op"]
        if op == "freeze":
            return self.to(x["a"][0])
        if op in ("lshr", "shl"):
            before = self.to(x["a"][0])
            return None if before is None else [*before, ("down" if op == "lshr" else "up", x["a"][1])]
        if op in ("or", "add", "xor"):
            parts, own = self._leaves(n, op), None
            if parts is None:
                return None
            for p in parts:
                before = self.to(p)
                if before is not None:
                    if own is not None:
                        return None
                    own = p, before
            if own is None:
                return None
            return [*own[1], *(("add", *self._load(p)) for p in parts if p != own[0])]
        if op == "ite":
            c, yes, no = x["a"]
            way = self.decided(c)
            if way is not None:
                return self.to(yes if way else no)
            a, b = self.to(yes), self.to(no)
            if a is None or b is None:
                return None
            for long, short, when in ((a, b, ["node", c]), (b, a, ["not", 1, ["node", c]])):
                rest = long[len(short):]
                if long[:len(short)] == short and rest and all(s[0] == "add" and s[1] is None for s in rest):
                    return [*short, *(("add", when, *s[2:]) for s in rest)]
        return None

    def _leaves(self, n, op):
        """What is added up here, or None for more than PARTS: where sums share their parts, there can be 2^n of them."""
        out, stack = [], [n]
        while stack:
            n = stack.pop()
            if self.nodes[n]["op"] != op or n == self.root:
                out.append(n)
            else:
                stack += reversed(self.nodes[n]["a"])
            if len(out) + len(stack) > PARTS:
                return None
        return out

    def _load(self, n):
        """(when, value, place) of something that is or'ed in."""
        x = self.nodes[n]
        if x["op"] == "ite" and self.decided(x["a"][0]) is None:
            c, yes, no = x["a"]
            for v, zero, when in ((yes, no, ["node", c]), (no, yes, ["not", 1, ["node", c]])):
                if self.nodes[zero]["op"] == "const" and not self.t.value(zero).val:
                    return (when, *self._load(v)[1:])
        if x["op"] == "shl":
            return None, x["a"][0], x["a"][1]
        return None, n, None


def find(t, on, free, given=lambda x: x):
    """Claims about carried values among `free` that no sample contradicts. `t` is a checker that goes by samples, `on` are the
    conditions of the turns to look at, `given` is what is left of a term there."""
    b, phis = t.b, t.c["body"]["phis"]
    rows = None
    for i in free:
        w = t.states[i].w
        if w < 8 or w & w - 1:
            continue
        steps = Steps(t, phis[i]["node"], given).to(phis[i]["next"])
        if not steps or len(steps) > STEPS:
            continue
        if rows is None:
            some = b.where([*t.hyps, *on])
            rows = [j for j in range(b.many) if some >> j & 1]
        if len(rows) >= FEWEST:
            yield from _Count(t, rows, i, w, free, given).claims(steps)


class _Count:
    """Which carried value goes up and down with the bits of the register."""

    def __init__(self, t, rows, i, w, free, given):
        self.t, self.rows, self.i, self.w, self.free, self.given = t, rows, i, w, free, given
        self.known = None

    def vector(self, x):
        column = self.t.b.column(x)
        return [column[j] for j in self.rows]

    def of(self, formula):
        return self.vector(self.t.formula(formula))

    def bare(self, n, wrap):
        """The number behind the widening and the masking of a shift amount."""
        nodes = self.t.nodes
        while True:
            x = nodes[n]
            if x["op"] in ("zext", "freeze"):
                n = x["a"][0]
            elif wrap and x["op"] == "and" and any(nodes[k]["op"] == "const" and self.t.value(k).val == self.w - 1 for k in x["a"]):
                n = next(k for k in x["a"] if not (nodes[k]["op"] == "const" and self.t.value(k).val == self.w - 1))
            else:
                return n

    def claims(self, steps):
        kinds = {s[0] for s in steps}
        order = "lsb" if "down" in kinds and "up" not in kinds else None
        if order is None and "down" in kinds:
            return
        if order is None:
            low = any(s[0] == "add" and s[3] is None for s in steps)
            order = "msb_right" if "up" in kinds and low else "msb" if "up" in kinds else None
        for o in (order,) if order else ("lsb", "msb"):
            for wrap in (0, 1):
                for j, x in enumerate(self.t.phis):
                    if j != self.i and 5 <= x.w <= 64:
                        p = self.claim(steps, o, wrap, j)
                        if p is not None and self.agrees(p, j):
                            yield p

    def claim(self, steps, order, wrap, j):
        """The steps in the words of a claim, if carried value j can be the count."""
        t, full = self.t, mask(self.t.phis[j].w)
        n, after = self.vector(t.phis[j]), self.vector(self.given(t.step.next[j]))
        fit = lambda v: [x & full for x in v]  # noqa: E731
        plan = []  # [claim step, when it runs, how it changes the count or None, where the count has to be just before it or None]
        for k, s in enumerate(steps):
            if s[0] == "add":
                if order == "msb_right":
                    return None
                when = self.of(s[1]) if s[1] else [1] * len(self.rows)
                place = self.of(["node", self.bare(s[3], wrap)]) if s[3] is not None else [0] * len(self.rows)
                plan.append([{"value": ["node", s[2]], **({"when": s[1]} if s[1] else {})}, when, None, place])
            else:
                by = ["node", self.bare(s[1], wrap)]
                v = self.of(by)
                if order == "msb_right":
                    if k + 1 == len(steps) or steps[k + 1][0] != "add" or steps[k + 1][1] or steps[k + 1][3] is not None:
                        return None
                    plan.append([{"value": ["node", steps[k + 1][2]], "bits": by}, [1] * len(self.rows), v, None])
                    steps = [*steps[:k + 1], *steps[k + 2:]]
                    return self.finish(plan, order, wrap, j, n, after, fit) if len(steps) == k + 1 else None
                plan.append([{"take": by}, [1] * len(self.rows), [-x for x in v], None])
        if order == "lsb":  # what is put in first lies lowest
            runs, out = [], []
            for s in plan:
                if s[2] is None:
                    runs.append(s)
                else:
                    out += [*self.sorted(runs), s]
                    runs = []
            plan = out + self.sorted(runs)
        return self.finish(plan, order, wrap, j, n, after, fit)

    @staticmethod
    def sorted(runs):
        return sorted(runs, key=lambda s: sum(s[3]))

    def finish(self, plan, order, wrap, j, n, after, fit):
        """Fill in how many bits each refill brings, from where the next one goes or where the count ends up."""
        now, wide = n, self.t.phis[j].w
        for k, (words, when, change, place) in enumerate(plan):
            if change is None:
                if order == "msb":
                    size = [self.w - x - y for x, y in zip(now, place)]
                else:
                    if any(on and fit([x])[0] % (self.w if wrap else 1 << 64) != y % (self.w if wrap else 1 << 64) for on, x, y in zip(when, now, place)):
                        return None
                    then, back = after, [0] * len(now)
                    for _, _, c, p in plan[k + 1:]:
                        if c is None:
                            then = p
                            break
                        back = [x + y for x, y in zip(back, c)]
                    size = [z - y - x for x, y, z in zip(now, back, then)]
                size = fit(size)
                formula = self.size([x for x, on in zip(size, when) if on], [r for r, on in zip(self.rows, when) if on], wide, j, [x + y for x, y in zip(now, size)] if now is n else None, when)
                if formula is None:
                    return None
                words["bits"] = formula
                change = [x if on else 0 for x, on in zip(size, when)]
            now = fit([x + y for x, y in zip(now, change)])
        if now != after:
            return None
        own = [self.i, *([j] if j in self.free else [])]
        return {"law": "bit_buffer", "states": own, "count": j, "order": order, **({"wrap": 1} if wrap else {}), "steps": [s[0] for s in plan]}

    def size(self, size, rows, w, j, total, when):
        if not size:
            return None
        if len(set(size)) == 1:
            return ["const", w, size[0]] if 0 < size[0] <= 64 else None
        if max(size) > 64:
            return None
        if self.known is None:
            t = self.t
            self.known = [(i, t.value(i)) for i, x in enumerate(t.nodes) if 5 <= x["w"] <= 64 and x["op"] not in ("const", "phi") and i in t.step.memo][:SIZES]
        b = self.t.b
        for i, x in self.known:
            if x.w <= w and all(b.column(x)[r] == v for r, v in zip(rows, size)):
                return ["node", i]
        if total is not None:  # the count is set to something, not raised by something
            full = mask(w)
            for i, x in self.known:
                if x.w == w and all(b.column(x)[r] == v & full for r, v, on in zip(self.rows, total, when) if on):
                    return ["sub", w, ["node", i], ["node", self.t.c["body"]["phis"][j]["node"]]]
        return None

    def agrees(self, p, j):
        from .laws import Refused
        t = self.t
        try:
            register, count = t.bit_buffer_after(p, t.states[self.i], t.phis[j])[:2]
        except (Refused, schema.SchemaError):
            return False
        return self.vector(register) == self.vector(self.given(t.step.next[self.i])) and self.vector(count) == self.vector(self.given(t.step.next[j]))
