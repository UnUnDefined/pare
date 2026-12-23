"""A second opinion on proved claims, without terms and without solvers.

`Oracle` runs a region on plain integers (fingerprint.py): single turns from any state the contract allows, and
whole runs from the entry with new data in every turn. It then asks whether a claim is contradicted by
what happened. It shares no code with laws.py: what a law means is written down here once more, as a
condition on numbers.

`damaged` makes wrong versions of a claim: another operator, a changed bit in a matrix, table, polynomial
or mask, a missing state, a condition with the other sign. The gate has to refuse each one that the
oracle can contradict. `census.py audit` does both for the claims `census.py discover` got proved.

`tampered` damages the contract instead of the claim: what it says about calls and about the fast path.
Such a version has to be refused, unless `harmless` proves that it still says the same: a panic that can never
happen can be left out.
"""
import copy
import itertools
import json
import random

from . import cases, claims, fingerprint, hacks, isa, laws, schema, solvers, verify
from .verify import Builder, mask


def claim_of(says, data):
    """A claim read back from JSON."""
    return hacks.from_words({"claim": says, **data})


def formula_nodes(x):
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, (list, tuple)):
        if len(x) == 2 and x[0] == "node":
            yield x[1]
        for y in x:
            yield from formula_nodes(y)


def value(f, at):
    """A formula of a claim on integers. `at` gives the value of a node, or of "turn"."""
    op, w = f[0], f[1] if len(f) > 1 else 64
    if op == "node":
        return at[w]
    if op == "turn":
        return at["turn"]
    if op == "next":
        return at["next", w]
    if op == "const":
        return f[2] & mask(w)
    if op == "table":
        return f[2][value(f[3], at)]
    if op == "matrix":
        x, out = value(f[3], at), 0
        for j, c in enumerate(f[2]):
            out ^= c if x >> j & 1 else 0
        return out
    if op == "bits":
        return value(f[3], at) >> f[2] & mask(w)
    args = [value(x, at) for x in f[2:]]
    if op not in SIMPLE:
        raise NotKnown(op)
    return int(SIMPLE[op](w, *args)) & mask(w)


class NotKnown(ValueError):
    """An operator that is not written down here a second time."""


SIMPLE = {"add": lambda w, a, b: a + b, "sub": lambda w, a, b: a - b, "mul": lambda w, a, b: a * b, "and": lambda w, a, b: a & b, "or": lambda w, a, b: a | b,
          "xor": lambda w, a, b: a ^ b, "zext": lambda w, a: a, "trunc": lambda w, a: a, "not": lambda w, a: ~a, "eq": lambda w, a, b: a == b, "ne": lambda w, a, b: a != b,
          "ult": lambda w, a, b: a < b, "ule": lambda w, a, b: a <= b, "umin": lambda w, a, b: min(a, b), "umax": lambda w, a, b: max(a, b), "ite": lambda w, c, a, b: a if c else b,
          "lshr": lambda w, a, b: a >> b if b < w else 0, "shl": lambda w, a, b: a << b if b < w else 0, "uadd_sat": lambda w, a, b: min(a + b, mask(w)), "usub_sat": lambda w, a, b: max(a - b, 0),
          "smin": lambda w, a, b: min(a, b, key=lambda x: x ^ 1 << w - 1), "smax": lambda w, a, b: max(a, b, key=lambda x: x ^ 1 << w - 1)}


def _run(e):
    """The region that a step of a contract runs."""
    return e["child" if e["kind"] == "loop_call" else "callee"]


class Oracle:
    def __init__(self, contract, claim, seed=1, samples=60):
        self.c, self.claim, self.compared = contract, claim, 0
        self.rng = random.Random(seed)
        self.nodes = contract["body"]["nodes"]
        self.phis = contract["body"].get("phis", ())
        self.loop = contract["kind"] == "loop"
        self.carried = [i for i, p in enumerate(self.phis) if not p["affine"]]
        roots = [self.phis[i]["next"] for i in self.carried] + ([contract["body"]["backedge"]] if self.loop else [])
        roots += [x["cond"] for x in contract["exits"]] + [e[k] for e in contract["effects"] for k in ("guard", "value") if k in e]
        said = [getattr(claim, k, ()) for k in ("states", "forms", "names", "cases")]
        roots += [n for n in formula_nodes(said) if type(n) is int and 0 <= n < len(self.nodes)]
        roots += [self.phis[i]["node"] for i in self.carried] if any(name.startswith("state ") for name, _ in self._formulas()) else []
        roots += [e["addr"] for e in contract["effects"] if "addr" in e]
        for p in self._laws():
            if p["law"] == "bit_buffer" and p["count"] in range(len(self.phis)):
                roots += [self.phis[p["count"]][k] for k in ("node", "next")]
        if type(claim) is laws.DeadGuard and claim.what == "node":
            roots.append(claim.index)
        self.roots = list(dict.fromkeys(roots))
        self.turn = fingerprint.Turn(contract, self.roots, samples, seed + 100)
        self.p = self.turn.program
        self.rows = list(self.turn.rows)

    def _formulas(self):
        return [f for x in (self.claim, *getattr(self.claim, "cases", ())) for f in dict(x.get("forms", ()) if isinstance(x, dict) else getattr(x, "forms", ())).items()]

    def _laws(self):
        return [*getattr(self.claim, "states", ()), *(p for c in getattr(self.claim, "cases", ()) for p in c.get("laws", ()))]

    def outcomes(self, rows):
        """({node: value}, did the row meet the contract) for each input."""
        for row, out in zip(rows, self.p.run(rows)):
            at = {**dict(zip(self.roots, map(int, out))), "turn": row[self.p.index["K", 0]] if ("K", 0) in self.p.index else 0}
            yield {**at, **{("next", i): at[self.phis[i]["next"]] for i in self.carried}}, bool(out[-1])

    def walks(self, starts=40, turns=30):
        """Inputs of turns that really follow each other: from the entry, with new data in every turn."""
        index = self.p.index
        first = fingerprint.Program(self.c, [self.phis[i]["init"] for i in self.carried]) if self.carried else None
        for row in self.rows[:starts]:
            row = list(row)
            if first is not None:
                init = first.run([tuple(row[index[k, x]] if (k, x) in index else 0 for k, x, _ in first.atoms)])[0]
                for i, v in zip(self.carried, init):
                    if ("phi", i) in index:
                        row[index["phi", i]] = v
            for k in range(turns if self.loop else 1):
                if ("K", 0) in index:
                    row[index["K", 0]] = k
                (at, ok), = self.outcomes([tuple(row)])
                if not ok:
                    break
                yield tuple(row), at
                if not self.loop or not at[self.c["body"]["backedge"]]:
                    break
                for i in self.carried:
                    if ("phi", i) in index:
                        row[index["phi", i]] = at[self.phis[i]["next"]]
                for a, atom in enumerate(self.p.atoms):
                    if atom[0] in fingerprint.VOLATILE:
                        row[a] = self.turn._value(self.rng, atom, 10, 0)

    # -- laws ------------------------------------------------------------------------------------
    def _moves(self, ids, extra=()):
        """For each input: [(values of these carried values, their next values, everything else)] over the turns that
        go round, all other inputs being equal."""
        widths = [self.nodes[self.phis[i]["node"]]["w"] for i in ids]
        bound = {i: v for i, v in self.claim.bounds}
        where = [self.p.index.get(("phi", i)) for i in ids]
        bases = self.rows[:25] + [row for row, _ in self.walks(8, 5)][:25]
        for row in map(self._allowed, bases):
            tried = [tuple(row[a] if a is not None else 0 for a in where), *extra]
            tried += [tuple(v & mask(w) for w in widths) for v in (0, 1, -1)]
            tried += [tuple(fingerprint.interesting(self.rng, w, 10) for w in widths) for _ in range(8)]
            rows = []
            for vs in tried:
                r = list(row)
                for a, v in zip(where, vs):
                    if a is not None:
                        r[a] = v
                rows.append(tuple(r))
            out = []
            for vs, (at, ok) in zip(tried, self.outcomes(rows)):
                if ok and at[self.c["body"]["backedge"]] and all(v <= bound.get(i, v) for i, v in zip(ids, vs)):
                    out.append((vs, tuple(at[self.phis[i]["next"]] for i in ids), at))
            if out:
                yield out

    def _allowed(self, row):
        """The input with carried values that the claim itself restricts moved to where they are allowed."""
        row, index = list(row), self.p.index
        for i, most in self.claim.bounds:
            if ("phi", i) in index:
                row[index["phi", i]] = min(row[index["phi", i]], most)
        for q in self._laws():
            if q["law"] == "fsm" and q["set"]:
                for i, v in zip(q["states"], self.rng.choice(q["set"])):
                    if ("phi", i) in index:
                        row[index["phi", i]] = v
        return tuple(row)

    def law(self, p, when=()):
        """Why this law cannot be true in the turns where all of `when` hold, or None."""
        ids = tuple(p["states"])
        w = [self.nodes[self.phis[i]["node"]]["w"] for i in ids]
        extra = [tuple(r) for r in p["set"]] if p["law"] == "fsm" else ()
        for points in self._moves(ids, extra):
            points = [x for x in points if all(value(c, x[2]) for c in when)]
            if not points:
                continue
            self.compared += len(points)
            if not getattr(self, "is_" + p["law"])(p, w, points):
                return f"{p['law']} on {list(ids)} is not what happens, for example {points[0][:2]}"
        return None

    def is_lag(self, p, w, points):
        return len({n for _, n, _ in points}) == 1

    def is_reduce(self, p, w, points):
        op, m, high = p["op"], mask(w[0]), 1 << w[0] - 1
        sn = [(s, n) for (s,), (n,), _ in points]
        if op in ("smin", "smax"):  # signed order is unsigned order with the top bit flipped
            sn, op = [(s ^ high, n ^ high) for s, n in sn], "u" + op[1:]
        low, top = min(n for _, n in sn), max(n for _, n in sn)
        every, some = m, 0
        for _, n in sn:
            every, some = every & n, some | n
        if op == "add":
            return len({n - s & m for s, n in sn}) == 1
        if op == "xor":
            return len({n ^ s for s, n in sn}) == 1
        if op == "or":
            return all(n == s | every for s, n in sn)
        if op == "and":
            return all(n == s & some for s, n in sn)
        if op == "umin":
            return all(n == min(s, top) for s, n in sn)
        if op == "umax":
            return all(n == max(s, low) for s, n in sn)
        if op == "mul":
            odd = [n * pow(s, -1, m + 1) & m for s, n in sn if s & 1]
            return not odd or all(n == s * odd[0] & m for s, n in sn)
        if op == "uadd_sat":
            free = [n - s for s, n in sn if n < m]
            return not free or free[0] >= 0 and all(n == min(s + free[0], m) for s, n in sn)
        if op == "usub_sat":
            free = [s - n for s, n in sn if n]
            return not free or free[0] >= 0 and all(n == max(s - free[0], 0) for s, n in sn)
        return False

    def is_affine(self, p, w, points):
        m = mask(w[0])
        if "matrix" in p:
            rests = {tuple(n - sum(a * x for a, x in zip(row, s)) & m for n, row in zip(ns, p["matrix"])) for s, ns, _ in points}
            return len(rests) == 1
        sn = [(s, n) for (s,), (n,), _ in points]
        for _, factor in p["cases"]:
            if type(factor) is int:
                if len({n - factor * s & m for s, n in sn}) == 1:
                    return True
                continue
            pair = next(((s - t & m, n - u & m) for s, n in sn for t, u in sn if (s - t) & 1), None)
            if pair is None:
                return True
            a = pair[1] * pow(pair[0], -1, m + 1) & m
            if len({n - a * s & m for s, n in sn}) == 1:
                return True
        return False

    def is_bitwise(self, p, w, points):
        for j in range(w[0]):
            seen = {}
            for (s,), (n,), _ in points:
                if seen.setdefault(s >> j & 1, n >> j & 1) != n >> j & 1:
                    return False
        return True

    def is_gf2(self, p, w, points):
        rests = set()
        for ss, ns, _ in points:
            s = n = at = 0
            for x, y, k in zip(ss, ns, w):
                s, n, at = s | x << at, n | y << at, at + k
            for j, c in enumerate(p["columns"]):
                n ^= c if s >> j & 1 else 0
            rests.add(n)
        return len(rests) == 1

    def is_fsm(self, p, w, points):
        rows = [tuple(r) for r in p["set"]]
        for s, n, at in points:
            if s in rows:
                if n not in rows:
                    return False
                if "input" in p:
                    to = p["next"][rows.index(s)][value(p["input"], at)]
                    if to < 0 or rows[to] != n:
                        return False
        return True

    def is_rounds(self, p, w, points):
        m, k = mask(w[0]), w[0]
        for s, n, at in points:
            r = list(s)
            for op, d, x in p["steps"]:
                if op == "rot":
                    r[d] = (r[d] << x | r[d] >> k - x) & m
                else:
                    y = value(x, at) if op.endswith("in") else r[x]
                    r[d] = r[d] ^ y if op[:3] == "xor" else r[d] + (y if op[:3] == "add" else -y) & m
            if tuple(r[j] for j in p["out"]) != n:
                return False
        return True

    def is_carry(self, p, w, points):
        e = self.c["effects"][p["store"]]
        bits = 8 * e["bytes"]
        for _, (n,), at in points:
            total = value(p["total"], at) & mask(2 * bits)
            high = total >> bits
            if at[e["guard"]] and total & mask(bits) != at[e["value"]] or (-high if p.get("minus") else high) & mask(min(w[0], bits)) != n:
                return False
        return True

    def is_iterate(self, p, w, points):
        then = {}
        return all(then.setdefault((s, at["turn"]), n) == n for s, n, at in points)

    def is_bit_buffer(self, p, w, points):
        w, j = w[0], p["count"]
        size = self.nodes[self.phis[j]["node"]]["w"]
        place = (lambda x: x % w) if p.get("wrap") else (lambda x: x)
        for s, n, at in points:
            register, count = s[0], at[self.phis[j]["node"]]
            for step in p["steps"]:
                if "take" in step:
                    k = value(step["take"], at)
                    if p["order"] != "msb_right":
                        k_ = min(place(k), w)
                        register = register >> k_ if p["order"] == "lsb" else register << k_ & mask(w)
                    count = count - k & mask(size)
                elif "when" not in step or value(step["when"], at):
                    k, v = value(step["bits"], at), value(step["value"], at)
                    if p["order"] == "msb_right":
                        register = (register << min(place(k), w) | v) & mask(w)
                    else:
                        at_ = count if p["order"] == "lsb" else w - count - k & mask(max(w, size))
                        register = (register | v << min(place(at_), w)) & mask(w)
                    count = count + k & mask(size)
            if register != n[0] or count != at[self.phis[j]["next"]]:
                return False
        return True

    # -- whole claims ----------------------------------------------------------------------------
    def _becomes(self, i, said, at, states):
        """The next value of a carried value, if `said` is its formula: next to a law, that is what the law leaves open."""
        p, size = next((p for p in states if i in p["states"]), {"law": "lag", "states": [i]}), lambda j: self.nodes[self.phis[j]["node"]]["w"]
        now, k, w = [at[self.phis[j]["node"]] for j in p["states"]], p["states"].index(i), size(i)
        if p["law"] in ("lag", "iterate", "fsm"):
            return said
        if p["law"] == "reduce":
            return value([p["op"], w, ["const", w, now[0]], ["const", w, said]], at)
        if "matrix" in p:
            return said + sum(a * x for a, x in zip(p["matrix"][k], now)) & mask(w)
        if p["law"] == "gf2":
            starts, moved = [0, *itertools.accumulate(map(size, p["states"]))], 0
            for x, start in zip(now, starts):
                for j in range(x.bit_length()):
                    moved ^= p["columns"][start + j] if x >> j & 1 else 0
            return said ^ moved >> starts[k] & mask(w)
        raise NotKnown(p["law"])

    def _forms(self, forms, at, states=()):
        """What the formulas of a claim say about one turn: the first one that is wrong. `states`: the laws they stand next to."""
        effects, exits, c = self.c["effects"], self.c["exits"], self.c
        stay = lambda i: not any(at[x["cond"]] for x in exits if x["ord"] < i)  # noqa: E731
        for name, f in dict(forms).items():
            what, _, i = name.partition(" ")
            if what not in ("state", "exit", "guard", "value", "address") or not i.isdigit():
                continue
            i = int(i)
            if what == "state":
                node, there = self.phis[i]["next"], at[c["body"]["backedge"]]
            elif what == "exit":
                node, there = exits[i]["cond"], stay(exits[i]["ord"])
            else:
                e = effects[i]
                node, there = e.get({"guard": "guard", "value": "value", "address": "addr"}[what]), stay(e["ord"]) and (what == "guard" or at[e["guard"]])
            if there and node in at:
                try:
                    got = value(f, at)
                    got = got if what != "state" else self._becomes(i, got, at, states)
                except NotKnown:
                    continue
                self.compared += 1
                if got != at[node]:
                    return f"{name} is {at[node]}, the formula gives {got}"
        return None

    def _cases(self):
        """Every turn is in one case, and what that case says is what happens."""
        claim, met = self.claim, set()
        rows = [row for row, _ in self.walks(20, 10)] + self.rows
        for at, ok in self.outcomes(rows):
            if not ok:
                continue
            self.compared += 1
            held = [i for i, c in enumerate(claim.cases) if all(value(x, at) for x in c["when"])]
            if not held or len(held) > 1 and not claim.ordered:
                return f"a turn is in the cases {held}"
            met.add(held[0])
            why = self._forms(claim.cases[held[0]].get("forms", ()), at, claim.cases[held[0]].get("laws", ()))
            if why:
                return f"case {held[0]}: {why}"
        for i, c in enumerate(claim.cases):
            for p in c.get("laws", ()):
                why = self.law(p, [*c["when"], *(["not", 1, x] for d in claim.cases[:i] if claim.ordered for x in d["when"][:1] if len(d["when"]) == 1)])
                if why:
                    return f"case {i}: {why}"
        return None

    def contradiction(self):
        """What a sample shows to be wrong with the claim, or None."""
        claim = self.claim
        if type(claim) is laws.Cover:
            return self._cover()
        if type(claim) is laws.DeadGuard:
            n = {"exit": lambda i: self.c["exits"][i]["cond"], "effect": lambda i: self.c["effects"][i]["guard"], "node": lambda i: i}[claim.what](claim.index)
            for _, at in self.walks():
                self.compared += 1
                if at[n] != claim.value:
                    return f"{claim.what} {claim.index} can be {at[n]}"
            return None
        if type(claim) is cases.PiecewiseLaw:
            return self._cases()
        for p in claim.states:
            why = self.law(p)
            if why:
                return why
        for _, at in self.walks(20, 10) if claim.forms else ():
            why = self._forms(claim.forms, at, claim.states)
            if why:
                return why
        start = {i: at for i, at in claim.bounds}
        if start:
            for row, _ in self.walks():
                now = {i: row[self.p.index["phi", i]] for i in start if ("phi", i) in self.p.index}
                if row[self.p.index["K", 0]] == 0 and any(v > start[i] for i, v in now.items()):
                    break  # the claim asks for a start below the bound
                if any(v > start[i] for i, v in now.items()):
                    return "a carried value exceeds its bound"
        return None

    def _cover(self):
        claim, leaves = self.claim, list(self.claim.leaves)
        p = fingerprint.Program(self.c, [claim.root], given=leaves)
        widths, w = [self.nodes[i]["w"] for i in leaves], self.nodes[claim.root]["w"]
        if any(kind != "node" for kind, _, _ in p.atoms):
            return "something else enters"
        for j in range(120):
            row = [fingerprint.interesting(self.rng, k, j) for k in widths]
            if j % 5 == 4:
                row = [row[0] + self.rng.choice((0, 0, 1, -1)) & mask(k) for k in widths]
            b = Builder()
            try:
                want = isa.SPECS[claim.op](b, w, [b.const(k, v) for k, v in zip(widths, row)], **claim.params)
            except (isa.Misfit, TypeError, ValueError, IndexError, AttributeError):
                return "the instruction does not take that"
            got = p.run([tuple(row[leaves.index(x)] for _, x, _ in p.atoms)])[0][0]
            self.compared += 1
            if want.w != w or want.val != got:
                return f"for {row} the code gives {got}, the instruction {want.val}"
        return None


def differs(a, b, seed=1):
    """(what a sample shows to be different between two contracts of functions, comparisons)."""
    rng, done = random.Random(seed), 0
    real = [[i for i, r in enumerate(c["footprint"]["ranges"]) if r["kind"] != "lut"] for c in (a, b)]  # loads from constant tables are arithmetic
    if real[0] or real[1]:  # same loads and stores in the same order, or no comparison is possible
        kinds = [[(c["effects"][i]["kind"], c["effects"][i].get("bytes")) for i in some] for c, some in zip((a, b), real)]
        if kinds[0] != kinds[1] or len(a["exits"]) != len(b["exits"]):
            return None, 0
        keys = ("guard", "addr", "value", "len", "dst", "src")

        def roots(c, some):
            return [x["cond"] for x in c["exits"]] + [n for x in c["exits"] for n in x.get("values", ())] + [c["effects"][i][k] for i in some for k in keys if k in c["effects"][i]]
        s, t = fingerprint.Turn(a, roots(a, real[0]), 200, seed), fingerprint.Program(b, roots(b, real[1]))
        same = {**dict(zip(real[1], real[0])), None: None}
        where = [s.program.index.get((k, same.get(i) if k in fingerprint.FROM_EFFECTS else i)) for k, i, _ in t.atoms]
        n, first = len(a["exits"]), [i for i, x in enumerate(a["exits"]) for _ in x.get("values", ())]
        blank = [i for i, (k, *_) in enumerate(s.program.atoms) if k in ("undef", "float")]  # may be anything: what depends on it is not compared
        other = [tuple(~v & mask(s.program.atoms[i][2]) if i in blank else v for i, v in enumerate(row)) for row in s.rows]
        for row, x, z in zip(s.rows, s.outputs(s.rows), s.outputs(other)):
            y, = t.run([tuple(row[j] if j is not None else 0 for j in where)])
            done += 1
            if tuple(map(int, x[:n])) != tuple(map(int, y[:n])):
                return "another way out", done
            y = [p if p != q else r for p, q, r in zip(x, z, y)]
            if any(x[i] and x[n + j] != y[n + j] for j, i in enumerate(first)):
                return "another result", done
            at = n + len(first)
            for i in real[0]:
                e = [k for k in keys if k in a["effects"][i]]
                here, there = dict(zip(e, x[at:])), dict(zip(e, y[at:]))
                at += len(e)
                if here["guard"] != there["guard"] or here["guard"] and here != there:
                    return "another access", done
        return None, done
    widths = [v["w"] for v in a["args"]]
    rows = [tuple(fingerprint.interesting(rng, w, j) for w in widths) for j in range(60)]
    if len(widths) == 1 and widths[0] <= 8:
        rows = [(v,) for v in range(1 << widths[0])]
    for row in rows:
        try:
            x, y = verify.run_concrete(a, row, {}), verify.run_concrete(b, row, {})
        except (KeyError, verify.Unsupported):
            continue
        done += 1
        if (x is None) != (y is None) or x is not None and any(p is not None and p != q for p, q in zip(x, y)):
            return f"for {row}: {x} and {y}", done
    return None, done


# -- wrong claims --------------------------------------------------------------------------------

OPS = ("add", "xor", "or", "and", "umin", "umax", "smin", "smax", "mul", "uadd_sat", "usub_sat")


def _flip(rng, v, w):
    return v ^ 1 << rng.randrange(max(1, w))


def _other_formula(rng, f):
    """A formula with a constant or an operator changed, or one more than before."""
    f = copy.deepcopy(f)
    inner = [x for x in _formulas(f) if x[0] in ("const", "add", "sub", "and", "or", "xor", "eq", "ne", "ult", "ule", "umin", "umax", "lshr", "shl") and type(x[1]) is int]
    if not inner:
        return None
    x = rng.choice(inner)
    if x[0] == "const":
        x[2] = _flip(rng, x[2], min(x[1], 8))
    else:
        twist = {"add": "sub", "sub": "add", "and": "or", "or": "and", "xor": "or", "eq": "ne", "ne": "eq", "ult": "ule", "ule": "ult", "umin": "umax", "umax": "umin", "lshr": "shl", "shl": "lshr"}
        x[0] = twist[x[0]]
    return f


def _formulas(f):
    if isinstance(f, list) and f and isinstance(f[0], str):
        yield f
    for y in f if isinstance(f, list) else ():
        yield from _formulas(y)


def _listed(x):
    return {k: _listed(v) for k, v in x.items()} if isinstance(x, dict) else [_listed(y) for y in x] if isinstance(x, (list, tuple)) else x


def _bit_buffer(contract, p, rng):
    """One thing in a bit buffer changed, in place. What was done."""
    steps, how = p["steps"], rng.choice(("amount", "amount", "order", "step", "refill", "count"))
    step = rng.choice(steps)
    key = "take" if "take" in step else "bits"
    w = contract["body"]["nodes"][contract["body"]["phis"][p["count"]]["node"]]["w"]
    if how == "refill" and "when" in step:
        step["when"] = ["not", 1, step["when"]]
        return "refill condition"
    if how == "order":
        p["order"] = rng.choice([x for x in ("lsb", "msb", "msb_right") if x != p["order"]])
        return "order"
    if how == "step" and len(steps) > 1:
        steps.remove(step)
        return "step left out"
    if how == "count" and len(contract["body"]["phis"]) > 2:
        i = rng.choice([i for i in range(len(contract["body"]["phis"])) if i not in (p["count"], p["states"][0])])
        p["count"], p["states"] = i, [p["states"][0], *([] if contract["body"]["phis"][i]["affine"] else [i])]
        return "other count"
    size = step[key][1] if step[key][0] == "const" else contract["body"]["nodes"][step[key][1]]["w"] if step[key][0] == "node" else w
    step[key] = [rng.choice(("add", "sub")), size, step[key], ["const", size, 1]]
    return "off by one"


def _damaged_cases(contract, claim, rng, count):
    nodes, bits = contract["body"]["nodes"], [i for i, n in enumerate(contract["body"]["nodes"]) if n["w"] == 1 and n["op"] != "const"]
    for k in range(count + 4):
        some = [_listed({**c, "forms": dict(c.get("forms", ()))}) for c in claim.cases]  # pairs, where the claim comes from JSON
        c, ordered, names, how = rng.choice(some), claim.ordered, claim.names, ("dropped", "flipped", "condition gone", "swapped", "other condition", "formula", "formula", "bit buffer", "order", "name")[k % 10]
        if how == "dropped":
            some.remove(c)
        elif how == "flipped" and c["when"]:
            i = rng.randrange(len(c["when"]))
            c["when"][i] = ["not", 1, c["when"][i]]
        elif how == "condition gone" and c["when"]:
            c["when"].pop(rng.randrange(len(c["when"])))
        elif how == "swapped":
            other = rng.choice([x for x in some if x is not c])
            c["when"], other["when"] = other["when"], c["when"]
            if c.get("forms") == other.get("forms") and c.get("laws") == other.get("laws"):
                continue
        elif how == "other condition" and c["when"] and bits:
            c["when"][rng.randrange(len(c["when"]))] = ["node", rng.choice(bits)]
        elif how == "formula":
            forms = [(x, key) for x in some for key in x.get("forms", ())]
            if not forms:
                continue
            x, key = rng.choice(forms)
            bad = _other_formula(rng, x["forms"][key])
            if bad is None:
                continue
            x["forms"][key] = bad
        elif how == "bit buffer":
            buffers = [p for x in some for p in x.get("laws", ()) if p["law"] == "bit_buffer"]
            if not buffers:
                continue
            how += ": " + _bit_buffer(contract, rng.choice(buffers), rng)
        elif how == "order" and ordered:
            ordered = False
        elif how == "name" and names:
            continue  # a name claims nothing: what is said with it does
        else:
            continue
        yield f"cases: {how}", cases.PiecewiseLaw(tuple(some), ordered, claim.bounds, names)


def _damaged_parts(contract, claim, rng, others):
    """The parts of a composed claim: one left out, two swapped, or one with a wrong claim about it."""
    parts = list(claim.parts)
    i = rng.randrange(len(parts))
    yield "parts: one left out", cases.CompositionalLaw(claim.outer, tuple(parts[:i] + parts[i + 1:])), "a part is missing"
    calls = [j for j, e in enumerate(contract["effects"]) if e["kind"] in schema.CALLS and j not in dict(parts)]
    if calls:
        yield "parts: about another step", cases.CompositionalLaw(claim.outer, (*parts[:i], (rng.choice(calls), parts[i][1]), *parts[i + 1:])), "a part is missing"
    child = others.get(_run(contract["effects"][parts[i][0]]))
    for what, bad in damaged(child, parts[i][1], rng, 3, others) if child is not None else ():
        yield f"parts: {what}", cases.CompositionalLaw(claim.outer, (*parts[:i], (parts[i][0], bad), *parts[i + 1:])), None


def damaged(contract, claim, rng, count=6, others=None):
    """Versions of a proved claim with one thing changed, as (what was done, claim)."""
    out = []
    if type(claim) is cases.PiecewiseLaw:
        return list(_damaged_cases(contract, claim, rng, count))
    if type(claim) is cases.CompositionalLaw:
        return [(what, cases.CompositionalLaw(bad, claim.parts)) for what, bad in damaged(contract, claim.outer, rng, count)] + [x[:2] for x in _damaged_parts(contract, claim, rng, others or {})]
    if type(claim) is laws.Law:
        for _ in range(count if claim.states else 0):
            states = copy.deepcopy(list(claim.states))
            p = rng.choice(states)
            law, w = p["law"], contract["body"]["nodes"][contract["body"]["phis"][p["states"][0]]["node"]]["w"]
            if law == "reduce":
                p["op"] = rng.choice([op for op in OPS if op != p["op"]])
                what = "operator"
            elif law == "affine" and "matrix" in p:
                row = rng.choice(p["matrix"])
                row[rng.randrange(len(row))] += 1
                what = "matrix entry"
            elif law == "affine" and type(p["cases"][0][1]) is int:
                case = rng.choice([c for c in p["cases"] if type(c[1]) is int])
                case[1] = rng.choice((_flip(rng, case[1], w), case[1] + 1 & mask(w)))
                what = "factor"
            elif law == "gf2":
                j = rng.randrange(len(p["columns"]))
                p["columns"][j] = _flip(rng, p["columns"][j], len(p["columns"]))
                what = "matrix bit"
            elif law == "fsm" and "next" in p and rng.random() < 0.6 and len(p["set"]) > 1:
                row = rng.choice(p["next"])
                j = rng.randrange(len(row))
                row[j] = rng.choice([k for k in range(-1, len(p["set"])) if k != row[j]])
                what = "transition"
            elif law == "fsm":
                p["set"].pop(rng.randrange(len(p["set"])))
                p.pop("next", None), p.pop("input", None)
                what = "missing state"
            elif law == "rounds":
                s = rng.choice(p["steps"])
                if s[0] == "rot":
                    s[2] = s[2] % (w - 1) + 1
                elif type(s[2]) is int:
                    s[0] = rng.choice([op for op in ("add", "sub", "xor") if op != s[0]])
                else:
                    s[0] = "xor in" if s[0] == "add in" else "add in"
                what = "step"
            elif law == "carry":
                p["minus"], what = not p.get("minus"), "sign"
            elif law == "bit_buffer":
                q = _listed(p)
                what = _bit_buffer(contract, q, rng)
                p.clear()
                p.update(q)
            else:  # lag, bitwise, iterate: claim something stronger
                p.clear()
                p.update(law="reduce", states=list(claim.states[states.index(p)]["states"][:1]), op=rng.choice(OPS))
                what = "another law"
            out.append((f"{law}: {what}", laws.Law(tuple(states), claim.forms, claim.bounds)))
        if claim.bounds:
            out.append(("bound", laws.Law(claim.states, claim.forms, tuple((i, v // 2) for i, v in claim.bounds))))
    elif type(claim) is laws.Cover:
        for _ in range(count):
            params, leaves, op = copy.deepcopy(claim.params), tuple(claim.leaves), claim.op
            key = rng.choice([*params, "op"] + (["order"] if len(leaves) == 2 else []))
            if key == "op":
                op = rng.choice([o for o in isa.SPECS if o != op])
            elif key == "order":
                leaves = leaves[::-1]
            elif isinstance(params[key], list):
                j = rng.randrange(len(params[key]))
                params[key][j] = _flip(rng, params[key][j], 6)
            elif params[key] in ("low", "high"):
                params[key] = {"low": "high", "high": "low"}[params[key]]
            elif isinstance(params[key], bool):
                params[key] = not params[key]
            else:
                params[key] = rng.choice((params[key] + 1, params[key] ^ 1 << rng.randrange(max(1, params[key].bit_length()))))
            out.append((f"cover: {key if key in ('op', 'order') else 'constant'}", laws.Cover(claim.root, leaves, op, params)))
    elif type(claim) is laws.DeadGuard:
        out.append(("guard: other value", laws.DeadGuard(claim.what, claim.index, 1 - claim.value)))
        size = {"exit": len(contract["exits"]), "effect": len(contract["effects"]), "node": len(contract["body"]["nodes"])}[claim.what]
        for _ in range(count - 1):
            i = rng.randrange(size)
            if claim.what != "node" or contract["body"]["nodes"][i]["w"] == 1:
                out.append(("guard: another one", laws.DeadGuard(claim.what, i, claim.value)))
    elif type(claim) is hacks.SameAs:
        for _ in range(count):
            c = copy.deepcopy(claim.contract)
            nodes, tables = c["body"]["nodes"], [g for g in c.get("globals", ()) if g.get("bytes") and g["immutable"]]
            consts = [n for n in nodes if n["op"] == "const" and n["w"] > 1]
            twist = {"add": "sub", "sub": "add", "and": "or", "or": "and", "xor": "or", "ult": "ule", "ule": "ult", "eq": "ne", "ne": "eq", "ugt": "uge", "shl": "lshr", "lshr": "shl"}
            ops = [n for n in nodes if n["op"] in twist]
            how = rng.choice(["const"] * bool(consts) + ["op"] * bool(ops) + ["table"] * bool(tables))
            if how == "const":
                n = rng.choice(consts)
                n["v"] = str(_flip(rng, int(n["v"]), min(n["w"], 8)))
            elif how == "op":
                n = rng.choice(ops)
                n["op"] = twist[n["op"]]
                n.pop("f", None)
            else:
                g = rng.choice(tables)
                data = bytearray.fromhex(g["bytes"])
                data[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
                g["bytes"] = data.hex()
            out.append((f"same as: {how}", hacks.SameAs(c)))
    return out


def tampered(contract, rng):
    """Wrong versions of a contract with calls, inlined calls or a fallback exit, as (what was done, contract)."""
    out, nodes = [], contract["body"]["nodes"]

    def change(what, fn):
        c = copy.deepcopy(contract)
        if fn(c) is not False:
            out.append((what, c))

    def without_exit(i, whole=False):
        def fn(c):
            c["exits"].pop(i)
            if "returns" in c:
                c["returns"] = [j for j, x in enumerate(c["exits"]) if x["target_kind"] == "return"]
            if whole:
                c.update(region_mode="full", has_fallback_exit=False)
                c.pop("fallback"), c.pop("fallback_guard")
                for r in c["accounting"]["roles"]:
                    r[1] = "panic_path" if r[1] == "fallback_path" else r[1]
        return fn

    def other_condition(i):
        def fn(c):
            known = [n for n, x in enumerate(nodes) if x["w"] == 1 and x["op"] != "const" and n != c["exits"][i]["cond"]]
            if not known:
                return False
            was, c["exits"][i]["cond"] = c["exits"][i]["cond"], rng.choice(known)
            if "fallback_guard" in c:
                c["fallback_guard"] = [c["exits"][j]["cond"] for j in c["fallback"]["exits"]]
            return was is not None
        return fn

    calls = [i for i, e in enumerate(contract["effects"]) if e["kind"] == "fn_call"]
    for i in calls[:3]:
        e = contract["effects"][i]

        def silent(c, i=i, key="writes"):
            if not c["effects"][i][key]:
                return False
            c["effects"][i][key] = []
            if key == "writes":  # as if the plugin had never seen the store
                deps = [dict(d, stores=[s for s in d["stores"] if s != i]) for d in c["footprint"]["dependences"]]
                c["footprint"]["dependences"] = [d for d in deps if d["stores"]]
        change("call: writes left out", silent)
        change("call: reads left out", lambda c, i=i: silent(c, i, "reads"))
        change("call: other function", lambda c, i=i: c["effects"][i].update(callee="nowhere#fn"))
        change("call: results left out", lambda c, i=i: False if not c["effects"][i]["returns"] else c["effects"][i].update(returns=[]))
        if e["can_panic"]:
            change("call: said not to panic", lambda c, i=i: c["effects"][i].update(can_panic=False, selectors=[], exits=e["exits"][:1]))
        change("call: dropped", lambda c, i=i: (c["effects"].pop(i), c["footprint"]["ranges"].pop(i)) and None)
    for i, x in enumerate(contract["exits"]):
        if "in_call" in x:
            change("panic in a call: dropped", without_exit(i))
            change("panic in a call: an ordinary exit", lambda c, i=i: c["exits"][i].update(target_kind="normal" if c["kind"] == "loop" else "return"))
    if contract["metadata"].get("inlined_calls"):
        change("inlined call: not mentioned", lambda c: c["metadata"].update(inlined_calls=[]))
        first = contract["metadata"]["inlined_calls"][0]["inst"]
        acted = [i for i, e in enumerate(contract["effects"]) if e["inst"] == first and e["kind"] == "store"]
        if acted:
            change("inlined call: called pure", lambda c: c["accounting"]["roles"][first].__setitem__(1, "hint"))
    if schema.guarded(contract):
        for i in contract["fallback"]["exits"]:
            change("fast path: exit dropped", without_exit(i, whole=True))
            change("fast path: other condition", other_condition(i))
            change("fast path: an ordinary exit", lambda c, i=i: c["exits"][i].update(target_kind="normal" if c["kind"] == "loop" else "return"))
        change("fast path: said to be whole", lambda c: c.update(region_mode="full"))

        def silently(c):
            c["region_mode"] = "full"
            for k in ("fallback", "fallback_guard", "has_fallback_exit"):
                del c[k]
        change("fast path: every sign of it removed", silently)
        change("fast path: guard not the one of the exit", lambda c: c.update(fallback_guard=[(n + 1) % len(nodes) for n in c["fallback_guard"]]))
    return out


def harmless(contract, bad, seed=1):
    """Does a contract with one exit gone, or with another condition for one exit, still say the same? That is so if the
    exit is never taken, or if both conditions are always equal. (proved, what a sample shows against it, samples)"""
    was, now = contract["exits"], bad["exits"]
    if {k: v for k, v in bad.items() if k not in ("exits", "returns", "fallback_guard")} != {k: v for k, v in contract.items() if k not in ("exits", "returns", "fallback_guard")}:
        return False, None, 0
    i = next((i for i, (x, y) in enumerate(zip(was, now)) if x != y), len(now))
    if now == was[:i] + was[i + 1:]:
        old, new = was[i]["cond"], None
    elif len(was) == len(now) and was[i + 1:] == now[i + 1:] and dict(was[i], cond=None) == dict(now[i], cond=None):
        old, new = was[i]["cond"], now[i]["cond"]
    else:
        return False, None, 0
    if old is None:
        return False, None, 0
    region, step, hyps, _ = laws._any_turn(contract)
    b = region.b
    x, y = (region.value(n, step.memo, region.frame) if n is not None else b.const(0, 1) for n in (old, new))
    proved = verify.prove(b, hyps, b.eq(x, y), verify.Stats()) or solvers.refute(solvers.smtlib([*hyps, b.xor(x, y)], True), verify.TIMEOUT_MS) == "unsat"  # it costs little to ask in the other way too
    o = Oracle(contract, laws.DeadGuard("exit", i) if new is None else laws.DeadGuard("node", new), seed)
    for _, at in o.walks():
        o.compared += 1
        if at[old] != (at[new] if new is not None else 0):
            return proved, f"exit {i} is taken in one of them only", o.compared
    return proved, None, o.compared


def accepts(contract, others):
    """Does a contract get past the schema, its own check, and the comparison with the regions it refers to?"""
    from .region import RegionContract
    try:
        return RegionContract(contract, None, {k: RegionContract(c) for k, c in others.items()}).check().ok
    except (schema.SchemaError, KeyError, IndexError, TypeError, ValueError, verify.Unsupported):
        return False


def used(claim, summary, parts=lambda i, x: x):
    """The claim without the formulas that the checker dropped: they are hints, and nobody was told that they are true."""
    if type(claim) is cases.CompositionalLaw:
        return cases.CompositionalLaw(used(claim.outer, summary), tuple((i, parts(i, x)) for i, x in claim.parts))
    kept = lambda forms, out: tuple((k, f) for k, f in dict(forms).items() if "proved_formula" in out.get(k, ()))  # noqa: E731
    if type(claim) is laws.Law:
        return laws.Law(claim.states, kept(claim.forms, summary.get("outputs", {})), claim.bounds)
    if type(claim) is cases.PiecewiseLaw:
        return cases.PiecewiseLaw(tuple({**c, "forms": kept(c.get("forms", ()), b["outputs"])} for c, b in zip(claim.cases, summary["branches"])), claim.ordered, claim.bounds, claim.names)
    return claim


def bare(claim):
    """The claim without any formula that it suggests."""
    inner = claim.outer if type(claim) is cases.CompositionalLaw else claim
    return used(claim, {"branches": [{"outputs": {}} for _ in getattr(inner, "cases", ())]}, lambda i, x: bare(x))


def audit(contract, claim, seed=1, others=None):
    """{'again': could it be proved once more in the time given, 'compared': samples, 'wrong': what they show about the proved claim or None, 'damaged': [(what was done, did
    the gate accept it, what samples show)]}. `others`: the contracts of the regions that this one runs. The claims of claims.py have judges of
    their own, in their tests. Inside a composed claim they are proved again here, and the samples are about everything around them."""
    from .region import RegionContract
    others = others or {}
    needed = {i for i, e in enumerate(contract["effects"]) if e["kind"] in schema.CALLS}

    def judge(x, c=contract):
        if type(x) is hacks.SameAs:
            return differs(c, x.contract, seed)
        if type(x) is hacks.Named or type(x) in claims.ALL:
            return None, 0
        if type(x) is cases.CompositionalLaw:
            parts = dict(x.parts)
            if c is contract and not set(parts) <= needed:
                return "no region runs there", 0
            shown, n = judge(x.outer, c)
            for i, inner in x.parts if shown is None else ():
                shown, k = judge(inner, others[_run(c["effects"][i])])
                n += k
                if shown is not None:
                    return f"part {i}: {shown}", n
            return shown, n
        o = Oracle(c, x, seed)
        return o.contradiction(), o.compared
    known = {}
    known.update({k: RegionContract(x, None, known) for k, x in others.items()})
    region = RegionContract(contract, None, known)

    def asked(x, at=region):
        """(did the gate accept it, the claim as it was accepted)"""
        if type(x) in (laws.Law, cases.PiecewiseLaw, cases.CompositionalLaw, hacks.SameAs, *claims.ALL):
            r = hacks.gate(at, hacks.Candidate("audit", x))
            return r.proved, used(x, r.summary, lambda i, inner: asked(inner, known[_run(at.contract["effects"][i])].settled())[1]) if r.proved else x
        return laws.check(at.contract, x).ok, x
    again, claimed = asked(claim)
    wrong, compared = judge(claimed if again else bare(claim))
    rows = []
    for what, bad in damaged(contract, claim, random.Random(json.dumps([seed, contract["metadata"]["region_id"]])), 6, others):
        accepted, bad = asked(bad)
        try:
            shown = judge(bad)[0]
        except (KeyError, IndexError, ValueError, TypeError, ZeroDivisionError, OverflowError, schema.SchemaError, verify.Unsupported) as e:
            shown = f"makes no sense: {e!r}"
        rows.append((what, accepted, shown))
    return {"again": again, "compared": compared, "wrong": wrong, "damaged": rows}
