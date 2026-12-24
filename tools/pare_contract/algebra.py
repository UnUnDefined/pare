"""Universal loop algebra: guesses a law for every carried value of a loop.

Nothing here is trusted. The loop body runs on made-up integers (fingerprint.py), the numbers suggest which
of the laws in laws.py each carried value could follow, and the result is a `laws.Law` for the gate. No
name, no source text and no list of known algorithms is involved: only how the next value reacts when the
last one, or the data, changes.

A guess that a sample contradicts is never made, so no true law of a kind tried here is missed because of
samples; it can be missed because its constants were not found. See `LoopAlgebra` for the plug-in.
"""
import random

from . import bits, fingerprint, laws
from .hacks import Candidate, RegionHack
from .terms import evaluate_all, mask, signed, spelled_once
from .verify import Unsupported, _closure, trial

GUESSES = 4  # laws for one loop that the gate may turn down
LARGE = 2000  # nodes. The largest loop that was ever found to follow a law has 987
OPS = {
    "add": lambda a, b, w: a + b & mask(w), "or": lambda a, b, w: a | b, "and": lambda a, b, w: a & b, "xor": lambda a, b, w: a ^ b,
    "umin": lambda a, b, w: min(a, b), "umax": lambda a, b, w: max(a, b), "mul": lambda a, b, w: a * b & mask(w),
    "smin": lambda a, b, w: min(a, b, key=lambda v: v ^ 1 << w - 1), "smax": lambda a, b, w: max(a, b, key=lambda v: v ^ 1 << w - 1),
    "uadd_sat": lambda a, b, w: min(a + b, mask(w)),
}


class Samples:
    """Next values on inputs that meet every condition of the contract and make the loop go round again.

    With `free`, every comparison in the loop is an input of its own that can come out either way. That is more
    than can really happen, so fewer laws fit, but none is missed because some branch was never sampled."""

    def __init__(self, contract, rows=40, free=False):
        body = contract["body"]
        self.c, self.nodes, self.phis = contract, body["nodes"], body["phis"]
        self.carried = [i for i, p in enumerate(self.phis) if not p["affine"]]
        self.at = {i: j for j, i in enumerate(self.carried)}
        self.width = {i: self.nodes[self.phis[i]["node"]]["w"] for i in self.carried}
        roots = [self.phis[i]["next"] for i in self.carried]
        if free:
            tests = [i for i, n in enumerate(self.nodes) if n["w"] == 1 and "a" in n and self.nodes[n["a"][0]]["w"] > 1]
            self.program = fingerprint.Program(contract, roots, given=tests)
            self.rows, self.met = [], False
        else:
            turn = fingerprint.Turn(contract, [*roots, body["backedge"]], rows, tried=trial(contract))
            self.program = turn.program
            self.rows = [r for r, out in zip(turn.rows, turn.outputs(turn.rows)) if out[-2]]
            self.met = bool(self.rows)
        self.atoms, self.moved = self.program.atoms, None
        if not self.met:  # no input found that goes round again: any input will do, the gate decides
            rng = random.Random(3)
            self.rows = [tuple(fingerprint.interesting(rng, w, 10) for _, _, w in self.atoms) for _ in range(rows if free else 12)]

    def run(self, rows):
        return self.program.run(rows)

    def vary(self, i, values, rows):
        at = self.program.index["phi", i]
        return [row[:at] + (v,) + row[at + 1:] for row in rows for v in values]

    def _valid(self, out):
        return not self.met or bool(out[-1] and out[-2])

    def with_state(self, i, values, rows=None):
        """For each row, the outputs with carried value i set to each value: a list of lists."""
        rows, n = self.rows if rows is None else rows, len(values)
        if ("phi", i) not in self.program.index:
            return [[out] * n for out in self.run(rows)]
        out = self.run(self.vary(i, values, rows))
        return [out[k * n:k * n + n] for k in range(len(rows))]

    def needs(self, i):
        """The carried values the next value of i depends on."""
        if self.moved is None:  # one carried value changed at a time, all next values looked at together
            base, self.moved = self.run(self.rows), {}
            for k in self.carried:
                outs = self.with_state(k, [0, 1, mask(self.width[k])])
                self.moved[k] = {j for some, x in zip(outs, base) for o in some if o != x for j in range(len(self.carried)) if o[j] != x[j]}
        return {k for k in self.carried if self.at[i] in self.moved[k]}

    def data(self, i):
        """Does the next value depend on anything that is new in every turn?"""
        j, rng, base = self.at[i], random.Random(9), self.run(self.rows)
        for a, (kind, _, w) in enumerate(self.atoms):
            if kind in fingerprint.VOLATILE or kind == "node":
                other = [row[:a] + (rng.getrandbits(w),) + row[a + 1:] for row in self.rows for _ in range(3)]
                if any(o[j] != base[n // 3][j] for n, o in enumerate(self.run(other))):
                    return True
        return False


def components(graph):
    """Strongly connected parts of {node: set of nodes it depends on}, what is depended on first."""
    index, low, stack, on, out = {}, {}, [], set(), []

    def visit(v):
        index[v] = low[v] = len(index)
        stack.append(v)
        on.add(v)
        for u in sorted(graph[v]):
            if u not in index:
                visit(u)
                low[v] = min(low[v], low[u])
            elif u in on:
                low[v] = min(low[v], index[u])
        if low[v] == index[v]:
            part = []
            while not part or part[-1] != v:
                part.append(stack.pop())
                on.discard(part[-1])
            out.append(tuple(sorted(part)))
    for v in sorted(graph):
        if v not in index:
            visit(v)
    return out


class Finder:
    def __init__(self, contract, free=False):
        self.c, self.s = contract, Samples(contract, free=free)
        self.nodes, self.phis = self.s.nodes, self.s.phis
        self.rng = random.Random(5)
        self.bounds = {}

    # -- one carried value -----------------------------------------------------------------------
    def _trials(self, i, extra=()):
        """(values tried for i, for each row the outputs, which of them count)"""
        w = self.s.width[i]
        values = [0, 1, mask(w), 1 << w - 1, *extra] + [self.rng.getrandbits(w) for _ in range(3)] + [self.rng.getrandbits(max(1, w // 4)) for _ in range(3)]
        own = self.s.program.index.get(("phi", i))
        grid = self.s.with_state(i, values)
        plain = self.s.run(self.s.rows)
        return [([*values, row[own] if own is not None else 0], [*outs, base]) for row, outs, base in zip(self.s.rows, grid, plain)]

    def _fits(self, i, trials, rule):
        """rule(value of i, {value tried: next value}) gives the next value wherever the loop goes on."""
        j = self.s.at[i]
        for values, outs in trials:
            table = {v: o[j] for v, o in zip(values, outs)}
            if any(self.s._valid(o) and rule(v, table) != o[j] for v, o in zip(values, outs)):
                return False
        return True

    def single(self, i, own):
        """Laws the carried value i could follow, the most telling first."""
        w = self.s.width[i]
        if not own:
            yield {"law": "lag", "states": [i]}
            return
        ops = [op for op in OPS if w > 1 or op in ("or", "and", "xor")]
        units = {op: laws.unit(op, w) for op in ops}
        trials = self._trials(i, set(units.values()))
        for op in ops:
            if self._fits(i, trials, lambda v, t, op=op: OPS[op](v, t[units[op]], w)):
                yield {"law": "reduce", "states": [i], "op": op}
                return
        if w == 1:
            yield from self.carry(i)
            yield {"law": "bitwise", "states": [i]}
            return
        if not self.s.data(i) and self.s.needs(i) <= {i}:
            yield {"law": "iterate", "states": [i]}
        m = mask(w)
        if self._fits(i, trials, lambda v, t: (t[1] - t[0]) * v + t[0] & m):
            j = self.s.at[i]
            slopes = {outs[1][j] - outs[0][j] & m for _, outs in trials}
            if len(slopes) == 1:
                yield {"law": "affine", "states": [i], "cases": [[None, slopes.pop()]]}
            else:
                cases = self._cases(i)
                if cases:
                    yield {"law": "affine", "states": [i], "cases": cases}
                yield {"law": "affine", "states": [i], "cases": [[None, None]]}
        if self._fits(i, trials, lambda v, t: max(v - (m - t[m]), 0)):
            yield {"law": "reduce", "states": [i], "op": "usub_sat"}
        if self._fits(i, trials, lambda v, t: v & (t[m] ^ t[0]) ^ t[0]):
            yield {"law": "bitwise", "states": [i]}
        yield from self.carry(i)
        yield from self.gf2((i,))
        yield from self.fsm((i,))

    def _cases(self, i):
        """The choices at the top of the next value's expression that change the factor."""
        s = self.phis[i]["node"]
        budget = [40]

        def settled(cond):
            """The value the condition has whenever the loop goes on, if it is always the same."""
            p = fingerprint.Program(self.c, [cond])
            where = self.s.program.index
            seen = {p.run([[row[where[k, x]] if (k, x) in where else 0 for k, x, _ in p.atoms]])[0][0] for row in self.s.rows}
            return seen.pop() if len(seen) == 1 and self.s.met and len(self.s.rows) >= 8 else None

        def factor(n):
            p, rng = fingerprint.Program(self.c, [n]), random.Random(2)
            if ("phi", i) not in p.index:
                return 0
            at, rows = p.index["phi", i], [[fingerprint.interesting(rng, w, 10) for _, _, w in p.atoms] for _ in range(8)]
            slopes = set()
            for row in rows:
                v = rng.getrandbits(self.s.width[i])
                zero, one, some = (p.run([[*row[:at], x, *row[at + 1:]]])[0][0] for x in (0, 1, v))
                k = one - zero & mask(self.s.width[i])
                if some != k * v + zero & mask(self.s.width[i]):
                    return "none"
                slopes.add(k)
            return slopes.pop() if len(slopes) == 1 else "some"

        def split(n):
            """[(conditions on the way as (node, truth), factor)]"""
            budget[0] -= 1
            x = self.nodes[n]
            f = factor(n)
            if type(f) is int or x["op"] != "ite" or budget[0] < 0:
                return [((), f)]
            c, yes, no = x["a"]
            if ("phi", i) in fingerprint.support(self.c, c):
                known = settled(c)
                return split(yes if known else no) if known is not None else [((), "none")]
            known = settled(c)
            if known is not None:
                return split(yes if known else no)
            a, b = split(yes), split(no)
            return [(((c, 1), *path), g) for path, g in a] + [(((c, 0), *path), g) for path, g in b]
        leaves = split(self.phis[i]["next"])
        if not 2 <= len(leaves) <= 6 or any(f == "none" for _, f in leaves) or s is None:
            return None
        out = []
        for path, f in leaves:
            when = None
            for c, truth in path:
                bit = ["node", c] if truth else ["not", 1, ["node", c]]
                when = bit if when is None else ["and", 1, when, bit]
            out.append([when, None if f == "some" else f])
        out[-1][0] = None
        return out

    def carry(self, i):
        """A stored word and the next carry as the two halves of one sum."""
        c, w = self.c, self.s.width[i]
        loads = [e for e, r in zip(c["effects"], c["footprint"]["ranges"]) if e["kind"] == "load" and r["kind"] != "lut"]
        stores = [n for n, e in enumerate(c["effects"]) if e["kind"] == "store" and e["bytes"] >= 2]
        state = ["node", self.phis[i]["node"]]
        for n in stores[:4]:
            bits = 8 * c["effects"][n]["bytes"]
            if w > bits or bits > 64:
                continue
            big = 2 * bits
            wide = lambda x: ["zext", big, x]  # noqa: E731
            data = [["node", e["value"]] for e in loads if 8 * e["bytes"] == bits][:4]
            carry = wide(state) if w < big else state
            fixed = [["node", k] for k, x in enumerate(self.nodes) if x["w"] == bits and x["op"] in ("arg", "livein", "oload")][:4]
            for e in loads:  # a narrow factor, already widened
                fixed += [["node", k] for k, x in enumerate(self.nodes) if x["w"] == bits and x["op"] == "zext" and self.nodes[x["a"][0]]["op"] in ("arg", "livein")][:2]
                break
            totals = [(["add", big, carry, wide(x)], False) for x in data] + [(["sub", big, wide(x), carry], True) for x in data]
            totals += [(["add", big, carry, ["add", big, wide(x), wide(y)]], False) for k, x in enumerate(data) for y in data[k + 1:] + fixed]
            totals += [(["sub", big, ["sub", big, wide(x), wide(y)], carry], True) for x in data + fixed for y in data + fixed if x is not y and (x in data or y in data)]
            products = [(x, y) for k, x in enumerate(data) for y in data[k + 1:] + fixed]
            totals += [(["add", big, carry, ["mul", big, wide(x), wide(y)]], False) for x, y in products]
            totals += [(["add", big, carry, ["add", big, wide(z), ["mul", big, wide(x), wide(y)]]], False) for x, y in products for z in data if z is not x and z is not y]
            for k, x in enumerate(self.nodes):  # the double word is often there already
                if x["w"] == big and x["op"] in ("add", "sub", "or"):
                    totals += [(["node", k], False), (["node", k], True)]
            for total, minus in self._sums(i, n, totals):
                yield {"law": "carry", "states": [i], "store": n, "total": total, "minus": minus}

    def _sums(self, i, store, totals):
        """The sums whose low word is what is stored, on every sample."""
        e, used = self.c["effects"][store], set()

        def nodes(x):
            if x[0] == "node":
                used.add(x[1])
            for y in x[2:]:
                nodes(y)

        def value(x):
            if x[0] == "node":
                return at[x[1]]
            a = [value(y) for y in x[2:]]
            return a[0] if x[0] == "zext" else {"add": lambda p, q: p + q, "sub": lambda p, q: p - q, "mul": lambda p, q: p * q}[x[0]](*a) & mask(x[1])
        for total, _ in totals:
            nodes(total)
        roots = [e["guard"], e["value"], *sorted(used)]
        turn = fingerprint.Turn(self.c, roots, 40, tried=trial(self.c))
        rows, where = list(turn.rows), turn.program.index.get(("phi", i))
        if where is not None:
            rows += [(*r[:where], v, *r[where + 1:]) for r in rows for v in (0, 1)]
        for some in (rows, rows[len(turn.rows):])[:1 if where is None else 2]:  # a carry may be a flag that is any number but zero
            left = totals
            for out in turn.outputs(some):
                at = dict(zip(roots, out))
                if at[e["guard"]]:
                    left = [t for t in left if value(t[0]) & mask(8 * e["bytes"]) == at[e["value"]]]
            if left:
                return left
        return []

    # -- several at once --------------------------------------------------------------------------
    def together(self, part):
        widths = {self.s.width[i] for i in part}
        if len(widths) == 1 and len(part) <= 8 and widths != {1}:
            yield from self.matrix(part)
        yield from self.gf2(part)
        yield from self.fsm(part)
        if len(widths) == 1 and 2 <= len(part) <= 16 and max(widths) in (32, 64):
            yield from self.rounds(part)

    def _joint(self, part, values):
        """Outputs with all values of a part set at once, for the first rows. `values`: one tuple per run."""
        index, out = self.s.program.index, []
        for row in self.s.rows[:6]:
            rows = []
            for v in values:
                r = list(row)
                for i, x in zip(part, v):
                    if ("phi", i) in index:
                        r[index["phi", i]] = x
                rows.append(tuple(r))
            got = self.s.run(rows)
            out.append([tuple(o[self.s.at[i]] for i in part) for o in got])
        return out

    def matrix(self, part):
        n, w = len(part), self.s.width[part[0]]
        m = mask(w)
        some = [tuple(self.rng.getrandbits(w) for _ in part) for _ in range(4)]
        rows = None
        for zero, *rest in self._joint(part, [(0,) * n] + [tuple(int(a == b) for b in range(n)) for a in range(n)] + some):
            now = [[rest[a][k] - zero[k] & m for a in range(n)] for k in range(n)]
            if rows not in (None, now):
                return
            rows = now
            for v, got in zip(some, rest[n:]):
                if any(sum(a * x for a, x in zip(rows[k], v)) + zero[k] & m != got[k] for k in range(n)):
                    return
        yield {"law": "affine", "states": list(part), "matrix": rows}

    def gf2(self, part):
        widths = [self.s.width[i] for i in part]
        total = sum(widths)
        if total > 512 or total < 2:
            return

        def cut(v):
            out = []
            for w in widths:
                out.append(v & mask(w))
                v >>= w
            return tuple(out)

        def join(vs):
            out = at = 0
            for v, w in zip(vs, widths):
                out |= v << at
                at += w
            return out
        some, columns = [self.rng.getrandbits(total) for _ in range(6)], None
        for outs in self._joint(part, [cut(0)] + [cut(v) for v in some] + [cut(1 << j) for j in range(total)]):
            zero, *rest = map(join, outs)
            now = [x ^ zero for x in rest[len(some):]]
            if columns not in (None, now):
                return
            columns = now
            for v, got in zip(some, rest):
                for j in range(total):
                    if v >> j & 1:
                        got ^= columns[j]
                if got != zero:
                    return
        if columns is not None and any(columns):
            yield {"law": "gf2", "states": list(part), "columns": columns}

    def fsm(self, part):
        """Which values can it reach? Start from the initial ones, or from every constant it can be set to."""
        start = [self.nodes[self.phis[i]["init"]] for i in part]
        if all(n["op"] == "const" for n in start):
            todo = [tuple(int(n["v"]) for n in start)]
        elif len(part) == 1:
            seen, stack, todo = set(), [self.phis[part[0]]["next"]], []
            while stack and len(seen) < 200:
                n = stack.pop()
                if n not in seen:
                    seen.add(n)
                    x = self.nodes[n]
                    if x["op"] == "const":
                        todo.append((int(x["v"]),))
                    elif x["op"] == "ite":
                        stack += x["a"][1:]
                    elif x["op"] in ("trunc", "zext", "freeze"):
                        stack += x["a"]
        else:
            return
        if not 0 < len(todo) <= laws.STATES:
            return
        byte = [a for a, (k, _, w) in enumerate(self.s.atoms) if k in fingerprint.VOLATILE and w == 8]
        rows = list(self.s.rows)
        for a in byte[:2]:
            rows += [row[:a] + (v,) + row[a + 1:] for row in self.s.rows[:3] for v in range(256)]
        index, found, at = self.s.program.index, [], 0
        while at < len(todo):
            now, at = todo[at], at + 1
            if now in found:
                continue
            found.append(now)
            tried = []
            for row in rows:
                r = list(row)
                for i, v in zip(part, now):
                    if ("phi", i) in index:
                        r[index["phi", i]] = v
                tried.append(tuple(r))
            for o in self.s.run(tried):
                if self.s._valid(o):
                    v = tuple(int(o[self.s.at[i]]) for i in part)
                    if v not in found and v not in todo:
                        todo.append(v)
            if len(todo) > laws.STATES + 4:
                return
        if len(found) <= laws.STATES:
            claim = {"law": "fsm", "states": list(part), "set": [list(v) for v in found]}
            for kind, x, w in self.s.atoms:
                if kind in fingerprint.VOLATILE and w <= 8:
                    moves = self._moves(part, found, kind, x, w)
                    if moves:
                        yield {**claim, "input": ["node", next(n for n, y in enumerate(self.nodes) if y["op"] == kind and y.get("x") == x)], "next": moves}
                        break
            yield claim

    def _moves(self, part, found, kind, x, w):
        """next[state][value of one input], if nothing else has a say. -1 where the loop never went on."""
        index, out = self.s.program.index, []
        at, where = index[kind, x], [index.get(("phi", i)) for i in part]
        for now in found:
            to = [-1] * (1 << w)
            for row in self.s.rows[:8]:
                r = list(row)
                for a, v in zip(where, now):
                    if a is not None:
                        r[a] = v
                for v, o in enumerate(self.s.run([(*r[:at], v, *r[at + 1:]) for v in range(1 << w)])):
                    then = tuple(int(o[self.s.at[i]]) for i in part)
                    if self.s._valid(o):
                        if then not in found or to[v] not in (-1, found.index(then)):
                            return None
                        to[v] = found.index(then)
            out.append(to)
        return out

    def rounds(self, part):
        """The expression graph of the next values, read as steps on registers that are overwritten in place."""
        w, nodes = self.s.width[part[0]], self.nodes
        own = {self.phis[i]["node"] for i in part}
        ends = [self.phis[i]["next"] for i in part]
        inside, stack = {}, list(ends)  # node -> does it depend on the state?
        order = []

        def deep(root):
            todo = [root]
            while todo:
                n = todo[-1]
                if n in inside:
                    todo.pop()
                    continue
                below = [a for a in nodes[n].get("a", ()) if a not in inside]
                if below:
                    todo += below
                    continue
                inside[n] = n in own or any(inside[a] for a in nodes[n].get("a", ()))
                if inside[n] and n not in own:
                    order.append(n)
                todo.pop()
        for n in stack:
            deep(n)
        uses = {}
        for n in order:
            for a in nodes[n]["a"]:
                uses[a] = uses.get(a, 0) + 1
        for n in ends:
            uses[n] = uses.get(n, 0) + 1
        reg, steps = {self.phis[i]["node"]: k for k, i in enumerate(part)}, []
        parts = {}  # shl or lshr halves of a rotation written out

        def take(n, a, step):
            """Node n overwrites the register of a, which nobody may need any more."""
            uses[a] -= 1
            if uses[a]:
                return False
            reg[n] = reg.pop(a)
            steps.append([step[0], reg[n], step[1]])
            return True
        for _ in range(len(order) + 1):  # a node waits until the other readers of its register are done
            waiting = []
            for n in order:
                x, a = nodes[n], nodes[n]["a"]
                op, state = x["op"], [y for y in a if inside.get(y)]
                if x["w"] != w and op not in ("zext",):
                    return
                if any(y not in reg and y not in parts for y in state):
                    waiting.append(n)
                    continue
                if op in ("fshl", "fshr") and a[0] == a[1] and a[0] in reg and nodes[a[2]]["op"] == "const":
                    k = int(nodes[a[2]]["v"]) % w
                    uses[a[0]] -= 1  # the funnel shift names it twice
                    if uses[a[0]] != 1:
                        uses[a[0]] += 1
                        waiting.append(n)
                        continue
                    if not take(n, a[0], ("rot", k if op == "fshl" else w - k)):
                        return
                elif op in ("add", "xor", "sub") and len(state) == 2 and all(y in reg for y in a) and a[0] != a[1]:
                    free = [k for k in (0, 1) if uses[a[k]] == 1 and not (op == "sub" and k == 1)]
                    if not free:
                        waiting.append(n)
                        continue
                    k = free[0]
                    if len(free) == 2 and op != "sub":  # both could go: the one whose register the next step rotates stays
                        k = 0 if reg[a[0]] < reg[a[1]] else 1
                    other = reg[a[1 - k]]
                    uses[a[1 - k]] -= 1
                    if not take(n, a[k], (op, other)):
                        return
                elif op in ("add", "xor") and len(state) == 1 and state[0] in reg:
                    if uses[state[0]] != 1:
                        waiting.append(n)
                        continue
                    outside = a[1] if a[0] == state[0] else a[0]
                    if not take(n, state[0], (op + " in", ["node", outside])):
                        return
                else:
                    return
            if not waiting:
                break
            if len(waiting) == len(order):
                return
            order = waiting
        else:
            return
        if all(n in reg for n in ends) and len({reg[n] for n in ends}) == len(ends):
            yield {"law": "rounds", "states": list(part), "steps": steps, "out": [reg[n] for n in ends]}

    # -- all of them ------------------------------------------------------------------------------
    def claims(self):
        """Law claims for the whole loop, checked against samples only."""
        graph = {i: self.s.needs(i) for i in self.s.carried}
        states, tried, done = [], Partial(self.c, laws.Law()), set()
        for p in bits.find(tried, tried.on, sorted(graph)):
            if not done & set(p["states"]) and tried.takes(p, {}):
                states.append(p)
                done |= set(p["states"])
        left = [part for part in components(graph) if not set(part) <= done]
        while left:  # what cannot be said yet may need a law for another carried value first
            later = [part for part in left if not self._law_for(part, graph, tried, states)]
            if len(later) == len(left):
                return None
            left = later
        return laws.Law(tuple(states), (), tuple(sorted(self.bounds.items())))

    def _law_for(self, part, graph, tried, states):
        """Add a law for these carried values to `states`, if there is one."""
        for p in self.single(part[0], part[0] in graph[part[0]]) if len(part) == 1 else self.together(part):
            bounds = self._bounds(p)
            if tried.takes(p, bounds):
                states.append(p)
                self.bounds.update(bounds)
                return True
        return False

    def _bounds(self, p):
        """A carry that only ever is 0 or 1 in a wider word."""
        if p["law"] != "carry":
            return {}
        i, = p["states"]
        j = self.s.at[i]
        rows = self.s.with_state(i, [0, 1])
        return {i: 1} if self.s.width[i] > 1 and all(o[j] <= 1 for outs in rows for o in outs if self.s._valid(o)) else {}


class Partial(laws.Turn):
    """Samples instead of proofs, for the laws given so far."""

    def __init__(self, contract, claim):
        super().__init__(contract, claim, sure=False)

    def say(self, name, t, extra=()):  # nobody reads it yet
        return self.visible(self.given(t, extra), extra)

    def takes(self, p, bounds):
        """One more law, on top of those it took before. If a sample contradicts it, nothing has changed."""
        before = self.hyps, set(self.done), list(self.laws), dict(self.closed)
        ids = tuple(p["states"])
        try:
            self.hyps = self.hyps + [self.b.ule(self.states[i], self.b.const(self.states[i].w, most)) for i, most in bounds.items()]
            getattr(self, p["law"])(p, *ids)
        except (laws.Refused, Unsupported, KeyError, ValueError, TypeError):
            self.hyps, self.done, self.laws, self.closed = before
            return False
        self.done |= set(ids)
        self.laws.append({"law": p["law"], "kind": "", "states": list(ids)})
        return True


class Phrases:
    """For a checker that runs on samples: looks for shorter formulas wherever a description is long."""

    def look(self, all_or_nothing=False):
        self.found, self.name, self.strict = {}, None, all_or_nothing
        self.node_of = {}
        for n in range(len(self.nodes)):
            if n in self.step.memo or n in self.region.base:
                self.node_of.setdefault(self.value(n).id, n)

    def say(self, name, t, extra=()):
        self.name = name
        out = super().say(name, t, extra)
        laws.need(not self.strict or name.startswith("v") and name[1:].isdigit() or self.outputs[name]["cost"] <= laws.LIMIT and len(self.shapes) <= laws.TOTAL, "not a short description")
        return out

    def shorter(self, t, form, extra=()):
        u, size = super().shorter(t, form, extra)
        if len(size) <= laws.LIMIT:
            return u, size
        for formula in self.suggestions(t):
            try:
                v = self.formula(formula)
            except laws.Refused:
                continue
            if v.w == t.w and len(self.size([v])) < len(size) and self.holds(self.b.eq(t, v), extra):
                self.found[self.name] = formula
                u, size = v, self.size([v])
                if len(size) <= laws.LIMIT:
                    break
        if len(size) > laws.LIMIT:
            u, size = self._in_part(u, size, extra)
        if len(size) > laws.LIMIT:  # a formula that does not make it short is one more thing to prove, for nothing
            self.found.pop(self.name, None)
        return u, size

    def _in_part(self, t, size, extra):
        """t with one number inside it said in another way: the index of a table can be a sum, and the address is not."""
        if len(size) > 4 * laws.LIMIT:  # one number less will not make that short
            return t, size
        for x in sorted(_closure([t]), key=lambda x: -x.id):
            if x.op != "ext" or x is t or x.args[0].op == "sym" or len(self.size([x])) < 3:
                continue
            for formula in self.suggestions(x):
                v = self.formula(formula)
                u = self.b.rebuild(t, {x.id: v}, {})
                if v.w == x.w and len(self.size([u])) < len(size) and self.holds(self.b.eq(x, v), extra):
                    whole = self.spell(t, {x.id: formula})
                    if whole is None or self.formula(whole) is not u:
                        return t, size
                    self.found[self.name] = whole
                    return u, self.size([u])
        return t, size

    @spelled_once
    def spell(self, t, known):
        """A formula for a term, or None if some part of it has no place in the contract."""
        if t.id in known:
            return known[t.id]
        a, w = t.args, t.w
        if t.op == "const":
            return ["const", w, t.val]
        if t.op == "sym":
            return self._name(t)
        inner = [self.spell(x, known) for x in a]
        if None in inner:
            return None
        if t.op == "lin":
            out = ["const", w, t.val[0]]
            for x, k in zip(inner, t.val[1]):
                out = ["add", w, out, ["mul", w, x, ["const", w, k]]]
            return out
        if t.op in ("and", "or", "ult", "slt", "mul"):
            return [t.op, w, *inner]
        if t.op == "xor":
            out = ["const", w, t.val]
            for x in inner:
                out = ["xor", w, out, x]
            return out
        return ["bits", w, t.val, inner[0]] if t.op == "ext" else ["zext", w, inner[0]] if t.op == "zext" else ["concat", w, *inner] if t.op == "concat" else \
            ["select", w, *inner] if t.op == "ite" else ["eq", 1, inner[0], ["const", a[0].w, 0]] if t.op == "eq0" else None

    def _name(self, piece):
        """A formula for a symbol, or for some bits of it."""
        if piece.op == "ext":
            whole = self._name(piece.args[0])
            return whole and ["bits", piece.w, piece.val, whole]
        n = self.node_of.get(piece.id)
        if n is None:
            return next((["next", i] for i, x in self.next.items() if x is piece), None)
        return ["node", n]

    def suggestions(self, t):
        pieces = self._pieces(t)
        names = [self._name(p) for p in pieces]
        if not pieces or len(pieces) > 40 or None in names or len(_closure([t])) > 1500:
            return
        plan = sorted(_closure([t]), key=lambda x: x.id)
        index = {p.id: k for k, p in enumerate(pieces)}

        def run(rows):
            """What t comes to on each row of values for the pieces."""
            got = {}
            for x in plan:
                got[x.id] = [r[index[x.id]] for r in rows] if x.id in index else [x.val if x.op == "const" else 0] * len(rows) if x.op in ("const", "sym", "select") else \
                    evaluate_all(x.op, x.w, x.val, x.args, [got[a.id] for a in x.args])
            return got[t.id]
        rng, widths = random.Random(1), [p.w for p in pieces]
        some = [[fingerprint.interesting(rng, w, 10) for w in widths] for _ in range(10)]
        want = run(some)
        if t.w == 1 and len(pieces) == 1 and widths[0] > 10:
            yield from self._ranges(plan, run, names[0], widths[0])
        yield from self._pairs(t.w, names, widths, some, want)
        yield from self._weighted(t.w, names, widths, run, some, want)
        if t.w == 1:
            yield from self._any_byte(names, widths, run, rng)
        yield from self._bits(t.w, names, widths, run, some, want)

    def _ranges(self, plan, run, x, w):
        """A test of one number as a union of ranges. The bounds are among the constants and their sums."""
        base = {x.val for x in plan if x.op == "const" and x.w >= min(8, w)} | {x.val[0] for x in plan if x.op == "lin"}
        base |= {-c for c in base}
        if len(base) > 60:
            return
        points = {0, mask(w)} | {c + d & mask(w) for a in base for b in base | {0} for c in (a + b,) for d in (-1, 0, 1)}
        points = sorted(points)
        values = list(zip(points, run([[p] for p in points])))
        out = []
        for (p, v), (_, u) in zip(values, [(None, 0), *values]):
            if v and not u:
                out.append([p, p])
            elif v:
                out[-1][1] = p
        if 0 < len(out) <= 24:
            yield self._union(out, x, w)
        flipped = [[a + 1, b - 1] for (_, a), (b, _) in zip([[None, -1], *out], [*out, [mask(w) + 1, None]]) if a + 1 <= b - 1]
        if 0 < len(flipped) <= 24:
            yield ["not", 1, self._union(flipped, x, w)]

    @staticmethod
    def _union(ranges, x, w):
        test = None
        for a, b in ranges:
            one = ["eq", 1, x, ["const", w, a]] if a == b else ["ule", 1, ["sub", w, x, ["const", w, a]], ["const", w, b - a]]
            test = one if test is None else ["or", 1, test, one]
        return test

    def _pairs(self, w, names, widths, some, want):
        """One operator on two of the inputs."""
        fit = lambda x, n: x if n == w else ["zext", w, x] if n < w else ["trunc", w, x]  # noqa: E731
        for i, (x, n) in enumerate(zip(names, widths)):
            if all(v[i] & mask(w) == r for v, r in zip(some, want)):
                yield fit(x, n)
            for j, (y, m) in enumerate(zip(names, widths)):
                if i == j or len(names) > 6:
                    continue
                if w == 1 and n == m:
                    for op, test in (("eq", lambda a, b: a == b), ("ult", lambda a, b: a < b), ("ule", lambda a, b: a <= b), ("slt", lambda a, b, n=n: signed(a, n) < signed(b, n)),
                                     ("sle", lambda a, b, n=n: signed(a, n) <= signed(b, n)), ("ne", lambda a, b: a != b)):
                        if all(test(v[i], v[j]) == r for v, r in zip(some, want)):
                            yield [op, 1, x, y]
                if w > 1:
                    p, q = fit(x, n), fit(y, m)
                    for op in ("add", "sub", "mul", "and", "or", "xor", "umin", "umax"):
                        if all(self._apply(op, w, v[i] & mask(w), v[j] & mask(w)) == r for v, r in zip(some, want)):
                            yield [op, w, p, q]
                    if i < j and all(abs((v[i] & mask(w)) - (v[j] & mask(w))) == r for v, r in zip(some, want)):
                        yield ["sub", w, ["umax", w, p, q], ["umin", w, p, q]]
                    if i < j and n == m <= w:
                        for up in (0, 1):
                            if all(v[i] + v[j] + up >> 1 == r for v, r in zip(some, want)):
                                total = ["add", w + 2, ["zext", w + 2, x], ["zext", w + 2, y]]
                                yield ["trunc", w, ["lshr", w + 2, ["add", w + 2, total, ["const", w + 2, 1]] if up else total, ["const", w + 2, 1]]]

    @staticmethod
    def _apply(op, w, a, b):
        return OPS[op](a, b, w) if op in OPS else a - b & mask(w)

    def _weighted(self, w, names, widths, run, some, want):
        """A sum of the inputs, or of their bytes, with constant weights."""
        if w < 2:
            return
        for cut in (0, 8):
            fields = [(k, lo, min(cut or n, n - lo)) for k, n in enumerate(widths) for lo in range(0, n, cut or n)]
            if len(fields) > 64:
                return
            rest, *ones = run([[0] * len(widths), *([1 << lo if j == k else 0 for j in range(len(widths))] for k, lo, _ in fields)])
            weights = [x - rest & mask(w) for x in ones]
            if all(sum(c * (v[k] >> lo & mask(n)) for c, (k, lo, n) in zip(weights, fields)) + rest & mask(w) == r for v, r in zip(some, want)):
                out = ["const", w, rest]
                for c, (k, lo, n) in zip(weights, fields):
                    x = names[k] if n == widths[k] else ["bits", n, lo, names[k]]
                    x = x if n == w else ["zext", w, x] if n < w else ["trunc", w, x]
                    out = ["add", w, out, ["mul", w, x, ["const", w, c]]]
                yield out
                return

    def _any_byte(self, names, widths, run, rng):
        """Is some byte of the inputs in a set? Or is every one?"""
        fields = [(k, lo) for k, n in enumerate(widths) for lo in range(0, n, 8)]
        if any(n % 8 for n in widths) or not 2 <= len(fields) <= 32:
            return

        def fill(bytes_):
            values = [0] * len(widths)
            for (k, lo), v in zip(fields, bytes_):
                values[k] |= v << lo
            return values
        flat = run([fill([v] * len(fields)) for v in range(256)])
        for truth in (0, 1):
            quiet = next((v for v in range(256) if flat[v] == truth), None)
            if quiet is None:
                continue
            each = run([fill([v if j == f else quiet for j in range(len(fields))]) for f in range(len(fields)) for v in range(256)])
            tables = [[x ^ truth for x in each[256 * f:256 * f + 256]] for f in range(len(fields))]
            out = None
            for (k, lo), table in zip(fields, tables):
                one = ["table", 1, table, names[k] if widths[k] == 8 else ["bits", 8, lo, names[k]]]
                out = one if out is None else ["or", 1, out, one]
            yield ["not", 1, out] if truth else out

    def _bits(self, w, names, widths, run, some, want):
        """Linear over GF(2) in the bits of the inputs."""
        total = sum(widths)
        if total > 512 or w < 2:
            return
        rest, *ones = run([[0] * len(widths), *([1 << b if j == k else 0 for j in range(len(widths))] for k, n in enumerate(widths) for b in range(n))])
        columns = [[ones.pop(0) ^ rest for _ in range(n)] for n in widths]
        for v, r in zip(some, want):
            for x, cols in zip(v, columns):
                for b, c in enumerate(cols):
                    if x >> b & 1:
                        r ^= c
            if r != rest:
                return
        out = ["const", w, rest]
        for x, cols in zip(names, columns):
            out = ["xor", w, out, ["matrix", w, cols, x]]
        yield out


class Phrasing(Phrases, laws.Turn):
    def __init__(self, contract, claim, all_or_nothing=False, brief=False, parts=()):
        self.sizes = {}
        super().__init__(contract, claim, sure=False, brief=brief, parts=parts)
        self.look(all_or_nothing)

    def size(self, ts, seen=None):
        """As in the checker. No value gets a name here, so what it finds out about a term stays true."""
        return super().size(ts, self.sizes if seen is None else seen)


def guesses(contract, parts=()):
    """At most two laws: from inputs that can happen, and from comparisons that may come out either way."""
    seen = None
    for free in (False, True):
        try:
            with laws.deep():
                law = Finder(contract, free).claims()
                if law is None or law == seen:
                    continue
                seen = law
                phrasing = Phrasing(contract, law, parts=parts)
                summary = phrasing.check()
        except (laws.Refused, Unsupported, KeyError, ValueError, RecursionError):
            continue
        yield laws.Law(law.states, tuple(sorted(phrasing.found.items())), law.bounds), summary["tier"]
        if not law.states:
            return


def explain(contract, parts=()):
    """A law that says all about a region whose inner regions are explained, as far as samples can tell."""
    if contract["kind"] == "loop":
        return next((law for law, tier in guesses(contract, parts) if tier == "identified"), None)
    try:
        with laws.deep():
            phrasing = Phrasing(contract, laws.Law(), all_or_nothing=True, parts=parts)  # with no carried values, "the shape" would say nothing at all
            return laws.Law((), tuple(sorted(phrasing.found.items()))) if phrasing.check()["tier"] == "identified" else None
    except (laws.Refused, Unsupported, KeyError, ValueError):
        return None


class LoopAlgebra(RegionHack):
    """Laws for every carried value, stored value and exit of a loop."""
    name = "algebra"
    purse = 2000  # no law that was proved needed a goal that took more than 1500
    one = whole = True

    def accepts(self, region):
        return region.is_loop and region.usable and len(region.contract["body"]["nodes"]) <= LARGE

    def propose(self, region):
        return next(self.propose_all(region), None)

    def propose_all(self, region):
        said = []
        while True:  # the gate leaves inputs that refute a law among the samples, so then there may be a better guess
            law = next((law for law, _ in guesses(region.contract) if law not in said), None)
            if law is None or len(said) == GUESSES:
                return
            said.append(law)
            yield Candidate(self.name, law)
