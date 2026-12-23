"""Plug-ins about functions without loops and about branches: say what every output is, replace branches by
arithmetic, or show that they never matter.

`StraightLine` proposes a `laws.Law` without carried values: every store, result and decision of the
function as a short formula over what it loads and is given.

`BranchlessCodec` looks at functions without loops. Wherever a value depends on one small number (a byte, a
nibble, a flag) through several operations, that part is a table of at most 256 entries. A constant shifted
into place, a range check or one addition may give the same table, and if not, a load from a constant table
does. A copy of the contract with the shorter formula is proposed as `SameAs`: the gate proves results,
writes, reads and panics equal for every argument and every memory.

`DeadGuardElim` looks at every exit, every guarded access and every condition of loops and functions. A
condition that came out the same on all sample inputs is proposed as `laws.DeadGuard`. The gate proves it
from what the contract knows on entry and what induction gives for later turns, or refuses. An exit that
one single input reaches is never reported.
"""
from . import algebra, fingerprint, laws, schema
from .hacks import Candidate, RegionHack, SameAs
from .isa_cover import FREE, ISACover, cuts
from .verify import Unsupported, mask, trial


def operations(nodes, live):
    """Loads count, what computes an address too."""
    return sum(("a" in nodes[i] or nodes[i]["op"] == "load") and nodes[i]["op"] not in FREE for i in live)


# -- formulas for small tables -------------------------------------------------------------------

def shorter(table, x, n, w):
    """Formulas (nested lists, see laws.Model.formula) for the function with these 2^n values, cheapest first, as
    (number of operations, formula)."""
    out, m = [], mask(w)
    wide = lambda y, k, to: y if k == to else ["zext", to, y] if k < to else ["trunc", to, y]  # noqa: E731
    at = wide(x, n, w)
    if len(set(table)) == 1:
        return [(0, ["const", w, table[0]])]
    if all(v == i & m for i, v in enumerate(table)):
        return [(0, at)]
    if w == 1:
        for truth in (1, 0):
            ones = [i for i, v in enumerate(table) if v == truth]
            if ones == list(range(ones[0], ones[-1] + 1)):
                test = ["eq", 1, x, ["const", n, ones[0]]] if len(ones) == 1 else ["ule", 1, ["sub", n, x, ["const", n, ones[0]]], ["const", n, ones[-1] - ones[0]]]
                out.append((len(ones) > 1, test) if truth else (1 + (len(ones) > 1), ["not", 1, test]))
    for op, c in (("add", table[0]), ("xor", table[0]), ("and", table[-1] if n >= w else sum(v for v in set(table)) and _all_bits(table)), ("or", table[0])):
        rule = {"add": lambda i, c=c: i + c & m, "xor": lambda i, c=c: i ^ c, "and": lambda i, c=c: i & c, "or": lambda i, c=c: i | c}[op]
        if n <= w and all(rule(i) == v for i, v in enumerate(table)):
            out.append((1, [op, w, at, ["const", w, c]]))
    size = len(table) * w
    if size <= 256:  # the whole table as one constant, shifted down
        big, step = max(size, n + 3, 8), w
        big = next(b for b in (8, 16, 32, 64, 128, 256) if b >= big)
        word, index = sum(v << i * w for i, v in enumerate(table)), wide(x, n, big)
        if step > 1:
            index = ["shl", big, index, ["const", big, step.bit_length() - 1]] if not step & step - 1 else ["mul", big, index, ["const", big, step]]
        look = ["lshr", big, ["const", big, word], index]
        out.append((1 + (step > 1), wide(look, big, w)))
    if n <= w and w > 1:  # x plus one of two numbers, chosen by one comparison
        moved = [v - i & m for i, v in enumerate(table)]
        cut = next((i for i, d in enumerate(moved) if d != moved[0]), len(moved))
        if cut < len(moved) and len(set(moved[cut:])) == 1:
            out.append((3, ["add", w, at, ["ite", w, ["ult", 1, x, ["const", n, cut]], ["const", w, moved[0]], ["const", w, moved[-1]]]]))
        flips = [v ^ i for i, v in enumerate(table)]
        if len(set(flips)) == 2 and 0 in flips:  # one bit pattern flipped inside a range: letter case
            bit = max(flips)
            ones = [i for i, d in enumerate(flips) if d]
            if ones == list(range(ones[0], ones[-1] + 1)) and not bit & bit - 1:
                test = ["ule", 1, ["sub", n, x, ["const", n, ones[0]]], ["const", n, ones[-1] - ones[0]]]
                out.append((4, ["xor", w, at, ["shl", w, wide(test, 1, w), ["const", w, bit.bit_length() - 1]]]))
    out.append((2 + (w > 8), ["table", w, table, x]))
    return sorted(out, key=lambda f: f[0])


def _all_bits(table):
    r = 0
    for v in table:
        r |= v
    return r


# -- rewriting a contract ------------------------------------------------------------------------

EFFECT_NODES = ("guard", "addr", "value", "len", "val", "dst", "src", "lhs", "rhs", "ptr", "object_offset", "second_object_offset")
RANGE_NODES = ("base", "start", "stride", "index", "bound", "lo", "hi")


def rewrite(contract, changes):
    """The contract with some nodes computed by other formulas: {node: formula over earlier nodes}. A `table` in a
    formula becomes a constant and a load from it, right after the last effect its index depends on."""
    old, nodes, seen, new = contract["body"]["nodes"], [], {}, {}
    tables, made, last = [], [], {}  # constants, loads as (order, effect), node -> order of the last effect below it
    here = {("old", i): (e["ord"], 0) for i, e in enumerate(contract["effects"])}

    def put(n):
        key = repr(sorted(n.items(), key=lambda kv: kv[0]))
        if key not in seen:
            seen[key] = len(nodes)
            nodes.append(n)
            from_ = [last[a] for a in n.get("a", ())] + ([here[n["x"]]] if n["op"] in ("load", "mem_result") else [])
            last[seen[key]] = max(from_, default=(-1, 0))
        return seen[key]

    def load(w, values, index):
        n = 1 if w <= 8 else w // 8
        if n * 8 < w:
            raise ValueError("odd width")
        data = b"".join(v.to_bytes(n, "little") for v in values).hex()
        if data not in tables:
            tables.append(data)
        g = len(contract["globals"]) + tables.index(data)
        one = put({"op": "const", "w": 1, "v": "1"})
        offset = index if nodes[index]["w"] == 64 else put({"op": "zext", "w": 64, "a": [index]})
        offset = offset if n == 1 else put({"op": "mul", "w": 64, "a": [offset, put({"op": "const", "w": 64, "v": str(n)})]})
        address = put({"op": "gep", "w": 64, "a": [put({"op": "global", "w": 64, "x": g}), offset]})
        known = next((e for _, e in made if (e["global"], e["addr"]) == (g, address)), None)
        if known is None:
            key = "new", len(made)
            here[key] = last[index][0], last[index][1] + 1 + len(made)
            known = {"kind": "load", "block": 0, "inst": len(contract["accounting"]["roles"]) + len(made), "guard": one, "volatile": False, "atomic": False, "addr": address,
                     "value": put({"op": "load", "w": 8 * n, "x": key}), "bytes": n, "align": 1, "object": -1, "object_offset": offset, "global": g}
            made.append((key, known))
        return known["value"] if w == 8 * n else put({"op": "trunc", "w": w, "a": [known["value"]]})

    def build(f):
        if f[0] == "node":
            return new[f[1]]
        if f[0] == "const":
            return put({"op": "const", "w": f[1], "v": str(f[2])})
        if f[0] == "table":
            return load(f[1], f[2], build(f[3]))
        return put({"op": f[0], "w": f[1], "a": [build(x) for x in f[2:]]})

    for i, n in enumerate(old):
        if i in changes:
            new[i] = build(changes[i])
        elif "a" in n:
            new[i] = put(dict(n, a=[new[a] for a in n["a"]]))
        else:  # where the source leaves a value undefined, any will do
            new[i] = put({"op": "const", "w": n["w"], "v": "0"} if n["op"] == "undef" else dict(n, x=("old", n["x"])) if n["op"] in ("load", "mem_result") else dict(n))
    ref = lambda i: new[i] if type(i) is int else i  # noqa: E731

    def record(r):
        return {**r, **{k: ref(r[k]) for k in RANGE_NODES if r.get(k) is not None}, **({"second": record(r["second"])} if "second" in r else {})}
    c, body = dict(contract), contract["body"]
    c["body"] = dict(body, nodes=nodes, no_poison_facts=[], assumes=[[ref(a), ref(g)] for a, g in body["assumes"]],
                     entry_conditions=[ref(i) for i in body["entry_conditions"]], opaque=body["opaque"])
    kept = [i for i in range(len(old)) if i not in changes]
    alive = {new[i] for i in kept}
    c["body"]["no_poison_facts"] = [[ref(a), ref(g)] for a, g in body["no_poison_facts"] if a not in changes and new[a] in alive]
    # Old and new effects in one order, and everything that refers to an effect by its number.
    both = [(("old", i), {**e, **{k: ref(e[k]) for k in EFFECT_NODES if k in e}}, record(r)) for i, (e, r) in enumerate(zip(contract["effects"], contract["footprint"]["ranges"]))]
    both += [(key, e, {"kind": "lut", "is_affine": False, "extent_proved": True, "offset_lo": 0, "offset_hi": len(tables[e["global"] - len(contract["globals"])]) // 2}) for key, e in made]
    both.sort(key=lambda x: here[x[0]])
    number = {key: i for i, (key, *_) in enumerate(both)}
    order = {at: i for i, at in enumerate(sorted([here[k] for k, *_ in both] + [(x["ord"], 0) for x in contract["exits"]]))}
    c["effects"] = [{**e, "ord": order[here[key]]} for key, e, _ in both]
    moved = lambda some: [number["old", i] for i in some]  # noqa: E731
    c["footprint"] = {"ranges": [r for *_, r in both], "dependences": [dict(d, stores=moved(d["stores"]), others=moved(d["others"])) for d in contract["footprint"]["dependences"]]}
    for n in nodes:
        if n["op"] in ("load", "mem_result"):
            n["x"] = number[n["x"]]
    c["globals"] = contract["globals"] + [{"name": f"{contract['metadata']['region_id']}:table{j}", "size": len(t) // 2, "align": 1, "bytes": t, "immutable": True, "definitive_initializer": True,
                                           "global_mutable": False, "interposable": False, "externally_initialized": False, "thread_local": False} for j, t in enumerate(tables)]
    c["exits"] = [{**x, "cond": ref(x["cond"]), "ord": order[x["ord"], 0], "effects_before": [i for i, (key, *_) in enumerate(both) if here[key] < (x["ord"], 0)], **({"values": [ref(v) for v in x["values"]]} if "values" in x else {}),
                   **({"live_outs": [[ref(v) for v in some] for some in x["live_outs"]]} if "live_outs" in x else {})} for x in contract["exits"]]
    roles = [[*r[:2], *(ref(n) for n in r[2:])] for r in contract["accounting"]["roles"]] + [["load", "load", e["value"]] for _, e in made]
    c["accounting"] = dict(contract["accounting"], roles=roles, instructions=len(roles))
    c["metadata"] = dict(contract["metadata"], region_id=contract["metadata"]["region_id"] + ":branchless", instructions=len(roles))
    return c


class StraightLine(RegionHack):
    """Functions without loops all of whose outputs are short formulas."""
    name = "straight_line"
    whole = True

    def accepts(self, region):
        c = region.contract
        return not region.is_loop and len(c["body"]["nodes"]) <= 3000

    def propose(self, region):
        law = algebra.explain(region.contract)
        if law and laws.check(region.contract, law).summary.get("tier") != "identified":
            law = algebra.explain(region.contract) or law  # what spoke against it is among the samples now
        return law and Candidate(self.name, law)


class BranchlessCodec(RegionHack):
    """Functions without loops whose branches on small numbers are one lookup or one piece of arithmetic."""
    name = "branchless_codec"
    one = True
    MAX_NODES = 3000
    WORTH = 3  # operations saved

    def accepts(self, region):
        c = region.contract
        return not region.is_loop and len(c["body"]["nodes"]) <= self.MAX_NODES and region.complete and not any(e["kind"] in schema.CALLS for e in c["effects"])

    def propose(self, region):
        c = region.contract
        nodes, live = c["body"]["nodes"], ISACover()._live(c)
        sets, done, changes, notes = cuts(c, 1, False), set(), {}, []
        for root in sorted(live, reverse=True):
            x = nodes[root]
            if root in done or "a" not in x or x["op"] in FREE or x["w"] > 64:
                continue
            best = None
            for s in sets[root]:
                if len(s) != 1 or root in s:
                    continue
                leaf, = s
                n = nodes[leaf]["w"]
                inside = laws.cone(c, root, s)
                if n > 8 or not inside:
                    continue
                before = operations(nodes, inside)
                if before < 2:
                    continue
                p = fingerprint.Program(c, [root], given=[leaf])
                if len(p.atoms) != 1:
                    continue
                table = [v for v, in p.run([(i,) for i in range(1 << n)])]
                for cost, formula in shorter(table, ["node", leaf], n, x["w"])[:1]:
                    if cost < before and (best is None or before - cost > best[0]):
                        best = before - cost, formula, inside, len(set(table)), n
            if best:
                saved, formula, inside, values, n = best
                changes[root] = formula
                done |= inside
                notes.append({"bits_in": n, "bits_out": x["w"], "different_values": values, "operations_saved": saved, "formula": formula[0]})
        if not changes:
            return None
        try:
            other = schema.validate(rewrite(c, changes))
        except (schema.SchemaError, KeyError, IndexError, TypeError, ValueError):
            return None
        before, after = operations(nodes, live), operations(other["body"]["nodes"], ISACover()._live(other))
        if before - after < self.WORTH:
            return None
        return Candidate(self.name, SameAs(other), {"operations_before": before, "operations_after": after, "replaced": notes[:40], "pieces": len(notes)})


# -- guards that never matter --------------------------------------------------------------------

ENOUGH = 32  # inputs


class DeadGuardElim(RegionHack):
    """Exits never taken, accesses never made, and conditions that always come out the same."""
    name = "dead_guard"
    floats = True
    LIMIT = {"exit": 40, "effect": 8, "node": 8}  # conditions tried per region

    def accepts(self, region):
        return region.usable and len(region.contract["body"]["nodes"]) <= 4000

    def propose(self, region):
        return next(iter(self.propose_all(region)), None)

    def propose_all(self, region):
        c = region.contract
        nodes = c["body"]["nodes"]
        wanted = [("exit", i, x["cond"]) for i, x in enumerate(c["exits"])] + [("effect", i, e["guard"]) for i, e in enumerate(c["effects"])]
        named = {n for _, _, n in wanted}
        choices = {n["a"][0] for n in nodes if n["op"] == "ite"} | self._parts(nodes, named)
        wanted += [("node", n, n) for n in sorted(choices - named) if nodes[n]["w"] == 1 and "a" in nodes[n] and nodes[n]["op"] != "not"]
        wanted = [w for w in wanted if "a" in nodes[w[2]] and (region.scan is None or region.scan.may_be_dead(*w[:2]))]
        if not wanted:
            return
        try:
            roots = [n for _, _, n in wanted]
            turn = fingerprint.Turn(c, roots, 200, tried=trial(c))
            if len(turn.rows) < ENOUGH:  # the inputs that were tried on the whole contract teach little here
                turn = fingerprint.Turn(c, roots, 200)
        except (ValueError, KeyError, Unsupported):
            return
        ran = region.scan is not None and region.scan.never is not None
        if (len(turn.rows) < 4 and sum(w for *_, w in turn.program.atoms) > 16 or not turn.rows) and not ran:
            return  # nothing was learned about this region. A bool that is 0 or 1 has only two rows, and that is all of them
        outs, tried, settled = turn.outputs(turn.rows), dict(self.LIMIT), set()
        for j, (what, i, n) in enumerate(wanted):
            seen = {bool(o[j]) for o in outs} | (region.scan.values(what, i) if ran else set())
            if len(seen) != 1 or n in settled or not tried[what]:
                continue
            value = int(seen.pop())
            if what != "node" and value:
                continue  # an access or exit that always happens is how most of them are
            claim = laws.DeadGuard(what, i, value)
            if laws.check(c, claim, sure=False).ok:
                tried[what] -= 1
                settled.add(n)
                yield Candidate(self.name, claim)

    @staticmethod
    def _parts(nodes, roots):
        """The tests that conditions are put together from."""
        out, stack, seen = set(), list(roots), set()
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            n = nodes[i]
            if n["w"] == 1 and n["op"] in ("and", "or", "not", "xor"):
                stack += n["a"]
            elif n["w"] == 1 and "a" in n:
                out.add(i)
        return out
