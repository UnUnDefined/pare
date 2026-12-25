"""Two versions of a loop: one without the panics, behind a test that says when they cannot happen, and the old one.

A bounds check inside a loop is often dead for all turns or for none, and which of the two is known before the loop starts:

    for i in 0..n { out[at + i] = 0 }      no panic if  at + (n - 1) < out.len(), and at and n are no giants

`guard` guesses such a test from the shape of the check, from the strides and the trip counts of the contract. A guess is worth
nothing by itself. It becomes one more fact about the entry of the loop, in a copy of the contract, and there `hacks.gate` has to
prove that every single exit in question is dead. The test is built from values that exist before the loop and from operations that
are defined for all inputs, without the promises (nuw, nsw) that LLVM made for the same operations elsewhere: what is proved is about
the very expression that evis_hints.cpp puts in front of the loop. If the test fails the old loop runs, with everything in it.

The test costs something every time the loop is entered, and a loop that makes three turns never earns that back. So the first thing
that is tested is the number of turns, if it is known by then: with fewer than `pays` of them the old loop runs, and the rest of the
test is not even computed. A loop that searches for something may stop at any turn. Then the number is only the most there can be, says
little, and is not tested.
"""
import copy

from pare_contract import schema

OPS = {"add", "sub", "mul", "udiv", "urem", "and", "or", "xor", "shl", "lshr", "umin", "umax", "smin", "smax", "zext", "sext", "trunc", "eq", "ult", "ule", "slt", "sle", "not", "ite"}
FLIP = {"ugt": "ult", "uge": "ule", "sgt": "slt", "sge": "sle"}
MOST_OPS, MOST_BLOCKS, MOST_INSTRUCTIONS = 24, 24, 160  # of a guard, of a loop
PER_WAY = 5  # operations of a guard for each way out that it closes
SINGLE_EXIT_PER_WAY = 12  # operations per closed way even when versioning leaves a single exit
REACH = 1 << 16  # a runtime lower bound at or above this is unreachable in practice (e.g. len > u16::MAX or u32::MAX)
LARGE_FUNCTION_BLOCKS = 256  # enclosing-function block span above which partial nested-loop versioning bloats spills
SAVED = 2  # instructions that a turn no longer needs for each of these ways: a comparison and a branch
MARGIN, FEWEST = 2, 4  # the turns have to earn the test back so many times over, and there have to be so many
VARIES = ("phi", "load", "iter", "mem_result", "call_exit", "call_out", "exit", "loopout", "undef")


class NoGuard(Exception):
    pass


class Guess:
    """Conditions on the entry of one loop, written as new nodes of a copy of its contract."""

    def __init__(self, contract):
        self.c = copy.deepcopy(contract)
        self.nodes, self.at, self.small = self.c["body"]["nodes"], {}, {}
        self.inside = set()
        for i, n in enumerate(self.nodes):
            if n["op"] in VARIES or any(a in self.inside for a in n.get("a", ())):
                self.inside.add(i)
        # When a panic would happen is what LLVM says about a loop that has one. Here it is only in the way.
        late = {x["from_block"] for x in self.c["exits"] if x["target_kind"] == "noreturn_panic"}
        trip = self.c["trip"]
        trip["counted_exits"] = [x for x in trip["counted_exits"] if x["block"] not in late and x["requires"] is None][:1]
        trip.update(exact=None, symbolic_max=None, constant_max=None)
        if not trip["counted_exits"]:
            trip.update(trip_bounded=False, trip_kind="transition_only")
            for r in self.c["footprint"]["ranges"]:  # how far an access gets depends on the number of turns
                for x in (r, r.get("second", {})):
                    if x.get("kind") == "affine":
                        x["extent_proved"] = False
        self.count, self.first = None, []

    # -- expressions

    def put(self, op, w, *a):
        v = [int(self.nodes[i]["v"]) if self.nodes[i]["op"] == "const" else None for i in a]
        m = (1 << w) - 1
        if None not in v and op in ("add", "sub", "lshr", "shl"):
            return self.const(w, {"add": v[0] + v[1], "sub": v[0] - v[1], "lshr": v[0] >> v[1], "shl": v[0] << v[1]}[op] & m)
        if op in ("add", "sub", "lshr", "shl") and v[1] == 0:
            return a[0]
        if op == "add" and v[0] == 0:
            return a[1]
        if op == "not" and self.nodes[a[0]]["op"] == "not":
            return self.nodes[a[0]]["a"][0]
        if op in ("ult", "ule") and None not in v:
            return self.const(1, int(v[0] < v[1] or op == "ule" and v[0] == v[1]))
        if op == "ule" and v[0] == 0 or op == "ule" and v[1] == (1 << self.nodes[a[1]]["w"]) - 1:
            return self.const(1, 1)
        key = op, w, a
        if key not in self.at:
            self.at[key] = len(self.nodes)
            self.nodes.append({"op": op, "w": w, "a": list(a)})
        return self.at[key]

    def const(self, w, v):
        key = "const", w, v
        if key not in self.at:
            self.at[key] = len(self.nodes)
            self.nodes.append({"op": "const", "w": w, "v": str(v)})
        return self.at[key]

    def plain(self, i, memo=None):
        """The same value computed anew, from what lives before the loop and without promises."""
        memo = {} if memo is None else memo
        if i in memo:
            return memo[i]
        n = self.nodes[i]
        if n["op"] == "const":
            out = self.const(n["w"], int(n["v"]))
        elif n["op"] == "livein":
            x = self.c["live_ins"][n["x"]]
            if x["ptr"] or not x["dominates_header"] or x["kind"] == "phi_entry" or n["w"] > 64:
                raise NoGuard("a value that is not there before the loop")
            out = i
        else:
            op = FLIP.get(n["op"], n["op"])
            by = int(self.nodes[n["a"][1]]["v"]) if op in ("shl", "lshr", "udiv", "urem") and self.nodes[n["a"][1]]["op"] == "const" else None
            if op not in OPS or n["w"] > 64 or op in ("shl", "lshr") and (by is None or by >= n["w"]) or op in ("udiv", "urem") and not by:
                raise NoGuard(f"{n['op']} in front of the loop")
            a = [self.plain(j, memo) for j in n["a"]]
            out = self.put(op, n["w"], *(reversed(a) if n["op"] in FLIP else a))
        memo[i] = out
        return out

    # -- what a check compares

    def linear(self, i, k=1, out=None):
        """{node: factor} with None for the constant, modulo 2^w."""
        out = {} if out is None else out
        n, w = self.nodes[i], self.nodes[i]["w"]
        a = n.get("a", ())
        c = int(self.nodes[a[1]]["v"]) if len(a) == 2 and self.nodes[a[1]]["op"] == "const" else None
        if n["op"] == "const":
            out[None] = out.get(None, 0) + k * int(n["v"])
        elif i in self.inside and n["op"] in ("add", "sub"):
            self.linear(a[0], k, out)
            self.linear(a[1], k if n["op"] == "add" else -k, out)
        elif i in self.inside and (n["op"] == "mul" or n["op"] == "shl" and c is not None and c < w) and c is not None:
            self.linear(a[0], k * (c if n["op"] == "mul" else 1 << c), out)
        else:
            out[i] = out.get(i, 0) + k
        return out

    def most(self, i):
        """An upper bound for a value that changes, from its last operation."""
        n, full = self.nodes[i], (1 << self.nodes[i]["w"]) - 1
        a = n.get("a", ())
        c = int(self.nodes[a[1]]["v"]) if len(a) == 2 and self.nodes[a[1]]["op"] == "const" else None
        return min(full, {"and": lambda: c if c is not None else full, "zext": lambda: self.most(a[0]), "lshr": lambda: full >> c if c is not None and c < n["w"] else full,
                          "urem": lambda: c - 1 if c else full, "ite": lambda: max(self.most(a[1]), self.most(a[2])), "umin": lambda: min(map(self.most, a)),
                          "const": lambda: int(n["v"])}.get(n["op"], lambda: full)())

    def path(self, i):
        """(value in the first turn, change per turn, largest addition to it) of a value of the loop."""
        w = self.nodes[i]["w"]
        m, parts = (1 << w) - 1, self.linear(i)
        first, step, extra = self.const(w, parts.pop(None, 0) & m), 0, 0

        def scaled(j, k):
            k &= m
            if k == 1:
                return self.plain(j)
            if k and not k & k - 1:
                return self.put("shl", w, self.plain(j), self.const(w, k.bit_length() - 1))
            return self.put("mul", w, self.plain(j), self.const(w, k))
        for j, k in sorted(parts.items(), key=lambda x: x[0]):
            n = self.nodes[j]
            p = self.c["body"]["phis"][n["x"]] if n["op"] == "phi" else None
            if j not in self.inside:
                first = self.put("sub", w, first, self.plain(j)) if k & m == m else self.put("add", w, first, scaled(j, k))
            elif p and p["affine"] and self.nodes[p["affine"]["step"]]["op"] == "const":
                first = self.put("add", w, first, scaled(p["affine"]["start"], k))
                step += k * int(self.nodes[p["affine"]["step"]]["v"])
            elif 0 < k < 1 << 16 and self.most(j) < 1 << w - 2:
                extra += k * self.most(j)
            else:
                raise NoGuard("an index that is computed from memory")
        step &= m
        return first, step - (m + 1 if step >> w - 1 else 0), extra

    def turns(self, w):
        trip = self.c["trip"]["counted_exits"]
        if not trip or self.nodes[trip[0]["count"]]["w"] > w:
            raise NoGuard("nobody knows how many turns there are")
        if self.count is None:  # the contract now claims the shorter count, and the gate asks for a proof of that too
            self.count = trip[0]["count"] = self.shorter(self.plain(trip[0]["count"]))
        t = self.count
        return t if self.nodes[t]["w"] == w else self.put("zext", w, t)

    def shorter(self, i):
        """The number of turns without the case that there is only one because the length is 0: the test asks for more, and the count
        gets simple enough for a solver."""
        n, nodes = self.nodes[i], self.nodes
        if "a" not in n:
            return i
        value = lambda j: int(nodes[j]["v"]) if nodes[j]["op"] == "const" else None  # noqa: E731
        if n["op"] == "umax":  # the end or the first step, whichever is further. The step is the constant, or a sum with one
            step = [a for a in n["a"] if value(a) is not None or nodes[a]["op"] == "add" and any(value(b) is not None for b in nodes[a]["a"])]
            if len(step) == 1:
                end, = (a for a in n["a"] if a != step[0])
                self.first.append(self.put("ule", 1, step[0], end))
                return self.shorter(end)
        if n["op"] == "ite" and nodes[n["a"][0]]["op"] == "eq" and value(nodes[n["a"][0]]["a"][1]) == 0 == value(n["a"][1]) and nodes[n["a"][2]]["op"] == "add":
            # z / 16, rounded up, as LLVM writes it: z == 0 ? 0 : (z - 1) / 16 + 1
            z, (q, one) = nodes[n["a"][0]]["a"][0], nodes[n["a"][2]]["a"]
            c = value(nodes[q]["a"][1]) if nodes[q]["op"] == "udiv" else None
            if c and not c & c - 1 and value(one) == 1 and nodes[q]["a"][0] == self.put("sub", n["w"], z, self.const(n["w"], 1)):
                z = self.shorter(z)
                self.few(z, n["w"] - 2)
                return self.put("lshr", n["w"], self.put("add", n["w"], z, self.const(n["w"], c - 1)), self.const(n["w"], c.bit_length() - 1))
        return self.put(n["op"], n["w"], *map(self.shorter, n["a"]))

    # -- a condition that has to hold in every turn

    def always(self, i, truth):
        """Nodes of width 1 that together keep condition i at `truth` in all turns."""
        n = self.nodes[i]
        op, a = n["op"], n.get("a", ())
        if i not in self.inside:
            g = self.plain(i)
            return [g if truth else self.put("not", 1, g)]
        if op == "not":
            return self.always(a[0], not truth)
        if op in ("and", "or"):
            if truth == (op == "and"):
                return self.always(a[0], truth) + self.always(a[1], truth)
            try:
                return self.always(a[1], truth)  # the test of the branch itself, before what led there
            except NoGuard:
                return self.always(a[0], truth)
        if op in FLIP:
            op, a = FLIP[op], a[::-1]
        if op in ("eq", "ne") and self.nodes[a[0]]["w"] > 1:
            if (op == "eq") == truth:
                raise NoGuard("two values that would have to stay the same")
            return self.apart(*a)
        if op not in ("ult", "ule"):
            raise NoGuard(f"a test with {op}")
        if not truth:  # not x < y is y <= x
            op, a = {"ult": "ule", "ule": "ult"}[op], a[::-1]
        return self.below(*a, op == "ult")

    def sides(self, x, y):
        """(the one that changes, the other, value in the first turn, change until the last turn, does it fall, largest addition)."""
        w = self.nodes[x]["w"]
        if x in self.inside and y in self.inside:
            raise NoGuard("both sides change")
        if w < 32:
            raise NoGuard("a narrow index")
        varying, other = (x, self.plain(y)) if x in self.inside else (y, self.plain(x))
        first, step, extra = self.path(varying)
        far = None
        if step:
            t, k = self.turns(w), (abs(step) - 1).bit_length()  # a power of two that is not smaller
            if k > 16 or extra and step < 0:
                raise NoGuard("a strange stride")
            self.few(t, w - 2 - k)
            far = self.put("shl", w, t, self.const(w, k))
        return varying, other, first, far, step < 0, extra

    def few(self, i, bits):
        """Remember that this value has to be below 2^bits. With room to spare no sum of a few of them wraps around, for the price of
        one comparison, and the solvers have an easy time."""
        w = self.nodes[i]["w"]
        while (x := self.loose(i)) is not None:
            i = x
        v, least = self.small.get(w, ([], w))
        self.small[w] = v if i in v or self.nodes[i]["op"] == "const" and int(self.nodes[i]["v"]) < 1 << bits else [*v, i], min(least, bits)

    def loose(self, i):
        """x, if i is x + 16 or so, which is small if x is."""
        n = self.nodes[i]
        if n["op"] not in ("add", "sub", "lshr"):
            return None
        x, c = n["a"] if self.nodes[n["a"][1]]["op"] == "const" else n["a"][::-1]
        if self.nodes[c]["op"] != "const" or int(self.nodes[c]["v"]) > 1 << 16 or c == n["a"][0]:
            return x if self.nodes[c]["op"] == "const" and n["op"] == "add" and int(self.nodes[c]["v"]) <= 1 << 16 else None
        return x if n["op"] != "sub" or self.put("ule", 1, c, x) in self.first else None  # x - 1 is not, if x is 0

    def last(self, first, far, extra):
        w = self.nodes[first]["w"]
        self.few(first, w - 2)
        out = self.put("add", w, first, far) if far is not None else first
        return self.put("add", w, out, self.const(w, extra))

    def below(self, x, y, strict):
        w, less = self.nodes[x]["w"], "ult" if strict else "ule"
        varying, other, first, far, falls, extra = self.sides(x, y)
        if varying == x and not falls:  # the last turn has the largest index
            if self.nodes[other]["op"] == "const" and int(self.nodes[other]["v"]) > (1 << w - 1) + extra + 1:
                self.last(first, far, extra)
                return []  # small numbers are below that anyway
            return [self.put(less, 1, self.last(first, far, extra), other)]
        if varying == x:  # the first one has, as long as it does not fall below zero
            return [self.put(less, 1, first, other), self.put("ule", 1, far, first)]
        if not falls:
            self.last(first, far, extra)
            return [self.put(less, 1, other, first)]
        self.few(other, w - 2)
        return [self.put(less, 1, self.put("add", w, other, far), first)]

    def apart(self, x, y):
        w = self.nodes[x]["w"]
        _, other, first, far, falls, extra = self.sides(x, y)
        if extra or far is None:
            raise NoGuard("no steady way towards the other value")
        if falls:
            self.few(other, w - 2)
            return [self.put("ult", 1, self.put("add", w, other, far), first)]
        return [self.put("ult", 1, self.last(first, far, 0), other)]

    def enough(self, least):
        """The test that there are at least so many turns, or None if nobody knows before the loop or it is always true."""
        trip = self.c["trip"]["counted_exits"]
        try:
            count = self.count if self.count is not None else self.plain(trip[0]["count"]) if trip else None
        except NoGuard:
            return None
        if count is None:
            return None
        t = self.put("ule", 1, self.const(self.nodes[count]["w"], least), count)
        if self.nodes[t]["op"] != "const":
            return t
        if self.nodes[t]["v"] == "0":
            raise NoGuard("too few turns")
        return None

    def sizes(self):
        """The tests that everything is small enough, one for each width."""
        for w, (values, bits) in self.small.items():
            if values:
                one = values[0]
                for v in values[1:]:
                    one = self.put("or", w, one, v)
                yield self.put("ult", 1, one, self.const(w, 1 << bits))


def suitable(contract):
    m = contract["metadata"]
    return (contract["kind"] == "loop" and contract["contract_complete"] and not schema.guarded(contract) and m["innermost"] and m["blocks"] <= MOST_BLOCKS
            and m["instructions"] <= MOST_INSTRUCTIONS and not any(e["kind"] in schema.CALLS for e in contract["effects"]))


def worth(guard, first, ways, exits_left):
    """Whether a second copy pays, as far as one can tell without running the program. The test costs something every time the loop is
    entered, and what it saves depends on the number of turns. It pays if it is cheap for what it removes, or if a single way out
    is left (still bounded by SINGLE_EXIT_PER_WAY * ways so huge switch/branch guards cannot slip through), since LLVM can then
    vectorize the loop or replace it by a call. The number 5 was chosen on Train: loops that copy or compare gain, and loops that
    scan a few bytes with a single check lose. The number of turns, if it is looked at first, is not part of that price: it is there
    so that few turns do not pay the rest."""
    return operations(guard, first) <= (SINGLE_EXIT_PER_WAY if exits_left == 1 else PER_WAY) * ways


def operations(ops, first=None):
    """How many there are, without those that only the first part needs."""
    seen, stack = set() if first is None else {first}, [len(ops) - 1]
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack += ops[i].get("a", [])
    return sum(ops[i]["op"] not in ("const", "arg", "value") for i in seen) - (0 if first is None else 2)  # nor it, nor the `and` that joins it


def pays(cost, ways):
    """The number of turns from which a test of `cost` operations pays that closes so many ways."""
    return max(FEWEST, -(-MARGIN * cost // (SAVED * max(1, ways))))


def searches(contract):
    """Whether the loop can end for another reason than a panic or that all turns are done."""
    counted = {x["block"] for x in contract["trip"]["counted_exits"]}
    return any(x["target_kind"] != "noreturn_panic" and x["from_block"] not in counted for x in contract["exits"])


def panics(contract):
    return [i for i, x in enumerate(contract["exits"]) if x["target_kind"] == "noreturn_panic" and "in_call" not in x and x["to_block"] is not None]


def guard(contract, exits, lean=True):
    """(copy of the contract that takes a test for granted, the test, which operation of it comes first or None). If the test is true none of these exits can be taken, or so
    we guess. The test is a list of operations, each on earlier ones, the last one is the result: what the manifest will say. The
    copy takes that very list for granted, read back.
    `lean`: and nothing else about the time before the loop. A proof that needs less is as good, and found sooner."""
    g = Guess(contract)
    if lean:
        g.c["body"]["entry_conditions"] = []
        for v in g.c["live_ins"]:
            v["def"] = None
    before, tests = len(contract["body"]["nodes"]), []
    some = [t for i in exits for t in g.always(g.c["exits"][i]["cond"], False)]
    for t in (*g.first, *some):
        if _unreachable(g.nodes, t):
            raise NoGuard("an unreachable bound")
    for t in (*g.first, *g.sizes(), *some):
        if g.nodes[t]["op"] == "const":
            if g.nodes[t]["v"] == "0":
                raise NoGuard("never")
        elif t not in tests:
            tests.append(t)
    if not tests:
        raise NoGuard("nothing to test")
    if sum(n["op"] not in ("const", "livein") for n in g.nodes[before:]) > MOST_OPS:
        raise NoGuard("a long test")
    enough = None if searches(contract) else g.enough(pays(operations(written(g.c, tests)), len({(contract["exits"][i]["from_block"], contract["exits"][i]["to_block"]) for i in exits})))
    ops, first = written(g.c, [enough, *tests] if enough is not None else tests), None
    if enough is not None:
        first = len(written(g.c, [enough])) - 1
    g.c["body"]["entry_conditions"] = g.c["body"]["entry_conditions"] + read(g.c, ops)
    return schema.validate(g.c), ops, first


def written(contract, tests):
    nodes, out, at = contract["body"]["nodes"], [], {}

    def put(i):
        if i not in at:
            n = nodes[i]
            if n["op"] == "const":
                x = {"op": "const", "w": n["w"], "v": n["v"]}
            elif n["op"] == "livein":
                v = contract["live_ins"][n["x"]]
                x = {"op": "arg", "w": n["w"], "at": v["arg"]} if v["kind"] == "argument" else {"op": "value", "w": n["w"], "block": v["made_at"][0], "at": v["made_at"][1]}
            else:
                x = {"op": n["op"], "w": n["w"], "a": [put(a) for a in n["a"]]}
            out.append(x)
            at[i] = len(out) - 1
        return at[i]
    last = None
    for t in tests:
        t = put(t)
        if last is not None:
            out.append({"op": "and", "w": 1, "a": [last, t]})
            t = len(out) - 1
        last = t
    return out


def read(contract, ops):
    """The test as new nodes of the contract. Returns those that all have to be true."""
    nodes, at = contract["body"]["nodes"], []
    for x in ops:
        if x["op"] in ("arg", "value"):
            here = [i for i, n in enumerate(nodes) if n["op"] == "livein" and n["w"] == x["w"]
                    and (lambda v: (v["kind"] == "argument" and v["arg"] == x["at"]) if x["op"] == "arg" else v["kind"] not in ("argument", "phi_entry") and v["made_at"] == [x["block"], x["at"]])(contract["live_ins"][n["x"]])]
            if len(here) != 1:
                raise NoGuard("a value that the loop does not use")
            at.append(here[0])
            continue
        nodes.append({"op": "const", "w": x["w"], "v": x["v"]} if x["op"] == "const" else {"op": x["op"], "w": x["w"], "a": [at[a] for a in x["a"]]})
        at.append(len(nodes) - 1)
    out, stack = [], [len(ops) - 1]
    while stack:
        i = stack.pop()
        if ops[i]["op"] == "and" and ops[i]["w"] == 1:
            stack += ops[i]["a"]
        else:
            out.append(at[i])
    return out


def best(contract, todo, dead):
    """The test under which most of the exits `todo` go. `dead(copy of the contract, exit)` asks the gate. (that copy, test, its first part, exits) or None."""
    found = _best(contract, todo, dead, True)
    return found if found and len(found[3]) == len(todo) else _best(contract, todo, dead, False) or found


def _lower_bound(nodes, i):
    """Non-negative constant lower bound carried by `i` (a constant or non-wrapping `+ extra`), or 0."""
    n = nodes[i]
    if n["op"] == "const":
        return int(n["v"])
    if n["op"] == "add":
        half = 1 << (n["w"] - 1)
        return max((int(nodes[a]["v"]) for a in n["a"] if nodes[a]["op"] == "const" and int(nodes[a]["v"]) < half), default=0)
    return 0


def _unreachable(nodes, i):
    """Whether boolean test `i` requires a runtime value to reach at least `REACH` (e.g. `len > u16::MAX or u32::MAX`)."""
    n = nodes[i]
    op, a = n["op"], n.get("a", ())
    if op == "not":
        inner = nodes[a[0]]
        iop, ia = inner["op"], inner.get("a", ())
        if iop in ("ult", "ule") and nodes[ia[1]]["op"] == "const" and nodes[ia[0]]["op"] != "const":
            return int(nodes[ia[1]]["v"]) + (iop == "ule") >= REACH
        if iop in ("slt", "sle") and nodes[ia[1]]["op"] == "const" and nodes[ia[0]]["op"] != "const":
            v, half = int(nodes[ia[1]]["v"]), 1 << (nodes[ia[1]]["w"] - 1)
            return v < half and v + (iop == "sle") >= REACH
        return False
    if op in ("ult", "ule"):
        if nodes[a[1]]["op"] == "const":
            return False
        return _lower_bound(nodes, a[0]) + (op == "ult") >= REACH
    if op in ("slt", "sle"):
        if nodes[a[1]]["op"] == "const" or nodes[a[0]]["op"] != "const":
            return False
        v, half = int(nodes[a[0]]["v"]), 1 << (nodes[a[0]]["w"] - 1)
        return v < half and v + (op == "slt") >= REACH
    return False


def _function_span(contract):
    """Lower bound on the enclosing function's block count from block indices present in `contract`."""
    hi = contract["metadata"].get("header_block", 0)
    for x in contract.get("exits", ()):
        hi = max(hi, x.get("from_block", 0), x.get("to_block") or 0)
    for v in contract.get("live_ins", ()):
        at = v.get("made_at")
        if at:
            hi = max(hi, at[0])
    return hi + 1


def _best(contract, todo, dead, lean):
    try:
        c, ops, first = guard(contract, todo, lean)
        if all(dead(c, i) for i in todo):
            return c, ops, first, todo
    except NoGuard:
        pass
    if contract["metadata"].get("depth", 1) >= 2 and _function_span(contract) >= LARGE_FUNCTION_BLOCKS:
        return None  # partial panic elimination in a nested loop of a large function cannot unlock vectorization and inflates spills
    good = []
    for i in todo if len(todo) > 1 else ():
        try:
            if dead(guard(contract, [i], lean)[0], i):
                good.append(i)
        except NoGuard:
            continue
    while good:
        try:
            c, ops, first = guard(contract, good, lean)
        except NoGuard:
            good.pop()
            continue
        return (c, ops, first, good) if all(dead(c, i) for i in good) else None
    return None
