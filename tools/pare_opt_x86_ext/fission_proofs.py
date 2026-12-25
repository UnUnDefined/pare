#!/usr/bin/env python3
"""Proofs behind the loops of llvm-plugin/evis/evis_vec_fission.cpp: a turn needs what the turn before it left behind, and inside of a turn most of the work is one
operation on numbers that do not depend on each other. Bitwuzla and Z3 both have to agree to everything. `fission_planner.py` asks for them, loop by loop.

  turn      F0. One turn of the contract of layer 1 leaves in every cell, in every stream and in every carried value what the lanes of the plugin say, and touches nothing else.
            The loop goes on up to turn T - 1 and ends there, with T from the formula of the plugin. `turn`
  hazard    F1. No lane of a vector needs what another lane of the same vector makes, and a chain does its operations in the order of the source. `hazard`
  block     F2. The machine code of a turn does the same for all data, and reads and writes exactly the bytes that the loop itself reads and writes. `block`
  entrance  F3. The machine code of what stands in front of the fast loop: if it lets a run in, it says how many turns there are, areas that have to be apart are, and no coefficient
            is -32768 where that matters. `entrance`
  corner    F4. `vpmulhrsw` is the rounded product with saturation for all pairs of numbers but one, -32768 and -32768. `corner`
  frozen    F5. Everything that comes from the program goes through a `freeze`, and no operation promises anything (`nsw` and the like). `frozen`

By induction over the turns the fast loop is the loop: turns stay in their order, a turn reads everything before it writes, and the state is in registers in between.

HOW A TURN IS PROVED. A formula of the contract and one of the machine have little in common, and eight products one after the other are too much for any solver. So the terms are cut:
every subterm that has the values of a lane, on some random numbers, is claimed to be that lane, and stands for a new symbol from there on (`Cuts`). A claim has the operands of
one lane in it, mostly two numbers of 16 bits. The random numbers only say what to claim. If the claims hold, the terms are equal by induction over their size, and if one
does not, `Cuts` makes do without it, and in the end there is no proof.

Not proved, only tested: that LLVM compiles the turn in its place to what it makes of it alone, and what `lower` does around it. LLVM's alias analysis is believed where an entry
of `apart` says so. Operations on floating-point numbers have no place here: the plugin does not take them, docs/w4_fission_report.md says why.
"""
import hashlib
import json
import random
import re
import signal
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402
from pare_contract import region as regions, schema, solvers as contract_solvers, verify  # noqa: E402
from pare_opt_x86_ext import kernels, machine, planner, proofs, turns  # noqa: E402
from pare_opt_x86_ext.machine import I, X  # noqa: E402
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import bv, conj, disj, extract, require  # noqa: E402

BITS = 128  # of a vector
MOST = 1 << 48  # turns: kMostTurns in the plugin
FARTHEST = 4096
MANY = 48  # random runs that say which subterms may be lanes
TRIES = 400  # of one such claim with numbers of its own
ARGS = proofs.ARGS
HERE = proofs.HERE
No = planner.No


# -- what a lane does -------------------------------------------------------------------------------------------------------------

def _clamp(x, w):
    low, top = bv(-(1 << w - 1), x.size()), bv((1 << w - 1) - 1, x.size())
    return extract(w - 1, 0, z.If(x < low, low, z.If(x > top, top, x)))


def _wide(f):
    return lambda x, y: _clamp(f(z.SignExt(2, x), z.SignExt(2, y)), x.size())


def _product(x, y, signed=True):
    more = z.SignExt if signed else z.ZeroExt
    return more(x.size(), x) * more(y.size(), y)


def _rounded(x, y):
    return _product(x, y) + bv(1 << x.size() - 2, 2 * x.size())


def _saturated(x, y):
    """(x * y + 2^14) >> 15, and 2^15 - 1 where that does not fit: only -2^15 * -2^15 does not"""
    return _clamp(_rounded(x, y) >> bv(x.size() - 1, 2 * x.size()), x.size())


OPS = {
    "add": lambda x, y: x + y, "sub": lambda x, y: x - y, "or": lambda x, y: x | y, "xor": lambda x, y: x ^ y, "and": lambda x, y: x & y, "mul": lambda x, y: x * y,
    "sadds": _wide(lambda x, y: x + y), "ssubs": _wide(lambda x, y: x - y),
    "uadds": lambda x, y: z.If(z.ULT(x + y, x), bv(-1, x.size()), x + y), "usubs": lambda x, y: z.If(z.ULT(x, y), bv(0, x.size()), x - y),
    "smin": lambda x, y: z.If(x < y, x, y), "smax": lambda x, y: z.If(x < y, y, x), "umin": lambda x, y: z.If(z.ULT(x, y), x, y), "umax": lambda x, y: z.If(z.ULT(x, y), y, x),
    "mulrs": lambda x, y: extract(2 * x.size() - 2, x.size() - 1, _rounded(x, y)), "mulrs_sat": _saturated,
    "mulq": lambda x, y: extract(2 * x.size() - 2, x.size() - 1, _product(x, y)),
    "mulhs": lambda x, y: extract(2 * x.size() - 1, x.size(), _product(x, y)), "mulhu": lambda x, y: extract(2 * x.size() - 1, x.size(), _product(x, y, False)),
    "shl": lambda x, y: x << y, "lshr": lambda x, y: z.LShR(x, y), "ashr": lambda x, y: x >> y,
}
CHAINS = ("add", "sub", "sadds", "ssubs", "uadds", "usubs", "or", "xor")  # x op 0 = x
WORDS = ("mulrs", "mulrs_sat", "mulq", "mulhs", "mulhu")
SHIFTS = ("shl", "lshr", "ashr")


class Turn:
    """The text of a turn, `PreparedFission::write` in the plugin. Whatever is not as it should be is a `Reject`."""

    def __init__(self, text):
        d = self.d = json.loads(text)
        require(d["fission"] == 1 and d["w"] in (16, 32) and d["lanes"] * d["w"] == BITS, "a turn of another kind")
        self.w, self.unit, self.lanes = d["w"], d["w"] // 8, d["lanes"]
        self.nodes, self.objects, self.syms = d["nodes"], d["objects"], d["syms"]
        require(all(w in range(1, 65) for w in self.syms), "a symbol of another width")
        for i, n in enumerate(self.nodes):
            if "a" in n:
                a, b = n["a"]
                require(n["op"] in OPS and 0 <= a < i and 0 <= b < i, f"node {i} is no operation on nodes before it")
                require(n["op"] not in WORDS or self.w == 16, "an operation on words")
                require(n["op"] not in SHIFTS or self.nodes[b].get("op") == "const" and self.nodes[b]["v"] < self.w, "a shift that is no number")
            elif n["op"] in ("cell", "in"):
                require(0 <= n["object"] < len(self.objects) and self.objects[n["object"]]["stream"] == (n["op"] == "in"), "a leaf in no area")
                self.inside(n["object"], n["off"])
            else:
                require(n["op"] == "const" and 0 <= n["v"] < 1 << self.w or n["op"] == "phi" and 0 <= n["n"] < len(d["phis"]) or n["op"] == "sym" and self.syms[n["n"]] >= self.w, f"node {i} is nothing that is known")
        self.cells = {(k, off): n for k, off, n in d["cells"]}
        self.outs = {(k, off): n for k, off, n in d["outs"]}
        require(len(self.cells) == len(d["cells"]) and len(self.outs) == len(d["outs"]), "a place that is written twice")
        for some, stream in ((self.cells, False), (self.outs, True)):
            for k, off in some:
                require(self.objects[k]["stream"] == stream and self.objects[k]["writes"], "something is written where nothing is")
                self.inside(k, off)
        for at in (sorted(self.outs), sorted(set(self.cells) | {(n["object"], n["off"]) for n in self.nodes if n["op"] == "cell"})):
            require(all(k != j or b - a >= self.unit for (k, a), (j, b) in zip(at, at[1:])), "numbers that overlap in memory")
        for o in self.objects:
            require(o["hi"] - o["lo"] <= FARTHEST and abs(o["lo"]) <= FARTHEST and abs(o["stride"]) <= FARTHEST and bool(o["stride"]) == o["stream"], "an area that is too large")
            require(o["root"]["c"] == "0", "an area with a number in its root")
        self.apart()

    def inside(self, k, off):
        require(self.objects[k]["lo"] <= off <= off + self.unit <= self.objects[k]["hi"], "a byte outside of its area")

    def apart(self):
        """Every two areas of which one is written have to be apart, but for a stream that is only read and one that is only written: turns keep their order, and a turn reads first."""
        said = {(a, b) for a, b, _ in self.d["apart"]}
        for a, x in enumerate(self.objects):
            for b, y in enumerate(self.objects[a + 1:], a + 1):
                if not (x["writes"] or y["writes"]) or (a, b) in said:
                    continue
                free = x["stream"] and y["stream"] and x["writes"] != y["writes"] and not (x["writes"] and x["reads"]) and not (y["writes"] and y["reads"])
                require(free, "nobody asks whether two areas are apart")

    def leaves(self):
        return [i for i, n in enumerate(self.nodes) if "a" not in n]

    def results(self):
        """Every node that anybody wants after the turn"""
        return [*self.cells.values(), *self.d["phis"], *self.outs.values(), *(x["node"] for x in self.d["leaves"] if x["kind"] == "lane")]

    def below(self, roots):
        seen, todo = set(), list(roots)
        while todo:
            i = todo.pop()
            if i not in seen:
                seen.add(i)
                todo += self.nodes[i].get("a", ())
        return seen

    def values(self, leaf):
        """A term for each node. `leaf`: node -> term"""
        out = []
        for i, n in enumerate(self.nodes):
            out.append(OPS[n["op"]](*(out[j] for j in n["a"])) if "a" in n else bv(n["v"], self.w) if n["op"] == "const" else leaf(i))
        return out

    def affine(self, a, symbol):
        """What stands in "x0" or "root" as a term. `symbol`: number -> term of its width"""
        w, out = a["w"], bv(int(a["c"]), a["w"])
        for i, ext, k in a["terms"]:
            x = symbol(i)
            require(x.size() == self.syms[i] and (ext in (1, 2) or x.size() == w), "a symbol of another width")
            x = extract(w - 1, 0, x) if x.size() > w else (z.SignExt if ext == 2 else z.ZeroExt)(w - x.size(), x) if x.size() < w else x
            out = out + x * bv(int(k), w)
        return out

    def turns(self, symbol):
        """(how many turns the loop has once it is entered, as 64 bits, and when that is right): `Entrance::turns`"""
        t = self.d["trip"]
        x, y, step = self.affine(t["x0"], symbol), self.affine(t["limit"], symbol), t["step"]
        require(step and (t["kind"] == "equal" and abs(step) <= 256 and abs(step) & abs(step) - 1 == 0 or t["kind"] in ("unsigned", "signed") and abs(step) == 1), "a loop that counts in another way")
        if step < 0:
            x, y = y, x
        d, fine = y - x, z.BoolVal(True)
        if t["kind"] == "equal":
            fine, d = d & bv(abs(step) - 1, d.size()) == 0, z.LShR(d, bv(abs(step).bit_length() - 1, d.size()))
        else:
            d = z.If(z.ULT(x, y) if t["kind"] == "unsigned" else x < y, d, bv(0, d.size()))
        return (z.ZeroExt(64 - d.size(), d) if d.size() < 64 else d) + bv(1), fine


# -- one term is one lane, piece by piece ---------------------------------------------------------------------------------------------

HARD = (0x8000, 0x8001, 0x7FFF, 0, 1, 0xFFFF, 0x4000, 0xC000)


def _numbers(symbols, runs):
    """Values for symbols (name, bits), run after run: the same hard number everywhere first, as -32768 times -32768 is what nobody meets by chance"""
    rng = random.Random(7)
    for x in HARD:
        yield {name: x * 0x0001000100010001 & (1 << bits) - 1 for name, bits in symbols}
    for _ in range(runs):
        yield {name: _edges(rng, bits) for name, bits in symbols}


def _edges(rng, bits):
    pick = rng.randrange(4)
    if pick == 0:
        return rng.getrandbits(bits)
    out = 0
    for k in range(0, bits, 16):  # lanes that hold what is hardest: the ends of the range, small numbers
        out |= (rng.choice(HARD) if rng.randrange(pick + 1) == 0 else rng.getrandbits(16)) << k
    return out & (1 << bits) - 1


class Cuts:
    """`roots`: [(what, term, node)]: this term is to be this node, or the same number with a sign if it is wider. `leaves`: node -> term. `given`: what is known about leaves"""

    def __init__(self, turn, roots, leaves, skip=frozenset(), given=()):
        self.turn, self.roots, self.skip, self.facts = turn, roots, skip, list(given)
        self.leaves = leaves
        self.order, self.new = [], {}  # subterms, those that it is made of first; id -> what stands for it
        seen, stack = set(), [(t, False) for _, t, _ in reversed(roots)]
        while stack:
            t, ready = stack.pop()
            if ready:
                self.order.append(t)
            elif t.get_id() not in seen:
                seen.add(t.get_id())
                stack.append((t, True))
                stack += [(c, False) for c in reversed(t.children())]
        self.vars, self.value, self.tried = {}, {}, {}
        self.known = {i: bv(n["v"], turn.w) if n["op"] == "const" else leaves.get(i) for i, n in enumerate(turn.nodes) if "a" not in n}
        # A lane that is a piece of something wider gets a symbol of its own, and the machine may take the piece in several steps. Whoever still looks at the whole gets told what it is.
        self.pieces, self.apart, swap, wide = {}, {}, [], []
        for i, x in leaves.items():
            if not z.is_const(x):
                self.known[i] = self.apart[i] = self.pieces[x.get_id()] = z.BitVec(f"leaf{i}", turn.w)
                swap.append((x, self.known[i])), wide.append(self.known[i] == x)
        self.given = [(frozenset(_names(g)), g) for g in [*(z.substitute(g, *swap) if swap else g for g in given), *wide]]

    def candidates(self):
        """[(place in `order`, node)] of subterms with the values of an operation, in all runs"""
        w, words = self.turn.w, [(k, t) for k, t in enumerate(self.order) if z.is_bv(t) and t.size() >= self.turn.w and not z.is_bv_value(t)]
        needed = self.turn.below(self.turn.results())
        used = [i for i, n in enumerate(self.turn.nodes) if i in needed and ("a" in n or i in self.apart)]
        lanes = self.turn.values(lambda i: self.leaves[i] if i in self.leaves else z.BitVec(f"unused{i}", w))
        run = solver.Evaluator([conj(z.BoolVal(True), *self.facts), *(t for _, t in words), *(lanes[i] for i in used)])
        symbols = {t.decl().name(): t.size() if z.is_bv(t) else 1 for t in [*self.order, *(s for x in lanes for s in _symbols(x))] if z.is_const(t) and t.decl().kind() == z.Z3_OP_UNINTERPRETED}
        rows = [run.run(values) for values in _numbers(sorted(symbols.items()), MANY)]
        columns = list(zip(*(row[1:] for row in rows if row[0])))
        by = {}
        for i, column in zip(used, columns[len(words):]):
            by.setdefault(column, i)
        out = []
        for (k, t), column in zip(words, columns):
            low = tuple(x & (1 << w) - 1 for x in column)
            i = by.get(low)
            if i is None or t.size() > w and any(x != (y - (y >> w - 1 << w)) % (1 << t.size()) for x, y in zip(column, low)):
                continue
            out.append((k, i))
        return out

    def lane(self, i):
        """A node over the symbols of other nodes"""
        if self.value.get(i) is None:
            n = self.turn.nodes[i]
            require("a" in n, f"node {i} is nothing that this side knows")
            self.value[i] = OPS[n["op"]](*(self.lane(j) for j in n["a"]))
        return self.value[i]

    def signed(self, x, size):
        return z.SignExt(size - x.size(), x) if size > x.size() else x

    def queries(self):
        """[(name, claim that has to have no model, the subterms that it is about: None for one that has to hold)]"""
        at = {k: i for k, i in self.candidates() if k not in self.skip}
        while True:
            out, wrong = self.cut(at)
            if not wrong:
                break
            at = {k: i for k, i in at.items() if k not in wrong}
        unique = {}
        for name, bad, k in out:
            unique.setdefault(bad.get_id(), (name, bad, set()))[2].add(k)
        return list(unique.values())

    def cut(self, at):
        """(claims, places where one is wrong already for some number that a few tries find). A subterm that is no lane stays as it is, and what it is a part of is looked at like that."""
        w, claimed, out, wrong, self.new = self.turn.w, {}, [], set(), {}
        self.vars = {i: self.apart[i] if i in self.apart else z.BitVec(f"lane{i}", w) for i in sorted(set(at.values()))}
        self.value = dict(self.known)
        for i, n in enumerate(self.turn.nodes):  # what a lane is in terms of the lanes that it is made of
            if i in self.vars:
                claimed[i] = OPS[n["op"]](*(self.lane(j) for j in n["a"])) if "a" in n else self.leaves[i]
                self.value[i] = self.vars[i]
        for k, t in enumerate(self.order):
            mine = self.pieces.get(t.get_id())
            if mine is not None:
                self.new[t.get_id()] = mine
                continue
            mine = _again(t, [self.new[c.get_id()] for c in t.children()])
            if k in at:
                i = at[k]
                want = self.signed(self.vars[i], t.size())
                if not z.eq(mine, want):
                    inside, full = any(z.eq(x, self.vars[i]) for x in _symbols(mine)), self.signed(claimed[i], t.size())
                    bad = self.about(mine != (want if inside else full))  # x + 0 in a lane that is done: this is the lane again, and nobody has to ask what it is made of
                    if inside and self.refuted(bad):  # it is, but only for numbers that such a lane has
                        bad = self.about(z.substitute(mine, (self.vars[i], claimed[i])) != full)
                    if self.refuted(bad):
                        wrong.add(k)
                        want = mine
                    else:
                        out.append((f"node {i} at {k}", bad, k))
                mine = want
            self.new[t.get_id()] = mine
        for what, t, i in self.roots:
            require(t.size() >= w, f"{what} is narrower than a lane")
            mine, want = self.new[t.get_id()], self.signed(self.lane(i), t.size())
            if not z.eq(mine, want):
                out.append((what, self.about(mine != want), None))
        return out, wrong

    def about(self, bad):
        names = _names(bad)
        return self.renamed(_sorted(conj(*(g for about, g in self.given if about <= names), bad)))

    def refuted(self, bad):
        """A model of a wrong claim is mostly easy to find, and then nobody has to ask a solver."""
        if bad.get_id() not in self.tried:
            run = solver.Evaluator([bad])
            symbols = sorted((t.decl().name(), t.size() if z.is_bv(t) else 1) for t in _symbols(bad) if t.decl().kind() == z.Z3_OP_UNINTERPRETED)
            self.tried[bad.get_id()] = bad, any(run.run(values)[0] for values in _numbers(symbols, TRIES))
        return self.tried[bad.get_id()][1]

    def renamed(self, bad):
        """The same question about other lanes is the same question"""
        found, stack, seen = [], [bad], set()
        while stack:
            t = stack.pop()
            if t.get_id() in seen:
                continue
            seen.add(t.get_id())
            if z.is_const(t) and t.decl().kind() == z.Z3_OP_UNINTERPRETED:
                found.append(t)
            stack += reversed(t.children())
        return z.substitute(bad, *((t, z.Const(f"v{k}", t.sort())) for k, t in enumerate(found))) if found else bad

    def whole(self):
        """The same without any cuts: the questions for a counterexample"""
        lanes = self.turn.values(lambda i: self.leaves[i])
        return [(what, conj(*self.facts, t != self.signed(lanes[i], t.size()))) for what, t, i in self.roots]


def _symbols(term):
    seen, stack = set(), [term]
    while stack:
        t = stack.pop()
        if t.get_id() not in seen:
            seen.add(t.get_id())
            stack += t.children()
            if z.is_const(t):
                yield t


def _names(term):
    return {t.decl().name() for t in _symbols(term) if t.decl().kind() == z.Z3_OP_UNINTERPRETED}


def _again(t, children):
    """The same operation on other operands"""
    if all(z.eq(a, b) for a, b in zip(t.children(), children)):
        return t
    args = (z.Ast * len(children))(*(c.as_ast() for c in children))
    return z.z3._to_expr_ref(z.Z3_update_term(t.ctx_ref(), t.as_ast(), len(children), args), t.ctx)


def _sorted(term):
    """x * y and y * x are two circuits, and Z3 needs minutes to see that they do the same. So the factors of a product stand in the order of the symbols in them."""
    new, names, stack = {}, {}, [(term, False)]
    while stack:
        t, ready = stack.pop()
        k = t.get_id()
        if not ready:
            if k not in new:
                stack += [(t, True), *((c, False) for c in t.children())]
            continue
        children = t.children()
        names[k] = {t.decl().name()} if z.is_const(t) and t.decl().kind() == z.Z3_OP_UNINTERPRETED else set().union(*(names[c.get_id()] for c in children))
        if t.decl().kind() == z.Z3_OP_BMUL and len(children) == 2:
            children.sort(key=lambda c: sorted(names[c.get_id()]))
        new[k] = _again(t, [new[c.get_id()] for c in children])
    return new[term.get_id()]


def cut_queries(turn, roots, leaves, more=(), given=()):
    """Queries for `solver.conclude`. A subterm that only looked like a lane is taken out again, and the rest has to do without it."""
    skip = frozenset()
    for _ in range(4):
        cuts = Cuts(turn, roots, leaves, skip, given)
        found = cuts.queries()
        said = solver.decide([(name, bad) for name, bad, _ in found], budget_ms=proofs.BUDGET_MS, stop_early=False) if found else {"failed": {}}
        wrong = set().union(*(some for name, _, some in found if name in said["failed"])) - {None}
        if not wrong:
            break
        skip |= wrong
    return [*more, *((name, bad) for name, bad, _ in found)] or [("the same terms", z.BoolVal(False))]


# -- F0: a turn of the contract ----------------------------------------------------------------------------------------------------------

class Cells(verify.Memory):
    """Memory as the plugin sorts it: cells that stay, streams that move by the same number of bytes in each turn. An access that fits nowhere ends the check."""

    def __init__(self, b, turn, k, symbol):
        super().__init__(b, "M")
        self.turn, self.k, self.held, self.did, self.asked = turn, k, {}, set(), 0
        self.roots = [self.affine(o["root"], symbol) for o in turn.objects]
        self.leaf = {}
        for i, n in enumerate(turn.nodes):
            if n["op"] in ("cell", "in"):
                self.leaf[i] = b.sym(f"{n['op']}{n['object']}[{n['off']}]", turn.w)
                for j in range(turn.unit):
                    require((n["object"], n["off"] + j) not in self.held, "a byte of two leaves")
                    self.held[n["object"], n["off"] + j] = self.leaf[i], j
        self.wrote = {}

    def affine(self, a, symbol):
        b, out = self.b, self.b.const(a["w"], int(a["c"]))
        for i, ext, k in a["terms"]:
            x = symbol(i)
            x = b.sext(x, a["w"]) if ext == 2 and x.w < a["w"] else b.zext(x, a["w"]) if x.w < a["w"] else x
            out = b.add(out, b.scale(x, int(k)))
        return out

    def again(self):
        return self

    def key(self):
        self.asked += 1
        return f"memory{self.asked}"

    def always(self, guard):
        if not (guard.op == "const" and guard.val) and not verify.prove(self.b, [], guard, verify.Stats()):
            raise No("a turn uses memory for some data only")

    def place(self, addr, n):
        for k, (o, root) in enumerate(zip(self.turn.objects, self.roots)):
            d = self.b.sub(addr, self.b.add(root, self.b.scale(self.k, o["stride"])))
            if d.op == "const":
                off = turns.signed(d.val, 64)
                if not o["lo"] <= off <= off + n <= o["hi"]:
                    raise No("a turn uses more bytes than the plugin says")
                return k, off
        raise No("a turn uses memory that the plugin does not mention")

    def glue(self, parts):
        b, runs = self.b, []
        for v, i in parts:
            if runs and runs[-1][0] is v and runs[-1][2] == i:
                runs[-1][2] += 1
            else:
                runs.append([v, i, i + 1])
        return b.concat(*(b.ext(v, 8 * lo, 8 * (hi - lo)) for v, lo, hi in reversed(runs)))

    def read(self, guard, addr, n):
        self.always(guard)
        k, off = self.place(addr, n)
        o = self.turn.objects[k]
        if o["stream"] and self.wrote:
            raise No("a turn reads a stream after it has written one")
        if not o["reads"] or any((k, off + i) not in self.held for i in range(n)):
            raise No("a turn reads something that the plugin does not mention")
        self.did |= {(k, off + i) for i in range(n)}
        return self.glue([self.held[k, off + i] for i in range(n)])

    def write(self, guard, addr, value):
        self.always(guard)
        n = value.w // 8
        k, off = self.place(addr, n)
        if not self.turn.objects[k]["writes"]:
            raise No("a turn writes where the plugin says that it only reads")
        to = self.wrote if self.turn.objects[k]["stream"] else self.held
        for i in range(n):
            if to is self.wrote and (k, off + i) in to:
                raise No("a turn writes the same place of a stream twice")
            to[k, off + i] = value, i
        return self

    def size(self, guard, n):
        self.always(guard)
        if n.op != "const" or n.val > 256:
            raise No("a block of memory whose size is not known")
        return n.val

    def fill(self, guard, addr, value, n):
        for i in range(self.size(guard, n)):
            self.write(guard, self.b.add(addr, self.b.const(64, i)), value)
        return self

    def copy(self, guard, dst, src, n):
        n = self.size(guard, n)
        got = [self.read(guard, self.b.add(src, self.b.const(64, i)), 1) for i in range(n)]
        (a, x), (c, y) = self.place(src, n), self.place(dst, n)
        if self.turn.objects[a]["stream"] or self.turn.objects[c]["stream"]:
            raise No("a block of a stream is moved")
        held = [self.held[a, x + i] for i in range(n)]  # with whole numbers in their places
        for i, one in enumerate(got):
            self.write(guard, self.b.add(dst, self.b.const(64, i)), one)
            self.held[c, y + i] = held[i]
        return self

    def forget(self, guard, name):
        raise No("a turn calls something")

    def compare(self, *_):
        raise No("a turn compares blocks of memory")

    def find(self, *_):
        raise No("a turn searches memory")


def in_z3(terms):
    """Terms of a contract as terms of Z3, by the text that both solvers get in all proofs about contracts. ([term], {name of a symbol: its name there})"""
    text = contract_solvers.smtlib(terms, True)
    names = re.findall(r"^\(assert \(= (.*) #b1\)\)$", text, re.M)
    require(len(names) == len(terms), "a term without a name")
    text = re.sub(r"^\((?:assert|check-sat|set-logic).*$", "", text, flags=re.M)
    text += "".join(f"(declare-const out{i} (_ BitVec {t.w}))\n(assert (= out{i} {name}))\n" for i, (t, name) in enumerate(zip(terms, names)))
    out = [f.arg(1) for f in z.parse_smt2_string(text)]
    require(len(out) == len(terms), "a term that was lost")
    return out


class Contract:
    """One turn of the contract of layer 1 on the symbols of the plugin: turn K, for any K below T"""

    def __init__(self, contract, about, text):
        self.turn, self.c, self.about = Turn(text), contract, about
        if len(about["syms"]) != len(self.turn.syms) or len(about["phis"]) != len(self.turn.d["phis"]) or len(about["leaves"]) != len(self.turn.d["leaves"]):
            raise No("the description is not the one that was hashed")
        b = self.b = verify.builder()
        self.k = b.sym("K", 64)
        self.loop = loop = verify.Region(contract, b)
        self.syms = []
        for j, (what, w) in enumerate(zip(about["syms"], self.turn.syms)):
            self.syms.append(b.sym(f"global:{what['global']}" if "global" in what else f"s{j}", w))
            if "arg" in what:
                loop.args[what["arg"]] = self.syms[j]
            elif "at" not in what and "global" not in what:
                raise No("a value from outside that nobody can name")
        lanes = {n["n"] for n in self.turn.nodes if n["op"] == "sym"}
        for i, l in enumerate(contract["live_ins"]):
            w = loop.nodes[l["node"]]["w"]
            j = next((j for j, what in enumerate(about["syms"]) if "at" in what and what["at"] == l.get("made_at") or l["kind"] == "argument" and what.get("arg") == l["arg"]), None)
            if j is not None:
                if self.turn.syms[j] != w:
                    raise No("a value from outside of another width")
                if w > self.turn.w and j in lanes:  # a number that stands in a lane, and the program has it with its sign in front of it
                    d = loop.nodes[l["def"]] if l["def"] is not None else {}
                    if d.get("op") != "sext" or loop.nodes[d["a"][0]]["w"] != self.turn.w:
                        raise No("a wide value from outside in a lane")
                    self.syms[j] = b.sext(b.sym(f"s{j}low", self.turn.w), w)
                loop.live[i] = self.syms[j]
            elif l["def"] is None:
                loop.live[i] = b.sym(f"other{i}", w)
        start, state = loop.claims(self.k), {}
        for j, what in enumerate(about["phis"]):
            i = next((i for i, p in enumerate(loop.phis) if p["made_at"] == what.get("at")), None)
            if i is None or i in state or (w := loop.nodes[loop.phis[i]["node"]]["w"]) < self.turn.w:
                raise No("a carried value that the contract does not have")
            state[i] = j
            start[i] = b.sym(f"phi{j}", self.turn.w)
            if w > self.turn.w:  # the number of a lane and its sign: that it begins so is asked in `counting`, that it stays so with the other lanes
                start[i] = b.sext(start[i], w)
        if len(start) != len(loop.phis):
            raise No("a carried value that the plugin does not mention")
        self.state, self.phis = state, [start[i] for i in range(len(loop.phis))]
        self.memory = Cells(b, self.turn, self.k, lambda j: self.syms[j])
        self.step = loop.step(self.phis, self.k, self.memory)
        if any(e["kind"] in schema.CALLS for e in contract["effects"]) or len(self.step.exits) != 1:
            raise No("a turn calls something, or the loop has several ways out")

    def leaf(self, i):
        n = self.turn.nodes[i]
        return self.memory.leaf[i] if n["op"] in ("cell", "in") else self.b.ext(self.syms[n["n"]], 0, self.turn.w) if n["op"] == "sym" else self.b.sym(f"phi{n['n']}", self.turn.w)

    def ends(self):
        """[(what, term, node)]: all that a turn leaves behind"""
        t, m, out = self.turn, self.memory, []
        left = dict(m.wrote)
        for (k, off), n in t.outs.items():
            parts = [left.pop((k, off + i), None) for i in range(t.unit)]
            if None in parts:
                raise No("a turn writes less than the plugin says")
            out.append((f"stream {k} byte {off}", m.glue(parts), n))
        if left:
            raise No("a turn writes more than the plugin says")
        first = {(t.nodes[i]["object"], t.nodes[i]["off"] + j): (x, j) for i, x in m.leaf.items() for j in range(t.unit)}
        for (k, off), n in t.cells.items():
            if any((k, off + i) not in m.held for i in range(t.unit)):
                raise No("a turn leaves a cell that the plugin says it writes")
            out.append((f"area {k} byte {off}", m.glue([m.held[k, off + i] for i in range(t.unit)]), n))
        mine = {(k, off + i) for k, off in t.cells for i in range(t.unit)}
        if any(at not in mine and first.get(at) != x for at, x in m.held.items()):
            raise No("a turn changes state that the plugin does not mention")
        if any((n["object"], n["off"] + j) not in m.did for n in t.nodes if n["op"] in ("cell", "in") for j in range(t.unit)):
            raise No("the fast loop looks at a byte that the loop does not read")
        for i, j in self.state.items():
            out.append((f"phi {j}", self.step.next[i], t.d["phis"][j]))
        for x, node in self.gone():
            if x["kind"] == "lane":
                out.append((f"behind the loop {node}", self.loop.value(node, self.step.memo, self.loop.frame), x["node"]))
        return out

    def gone(self):
        """[(how the plugin makes it, the node of the contract)] of what is wanted behind the loop"""
        phis, made, direct = self.c["exits"][0]["live_outs"], [tuple(x) for x in self.c.get("live_outs_made_at", [])], self.c.get("direct_live_outs", [])
        leaves, about = self.turn.d["leaves"], self.about["leaves"]
        if len(made) != len(direct) or len(leaves) != len(phis) + len(made):
            raise No("nobody says which values are wanted behind the loop")
        out = []
        for i, (x, what) in enumerate(zip(leaves, about)):
            if i < len(phis):  # the phis right behind the loop, in their order
                node = phis[i]
            else:
                at = tuple((what or {}).get("at", ()))
                if at not in made or x["kind"] == "same":
                    raise No("a value behind the loop that the contract does not have")
                node = direct[made.index(at)]
                made[made.index(at)] = None
            if x["kind"] != "same":
                if len(node) != 1:
                    raise No("a value behind the loop with several parts")
                out.append((x, node[0]))
        return out

    def counting(self):
        """(hypotheses, [(what, goal)]) about when the loop ends and what only counts, over Z3"""
        b, t = self.b, self.turn
        goals = [("goes on", self.step.back), ("ends", self.step.exits[0])]
        after = self.loop.claims(b.add(self.k, b.const(64, 1)))
        pairs = []
        for i, p in enumerate(self.loop.phis):
            if i in self.state:
                first = self.loop.value(p["init"], {})
                if first.w > t.w:
                    pairs.append((f"phi {self.state[i]} begins", first, b.sext(b.ext(first, 0, t.w), first.w)))
            else:
                pairs += [(f"counter {i} begins", self.loop.value(p["init"], {}), self.loop.claims(b.const(64, 0))[i]), (f"counter {i} goes on", self.step.next[i], after[i])]
        for x, node in self.gone():
            if x["kind"] == "counts":
                at = b.add(self.memory.affine(x["at"], lambda j: self.syms[j]), b.scale(b.ext(self.k, 0, x["at"]["w"]), x["step"]))
                pairs.append((f"behind the loop {node}", self.loop.value(node, self.step.memo, self.loop.frame), at))
        entry = self.loop.entry_hypotheses()
        flat = [x for _, a, c in pairs for x in (a, c)]
        terms = in_z3([*(g for _, g in goals), *flat, *entry, self.k, *self.syms])
        n = len(goals)
        k, syms = terms[n + len(flat) + len(entry)], terms[n + len(flat) + len(entry) + 1:]
        many, fine = t.turns(lambda j: syms[j])
        one = bv(1, 1)
        given = [*(h == one for h in terms[n + len(flat):n + len(flat) + len(entry)]), fine, z.ULT(many - bv(1), bv(MOST - 1)), z.ULT(k, many)]
        out = [("goes on", (terms[0] == one) == (k != many - bv(1))), ("ends", (terms[1] == one) == (k == many - bv(1)))]
        out += [(what, terms[n + 2 * i] == terms[n + 2 * i + 1]) for i, (what, *_) in enumerate(pairs)]
        return given, out

    def cuts(self):
        """(roots, leaves) for `Cuts`"""
        ends, leaves = self.ends(), {i: self.leaf(i) for i in self.turn.leaves() if self.turn.nodes[i]["op"] != "const"}
        terms = in_z3([*(t for _, t, _ in ends), *leaves.values()])
        return [(what, x, n) for (what, _, n), x in zip(ends, terms)], dict(zip(leaves, terms[len(ends):]))

    def queries(self):
        given, goals = self.counting()
        return cut_queries(self.turn, *self.cuts(), [(what, conj(*given, z.Not(goal))) for what, goal in goals])


def about_contract(contract):
    r = regions.RegionContract(contract)
    if not r.usable:
        raise No("the contract is not complete")
    planner.defined(contract)
    return r


def check(contract, about, text):
    """(evidence, None) or (None, why not)"""
    machine.quiet()
    before = signal.signal(signal.SIGALRM, planner._late)
    signal.setitimer(signal.ITIMER_REAL, max(proofs.PROOF_SECONDS, planner.SECONDS))
    try:
        r = about_contract(contract)
        with verify.one_builder():
            said = solver.conclude("turn", lambda: Contract(contract, about, text).queries(), {}, budget_ms=proofs.BUDGET_MS)
        if not said.verified:
            raise No(f"a turn does something else: {said.details.get('error') or said.details.get('failed')}")
        r = r.settled()
        problems = [p for p in r.check().problems if p not in r._child_problems()]
        if problems:
            raise No("the contract does not hold: " + "; ".join(problems[:2]))
        return {"queries": said.details["queries"], "seconds": round(said.elapsed_ms / 1000, 1), "region": r.id, "contract": r.digest}, None
    except planner.No as e:
        return None, str(e)
    except TimeoutError:
        return None, "not decided in time"
    except (verify.Unsupported, solver.Reject, KeyError, ValueError, IndexError, TypeError, RecursionError) as e:
        return None, f"error {e!r}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


def turn(contract, about, text):
    """(evidence, None) or (None, why not). What was proved is remembered, together with every file that has a part in it."""
    path = proofs._place("fission turn", [contract, about, text, *planner.settings()], [*HERE, *planner.files()])
    if (row := proofs.reread(path)) is not None:
        return row, None
    facts, why = check(contract, about, text)
    if facts:
        proofs.publish(path, json.dumps(facts))
    return facts, why


# -- F1: what is done at once can be done at once ------------------------------------------------------------------------------------------

def hazard_queries(turn):
    """A vector takes its operands from registers. If a lane needs a node that is not there yet, it finds something else in its register: `stale`. So the question is, for every
    vector and every link of a chain, whether some number in that register can make a difference. In a loop that writes v[i + 1] and reads it as v[i] one step later it can, and
    then both solvers say how. The links of a chain are asked in their order: each takes the value that the one before it leaves."""
    w = turn.w
    true = [z.BitVec(f"node{i}", w) for i in range(len(turn.nodes))]
    stale = [z.BitVec(f"stale{i}", w) for i in range(len(turn.nodes))]
    there = set(turn.leaves())

    def seen(i):
        return true[i] if i in there else stale[i]

    def lane(op, a, b, node):
        """The lane makes another number than the one that the turn says"""
        n = turn.nodes[node]
        require("a" in n, "a lane that nobody has to calculate")
        return OPS[op](a, b) != OPS[n["op"]](*(true[j] for j in n["a"]))
    for k, s in enumerate(turn.d["steps"]):
        made = [n for n in s["nodes"] if n >= 0]
        require(len(set(made)) == len(made) and not there & set(made) and len(s["nodes"]) == turn.lanes, "a node that is made twice")
        if s["kind"] == "pack":
            yield f"step {k}", disj(*(lane(s["op"], seen(a), seen(b), n) for n, a, b in zip(s["nodes"], s["a"], s["b"]) if n >= 0))
        else:
            require(s["kind"] in ("ladder", "last") and 1 <= len(s["links"]) <= turn.lanes, "a chain of another kind")
            before, bad = seen(s["first"]), []
            for op, p, to in s["links"]:
                require(op in CHAINS and to not in there, "a link that no chain can have")
                bad.append(lane(op, before, seen(p), to))
                if s["kind"] == "ladder":  # lanes that are done take 0 from here on
                    bad.append(OPS[op](true[to], bv(0, w)) != true[to])
                there.add(to)
                before = true[to]
            require(set(made) == ({to for *_, to in s["links"]} if s["kind"] == "ladder" else {s["links"][-1][2]}), "a chain that leaves something else")
            for *_, to in s["links"]:  # nobody can take the others from a register
                if to not in made:
                    there.discard(to)
            yield f"step {k}", disj(*bad)
        there |= set(made)
    missing = [n for n in turn.results() if n not in there]
    yield "all done", disj(*(true[n] != stale[n] for n in missing)) if missing else z.BoolVal(False)


def hazard(text):
    return proofs.remembered("hazard", [text], lambda: solver.conclude("hazard", lambda: list(hazard_queries(Turn(text))), {}, budget_ms=proofs.BUDGET_MS), HERE)


# -- F2: the machine code of a turn ----------------------------------------------------------------------------------------------------------

class Ordered(I.RegionEnv):
    """Writes down who was read and who was written, one after the other: two streams that nobody asks about may be the same memory."""

    def __init__(self, *args, **more):
        super().__init__(*args, **more)
        self.log = []

    def fork(self):
        raise solver.Reject("a turn with a branch")

    def load(self, st, addr, n, align, ip):
        found = self.place(addr, n)
        self.log.append(("read", found[0].name if found else None))
        return super().load(st, addr, n, align, ip)

    def store(self, st, addr, n, value, align, ip):
        found = self.place(addr, n)
        self.log.append(("write", found[0].name if found else None))
        return super().store(st, addr, n, value, align, ip)


def _intervals(places, unit, lo):
    out = []
    for at in sorted(set(places)):
        if out and out[-1][1] == at - lo:
            out[-1][1] = at - lo + unit
        else:
            out.append([at - lo, at - lo + unit])
    return tuple(map(tuple, out)) or ((0, 0),)


def ran(turn, name, code):
    """(the proof, the state at the end, roots and leaves for `Cuts`) of the function `.._turn`"""
    if strange := [X.MNEMONIC.get(i.mnemonic, "?") for i in machine.decode(code) if not X.modelled(i)]:
        raise solver.Reject(f"instructions without a rule: {', '.join(strange)}")
    t, slots = turn, len(turn.syms)
    phis, pointers = len(t.d["phis"]), z.BitVecs(" ".join(["numbers", *(f"object{k}" for k in range(len(t.objects)))]), 64)
    require(len(pointers) <= len(ARGS), "too many arguments")
    areas = [I.Region("numbers", pointers[0], 8 * (slots + 2 * phis) or 8, word=8, writable=True, reads=((0, 8 * (slots + phis)),), writes=tuple((8 * (slots + phis + j), 8 * (slots + phis + j) + t.unit) for j in range(phis)) or ((0, 0),))]
    for k, o in enumerate(t.objects):
        read = [n["off"] for n in t.nodes if n["op"] in ("cell", "in") and n["object"] == k]
        written = [off for j, off in [*t.cells, *t.outs] if j == k]
        areas.append(I.Region(f"object{k}", pointers[1 + k] + bv(o["lo"]), o["hi"] - o["lo"], word=t.unit, writable=o["writes"], reads=_intervals(read, t.unit, o["lo"]), writes=_intervals(written, t.unit, o["lo"])))
    proof = I.Bounded(I.Program(code), name, dict(zip(ARGS, pointers)), areas)
    env = Ordered(proof, list(proof.start.env.regions.values()))
    env.regions["stack"] = I.Region("stack", proof.entry[X.RSP] - bv(1016), 1016, writable=True, align=16, unset=lambda d: True)
    proof.start.env = env
    (st,) = proof.paths()

    def leaf(i):
        n = t.nodes[i]
        if n["op"] in ("cell", "in"):
            return env.initial(f"object{n['object']}", n["off"] - t.objects[n["object"]]["lo"], t.unit)
        return extract(t.w - 1, 0, env.initial("numbers", 8 * (n["n"] + slots * (n["op"] == "phi")), 8))
    wanted = [(f"area {k} byte {off}", f"object{k}", off - t.objects[k]["lo"], n) for (k, off), n in [*t.cells.items(), *t.outs.items()]]
    wanted += [(f"phi {j}", "numbers", 8 * (slots + phis + j), n) for j, n in enumerate(t.d["phis"])]
    promised = {(area, at + i) for _, area, at, _ in wanted for i in range(t.unit)}
    require(promised == {at for at in env.written if at[0] != "stack"}, "the block writes other bytes than its turn")
    streams = {f"object{k}" for k, o in enumerate(t.objects) if o["stream"]}
    first = next((i for i, (what, name) in enumerate(env.log) if what == "write" and name in streams), len(env.log))
    require(not any(what == "read" and name in streams for what, name in env.log[first:]), "the block reads a stream after it has written one")
    return proof, st, [(what, env.read(area, at, t.unit), n) for what, area, at, n in wanted], {i: leaf(i) for i in t.leaves() if t.nodes[i]["op"] != "const"}


def least_never(turn, value):
    """What the block may take for granted: F3 asks it once in front of the loop, so it has to be about numbers that stay the same in all turns. `value`: node -> term"""
    for i in turn.d["not_least"]:
        n = turn.nodes[i]
        require(n["op"] in ("sym", "const") or n["op"] == "cell" and (n["object"], n["off"]) not in turn.cells, "a coefficient that changes from turn to turn")
    return [(f"node {i} is not the least", (bv(turn.nodes[i]["v"], turn.w) if turn.nodes[i]["op"] == "const" else value(i)) != bv(1 << turn.w - 1, turn.w)) for i in turn.d["not_least"]]


def block_queries(turn, name, code):
    """The coefficients that `entrance` asks about are not the least number. Nothing else is known about anything."""
    proof, _, roots, leaves = ran(turn, name, code)
    return cut_queries(turn, roots, leaves, proof.queries(), [g for _, g in least_never(turn, leaves.get)])


def block(text, name, code):
    about = {"code": hashlib.sha256(code).hexdigest()}
    return proofs.remembered(f"block {name}", [text, about["code"]], lambda: solver.conclude(name, lambda: block_queries(Turn(text), name, code), about, budget_ms=proofs.BUDGET_MS), HERE)


# -- F3: what stands in front of the fast loop --------------------------------------------------------------------------------------------------

def extent(o, root, many):
    """(first byte, how many) of what this many turns touch"""
    size = bv(o["hi"] - o["lo"])
    if not o["stream"]:
        return root + bv(o["lo"]), size
    far = (many - bv(1)) * bv(abs(o["stride"]))
    return root + bv(o["lo"]) - (far if o["stride"] < 0 else bv(0)), size + far


def entrance_queries(turn, name, code):
    t, slots, numbers = turn, len(turn.syms), z.BitVec("numbers", 64)
    unknown = sorted({X.MNEMONIC.get(i.mnemonic, "?") for i in I.Program(code).ins.values() if not X.modelled(i)})
    require(not unknown, f"instructions without a rule: {', '.join(unknown)}")
    held = [z.BitVec(f"numbers_{8 * j}", 64) for j in range(slots + len(t.d["phis"]))]  # `RegionEnv._cell` calls them so
    symbol = lambda j: extract(t.syms[j] - 1, 0, held[j])  # noqa: E731
    roots = [t.affine(o["root"], symbol) for o in t.objects]
    look = {}
    for i in t.d["not_least"]:
        if t.nodes[i]["op"] == "cell":
            look.setdefault(t.nodes[i]["object"], []).append(t.nodes[i]["off"])
    areas = [I.Region("numbers", numbers, 8 * max(1, len(held)), word=8)]
    for k, offs in look.items():
        o = t.objects[k]
        areas.append(I.Region(f"object{k}", z.simplify(roots[k] + bv(o["lo"])), o["hi"] - o["lo"], word=t.unit, reads=_intervals(offs, t.unit, o["lo"])))
    proof = I.Bounded(I.Program(code), name, {X.RDI: numbers}, areas)
    many, fine = t.turns(symbol)
    paths = 0
    for st in proof.paths():
        paths += 1
        env, got = st.env, st.gpr[X.RAX]
        require(all(at[0] == "stack" for at in env.written), "the test in front of the loop writes something")
        goes = got != bv(0)
        proof.claim("turns", st, z.Implies(goes, conj(got == many, fine, z.ULT(many - bv(1), bv(MOST - 1)))))
        for a, b, ask in t.d["apart"]:
            if ask:
                (p, m), (q, n) = extent(t.objects[a], roots[a], many), extent(t.objects[b], roots[b], many)
                proof.claim(f"apart {a} {b} behind", st, z.Implies(goes, z.UGE(q - p, m)))
                proof.claim(f"apart {a} {b} before", st, z.Implies(goes, z.UGE(p - q, n)))
        for what, fine_one in least_never(t, lambda i: extract(t.w - 1, 0, held[t.nodes[i]["n"]]) if t.nodes[i]["op"] == "sym" else env.initial(f"object{t.nodes[i]['object']}", t.nodes[i]["off"] - t.objects[t.nodes[i]["object"]]["lo"], t.unit)):
            proof.claim(what, st, z.Implies(goes, fine_one))
    require(paths > 0, "code without an end")
    yield from proof.queries()
    # Whatever the code is: which bytes those are, and that areas without a common byte are those with these two distances.
    for step in sorted({abs(o["stride"]) for o in t.objects if o["stream"]}):
        s, n, o, size = z.BitVecs("s n o size", 64)
        given = [z.ULT(s, n), z.ULT(n, bv(MOST)), z.ULT(o, size), z.ULE(size, bv(FARTHEST))]
        far = (n - bv(1)) * bv(step)
        yield f"forwards {step}", conj(*given, z.Not(z.ULT(s * bv(step) + o, size + far)))
        yield f"backwards {step}", conj(*given, z.Not(z.ULT(far - s * bv(step) + o, size + far)))
    a, b, m, n, o, p = z.BitVecs("a b m n o p", 64)
    yield "intervals", conj(z.UGE(b - a, m), z.UGE(a - b, n), z.ULT(o, m), z.ULT(p, n), a + o == b + p)


def entrance(text, name, code):
    about = {"code": hashlib.sha256(code).hexdigest()}
    return proofs.remembered(f"entrance {name}", [text, about["code"]], lambda: solver.conclude(name, lambda: list(entrance_queries(Turn(text), name, code)), about, budget_ms=proofs.BUDGET_MS), HERE)


# -- F4: one instruction ------------------------------------------------------------------------------------------------------------------------

ROUNDED = bytes.fromhex("c4e2790bc1" "c3")  # vpmulhrsw xmm0, xmm0, xmm1; ret
MENDED = bytes.fromhex("c4e2790bc1" "c5f975c2" "c5f9efc1" "c3")  # vpmulhrsw xmm0, xmm0, xmm1; vpcmpeqw xmm0, xmm0, xmm2; .. see `corner_queries`


def product(code=ROUNDED):
    """(x, y, what the machine code leaves) for each of eight lanes, for any two vectors"""
    proof = I.Bounded(I.Program(code), "vpmulhrsw", {}, [])
    a, b = proof.start.vec[0], proof.start.vec[1]
    (st,) = proof.paths()
    return proof, [tuple(extract(16 * k + 15, 16 * k, v) for v in (a, b, st.vec[0])) for k in range(8)]


def corner_queries():
    """What `vpmulhrsw` gives and what the program wants, for all pairs of numbers:

      but one     They are the same if not both are -32768. So one that is known not to be -32768 is enough: that is what F3 asks about the coefficients.
      the corner  -32768 * -32768 is 32767 in the program and -32768 in the register.
      mended      -32768 comes out of nothing else. So x ^ (x == -32768 ? -1 : 0) is right for all pairs, without any question in front of the loop."""
    proof, lanes = product()
    yield from proof.queries()
    low = bv(1 << 15, 16)
    for k, (x, y, r) in enumerate(lanes):
        yield f"but one, lane {k}", conj(z.Not(conj(x == low, y == low)), r != OPS["mulrs_sat"](x, y))
        yield f"the corner, lane {k}", conj(x == low, y == low, z.Not(conj(r == low, OPS["mulrs_sat"](x, y) == bv(0x7FFF, 16))))
        yield f"mended, lane {k}", r ^ z.If(r == low, bv(-1, 16), bv(0, 16)) != OPS["mulrs_sat"](x, y)
        yield f"exact, lane {k}", r != OPS["mulrs"](x, y)


def corner():
    return proofs.remembered("corner", [ROUNDED.hex()], lambda: solver.conclude("corner", lambda: list(corner_queries()), {}, budget_ms=proofs.BUDGET_MS), HERE)


# -- F5: nothing undefined gets in ----------------------------------------------------------------------------------------------------------------

_PROMISE = re.compile(r"\b(nsw|nuw|exact|disjoint|nneg|samesign|inbounds|nusw|fast|nnan|ninf|undef)\b|!(range|noundef|nonnull)\b")


def frozen(body):
    """A row like those of the other proofs. `body`: the LLVM IR of a sample, as the plugin has written it.

    Poison that is looked at twice may be two numbers: a coefficient that is not -32768 when the test in front of the loop looks may be -32768 in the loop. `freeze` makes it one."""
    bad, uses = "", {}
    lines = [line.split(";")[0].strip() for line in body.splitlines()]
    for line in lines:
        for n in set(re.findall(r"%[\w.]+", line.partition(" = ")[2] or line)):
            uses.setdefault(n, []).append(line)
    for line in lines:
        name, _, rhs = line.partition(" = ")
        if rhs.startswith("load ") and not all(" = freeze " in use for use in uses.get(name, ())):
            bad = bad or f"a load that is not frozen: {line}"
        if _PROMISE.search(line):
            bad = bad or f"a promise: {line}"
        if "poison" in line and not re.match(r"(insertelement|shufflevector) ", rhs):
            bad = bad or f"poison: {line}"
    return {"name": "frozen", "proved": not bad, "queries": 0, "seconds": 0, "why": bad[:200]}


def once_queries(freeze=True):
    """Why: the coefficient as the test sees it and as the loop sees it. With `freeze` both are one number, without it any two."""
    c, v = z.BitVecs("coefficient state", 16)
    later = c if freeze else z.BitVec("coefficient_later", 16)
    yield "looked at twice", conj(c != bv(1 << 15, 16), OPS["mulrs"](later, v) != OPS["mulrs_sat"](later, v))


# -- machine code -----------------------------------------------------------------------------------------------------------------------------------

NAMES = r"pare_fission_\w+"


def compiled(path, names=None):
    """{function: machine code} for the samples of a survey, made in the way of `machine.compiled`"""
    text = Path(path).read_bytes()
    store = machine.OUT / "blocks" / hashlib.sha256(b"fission" + text + Path(__file__).read_bytes() + Path(machine.__file__).read_bytes()).hexdigest()[:24]
    names = [n for n in re.findall(rf"^define [^@]*@({NAMES})\(", text.decode(), re.M) if names is None or n in names]
    todo = [n for n in names if not (store / n).exists()]
    if todo:
        store.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            machine.run(kernels.LLVM / "opt", "-passes=default<O3>", path, "-o", d / "k.bc")
            machine.run(kernels.LLVM / "llc", "-O3", "-function-sections", "-filetype=obj", d / "k.bc", "-o", d / "k.o")
            for n in todo:
                (d / "one.ld").write_text("SECTIONS { .text 0 : SUBALIGN(32) { *(.text.%s) *(.rodata*) } /DISCARD/ : { *(*) } }" % n)
                machine.run("ld", "--unresolved-symbols=ignore-all", "-T", d / "one.ld", "-e", n, d / "k.o", "-o", d / "k.elf")
                machine.run("objcopy", "-O", "binary", "--only-section=.text", d / "k.elf", d / "k.bin")
                proofs.publish(store / n, machine.strip_unreferenced_rodata((d / "k.bin").read_bytes()).hex())
    return {n: bytes.fromhex((store / n).read_text()) for n in names}


def bodies(path):
    """{function: its LLVM IR}"""
    return dict(re.findall(rf"^define [^@\n]*@({NAMES})\([^\n]*\{{\n(.*?)^\}}", Path(path).read_text(), re.M | re.S))
