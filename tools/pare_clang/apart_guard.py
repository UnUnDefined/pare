#!/usr/bin/env python3
"""Proofs for the guards that llvm-plugin/evis/evis_clang_guard.cpp puts in front of C loops: draft + contracts -> guard plan.

    python3 -B tools/pare_clang/apart_guard.py lemmas
    python3 -B tools/pare_clang/apart_guard.py plan <draft.json> <folder of contracts> <plan.json>

A draft has the guard and the copy of the loop, but no `noalias` yet. What is proved about it here, for all inputs, by Bitwuzla and Z3
(both have to say unsat), comes from three contracts that the ordinary contract plugin read out of the drafted IR: the old loop, the copy
and the guard. So this is about the guard that was emitted, and nothing has to be equal to a formula in this file.

  guard     if the guard returns 1 then every range the copy writes is apart from every range it touches through another pointer, and from
            every cell whose load was moved in front of the loop
  ranges    turn K of the copy stays inside these ranges, for every K up to the turn count that Layer 1 proves by induction
  turn      one turn of the old loop and one turn of the copy do the same: same way out, same writes, same next values, as long as the
            cells hold what they held. By `guard` and `ranges` no turn changes a cell, so this goes on by induction
  cells     the old loop reads every cell in its first turn, whatever happens. So reading it in front of the loop cannot fail

Before any of this, each of the three contracts has to be believable, see `believed`: well-formed, true about itself, with nothing said about undef
and poison that LLVM does not promise. And the facts of both loops together have to allow at least one input, or `turn` would prove anything.

What `apart` means, and that the opposite convention of LLVM is the opposite, is in `lemmas`: once, for all addresses and sizes.

From these follows what `noalias` on a parameter asks for: during the call, no byte that is written is touched both through this
parameter and in another way. The plan names the parameters for which that is proved.

Not proved here: that the value in front of the loop is what the cell holds there, that LLVM's utilities connected the copy to the right
exits, and what LLVM does afterwards. Those are tested by test_pare_clang.py.
"""
import ctypes
import hashlib
import inspect
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import z3 as z  # noqa: E402
from pare_alive2 import noundef_gate  # noqa: E402
from pare_contract import laws, region as regions, schema, strict, verify  # noqa: E402
from pare_x86_core import cache, solver  # noqa: E402

MIN_TURNS, GUARD_TURNS = 32, 1 << 40  # as in the plugin. If these ever differ from it, a proof fails or gets slow, nothing worse
MAX_TURNS = 1 << 41


class No(Exception):
    """This loop gets no guard, and why."""


# -- what `apart` means -------------------------------------------------------------------------------------------------

def apart(x, s, y, t):
    """[x, x + s) and [y, y + t) share no byte. True when SAFE. The plugin emits the same."""
    return z.And(z.UGE(y - x, s), z.UGE(x - y, t))


def conflict(x, s, y, t):
    """LoopAccessAnalysis: A.start < B.end && B.start < A.end. True when NOT safe."""
    return z.And(z.ULT(x, y + t), z.ULT(y, x + s))


def lemmas():
    """[(name, proved, expected)]. The last ones are wrong on purpose: they have to be refuted."""
    x, y, s, t, i, j, v = z.BitVecs("x y s t i j v", 64)
    one = z.BitVecVal(1, 64)
    inside = z.And(z.ULT(i, s), z.ULT(j, t))
    memory = z.Array("memory", z.BitVecSort(64), z.BitVecSort(8))
    byte = z.Extract(7, 0, v)
    straight = z.And(z.UGE(x + s, x), z.UGE(y + t, y), s != 0, t != 0)
    good = {
        "apart: no common byte, whatever wraps around": [z.And(apart(x, s, y, t), inside, x + i == y + j)],
        # The byte at y is byte y - x of the first range, or the byte at x is byte x - y of the second one.
        "not apart: there is a common byte": [z.And(z.Not(apart(x, s, y, t)), s != 0, t != 0, *(z.Not(z.And(z.ULT(a, s), z.ULT(c, t), x + a == y + c)) for a, c in ((y - x, 0 * one), (0 * one, x - y))))],
        "apart is the opposite of LLVM's check": [z.And(straight, apart(x, s, y, t) == conflict(x, s, y, t))],
        "a cell survives a store that is apart": [z.And(apart(x, s, y, t), inside, z.Select(z.Store(memory, x + i, byte), y + j) != z.Select(memory, y + j))],
        "dst = src + 1 is refused": [z.And(y == x + one, z.UGE(s, 2 * one), t != 0, apart(x, s, y, t))],
        "dst = src - 1 is refused": [z.And(y == x - one, s != 0, z.UGE(t, 2 * one), apart(x, s, y, t))],
        "dst == src is refused": [z.And(y == x, s != 0, t != 0, apart(x, s, y, t))],
    }
    bad = {
        "LLVM's polarity used as a guard": [z.And(straight, conflict(x, s, y, t), inside, x + i == y + j)],
        "only one of the two distances": [z.And(z.UGE(y - x, s), inside, x + i == y + j)],
        "the first byte alone": [z.And(x != y, inside, x + i == y + j)],
    }
    out = []
    for group, expected in ((good, True), (bad, False)):
        for name, queries in group.items():
            r = solver.conclude(name, lambda q=queries: [(f"{name} {k}", c) for k, c in enumerate(q)])
            said = r.bitwuzla_status, r.z3_status
            if r.verified != expected or not expected and said != ("sat", "sat"):  # "unknown" would refute nothing
                raise No(f"lemma: {name}: {said}, {r.details}")
            out.append((name, r.verified, expected))
    return out


def ensure():
    """The lemmas, once for this text of them and these solvers. Later runs find the answer on disk."""
    text = "".join([solver.solver_versions(), *map(inspect.getsource, (apart, conflict, lemmas))])
    seen = ROOT / "target/pare-clang/lemmas" / hashlib.sha256(text.encode()).hexdigest()
    if not seen.exists():
        rows = lemmas()
        seen.parent.mkdir(parents=True, exist_ok=True)
        cache.publish(seen, "".join(f"{'proved' if p else 'refuted'} {name}\n" for name, p, _ in rows).encode())


# -- one loop -------------------------------------------------------------------------------------------------------------

class Shared(verify.Memory):
    """What both loops find in memory. A turn of either starts with the same bytes. The reads of a turn come in the order of the program;
    those of a cell give the held value, all others a symbol that depends on the address and on how much was written before."""

    def __init__(self, b, held=(), count=None, writes=0):
        super().__init__(b, "M")
        self.held, self.count, self.writes = held, count if count is not None else [0], writes

    def again(self):
        return Shared(self.b, self.held)

    def read(self, guard, addr, n):
        k = self.count[0]
        self.count[0] += 1
        if k < len(self.held) and self.held[k] is not None:
            return self.held[k]
        return self.b.sym(f"memory{self.writes}:{addr.id}:{n}", 8 * n)

    def write(self, guard, addr, value):
        return Shared(self.b, self.held, self.count, self.writes + 1)

    def byte(self, addr):
        raise verify.Unsupported("a single byte")


def order(contract):
    """The loads of a turn in the order in which `Region.step` asks for them."""
    ranges = contract["footprint"]["ranges"]
    return [i for i in sorted(range(len(contract["effects"])), key=lambda i: contract["effects"][i]["ord"])
            if contract["effects"][i]["kind"] == "load" and ranges[i]["kind"] != "lut"]


def one(contracts, what):
    if len(contracts) != 1:
        raise No(f"{len(contracts)} contracts for {what}")
    return contracts[0]


def believed(c, name):
    """The contract without what nobody can prove, or `No`. `or disjoint` and the index of an insertelement are read as if their flag were true.
    So each such flag has to follow from the rest of the contract, with all of these flags away, or it goes. What is proved afterwards
    leans on none that is open, and there is nothing left that `noundef_gate.leans_on` would have to ask about."""
    try:
        schema.validate(c)
    except schema.SchemaError as e:
        raise No(f"the contract of {name} is malformed: {e}")
    ruling = noundef_gate.judge(c)
    if not ruling.ok:
        raise No(f"undef or poison in {name}: " + "; ".join(ruling.refused[:2]))
    asked = noundef_gate.overlaps(c) + noundef_gate.indexes(c)
    if asked:
        bare, open_ = noundef_gate.without(c, [(i, flag) for i, flag, _, _ in asked]), []
        for i, flag, condition, _ in asked:
            longer, last = noundef_gate.plus(bare, condition)
            if not laws.check(longer, laws.DeadGuard("node", last, 1)).ok:
                open_.append((i, flag))
        c = noundef_gate.without(c, open_) if open_ else c
    region = regions.RegionContract(c).settled()  # without the claims of LLVM that nobody could prove
    if not region.check().ok:
        raise No(f"the contract of {name} does not hold: " + "; ".join(region.check().problems[:2]))
    return region.contract


class Loop:
    """The three contracts of a draft over the terms of one builder."""

    def __init__(self, entry, contracts):
        self.entry, self.stats = entry, verify.Stats()
        pick = lambda f, kind, more=lambda c: True: [c for c in contracts if c["metadata"]["function"] == f and c["kind"] == kind and more(c)]  # noqa: E731
        old = one(pick(entry["function"], "loop", lambda c: c["metadata"]["header_block"] == entry["header_block"]), "the old loop")
        new = one(pick(entry["fast"], "loop"), "the copy")
        guard = one(pick(entry["guard"], "acyclic_function"), "the guard")
        for c, name in ((old, "the old loop"), (new, "the copy"), (guard, "the guard")):
            if not schema.full(c):
                raise No(f"no complete contract for {name}: {sorted({u['reason'] for u in c['unaccounted']})}")
        for c in (old, new):
            if any(e["kind"] not in ("load", "store") for e in c["effects"]):
                raise No("a turn does more than read and write")
        self.old, self.new, self.guard = old, new, guard = believed(old, "the old loop"), believed(new, "the copy"), believed(guard, "the guard")
        self.b = b = verify.builder()

        # Symbols: the parameters of the copy. The old loop sees them as its live-ins.
        self.width = {i: a["w"] for i, a in enumerate(guard["args"])}
        self.given = {i: b.sym(f"held{x['cell']}" if "cell" in x else f"value{i}", self.width[i]) for i, x in enumerate(entry["args"]) if self.width[i]}
        self.held = {x["cell"]: self.given[i] for i, x in enumerate(entry["args"]) if "cell" in x}
        place = [(x["hull"], x["offset"], x["bytes"]) for x in entry["cells"]]  # `disjoint` proves that this is where it lies
        for k, p in enumerate(place):  # the same bytes as those of another cell, or held although the copy does not need it
            twin = next((j for j, q in enumerate(place) if q == p and j in self.held), None)
            self.held.setdefault(k, self.held[twin] if twin is not None else b.sym(f"held{k}", 8 * p[2]))
        self.place = place
        at = {("arg", x["arg"]) if "arg" in x else ("at", *x["at"]): self.given[i] for i, x in enumerate(entry["args"]) if ("arg" in x or "at" in x) and i in self.given}
        self.f = verify.Region(self.new, b, "copy:", dict(self.given))
        self.o = verify.Region(old, b, "old:")
        for k, x in enumerate(entry["cells"]):  # a value that was already loaded in front of the loop is a live-in of the old one
            if x["held"] is not None:
                at.setdefault(("at", *x["held"]), self.held[k])
        for i, v in enumerate(old["live_ins"]):
            t = at.get(("arg", v["arg"]) if v["kind"] == "argument" else ("at", *v["made_at"]) if v.get("made_at") else None)  # an instruction, a load, a phi
            if t is not None:
                if t.w != b_width(old, v):
                    raise No("a value with two widths")
                self.o.live[i] = t
        for i, a in enumerate(self.o.c.get("function", {}).get("args", ())):
            if ("arg", i) in at:
                self.o.args[i] = at["arg", i]

    def proved(self, hyps, goal, what):
        if not verify.prove(self.b, hyps, goal, self.stats):
            raise No("not proved: " + what)

    def possible(self, hyps, what):
        """From facts that contradict each other everything follows."""
        if not verify.satisfiable(self.b, hyps):
            raise No("no input is known to meet the facts about " + what)

    def implied(self, ok, goals, what):
        """The guard implies each goal. Mostly one of its tests is enough, and asking for that alone is quick. If not, all of them together."""
        tests = self.tests(ok)
        for goal in goals:
            if not any(goal is t for t in tests) and not any(verify.prove(self.b, [t], goal, self.stats) for t in tests):
                self.proved([ok, *self.f.entry_hypotheses()], goal, what)

    @staticmethod
    def tests(ok):
        """The parts of a conjunction."""
        out, todo = [], [ok]
        while todo:
            t = todo.pop()
            if t.op == "and" and t.w == 1:
                todo += t.args
            else:
                out.append(t)
        return out

    def turns(self, ok, counts):
        """The number of turns after the first one, if possible in the words of the guard: proved once to be the one that Layer 1 has proved,
        it makes the goals below the same terms as the tests of the guard."""
        b = self.b
        for t in self.tests(ok):
            if t.op == "ult" and t.args[1].op == "const" and t.args[1].val == GUARD_TURNS:
                mine = b.add(t.args[0], b.const(64, MIN_TURNS - 1))
                if any(verify.prove(b, self.f.entry_hypotheses(), b.eq(mine, c), self.stats) for c in counts):
                    return mine
        return counts[0]

    def run(self):
        b, f, o = self.b, self.f, self.o
        inv = verify.induct(f, self.stats, memory=Shared(b))
        counts = [f.counts()[i] for i in sorted(inv.counted)]
        if not counts:
            raise No("no proved number of turns for the copy")
        self.k = inv.k
        new = f.step(inv.phis, inv.k, Shared(b))
        hyps = inv.hyps + new.facts
        cells = self.turn(inv, new, hyps)
        said = [self.cells(cells, hyps), self.disjoint(cells, new, hyps, counts)]
        return said[1], {"cells": len(cells), "queries": self.stats.queries, "rewritten": self.stats.rewritten}

    # -- one turn of each --

    def turn(self, inv, new, hyps):
        """Old loop and copy do the same in a turn. Returns the cells as (address, bytes, effect of the old loop)."""
        b, f, o, entry = self.b, self.f, self.o, self.entry
        effects = self.old["effects"]
        where = {(e["block"], e["inst"]): i for i, e in enumerate(effects)}
        mine = []
        for x in entry["cells"]:
            i = where.get(tuple(x["load"]))
            if i is None or effects[i]["kind"] != "load" or effects[i]["bytes"] != x["bytes"]:
                raise No("a cell that is no load of the old loop")
            mine.append(i)
        seq = order(self.old)
        held = [self.held[mine.index(i)] if i in mine else None for i in seq]

        # Which value of the old loop is which of the copy? A guess. A phi without a partner has to be a held value in every turn.
        pairs, j = [], 0
        for p in self.old["body"]["phis"]:
            w, init = self.old["body"]["nodes"][p["node"]]["w"], o.value(p["init"], {})
            q = self.new["body"]["phis"][j] if j < len(self.new["body"]["phis"]) else None
            if q is not None and self.new["body"]["nodes"][q["node"]]["w"] == w and verify.prove(b, inv.hyps, b.eq(init, f.value(q["init"], {})), self.stats):
                pairs.append(("phi", j))
                j += 1
            elif any(init is t for t in self.held.values()):
                pairs.append(("held", init))
            else:
                raise No("a value of the old loop that the copy does not have")
        if j != len(self.new["body"]["phis"]):
            raise No("a value of the copy that the old loop does not have")
        old = o.step([inv.phis[x] if kind == "phi" else x for kind, x in pairs], inv.k, Shared(b, held))
        hyps = hyps + old.facts  # the old program has no undefined behaviour here
        self.possible(hyps, "a turn of both loops")

        reads = [r for r, h in zip(old.reads, held) if h is None]
        if len(reads) != len(new.reads) or len(old.writes) != len(new.writes) or len(old.exits) != len(new.exits):
            raise No("the copy makes other accesses")
        self.looks([k for kind, k in pairs], {y[3]: x[3] for x, y in zip(reads, new.reads)}, [kind == "phi" for kind, _ in pairs])
        for x, y in zip(reads, new.reads):
            self.proved(hyps, b.eq(x[0], y[0]), "the copy reads when the old loop does")
        for x, y in zip(old.writes, new.writes):
            self.proved(hyps, b.eq(x[0], y[0]), "the copy writes when the old loop does")
            self.proved(hyps + [x[0]], b.and_(b.eq(x[1], y[1]), b.eq(x[2], y[2])), "the copy writes the same")
        for x, y in zip(old.exits, new.exits):
            self.proved(hyps, b.eq(x, y), "the copy leaves when the old loop does")
        self.proved(hyps, b.eq(old.back, new.back), "the copy goes on when the old loop does")
        for (kind, x), after in zip(pairs, old.next):
            self.proved(hyps + [old.back], b.eq(after, new.next[x] if kind == "phi" else x), "the next value")
        address = {i: a for _, a, _, i in old.reads}
        self.first_store = min(e["ord"] for e in effects if e["kind"] == "store")
        self.old_guards = {i: g for g, _, _, i in old.reads}
        return [(address[i], effects[i]["bytes"], i) for i in mine]

    def looks(self, partner, loads, carried):
        """Everything here takes a value for one number, and undef is another one at each look. What the guard and the copy are given is no such
        value: the plugin freezes it in front of both. What the copy loads or carries on by itself it may not look at more often than the old loop."""
        def seen(c):
            nodes, out = c["body"]["nodes"], Counter()
            for i, n in noundef_gate.uses(c, noundef_gate.results(c)).items():
                out[nodes[i]["op"], nodes[i].get("x")] += n
            return out
        for need in noundef_gate.judge(self.guard).requires:
            if self.guard["body"]["nodes"][need.nodes[0]]["op"] != "arg":
                raise No(f"undef in the guard: {need.text}")
        phis = {j: i for i, (j, yes) in enumerate(zip(partner, carried)) if yes}
        old, new = seen(self.old), seen(self.new)
        for need in noundef_gate.judge(self.new).requires:
            n = self.new["body"]["nodes"][need.nodes[0]]
            key = n["op"], n.get("x")
            if key[0] not in ("arg", "livein") and new[key] > old[key[0], (loads if key[0] == "load" else phis if key[0] == "phi" else {}).get(key[1])]:
                raise No(f"undef in the copy, more often than in the old loop: {need.text}")

    def cells(self, cells, hyps):
        """Reading a cell in front of the loop cannot fail: the first turn reads the same address in any case. If the loop reads a cell
        several times, the first of these reads is the one that counts."""
        b, when = self.b, [self.old["effects"][i]["ord"] for _, _, i in cells]
        for j, (a, _, i) in enumerate(cells):
            self.proved(hyps, self.old_guards[i], "every turn reads the cell")
            names = b.symbols(a)
            if self.k.id in names or any(t.op == "sym" and (t.val.startswith("memory") or t.val.startswith("copy:s")) for t in verify.closure([a])):
                raise No("the address of a cell changes")
            for k, h in self.held.items():  # an address made of another cell: that one must have been read before anything was written
                first = when[j] == min(w for w, p in zip(when, self.place) if p == self.place[j])
                if first and h.id in names and self.first_store < when[k] < when[j]:
                    raise No("an address that the old loop might not use in its first turn")
        return True

    # -- the guard --

    def hull(self, i, turns):
        """(root, start, bytes per turn, bytes) of what an access of the copy touches in all turns, from its proved footprint: `bytes` from
        `start` on, and `bytes per turn` more for every turn after the first. None for a constant table."""
        b, f = self.b, self.f
        e, r = self.new["effects"][i], self.new["footprint"]["ranges"][i]
        if e["global"] >= 0:
            g = self.new["globals"][e["global"]]
            if g["immutable"] and e["kind"] == "load":
                return None
            root = ("global", g["name"])
        elif e["object"] >= 0 and self.new["objects"][e["object"]]["kind"] == "argument":
            root = ("arg", self.new["objects"][e["object"]]["arg"])
        else:
            raise No("an access through a pointer that is no parameter")
        val = lambda n: f.value(n, {})  # noqa: E731
        c = lambda n: b.const(64, n)  # noqa: E731
        if r["kind"] == "bounded_range":
            return root, b.add(val(r["base"]), c(r["offset_lo"])), 0, r["offset_hi"] - r["offset_lo"]
        if r["kind"] not in ("affine", "invariant"):
            raise No(f"a footprint of kind {r['kind']}")
        start = b.add(val(r["base"]) if r["base"] is not None else c(0), val(r["start"]))
        step = 0 if r["kind"] == "invariant" else r["stride_bytes"]
        if step is None or abs(step) > 1 << 16:
            raise No("a stride that is not a small constant")
        if step < 0:
            start = b.add(start, b.scale(turns, step % (1 << 64)))
        return root, start, abs(step), e["bytes"]

    def joined(self, hulls, turns):
        """Ranges a small fixed distance apart become one, as in the plugin: r, g and b of a pixel. {access: (root, start, size)}"""
        b, groups, where = self.b, [], {}
        for i, (root, start, step, size) in hulls.items():
            for g in groups:
                d = b.sub(start, g[1])
                d = None if d.op != "const" else d.val - (1 << 64) if d.val >> 63 else d.val
                if g[0] == root and g[2] == step and d is not None and abs(d) <= 4096:
                    end = max(g[3], d + size)
                    if d < 0:
                        g[1], end = start, end - d
                    g[3] = end
                    break
            else:
                g = [root, start, step, size]
                groups.append(g)
            where[i] = g
        return {i: (g[0], g[1], b.add(b.scale(turns, g[2]), b.const(64, g[3]))) for i, g in where.items()}

    def disjoint(self, cells, new, hyps, counts):
        b, entry, n = self.b, self.entry, len(self.entry["args"])
        # The guard gets the values of the copy, and for each group of cells the address of its first one.
        first, reach = {}, {}
        for (a, size, _), x in zip(cells, entry["cells"]):
            if x["offset"] == 0:
                first.setdefault(x["hull"], a)
            if not 0 <= x["offset"] < 1 << 32:
                raise No("a cell in front of its group")
            reach[x["hull"]] = max(reach.get(x["hull"], 0), x["offset"] + size)
        for (a, _, _), x in zip(cells, entry["cells"]):
            self.proved(hyps, b.eq(a, b.add(first[x["hull"]], b.const(64, x["offset"]))), "where a cell lies")
        if len(self.guard["args"]) != n + len(first):
            raise No("a guard with other parameters")
        g = verify.Region(self.guard, b, "guard:", {**self.given, **{n + h: a for h, a in first.items()}})
        step = g.step([], None, verify.Memory(b, "none"))
        if self.guard["effects"]:
            raise No("a guard that touches memory")
        returns, (ok,) = verify._returns(g, step)
        self.proved([], returns, "the guard returns")
        self.possible([ok, *self.f.entry_hypotheses()], "a guard that says yes")
        where = {i: (guard, a) for guard, a, _, i in (*new.reads, *new.writes)}
        turns = self.turns(ok, counts)
        self.implied(ok, [b.ult(turns, b.const(64, MAX_TURNS))], "the guard limits the number of turns")
        inside = hyps + [b.ule(self.k, turns), b.ult(turns, b.const(64, MAX_TURNS))]
        self.possible(inside, "a turn after the guard has said yes")
        hulls = {i: self.hull(i, turns) for i in where}
        hulls = self.joined({i: h for i, h in hulls.items() if h is not None}, turns)
        for i, (_, start, size) in hulls.items():
            guard, a = where[i]
            r, n = self.new["footprint"]["ranges"][i], self.new["effects"][i]["bytes"]
            if r["kind"] == "affine":  # `check` has proved, by both solvers, that the address is this, whatever way the program computes it
                at = lambda x: self.f.value(x, {})  # noqa: E731
                a = b.add(b.add(at(r["base"]) if r["base"] is not None else b.const(64, 0), at(r["start"])), b.mul(at(r["stride"]), self.k))
            self.proved(inside + [guard], b.ule(b.sub(a, start), b.sub(size, b.const(64, n))), "an access stays in its range")
        far = lambda p, q: (b.ule(p[2], b.sub(q[1], p[1])), b.ule(q[2], b.sub(p[1], q[1])))  # noqa: E731
        done, tests = set(), 0
        stores = [i for i in hulls if self.new["effects"][i]["kind"] == "store"]
        for i in stores:
            for j, other in hulls.items():
                key = frozenset(((hulls[i][0], hulls[i][1].id, hulls[i][2].id), (other[0], other[1].id, other[2].id)))
                if other[0] != hulls[i][0] and key not in done:
                    self.implied(ok, far(hulls[i], other), "the guard keeps a written range apart from another one")
                    done.add(key)
                    tests += 1
            for h, a in first.items():  # each cell lies between the first one of its group and the reach of the group
                key = (hulls[i][1].id, hulls[i][2].id, a.id, h)
                if key not in done:
                    self.implied(ok, far(hulls[i], (None, a, b.const(64, reach[h]))), "the guard keeps a written range apart from a cell")
                    done.add(key)
                    tests += 1
        if not tests:
            raise No("nothing to keep apart")
        return sorted({h[0][1] for h in hulls.values() if h[0][0] == "arg"})


def b_width(contract, livein):
    return contract["body"]["nodes"][livein["node"]]["w"]


def prove(entry, contracts):
    """(parameters that may be `noalias`, evidence)

    Most goals are the same term as a test of the guard once both are written in the same way, and then no solver would be asked. Here
    nothing rests on that: under STRICT_SMT both solvers also get every such goal as it was stated, and every rewriting step."""
    began, before, log = time.process_time(), verify.STRICT_SMT, dict(verify.STRICT_LOG)
    verify.STRICT_SMT = True
    verify.STRICT_LOG.clear()
    try:
        with verify.one_builder():
            loop = Loop(entry, contracts)
            params, facts = loop.run()
        said = dict(verify.STRICT_LOG)
    except strict.Disagreement as e:
        raise No(f"a solver disagrees with the rewriter: {e}")
    finally:
        verify.STRICT_SMT = before
        verify.STRICT_LOG.clear()
        verify.STRICT_LOG.update(log)
    if said.get("open") or said.get("goals open"):
        raise No(f"a solver gave up: {said}")
    return params, {"loop": entry["id"], "draft": entry["digest"], "noalias": params, **facts, "goals": said.get("goals", 0), "steps": said.get("steps", 0), "cpu_seconds": round(time.process_time() - began, 2),
                    "contracts": {k: hashlib.sha256(regions.without_names(c).encode()).hexdigest() for k, c in (("old", loop.old), ("copy", loop.new), ("guard", loop.guard))}}


# -- the plan -------------------------------------------------------------------------------------------------------------

def write_plan(path, module, loops):
    text = module + "\n" + "".join(" ".join([x["id"], x["digest"], x["proof"], *map(str, x["noalias"])]) + "\n" for x in loops)
    cache.publish(Path(path), json.dumps({"version": 1, "module": module, "digest": hashlib.sha256(text.encode()).hexdigest(), "loops": loops}, indent=1).encode())


def make(draft, folder, plan):
    """Proves what it can of a draft and writes the plan. Returns ({id: evidence}, {id: why not})."""
    d = json.loads(Path(draft).read_text())
    contracts = [c for c in schema.load(folder, check=False).contracts if c["metadata"]["module"] == d["name"]]
    loops, good, bad = [], {}, {}
    if d["loops"]:
        ensure()
    for x in d["loops"]:
        try:
            params, evidence = prove(x, contracts)
        except No as e:
            bad[x["id"]] = str(e)
            continue
        except (verify.Unsupported, KeyError, ValueError, IndexError) as e:
            bad[x["id"]] = f"error {e!r}"
            continue
        proof = hashlib.sha256(json.dumps({k: v for k, v in evidence.items() if k != "cpu_seconds"}, sort_keys=True).encode()).hexdigest()
        loops.append({"id": x["id"], "digest": x["digest"], "noalias": params, "proof": proof})
        good[x["id"]] = evidence
    write_plan(plan, d["module"], loops)
    return good, bad


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    if argv[:1] == ["lemmas"]:
        for name, proved, expected in lemmas():
            print(f"{'proved' if proved else 'refuted':8} {name}")
        return 0
    if argv[:1] == ["plan"] and len(argv) == 4:
        good, bad = make(*argv[1:])
        for k, x in good.items():
            print(f"proved   {k}: noalias {x['noalias']}, {x['cells']} cells, both solvers proved {x['goals']} goals and {x['steps']} rewriting steps, {x['cpu_seconds']} s")
        for k, why in bad.items():
            print(f"refused  {k}: {why}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
