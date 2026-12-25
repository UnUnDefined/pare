#!/usr/bin/env python3
"""Proofs behind llvm-plugin/evis/evis_vec_dynout.cpp: filters, expansions, copies whose length is only known when they run. Bitwuzla and Z3 both
have to agree to everything. `dynout_planner.py` asks for them, loop by loop.

  turn      D0. A turn of the contract of layer 1 does what the plugin says. The carried values are those of any turn, not of the first one, because
            the fast loop may be entered again. A cursor is now + unit * J. If the turn is of the usual kind (`when`), it writes the elements at
            the cursor and moves it by `step`. If not: in a compaction it writes nothing and moves nothing (or it writes the element all the
            same, `scribbles`); in an expansion it moves by at most `most`, and what it writes does not matter. No turn leaves the loop,
            whatever the data is, as long as the guards hold. `check`
  entrance  VC-1. The conditions in front, read from the LLVM IR that the plugin emits. For every turn that the fast loop may do, however far the
            data has moved the cursors by then, every guard holds; all bytes that are written lie in the area that was compared with
            the others; no turn reads what a turn before it has written, also if a filter writes into its own input; if a turn reads after it has written
            (`rereads`), input and output have nothing in common; no cursor goes further than D0 takes for granted; nothing wraps around.
            With slack, there is memory, and the output lies in it. `entrance`
  front     The machine code that loads W elements and asks who is kept: bit i of the mask is `when` of turn i. `front`
  unit      VC-2. The machine code that puts eight elements side by side, with the table that it was compiled with, for each of the 256 masks
            by itself: it returns their number, the output begins with the elements that are kept, and no byte behind them has changed.
            With slack: none behind the eighth element. `unit`
  expand    VC-3. The machine code of an expansion returns 0 if all W turns are of the usual kind, and then W turns are done. Else no byte has
            changed. `expand`
  pair      VC-4. Two moves of 16 bytes for 16 to 31 bytes, for every length and every distance at which the areas meet, and for all others
            together. Where they would be wrong they are not reached, and a kernel is only called where it is right. `pair`
  wide      VC-4. The kernel for blocks from 4 bytes on, by induction over its loop, and that the function around it gives back the registers
            that preserve_most promises. The kernel for copies within one area is that of `proofs.copy`. `wide`

Values are numbers in all of this, and in LLVM some are undef or poison. `undefined` asks pare_alive2/noundef_gate.py whether a contract may be read like that.

Not proved: that areas with `ask` false are apart and that nobody has written to the memory of `freshRoom` (LLVM's analyses in the plugin), that LLVM
compiles these pieces in their place to what it makes of them alone, that the plugin freezes what it loads and what comes from outside, and what `lower`
does around them. `tools/test_evis_vec_dynout.py` runs compiled loops for that reason.
"""
import hashlib
import json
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
from pare_alive2 import noundef_gate  # noqa: E402
from pare_contract import region as regions, verify  # noqa: E402
from pare_opt_parsers import proofs as parsers  # noqa: E402
from pare_opt_x86_ext import kernels, machine, planner, proofs, turns  # noqa: E402
from pare_opt_x86_ext.machine import I, M, X, Z3  # noqa: E402
from pare_x86_core import elf, solver  # noqa: E402
from pare_x86_core.solver import bv, conj, disj, extract, require  # noqa: E402

No = planner.No
ARGS, MOST = proofs.ARGS, proofs.MOST
SOURCE = ROOT / "llvm-plugin/evis/evis_vec_dynout.cpp"
HERE = proofs.HERE
SIZES = {1: 16, 2: 8, 4: 8}  # bytes of an element -> elements in one vector
AROUND = 16  # bytes in front of an output that a proof watches
GROWTH = 4
FAR = 64  # units that one turn may move a cursor by: `expand` in the plugin


def farthest(step, most):
    """No cursor has moved by so many units when a turn begins that the fast loop looks at: that is behind at most MOST turns of the usual kind, and in a block of at
    most 32 turns, each of which may still turn out to be of another kind. `entrance_queries` proves it, and `Check` uses it."""
    require(0 <= step <= most <= FAR, "a step that is longer than the longest one, or a cursor that goes far")
    return step * MOST + most * 32 + 1


def text_of(d):
    return json.dumps(d, sort_keys=True)


def turn_of(text):
    return turns.Turn(json.loads(text) if isinstance(text, str) else text)


def with_clock(turn):
    """The same formulas for guards about cursors, with J as the number that counts"""
    d = dict(turn.d, nodes=[dict(n, op="turn") if n["op"] == "kept" else dict(n, op="sym") if n["op"] == "turn" else n for n in turn.nodes])
    for g in turn.d.get("room", []):
        require(all(turn.nodes[i]["op"] != "turn" for i in turn.below([g["node"]])), "a guard about cursors and the number of the turn")
    return turns.Turn(d)


# -- D0: a turn ---------------------------------------------------------------------------------------------------------------

class Said(planner.Said):
    """The formulas of the plugin, with J for how far the cursors have moved since the fast loop began"""

    def __init__(self, old, j):
        self.__dict__.update(old.__dict__)
        self.memos, self.j = {}, j
        self.cursors = [i for i, n in enumerate(self.t.nodes) if n["op"] == "kept"]
        self.clock = with_clock(self.t)

    def at(self, node, shift=0):
        memo = self.memos.setdefault(shift, {})
        for i in self.cursors:
            memo.setdefault(i, self.b.const(64, 0) if shift is None else self.j)
        return super().at(node, shift)

    def room(self, g):
        return proofs.fact(self.clock, self.on, lambda node, time: self.at(node, 0 if time else None), g, True if g["kind"] == "fact" else self.j)


class Areas(planner.Areas):
    """Streams that are only read, and the output, seen from where the cursor is. A store is kept with its condition: `Check` asks which there are."""

    def __init__(self, check):
        super().__init__(check)
        self.stores = []

    def place(self, addr):
        b, tidy, at, d = self.b, self.c.tidy, self.said.at, self.t.d
        for k, s in enumerate(self.t.streams):
            x = tidy(b.sub(addr, b.add(at(s["root"]), b.scale(self.said.k, s["stride"]))))
            if x.op == "const":
                return "stream", k, turns.signed(x.val, 64)
        root, stride = at(d["out"]["root"]), d["out"]["stride"]
        x = tidy(b.sub(addr, b.add(root, b.scale(self.said.j, stride // self.c.step) if self.c.follows else b.scale(self.said.k, stride))))
        if x.op == "const":
            return "out", 0, turns.signed(x.val, 64)
        if d["mode"] == "copy" and self.c.sure(b.eq(b.add(x, at(d["distance"])), b.const(64, 0))):
            return "source", 0, 0
        raise No("a turn uses memory that the plugin does not mention")

    def where(self, guard, addr):
        """`place`, or None if only turns of another kind get here and the loop does those itself. In a compaction nobody does them again: what they do has to be known."""
        try:
            return self.place(addr)
        except No:
            if self.t.d["mode"] == "expand" and self.c.sure(self.b.implies(guard, self.b.inv(self.c.when))):
                return None
            raise

    def read(self, guard, addr, n):
        b = self.b
        if self.c.decide(guard) is False or (at := self.where(guard, addr)) is None:
            self.count += 1
            return b.sym(f"skipped{self.count}", 8 * n)
        kind, k, off = at
        if kind == "source":
            if n != 1 or self.stores or not self.c.decide(guard):
                raise No("a copy that is not byte after byte")
            return b.sym("source", 8)
        if kind != "stream":
            raise No("a turn reads what the loop writes")
        # The value is that from before the turn. If the output may lie on the input, that is only right in front of the first store, or if the entrance asks for more.
        if self.t.streams[k]["ask"] and not self.t.d["rereads"] and any(not self.c.sure(b.inv(b.and_(guard, g))) for g, _, _ in self.stores):
            raise No("a turn reads what may be the output after writing to it")
        self.within(self.t.streams[k], off, n)
        self.did.append((k, off, n, guard))
        return self.glue([(self.said.byte(k, off + i), 0) for i in range(n)])

    def put(self, guard, addr, value):
        if self.c.decide(guard) is False or (at := self.where(guard, addr)) is None:
            return self
        if at[0] != "out":
            raise No("a turn writes where the plugin says that it only reads")
        self.stores.append((guard, at[2], value))
        return self

    def written(self):
        """{offset: (when a turn writes this byte, what it is then)}"""
        b, out = self.b, {}
        for guard, off, value in self.stores:
            for i in range(value.w // 8):
                new, (when, old) = b.ext(value, 8 * i, 8), out.get(off + i, (b.const(1, 0), None))
                out[off + i] = b.or_(when, guard), new if old is None else b.ite(guard, new, old)
        return out


class Check(planner.Check):
    """One turn of the contract, from any values that the carried ones may have, is one turn of the plugin."""

    def __init__(self, contract, about, text):
        if not turns.same(about, text):
            raise No("the description is not the one that was hashed")
        # What a turn of `turns.py` has and one of ours does not
        more = {"late": [], "stop": [], "outs": [], "kept": [], "scratch": [], "paged": None, "apart": [], "copy": None}
        super().__init__(contract, {**about, **more}, text_of({**json.loads(text), **more}))
        b, d = self.b, self.said.t.d
        self.j = b.sym("J", 64)
        self.said = Said(self.said, self.j)
        self.said.same = self.sure
        self.when = b.const(1, 1) if d["when"] is None else self.said.at(d["when"])
        steps = {(x["step"], x["most"]) for x in [*d["cursors"], *d["room"]]}
        if len(steps) > 1 or d["mode"] == "compact" and steps != {(1, 1)}:
            raise No("cursors that do not keep step with each other")
        self.step, self.most = steps.pop() if steps else (0, 0)
        # The output moves with the cursors if its address is made of one, and else with the number of the turn. Never with either: they are the same only as long as every
        # turn is of the usual kind.
        self.follows = bool(self.step) and d["out"]["stride"] % self.step == 0 and not {x["first"] for x in d["cursors"]}.isdisjoint(self.said.t.below([d["out"]["root"]]))
        if d["mode"] == "compact" and not self.follows:
            raise No("a compaction whose output does not follow a cursor")
        far = b.ule(self.j, self.said.k) if d["mode"] == "compact" else b.ult(self.j, b.const(64, farthest(self.step, self.most)))
        self.hyps = self.hyps + [self.tidy(h) for h in [far, *map(self.said.room, d["room"])]]
        self.counts = self.hyps
        self.known = verify._literals(b, self.hyps)[1]
        self.decided = {}
        if not verify.satisfiable(b, self.hyps):
            raise No("the conditions can never hold together")

    def beginnings(self, phis, header):
        """What each phi is when a turn begins. What the plugin calls `first` has to be that very phi, as it is where the fast loop is entered."""
        b, said, d = self.b, self.said, self.said.t.d
        slots, cursors, start = {}, {}, [None] * len(phis)
        for kind, some in ((slots, d["slots"]), (cursors, d["cursors"])):
            for s in some:
                i = phis.get((header, s["phi"]))
                if i is None or start[i] is not None or said.t.nodes[s["first"]].get("of") != {"at": [header, s["phi"]]}:
                    raise No("a carried value that the contract does not have")
                first = said.at(s["first"], None)
                if kind is slots:
                    self.claim(b.eq(said.at(s["form"], None), first), "a carried value begins with something else", self.entry)
                    self.claim(b.eq(said.at(s["now"]), said.at(s["form"], 1)), "a carried value has another formula in the next turn")
                    start[i] = said.at(s["form"])
                else:
                    start[i] = b.add(first, b.scale(self.j, s["unit"]))
                kind[i] = s
        if None in start:
            raise No("a carried value that the plugin does not mention")
        return slots, cursors, start

    def moves(self, step, start, cursors):
        """A turn of the usual kind moves every cursor by `step`, any other one all of them by the same number, which is at most `most`."""
        b, other = self.b, []
        for i, s in cursors.items():
            self.claim(b.implies(self.when, b.eq(step.next[i], b.add(start[i], b.const(64, s["unit"] * self.step)))), "a cursor moves by something else")
        for far in range(self.most + 1 if self.said.t.d["mode"] == "expand" else 1):
            both = b.const(1, 1)
            for i, s in cursors.items():
                both = b.and_(both, b.eq(step.next[i], b.add(start[i], b.const(64, s["unit"] * far))))
            other.append(both)
        if cursors:
            goal = other[0]
            for x in other[1:]:
                goal = b.or_(goal, x)
            self.claim(b.or_(self.when, goal), "a turn of another kind moves a cursor too far")

    def stores(self, memory):
        b, d, at = self.b, self.said.t.d, self.said.at
        left = memory.written()
        if d["mode"] == "copy":
            if set(left) != {0} or not self.sure(left[0][0]) or not self.sure(b.eq(left[0][1], b.sym("source", 8))):
                raise No("a turn is not the copy of one byte")
            return
        if not d["elements"] or d["mode"] == "compact" and len(d["elements"]) != 1:
            raise No("a turn without an element")
        end = d["elements"][0][0]
        for off, n in d["elements"]:
            if off != end:
                raise No("elements with gaps")
            end = off + self.said.t.nodes[n]["w"] // 8
            for i in range(off, end):
                when, value = left.pop(i, (None, None))
                if when is None:
                    raise No("a turn writes less than the plugin says")
                every = d["mode"] == "compact" and d["scribbles"]
                self.claim(when if every else b.implies(self.when, when), "a turn writes less than the plugin says")
                same = b.eq(value, b.ext(at(n), 8 * (i - off), 8))
                self.claim(same if every else b.implies(self.when, same), "a turn writes something else")
                if d["mode"] == "compact" and not every:
                    self.claim(b.or_(self.when, b.inv(when)), "a turn that keeps nothing writes something")
        if end - d["elements"][0][0] != d["out"]["stride"]:
            raise No("elements that do not fill the output")
        for when, _ in left.values():
            self.claim(b.inv(when) if d["mode"] == "compact" else b.implies(self.when, b.inv(when)), "a turn writes more than the plugin says")

    def readable(self, memory):
        """Every byte that the fast loop looks at is read by the loop itself in the same turn, whatever the data is."""
        t, some, real = self.said.t, {}, set()
        for k, off, n, guard in memory.did:
            for i in range(off, off + n):
                some.setdefault((k, i), {})[guard.id] = guard
        for at, guards in some.items():
            goal = None
            for g in guards.values():
                goal = g if goal is None else self.b.or_(goal, g)
            if self.sure(goal):
                real.add(at)
        for j in t.below([n for _, n in t.d["elements"]] + ([] if t.d["when"] is None else [t.d["when"]])):
            if t.nodes[j]["op"] == "load":
                kind, k, off = t.place(j)
                if kind != "stream" or not {(k, off + i) for i in range(t.nodes[j]["w"] // 8)} <= real:
                    raise No("the fast loop looks at a byte that the loop may not read")

    def run(self):
        b, t, c = self.b, self.said.t, self.loop.c
        d = t.d
        if d["mode"] not in ("compact", "expand", "copy") or t.tables or t.blocks:
            raise No("a loop of another kind")
        if d["mode"] == "expand" and d["out"]["stride"] % max(self.step, 1):
            raise No("an output that does not keep step with its cursors")
        for e in c["effects"]:
            if e.get("volatile") or e.get("atomic"):
                raise No("a volatile or atomic access")
        slots, cursors, start = self.beginnings({tuple(p["made_at"]): i for i, p in enumerate(self.loop.phis)}, c["metadata"]["header_block"])
        memory = Areas(self)
        step = self.loop.step(start, b.add(b.sym("T0", 64), self.said.k), memory)
        for e in c["effects"]:
            if e["kind"] in planner.schema.CALLS:
                memory.never(self.loop.value(e["guard"], step.memo, self.loop.frame), "a turn calls something")
        self.hyps = self.hyps + [f for f in map(self.tidy, step.facts) if f.op != "const"]
        self.decided = {}
        for x in step.exits:
            self.claim(b.inv(x), "a turn may leave the loop where the plugin says that it goes on")
        self.claim(step.back, "a turn may not go on")
        for i, s in slots.items():
            self.claim(b.eq(step.next[i], self.said.at(s["now"])), "a carried value ends as something else")
        self.moves(step, start, cursors)
        self.stores(memory)
        self.readable(memory)
        kept, d["outs"], d["kept"] = d["kept"], [{"stream": 0, "elements": d["elements"]}], [] if d["when"] is None else [{"now": d["when"]}]
        self.both_ways(t)
        d["outs"], d["kept"] = [], kept
        return {"goals": self.goals, "solver_queries": self.stats.queries, "rewritten": self.stats.rewritten}


def undefined(contract):
    """WD-01. Why undef or poison may spoil this, or []. What the gate wants to be initialized is looked at more than once, and may be another number each time. The
    fast loop freezes everything that comes from outside or is carried (`Outside`), and what it loads, once for all uses (`Lanes::load`): one number for all of them is
    among what the loop may do. For any other value nobody does that."""
    ruling, nodes = noundef_gate.judge(contract), contract["body"]["nodes"]
    return [*ruling.refused, *(n.text for n in ruling.requires if n.kind != "initialized" or any(nodes[i]["op"] not in ("arg", "livein", "phi", "load") for i in n.nodes))]


def check(contract, about, text):
    """(evidence, None) or (None, why not)"""
    machine.quiet()
    signal.signal(signal.SIGALRM, planner._late)
    signal.setitimer(signal.ITIMER_REAL, planner.SECONDS)
    try:
        r = regions.RegionContract(contract)
        if not r.usable:
            raise No("the contract is not complete")
        if why := undefined(contract):
            raise No("undef or poison: " + "; ".join(why[:2]))
        with verify.one_builder():
            facts = Check(contract, about, text).run()
        r = r.settled()
        problems = [p for p in r.check().problems if p not in r._child_problems()]
        if problems:
            raise No("the contract does not hold: " + "; ".join(problems[:2]))
        return {**facts, "region": r.id, "contract": r.digest}, None
    except No as e:
        return None, str(e)
    except TimeoutError:
        return None, f"not decided in {planner.SECONDS} s"
    except (verify.Unsupported, solver.Reject, KeyError, ValueError, IndexError, RecursionError) as e:  # the last one: a formula that is too deep for what follows operands by calling itself
        return None, f"error {e!r}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def turn(contract, about, text):
    """`check`, remembered with every file that has a part in it, and with the solvers and how they were asked"""
    path = proofs._place("dynout turn", [contract, about, text, *planner.settings()], [*HERE, *planner.files()])
    if (row := proofs.reread(path)) is not None:
        return row, None
    facts, why = check(contract, about, text)
    if facts:
        proofs.publish(path, json.dumps(facts))
    return facts, why


# -- VC-1: the conditions in front ----------------------------------------------------------------------------------------------

def pieces(c):
    """A condition as a list. `proofs.Count.pieces`, whichever side of an equality Z3 has put the number on"""
    if z.is_and(c):
        return [p for x in c.children() for p in pieces(x)]
    one = bv(1, 1)
    if z.is_eq(c) and any(x.eq(one) for x in c.children()):
        x = c.arg(1) if c.arg(0).eq(one) else c.arg(0)
        if z.is_app_of(x, z.Z3_OP_BAND):
            return [p for y in x.children() for p in pieces(y == one)]
        if z.is_app_of(x, z.Z3_OP_ITE) and x.arg(1).eq(one) and x.arg(2).eq(bv(0, 1)):
            return pieces(x.arg(0))
        if x.eq(one):
            return []
    return [c]


def parts(value, minima, scribbles):
    """(the condition, the count of the fast loop, T, the terms that T is the minimum of, in the order of `turnsOf`). If turns scribble the fast loop does one
    turn fewer than T; else it does T."""
    require(z.is_app_of(value, z.Z3_OP_ITE) and z.is_bv_value(value.arg(2)) and value.arg(2).as_long() == 0, "the entrance has another form")
    sure, fast = value.arg(0), value.arg(1)
    x, bounds, one = fast, [], bv(1)
    if scribbles:  # umax(T, 1) - 1
        top = x.arg(0) if z.is_app_of(x, z.Z3_OP_BSUB) and x.arg(1).eq(one) else None
        require(top is not None and z.is_app_of(top, z.Z3_OP_ITE) and top.arg(2).eq(one) and top.arg(0).eq(z.UGT(top.arg(1), one)), "the entrance has another form")
        x = top.arg(1)
    whole = x
    while any(x.eq(m) for m in minima):
        x, last = next(v for m, v in minima.items() if x.eq(m))
        bounds.append(last)
    return sure, fast, whole, [x, *bounds[::-1]]


def entrance_queries(turn, spec, body, slack=False):
    d, w = turn.d, spec["lanes"]
    compact, copy = d["mode"] == "compact", d["mode"] == "copy"
    known = proofs.Outside(turn, [n for n in spec["numbers"] if n >= 0])
    clocked = proofs.Outside(with_clock(turn), [n for n in spec["numbers"] if n >= 0])
    memory = {-2: z.BitVec("object", 64), -3: z.BitVec("object_size", 64)}
    require((-2 in spec["numbers"]) == slack, "conditions of another kind")

    def number(at):
        n = spec["numbers"][at // 8]
        x = memory[n] if n < 0 else known.atoms[n]
        return z.ZeroExt(64 - x.size(), x) if x.size() < 64 else x
    value, quotients, minima = proofs.read_ir(body, number)
    sure, fast_term, whole, bounds = parts(value, minima, d["scribbles"])
    count, fast, t, j = z.BitVecs("turns fast t j", 64)
    least = bv(16 if copy else w)
    require(bounds[0].eq(bv(MOST)) and len(bounds) == 1 + len(d["count"]) + len(d["room"]), "one bound for each condition, and one for all")
    given = pieces(z.substitute(sure, (fast_term, fast)))
    below = [z.ULE(count, bv(MOST)), z.UGE(count, bv(1))]
    yield "at least one block", conj(*given, z.Not(z.ULE(least, fast)))
    if d["scribbles"]:  # that T is one more, if the fast loop is entered
        yield "one turn fewer", conj(z.UGE(fast, bv(1)), fast == z.If(z.UGT(count, bv(1)), count, bv(1)) - bv(1), count != fast + bv(1))
    # A block begins behind `start` turns of the usual kind, and within it each turn may be of another kind. `Check` believes this bound.
    for step, most in sorted({(x["step"], x["most"]) for x in [*d["cursors"], *d["room"]]} if not compact else ()):
        start = z.BitVec("start", 64)
        yield "cursors", conj(*below, z.ULE(bv(w), count), z.ULE(start, count - bv(w)), z.ULE(j, start * bv(step) + bv(most * (w - 1))), z.Not(z.ULT(j, bv(farthest(step, most)))))
    lemmas = {}
    # Count i: every t < T is below the i-th bound, and below that the guard holds.
    for i, (g, bound) in enumerate(zip(d["count"], bounds[1:])):
        c = proofs.Count(bound, quotients, minima, t)
        yield f"count {i}", c.about(proofs.fact(turn, Z3, known.at, g, t) == bv(1, 1))
        lemmas |= {(what, str(q)): (what, q) for what, q in c.proofs()}
    for i, (g, bound) in enumerate(zip(d["room"], bounds[1 + len(d["count"]):])):
        units = bound
        if (g["step"], g["most"]) != (1, 1):  # U >= Need ? (U - Need) / Step + W : 0. U gets a name, so that this is about any U
            require(z.is_app_of(bound, z.Z3_OP_ITE), "room of another form")
            (test,) = pieces(bound.arg(0))
            require(test.decl().kind() == z.Z3_OP_UGEQ and z.is_bv_value(test.arg(1)), "room of another form")
            units, u, start, far = test.arg(0), z.BitVec("units", 64), z.BitVec("start", 64), z.BitVec("far", 64)
            swap = lambda x: z.substitute(x, (units, u))  # noqa: E731, B023
            facts = [far == start * bv(g["step"])]
            for q, (x, by, product) in quotients.items():
                if str(q) in proofs.variables(bound.arg(1)) and str(q) not in proofs.variables(units):
                    require(q.size() == 64 and by == g["step"], "a quotient of another kind")
                    facts = [z.ULE(product, swap(x)), z.ULT(swap(x) - product, bv(by)), z.Implies(z.ULE(start, q), z.ULE(far, product))]
                    top = bv(((1 << 64) - 1) // by)
                    s, p = z.BitVecs("s p", 64)
                    lemmas["times", by] = f"times {by}", conj(z.ULE(p, top), z.ULE(s, p), z.UGT(s * bv(by), p * bv(by)))
            # A block that begins at turn `start` asks about its last turn, which is as far as its W - 1 turns before it may have moved the cursors.
            yield f"room {i} blocks", conj(z.ULE(count, swap(bound)), *below, *facts, z.ULE(bv(w), count), z.ULE(start, count - bv(w)), z.ULE(j, far + bv(g["most"] * (w - 1))),
                                           z.Not(z.ULT(j, u)))
        else:  # J never passes the number of the turn
            yield f"room {i} blocks", conj(z.ULE(count, bound), z.ULT(t, count), z.ULE(j, t), z.Not(z.ULT(j, bound)))
        c = proofs.Count(units, quotients, minima, j)
        yield f"room {i} cursor", c.about(proofs.fact(clocked.turn, Z3, clocked.at, g, j) == bv(1, 1))
        lemmas |= {(what, str(q)): (what, q) for what, q in c.proofs()}
    yield from lemmas.values()
    for i, g in enumerate(d["once"]):
        yield f"once {i}", conj(*given, proofs.fact(turn, Z3, known.at, g, None) == bv(0, 1))
    if copy:
        return
    # What the fast loop writes lies in Stride * fast bytes from `to` on, what it reads of a stream in (fast - 1) * stride + hi - lo from its beginning on.
    stride, o, p, e, size = d["out"]["stride"], *z.BitVecs("o p e size", 64)
    if any(s["ask"] for s in turn.streams):
        # [a, a + m) and [b, b + n) have no byte in common if b - a >= m and a - b >= n, in 64 bits that wrap. So `apart` asks for the two distances and not for bytes, as in
        # `proofs.entrance_queries`. That is also what the code in front of the loop asks.
        a, b, m, n = z.BitVecs("a b m n", 64)
        yield "intervals", conj(z.UGE(b - a, m), z.UGE(a - b, n), z.ULT(o, m), z.ULT(p, n), a + o == b + p)
    first = 0 if compact else d["elements"][0][0]
    inside = conj(z.ULE(fast, bv(MOST)), z.ULE(least, fast))
    if compact:  # eight elements at the most, wherever the cursor is after `t` turns and `kept` of them
        kept = z.BitVec("kept", 64)
        yield "output", conj(inside, z.ULE(kept, t), z.ULE(t, fast - bv(8)), z.ULT(e, bv(8 * stride)), z.Not(z.ULT(bv(stride) * kept + e, bv(stride) * fast)))
    else:
        yield "output", conj(inside, z.ULE(t, fast - bv(w)), z.ULT(e, bv(w * stride)), z.Not(z.ULT(bv(stride) * t + e, bv(stride) * fast)))
    for k, s in enumerate(turn.streams):
        require(s["stride"] > 0 and s["lo"] >= 0 and not s.get("writes"), "a stream of another kind")
        yield f"stream {k}", conj(inside, z.ULT(t, fast), z.UGE(o, bv(s["lo"])), z.ULT(o, bv(s["hi"])), z.Not(z.ULT(o - bv(s["lo"]) + bv(s["stride"]) * t, (fast - bv(1)) * bv(s["stride"]) + bv(s["hi"] - s["lo"]))))
        if s["ask"]:
            reach, a, b, now, gap = z.BitVecs("reach begin to now gap", 64)
            swaps = named(turn, known, places := [(s["root"], s["lo"], a), (d["out"]["root"], first, b)])
            if swaps is None:  # both begin at the same values, as in a filter that keeps things where they are: no names, the sums themselves
                swaps, gap = [], z.simplify(known.at(d["out"]["root"], None) + bv(first) - known.at(s["root"], None) - bv(s["lo"]))
            near = [z.simplify(z.substitute(products(c, fast, size, stride, reach, s["stride"]), *swaps)) for c in given]
            near = [c for c in near if {"reach", "size"} & set(proofs.variables(c))]
            if swaps:  # both addresses have a name, so one of them may as well be the other one and a distance: the same questions about all addresses
                near = [z.simplify(z.substitute(c, (b, a + gap))) for c in near]
            element, sizes = bv(s["hi"] - s["lo"]), [z.ULE(size, bv(MOST * stride)), z.ULE(reach, bv(MOST * s["stride"]))]
            if compact and not slack and not d["rereads"] and s["stride"] >= stride:
                # `now`: how far the area is read before turn t. The turns before it have written less than that, and less than `size`; what is written later does not
                # change what this turn has read. So the output may lie on what has been read already.
                yield f"behind {k}", conj(inside, z.ULT(t, fast), z.ULT(e, bv(stride) * t), z.Not(conj(z.ULT(e, bv(s["stride"]) * t), z.ULT(e, bv(stride) * fast), z.ULE(bv(s["stride"]) * t, (fast - bv(1)) * bv(s["stride"])))))
                written = z.If(z.ULT(now, size), now, size)
                yield f"apart {k}", conj(*near, *sizes, z.ULE(now, reach), written != bv(0), z.Not(conj(z.UGE(gap - now, element), z.UGE(now - gap, written))))
            else:
                yield f"apart {k}", conj(*near, *sizes, size != bv(0), z.Not(conj(z.UGE(gap, reach + element), z.UGE(-gap, size))))
    if slack:  # `used`: from the beginning of the memory to the cursor
        yield "memory", conj(*[c for c in given if set(proofs.variables(c)) == {"object"}], memory[-2] == bv(0))  # malloc may have given none
        used = z.BitVec("used", 64)
        swaps = named(turn, known, [(d["out"]["root"], first, used + memory[-2])])
        require(swaps is not None, "an output that begins nowhere")
        near = [z.simplify(z.substitute(products(c, fast, size, stride), *swaps)) for c in given]
        near = [c for c in near if "used" in proofs.variables(c)]
        require(near, "nobody asks how much memory there is")
        yield "slack", conj(*near, z.ULE(size, bv(MOST * stride)), z.ULT(p, size), z.Not(z.ULT(used + p, memory[-3])))


def named(turn, known, places):
    """Substitutions that give addresses a name: `root` + `off` becomes `name`. A root is a sum with some value from outside in it, just once; that value
    is written as name - the rest, and whatever is proved for all names is proved for all such values. Each name takes a value of its own. None if
    there are not enough of them."""
    out, taken = [], set()
    for root, off, name in places:
        c, some = turn.lin(root)
        n = next((n for n, f in some.items() if f == 1 and turn.nodes[n]["w"] == 64 and n in known.atoms and n not in taken and not any(n in turn.lin(r)[1] for r, *_ in places if r != root)), None)
        if n is None:
            return None
        taken.add(n)
        rest = bv(c)
        for m, f in some.items():
            if m != n:
                rest = rest + known.at(m, None) * bv(f)
        out.append((known.atoms[n], name - rest - bv(off)))
    return out


def products(term, fast, size, stride, reach=None, step=1):
    """fast * stride, and (fast - 1) * step, get names in this condition: what is asked holds for any number there. How large they are is given with the question."""
    swaps = [(fast * bv(stride), size)]
    if reach is not None:
        swaps += [((fast - bv(1)) * bv(step), reach)]
    return z.substitute(term, *swaps)


def entrance(text, spec, body, slack=False):
    return proofs.remembered(f"entrance {spec['name']}", [text, spec, body, slack], lambda: solver.conclude(spec["name"], lambda: list(entrance_queries(turn_of(text), spec, body, slack)), {}, budget_ms=proofs.BUDGET_MS), HERE)


# -- the machine code -----------------------------------------------------------------------------------------------------------

def assembled(text, names):
    """{function: its machine code, with all constants of the module behind it}. As a shared library is made: tables are found from the next instruction."""
    out = {}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "k.ll").write_bytes(text)
        machine.run(kernels.LLVM / "opt", "-passes=default<O3>", d / "k.ll", "-o", d / "k.bc")
        machine.run(kernels.LLVM / "llc", "-O3", "-relocation-model=pic", "-function-sections", "-filetype=obj", d / "k.bc", "-o", d / "k.o")
        for n in names:
            (d / "one.ld").write_text("SECTIONS { .text 0 : SUBALIGN(32) { *(.text.%s) *(.rodata*) } /DISCARD/ : { *(*) } }" % n)
            machine.run("ld", "--unresolved-symbols=ignore-all", "-T", d / "one.ld", "-e", n, d / "k.o", "-o", d / "k.elf")  # calls like memset are refused by symbolic exec
            machine.run("objcopy", "-O", "binary", "--only-section=.text", d / "k.elf", d / "k.bin")
            out[n] = (d / "k.bin").read_bytes()
    return out


def compiled(path, names=None):
    """`assembled` for the functions of a module of blocks that are proved, remembered"""
    text = Path(path).read_bytes()
    store = machine.OUT / "blocks" / hashlib.sha256(b"dynout" + text + Path(__file__).read_bytes() + Path(machine.__file__).read_bytes()).hexdigest()[:24]
    names = [n for n in re.findall(r"^define [^@]*@(pare_dynout_\w+)\(", text.decode(), re.M) if names is None or n in names]
    todo = [n for n in names if not (store / n).exists()]
    for n, code in (assembled(text, todo) if todo else {}).items():
        proofs.publish(store / n, code.hex())
    return {n: bytes.fromhex((store / n).read_text()) for n in names}


def run(code, name, args, areas):
    """(the proof, the states at the ends of all paths)"""
    proof = I.Bounded(I.Program(code), name, args, areas)
    proof.start.env.regions["stack"] = I.Region("stack", proof.entry[X.RSP] - bv(1016), 1016, writable=True, align=16, unset=lambda d: True)
    return proof, proof.paths()


def written(env, area):
    return sorted(at for name, at in env.written if name == area)


def unchanged(env, area, bytes_):
    """These bytes hold what they held before"""
    return conj(*[env.read(area, k, 1) == env.initial(area, k, 1) for k in bytes_])


def block(turn, spec, code, output):
    """(proof, states, value(turn, node), streams): the machine code of W turns, run on numbers, an output of `output` bytes from AROUND on, and streams"""
    w, streams = spec["lanes"], turn.streams
    require(w in (8, 16, 32) and not turn.tables and not turn.blocks and len(streams) <= 3, "a block of another kind")
    numbers, around, *pointers = z.BitVecs(" ".join(["numbers", "around", *(f"stream{i}" for i in range(len(streams)))]), 64)
    areas = [I.Region("numbers", numbers, max(8 * len(spec["numbers"]), 8), word=8), I.Region("out", around, output + 2 * AROUND, writable=True, reads=((0, 0),))]
    for i, s in enumerate(streams):
        lo, hi = proofs.extent(s, w)
        areas.append(I.Region(f"stream{i}", pointers[i], max(hi, 1), word=1, reads=((lo, hi),)))
    proof, states = run(code, spec["name"], dict(zip(ARGS, [numbers, around + bv(AROUND), *pointers])), areas)
    atoms, first = {}, None
    for k, node in enumerate(spec["numbers"]):
        v = proof.start.env.initial("numbers", 8 * k, 8)
        if node < 0:
            first = v
        else:
            atoms[node] = extract(turn.nodes[node]["w"] - 1, 0, v)
    memos = [{} for _ in range(w)]

    def value(lane, node):
        def leaf(j, n):
            if j in atoms:
                return atoms[j]
            if n["op"] == "turn":
                require(first is not None, "the block does not know the turn")
                return extract(n["w"] - 1, 0, first + bv(lane))
            if n["op"] == "load":
                kind, k, at = turn.place(j)
                require(kind == "stream", "a load from somewhere else")
                return proof.start.env.initial(f"stream{k}", at + lane * streams[k]["stride"], n["w"] // 8)
            require(n["op"] not in ("sym", "kept", "init", "start"), f"the block does not know node {j}")
            return None
        return turn.value(Z3, node, leaf, memos[lane])

    def sane(lane, nodes):
        """A shift by too much has no value in the source, and `Check` proves that there is none that only one of two ways does."""
        return [z.ULT(value(lane, turn.nodes[j]["a"][1]), bv(turn.nodes[j]["w"], turn.nodes[j]["w"])) for j in turn.counts(turn.below(nodes))]
    return proof, states, value, sane


def front_queries(turn, spec, code):
    d, w = turn.d, spec["lanes"]
    ((_, node),) = d["elements"]
    size = turn.nodes[node]["w"] // 8
    require(d["mode"] == "compact" and SIZES.get(size) == w and size == d["out"]["stride"], "a compaction of another kind")
    proof, states, value, sane = block(turn, spec, code, w * size)
    (st,) = states
    whole = range(AROUND, AROUND + w * size)
    proof.claim("nothing else", st, unchanged(st.env, "out", [k for k in written(st.env, "out") if k not in whole]))
    *vals, rax = proofs.narrow([*(st.env.read("out", AROUND + size * i, size) for i in range(w)), st.gpr[X.RAX]])
    proof.claim("no other bit", st, extract(63, w, rax) == bv(0, 64 - w))
    for i in range(w):
        proof.claim(f"kept {i}", st, z.Implies(conj(*sane(i, [d["when"]])), extract(i, i, rax) == value(i, d["when"])))
        proof.claim(f"element {i}", st, z.Implies(conj(*sane(i, [node])), vals[i] == value(i, node)))
    return proof.queries()


def front(text, spec, code):
    about = {"code": hashlib.sha256(code).hexdigest(), "lanes": spec["lanes"]}
    return proofs.remembered(f"front {spec['name']}", [text, spec, about["code"]], lambda: solver.conclude(spec["name"], lambda: front_queries(turn_of(text), spec, code), about, budget_ms=proofs.BUDGET_MS), HERE)


# -- VC-2: eight elements -----------------------------------------------------------------------------------------------------

def table(size):
    """The table for elements of so many bytes: where element i of the result comes from, or for bytes a number that gives 0"""
    rows = [[i for i in range(8) if m >> i & 1] for m in range(256)]
    if size == 4:
        return b"".join(b"".join(i.to_bytes(4, "little") for i in (r + [0] * 8)[:8]) for r in rows)
    return b"".join(bytes([size * i + k for i in r for k in range(size)] + [0x80] * (size * (8 - len(r)))) for r in rows)


def unit_queries(size, half, code, slack, masks=tuple(range(256))):
    """VC-2: i64 f(vals, out, mask) for each mask by itself, so that the machine code takes one path and every address is a constant"""
    require(size in SIZES and half in range(SIZES[size] // 8) and size <= 4, "elements of another size")
    program, out = I.Program(code), []
    for m in masks:
        vals, around = z.BitVecs("vals around", 64)
        mask, other = bv(m, 8), z.BitVec("other_half", 8)  # what the other eight turns do must not matter
        rdx = z.simplify(z.ZeroExt(48, z.Concat(mask, other) if half else z.Concat(other if SIZES[size] == 16 else bv(0, 8), mask)))
        areas = [I.Region("vals", vals, SIZES[size] * size, word=size), I.Region("out", around, 8 * size + 2 * AROUND + 32, writable=True, reads=((0, 0),))]
        proof = I.Bounded(program, f"mask {m:08b}", dict(zip(ARGS, [vals, around + bv(AROUND), rdx])), areas)
        proof.start.env.regions["stack"] = I.Region("stack", proof.entry[X.RSP] - bv(1016), 1016, writable=True, align=16, unset=lambda d: True)
        (st,) = proof.paths()
        env, kept = st.env, [i for i in range(8) if m >> i & 1]
        end = AROUND + size * (8 if slack else len(kept))
        proof.claim("count", st, st.gpr[X.RAX] == bv(len(kept)))
        for k, i in enumerate(kept):
            proof.claim(f"element {k}", st, env.read("out", AROUND + size * k, size) == env.initial("vals", size * (8 * half + i), size))
        proof.claim("nothing else", st, unchanged(env, "out", [k for k in written(env, "out") if not AROUND <= k < end]))
        out += [(f"mask {m:08b} {what}", q) for what, q in proof.queries()]
    return out


UNIT = re.compile(r"pare_dynout_(compact|slack)_([124])_([01])_\w+")


def unit(name, code):
    kind, size, half = UNIT.fullmatch(name).groups()
    require(table(int(size)) in code, "the table is not in the machine code")
    about = {"code": hashlib.sha256(code).hexdigest()}
    return proofs.remembered(f"unit {name}", about["code"], lambda: solver.conclude(name, lambda: unit_queries(int(size), int(half), code, kind == "slack"), about, budget_ms=proofs.BUDGET_MS), HERE)


# -- VC-3: an expansion ---------------------------------------------------------------------------------------------------------

def expand_queries(turn, spec, code):
    d, w = turn.d, spec["lanes"]
    stride, begin = d["out"]["stride"], d["elements"][0][0]
    require(d["mode"] == "expand" and 0 <= begin <= 64, "an expansion of another kind")
    always = d["when"] is None or turn.nodes[d["when"]]["op"] == "const" and turn.nodes[d["when"]]["c"] == ["1"]
    proof, states, value, sane = block(turn, spec, code, begin + w * stride + 32)
    usual = lambda i: z.BoolVal(True) if always else value(i, d["when"]) == bv(1, 1)  # noqa: E731
    clean = [] if always else [c for i in range(w) for c in sane(i, [d["when"]])]
    ends = {True: 0, False: 0}
    for st in states:
        done = extract(31, 0, st.gpr[X.RAX])
        said = z.simplify(done == bv(0, 32))
        require(z.is_true(said) or z.is_false(said), "nobody knows what a path returns")
        ends[z.is_true(said)] += 1
        if z.is_false(said):
            proof.claim("nothing written", st, unchanged(st.env, "out", written(st.env, "out")))
            proof.claim("not all usual", st, z.Not(conj(*clean, *(usual(i) for i in range(w)))))
            continue
        for i in range(w):
            proof.claim(f"usual {i}", st, z.Implies(conj(*clean), usual(i)))
        whole = range(AROUND + begin, AROUND + begin + w * stride)
        require(set(whole) <= set(written(st.env, "out")), "a byte that a turn writes is left out")
        proof.claim("nothing else", st, unchanged(st.env, "out", [k for k in written(st.env, "out") if k not in whole]))
        cells = [(i, off, n) for i in range(w) for off, n in d["elements"]]
        got = proofs.narrow([st.env.read("out", AROUND + off + stride * i, turn.nodes[n]["w"] // 8) for i, off, n in cells])
        for (i, off, n), x in zip(cells, got):  # what was just proved is all that is used of the path
            proof.emit(f"turn {i} byte {off}", [usual(i), *sane(i, [n])], x == value(i, n))
    require(ends[True] == 1 and bool(ends[False]) != always, "paths of another kind")
    return proof.queries()


def expand(text, spec, code):
    about = {"code": hashlib.sha256(code).hexdigest(), "lanes": spec["lanes"]}
    return proofs.remembered(f"expand {spec['name']}", [text, spec, about["code"]], lambda: solver.conclude(spec["name"], lambda: expand_queries(turn_of(text), spec, code), about, budget_ms=proofs.BUDGET_MS), HERE)


# -- VC-4: copies ---------------------------------------------------------------------------------------------------------------

NEAR = 32  # areas of less than so many bytes that are at least so far apart have nothing in common


def in_order(before, distance, n, how):
    """What dst[0 .. n) is afterwards. `before(k)`: a byte at dst + k as it was. One byte after the other, or as if all was read first."""
    got = {}
    for k in range(n):
        got[k] = got.get(k - distance, before(k - distance)) if how == "loop" else before(k - distance)
    return [got[k] for k in range(n)]


def pair_queries(how, code, lengths=tuple(range(16, 32)), distances=tuple(range(1 - NEAR, NEAR)), rest=True):
    """i64 f(to, from, length): 0 nothing was done, 1 all is copied, 2 a kernel is called. `how`: loop, apart, move."""
    program, out = I.Program(code), []

    def one(name, args, areas, assume=()):
        proof = I.Bounded(program, name, dict(zip(ARGS, args)), areas, assume)
        proof.oracle = bool(assume)  # a path that these assumptions rule out is not walked, and that is one more question for both solvers
        for st in proof.paths():
            said = z.simplify(st.gpr[X.RAX])
            require(z.is_bv_value(said) and said.as_long() <= 2, "nobody knows what a path returns")
            yield proof, st, said.as_long()
        out.extend((f"{name} {what}", q) for what, q in proof.queries())
    for n in lengths:
        for distance in distances:  # dst - src
            legal = how != "apart" or distance == 0 or abs(distance) >= n  # anything else has no meaning in the source
            base = z.BitVec("base", 64)
            to = 2 * NEAR
            for proof, st, said in one(f"{n} bytes, distance {distance}", [base + bv(to), base + bv(to - distance), bv(n)], [I.Region("all", base, 5 * NEAR, writable=True)]):
                env = st.env
                if said == 1 and legal:
                    want = in_order(lambda k: env.initial("all", to + k, 1), distance, n, how)  # noqa: B023
                    proof.claim("copied", st, conj(*[env.read("all", to + k, 1) == x for k, x in enumerate(want)]))
                    proof.claim("nothing else", st, unchanged(env, "all", [k for k in written(env, "all") if not to <= k < to + n]))
                elif said != 1:
                    proof.claim("nothing written", st, unchanged(env, "all", written(env, "all")))
                    proof.claim("no kernel for so few", st, z.BoolVal(said == 0))
        if rest:
            to, source = z.BitVecs("to from", 64)
            far = [z.UGE(to - source, bv(NEAR)), z.ULE(to - source, bv(-NEAR))]
            for proof, st, said in one(f"{n} bytes, far", [to, source, bv(n)], [I.Region("to", to, 3 * NEAR, writable=True), I.Region("from", source, 3 * NEAR)], far):
                if said == 1:
                    proof.claim("copied", st, conj(*[st.env.read("to", k, 1) == st.env.initial("from", k, 1) for k in range(n)]))
                    proof.claim("nothing else", st, unchanged(st.env, "to", [k for k in written(st.env, "to") if k >= n]))
                else:
                    proof.claim("not copied, though it is right", st, z.BoolVal(False))
    if rest:  # every other length: no memory is touched
        for name, few in (("fewer than 16 bytes", True), ("32 bytes and more", False)):
            to, source, n = z.BitVecs("to from length", 64)
            gap = to - source
            some = [z.ULT(n, bv(16)) if few else z.UGE(n, bv(NEAR))]
            if how == "apart" and not few:  # what llvm.memcpy asks for
                some.append(disj(gap == bv(0), conj(z.ULE(n, gap), z.ULE(n, source - to))))
            for proof, st, said in one(name, [to, source, n], [I.Region("to", to, 1, writable=True), I.Region("from", source, 1)], some):
                if said == 1:
                    proof.claim("two moves for another length", st, z.BoolVal(False))
                elif said == 2:
                    proof.claim("the kernel is right for this", st, conj(z.BoolVal(not few), z.ULE(gap, ~n) if how == "loop" else disj(gap == bv(0), z.UGE(gap, n))))
    return out


PAIR = re.compile(r"pare_dynout_pair_(loop|apart|move)_\w+")


def pair(name, code):
    how, about = PAIR.fullmatch(name)[1], {"code": hashlib.sha256(code).hexdigest()}
    return proofs.remembered(f"pair {name}", about["code"], lambda: solver.conclude(name, lambda: pair_queries(how, code), about, budget_ms=proofs.BUDGET_MS), HERE)


def wide_copy(source=None):
    """(the text of the kernel, the function around it) in evis_vec_dynout.cpp"""
    source = SOURCE.read_text() if source is None else source
    (kernel,) = re.findall(r'kWideCopy\[\] = R"pare\((.*?)\)pare"', source, re.S)
    ((before, after),) = re.findall(r'Body = std::string\("(.*?)"\) \+ kWideCopy \+ "(.*?)"', source)
    return kernel, *(x.replace("\\n", "\n") for x in (before, after))


def wide_queries(code):
    """The function that is called: save, copy, restore. The kernel is taken as it stands in there."""
    ins = {i.ip: i for i in iced.Decoder(64, code, ip=0)}
    order = list(ins.values())
    R = iced.Register
    show = lambda some: [(i.mnemonic, i.op0_register if i.op_count else R.NONE) for i in some]  # noqa: E731
    require(show(order[:2]) == [(M.PUSH, R.RAX), (M.PUSH, R.RCX)], "the function begins with something else")
    require(show(order[-4:]) == [(M.POP, R.RCX), (M.POP, R.RAX), (M.VZEROUPPER, R.NONE), (M.RET, R.NONE)], "the function ends with something else")
    begin, end = order[2].ip, order[-4].ip
    require(all(begin <= i.near_branch_target <= end for i in order[2:-4] if i.flow_control in (iced.FlowControl.CONDITIONAL_BRANCH, iced.FlowControl.UNCONDITIONAL_BRANCH)), "a jump out of the kernel")
    info = iced.InstructionInfoFactory()
    stack = [i for i in order[2:-4] if any(iced.RegisterExt.full_register(u.register) == R.RSP for u in info.info(i).used_registers())]
    require(not stack, "the kernel uses the stack")
    return parsers.Copy(code[begin:end], lowest=4, apart=True).run()


def wide():
    kernel, before, after = wide_copy()
    code, _ = elf.assemble("copy", before + kernel + after)
    files = (*HERE, Path(parsers.__file__), Path(parsers.P.__file__))
    about = {"code": hashlib.sha256(code).hexdigest()}
    return proofs.remembered("wide copy", about["code"], lambda: solver.conclude("wide copy", lambda: wide_queries(code), about, budget_ms=proofs.BUDGET_MS), files)


def overlapping():
    """The kernel for copies within one area, proved for every length and every distance <= ~length"""
    return proofs.copy()

