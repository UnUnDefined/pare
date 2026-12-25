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

A partition has four proofs of its own, which stand together under "partitions". Its fast loop makes the same turns as the loop, one for one:

  turn      A turn of the contract, from any carried values, makes the stores of the description: these addresses, these values, this order. Each step writes where as many
            of the steps before it as were kept say, everything that it reads is what was there before the turn, and the carried values end as the description says. `Cut`
  entrance  The conditions in front, from the LLVM IR. The loop ends within T turns, and what `Cut` takes for granted about the areas holds in each of them, however the data
            has moved the cursors by then. `cut_entrance_queries`
  whole     The machine code of a turn without its stores: each bit of the masks, each element, each carried value. `whole_queries`
  four      The machine code that writes four steps to one output, with its table, for each of the 16 masks by itself: every place holds what the last step that writes
            there left, no other byte of memory has changed, only masked stores go there, and the number that comes back is that of the steps that were kept. `four_queries`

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


# -- partitions -----------------------------------------------------------------------------------------------------------------

FOUR, EIGHT = 4, 8  # steps in one vector: the same names in the plugin
LONGEST = 1 << 55  # the last turn: `MostTurns` in the plugin
MOST_SAVED = 256  # bytes of a buffer that is copied in front of a loop: `MostSaved` in the plugin


def cut_of(turn):
    """The description of a partition, after a look at everything in it that `turns.described` knows nothing about"""
    d, nodes = turn.d, turn.nodes
    node = lambda i, w=None: turns.whole(i) and 0 <= i < len(nodes) and w in (None, nodes[i]["w"])  # noqa: E731
    # What every turn reads again stands behind the streams, which is how the plugin counts them. For turns.py a stream is something that moves, so the text has a list of its own for it.
    require(all(s["stride"] for s in turn.streams) or not d.get("steady"), "a stream that does not move")
    for s in d.pop("steady", ()):
        require(node(s["root"], 64) and turns.whole(s["lo"], s["hi"]) and 0 < s["hi"] - s["lo"] <= 64 and s["stride"] == 0, "an area of another kind")
        turn.streams.append(s)
    d.setdefault("lift", 1), d.setdefault("wide", FOUR), d.setdefault("own", 0)
    require(d["lift"] in (1, 4, 8) and d["wide"] in (FOUR, EIGHT), "another number of turns or steps at once")
    require(d["mode"] == "partition" and not (turn.tables or turn.blocks or turn.slots or d["cursors"] or d["count"] or d["room"] or d["once"]), "a loop of another kind")
    require(all(n["op"] not in ("turn", "kept", "init", "start") for n in nodes), "a formula of a partition that knows the turn")
    groups, targets, streams = d["groups"], d["targets"], turn.streams
    require(1 <= len(groups) <= 4 and 1 <= len(targets) <= 4 and streams, "a partition of another size")
    for g in groups:
        require(len(g["when"]) in (4, 8, 12, 16) and len(g["when"]) % d["wide"] == 0 and all(node(i, 1) for i in g["when"]) and isinstance(g["reversed"], bool), "steps of another kind")
    for o in targets:
        require(turns.whole(o["group"]) and 0 <= o["group"] < len(groups) and isinstance(o["kept"], bool) and isinstance(o["up"], bool) and o["size"] in (1, 4, 8) and node(o["root"], 64), "an output of another kind")
        require(isinstance(o.setdefault("tight", False), bool) and isinstance(o.setdefault("over", False), bool) and not (o["tight"] and o["over"]), "an output of another kind")
        require(isinstance(o.setdefault("index", False), bool) and (o["over"] and o["kept"] or not o["index"]), "an output of another kind")
        eight = o["up"] and (o["index"] or not groups[o["group"]]["reversed"]) and (o["tight"] and o["size"] in (1, 4) or o["over"] and o["size"] == 1)  # what `writeEight` can do
        require(eight if d["wide"] == EIGHT else o["size"] != 1, "an output of another kind")
        require(len(o["vals"]) == len(groups[o["group"]]["when"]) and all(node(i, 8 * o["size"]) for i in o["vals"]), "an output that not every step writes")
    # More than the program writes is only written to a buffer of a known size, and that is the only output. `cut_entrance_queries` proves that it is put right, for which another turn has to follow
    require(any(o["over"] for o in targets) == (d["own"] != 0) and (not d["own"] or turns.whole(d["own"]) and 2 * EIGHT <= d["own"] <= MOST_SAVED and len(targets) == 1 and d["lift"] == d["wide"] == EIGHT == len(targets[0]["vals"])), "a buffer of another kind")
    require(all(s["hi"] - s["lo"] == abs(s["stride"]) for s in streams if s["stride"]), "a stream with gaps between the turns")
    for p in d["phis"]:
        require(node(p["first"]) and nodes[p["first"]]["op"] == "sym" and turns.whole(p["phi"], p["group"]) and -2 <= p["group"] < len(groups) and (p["group"] >= 0 or int(p["unit"]) == 0), "a carried value of another kind")
        w = nodes[p["first"]]["w"]
        require(p["group"] != -2 or node(p["next"], w), "a carried value that comes from nowhere")
        require(d["lift"] == 1 or p["group"] != -1 or (int(p["always"]) - d["lift"] * int(p["once"])) % (1 << w) == 0, "a counter that several turns move by another number")
    require(len({p["first"] for p in d["phis"]}) == len({p["phi"] for p in d["phis"]}) == len(d["phis"]), "a carried value that is mentioned twice")
    asked = [d["more"]["node"], *d["free"], *(s["root"] for s in streams), *(i for g in groups for i in g["when"]), *(i for o in targets for i in (o["root"], *o["vals"]))]
    for p in d["phis"]:  # what is calculated when a turn is over is not there before, and nobody may need it
        others = turn.below([*asked, *(q["next"] for q in d["phis"] if q["group"] == -2 and q is not p)])
        require(p["group"] != -2 or p["first"] not in others, "a carried value that is calculated last, and something else needs it")
    require(d["lift"] == 1 or not d["free"], "a condition of another kind")
    require(sorted(map(tuple, d["order"])) == [(i, k) for i, o in enumerate(targets) for k in range(len(o["vals"]))], "stores that are left out")
    for i in range(len(targets)):  # so stores to one output come in the order of the steps, and between two outputs the order does not matter as long as these are apart
        mine = [k for j, k in d["order"] if j == i]
        require(mine == sorted(mine), "steps out of order")
    require(all(node(i) for i in d["free"]) and d["more"]["kind"] == "fact" and node(d["more"]["node"], 1) and isinstance(d["more"]["is"], bool), "a condition of another kind")
    pairs = {(x["out"], x["read"], x["with"]): x for x in d["pairs"]}
    want = [(i, True, k) for i in range(len(targets)) for k in range(len(streams))] + [(i, False, j) for i in range(len(targets)) for j in range(i + 1, len(targets))]
    require(len(d["pairs"]) == len(want) and set(pairs) == set(want), "nobody asks whether two areas are apart")
    for (i, read, k), x in pairs.items():
        require(isinstance(x["ask"], bool) and x["how"] in ("apart", "behind"), "a question of another kind")
        o, steady = targets[i], read and streams[k]["stride"] == 0
        require(not o["over"] or x["how"] == "apart" and not x["ask"], "a buffer that others may see")
        require(turns.whole(x.setdefault("spare", 0)) and 0 <= x["spare"] <= len(o["vals"]) * steady, "steps that are left out")
        require(not (steady and x["ask"]) or x["spare"] < len(o["vals"]), "a question about nothing")
        require(x["how"] == "apart" or read and streams[k]["stride"] == (1 if o["up"] else -1) * o["size"] * len(o["vals"]), "an output that does not keep step with its input")
    return d, pairs


def widened(turn):
    """[(node, carried value)]: the carried values of fewer than 64 bits that some address is made of, as numbers of 64 bits"""
    mine = {p["first"]: p for p in turn.d["phis"]}
    below = turn.below([x["root"] for x in [*turn.d["targets"], *turn.streams]])
    return [(j, mine[turn.nodes[j]["a"][0]]) for j in sorted(below) if turn.nodes[j]["op"] in ("zext", "sext") and turn.nodes[j]["w"] == 64 and turn.nodes[j]["a"][0] in mine]


def before(on, bits, o, k):
    """How many of the first k steps move the cursor of this output, in 64 bits. `bits`: what the data says of each step"""
    n = on.const(64, 0)
    for x in bits[:k]:
        n = on.add(n, on.zext(x if o["kept"] else on.inv(x), 64))
    return n


class Passes(planner.Areas):
    """Memory during a turn of a partition. The stores have to be those of the description, one after the other; a read has to find what was there before the turn."""

    def __init__(self, check):
        super().__init__(check)
        self.stores, self.seen, self.said_so = [], set(), []

    def read(self, guard, addr, n):
        c, b = self.c, self.b
        if not c.decide(guard):
            raise No("a turn reads for some data only")
        for k, s in enumerate(self.t.streams):
            x = c.tidy(b.sub(addr, self.said.at(s["root"])))
            if x.op == "const" and s["lo"] <= (off := turns.signed(x.val, 64)) and off + n <= s["hi"]:
                break
        else:
            raise No("a turn reads what the plugin does not mention")
        for i, step in self.stores:
            c.clear(i, step, k, off, n)
        self.seen |= {(k, off + j) for j in range(n)}
        return b.concat(*(b.sym(f"S{k}@0[{off + j}]", 8) for j in reversed(range(n))))

    def write(self, guard, addr, value):
        c, b, order = self.c, self.b, self.t.d["order"]
        if not c.decide(guard):
            raise No("a turn writes for some data only")
        if len(self.stores) == len(order):
            raise No("a turn writes more than the plugin says")
        i, step = order[len(self.stores)]
        o = self.t.d["targets"][i]
        if value.w != 8 * o["size"]:
            raise No("a turn writes something else")
        if not o["tight"]:
            self.said_so += [(b.eq(addr, c.place(o, step)), "a turn writes somewhere else"), (b.eq(value, self.said.at(o["vals"][step])), "a turn writes something else")]
            self.stores.append((i, step))
            return self
        # One store to one of two places, which are the ends of two outputs. The element stays in that output, and only there: `stays` of the one is `not stays` of the other.
        j, other = order[len(self.stores) + 1] if len(self.stores) + 1 < len(order) else (i, step)
        p = self.t.d["targets"][j]
        if i == j or not p["tight"] or p["size"] != o["size"]:
            raise No("a store to one of two places that the plugin does not mention")
        one, two = c.stays(o, step), c.stays(p, other)
        self.said_so.append((b.eq(one, b.inv(two)), "a step that stays in both outputs, or in none"))
        for q, k, stays in ((o, step, one), (p, other, two)):
            self.said_so += [(b.implies(stays, b.eq(addr, c.place(q, k))), "a turn writes somewhere else"), (b.implies(stays, b.eq(value, self.said.at(q["vals"][k]))), "a turn writes something else")]
        self.stores += [(i, step), (j, other)]
        return self


class Cut(planner.Check):
    """One turn of the contract, from any values that the carried ones may have, is one turn of a partition as the plugin describes it."""

    def __init__(self, contract, about, text):
        if not turns.same(about, text):
            raise No("the description is not the one that was hashed")
        more = {"late": [], "stop": [], "outs": [], "kept": [], "scratch": [], "paged": None, "apart": [], "copy": None}  # as in `Check`
        super().__init__(contract, {**about, **more}, text_of({**json.loads(text), **more}))
        b, self.said.same, self.lemmas = self.b, self.sure, set()
        self.d, self.pairs = cut_of(self.said.t)
        self.hyps = self.counts = self.hyps + [self.tidy(b.eq(self.said.at(i), b.const(self.said.t.nodes[i]["w"], 0))) for i in self.d["free"]]
        self.known, self.decided = verify._literals(b, self.hyps)[1], {}
        if not verify.satisfiable(b, self.hyps):
            raise No("the conditions can never hold together")

    def bits(self, group):
        return [self.said.at(i) for i in self.d["groups"][group]["when"]]

    def straight(self, t):
        """The same value with sums where a bit chooses between two numbers that are a constant apart: `bit ? x + 4 : x` is x + 4 * bit, and 1 - bit is what `not bit` is as a number.
        A cursor that eight steps have moved is eight such choices inside of each other, or a sum of eight bits, and no solver likes to compare those. Each form is a lemma."""
        b, memo, todo = self.b, {}, [t]
        while todo:
            x = todo[-1]
            if x.id in memo:
                todo.pop()
                continue
            if left := [y for y in x.args if y.id not in memo]:
                todo += left
                continue
            a = [memo[y.id] for y in x.args]
            new, w = x if all(p is q for p, q in zip(a, x.args)) else b._again(x, a), x.w
            if new.op == "ite" and w > 1 and (far := b.sub(new.args[1], new.args[2])).op == "const" and far.val:
                if ("chosen", w, far.val) not in self.lemmas:
                    bit, some = b.sym("bit", 1), b.sym(f"some{w}", w)
                    super().claim(b.eq(b.ite(bit, b.add(some, far), some), b.add(some, b.scale(b.zext(bit, w), far.val))), "a choice that is no sum", [])
                    self.lemmas.add(("chosen", w, far.val))
                new = b.add(new.args[2], b.scale(b.zext(new.args[0], w), far.val))
            elif new.op == "zext" and new.args[0].w == 1 and new.args[0].op == "xor" and new.args[0].val == 1 and len(new.args[0].args) == 1:
                if ("not", w) not in self.lemmas:
                    bit = b.sym("bit", 1)
                    super().claim(b.eq(b.zext(b.inv(bit), w), b.sub(b.const(w, 1), b.zext(bit, w))), "a bit that is no number", [])
                    self.lemmas.add(("not", w))
                new = b.sub(b.const(w, 1), b.zext(new.args[0].args[0], w))
            memo[x.id] = new
        return memo[t.id]

    def claim(self, goal, why, hyps=None):
        super().claim(self.straight(goal), why, hyps)

    def place(self, o, step):
        """Where a step writes"""
        b = self.b
        return b.add(self.said.at(o["root"]), b.scale(before(self.said.on, self.bits(o["group"]), o, step), o["size"] if o["up"] else -o["size"]))

    def stays(self, o, step):
        """One bit: does the element of this step stay in this output?"""
        bit = self.bits(o["group"])[step]
        return bit if o["kept"] else self.b.inv(bit)

    def clear(self, i, step, k, off, n):
        """The bytes [off, off + n) of stream k are what they were before the turn, though this step has written to output i. Either the two areas are apart: `inside` says that the
        store lies in its one, and the read lies between `lo` and `hi`. The steps of the last turn that are left out of that area must not come in front of the read. Or the output runs behind the input: then the store is in front of what is read, or puts back what is there."""
        b, o, s, pair = self.b, self.d["targets"][i], self.said.t.streams[k], self.pairs[i, True, k]
        steps, size = len(o["vals"]), o["size"]
        if step >= steps - pair["spare"]:
            raise No("a turn reads after a step that the question in front leaves out")
        whole = f"{size} {steps}"
        c, out, ahead = b.sym("moved", 64), b.sym("output", 64), b.sym("ahead", 64)
        if ("inside", whole) not in self.lemmas:
            self.claim(b.ule(b.scale(c, size), b.const(64, size * (steps - 1))), "a step that writes outside of its area", [b.ule(c, b.const(64, steps - 1))])
            self.lemmas.add(("inside", whole))
        if not pair["ask"] or pair["how"] == "apart":
            return
        node = self.said.t.nodes[o["vals"][step]]
        same = node["op"] == "load" and n == size and self.said.t.place(o["vals"][step]) == ("first", k, off)
        far = off - s["lo"] if o["up"] else s["hi"] - off  # from where the input begins, in the direction in which it is read
        key = o["up"], size, steps, step, far, n, same
        if key in self.lemmas:
            return
        low = {1: 0, 4: 2, 8: 3}[size]
        hyps = [b.ule(c, b.const(64, step)), *([b.eq(b.ext(ahead, 0, low), b.const(low, 0))] if low else []), b.ule(ahead, b.const(64, -size * steps))]
        if o["up"]:
            store, load = b.add(out, b.scale(c, size)), b.add(b.add(out, ahead), b.const(64, far))
        else:  # `out` is the highest element, and the input ends `size` behind an address that is `ahead` below it
            store, load = b.add(out, b.scale(c, -size)), b.add(b.add(out, b.scale(ahead, -1)), b.const(64, size - far))
        goal = b.and_(b.ule(b.const(64, size), b.sub(load, store)), b.ule(b.const(64, n), b.sub(store, load)))
        self.claim(b.or_(goal, b.eq(load, store)) if same else goal, "a turn may read what it has just written", hyps)
        self.lemmas.add(key)

    def run(self):
        b, t, c, d, at = self.b, self.said.t, self.loop.c, self.d, self.said.at
        for e in c["effects"]:
            if e.get("volatile") or e.get("atomic"):
                raise No("a volatile or atomic access")
        header, phis = c["metadata"]["header_block"], {tuple(p["made_at"]): i for i, p in enumerate(self.loop.phis)}
        start, mine = [None] * len(phis), {}
        for p in d["phis"]:
            i = phis.get((header, p["phi"]))
            if i is None or t.nodes[p["first"]].get("of") != {"at": [header, p["phi"]]}:
                raise No("a carried value that the contract does not have")
            start[i], mine[i] = at(p["first"]), p
        if None in start:
            raise No("a carried value that the plugin does not mention")
        memory, now = Passes(self), start
        for r in range(d["lift"]):  # turns of the loop that are one here
            step = self.loop.step(now, b.add(b.sym("T0", 64), b.const(64, r)), memory)
            for e in c["effects"]:
                if e["kind"] in planner.schema.CALLS:
                    memory.never(self.loop.value(e["guard"], step.memo, self.loop.frame), "a turn calls something")
            self.hyps = self.hyps + [f for f in map(self.tidy, step.facts) if f.op != "const"]
            self.decided = {}
            for goal, why in memory.said_so:  # not before: that a cursor of 32 bits does not wrap around is a promise of the source
                self.claim(goal, why)
            memory.said_so.clear()
            # `more` is about what this turn begins with. Behind the first one a counter is by `once` further each time, and that is what the entrance takes for granted.
            self.said.memos[f"turn {r}"] = {p["first"]: now[i] for i, p in mine.items()}
            more = self.said.at(d["more"]["node"], f"turn {r}")
            more = more if d["more"]["is"] else b.inv(more)
            for i, p in mine.items():
                if r and p["group"] == -1:
                    self.claim(b.eq(now[i], b.add(start[i], b.const(start[i].w, r * int(p["once"])))), "a counter that a turn moves by something else")
            if len(step.exits) != 1:
                raise No("not one way out")
            self.claim(b.eq(step.exits[0], b.inv(more)), "a turn leaves the loop on another condition")
            self.claim(b.eq(step.back, more), "a turn goes on on another condition")
            now = step.next
        if len(memory.stores) != len(d["order"]):
            raise No("a turn writes less than the plugin says")
        if memory.seen != {(k, j) for k, s in enumerate(t.streams) for j in range(s["lo"], s["hi"])}:
            raise No("the fast loop looks at a byte that the loop may not read")
        for i, p in mine.items():
            if p["group"] == -2:
                self.claim(b.eq(step.next[i], at(p["next"])), "a carried value ends as something else")
                continue
            now = b.add(start[i], b.const(start[i].w, int(p["always"])))
            for x in self.bits(p["group"]) if p["group"] >= 0 else ():
                now = b.add(now, b.scale(b.zext(x, now.w) if now.w > 1 else x, int(p["unit"])))
            self.claim(b.eq(step.next[i], now), "a carried value ends as something else")
        for j, p in widened(t):  # a cursor of fewer bits moves on like one of 64
            n, w = t.nodes[j], start[phis[header, p["phi"]]].w
            now = b.add(at(j), b.const(64, turns.signed(int(p["always"]), w)))
            for x in self.bits(p["group"]) if p["group"] >= 0 else ():
                now = b.add(now, b.scale(b.zext(x, 64), turns.signed(int(p["unit"]), w)))
            self.claim(b.eq((b.zext if n["op"] == "zext" else b.sext)(step.next[phis[header, p["phi"]]], 64), now), "a narrow cursor that may wrap around")
        d["outs"], d["kept"] = [{"stream": 0, "elements": [[0, n] for o in d["targets"] for n in o["vals"]]}], [{"now": n} for n in [*(n for g in d["groups"] for n in g["when"]), d["more"]["node"], *(p["next"] for p in d["phis"] if p["group"] == -2)]]
        self.both_ways(t)
        d["outs"], d["kept"] = [], []
        return {"goals": self.goals, "solver_queries": self.stats.queries, "rewritten": self.stats.rewritten}


def single(turn, out, other, swapped):
    """[(a value from outside, 1 or -1)]: those that `other - out` has just once, or `out - other`"""
    (_, x), (_, y) = turn.lin(out), turn.lin(other)
    for n in sorted({*x, *y}):
        f = turns.signed(y.get(n, 0) - x.get(n, 0) & (1 << 64) - 1, 64)
        if turn.nodes[n]["op"] == "sym" and turn.nodes[n]["w"] == 64 and f in (1, -1):
            yield n, -f if swapped else f


def cut_entrance_queries(turn, spec, body):
    """The function of the plugin returns T, the number of turns, or 0 if the loop is left as it is. What is known when it returns T: `given`."""
    d, _ = cut_of(turn)
    known = proofs.Outside(turn, [i for i, n in enumerate(turn.nodes) if n["op"] == "sym"])
    buffer = {-2: z.BitVec("object", 64), -3: z.BitVec("object_size", 64)} if d["own"] else {}
    require(set(spec["numbers"]) <= {*known.atoms, *buffer}, "conditions of another kind")

    def number(at):
        x = {**known.atoms, **buffer}[spec["numbers"][at // 8]]
        return z.ZeroExt(64 - x.size(), x) if x.size() < 64 else x
    value, quotients, minima = proofs.read_ir(body, number)
    require(z.is_app_of(value, z.Z3_OP_ITE) and z.is_bv_value(value.arg(2)) and value.arg(2).as_long() == 0, "the entrance has another form")
    many, t = z.BitVecs("turns t", 64)
    asked = [z.substitute(x, (value.arg(1), many)) for x in pieces(value.arg(0))]
    given = [many == value.arg(1), *asked]
    for q, (x, by, product) in quotients.items():  # q = x / by
        given += [product == q * bv(by, q.size()), z.ULE(q, bv(((1 << q.size()) - 1) // by, q.size())), z.ULE(product, x), z.ULT(x - product, bv(by, q.size()))]
    given += [m == z.If(z.ULE(x, y), x, y) for m, (x, y) in minima.items()]
    # A turn t from 0 on: how far the carried values are by then, if of the steps of a group `kept` have moved its cursors
    kept = [z.BitVec(f"kept{i}", 64) for i in range(len(d["groups"]))]
    later = proofs.Outside(turn, known.atoms)
    for p in d["phis"]:
        first = known.atoms[p["first"]]
        w = first.size()
        fit = lambda x: x if w == 64 else z.ZeroExt(w - 64, x) if w > 64 else extract(w - 1, 0, x)  # noqa: E731, B023
        x = first + bv(int(p["always"]), w) * fit(t)
        later.atoms[p["first"]] = z.BitVec(f"calculated{p['phi']}", w) if p["group"] == -2 else x if p["group"] < 0 else x + bv(turns.signed(int(p["unit"]), w), w) * fit(kept[p["group"]])
    for j, p in widened(turn):  # `Cut` proves that they move like this in every turn
        w = turn.nodes[p["first"]]["w"]
        x = known.at(j, None) + bv(turns.signed(int(p["always"]), w)) * t
        later.atoms[j] = x if p["group"] < 0 else x + bv(turns.signed(int(p["unit"]), w)) * kept[p["group"]]
    steps = [z.ULE(k, bv(len(g["when"])) * t) for k, g in zip(kept, d["groups"])]
    more = lambda where: (where.at(d["more"]["node"], None) == bv(1, 1)) == z.BoolVal(d["more"]["is"])  # noqa: E731
    yield "how many", conj(*given, z.Not(conj(z.UGE(many, bv(1)), z.ULE(many, bv(LONGEST + 1)))))
    require(all(p["group"] == -1 or p["first"] not in turn.below([d["more"]["node"]]) for p in d["phis"]), "data decides how often the loop turns")
    if d["lift"] == 1:
        yield "the last one", conj(*given, t == many - bv(1), more(later))
    else:  # turn r of those that are one here, in turn t of the new loop, is turn u of the loop, and another one follows
        fast, u, r, last, alone = value.arg(1), *z.BitVecs("u r last", 64), proofs.Outside(turn, known.atoms)
        require(z.is_app_of(fast, z.Z3_OP_BLSHR) and z.is_bv_value(fast.arg(1)) and 1 << fast.arg(1).as_long() == d["lift"], "the entrance has another form")
        for p in d["phis"]:
            first = known.atoms[p["first"]]
            w = first.size()
            alone.atoms[p["first"]] = first + bv(int(p["once"]), w) * (u if w == 64 else z.ZeroExt(w - 64, u) if w > 64 else extract(w - 1, 0, u))
        count = proofs.Count(fast.arg(0), quotients, minima, u)
        yield "goes on", count.about(more(alone))
        yield from count.proofs()
        yield "which one", conj(many == z.LShR(last, fast.arg(1)), z.ULT(t, many), z.ULT(r, bv(d["lift"])), z.Not(z.ULT(t * bv(d["lift"]) + r, last)))
    if d["own"]:
        yield from buffer_queries(turn, asked, buffer, known, later, many, t, kept)
    for i in d["free"]:
        zero = lambda where: where.at(i, None) == bv(0, turn.nodes[i]["w"])  # noqa: E731, B023
        yield f"free {i}", conj(*given, z.ULT(t, many), z.Not(zero(later)))

    def edge(where, out, i):
        """(the end of an area from which it grows from turn to turn: its lowest byte, or the one behind its highest; which of the two; how many bytes a turn adds)"""
        x = d["targets"][i] if out else turn.streams[i]
        up, root = x["up"] if out else x["stride"] >= 0, where.at(x["root"], None)
        return root + bv((0 if up else x["size"]) if out else x["lo"] if up else x["hi"]), up, x["size"] * len(x["vals"]) if out else abs(x["stride"])

    def gap(where, x):
        """How far the edges of the two areas are apart, or how far the input is ahead of the output"""
        (a, up, _), (c, _, _) = edge(where, True, x["out"]), edge(where, not x["read"], x["with"])
        return a - c if x["how"] == "behind" and not up else c - a

    steady = lambda x: x["read"] and not turn.streams[x["with"]]["stride"]  # noqa: E731

    def holds(gap, x, size):
        """What `Cut` wants to know about a pair: two conditions. `size(each)`: how many bytes some turns take that move on by `each` bytes"""
        (_, up, each), (_, other_up, other) = edge(known, True, x["out"]), edge(known, not x["read"], x["with"])
        if x["how"] == "behind":
            return gap & bv(d["targets"][x["out"]]["size"] - 1) == bv(0), z.ULE(gap, -size(each))
        if steady(x):  # as many bytes for all turns as for one, and the last turn writes a few that do not count
            mine = size(each) - bv(x["spare"] * d["targets"][x["out"]]["size"])
            far = gap + (bv(0) if up else mine)
            return z.UGE(far, mine), z.UGE(-far, bv(turn.streams[x["with"]]["hi"] - turn.streams[x["with"]]["lo"]))
        far = gap + (bv(0) if up else size(each)) - (bv(0) if other_up else size(other))  # from the lowest byte of the one to the lowest byte of the other
        return z.UGE(far, size(each)), z.UGE(-far, size(other))
    # What all turns take has a name for each size of a turn: neither solver likes to compare products. What is known of them is asked once.
    each = sorted({edge(known, out, i)[2] for out, some in ((True, d["targets"]), (False, turn.streams)) for i in range(len(some))} - {0})
    both = sorted({x + y for x in each for y in each} - set(each))
    sizes = {n: z.BitVec(f"size{n}", 64) for n in [*each, *both]}
    size_facts = [conj(z.UGE(sizes[n], bv(n)), z.ULE(sizes[n], bv(1 << 63))) for n in each] + [sizes[x + y] == sizes[x] + sizes[y] for x in each for y in each if x <= y]
    for i, c in enumerate(size_facts):
        yield f"sizes {i}", conj(z.UGE(many, bv(1)), z.ULE(many, bv(LONGEST + 1)), z.Not(z.substitute(c, *((v, many * bv(n)) for n, v in sizes.items()))))
    asked = [z.substitute(c, *((many * bv(n), v) for n, v in sizes.items())) for c in asked]
    used, clock = set(), {"t", *(str(k) for k in kept)}
    for i, x in enumerate(d["pairs"]):
        if not x["ask"]:
            continue
        # First for all turns from the beginning. One of the values that the gap is a sum of is written as the gap minus the others: that is another name for it, and the solvers
        # have to find out nothing about addresses. The conditions about other areas are left out, or Z3 comes to no end.
        far, whole_gap = z.BitVec("gap", 64), z.simplify(gap(known, x), som=True)
        c, f = next(((known.atoms[n], f) for n, f in single(turn, d["targets"][x["out"]]["root"], (turn.streams if x["read"] else d["targets"])[x["with"]]["root"], x["how"] == "behind" and not d["targets"][x["out"]]["up"])), (None, 0))
        if c is None:  # two areas of one array: how far they are apart is a few cursors, and nothing else is in the way
            far, renamed = whole_gap, [z.simplify(p, som=True) for p in asked]
        else:
            rest = z.simplify(whole_gap - bv(f) * c, som=True)
            require(str(c) not in proofs.variables(rest), "two areas whose distance is no number of its own")
            renamed = [z.simplify(z.substitute(p, (c, bv(f) * (far - rest))), som=True) for p in asked]
        for what, goal in zip(("one", "two"), holds(far, x, sizes.get)):
            some = [p for p in renamed if set(proofs.variables(p)) <= {*map(str, sizes.values()), *proofs.variables(far)} or x["how"] == "behind" and what == "one" and z.is_eq(p)]  # one condition asks for whole elements in all pairs
            yield f"pair {i} in all, {what}", conj(*size_facts, *some, z.Not(goal))
        # Then for one turn, wherever the cursors are. Areas that are apart: `inside` and `parts`. An output behind its input: from any gap that is large enough for all turns.
        if x["how"] == "apart":
            used.add((True, x["out"]))
            if steady(x):
                yield f"pair {i} stays", edge(later, False, x["with"])[0] != edge(known, False, x["with"])[0]
            else:
                used.add((not x["read"], x["with"]))
            continue
        begin, moved = z.BitVec("gap", 64), z.simplify(gap(later, x) - gap(known, x), som=True)
        require(set(proofs.variables(moved)) <= clock, "two areas that move for other reasons")
        yield f"pair {i} moves", gap(later, x) != gap(known, x) + moved
        for what, goal in zip(("one", "two"), holds(begin + moved, x, bv)):
            yield f"pair {i} in a turn, {what}", conj(*holds(begin, x, lambda each: many * bv(each)), z.ULE(many, bv(LONGEST + 1)), z.ULT(t, many), *steps, z.Not(goal))
    for out, i in sorted(used):  # what one turn touches lies in what all turns together may touch
        (now, up, each), (first, _, _) = edge(later, out, i), edge(known, out, i)
        moved, name = z.simplify(now - first, som=True), f"{'output' if out else 'stream'} {i}"
        require(set(proofs.variables(moved)) <= clock, "an area that moves for other reasons")
        yield f"{name} moves", now != first + moved
        last = bv(each) * many - bv(each)  # where the last turn begins, if every step moves on
        yield f"{name} inside", conj(z.UGE(many, bv(1)), z.ULE(many, bv(LONGEST + 1)), z.ULT(t, many), *steps, z.Not(z.ULE(moved if up else last + moved, last)))
    # [a, a + m) and [b, b + n) are apart as `holds` puts it, with b - a = far. Then so are `part` bytes from a + u on and [b, b + n), if they lie inside. The same once more, with
    # -far, for a part of the other area. If some steps of the last turn do not count, the area of all turns ends as many bytes earlier as that of each one, and u is the same.
    far, m, n, part, u = z.BitVecs("far m n part u", 64)
    inside = [z.UGE(far, m), z.UGE(-far, n), z.UGE(part, bv(1)), z.ULE(part, m), z.ULE(u, m - part)]
    yield "parts, one", conj(*inside, z.Not(z.UGE(far - u, part)))
    yield "parts, two", conj(*inside, z.Not(z.UGE(u - far, n)))
    # `Cut.clear`: parts of two areas that are apart have no byte in common
    a, b, m, n, o, p = z.BitVecs("a b m n o p", 64)
    yield "intervals", conj(z.UGE(b - a, m), z.UGE(a - b, n), z.ULT(o, m), z.ULT(p, n), a + o == b + p)


def buffer_queries(turn, asked, buffer, known, later, many, t, kept):
    """The output lies in a buffer that only this function knows, and every eight steps store eight bytes at its cursor, of which the first ones are right (`four_queries`). What stands
    in the buffer afterwards, for any byte x of it, counted from where it begins."""
    (o,) = turn.d["targets"]
    root, size = o["root"], buffer[-3]
    went = kept[o["group"]] if o["kept"] else bv(EIGHT) * t - kept[o["group"]]  # elements that stay in t turns
    yield "buffer moves", later.at(root, None) != known.at(root, None) + went
    if o["index"]:  # step k writes k more than the first one, and that one t * 8 more than in the first turn. `four_queries` is about a piece that takes this for granted
        first = o["vals"][0]
        yield from ((f"index {k}", known.at(v, None) != known.at(first, None) + bv(k, 8)) for k, v in enumerate(o["vals"]) if k)
        yield "index moves", later.at(first, None) != known.at(first, None) + extract(7, 0, bv(EIGHT) * t)
    used = z.BitVec("used", 64)  # from the beginning of the buffer to the cursor in front of the loop
    swaps = named(turn, known, [(root, 0, used + buffer[-2])])
    require(swaps is not None, "an output that begins nowhere")
    near = [c for c in (z.simplify(z.substitute(c, *swaps)) for c in asked) if "used" in proofs.variables(c)]
    require(near, "nobody asks how much memory there is")
    # `t <= many`: also where the last turn has left the cursor, and that is where bytes are put back
    yield "buffer", conj(*near, z.UGE(many, bv(1)), z.ULE(many, bv(LONGEST + 1)), z.ULE(t, many), z.ULE(kept[o["group"]], bv(EIGHT) * t), z.Not(conj(z.ULE(used + went, size), z.ULE(bv(EIGHT), size - (used + went)))))
    x, c, p, end = z.BitVecs("x c p size", 64)
    fast, slow, old, new, junk, last = z.BitVecs("fast slow old new junk last", 8)
    inside, wrote = [z.ULT(x, end), z.ULE(end, bv(MOST_SAVED)), z.ULE(p, bv(EIGHT)), z.ULE(c + p, end - bv(EIGHT)), z.ULE(bv(EIGHT), end), z.ULE(c, end)], z.Bool("wrote")
    # The loop alone has written nothing behind its cursor, and the fast one has the same bytes but for the eight at the cursor, whatever they are.
    holds = lambda c, fast, slow: conj(z.Implies(z.UGT(x, c), slow == old), z.Implies(z.Not(z.ULT(x - c, bv(EIGHT))), fast == slow))  # noqa: E731
    yield "buffer begins", conj(*inside, fast == old, slow == old, z.Not(holds(c, fast, slow)))
    faster = z.If(z.ULT(x - c, bv(EIGHT)), z.If(z.ULT(x - c, p), new, junk), fast)
    slower = z.If(z.ULT(x - c, p), new, z.If(z.And(x == c + p, wrote), last, slow))  # what the last step writes stays if the cursor does not move on
    yield "buffer goes on", conj(*inside, holds(c, fast, slow), z.Not(holds(c + p, faster, slower)))
    # Eight bytes are put back. The byte at the cursor may still differ, and the turn that follows writes there before anybody reads: `Passes.write` wants every turn to write.
    yield "buffer ends", conj(*inside, holds(c, fast, slow), x != c, z.If(z.ULT(x - c, bv(EIGHT)), old, fast) != slow)


def saved_queries(size, save, back):
    """void f(shadow, buffer) copies all of the buffer, and void f(shadow, buffer, to) puts eight bytes back: for every place in it by itself, so that each address is a constant"""
    require(turns.whole(size) and 2 * EIGHT <= size <= MOST_SAVED, "a buffer of another size")
    front, out = 32, []

    def areas(writes):
        shadow, around = z.BitVecs("shadow around", 64)
        return shadow + bv(front), around + bv(AROUND), [I.Region("shadow", shadow, size + 2 * front, writable=not writes, align=32), I.Region("buffer", around, size + 2 * AROUND, writable=writes)]
    shadow, buffer, some = areas(False)
    proof, states = run(save, "save", dict(zip(ARGS, [shadow, buffer])), some)
    (st,) = states
    proof.claim("all of it", st, conj(*[st.env.read("shadow", front + k, 1) == st.env.initial("buffer", AROUND + k, 1) for k in range(size)]))
    proof.claim("nothing else", st, unchanged(st.env, "shadow", [k for k in written(st.env, "shadow") if not front <= k < front + size]))
    out += proof.queries()
    program = I.Program(back)
    for off in range(size - EIGHT + 1):
        shadow, buffer, some = areas(True)
        proof = I.Bounded(program, f"at {off}", dict(zip(ARGS, [shadow, buffer, buffer + bv(off)])), some)
        (st,) = proof.paths()
        proof.claim("put back", st, conj(*[st.env.read("buffer", AROUND + off + k, 1) == st.env.initial("shadow", front + off + k, 1) for k in range(EIGHT)]))
        proof.claim("nothing else", st, unchanged(st.env, "buffer", [k for k in written(st.env, "buffer") if not AROUND + off <= k < AROUND + off + EIGHT]))
        out += [(f"at {off} {what}", q) for what, q in proof.queries()]
    return out


def saved(size, save, back):
    about = {"code": hashlib.sha256(save + back).hexdigest()}
    return proofs.remembered(f"saved {size}", [size, hashlib.sha256(save).hexdigest(), hashlib.sha256(back).hexdigest()], lambda: solver.conclude(f"saved {size}", lambda: saved_queries(size, save, back), about, budget_ms=proofs.BUDGET_MS), HERE)


def cut_entrance(text, spec, body):
    return proofs.remembered(f"cut entrance {spec['name']}", [text, spec, body], lambda: solver.conclude(spec["name"], lambda: list(cut_entrance_queries(turn_of(text), spec, body)), {}, budget_ms=proofs.BUDGET_MS), HERE)


def lanes_of(group, chunk, wide):
    """The steps that lie in the lanes of a vector, in the order of memory"""
    some = list(range(wide * chunk, wide * (chunk + 1)))
    return some[::-1] if group["reversed"] else some


def whole_queries(turn, spec, code):
    """i64 f(numbers, vals, stream0, ..): the masks of all groups come back, and `vals` gets what is written and what the carried values end with"""
    d, _ = cut_of(turn)
    streams, below, wide = turn.streams, max(0, *(-s["lo"] for s in turn.streams)), d["wide"]
    require(spec["lanes"] == wide and len(streams) <= 4, "a block of another kind")
    size = sum(o["size"] * len(o["vals"]) for o in d["targets"]) + 8 * sum(p["group"] != -1 for p in d["phis"])
    numbers, around, *pointers = z.BitVecs(" ".join(["numbers", "around", *(f"stream{i}" for i in range(len(streams)))]), 64)
    areas = [I.Region("numbers", numbers, max(8 * len(spec["numbers"]), 8), word=8), I.Region("out", around, size + 2 * AROUND, writable=True, reads=((0, 0),))]
    areas += [I.Region(f"stream{i}", pointers[i], below + max(s["hi"], 1), word=1, reads=((below + s["lo"], below + s["hi"]),)) for i, s in enumerate(streams)]
    proof, states = run(code, spec["name"], dict(zip(ARGS, [numbers, around + bv(AROUND), *(p + bv(below) for p in pointers)])), areas)
    (st,) = states
    env, first = st.env, proof.start.env
    given = {node: extract(turn.nodes[node]["w"] - 1, 0, first.initial("numbers", 8 * k, 8)) for k, node in enumerate(spec["numbers"])}
    atoms, memo = {i: given.get(i, z.BitVec(f"node{i}", n["w"])) for i, n in enumerate(turn.nodes) if n["op"] == "sym"}, {}

    def leaf(j, n):
        if j in atoms:
            return atoms[j]
        if n["op"] == "load":
            kind, k, at = turn.place(j)
            require(kind == "first", "a load from somewhere else")
            return first.initial(f"stream{k}", below + at, n["w"] // 8)
        return None
    value = lambda i: turn.value(Z3, i, leaf, memo)  # noqa: E731
    known = [x == value(i) for i, x in given.items() if i not in atoms]  # numbers that the plugin makes of others in front, as this formula says
    sane = lambda some: known + [z.ULT(value(turn.nodes[j]["a"][1]), bv(turn.nodes[j]["w"], turn.nodes[j]["w"])) for j in turn.counts(turn.below(some))]  # noqa: E731
    whole = range(AROUND, AROUND + size)
    require(set(whole) <= set(written(env, "out")), "something is left out")
    proof.claim("nothing else", st, unchanged(env, "out", [k for k in written(env, "out") if k not in whole]))
    rax = st.gpr[X.RAX]
    bit, at = 0, AROUND
    for i, g in enumerate(d["groups"]):
        for chunk in range(len(g["when"]) // wide):
            for step in lanes_of(g, chunk, wide):
                (x,) = proofs.narrow([extract(bit, bit, rax)])
                proof.claim(f"group {i} step {step}", st, z.Implies(conj(*sane([g["when"][step]])), x == value(g["when"][step])))
                bit += 1
    if bit < 64:
        proof.claim("no other bit", st, extract(63, bit, rax) == bv(0, 64 - bit))
    for i, o in enumerate(d["targets"]):
        for chunk in range(len(o["vals"]) // wide):
            for step in lanes_of(d["groups"][o["group"]], chunk, wide):
                (x,) = proofs.narrow([env.read("out", at, o["size"])])
                val = o["vals"][0 if o["index"] else step]  # with `index` all of them are what the first step writes
                proof.claim(f"output {i} step {step}", st, z.Implies(conj(*sane([val])), x == value(val)))
                at += o["size"]
    bits, bit = {}, 0  # where the mask of each group lies in the result
    for i, g in enumerate(d["groups"]):
        bits[i], bit = range(bit, bit + len(g["when"])), bit + len(g["when"])
    for i, p in enumerate(d["phis"]):
        if p["group"] >= 0:  # about the bits of the result, which were just proved to be those of the description
            w = turn.nodes[p["first"]]["w"]
            now = value(p["first"]) + bv(int(p["always"]), w)
            for j in bits[p["group"]]:
                now = now + z.ZeroExt(w - 1, extract(j, j, rax)) * bv(int(p["unit"]), w)
            proof.claim(f"carried {i}", st, z.Implies(conj(*known), env.read("out", at, 8) == (z.ZeroExt(64 - w, now) if w < 64 else now)))
            at += 8
    # What is calculated from those, with the bits of the result for the bits of the description, which were just proved to be the same
    proved = dict(memo)
    for i in turn.below([p["next"] for p in d["phis"] if p["group"] == -2]) if any(p["group"] == -2 for p in d["phis"]) else ():
        if turn.moving[i]:  # made of such a bit, perhaps: calculate it again
            proved.pop(i, None)
    for i, g in enumerate(d["groups"]):
        for chunk in range(len(g["when"]) // wide):
            for lane, step in enumerate(lanes_of(g, chunk, wide)):
                (proved[g["when"][step]],) = proofs.narrow([extract(j := bits[i][wide * chunk + lane], j, rax)])
    for i, p in enumerate(d["phis"]):
        if p["group"] == -2:
            now = turn.value(Z3, p["next"], leaf, proved)
            proof.claim(f"calculated {i}", st, z.Implies(conj(*sane([p["next"]])), env.read("out", at, 8) == (z.ZeroExt(64 - now.size(), now) if now.size() < 64 else now)))
            at += 8
    return proof.queries()


def whole(text, spec, code):
    about = {"code": hashlib.sha256(code).hexdigest(), "lanes": spec["lanes"]}
    return proofs.remembered(f"whole {spec['name']}", [text, spec, about["code"]], lambda: solver.conclude(spec["name"], lambda: whole_queries(turn_of(text), spec, code), about, budget_ms=proofs.BUDGET_MS), HERE)


def steps_of(mask, kept, reverse, tight=False, wide=FOUR):
    """(the lane that is left in each place, how many places there are to move on), as the program does it: write, and move on if the bit says so. `tight`: only write if it says so"""
    places, count = {}, 0
    for step in range(wide):
        lane = wide - 1 - step if reverse else step
        stays = (mask >> lane & 1) == kept
        if stays or not tight:
            places[count] = lane
        count += stays
    return places, count


def places_table(size, tight=False):
    """The table that the machine code has to hold: 8 kinds of 16 rows, each with the lanes as numbers of 32 bits and the masks of the places"""
    out = bytearray()
    for kind in range(8):
        kept, up, reverse = kind & 1, kind >> 1 & 1, kind >> 2
        for mask in range(1 << FOUR):
            row = [None] * FOUR
            for at, lane in steps_of(mask, kept, reverse, tight)[0].items():
                row[at if up else FOUR - 1 - at] = lane
            each = size // 4
            for lane in row:
                for j in range(each):
                    out += (0 if lane is None else lane * each + j).to_bytes(4, "little")
            for lane in row:
                out += (b"\0" if lane is None else b"\xff") * size
    return bytes(out)


class Masked(I.RegionEnv):
    """Memory whose region `out` may only be touched by masked stores. For the model such a store reads its whole operand and writes back what it does not change, and that would
    be the same as a load, a blend and a store, which another thread could see, or a page without access. The processor does not touch what the mask leaves out."""

    def fork(self):
        other = super().fork()
        other.__class__, other.code = Masked, self.code
        return other

    def _check(self, st, r, delta, n, align, ip, write):
        super()._check(st, r, delta, n, align, ip, write)
        require(r.name != "out" or self.code[ip].mnemonic in (M.VPMASKMOVD, M.VPMASKMOVQ, M.VMASKMOVPS, M.VMASKMOVPD), f"an output is touched by something else than a masked store at {ip:#x}")


def four_queries(size, kept, up, reverse, code, masks=None, tight=False, wide=FOUR, over=False, index=False):
    """i64 f(vals, to, mask) for each mask by itself, so that every address is a constant. `to` is the place of the first step; an output that grows downwards goes on below it.
    Elements of one byte have no masked stores, and stores that must have no effect go to the stack: `exactWrite` in the plugin. `over`: all eight bytes are written, and those behind the
    elements that stay may be anything. `buffer_queries` says why that is right. `index`: step k writes k more than what lies in `vals`, where eight more than that is left."""
    require(size in (4, 8) and not over if wide == FOUR else size in ((1,) if over else (1, 4)) and tight != over and up and (index or not reverse), "elements of another size")
    require(not index or over and kept, "elements of another kind")
    program, out, first = I.Program(code), [], AROUND + (0 if up else size * (wide - 1))
    for m in range(1 << wide) if masks is None else masks:
        vals, around = z.BitVecs("vals around", 64)
        areas = [I.Region("vals", vals, wide * size, word=size, writable=index), I.Region("out", around, wide * size + 2 * AROUND, writable=True, **({"reads": ((0, 0),)} if size == 1 else {}))]
        name = f"mask {m:0{wide}b}"
        proof = I.Bounded(program, name, dict(zip(ARGS, [vals, around + bv(first), bv(m)])), areas)
        if size > 1:
            env = Masked(proof, list(proof.start.env.regions.values()))
            env.code, proof.start.env = program.ins, env
        proof.start.env.regions["stack"] = I.Region("stack", proof.entry[X.RSP] - bv(1016), 1016, writable=True, align=16, unset=lambda d: True)
        (st,) = proof.paths()
        env, (places, count) = st.env, steps_of(m, kept, reverse, tight or over, wide)
        at = {k: first + size * (k if up else -k) for k in places}
        proof.claim("count", st, st.gpr[X.RAX] == bv(count if up else -count))
        for k, lane in places.items():
            val = env.initial("vals", k, 1) + bv(wide - 1 - lane if reverse else lane, 8) if index else env.initial("vals", size * lane, size)
            proof.claim(f"place {k}", st, env.read("out", at[k], size) == val)
        if index:
            proof.claim("next turn", st, conj(*[env.read("vals", k, 1) == env.initial("vals", k, 1) + bv(EIGHT, 8) for k in range(EIGHT)]))
        mine = set(range(first, first + EIGHT)) if over else {a + j for a in at.values() for j in range(size)}
        proof.claim("nothing else", st, unchanged(env, "out", [k for k in written(env, "out") if k not in mine]))
        out += [(f"{name} {what}", q) for what, q in proof.queries()]
    return out


FOURS = re.compile(r"pare_dynout_(?:four|eight)_([148])_(yes|no)(up|down)(fwd|rev)(_tight)?(_over)?(_index)?_[0-9a-f]{8}")


def four(name, code):
    size, kept, up, way, tight, over, index = FOURS.fullmatch(name).groups()
    size, tight, over, index, eight = int(size), bool(tight), bool(over), bool(index), name.startswith("pare_dynout_eight")
    if eight:  # `rows` and `firsts` in the plugin
        require((steps_back() if way == "rev" else table(size)) in code and (size == 1 or (b"\xff" * 32 + bytes(32)) in code), "the table is not in the machine code")
    else:
        require(places_table(size, tight) in code, "the table is not in the machine code")
    about = {"code": hashlib.sha256(code).hexdigest()}
    ask = lambda: four_queries(size, kept == "yes", up == "up", way == "rev", code, tight=tight, wide=EIGHT if eight else FOUR, over=over, index=index)  # noqa: E731
    return proofs.remembered(f"four {name}", about["code"], lambda: solver.conclude(name, ask, about, budget_ms=proofs.BUDGET_MS), HERE)


def four_name(o, group, wide=FOUR):
    """What a piece that writes this output is called, up to the processor that it is made for. The name says what is proved of it: a piece for another output would be proved, and wrong."""
    kind = f"{o['size']}_{'yes' if o['kept'] else 'no'}{'up' if o['up'] else 'down'}{'rev' if group['reversed'] else 'fwd'}{'_tight' if o.get('tight') else ''}{'_over' if o.get('over') else ''}{'_index' if o.get('index') else ''}"
    return f"pare_dynout_{'eight' if wide == EIGHT else 'four'}_{kind}_"


# -- D0, asked and remembered -------------------------------------------------------------------------------------------------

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
            facts = (Cut if about.get("mode") == "partition" else Check)(contract, about, text).run()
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
            out[n] = machine.strip_unreferenced_rodata((d / "k.bin").read_bytes())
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


def steps_back():
    """`stepsBack` in the plugin: which steps a mask keeps, if the first step has the highest lane"""
    rows = [[i for i in range(8) if m >> 7 - i & 1] for m in range(256)]
    return b"".join(bytes(r + [0x80] * (8 - len(r))) for r in rows)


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

