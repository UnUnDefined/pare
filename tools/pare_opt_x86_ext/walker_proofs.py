#!/usr/bin/env python3
"""Proofs behind llvm-plugin/evis/evis_vec_walker.cpp and evis_vec_lower.cpp: a block that asks, calculates, stores, puts next to each other what is kept, and adds up,
all in one. Bitwuzla and Z3 both have to agree to everything. `walker_planner.py` asks for them, loop by loop; `walker_turn.py` says what a turn is.

  obligation   what is asked                                                                                                       where
  turn         one turn of the contract, from any values that it may carry, is one turn of the plugin, and as long as the          `turn`
               guards hold it goes on: no exit, no cold call
  undefined    undef and poison cannot spoil that, in the loop and in every function that its turn runs                            `turn`
  early        a block says that it leaves (not 0) exactly if one of its turns does because of its data                            `block`
  rollback     when it says so it has stored nothing, and the numbers that it hands on are those that it was given                 `block`
  seen         else it has stored what its turns store and nothing more, each in its place, and what it has read before it         `block`, `order`
               knew whether all turns take place is only what a guard needs
  done         the cursors stand where W turns leave them; and what the loop goes on with, in its phis and in memory, is what     `block`, `done`
               it had after as many turns
  fold         lane = lane op (kept ? number : identity), that is the same as leaving a lane alone, and all lanes together         `block`, `fold`
               with the first number are what the loop has after as many turns. A sum that keeps its order has no lanes: the
               block leaves (.. ((sum op number 0) op number 1) ..) op number W - 1, bit for bit and for every mask, so one
               block after the other is the loop itself. No law is needed for that, and none is used
  compact      eight elements next to each other, for each of the 256 masks by itself                                              `compact`
  page         every byte that is read before the guards are known is in a page with a byte that the turn reads for certain:       `page`
               with its lowest (first_min) or its highest one (sure)
  entrance     no counting guard fires in any turn below count + lookahead + 1, so the loop itself has at least one turn left;     `entrance`
               no two areas share a byte unless both are only read
  frozen       every load goes into a `freeze` and nowhere else. This one needs no solver: it is about the text of the block       `frozen`

THE SAMPLES. For each number of turns W, <survey>/vec/walker/*.ll has these functions, and "blocks" of a turn has a row that names them:

  {"name": .., "lanes": W, "numbers": [..], "args": [..], "asks": [[stream, low, high], ..], "enter": {"name", "numbers"}, "page": {"name", "numbers"} or null,
   "fold": name or null, "units": [name, ..], "done": [{"phi" or "cell", "name", "numbers"}, ..]}

  i32 pare_walker_<x>_<W>(ptr, ..)          one block. `args` says what the pointers are, in this order if it is missing, each only if there is any:
      numbers                               8 bytes for each entry of `numbers`: a node that comes from outside, or -1 for the number of the first turn
      acc_in, acc_out                       the lanes of the folds, one behind the other, each from a multiple of 32 bytes on. acc_out gets them after the block
      kept_in, kept_out                     8 bytes for each mask: how many turns have moved its cursors since the fast loop began. Masks are the different ones of `cursors`, in their order
      vals, masks                           for each entry of `outs` with a cursor, 32 bytes apart, the elements of all W turns; for each mask 8 bytes, bit i says whether turn i keeps
      stream<k>                             byte 0 of stream k in the first turn, for all streams that no cursor writes to
      table<k>                              the root of entry k of `looks`
  void pare_walker_fold_<x>_<W>(ptr acc_in, ptr init_in, ptr scalar_out)      behind the fast loop. init_in and scalar_out have 8 bytes for each fold
  i64 pare_walker_compact_<size>_<half>_<cpu>(ptr vals, ptr out, i64 mask)    eight elements. `pare_dynout_compact_` of evis_vec_dynout.cpp will do as well
  i64 pare_walker_enter_<x>_<W>(ptr numbers)      how many turns the fast loop may do, 0 for none. These three have no branches: they are read, not run
  i64 pare_walker_page_<x>_<W>(ptr numbers)       numbers: -1, how many turns are done, and the streams, for the address of byte 0 of each in the next turn. By how many turns the
                                                  block has to begin earlier; W or more: it cannot be done, leave
  i64 pare_walker_done_<x>_<W>_<phi>(ptr numbers) what the loop goes on with in this phi. numbers: nodes, -1 for how many turns are done, {"first": c} for the value of cursor c when
                                                  the fast loop began, {"kept": m} for how many turns have moved the cursors of mask m
  i64 pare_walker_done_<x>_<W>_cell<i>(ptr numbers)   the same for entry i of `kept`, a number that goes back into memory

STATE IN MEMORY. A length that the program loads and stores in each turn is a slot or a cursor with `at` in place of `phi`. The fast loop works with the value that it had in front of it, and
puts back what `kept` says. So `Check` asks of each byte of `blocks`: in turn K it holds what the formula of its slot says; a turn that writes it leaves what `kept` says, one that does not leaves it
alone; and a byte that nobody puts back never changes. A stack slot in `scratch` lives for one turn: a turn may read there what it has written itself, and nobody asks what it leaves.

What is not proved is the same as in `proofs.py`: that LLVM compiles a block in its place to what it makes of it alone, that areas with `ask` false are apart, and what
`lowerWhole` does around these pieces: tools/test_evis_vec_walker.py runs compiled loops for that. Two more things are up to LLVM: that memory which a turn reads at an address that does not move
may be read in front of the loop, and that a stack slot in `scratch` is dead between two turns.
"""
import copy
import functools
import hashlib
import json
import re
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import z3 as z  # noqa: E402
from pare_alive2 import noundef_gate  # noqa: E402
from pare_contract import region as regions, schema, verify  # noqa: E402
from pare_opt_x86_ext import coldexit_proofs, dynout_proofs, elf_extract, machine, planner as shared, proofs, reduce_isa, reduce_proofs, strided_proofs, turns, walker_turn  # noqa: E402
from pare_opt_x86_ext.machine import I, X, Z3  # noqa: E402
from pare_opt_x86_ext.walker_turn import ORDERED, REASSOC, Turn  # noqa: E402
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import bv, conj, disj, extract, require  # noqa: E402

planner = coldexit_proofs.planner  # with tables in the formulas and in memory
Loop, SECONDS, _late = planner.Loop, planner.SECONDS, planner._late  # `evis_opt.vec.inside` takes these from here
No = coldexit_proofs.No
HERE, SLOT = proofs.HERE, reduce_proofs.SLOT
OBLIGATIONS = ("turn", "seen", "rollback", "early", "page", "done", "fold", "compact", "entrance", "undefined", "frozen")


# -- the operations of a fold ----------------------------------------------------------------------------------------------------

def neutral(op, w):
    """The number that changes nothing. For a sum of floating-point numbers it is -0.0: with +0.0 a lane that holds -0.0 would change."""
    return 1 << w - 1 if op == REASSOC else reduce_proofs.identity(op, w)


def joined(op, w, x, y):
    """x op y, as Z3 terms"""
    return Z3.ieee("fadd", w, [x, y]) if op == REASSOC else reduce_proofs.known(op, w)(x, y)


def fp_laws(w, zero="-zero"):
    """The same for real numbers with a point and real rounding, as text: no function without a meaning is in here. A NaN is a NaN. That x + y is y + x is not asked here. If a block
    needs it, its proof says so under "fp", as those of all other blocks do: Z3 confirms it for f32 and gives up for f64 (`fp_lemmas.ALONE`)."""
    e, s = {32: (8, 24), 64: (11, 53)}[w]
    sort, none = f"(_ FloatingPoint {e} {s})", f"(_ {zero} {e} {s})"
    ask = lambda *some: "\n".join(["(set-logic QF_FP)", *(f"(declare-const {n} {s})" for n, s in (("x", sort), ("y", sort), ("m", "Bool"))), *(f"(assert {c})" for c in some), "(check-sat)\n"])  # noqa: E731
    yield f"fold {REASSOC} {w} identity", ask(f"(not (= (fp.add RNE x {none}) x))")
    for kept in ("m", "(not m)"):  # one case after the other, or Z3 has to compare two sums
        yield f"fold {REASSOC} {w} masked, {'kept' if kept == 'm' else 'left alone'}", ask(kept, f"(not (= (fp.add RNE x (ite m y {none})) (ite m (fp.add RNE x y) x)))")


def laws(op, w):
    """What the lanes lean on: the laws of the operation, that any number of blocks can be done together, and that a turn which keeps nothing may add the identity"""
    if op == REASSOC:  # that the order does not matter is what `reassoc` in the program says: `reorders`
        yield from fp_laws(w)
        return
    run, one = reduce_proofs.known(op, w), neutral(op, w)
    for some in (reduce_proofs.law_queries, reduce_proofs.induction_queries):
        yield from ((f"fold {op} {w} {what}", q) for what, q in some(run, w, one))
    x, e, m = z.BitVec("x", w), z.BitVec("e", w), z.Bool("m")
    yield f"fold {op} {w} masked", run(x, z.If(m, e, bv(one, w))) != z.If(m, run(x, e), x)


# -- a turn, and undef ---------------------------------------------------------------------------------------------------------------

def undefined(contract, callees=()):
    """WD-01. Why undef or poison may spoil this, or []. A block freezes all that it loads and all that comes from outside, once for all uses (`frozen`), so what has to be initialized
    may be such a value. A function that the turn runs is judged like the loop."""
    why = dynout_proofs.undefined(contract)
    for c in callees:
        why += [f"in {c['metadata'].get('function', '')}: {x}" for x in noundef_gate.judge(c).refused]
    return why


def defined(contract):
    """In the words of `planner.defined`"""
    try:
        why = undefined(contract)
    except RecursionError:
        why = ["a formula that is too deep"]
    if why:
        raise No("undef or poison: " + "; ".join(why[:2]))


def reorders(contract, phi):
    """Does the program say of every sum on the way from this phi to its next value that its order does not matter?"""
    nodes = contract["body"]["nodes"]
    me = next(i for i, n in enumerate(nodes) if n["op"] == "phi" and n["x"] == phi)
    seen = {}

    def through(i):  # does the phi go into node i, and only through sums and choices?
        if i not in seen:
            seen[i] = False
            n = nodes[i]
            some = [through(a) for a in n["a"]] if n.get("a") else []
            seen[i] = i == me or any(some)
            if i != me and any(some) and not (n["op"] == "ite" and not some[0] or n["op"] == "fadd" and "reassoc" in n.get("fmf", ()) and sum(some) == 1):
                raise No("a sum of floating-point numbers, whose order decides how it is rounded")
        return seen[i]
    return through(contract["body"]["phis"][phi]["next"])


class Areas(coldexit_proofs.Areas):
    """Memory in which some streams move with a cursor. What is stored there is kept with its condition, and `Check` asks which there are."""

    def __init__(self, check):
        super().__init__(check)
        self.moved = {}

    def place(self, addr):
        b, t = self.b, self.t
        for k, s in enumerate(t.streams):
            steps = self.c.j[t.mask_of[t.cursor_of[k]]] if k in t.cursor_of else self.said.k
            x = self.c.tidy(b.sub(addr, b.add(self.said.at(s["root"]), b.scale(steps, s["stride"]))))
            if x.op == "const":
                return "stream", k, turns.signed(x.val, 64)
        for k, s in enumerate(self.fixed):  # blocks, and behind them stack slots
            x = self.c.tidy(b.sub(addr, self.said.at(s["root"])))
            if x.op == "const":
                return "fixed", k, turns.signed(x.val, 64)
        raise planner.No("a turn uses memory that the plugin does not mention")

    def read(self, guard, addr, n):
        if self.t.cursor_of and self.c.decide(guard) is not False:
            try:
                at = self.place(addr)
            except planner.No:  # a table, or nothing that anybody knows
                at = None
            if at is not None and at[0] == "stream" and at[1] in self.t.cursor_of:
                raise No("a turn that reads what it has put at a cursor")
        return super().read(guard, addr, n)

    def put(self, guard, addr, value):
        if self.c.decide(guard) is False:
            return self
        kind, k, off = self.place(addr)
        if kind != "stream" or k not in self.t.cursor_of:
            return super().put(guard, addr, value)
        self.within(self.t.streams[k], off, value.w // 8)
        self.moved.setdefault(k, []).append((guard, off, value))
        return self

    def at_cursor(self, k):
        """{offset: (when a turn writes this byte, what it is then)}"""
        b, out = self.b, {}
        for guard, off, value in self.moved.get(k, ()):
            for i in range(value.w // 8):
                new, (when, old) = b.ext(value, 8 * i, 8), out.get(off + i, (b.const(1, 0), None))
                out[off + i] = b.or_(when, guard), new if old is None else b.ite(guard, new, old)
        return out


class Check(coldexit_proofs.Check):
    """One turn of the contract is one turn of the plugin, whatever the folds hold and however far the cursors have moved.

    J, how many turns have moved the cursors of a mask, is never more than K, the number of the turn. A counting guard holds in every turn up to this one (`entrance`), so also for J in
    place of the turn: that is how `len == cap` is known to be false when only the number of turns was compared with cap - len."""

    def __init__(self, contract, about, text, numbers=None):
        turn = Turn(text)
        if why := walker_turn.refused(turn):
            raise No(why)
        if numbers is None:
            live = about.get("live", [])
            numbers = planner.numbers_only(contract, {**turn.carried().d, "live": live})
        if not turns.same(about, text):
            raise No("the description is not the one that was hashed")
        # The checks that this one is made of know no stack slots. They get the turn without them, and `run` asks about them
        super().__init__(contract, dict(about, scratch=[]), json.dumps(dict(turn.d, scratch=[])), numbers)
        b, said = self.b, self.said
        t = said.t = Turn({**said.t.d, "scratch": turn.d["scratch"]})
        self.j = [b.sym(f"J{m}", 64) for m in range(len(t.masks))]
        self.more = [b.ule(j, said.k) for j in self.j] + [self.then(g, j) for j in self.j for g in t.d["count"] if g["kind"] == "fact"]
        some = [self.tidy(h) for h in self.more]
        self.counts, self.hyps = self.counts + some, self.hyps + some
        self.known, self.decided = verify._literals(b, self.hyps)[1], {}
        if some and not verify.satisfiable(b, self.hyps):
            raise No("the conditions can never hold together")

    def then(self, g, j):
        """A counting guard in turn number j"""
        b, said = self.b, self.said
        memo = said.memos.setdefault(("then", j.id), {})
        for i, n in enumerate(said.t.nodes):
            if n["op"] == "turn":
                memo[i] = b.ext(j, 0, n["w"])
        return proofs.fact(said.t, said.on, lambda node, time: said.at(node, ("then", j.id)), g, True)

    def plain(self):
        return super().plain() + self.more

    def begins(self):
        """What each phi is when turn K of the fast loop begins: ({number of the phi: slot}, {..: fold}, {..: (cursor, its number)}, the values), and in `self.cells` what lies in
        memory then: [(address, value)]. `self.again`: does all this hold for a fast loop that is entered again as well? Then every value has to be named as that of the phi, and not as what
        the loop began with. Memory is read again each time."""
        b, said, header = self.b, self.said, self.loop.c["metadata"]["header_block"]
        phis, t, self.again, self.cells = {tuple(p["made_at"]): i for i, p in enumerate(self.loop.phis)}, said.t, True, []
        slots, sums, moves, start = {}, {}, {}, [None] * len(phis)

        def carried(x):
            i = phis.get((header, x["phi"]))
            if i is None or start[i] is not None:
                raise No("a carried value that the contract does not have")
            return i

        def own(phi):  # the names that the value of this phi may have
            return {"begins": [header, phi]}, {"at": [header, phi]}
        for s in t.slots:
            first, form = said.at(s["first"], None), said.at(s["form"])
            self.claim(b.eq(first, said.at(s["form"], None)), "a carried value begins with something else", self.entry)
            self.claim(b.eq(said.at(s["now"]), said.at(s["form"], 1)), "a carried value has another formula in the next turn")
            if "at" in s:  # `first` is what is in memory there: `walker_turn`
                self.cells.append((s["at"], form))
                continue
            i = carried(s)
            if t.nodes[s["first"]].get("of") not in own(s["phi"]):
                self.again = False
                self.claim(b.eq(self.loop.value(self.loop.phis[i]["init"], {}), first), "a carried value begins with something else", self.entry)
            slots[i], start[i] = s, form
        for f in t.folds:
            i = carried(f)
            sums[i], start[i] = f, b.sym(f"fold{i}", self.width(i))
            if start[i].w != f["width"]:
                raise No("a reduction of another width")
        for c, x in enumerate(t.cursors):
            far = lambda w: b.ext(b.scale(self.j[t.mask_of[c]], x["unit"]), 0, w)  # noqa: B023, E731
            if "at" in x:  # the same number in memory. If a formula knows what it began with, it has this name
                w = 8 * x["bytes"]
                first = next((said.at(i, None) for i, n in enumerate(t.nodes) if n["op"] == "init" and n["a"] == [x["at"]] and n["w"] == w), None)
                self.cells.append((x["at"], b.add(b.sym(f"cursor{c} in memory", w) if first is None else first, far(w))))
                continue
            i = carried(x)
            name = next((n["of"] for n in t.nodes if n.get("of") in own(x["phi"])), None)
            self.again = self.again and name is not None
            first = said.symbol(name, self.width(i)) if name is not None else self.loop.value(self.loop.phis[i]["init"], {})
            moves[i], start[i] = (x, c), b.add(first, far(first.w))
        if None in start:
            raise No("a carried value that the plugin does not mention")
        return slots, sums, moves, start

    def memory(self):
        """All that lies in memory when turn K begins, as far as anybody knows"""
        out, inside = Areas(self), len(self.said.t.blocks)
        for at, value in self.cells:
            k, off = self.fixed(out, at)
            for i in range(value.w // 8):
                if k >= inside or (k, off + i) in out.cells:
                    raise No("state that is mentioned twice, or that does not outlive a turn")
                out.within(out.fixed[k], off + i, 1)
                out.cells[k, off + i] = value, i
        return out

    def width(self, i):
        return next(n["w"] for n in self.loop.nodes if n["op"] == "phi" and n["x"] == i)

    def once(self, start):
        memory = self.memory()  # the contract counts from its own first turn. How many turns there have been before is not known
        return self.loop.step(start, self.b.add(self.said.k, self.b.sym("turns before", 64)), memory), memory

    def alone(self, slots, sums, moves, start):
        """As `reduce_proofs.Check.alone`: the same turn twice, with other numbers in the folds. If anything besides them can be told apart, it has seen them."""
        b, (one, first) = self.b, self.once(start)
        if not sums:
            return one, first
        other = [b.sym(f"other{i}", x.w) if i in sums else x for i, x in enumerate(start)]
        two, second = self.once(other)
        for x, y in zip([*one.exits, one.back], [*two.exits, two.back], strict=True):
            self.claim(b.eq(x, y), "a reduction decides whether the loop goes on")
        for i in (*slots, *moves):
            self.claim(b.eq(one.next[i], two.next[i]), "another carried value sees a reduction")
        if first.wrote.keys() != second.wrote.keys() or [x[:3] for x in first.did] != [x[:3] for x in second.did] or first.looked != second.looked:
            raise No("a reduction decides about an address")
        for at in first.wrote:
            self.claim(b.eq(first.glue([first.wrote[at]]), second.glue([second.wrote[at]])), "a store sees a reduction")
        for k in self.said.t.cursor_of:
            some, others = first.at_cursor(k), second.at_cursor(k)
            if some.keys() != others.keys():
                raise No("a reduction decides about an address")
            for off, (when, value) in some.items():
                self.claim(b.and_(b.eq(when, others[off][0]), b.implies(when, b.eq(value, others[off][1]))), "a store sees a reduction")
        for (*_, x), (*_, y) in zip(first.did, second.did):
            self.claim(b.eq(x, y), "a reduction decides whether something is read")
        inside, always = len(self.said.t.blocks), b.const(1, 1)
        some, others = [{at: x.when.get(("fixed", *at), b.const(1, 0)) for at in x.cells if at[0] < inside} for x in (first, second)]
        if some.keys() != others.keys():
            raise No("a reduction decides about an address")
        for at in some:
            self.claim(b.eq(*(always if x is None else x for x in (some[at], others[at]))), "a store sees a reduction")
            self.claim(b.eq(first.glue([first.cells[at]]), second.glue([second.cells[at]])), "a store sees a reduction")
        for i, f in sums.items():
            self.folded(f, other[i], two.next[i])
        return one, first

    def folded(self, f, before, after):
        """after = before op number, or before if this turn does not count"""
        b, said, at = self.b, self.said, self.said.at
        number, mask = at(f["node"]), b.const(1, 1) if f["mask"] is None else at(f["mask"])
        if f["op"] == REASSOC:
            ways = [said.on.ieee("fadd", f["width"], two) for two in ([before, number], [number, before])]
        elif f["op"] in ORDERED:  # the phi first: which of two NaNs comes out depends on that
            require(not said.on.loose, "a sum in the order of the loop is compared bit for bit")
            ways = [said.on.ieee(ORDERED[f["op"]], f["width"], [before, number])]
        else:
            ways = [reduce_proofs.in_terms(b, f["op"], before, number)]
        self.claim(functools.reduce(b.or_, (b.eq(after, b.ite(mask, x, before)) for x in ways)), "a reduction does something else")

    def run(self):
        b, said, t, c = self.b, self.said, self.said.t, self.loop.c
        if t.d["freeze"]:  # one that has no value would become some number, and no formula knows which
            for j in t.counts(range(len(t.nodes))):
                self.claim(b.ult(said.at(t.nodes[j]["a"][1]), b.const(t.nodes[j]["w"], t.nodes[j]["w"])), "a shift that may have no value, in a loop with a freeze")
        slots, sums, moves, start = self.begins()
        for i, f in sums.items():
            if f["op"] == REASSOC and not reorders(c, i):
                raise No("a reduction does something else")
        step, memory = self.alone(slots, sums, moves, start)
        for e in c["effects"]:
            if e["kind"] in schema.CALLS:
                memory.never(self.loop.value(e["guard"], step.memo, self.loop.frame), "a turn calls something")
        self.hyps = self.hyps + [f for f in map(self.tidy, step.facts) if f.op != "const"]
        cold = self.shut(step)
        for when in {x.id: x for (kind, *_), x in memory.when.items() if kind == "stream" and x is not None}.values():
            self.claim(when, "a turn writes something for some data only")
        self.both_ways(t.carried())
        for i, s in slots.items():
            self.claim(b.eq(step.next[i], said.at(s["now"])), "a carried value ends as something else")
        for i, f in sums.items():
            self.folded(f, start[i], step.next[i])
        for i, (x, _) in moves.items():
            self.claim(b.eq(step.next[i], b.ite(said.at(x["mask"]), b.add(start[i], b.const(start[i].w, x["unit"])), start[i])), "a cursor moves by something else")
        self.written(memory)
        self.state(memory)
        self.tables(memory)
        self.readable(memory)
        writes = [s["writes"] for s in t.streams] + [x["writes"] for x in t.blocks] + [True] * len(t.d["scratch"])
        if {(i, j) for i in range(len(writes)) for j in range(i + 1, len(writes)) if writes[i] or writes[j]} != {(i, j) for i, j, _ in t.d["apart"]}:
            raise No("nobody asks whether two areas are apart")
        if {(k, i) for k in range(len(t.looks)) for i, w in enumerate(writes) if w} != {(k, i) for k, i, _ in t.d["beside"]}:
            raise No("nobody asks whether a table is apart from what the loop writes")
        return {"goals": self.goals, "solver_queries": self.stats.queries, "rewritten": self.stats.rewritten, "cold_exits": cold, "exits": len(step.exits), "again": self.again, "contract_mode": c.get("region_mode", "full"),
                "runs": sorted({x["callee"] for x in c["metadata"].get("inlined_calls") or ()})}

    def written(self, memory):
        """What a turn stores: in a stream that moves with the turn always, at a cursor if it keeps its element and else nothing"""
        b, t, at, left = self.b, self.said.t, self.said.at, dict(memory.wrote)
        for o in t.d["outs"]:
            if "cursor" in o:
                continue
            for off, n in o["elements"]:
                got = [left.pop((o["stream"], off + i), None) for i in range(t.nodes[n]["w"] // 8)]
                if None in got:
                    raise No("a turn writes less than the plugin says")
                self.claim(b.eq(memory.glue(got), at(n)), "a turn writes something else")
        for o in t.moved:
            keeps, ((off, n),), some = at(t.cursors[o["cursor"]]["mask"]), o["elements"], memory.at_cursor(o["stream"])
            for i in range(t.nodes[n]["w"] // 8):
                when, value = some.pop(off + i, (None, None))
                if when is None:
                    raise No("a turn writes less than the plugin says")
                self.claim(b.implies(keeps, when), "a turn writes less than the plugin says")
                self.claim(b.or_(keeps, b.inv(when)), "a turn that keeps nothing writes something")
                self.claim(b.implies(keeps, b.eq(value, b.ext(at(n), 8 * i, 8))), "a turn writes something else")
            left.update(some)
        if left:
            raise No("a turn writes more than the plugin says")

    def left(self, node, count):
        """What stands in `kept` for a cursor, behind so many turns that have moved it. `Turn.state_well` says that nothing else in there changes"""
        said = self.said
        said.memos.setdefault(("kept", count.id), {i: count for i, n in enumerate(said.t.nodes) if n["op"] == "kept"})
        return said.at(node, ("kept", count.id))

    def state(self, memory):
        """What a turn leaves in memory that does not move. Behind K turns the program has there: for a slot its formula; for a number that only some turns write what the last one of them has
        left, or what was there before the fast loop; and for all else what was there before. The fast loop puts back `kept` and nothing else. By induction both are the same: a turn that writes
        a byte leaves what `kept` says, one that does not write it leaves it alone, and what is not in `kept` never changes."""
        b, said, t = self.b, self.said, self.said.t
        inside, yes, back = len(t.blocks), b.const(1, 1), set()
        wrote = {(k, i): yes if when is None else when for (kind, k, i), when in memory.when.items() if kind == "fixed" and k < inside}
        there = lambda at, n: [(k, off + i) for k, off in [at] for i in range(n)]  # noqa: E731
        for x in t.d["kept"]:
            here = there((t.block_of(x), x["off"]), t.nodes[x["now"]]["w"] // 8)
            if not set(here) <= wrote.keys():
                raise No("a turn writes less than the plugin says")
            back |= set(here)
            got = memory.glue([memory.cells[at] for at in here])
            if "cursor" not in x:
                for when in {wrote[at].id: wrote[at] for at in here}.values():
                    self.claim(when, "a turn writes something for some data only")
                self.claim(b.eq(got, said.at(x["now"])), "a turn leaves other state behind")
                continue
            m = t.mask_of[x["cursor"]]
            keeps = said.at(t.masks[m])
            for when in {wrote[at].id: wrote[at] for at in here}.values():
                self.claim(b.implies(keeps, when), "a turn writes less than the plugin says")
                self.claim(b.or_(keeps, b.inv(when)), "a turn that keeps nothing writes something")
            self.claim(b.implies(keeps, b.eq(got, self.left(x["now"], b.add(self.j[m], b.const(64, 1))))), "a turn leaves other state behind")
        if wrote.keys() - back:
            raise No("a turn changes state that the plugin does not mention")
        for s in t.slots:
            if "at" in s:
                here = there(self.fixed(memory, s["at"]), s["bytes"])
                self.claim(b.eq(memory.glue([memory.cells[at] for at in here]), said.at(s["now"])), "a carried value ends as something else")
                if not set(here) <= back:
                    self.claim(b.eq(said.at(s["now"]), said.at(s["first"], None)), "state that changes, and nobody puts it back")
        for c, x in enumerate(t.cursors):
            if "at" in x:
                here, before = there(self.fixed(memory, x["at"]), x["bytes"]), self.memory().cells
                got, old = (memory.glue([cells[at] for at in here]) for cells in (memory.cells, before))
                self.claim(b.eq(got, b.ite(said.at(x["mask"]), b.add(old, b.const(old.w, x["unit"])), old)), "a cursor moves by something else")
                if not set(here) <= back:
                    raise No("state that changes, and nobody puts it back")

    def readable(self, memory):
        """What a block reads before it knows whether all turns take place is read by its first turn for certain, at `first_min` and at `sure`; `page` does the rest. Everything else belongs to
        a turn that takes place, and is read by it or by one of the next `lookahead` turns, which the entrance leaves to the loop."""
        t, real, certain = self.said.t, set(), set()
        for k, off, n, guard in memory.did:
            here = {(k, off + i) for i in range(n)}
            if self.decide(guard):
                real |= here
            if t.d["stop"] and self.certain(guard):
                certain |= here
        asks = {a["stream"]: a for a in t.d["asks"]}
        for k, a in asks.items():
            if not {(k, a["first_min"]), (k, a["sure"])} <= certain:
                raise No("the byte that makes a page safe is not read for certain")
        for j in t.below(t.results()):
            if t.nodes[j]["op"] != "load":
                continue
            kind, k, off = t.place(j)
            if kind == "look":
                continue  # not for a guard: `refused`. And `tables` asks whether every turn does it
            if kind != "stream":
                raise No("something that only the first turn reads")
            here = range(off, off + t.nodes[j]["w"] // 8)
            if j in t.guards and not (k in asks and asks[k]["low"] <= off and here[-1] < asks[k]["high"]):
                raise No("the first phase reads bytes that nobody asks about")
            if not all(any((k, i - d * t.streams[k]["stride"]) in real for d in range(t.ahead + 1)) for i in here):
                raise No("the fast loop looks at a byte that the loop may not read")


def check(contract, about, text):
    """(evidence, None, None), or (None, why not, what the solvers said to the claim that failed)"""
    machine.quiet()
    signal.signal(signal.SIGALRM, _late)
    signal.setitimer(signal.ITIMER_REAL, SECONDS)
    try:
        r = regions.RegionContract(contract)
        if not r.usable:
            raise No("the contract is not complete")
        defined(contract)
        with verify.one_builder():
            facts = Check(contract, about, text).run()
        if missing := unknown_callees(text, facts["runs"]):
            raise No(missing)
        r = r.settled()
        problems = [p for p in r.check().problems if p not in r._child_problems()]
        if problems:
            raise No("the contract does not hold: " + "; ".join(problems[:2]))
        return {**facts, "region": r.id, "contract": r.digest}, None, None
    except planner.No as e:
        return None, str(e), getattr(e, "answers", None)
    except TimeoutError:
        return None, f"not decided in {SECONDS} s", None
    except (verify.Unsupported, solver.Reject, KeyError, ValueError, IndexError, RecursionError) as e:
        return None, f"error {e!r}", None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def unknown_callees(text, runs):
    """Why the functions that the plugin has gone through are not those whose instructions were in the proof, or "". `runs`: names from the contract."""
    more = [x["function"] for x in json.loads(text)["callees"] if x["function"] not in runs]
    return f"a turn runs {more[0]}, and the contract does not know that function" if more else ""


def turn(contract, about, text):
    """(evidence, None) or (None, why not). Remembered with every file that has a part in it, the solvers and the meaning of the instructions; a no for the same time only."""
    question = [["walker"], [hashlib.sha256(f.read_bytes()).hexdigest() for f in shared.files()], contract, about, text, shared.settings(), proofs.solvers()]
    return shared.recalled(question, lambda: check(contract, about, text)[:2])


# -- the machine code -------------------------------------------------------------------------------------------------------------------

NAME = r"pare_walker_(?!enter_|page_|done_|fold_|compact_)[0-9A-Za-z]+_\d+"
FOLD = r"pare_walker_fold_\w+"
UNITS = r"pare_(?:dynout|walker)_compact_[124]_[01]_\w+"


def functions(path):
    """{name: body} of the functions without branches, those that are read and not compiled"""
    return dict(re.findall(r"^define [^@\n]*@(pare_walker_(?:enter|page|done)_\w+)\([^\n]*\{\n(.*?)^\}", Path(path).read_text(), re.M | re.S))


def texts(path):
    """{name: the whole definition} of the blocks, for `frozen`"""
    return {m[1]: m[0] for m in re.finditer(rf"^define [^@\n]*@({NAME})\([^\n]*\{{\n.*?^\}}", Path(path).read_text(), re.M | re.S)}


def compiled(path, names=None):
    """{function: machine code} of blocks, folds and units, made in the way of `dynout_proofs`: tables are found from the next instruction"""
    text = Path(path).read_bytes()
    store = machine.OUT / "blocks" / hashlib.sha256(b"walker" + text + b"".join(Path(x.__file__).read_bytes() for x in (dynout_proofs, machine)) + elf_extract.cache_salt()).hexdigest()[:24]
    names = [n for n in re.findall(rf"^define [^@\n]*@({NAME}|{FOLD}|{UNITS})\(", text.decode(), re.M) if names is None or n in names]
    got = {n: bytes.fromhex((store / n).read_text()) for n in names if (store / n).exists()}
    todo = [n for n in names if n not in got]
    for n, code in (dynout_proofs.assembled(text, todo) if todo else {}).items():
        proofs.publish(store / n, code.hex())
        got[n] = code
    return {n: got[n] for n in names}


def numbers_in(op, lanes):
    """How many numbers a block carries on for a fold"""
    return 1 if op in ORDERED else lanes


def places(turn, w):
    """(where the lanes of each fold begin in acc_in and acc_out, the bytes from there on that hold something, the size of it all). A sum that keeps its order is one number there"""
    at, spans = 0, []
    for f in turn.folds:
        size = numbers_in(f["op"], w) * f["width"] // 8
        spans.append((at, at + size))
        at += -(-size // SLOT) * SLOT
    return [lo for lo, _ in spans], tuple(spans), at


def pointers(turn, spec):
    """What the arguments of a block are"""
    some = ["numbers"] + ["acc_in", "acc_out"] * bool(turn.folds) + ["kept_in", "kept_out"] * bool(turn.cursors) + ["vals"] * bool(turn.moved) + ["masks"] * bool(turn.cursors)
    some += [f"stream{k}" for k in range(len(turn.streams)) if k not in turn.cursor_of] + [f"table{k}" for k in range(len(turn.looks))]
    names = spec.get("args", some)
    require(sorted(names) == sorted(some), "a block with other arguments")
    return names


class _Watched(coldexit_proofs._Watched):
    """With what the caller put on the stack. That is as far from rsp as the function's own bytes are, only on the other side of the return address."""

    def fork(self):
        other = super().fork()
        other.__class__ = _Watched
        return other

    def place(self, addr, n=1):
        found = super().place(addr, n)
        if found is not None and found[0].name == "stack" and found[1] >= proofs.STACK + 8 and "arguments" in self.regions:
            return self.regions["arguments"], found[1] - proofs.STACK - 8
        return found


def _without_cursors(turn):
    """Shallow view of `turn` with cursor-driven outputs excluded (cursors are dense and proved via `compact`)."""
    t = copy.copy(turn)
    t.d = dict(turn.d, outs=[o for o in turn.d["outs"] if "cursor" not in o])
    t.streams = [{**s, "writes": False} if k in turn.cursor_of else s for k, s in enumerate(turn.streams)]
    return t


def is_sparse(turn):
    """True when any non-cursor stream has inter-element read/write gaps or needs the FAR turn limit."""
    t = _without_cursors(turn)
    if coldexit_proofs._needs_strided_order(t):
        return True
    for k, s in enumerate(t.streams):
        if k in turn.cursor_of:
            continue
        step = abs(s["stride"])
        if s["reads"]:
            gets = strided_proofs.joined(strided_proofs.fetched(t, k))
            if not gets or len(gets) > 1 or gets[0][1] - gets[0][0] < step:
                return True
    return False


def ran(code, spec, turn):
    """(proof, the memory that it begins with). Whatever does not fit into the six registers of the calling convention lies behind the return address."""
    w, names, sparse = spec["lanes"], pointers(turn, spec), is_sparse(turn)
    regs = len(proofs.ARGS)
    at = {n: z.BitVec(n if i < regs else f"arguments_{8 * (i - regs)}", 64) for i, n in enumerate(names)}
    nothing, _, _ = ((0, 0),), None, None
    areas = [I.Region("numbers", at["numbers"], max(8, 8 * len(spec["numbers"])), word=8)]
    if turn.folds:
        _, full, size = places(turn, w)
        unit = min(f["width"] for f in turn.folds) // 8
        areas += [I.Region("acc_in", at["acc_in"], size, word=unit, reads=full), I.Region("acc_out", at["acc_out"], size, writable=True, reads=nothing, writes=full)]
    if turn.cursors:
        size = 8 * len(turn.masks)
        areas += [I.Region("kept_in", at["kept_in"], size, word=8), I.Region("kept_out", at["kept_out"], size, writable=True, reads=nothing), I.Region("masks", at["masks"], size, writable=True, reads=nothing)]
    if turn.moved:
        spans = tuple((SLOT * i, SLOT * i + w * turn.nodes[o["elements"][0][1]]["w"] // 8) for i, o in enumerate(turn.moved))
        areas.append(I.Region("vals", at["vals"], SLOT * len(turn.moved), writable=True, reads=nothing, writes=spans))
    for i, s in enumerate(turn.streams):
        if i in turn.cursor_of:
            continue
        lo, hi = proofs.extent(s, w)
        if sparse:
            around = ((lo - strided_proofs.AROUND, hi + strided_proofs.AROUND),)
            areas.append(I.Region(f"stream{i}", at[f"stream{i}"], hi - lo, word=1, writable=True, reads=around, writes=around))
        else:
            size = {turn.nodes[j]["w"] // 8 for j, n in enumerate(turn.nodes) if n["op"] == "load" and turn.place(j)[:2] == ("stream", i)} | {abs(s["stride"])}
            areas.append(I.Region(f"stream{i}", at[f"stream{i}"], hi - lo, word=size.pop() if len(size) == 1 else 1, writable=s["writes"],
                                  reads=((lo, hi) if s["reads"] else (0, 0),), writes=((lo, hi) if s["writes"] else (0, 0),)))
    prog = I.Program(code)
    coldexit_proofs.harmless(prog)
    proof = I.Bounded(prog, spec["name"], {r: at[n] for r, n in zip(proofs.ARGS, names)}, areas)
    rsp, some = proof.entry[X.RSP], proof.start.env.regions
    some["stack"] = I.Region("stack", rsp - bv(proofs.STACK), proofs.STACK, writable=True, align=8, unset=lambda d: True)
    if len(names) > regs:
        some["arguments"] = I.Region("arguments", rsp + bv(8), 8 * (len(names) - regs), word=8)
    env = _Watched(proof, list(some.values()))
    env.tables = tuple((at[f"table{k}"], z.Function(f"table{k}_holds", z.BitVecSort(64), z.BitVecSort(8))) for k in range(len(turn.looks)))
    proof.start.env = env
    return proof, env


def block_queries(turn, spec, code):
    w, streams, sparse = spec["lanes"], turn.streams, is_sparse(turn)
    require(walker_turn.refused(turn) is None, "a turn that no block may do")
    require(w in walker_turn.lanes_of(turn), "a block with this many turns")
    asks = {k: (low, high) for k, low, high in spec["asks"]}
    require(asks == {a["stream"]: (a["low"], a["high"] + (w - 1) * streams[a["stream"]]["stride"]) for a in turn.d["asks"]} and len(asks) == len(spec["asks"]), "the block asks about other bytes than the turn")
    proof, start = ran(code, spec, turn)
    value = coldexit_proofs.Values(turn, spec, start)
    lanes, (offs, full, _) = range(w), places(turn, w)
    one = lambda lane, node: value(lane, node) == bv(1, 1)  # noqa: E731
    stops = [(lane, i, value(lane, g["node"]) == bv(0 if g["is"] else 1, 1), value.sane(lane, g["node"])) for lane in lanes for i, g in enumerate(turn.d["stop"])]
    outs = [(f"stream{o['stream']}", off + lane * streams[o["stream"]]["stride"], turn.nodes[n]["w"] // 8, lane, n) for o in turn.d["outs"] if "cursor" not in o for off, n in o["elements"] for lane in lanes]
    promised = {(area, at + i) for area, at, size, *_ in outs for i in range(size)}
    promised |= {("acc_out", i) for lo, hi in full for i in range(lo, hi)} | {(k, i) for k in ("kept_out", "masks") for i in range(8 * len(turn.masks))}
    promised |= {("vals", SLOT * i + j) for i, o in enumerate(turn.moved) for j in range(w * turn.nodes[o["elements"][0][1]]["w"] // 8)}
    given = lambda area, at, size: start.initial(area, at, size)  # noqa: E731
    before = {(i, lane): given("acc_in", offs[i] + lane * f["width"] // 8, f["width"] // 8) for i, f in enumerate(turn.folds) for lane in range(numbers_in(f["op"], w))}
    done = 0
    for st in proof.paths():
        env, rax = st.env, z.simplify(extract(31, 0, st.gpr[X.RAX]))
        went, gone = rax == bv(0, 32), rax != bv(0, 32)
        always, never = z.is_bv_value(rax) and not rax.as_long(), z.is_bv_value(rax) and bool(rax.as_long())
        for lane, i, fires, sane in stops:
            proof.claim(f"early {lane} {i}", st, z.Implies(conj(fires, *sane), gone))
        proof.claim("early none", st, z.Implies(conj(*(c for *_, sane in stops for c in sane), *(z.Not(fires) for _, _, fires, _ in stops)), went))
        written = {at for at in env.written if at[0] != "stack"}
        handed = {at for at in written if at[0] in ("acc_out", "kept_out")}
        if written - handed:
            proof.claim("rollback stores", st, went)
        if not always:
            for (i, lane), x in before.items():
                proof.claim(f"rollback fold {i} lane {lane}", st, z.Implies(gone, env.read("acc_out", offs[i] + lane * x.size() // 8, x.size() // 8) == x))
            for c in range(len(turn.masks)):
                proof.claim(f"rollback cursor {c}", st, z.Implies(gone, env.read("kept_out", 8 * c, 8) == given("kept_in", 8 * c, 8)))
        for k, far, n in env.looked:
            own, size = [value.far(lane, k) for lane in lanes], turn.looks[k]["bytes"]
            proof.claim("seen lookup before the guards", st, went)
            if not any(n <= size and z.is_true(z.simplify(far == x)) for x in own):
                proof.claim("seen lookup of no turn", st, disj(*[conj(z.ULT(far - x, bv(size)), z.ULE(far - x + bv(n), bv(size))) for x in own]))
        if any(not (k in asks and asks[k][0] <= at and at + n <= asks[k][1]) for k, at, n in env.reads):
            proof.claim("seen load before the guards", st, went)
        if never:
            continue
        done += 1
        if sparse:
            other_written = {at for at in written if not at[0].startswith("stream")}
            other_promised = {at for at in promised if not at[0].startswith("stream")}
            require(other_written == other_promised, f"the block writes other bytes than its turns: {sorted(other_written ^ other_promised)[:4]}")
            coldexit_proofs.sparse_stream_claims(proof, st, turn, w, env, went, skip_streams=set(turn.cursor_of))
        else:
            require(written == promised, f"the block writes other bytes than its turns: {sorted(written ^ promised)[:4]}")
        for area, at, size, lane, n in outs:
            (got,) = proofs.narrow([env.read(area, at, size)])
            proof.claim(f"seen {area} byte {at}", st, z.Implies(conj(went, *value.sane(lane, n)), got == value(lane, n)))
        for i, f in enumerate(turn.folds):
            size, op = f["width"] // 8, f["op"]
            if op in ORDERED:  # one question about all lanes, with a symbol for each bit of the mask: that is every one of the 2^W masks
                masks = None if f["mask"] is None else [one(lane, f["mask"]) for lane in lanes]
                sane = [s for lane in lanes for s in value.sane(lane, f["node"])] if masks is None else \
                    [s for lane in lanes for s in value.sane(lane, f["mask"])] + [z.Implies(masks[lane], s) for lane in lanes for s in value.sane(lane, f["node"])]
                (got,) = proofs.narrow([env.read("acc_out", offs[i], size)])
                proof.claim(f"fold {i} in order", st, z.Implies(conj(went, *sane), got == reduce_proofs.in_order(op, f["width"], before[i, 0], [value(lane, f["node"]) for lane in lanes], masks)))
                continue
            got = proofs.narrow([env.read("acc_out", offs[i] + lane * size, size) for lane in lanes])
            for lane, x in zip(lanes, got):
                number, sane = value(lane, f["node"]), value.sane(lane, f["node"])
                if f["mask"] is not None:
                    number, sane = z.If(one(lane, f["mask"]), number, bv(neutral(op, f["width"]), f["width"])), sane + value.sane(lane, f["mask"])
                want = joined(op, f["width"], before[i, lane], number)
                if op in ("add", "xor") and (rest := reduce_proofs.without(x, before[i, lane], z.Z3_OP_BADD if op == "add" else z.Z3_OP_BXOR)) is not None:
                    x, want = rest, number
                proof.claim(f"fold {i} lane {lane}", st, z.Implies(conj(went, *sane), x == want))
        for c, mask in enumerate(turn.masks):
            clean = [went, *(s for lane in lanes for s in value.sane(lane, mask))]
            word, count = env.read("masks", 8 * c, 8), env.read("kept_out", 8 * c, 8)
            for lane in lanes:
                proof.claim(f"done cursor {c} turn {lane}", st, z.Implies(conj(*clean), extract(lane, lane, word) == value(lane, mask)))
            proof.claim(f"done cursor {c} no other turn", st, z.Implies(went, extract(63, w, word) == bv(0, 64 - w)))
            total = functools.reduce(lambda a, b: a + b, (z.ZeroExt(63, extract(lane, lane, word)) for lane in lanes))
            proof.claim(f"done cursor {c}", st, z.Implies(went, count == given("kept_in", 8 * c, 8) + total))
        for i, o in enumerate(turn.moved):
            ((_, n),), mask = o["elements"], turn.cursors[o["cursor"]]["mask"]
            size = turn.nodes[n]["w"] // 8
            for lane, x in zip(lanes, proofs.narrow([env.read("vals", SLOT * i + size * lane, size) for lane in lanes])):
                proof.claim(f"seen kept {i} turn {lane}", st, z.Implies(conj(went, one(lane, mask), *value.sane(lane, n), *value.sane(lane, mask)), x == value(lane, n)))
    require(done, "a block that never does anything")
    if sparse:
        sums = strided_proofs.Sums()
        out = [(name, coldexit_proofs.lanewise(sums.goal(q))) for name, q in proof.queries()]
        return out + [(f"sums {i}", bad) for i, bad in enumerate(sums.asked.values())]
    return [(name, coldexit_proofs.lanewise(q)) for name, q in proof.queries()]


def block(text, spec, code):
    """The lemmas about floating point are for a turn that nobody can look into: see `Turn.carried`"""
    about, t = {"code": hashlib.sha256(code).hexdigest(), "lanes": spec["lanes"]}, Turn(text)
    whole = t.carried().d
    # A sum over real numbers is an operation on them as well, though no node: what comes out of it is never looked at, and LLVM leaves open which NaN it is.
    whole = json.dumps(dict(whole, nodes=whole["nodes"] + [{"op": "fadd", "w": f["width"], "a": [f["node"], f["node"]], "c": []} for f in t.folds if f["op"] == REASSOC]), sort_keys=True)
    return coldexit_proofs._remembered(f"block {spec['name']}", ["walker", text, spec, about["code"]], lambda: proofs.conclude_block(whole, spec, code, about, lambda _, spec, code: block_queries(t, spec, code)), HERE)


def leaves(x):
    """What goes into a sum of floating-point numbers, each as often as it does"""
    return [y for c in x.children() for y in leaves(c)] if z.is_app(x) and x.decl().name().startswith("ieee_fadd_") else [x]


def fold_queries(sums, lanes, name, code):
    """As `reduce_proofs.fold_queries`, with more than one register for a reduction. `sums`: [(operation, width)]"""
    if strange := reduce_isa.unknown(code):
        raise solver.Reject(f"instructions without a rule: {', '.join(strange)}")
    require(lanes in coldexit_proofs.LANES and 1 <= len(sums) <= walker_turn.MOST_FOLDS, "a fold of another kind")
    at, spans = 0, []
    for op, w in sums:
        size = numbers_in(op, lanes) * w // 8
        spans.append((at, at + size))
        at += -(-size // SLOT) * SLOT
    area = z.BitVecs("acc_in init_in scalar_out", 64)
    numbers, unit = tuple((8 * i, 8 * i + w // 8) for i, (_, w) in enumerate(sums)), min(w for _, w in sums) // 8
    areas = [I.Region("acc_in", area[0], at, word=unit, reads=tuple(spans)), I.Region("init_in", area[1], 8 * len(sums), word=unit, reads=numbers),
             I.Region("scalar_out", area[2], 8 * len(sums), writable=True, reads=((0, 0),), writes=numbers)]
    out = []
    with Z3.being(any(op == REASSOC for op, _ in sums)):
        proof = I.Bounded(I.Program(code), name, dict(zip(proofs.ARGS, area)), areas)
        proof.start.env.regions["stack"] = I.Region("stack", proof.entry[X.RSP] - bv(proofs.STACK), proofs.STACK, writable=True, align=8, unset=lambda d: True)
        (st,) = proof.paths()
        env = st.env
        require({x for x in env.written if x[0] != "stack"} == {("scalar_out", k) for lo, hi in numbers for k in range(lo, hi)}, "the fold writes other bytes than its results")
        for i, ((op, w), (lo, _)) in enumerate(zip(sums, spans)):
            size = w // 8
            given, first = [env.initial("acc_in", lo + lane * size, size) for lane in range(numbers_in(op, lanes))], env.initial("init_in", 8 * i, size)
            (got,) = proofs.narrow([env.read("scalar_out", 8 * i, size)])
            if op in ORDERED:  # it began with the number of the program, and there is nothing to add up
                proof.claim(f"fold {i} as it is", st, got == given[0])
                continue
            if op == REASSOC:  # in which order is for the program to say, and it says that any will do. But each number has to be in there, and only once
                some = [x for x in leaves(got) if not (z.is_bv_value(x) and x.as_long() == neutral(op, w))]
                key = lambda x: x.sexpr()  # noqa: E731
                same = sorted(map(key, some)) == sorted(map(key, [*given, first]))
                proof.claim(f"fold {i} every lane once", st, z.BoolVal(same))
                continue
            run = reduce_proofs.known(op, w)
            proof.claim(f"fold {i}", st, got == functools.reduce(run, reduce_proofs.paired(op, w, given), first))
        out = list(proof.queries())
    for op, w in sorted({tuple(x) for x in sums if x[0] not in ORDERED}):
        out += laws(op, w)
    return out


def fold(sums, lanes, name, code):
    about = {"code": hashlib.sha256(code).hexdigest(), "lanes": lanes}
    return coldexit_proofs._remembered(f"fold {name}", ["walker", sums, lanes, about["code"]], lambda: solver.conclude(name, lambda: fold_queries([tuple(x) for x in sums], lanes, name, code), about, budget_ms=proofs.BUDGET_MS), HERE)


def compact_queries(name, code, masks=tuple(range(256))):
    require(re.fullmatch(UNITS, name) is not None, "a unit of another kind: it may write only what is kept")
    size, half = unit_of(name)
    require(dynout_proofs.table(size) in code, "the table is not in the machine code")
    return [(f"compact {what}", q) for what, q in dynout_proofs.unit_queries(size, half, code, False, masks)]


def compact(name, code):
    about = {"code": hashlib.sha256(code).hexdigest()}
    return coldexit_proofs._remembered(f"compact {name}", ["walker", about["code"]], lambda: solver.conclude(name, lambda: compact_queries(name, code), about, budget_ms=proofs.BUDGET_MS), HERE)


def unit_of(name):
    """(bytes of an element, which eight of the turns)"""
    return tuple(map(int, name.split("_")[3:5]))


def units_of(turn, lanes):
    """{(bytes of an element, which eight of the turns)} that somebody has to put next to each other"""
    return {(turn.nodes[o["elements"][0][1]]["w"] // 8, half) for o in turn.moved for half in range(lanes // 8)}


# -- in front of the block, and behind the loop --------------------------------------------------------------------------------------------

_SHIFT = re.compile(r"= shl (?:nuw |nsw )*i(\d+) ([^,\n]+), (\d+)$", re.M)


def unshifted(body):
    """`x << 1` as `x * 2`: the same number, in the form that the formulas of a turn have. With one form on each side of a question about elements of 2 or 4 bytes nothing cancels out, and
    neither solver finishes."""
    return _SHIFT.sub(lambda m: f"= mul i{m[1]} {m[2]}, {1 << int(m[3])}" if int(m[3]) < int(m[1]) else m[0], body)


conditions = proofs.Count.pieces  # what a question asks for together, one by one


def about(q, turn, known, areas, *more):
    """The question without all that is said of other areas. Fewer conditions can only make it harder to prove. Bitwuzla does not finish with all of them where a loop has three areas."""
    names = set().union(*(proofs.variables(known.at(a["root"], None)) for a in areas), *(proofs.variables(known.at(n, None)) for n in more))
    return conj(*[g for g in conditions(q) if all(v in names or v in ("o", "p", "i", "r", "gap") or v.startswith("reach") for v in proofs.variables(g))])


def beside_queries(turn, bound):
    """As `coldexit_proofs.beside_queries`: a table [root, root + end * scale + bytes) and an area that the loop writes, where LLVM does not know that they are apart. There the code leaves no
    turns alone, and with a count of that kind `reach` would stand for nothing here. That the count is at most `most(turn)` is the first of the questions about the entrance."""
    limit = strided_proofs.most(turn)
    steps = sorted({abs(s["stride"]) for s in turn.streams})
    swaps = [((bound.value - bv(1)) * bv(d), z.BitVec(f"reach{d}", 64)) for d in steps]  # no multiplication is left in the question
    limits = [z.ULE(new, bv(limit * d)) for d, (_, new) in zip(steps, swaps)]
    near = [g for g in (z.substitute(g, *swaps) for g in bound.given) if "turns" not in proofs.variables(g)]
    known, areas = proofs.Outside(turn, bound.numbers), turn.streams + turn.blocks + turn.d["scratch"]
    for k, a, ask in turn.d["beside"]:
        if not ask:
            continue
        x, area = turn.looks[k], areas[a]
        table, end, root = (known.at(n, None) for n in (x["root"], x["bound"], area["root"]))
        end = z.ZeroExt(64 - end.size(), end) if end.size() < 64 else end
        reach = z.BitVec(f"reach{abs(area['stride'])}", 64) if "stride" in area else bv(0)
        down = bv(0) if area.get("stride", 1) > 0 else reach
        for name, q in coldexit_proofs.besides(f"{k} {a}", x, table, end, root + bv(area["lo"]) - down, bv(area["hi"] - area["lo"]) + reach, [*near, *limits]):
            yield name, about(q, turn, known, [area], x["root"], x["bound"])


def entrance_queries(turn, spec, body, lanes):
    """The last turn is the loop's own, and as many more as a block looks ahead. `need` is what the turn asks for, `left` what the code does; if that is less there is a turn t in
    which a guard may fire, and both solvers find it."""
    require(all(0 < abs(s["stride"]) <= strided_proofs.LONGEST_STEP for s in turn.streams), "steps that are too long")
    need, d, head = turn.ahead + 1, dict(turn.d, stop=[], lookahead=turn.ahead + 1), spec["enter"]
    body = unshifted(body)
    require(set(head["numbers"]) <= set(range(len(turn.nodes))), "conditions of another kind")
    known = proofs.Outside(turn, head["numbers"])

    def number(at):
        x = known.atoms[head["numbers"][at // 8]]
        return z.ZeroExt(64 - x.size(), x) if x.size() < 64 else x
    value, quotients, minima = proofs.read_ir(body, number)
    left = proofs.Count.left_alone(value)
    require(left <= 8, "an entrance that leaves many turns alone")
    areas = turn.streams + turn.blocks + turn.d["scratch"]
    limit = strided_proofs.most(turn)
    use_strided = is_sparse(turn) or any(s["stride"] < 0 for s in turn.streams)
    mod = strided_proofs._far if limit == strided_proofs.FAR else proofs
    for name, q in mod.entrance_queries(turns.Turn(d), head, body, True, left):
        if use_strided and name.startswith(("inside ", "inside:")):
            continue
        what, *which = name.split()
        yield name, about(q, turn, known, [areas[int(k)] for k in which]) if what == "apart" else q
    if use_strided:
        t, count, x, o, now, rest = z.BitVecs("t count x o now rest", 64)
        yield "inside: turns", conj(z.UGE(count, bv(1)), z.ULE(count, bv(limit)), z.ULT(t, count), z.Not(conj(z.ULT(t, bv(limit)), z.ULT(count - bv(1), bv(limit)), z.ULT(count - bv(1) - t, bv(limit)))))
        for k, a in enumerate(turn.streams):
            step, far, last = a["stride"], abs(a["stride"]), now + rest
            yield f"inside {k}: share", (count - bv(1)) * bv(far) != t * bv(far) + (count - bv(1) - t) * bv(far)
            yield f"inside {k}: no wrap", conj(z.ULT(x, bv(limit)), z.Not(conj(z.ULT(x * bv(far), bv(1 << 63)), z.ULE(x * bv(far), bv(limit * far)))))
            if step < 0:
                yield f"inside {k}: sign", t * bv(step) != -(t * bv(far))
            moved, up, down = (now, last, bv(0)) if step > 0 else (-now, bv(0), last)
            yield f"inside {k}", conj(z.ULT(now, bv(1 << 63)), z.ULT(rest, bv(1 << 63)), z.ULE(last, bv(limit * far)), o >= bv(a["lo"]), o < bv(a["hi"]),
                                      z.Not(conj(o + moved >= bv(a["lo"]) - down, o + moved < bv(a["hi"]) + up)))
    bound = proofs.Count(value, quotients, minima, z.BitVec("t", 64), left, need)
    bound.numbers = head["numbers"]
    yield from beside_queries(turn, bound)
    yield "a whole block", conj(*bound.sure, z.ULT(bound.value, bv(lanes)))


def entrance(text, spec, body, lanes):
    return coldexit_proofs._remembered(f"entrance {spec['name']}", ["walker", text, spec["enter"], body, lanes], lambda: solver.conclude(spec["name"], lambda: [(f"entrance {n}", q) for n, q in entrance_queries(Turn(text), spec, body, lanes)], {}, budget_ms=proofs.BUDGET_MS), HERE)


def page_queries(turn, spec, body):
    """`body`: by how many turns a block goes back, of the turns that are done and of the address of byte 0 of each stream in the next turn. The bytes first_min and sure of a turn are read by the
    loop for certain (`Check.readable`), so their pages are there. If the numbers of a turn may not be counted twice a block never goes back."""
    head, w, asks = spec["page"], spec["lanes"], turn.d["asks"]
    require(head is not None and asks, "nobody asks about a page")
    names = head["numbers"]
    given = {n: z.BitVec("done" if n < 0 else f"start{n}", 64) for n in names}
    back, _, minima = proofs.read_ir(body, lambda at: given[names[at // 8]])
    require(not minima and set(names) <= {-1, *(a["stream"] for a in asks)} and {a["stream"] for a in asks} <= set(names) and len(set(names)) == len(names), "a page of another kind")
    stays = z.ULT(back, bv(w))
    if turn.d["rewind"] == "none":
        yield "page no way back", conj(stays, back != bv(0))
    else:
        yield "page turns that are not there", conj(stays, z.UGT(back, given[-1])) if -1 in given else conj(stays, back != bv(0))
    x, page = z.BitVec("x", 64), lambda a: z.LShR(a, bv(12))
    for a, (k, low, high) in zip(asks, spec["asks"], strict=True):
        step = turn.streams[k]["stride"]
        require(k == a["stream"] and low == a["low"] and 0 < step and high == a["high"] + (w - 1) * step, "a block of this size and place")
        start = given[k] - back * bv(step)
        yield f"page stream {k}", conj(stays, x >= bv(low), x < bv(high), page(start + x) != page(start + bv(a["first_min"])), page(start + x) != page(start + bv(a["sure"])))


def page(text, spec, body):
    return coldexit_proofs._remembered(f"page {spec['page']['name']}", ["walker", text, spec, body], lambda: solver.conclude("page", lambda: list(page_queries(Turn(text), spec, body)), {}, budget_ms=proofs.BUDGET_MS), HERE)


def done_queries(turn, spec, bodies):
    """What each phi is when the loop goes on, after K turns of the fast loop: the slots by their formula, the cursors by how many turns have moved them. The same for all that goes back into
    memory. The folds are for `fold`."""
    rows = {(what, x[what]): x for x in spec["done"] for what in ("phi", "cell") if what in x}
    wanted = {("phi", x["phi"]) for x in turn.slots + turn.cursors if "phi" in x} | {("cell", i) for i in range(len(turn.d["kept"]))}
    require(len(rows) == len(spec["done"]) and set(rows) == wanted, "nobody says what the loop goes on with")
    k = z.BitVec("turns", 64)
    known = proofs.Outside(turn, [i for i, n in enumerate(turn.nodes) if n["op"] in ("sym", "init")])
    first, kept = [z.BitVec(f"first{c}", 64) for c in range(len(turn.cursors))], [z.BitVec(f"kept{m}", 64) for m in range(len(turn.masks))]
    known.atoms.update({i: kept[int(n["c"][0])] for i, n in enumerate(turn.nodes) if n["op"] == "kept"})

    def got(row):
        def number(at):
            n = row["numbers"][at // 8]
            if isinstance(n, dict):
                ((what, c),) = n.items()
                require(0 <= c, "a number of another kind")
                return {"first": first, "kept": kept}[what][c]
            x = k if n == -1 else known.atoms[n]
            return z.ZeroExt(64 - x.size(), x) if x.size() < 64 else x
        value, quotients, minima = proofs.read_ir(bodies[row["name"]], number)
        require(not quotients and not minima, "a value of another kind")
        return value
    for i, s in enumerate(turn.slots):
        name = f"phi {s['phi']}" if "phi" in s else f"slot {i} in memory"
        if "phi" in s:
            want = known.at(s["form"], k)
            yield f"done {name}", extract(want.size() - 1, 0, got(rows["phi", s["phi"]])) != want
        yield f"done {name} next turn", known.at(s["now"], k) != known.at(s["form"], k + bv(1))
    for c, x in enumerate(turn.cursors):
        m, name = turn.mask_of[c], f"phi {x['phi']}" if "phi" in x else f"cursor {c} in memory"
        if "phi" in x:
            yield f"done {name}", got(rows["phi", x["phi"]]) != first[c] + bv(x["unit"]) * kept[m]
        more = z.BitVec("more", 64)
        yield f"done {name} no further than the turns", conj(z.ULE(kept[m], k), z.ULT(k, bv(strided_proofs.most(turn))), z.ULE(more, bv(1)), z.Not(z.ULE(kept[m] + more, k + bv(1))))
    for i, x in enumerate(turn.d["kept"]):  # the last one of K turns was turn K - 1. What a cursor leaves behind depends on how far it has moved, and on no turn
        want = known.at(x["now"], None if "cursor" in x else k - bv(1))
        yield f"done cell {i}", extract(want.size() - 1, 0, got(rows["cell", i])) != want


def done(text, spec, bodies):
    return coldexit_proofs._remembered(f"done {spec['name']}", ["walker", text, spec["done"], bodies], lambda: solver.conclude("done", lambda: list(done_queries(Turn(text), spec, bodies)), {}, budget_ms=proofs.BUDGET_MS), HERE)


def order_queries(turn):
    """A block does the loads of all its turns before any store, and so does a turn: none may read what an earlier turn wrote. What is written at a cursor is read by nobody (`walker_turn`), and
    `compact` says in which order it lies there."""
    require(all(0 < abs(s["stride"]) <= strided_proofs.LONGEST_STEP for s in turn.streams), "steps that are too long")
    t = _without_cursors(turn)  # it knows tables, and nothing that the loop writes lies in one: "beside"
    asked = strided_proofs.order_queries(t) if coldexit_proofs._needs_strided_order(t) else proofs.order_queries(t)
    return [(f"seen {name}", q) for name, q in asked]


def order(text):
    """None if there is nothing to ask"""
    if all("cursor" in o for o in Turn(text).d["outs"]):
        return None
    return coldexit_proofs._remembered("order walker", text, lambda: solver.conclude("order", lambda: order_queries(Turn(text))), HERE)


# -- the text of a block --------------------------------------------------------------------------------------------------------------------

_DEF = re.compile(r"\s*(%[\w.]+) = (.*)")
_LOAD = re.compile(r"(?:tail |musttail |notail )?(?:load |call [^@]*\basm\b|call [^@]*@llvm\.(?:masked|vp)\.(?:load|gather|expandload))")
_LANES = re.compile(r"(?:insertelement|shufflevector) ")
_ELEMENT = re.compile(r"load (?:volatile |atomic )*(?:<\d+ x )?(i|float|double|half|bfloat|ptr)(\d*)")


def unfrozen(text, turn=None, args=()):
    """[a line of this block that loads something of the program and does not hand it to a `freeze`, and to nobody else]. Single lanes may be put together first: poison in one of them does not
    touch the others. For the same reason, with `turn`, no element is loaded that is wider than those of the turn. `args` says what the pointers are: numbers, acc_in and kept_in are not memory
    of the program."""
    head, *lines = text.splitlines()
    names = re.findall(r"%[\w.]+", head[head.index("("):])
    own = {n for n, what in zip(names, args) if what in ("numbers", "acc_in", "kept_in")}
    made, uses = {}, {}
    for line in lines:
        m = _DEF.match(line)
        if m:
            made[m[1]] = m[2]
        for n in set(re.findall(r"%[\w.]+", m[2] if m else line)):
            uses.setdefault(n, []).append((m[1] if m else None, m[2] if m else line.strip()))

    def roots(n, seen=()):
        """The arguments that this pointer comes from, None among them if nobody knows"""
        if n in names:
            return {n}
        if n in seen or not made.get(n, "").startswith(("getelementptr", "bitcast", "freeze", "select", "phi")):
            return {None}
        some = [x for x in re.findall(r"ptr(?: [a-z]+)* (%[\w.]+)|\[ (%[\w.]+),", made[n])]
        return set().union(*(roots(a or b, (*seen, n)) for a, b in some)) if some else {None}

    def feeds(n):
        return all(rhs.startswith("freeze ") or by is not None and _LANES.match(rhs) and feeds(by) for by, rhs in uses.get(n, ()))
    widest = max((n["w"] for n in turn.nodes if n["op"] == "load"), default=0) if turn is not None else None
    bad = []
    for n, rhs in made.items():
        if not _LOAD.match(rhs):
            continue
        at = {x for p in re.findall(r"ptr(?: [a-z]+(?:\(\d+\)| \d+)?)* (%[\w.]+)", rhs) for x in roots(p)}
        if at and at <= own:
            continue
        m = _ELEMENT.match(rhs)
        size = {"float": 32, "double": 64, "half": 16, "bfloat": 16, "ptr": 64}.get(m[1]) or int(m[2]) if m else 0
        if not feeds(n) or widest is not None and size > widest:
            bad.append(f"{n} = {rhs}")
    return bad


def frozen(text, spec, body):
    """The one obligation without a solver, in the words of the others"""
    turn = Turn(text)
    bad = unfrozen(body, turn, pointers(turn, spec))
    return {"name": f"frozen {spec['name']}", "proved": not bad, "queries": 0, "seconds": 0, "why": f"a load that is not frozen: {bad[0]}"[:200] if bad else ""}
