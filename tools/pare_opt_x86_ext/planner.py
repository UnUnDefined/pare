#!/usr/bin/env python3
"""Which loops get a fast loop in front, and the proof for each: contracts of layer 1 and a vector survey -> evis_plan.json.

    python3 -B tools/pare_opt_x86_ext/planner.py <contracts> <survey>/vec <plan>

Both come from one compiler run, so they speak about the same instructions. The plugin says what a turn of a loop does. That is a
claim by the program that wants to rewrite the loop, and nothing in it is believed: `Check` executes a turn of the contract on the
plugin's own symbols and asks both solvers whether every store, every carried value and every way out agree. What the contract
says about itself is checked first, as always (`RegionContract.settled`). `proofs.py` does the rest: the machine code of the block,
the conditions in front, the order of the turns, pages.

No profile is used. A loop is lowered if it is proved and if the block needs clearly fewer instructions per turn than the turn has
steps; see `width`. A loop that only moves or fills has to be long-winded as well: such loops mostly run a few times; see `idle`. The kernel for copies within one buffer has to be asked for with --copies: it is proved, and fast for long
copies, but the test and the call in front made the one decompressor of the corpus where it matters 11 percent slower.
"""
import argparse
import collections
import contextlib
import functools
import hashlib
import json
import multiprocessing
import os
import signal
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from evis_contract import blackboard  # noqa: E402
from pare_alive2 import noundef_gate  # noqa: E402
from pare_contract import region as regions, schema, verify  # noqa: E402
from pare_opt_x86_ext import kernels, machine, proofs, turns  # noqa: E402
from pare_x86_core import solver  # noqa: E402

SECONDS = 60  # for the contract of one loop. A proof has `proofs.PROOF_SECONDS`
GRACE = 30  # seconds more until a process of `each` that does not end its proof is ended from outside


class No(Exception):
    """This loop is not lowered, and why."""


# -- one turn of the contract -------------------------------------------------------------------------------------------

class Loop(verify.Region):
    """A contract over the plugin's symbols. An operation on floating-point numbers is the same unknown function on both sides."""

    def __init__(self, contract, b, on):
        super().__init__(contract, b)
        self.on, self._floats = on, {}

    def floats(self, i):
        if i not in self._floats:
            seen, stack = set(), [i]
            while stack:
                j = stack.pop()
                if j not in seen:
                    seen.add(j)
                    stack.extend(self.nodes[j].get("a", ()))
            self._floats[i] = sorted(j for j in seen if self.nodes[j]["op"] in schema.IEEE)
        return self._floats[i]

    def value(self, i, memo, frame=None):
        for j in self.floats(i):  # what they are made of comes first
            if j not in memo:
                n = self.nodes[j]
                memo[j] = self.real(n, [super(Loop, self).value(k, memo, frame) for k in n["a"]])
        return super().value(i, memo, frame)

    def real(self, n, a):
        """What the plugin makes of the same instruction. Its flags are promises; without them the result is one of those allowed."""
        on, b, op, w = self.on, self.b, n["op"], n["w"]
        top = 1 << w - 1
        if op == "fneg":
            return b.xor(a[0], b.const(w, top))
        if op == "fabs":
            return b.and_(a[0], b.const(w, top - 1))
        if op == "copysign":
            return b.or_(b.and_(a[0], b.const(w, top - 1)), b.and_(a[1], b.const(w, top)))
        if op == "fcmp":
            return turns.compare(on, turns.FCMP[turns.FCMP_NAMES[n["pred"]]], *a)
        if op in ("sitofp", "uitofp") and a[0].w < 32 + (op == "sitofp"):
            return on.ieee("sitofp", w, [b.zext(a[0], 32) if op == "uitofp" else b.sext(a[0], 32) if a[0].w < 32 else a[0]])
        return on.ieee({"sqrt": "fsqrt", "fmuladd": "fma"}.get(op, op), w, a)


class Said:
    """The formulas of the plugin as terms. K is the turn; a byte of a stream has a name that depends on where it lies as seen from
    turn K, and one more for what turn 0 finds there."""

    def __init__(self, about, b, loose=False):
        self.b, self.t = b, turns.Turn({k: v for k, v in about.items() if k != "live"})
        self.on = turns.OnTerms(b, loose)
        self.k, self.memos, self.entries, self.same = b.sym("K", 64), {}, {}, None

    def symbol(self, of, w):
        if "arg" in of:
            return self.b.sym(f"arg{of['arg']}", w)
        if of.get("global"):
            return self.b.sym("global:" + of["global"], w)
        return self.b.sym("outside:" + json.dumps(of, sort_keys=True), w)

    def byte(self, k, off):
        return self.b.sym(f"S{k}[{off}]", 8)

    def at(self, node, shift=0):
        """A node at turn K + shift, or at turn 0 if `shift` is None."""
        b, t = self.b, self.t

        def leaf(j, n):
            if n["op"] == "sym":
                return self.symbol(n["of"], n["w"])
            if n["op"] == "init":
                return b.sym(f"init{j}", n["w"])
            if n["op"] == "start":
                raise No("a carried value without a formula")
            if n["op"] == "turn":
                return b.const(n["w"], 0) if shift is None else b.ext(b.add(self.k, b.const(64, shift)), 0, n["w"])
            if n["op"] != "load":
                return None
            kind, k, at = t.place(j)
            if kind == "table":
                return self.entry(k, self.at(at, shift))
            if kind == "first" or shift is None:
                return b.concat(*(b.sym(f"S{k}@0[{at + i}]", 8) for i in reversed(range(n["w"] // 8))))
            return b.concat(*(self.byte(k, at + shift * t.streams[k]["stride"] + i) for i in reversed(range(n["w"] // 8))))
        return t.value(self.on, node, leaf, self.memos.setdefault(shift, {}))

    def entry(self, k, index):
        """The entry of a table. Two ways to compute an index that are proved to be the same are the same entry."""
        mine = self.entries.setdefault(k, [])
        if self.same is not None and not any(x is index for x in mine):
            index = next((x for x in mine if x.w == index.w and self.same(self.b.eq(x, index))), index)
        if not any(x is index for x in mine):
            mine.append(index)
        return self.b.sym(f"T{k}[{index.id}]", 8)

    def fact(self, g, shift=0):
        return proofs.fact(self.t, self.on, lambda node, time: self.at(node, shift if time else None), g, True if g["kind"] == "fact" else self.k)


class Areas(verify.Memory):
    """Memory as the plugin sorts it: streams, tables, bytes that do not move. An access that fits nowhere ends the check. That
    different areas share no byte is asked when the program runs, or known to LLVM."""

    def __init__(self, check):
        super().__init__(check.b, "M")
        self.c, self.said, self.t = check, check.said, check.said.t
        self.cells, self.wrote, self.did, self.count = {}, {}, [], 0
        self.when, self.half = {}, set()  # byte -> for which data a turn writes it, None: for all; and those that hold nothing for other data
        self.fixed = self.t.blocks + self.t.d["scratch"]

    def again(self):
        return self

    def key(self):
        self.count += 1
        return f"memory{self.count}"

    def place(self, addr):
        b, tidy, at = self.b, self.c.tidy, self.said.at
        near = None
        for k, s in enumerate(self.t.streams):
            d = tidy(b.sub(addr, b.add(at(s["root"]), b.scale(self.said.k, s["stride"]))))
            if d.op == "const":
                off = turns.signed(d.val, 64)
                if s["lo"] <= off < s["hi"]:
                    return "stream", k, off
                near = near or ("stream", k, off)
        if near is not None:
            return near
        for k, x in enumerate(self.fixed):
            d = tidy(b.sub(addr, at(x["root"])))
            if d.op == "const":
                return "fixed", k, turns.signed(d.val, 64)
        for k, x in enumerate(self.t.tables):
            d = tidy(b.sub(addr, at(x["root"])))
            if self.said.k.id not in b.symbols(d) and self.c.sure(b.ult(d, b.const(64, x["size"]))):
                return "table", k, d
        raise No("a turn uses memory that the plugin does not mention")

    def glue(self, parts):
        """[(value, which of its bytes)] put together again, whole values as they were stored"""
        b, runs = self.b, []
        for v, i in parts:
            if runs and runs[-1][0] is v and runs[-1][2] == i:
                runs[-1][2] += 1
            else:
                runs.append([v, i, i + 1])
        return b.concat(*(b.ext(v, 8 * lo, 8 * (hi - lo)) for v, lo, hi in reversed(runs)))

    def within(self, x, off, n):
        if not x["lo"] <= off <= off + n <= x["hi"]:
            raise No("a turn uses more bytes than the plugin says")

    def read(self, guard, addr, n):
        b = self.b
        if self.c.decide(guard) is False:
            self.count += 1
            return b.sym(f"skipped{self.count}", 8 * n)
        kind, k, off = self.place(addr)
        if kind == "table":
            if n != 1:
                raise No("a table of larger entries")
            return self.said.entry(k, off)
        out = []
        for i in range(off, off + n):
            if (kind, k, i) in self.half and not self.c.sure(b.or_(b.inv(guard), self.when[kind, k, i])):
                raise No("a turn reads what it has only written for some data")
            if kind == "stream":
                self.within(self.t.streams[k], i, 1)
                out.append(self.wrote.get((k, i), (self.said.byte(k, i), 0)))
            elif (k, i) in self.cells:
                out.append(self.cells[k, i])
            else:
                raise No("a turn reads state that the plugin does not mention")
        if kind == "stream":
            self.did.append((k, off, n, guard))
        return self.glue(out)

    def chosen(self, addr):
        """What decides about an address, or None"""
        seen, todo = set(), [addr]
        while todo:
            x = todo.pop()
            if x.op == "ite":
                return x.args[0]
            if x.id not in seen:
                seen.add(x.id)
                todo.extend(x.args)
        return None

    def write(self, guard, addr, value):
        """One store. LLVM may have made it of two at different addresses, one from each way: then it is taken apart again."""
        b = self.b
        if self.c.decide(guard) is False:
            return self
        addr = self.c.tidy(addr)
        by = self.chosen(addr)
        if by is None:
            return self.put(guard, addr, value)
        for truth, when in ((1, by), (0, b.inv(by))):
            self.write(b.and_(guard, when), b.rebuild(addr, {by.id: b.const(1, truth)}, {}), value)
        return self

    def put(self, guard, addr, value):
        """If data decides whether this happens, the byte is a choice between this and what was there. In the end every byte must have been
        written for all data (`run` asks): a block writes in every turn."""
        b, go = self.b, self.c.decide(guard)
        if go is False:
            return self
        kind, k, off = self.place(addr)
        if kind == "table":
            raise No("a turn writes to a table")
        area = self.t.streams[k] if kind == "stream" else self.fixed[k]
        self.within(area, off, value.w // 8)
        if not area.get("writes", True):
            raise No("a turn writes where the plugin says that it only reads")
        cells, n = self.wrote if kind == "stream" else self.cells, value.w // 8
        new, old = [(value, i) for i in range(n)], [cells.get((k, off + i)) for i in range(n)]
        if go is None and all(x is not None and x[0] is old[0][0] and x[1] == i and x[0].w == value.w for i, x in enumerate(old)):
            both = b.ite(guard, value, old[0][0])
            new = [(both, i) for i in range(n)]
        elif go is None:
            new = [x if y is None else (b.ite(guard, b.ext(value, 8 * i, 8), b.ext(y[0], 8 * y[1], 8)), 0) for i, (x, y) in enumerate(zip(new, old))]
        for i in range(n):
            at = kind, k, off + i
            if go:
                self.when[at] = None
                self.half.discard(at)
            else:
                self.when[at] = guard if at not in self.when else None if self.when[at] is None else b.or_(self.when[at], guard)
                if old[i] is None:
                    self.half.add(at)
            cells[k, off + i] = new[i]
        return self

    def size(self, guard, n):
        """How many bytes a bulk operation moves, or None if it does not happen."""
        go = self.c.decide(guard)
        if go is False:
            return None
        n = self.c.tidy(n)
        if n.op != "const" or n.val > 256:
            raise No("a block of memory whose size is not known")
        return n.val

    def fill(self, guard, addr, value, n):
        for i in range(self.size(guard, n) or 0):
            self.write(guard, self.b.add(addr, self.b.const(64, i)), value)
        return self

    def copy(self, guard, dst, src, n):
        n = self.size(guard, n) or 0
        got = [self.read(guard, self.b.add(src, self.b.const(64, i)), 1) for i in range(n)]
        for i, x in enumerate(got):
            self.write(guard, self.b.add(dst, self.b.const(64, i)), x)
        return self

    def never(self, guard, what):
        if self.c.decide(guard) is not False:
            raise No(what)

    def forget(self, guard, name):
        self.never(guard, "a turn calls something")
        return self

    def compare(self, tag, w, guard, p, q, n, ordered):
        self.never(guard, "a turn compares blocks of memory")
        return self.b.sym("same:" + tag, w), []

    def find(self, guard, p, c, n):
        self.never(guard, "a turn searches memory")
        self.count += 1
        return self.b.sym(f"found{self.count}", 64), [], self.b.const(64, 0)


def numbers_only(contract, about):
    """May operations on numbers be written in the one way of `turns.spelled`? Only if neither the turn nor the contract looks at the bits of a NaN."""
    turn = turns.Turn({k: v for k, v in about.items() if k != "live"})
    if not any(n["op"] in turns.SPELLED for n in turn.nodes) or turns.turn_observes_nan_payload(turn):
        return False
    return not blackboard.build_blackboard(contract).fp.nan_payload_observed


class Check:
    """One turn of the contract is one turn of the plugin. By induction all of them are, as long as the guards hold: `form` is what
    a turn begins with, `now` what it ends with, and form(K + 1) = now(K)."""

    def __init__(self, contract, about, text, numbers=None):
        """`numbers`: may operations on numbers be written in one way? None: `numbers_only` says so"""
        if not turns.same(about, text):
            raise No("the description is not the one that was hashed")
        c = dict(contract)  # tables are memory like any other: what is proved holds for whatever they contain
        c["footprint"] = dict(c["footprint"], ranges=[dict(r, kind="opaque_addr") if r["kind"] == "lut" else r for r in c["footprint"]["ranges"]])
        self.b = b = verify.builder()
        self.stats, self.said = verify.Stats(), Said(about, b, numbers_only(contract, about) if numbers is None else numbers)
        self.loop, t = Loop(c, b, self.said.on), self.said.t
        self.wide, self.known, self.goals = {}, {}, 0  # what a term may be replaced with: narrow counters, and facts
        self.decided = {}
        for x in about["live"]:
            for i, l in enumerate(c["live_ins"]):
                if x["what"].get("at") == l.get("made_at", 0) or "arg" in x["what"] and l["kind"] == "argument" and l["arg"] == x["what"]["arg"]:
                    self.loop.live[i] = self.said.at(x["node"])
        for i, l in enumerate(c["live_ins"]):
            if i not in self.loop.live:
                self.loop.live[i] = b.sym(f"arg{l['arg']}" if l["kind"] == "argument" else f"outside:{json.dumps({'at': l.get('made_at', i)}, sort_keys=True)}", self.loop.nodes[l["node"]]["w"])
        # What holds in turn K. A count that is widened later is the same number in every width: `fact` says so with 128 bits.
        small = b.ult(self.said.k, b.const(64, proofs.MOST))
        once = [self.said.fact(g, None) for g in t.d["once"]] + [self.said.at(n, None) for n in t.d["late"]]
        self.entry = self.loop.entry_hypotheses() + once
        self.counts = self.entry + [small] + [self.said.fact(g) for g in t.d["count"]]
        self.hyps = self.counts + [self.said.fact(g) for g in t.d["stop"]]
        for g in t.d["count"]:
            if g["kind"] != "fact":
                self.widen(g)
        self.entry, self.counts, self.hyps = ([self.tidy(h) for h in x] for x in (self.entry, self.counts, self.hyps))
        self.known = verify._literals(b, self.hyps)[1]
        self.said.same = self.sure
        if not verify.satisfiable(b, self.hyps):
            raise No("the conditions can never hold together")

    def widen(self, g):
        b, t, w = self.b, self.said.t, self.said.t.nodes[g["node"]]["w"]
        x, wide = self.said.at(g["node"]), b.sext if g["kind"] == "signed" else b.zext
        c, parts = t.lin(g["node"])
        base, step = b.const(w, c), 0
        for i, f in parts.items():
            if t.nodes[i]["op"] == "turn":
                step = turns.signed(f, w)
            else:
                base = b.add(base, b.scale(self.said.at(i), f))
        for to in (16, 32, 64):
            if to > w:
                y = b.add(wide(base, to), b.scale(b.ext(self.said.k, 0, to), step))
                if wide(x, to) is not y:
                    if not verify.prove(b, [self.said.fact(g), b.ult(self.said.k, b.const(64, proofs.MOST))], b.eq(wide(x, to), y), self.stats):
                        raise No("a narrow counter")
                    self.wide[wide(x, to).id] = y

    def flipped(self, t):
        """{~x: -1 - x} for every x in `t` that counts with the turns. That is how LLVM writes n - 1 - i."""
        b, out, stack, seen = self.b, {}, [t], set()
        while stack:
            x = stack.pop()
            if x.id in seen or self.said.k.id not in b.symbols(x):
                continue
            seen.add(x.id)
            stack.extend(x.args)
            if x.op == "xor" and len(x.args) == 1 and x.w > 1 and x.val == (1 << x.w) - 1:
                out[x.id] = b.add(b.const(x.w, -1), b.scale(x.args[0], -1))
        return out

    def tidy(self, t):
        for _ in range(3):
            new = self.b.rebuild(t, {**self.flipped(t), **self.known, **self.wide}, {})
            if new is t:
                break
            t = new
        return t

    def sure(self, goal, hyps=None):
        goal = self.tidy(goal) if hyps is None else self.b.rebuild(goal, self.wide, {})
        return goal.op == "const" and bool(goal.val) or goal.op != "const" and verify.prove(self.b, self.hyps if hyps is None else hyps, goal, self.stats)

    def decide(self, guard):
        """True, False, or None if data decides."""
        at = guard.id, tuple(h.id for h in self.hyps)
        if at not in self.decided:
            g = self.tidy(guard)
            self.decided[at] = bool(g.val) if g.op == "const" else True if self.sure(g) else False if self.sure(self.b.inv(g)) else None
        return self.decided[at]

    def certain(self, guard):
        """Whatever the data of this turn is."""
        return verify.prove(self.b, self.counts, self.b.rebuild(guard, self.wide, {}), self.stats)

    def claim(self, goal, why, hyps=None):
        self.goals += 1
        if not self.sure(goal, hyps):
            raise No(why)

    def run(self):
        b, said, t, c = self.b, self.said, self.said.t, self.loop.c
        # What a turn begins with.
        phis = {tuple(p["made_at"]): i for i, p in enumerate(self.loop.phis)}
        slots, header, start = {}, c["metadata"]["header_block"], [None] * len(phis)
        memory = Areas(self)
        for s in t.slots:
            first, form = said.at(s["first"], None), said.at(s["form"])
            told = self.sure(b.eq(first, said.at(s["form"], None)), self.entry)
            if "phi" in s:
                i = phis.get((header, s["phi"]))
                if i is None:
                    raise No("a carried value that the contract does not have")
                init = self.loop.phis[i]["init"]
                undefined = t.nodes[s["first"]].get("of") == {"other": "undef"} and self.loop.nodes[init]["op"] == "undef"
                if told and not undefined:  # a value that is undefined on both sides may be the same on both sides
                    self.claim(b.eq(self.loop.value(init, {}), first), "a carried value begins with something else", self.entry)
                slots[i], start[i] = s, form if told else b.sym(f"free{i}", form.w)  # nobody looks at it in the first turn: then in none
            else:
                begin = t.nodes[s["first"]]
                if not told or begin["op"] != "init" or begin["a"] != [s["at"]] or begin["w"] != 8 * s["bytes"]:
                    raise No("state that begins with something else than what is in memory")
                k, off = self.fixed(memory, s["at"])
                if any((k, off + i) in memory.cells for i in range(s["bytes"])):
                    raise No("state that is mentioned twice")
                for i in range(s["bytes"]):
                    memory.cells[k, off + i] = form, i
            self.claim(b.eq(said.at(s["now"]), said.at(s["form"], 1)), "a carried value has another formula in the next turn")
        if len(slots) != len(phis):
            raise No("a carried value that the plugin does not mention")
        # The turn.
        step = self.loop.step(start, said.k, memory)
        for e in c["effects"]:
            if e["kind"] in schema.CALLS:
                memory.never(self.loop.value(e["guard"], step.memo, self.loop.frame), "a turn calls something")
        self.hyps = self.hyps + [f for f in map(self.tidy, step.facts) if f.op != "const"]
        for x in step.exits:
            self.claim(b.inv(x), "a turn may leave the loop where the plugin says that it goes on")
        self.claim(step.back, "a turn may not go on")
        for when in {x.id: x for (kind, k, _), x in memory.when.items() if x is not None and (kind == "stream" or k < len(t.blocks))}.values():
            self.claim(when, "a turn writes something for some data only")
        self.both_ways(t)
        # What it ends with.
        for i, s in slots.items():
            self.claim(b.eq(step.next[i], said.at(s["now"])), "a carried value ends as something else")
        left = dict(memory.wrote)
        for o in t.d["outs"]:
            for off, n in o["elements"]:
                size = t.nodes[n]["w"] // 8
                got = [left.pop((o["stream"], off + i), None) for i in range(size)]
                if None in got:
                    raise No("a turn writes less than the plugin says")
                self.claim(b.eq(memory.glue(got), said.at(n)), "a turn writes something else")
        if left:
            raise No("a turn writes more than the plugin says")
        ends = {}
        for x in t.d["kept"]:
            k = next(i for i, y in enumerate(t.blocks) if y["root"] == x["root"])
            ends.update({(k, x["off"] + i): b.ext(said.at(x["now"]), 8 * i, 8) for i in range(t.nodes[x["now"]]["w"] // 8)})
        for s in t.slots:
            if "at" in s:
                k, off = self.fixed(memory, s["at"])
                for i in range(s["bytes"]):  # the fast loop puts back what is `kept` and nothing else, so all other state has to end as it began: `coldexit_proofs.Check.state`
                    ends.setdefault((k, off + i), b.ext(said.at(s["form"]), 8 * i, 8))
        for (k, off), x in memory.cells.items():
            if k < len(t.blocks):  # behind these are slots that end with the turn
                if (k, off) not in ends:
                    raise No("a turn changes state that the plugin does not mention")
                self.claim(b.eq(memory.glue([x]), ends[k, off]), "a turn leaves other state behind")
        if any(k not in memory.cells for k in ends):
            raise No("state that a turn does not write")
        self.readable(memory)
        areas = [s["writes"] for s in t.streams] + [False] * len(t.tables) + [x["writes"] for x in t.blocks] + [True] * len(t.d["scratch"])
        if {(i, j) for i in range(len(areas)) for j in range(i + 1, len(areas)) if areas[i] or areas[j]} != {(i, j) for i, j, _ in t.d["apart"]}:
            raise No("nobody asks whether two areas are apart")
        return {"goals": self.goals, "solver_queries": self.stats.queries, "rewritten": self.stats.rewritten}

    def both_ways(self, t):
        """A block does what stands on either side of a choice in every turn. The proof of a block takes for granted that every index is
        inside of its table, and that no shift is by too much. The second is right for a shift that every turn of the loop does: it
        would have no value there. Where only one way does it, it has to be proved. What decides whether the loop goes on is asked
        for turns that got that far."""
        b, at = self.b, self.said.at
        roots = [(n, None) for o in t.d["outs"] for _, n in o["elements"]] + [(s["now"], None) for s in t.slots] + [(x["now"], None) for x in t.d["kept"]]
        roots += [(g["node"], self.counts + [self.said.fact(h) for h in t.d["stop"][:i]]) for i, g in enumerate(t.d["stop"])]
        for root, hyps in roots:
            below = t.below([root])
            for j in below:
                if t.nodes[j]["op"] == "load" and t.place(j)[0] == "table":
                    _, k, index = t.place(j)
                    self.claim(b.ult(at(index), b.const(64, t.tables[k]["size"])), "a lookup outside of its table, perhaps on a way that is not taken", hyps)
            for j in t.counts(below - t.always(root)):
                self.claim(b.ult(at(t.nodes[j]["a"][1]), b.const(t.nodes[j]["w"], t.nodes[j]["w"])), "a shift by too much, perhaps on a way that is not taken", hyps)

    def fixed(self, memory, node):
        kind, k, off = memory.place(self.said.at(node))
        if kind != "fixed":
            raise No("state that moves")
        return k, off

    def readable(self, memory):
        """Every byte of a stream that the fast loop looks at is read by the loop itself, by a turn that takes place. The turns up to `lookahead` behind the last
        one of the fast loop do: `proofs.entrance_queries`."""
        t, stop, lookahead = self.said.t, self.said.t.d["stop"], self.said.t.d.get("lookahead", 0)
        real, certain, some = set(), set(), {}
        for k, off, n, guard in memory.did:
            if self.decide(guard):
                real |= {(k, off + i) for i in range(n)}
            else:
                for i in range(n):
                    some.setdefault((k, off + i), {})[guard.id] = guard
            if stop and self.certain(guard):  # whatever the data of this turn is
                certain |= {(k, off + i) for i in range(n)}
        for at, guards in some.items():  # each of two ways reads it
            if at not in real and len(guards) > 1 and self.sure(functools.reduce(self.b.or_, guards.values())):
                real.add(at)
        roots = [n for o in t.d["outs"] for _, n in o["elements"]] + [g["node"] for g in stop] + [s["now"] for s in t.slots] + [x["now"] for x in t.d["kept"]]
        needed = {(j, 0) for j in t.below(roots)} | {(j, 1) for j in t.below(t.d["late"])}
        for j, early in needed:
            n = t.nodes[j]
            if n["op"] != "load" or t.place(j)[0] == "table":
                continue
            _, k, off = t.place(j)
            for i in range(off, off + n["w"] // 8):
                if stop:
                    ok = (k, i) in real and not early and (k != t.d["paged"][0] or i > t.d["paged"][1] or (k, i) in certain)
                else:  # by this turn, or so many turns later. A block has at least four turns, and what only the first one looks at is asked when they are sure to take place
                    ok = any((k, i - d * t.streams[k]["stride"]) in real for d in range(4 if early else lookahead + 1))
                if not ok:
                    raise No("the fast loop looks at a byte that the loop may not read")
        if stop and (tuple(t.d["paged"]) not in certain):
            raise No("the byte that makes a page safe is not read for certain")


# -- choosing --------------------------------------------------------------------------------------------------------------

PLAIN = 32  # steps


def rearranges(turn):
    """Do single bytes of one stream get into another order, or apart from each other? The program loads and stores each of them."""
    for out in turn.d["outs"]:
        far = {}
        for off, n in out["elements"]:
            for i in turn.below([n]):
                if turn.nodes[i]["op"] == "load" and turn.nodes[i]["w"] == 8:
                    kind, k, at = turn.place(i)
                    if kind == "stream":
                        far.setdefault(k, set()).add(off - at)
        if any(len(x) > 1 for x in far.values()):
            return True
    return False


def idle(turn, steps):
    """Is this loop better left alone, however fast its block is? One that computes nothing from what it reads copies a few fields or fills
    a run, and mostly does so a few times: then all that is left of the fast loop is the test in front of it. If a turn takes many
    steps, bounds checks for example, a few turns are enough to pay for that. Putting single bytes into another order is work too. The
    number and that exception were chosen after looking at the two workloads of Val-2 that got slower, `daachorse_build` and
    `pcx_decode`, and at Train and Val-1."""
    return steps < PLAIN and not turn.calculates() and not rearranges(turn)


def width(turn, blocks, codes, steps, force=None, forks=0):
    """(turns per block, instructions per turn) or None. The narrowest block that is nearly as good as the best one: short loops are
    more common than long ones. It must need at most two thirds of the instructions that the turn itself has, and save at least
    four. With two ways through the turn it must need at most half: `steps` is then the mean of both, and nobody knows which one is
    taken. The first numbers were chosen with Train and Val-1 in view."""
    costs = {}
    for x in blocks:
        if isinstance(x, dict):
            costs[x["lanes"]] = machine.cost(codes[x["name"]], len(turn.streams)) / x["lanes"]
    good = [w for w, c in costs.items() if c <= 1.25 * min(costs.values()) and (2 if forks else 1.5) * c <= steps and steps - c >= 4] if force is None else [w for w in costs if w == force or force == "any" and costs[w] <= 1.25 * min(costs.values())]
    return (min(good), round(costs[min(good)], 2)) if good else None


def overlapping(turn):
    """Does this loop copy within one piece of memory, as decompressors do? Both addresses are then made of the same pointer, and only
    the running program knows how far they are apart. LLVM copies such data byte by byte if they are near, also in a loop that it
    calls vectorized. A copy between two addresses with nothing in common is left to the blocks and to LLVM."""
    target = turn.d["outs"][0]["stream"]
    kind, source = turn.place(turn.d["outs"][0]["elements"][0][1])[:2]
    asked = any(ask for a, b, ask in turn.d["apart"] if {a, b} == {target, source})
    symbols = [{n for n in turn.below([turn.streams[k]["root"]]) if turn.nodes[n]["op"] == "sym" and turn.nodes[n]["w"] == 64} for k in (target, source)]
    return asked and bool(symbols[0] & symbols[1])


def _late(*_):
    raise TimeoutError


_REAL_READ_BYTES = Path.read_bytes
_REAL_FUNCTIONS_OF = machine.functions_of


def files():
    """Every file that has a part in what is proved about a turn: this package, the checker of the contracts, the blackboard and the summaries that
    it uses, the rules about undef, and the solvers."""
    tools = ROOT / "tools"
    return [*proofs.HERE, *(f for d in ("evis_contract", "pare_contract", "pare_x86_core") for f in sorted((tools / d).glob("*.py"))), tools / "pare_alive2/noundef_gate.py"]


@functools.lru_cache(8)
def _files_hashes_cached(stamp):
    return tuple(hashlib.sha256(Path(p).read_bytes()).hexdigest() for p, *_ in stamp)


def files_hashes():
    """SHA-256 of every file in `files()`, memoized per process by `(path, mtime_ns, ctime_ns, size, ino)`."""
    some = files()
    if Path.read_bytes is not _REAL_READ_BYTES:
        return [hashlib.sha256(f.read_bytes()).hexdigest() for f in some]
    stamp = tuple((str(f), s.st_mtime_ns, s.st_ctime_ns, s.st_size, s.st_ino) for f, s in ((f, f.stat()) for f in some))
    return list(_files_hashes_cached(stamp))


def _module_func_sig(module):
    sig = []
    for name, x in sorted(vars(module).items()):
        if isinstance(x, type) and x.__module__ == module.__name__:
            for k, f in sorted(vars(x).items()):
                if isinstance(f, types.FunctionType):
                    sig.append((f"{name}.{k}", id(f), id(f.__code__), id(f.__defaults__), id(f.__kwdefaults__), id(f.__closure__)))
        elif isinstance(x, types.FunctionType):
            sig.append((name, id(x), id(x.__code__), id(x.__defaults__), id(x.__kwdefaults__), id(x.__closure__)))
    return tuple(sig)


@functools.lru_cache(4)
def _recalled_functions_digest_cached(_sig):
    return hashlib.sha256(repr([machine.functions_of(m) for m in (sys.modules[__name__], verify, regions)]).encode()).hexdigest()


def _recalled_functions_digest():
    mods = (sys.modules[__name__], verify, regions)
    if machine.functions_of is not _REAL_FUNCTIONS_OF:
        return hashlib.sha256(repr([machine.functions_of(m) for m in mods]).encode()).hexdigest()
    return _recalled_functions_digest_cached(tuple(_module_func_sig(m) for m in mods))


def settings():
    """How the solvers are asked, and which ones: what one of them proved counts for another only if all of this is the same."""
    return [verify.STRICT_SMT, verify.TIMEOUT_MS, solver.solver_versions()]


def recalled(about, ask):
    """(evidence, None) or (None, why not): what `ask` says, or what it has said about the same `about`, which names all that has a part in it besides the instructions. A no
    is remembered for the same time and the same checker, until `proofs.fresh`. But not an error: that is an accident, and the next one may do better."""
    name = hashlib.sha256(json.dumps([about, machine.rules_digest()], sort_keys=True).encode()).hexdigest()
    path = machine.OUT / "proofs" / f"turn-{name[:32]}"
    if (known := proofs.reread(path)) is not None:
        return known, None
    limit = proofs.PROOF_SECONDS or SECONDS
    question = ["turn", name, limit, _recalled_functions_digest()]
    if (row := proofs.refusal(question)) is not None:
        return None, row["why"]
    if proofs._looking:
        raise proofs.Unseen(question, "turn")
    facts, why = ask()
    if facts:
        proofs.publish(path, json.dumps(facts))
    elif not proofs._BROKEN.search(why):
        proofs.refuse(question, {"name": "turn", "proved": False, "why": why})
    return facts, why


def one_turn(job):
    """(evidence, None) or (None, why not) for one loop. Runs in a process of its own. What was proved is remembered, together with
    the contract, the claim, every file that has a part in it, and `settings`."""
    return recalled([files_hashes(), job, settings()], lambda: check(*job))


def defined(contract):
    """The facts at the entry of a loop are used as if whatever breaks them were undefined there. A `range` or `nonnull` without `noundef` only makes poison,
    which a loop may carry along and never look at. Such a contract proves nothing about a turn."""
    try:
        fine = noundef_gate.judge(contract).ok
    except RecursionError:  # it follows operands by calling itself
        fine = False
    if not fine:
        raise No("a promise about a value that may be undefined")


def check(contract, about, text):
    machine.quiet()
    signal.signal(signal.SIGALRM, _late)
    limit = proofs.PROOF_SECONDS or SECONDS
    signal.setitimer(signal.ITIMER_REAL, limit)
    try:
        r = regions.RegionContract(contract)
        if not r.usable:
            raise No("the contract is not complete")
        defined(contract)
        # A contract that ends at a call without a summary will do: the way there is an exit, and `run` proves that no turn takes one.
        with verify.one_builder():
            facts = Check(contract, about, text).run()
        r = r.settled()  # drops claims that LLVM made and nobody could prove; none of them is used above
        # What is wrong with the contracts of nested loops and called functions does not matter: `run` proved that no turn gets there.
        problems = [p for p in r.check().problems if p not in r._child_problems()]
        if problems:
            raise No("the contract does not hold: " + "; ".join(problems[:2]))
        return {**facts, "region": r.id, "contract": r.digest}, None
    except No as e:
        return None, str(e)
    except TimeoutError:
        return None, f"not decided in {limit} s"
    except (verify.Unsupported, KeyError, ValueError, IndexError) as e:
        return None, f"error {e!r}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def _job_limit(kind, job, seconds):
    """Per-job wall limit: wide (>=16-lane) multi-hundred-query block proofs get up to 90s while single stuck queries remain capped at BUDGET_MS (40s)."""
    if kind == "turn":
        return seconds or SECONDS
    if kind != "proof" or not seconds:
        return 0
    if isinstance(job, tuple) and len(job) >= 2:
        pkind, pargs = job[0], job[1]
        if pkind == "copy":
            return 0
        if pkind == "block" and seconds >= 30 and isinstance(pargs, tuple) and len(pargs) >= 2 and isinstance(pargs[1], dict) and pargs[1].get("lanes", 0) >= 16:
            return max(seconds, 90)
    return seconds


def one_proof(job):
    """One of the proofs of `proofs.py`, or what went wrong with it. It has `proofs.PROOF_SECONDS`, but not the copy kernel: that is 34 proofs, once for all loops."""
    machine.quiet()
    kind, args = job
    limit = _job_limit("proof", job, proofs.PROOF_SECONDS)
    try:
        with proofs.within(limit):
            return getattr(proofs, kind)(*args)
    except proofs.Late:
        return proofs.too_late(kind, limit)
    except (proofs.solver.Reject, ValueError, KeyError, IndexError) as e:
        return {"name": kind, "proved": False, "queries": 0, "seconds": 0, "why": f"error {e!r}"}


# -- many of them at once ----------------------------------------------------------------------------------------------------

def asks(task):
    """"proof" or "turn" for the tasks of the planners here. These look for what is remembered before they do anything else, and a proof has a limit. None for any
    other task: nothing is known about it, and it runs in a process of the pool and nowhere else. A task may say it by an attribute `asks`."""
    task = getattr(task, "func", task)  # of a functools.partial
    said = getattr(task, "asks", None)
    if said in ("proof", "turn"):
        return said
    return {"one_proof": "proof", "one_turn": "turn"}.get(getattr(task, "__name__", "")) if str(getattr(task, "__module__", "")).startswith(("pare_opt_x86_ext.", "evis_opt.")) else None


def look(task, job, kind):
    """What the task says without asking a solver, as (answer, None), or (None, the arguments of `proofs.Unseen`)"""
    try:
        with proofs.looking(proofs.PROOF_SECONDS if kind == "proof" else 0):
            return task(job), None
    except proofs.Unseen as e:
        return None, e.args


def held():
    """MiB of memory that this process has, together with the solvers that it has started"""
    pages = 0
    for who in ("self", *(w.process.pid for w in list(solver._WORKERS))):
        try:
            pages += int(Path(f"/proc/{who}/statm").read_text().split()[1])
        except (OSError, IndexError):  # it has just ended
            pass
    return pages * os.sysconf("SC_PAGE_SIZE") >> 20


def _work(task, job, kind, seconds, environment):
    """In a process of the pool: (what the task says, `held`). The process began with the environment of the first pool, and gets that of today."""
    for k in [k for k in os.environ if k.startswith(("EVIS_", "PARE_")) and k not in environment]:
        del os.environ[k]
    os.environ.update(environment)
    proofs.PROOF_SECONDS = seconds
    if kind == "turn":
        limit = seconds or SECONDS
        try:
            with proofs.within(limit):
                return task(job), held()
        except proofs.Late:
            return (None, f"not decided in {limit} s"), held()
    if kind != "proof":
        return task(job), held()
    limit = _job_limit(kind, job, seconds)
    try:
        with proofs.within(limit):  # the other planners have a `one_proof` of their own, without a limit
            return task(job), held()
    except proofs.Late:
        return proofs.too_late(job[0], limit), held()


class _Process:
    """A pool of one, so that it can be replaced alone"""

    def __init__(self):
        self.pool = proofs.concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("forkserver"))

    def end(self, now=False):
        for p in list((self.pool._processes or {}).values()) if now else ():
            with contextlib.suppress(OSError):  # its solvers would go on with their last question
                for child in Path(f"/proc/{p.pid}/task/{p.pid}/children").read_text().split():
                    os.kill(int(child), signal.SIGKILL)
            p.kill()
        self.pool.shutdown(cancel_futures=True)


def each(task, jobs, workers, names=()):
    """Results in order, and a line for each job that took long. What is remembered is found here, and only the rest goes to other processes: at most `workers`, each with
    one job at a time, and the next one as soon as it is done, so nobody waits for a slow proof but the one who does it. A process that has grown beyond
    EVIS_WORKER_MAX_RSS_MB (2048) makes room for a new one between two jobs. If one dies, its job is tried once more in a new one, and then that is an error. A
    proof that hears no signal, because it is deep inside of a library, is ended `GRACE` seconds after its time.

    (`max_tasks_per_child` would replace them too, but Python 3.12 can hang with it.)"""
    futures, workers = proofs.concurrent.futures, max(1, min(workers or proofs.workers(), proofs.workers()))
    kind, seconds, most, out, about = asks(task), proofs.PROOF_SECONDS, int(os.environ.get("EVIS_WORKER_MAX_RSS_MB", "2048")), {}, {}
    for i, job in enumerate(jobs if kind else ()):
        said, unseen = look(task, job, kind)
        if unseen is None:
            out[i] = said
        else:
            about[i] = unseen
    todo, idle, running, again = collections.deque(i for i in range(len(jobs)) if i not in out), [], {}, set()
    environment = {k: v for k, v in os.environ.items() if k.startswith(("EVIS_", "PARE_"))}
    try:
        while todo or running:
            while todo and len(running) < workers:
                i, process = todo.popleft(), idle.pop() if idle else _Process()
                jlimit = _job_limit(kind, jobs[i], seconds)
                jlast = jlimit + GRACE if jlimit else None
                running[process.pool.submit(_work, task, jobs[i], kind, seconds, environment)] = i, process, time.monotonic(), jlimit, jlast
            deadlines = [began + jlast for *_, began, _, jlast in running.values() if jlast is not None]
            left = None if not deadlines else max(0.1, min(deadlines) - time.monotonic())
            for f in futures.wait(running, left, futures.FIRST_COMPLETED).done:
                i, process, began, _, _ = running[f]
                try:
                    out[i], grown = f.result()
                except futures.process.BrokenProcessPool:
                    del running[f]
                    process.end()
                    if i in again:
                        raise
                    print(f"warning: a process died at {names[i] if names else getattr(task, '__name__', task)}, trying it once more", file=sys.stderr, flush=True)
                    again.add(i)
                    todo.appendleft(i)
                    continue
                del running[f]
                if grown > most:
                    process.end()
                else:
                    idle.append(process)
                if (took := time.monotonic() - began) > 15 and names:
                    print(f"  {took:5.0f} s {names[i]}", file=sys.stderr, flush=True)
            for f, (i, process, began, jlimit, jlast) in list(running.items()):
                if jlast is not None and time.monotonic() - began >= jlast and not f.done():
                    del running[f]
                    process.end(now=True)
                    if kind == "turn":
                        out[i] = (None, f"not decided in {jlimit} s")
                        if about.get(i):
                            proofs.refuse(about[i][0], {"name": "turn", "proved": False, "why": f"not decided in {jlimit} s", "timeout": True})
                    else:
                        out[i] = proofs.too_late(jobs[i][0], jlimit)
                        if about.get(i):
                            proofs.refuse(about[i][0], proofs.too_late(about[i][1], jlimit))
    finally:
        for process in idle:
            process.end()
        for _, process, *_ in running.values():  # there is an error, and nobody will read what they say
            process.end(now=True)
    return [out[i] for i in range(len(jobs))]


def question(job):
    """(kind, key) of a proof: two jobs with the same one are the same proof."""
    kind, args = job
    return kind, hashlib.sha256(json.dumps(args, sort_keys=True, default=lambda x: {"bytes": x.hex()}).encode()).hexdigest()


def every_proof(jobs, workers=None, names=()):
    """What `one_proof` says about each of the jobs, in order. Each different question is asked once, however many loops need it: the copy kernel is the
    same for all copies. Its proof shares itself out among processes, so it is not given to one of ours."""
    first = {}
    for i, job in enumerate(jobs):
        first.setdefault(question(job), i)
    alone = [q for q in first if q[0] == "copy"]
    rest = [q for q in first if q[0] != "copy"]
    said = {q: one_proof(jobs[first[q]]) for q in alone}
    said.update(zip(rest, each(one_proof, [jobs[first[q]] for q in rest], workers, [names[first[q]] for q in rest] if names else ())))
    return [said[question(job)] for job in jobs]


def key(contract):
    return contract["metadata"].get("function"), contract["metadata"].get("header_block")


def gather(contracts, survey, only=None):
    """[(contract, loop of the survey, its turn, machine code of the blocks, module)] for every loop that the plugin understands"""
    known, out = {}, []
    for c in schema.load(contracts, check=False).contracts:
        if c["kind"] == "loop" and c["contract_complete"]:
            known.setdefault(key(c), []).append(c)
    for m in kernels.survey(survey):
        mine = [x for x in m["loops"] if "turn" in x and (only is None or only(x))]
        if not mine:
            continue
        text = m["turns"]
        names = [b["name"] for x in mine for b in text[x["turn"]]["blocks"] if isinstance(b, dict)]
        codes, enter = machine.compiled(m["blocks"], names), proofs.functions(m["blocks"])
        text = {x["turn"]: machine.usable(text[x["turn"]], codes) for x in mine}
        for x in mine:
            out.append((known.get((x["function"], x["header"]), []), x, text[x["turn"]], codes, enter, m))
    return out


def promised(contract, blackboards):
    """Why this contract proves nothing about undefined values, if its blackboard says so, else "". Only a no counts, and only from the blackboard of this very contract: `defined` asks
    again for all others."""
    m = contract["metadata"]
    bb = (blackboards or {}).get((m.get("module", ""), m["region_id"]))
    return "a promise about a value that may be undefined" if bb is not None and bb.noundef.refused and bb.digest == blackboard.digest_of(contract) else ""


def following(contracts, summaries, turn_of=one_turn):
    """`turn_of`, or if there are summaries what follows the calls of a turn into the functions, see `evis_opt.vec.one_turn`"""
    if not summaries or turn_of is not one_turn:
        return turn_of
    from evis_opt import vec
    return vec.follower(schema.load(contracts, check=False).contracts, summaries)


def make(contracts, survey, workers=None, only=None, force=None, copies=False, turn_of=one_turn, summaries=None, blackboards=None):
    """(entries, evidence by proof id, a row for every loop that the plugin understands). `workers`: processes at once, but never more than
    `proofs.workers()`, which is also the default. `copies`: use the copy kernel. `force`, for tests: this many turns at once,
    0 for the copy kernel, "any" for the best number, whether it pays or not and whatever LLVM does itself. `turn_of`: what checks a turn.
    `summaries` and `blackboards`: {(module, region): ..} as the context of a build has them. With summaries a turn may call a function; a blackboard can only say no."""
    rows, wanted = [], []
    for found, x, turn, codes, enter, m in gather(contracts, survey, only):
        row = {"function": x["function"], "header": x["header"], "source": x.get("source", ""), "turn": x["turn"], "steps": x["steps"], "forks": x["forks"], "why": ""}
        rows.append(row)
        t = turns.Turn(turn["text"])
        copy = turn["copy"] and (overlapping(t) if force is None else force == 0)
        choice = (0, None) if copy else width(t, turn["blocks"], codes, x["steps"], force, x["forks"])
        # LLVM has no byte shuffle for tables: a loop with tables that it vectorizes fetches every byte with a gather.
        if x["vectorized"] and not copy and not t.tables and force is None:
            row["why"] = "LLVM vectorizes this loop itself"
        elif copy and not copies and force is None:
            row["why"] = "a copy within one buffer: only with --copies"
        elif len(found) != 1:
            row["why"] = "no single contract"
        elif force is None and not copy and idle(t, x["steps"]):
            row["why"] = "only moves or fills, in few steps"
        elif why := promised(found[0], blackboards):
            row["why"] = why
        elif choice is None:
            row["why"] = "not cheaper: " + "; ".join(sorted({b for b in turn["blocks"] if isinstance(b, str)}))[:80] if not any(isinstance(b, dict) for b in turn["blocks"]) else "not cheaper"
        else:
            row["lanes"], row["cost"] = choice
            wanted.append((row, found[0], x, turn, codes, enter, m))
    checked = each(following(contracts, summaries, turn_of) if wanted else turn_of, [(c, x["about"], turn["text"]) for _, c, x, turn, *_ in wanted], workers, [f"turn {r['function'][-50:]} {r['header']}" for r, *_ in wanted])
    jobs = []
    for (row, _, x, turn, codes, enter, m), (facts, why) in zip(wanted, checked):
        row["why"], row["turn_proof"] = why or "", facts
        if facts:
            if not row["lanes"]:
                head = turn["copy"]
                jobs += [(row, ("copy", ())), (row, ("elements", ())), (row, ("entrance", (turn["text"], head, enter[head["name"]], False)))]
                continue
            spec = next(b for b in turn["blocks"] if isinstance(b, dict) and b["lanes"] == row["lanes"])
            head = turn["lanes"]
            jobs += [(row, ("block", (turn["text"], spec, codes[spec["name"]]))), (row, ("entrance", (turn["text"], head, enter[head["name"]], True))), (row, ("order", (turn["text"],)))]
            if x["about"]["stop"]:
                jobs.append((row, ("page", (turn["text"], spec))))
    for (row, _), r in zip(jobs, every_proof([j for _, j in jobs], workers, [f"{j[0]} {r['function'][-50:]} {r['header']}" for r, j in jobs])):
        row.setdefault("proofs", []).append(r)
        if not r["proved"]:
            row["why"] = row["why"] or f"not proved: {r['name']} {r['why']}"[:200]
    entries, evidence = [], {}
    for row, c, x, turn, codes, enter, m in wanted:
        if row["why"]:
            continue
        more = {k: row[k] for k in ("function", "header", "source", "turn", "lanes", "cost", "steps", "forks", "turn_proof", "proofs")}
        more["demangled"] = c["metadata"].get("demangled", "")
        more["not_proved_here"] = ["fixed state and tables are readable, and areas with `ask` false are apart: LLVM's analyses in the plugin", "that LLVM compiles the block in its new place as it did alone"]
        proof = hashlib.sha256(json.dumps(more, sort_keys=True).encode()).hexdigest()
        evidence[proof] = more
        entries.append({"function": x["function"], "ir": m["functions"][x["function"]], "hook": m.get("hook", "optimizer_early"), "region": row["turn_proof"]["region"], "header": x["header"], "kind": "lanes" if row["lanes"] else "copy",
                        "lanes": row["lanes"], "turn": x["turn"], "proof": proof})
    entries.sort(key=lambda e: (e["function"], e["header"]))
    return entries, evidence, rows


def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("contracts"), a.add_argument("survey"), a.add_argument("plan")
    a.add_argument("--workers", type=int, help="processes at once. Default: EVIS_WORKERS or PARE_WORKERS, which the CPU gate sets, else 2")
    a.add_argument("--only", default="", help="only functions with this in their name")
    a.add_argument("--copies", action="store_true", help="also use the copy kernel")
    a = a.parse_args(argv)
    entries, evidence, rows = make(a.contracts, a.survey, a.workers, lambda x: a.only in x["function"], copies=a.copies)
    kernels.write_evis_plan(a.plan, entries)
    proofs.publish(Path(a.plan).with_suffix(".proofs.json"), json.dumps({"entries": evidence, "loops": rows}, indent=1))
    print(f"{len(rows)} loops understood, {len(entries)} planned")
    for r in rows:
        if not r["why"]:
            how = f"{r['lanes']:2} turns at once, {r['cost']:5.1f} instructions for {r['steps']:3} steps{', two ways' if r['forks'] else ''}" if r["lanes"] else f"{'the copy kernel':>49}"
            print(f"  {how}  {r['function'][-60:]} {r['header']}  {r['source'][-50:]}")
    for k, n in collections.Counter(r["why"] for r in rows if r["why"]).most_common():
        print(f"{n:6} {k}")


if __name__ == "__main__":
    main(sys.argv[1:])
