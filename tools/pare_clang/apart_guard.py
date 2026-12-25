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

MIN_TURNS, MIN_NOWRAP_TURNS, GUARD_TURNS = 32, 4, 1 << 40  # as in the plugin. If these ever differ from it, a proof fails or gets slow, nothing worse
MAX_TURNS = 1 << 41
MAX_U32 = 0xFFFFFFFF
MAX_U16 = 0xFFFF
MAX_U16_PROD = MAX_U16 * MAX_U16  # 0xFFFE0001 < MAX_U32


class No(Exception):
    """This loop gets no guard, and why."""


# -- what `apart` means -------------------------------------------------------------------------------------------------

def apart(x, s, y, t):
    """[x, x + s) and [y, y + t) share no byte. True when SAFE. The plugin emits the same."""
    return z.And(z.UGE(y - x, s), z.UGE(x - y, t))


def conflict(x, s, y, t):
    """LoopAccessAnalysis: A.start < B.end && B.start < A.end. True when NOT safe."""
    return z.And(z.ULT(x, y + t), z.ULT(y, x + s))


def nowrap_affine_guard(start, trips, step, offset):
    """Exact overflow-free u64 preheader guard ensuring `start + k * step + offset <= UINT32_MAX` for all `k < trips` (handles trips==0 and step==0)."""
    max32 = z.BitVecVal(MAX_U32, 64)
    zero, one = z.BitVecVal(0, 64), z.BitVecVal(1, 64)
    last = trips - one
    safe_last = z.If(step == zero, zero, last)
    prod = safe_last * step
    return z.Or(
        trips == zero,
        z.And(
            z.ULE(start, max32),
            z.ULE(step, max32),
            z.ULE(offset, max32),
            z.Or(step == zero, z.ULE(last, max32)),
            z.ULE(prod, max32 - start),
            z.ULE(start + prod, max32 - offset),
        ),
    )


def nowrap_mul_sub_add_guard(a, b, c, turns):
    """Exact overflow-free u64 guard for `a * (k + 1) - b + c` (32-bit unsigned) over all `k <= turns`."""
    max16 = z.BitVecVal(MAX_U16, 64)
    a64, b64, c64 = z.ZeroExt(32, a), z.ZeroExt(32, b), z.ZeroExt(32, c)
    return z.And(
        z.ULE(a64, max16),
        z.ULE(turns, z.BitVecVal(MAX_U16 - 1, 64)),
        z.UGE(a64, b64),
        z.ULE(c64, max16),
    )


def _run_lemma_groups(good, bad):
    out = []
    for group, expected in ((good, True), (bad, False)):
        for name, queries in group.items():
            r = solver.conclude(name, lambda q=queries: [(f"{name} {k}", c) for k, c in enumerate(q)])
            said = r.bitwuzla_status, r.z3_status
            if r.verified != expected or not expected and said != ("sat", "sat"):  # "unknown" would refute nothing
                raise No(f"lemma: {name}: {said}, {r.details}")
            out.append((name, r.verified, expected))
    return out


def lemmas():
    """[(name, proved, expected)] for `apart` alias guards. The last ones are wrong on purpose: they have to be refuted."""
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
    return _run_lemma_groups(good, bad)


def nowrap_lemmas():
    """[(name, proved, expected)] for 32-bit unsigned index no-wrap guards in Bitwuzla + Z3."""
    one = z.BitVecVal(1, 64)
    max32 = z.BitVecVal(MAX_U32, 64)
    max16_32 = z.BitVecVal(MAX_U16, 32)
    max16_64 = z.BitVecVal(MAX_U16, 64)
    start, trips, step, off, k, p64 = z.BitVecs("start trips step off k p64", 64)
    a32, b32, c32, x32, q32 = z.BitVecs("a32 b32 c32 x32 q32", 32)
    a64, b64, c64, x64 = z.ZeroExt(32, a32), z.ZeroExt(32, b32), z.ZeroExt(32, c32), z.ZeroExt(32, x32)
    in_trips = z.ULT(k, trips)
    u32_of = lambda w: z.ZeroExt(32, z.Extract(31, 0, w))  # noqa: E731
    c_step = z.BitVecVal(4, 64)
    wide_c4 = start + k * c_step + off
    u32_c4 = z.ZeroExt(32, z.Extract(31, 0, start) + z.Extract(31, 0, k) * z.BitVecVal(4, 32) + z.Extract(31, 0, off))
    wrong_trips_m2 = z.And(
        z.ULE(start, max32), z.ULE(off, max32),
        z.UGE(trips, z.BitVecVal(2, 64)), z.ULE(trips, z.BitVecVal(MAX_U32 // 4, 64)),
        z.ULE(start + (trips - z.BitVecVal(2, 64)) * c_step + off, max32),
    )
    wrong_no_sub_guard = z.And(
        z.ULE(p64, z.BitVecVal(MAX_U16_PROD, 64)),
        z.ULE(c64, max16_64),
        z.ULE(a64, max16_64),
        z.UGE(p64, a64),
    )
    naive_u32_guard = z.And(
        z.ULE(start, max32), z.ULE(trips, max32), trips != 0,
        z.UGE(z.Extract(31, 0, start) + z.Extract(31, 0, trips - one) * z.BitVecVal(4, 32), z.Extract(31, 0, start)),
    )
    good = {
        "nowrap affine: preheader guard prevents u32 wrap for all k < trips (step=4)": [
            z.And(nowrap_affine_guard(start, trips, c_step, off), in_trips, z.Or(z.UGT(wide_c4, max32), wide_c4 != u32_c4))
        ],
        "nowrap affine: mask removal exact for all k < trips (step=4)": [
            z.And(nowrap_affine_guard(start, trips, c_step, off), in_trips, (wide_c4 & max32) != wide_c4)
        ],
        "nowrap affine: step==0, trips==0, and exact UINT32_MAX boundary are safe": [
            z.And(nowrap_affine_guard(start, trips, z.BitVecVal(0, 64), off), in_trips,
                  z.Or(z.UGT(start + off, max32), u32_of(start + off) != start + off)),
            z.And(nowrap_affine_guard(max32, z.BitVecVal(0, 64), c_step, max32), z.ULT(k, z.BitVecVal(0, 64)), z.BoolVal(True)),
            z.And(nowrap_affine_guard(max32, trips, z.BitVecVal(0, 64), z.BitVecVal(0, 64)), in_trips, u32_of(max32) != max32),
        ],
        "nowrap inductive step: arbitrary runtime step preserves u32 exactness": [
            z.And(z.ULE(step, max32), p64 == z.ZeroExt(32, q32), z.ULE(p64, max32 - step),
                  z.Or(z.UGT(p64 + step, max32), (p64 + step) != z.ZeroExt(32, q32 + z.Extract(31, 0, step))))
        ],
        "nowrap 16x16 mul: exact u32->u64 widening and upper bound 0xFFFE0001": [
            z.And(z.ULE(a32, max16_32), z.ULE(x32, max16_32),
                  z.Or(z.ZeroExt(32, a32 * x32) != a64 * x64, z.UGT(a64 * x64, z.BitVecVal(MAX_U16_PROD, 64))))
        ],
        "nowrap 16x16 mul: x >= 1 implies a * x >= a": [
            z.And(z.ULE(a32, max16_32), z.UGE(x32, z.BitVecVal(1, 32)), z.ULE(x32, max16_32), z.ULT(a64 * x64, a64))
        ],
        "nowrap mul-sub-add: outer sub/add exact without wrap or underflow": [
            z.And(z.ULE(p64, z.BitVecVal(MAX_U16_PROD, 64)), z.UGE(p64, a64), z.UGE(a64, b64), z.ULE(c64, max16_64),
                  z.Or(z.UGT(p64 - b64 + c64, max32), (p64 - b64 + c64) != z.ZeroExt(32, z.Extract(31, 0, p64) - b32 + c32)))
        ],
    }
    bad = {
        "nowrap wrong: off-by-one using trips-2 instead of trips-1": [
            z.And(wrong_trips_m2, in_trips, wide_c4 != u32_c4)
        ],
        "nowrap wrong: missing sub underflow check a >= b": [
            z.And(wrong_no_sub_guard, (p64 - b64 + c64) != z.ZeroExt(32, z.Extract(31, 0, p64) - b32 + c32))
        ],
        "nowrap wrong: 32-bit guard wraps modulo 2^32": [
            z.And(naive_u32_guard, in_trips, (start + k * c_step) != z.ZeroExt(32, z.Extract(31, 0, start) + z.Extract(31, 0, k) * z.BitVecVal(4, 32)))
        ],
    }
    return _run_lemma_groups(good, bad)


def ensure():
    """The lemmas, once for this text of them and these solvers. Later runs find the answer on disk."""
    text = "".join([solver.solver_versions(), *map(inspect.getsource, (apart, conflict, nowrap_affine_guard, nowrap_mul_sub_add_guard, _run_lemma_groups, lemmas, nowrap_lemmas))])
    seen = ROOT / "target/pare-clang/lemmas" / hashlib.sha256(text.encode()).hexdigest()
    if not seen.exists():
        rows = lemmas() + nowrap_lemmas()
        seen.parent.mkdir(parents=True, exist_ok=True)
        cache.publish(seen, "".join(f"{'proved' if p else 'refuted'} {name}\n" for name, p, _ in rows).encode())


# -- one loop -------------------------------------------------------------------------------------------------------------

class Shared(verify.Memory):
    """What both loops find in memory. A turn of either starts with the same bytes. The reads of a turn come in the order of the program;
    those of a cell give the held value, all others a symbol that depends on the address (or read slot, when address equality is proved
    separately under the guard) and on how much was written before."""

    def __init__(self, b, held=(), count=None, writes=0, by_slot=False, slot=None, write_marks=None):
        super().__init__(b, "M")
        self.held, self.count, self.writes = held, count if count is not None else [0], writes
        self.by_slot = by_slot
        self.slot = slot if slot is not None else [0]
        self.write_marks = write_marks if write_marks is not None else []

    def again(self):
        return Shared(self.b, self.held, by_slot=self.by_slot)

    def read(self, guard, addr, n):
        k = self.count[0]
        self.count[0] += 1
        if k < len(self.held) and self.held[k] is not None:
            return self.held[k]
        if self.by_slot:
            idx = self.slot[0]
            self.slot[0] += 1
            self.write_marks.append((self.writes, n))
            return self.b.sym(f"memory{self.writes}:slot{idx}:{n}", 8 * n)
        return self.b.sym(f"memory{self.writes}:{addr.id}:{n}", 8 * n)

    def write(self, guard, addr, value):
        return Shared(self.b, self.held, self.count, self.writes + 1, self.by_slot, self.slot, self.write_marks)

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


class CongruentRegion(verify.Region):
    """Region subclass giving identical deterministic IEEE floating-point operations (same opcode,
    width, fast-math flags, operand term IDs, and turn) a shared symbol across `old` and `copy`."""

    def _any(self, what, i, w, frame, of=""):
        if what == "float":
            n = self.nodes[i]
            fmf = ",".join(sorted(n.get("fmf", ())))
            turn = frame.get("turn") if frame else None
            return self.b.sym(f"ieee:{n['op']}:{w}:{fmf}{of}@{turn}", w)
        return super()._any(what, i, w, frame, of)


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
        self.f = CongruentRegion(self.new, b, "copy:", dict(self.given))
        self.o = CongruentRegion(old, b, "old:")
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
        floor = self.entry.get("min_turns", MIN_TURNS)
        for t in self.tests(ok):
            if t.op == "ult" and t.args[1].op == "const" and t.args[1].val == GUARD_TURNS:
                for base in dict.fromkeys((floor, MIN_TURNS, MIN_NOWRAP_TURNS)):
                    mine = b.add(t.args[0], b.const(64, base - 1))
                    if any(verify.prove(b, [ok, *self.f.entry_hypotheses()], b.eq(mine, c), self.stats) for c in counts):
                        return mine
        return counts[0]

    def eval_guard(self, first):
        """Evaluate the guard contract over `self.given` + cell hulls `first`. Returns the guard boolean term `ok`."""
        b, n = self.b, len(self.entry["args"])
        if len(self.guard["args"]) != n + len(first):
            raise No("a guard with other parameters")
        g = verify.Region(self.guard, b, "guard:", {**self.given, **{n + h: a for h, a in first.items()}})
        step = g.step([], None, verify.Memory(b, "none"))
        if self.guard["effects"]:
            raise No("a guard that touches memory")
        returns, (ok,) = verify._returns(g, step)
        self.proved([], returns, "the guard returns")
        self.possible([ok, *self.f.entry_hypotheses()], "a guard that says yes")
        return ok

    def run(self):
        b, f = self.b, self.f
        no_wrap = int(self.entry.get("no_wrap") or 0)
        has_stores = any(e["kind"] == "store" for e in self.new["effects"])
        # When there are no cell hulls, evaluate the guard upfront so both conditional trip counts
        # (e.g. modular stride exits) and no-wrap read-address equivalence can use `ok` directly.
        ok = self.eval_guard({}) if not self.entry["cells"] else None
        inv = verify.induct(f, self.stats, memory=Shared(b, by_slot=bool(no_wrap)))
        counts = [f.counts()[i] for i in sorted(inv.counted)]
        if not counts and ok is not None and f.conditions():
            self.implied(ok, f.conditions(), "the guard ensures the loop count condition")
            inv = verify.induct(f, self.stats, memory=Shared(b, by_slot=bool(no_wrap)), conditional=True)
            counts = [f.counts(conditional=True)[i] for i in sorted(inv.counted)]
        if not counts:
            raise No("no proved number of turns for the copy")
        self.k = inv.k
        new_mem = Shared(b, by_slot=bool(no_wrap))
        new = f.step(inv.phis, inv.k, new_mem)
        hyps = inv.hyps + new.facts
        if ok is not None:
            turns = self.turns(ok, counts)
            self.implied(ok, [b.ult(turns, b.const(64, MAX_TURNS))], "the guard limits the number of turns")
            hyps = hyps + [ok, b.ule(self.k, turns), b.ult(turns, b.const(64, MAX_TURNS))]
        cells = self.turn(inv, new, hyps, by_slot=bool(no_wrap), new_marks=new_mem.write_marks)
        if not has_stores:
            if not no_wrap:
                raise No("the copy writes nothing and has no 32-bit no-wrap rewrite")
            return [], {"cells": 0, "no_wrap": no_wrap, "queries": self.stats.queries, "rewritten": self.stats.rewritten}
        self.cells(cells, hyps)
        params = self.disjoint(cells, new, hyps, counts, ok=ok, allow_empty=bool(no_wrap))
        return params, {"cells": len(cells), "no_wrap": no_wrap, "queries": self.stats.queries, "rewritten": self.stats.rewritten}

    # -- one turn of each --

    def proved_addr_eq(self, hyps, addr_old, addr_new, what):
        """Prove `addr_old == addr_new` under `hyps`. Uses sound congruence steps so both Bitwuzla and Z3
        close complex address expressions (stride-24 GEPs, 16x16 runtime products) in milliseconds:
          1. Mask elimination: for any `(X & 0xFFFFFFFF)` in `addr_old`, if `hyps => X <= 0xFFFFFFFF`,
             prove `and(X, 0xFFFFFFFF) == X` and substitute `X` before outer stride scaling;
          2. 16x16 product widening: when both sides contain matching 16x16-bounded runtime products
             (`i32 mul` in `old` vs `i64 mul` in `new`), prove both operands fit in u16 and match,
             prove `zext32(a * b) == zext32(a) * zext32(b) <= 0xFFFE0001`, substitute a shared fresh
             symbol `p64`, and prove outer address equality linearly."""
        b = self.b
        # Step 1: congruence-eliminate redundant 32-bit masking / zero-extension of linear terms BEFORE
        # outer stride scaling (e.g. stride-24 GEP in fann_run):
        #   - `zext(ext(X, 0, 32), 64)` or `and(X, 0xFFFFFFFF)` -> `X` when `X <= 0xFFFFFFFF`;
        #   - `zext(lin32(c + sum k_i * a_i), 64)` -> `lin64(c + sum k_i * lift(a_i))` when proved equal.
        c32 = b.const(64, MAX_U32)
        mask_map = {}
        for t in verify.closure([addr_old]):
            other = None
            if t.op == "zext" and t.w == 64 and t.args[0].w == 32:
                inner = t.args[0]
                if inner.op == "ext" and inner.val == 0 and inner.args[0].w == 64:
                    other = inner.args[0]
                elif inner.op == "lin":
                    const, coeffs = inner.val
                    wide = b.const(64, const)
                    ok_lift = True
                    for arg, coef in zip(inner.args, coeffs):
                        if arg.op == "ext" and arg.val == 0 and arg.args[0].w == 64:
                            lifted = arg.args[0]
                        elif arg.w == 32:
                            lifted = b.zext(arg, 64)
                        else:
                            ok_lift = False
                            break
                        wide = b.combine(wide, 1, lifted, coef)
                    if ok_lift:
                        other = wide
            elif t.op == "and" and t.w == 64 and len(t.args) == 2:
                other = t.args[0] if t.args[1].op == "const" and t.args[1].val == MAX_U32 else (
                    t.args[1] if t.args[0].op == "const" and t.args[0].val == MAX_U32 else None)
            if other is not None and verify.prove(b, hyps, b.ule(other, c32), self.stats) and verify.prove(b, hyps, b.eq(t, other), self.stats):
                mask_map[t.id] = other
        if mask_map:
            addr_old = b.rebuild(addr_old, mask_map, {})
            if addr_old is addr_new:
                return
        # Step 2: 16x16 product congruence when both sides contain runtime*runtime products.
        muls64 = [t for t in verify.closure([addr_new]) if t.op == "mul" and t.w == 64 and all(a.op != "const" for a in t.args)]
        muls32 = [t for t in verify.closure([addr_old]) if t.op == "mul" and t.w == 32 and all(a.op != "const" for a in t.args)]
        if muls64 and muls32:
            sub_map, extra = {}, []
            c16 = b.const(64, MAX_U16)
            c1 = b.const(64, 1)
            for idx, m64 in enumerate(muls64):
                a64, b64 = m64.args
                if not (verify.prove(b, hyps, b.ule(a64, c16), self.stats) and verify.prove(b, hyps, b.ule(b64, c16), self.stats)):
                    continue
                ea, eb = b.ext(a64, 0, 32), b.ext(b64, 0, 32)
                matched32 = []
                for m32 in muls32:
                    x32, y32 = m32.args
                    same_dir = (verify.prove(b, hyps, b.eq(x32, ea), self.stats) and verify.prove(b, hyps, b.eq(y32, eb), self.stats))
                    flip_dir = (not same_dir and verify.prove(b, hyps, b.eq(x32, eb), self.stats) and verify.prove(b, hyps, b.eq(y32, ea), self.stats))
                    if same_dir or flip_dir:
                        matched32.append(m32)
                if not matched32:
                    continue
                # Verify the 16x16 widening equality directly on fresh 32-bit symbols (0.02s in both Bitwuzla and Z3).
                sa, sb = b.sym(f"nw16_a_{idx}", 32), b.sym(f"nw16_b_{idx}", 32)
                sa64, sb64 = b.zext(sa, 64), b.zext(sb, 64)
                c16_32 = b.const(32, MAX_U16)
                prod64 = b.mul(sa64, sb64)
                prod32 = b.mul(sa, sb)
                self.proved([b.ule(sa, c16_32), b.ule(sb, c16_32)],
                            b.and_(b.eq(b.zext(prod32, 64), prod64), b.ule(prod64, b.const(64, MAX_U16_PROD))),
                            "16x16 product widening")
                p = b.sym(f"nw_prod_{idx}", 64)
                sub_map[m64.id] = p
                for m32 in matched32:
                    sub_map[m32.id] = b.ext(p, 0, 32)
                extra.append(b.ule(p, b.const(64, MAX_U16_PROD)))
                if verify.prove(b, hyps, b.ule(c1, b64), self.stats):
                    self.proved([b.ule(sa, c16_32), b.ule(sb, c16_32), b.ule(b.const(32, 1), sb)], b.ule(sa64, prod64), "16x16 product lower bound")
                    extra.append(b.ule(a64, p))
                elif verify.prove(b, hyps, b.ule(c1, a64), self.stats):
                    self.proved([b.ule(sa, c16_32), b.ule(sb, c16_32), b.ule(b.const(32, 1), sa)], b.ule(sb64, prod64), "16x16 product lower bound")
                    extra.append(b.ule(b64, p))
            if sub_map:
                memo = {}
                o_rew = b.rebuild(addr_old, sub_map, memo)
                n_rew = b.rebuild(addr_new, sub_map, memo)
                self.proved(hyps + extra, b.eq(o_rew, n_rew), what)
                return
        self.proved(hyps, b.eq(addr_old, addr_new), what)

    def turn(self, inv, new, hyps, by_slot=False, new_marks=()):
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
            if q is not None and self.new["body"]["nodes"][q["node"]]["w"] == w and verify.prove(b, hyps, b.eq(init, f.value(q["init"], {})), self.stats):
                pairs.append(("phi", j))
                j += 1
            elif any(init is t for t in self.held.values()):
                pairs.append(("held", init))
            else:
                raise No("a value of the old loop that the copy does not have")
        if j != len(self.new["body"]["phis"]):
            raise No("a value of the copy that the old loop does not have")
        old_mem = Shared(b, held, by_slot=by_slot)
        old = o.step([inv.phis[x] if kind == "phi" else x for kind, x in pairs], inv.k, old_mem)
        hyps = hyps + old.facts  # the old program has no undefined behaviour here
        self.possible(hyps, "a turn of both loops")

        reads = [r for r, h in zip(old.reads, held) if h is None]
        if len(reads) != len(new.reads) or len(old.writes) != len(new.writes) or len(old.exits) != len(new.exits):
            raise No("the copy makes other accesses")
        if by_slot and list(old_mem.write_marks) != list(new_marks):
            raise No("the copy reorders reads across writes or changes read widths")
        self.looks([k for kind, k in pairs], {y[3]: x[3] for x, y in zip(reads, new.reads)}, [kind == "phi" for kind, _ in pairs])
        for x, y in zip(reads, new.reads):
            self.proved(hyps, b.eq(x[0], y[0]), "the copy reads when the old loop does")
            if by_slot:
                if x[2] != y[2]:
                    raise No("the copy reads a different width")
                self.proved_addr_eq(hyps + [x[0]], x[1], y[1], "the copy reads the same address")
        for x, y in zip(old.writes, new.writes):
            self.proved(hyps, b.eq(x[0], y[0]), "the copy writes when the old loop does")
            self.proved(hyps + [x[0]], b.and_(b.eq(x[1], y[1]), b.eq(x[2], y[2])), "the copy writes the same")
        for x, y in zip(old.exits, new.exits):
            self.proved(hyps, b.eq(x, y), "the copy leaves when the old loop does")
        self.proved(hyps, b.eq(old.back, new.back), "the copy goes on when the old loop does")
        for (kind, x), after in zip(pairs, old.next):
            self.proved(hyps + [old.back], b.eq(after, new.next[x] if kind == "phi" else x), "the next value")
        address = {i: a for _, a, _, i in old.reads}
        store_ords = [e["ord"] for e in effects if e["kind"] == "store"]
        self.first_store = min(store_ords) if store_ords else None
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

    def disjoint(self, cells, new, hyps, counts, ok=None, allow_empty=False):
        b, entry = self.b, self.entry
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
        if ok is None:
            ok = self.eval_guard(first)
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
            if allow_empty:
                return []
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
    if argv[:1] == ["nowrap-lemmas"]:
        for name, proved, expected in nowrap_lemmas():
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
