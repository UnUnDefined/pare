#!/usr/bin/env python3
"""Runs of idle bytes in one state of a parser: which loops have them, and the proof.

    python3 -B tools/pare_opt_parsers/state_skip.py <contracts> <survey> [-o plan.json]

THE CLAIM. A loop reads one byte per turn. It carries values: some move by the same amount each turn, others are the state.
Take a state and a set S of bytes. A turn on a byte of S keeps the state, stays in the loop, moves the counters, and either
writes nothing or copies the byte. Then a run of such bytes can be done at once. What the state is does not matter, nor what
the bytes are for: this file knows no format. The state, the class of a byte and the tables may exist only at run time.

WHO DOES WHAT.
  * The plugin lists candidates: a load of a byte, a way through the turn, the largest set of bytes that go it.
  * This file finds the same thing again in the contract of layer 1, which was made by other code, and proves, for all
    values of everything that was loaded or carried, with r one fixed byte of S (with a table: one that has the same entry):
      each byte    if the turn on r keeps the state and stays, the turn on any x in S does the same: it stays, it moves
                   everything as r does, its stores go to the same places, and a copied byte is x itself
      each turn    if it does so now and the next turn is not ended by a counter, the next turn on r does the same again
      nothing else no other store, call or inner loop runs
  * The program asks, in front of each run, whether the turn on the next byte keeps the state (`the_program_checks`).
  * The plugin derives everything once more from the IR, with one execution of the turn for each of the 256 bytes, and
    computes from the counters how many turns are left. That computation is tested, not proved here.
"""
import argparse
import collections
import ctypes
import hashlib
import json
import os
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from pare_contract import census, recognize, region as regions, schema, verify  # noqa: E402
from pare_opt_parsers import kernels  # noqa: E402
from pare_opt_x86 import byte_class  # noqa: E402
from pare_opt_x86.planner import COMMON, No, show  # noqa: E402

SECONDS = 60  # for one loop
FEWEST = 32  # a set with fewer bytes is not worth a kernel
# peel: the first turns are copies of the loop's own turn, without a counter. An input that ends in there pays nothing.
# min: turns that must be left behind them, or the loop goes on as rustc made it. alone: the same, if a turn is too long to be copied.
# again: a run leads back to the gate through as many copies, for as long as there is credit: `first`, `ask` and `cap`, see `CreditRule` in evis_seq_byterun.h. With a credit one is enough.
# long: without a credit only a run of this length does, and through eight copies at least (`arbiter.AGAIN_MIN`). After a shorter one the loop goes on to its end.
# outline (only there if it is 1): the way behind the gate becomes a function of its own, see `outline`.
TUNING = {"peel": 8, "again": 1, "min": 16, "alone": 48, "long": 16, "first": 8, "ask": 8, "cap": 64}
# The same for a loop with states of which a run asks for one. At most three of them have a run, and in any other one a visit finds nothing, but the plugin counts it like a run that was
# too short (`Leave(Miss, ..)` in evis_seq_byterun.cpp, where this should be told apart). With one turn between two visits eight bytes in such a state used up a full credit, and the loop
# never came back: `<a href="..">` with long values took 40730 instructions of 44966, and 7958 with these numbers. Ten texts for `five_states`, `strings` and `strings_comments`, against
# (1, 8): six take 14 to 80% less, three up to 0.3% more, and lines of `key = value` with comments 69% more, which is still a fifth of what rustc's loop takes. None of five programs of
# Dev-84 that were counted runs such a loop, so nothing real says that these are the best numbers.
STATES = {"again": 4, "ask": 4}


def tuning():
    """The older plugin knows no credit. There a run that is shorter than `long` ends all of them, and right behind a stop that is what comes. So its plans keep eight turns."""
    return {**TUNING, "again": 8} if os.environ.get("EVIS_USE_LIBEVIS", "1") == "0" else TUNING


def tuned(entry, states):
    """The entry with the numbers for its loop. All runs of one loop need the same ones: the plugin takes them from the first. `states`: does any of them ask for a state?"""
    return {**entry, **STATES} if states and entry["again"] == TUNING["again"] else entry


NEEDS = [("the bytes, tables and cells do not overlap with what is written", "checked", "alias analysis across turns, else a test of the addresses in front of the run"),
         ("nothing is read that the loop would not read", "checked", "the dry run follows the loop's own order; the scan stays in pages the loop reads; tables have 256 readable bytes"),
         ("the run ends before a counter matters", "derived", "by the plugin, from the exits that it sees")]


def members(text):
    raw = bytes.fromhex(text)
    if len(raw) != 32:
        raise ValueError(f"a set of bytes has 32 bytes, one bit for each, and not {len(raw)}")
    return frozenset(x for x in range(256) if raw[x // 8] >> (x % 8) & 1)


def spots(c):
    """effect -> "block:n", its place among the loads or stores of its block"""
    seen, out = collections.Counter(), {}
    for i in sorted(range(len(c["effects"])), key=lambda i: (c["effects"][i]["block"], c["effects"][i]["inst"])):
        e = c["effects"][i]
        if e["kind"] in ("load", "store"):
            at = e["kind"], e["block"]
            if (e["block"], e["inst"]) != seen.get((at, "last")):
                seen[at] += 1
                seen[at, "last"] = e["block"], e["inst"]
            out[i] = f'{e["block"]}:{seen[at] - 1}'  # one store of a pair is two effects
    return out


class Run:
    """One candidate, looked at through the contract."""

    def __init__(self, c, cand):
        self.c, self.cand, self.set = c, cand, members(cand["set"])
        if not self.set or len(self.set) == 256 and not cand["tables"]:
            raise No("a run of no byte, or of every byte: there is nothing to look for")
        self.v = v = recognize.View(c)
        self.b = v.b
        if len(v.phis) != len(cand["moves"]):
            raise No("the contract carries other values than the loop")
        where = spots(c)
        effects = {i: c["effects"][i] for i in range(len(c["effects"]))}
        ranges = c["footprint"]["ranges"]
        reads = {i: (guard, addr) for guard, addr, _, i in v.step.reads if addr is not None}
        value = lambda n: v.loop.value(n, v.step.memo, v.loop.frame)  # noqa: E731
        mine = [a for a in v.loads if where.get(a.effect) == cand["loads"]]
        if len(mine) != 1 or mine[0].bytes != 1:
            raise No("the contract has no such byte")
        self.byte, self.at = mine[0].value, reads[mine[0].effect][1]
        self.tables = {a.value.id: (a, *reads[a.effect]) for a in v.loads if where.get(a.effect) in cand["tables"]}
        self.constant = []  # (offset, entry) of a table that the contract knows
        for i, e in effects.items():
            if where.get(i) in cand["tables"] and ranges[i]["kind"] == "lut":
                known, at = c["globals"][e["global"]]["bytes"], value(e["object_offset"])
                if known is None or e["bytes"] != 1:
                    raise No("a constant table with entries of more than one byte, or with addresses")
                self.constant.append((at, v.b.lut(bytes.fromhex(known), 1, at)))
        if len(self.tables) + len(self.constant) != len(cand["tables"]):
            raise No("the contract does not see the table as a load")
        # The fixed byte: a number, or any byte of S whose entry is the one that the program looks for.
        self.r = v.b.sym("the fixed byte", 8) if self.constant else v.b.const(8, min(self.set))
        self.loads = {a.value.id: (a, *reads[a.effect]) for a in v.loads if a is not mine[0] and a.value.id not in self.tables and a.effect in reads}
        self.stores = []  # (guard, address, value, what is expected of it)
        for guard, addr, val, i in v.step.writes:
            e = effects[i]
            if e["kind"] != "store":
                self.stores.append((guard, None, None, "never"))
            else:
                self.stores.append((guard, addr, val, "copy" if where[i] == cand["copies"] else "cell" if where[i] in cand["cells"] else "never"))
        self.stores += [(value(e["guard"]), None, None, "never") for e in effects.values() if e["kind"] not in ("load", "store")]
        if sum(s[3] == "copy" for s in self.stores) != bool(cand["copies"]) or sum(s[3] == "cell" for s in self.stores) < len(cand["cells"]):
            raise No("the contract has no such store")
        self.moves = [v.b.const(p.w, m % 2 ** p.w) for p, m in zip(v.phis, cand["moves"])]
        self.ranges = ranges
        # a state that is a number in the program: the run is for this number, and the program asks for it
        self.asks = []
        for i, how, x in cand["asks"]:
            t = v.b.eq(v.phis[i], v.b.const(v.phis[i].w, int(x)))
            self.asks.append(t if how == "eq" else v.b.inv(t))

    # -- terms -------------------------------------------------------------------------------------------------------

    def fixed(self, t):
        """t for the byte r."""
        return self.b.rebuild(t, {self.byte.id: self.r}, {})

    def stays(self, of=lambda t: t):
        return [self.b.inv(of(self.fixed(x))) for x in self.v.step.exits]

    def behaviour(self, of=lambda t: t):
        """What the turn on r does, as conditions: how the carried values move, and which stores run."""
        b, v = self.b, self.v
        out = [b.eq(of(self.fixed(n)), b.add(of(p), m)) for n, p, m in zip(v.step.next, v.phis, self.moves)]
        for guard, _, _, kind in self.stores:
            g = of(self.fixed(guard))
            out.append(b.inv(g) if kind == "never" else g)
        return [t for t in out if not (t.op == "const" and t.val)]

    def later(self):
        """A function on terms: their value one turn on. Loaded values stay, except those of a cell that is counted up."""
        b, v, known = self.b, self.v, {}
        for p, m in zip(v.phis, self.moves):
            if p.op == "sym":
                known[p.id] = b.add(p, m)
        k = b.sym("K", 64)
        known[k.id] = b.add(k, b.const(64, 1))
        self.counted = {}
        for a, _, addr in self.loads.values():
            for _, to, val, kind in self.stores:
                if kind == "cell" and self.fixed(to) is self.fixed(addr) and val.w == a.value.w:
                    by = {self.v._run(self.plan(b.sub(self.fixed(val), a.value)), {}, j) for j in range(4)}
                    if len(by) == 1:
                        self.counted[a.value.id] = by.pop()
                        known[a.value.id] = b.add(a.value, b.const(a.value.w, self.counted[a.value.id]))
        return lambda t: b.rebuild(t, known, {})

    def goes_on(self):
        """Whether the loop may take another turn behind a run. A search never does: every byte that ends the run ends the loop as well. `Variant::GoesOn` in
        evis_seq_parsers.cpp is the same question to the IR. If the terms do not say it the answer is yes, and the plugin decides alone."""
        if self.tables or self.constant:
            return True
        b, known = self.b, {}
        for i, how, x in self.cand["asks"]:
            if how == "eq":
                known[self.v.phis[i].id] = b.const(self.v.phis[i].w, int(x))
        for t in self.v.step.exits:
            if self.byte.id not in b.symbols(t) and t.op != "const":  # an exit that does not look at the byte is not taken, or there would be nothing to ask
                known[t.id], known[b.inv(t).id] = b.const(1, 0), b.const(1, 1)
        for x in sorted(set(range(256)) - self.set):
            at, memo = {**known, self.byte.id: b.const(8, x)}, {}
            if not any(t.op == "const" and t.val for t in (b.rebuild(e, at, memo) for e in self.v.step.exits)):
                return True
        return False

    def plan(self, t):
        if t.id not in self.v.plans:
            self.v.plans[t.id] = sorted(verify._closure([t]), key=lambda x: x.id)
        return t

    # -- the proof ---------------------------------------------------------------------------------------------------

    def goals(self):
        """(hypotheses, [(name, goal)]) twice: for each byte, and for each turn."""
        b, v = self.b, self.v
        inside = lambda x: b.eq(recognize.table_term(b, [int(x in self.set) for x in range(256)], 8, x), b.const(8, 1))  # noqa: E731
        same = [inside(self.r)] if self.constant else []
        now = self.stays() + self.behaviour() + self.asks
        self.checks = [t for t in now if v.uses(t)]
        first = [(f"exit {i}", b.inv(x)) for i, x in enumerate(v.step.exits)]
        first += [(f"value {i} moves", b.eq(n, b.add(p, m))) for i, (n, p, m) in enumerate(zip(v.step.next, v.phis, self.moves))]
        for i, (guard, addr, val, kind) in enumerate(self.stores):
            if kind == "never":
                first.append((f"store {i} never", b.inv(guard)))
                continue
            first += [(f"store {i} runs", guard), (f"store {i} place", b.eq(addr, self.fixed(addr)))]
            first.append((f"store {i} copies", b.eq(val, self.byte)) if kind == "copy" else (f"store {i} value", b.eq(val, self.fixed(val))))
        # Loads whose value matters for the byte r: they ask the same place whatever the byte is.
        used = set()
        for t in [self.fixed(x) for x in (*v.step.exits, *v.step.next)] + [self.fixed(x) for s in self.stores for x in (s[:1] if s[3] == "never" else s[:3])]:
            used |= b.symbols(t)
        todo = list(used)
        while todo:  # and those that their addresses depend on
            i = todo.pop()
            if i in self.loads or i in self.tables:
                more = b.symbols(self.fixed((self.loads.get(i) or self.tables[i])[2])) - used
                used |= more
                todo += more
        # Everything else that matters must be the same in every turn. The result of an inner loop or call, for one, is not.
        known = {p.id for p in v.phis} | {b.sym("K", 64).id, self.r.id} | set().union(*(b.symbols(v.loop.value(x["node"], {})) for x in self.c["live_ins"]))
        if any(i not in known and i not in self.loads and i not in self.tables for i in used):
            raise No("the turn depends on something that is no counter, state, input or load")
        later = self.later()
        second = [("the byte moves by one", b.eq(later(self.fixed(self.at)), b.add(self.fixed(self.at), b.const(64, 1))))]
        wide = lambda t: b.zext(self.byte, t.w)  # noqa: E731
        for i in sorted(used):
            if i in self.loads:
                a, _, addr = self.loads[i]
                first.append((f"load {a.effect} place", b.eq(addr, self.fixed(addr))))
                second.append((f"load {a.effect} stays", b.eq(later(self.fixed(addr)), self.fixed(addr))))
            elif i in self.tables:
                a, _, addr = self.tables[i]
                base = b.sub(self.fixed(addr), b.zext(self.r, addr.w))
                first.append((f"table {a.effect} place", b.eq(addr, b.add(base, wide(addr)))))
                second.append((f"table {a.effect} stays", b.eq(later(base), base)))
        for i, (at, _) in enumerate(self.constant):
            base = b.sub(self.fixed(at), b.zext(self.r, at.w))
            first.append((f"constant table {i} place", b.eq(at, b.add(base, wide(at)))))
            second.append((f"constant table {i} stays", b.eq(later(base), base)))
        for i, (_, addr, _, kind) in enumerate(self.stores):
            if kind != "never":
                here = self.fixed(addr)
                second.append((f"store {i} walks", b.eq(later(here), b.add(here, b.const(addr.w, int(kind == "copy"))))))
        second += [(f"again {i}", t) for i, t in enumerate(self.behaviour(later))]
        for i, by in self.counted.items():  # a cell that is loaded and written: what is written is what the next turn loads
            for _, to, val, kind in self.stores:
                a, _, addr = self.loads[i]
                if kind == "cell" and self.fixed(to) is self.fixed(addr):
                    second.append((f"cell {a.effect} counts", b.eq(self.fixed(val), b.add(a.value, b.const(val.w, by)))))
        facts = v.hyps + now + same
        entries = [b.eq(entry, self.fixed(entry)) for _, entry in self.constant]  # what the scan compares
        second += [(f"state {i} again", later(t)) for i, t in enumerate(self.asks)]
        return (facts + [inside(self.byte), *entries], first), (facts + self.stays(later), second)

    def prove(self):
        stats, count = verify.Stats(), 0
        for hyps, goals in self.goals():
            if verify.prove(self.b, hyps, self.b.const(1, 0), verify.Stats(), guess=300):
                raise No("the turn that is assumed cannot happen")
            for name, goal in goals:
                count += 1
                if not verify.prove(self.b, hyps, goal, stats):
                    raise No(f"not proved: {name}")
        return count, stats


def lean(c):
    """The contract without its claims about the number of turns, which are not needed here and can take minutes to check."""
    return verify._without(c, [("trip",), *(("count", i) for i in range(len(c["trip"]["counted_exits"])))]) if c["kind"] == "loop" else c


def loops_of(contracts):
    """(function, place in the pipeline) -> how many loops it has there, by the contracts. And function -> the most that it has anywhere."""
    seen = {(m["function"], m.get("hook") or "optimizer_early", m.get("header_block")) for m in (c["metadata"] for c in contracts if c["kind"] == "loop") if m.get("function")}
    out = collections.Counter(k[:2] for k in seen)
    for (function, _), n in list(out.items()):
        out[function] = max(out[function], n)
    return out


def outline(entry, loops, goes_on=True):
    """The entry, with "outline" if what is behind the gate has to leave the function. Its vector registers, tables and saved registers would be paid
    by everybody who comes through, also by the other loops, and a search on a few bytes never gets to them. The number 1 and not `true`: the digest is
    over text, and the older plugin does not know how Python writes a truth value. As with "fold"."""
    return {**entry, "outline": 1} if loops > 1 or not goes_on else entry


def unknown(e):
    """A loop that the code here was not written for, and where it gave up."""
    t = e.__traceback__
    while t.tb_next:
        t = t.tb_next
    return f"a form that is not handled: {e!r} in {t.tb_frame.f_code.co_name}, line {t.tb_lineno}"


def plan_loop(job):
    """(entry, evidence) or (None, why) for one candidate. Runs in a process of its own."""
    c, cand, print_, hook = job

    def late(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, late)
    signal.setitimer(signal.ITIMER_REAL, SECONDS)
    try:
        r = regions.RegionContract(lean(c)).settled()
        c = r.contract
        run = Run(c, cand)
        goals, stats = run.prove()
        if not r.check().ok:
            raise No("the contract does not hold: " + "; ".join(r.check().problems[:2]))
        goes_on = run.goes_on()
        name, rows = ("rows", []) if cand["tables"] else kernels.tables(run.set)
        if not cand["tables"] and kernels.skipped(name, rows) != run.set:
            raise No("the tables do not describe the set")
        meta = c["metadata"]
        entry = {**outline({}, 1, goes_on), "kind": "run", "class": name, "tables": ",".join(x.hex() for x in rows), "set": cand["set"], "loads": cand["loads"], "ways": cand["ways"], "fold": int(cand["fold"]), **tuning()}
        evidence = {"claim": "a turn on one of these bytes keeps the state, moves the counters" + (" and copies the byte" if cand["copies"] else " and writes no byte"), "idle": show(run.set), "goals": goals,
                    "solver_queries": stats.queries, "rewritten": stats.rewritten, "the_program_checks": len(run.checks), "tables_at_run_time": len(cand["tables"]), "cells": len(cand["cells"]),
                    "preconditions": [{"need": n, "status": s, "by": by} for n, s, by in COMMON + NEEDS],
                    "region": meta["region_id"], "contract": r.digest, "function": meta["function"], "demangled": meta.get("demangled", ""), "source": meta.get("source", "")}
        proof = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
        return {"function": meta["function"], "hook": hook, "ir": print_, "region": meta["region_id"], "header": meta["header_block"], **entry, "proof": proof}, evidence
    except No as e:
        return None, str(e)
    except TimeoutError:
        return None, f"not decided in {SECONDS} s"
    except (verify.Unsupported, KeyError, ValueError, IndexError, TypeError, AttributeError, RecursionError) as e:  # a contract or a candidate that lacks something ends here, and not the whole plan
        return None, unknown(e)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def plan_numbered(job):
    """`plan_loop` of a (number, job), with the number: the answers come in any order."""
    return job[0], plan_loop(job[1])


def places(folder):
    """function -> [(fingerprint, loops, where in the pipeline)] over all modules. The old plugin does not say where: None."""
    out = collections.defaultdict(list)
    for f in sorted(Path(folder).glob("*.json")):
        d = json.loads(f.read_text())
        if not kernels.accepts_digest(d["kernels"]):
            raise SystemExit("the survey was made with another plugin")
        for name, x in d["functions"].items():
            out[name].append((x["ir"], x["loops"], d.get("hook")))
    return out


def candidates(folder):
    """function -> [(fingerprint, loops)] over all modules"""
    return collections.defaultdict(list, {name: [x[:2] for x in v] for name, v in places(folder).items()})


def cost(x):
    """How dear it is to find the end of a run: the place of the class among those of the parsers, the cheapest first. After all of them come the sets that are
    read from tables at run time, by how many tables that is, and then a view of the loop in which even the constant tables are looked up."""
    order = byte_class.ORDERS["parsers"]
    try:
        place = len(order) + len(x["tables"]) if x["tables"] else order.index(kernels.tables(members(x["set"]))[0])
    except ValueError:  # no byte, every byte, or no set at all, whatever `bytes` says: it comes last, and `plan_loop` says why it is refused. Here it would end the plan for all loops
        place = len(order)
    return place, not x["fold"]


def ranked(loops):
    """The candidates for one byte of one loop, the best first: the largest set, then the one whose class is cheaper, then the one that the survey names first.
    Nothing is guessed about the bytes that will come: a run that is short costs the turns in front and one search, and `again`, `long` and the credit bound how
    often. Two things are said before that. A set that is idle in every state goes before one that is idle only in the state that it asks for: that one may be
    larger, but only because the turn that led to this state was on one of these bytes. And if the simpler view, in which constant tables are numbers, understands
    this loop, then the classes of a constant table are not looked up at run time as well."""
    if any(x["fold"] for x in loops):  # first of all: also a view that is no use below has seen the table
        changing = {t for x in loops if x["fold"] for t in x["tables"]}
        loops = [x for x in loops if x["fold"] or set(x["tables"]) <= changing]
    loops = [x for x in loops if x["bytes"] >= FEWEST and x["bytes"] < 256 or x["tables"]]
    return sorted(loops, key=lambda x: (bool(x["asks"]), -x["bytes"], cost(x)))  # `sorted` keeps the order of what is equal


def best(loops, refused=()):
    """At most three candidates for one byte of one loop, one for each way: the first in `ranked` that has not been refused."""
    out = {}
    for x in ranked(loops):
        if x not in refused:
            out.setdefault(x["ways"], x)
    return list(out.values())[:3]


def vectorised(folder):
    """(function, source line) of every loop that LLVM itself turned into vector code, by layer 1's record of the finished code.
    A program that is built without line numbers does not say which loops these are. Then none is left out: that costs time
    at most."""
    out = set()
    for f in sorted(Path(folder).glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if '"pare.llvm_post_opt.v1"' in line:
                d = json.loads(line)
                out |= {(d["function"], x["source"]) for x in d["loops"] if x["kind"] == "vector" and x.get("source")}
    return out


def make(contracts, survey, workers=1, only=None):
    """(entries, evidence by proof id, refusals) for all loops in a folder of contracts."""
    from pare_opt_parsers import proofs
    proofs.ensure()  # no kernel is planned unless all of them are proved
    found, jobs, refused, taken, rivals = places(survey), [], collections.Counter(), vectorised(contracts), {}
    regions_ = schema.load(contracts, check=False).contracts
    loops_in = loops_of(regions_)
    for c in regions_:
        meta = c["metadata"]
        name = meta.get("function")
        if c["kind"] != "loop" or name not in found or not c["contract_complete"] and not schema.guarded(c) or (only and not only(c)):
            continue
        # With fat LTO a function is seen before the link and in it, and that is not the same code. A contract says which of the two it is about.
        seen = [x for x in found[name] if x[2] is None or x[2] == meta.get("hook", x[2])]
        if len({x[0] for x in seen}) != 1:
            refused["the function has no single fingerprint"] += 1
            continue
        print_, loops, hook = seen[0]
        by = collections.defaultdict(list)
        for x in loops:
            if x["header"] == meta.get("header_block"):
                by[x["loads"]].append(x)
        if by and meta.get("innermost") and (name, meta.get("source")) in taken:
            refused["LLVM makes vector code of this loop by itself"] += 1
            continue
        if schema.has_float(c):
            refused["floating point"] += 1
            continue
        # one byte per loop: the one that is copied, else the one with the largest set
        some = max(by.values(), key=lambda v: (any(x["copies"] for x in v), max(x["bytes"] for x in v)), default=[])
        jobs += [(c, x, print_, hook or "optimizer_early") for x in best(some)]
        rivals[id(c)] = some
    entries, evidence, no, stateful = [], {}, collections.defaultdict(list), set()
    place = lambda e: (e["function"], e["hook"], e["header"])  # noqa: E731
    while jobs:  # where one is refused, the next one for the same way has its turn
        again = {}
        for job, (entry, more) in census.in_processes(plan_numbered, list(enumerate(jobs)), workers, SECONDS, lambda job, seconds: (job[0], census.LOST["pare_opt_parsers", "state_skip", "plan_loop"][1](job[1], seconds))):
            c, x, *rest = jobs[job]
            if entry is None:
                refused[more[:110]] += 1
                no[id(c)].append(x)
                again.update({(id(c), y["ways"]): (c, y, *rest) for y in best([z for z in rivals[id(c)] if z["ways"] == x["ways"]], no[id(c)])})
            else:
                entries.append(outline(entry, loops_in[entry["function"], entry["hook"]]))
                evidence[entry["proof"]] = more
                if x["asks"]:
                    stateful.add(place(entry))
        jobs = list(again.values())
    entries = [tuned(e, place(e) in stateful) for e in entries]
    entries.sort(key=lambda e: (e["function"], e["hook"], e["header"], e["ways"]))
    return entries, evidence, refused


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("contracts")
    a.add_argument("survey")
    a.add_argument("-o", default=None)
    a = a.parse_args(argv)
    os.environ.setdefault("EVIS_USE_LIBEVIS", "0")  # the plan written here is for the old plugin
    entries, evidence, refused = make(a.contracts, a.survey)
    for e in entries:
        x = evidence[e["proof"]]
        print(f'{x["demangled"] or e["function"]} {e["region"]}: {x["claim"]}; class {e["class"]}, idle {x["idle"]}, {x["goals"]} goals')
    for why, n in refused.most_common():
        print(f"{n:5} {why}")
    if a.o:
        kernels.write_plan(a.o, entries)
        Path(a.o).with_suffix(".proofs.json").write_text(json.dumps(evidence, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
