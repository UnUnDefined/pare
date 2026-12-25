#!/usr/bin/env python3
"""Proofs behind the loops of llvm-plugin/evis/evis_vec_coldexit.cpp: loops with a cold way out, a panic or a call that makes room. Bitwuzla and Z3
both have to agree to everything. `coldexit_planner.py` asks for them, loop by loop.

  turn      CI-1. A turn of the contract of layer 1 is what the plugin says, as long as the guards hold: every way out of the contract is shut then,
            and that is asked first for those that stand for a cold call (`fallback`). Nothing is taken for granted about what the loop begins
            with, so this is also about a loop that is entered again behind a cold call. `check`
  block     CI-2 and CI-3. The machine code of a block, on every path through it: if one of its turns leaves because of data it returns something
            else than 0; whenever it does so it has written nothing, has looked up nothing in a table, and has read only what the first phase
            may read; else it has done all of its turns. There is no instruction in it that calls or traps. `block`
  entrance  CI-4. For every turn that the code in front allows, no counting guard fires, and none of those that do not change; no two areas share a
            byte unless both are only read, a table and what the loop writes included. `entrance`
  page      CI-4. Every byte that the first phase reads, also behind a turn that leaves, is in a page of which the loop itself reads a byte. `page`
  order     Turns may be done together: `proofs.order`.

A guard on data is asked about W turns ahead, and the turns behind the first one that leaves may never take place. What is read for them is
therefore only what the first phase needs, through instructions that LLVM cannot see through, and from pages that are there (`page`). Everything
else, a table above all, is touched when it is known that all W turns take place.

What is not proved is the same as in `proofs.py`: that LLVM compiles a block in its place to what it makes of it alone, and what `lower` does around it.
`tools/test_evis_vec_coldexit.py` runs compiled loops for that reason.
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
from pare_contract import region as regions, schema, verify  # noqa: E402
from pare_opt_x86_ext import kernels, machine, proofs, strided_proofs, turns  # noqa: E402
from pare_opt_x86_ext.machine import I, M, X, Z3  # noqa: E402
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import bv, conj, disj, extract, from_bytes, require  # noqa: E402

planner = machine.binary_check.private("pare_opt_x86_ext.planner")  # with other formulas and another memory, see `Said` and `Areas`

LANES = (4, 8, 16, 32)
ARGS = proofs.ARGS
PAGE = 4096
MOST_ENTRIES = 1 << 40  # of a table whose place is asked for: kMostEntries in the plugin
HERE = proofs.HERE


class Turn(turns.Turn):
    """A turn that may also look something up in a table: at root + scale * index, where the index is data."""

    def __init__(self, text):
        super().__init__(text)
        self.looks, self.asks, self.early = self.d["looks"], self.d["asks"], set(self.d["first"])
        self._look = {x["load"]: k for k, x in enumerate(self.looks)}
        if self.tables or self.d["scratch"] or self.d["late"] or self.d["copy"]:
            raise ValueError("a turn of another kind")
        if len(self._look) != len(self.looks) or any(self.nodes[x["load"]]["op"] != "load" or self.nodes[x["load"]]["w"] != 8 * x["bytes"] or self.nodes[x["index"]]["w"] > 64 for x in self.looks):
            raise ValueError("a table that is not described well")

    def place(self, i):
        return ("look", self._look[i], self.looks[self._look[i]]["index"]) if i in self._look else super().place(i)


# -- CI-1: a turn -----------------------------------------------------------------------------------------------------------------

class No(planner.No):
    """Why a loop is not lowered, and if two solvers were asked what they say to "is there a counterexample?"."""

    def __init__(self, why, answers=None):
        super().__init__(why)
        self.answers = answers


class Said(planner.Said):
    """What a table holds is a number that depends on the index only. Two indexes that are proved to be the same find the same."""

    def __init__(self, about, b, loose=False):
        super().__init__(about, b, loose)
        self.t = Turn(self.t.d)

    def far(self, k, index):
        """How far from its root the table is read"""
        b = self.b
        return b.scale(b.zext(index, 64) if index.w < 64 else index, self.t.looks[k]["scale"])

    def found(self, k, index):
        mine = self.entries.setdefault(k, [])
        if self.same is not None and not any(x is index for x in mine):
            index = next((x for x in mine if x.w == index.w and self.same(self.b.eq(x, index))), index)
        if not any(x is index for x in mine):
            mine.append(index)
        return self.b.sym(f"L{k}[{index.id}]", 8 * self.t.looks[k]["bytes"])

    def at(self, node, shift=0):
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
            if kind == "look":
                return self.found(k, self.at(at, shift))
            if kind == "first" or shift is None:
                raise No("something that only the first turn reads")
            return b.concat(*(self.byte(k, at + shift * t.streams[k]["stride"] + i) for i in reversed(range(n["w"] // 8))))
        return t.value(self.on, node, leaf, self.memos.setdefault(shift, {}))


class Areas(planner.Areas):
    """With tables. The plugin says where a turn looks something up; whether the contract does it there is asked."""

    def __init__(self, check):
        super().__init__(check)
        self.looked = set()

    def look(self, addr, n):
        b, said = self.b, self.said
        for k, x in enumerate(self.t.looks):
            if x["bytes"] == n:
                index = said.at(x["index"])
                if self.c.sure(b.eq(addr, b.add(said.at(x["root"]), said.far(k, index)))):
                    return k, index
        return None

    def read(self, guard, addr, n):
        try:
            return super().read(guard, addr, n)
        except planner.No:
            if (found := self.look(addr, n)) is None:
                raise
        if self.c.decide(guard) is not True:
            raise No("a turn looks something up for some data only")
        self.looked.add(found[0])
        return self.said.found(*found)


planner.Said, planner.Areas = Said, Areas


class Check(planner.Check):
    """`planner.Check` for a loop with a cold way out, whatever it begins with."""

    def claim(self, goal, why, hyps=None):
        self.goals += 1
        if not self.sure(goal, hyps):
            b, given = self.b, self.hyps if hyps is None else hyps
            said = solver.dual(verify.smtlib([*given, b.inv(b.rebuild(goal, self.wide, {}))], True))
            raise No(why, (said["bitwuzla"], said["z3"]))

    def begins(self, memory):
        """What each carried value is when turn K of the fast loop begins. {number of the phi: slot}, and the values. The loop may have made turns
        before, so the first value is not that of the contract: it is a number from outside, and it has to be one that nothing is known about."""
        b, said, t, header = self.b, self.said, self.said.t, self.loop.c["metadata"]["header_block"]
        phis = {tuple(p["made_at"]): i for i, p in enumerate(self.loop.phis)}
        slots, start = {}, [None] * len(phis)
        for s in t.slots:
            first, form = said.at(s["first"], None), said.at(s["form"])
            self.claim(b.eq(first, said.at(s["form"], None)), "a carried value begins with something else", [])
            if "phi" in s:
                i = phis.get((header, s["phi"]))
                if i is None or i in slots:
                    raise No("a carried value that the contract does not have")
                if t.nodes[s["first"]].get("of") != {"begins": [header, s["phi"]]}:
                    raise No("a carried value that is taken from somewhere else")
                slots[i], start[i] = s, form
            else:
                begin = t.nodes[s["first"]]
                if begin["op"] != "init" or begin["a"] != [s["at"]] or begin["w"] != 8 * s["bytes"]:
                    raise No("state that begins with something else than what is in memory")
                k, off = self.fixed(memory, s["at"])
                if any((k, off + i) in memory.cells for i in range(s["bytes"])):
                    raise No("state that is mentioned twice")
                for i in range(s["bytes"]):
                    memory.cells[k, off + i] = form, i
            self.claim(b.eq(said.at(s["now"]), said.at(s["form"], 1)), "a carried value has another formula in the next turn")
        if len(slots) != len(phis):
            raise No("a carried value that the plugin does not mention")
        return slots, start

    def plain(self):
        """The conditions as they are, before anything was simplified or widened"""
        b, said, d = self.b, self.said, self.said.t.d
        return self.loop.entry_hypotheses() + [said.fact(g, None) for g in d["once"]] + [b.ult(said.k, b.const(64, strided_proofs.most(self.said.t)))] + [said.fact(g) for k in ("count", "stop") for g in d[k]]

    def shut(self, step):
        """No way out is taken. First those behind which there was a cold call: the contract says nothing about what comes after them. This is what all the
        rest hangs on, so both solvers get each of these questions, and get it as the contract and the plugin have it, not simplified."""
        cold, given = (self.loop.c.get("fallback") or {}).get("exits", []), self.plain()
        for i in [*cold, *(i for i in range(len(step.exits)) if i not in cold)]:
            why = "a turn may get to a cold call where the plugin says that it goes on" if i in cold else "a turn may leave the loop where the plugin says that it goes on"
            self.goals += 1
            said = solver.dual(verify.smtlib([*given, step.exits[i]], True))
            if (said["bitwuzla"], said["z3"]) != ("unsat", "unsat"):
                raise No(why, (said["bitwuzla"], said["z3"]))
        self.claim(step.back, "a turn may not go on")
        return len(cold)

    def run(self):
        b, said, t, c = self.b, self.said, self.said.t, self.loop.c
        if t.d["stop"] and any(s["reads"] and s["writes"] for s in t.streams):
            raise No("a block that goes back would read what it has written")
        memory = Areas(self)
        slots, start = self.begins(memory)
        # The contract counts from its own first turn. How many turns there have been before is not known.
        step = self.loop.step(start, b.add(said.k, b.sym("turns before", 64)), memory)
        for e in c["effects"]:
            if e["kind"] in schema.CALLS:
                memory.never(self.loop.value(e["guard"], step.memo, self.loop.frame), "a turn calls something")
        self.hyps = self.hyps + [f for f in map(self.tidy, step.facts) if f.op != "const"]
        cold = self.shut(step)
        for when in {x.id: x for x in memory.when.values() if x is not None}.values():
            self.claim(when, "a turn writes something for some data only")
        self.both_ways(t)
        for i, s in slots.items():
            self.claim(b.eq(step.next[i], said.at(s["now"])), "a carried value ends as something else")
        self.written(memory)
        self.state(memory)
        self.tables(memory)
        self.readable(memory)
        areas = [s["writes"] for s in t.streams] + [x["writes"] for x in t.blocks]
        if {(i, j) for i in range(len(areas)) for j in range(i + 1, len(areas)) if areas[i] or areas[j]} != {(i, j) for i, j, _ in t.d["apart"]}:
            raise No("nobody asks whether two areas are apart")
        if {(k, i) for k in range(len(t.looks)) for i, w in enumerate(areas) if w} != {(k, i) for k, i, _ in t.d["beside"]}:
            raise No("nobody asks whether a table is apart from what the loop writes")
        return {"goals": self.goals, "solver_queries": self.stats.queries, "rewritten": self.stats.rewritten, "cold_exits": cold, "exits": len(step.exits), "contract_mode": c.get("region_mode", "full")}

    def written(self, memory):
        """Every byte that a turn stores in a stream"""
        t, left = self.said.t, dict(memory.wrote)
        for o in t.d["outs"]:
            for off, n in o["elements"]:
                got = [left.pop((o["stream"], off + i), None) for i in range(t.nodes[n]["w"] // 8)]
                if None in got:
                    raise No("a turn writes less than the plugin says")
                self.claim(self.b.eq(memory.glue(got), self.said.at(n)), "a turn writes something else")
        if left:
            raise No("a turn writes more than the plugin says")

    def state(self, memory):
        """What a turn leaves behind in memory that does not move, a length for example. The plugin puts back what is `kept` and nothing else, so all other
        state has to end as it began."""
        b, said, t, ends = self.b, self.said, self.said.t, {}
        for x in t.d["kept"]:
            k = next(i for i, y in enumerate(t.blocks) if y["root"] == x["root"])
            ends.update({(k, x["off"] + i): b.ext(said.at(x["now"]), 8 * i, 8) for i in range(t.nodes[x["now"]]["w"] // 8)})
        for s in t.slots:
            if "at" in s:
                k, off = self.fixed(memory, s["at"])
                for i in range(s["bytes"]):
                    ends.setdefault((k, off + i), b.ext(said.at(s["form"]), 8 * i, 8))
        for at, x in memory.cells.items():
            if at not in ends:
                raise No("a turn changes state that the plugin does not mention")
            self.claim(b.eq(memory.glue([x]), ends[at]), "a turn leaves other state behind")
        if any(at not in memory.cells for at in ends):
            raise No("state that a turn does not write")

    def tables(self, memory):
        """A turn that takes place looks everything up, and inside of the table as far as the plugin has asked where that is"""
        b, said, t = self.b, self.said, self.said.t
        if memory.looked != set(range(len(t.looks))):
            raise No("a turn does not look up all that the plugin says")
        for k, x in enumerate(t.looks):
            self.claim(b.eq(said.at(t.nodes[x["load"]]["a"][0]), b.add(said.at(x["root"]), said.far(k, said.at(x["index"])))), "a table is read somewhere else")
            if x["bound"] is not None:
                index, end = said.at(x["index"]), said.at(x["bound"])
                self.claim(b.ult(b.zext(index, 64) if index.w < 64 else index, b.zext(end, 64) if end.w < 64 else end), "a turn looks behind the end of a table")
            elif any(ask for i, _, ask in t.d["beside"] if i == k):
                raise No("a table without an end that has to be apart from something")

    def readable(self, memory):
        """What the first phase reads is read by the first of its turns for certain, at both ends of what is asked for (`page` does the rest).
        Everything else belongs to a turn that takes place, and is read by it."""
        t, real, certain = self.said.t, set(), set()
        for k, off, n, guard in memory.did:
            here = {(k, off + i) for i in range(n)}
            if self.decide(guard):
                real |= here
            if t.d["stop"] and self.certain(guard):
                certain |= here
        asks = {}
        for a in t.asks:
            if a["stream"] in asks or not a["low"] <= a["sure"] < a["high"]:
                raise No("a page that is asked about in another way")
            asks[a["stream"]] = a
            if not {(a["stream"], a["low"]), (a["stream"], a["sure"])} <= certain:
                raise No("the byte that makes a page safe is not read for certain")
        needed = t.below([n for o in t.d["outs"] for _, n in o["elements"]] + [g["node"] for g in t.d["stop"]] + [s["now"] for s in t.slots] + [x["now"] for x in t.d["kept"]])
        guards = t.below([g["node"] for g in t.d["stop"]])
        for j in needed:
            if t.nodes[j]["op"] != "load":
                continue
            kind, k, off = t.place(j)
            if (j in guards) != (j in t.early):
                raise No("a load is in the wrong phase")
            if kind == "look":
                if j in guards:
                    raise No("a guard on something that is looked up")
                continue
            here = range(off, off + t.nodes[j]["w"] // 8)
            if j in guards and not (k in asks and asks[k]["low"] <= off and here[-1] < asks[k]["high"]):
                raise No("the first phase reads bytes that nobody asks about")
            if not {(k, i) for i in here} <= real:
                raise No("the fast loop looks at a byte that the loop may not read")


# An operand that is poison makes the result poison, whatever the other one is. Not so for `ite`, `and`, `or`, `mul`, minima, maxima, shifts, divisions and `freeze`.
STRICT = {"add", "sub", "xor", "not", "eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge"}


def branched_on(contract):
    """The nodes that every turn branches on for certain, whatever the data is: those that the condition of the first exit is made of, as far as nothing on the
    way can hide them. Whether a turn gets to a later exit is for data to say, and an exit that stands behind another condition has an `and` in its own."""
    nodes, exits = contract["body"]["nodes"], contract["exits"]
    seen, stack = set(), [min(exits, key=lambda x: x["ord"])["cond"]] if exits else []
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack += nodes[i]["a"] if nodes[i]["op"] in STRICT and not nodes[i].get("f") else []
    return seen


def undefined(contract):
    """WD-01. Why undef or poison may spoil this, or []. The gate names what has to be initialized. The contract has to promise it, unless every turn branches
    on it: poison would be undefined behaviour already. Undef might not be, if the branch goes the same way for every number (`x < 0`). For those the fast loop
    freezes whatever it loads, and one number for all uses is among what undef may be."""
    ruling = noundef_gate.judge(contract)
    asked = branched_on(contract)
    return [*ruling.refused, *(n.text for n in ruling.requires if not set(n.nodes) <= asked)]


def check(contract, about, text):
    """(evidence, None, None), or (None, why not, what the solvers said to the claim that failed)"""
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
        return {**facts, "region": r.id, "contract": r.digest}, None, None
    except planner.No as e:
        return None, str(e), getattr(e, "answers", None)
    except TimeoutError:
        return None, f"not decided in {planner.SECONDS} s", None
    except (verify.Unsupported, KeyError, ValueError, IndexError, RecursionError) as e:  # the last one: a formula that is too deep for what follows operands by calling itself
        return None, f"error {e!r}", None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def turn(contract, about, text):
    """(evidence, None) or (None, why not). What was proved is remembered, together with every file that has a part in it."""
    path = proofs._place("coldexit turn", [contract, about, text, *planner.settings()], [*HERE, *planner.files()])
    if (row := proofs.reread(path)) is not None:
        return row, None
    facts, why, _ = check(contract, about, text)
    if facts:
        proofs.publish(path, json.dumps(facts))
    return facts, why


# -- the machine code -----------------------------------------------------------------------------------------------------------------

NAME = r"pare_coldexit_[0-9a-f]+_\d+"
FLOW = iced.FlowControl
TRAPS = {getattr(M, x) for x in "SYSCALL SYSENTER SYSRET SYSEXIT UD0 UD1 UD2 INT INT1 INT3 INTO HLT DIV IDIV".split()}


def functions(path):
    """{name: body} of the functions without branches, those that are read and not compiled"""
    return dict(re.findall(r"^define [^@\n]*@(pare_coldexit_(?:enter|page)_\w+)\([^\n]*\{\n(.*?)^\}", Path(path).read_text(), re.M | re.S))


def compiled(path, names=None):
    """{function: machine code} of the blocks, in the way of `machine.compiled`, which knows other names"""
    text = Path(path).read_bytes()
    store = machine.OUT / "blocks" / hashlib.sha256(b"coldexit" + text + Path(__file__).read_bytes() + Path(machine.__file__).read_bytes()).hexdigest()[:24]
    names = [n for n in re.findall(rf"^define [^@]*@({NAME})\(", text.decode(), re.M) if names is None or n in names]
    todo = [n for n in names if not (store / n).exists()]
    if todo:
        store.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            machine.run(kernels.LLVM / "opt", "-passes=default<O3>", path, "-o", d / "k.bc")
            machine.run(kernels.LLVM / "llc", "-O3", "-function-sections", "-filetype=obj", d / "k.bc", "-o", d / "k.o")
            for n in todo:
                (d / "one.ld").write_text("SECTIONS { .text 0 : SUBALIGN(32) { *(.text.%s) *(.rodata*) } /DISCARD/ : { *(*) } }" % n)
                machine.run("ld", "--unresolved-symbols=ignore-all", "-T", d / "one.ld", "-e", n, d / "k.o", "-o", d / "k.elf")  # a call of `memcpy` is refused by `harmless`
                machine.run("objcopy", "-O", "binary", "--only-section=.text", d / "k.elf", d / "k.bin")
                proofs.publish(store / n, machine.strip_unreferenced_rodata((d / "k.bin").read_bytes()).hex())
    return {n: bytes.fromhex((store / n).read_text()) for n in names}


CALLED = 1000  # instructions that a call stands for in `paths`. Nobody knows what it runs, and no block with one may look cheaper than another one


def paths(code):
    """The instructions of every path through a block, each up to its return or its first call. There are no loops in a block. This is for the price and proves nothing: many turns
    that all write one value are a call of `memset`, and `harmless` refuses that. An error here would stop the planner for all loops of the module: it expects none from a price."""
    out, work = [], [(0, [])]
    while work:
        at, done = work.pop()
        while True:
            ins = iced.Decoder(64, code[at:at + 15], ip=at).decode()
            if ins.is_invalid or len(done) > 5000 or len(out) > 64:
                raise ValueError("a block that cannot be decoded")
            done.append(ins)
            if ins.flow_control == FLOW.RETURN:
                out.append(done)
                break
            if ins.flow_control == FLOW.CONDITIONAL_BRANCH:
                work.append((ins.near_branch_target, list(done)))
            elif ins.flow_control in (FLOW.CALL, FLOW.INDIRECT_CALL) or ins.flow_control == FLOW.UNCONDITIONAL_BRANCH and not ins.near_branch_target:
                out.append(done + [ins] * (CALLED - 1))  # a jump to 0 is a call too, the last thing that a block does: `ld` puts there what it does not know
                break
            elif ins.flow_control not in (FLOW.NEXT, FLOW.UNCONDITIONAL_BRANCH):
                raise ValueError(f"a block with {str(ins)}")
            at = ins.near_branch_target if ins.flow_control == FLOW.UNCONDITIONAL_BRANCH else ins.next_ip
    return out


def harmless(prog):
    """CI-3, the part that needs no solver: nothing in here calls, returns to the system, traps on purpose, or divides."""
    for ip in sorted(prog.reachable):
        ins = prog.ins[ip]
        require(ins.mnemonic not in TRAPS, f"{ins} in a block")
        require(ins.flow_control in (FLOW.NEXT, FLOW.RETURN, FLOW.CONDITIONAL_BRANCH, FLOW.UNCONDITIONAL_BRANCH), f"{ins} in a block")


class _Watched(I.RegionEnv):
    """Memory that writes down what is read and written on the way: `reads` and `writes` as (stream, offset, bytes);
    `looked` as (table, how far from its root, bytes). A table holds a function of that distance, one byte at a time.
    How large it is nobody knows here, so an access has to be shown to be one of a turn."""
    tables, reads, writes, looked = (), (), (), ()

    def fork(self):
        other = super().fork()
        other.__class__, other.tables, other.reads, other.writes, other.looked = _Watched, self.tables, self.reads, self.writes, self.looked
        return other

    def _check(self, st, r, delta, n, align, ip, write):
        super()._check(st, r, delta, n, align, ip, write)
        if r.name.startswith("stream"):
            if write:
                self.writes += ((int(r.name[6:]), delta, n),)
            else:
                self.reads += ((int(r.name[6:]), delta, n),)

    def _lookup(self, st, addr, n, align, ip):
        for k, (base, holds) in enumerate(self.tables):
            far = z.simplify(addr - base)
            if not proofs.variables(far) & {str(b) for b, _ in self.tables}:
                require(align == 1, f"an aligned load from a table at {ip:#x}")
                self.looked += ((k, far, n),)
                return from_bytes([holds(far + bv(i)) for i in range(n)])
        return super()._lookup(st, addr, n, align, ip)


def _needs_strided_order(turn):
    """True when any written stream has inter-element gaps or any stream uses the smaller FAR turn limit."""
    if strided_proofs.most(turn) != proofs.MOST:
        return True
    by_stream = {}
    for o in turn.d["outs"]:
        by_stream.setdefault(o["stream"], []).extend(o["elements"])
    for k, elems in by_stream.items():
        step = abs(turn.streams[k]["stride"])
        covered = sorted((off, off + turn.nodes[n]["w"] // 8) for off, n in elems)
        if not covered or covered[-1][1] - covered[0][0] != step or any(a[1] != b[0] for a, b in zip(covered, covered[1:])):
            return True
    return False


def is_sparse(turn):
    """True when any stream has inter-element read/write gaps or needs the FAR turn limit."""
    if _needs_strided_order(turn):
        return True
    for k, s in enumerate(turn.streams):
        step = abs(s["stride"])
        if s["reads"]:
            gets = strided_proofs.joined(strided_proofs.fetched(turn, k))
            if not gets or len(gets) > 1 or gets[0][1] - gets[0][0] < step:
                return True
    return False


def sparse_stream_claims(proof, st, turn, w, env, went, skip_streams=frozenset()):
    """Per-byte SMT claims for sparse streams: every read is loaded by a turn, every write is stored by a turn,
    and every byte outside stored offsets holds its initial value (mirrors `strided_proofs._questions`)."""
    o, g, before = z.BitVec("offset", 64), z.BitVec("gap", 64), z.BitVec("before", 8)
    for k, s in enumerate(turn.streams):
        if k in skip_streams:
            continue
        step = s["stride"]
        reads_allowed = strided_proofs.loaded(turn, k, w)
        writes_allowed = strided_proofs.together(strided_proofs.stored(turn, k), step, w)
        touched_r = sorted({(delta, delta + n) for j, delta, n in env.reads if j == k})
        if touched_r:
            proof.claim(f"reads of stream {k}", st, z.Implies(went, z.Implies(strided_proofs.one_of(o, touched_r), strided_proofs.one_of(o, reads_allowed))))
        touched_w = sorted({(delta, delta + n) for j, delta, n in env.writes if j == k})
        if touched_w:
            proof.claim(f"writes of stream {k}", st, z.Implies(went, z.Implies(strided_proofs.one_of(o, touched_w), strided_proofs.one_of(o, writes_allowed))))
        after, links, own = before, [], {at for lo, hi in writes_allowed for at in range(lo, hi)}
        for (name, at), (val, i) in sorted((x for x in env.written.items() if x[0][0] == f"stream{k}"), key=lambda x: x[0][1]):
            if at in own:
                after = z.If(g == bv(at), z.BitVec(f"stored_{k}_{at & 0xFFFFFFFFFFFFFFFF:x}", 8), after)
            else:
                after = z.If(g == bv(at), extract(8 * i + 7, 8 * i, val), after)
                links.append(z.Implies(g == bv(at), before == env.initial(name, at, 1)))
        proof.claim(f"gaps of stream {k}", st, z.Implies(conj(went, z.Not(strided_proofs.one_of(g, writes_allowed)), *links), after == before))


def _remembered(name, subject, prove, files=HERE):
    """`proofs.remembered`, preserving solver verdicts (`bitwuzla_status`, `z3_status`) on failed proofs without touching proved rows."""
    verdicts = {}

    def run():
        r = prove()
        if not r.verified and r.details.get("failed"):
            verdicts["status"] = {"bitwuzla_status": r.bitwuzla_status, "z3_status": r.z3_status}
            verdicts["lasting"] = proofs.lasting(r.details)
        return r

    row = proofs.remembered(name, subject, run, files)
    if not row.get("proved") and verdicts and "bitwuzla_status" not in row:
        row = {**row, **verdicts["status"]}
        if verdicts["lasting"]:
            proofs.refuse(proofs.doubt(name, subject, files), row)
    return row


def ran(code, spec, turn):
    """(proof, the state at the end of each path, the pointers). `spec` says what the first phase may read."""
    w, streams, sparse = spec["lanes"], turn.streams, is_sparse(turn)
    names = ["numbers", *(f"stream{i}" for i in range(len(streams))), *(f"table{i}" for i in range(len(turn.looks)))]
    require(len(names) <= len(ARGS), "too many arguments")
    pointers = z.BitVecs(" ".join(names), 64)
    areas = [I.Region("numbers", pointers[0], 8 * len(spec["numbers"]), word=8)]
    for i, s in enumerate(streams):
        lo, hi = proofs.extent(s, w)
        if sparse:
            around = ((lo - strided_proofs.AROUND, hi + strided_proofs.AROUND),)
            areas.append(I.Region(f"stream{i}", pointers[1 + i], hi - lo, word=1, writable=True, reads=around, writes=around))
        else:
            size = {turn.nodes[j]["w"] // 8 for j, n in enumerate(turn.nodes) if n["op"] == "load" and turn.place(j)[:2] == ("stream", i)} | {abs(s["stride"])}
            areas.append(I.Region(f"stream{i}", pointers[1 + i], hi - lo, word=size.pop() if len(size) == 1 else 1, writable=s["writes"],
                                  reads=((lo, hi) if s["reads"] else (0, 0),), writes=((lo, hi) if s["writes"] else (0, 0),)))
    prog = I.Program(code)
    harmless(prog)
    proof = I.Bounded(prog, spec["name"], dict(zip(ARGS, pointers)), areas)
    # The calling convention: rsp + 8 is a multiple of 16 when a function starts.
    proof.start.env.regions["stack"] = I.Region("stack", proof.entry[X.RSP] - bv(1016), 1016, writable=True, align=16, unset=lambda d: True)
    env = _Watched(proof, list(proof.start.env.regions.values()))
    env.tables = tuple((pointers[1 + len(streams) + k], z.Function(f"table{k}_holds", z.BitVecSort(64), z.BitVecSort(8))) for k in range(len(turn.looks)))
    proof.start.env = env
    return proof, env


class Values:
    """The formulas of a turn for each lane of a block, over what the block is given. Memory is what it was before."""

    def __init__(self, turn, spec, env):
        self.turn, self.env, self.first, self.atoms, self.memos = turn, env, None, {}, {}
        for k, node in enumerate(spec["numbers"]):
            v = env.initial("numbers", 8 * k, 8)
            if node < 0:
                self.first = v
            else:
                self.atoms[node] = extract(turn.nodes[node]["w"] - 1, 0, v)

    def __call__(self, lane, node):
        turn, env = self.turn, self.env

        def leaf(j, n):
            if j in self.atoms:
                return self.atoms[j]
            if n["op"] == "turn":
                require(self.first is not None, "the block does not know the turn")
                return extract(n["w"] - 1, 0, self.first + bv(lane))
            if n["op"] == "load":
                kind, k, at = turn.place(j)
                if kind == "look":
                    return from_bytes([env.tables[k][1](self.far(lane, k) + bv(i)) for i in range(turn.looks[k]["bytes"])])
                require(kind == "stream", "a load from somewhere else")
                return env.initial(f"stream{k}", at + lane * turn.streams[k]["stride"], n["w"] // 8)
            require(n["op"] not in ("sym", "init", "start"), f"the block does not know node {j}")
            return None
        return turn.value(Z3, node, leaf, self.memos.setdefault(lane, {}))

    def wide(self, lane, node):
        x = self(lane, node)
        return z.ZeroExt(64 - x.size(), x) if x.size() < 64 else x

    def far(self, lane, k):
        """How far from its root table k is read in this turn"""
        look = self.turn.looks[k]
        return self.wide(lane, look["index"]) * bv(look["scale"])

    def sane(self, lane, node):
        """A shift by too much has no value in the source, and `Check` proves that there is none in a turn that takes place."""
        nodes = self.turn.nodes
        return [z.ULT(self(lane, nodes[j]["a"][1]), bv(nodes[j]["w"], nodes[j]["w"])) for j in self.turn.counts(self.turn.below([node]))]


def lanewise(x):
    """The same formula, but `x & x == 0` for x = a ^ b, which is how a block asks whether two vectors are equal, says a == b, and that for each lane of its own.
    Otherwise Z3 takes the products in the lanes apart, and does not find them again in the turn."""
    memo = {}

    def pieces(y):
        return [p for c in y.children() for p in pieces(c)] if y.decl().kind() == z.Z3_OP_CONCAT else [y]

    def go(y):
        if y.get_id() not in memo:
            out = y
            if z.is_and(y) or z.is_or(y) or z.is_not(y) or z.is_implies(y):
                out = y.decl()(*[go(c) for c in y.children()])
            elif z.is_eq(y) and z.is_bv(y.arg(0)):
                zero, other = y.children() if z.is_bv_value(y.arg(0)) else reversed(y.children())
                while other.decl().kind() == z.Z3_OP_BAND and other.num_args() == 2 and other.arg(0).eq(other.arg(1)):
                    other = other.arg(0)
                if z.is_bv_value(zero) and not zero.as_long() and other.decl().kind() == z.Z3_OP_BXOR and other.num_args() == 2:
                    a, b = map(pieces, other.children())
                    if [p.size() for p in a] == [p.size() for p in b]:
                        out = conj(*[p == q for p, q in zip(a, b)])
            memo[y.get_id()] = out, y  # `y` stays alive, so its number is not given away
        return memo[y.get_id()][0]
    return go(x)


def block_queries(turn, spec, code):
    w, streams, sparse = spec["lanes"], turn.streams, is_sparse(turn)
    require(w in LANES and turn.d["outs"], "a block of another kind")
    asks = {k: (low, high) for k, low, high in spec["asks"]}
    require(asks == {a["stream"]: (a["low"], a["high"] + (w - 1) * streams[a["stream"]]["stride"]) for a in turn.asks} and len(asks) == len(spec["asks"]), "the block asks about other bytes than the turn")
    proof, start = ran(code, spec, turn)
    value = Values(turn, spec, start)
    promised = {(f"stream{o['stream']}", off + lane * streams[o["stream"]]["stride"] + i) for o in turn.d["outs"] for off, n in o["elements"] for lane in range(w) for i in range(turn.nodes[n]["w"] // 8)}
    done = 0
    for st in proof.paths():
        env, rax = st.env, z.simplify(extract(31, 0, st.gpr[X.RAX]))
        went, gone = rax == bv(0, 32), rax != bv(0, 32)
        # CI-2 (1): a guard that fires is seen.
        for lane in range(w):
            for i, g in enumerate(turn.d["stop"]):
                proof.claim(f"seen {lane} {i}", st, z.Implies(conj(value(lane, g["node"]) == bv(0 if g["is"] else 1, 1), *value.sane(lane, g["node"])), gone))
        # CI-2 (2): who says that a turn leaves has written nothing.
        written = {at for at in env.written if at[0] != "stack"}
        if written:
            proof.claim("rollback", st, went)
        # CI-3: and has neither looked anything up nor read what only the second phase may read.
        for k, far, n in env.looked:
            own = [value.far(lane, k) for lane in range(w)]
            size = turn.looks[k]["bytes"]
            same = next((x for x in own if n <= size and z.is_true(z.simplify(far == x))), None)
            proof.claim("speculative lookup", st, went)
            if same is None:
                proof.claim("lookup of no turn", st, disj(*[conj(z.ULT(far - x, bv(size)), z.ULE(far - x + bv(n), bv(size))) for x in own]))
        if any(not (k in asks and asks[k][0] <= at and at + n <= asks[k][1]) for k, at, n in env.reads):
            proof.claim("speculative load", st, went)
        if z.is_bv_value(rax) and rax.as_long():
            continue
        # CI-2 (3): who does not, has done all turns, and nothing else.
        done += 1
        if sparse:
            sparse_stream_claims(proof, st, turn, w, env, went)
        else:
            require(written == promised, "the block writes other bytes than its turns")
        for o in turn.d["outs"]:
            for off, node in o["elements"]:
                for lane in range(w):
                    at, n = off + lane * streams[o["stream"]]["stride"], turn.nodes[node]["w"] // 8
                    (got,) = proofs.narrow([env.read(f"stream{o['stream']}", at, n)])
                    proof.claim(f"stream {o['stream']} byte {at}", st, z.Implies(conj(went, *value.sane(lane, node)), got == value(lane, node)))
    require(done, "a block that never does anything")
    if sparse:
        sums = strided_proofs.Sums()
        out = [(name, lanewise(sums.goal(q))) for name, q in proof.queries()]
        return out + [(f"sums {i}", bad) for i, bad in enumerate(sums.asked.values())]
    return [(name, lanewise(q)) for name, q in proof.queries()]


def block(text, spec, code):
    about = {"code": hashlib.sha256(code).hexdigest(), "lanes": spec["lanes"]}
    return _remembered(f"block {spec['name']}", [text, spec, about["code"]], lambda: solver.conclude(spec["name"], lambda: block_queries(Turn(text), spec, code), about, budget_ms=proofs.BUDGET_MS), HERE)


# -- CI-4: the code in front, and pages -------------------------------------------------------------------------------------------------

def least_turns(turn, spec, body):
    """What `proofs.entrance_queries` knows about the number of turns: (values from outside, `Count`)"""
    known = proofs.Outside(turn, spec["numbers"])

    def number(at):
        x = known.atoms[spec["numbers"][at // 8]]
        return z.ZeroExt(64 - x.size(), x) if x.size() < 64 else x
    return known, proofs.Count(*proofs.read_ir(body, number), z.BitVec("t", 64))


def besides(name, look, table, end, start, size, near):
    """A table with `end` entries, and an area [start, start + size), have no byte in common if `near` is so. Asked for the two distances between them, as `apart` in
    `proofs.entrance_queries`: `intervals` there says why they are enough, and the code in front of the loop asks for the same ones. Byte by byte, with a product for the entry on one
    side, it was 2 to 6 s for both solvers, and now it is less than 0.1 s. `table`: entry i lies in the first end * scale + bytes bytes. `near` says how large `end` is."""
    i, r = z.BitVecs("i r", 64)
    scale, length = bv(look["scale"]), end * bv(look["scale"]) + bv(look["bytes"])
    few = [g for g in near if proofs.variables(g) and proofs.variables(g) <= proofs.variables(end)]
    yield f"table {name}", conj(*few, z.ULT(i, end), z.ULT(r, bv(look["bytes"])), z.Not(z.ULT(i * scale + r, length)))
    apart, gap = conj(*near, z.Not(conj(z.UGE(table - start, size), z.UGE(start - table, length)))), z.BitVec("gap", 64)
    for v in sorted(proofs.variables(table)):  # the distance gets a name, and the pointer to the table is what follows from it, as in `proofs.solved`: then all else cancels out
        pointer = z.BitVec(v, 64)
        here = start + gap - z.substitute(table, (pointer, bv(0)))
        if v not in proofs.variables(here):
            yield f"place {name}", conj(gap == table - start, pointer != here)
            apart = z.simplify(z.substitute(apart, (pointer, here)))
            break
    yield f"beside {name}", apart


def beside_queries(turn, spec, body):
    """A table [root, root + end * scale + bytes) and an area that the loop writes, where LLVM does not know that they are apart"""
    if not any(ask for *_, ask in turn.d["beside"]):
        return
    known, bound = least_turns(turn, spec, body)
    count, areas = bound.count, turn.streams + turn.blocks
    limit = strided_proofs.most(turn)
    steps = sorted({abs(s["stride"]) for s in turn.streams})
    swaps = [((bound.value - bv(1)) * bv(d), z.BitVec(f"reach{d}", 64)) for d in steps]  # no multiplication is left in the question
    limits = [z.ULE(new, bv(limit * d)) for d, (_, new) in zip(steps, swaps)]
    yield "at most, beside", conj(*bound.given, z.UGT(count, bv(limit)))
    for k, a, ask in turn.d["beside"]:
        if not ask:
            continue
        x, area = turn.looks[k], areas[a]
        table, end, root = (known.at(n, None) for n in (x["root"], x["bound"], area["root"]))
        end = z.ZeroExt(64 - end.size(), end) if end.size() < 64 else end
        reach = z.BitVec(f"reach{abs(area['stride'])}", 64) if "stride" in area else bv(0)
        down = bv(0) if area.get("stride", 1) > 0 else reach
        near = [z.substitute(g, *swaps) for g in bound.given]
        near = [g for g in near if not proofs.variables(g) & {"turns"}]
        yield from besides(f"{k} {a}", x, table, end, root + bv(area["lo"]) - down, bv(area["hi"] - area["lo"]) + reach, [*near, *limits])


def entrance_queries(turn, spec, body, lanes):
    require(all(0 < abs(s["stride"]) <= strided_proofs.LONGEST_STEP for s in turn.streams), "steps that are too long")
    if is_sparse(turn) or any(s["stride"] < 0 for s in turn.streams):
        yield from strided_proofs.entrance_queries(turn, spec, body, True)
    else:
        yield from proofs.entrance_queries(turn, spec, body, True)
    yield from beside_queries(turn, spec, body)
    _, bound = least_turns(turn, spec, body)
    yield "a whole block", conj(*bound.sure, z.ULT(bound.value, bv(lanes)))


def entrance(text, spec, body, lanes):
    return _remembered(f"entrance {spec['name']}", [text, spec, body, lanes], lambda: solver.conclude(spec["name"], lambda: list(entrance_queries(Turn(text), spec, body, lanes)), {}, budget_ms=proofs.BUDGET_MS), HERE)


def page_queries(turn, spec, body):
    """`body` tells by how many turns a block goes back, of the turns that are done and of the address of byte 0 of each stream in the next turn."""
    head, w = spec["page"], spec["lanes"]
    require(head is not None and turn.asks, "nobody asks about a page")
    names = head["numbers"]
    given = {n: z.BitVec("done" if n < 0 else f"start{n}", 64) for n in names}
    back, _, minima = proofs.read_ir(body, lambda at: given[names[at // 8]])
    require(not minima and sorted(names) == sorted([-1, *(a["stream"] for a in turn.asks)]), "a page of another kind")
    stays = z.ULT(back, bv(w))
    yield "turns that are not there", conj(stays, z.UGT(back, given[-1]))
    x, page = z.BitVec("x", 64), lambda a: z.LShR(a, bv(12))
    for a, (k, low, high) in zip(turn.asks, spec["asks"]):
        step = turn.streams[k]["stride"]
        require(k == a["stream"] and low == a["low"] and 0 < step and high - low <= PAGE and high == a["high"] + (w - 1) * step, "a block of this size and place")
        start = given[k] - back * bv(step)  # `readable`: a turn there reads the bytes `low` and `sure` for certain
        yield f"stream {k}", conj(stays, x >= bv(low), x < bv(high), page(start + x) != page(start + bv(a["low"])), page(start + x) != page(start + bv(a["sure"])))


def page(text, spec, body):
    return _remembered(f"page {spec['page']['name']}", [text, spec, body], lambda: solver.conclude("page", lambda: list(page_queries(Turn(text), spec, body)), {}, budget_ms=proofs.BUDGET_MS), HERE)


def order_queries(turn):
    """A block does the loads of all its turns before any store, and so does a turn: none may read what an earlier turn wrote."""
    require(all(0 < abs(s["stride"]) <= strided_proofs.LONGEST_STEP for s in turn.streams), "steps that are too long")
    return list(strided_proofs.order_queries(turn) if _needs_strided_order(turn) else proofs.order_queries(turn))


def order(text):
    """A block does the loads of all its turns before any store, and so does a turn: none may read what an earlier turn wrote."""
    return _remembered("order coldexit", text, lambda: solver.conclude("order", lambda: order_queries(Turn(text))), HERE)
