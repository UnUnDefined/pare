#!/usr/bin/env python3
"""Proofs behind the reductions of llvm-plugin/evis/evis_vec_reduce.cpp: sums, minima, bits put together, W lanes at a time. Bitwuzla and Z3
both have to agree to everything. `reduce_planner.py` asks for them, loop by loop.

  turn      R0. A turn of the contract of layer 1 is phi' = op(phi, element) for every reduction, and does for the rest what the plugin says.
            Nothing else in the turn sees a reduction: the contract does the same turn twice, with other numbers in its reductions, and
            every way out, every store and every other carried value has to be the same. Data does not end the loop. `check`
  laws      R1. op is associative and commutative and has the identity that the lanes begin with, for this operation at this width.
            `laws`
  block     R2. The machine code of a block does lane = op(lane, element) with the element of its own turn, for all data. It writes what
            W turns write, and reads and writes nothing else. `block`
  fold      R3. The machine code behind the fast loop is op(.. op(op(init, lane 0), lane 1) .., lane W - 1). `fold`
  induction R4. From these: after any number of blocks, for any W, the fold is what the loop has after as many turns. `induction`

`entrance` and `order` are those of `proofs.py`. What is not proved is the same as there: that LLVM compiles block and fold in their place to
what it makes of them alone, and what `lowerReduce` does around them. `tools/test_evis_vec_reduce.py` runs compiled loops for that reason.

Floating-point sums have no lanes here: (a + b) + c is not a + (b + c), and no flag of an instruction is taken for a proof that it does not matter.
The walker keeps their order (`ORDERED`): W turns at a time calculate what goes into the sum, and one number after the other goes into the one sum that there is.
No law stands behind that. `in_order` is all that a block of it has to be, and the solvers know nothing of fadd but that equal bits give equal bits.
"""
import functools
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

import z3 as z  # noqa: E402
from pare_contract import region as regions, verify  # noqa: E402
from pare_opt_x86_ext import kernels, machine, planner, proofs, reduce_isa, turns  # noqa: E402
from pare_opt_x86_ext.machine import I, X, Z3  # noqa: E402
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import bv, conj, extract, require  # noqa: E402

SLOT = 32  # bytes between two vectors in `acc_in` and `acc_out`: SlotBytes in the plugin
MOST = 4  # reductions in one loop
WIDTHS = (8, 16, 32, 64)
LANES = (4, 8, 16, 32)
ARGS = proofs.ARGS
HERE = proofs.HERE


# -- the operations ---------------------------------------------------------------------------------------------------------

OPS = {"add": lambda x, y: x + y, "xor": lambda x, y: x ^ y, "or": lambda x, y: x | y, "and": lambda x, y: x & y,
       "umin": lambda x, y: z.If(z.ULT(x, y), x, y), "umax": lambda x, y: z.If(z.ULT(x, y), y, x), "smin": lambda x, y: z.If(x < y, x, y), "smax": lambda x, y: z.If(x < y, y, x)}


def identity(op, w):
    known(op, w)
    return {"and": (1 << w) - 1, "umin": (1 << w) - 1, "smin": (1 << w - 1) - 1, "smax": 1 << w - 1}.get(op, 0)


def known(op, w):
    """Every way in here asks this first. `fadd_reassoc` is an operation of the header that has no place in this file."""
    require(op in OPS, f"{op} is not one of the reductions that are proved: {', '.join(OPS)}")
    require(w in WIDTHS, f"a reduction of {w} bits")
    return OPS[op]


# Sums that keep the order of the loop, by the operation that a turn does: phi' = op(phi, number), the phi first. x - y is one of its own, since x + (-y) can be another NaN.
ORDERED = {"fadd_ordered": "fadd", "fsub_ordered": "fsub", "fmul_ordered": "fmul"}
ORDERED_WIDTHS = (32, 64)


def in_order(op, w, first, numbers, masks=None):
    """op(.. op(op(first, number 0), number 1) .., number W - 1), as Z3 terms. `masks`: a turn whose bit is 0 leaves the number as it is.

    `ieee_fadd_64_64_64` and its like are functions without a meaning, so this is equal to what a block leaves only if the block does the same operations on the same bits in the same
    order: whatever the processor does with -0.0, a denormal number, an infinity or two NaNs, it does it here and there. The lemma that x + y is y + x must not be on."""
    require(op in ORDERED and w in ORDERED_WIDTHS, f"{op} of {w} bits is no sum that keeps its order")
    require(not Z3.loose, "a sum in the order of the loop is compared bit for bit")
    for k, x in enumerate(numbers):
        after = Z3.ieee(ORDERED[op], w, [first, x])
        first = after if masks is None else z.If(masks[k], after, first)
    return first


def in_terms(b, op, x, y):
    """The same operation over the terms of a contract"""
    if op == "add":
        return b.add(x, y)
    if op in ("xor", "and", "or"):
        return getattr(b, op if op == "xor" else op + "_")(x, y)
    less = b.ult(x, y) if op[0] == "u" else b.slt(x, y)
    return b.ite(less, x, y) if op[1:] == "min" else b.ite(less, y, x)


# -- R1 and R4: the operation -------------------------------------------------------------------------------------------------

def law_queries(run, w, neutral):
    """`run`: any function of two numbers. The laws hold if nobody finds numbers for these."""
    a, b, c = z.BitVecs("a b c", w)
    yield "associative", run(run(a, b), c) != run(a, run(b, c))
    yield "commutative", run(a, b) != run(b, a)
    yield "identity", z.Or(run(a, bv(neutral, w)) != a, run(bv(neutral, w), a) != a)


def laws(op, w):
    run = known(op, w)
    return proofs.remembered(f"laws {op} {w}", [op, w], lambda: solver.conclude("laws", lambda: list(law_queries(run, w, identity(op, w))), {}), HERE)


def induction_queries(run, w, neutral):
    """Lanes A0 .. and what the loop itself has, S. They fit together if S = fold(init, A), where fold(x, A) = (.. (x o A0) o A1 ..).

      start  All lanes are the identity: fold(init, A) = init, one lane after the other.
      turns  W turns of the loop make S o e0 o e1 .. of S. That is S o E with E = identity o e0 o e1 .., one turn after the other.
      lanes  A block makes Ai o ei of every lane. Then fold(init, A') = fold(init, A) o E, one lane after the other: let p be the fold up
             to a lane, with p' = p o q where q is E up to it. The next lane has a, the next element is e:
             p' o (a o e) = (p o a) o (q o e).
      ends   So S' = S o E = fold(init, A) o E = fold(init, A').

    W stands in none of these, nor the number of blocks, so this holds for all of them. The turns that are left are done by the loop as it
    was, from fold(init, A) on."""
    init, s, e, p, q, a, folded, whole = z.BitVecs("init s e p q a folded whole", w)
    one = bv(neutral, w)
    yield "start", run(init, one) != init
    yield "turns, none", s != run(s, one)
    yield "turns, one more", run(run(s, q), e) != run(s, run(q, e))
    yield "lanes, none", init != run(init, one)
    yield "lanes, one more", run(run(p, q), run(a, e)) != run(run(p, a), run(q, e))
    yield "ends", conj(s == folded, whole == run(folded, q), run(s, q) != whole)


def induction(op, w):
    run = known(op, w)
    return proofs.remembered(f"induction {op} {w}", [op, w], lambda: solver.conclude("induction", lambda: list(induction_queries(run, w, identity(op, w))), {}, budget_ms=60000), HERE)


# -- R0: a turn ---------------------------------------------------------------------------------------------------------------

class No(planner.No):
    """Why a loop is not lowered, and if two solvers were asked what they say to "is there a counterexample?"."""

    def __init__(self, why, answers=None):
        super().__init__(why)
        self.answers = answers


class Check(planner.Check):
    """`planner.Check` for a loop with reductions. A phi that is one begins a turn with a number about which nothing is known."""

    def claim(self, goal, why, hyps=None):
        self.goals += 1
        if not self.sure(goal, hyps):
            b, given = self.b, self.hyps if hyps is None else hyps
            said = solver.dual(verify.smtlib([*given, b.inv(b.rebuild(goal, self.wide, {}))], True))
            raise No(why, (said["bitwuzla"], said["z3"]))

    def seen(self):
        """The turn with every element as if it were carried on: what is asked about all that a turn needs is asked about these too."""
        t = self.said.t
        return turns.Turn(dict(t.d, slots=t.slots + [{"now": r["lane_node"]} for r in t.d["reductions"]]))

    def readable(self, memory):
        t, self.said.t = self.said.t, self.seen()
        try:
            super().readable(memory)
        finally:
            self.said.t = t

    def beginnings(self, phis, header):
        """What each phi is when turn K begins: a formula, or the symbol of a reduction. ({number of a phi: its slot}, {.. : its reduction}, values)"""
        b, said, t = self.b, self.said, self.said.t
        slots, sums, start = {}, {}, [None] * len(phis)
        for s in t.slots:
            if "phi" not in s or (i := phis.get((header, s["phi"]))) is None:
                raise No("a carried value that the contract does not have")
            first, form = said.at(s["first"], None), said.at(s["form"])
            told = self.sure(b.eq(first, said.at(s["form"], None)), self.entry)
            init = self.loop.phis[i]["init"]
            if told and not (t.nodes[s["first"]].get("of") == {"other": "undef"} and self.loop.nodes[init]["op"] == "undef"):
                self.claim(b.eq(self.loop.value(init, {}), first), "a carried value begins with something else", self.entry)
            slots[i], start[i] = s, form if told else b.sym(f"free{i}", form.w)
            self.claim(b.eq(said.at(s["now"]), said.at(s["form"], 1)), "a carried value has another formula in the next turn")
        for r in t.d["reductions"]:
            i = phis.get((header, r["phi_index"]))
            if i is None or i in slots or i in sums:
                raise No("a reduction that the contract does not have")
            if r["op"] not in OPS or r["width"] not in WIDTHS or r["identity"] != identity(r["op"], r["width"]):
                raise No("a reduction with an operation or an identity that is not known")
            if any(t.nodes[r[k]]["w"] != r["width"] for k in ("acc_node", "init_node", "lane_node")) or t.nodes[r["acc_node"]]["op"] != "sym":
                raise No("a reduction of another width")
            self.claim(b.eq(self.loop.value(self.loop.phis[i]["init"], {}), said.at(r["init_node"], None)), "a reduction begins with something else", self.entry)
            sums[i], start[i] = r, said.at(r["acc_node"])
        if None in start:
            raise No("a carried value that the plugin does not mention")
        return slots, sums, start

    def turn(self, start):
        memory = planner.Areas(self)
        return self.loop.step(start, self.said.k, memory), memory

    def alone(self, slots, sums, start):
        """Twice the same turn, but the reductions hold other numbers. If anything besides them can be told apart, it has seen them. This asks
        the contract only; what the plugin says about the turn has no part in it but where the areas of memory are."""
        b = self.b
        other = [b.sym(f"other{i}", x.w) if i in sums else x for i, x in enumerate(start)]
        (one, first), (two, second) = self.turn(start), self.turn(other)
        for i, (x, y) in enumerate(zip([*one.exits, one.back], [*two.exits, two.back])):
            self.claim(b.eq(x, y), "a reduction decides whether the loop goes on")
        for i in slots:
            self.claim(b.eq(one.next[i], two.next[i]), "another carried value sees a reduction")
        if first.wrote.keys() != second.wrote.keys() or [x[:3] for x in first.did] != [x[:3] for x in second.did]:
            raise No("a reduction decides about an address")
        for k, off in first.wrote:
            self.claim(b.eq(first.glue([first.wrote[k, off]]), second.glue([second.wrote[k, off]])), "a store sees a reduction")
        for (*_, x), (*_, y) in zip(first.did, second.did):
            self.claim(b.eq(x, y), "a reduction decides whether something is read")
        for i, r in sums.items():  # what is added is the same: op(phi, e) and op(phi', e) with one e, which is the one of the plugin
            self.claim(b.eq(two.next[i], in_terms(b, r["op"], other[i], self.said.at(r["lane_node"]))), "what goes into a reduction is something else")
        return one, first

    def run(self):
        b, said, t, c = self.b, self.said, self.said.t, self.loop.c
        if t.d["stop"] or t.d["paged"]:
            raise No("data can end the loop, and a turn of a reduction cannot be taken back")
        if t.tables or t.blocks or t.d["kept"] or t.d["scratch"] or t.d["copy"]:
            raise No("a loop with more than streams, counters and reductions")
        if not 1 <= len(t.d["reductions"]) <= MOST:
            raise No("no reductions, or more than there are registers for")
        numbers = {r["acc_node"] for r in t.d["reductions"]}
        others = [n for o in t.d["outs"] for _, n in o["elements"]] + [s[k] for s in t.slots for k in ("first", "form", "now")] + [r[k] for r in t.d["reductions"] for k in ("lane_node", "init_node")]
        others += [g["node"] for k in ("once", "count") for g in t.d[k]] + t.d["late"] + [s["root"] for s in t.streams]
        if numbers & t.below(others):
            raise No("a formula with a reduction in it")
        phis = {tuple(p["made_at"]): i for i, p in enumerate(self.loop.phis)}
        slots, sums, start = self.beginnings(phis, c["metadata"]["header_block"])
        step, memory = self.alone(slots, sums, start)
        for e in c["effects"]:
            if e["kind"] in planner.schema.CALLS:
                memory.never(self.loop.value(e["guard"], step.memo, self.loop.frame), "a turn calls something")
        self.hyps = self.hyps + [f for f in map(self.tidy, step.facts) if f.op != "const"]
        for x in step.exits:
            self.claim(b.inv(x), "a turn may leave the loop where the plugin says that it goes on")
        self.claim(step.back, "a turn may not go on")
        for when in {x.id: x for x in memory.when.values() if x is not None}.values():
            self.claim(when, "a turn writes something for some data only")
        self.both_ways(self.seen())
        for i, s in slots.items():
            self.claim(b.eq(step.next[i], said.at(s["now"])), "a carried value ends as something else")
        for i, r in sums.items():
            self.claim(b.eq(step.next[i], in_terms(b, r["op"], start[i], said.at(r["lane_node"]))), "a reduction does something else")
        left = dict(memory.wrote)
        for o in t.d["outs"]:
            for off, n in o["elements"]:
                got = [left.pop((o["stream"], off + i), None) for i in range(t.nodes[n]["w"] // 8)]
                if None in got:
                    raise No("a turn writes less than the plugin says")
                self.claim(b.eq(memory.glue(got), said.at(n)), "a turn writes something else")
        if left:
            raise No("a turn writes more than the plugin says")
        self.readable(memory)
        writes = [s["writes"] for s in t.streams]
        if {(i, j) for i in range(len(writes)) for j in range(i + 1, len(writes)) if writes[i] or writes[j]} != {(i, j) for i, j, _ in t.d["apart"]}:
            raise No("nobody asks whether two areas are apart")
        return {"goals": self.goals, "solver_queries": self.stats.queries, "rewritten": self.stats.rewritten}


def check(contract, about, text):
    """(evidence, None, None), or (None, why not, what the solvers said to the claim that failed). `planner.check` with the `Check` from here"""
    machine.quiet()
    signal.signal(signal.SIGALRM, planner._late)
    signal.setitimer(signal.ITIMER_REAL, planner.SECONDS)
    try:
        r = regions.RegionContract(contract)
        if not r.usable:
            raise No("the contract is not complete")
        planner.defined(contract)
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
    path = proofs._place("reduce turn", [contract, about, text, *planner.settings()], [*HERE, *planner.files()])
    if (row := proofs.reread(path)) is not None:
        return row, None
    facts, why, _ = check(contract, about, text)
    if facts:
        proofs.publish(path, json.dumps(facts))
    return facts, why


# -- the machine code -----------------------------------------------------------------------------------------------------------

NAMES = r"pare_(?:ext|fold)_\w+"


def compiled(path, names=None):
    """{function: machine code} for blocks and folds, made in the way of `machine.compiled`, which takes no folds"""
    text = Path(path).read_bytes()
    store = machine.OUT / "blocks" / hashlib.sha256(b"reduce" + text + Path(__file__).read_bytes() + Path(machine.__file__).read_bytes()).hexdigest()[:24]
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


def vectors(reductions, lanes):
    """The bytes of `acc_in` or `acc_out` that hold something"""
    return tuple((SLOT * i, SLOT * i + lanes * r["width"] // 8) for i, r in enumerate(reductions))


def ran(code, name, pointers, areas):
    """The state at the end of the only path through this code"""
    if strange := reduce_isa.unknown(code):
        raise solver.Reject(f"instructions without a rule: {', '.join(strange)}")
    proof = I.Bounded(I.Program(code), name, dict(zip(ARGS, pointers)), areas)
    proof.start.env.regions["stack"] = I.Region("stack", proof.entry[X.RSP] - bv(1016), 1016, writable=True, align=16, unset=lambda d: True)
    (st,) = proof.paths()
    return proof, st


def without(x, acc, kind):
    """y if x is acc + y (acc ^ y), written out as such, else None. A sum with y is a sum with something else exactly if that is not y, so
    nothing is lost by asking about y alone, and the question is a smaller one."""
    parts = x.children() if z.is_app_of(x, kind) else []
    at = next((i for i, y in enumerate(parts) if y.eq(acc)), None)
    if at is None or len(parts) < 2:
        return None
    rest = parts[:at] + parts[at + 1:]
    return functools.reduce(lambda a, b: a + b if kind == z.Z3_OP_BADD else a ^ b, rest)


def block_queries(turn, spec, code):
    """R2, in the way of `proofs.block_queries`"""
    w, streams, sums = spec["lanes"], turn.streams, turn.d["reductions"]
    require(w in LANES and not turn.d["stop"] and not turn.tables and not turn.blocks, "a block of another kind")
    require(1 <= len(sums) <= MOST and all(w * r["width"] <= 256 for r in sums), "more than one register for a reduction")
    run = [known(r["op"], r["width"]) for r in sums]
    pointers = z.BitVecs(" ".join(["numbers", "acc_in", "acc_out", *(f"stream{i}" for i in range(len(streams)))]), 64)
    require(len(pointers) <= len(ARGS), "too many arguments")
    full, unit = vectors(sums, w), min(r["width"] for r in sums) // 8
    areas = [I.Region("numbers", pointers[0], 8 * len(spec["numbers"]), word=8), I.Region("acc_in", pointers[1], SLOT * len(sums), word=unit, reads=full),
             I.Region("acc_out", pointers[2], SLOT * len(sums), writable=True, reads=((0, 0),), writes=full)]
    for i, s in enumerate(streams):
        span = proofs.extent(s, w)
        areas.append(I.Region(f"stream{i}", pointers[3 + i], span[1] - span[0], word=abs(s["stride"]), writable=s["writes"], reads=(span if s["reads"] else (0, 0),), writes=(span if s["writes"] else (0, 0),)))
    proof, st = ran(code, spec["name"], pointers, areas)
    env, first, atoms = st.env, None, {}
    for k, node in enumerate(spec["numbers"]):
        v = env.initial("numbers", 8 * k, 8)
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
                return env.initial(f"stream{k}", at + lane * streams[k]["stride"], n["w"] // 8)
            require(n["op"] not in ("sym", "init", "start"), f"the block does not know node {j}")
            return None
        return turn.value(Z3, node, leaf, memos[lane])

    wanted, inner = [], {}  # (what, area, byte, size, what it has to be, turn, node); what -> (the lane before, the element, the kind of term)
    for i, r in enumerate(sums):
        size = r["width"] // 8
        for lane in range(w):
            what, before, element = f"reduction {i} lane {lane}", env.initial("acc_in", SLOT * i + lane * size, size), value(lane, r["lane_node"])
            wanted.append((what, "acc_out", SLOT * i + lane * size, size, run[i](before, element), lane, r["lane_node"]))
            if r["op"] in ("add", "xor"):
                inner[what] = before, element, z.Z3_OP_BADD if r["op"] == "add" else z.Z3_OP_BXOR
    for o in turn.d["outs"]:
        for off, node in o["elements"]:
            for lane in range(w):
                at = off + lane * streams[o["stream"]]["stride"]
                wanted.append((f"stream {o['stream']} byte {at}", f"stream{o['stream']}", at, turn.nodes[node]["w"] // 8, value(lane, node), lane, node))
    promised = [(area, at + k) for _, area, at, size, *_ in wanted for k in range(size)]
    require(len(set(promised)) == len(promised) and set(promised) == {at for at in env.written if at[0] != "stack"}, "the block writes other bytes than its turns")
    got = proofs.narrow([env.read(area, at, size) for _, area, at, size, *_ in wanted])
    for x, (what, *_, want, lane, node) in zip(got, wanted):
        if what in inner and (y := without(x, inner[what][0], inner[what][2])) is not None:
            x, want = y, inner[what][1]
        # A shift by too much has no value in the source, and `Check` proves that there is none that only one of two ways does.
        sane = [z.ULT(value(lane, turn.nodes[j]["a"][1]), bv(turn.nodes[j]["w"], turn.nodes[j]["w"])) for j in turn.counts(turn.below([node]))]
        proof.claim(what, st, z.Implies(conj(*sane), x == want) if sane else x == want)
    return proof.queries()


def block(text, spec, code):
    about = {"code": hashlib.sha256(code).hexdigest(), "lanes": spec["lanes"]}
    return proofs.remembered(f"block {spec['name']}", [text, spec, about["code"]], lambda: solver.conclude(spec["name"], lambda: block_queries(turns.Turn(text), spec, code), about, budget_ms=proofs.BUDGET_MS), HERE)


def paired(op, w, lanes):
    """Fewer numbers with the same fold, put together in the order in which LLVM does it. The solvers have to see two terms of the same shape:
    that 32 lanes in one order are 32 lanes in another one is more than they can find out by themselves. Two steps are taken, and both are
    right for any number of lanes by the queries of `induction` and `laws`, which `fold_queries` asks again:

      halves      fold(init, A, B) = fold(init, A0 o B0, A1 o B1, ..): "lanes" and "turns" there, with B for the elements of a block
      neighbours  fold(init, .. a, b ..) = fold(init, .. a o b ..): p o (a o b) = (p o a) o b

    Minima of bytes and words end in the eight words of VPHMINPOSUW."""
    run, words = OPS[op], op[1:] in ("min", "max") and w < 32
    while len(lanes) > (8 if words else 1):
        n = len(lanes) // 2
        lanes = [run(lanes[2 * i], lanes[2 * i + 1]) if words and w == 8 and n == 8 else run(lanes[i], lanes[i + n]) for i in range(n)]
    return lanes


def fold_queries(sums, lanes, name, code):
    """R3. `sums`: [(operation, width)]"""
    if strange := reduce_isa.unknown(code, reduce_isa.FOLDS):
        raise solver.Reject(f"instructions in a fold that nothing was verified about: {', '.join(strange)}")
    run = [known(op, w) for op, w in sums]
    require(lanes in LANES and 1 <= len(sums) <= MOST and all(lanes * w <= 256 for _, w in sums), "a fold of another kind")
    pointers = z.BitVecs("acc_in init_in scalar_out", 64)
    full, numbers = vectors([{"width": w} for _, w in sums], lanes), tuple((8 * i, 8 * i + w // 8) for i, (_, w) in enumerate(sums))
    unit = min(w for _, w in sums) // 8
    areas = [I.Region("acc_in", pointers[0], SLOT * len(sums), word=unit, reads=full), I.Region("init_in", pointers[1], 8 * len(sums), word=unit, reads=numbers),
             I.Region("scalar_out", pointers[2], 8 * len(sums), writable=True, reads=((0, 0),), writes=numbers)]
    proof, st = ran(code, name, pointers, areas)
    env = st.env
    require({at for at in env.written if at[0] != "stack"} == {("scalar_out", k) for lo, hi in numbers for k in range(lo, hi)}, "the fold writes other bytes than its results")
    for i, (op, w) in enumerate(sums):
        size = w // 8
        given = [env.initial("acc_in", SLOT * i + lane * size, size) for lane in range(lanes)]
        proof.claim(f"reduction {i}", st, env.read("scalar_out", 8 * i, size) == functools.reduce(run[i], paired(op, w, given), env.initial("init_in", 8 * i, size)))
    out = list(proof.queries())
    for op, w in sorted({tuple(x) for x in sums}):
        out += [(f"{op} {w} {what}", q) for f in (law_queries, induction_queries) for what, q in f(OPS[op], w, identity(op, w))]
    return out


def fold(sums, lanes, name, code):
    about = {"code": hashlib.sha256(code).hexdigest(), "lanes": lanes}
    return proofs.remembered(f"fold {name}", [sums, lanes, about["code"]], lambda: solver.conclude(name, lambda: fold_queries(sums, lanes, name, code), about, budget_ms=proofs.BUDGET_MS), HERE)


# -- those of `proofs.py` ---------------------------------------------------------------------------------------------------------

def entrance(text, spec, body):
    """`proofs.entrance` looks at the first area that the loop writes to. A loop that writes nothing gets one that is no area."""
    d = json.loads(text)
    d["outs"] = d["outs"] or [{"stream": -1, "elements": []}]
    return proofs.entrance(json.dumps(d, sort_keys=True), spec, body, True)


def order(text):
    """None if there is nothing to ask: no turn writes, so none can read what another one wrote"""
    return proofs.order(text) if json.loads(text)["outs"] else None
