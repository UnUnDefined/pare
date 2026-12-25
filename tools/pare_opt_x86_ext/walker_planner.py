#!/usr/bin/env python3
"""Which loops get a block that asks, calculates, stores, puts next to each other and adds up, all in one (evis_vec_walker.cpp), what that costs, and the proofs for each:
contracts of layer 1 and a survey -> entries of evis.plan.v1.

    python3 -B tools/pare_opt_x86_ext/walker_planner.py <contracts> <survey> <plan> [--workers N] [--only name]

Contracts and survey come from one module, see `planner.py`; what `surveyWalker` wrote lies in `<survey>/walker`. Nothing in it is believed. `walker_proofs.py` says what a
sample has to look like and what is asked about it, and a loop is planned if all of that holds, if LLVM does not make vectors out of the loop itself, and if a block needs
clearly fewer instructions per turn than the turn has steps. A block with a sum that keeps its order also has to wait less than the loop does (`reduce_planner.waiting`), and its entry has
`fp_ordered: true`. If the turn runs a function, what counts is what LLVM makes of that function by itself, as for the other blocks (`besides`).

An entry is one of `vec_lanes` with `walker: 2` among its parameters, the version of the text of the turn. It never has `cold`, `dynout` or `reductions`: those are for the
passes that can do one thing at a time. `again: 1` lets the program come back to the fast loop.

What comes out are `OptCandidate`s for the arbiter, or by `entries` lines of a plan without one.
"""
import argparse
import collections
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
from evis_opt import plan_schema, vec  # noqa: E402
from evis_opt.adapters import BYTES_PER_INSTRUCTION, LANES_ENTRY, Loops, block_cost  # noqa: E402
from evis_opt.types import CostVector, OptCandidate  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86_ext import coldexit_planner, coldexit_proofs, dynout_planner, kernels, machine, planner, proofs, reduce_planner, walker_proofs, walker_turn  # noqa: E402
from pare_opt_x86_ext.machine import I, M  # noqa: E402

# What was timed for the passes that do one thing at a time holds here too
APART, LATCH, PAGE, LOOK, CURSOR, HOOK = coldexit_planner.APART, coldexit_planner.LATCH, coldexit_planner.PAGE, coldexit_planner.LOOK, dynout_planner.CURSOR, coldexit_planner.HOOK
MOVES, R = dynout_planner.MOVES, iced.Register
TRIAL = 64  # `Backoff::Trial` in evis_vec_lower.cpp: a filter that nobody comes back to looks at so many turns first, and at fewer if the entry says that fewer are enough
CHECKER = walker_proofs.__name__
NOT_PROVED = ["areas with `ask` false are apart: LLVM's analyses in the plugin", "that LLVM compiles the pieces in their new place as it did alone",
              "the branches around the block, where the numbers that it hands on are kept, and the way back into the loop: tested with compiled loops",
              "where the eight elements of a unit go: behind those that were kept before. Tested with compiled loops",
              "that state at an address that does not move may be read in front of the loop, and that a stack slot of one turn is dead in the next one: LLVM's analyses in the plugin"]


# -- what it costs ----------------------------------------------------------------------------------------------------------------------

_ARGS = (R.RDI, R.RSI, R.RDX, R.RCX, R.R8, R.R9)
_IN_REGISTERS = ("acc_in", "acc_out", "kept_in", "kept_out", "vals", "masks")  # lie in memory only in the sample


def measured(code, spec, names):
    """(instructions that every block has to do again, those that read or write the stack), on the longest path. In the way of `coldexit_planner.cost` and `vec.stack_ops`. What only
    brings a number that the fast loop has in a register, or puts it back, is free, and so are the arguments that are on the stack. `names`: what the arguments are."""
    base, info = iced.RegisterExt.full_register, machine._INFO
    counts = {8 * k for k, n in enumerate(spec["numbers"]) if n < 0}  # where the number of the turn is
    streams = lambda what: what.startswith("stream")  # noqa: E731
    most = 0, 0
    for path in coldexit_proofs.paths(code):
        what, deep, out, stack = dict(zip(_ARGS, names)), 8, 0, 0
        moving = {r for r, n in what.items() if streams(n)}
        for i in path:
            if i.mnemonic == M.PUSH:
                deep += 8
            if i.mnemonic == M.SUB and i.op0_kind == iced.OpKind.REGISTER and i.op0_register == R.RSP:
                deep += i.immediate(1)
            if i.mnemonic in (M.VZEROUPPER, M.NOP, M.PUSH, M.POP) or i.flow_control == iced.FlowControl.RETURN or i.op0_kind == iced.OpKind.REGISTER and i.op0_register == R.RSP:
                continue
            used, at = info.info(i), base(i.memory_base) if i.memory_base != R.NONE else None
            reads, writes = ({base(u.register) for u in used.used_registers() if u.access in some} for some in (machine._READ, machine._WRITE))
            if at == R.RSP and i.mnemonic == M.MOV and i.op0_kind == iced.OpKind.REGISTER and 0 <= (k := (i.memory_displacement - deep) // 8) < len(names) - len(_ARGS):
                (r,) = writes  # an argument that did not fit into the registers
                what[r] = names[len(_ARGS) + k]
                (moving.add if streams(what[r]) else moving.discard)(r)
                continue
            stack += any(base(m.base) == R.RSP for m in used.used_memory())
            free = i.mnemonic in MOVES and what.get(at) in _IN_REGISTERS
            turn = what.get(at) == "numbers" and i.memory_displacement in counts
            if free or reads & moving or turn or what.get(at) in _IN_REGISTERS or i.flow_control != iced.FlowControl.NEXT or any(m.access in machine._WRITE for m in used.used_memory()):
                out += not free
                moving |= writes
            else:
                moving -= writes
            for r in writes:
                what.pop(r, None)
        most = max(most, (out, stack))
    return most


def cost(code, spec, names):
    return measured(code, spec, names)[0]


def besides(turn, contract, stack):
    """What the costs of a loop that runs a function depend on besides steps and instructions, by the rule of `vec.with_functions`: {} for any other loop. LLVM makes vectors out of a
    single turn of such a function, whichever pass is about to take the loop. `stack`: from `measured`"""
    if contract is None or not vec.runs_functions(contract):
        return {}
    known = [n for o in turn.d["outs"] for _, n in o["elements"]] + [s["now"] for s in turn.slots]  # stored, or numbers that count turns, which `after_slp` has in its two for the loop
    others = collections.Counter(turn.results()) - collections.Counter(known)
    return vec.besides(contract, turn.d["callees"], stack, vec.after_slp(turn, tuple(others.elements())))


def tried(turn, again=False):
    """Does the plugin first look at some turns, to see whether the filter pays? `lowerWhole` does if nothing but the end of the data ends the loop and nobody comes back to the fast loop"""
    return bool(turn.cursors) and not turn.d["stop"] and not again


def price(turn, steps, spec, codes, again=False, contract=None):
    """What the arbiter wants to know. `contract`: that of the loop, which says whether it runs a function"""
    lanes, asks, ordered = spec["lanes"], sum(bool(ask) for k in ("apart", "beside") for *_, ask in turn.d[k]), sum(f["op"] in walker_turn.ORDERED for f in turn.folds)
    short = APART * asks + 2 * len(turn.d["count"])  # to find out that there are too few turns
    entry = LANES_ENTRY + short + (len(turn.folds) - ordered) * (2 + 4 * math.ceil(math.log2(lanes))) + ordered  # a fold begins with its identity, and in the end all lanes go into one
    block, stack = measured(codes[spec["name"]], spec, walker_proofs.pointers(turn, spec))
    block += LATCH + PAGE * len(turn.d["asks"])
    block += sum(CURSOR + dynout_planner.spent(codes[n], (R.RDI, R.RSI, R.RDX), R.RDI) for n in spec["units"]) * len(turn.moved)
    size = round((block + entry) * BYTES_PER_INSTRUCTION)
    more = besides(turn, contract, stack)
    each = block_cost(steps, block / lanes, lanes, **more)[1] + LOOK * len(turn.looks)
    if ordered:
        each = max(each, more.get("slp_uops", steps) * reduce_planner.waiting(turn, each))
    first = CostVector(steps, each, entry, 0, 0, size, False, **more)
    least = max(16, 2 * lanes + turn.ahead + 1, 2 * first.breakeven, TRIAL if tried(turn, again) else 0)
    return CostVector(steps, each, entry, 0, least, size, False, short_exit_uops=short, **more)


def pays(c, contract=None):
    """Is a block with these costs worth it? For a loop that runs a function by the bar that `vec.with_functions` has for it, and else by that of `coldexit_planner.width`"""
    if contract is not None and vec.runs_functions(contract):
        return vec.worth(c.scalar, c.kernel_uops_per_turn)
    return 1.5 * c.kernel_uops_per_turn <= c.scalar and c.scalar - c.kernel_uops_per_turn >= 3


def width(turn, steps, blocks, codes, force=None, again=False, contract=None):
    """(block, cost) of the narrowest block that is nearly as good as the best one, or None: `coldexit_planner.width` with the costs from here"""
    costs = {x["lanes"]: (x, price(turn, steps, x, codes, again, contract)) for x in blocks if isinstance(x, dict)}
    if not costs:
        return None
    each = {w: c.kernel_uops_per_turn for w, (_, c) in costs.items()}
    looks = LOOK * len(turn.looks)  # the same for every width
    near = [w for w in each if each[w] - looks <= 1.25 * (min(each.values()) - looks)]
    good = near if force == "any" else [w for w in each if w == force] if force is not None else [w for w in near if pays(costs[w][1], contract)]
    return costs[min(good)] if good else None


# -- choosing and proving -------------------------------------------------------------------------------------------------------------------

def one_turn(job):
    machine.quiet()
    return walker_proofs.turn(*job)


def one_proof(job):
    """One of the other proofs, or what went wrong with it, within the time that `planner.one_proof` allows"""
    machine.quiet()
    kind, args = job
    try:
        with proofs.within(proofs.PROOF_SECONDS):
            return getattr(walker_proofs, kind)(*args)
    except proofs.Late:
        return proofs.too_late(kind, proofs.PROOF_SECONDS)
    except (proofs.solver.Reject, ValueError, KeyError, IndexError) as e:
        return {"name": kind, "proved": False, "queries": 0, "seconds": 0, "why": f"error {e!r}"}


ALIGNED = {M.MOVDQA, M.MOVAPS, M.MOVAPD, M.VMOVDQA, M.VMOVAPS, M.VMOVAPD}


def unaligned(code):
    """Where a block asks for an address that is a multiple of 16 or 32 though nobody promises one, or None. Constants are aligned, so this says nothing about a block that has the
    address of one in a register."""
    prog = I.Program(code)
    ins = [prog.ins[ip] for ip in sorted(prog.reachable)]
    if any(i.mnemonic == M.LEA and i.is_ip_rel_memory_operand for i in ins):
        return None
    return next((i.ip for i in ins if i.mnemonic in ALIGNED and iced.OpKind.MEMORY in (i.op0_kind, i.op1_kind) and not i.is_ip_rel_memory_operand), None)


def static(job):
    """The no to one of `questions` that needs no solver, as the row of this proof, or None: somebody has to think about it. Asked for all questions of a loop before the first of them goes
    to another process, since `block` may take 90 s and `entrance` 40. On Dev-84 29 of 147 loops end here. It can only say no: whatever counts as proved is proved in `one_proof`."""
    kind, args = job
    try:
        if kind == "frozen":
            r = walker_proofs.frozen(*args)
            return None if r["proved"] else r
        if kind == "order":  # can it be stated? Duplicate writes or carried values read from written streams, for example
            walker_proofs.order_queries(walker_turn.Turn(args[0]))
        if kind == "block" and (at := unaligned(args[2])) is not None:
            raise proofs.solver.Reject(f"an aligned access at {at:#x} to an address that may not be aligned")
    except (proofs.solver.Reject, ValueError, KeyError, IndexError) as e:
        return {"name": f"{kind} {args[1]['name']}" if len(args) > 1 else kind, "proved": False, "queries": 0, "seconds": 0, "why": str(e)}
    return None


def gather(contracts, survey, only=None):
    """[(contracts of this loop, loop of the survey, its turn, machine code, functions that are read, texts of the blocks, module)]"""
    known, out = {}, []
    for c in schema.load(contracts, check=False).contracts:
        if c["kind"] == "loop":  # complete or a fast path: `walker_proofs.check` asks whether it is usable
            known.setdefault(planner.key(c), []).append(c)
    for m in kernels.survey(Path(survey) / "walker"):
        mine = [x for x in m["loops"] if "turn" in x and (only is None or only(x))]
        if mine:
            samples = [b for x in mine for b in m["turns"][x["turn"]]["blocks"] if isinstance(b, dict)]
            names = {n for b in samples for n in (b["name"], b["fold"], *b["units"]) if n}
            codes = walker_proofs.compiled(m["blocks"], names)
            out += [(known.get((x["function"], x["header"]), []), x, m["turns"][x["turn"]], codes, walker_proofs.functions(m["blocks"]), walker_proofs.texts(m["blocks"]), m) for x in mine]
    return out


def questions(turn, spec, codes, read, texts):
    """The proofs of one loop besides that of its turn, as (kind, arguments). Which there have to be is a matter of the turn, not of what the survey says of its blocks."""
    text, t = turn["text"], walker_turn.Turn(turn["text"])
    out = [("block", (text, spec, codes[spec["name"]])), ("entrance", (text, spec, read[spec["enter"]["name"]], spec["lanes"])), ("done", (text, spec, {x["name"]: read[x["name"]] for x in spec["done"]})),
           ("frozen", (text, spec, texts[spec["name"]]))]
    if t.folds:
        out.append(("fold", ([(f["op"], f["width"]) for f in t.folds], spec["lanes"], spec["fold"], codes[spec["fold"]])))
    if t.d["asks"]:
        out.append(("page", (text, spec, read[spec["page"]["name"]])))
    if any("cursor" not in o for o in t.d["outs"]):
        out.append(("order", (text,)))
    proofs.require({walker_proofs.unit_of(n) for n in spec["units"] if re.fullmatch(walker_proofs.UNITS, n)} == walker_proofs.units_of(t, spec["lanes"]) and len(set(spec["units"])) == len(spec["units"]) == len(walker_proofs.units_of(t, spec["lanes"])),
                   "nobody puts what is kept next to each other")
    return out + [("compact", (n, codes[n])) for n in spec["units"]]


def considered(found, x, turn, codes, force, blackboards):
    """(why this loop is not planned or "", the block, its cost)"""
    try:
        t = walker_turn.Turn(turn["text"])
        if why := walker_turn.refused(t):
            return why, None, None
        blocks = [b for b in turn["blocks"] if isinstance(b, dict) and b["lanes"] in walker_turn.lanes_of(t)]
        idle = force is None and not t.folds and not any("cursor" in o for o in t.d["outs"]) and planner.idle(t, x["steps"])
        choice = width(t, x["steps"], blocks, codes, force, bool(x.get("again", False)), found[0] if len(found) == 1 else None)
    except (proofs.solver.Reject, ValueError, KeyError, IndexError, TypeError) as e:  # a survey that is not as it should be is no reason to do without all other loops
        return f"error {e!r}"[:200], None, None
    if x.get("vectorized") and force is None:
        return "LLVM vectorizes this loop itself", None, None
    if len(found) != 1:
        return "no single contract", None, None
    if why := planner.promised(found[0], blackboards):
        return why, None, None
    if idle:
        return "only moves or fills, in few steps", None, None
    if choice is None:
        return "not cheaper" if blocks else f"no block: {next((b for b in turn['blocks'] if isinstance(b, str)), 'none of a size that can be proved')}", None, None
    return "", *choice


def make(contracts, survey, workers=None, only=None, force=None, summaries=None, blackboards=None):
    """(candidates, evidence by proof id, a row for every loop of the survey). `force`, for tests: this many lanes, or "any" for the best number, whether it pays or not and
    whatever LLVM does itself. `summaries` and `blackboards` as in `planner.make`: with the first a turn may call a function, the second can only say no."""
    rows, wanted, loops = [], [], Loops(contracts)
    for found, x, turn, codes, read, texts, m in gather(contracts, survey, only):
        row = {**{k: x[k] for k in ("function", "header", "turn", "steps")}, "source": x.get("source", ""), "usual": bool(x.get("usual", False)), "again": bool(x.get("again", False)), "why": ""}
        rows.append(row)
        row["why"], spec, c = considered(found, x, turn, codes, force, blackboards)
        if not row["why"]:
            row["lanes"], row["cost"] = spec["lanes"], round(c.kernel_uops_per_turn, 2)
            wanted.append((row, found[0], x, turn, codes, read, texts, m, spec, c))
    follow = one_turn
    if wanted and summaries:
        follow = vec.follower(schema.load(contracts, check=False).contracts, summaries, CHECKER)
    name = lambda what, row: f"{what} {row['function'][-50:]} {row['header']}"  # noqa: E731
    checked = planner.each(follow, [(c, x["about"], turn["text"]) for _, c, x, turn, *_ in wanted], workers, [name("turn", w[0]) for w in wanted])
    jobs = []
    for (row, _, _, turn, codes, read, texts, _, spec, _), (facts, why) in zip(wanted, checked):
        row["why"], row["turn_proof"] = why or "", facts
        if facts and row["again"] and not facts["again"]:
            row["why"] = "the plugin comes back to the fast loop, and nothing says that it may"
        if not row["why"]:
            try:
                some = questions(turn, spec, codes, read, texts)
                if no := next(filter(None, map(static, some)), None):
                    row["proofs"], row["why"] = [no], f"not proved: {no['name']} {no['why']}"[:200]
                else:
                    jobs += [(row, job) for job in some]
            except (proofs.solver.Reject, ValueError, KeyError, IndexError, TypeError) as e:
                row["why"] = f"error {e!r}"[:200]
    first = {}  # each question once
    for i, (_, job) in enumerate(jobs):
        first.setdefault(planner.question(job), i)
    said = dict(zip(first, planner.each(one_proof, [jobs[i][1] for i in first.values()], workers, [name(jobs[i][1][0], jobs[i][0]) for i in first.values()])))
    for row, job in jobs:
        r = said[planner.question(job)]
        row.setdefault("proofs", []).append(r)
        if not r["proved"]:
            row["why"] = row["why"] or f"not proved: {r['name']} {r['why']}"[:200]
    candidates, evidence = [], {}
    for row, _, x, turn, _, _, _, m, spec, c in wanted:
        if row["why"]:
            continue
        hook = m.get("hook", "optimizer_early")
        t = walker_turn.Turn(turn["text"])
        more = {**{k: row[k] for k in ("function", "header", "source", "turn", "lanes", "cost", "steps", "again", "usual", "turn_proof", "proofs")}, "data": bool(t.d["stop"]), "folds": len(t.folds), "cursors": len(t.cursors),
                "backoff": bool(t.cursors), "module": m.get("module", ""), "not_proved_here": NOT_PROVED, **{k: getattr(c, k) for k in ("spill_ops", "slp_uops") if getattr(c, k)}}
        proof = hashlib.sha256(json.dumps(more, sort_keys=True).encode()).hexdigest()
        evidence[proof] = more
        params = {"lanes": spec["lanes"], "turn_sha256": x["turn"], "min": c.min_turns, "walker": walker_turn.VERSION, "again": int(row["again"])}
        if any(f["op"] in walker_turn.ORDERED for f in t.folds):
            params["fp_ordered"] = True
        candidates.append(OptCandidate("evis_vec", "lanes", more["module"], x["function"], HOOK[hook], m["functions"][x["function"]], x["header"], row["turn_proof"]["region"], row["turn_proof"]["contract"],
                                       params, c, proof, more, loops.facts(x["function"], hook, x["header"], data_exit=row["usual"])))  # a panic is an error, not the usual end of a loop
    candidates.sort(key=lambda c: (c.function, c.header_block))
    return candidates, evidence, rows


# -- a plan --------------------------------------------------------------------------------------------------------------------------------

def entries(candidates):
    """Lines for `stage2_lowering`, without asking the arbiter"""
    return [{**e, "id": e["id"].replace("vec-coldexit-", "vec-walker-")} for e in coldexit_planner.entries(candidates)]


def write_plan(path, candidates, vec_source, seq_kernels="0" * 64):
    """`seq_kernels` stands for the kernels of Engine B, and there is none of them in here"""
    plan = plan_schema.build_plan({"stage2_lowering": entries(candidates)}, vec_source, seq_kernels)
    plan_schema.write_plan(path, plan)
    return plan


def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("contracts"), a.add_argument("survey"), a.add_argument("plan")
    a.add_argument("--workers", type=int, help="processes at once. Default: EVIS_WORKERS, which the CPU gate sets, else 2")
    a.add_argument("--only", default="", help="only functions with this in their name")
    a = a.parse_args(argv)
    candidates, evidence, rows = make(a.contracts, a.survey, a.workers, lambda x: a.only in x["function"])
    write_plan(a.plan, candidates, kernels.evis_digest())
    proofs.publish(Path(a.plan).with_suffix(".proofs.json"), json.dumps({"entries": evidence, "loops": rows}, indent=1))
    print(f"{len(rows)} loops for the walker, {len(candidates)} planned")
    for r in rows:
        if not r["why"]:
            print(f"  {r['lanes']:2} lanes, {r['cost']:5.2f} instructions for {r['steps']:3} steps  {r['function'][-60:]} {r['header']}  {r['source'][-50:]}")
    for k, n in collections.Counter(r["why"] for r in rows if r["why"]).most_common():
        print(f"{n:6} {k}")


if __name__ == "__main__":
    main(sys.argv[1:])
