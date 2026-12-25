#!/usr/bin/env python3
"""Which loops with a cold way out get a fast loop in front, what that costs, and the proof for each: contracts of layer 1 and a survey -> entries of
evis.plan.v1.

    python3 -B tools/pare_opt_x86_ext/coldexit_planner.py <contracts> <survey> <plan> [--workers N] [--only name]

Contracts and survey come from one module, see `planner.py`; the survey of `surveyColdExit` lies in `<survey>/coldexit`. Nothing in it is believed. A
contract may be complete, or one of the fast path only that ends at a cold call: the proof of the turn says that no turn of the fast loop gets
there. A loop is planned if all of `coldexit_proofs.py` holds for it, if LLVM does not vectorize the loop itself, and if a block needs clearly fewer
instructions per turn than the turn has steps.

An entry is one of `vec_lanes` with `cold: 1` among its parameters, because evis.plan.v1 has a closed list of kinds. `again: 1` lets the program come back
to the fast loop behind a cold call that made room.

What comes out are `OptCandidate`s for the arbiter, or by `entries` lines of a plan without one.
"""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
from evis_opt import plan_schema  # noqa: E402
from evis_opt.adapters import BYTES_PER_INSTRUCTION, LANES_ENTRY, Loops  # noqa: E402
from evis_opt.types import CostVector, OptCandidate  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86_ext import coldexit_proofs, kernels, machine, planner, proofs, turns  # noqa: E402
from pare_opt_x86_ext.machine import M  # noqa: E402

APART = 4  # instructions that ask whether two areas are apart
LATCH = 2  # counting and jumping, once for each block
PAGE = 3  # instructions per stream that ask whether a block stays in a page
LOOK = 6  # what a lookup costs a lane besides its instructions, which wait for each other. Timed: with nothing but a lookup in a turn a block is up to 17%
#           slower than the loop, though it has a third of the instructions. With five operations around the lookup it is 1.6 times as fast.
HOOK = {"optimizer_early": "OptimizerEarly", "vectorizer_start": "VectorizerStart"}
NOT_PROVED = ["areas with `ask` false are apart, and state is readable: LLVM's analyses in the plugin", "that LLVM compiles the block in its new place as it did alone",
              "the branches around it, the values after the loop and the way back behind a cold call: tested with compiled loops"]


# -- what it costs ----------------------------------------------------------------------------------------------------------------------

def cost(code, spec, streams):
    """Instructions of a block that every block has to do again, on the longest path: that is the one where no turn leaves. In the way of
    `machine.cost`: what depends only on constants, on tables' addresses and on numbers from before the loop is computed in front of it."""
    base, info = iced.RegisterExt.full_register, machine._INFO
    regs = (iced.Register.RSI, iced.Register.RDX, iced.Register.RCX, iced.Register.R8, iced.Register.R9)
    counts = {8 * k for k, n in enumerate(spec["numbers"]) if n < 0}  # where the number of the turn is
    most = 0
    for path in coldexit_proofs.paths(code):
        moving, out = {base(r) for r in regs[:streams]}, 0
        for i in path:
            if i.mnemonic in (M.VZEROUPPER, M.NOP, M.PUSH, M.POP) or i.flow_control == iced.FlowControl.RETURN:
                continue
            used = info.info(i).used_registers()
            reads, writes = {base(u.register) for u in used if u.access in machine._READ}, {base(u.register) for u in used if u.access in machine._WRITE}
            turn = i.memory_base == iced.Register.RDI and i.memory_displacement in counts and base(iced.Register.RDI) in reads
            if reads & moving or turn or i.flow_control != iced.FlowControl.NEXT or any(m.access in machine._WRITE for m in info.info(i).used_memory()):
                out += 1
                moving |= writes
            else:
                moving -= writes
        most = max(most, out)
    return most


def price(turn, steps, spec, code):
    """What the arbiter wants to know"""
    lanes, asks = spec["lanes"], sum(bool(ask) for k in ("apart", "beside") for *_, ask in turn.d[k])
    short = APART * asks + 2 * len(turn.d["count"])  # to find out that there are too few turns
    entry = LANES_ENTRY + short
    block = cost(code, spec, len(turn.streams)) + LATCH + PAGE * len(turn.asks)
    size = round((block + entry) * BYTES_PER_INSTRUCTION)
    each = block / lanes + LOOK * len(turn.looks)
    first = CostVector(steps, each, entry, 0, 0, size, False)
    return CostVector(steps, each, entry, 0, max(16, 2 * lanes, 2 * first.breakeven), size, False, short_exit_uops=short)


def width(turn, steps, blocks, codes, force=None):
    """(block, cost) of the narrowest block that is nearly as good as the best one, as in `planner.width`, or None"""
    costs = {x["lanes"]: (x, price(turn, steps, x, codes[x["name"]])) for x in blocks if isinstance(x, dict)}
    if not costs:
        return None
    each = {w: c.kernel_uops_per_turn for w, (_, c) in costs.items()}
    looks = LOOK * len(turn.looks)  # the same for every width
    near = [w for w in each if each[w] - looks <= 1.25 * (min(each.values()) - looks)]
    good = near if force == "any" else [w for w in each if w == force] if force is not None else [w for w in near if 1.5 * each[w] <= steps and steps - each[w] >= 3]
    return costs[min(good)] if good else None


# -- choosing and proving -------------------------------------------------------------------------------------------------------------------

def one_turn(job):
    machine.quiet()
    said, why = turns.answer(coldexit_proofs.turn, job)
    return said or (None, why)


def one_proof(job):
    """One of the other proofs, or what went wrong with it"""
    machine.quiet()
    kind, args = job
    said, why = turns.answer(getattr(coldexit_proofs, kind), args)
    return {"name": kind, "proved": False, "queries": 0, "seconds": 0, "why": why} if why else said


def gather(contracts, survey, only=None, refused=None, force=None):
    """[(contracts of this loop, loop of the survey, its turn, machine code, functions that are read, module)]. `refused` gets a row for each of the others."""
    known, out = {}, []
    for c in schema.load(contracts, check=False).contracts:
        if c["kind"] == "loop":  # complete or a fast path: `coldexit_proofs.check` asks whether it is usable
            known.setdefault(planner.key(c), []).append(c)
    for m in kernels.survey(Path(survey) / "coldexit"):
        mine = turns.selected(m, only, refused, force)
        if mine:
            names = {b["name"] for _, t in mine for b in t["blocks"] if isinstance(b, dict)}
            codes, read = coldexit_proofs.compiled(m["blocks"], names), coldexit_proofs.functions(m["blocks"])
            out += [(known.get((x["function"], x["header"]), []), x, t, codes, read, m) for x, t in mine]
    return out


def static(job):
    """Fast static check before launching solver workers: only ever says no."""
    kind, args = job
    try:
        if kind == "order":
            coldexit_proofs.order_queries(coldexit_proofs.Turn(args[0]))
    except (proofs.solver.Reject, ValueError, KeyError, IndexError) as e:
        return {"name": kind, "proved": False, "queries": 0, "seconds": 0, "why": str(e)}
    return None


def questions(turn, spec, codes, read):
    """The proofs of one loop besides that of its turn, as (kind, arguments)"""
    text = turn["text"]
    out = [("block", (text, spec, codes[spec["name"]])), ("entrance", (text, spec["enter"], read[spec["enter"]["name"]], spec["lanes"])), ("order", (text,))]
    return out + ([("page", (text, spec, read[spec["page"]["name"]]))] if spec["page"] else [])


def make(contracts, survey, workers=None, only=None, force=None):
    """(candidates, evidence by proof id, a row for every loop: the planned ones have an empty `why`, and all others a reason). `force`, for tests: this many lanes, or "any" for the best number,
    whether it pays or not and whatever LLVM does itself."""
    rows, refused, wanted, loops = [], [], [], Loops(contracts)
    for found, x, turn, codes, read, m in gather(contracts, survey, only, refused, force):
        row = {**{k: x[k] for k in ("function", "header", "turn", "steps", "avoided", "again")}, "source": x.get("source", ""), "usual": x["usual"], "why": ""}
        rows.append(row)
        try:
            t = coldexit_proofs.Turn(turn["text"])
            row["data"] = bool(t.d["stop"])
            idle = force is None and not t.d.get("reductions") and not t.d.get("cursors") and planner.idle(t, x["steps"])
            choice = width(t, x["steps"], turn["blocks"], codes, force)
        except turns.MALFORMED as e:
            row["why"] = turns.unread(e)
            continue
        if x["vectorized"] and force is None:
            row["why"] = "LLVM vectorizes this loop itself"
        elif len(found) != 1:
            row["why"] = "no single contract"
        elif idle:
            row["why"] = "only moves or fills, in few steps"
        elif choice is None:
            row["why"] = "not cheaper" if any(isinstance(b, dict) for b in turn["blocks"]) else turns.no_block(turn["blocks"])
        else:
            spec, c = choice
            row["lanes"], row["cost"] = spec["lanes"], round(c.kernel_uops_per_turn, 2)
            wanted.append((row, found[0], x, turn, codes, read, m, spec, c))
    checked = planner.each(one_turn, [(c, x["about"], turn["text"]) for _, c, x, turn, *_ in wanted], workers)
    jobs = []
    for (row, _, _, turn, codes, read, _, spec, _), (facts, why) in zip(wanted, checked, strict=True):
        row["turn_proof"] = facts
        row["why"] = why or ("" if facts else "the turn is not proved, and nobody says why")
        if facts:
            try:
                some = questions(turn, spec, codes, read)
                if no := next(filter(None, map(static, some)), None):
                    row["proofs"], row["why"] = [no], f"not proved: {no['name']} {no['why']}"[:200]
                else:
                    jobs += [(row, job) for job in some]
            except turns.MALFORMED as e:
                row["why"] = turns.unread(e)
    first = {}  # each question once
    for i, (_, job) in enumerate(jobs):
        first.setdefault(planner.question(job), i)
    said = dict(zip(first, planner.each(one_proof, [jobs[i][1] for i in first.values()], workers), strict=True))
    for row, job in jobs:
        r = said[planner.question(job)]
        row.setdefault("proofs", []).append(r)
        if not r["proved"]:
            row["why"] = row["why"] or f"not proved: {r['name']} {r.get('why') or 'no reason given'}"[:200]
    candidates, evidence = [], {}
    for row, _, x, turn, _, _, m, spec, c in wanted:
        if row["why"]:
            continue
        hook = m.get("hook", "optimizer_early")
        more = {**{k: row[k] for k in ("function", "header", "source", "turn", "lanes", "cost", "steps", "avoided", "again", "data", "usual", "turn_proof", "proofs")}, "module": m.get("module", ""), "not_proved_here": NOT_PROVED}
        proof = hashlib.sha256(json.dumps(more, sort_keys=True).encode()).hexdigest()
        evidence[proof] = more
        params = {"lanes": spec["lanes"], "turn_sha256": x["turn"], "min": c.min_turns, "cold": 1, "again": int(x["again"])}
        candidates.append(OptCandidate("evis_vec", "lanes", more["module"], x["function"], HOOK[hook], m["functions"][x["function"]], x["header"], row["turn_proof"]["region"], row["turn_proof"]["contract"],
                                       params, c, proof, more, loops.facts(x["function"], hook, x["header"], data_exit=row["usual"])))  # a panic is an error, not the usual end of a loop
    candidates.sort(key=lambda c: (c.function, c.header_block))
    return candidates, evidence, rows + refused


def merged(others, cold):
    """The candidates of the other planners and those from here, for the arbiter. Where a cold call makes room, an older `vec_lanes` is left out: it has
    a better score, since it asks less in front of the loop, but once the call has come back it never gets to its fast loop again. For all other
    loops the scores decide."""
    ours = {(c.function, c.hook, c.header_block) for c in cold if c.params["again"] and not c.loop.data_dependent_exit}
    return [c for c in others if c.plan_kind != "vec_lanes" or (c.function, c.hook, c.header_block) not in ours] + list(cold)


# -- a plan --------------------------------------------------------------------------------------------------------------------------------

def entries(candidates):
    """Lines for `stage2_lowering`, without asking the arbiter"""
    return [{"id": f"vec-coldexit-{c.proof_id[:16]}-{c.header_block}", "engine": c.plan_engine, "kind": c.plan_kind, "function": c.function, "region": c.region_id, "hook": c.plan_hook, "ir_sha256": c.ir_fingerprint,
             "header": c.header_block, "priority": 0, "params": c.params, "proof": c.proof_id} for c in candidates]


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
    print(f"{sum('turn' in r for r in rows)} loops with a cold way out, {len(candidates)} planned")
    for r in rows:
        if not r["why"]:
            how = ", asks data" if r["data"] else ""
            print(f"  {r['lanes']:2} lanes, {r['cost']:5.2f} instructions for {r['steps']:3} steps{how}{', comes back' if r['again'] else ''}  {r['function'][-60:]} {r['header']}  {r['source'][-50:]}")
    for k, n in collections.Counter(r["why"] for r in rows if r["why"]).most_common():
        print(f"{n:6} {k}")


if __name__ == "__main__":
    main(sys.argv[1:])
