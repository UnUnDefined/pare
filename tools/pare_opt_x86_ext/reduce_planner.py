#!/usr/bin/env python3
"""Which reductions get a fast loop in front, what that costs, and the proof for each: contracts of layer 1 and a survey -> entries of evis.plan.v1.

    python3 -B tools/pare_opt_x86_ext/reduce_planner.py <contracts> <survey> <plan> [--workers N] [--only name]

Contracts and survey come from one module, see `planner.py`; the survey of `surveyReduce` lies in `<survey>/reduce`. Nothing in it is
believed. A loop is planned if all of `reduce_proofs.py` holds for it: the turn, the laws of its operations, the induction over blocks, the
machine code of block and fold, the conditions in front, and the order of the turns if it writes. And only if LLVM does not vectorize the
loop itself, and the block needs clearly fewer instructions per turn than the turn has steps.

What comes out are `OptCandidate`s for the arbiter, or by `entries` lines of a plan without one.
"""
import argparse
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
from evis_opt import plan_schema  # noqa: E402
from evis_opt.adapters import BYTES_PER_INSTRUCTION, LANES_ENTRY, LENGTH_TEST, Loops  # noqa: E402
from evis_opt.types import CostVector, OptCandidate  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86_ext import kernels, machine, planner, proofs, reduce_proofs, turns  # noqa: E402
from pare_opt_x86_ext.machine import M  # noqa: E402

APART = 4  # instructions that ask whether two areas are apart
LATCH = 2  # counting and jumping, once for each block
HOOK = {"optimizer_early": "OptimizerEarly", "vectorizer_start": "VectorizerStart"}
NOT_PROVED = ["areas with `ask` false are apart: LLVM's analyses in the plugin", "that LLVM compiles block and fold in their new place as it did alone",
              "the branches around them and the values after the loop: tested with compiled loops"]


# -- what it costs --------------------------------------------------------------------------------------------------------------

def moving(code, streams):
    """Instructions of a block that every block has to do again. Vectors come from RSI and go to RDX in the sample; in the loop they are
    registers, so what only brings them or puts them back is free."""
    base, info = iced.RegisterExt.full_register, machine._INFO
    lanes_in, lanes_out = iced.Register.RSI, iced.Register.RDX
    again, out = {lanes_in, *(iced.Register.RCX, iced.Register.R8, iced.Register.R9)[:streams]}, 0
    for i in machine.decode(code):
        if i.mnemonic in (M.VZEROUPPER, M.NOP, M.PUSH, M.POP):
            continue
        used = info.info(i).used_registers()
        reads, writes = {base(u.register) for u in used if u.access in machine._READ}, {base(u.register) for u in used if u.access in machine._WRITE}
        stores = any(m.access in machine._WRITE for m in info.info(i).used_memory())
        move = i.mnemonic in (M.VMOVDQU, M.VMOVDQA, M.VMOVUPS, M.VMOVAPS, M.VMOVUPD, M.VMOVAPD, M.VMOVD, M.VMOVQ)
        if stores and base(i.memory_base) == lanes_out:
            out += not move
        elif reads & again or stores:
            out += not (move and base(i.memory_base) == lanes_in)
            again |= writes
        else:
            again -= writes
    return out


def linear(turn, i, by=1):
    """(constant, {node: factor}, turns) of node `i`, times `by`: `turns` is the factor of the turn number. What is no sum counts as one number."""
    n = turn.nodes[i]
    if n["op"] == "turn":
        return 0, {}, by
    if n["op"] == "const":
        return by * int(n["c"][0]), {}, 0
    if n["op"] != "sum":
        return 0, {i: by}, 0
    c, rest, t = by * int(n["c"][0]), {}, 0
    for a, k in zip(n["a"], n["c"][1:]):
        c2, rest2, t2 = linear(turn, a, by * int(k))
        c, t = c + c2, t + t2
        for x, f in rest2.items():
            rest[x] = rest.get(x, 0) + f
    return c, rest, t


def front(turn):
    """Uops until a run knows that it has too few turns: the number of turns that each counter allows (`turnsOf` in the plugin), the smallest of these numbers, and the
    test. A counter that goes from zero to a number costs nothing, the bytes between two pointers one, and a step that is no power of two a multiplication
    and two shifts."""
    out = LENGTH_TEST
    for at, g in enumerate(turn.d["count"]):
        n = turn.nodes[g["node"]]
        w = n["w"] if g["kind"] != "fact" else turn.nodes[n["a"][0]]["w"]
        c, rest, step = linear(turn, g["node"]) if g["kind"] != "fact" else linear(turn, n["a"][0])
        if g["kind"] == "fact":
            c2, rest2, step2 = linear(turn, n["a"][1])
            c, step = c - c2, step - step2
            rest = {x: rest.get(x, 0) - rest2.get(x, 0) for x in {*rest, *rest2}}
        signed = lambda x: ((x + (1 << w - 1)) & (1 << w) - 1) - (1 << w - 1)  # noqa: B023, E731
        c, step, rest = signed(c), abs(signed(step)), [f for f in map(signed, rest.values()) if f]
        out += max(0, len(rest) + (c != 0) - 1) + (0 if step <= 1 else 1 if step & step - 1 == 0 else 3) + (at > 0)
    return out


def price(turn, steps, lanes, code, fold):
    """What the arbiter wants to know. The fold and the vector of identities are paid once each time the loop is entered."""
    slots = len(turn.d["reductions"])
    asks = sum(bool(ask) for *_, ask in turn.d["apart"])
    entry = LANES_ENTRY + APART * asks + 2 * slots + 4 * math.ceil(math.log2(lanes)) * slots
    per_turn = (moving(code, len(turn.streams)) + LATCH) / lanes
    size = round((moving(code, len(turn.streams)) + LATCH + LANES_ENTRY + APART * asks) * BYTES_PER_INSTRUCTION + len(fold.rstrip(b"\0\xcc")))
    first = CostVector(steps, per_turn, entry, 0, 0, size, False)
    return CostVector(steps, per_turn, entry, 0, max(16, 2 * lanes, 2 * first.breakeven), size, False, short_exit_uops=front(turn))


def width(turn, steps, forks, blocks, codes, force=None):
    """(sample, cost) of the narrowest block that is nearly as good as the best one, as in `planner.width`, or None"""
    costs = {}
    for x in blocks:
        if isinstance(x, dict):
            costs[x["lanes"]] = x, price(turn, steps, x["lanes"], codes[x["name"]], codes[x["fold"]])
    if not costs:
        return None
    each = {w: c.kernel_uops_per_turn for w, (_, c) in costs.items()}
    near = [w for w in each if each[w] <= 1.25 * min(each.values())]
    good = near if force == "any" else [w for w in each if w == force] if force is not None else [w for w in near if (2 if forks else 1.5) * each[w] <= steps and steps - each[w] >= 3]
    return costs[min(good)] if good else None


# -- choosing and proving -------------------------------------------------------------------------------------------------------

def one_turn(job):
    machine.quiet()
    return reduce_proofs.turn(*job)


def one_proof(job):
    """One of the other proofs, or what went wrong with it"""
    machine.quiet()
    kind, args = job
    try:
        return getattr(reduce_proofs, kind)(*args)
    except (proofs.solver.Reject, ValueError, KeyError, IndexError) as e:
        return {"name": kind, "proved": False, "queries": 0, "seconds": 0, "why": f"error {e!r}"}


def gather(contracts, survey, only=None):
    """[(contracts of this loop, loop of the survey, its turn, machine code, entrances, module)]"""
    known, out = {}, []
    for c in schema.load(contracts, check=False).contracts:
        if c["kind"] == "loop" and c["contract_complete"]:
            known.setdefault(planner.key(c), []).append(c)
    for m in kernels.survey(Path(survey) / "reduce"):
        mine = [x for x in m["loops"] if "turn" in x and x.get("reductions") and (only is None or only(x))]
        if mine:
            of = lambda x, m=m: m["turns"][x.get("samples", x["turn"])]  # noqa: E731  the same turn, compiled for the processor of this function
            names = [b[k] for x in mine for b in of(x)["blocks"] if isinstance(b, dict) for k in ("name", "fold")]
            codes, enter = reduce_proofs.compiled(m["blocks"], names), proofs.functions(m["blocks"])
            out += [(known.get((x["function"], x["header"]), []), x, machine.usable(of(x), codes), codes, enter, m) for x in mine]
    return out


def make(contracts, survey, workers=None, only=None, force=None):
    """(candidates, evidence by proof id, a row for every loop with a reduction). `force`, for tests: this many lanes, or "any" for the best
    number, whether it pays or not and whatever LLVM does itself."""
    rows, wanted, loops = [], [], Loops(contracts)
    for found, x, turn, codes, enter, m in gather(contracts, survey, only):
        row = {"function": x["function"], "header": x["header"], "source": x.get("source", ""), "turn": x["turn"], "steps": x["steps"], "forks": x["forks"], "reductions": x["reductions"], "why": ""}
        rows.append(row)
        t = turns.Turn(turn["text"])
        choice = width(t, x["steps"], x["forks"], turn["blocks"], codes, force)
        if x["vectorized"] and force is None:
            row["why"] = "LLVM vectorizes this loop itself"
        elif len(found) != 1:
            row["why"] = "no single contract"
        elif choice is None:
            row["why"] = "not cheaper"
        else:
            spec, cost = choice
            row["lanes"], row["cost"] = spec["lanes"], round(cost.kernel_uops_per_turn, 2)
            wanted.append((row, found[0], x, turn, codes, enter, m, spec, cost))
    checked = planner.each(one_turn, [(c, x["about"], turn["text"]) for _, c, x, turn, *_ in wanted], workers)
    jobs = []
    for (row, _, x, turn, codes, enter, m, spec, _), (facts, why) in zip(wanted, checked):
        row["why"], row["turn_proof"] = why or "", facts
        if not facts:
            continue
        head, sums = turn["lanes"], [[r["op"], r["width"]] for r in x["reductions"]]
        jobs += [(row, (kind, tuple(s))) for s in sorted({tuple(s) for s in sums}) for kind in ("laws", "induction")]
        jobs += [(row, ("block", (turn["text"], spec, codes[spec["name"]]))), (row, ("fold", (sums, spec["lanes"], spec["fold"], codes[spec["fold"]]))), (row, ("entrance", (turn["text"], head, enter[head["name"]])))]
        if x["about"]["outs"]:
            jobs.append((row, ("order", (turn["text"],))))
    first = {}  # each question once
    for i, (_, job) in enumerate(jobs):
        first.setdefault(planner.question(job), i)
    said = dict(zip(first, planner.each(one_proof, [jobs[i][1] for i in first.values()], workers)))
    for row, job in jobs:
        r = said[planner.question(job)]
        row.setdefault("proofs", []).append(r)
        if not r["proved"]:
            row["why"] = row["why"] or f"not proved: {r['name']} {r['why']}"[:200]
    candidates, evidence = [], {}
    for row, c, x, turn, codes, enter, m, spec, cost in wanted:
        if row["why"]:
            continue
        hook = m.get("hook", "optimizer_early")
        more = {**{k: row[k] for k in ("function", "header", "source", "turn", "lanes", "cost", "steps", "forks", "reductions", "turn_proof", "proofs")}, "module": m.get("module", ""), "not_proved_here": NOT_PROVED}
        proof = hashlib.sha256(json.dumps(more, sort_keys=True).encode()).hexdigest()
        evidence[proof] = more
        params = {"lanes": spec["lanes"], "width": spec["lanes"], "turn_sha256": x["turn"], "min": cost.min_turns,
                  "reductions": [{**{k: r[k] for k in ("phi_index", "op", "width", "lane_node", "init_node", "exit_kind")}, "identity": str(r["identity"])} for r in x["reductions"]]}
        candidates.append(OptCandidate("evis_vec", "lanes", more["module"], x["function"], HOOK[hook], m["functions"][x["function"]], x["header"], row["turn_proof"]["region"], row["turn_proof"]["contract"],
                                       params, cost, proof, more, loops.facts(x["function"], hook, x["header"], data_exit=False)))
    candidates.sort(key=lambda c: (c.function, c.header_block))
    return candidates, evidence, rows


# -- a plan ----------------------------------------------------------------------------------------------------------------------

def entries(candidates):
    """Lines for `stage2_lowering`, without asking the arbiter"""
    return [{"id": f"vec-reduce-{c.proof_id[:16]}-{c.header_block}", "engine": c.plan_engine, "kind": c.plan_kind, "function": c.function, "region": c.region_id, "hook": c.plan_hook, "ir_sha256": c.ir_fingerprint,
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
    print(f"{len(rows)} loops with reductions, {len(candidates)} planned")
    for r in rows:
        if not r["why"]:
            print(f"  {r['lanes']:2} lanes, {r['cost']:5.2f} instructions for {r['steps']:3} steps  {'+'.join(x['op'] + str(x['width']) for x in r['reductions'])}  {r['function'][-60:]} {r['header']}  {r['source'][-50:]}")
    for k, n in collections.Counter(r["why"] for r in rows if r["why"]).most_common():
        print(f"{n:6} {k}")


if __name__ == "__main__":
    main(sys.argv[1:])
