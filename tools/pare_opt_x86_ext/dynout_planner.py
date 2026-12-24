#!/usr/bin/env python3
"""Which loops with a cursor and which copies get a fast way in front, what that costs, and the proof for each: contracts of layer 1 and a survey -> entries
of evis.plan.v1.

    python3 -B tools/pare_opt_x86_ext/dynout_planner.py <contracts> <survey> <plan> [--workers N] [--only name] [--copies] [--longest N]

Contracts and survey come from one module, see `planner.py`; the survey of `surveyDynOut` lies in `<survey>/dynout`. Nothing in it is believed. A loop is
planned if everything in `dynout_proofs.py` that its kind needs is proved:

  compact  the turn, the conditions in front, the block that asks who is kept, and the pieces that put eight elements side by side
  expand   the turn, the conditions in front, the block
  copy     the turn, the conditions in front, the two moves of 16 bytes, the kernel for copies within one area
  blocks   the two moves of 16 bytes, and with --longest the kernel for blocks. There is no turn to be proved: what stands there is
           llvm.memcpy or llvm.memmove, and the same bytes are copied

and if it pays, which nobody can know for sure: it depends on the data. docs/wave_g_t3_dynout_report.md has the times. Copies of areas that may overlap
are planned with --copies only, as in `planner.py`: LLVM has vectors for them, which are better for some lengths and distances.

What comes out are `OptCandidate`s for the arbiter, or by `entries` lines of a plan without one.
"""
import argparse
import collections
import dataclasses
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
from pare_contract import region as regions, schema  # noqa: E402
from pare_opt_x86_ext import dynout_isa, dynout_proofs, kernels, machine, planner, proofs  # noqa: E402
from pare_opt_x86_ext.machine import M  # noqa: E402

APART = 4  # instructions that ask whether two areas are apart
LATCH = 2  # counting and jumping, once for each block
CURSOR = 1  # moving on, once for each eight elements
CALL = 20  # instructions of a call of memcpy for a few bytes: the call, asking for the length, the moves, the way back
ASKS = 2  # comparisons with their jumps in front of each block that is copied: fewer than 32 bytes? At least 16? See `lengthFirst` in the plugin
HOOK = {"optimizer_early": "OptimizerEarly", "vectorizer_start": "VectorizerStart"}
MOVES = (M.VMOVDQU, M.VMOVDQA, M.VMOVUPS, M.VMOVAPS, M.VMOVUPD, M.VMOVAPD, M.VMOVD, M.VMOVQ, M.MOV)
NOT_PROVED = ["areas with `ask` false are apart, and with slack nobody has written to the output yet: LLVM's analyses in the plugin", "that LLVM compiles these pieces in their new place as it did alone",
              "that the plugin freezes what it loads and what comes from outside, once for all uses: undef and poison are numbers for the proofs",
              "the branches around them, the copy of the loop and the values behind it: tested with compiled loops"]


# -- what it costs --------------------------------------------------------------------------------------------------------------

def spent(code, moving, registers=None):
    """Instructions that have to be done again each time, given what is another one each time. The rest is computed in front of the loop. `registers` points to values
    that lie in memory in the sample and in registers in the loop: what only brings them or puts them back is free."""
    base, info = iced.RegisterExt.full_register, machine._INFO
    again, out = set(moving), 0
    for i in dynout_isa.reached(code):
        if i.mnemonic in (M.VZEROUPPER, M.NOP, M.PUSH, M.POP, M.RET):
            continue
        used = info.info(i)
        reads, writes = ({base(u.register) for u in used.used_registers() if u.access in some} for some in (machine._READ, machine._WRITE))
        stores = any(m.access in machine._WRITE for m in used.used_memory())
        free = registers is not None and i.mnemonic in MOVES and base(i.memory_base) == registers
        if reads & again or stores or free:
            out += not free
            again |= writes
        else:
            again -= writes
    return out


R = iced.Register
STREAMS = (R.RDX, R.RCX, R.R8, R.R9)


def price(x, turn, spec, codes, slack=False):
    """What the arbiter wants to know. `spec`: the sample of a block, or none for copies"""
    d, mode = turn, x["mode"]
    if mode in ("copy", "blocks"):
        pieces = [len(dynout_isa.reached(codes[b["name"]])) for b in d["blocks"]]
        if mode == "copy":  # a turn is one byte
            return CostVector(x["steps"], pieces[0] / 16, LANES_ENTRY, 0, 16, (pieces[0] + LANES_ENTRY + x["steps"]) * BYTES_PER_INSTRUCTION, True, short_exit_uops=2)
        # A turn is one of the loop around the calls. Nothing stands in front of that loop. Every block pays for the questions about its length, and one that is too
        # short or too long pays for them and then for its call. So that is what goes in vain, and nobody knows how often: a loop has to make enough turns that a
        # few blocks of the right length can be expected. The plugin does not count them. It is the arbiter that leaves out loops that are known to be shorter.
        calls = len(x["about"]["copies"])
        asks, each = ASKS * calls, (max(pieces) + ASKS) * calls
        first = CostVector(CALL * calls, each, asks, 0, 0, each * BYTES_PER_INSTRUCTION, False, short_exit_uops=asks)
        return dataclasses.replace(first, min_turns=max(16, 2 * first.breakeven))
    w, code = spec["lanes"], codes[spec["name"]]
    streams = json.loads(d["text"])["streams"]
    each = LATCH + spent(code, STREAMS[:len(streams)], R.RSI if mode == "compact" else None)
    if mode == "compact":
        each += sum(CURSOR + spent(codes[n], (R.RDI, R.RSI, R.RDX), R.RDI) for n in spec["slack" if slack else "units"])
    asks = mode == "expand" and x["forks"] > 0
    entry = LANES_ENTRY + APART * sum(bool(s["ask"]) for s in streams) + 2 * asks
    least = w if mode == "compact" else 4 * w if asks else 2 * w
    return CostVector(x["steps"], each / w, entry, 0, least, round((each + entry + x["steps"]) * BYTES_PER_INSTRUCTION), False, short_exit_uops=2)


def width(x, turn, codes, force=None):
    """(sample, cost) of the number of turns at once, or None. More turns at once are cheaper as long as all of them are of the usual kind, and more expensive
    if not, and more turns are left over. Eight is nearly as good as sixteen for long inputs and better for short ones, so those that ask take
    eight; the others the narrowest that is nearly as good as the best one."""
    costs = {b["lanes"]: (b, price(x, turn, b, codes, x["fresh"])) for b in turn["blocks"] if isinstance(b, dict)}
    if not costs:
        return None
    each = {w: c.kernel_uops_per_turn for w, (_, c) in costs.items()}
    if force not in (None, "any"):
        return costs.get(force)
    good = [min(each)] if x["mode"] == "expand" and x["forks"] else [w for w in each if each[w] <= 1.25 * min(each.values())]
    if force is None:  # a branch that data decides about is a wrong guess now and then, so for a loop with one it is enough to be as good
        branchless = json.loads(turn["text"])["scribbles"] or not x["forks"]
        good = [w for w in good if (1.5 if branchless else 1) * each[w] <= x["steps"]]
    return costs[min(good)] if good else None


# -- choosing and proving -------------------------------------------------------------------------------------------------------

def one_turn(job):
    machine.quiet()
    return dynout_proofs.turn(*job)


def one_proof(job):
    """One of the other proofs, or what went wrong with it"""
    machine.quiet()
    kind, args = job
    try:
        return getattr(dynout_proofs, kind)(*args)
    except (proofs.solver.Reject, ValueError, KeyError, IndexError) as e:
        return {"name": kind, "proved": False, "queries": 0, "seconds": 0, "why": f"error {e!r}"}


def gather(contracts, survey, only=None):
    """[(contracts of this loop, loop of the survey, its turn, machine code, entrances, module)]"""
    known, out = {}, []
    for c in schema.load(contracts, check=False).contracts:
        if c["kind"] == "loop" and c["contract_complete"]:
            known.setdefault(planner.key(c), []).append(c)
    for m in kernels.survey(Path(survey) / "dynout"):
        mine = [x for x in m["loops"] if "turn" in x and (only is None or only(x))]
        if mine:
            names = {n for x in mine for b in m["turns"][x["turn"]]["blocks"] if isinstance(b, dict) for n in (b["name"], *b.get("units", ()), *b.get("slack", ())) if x["mode"] != "copy" or n == b["name"]}
            codes, enter = dynout_proofs.compiled(m["blocks"], names), proofs.functions(m["blocks"])
            out += [(known.get((x["function"], x["header"]), []), x, m["turns"][x["turn"]], codes, enter, m) for x in mine]
    return out


def needed(x, turn, spec, codes, enter, longest):
    """[(kind, arguments)] of the proofs besides that of the turn"""
    text, mode = turn["text"], x["mode"]
    if mode == "blocks":
        return [("pair", (b["name"], codes[b["name"]])) for b in turn["blocks"]] + [("wide", ())] * bool(longest)
    head = spec["entrance_slack" if x["fresh"] else "entrance"]
    out = [("entrance", (text, head, enter[head["name"]], x["fresh"]))]
    if mode == "copy":
        return out + [("pair", (spec["name"], codes[spec["name"]])), ("overlapping", ())]
    if mode == "expand":
        return out + [("expand", (text, spec, codes[spec["name"]]))]
    return out + [("front", (text, spec, codes[spec["name"]]))] + [("unit", (n, codes[n])) for n in spec["slack" if x["fresh"] else "units"]]


def region(contract):
    """What a plan says about a loop whose contract has no part in the proof"""
    r = regions.RegionContract(contract).settled()
    return {"region": r.id, "contract": r.digest, "goals": 0, "solver_queries": 0, "rewritten": 0}


def make(contracts, survey, workers=None, only=None, force=None, copies=False, longest=0):
    """(candidates, evidence by proof id, a row for every loop that the plugin understands). `copies`: also copies of areas that may overlap. `longest`: blocks of 32 to so many
    bytes are copied by the kernel. `force`, for tests: this many turns at once, or "any" for the best number, whether it pays or not and
    whatever LLVM does itself."""
    rows, wanted, loops = [], [], Loops(contracts)
    for found, x, turn, codes, enter, m in gather(contracts, survey, only):
        mode = x["mode"]
        row = {"function": x["function"], "header": x["header"], "source": x.get("source", ""), "turn": x["turn"], "mode": mode, "slack": x["fresh"], "steps": x["steps"], "forks": x["forks"], "why": ""}
        rows.append(row)
        if mode in ("copy", "blocks"):
            spec = turn["blocks"][0]
            choice = spec, price(x, turn, spec, codes)
        else:
            choice = width(x, turn, codes, force)
        if mode == "copy" and not copies and force is None:
            row["why"] = "areas that may overlap: only with --copies"
        elif x["vectorized"] and mode != "copy" and force is None:
            row["why"] = "LLVM vectorizes this loop itself"
        elif len(found) != 1:
            row["why"] = "no single contract"
        elif choice is None:
            row["why"] = "not cheaper"
        else:
            spec, cost = choice
            row["lanes"], row["cost"] = spec.get("lanes", 1), round(cost.kernel_uops_per_turn, 2)
            wanted.append((row, found[0], x, turn, codes, enter, m, spec, cost))
    ask = [w for w in wanted if w[0]["mode"] != "blocks"]
    checked = dict(zip((id(w[0]) for w in ask), planner.each(one_turn, [(c, x["about"], turn["text"]) for _, c, x, turn, *_ in ask], workers)))
    jobs = []
    for row, c, x, turn, codes, enter, m, spec, _ in wanted:
        facts, why = checked[id(row)] if id(row) in checked else (region(c), None)
        row["why"], row["turn_proof"] = why or "", facts
        if facts:
            jobs += [(row, job) for job in needed(x, turn, spec, codes, enter, longest)]
    first = {}  # each question once. The proof of the copy kernel shares itself out among processes, so it is not given to one of ours
    for i, (_, job) in enumerate(jobs):
        first.setdefault(planner.question(job), i)
    alone = [q for q in first if q[0] == "overlapping"]
    rest = [q for q in first if q not in alone]
    said = {q: one_proof(jobs[first[q]][1]) for q in alone}
    said |= dict(zip(rest, planner.each(one_proof, [jobs[first[q]][1] for q in rest], workers)))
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
        more = {**{k: row[k] for k in ("function", "header", "source", "turn", "mode", "slack", "lanes", "cost", "steps", "forks", "turn_proof", "proofs")}, "module": m.get("module", ""), "not_proved_here": NOT_PROVED}
        proof = hashlib.sha256(json.dumps(more, sort_keys=True).encode()).hexdigest()
        evidence[proof] = more
        params = {"lanes": row["lanes"], "width": row["lanes"], "turn_sha256": x["turn"], "min": cost.min_turns,
                  "dynout": {"mode": x["mode"], **({"slack": True} if x["fresh"] else {}), **({"longest": longest} if x["mode"] == "blocks" and longest else {})}}
        candidates.append(OptCandidate("evis_vec", "lanes", more["module"], x["function"], HOOK[hook], m["functions"][x["function"]], x["header"], row["turn_proof"]["region"], row["turn_proof"]["contract"],
                                       params, cost, proof, more, loops.facts(x["function"], hook, x["header"], data_exit=False)))
    candidates.sort(key=lambda c: (c.function, c.header_block))
    return candidates, evidence, rows


# -- a plan ----------------------------------------------------------------------------------------------------------------------

def entries(candidates):
    """Lines for `stage2_lowering`, without asking the arbiter"""
    return [{"id": f"vec-dynout-{c.proof_id[:16]}-{c.header_block}", "engine": c.plan_engine, "kind": c.plan_kind, "function": c.function, "region": c.region_id, "hook": c.plan_hook, "ir_sha256": c.ir_fingerprint,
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
    a.add_argument("--copies", action="store_true", help="also copies of areas that may overlap")
    a.add_argument("--longest", type=int, default=0, help="copy blocks of 32 to so many bytes with a kernel. Default: leave them to memcpy, which was as fast")
    a = a.parse_args(argv)
    candidates, evidence, rows = make(a.contracts, a.survey, a.workers, lambda x: a.only in x["function"], copies=a.copies, longest=a.longest)
    write_plan(a.plan, candidates, kernels.evis_digest())
    proofs.publish(Path(a.plan).with_suffix(".proofs.json"), json.dumps({"entries": evidence, "loops": rows}, indent=1))
    print(f"{len(rows)} loops with a cursor or a copy, {len(candidates)} planned")
    for r in rows:
        if not r["why"]:
            print(f"  {r['mode']:7} {r['lanes']:2} turns at once, {r['cost']:5.2f} instructions for {r['steps']:3} steps  {r['function'][-60:]} {r['header']}  {r['source'][-50:]}")
    for k, n in collections.Counter(r["why"] for r in rows if r["why"]).most_common():
        print(f"{n:6} {k}")


if __name__ == "__main__":
    main(sys.argv[1:])
