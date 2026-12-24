#!/usr/bin/env python3
"""Loops whose streams have gaps: which of them are worth a fast loop, and the proof for each. Everything else is left to `planner.py`.

    python3 -B tools/pare_opt_x86_ext/strided_planner.py <contracts> <survey> <plan>

`planner.Check` proves that a turn of the contract is the turn that the plugin describes, byte by byte, with gaps or without. The block, the
conditions in front and the order of the turns are up to `strided_proofs`.

What a loop costs is another matter here. Elements that are not neighbours are loaded and stored one by one, so a block saves nothing there: all
it can win is in between. `machine.cost` counts instructions and takes a gather for one of them. `kernel` counts what the processor makes of them,
`scalar` what it makes of the loop as it is, both from below for the loop and from above for the block. A loop that copies fields does not get to
the 1.5 that `evis_opt/arbiter.py` asks for. No rule here says so: the numbers do.

To be folded into `planner.py` when the tracks are merged.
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
from pare_opt_x86_ext import kernels, machine, planner, proofs, strided_isa, strided_proofs, turns  # noqa: E402
from pare_opt_x86_ext.machine import M  # noqa: E402

STEADY, SAVED = 1.5, 4  # times fewer uops in a turn, and so many fewer: as in `planner.width`
GATHER = 5  # uops of a gather, whatever its width
LOOP = 2  # a turn of any loop: one addition, one comparison with its jump
INSERTS = {M.VPINSRB, M.VPINSRW, M.VPINSRD, M.VPINSRQ, M.VINSERTPS}
EXTRACTS = {M.VPEXTRB, M.VPEXTRW, M.VPEXTRD, M.VPEXTRQ, M.VEXTRACTPS, M.VMOVD, M.VMOVQ, M.VMOVSS, M.VMOVSD}
# An operation of a turn -> uops. What is not here is one. `ext`, `concat` and widening come with a load or a store; `select` is a comparison's cmov.
FREE = {"const", "turn", "sym", "init", "start", "ext", "concat", "zext", "sext", "load"}
TWO = {"umin", "umax", "smin", "smax"}


def apart(turn, lanes):
    """uops per turn for the elements that have no neighbours, however the block handles them. Two for each that is stored: out of the vector, and
    into memory. Two for each of one or two bytes that is loaded, and its part of a gather for a larger one. If nothing happens in between,
    LLVM makes plain copies of them, with fewer uops. Then the block is the loop unrolled, which is nothing to win with a kernel."""
    out = 0
    for k, s in enumerate(turn.streams):
        full = [abs(s["stride"])]
        alone = lambda parts: [hi - lo for lo, hi in strided_proofs.joined(parts)] not in ([], full)  # noqa: E731
        puts, gets = strided_proofs.stored(turn, k), strided_proofs.fetched(turn, k)
        if alone(puts):
            out += 2 * len(puts)
        if alone(gets) and not 0 < s["stride"] <= strided_proofs.FRAME:
            out += sum(2 if hi - lo < 4 else GATHER * (hi - lo) / min(32, lanes * (hi - lo)) for lo, hi in gets)
    return out


def kernel(code, turn, lanes):
    """uops of a block for each turn it does. An element from memory into a vector is two, and so is one from a vector into memory."""
    more, streams = 0, len(turn.streams)
    for i in machine.decode(code):
        memory = [k for k in range(i.op_count) if i.op_kind(k) == iced.OpKind.MEMORY]
        if i.mnemonic in strided_isa.KINDS:
            more += GATHER - 1
        elif i.mnemonic in INSERTS and memory or i.mnemonic in EXTRACTS and memory == [0]:
            more += 1
    return max(machine.cost(code, streams) + more, apart(turn, lanes) * lanes) / lanes + (LOOP + streams) / lanes  # one more addition for each pointer


def scalar(turn, steps):
    """uops of one turn of the loop as it is. Never more than the instructions that LLVM has for it."""
    data = []  # is it made of what a turn loads? Counters are not, and LOOP has them
    for n in turn.nodes:
        data.append(n["op"] == "load" or any(data[a] for a in n["a"]))
    roots = [n for out in turn.d["outs"] for _, n in out["elements"]] + [g["node"] for g in turn.d["stop"]] + [x["now"] for x in turn.slots + turn.d["kept"] if data[x["now"]]]
    below, out = needed(turn, roots), LOOP + sum(len(x["elements"]) for x in turn.d["outs"])
    for j in below:
        n = turn.nodes[j]
        if n["op"] == "load":
            out += 1
        elif n["op"] == "sum" and turn.moving[j]:
            factors = [turns.signed(int(k), n["w"]) for k in n["c"][1:]]
            out += len(factors) - 1 + (int(n["c"][0]) != 0) + sum(abs(k) != 1 for k in factors)
        elif n["op"] not in FREE and turn.moving[j]:
            out += 2 if n["op"] in TWO else 1
    return min(out, steps)


def needed(turn, roots):
    """The nodes that these are made of, without those that are only there for the address of a load"""
    seen, todo = set(), list(roots)
    while todo:
        j = todo.pop()
        if j not in seen:
            seen.add(j)
            n = turn.nodes[j]
            if n["op"] != "load":
                todo += n["a"]
            elif turn.place(j)[0] == "table":
                todo.append(turn.place(j)[2])
    return seen


def width(turn, blocks, codes, steps, force=None, forks=0):
    """(turns per block, uops per turn, uops of the loop per turn) or None, by the rule of `planner.width` with these numbers"""
    now = scalar(turn, steps)
    costs = {x["lanes"]: kernel(codes[x["name"]], turn, x["lanes"]) for x in blocks if isinstance(x, dict)}
    if force is None:
        good = [w for w, c in costs.items() if c <= 1.25 * min(costs.values()) and (2 if forks else STEADY) * c <= now and now - c >= SAVED]
    else:
        good = [w for w, c in costs.items() if w == force or force == "any" and c <= 1.25 * min(costs.values())]
    return (min(good), round(costs[min(good)], 2), now) if good else None


def one_proof(job):
    """As `planner.one_proof`, with the proofs of `strided_proofs`"""
    machine.quiet()
    kind, args = job
    try:
        return getattr(strided_proofs, kind)(*args)
    except (proofs.solver.Reject, ValueError, KeyError, IndexError) as e:
        return {"name": kind, "proved": False, "queries": 0, "seconds": 0, "why": f"error {e!r}"}


def make(contracts, survey, workers=None, only=None, force=None, turn_of=planner.one_turn):
    """(entries, evidence by proof id, a row for every loop with gaps), as `planner.make` has them. `force`: this many turns at once, or "any"
    for the best number, whether it pays or not and whatever LLVM does itself. `turn_of`: what checks a turn."""
    rows, wanted = [], []
    for found, x, turn, codes, enter, m in planner.gather(contracts, survey, only):
        t = turns.Turn(turn["text"])
        if turn["copy"] or not strided_proofs.sparse(t):
            continue
        row = {"function": x["function"], "header": x["header"], "source": x.get("source", ""), "turn": x["turn"], "steps": scalar(t, x["steps"]), "instructions": x["steps"], "forks": x["forks"], "why": ""}
        rows.append(row)
        choice = width(t, turn["blocks"], codes, x["steps"], force, x["forks"])
        if x["vectorized"] and not t.tables and force is None:
            row["why"] = "LLVM vectorizes this loop itself"
        elif len(found) != 1:
            row["why"] = "no single contract"
        elif choice is None:
            row["why"] = "not cheaper" if any(isinstance(b, dict) for b in turn["blocks"]) else "no block: " + "; ".join(sorted({b for b in turn["blocks"] if isinstance(b, str)}))[:80]
        else:
            row["lanes"], row["cost"], _ = choice
            wanted.append((row, found[0], x, turn, codes, enter, m))
    checked = planner.each(turn_of, [(c, x["about"], turn["text"]) for _, c, x, turn, *_ in wanted], workers, [f"turn {r['function'][-50:]} {r['header']}" for r, *_ in wanted])
    jobs = []
    for (row, _, x, turn, codes, enter, m), (facts, why) in zip(wanted, checked):
        row["why"], row["turn_proof"] = why or "", facts
        if not facts:
            continue
        spec, head = next(b for b in turn["blocks"] if isinstance(b, dict) and b["lanes"] == row["lanes"]), turn["lanes"]
        jobs += [(row, ("block", (turn["text"], spec, codes[spec["name"]]))), (row, ("entrance", (turn["text"], head, enter[head["name"]]))), (row, ("order", (turn["text"],)))]
        if x["about"]["stop"]:
            jobs.append((row, ("page", (turn["text"], spec))))
    first = {}
    for i, (_, job) in enumerate(jobs):
        first.setdefault(planner.question(job), i)
    said = dict(zip(first, planner.each(one_proof, [jobs[i][1] for i in first.values()], workers, [f"{jobs[i][1][0]} {jobs[i][0]['function'][-50:]}" for i in first.values()])))
    for row, job in jobs:
        r = said[planner.question(job)]
        row.setdefault("proofs", []).append(r)
        if not r["proved"]:
            row["why"] = row["why"] or f"not proved: {r['name']} {r['why']}"[:200]
    entries, evidence = [], {}
    for row, c, x, turn, codes, enter, m in wanted:
        if row["why"]:
            continue
        more = {k: row[k] for k in ("function", "header", "source", "turn", "lanes", "cost", "steps", "instructions", "forks", "turn_proof", "proofs")}
        more["demangled"] = c["metadata"].get("demangled", "")
        more["not_proved_here"] = ["fixed state and tables are readable, and areas with `ask` false are apart: LLVM's analyses in the plugin", "that LLVM compiles the block in its new place as it did alone"]
        proof = hashlib.sha256(json.dumps(more, sort_keys=True).encode()).hexdigest()
        evidence[proof] = more
        entries.append({"function": x["function"], "ir": m["functions"][x["function"]], "hook": m.get("hook", "optimizer_early"), "region": row["turn_proof"]["region"], "header": x["header"], "kind": "lanes",
                        "lanes": row["lanes"], "turn": x["turn"], "proof": proof})
    entries.sort(key=lambda e: (e["function"], e["header"]))
    return entries, evidence, rows


def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("contracts"), a.add_argument("survey"), a.add_argument("plan")
    a.add_argument("--workers", type=int, help="processes at once. Default: EVIS_WORKERS or PARE_WORKERS, which the CPU gate sets, else 2")
    a = a.parse_args(argv)
    entries, evidence, rows = make(a.contracts, a.survey, a.workers)
    kernels.write_plan(a.plan, entries)
    proofs.publish(Path(a.plan).with_suffix(".proofs.json"), json.dumps({"entries": evidence, "loops": rows}, indent=1))
    print(f"{len(rows)} loops with gaps, {len(entries)} planned")
    for r in rows:
        if not r["why"]:
            print(f"  {r['lanes']:2} turns at once, {r['cost']:5.1f} uops for {r['steps']:3}  {r['function'][-60:]} {r['header']}  {r['source'][-50:]}")
    for k, n in collections.Counter(r["why"] for r in rows if r["why"]).most_common():
        print(f"{n:6} {k}")


if __name__ == "__main__":
    main(sys.argv[1:])
