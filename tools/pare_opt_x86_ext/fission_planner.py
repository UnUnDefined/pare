#!/usr/bin/env python3
"""Which loops with an ordered recurrence are taken apart, what that costs, and the proofs for each: contracts of layer 1 and a survey -> entries of evis.plan.v1.

    python3 -B tools/pare_opt_x86_ext/fission_planner.py <contracts> <survey> <plan> [--workers N] [--only name]

Contracts and survey come from one module, see `planner.py`; the survey of `surveyFission` lies in `<survey>/fission`. Nothing in it is believed. A loop is planned if all of
`fission_proofs.py` holds for it: the turn, the order inside of it, the machine code of the turn and of the test in front, and that everything from outside is frozen. And only if a
turn takes clearly less time than before. One turn still waits for the one before it, so what counts is how long that is, not how many instructions there are.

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

from evis_opt import plan_schema  # noqa: E402
from evis_opt.adapters import BYTES_PER_INSTRUCTION, LENGTH_TEST, Loops  # noqa: E402
from evis_opt.types import CostVector, OptCandidate  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86_ext import fission_proofs, kernels, machine, planner, proofs, turns  # noqa: E402
from pare_opt_x86_ext.machine import M  # noqa: E402

HOOK = {"optimizer_early": "OptimizerEarly", "vectorizer_start": "VectorizerStart"}
NOT_PROVED = ["areas with `ask` false are apart: LLVM's analyses in the plugin", "that LLVM compiles the turn in its place as it did alone",
              "the branches around it and the values behind the loop: tested with compiled loops"]

# Cycles on a P-core of an i9-14900K. docs/w4_fission_report.md has a table of what these numbers say about each loop of the tests, and what the clock says.
STEPS_PER_CYCLE = 4  # of the loop as it is
PER_CYCLE = 4  # instructions of a turn that is taken apart
WAIT = {"mulrs": 5, "mulrs_sat": 5, "mulq": 7, "mulhs": 5, "mulhu": 5}  # until the next operation has its operand
MULD = 10  # vpmulld
AGAIN = 3  # the state is moved by a lane, and the new number comes into it
GAIN = 1.25  # what a loop has to gain
TURNS = 16


def waiting(turn):
    """Cycles from one turn to the next that no processor can save, however much it does at once: the longest way from the state to the state. What comes from a stream or is
    a coefficient has been there for a long time. A vector is there when its last lane is."""
    long_ago, when = float("-inf"), [0.0] * len(turn.d["state"])
    after = {}  # node of the state in this turn -> the one that takes its place
    for i, n in enumerate(turn.nodes):
        if n["op"] == "cell" and (n["object"], n["off"]) in turn.cells:
            after[i] = turn.cells[n["object"], n["off"]]
        elif n["op"] == "phi":
            after[i] = turn.d["phis"][n["n"]]
    for turns in range(2 * TURNS):
        if turns == TURNS:
            middle = max(when, default=0)
        at = [long_ago] * len(turn.nodes)
        for t, lanes in zip(when, turn.d["state"]):
            for i in lanes:
                if i >= 0:
                    at[i] = t
        for s in turn.d["steps"]:
            if s["kind"] == "pack":
                wait = (MULD if turn.w == 32 else 5) if s["op"] == "mul" else WAIT.get(s["op"], 1)
                done = max(at[i] for k in "ab" for i in s[k] if i >= 0) + wait + 2 * bool(s["mend"])
                for i in s["nodes"]:
                    if i >= 0:
                        at[i] = done
            else:
                t = at[s["first"]]
                for _, p, to in s["links"]:
                    t = at[to] = max(t, at[p] + 1) + 1  # its lane is brought to the place of the sum
        when = [max((at[after.get(i, i)] for i in lanes if i >= 0), default=long_ago) + AGAIN for lanes in turn.d["state"]]
    return max(0, (max(when, default=0) - middle) / TURNS) if max(when, default=long_ago) > long_ago else 0


def working(code):
    return sum(i.mnemonic not in (M.VZEROUPPER, M.NOP, M.RET, M.PUSH, M.POP) for i in machine.decode(code))


def price(turn, steps, code, enter):
    """What the arbiter wants to know, in steps of the loop. The state is loaded in front and is in registers from there on; the turn itself writes what it changes, as the loop does."""
    each = max(waiting(turn), working(code) / PER_CYCLE) * STEPS_PER_CYCLE
    entry = LENGTH_TEST + len(enter) / 4 + 4 * len(turn.d["state"])  # an instruction has about four bytes
    size = round(working(code) * BYTES_PER_INSTRUCTION + len(enter))
    first = CostVector(steps, each, entry, 0, 0, size, False)
    return CostVector(steps, each, entry, 0, max(4, 2 * first.breakeven), size, False, short_exit_uops=LENGTH_TEST)


# -- choosing and proving -------------------------------------------------------------------------------------------------------

def one_turn(job):
    machine.quiet()
    said, why = turns.answer(fission_proofs.turn, job)
    return said or (None, why)


def one_proof(job):
    """One of the other proofs, or what went wrong with it"""
    machine.quiet()
    kind, args = job
    said, why = turns.answer(getattr(fission_proofs, kind), args)
    return {"name": kind, "proved": False, "queries": 0, "seconds": 0, "why": why} if why else said


def gather(contracts, survey, only=None, refused=None):
    """[(contracts of this loop, loop of the survey, its turn, machine code, LLVM IR of the samples, module)]. `refused` gets a row for each of the others."""
    known, out = {}, []
    for c in schema.load(contracts, check=False).contracts:
        if c["kind"] == "loop" and c["contract_complete"]:
            known.setdefault(planner.key(c), []).append(c)
    for m in kernels.survey(Path(survey) / "fission"):
        mine = []
        for x in [*m["loops"], *m.get("refused", ())]:
            if only is not None and not only(x):
                continue
            t = m["turns"].get(x.get("samples", x.get("turn")))
            good = isinstance(t, dict) and isinstance(t.get("text"), str) and isinstance(t.get("samples"), dict) and all(isinstance(t["samples"].get(k), str) for k in ("turn", "enter"))
            if "turn" in x and good:
                mine.append((x, t))
            elif refused is not None:
                refused.append({"function": x["function"], "header": x["header"], "source": x.get("source", ""),
                                "why": "the survey has lost its turn" if "turn" in x else f"the plugin: {x.get('why') or 'it does not say why'}"})
        if mine:
            codes, bodies = fission_proofs.compiled(m["blocks"], {t["samples"][k] for _, t in mine for k in ("turn", "enter")}), fission_proofs.bodies(m["blocks"])
            out += [(known.get((x["function"], x["header"]), []), x, t, codes, bodies, m) for x, t in mine]
    return out


def make(contracts, survey, workers=None, only=None, force=False):
    """(candidates, evidence by proof id, a row for every loop: the planned ones have an empty `why`, and all others a reason). `force`, for tests: whether it pays or not"""
    rows, refused, wanted, loops = [], [], [], Loops(contracts)
    for found, x, t, codes, bodies, m in gather(contracts, survey, only, refused):
        row = {"function": x["function"], "header": x["header"], "source": x.get("source", ""), "turn": x["turn"], "steps": x["steps"], "why": ""}
        rows.append(row)
        about = loops.facts(x["function"], m.get("hook", "optimizer_early"), x["header"], data_exit=False)
        try:
            turn, (one, enter) = fission_proofs.Turn(t["text"]), (t["samples"][k] for k in ("turn", "enter"))
            cost = price(turn, x["steps"], codes[one], codes[enter])
        except turns.MALFORMED as e:
            row["why"] = turns.unread(e)
            continue
        row["lanes"], row["cost"] = turn.lanes, round(cost.kernel_uops_per_turn, 2)
        if hashlib.sha256(t["text"].encode()).hexdigest() != x["turn"]:
            row["why"] = "the text is not the one that was hashed"
        elif about.llvm_vectorized and not force:
            row["why"] = "LLVM vectorizes this loop itself"
        elif len(found) != 1:
            row["why"] = "no single contract"
        elif cost.steady < GAIN and not force:
            row["why"] = "not cheaper"
        else:
            wanted.append((row, found[0], x, t, codes, bodies, m, cost, about))
    checked = planner.each(one_turn, [(c, x["about"], t["text"]) for _, c, x, t, *_ in wanted], workers)
    jobs = []
    for (row, _, _, t, codes, bodies, *_), (facts, why) in zip(wanted, checked, strict=True):
        row["turn_proof"] = facts
        row["why"] = why or ("" if facts else "the turn is not proved, and nobody says why")
        if facts:
            one, enter = (t["samples"][k] for k in ("turn", "enter"))
            jobs += [(row, job) for job in (("hazard", (t["text"],)), ("block", (t["text"], one, codes[one])), ("entrance", (t["text"], enter, codes[enter])),
                                            ("frozen", (bodies[one],)), ("frozen", (bodies[enter],)), ("corner", ()))]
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
    for row, c, x, t, codes, _, m, cost, about in wanted:
        if row["why"]:
            continue
        more = {**{k: row[k] for k in ("function", "header", "source", "turn", "lanes", "cost", "steps", "turn_proof", "proofs")}, "module": m.get("module", ""), "not_proved_here": NOT_PROVED}
        proof = hashlib.sha256(json.dumps(more, sort_keys=True).encode()).hexdigest()
        evidence[proof] = more
        params = {"fission": 1, "lanes": row["lanes"], "turn_sha256": x["turn"], "min": cost.min_turns}
        candidates.append(OptCandidate("evis_vec", "lanes", more["module"], x["function"], HOOK[m.get("hook", "optimizer_early")], m["functions"][x["function"]], x["header"],
                                       row["turn_proof"]["region"], row["turn_proof"]["contract"], params, cost, proof, more, about))
    candidates.sort(key=lambda c: (c.function, c.header_block))
    return candidates, evidence, rows + refused


# -- a plan ----------------------------------------------------------------------------------------------------------------------

def entries(candidates):
    """Lines for `stage2_lowering`, without asking the arbiter"""
    return [{"id": f"vec-fission-{c.proof_id[:16]}-{c.header_block}", "engine": c.plan_engine, "kind": c.plan_kind, "function": c.function, "region": c.region_id, "hook": c.plan_hook, "ir_sha256": c.ir_fingerprint,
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
    print(f"{sum('turn' in r for r in rows)} loops that can be taken apart, {len(candidates)} planned")
    for r in rows:
        if not r["why"]:
            print(f"  {r['lanes']:2} lanes, {r['steps']:3} steps in the time of {r['cost']:5.1f}  {r['function'][-60:]} {r['header']}  {r['source'][-50:]}")
    for k, n in collections.Counter(r["why"] for r in rows if r["why"]).most_common():
        print(f"{n:6} {k}")


if __name__ == "__main__":
    main(sys.argv[1:])
