#!/usr/bin/env python3
"""Which loops get the kernels of evis_seq_bitbuf.cpp, and the proof for each: contracts of layer 1 and a survey -> entries of evis.plan.v1.

    python3 -B tools/pare_opt_x86/bitbuf_planner.py <contracts> <survey> <plan> [--workers N] [--only name]

Both folders come from one run of the compiler, and they have to be two folders. In <survey>/bitbuf.jsonl lies what `surveyBitbuf` has recognized. Nothing in it is
believed: a loop is planned if `bitbuf_proofs.check` finds the same in its contract, and all proofs of the kernel hold. The plugin then derives all of it once more
from the loop, and a plan with another place, form, target or kernel changes nothing.

What comes out are `OptCandidate`s for the arbiter, or by `entries` lines of a plan without one.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from evis_opt import arbiter, plan_schema  # noqa: E402
from evis_opt.adapters import Loops  # noqa: E402
from evis_opt.types import PLACES, CostVector, OptCandidate  # noqa: E402
from pare_contract import region as regions  # noqa: E402
from pare_opt_x86 import bitbuf_proofs, kernels, proofs  # noqa: E402
from pare_x86_core import solver  # noqa: E402

ENGINE, KIND = "evis_seq", "bitbuf_refill"
PLACES.setdefault((ENGINE, KIND), ("stage2_lowering", "seq", f"seq_{KIND}"))  # until types.py has this line itself. evis_opt/seq.py does the same
HOOK = {"optimizer_early": "OptimizerEarly", "vectorizer_start": "VectorizerStart"}
SAME = ("form", "goal", "offset", "loads", "cell", "stores")  # what the plugin and the contract both say
NOT_PROVED = ["the number of turns that the plugin computes in front: it derives it from the tests of the loop, and `bound` is about the forms it takes",
              "that the stores of a turn go to different places, and to none of the input: LLVM's analyses, or else a test when the program runs",
              "that the values in `elsewhere` are used only where another way out of the loop leads: LLVM's analysis of what can be reached",
              "the code that LLVM makes of the kernel next to other code, and the values after the loop: tested with compiled loops"]


# -- what it costs ----------------------------------------------------------------------------------------------------------------

# Truthful one-shot <=8-byte refill cost model (no fake `ROUND = 0.25` artifact).
# The kernel has no loop: it executes `entry` uops once for a burst of `MIN_BYTES..most_turns(form)` bytes (3..8 bytes, or 3..7 for msb_skew),
# so its truthful amortized cost per refilled byte over a full one-shot refill window is `entry / most_turns(form)` (~3.0-4.4 uops/byte,
# giving a truthful ~3.5-4.5x steady-state speedup rather than a 54x model artifact).
# The entry count matches the proved x86-64-v3 machine code (`test_the_price`), with a comparison and its jump counted as one uop.
# About half of the LLVM instructions of a scalar byte-at-a-time turn become uops, plus `UNFORESEEN` (~6 uops/turn) for the branch-misprediction
# and loop-exit overhead of a variable-trip (1..8 byte) refill loop. With the runtime `MIN_BYTES = 3` guard, 1-2 byte refills exit in `GUARD` uops
# and stay on the scalar path; 3..8 byte refills break even at turn 3.
KERNEL = {"msb": 24, "msb_top": 24, "lsb": 24, "msb_skew": 30}
GUARD, APART, STORE = 7, 5, 1  # the tests on need_bytes>=3, counters and page; reader-apart check if LLVM does not know; per stored state field
UNFORESEEN = 6
FEWEST = 8     # bytes left in input window (`min`). The plugin never takes less
BYTES = 4      # for an instruction


def price(row):
    form = row["form"]
    entry = KERNEL[form] + APART * row["checks"] + STORE * row["stores"]
    per_turn = entry / bitbuf_proofs.most_turns(form)
    return CostVector(row["size"] / 2 + UNFORESEEN, per_turn, entry, 0, FEWEST, BYTES * entry, False, short_exit_uops=GUARD)


# -- choosing and proving ---------------------------------------------------------------------------------------------------------

def surveyed(folder):
    """[(hook, module, function, its fingerprint, what `surveyBitbuf` says about one of its loops)]. A row has no hook: that is where the function had this fingerprint."""
    folder, at, out = Path(folder), {}, []
    for f in sorted((folder / "seq").glob("*.json")):
        d = json.loads(f.read_text())
        if not kernels.accepts_digest(d["kernels"]):
            raise SystemExit("the survey was made with another plugin")
        for name, ir in d["functions"].items():
            at.setdefault((d.get("module", ""), name, ir), set()).add(d["hook"])
    seen = set()
    for line in (folder / "bitbuf.jsonl").read_text().splitlines() if (folder / "bitbuf.jsonl").is_file() else ():
        if not line.strip() or line in seen:  # the same function at both hooks gives the same line twice
            continue
        seen.add(line)
        row = json.loads(line)
        out += [(hook, row["module"], row["function"], row["ir"], row) for hook in sorted(at.get((row["module"], row["function"], row["ir"]), ()))]
    return out


def one_loop(job):
    """The proof about one loop: `bitbuf_proofs.check`, or what an earlier run has kept of it"""
    contracts, name, row = job
    known = {}
    for c in contracts:
        known[c["metadata"]["region_id"]] = regions.RegionContract(c, regions=known)
    region = known[name]
    asked = {k: row[k] for k in ("form", "goal", "offset")}
    key = hashlib.sha256(json.dumps(["bitbuf turn", region.deep(), asked, bitbuf_proofs.prover("turn")], sort_keys=True).encode()).hexdigest()
    if facts := solver.recall("pare_opt_x86", key, proofs.OUT / "proofs"):
        return facts, None
    facts, why = bitbuf_proofs.check(region, asked)
    if facts:
        solver.keep("pare_opt_x86", key, proofs.OUT / "proofs", facts)
    return facts, why


def one_kernel(form):
    try:
        return bitbuf_proofs.ensure(form), None
    except (SystemExit, solver.Reject) as e:
        return None, str(e)


def differs(row, facts):
    """Where the plugin and the contract do not say the same"""
    if row["kernel"] != bitbuf_proofs.digest(row["form"]):
        return "the survey was made with another kernel"
    if facts["strict"] and not row["strict"]:
        return "the plugin does not know that the last turn has to pass the tests on the input"
    if facts["elsewhere"] != sorted(row["elsewhere"]):
        return "something is used after the loop that is neither a counter nor the buffer, and the plugin does not say that it is used elsewhere"
    return next((f"the plugin has {k} {row[k]}, and the contract says {facts[k]}" for k in SAME if row[k] != facts[k]), "")


def _refusal_stage(why, origin):
    if origin == "survey":
        return "survey_rejected"
    if not why:
        return "proof_rejected"
    low = why.lower()
    if "no single contract" in low:
        return "missing_contract"
    if "never more than one turn" in low or "never at least" in low or "min_bytes" in low:
        return "trip_rejected"
    if "kernel" in low:
        return "kernel_rejected"
    return "proof_rejected"


def _record_refusals(refusals):
    if not refusals:
        return
    log = arbiter.pending_log.get()
    if log is None:
        log = arbiter.PlannerLog()
        arbiter.pending_log.set(log)
    log.refusals.extend(refusals)


def make(contracts, survey, workers=None, only=None):
    """(candidates, evidence by proof id, a row for every loop that the plugin has recognized). `only`: a test on names of functions"""
    found_rows = [x for x in surveyed(survey) if only is None or only(x[2])]
    if not found_rows:
        return [], {}, []
    known, loops, rows, wanted, refusals = collections.defaultdict(list), Loops(contracts), [], [], []

    def refuse(row, origin):
        refusals.append(dict(family="bitbuf", hook=row["hook"], module=row.get("module", ""), function=row["function"],
                             header=row["header"], source="", width=None, stage=_refusal_stage(row["why"], origin),
                             reason=row["why"], origin=origin))

    for r in regions.load(contracts):
        m = r.metadata
        if r.is_loop:
            known[m["module"], m["hook"], m["function"], m["header_block"]].append(r)
    for hook, module, function, prints, x in found_rows:
        row = {**x, "hook": hook, "why": x["why"]}
        rows.append(row)
        if row["why"]:  # the plugin has said no
            refuse(row, "survey")
            continue
        found = known.get((module, hook, function, x["header"]), [])
        if len(found) != 1:
            row["why"] = "no single contract"
            refuse(row, "planner")
        else:
            wanted.append((row, found[0], prints))
    jobs = [([y.contract for y in (r, *r.below())], r.id, row) for row, r, _ in wanted]
    if len(jobs) > 1:
        with concurrent.futures.ProcessPoolExecutor(workers or solver.workers(2)) as pool:
            said = list(pool.map(one_loop, jobs))
    else:
        said = list(map(one_loop, jobs))
    for (row, *_), (facts, why) in zip(wanted, said):
        row["turn"] = facts
        row["why"] = why or differs(row, facts)
    kernel = {f: one_kernel(f) for f in sorted({row["form"] for row, *_ in wanted if not row["why"]})}
    candidates, evidence = [], {}
    for row, r, prints in wanted:
        if not row["why"]:
            facts, row["why"] = kernel[row["form"]][0], kernel[row["form"]][1] or ""
        if row["why"]:
            refuse(row, "planner")
            continue
        around = loops.facts(row["function"], row["hook"], row["header"], data_exit=False)
        if around.max_turns is not None and around.max_turns < bitbuf_proofs.MIN_BYTES:
            row["why"] = f"there are never at least {bitbuf_proofs.MIN_BYTES} turns"
            refuse(row, "planner")
            continue
        cost = price(row)
        more = {**{k: row[k] for k in ("function", "hook", "module", "header", *SAME, "turn")}, "kernel": facts, "not_proved_here": NOT_PROVED}
        proof = hashlib.sha256(json.dumps(more, sort_keys=True).encode()).hexdigest()
        evidence[proof] = more
        params = {"loads": row["loads"], "form": row["form"], "goal": row["goal"], "offset": row["offset"], "kernel": facts["kernel"], "min": cost.min_turns}
        candidates.append(OptCandidate(ENGINE, KIND, row["module"], row["function"], HOOK[row["hook"]], prints, row["header"], r.id, r.digest, params, cost, proof, more, around))
    _record_refusals(refusals)
    candidates.sort(key=lambda c: (c.function, c.hook, c.header_block))
    return candidates, evidence, rows


# -- a plan ------------------------------------------------------------------------------------------------------------------------

def entries(candidates):
    """Lines for `stage2_lowering`, without asking the arbiter"""
    return [{"id": f"seq-bitbuf-{c.proof_id[:16]}-{c.header_block}", "engine": c.plan_engine, "kind": c.plan_kind, "function": c.function, "region": c.region_id, "hook": c.plan_hook, "ir_sha256": c.ir_fingerprint,
             "header": c.header_block, "priority": 0, "params": c.params, "proof": c.proof_id} for c in candidates]


def write_plan(path, candidates, seq_kernels, vec_source="0" * 64):
    """`seq_kernels`: the digest that the survey has. `vec_source` stands for Engine A, and there is none of it in here"""
    plan = plan_schema.build_plan({"stage2_lowering": entries(candidates)}, vec_source, seq_kernels)
    plan_schema.write_plan(path, plan)
    return plan


def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("contracts"), a.add_argument("survey"), a.add_argument("plan")
    a.add_argument("--workers", type=int, help="processes at once. Default: EVIS_WORKERS, which the CPU gate sets, else 2")
    a.add_argument("--only", default="", help="only functions with this in their name")
    a = a.parse_args(argv)
    candidates, evidence, rows = make(a.contracts, a.survey, a.workers, lambda name: a.only in name)
    write_plan(a.plan, candidates, kernels.evis_digest())
    solver.cache.publish(Path(a.plan).with_suffix(".proofs.json"), json.dumps({"entries": evidence, "loops": rows}, indent=1).encode())
    print(f"{len(rows)} loops that fill up a buffer, {len(candidates)} planned")
    for r in rows:
        print(f"  {r['function'][-70:]} {r['header']} {r['hook']} {r.get('form', '')} {r.get('goal', '')} {r.get('offset', '')}  {r['why'] or 'planned'}")


if __name__ == "__main__":
    main(sys.argv[1:])
