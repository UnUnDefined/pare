#!/usr/bin/env python3
"""Which loops get the kernels of evis_seq_varint.cpp, and the proof for each: contracts of layer 1 and a survey -> entries of evis.plan.v1.

    python3 -B tools/pare_opt_x86/varint_planner.py <contracts> <survey> <plan> [--workers N] [--only name]

Both folders come from one run of the compiler, see `planner.py`. In the survey lies what `surveyVarint` has recognized, under "varint". Nothing in it is
believed: a loop is planned if `varint_proofs.check` finds the same in its contract, and all proofs of the kernel hold. The plugin then derives all of it once
more from the loop, and a plan with another place, use, width or kernel changes nothing.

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

from evis_opt import plan_schema  # noqa: E402
from evis_opt.adapters import Loops  # noqa: E402
from evis_opt.types import CostVector, OptCandidate  # noqa: E402
from pare_contract import region as regions  # noqa: E402
from pare_opt_x86 import kernels, proofs, varint_proofs  # noqa: E402
from pare_x86_core import solver  # noqa: E402

ENGINE, KIND = "evis_seq", "varint_decode"  # has to be in `types.PLACES`, `plan_schema.TIE_BREAK` and `KINDS`
HOOK = {"optimizer_early": "OptimizerEarly", "vectorizer_start": "VectorizerStart"}
NOT_PROVED = ["the bounds that the plugin puts in front: it derives them from the tests of the loop, and `bound` is about the forms it takes",
              "that input and output are apart: LLVM's analyses, or else a test when the program runs", "the call, and the values after it: tested with compiled loops"]


# -- what it costs ----------------------------------------------------------------------------------------------------------------

# A turn is one number, counted in instructions. In the kernel `ROUND` of them take an entry of the table, which has four numbers of at most two bytes, or 2.7 on average
# if all lengths from one to four are as frequent. In the loop a number is counted as one of two bytes, with half of the LLVM instructions of the contract, since about so
# many become instructions of the processor, and `UNFORESEEN` stands for the time that is lost when the processor takes a number for shorter or longer than it is.
#
# That was fitted, with `tools/test_evis_seq_varint.py --bench` on an i9-14900K: 16 loops, seven kinds of input with numbers of one to four bytes, all kinds counted alike.
# The kernel needs 0.48 to 0.56 ns for a number, so 24 instructions of this count are a ns, and then the loops need 16 to 29 more than they have instructions. The
# smallest of these is taken. What comes out is 2.3 to 3.2 times as fast; measured are 2.8 to 4.1 on average, and 1.25 for the worst pair of a loop and an input.
ROUND, NUMBERS, UNFORESEEN = 38, 3, 16
ENTRY = 24  # the limits, six registers saved, the constants, the way out
FEWEST = 16  # numbers left
SHORT = {True: 9, False: 3}  # what a short input pays: two limits and two moves of the stack if there is an output, else one


def price(sink, inner, outer):
    """`inner`, `outer`: LLVM instructions for a byte and for the rest of a number"""
    _, at = varint_proofs.assembled(sink)
    return CostVector((outer + 2 * inner) / 2 + UNFORESEEN, ROUND / NUMBERS, ENTRY, 0, FEWEST, at["shuffles"], True, short_exit_uops=SHORT[sink.startswith("decode_")])


def instructions(region):
    """(for a byte, for the rest of a number). One loop with a copy of the code for each length: a byte is one of its loads."""
    n = lambda r: r.metadata.get("instructions", 0)  # noqa: E731
    if region.children:
        inner = n(region.children[0])
        return inner, max(0, n(region) - inner)
    loads = sum(e["kind"] == "load" for e in region.contract["effects"]) or 1
    return n(region) / loads, 4


# -- choosing and proving ---------------------------------------------------------------------------------------------------------

def surveyed(folder):
    """[(hook, module, function, its fingerprint, what `surveyVarint` says about one of its loops)]"""
    out = []
    for f in sorted(Path(folder).glob("*.json")):
        d = json.loads(f.read_text())
        if not kernels.accepts_digest(d["kernels"]):
            raise SystemExit("the survey was made with another plugin")
        out += [(d["hook"], d.get("module", ""), name, d["functions"][name], x) for name, some in d.get("varint", {}).items() for x in some if name in d["functions"]]
    return out


def one_loop(job):
    """The proof about one loop: `varint_proofs.check`, or what an earlier run has kept of it"""
    contracts, name = job
    known = {}
    for c in contracts:
        known[c["metadata"]["region_id"]] = regions.RegionContract(c, regions=known)
    region = known[name]
    key = hashlib.sha256(json.dumps(["varint turn", region.deep(), varint_proofs.prover("turn")]).encode()).hexdigest()
    if facts := solver.recall("pare_opt_x86", key, proofs.OUT / "proofs"):
        return facts, None
    facts, why = varint_proofs.check(region)
    if facts:
        solver.keep("pare_opt_x86", key, proofs.OUT / "proofs", facts)
    return facts, why


def one_kernel(sink):
    try:
        return varint_proofs.ensure(sink), None
    except (SystemExit, solver.Reject) as e:
        return None, str(e)


def make(contracts, survey, workers=None, only=None):
    """(candidates, evidence by proof id, a row for every loop that the plugin has recognized)"""
    known, loops, rows, wanted = collections.defaultdict(list), Loops(contracts), [], []
    for r in regions.load(contracts):
        m = r.metadata
        if r.is_loop:
            known[m["module"], m["hook"], m["function"], m["header_block"]].append(r)
    for hook, module, function, prints, x in surveyed(survey):
        if only is not None and not only(function):
            continue
        row = {"function": function, "hook": hook, "module": module, "why": "", **x}
        rows.append(row)
        if row["why"]:  # the plugin has said no
            continue
        found = known.get((module, hook, function, x["header"]), [])
        if len(found) != 1:
            row["why"] = "no single contract"
        else:
            wanted.append((row, found[0], prints))
    jobs = [([y.contract for y in (r, *r.below())], r.id) for _, r, _ in wanted]
    with concurrent.futures.ProcessPoolExecutor(workers or solver.workers(2)) as pool:
        said = list(pool.map(one_loop, jobs))
    for (row, *_), (facts, why) in zip(wanted, said):
        row["turn"] = facts
        row["why"] = why or next((f"the plugin has {k} {row[k]}, and the contract says {facts[k]}" for k in ("load", "sink", "width") if row[k] != facts[k]), "")
    kernel = {s: one_kernel(s) for s in sorted({row["sink"] for row, *_ in wanted if not row["why"]})}
    candidates, evidence = [], {}
    for row, r, prints in wanted:
        if not row["why"]:
            facts, row["why"] = kernel[row["sink"]][0], kernel[row["sink"]][1] or ""
        if row["why"]:
            continue
        cost = price(row["sink"], *instructions(r))
        more = {**{k: row[k] for k in ("function", "hook", "module", "header", "form", "load", "sink", "width", "turn")}, "kernel": facts, "not_proved_here": NOT_PROVED}
        proof = hashlib.sha256(json.dumps(more, sort_keys=True).encode()).hexdigest()
        evidence[proof] = more
        params = {"loads": [row["load"]], "sink": row["sink"], "width": row["width"], "kernel": facts["kernel"], "min": cost.min_turns}
        candidates.append(OptCandidate(ENGINE, KIND, row["module"], row["function"], HOOK[row["hook"]], prints, row["header"], r.id, r.digest, params, cost, proof, more,
                                       loops.facts(row["function"], row["hook"], row["header"], data_exit=False)))  # a number of five bytes is a rare one, or an error
    candidates.sort(key=lambda c: (c.function, c.hook, c.header_block))
    return candidates, evidence, rows


# -- a plan ------------------------------------------------------------------------------------------------------------------------

def entries(candidates):
    """Lines for `stage2_lowering`, without asking the arbiter"""
    return [{"id": f"seq-varint-{c.proof_id[:16]}-{c.header_block}", "engine": c.plan_engine, "kind": c.plan_kind, "function": c.function, "region": c.region_id, "hook": c.plan_hook, "ir_sha256": c.ir_fingerprint,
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
    print(f"{len(rows)} loops over such numbers, {len(candidates)} planned")
    for r in rows:
        print(f"  {r['function'][-70:]} {r['header']} {r['form']} {r.get('sink', '')} {r.get('width', '')}  {r['why'] or 'planned'}")


if __name__ == "__main__":
    main(sys.argv[1:])
