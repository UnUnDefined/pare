#!/usr/bin/env python3
"""Planner for seq_bitclosed (llvm-plugin/evis/evis_seq_bitclosed.cpp): Layer-1 contracts + survey -> evis.plan.v1 entries.

    python3 -B tools/pare_opt_x86/bitclosed_planner.py <contracts> <survey> <plan> [--workers N] [--only name]

Reads `<survey>/bitclosed.jsonl` (emitted by `surveyBitclosed`). Nothing from the survey is trusted:
every candidate loop MUST pass:
  1. CPU feature check (`+bmi2/+bmi` for select, `+lzcnt` for leading unary, `+bmi` for trailing unary, `+popcnt` if needed)
  2. Layer-1 `RegionContract` turn proof (`bitclosed_proofs.check`, including mandatory WD-01 `noundef_gate`)
  3. Dual-solver (`Bitwuzla` + `Z3` `unsat`) machine-code ELF kernel proof + algebraic lemmas + CPU + adversarial mutants
     (`bitclosed_proofs.ensure`)

Every refused candidate is recorded in `arbiter.pending_log.refusals` with `family="bitclosed"` and a structured stage
(`survey_rejected`, `feature_rejected`, `missing_contract`, `proof_rejected`, `kernel_rejected`) — zero silent drops.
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
from pare_opt_x86 import bitclosed_proofs, kernels, proofs  # noqa: E402
from pare_x86_core import solver  # noqa: E402

ENGINE, KIND = "evis_seq", "bitclosed"
PLACES.setdefault((ENGINE, KIND), ("stage2_lowering", "seq", f"seq_{KIND}"))
# Pre-merge runtime registration until the Coordinator glue commit adds "seq_bitclosed" to plan_schema.UNNAMED / types.PLACES.
plan_schema.UNNAMED.add(f"seq_{KIND}")
plan_schema.KINDS["seq"].add(f"seq_{KIND}")
HOOK = {"optimizer_early": "OptimizerEarly", "vectorizer_start": "VectorizerStart"}
NOT_PROVED = [
    "that LLVM lowers the same inline closed-form IR next to surrounding function code identically to the standalone kernel: tested on compiled C and Rust benchmarks",
    "loop-exit LCSSA wiring outside the loop body: verified by llvm::verifyFunction and exhaustive compiled edge-case execution",
]

# Truthful O(1) closed-form uop cost model (x86-64-v3 / Raptor Lake):
#   select_blsr_mask:  shlx + pdep + cmp + cmov (~5 uops total, 1-shot replacing 1..64 scalar BLSR iterations)
#   select_bitscan:    shlx + pdep + cmp + cmov + tzcnt + test (~7 uops total, 1-shot replacing 1..64 bit-scan iterations)
#   unary_{l1..t0}:    not + lzcnt/tzcnt + umin + shlx/shrx + cmp + cmov (~7 uops total)
#   unary_idx_{l1..}:  bounds + shlx/shrx + not + lzcnt/tzcnt + umin + branch (~10 uops total, short-exit ~5 uops)
KERNEL_UOPS = {
    "select_blsr_mask": 5,
    "select_bitscan": 7,
    "unary_l1": 7,
    "unary_l0": 8,
    "unary_t1": 7,
    "unary_t0": 8,
    "unary_idx_l1": 10,
    "unary_idx_l0": 10,
    "unary_idx_t1": 10,
    "unary_idx_t0": 10,
}
GUARD_UOPS = 4
UNFORESEEN_BRANCH_UOPS = 5  # branch-mispredict + loop-backedge overhead on data-dependent scalar bit loop
BYTES_PER_UOP = 4


def price(row):
    form = row["form"]
    entry = KERNEL_UOPS[form] + int(row.get("stores", 0))
    # Amortized per-turn cost over typical trip count (width / 2 for 32/64 select, or min(cap, 8) for capped unary)
    typical_turns = max(4, min(int(row.get("cap", 0)) or int(row.get("bound", 0)) or int(row["width"]) // 2, 16))
    per_turn = entry / typical_turns
    scalar_turn = max(3.0, float(row.get("size", 8)) / 2.0) + UNFORESEEN_BRANCH_UOPS
    return CostVector(
        scalar_turn,
        per_turn,
        entry,
        0,
        1,
        BYTES_PER_UOP * entry,
        False,
        short_exit_uops=GUARD_UOPS,
    )


def surveyed(folder, default_hook="optimizer_early"):
    """Returns [(hook, module, function, ir_fp, row_dict)] from `<folder>/bitclosed.jsonl`."""
    folder = Path(folder)
    at = {}
    seq_dir = folder / "seq"
    if seq_dir.is_dir():
        for f in sorted(seq_dir.glob("*.json")):
            d = json.loads(f.read_text())
            if not kernels.accepts_digest(d["kernels"]):
                raise SystemExit("the survey was made with another plugin")
            for name, ir in d["functions"].items():
                at.setdefault((d.get("module", ""), name, ir), set()).add(d["hook"])
    jsonl = folder / "bitclosed.jsonl"
    if not jsonl.is_file():
        return []
    seen, out = set(), []
    for line in jsonl.read_text().splitlines():
        if not line.strip() or line in seen:
            continue
        seen.add(line)
        row = json.loads(line)
        hooks = sorted(at.get((row["module"], row["function"], row["ir"]), ()))
        if not hooks and default_hook:
            hooks = [row.get("hook") or default_hook]
        for hook in hooks:
            out.append((hook, row["module"], row["function"], row["ir"], row))
    return out


def one_loop(job):
    """Proves Layer-1 contract equivalence for one candidate loop (with proof caching)."""
    contracts, name, row = job
    known = {}
    for c in contracts:
        known[c["metadata"]["region_id"]] = regions.RegionContract(c, regions=known)
    region = known[name]
    asked = {k: row.get(k) for k in ("form", "width", "has_bound", "bound", "consumes_term", "zero_guard", "stores", "refill_limit", "cap")}
    key = hashlib.sha256(json.dumps(["bitclosed turn", region.deep(), asked, bitclosed_proofs.prover("turn")], sort_keys=True).encode()).hexdigest()
    if facts := solver.recall("pare_opt_x86", key, proofs.OUT / "proofs"):
        return facts, None
    facts, why = bitclosed_proofs.check(region, asked)
    if facts:
        solver.keep("pare_opt_x86", key, proofs.OUT / "proofs", facts)
    return facts, why


def one_kernel(form, width, plugin_so=None, include_model=False):
    try:
        return bitclosed_proofs.ensure(form, width, plugin_so=plugin_so, include_model=include_model), None
    except (SystemExit, solver.Reject, RuntimeError) as e:
        return None, str(e)


def differs(row, facts, plugin_so=None):
    expected_digest = bitclosed_proofs.digest(row["form"], int(row["width"]), plugin_so=plugin_so)
    if row.get("kernel") != expected_digest:
        return "the survey was made with another bitclosed kernel digest"
    for k in ("form", "width", "stores"):
        if k in facts and row.get(k) != facts[k]:
            return f"survey {k}={row.get(k)!r} disagrees with proved contract {k}={facts[k]!r}"
    return ""


def _refusal_stage(why, origin, row):
    low = (why or "").lower()
    if "target lacks" in low or "not compiled for x86-64" in low or not row.get("features_ok", True):
        return "feature_rejected"
    if origin == "survey":
        return "survey_rejected"
    if "no single contract" in low:
        return "missing_contract"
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


def make(contracts, survey, workers=None, only=None, plugin_so=None, default_hook="optimizer_early", include_model=False):
    """Returns `(candidates, evidence_by_proof_id, all_surveyed_rows)`. Records all refusals in `arbiter.pending_log`."""
    found_rows = [x for x in surveyed(survey, default_hook=default_hook) if only is None or only(x[2])]
    if not found_rows:
        return [], {}, []
    known = collections.defaultdict(list)
    loops = Loops(contracts)
    rows, wanted, refusals = [], [], []

    def refuse(row, origin):
        refusals.append(dict(
            family="bitclosed",
            hook=row["hook"],
            module=row.get("module", ""),
            function=row["function"],
            header=row["header"],
            source=row.get("form", ""),
            width=row.get("width"),
            stage=_refusal_stage(row["why"], origin, row),
            reason=row["why"],
            origin=origin,
        ))

    for r in regions.load(contracts):
        m = r.metadata
        if r.is_loop:
            known[m["module"], m["hook"], m["function"], m["header_block"]].append(r)

    for hook, module, function, prints, x in found_rows:
        row = {**x, "hook": hook, "why": x.get("why", "")}
        rows.append(row)
        if row["why"]:
            refuse(row, "survey")
            continue
        found = known.get((module, hook, function, x["header"]), [])
        if not found:
            # Fallback match without module name when standalone `opt` runs use different temp paths
            found = [r for (mod, hk, fn, hb), rs in known.items() if hk == hook and fn == function and hb == x["header"] for r in rs]
        if len(found) != 1:
            row["why"] = "no single contract"
            refuse(row, "planner")
        else:
            wanted.append((row, found[0], prints))

    jobs = [([y.contract for y in (r, *r.below())], r.id, row) for row, r, _ in wanted]
    if len(jobs) > 1 and (workers is None or workers > 1):
        with concurrent.futures.ProcessPoolExecutor(workers or solver.workers(2)) as pool:
            said = list(pool.map(one_loop, jobs))
    else:
        said = list(map(one_loop, jobs))

    for (row, *_), (facts, why) in zip(wanted, said):
        row["turn"] = facts
        row["why"] = why or differs(row, facts, plugin_so=plugin_so)

    needed_kernels = sorted({(row["form"], int(row["width"])) for row, *_ in wanted if not row["why"]})
    proved_kernels = {fw: one_kernel(fw[0], fw[1], plugin_so=plugin_so, include_model=include_model) for fw in needed_kernels}

    candidates, evidence = [], {}
    for row, r, prints in wanted:
        if not row["why"]:
            kfacts, kwhy = proved_kernels[(row["form"], int(row["width"]))]
            row["why"] = kwhy or ""
        else:
            kfacts = None
        if row["why"]:
            refuse(row, "planner")
            continue
        around = loops.facts(row["function"], row["hook"], row["header"], data_exit=False)
        cost = price(row)
        more = {
            **{k: row[k] for k in ("function", "hook", "module", "header", "form", "width", "has_bound", "bound", "stores", "refill_limit", "cap", "turn")},
            "kernel": kfacts,
            "not_proved_here": NOT_PROVED,
        }
        proof = hashlib.sha256(json.dumps(more, sort_keys=True).encode()).hexdigest()
        evidence[proof] = more
        params = {
            "form": row["form"],
            "width": int(row["width"]),
            "kernel": kfacts["kernel"],
        }
        candidates.append(OptCandidate(
            ENGINE, KIND, row["module"], row["function"], HOOK[row["hook"]], prints,
            row["header"], r.id, r.digest, params, cost, proof, more, around,
        ))
    _record_refusals(refusals)
    candidates.sort(key=lambda c: (c.function, c.hook, c.header_block))
    return candidates, evidence, rows


def entries(candidates):
    """Generates `stage2_lowering` entries for `evis.plan.v1`."""
    return [
        {
            "id": f"seq-bitclosed-{c.proof_id[:16]}-{c.header_block}",
            "engine": c.plan_engine,
            "kind": c.plan_kind,
            "function": c.function,
            "region": c.region_id,
            "hook": c.plan_hook,
            "ir_sha256": c.ir_fingerprint,
            "header": c.header_block,
            "priority": 0,
            "params": c.params,
            "proof": c.proof_id,
        }
        for c in candidates
    ]


def write_plan(path, candidates, seq_kernels, vec_source="0" * 64):
    plan = plan_schema.build_plan({"stage2_lowering": entries(candidates)}, vec_source, seq_kernels)
    plan_schema.write_plan(path, plan)
    return plan


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("contracts")
    ap.add_argument("survey")
    ap.add_argument("plan")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--plugin", default=None)
    args = ap.parse_args(argv)
    candidates, evidence, rows = make(
        args.contracts, args.survey, workers=args.workers,
        only=(lambda name: args.only in name) if args.only else None,
        plugin_so=args.plugin,
    )
    write_plan(args.plan, candidates, kernels.evis_digest())
    solver.cache.publish(Path(args.plan).with_suffix(".proofs.json"), json.dumps({"entries": evidence, "loops": rows}, indent=1).encode())
    print(f"{len(rows)} bitclosed candidate loops surveyed, {len(candidates)} planned")
    for r in rows:
        print(f"  {r['function'][-65:]} H{r['header']} {r['hook']} {r.get('form','')} w{r.get('width','')}  {r['why'] or 'planned'}")


if __name__ == "__main__":
    main(sys.argv[1:])
