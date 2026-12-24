#!/usr/bin/env python3
"""Both planners over one survey, and one plan.

    python3 -B tools/pare_opt_parsers/plan.py <contracts> <survey> -o plan.json [--only text]

A loop that both of them can do goes to the blocks of `prefix_xor`: they do not stop at every byte that has a meaning.
"""
import argparse
import ctypes
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from pare_opt_parsers import kernels, prefix_xor, state_skip  # noqa: E402


def make(contracts, survey, workers=1, only=None):
    """(entries, evidence by proof id, refusals of each planner)"""
    prints = {n: v[0][0] for n, v in state_skip.candidates(survey).items() if len({p for p, _ in v}) == 1}
    bits, evidence, refused = prefix_xor.make(contracts, prints, workers, only)
    runs, more, also = state_skip.make(contracts, survey, workers, only)
    taken = {(e["function"], e["header"]) for e in bits}
    entries = bits + [e for e in runs if (e["function"], e["header"]) not in taken]
    return entries, {**evidence, **more}, {"bits": refused, "runs": also}


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("contracts")
    a.add_argument("survey")
    a.add_argument("-o", required=True)
    a.add_argument("--only", help="functions whose name has this in it")
    a = a.parse_args(argv)
    entries, evidence, refused = make(a.contracts, a.survey, only=(lambda c: a.only in (c["metadata"].get("demangled") or c["metadata"]["function"])) if a.only else None)
    kernels.write_plan(a.o, entries)
    Path(a.o).with_suffix(".proofs.json").write_text(json.dumps(evidence, indent=1))
    for e in entries:
        x = evidence[e["proof"]]
        print(f'{e["kind"]:4} {(x["demangled"] or e["function"])[:90]} {e["region"]}: {x["claim"]}, {x["goals"]} goals')
    for kind, r in refused.items():
        for why, n in r.most_common(12):
            print(f"{n:5} {kind}: {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
