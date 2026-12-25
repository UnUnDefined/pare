#!/usr/bin/env python3
"""One plan for libevis.so out of what it wrote in a first compilation.

    python3 -B tools/evis_opt/plan.py CONTRACTS SURVEY evis_plan.json [--workers N] [--plugin libevis.so]

CONTRACTS is the folder of EVIS_CONTRACT_OUT, SURVEY that of EVIS_SURVEY. The three engines prove candidates, the arbiter picks, and next to the
plan goes evis_plan.proofs.json with the evidence and every decision. If there is nothing to do, the plan is valid and empty.

EVIS_ENGINES leaves engines out, as for `evis build`. --plugin, or EVIS_PLUGIN, names the libevis.so that the plan is for: its kernel digests are
in the evis_digests.cpp below its folder. Whatever is wrong ends this with an error and without a plan: another plugin, a kernel that is not proved, a
plan that the plugin would refuse. So does a mistake in one of the planners, whatever EVIS_STRICT says: its name and the traceback are on stderr. A plan without
what one planner would have found looks like any other, and nobody who measures it would know. (`evis build` can do with less, see evis_cli/driver.py.)
"""
import os
import sys

if __name__ == "__main__":  # Python looks into the folder of the program first, and there types.py hides the module of that name
    sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse  # noqa: E402
import collections  # noqa: E402
import ctypes  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from evis_cli import driver  # noqa: E402
from evis_opt import _context, arbiter, plan_schema  # noqa: E402


def make(contracts, survey, out, workers=1):
    """(the plan as it lies there, the result of the arbiter). Ends with SystemExit if anything is wrong."""
    for name, folder in (("contracts", contracts), ("survey", survey)):
        if not Path(folder).is_dir():
            raise SystemExit(f"{folder}: no folder of {name}")
    try:
        digests = driver.Libevis().digests()  # first of all, since proofs may take long
        result = arbiter.arbitrate(driver.wanted(driver.candidates(Path(contracts), Path(survey), workers)))
        arbiter.write(out, result, *digests, plan_schema.read_key())  # writes nothing that is not valid
        plan = plan_schema.parse_plan(Path(out).read_bytes())
    except (driver.Unavailable, driver.Failed, plan_schema.PlanError) as e:
        raise SystemExit(str(e)) from e
    ok, problems = plan_schema.verify_plan(plan)
    if not ok:
        raise SystemExit(f"{out} is not what was written: " + "; ".join(problems)[:3000])
    return plan, result


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE: a crash must not write a core file, that blocks WSL
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("contracts", type=Path), a.add_argument("survey", type=Path), a.add_argument("plan", type=Path)
    a.add_argument("--workers", type=int, default=int(os.environ.get("EVIS_WORKERS") or 1))
    a.add_argument("--plugin", type=Path, help="the libevis.so that the plan is for")
    a = a.parse_args(argv)
    with _context.environment(**({"EVIS_PLUGIN": a.plugin.resolve()} if a.plugin else {})):
        try:
            plan, result = make(a.contracts, a.survey, a.plan, max(1, a.workers))
        except Exception as e:  # not SystemExit, which says it all in one sentence
            driver.shout(driver.planner_error(getattr(e, "planner", "the plan as a whole"), e), "There is no plan.")
            raise
    kinds = collections.Counter(e.get("kind", section) for section, _, e in plan_schema.entries_of(plan))
    print(f"{kinds.total()} entries from {len(result.decisions)} candidates: {', '.join(f'{n} {k}' for k, n in sorted(kinds.items())) or 'nothing to do'}")
    for d in result.decisions:
        print(f"  {d.verdict:22} {d.candidate.label}: {d.reason}"[:300])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
