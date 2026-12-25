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
import multiprocessing  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from evis_cli import driver  # noqa: E402
from evis_opt import _context, arbiter, plan_schema  # noqa: E402


def _engine(name, contracts, survey, workers):
    # driver._apart temporarily replaces module functions. Keep each lane
    # single-threaded and budget both explicit and environment-based pools.
    with _context.environment(EVIS_WORKERS=workers, PARE_WORKERS=workers, PARE_JOBS=workers):
        return driver.attempt(name, lambda: driver._ask(name, contracts, survey, workers, None))


def _kernels(send, done, engines, contracts, survey, workers, reserved):
    try:
        out = []
        for name in engines:
            # Hints may have finished while vec ran. Lend those slots to seq.
            n = workers if done.is_set() else workers - reserved
            out.extend(_engine(name, contracts, survey, n))
        send.send((out, arbiter.pending_log.get(), _context.LATE))
    except BaseException as e:
        e.add_note(traceback.format_exc())
        send.send(e)
    finally:
        send.close()


def candidates(contracts, survey, workers):
    """Overlap independent hints with the ordered vec/seq chain. The latter
    share a refusal log. Hints stay with dev84's timeout observer in this
    process, and their candidates always come last, as in driver.candidates.
    """
    enabled = driver.engines()
    engines = [name for name in driver.ENGINES if enabled & {"all", *driver.MAKES[name]}]
    if (workers < 2 or len(engines) < 2 or engines[-1] != "evis_opt.hints"
            or not _context.files(survey / "hints", "record-*.jsonl")
            or threading.active_count() != 1 or "fork" not in multiprocessing.get_all_start_methods()):
        return driver.candidates(contracts, survey, workers)

    mode = os.environ.get("EVIS_DISCOVERY_MODE") or "compile"
    with tempfile.TemporaryDirectory(prefix="evis-linked-") as d, _context.environment(EVIS_DISCOVERY_MODE=mode):
        contracts, survey = _context.after_link(contracts, survey, d)
        _context.load(contracts)  # share the expensive read-only analysis by copy-on-write
        ctx = multiprocessing.get_context("fork")
        done, reserved = ctx.Event(), max(1, workers // 3)
        # No pool management thread: both engines fork their own workers.
        receive, send = ctx.Pipe(duplex=False)
        with receive, send:
            child = ctx.Process(target=_kernels, args=(send, done, engines[:-1], contracts, survey, workers, reserved))
            child.start()
            send.close()
            try:
                hints = _engine(engines[-1], contracts, survey, reserved)
            finally:
                done.set()
                # Drain before joining even on failure. A large plan can fill the pipe.
                try:
                    reply = receive.recv()
                except EOFError:
                    reply = None
                finally:
                    child.join()
            if child.exitcode or reply is None:
                raise driver.Failed(f"kernel planner exited without a result (exit {child.exitcode})")
            if isinstance(reply, BaseException):
                raise reply
            kernels, log, late = reply
            arbiter.pending_log.set(log)
            _context.LATE.update(late)
            return kernels + hints


def make(contracts, survey, out, workers=1):
    """(the plan as it lies there, the result of the arbiter). Ends with SystemExit if anything is wrong."""
    for name, folder in (("contracts", contracts), ("survey", survey)):
        if not Path(folder).is_dir():
            raise SystemExit(f"{folder}: no folder of {name}")
    try:
        digests = driver.Libevis().digests()  # first of all, since proofs may take long
        result = arbiter.arbitrate(driver.wanted(candidates(Path(contracts), Path(survey), workers)))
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
