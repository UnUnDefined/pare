#!/usr/bin/env python3
"""Engine A does what it did before Wave H1 took the formulas of its files together in `evis_vec_ir.h`: the same surveys, turns, blocks and lowered functions, to the letter.

    /home/micah/work/pare-ood/pare_slot.py --slots 2 -- python3 -B tools/test_evis_h1_ir_parity.py [Class ...]

    Surveys   every file that the survey writes: loops, refusals, the text and hash of each turn, the IR of its blocks and conditions
    Lowered   whole modules after `evis-lower`, for every loop that has a turn, in all four modes and with 0 (a copy), 4, 8, 16 and 32 lanes

Compared with the library built from BEFORE, the commit that H1 started from, in target/wh-h1/base. Nothing is checked in as an expected result. The loops are those of the suites
of Engine A. DELTAS says what is meant to be different. Whatever stands there has to happen at least once, and nothing else may.

Nothing here is proved: entries say "none, this is a test of the plugin".
"""
import collections
import concurrent.futures
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import test_evis_summary_engine_wiring as calls  # noqa: E402
import test_evis_vec_bitops as bitops  # noqa: E402
import test_evis_vec_coldexit as coldexit  # noqa: E402
import test_evis_vec_dynout as dynout  # noqa: E402
import test_evis_vec_plugin as T  # noqa: E402  how `opt` runs, and the loops of vec_lanes and vec_copy
import test_evis_vec_reduce as reduce  # noqa: E402
import test_evis_vec_strided as strided  # noqa: E402
from evis_opt import plan_schema  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_opt_x86_ext import kernels, machine  # noqa: E402

BEFORE = "8961251"  # wave-g-complete
BASE = ROOT / "target/wh-h1"
once = functools.lru_cache(None)
MODES = {"vec": "lanes", "reduce": "reduce", "vec/coldexit": "coldexit", "vec/dynout": "dynout"}  # folder of the survey -> mode
WIDTHS = (0, 4, 8, 16, 32)
DELTAS = {}


# -- the two libraries ----------------------------------------------------------------------------------------------------------

@once
def before():
    """libevis.so as it was. The sources come out of git, so that nobody has to keep them."""
    source = BASE / f"base-src-{BEFORE}"
    if not source.exists():
        some = BASE / f"base-src.{os.getpid()}"
        some.mkdir(parents=True)
        tar = subprocess.run(["git", "archive", BEFORE, "llvm-plugin"], cwd=ROOT, capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", some], input=tar, check=True)
        some.rename(source)
    r = T.run(["bash", source / "llvm-plugin/build_evis.sh", BASE / "base"], {"EVIS_BUILD_JOBS": os.environ.get("EVIS_WORKERS", "1")}, ok=False)
    if r.returncode:
        raise AssertionError(r.stderr[-4000:])
    return Path(r.stdout.split()[-1])


PLUGINS = {"before": before, "now": evis}


# -- the loops --------------------------------------------------------------------------------------------------------------------

@once
def modules():
    """name -> (module, its passes with a survey, its passes with a plan, the hook)"""
    out = {}
    texts = {
        "reduce": reduce.module(*[f(op, w) for f in (reduce.plain, reduce.chosen, reduce.mixed) for op in reduce.OPS for w in reduce.WIDTHS], *reduce.shapes().values(), *[x for x, _ in reduce.refused().values()]),
        "coldexit": coldexit.module(*coldexit.ALL.values(), coldexit.SEVERAL),
        "dynout": dynout.module(*{**dynout.every_cursor(), **dynout.copies()}.values()),
        "witnesses": dynout.module(*map(dynout.begun_twice, dynout.witnesses().values()), dynout.ALLOC, dynout.MEMCPY),
    }
    for name, text in texts.items():
        path = T.WORK / f"{name}.in.ll"
        path.write_text(text)
        out[name] = (path, "evis-survey", "evis-lower,verify", T.EARLY)
    sources = {"plugin": T.loops().read_text(), "sums": T.SUMS, **{f"strided_{k}": v for k, v in strided.SOURCES.items()}, "bitops": bitops.source(), "calls": calls.RUST, "calls_refused": calls.REFUSED}
    for name, text in sources.items():
        path = T.WORK / f"parity_{name}.rs"
        path.write_text(text)
        for how, module in T.pipelines(path).items() if name == "plugin" else (("default", T.bitcode(path)),):
            out[f"{name}.{how}"] = (module, T.PASSES[how], f"{T.PASSES[how]},verify", T.HOOK[how])
    return out


def folder(*names):
    d = T.WORK / "-".join(x.replace("/", "_") for x in names)
    d.mkdir(parents=True)
    return d


@once
def surveyed(which, name):
    """{file: text} of a survey"""
    d, (module, passes, _, _) = folder("survey", which, name), modules()[name]
    T.llvm("opt", f"-load-pass-plugin={PLUGINS[which]()}", f"-passes={passes}", "-disable-output", module, env={"EVIS_SURVEY": d, "EVIS_SURVEY_ENGINES": "vec"})
    return {str(f.relative_to(d)): f.read_text() for f in sorted(d.rglob("*")) if f.is_file()}


def turns(which, name):
    """[(mode, loop, hash of its function, key of the sources)] of all loops that have a turn"""
    out = []
    for file, text in surveyed(which, name).items():
        if file.endswith(".json"):
            m = json.loads(text)
            out += [(MODES[str(Path(file).parent)], x, m["functions"][x["function"]], m["kernels"]) for x in m["loops"] if "turn" in x]
    return out


def params(mode, lanes, x):
    """What the planner of this mode would write into the entry of the loop x"""
    if mode == "reduce":
        return {"width": lanes, "reductions": [{"op": r["op"], "width": r["width"]} for r in x["reductions"]]}
    if mode == "dynout":
        return {"width": lanes, "dynout": {"mode": x["mode"], **({"slack": True} if x["fresh"] else {}), **({"longest": 64} if x["mode"] == "blocks" else {})}}
    return {"cold": 1, "again": int(lanes == 16)} if mode == "coldexit" else {}


def planned(which, name, mode, lanes):
    """The entries for all these loops, or None if there are none"""
    found, hook = [x for x in turns(which, name) if x[0] == mode], modules()[name][3]
    if not found or lanes == 0 and mode not in ("lanes", "dynout"):
        return None
    lines = [T.entry(x["function"], ir, x["header"], "vec_lanes" if lanes or mode != "lanes" else "vec_copy", hook, lanes=lanes, turn_sha256=x["turn"], min=lanes or 16, **params(mode, lanes, x)) for _, x, ir, _ in found]
    return plan_schema.build_plan({"stage2_lowering": lines}, found[0][-1], "0" * 64)


@once
def lowered(which, name, mode, lanes):
    """(the module after `opt` with this plan, what the library says about each entry)"""
    plan = planned(which, name, mode, lanes)
    if not plan:
        return None
    d, (module, _, passes, _) = folder("lower", which, name, mode, str(lanes)), modules()[name]
    plan_schema.write_plan(d / "plan.json", plan)
    T.llvm("opt", f"-load-pass-plugin={PLUGINS[which]()}", f"-passes={passes}", "-S", module, "-o", d / "out.ll", env={"EVIS_PLAN": d / "plan.json", "EVIS_LOG": d / "log"})
    return (d / "out.ll").read_text(), T.log(d / "log")


CASES = [(name, mode, lanes) for name in ("reduce", "coldexit", "dynout", "witnesses", "plugin.default", "plugin.lto", "sums.default", *(f"strided_{k}.default" for k in strided.SOURCES), "bitops.default", "calls.default")
         for mode in MODES.values() for lanes in WIDTHS]


# -- what must be the same --------------------------------------------------------------------------------------------------------

def module_text(ir):
    """Without the name of the file that it came from. Everything else is compared, also every number in it."""
    return re.sub(r"^; ModuleID = .*$|^source_filename = .*$", "", ir, flags=re.M)


def survey_text(files):
    """The same without the key of the sources, which is that of another library, and with one line for each thing in it, so that a difference can be read"""
    out = {}
    for file, text in files.items():
        if file.endswith(".json"):
            m = json.loads(text)
            del m["kernels"]
            m["module"] = Path(m["module"]).name
            text = json.dumps(m, indent=0)
        out[file] = module_text(text)
    return out


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a.splitlines(), b.splitlines())):
        if x != y:
            return f"line {i + 1}:\n  before: {x[:600]}\n  now:    {y[:600]}"
    return f"{len(a.splitlines())} lines before, {len(b.splitlines())} now"


class Parity(unittest.TestCase):
    def same(self, before, now, what):
        if before != now:
            self.fail(f"{what}: {first_difference(before, now)}")


def fill(f, jobs):
    """Call the cached f for each of the jobs, several at a time. No job may stand there twice, and what f calls has to be in its cache already"""
    with concurrent.futures.ThreadPoolExecutor(T.JOBS) as pool:
        list(pool.map(lambda x: f(*x), jobs))


class Surveys(Parity):
    def test_every_file(self):
        found = {}
        for name in modules():
            was, now = survey_text(surveyed("before", name)), survey_text(surveyed("now", name))
            with self.subTest(name):
                self.assertEqual(list(was), list(now))
                for file in was:
                    self.same(was[file], now[file], f"{name}: {file}")
            for mode, x, *_ in turns("now", name):
                found.setdefault(mode, set()).add(x["turn"])
        counts = {mode: len(x) for mode, x in found.items()}
        print(f"\n  turns that are the same: {counts}", file=sys.stderr)
        self.assertEqual(set(counts), set(MODES.values()))
        self.assertGreater(min(counts.values()), 15, counts)


class Lowered(Parity):
    def test_every_loop(self):
        fill(lowered, [(which, *case) for case in CASES for which in PLUGINS])
        done, refused = {}, collections.Counter()
        for case in CASES:
            was, now = lowered("before", *case), lowered("now", *case)
            with self.subTest(case):
                self.assertEqual(was is None, now is None)
                if not was:
                    continue
                self.assertEqual(was[1], now[1], case)
                self.same(module_text(was[0]), module_text(now[0]), str(case))
                refused.update((case[1], x[2]) for rows in now[1].values() for x in rows if x[1] != "lowered")
                done[case[1]] = done.get(case[1], 0) + sum(x[1] == "lowered" for rows in now[1].values() for x in rows)
        print(f"\n  loops that are lowered in the same way: {done}, and refused: {dict(refused)}", file=sys.stderr)
        self.assertEqual(set(done), set(MODES.values()))
        self.assertGreater(min(done.values()), 30, done)


def setUpModule():
    machine.quiet()
    T.WORK = BASE / f"parity-{os.getpid()}"
    T.WORK.mkdir(parents=True)
    T.ext.WORK = T.WORK / "ext"
    T.ext.WORK.mkdir()
    assert kernels.LLVM.exists()
    for plugin in PLUGINS.values():
        plugin()
    fill(surveyed, [(which, name) for name in modules() for which in PLUGINS])


def tearDownModule():
    if not os.environ.get("KEEP"):
        shutil.rmtree(T.WORK, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
