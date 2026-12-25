#!/usr/bin/env python3
"""From the formulas that the plugin found in a build to a plan of proved kernels.

    python3 -B tools/pare_opt_pixel/planner.py <survey.jsonl> <plan.json> [--cpu x86-64-v3 | --all]

    survey    one build with PARE_PIXEL_SURVEY. The plugin writes down the formula of every loop that it understands
    refit     narrow lanes for each formula (refit.py)
    kernel    AVX2 code (codegen.py)
    proof     both solvers, or the formula is left out (proofs.py). Kept in target/pare-x86-pixel/proofs by a key over
              the formula, every file that the proof depends on, and the versions of the solvers. As many formulas at a time as
              EVIS_WORKERS or PARE_WORKERS says
    profit    each kernel against LLVM's code for the same formula, on this processor (profit.py). A kernel gets the number of
              turns from which it is faster, or is left out. `--all` skips this: every proved kernel, from 16 turns on
    plan      what the second build reads with PARE_PIXEL_PLAN. Each entry has a digest over formula, code and proof

A formula without a floor and without a clamp moves bytes around, or adds a constant. LLVM does that well, so it gets no kernel.
"""
import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from pare_opt_pixel import codegen, proofs, refit  # noqa: E402
from pare_x86_core import cache, solver  # noqa: E402

PLAIN = "nothing is rounded or clamped"
CACHE = ROOT / "target/pare-x86-pixel/proofs"


def plugin():
    r = subprocess.run(["bash", ROOT / "llvm-plugin/build_x86_pixel.sh"], capture_output=True, text=True)
    if r.returncode or not Path(r.stdout.strip()).is_file():
        raise SystemExit(f"build_x86_pixel.sh made no plugin\n{r.stdout[-400:]}\n{r.stderr[-4000:]}")
    return r.stdout.strip()


def read(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()] if Path(path).exists() else []


def computes(kernel):
    return any(not isinstance(a, refit.Var) for _, f in kernel.outputs for a, _ in f.terms)


def kernel(text):
    """(code, None) or (None, why there is no kernel)"""
    try:
        k = refit.parse_kernel(text)
        if not computes(k):
            return None, PLAIN
        return codegen.generate(refit.refit(k)), None
    except refit.No as why:
        return None, str(why)


def key(text, code):
    return hashlib.sha256(f"{proofs.key(text + chr(10) + code.text)}\n{solver.solver_versions()}".encode()).hexdigest()


def prove(text):
    """The record of a new proof. Runs in a process of its own if there are several."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    code, _ = kernel(text)
    try:
        return {"key": key(text, code), "formula": text, **proofs.prove(code.plan, code)}
    except (refit.No, solver.Reject) as why:
        return {"key": key(text, code), "formula": text, "proved": False, "why": [str(why)]}


def proved(codes, workers=None):
    """{formula: the record of its proof} for {formula: its kernel}. What was proved before is not proved again."""
    out = {t: solver.recall("pare_opt_pixel", key(t, c), CACHE) for t, c in codes.items()}
    new = [t for t, r in out.items() if r is None]
    workers = min(workers or solver.workers(1), len(new))
    if workers < 2:
        rows = map(prove, new)
    else:
        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(prove, new))
    for r in rows:
        out[r["formula"]] = r
        if r["proved"]:  # a proof that failed may have run out of time, and is tried again
            solver.keep("pare_opt_pixel", r["key"], CACHE, r)
    return out


def entry(text, asm, proof, least=codegen.TURNS):
    """`least`: with fewer turns than this the loop stays as it is"""
    return {"formula": text, "asm": asm, "proof": proof, "min": least, "digest": hashlib.sha256(f"{text}\n{asm}\n{proof}\n{least}".encode()).hexdigest()}


def make(formulas, path=None, cpu=None):
    """(entries, {formula: why it has no kernel}). Writes the plan if there is a path. With a `cpu`, a value for -Ctarget-cpu,
    only kernels that are faster than what LLVM does there."""
    entries, left = [], {}
    made = {text: kernel(text) for text in dict.fromkeys(formulas)}
    records = proved({text: code for text, (code, _) in made.items() if code})
    for text, (code, why) in made.items():
        if code:
            r = records[text]
            if r["proved"]:
                entries.append(entry(text, code.text, r["key"]))
                continue
            why = f"NOT PROVED: {r['why']}"
        left[text] = why
    if cpu and entries:
        from pare_opt_pixel import profit
        got = profit.least(entries, cpu)
        left.update({e["formula"]: got[e["formula"]]["why"] for e in entries if not got[e["formula"]]["least"]})
        entries = [entry(e["formula"], e["asm"], e["proof"], got[e["formula"]]["least"]) for e in entries if got[e["formula"]]["least"]]
    if path:
        cache.publish(Path(path), json.dumps({"version": 1, "kernels": entries}, indent=1).encode())
    return entries, left


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("survey")
    a.add_argument("plan")
    a.add_argument("--cpu", default="native", help="the -Ctarget-cpu of the build")
    a.add_argument("--all", action="store_true", help="every proved kernel, also those that are slower than LLVM's code")
    a = a.parse_args(argv)
    if not Path(a.survey).exists():  # a build without a single loop writes none
        print(f"there is no {a.survey}, so there are no loops", file=sys.stderr)
    rows = read(a.survey)
    entries, left = make([r["formula"] for r in rows if r["formula"]], a.plan, None if a.all else a.cpu)
    print(f"{len(rows)} loops, {sum(bool(r['formula']) for r in rows)} with a formula, {len(entries)} kernels")
    for text, why in left.items():
        print(f"  {why}: {text}")


if __name__ == "__main__":
    main(sys.argv[1:])
