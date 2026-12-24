#!/usr/bin/env python3
"""From the formulas that the plugin found in a build to a plan of proved kernels.

    python3 -B tools/pare_opt_pixel/planner.py <survey.jsonl> <plan.json> [--cpu x86-64-v3 | --all]

    survey    one build with PARE_PIXEL_SURVEY. The plugin writes down the formula of every loop that it understands
    refit     narrow lanes for each formula (refit.py)
    kernel    AVX2 code (codegen.py)
    proof     both solvers, or the formula is left out (proofs.py). Kept in target/pare-x86-pixel/proofs by a key over
              the formula and every file that the proof depends on
    profit    each kernel against LLVM's code for the same formula, on this processor (profit.py). A kernel gets the number of
              turns from which it is faster, or is left out. `--all` skips this: every proved kernel, from 16 turns on
    plan      what the second build reads with PARE_PIXEL_PLAN. Each entry has a digest over formula, code and proof

A formula without a floor and without a clamp moves bytes around, or adds a constant. LLVM does that well, so it gets no kernel.
"""
import argparse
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

PLAIN = "nothing is rounded or clamped"
CACHE = ROOT / "target/pare-x86-pixel/proofs"


def plugin():
    r = subprocess.run(["bash", ROOT / "llvm-plugin/build_x86_pixel.sh"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-4000:])
    return r.stdout.strip()


def read(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()] if Path(path).exists() else []


def computes(kernel):
    return any(not isinstance(a, refit.Var) for _, f in kernel.outputs for a, _ in f.terms)


def kernel(text):
    """(code, None) or (None, why there is no kernel)"""
    try:
        k = refit.parse_kernel(text)
        if str(k) != text:
            return None, f"the plugin spells this formula differently: {k}"
        if not computes(k):
            return None, PLAIN
        return codegen.generate(refit.refit(k)), None
    except refit.No as why:
        return None, str(why)


def proved(text, code):
    """The record of the proof, from the cache if there is one"""
    key = proofs.key(text + "\n" + code.text)
    file = CACHE / f"{key}.json"
    if file.exists():
        return json.loads(file.read_text())
    try:
        r = {"key": key, "formula": text, **proofs.prove(code.plan, code)}
    except (refit.No, proofs.solver.Reject) as why:
        r = {"key": key, "formula": text, "proved": False, "why": [str(why)]}
    CACHE.mkdir(parents=True, exist_ok=True)
    new = file.with_suffix(f".{ctypes.CDLL(None).getpid()}")
    new.write_text(json.dumps(r, indent=1))
    new.replace(file)
    return r


def entry(text, asm, proof, least=codegen.TURNS):
    """`least`: with fewer turns than this the loop stays as it is"""
    return {"formula": text, "asm": asm, "proof": proof, "min": least, "digest": hashlib.sha256(f"{text}\n{asm}\n{proof}\n{least}".encode()).hexdigest()}


def make(formulas, path=None, cpu=None):
    """(entries, {formula: why it has no kernel}). Writes the plan if there is a path. With a `cpu`, a value for -Ctarget-cpu,
    only kernels that are faster than what LLVM does there."""
    entries, left = [], {}
    for text in dict.fromkeys(formulas):
        code, why = kernel(text)
        if code:
            r = proved(text, code)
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
        Path(path).write_text(json.dumps({"version": 1, "kernels": entries}, indent=1))
    return entries, left


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("survey")
    a.add_argument("plan")
    a.add_argument("--cpu", default="native", help="the -Ctarget-cpu of the build")
    a.add_argument("--all", action="store_true", help="every proved kernel, also those that are slower than LLVM's code")
    a = a.parse_args(argv)
    rows = read(a.survey)
    entries, left = make([r["formula"] for r in rows if r["formula"]], a.plan, None if a.all else a.cpu)
    print(f"{len(rows)} loops, {sum(bool(r['formula']) for r in rows)} with a formula, {len(entries)} kernels")
    for text, why in left.items():
        print(f"  {why}: {text}")


if __name__ == "__main__":
    main(sys.argv[1:])
