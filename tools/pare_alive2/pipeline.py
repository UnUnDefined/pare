"""Hand-written LLVM IR through the real thing: the matching `opt`, the built plugin, and then whoever wants to judge the contract.

    python3 -B tools/pare_alive2/pipeline.py [--plugin FILE] [--mode default|full] [name ...]

prints for each case of cases.py what the gate and the second translator say. Nothing here decides anything.
"""
import argparse
import copy
import ctypes
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

DEV = Path.home() / ".cache/pare-llvm-23.1-headers/rust-dev"
# What the benchmark asks for, and what the older tests ask for. A hole has to be closed in both.
MODES = {"full": {k: "1" for k in ("FUNCTION", "CALLS", "UNDEF", "FLOAT", "BLOCKS")}, "default": {"FUNCTION": "1"}}


def quiet():
    """No core files: they go through a pipe that can hang."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)


def plugin():
    """The plugin that writes contracts. The one of its own as long as its script is there, else libevis.so: that has the same pass and the same variables."""
    script = next((x for x in (ROOT / "llvm-plugin/build.sh", ROOT / "llvm-plugin/build_evis.sh") if x.is_file()), None)
    if script is None:
        raise SystemExit("llvm-plugin has neither build.sh nor build_evis.sh")
    r = subprocess.run(["bash", script], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{script.name}: the plugin does not build\n{r.stderr[-3000:]}")
    return Path(r.stdout.strip())


def tool(name, *args, text=None, ok=True):
    r = subprocess.run([DEV / "bin" / name, *map(str, args)], input=text, capture_output=True, text=True, env={**os.environ, "LD_LIBRARY_PATH": str(DEV / "lib")}, timeout=120)
    if ok and r.returncode:
        raise RuntimeError(f"{name}: {r.stderr[-2000:]}")
    return r


def extract(ir, so, mode="full", passes="pare-contract"):
    """Every contract the plugin writes about this IR, as it is on disk."""
    with tempfile.TemporaryDirectory(prefix="pare-wd-") as d:
        Path(d, "in.ll").write_text(ir)
        env = {**{k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_"))}, "LD_LIBRARY_PATH": str(DEV / "lib"), "PARE_CONTRACT_OUT": d,
               **{f"PARE_CONTRACT_{k}": v for k, v in MODES[mode].items()}}
        r = subprocess.run([DEV / "bin/opt", f"-load-pass-plugin={so}", f"-passes={passes}", "-disable-output", Path(d, "in.ll")], capture_output=True, text=True, env=env, timeout=120)
        if r.returncode:
            raise RuntimeError(r.stderr[-2000:])
        return [c for f in sorted(Path(d).glob("*.jsonl")) for c in map(json.loads, f.read_text().splitlines()) if "kind" in c]


def panics(contract):
    """The numbers of the exits that end in a panic."""
    return [i for i, x in enumerate(contract.get("exits", ())) if x["target_kind"] == "noreturn_panic"]


def judged(contracts):
    """[(contract, number of the panic exit)] for every complete region that has one. The same panic can be in several regions."""
    return [(c, i) for c in contracts if c["contract_complete"] for i in panics(c)]


def by_gate(contract, exit_):
    from pare_contract import hacks, laws, region, verify
    with verify.one_builder():
        return hacks.gate(region.RegionContract(copy.deepcopy(contract)), hacks.Candidate("test", laws.DeadGuard("exit", exit_, 0)))


def by_second(contract, exit_):
    from pare_contract import independent_smt
    return independent_smt.Claims(copy.deepcopy(contract)).check("DeadGuard", {"what": "exit", "index": exit_, "value": 0})


def main(argv):
    from pare_alive2 import cases
    p = argparse.ArgumentParser()
    p.add_argument("--plugin")
    p.add_argument("--mode", choices=list(MODES), default="full")
    p.add_argument("names", nargs="*")
    a = p.parse_args(argv)
    so, wrong = a.plugin or plugin(), 0
    print(f"{'case':30}{'row':15}{'really dead':12}{'gate':10}{'second':10}")
    for c in cases.CASES:
        if a.names and c.name not in a.names:
            continue
        cs = extract(c.ir, so, a.mode)
        found = judged(cs)
        gate = any(by_gate(x, i).proved for x, i in found)
        second = any(by_second(x, i)[0] == "agreed" for x, i in found)
        bad = [w for w, said in (("gate", gate), ("second", second)) if said and not c.dead]
        lost = c.dead and not gate
        wrong += bool(bad)
        reasons = "" if found else " no complete contract: " + ", ".join(sorted({u["reason"] for x in cs for u in x["unaccounted"]}))
        print(f"{c.name:30}{c.row:15}{'yes' if c.dead else 'NO':12}{'proved' if gate else '-':10}{'agreed' if second else '-':10}{'FALSE PROOF ' if bad else ''}{'not proved' if lost else ''}{reasons}", flush=True)
    print(f"{wrong} false proofs")
    return 1 if wrong else 0


if __name__ == "__main__":
    quiet()
    sys.exit(main(sys.argv[1:]))
