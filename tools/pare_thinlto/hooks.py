"""Which hook of the plugins runs under which kind of LTO, and what does it see? Asked of a program of two small crates.

    python3 -B tools/pare_thinlto/hooks.py [mode ...]        off thin100 thin300 thin fat release
"""
import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pare_thinlto import builds  # noqa: E402

FLAGS = ("-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Cdebuginfo=1")
CONTRACT = {f"PARE_CONTRACT_{k}": v for k, v in {"CALLS": 1, "UNDEF": 1, "FLOAT": 1, "BLOCKS": 1, "ACYCLIC": 400, "FUNCTION": 1, "LOCS": 1}.items()}
CALLERS = ("call_small", "call_copied_only", "call_copied_only_again", "call_medium", "call_large")


def fixture(folder):
    lock = folder / "caller/Cargo.lock"
    if not lock.is_file():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            part = Path(tmp) / "fixture"
            shutil.copytree(builds.HERE / "fixture", part)
            r = subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=part / "caller", capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f"{folder}: no lock file\n{r.stderr[-2000:]}")
            try:
                part.rename(folder)
            except OSError:
                if not lock.is_file():  # another builder may have published the complete fixture first
                    raise
    return folder / "caller"


def label(flag):
    """`-Cllvm-args=-import-instr-limit=100` is import-instr-limit100. A flag without a value is itself."""
    *_, name, value = ("", *flag.rsplit("=", 2))
    return (name.strip("-") + value).replace("/", "_")


def observe(mode, extra=(), jobs=1):
    """`observed`, on one processor even if there are several jobs. Threads that take turns still get in each other's way, and no second processor is used."""
    before = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {max(before)})
    try:
        return observed(mode, extra, jobs)
    finally:
        os.sched_setaffinity(0, before)


def observed(mode, extra, jobs):
    """{hooks: what each hook saw, contracts: {caller: state}, output: what the program printed}"""
    w = builds.OUT / "hooks" / "-".join((f"{mode}-j{jobs}", *map(label, extra)))
    shutil.rmtree(w, ignore_errors=True)
    for x in ("contracts", "survey", "record"):
        (w / x).mkdir(parents=True)
    text = b"".join(p.read_bytes() for p in sorted((builds.HERE / "fixture").rglob("*")) if p.is_file())
    src = fixture(builds.OUT / "hooks" / f"src-{hashlib.sha256(text).hexdigest()[:12]}")  # one for all: Cargo hashes the path into the names of symbols
    row = builds.build(src, mode, w / "target", (*FLAGS, *extra, *builds.load("probe", "evis")), PARE_PROBE_OUT=w / "probe.jsonl", PARE_CONTRACT_OUT=w / "contracts",
                       PARE_X86_SURVEY=w / "survey", PARE_HINTS_RECORD=w / "record", jobs=jobs, **CONTRACT)
    seen = [json.loads(x) for x in (w / "probe.jsonl").read_text().splitlines()]
    hooks = collections.defaultdict(collections.Counter)
    for s in seen:
        t = hooks[f"{s['hook']} {s['phase']}".strip()]
        t["modules"] += 1
        for k in ("defined", "available_externally", "calls_of_copies", "calls_leaving", "loops", "vectorized"):
            t[k] += s[k]
    leaving = {s["hook"]: sorted({x for x in s["leaving"] if x.split(" -> ")[0] in CALLERS and "helper" in x}) for s in seen if any(x.startswith("call_") for x in s["leaving"])}
    states, skipped, twice, everything = {}, 0, collections.Counter(), set()
    loop_functions = set()
    for f in (w / "contracts").glob("*.jsonl"):
        for line in f.read_text().splitlines():
            c = json.loads(line)
            skipped += c.get("skipped_available_externally", 0) if c["schema"].startswith("pare.process") else 0
            m = c.get("metadata", {})
            if c.get("kind") == "loop":
                loop_functions.add((m["module"], m["hook"], m["function"]))
            everything.add(line if m else "")
            if m.get("function") in CALLERS and c["kind"] in ("loop", "acyclic_function", "function"):
                twice[m["module"], m["region_id"]] += 1
                states.setdefault(m["function"], []).append(("whole" if c["contract_complete"] else "stopped: " + ", ".join(sorted({f"{u['reason']} {u['detail']}"[:60] for u in c["unaccounted"]}))))
    survey = [json.loads(f.read_text()) for f in (w / "survey").glob("*.json")]
    surveyed = {(s["module"], s["hook"], f) for s in survey for f in s["functions"]}
    records = [json.loads(x) for f in (w / "record").iterdir() for x in f.read_text().splitlines()]
    out = subprocess.run([builds.program(w / "target", "caller")], capture_output=True, text=True, check=True).stdout.strip()
    digest = hashlib.sha256("\n".join([*sorted(everything), *sorted(json.dumps(x, sort_keys=True) for x in (*survey, *records))]).encode()).hexdigest()
    return {"mode": mode, "extra": list(extra), "written": digest, "hooks": {k: dict(v) for k, v in hooks.items()}, "leaving": leaving, "contracts": states, "written twice": sum(n > 1 for n in twice.values()),
            "copies skipped by the contract plugin": skipped, "survey matches loops": surveyed == loop_functions, "survey hooks": sorted({s["hook"] for s in survey}),
            "x86 survey": {"modules": len(survey), "functions": sum(len(s["functions"]) for s in survey)}, "hint records": len(records), "output": out, "build": row}


def show(r):
    print(f"\n== {r['mode']} {' '.join(r['extra'])}  cpu {r['build']['cpu']} s   printed {r['output']}")
    for k, v in r["hooks"].items():
        print(f"  {k:34}" + "  ".join(f"{a} {b}" for a, b in v.items()))
    print("  still leaving the crate at VectorizerStart:", "; ".join(r["leaving"].get("VectorizerStart", ())) or "nothing")
    print("  contracts:", json.dumps(r["contracts"], indent=1).replace("\n", "\n  "))
    print(f"  written twice {r['written twice']}, copies skipped {r['copies skipped by the contract plugin']}, x86 survey {r['x86 survey']}, hint records {r['hint records']}")


def main(argv):
    if unknown := [x for x in argv if x.split(",")[0] not in builds.MODES]:
        raise SystemExit(f"no such modes: {' '.join(unknown)}. There are {' '.join(builds.MODES)}")
    for mode in argv or ["off", "thin", "thin100", "thin300", "fat", "release"]:
        mode, *extra = mode.split(",")
        r = observe(mode, tuple(extra))
        show(r)
        builds.write(builds.OUT / "hooks" / f"{Path(r['mode'] + ''.join(extra).replace('/', '_')).name}.json", json.dumps(r, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
