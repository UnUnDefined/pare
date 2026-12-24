#!/usr/bin/env python3
"""All test suites with one command, and how long each of them took.

    python3 -B tools/evis_test.py --fast                    the inner loop: is what I just edited still right?
    python3 -B tools/evis_test.py --full                    before a merge: everything (this is the default)
    python3 -B tools/evis_test.py --fast --suite NAME ...   only these. A part of a name is enough, if only one suite has it

    --fresh        do not use a proof of an earlier run: the proof cache is an empty folder that is thrown away afterwards
    --workers N    processes that all suites together may use (EVIS_WORKERS, else 1)
    --jobs J       suites side by side, 1 if not given. Each of them gets N / J workers
    --timeout S    seconds per suite, then it is stopped and counts as failed. If not given: ten times what the suite took when it last passed (full: three
                   times), and never less than 90 (full: 7200). 720 if nobody knows, or if the suite chooses its own tests
    --by-class     every class of the chosen suites in a process of its own, to see where the time goes
    --list         only say what would run

The fast tier leaves out whole suites whose quickest part takes too long. It names them at the end, and --suite NAME runs them anyway.

A suite is a file tools/test_evis_*.py or tools/test_pare_*.py and runs in a process of its own. It is told the tier in EVIS_TEST_TIER
(fast or full), the workers in EVIS_WORKERS (and PARE_WORKERS, PARE_JOBS, CARGO_BUILD_JOBS), and EVIS_PROOF_CACHE is passed on as it is. A
suite that reads EVIS_TEST_TIER chooses its own tests. For the big ones that do not read it yet, FAST below names the classes of the fast tier.

The table at the end is sorted by time and compares with the last passed run of the same suite in the same tier on this machine. The
return code is 0 only if every suite ran to its end and passed. A suite that hits the time limit is not a passed suite.
"""
import argparse
import ast
import concurrent.futures
import contextlib
import ctypes
import fcntl
import json
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
PATTERNS = ("test_evis_*.py", "test_pare_*.py")
LIMIT = {"fast": 90, "full": 7200}
FIRST = {"fast": 720, "full": 7200}  # for a suite that has not passed here yet or knows the tiers itself. It may have many proofs to make
ROOM = {"fast": 10, "full": 3}  # times the last run. That one had its proofs from the cache and the machine for itself, this one may not
SLOWER, AT_LEAST = 1.5, 2.0  # a suite is called slower if it takes this many times as long, and this many seconds more
WORKERS = ("EVIS_WORKERS", "PARE_WORKERS", "PARE_JOBS", "CARGO_BUILD_JOBS", "PARE_BUILD_JOBS")

# What the fast tier runs of suites that do not look at EVIS_TEST_TIER: these classes, or nothing if it says None. The full tier always runs everything.
# A suite that is not in here runs whole.
FAST = {
    "test_pare_canonical_cache": ("Twins", "Near", "Mapping", "Questions", "Stored"),
    "test_pare_cegis_vec_e2e": None,
    "test_pare_clang": ("Guards",),
    "test_pare_contract": ("Verifier", "RedTeam", "Schema"),
    "test_pare_contract_cpp_ext": None,
    "test_pare_crc64_wd": ("Definition",),
    "test_pare_float_laws": ("Encoders",),
    "test_pare_independent_smt": None,
    "test_pare_inline_vec_e2e": None,
    "test_pare_iter15_driver_e2e": ("Units", "Codegen"),
    "test_pare_loopsynth_e2e": None,
    "test_pare_math_ir_rewrite": ("MathIrSoundness",),
    "test_pare_mathsynth_driver_e2e": None,
    "test_pare_mixers_varlen": None,
    "test_pare_opt_hints": ("NothingAsked", "BothLayers", "Layouts"),
    "test_pare_opt_parsers": None,
    "test_pare_opt_pixel": None,
    "test_pare_opt_synth": ("Programs", "Tier1", "Census"),
    "test_pare_opt_vec": None,
    "test_pare_opt_x86": ("Refusals",),
    "test_pare_opt_x86_ext": None,
    "test_pare_scan_fast": None,  # compares contracts of the whole corpus, which a new checkout does not have
    "test_pare_showcase": ("Numbers", "Outputs"),
    "test_pare_soundness_wd": None,
    "test_pare_std_summaries": None,
    "test_pare_thinlto": None,
    "test_pare_tv_solver": ("WorkerTests", "CacheTests"),
    "test_pare_x86_audit": None,
    "test_pare_x86_cegis_vec": ("TestInlineProofs",),
    "test_pare_x86_codec_opt": ("Tables", "Hygiene", "Model"),
    "test_pare_x86_core": ("Structure", "Features", "Strings", "Elf", "Solver"),
    "test_pare_x86_loopsynth": ("TestDetectorAndFeatureGating", "TestIRTranslation"),
    "test_pare_x86_math_synth": ("TestGroupAGf2AndSymbolicExtraction", "TestGroupBIrLifters"),
    "test_pare_x86_model_engine": None,
    "test_pare_x86opt": ("LayoutTraps", "SolverTraps", "EngineTraps"),
}


def suites(names=(), folder=TOOLS):
    """The files, in the order of their names. A name may be a file, a suite, or a part of one that fits only one suite."""
    found = {f.stem: f for p in PATTERNS for f in sorted(folder.glob(p))}
    if not names:
        return found
    out = {}
    for name in names:
        stem = Path(name).stem
        hits = [stem] if stem in found else [s for s in found if stem in s]
        if len(hits) != 1:
            raise SystemExit(f"--suite {name}: " + (f"fits {', '.join(hits)}" if hits else "there is no such suite"))
        out[hits[0]] = found[hits[0]]
    return out


def classes(path):
    """The classes of a suite that have tests, their own or those of a base in the same file."""
    known, out = {}, []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef):
            own = any(isinstance(x, ast.FunctionDef) and x.name.startswith("test") for x in node.body)
            known[node.name] = own or any(known.get(b.id) for b in node.bases if isinstance(b, ast.Name))
            if known[node.name] and node.bases:  # without a base it is a part of others
                out.append(node.name)
    return out


def reads_tier(path):
    return "EVIS_TEST_TIER" in path.read_text(encoding="utf-8")


def selection(suite, path, tier):
    """(arguments for the suite, what to tell the reader). None for the arguments: this tier has nothing of it."""
    if tier == "full":
        return (), ""
    if reads_tier(path):
        return (), "own tier"
    if suite not in FAST:
        return (), ""
    if FAST[suite] is None:
        return None, "full tier only"
    chosen = tuple(c for c in FAST[suite] if c in classes(path))
    return chosen, "only " + ", ".join(chosen) if chosen else ""


def environment(tier, workers, fresh=None):
    env = {**os.environ, "EVIS_TEST_TIER": tier, **{k: str(workers) for k in WORKERS}}
    if fresh:
        env.update(EVIS_FRESH="1", EVIS_PROOF_CACHE=str(fresh))
        env.pop("PARE_CONTRACT_CACHE", None)
    return env


def quiet():
    """In the child: no core dumps, those block WSL, and no life after the parent."""
    libc = ctypes.CDLL(None)
    libc.prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE
    libc.prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def patience(tier, note, before=None):
    """Seconds until a suite is taken for one that hangs. `before`: what it took the last time it passed, if that is known."""
    return max((FIRST if before is None or note == "own tier" else LIMIT)[tier], ROOM[tier] * (before or 0))


def verdict(code, text):
    """What unittest says it did. A suite of another kind only has its return code."""
    ran = re.findall(r"^Ran (\d+) tests? in", text, re.M)
    skipped = re.findall(r"skipped=(\d+)", text)
    row = {"tests": sum(map(int, ran)) if ran else None, "skipped": sum(map(int, skipped))}
    if code == 0 and row["tests"] == 0:
        return {**row, "status": "NO TESTS"}  # a wrong name in FAST must not look like success
    return {**row, "status": "ok" if code == 0 else f"FAILED ({code})"}


def run(name, path, args, note, env, limit, logs):
    """Run one suite to its end or to the limit. The whole output is in its log."""
    log = logs / f"{name}.log"
    start = time.monotonic()
    with open(log, "wb") as out:
        p = subprocess.Popen([sys.executable, "-B", path, *args], cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=quiet)
        try:
            code = p.wait(limit)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            with contextlib.suppress(ProcessLookupError):  # what it started and did not wait for goes with it
                os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    text = log.read_text(encoding="utf-8", errors="replace")
    row = verdict(code, text) if code is not None else {"tests": None, "skipped": 0, "status": f"STOPPED after {limit:g} s"}
    return {"suite": name, "seconds": round(time.monotonic() - start, 2), "note": note, "log": str(log), **row}


# -- how long did it take last time? ----------------------------------------------------------------------------------------

def history_file():
    return Path(os.environ.get("EVIS_TEST_HISTORY") or Path.home() / ".cache/evis-test/history.json")


@contextlib.contextmanager
def history():
    """{tier: {suite: seconds}} of this machine, for all checkouts. Changes are written back."""
    path = history_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            known = json.loads(path.read_text())
        except (OSError, ValueError):
            known = {}
        yield known
        part = path.with_suffix(f".{os.getpid()}")
        part.write_text(json.dumps(known, indent=1, sort_keys=True))
        os.replace(part, path)


def compare(rows, tier):
    """Add the time of the last passed run to every row, and remember the time of those that passed now. Other classes of a suite are another run."""
    with history() as known:
        before = known.setdefault(tier, {})
        for r in rows:
            key = f"{r['suite']} {r['note']}".strip()
            r["before"] = before.get(key)
            r["slower"] = bool(r["before"] and r["seconds"] > SLOWER * r["before"] and r["seconds"] > r["before"] + AT_LEAST)
            if r["status"] == "ok":
                before[key] = r["seconds"]
    return rows


def leaderboard(rows, tier, wall):
    lines = [f"{'suite':34}{'seconds':>9}{'share':>7}  {'last time':>10} {'':8} {'tests':>6}  result"]
    total = sum(r["seconds"] for r in rows) or 1
    for r in sorted(rows, key=lambda r: -r["seconds"]):
        change = f"(x{r['seconds'] / r['before']:.2f})" if r.get("before") else ""
        lines.append(f"{r['suite']:34}{r['seconds']:9.1f}{r['seconds'] / total:7.0%}  {(format(r['before'], '.1f') + ' ->') if r.get('before') else 'new':>10} {change:8} {r['tests'] if r['tests'] is not None else '-':>6}  {r['status']}"
                     + (f", {r['skipped']} skipped" if r["skipped"] else "") + (" SLOWER" if r.get("slower") else "") + (f"  [{r['note']}]" if r["note"] else ""))
    bad = [r["suite"] for r in rows if r["status"] != "ok"]
    lines.append(f"{'all':34}{total:9.1f}         {wall:.1f} s on the clock, tier {tier}, {len(rows) - len(bad)} of {len(rows)} suites passed")
    return "\n".join(lines)


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tier = p.add_mutually_exclusive_group()
    tier.add_argument("--fast", action="store_true")
    tier.add_argument("--full", action="store_true")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=int(os.environ.get("EVIS_WORKERS") or 1))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--suite", nargs="+", action="extend", default=[], metavar="NAME")
    p.add_argument("--timeout", type=float)
    p.add_argument("--by-class", action="store_true")
    p.add_argument("--list", action="store_true")
    a = p.parse_args(argv)
    if a.workers < 1 or not 1 <= a.jobs <= a.workers:
        p.error("one worker at least, and not more jobs than workers")
    tier, chosen = "fast" if a.fast else "full", suites(a.suite)
    if a.by_class:
        chosen = [(f"{s}.{c}" if c else s, f, (c,) if c else (), "") for s, f in chosen.items() for c in classes(f) or [None]]
    else:
        chosen = [(s, f, *selection(s, f, tier)) for s, f in chosen.items()]
    if a.list:
        for name, _, _, note in chosen:
            print(f"{name:34} {note or 'whole'}")
        return 0
    left_out = [s for s, _, args, _ in chosen if args is None and not a.suite]
    chosen = [(s, f, args or (), note if args is not None else "asked for by name") for s, f, args, note in chosen if s not in left_out]
    if not chosen:
        raise SystemExit("no suites")
    logs = ROOT / "target/evis-test" / tier
    logs.mkdir(parents=True, exist_ok=True)
    with history() as known:
        before = dict(known.get(tier, {}))
    start, say = time.monotonic(), threading.Lock()
    with tempfile.TemporaryDirectory(prefix="fresh-", dir=logs.parent) as empty:
        env = environment(tier, max(1, a.workers // a.jobs), Path(empty) if a.fresh else None)

        def one(item):
            r = run(*item, env, a.timeout or patience(tier, item[3], before.get(f"{item[0]} {item[3]}".strip())), logs)
            with say:
                print(f"{r['suite']:34}{r['seconds']:9.1f} s  {r['status']}", flush=True)
            return r

        with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
            rows = compare(list(pool.map(one, chosen)), tier)
    wall = time.monotonic() - start
    print("\n" + leaderboard(rows, tier, wall))
    if left_out:
        print(f"Not in the fast tier, so not run: {', '.join(left_out)}")
    (logs / "results.json").write_text(json.dumps({"tier": tier, "workers": a.workers, "jobs": a.jobs, "fresh": a.fresh, "left_out": left_out, "wall": round(wall, 1), "suites": rows}, indent=1) + "\n")
    for r in rows:
        if r["status"] != "ok":
            tail = Path(r["log"]).read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
            print(f"\n-- {r['suite']}: {r['status']}, see {r['log']}\n" + "\n".join(x[:300] for x in tail))
    return int(any(r["status"] != "ok" for r in rows))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
