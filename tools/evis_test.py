#!/usr/bin/env python3
"""All test suites with one command, and how long each of them took.

    python3 -B tools/evis_test.py --fast                    the inner loop: is what I just edited still right?
    python3 -B tools/evis_test.py --full                    before a merge: everything (this is the default)
    python3 -B tools/evis_test.py --fast --suite NAME ...   only these. A part of a name is enough, if only one suite has it
    python3 -B tools/evis_test.py --fast --changed          only the suites that can see what is not committed yet. --changed REF: what is different from REF

    --fresh        do not use a proof of an earlier run: the proof cache is an empty folder that is thrown away afterwards
    --workers N    processes that all suites together may use (EVIS_WORKERS, else 1)
    --jobs J       suites side by side, 1 if not given. Each of them gets N / J workers. `auto`: as many as there are workers, but 4 at most
    --timeout S    seconds per suite, then it is stopped and counts as failed. If not given: ten times what the suite took when it last passed (full: three
                   times), and never less than 90 (full: 7200). 720 if nobody knows, or if the suite chooses its own tests
    --by-class     every class of the chosen suites in a process of its own, to see where the time goes
    --no-shard     with more than one job, suites that took longer than a minute the last time run as one process for each class, and a class that took longer
                   than two minutes as two to four processes with some of its tests each. This keeps them in one piece, and it is the only way to find out anew how
                   long such a suite takes as a whole
    --list         only say what would run

The fast tier leaves out whole suites whose quickest part takes too long. It names them at the end, and --suite NAME runs them anyway.

What a class makes in setUpClass, and a module in setUpModule, is made once in each process. So a class in several parts costs more in all, and is done sooner. If its tests were
less than half of its time, it is not, and stays in one piece. For the same reason `test_pare_opt_x86` is not in FOLDERS: with four workers it is through with its setUpModule after
8 minutes in one piece (nothing cached), and in four parts not even after 16. How the parts are cut goes by the time of each test in the last run of that kind, which is kept with the
times of the suites. The time of the class as a whole stays what it was when it last ran in one piece.

The suite that took longest the last time starts first, and before it those that nobody has timed yet. So the long ones do not run alone at the end.

Before a long suite is taken apart (`apart`), unittest is asked for all tests in it, since a class can get its tests while the file is loaded. A shard that ran
fewer tests than unittest found in its class has not passed. A suite stays whole if anything about it is unclear, or if its classes would
share a folder: see FOLDERS.

--changed follows from every suite what it imports and which files and folders its text names, and takes those that reach a changed file (`Reach`). That is
for the inner loop. It cannot see a name that is put together while a suite runs, so before a merge run everything. If it is not sure what a file is good for,
it runs everything, and it says which suites it left out.

A suite is a file tools/test_evis_*.py or tools/test_pare_*.py and runs in a process of its own. It is told the tier in EVIS_TEST_TIER
(fast or full), the workers in EVIS_WORKERS (and PARE_WORKERS, PARE_JOBS, CARGO_BUILD_JOBS), and EVIS_PROOF_CACHE is passed on as it is. A
suite that reads EVIS_TEST_TIER chooses its own tests. For the big ones that do not read it yet, FAST below names the classes of the fast tier.

The table at the end is sorted by time and compares with the last passed run of the same suite in the same tier on this machine. The
return code is 0 only if every suite ran to its end and passed. A suite that hits the time limit is not a passed suite.

Ctrl-C, SIGTERM and SIGHUP end the suites that run, with their workers, and start no others.
"""
import argparse
import ast
import collections
import concurrent.futures
import contextlib
import ctypes
import fcntl
import fnmatch
import functools
import json
import math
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
MOST_JOBS = 4  # what `--jobs auto` starts at once
SHARD_THRESHOLD_S = 60.0  # what took longer than this the last time runs as one process for each class, if there is more than one job
SUBSHARD_AFTER = 120.0  # what took longer than this as one class runs in parts, each of about SUBSHARD_S seconds, but no more than SUBSHARD_MOST of them
SUBSHARD_S, SUBSHARD_LEAST, SUBSHARD_MOST = 90.0, 4, 4  # and only if it has at least SUBSHARD_LEAST tests
LIBC = ctypes.CDLL(None)  # loaded here and not in the child: between fork and exec another thread's lock could be held for ever
CLOSED = re.compile("|".join(("val" + "[3-9]", "seal" + "ed")), re.I)  # files with this in their path are not opened to see what they use

# What the fast tier runs of suites that do not look at EVIS_TEST_TIER: these classes, or nothing if it says None. The full tier always runs everything.
# A suite that is not in here runs whole. `stale` says which names in these tables fit nothing any more.
FAST = {
    "test_evis_hint_unroll_pin": ("HintUnrollPin", "ClangUselistAndCodegenParity"),
    "test_evis_loop_shares": ("Profile", "Refusals", "Integration"),
    "test_evis_refusal_diagnostics": ("Refusals", "Cache", "Plans"),
    "test_evis_vec_cuts": ("Copies", "Direction", "Order", "Products", "Inside", "Cuts", "Fast"),
    "test_evis_vec_split_streams": ("Streams", "Refused", "Proved", "Broken", "Worth", "Halves", "Lengths", "Clears"),
    "test_evis_vec_strided_speculative": ("Blocks", "Guarded", "Refused", "Planned", "Constants"),
    "test_evis_walker_gaps": ("PositiveProofs", "AdversarialMutants"),
    "test_pare_canonical_cache": ("Twins", "Near", "Mapping", "Questions", "Stored"),
    "test_pare_clang": ("Guards",),
    "test_pare_contract_cpp_ext": None,
    "test_pare_crc64_wd": ("Definition",),
    "test_pare_float_laws": ("Encoders",),
    "test_pare_independent_smt": None,
    "test_pare_mixers_varlen": None,
    "test_pare_opt_hints": ("NothingAsked", "BothLayers", "Layouts"),
    "test_pare_opt_parsers": None,
    "test_pare_opt_pixel": None,
    "test_pare_opt_vec": None,
    "test_pare_scan_fast": None,  # compares contracts of the whole corpus, which a new checkout does not have
    "test_pare_soundness_wd": None,
    "test_pare_std_summaries": None,
    "test_pare_thinlto": None,
    "test_pare_x86_audit": None,
}


# Suites with a folder in target/ that has the same name in every process, which two classes at the same time might empty for each other. These here have been looked
# at, all other suites like that stay whole. ({variable: a folder for each shard}, what has to be made once before the shards start, since it goes into a common folder)
FOLDERS = {
    "test_evis_blackboard_wiring": ({}, "import test_evis_blackboard_router as t; t.contracts()"),  # two at once delete each other's contracts, and nobody would notice
    "test_evis_fast_solver": ({}, ""),  # every class has names of its own in it
    "test_evis_seq_plugin": ({"EVIS_SEQ_TEST_WORK": "target/e1-seq-test-{}"}, "import test_evis_seq_plugin as t; t.plugin()"),
    "test_pare_contract": ({}, ""),  # the class it is asked for is in the name of its folder
    "test_pare_opt_parsers_gate": ({"PARE_PARSERS_WORK": "target/pare-parsers-gate-test-{}"}, ""),
    "test_pare_opt_x86_v3_crc": ({}, "import test_pare_opt_x86_v3_crc as t; t.proofs.ensure()"),  # folders with the names of the classes
}
ASKED = {"test_pare_contract": ".{}."}  # how to ask for one class, if not by its name. This one takes any part of the name of a test
# The same for one test of a class: a function of both names. `test_pare_contract.py` starts with the proofs of all tests of `Corpus` if it reads that word in what it is asked for.
ASKED_TEST = {"test_pare_contract": lambda k, test: f"*.{k[:-1]}[{k[-1]}].{test}"}
LONGEST_NAME = 250  # that suite makes the name of its folder from all it is asked for, and a file system takes no more than 255 bytes
# Classes in suites with a folder for all, or one for each class, whose tests have been looked at as well: they do not use it. No other class of such a suite runs in parts.
NO_FOLDER = {("test_evis_fast_solver", "Pruning")}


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


# Prints what unittest finds in a suite: [can it be taken apart by class?, {class: [tests]}, the scripts for plugins that its modules name]
FIND = r"""
import collections, importlib, json, os, re, sys, unittest
path = sys.argv.pop(1)
sys.argv[0] = path
sys.path.insert(0, os.path.dirname(path))
suite = importlib.import_module(os.path.basename(path)[:-3])
found, good, todo = collections.defaultdict(list), not hasattr(suite, "load_tests"), [unittest.defaultTestLoader.loadTestsFromModule(suite)]
while todo:
    t = todo.pop()
    if isinstance(t, unittest.TestSuite):
        todo += t
    else:
        good = good and getattr(suite, type(t).__name__, None) is type(t)
        found[type(t).__name__].append(t.id().rsplit(".", 1)[-1])
files = {f for m in list(sys.modules.values()) if (f := getattr(m, "__file__", None)) and f.startswith(os.path.dirname(path)) and f.endswith(".py")}
scripts = {s for f in files for s in re.findall(r"\bbuild\w*\.sh\b", open(f, encoding="utf-8").read())}
print("\n" + json.dumps([good, found, sorted(scripts)]))
"""


def looked(path, env=None):
    """({class: names of its tests} as unittest finds them, names of scripts that build plugins). None if the suite does not load, or is not simply the sum of its classes."""
    try:
        r = subprocess.run([sys.executable, "-B", "-c", FIND, path], cwd=ROOT, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, preexec_fn=quiet)
        good, found, scripts = json.loads(r.stdout.splitlines()[-1])
    except (subprocess.TimeoutExpired, ValueError, IndexError):
        return None
    return (found, scripts) if good and not r.returncode else None


def loaded(path, env=None):
    """The same with {class: number of tests}"""
    found = looked(path, env)
    return found and ({k: len(tests) for k, tests in found[0].items()}, found[1])


def parts_of(suite, k, tests, note, before):
    """The names of the tests of a class in the groups that run side by side, or None if the class stays in one piece. `before`: seconds of the last runs.

    The longest test first, each to the group with the least to do so far. A test that nobody has timed counts as the mean of the others. If
    all are like that, this deals them out in the order of their names."""
    whole = before.get(timed((f"{suite}.{k}", None, (), note)), 0)
    if whole <= SUBSHARD_AFTER or len(tests) < SUBSHARD_LEAST or len(set(tests)) < len(tests) or suite in FOLDERS and not (FOLDERS[suite][0] or suite in ASKED_TEST or (suite, k) in NO_FOLDER):
        return None
    known = {t: before[key] for t in tests if (key := timed((f"{suite}.{k}.{t}", None, (), note))) in before}
    if len(known) == len(tests) and sum(known.values()) < whole / 2:
        return None  # most of the time is for what each part would make again, or the class is quick by now. In one piece it gets a new time
    other = sum(known.values()) / len(known) if known else 1.0
    n = min(SUBSHARD_MOST, max(2, round(whole / SUBSHARD_S)))
    if known:  # no more groups than it takes until the longest test alone is what everybody waits for
        n = min(n, max(2, math.ceil((sum(known.values()) + other * (len(tests) - len(known))) / max(max(known.values()), 1e-9))))
    groups = [[0.0, i, []] for i in range(n)]
    for t in sorted(tests, key=lambda t: (-known.get(t, other), t)):
        some = [g for g in groups if suite not in ASKED_TEST or len("-".join(ASKED_TEST[suite](k, x) for x in (*g[2], t))) <= LONGEST_NAME]
        if not some:
            return None
        g = min(some)
        g[0] += known.get(t, other)
        g[2].append(t)
    return [sorted(g[2]) for g in groups]


def fixed_folder(path):
    """Does a suite, or one that it is made from, keep its files in a folder of target/ that has the same name in every process? Not if there is a line
    that makes one for this process in it."""
    todo, seen, texts = [path], set(), []
    while todo:
        if (f := todo.pop()) not in seen and f.exists():
            seen.add(f)
            texts.append(f.read_text(encoding="utf-8"))
            todo += [path.with_name(f"{n}.py") for n in re.findall(r"^\s*(?:import|from) (test_\w+)", texts[-1], re.M)]
    return any(not re.search(rf"\b{name}\b.*\b(getpid|mkdtemp|TemporaryDirectory)\(", t) for t in texts for name in re.findall(r"""^(?:\w+\.)?([A-Z_]\w*)\b.*=.*["']target["'/]""", t, re.M))


def apart(chosen, before, env, jobs):
    """(what to run, {name of a shard: (its suite, class, tests, variables)}, {suite: why it stays whole}). `chosen` and the first result: rows of (name, file, arguments, note)."""
    slow = [c for c in chosen if not c[2] and before.get(timed(c), 0) > SHARD_THRESHOLD_S]
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        found = dict(zip((c[0] for c in slow), pool.map(lambda c: looked(c[1], env), slow)))
    whole, built = {}, set()
    for name, path, _, note in slow:
        if found[name] is None:
            whole[name] = "unittest does not see it as the sum of its classes"
        elif len(found[name][0]) < 2 and not any(parts_of(name, k, tests, note, before) for k, tests in found[name][0].items()):
            whole[name] = "it has only one class"
        elif name not in FOLDERS and fixed_folder(path):
            whole[name] = "its classes would share a folder, see FOLDERS"
        elif not prepared(name, set(found[name][1]) - built, env):
            whole[name] = "what its classes share could not be made"
        else:
            built |= set(found[name][1])
    out, shards = [], {}
    for c in chosen:
        name, path, _, note = c
        if name not in found or name in whole:
            out.append(c)
            continue
        for k, tests in found[name][0].items():
            parts = parts_of(name, k, tests, note, before)
            for i, some in enumerate(parts or [tests], 1):
                me = f"{k}-{i}of{len(parts)}" if parts else k
                asked = [ASKED_TEST.get(name, "{}.{}".format)(k, t) for t in some] + [TIMES] if parts else [ASKED.get(name, "{}").format(k)]
                out.append((f"{name}.{me}", path, tuple(asked), note))
                shards[f"{name}.{me}"] = name, k, len(some), {v: x.format(me) for v, x in FOLDERS.get(name, ({}, ""))[0].items()}
            if parts and sorted(t for some in parts for t in some) != sorted(tests):
                raise RuntimeError(f"{name}.{k}: the parts are not the class")
    return out, shards, whole


TIMES = "--durations=0"  # unittest then says how long each test took


def each_test(text):
    """{name of a test: seconds} from what unittest says with TIMES"""
    return {t: float(s) for s, t in re.findall(r"^(\d+\.\d+)s\s+(test\w*) \(", text, re.M)}


def prepared(suite, scripts, env):
    """Make what all shards of a suite would ask for at the same time: the plugins, since some of the `scripts` that build them have no lock and write to one name,
    and what FOLDERS says. If it is there already this takes no time. Another evis_test.py in this checkout waits meanwhile."""
    jobs = [["bash", f] for s in sorted(scripts) if (f := ROOT / "llvm-plugin" / s).is_file() and "flock" not in f.read_text(encoding="utf-8")]
    if first := FOLDERS.get(suite, ({}, ""))[1]:
        jobs.append([sys.executable, "-B", "-c", f"import sys; sys.path.insert(0, {str(TOOLS)!r}); {first}"])
    if not jobs:
        return True
    (ROOT / "target/evis-test").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "target/evis-test/prepare.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for j in jobs:
            r = subprocess.run(j, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, preexec_fn=quiet)
            if r.returncode:
                print(f"{suite}: {' '.join(map(str, j))[:200]}\n{r.stderr.strip()[-600:]}", flush=True)
                return False
    return True


def count_shard(row, shard):
    """Did a shard run all of its tests, and each of them once? A class that is skipped as a whole runs none, which is right."""
    suite, k, tests, _ = shard
    row["shard_of"], row["class"] = suite, k
    if row["status"] == "NO TESTS" and row["skipped"]:
        row["status"] = "ok"
    elif row["status"] == "ok" and (row["tests"] or 0) < tests:
        row["status"] = f"LOST TESTS ({row['tests']} of {tests})"
    elif row["status"] == "ok" and row["tests"] > tests:
        row["status"] = f"TOO MANY TESTS ({row['tests']} for {tests})"
    return row


def put_together(rows):
    """One line for each suite that was taken apart. If all of its classes were skipped, it has not passed: in one piece it would not have either."""
    said = []
    for suite in dict.fromkeys(r["shard_of"] for r in rows if "shard_of" in r):
        mine = [r for r in rows if r.get("shard_of") == suite]
        if not any(r["tests"] for r in mine):
            for r in mine:
                r["status"] = "NO TESTS" if r["status"] == "ok" else r["status"]
        last = max(mine, key=lambda r: r["seconds"])
        cut = [f"{k} in {n}" for k, n in collections.Counter(r["class"] for r in mine if "class" in r).items() if n > 1]
        said.append(f"{suite} in {len(mine)} shards{f' ({', '.join(cut)})' if cut else ''}: {sum(r['tests'] or 0 for r in mine)} tests, {sum(r['seconds'] for r in mine):.1f} s in all, the longest {last['seconds']:.1f} s ({last['suite'].split('.')[-1]})")
    return said


def stale(found):
    """What the tables above say about suites or classes that are not there, in words. A class of FAST that was renamed would simply be left out of the fast tier, and if
    it was the only one the whole suite would run, and nobody would be told."""
    out = [f"{table} names {s}, and there is no such suite" for table, names in (("FAST", FAST), ("FOLDERS", FOLDERS), ("ASKED", ASKED), ("ASKED_TEST", ASKED_TEST), ("NO_FOLDER", [s for s, _ in NO_FOLDER]))
           for s in names if s not in found]
    out += [f"NO_FOLDER names {s}.{k}, and there is no such class" for s, k in NO_FOLDER if s in found and k not in classes(found[s])]
    for s, some in FAST.items():
        if s in found and reads_tier(found[s]):
            out.append(f"FAST names {s}, which chooses its own tests, so that says nothing")
        elif s in found and some is not None:
            out += [f"FAST names {s}.{k}, and there is no such class" for k in some if k not in classes(found[s])]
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
    return (chosen, "only " + ", ".join(chosen)) if chosen else (None, f"none of {', '.join(FAST[suite])} is there")


def environment(tier, workers, fresh=None):
    env = {**os.environ, "EVIS_TEST_TIER": tier, **{k: str(workers) for k in WORKERS}}
    if fresh:
        env.update(EVIS_FRESH="1", EVIS_PROOF_CACHE=str(fresh))
        env.pop("PARE_CONTRACT_CACHE", None)
    return env


def quiet():
    """In the child: no core dumps, those block WSL, and no life after the parent."""
    LIBC.prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE
    LIBC.prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG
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


RUNNING, STOPPED = set(), False  # active suite process groups and whether a signal arrived


def end_group(pid):
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)


def stop_all(sig, _):
    """Every suite is in a session of its own, so no signal for this process reaches it, and Ctrl-C would wait until all of them are through. PR_SET_PDEATHSIG only ends
    the suite itself, and not its workers."""
    global STOPPED
    if STOPPED:  # a second signal during shutdown must not interrupt cleanup
        return
    STOPPED = True
    for pid in list(RUNNING):
        end_group(pid)
    raise SystemExit(128 + sig)


def run(name, path, args, note, env, limit, logs):
    """Run one suite to its end or to the limit. The whole output is in its log."""
    log = logs / f"{name}.log"
    start = time.monotonic()
    if STOPPED:
        return {"suite": name, "seconds": 0.0, "note": note, "log": str(log), "tests": None, "skipped": 0, "status": "NOT STARTED"}
    with open(log, "wb") as out:
        p = subprocess.Popen([sys.executable, "-B", path, *args], cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=quiet)
        RUNNING.add(p.pid)
        try:
            if STOPPED:  # the signal came while this suite was being started, so nobody has ended it
                end_group(p.pid)
            code = p.wait(limit)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            RUNNING.discard(p.pid)
            end_group(p.pid)  # what it started and did not wait for goes with it
            p.wait()
    text = log.read_text(encoding="utf-8", errors="replace")
    row = verdict(code, text) if code is not None else {"tests": None, "skipped": 0, "status": f"STOPPED after {limit:g} s"}
    return {"suite": name, "seconds": round(time.monotonic() - start, 2), "note": note, "log": str(log), **row}


# -- which suites can see a change? -------------------------------------------------------------------------------------------

def changed_files(ref, root):
    """What is different from `ref` and what Git does not know yet, as paths from `root`. None if a file is gone: nobody can say any more who used it."""
    def git(*command):
        r = subprocess.run(["git", "--no-optional-locks", "-C", root, *command], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"--changed {ref}: {r.stderr.strip()[-400:]}")
        return [x for x in r.stdout.split("\0") if x]
    out = sorted({*git("diff", "--name-only", "--no-renames", "-z", ref, "--"), *git("ls-files", "--others", "--exclude-standard", "-z")})
    return out if all((Path(root) / f).exists() for f in out) else None


class Reach:
    """What a suite can use: the files that it imports, or names in a string, and what these use in turn.

    It rather takes too much than too little. A module may be in any folder below tools/, since many suites put folders on the path. A string counts if there is
    a file of this checkout in it, a pattern such as `pare_*`, or a program with imports, and if it is the name of a folder. That stands for all that is in it,
    but `tools` does not: everybody has that on the path. A text (.md) in a folder only counts for who names it or has a pattern for it. What a module says about itself in its first string does not count. A shell script stands for everything
    in its folder, since it builds that. The files of the blind splits are not opened, so nobody knows what these use."""

    WORDS = re.compile(r"[\w.*?/-]+")
    IMPORTS = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import\s+(.+)|import\s+([\w., ]+))", re.M)

    def __init__(self, root, files):
        """`files`: all files of the checkout, as paths from `root`."""
        self.root, self.files = Path(root), set(files)
        self.names, self.folders, self.modules = (collections.defaultdict(set) for _ in range(3))
        for f in self.files:
            parts = f.split("/")
            self.names[parts[-1]].add(f)
            for i in range(1, len(parts)):
                self.folders["/".join(parts[:i])].add(f)
            if f.endswith(".py"):
                path = parts[:-1] if parts[-1] == "__init__.py" else [*parts[:-1], parts[-1][:-3]]
                for i in range(len(path)):  # `import c` finds a/b/c.py if a/b is on the path
                    self.modules[".".join(path[i:])].add(f)
        self.short = collections.defaultdict(set)
        for d in self.folders:
            self.short[d.split("/")[-1]].add(d)

    def imported(self, name):
        """The files that `import a.b.c` runs, wherever they are: also those of the packages a and a.b."""
        parts = name.split(".")
        return {f for i in range(1, len(parts) + 1) for f in self.modules.get(".".join(parts[:i]), ())}

    @functools.lru_cache(None)
    def named(self, text):
        """The files that a string can mean."""
        out = set()
        for package, some, plain in self.IMPORTS.findall(text) if "import" in text else ():
            for n in [package] * bool(package) + [f"{package}.{x.split()[0]}" for x in some.strip("() ").split(",") if package and x.split()] + [x.split()[0] for x in plain.split(",") if x.split()]:
                out |= self.imported(n)
        for word in self.WORDS.findall(text):
            word = word.strip("./").removeprefix("../") if "*" not in word else word.strip("/")
            last = word.split("/")[-1]
            if "*" in word:
                if len(re.sub(r"[*?./]|\w+$" if "." in last else r"[*?./]", "", word)) >= 3:  # `*.py` alone says nothing. What is in the folder does, and that has a name
                    out |= {f for f in self.files if fnmatch.fnmatch(f, f"*{word}") or fnmatch.fnmatch(f, f"*{word}/*")}
            elif "." in last and last in self.names:
                out |= {f for f in self.names[last] if f"/{f}".endswith(f"/{word}")} or (self.names[last] if "/" not in word else set())
            elif last in self.short and word != "tools" and (word == text.strip("/") or "/" in word):
                for d in self.short[last]:
                    if f"/{d}".endswith(f"/{word}"):
                        out |= {f for f in self.folders[d] if not f.endswith(".md")}
            elif "." in word and word in self.modules:  # python -m, or a name for `mock.patch`
                out |= self.imported(word)
        return frozenset(out)

    @functools.lru_cache(None)
    def uses(self, f):
        """The files that `f` uses directly."""
        if f.endswith(".sh") and "/" in f:
            return frozenset(self.folders[f.rsplit("/", 1)[0]] - {f})
        if not f.endswith(".py") or CLOSED.search(f):
            return frozenset()
        out = set()
        try:
            nodes = list(ast.walk(ast.parse((self.root / f).read_text(encoding="utf-8"))))
        except (SyntaxError, ValueError):  # its suite will say so
            return frozenset()
        about = {id(n.body[0].value) for n in nodes if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body and isinstance(n.body[0], ast.Expr)}
        for node in nodes:
            if isinstance(node, ast.Import):
                for a in node.names:
                    out |= self.imported(a.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    above = f.split("/")[:-node.level]
                    base = ".".join([*above, *([node.module] if node.module else [])])
                else:
                    base = node.module
                out |= self.imported(base) if base else set()
                for a in node.names:
                    out |= self.modules.get(f"{base}.{a.name}", set())
            elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in ("import_module", "__import__") and node.args and isinstance(node.args[0], ast.Constant):
                out |= self.imported(str(node.args[0].value))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in about:
                out |= self.named(node.value)
        return frozenset(out - {f})

    def closure(self, f):
        todo, seen = [f], set()
        while todo:
            if (x := todo.pop()) not in seen:
                seen.add(x)
                todo += self.uses(x) - seen
        return seen


def affected(chosen, changed, root, every=None):
    """{suite: a changed file that it can reach}. All of `chosen`, with the reason, if none of the suites `every` uses a changed file: who knows what it is good for?"""
    if changed is None:
        return dict.fromkeys(chosen, "a file is gone")
    r = subprocess.run(["git", "--no-optional-locks", "-C", root, "ls-files", "-z", "--cached", "--others", "--exclude-standard"], capture_output=True, text=True, check=True)
    reach, changed = Reach(root, [f for f in r.stdout.split("\0") if f]), set(changed)
    out, found = {}, set()
    for suite, path in {**(every or {}), **chosen}.items():
        mine = str(Path(path).resolve().relative_to(Path(root).resolve()))
        hits = changed & reach.closure(mine)
        found |= hits
        if suite not in chosen:
            continue
        if CLOSED.search(mine) and changed:
            out[suite] = "nobody looks into it"
        elif hits:
            out[suite] = min(hits, key=lambda f: (f != mine, f))
    lost = sorted(f for f in changed - found if not (f.endswith((".md", ".txt", ".png", ".svg", ".html")) or Path(f).name in (".gitignore", "LICENSE") or re.fullmatch(r"tools/test_\w+\.py", f)))
    return dict.fromkeys(chosen, f"no suite uses {lost[0]}?") if lost else out


# -- how long did it take last time? ----------------------------------------------------------------------------------------

def history_file():
    return Path(os.environ.get("EVIS_TEST_HISTORY") or Path.home() / ".cache/evis-test/history.json")


@contextlib.contextmanager
def history():
    """{tier: {suite: seconds}} of this machine, for all checkouts. Changes are written back. What is no time is left out: it would stop everybody's tests."""
    path = history_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            known = json.loads(path.read_text())
        except (OSError, ValueError, RecursionError):
            known = {}
        times = {tier: some for tier, some in known.items() if isinstance(some, dict)} if isinstance(known, dict) else {}
        known = {tier: {k: s for k, s in some.items() if type(s) in (int, float) and 0 <= s < sys.float_info.max} for tier, some in times.items()}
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
                before.update({f"{r['shard_of']}.{r['class']}.{t} {r['note']}".strip(): x for t, x in r.pop("each", {}).items()})
    return rows


def timed(c):
    """The name under which the history has the time of (name, file, arguments, note)"""
    return f"{c[0]} {c[3]}".strip()


def slowest_first(chosen, before):
    """The order in which the suites start. Those that nobody has timed come first: they may be the longest."""
    return sorted(chosen, key=lambda c: -before.get(timed(c), float("inf")))


def side_by_side(jobs, workers, suites):
    """How many suites run at once. Together they never get more than `workers`."""
    return max(1, min(workers, suites, MOST_JOBS)) if jobs == "auto" else jobs


def leaderboard(rows, tier, wall):
    lines = [f"{'suite':34}{'seconds':>9}{'share':>7}  {'last time':>10} {'':8} {'tests':>6}  result"]
    total = sum(r["seconds"] for r in rows) or 1
    for r in sorted(rows, key=lambda r: -r["seconds"]):
        change = f"(x{r['seconds'] / r['before']:.2f})" if r.get("before") else ""
        lines.append(f"{r['suite']:34}{r['seconds']:9.1f}{r['seconds'] / total:7.0%}  {(format(r['before'], '.1f') + ' ->') if r.get('before') else 'new':>10} {change:8} {r['tests'] if r['tests'] is not None else '-':>6}  {r['status']}"
                     + (f", {r['skipped']} skipped" if r["skipped"] else "") + (" SLOWER" if r.get("slower") else "") + (f"  [{r['note']}]" if r["note"] else ""))
    every, bad = ({r.get("shard_of", r["suite"]) for r in some} for some in (rows, [r for r in rows if r["status"] != "ok"]))
    lines.append(f"{'all':34}{total:9.1f}         {wall:.1f} s on the clock, tier {tier}, {len(every) - len(bad)} of {len(every)} suites passed")
    return "\n".join(lines)


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tier = p.add_mutually_exclusive_group()
    tier.add_argument("--fast", action="store_true")
    tier.add_argument("--full", action="store_true")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=int(os.environ.get("EVIS_WORKERS") or 1))
    p.add_argument("--jobs", type=lambda x: x if x == "auto" else int(x), default=1, metavar="J|auto")
    p.add_argument("--suite", nargs="+", action="extend", default=[], metavar="NAME")
    p.add_argument("--changed", nargs="?", const="HEAD", metavar="REF")
    p.add_argument("--timeout", type=float)
    p.add_argument("--by-class", action="store_true")
    p.add_argument("--no-shard", action="store_true")
    p.add_argument("--list", action="store_true")
    a = p.parse_args(argv)
    if a.workers < 1 or a.jobs != "auto" and not 1 <= a.jobs <= a.workers:
        p.error("one worker at least, and not more jobs than workers")
    tier, chosen, untouched = "fast" if a.fast else "full", suites(a.suite), []
    for problem in stale(suites()):
        print(f"evis_test.py: {problem}", file=sys.stderr)
    if a.changed:
        start, changed = time.monotonic(), changed_files(a.changed, ROOT)
        why = affected(chosen, changed, ROOT, suites())
        untouched, chosen = [s for s in chosen if s not in why], {s: f for s, f in chosen.items() if s in why}
        print(f"different from {a.changed}: {'?' if changed is None else len(changed)} files. {len(chosen)} of {len(chosen) + len(untouched)} suites can see that ({time.monotonic() - start:.1f} s to find out)")
        print("".join(f"  {s:34} {x}\n" for s, x in why.items()), end="", flush=True)
        if not chosen:
            return 0
    if a.by_class:
        chosen = [(f"{s}.{c}" if c else s, f, (c,) if c else (), "") for s, f in chosen.items() for c in classes(f) or [None]]
    else:
        chosen = [(s, f, *selection(s, f, tier)) for s, f in chosen.items()]
    with history() as known:
        before = dict(known.get(tier, {}))
    if a.list:
        for c in chosen:
            print(f"{c[0]:34} {c[3] or 'whole'}")
        return 0
    left_out = [s for s, _, args, _ in chosen if args is None and not a.suite]
    chosen = [(s, f, args or (), note if args is not None else "asked for by name") for s, f, args, note in chosen if s not in left_out]
    if not chosen:
        if a.changed:
            print(f"Nothing of them is in this tier: {', '.join(left_out)}")
            return 0
        raise SystemExit("no suites")
    logs = ROOT / "target/evis-test" / tier
    logs.mkdir(parents=True, exist_ok=True)
    start, say, shards, whole = time.monotonic(), threading.Lock(), {}, {}
    with tempfile.TemporaryDirectory(prefix="fresh-", dir=logs.parent) as empty:
        fresh = Path(empty) if a.fresh else None
        if (most := side_by_side(a.jobs, a.workers, a.workers)) > 1 and not (a.no_shard or a.by_class):
            chosen, shards, whole = apart(chosen, before, environment(tier, a.workers, fresh), most)
        a.jobs = side_by_side(a.jobs, a.workers, len(chosen))
        env = environment(tier, max(1, a.workers // a.jobs), fresh)

        def one(item):
            shard = shards.get(item[0])
            last = max((before[k] for k in (timed(item), *([timed((f"{shard[0]}.{shard[1]}", *item[1:]))] if shard else ())) if k in before), default=None)  # the parts of a class are cut in another way each time
            if last is None and shard:
                last = before.get(timed((shard[0], *item[1:])))  # a shard that is new here may take as long as all of them did
            r = run(*item, {**env, **(shard[3] if shard else {})}, a.timeout or patience(tier, item[3], last), logs)
            if shard:
                count_shard(r, shard)
                if TIMES in item[2]:
                    r["each"] = {**{x.rsplit(".", 1)[-1]: 0.0 for x in item[2] if x != TIMES}, **each_test(Path(r["log"]).read_text(encoding="utf-8", errors="replace"))}  # it leaves out what took no time
            with say:
                print(f"{r['suite']:34}{r['seconds']:9.1f} s  {r['status']}", flush=True)
            return r

        with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
            rows = list(pool.map(one, slowest_first(chosen, before)))
        said = put_together(rows)
        rows = compare(rows, tier)
    wall = time.monotonic() - start
    print("\n" + "\n".join([leaderboard(rows, tier, wall), *said, *(f"{s} stays in one piece: {why}" for s, why in whole.items())]))
    if left_out:
        print(f"Not in the fast tier, so not run: {', '.join(left_out)}")
    if untouched:
        print(f"Cannot see the change, so not run: {', '.join(untouched)}")
    (logs / "results.json").write_text(json.dumps({"tier": tier, "workers": a.workers, "jobs": a.jobs, "fresh": a.fresh, "left_out": left_out, "changed": a.changed, "untouched": untouched, "whole": whole, "wall": round(wall, 1), "suites": rows}, indent=1) + "\n")
    for r in rows:
        if r["status"] != "ok":
            tail = Path(r["log"]).read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
            print(f"\n-- {r['suite']}: {r['status']}, see {r['log']}\n" + "\n".join(x[:300] for x in tail))
    return int(any(r["status"] != "ok" for r in rows))


if __name__ == "__main__":
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        if signal.getsignal(s) != signal.SIG_IGN:  # nohup
            signal.signal(s, stop_all)
    sys.exit(main(sys.argv[1:]))
