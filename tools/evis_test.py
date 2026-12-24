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
    --list         only say what would run

The fast tier leaves out whole suites whose quickest part takes too long. It names them at the end, and --suite NAME runs them anyway.

The suite that took longest the last time starts first, and before it those that nobody has timed yet. So the long ones do not run alone at the end.

--changed follows from every suite what it imports and which files and folders its text names, and takes those that reach a changed file (`Reach`). That is
for the inner loop. It cannot see a name that is put together while a suite runs, so before a merge run everything. If it is not sure what a file is good for,
it runs everything, and it says which suites it left out.

A suite is a file tools/test_evis_*.py or tools/test_pare_*.py and runs in a process of its own. It is told the tier in EVIS_TEST_TIER
(fast or full), the workers in EVIS_WORKERS (and PARE_WORKERS, PARE_JOBS, CARGO_BUILD_JOBS), and EVIS_PROOF_CACHE is passed on as it is. A
suite that reads EVIS_TEST_TIER chooses its own tests. For the big ones that do not read it yet, FAST below names the classes of the fast tier.

The table at the end is sorted by time and compares with the last passed run of the same suite in the same tier on this machine. The
return code is 0 only if every suite ran to its end and passed. A suite that hits the time limit is not a passed suite.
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
CLOSED = re.compile("|".join(("val" + "[3-9]", "seal" + "ed")), re.I)  # files with this in their path are not opened to see what they use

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


def slowest_first(chosen, before):
    """The order in which the suites start. Those that nobody has timed come first: they may be the longest."""
    return sorted(chosen, key=lambda c: -before.get(f"{c[0]} {c[3]}".strip(), float("inf")))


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
    p.add_argument("--jobs", type=lambda x: x if x == "auto" else int(x), default=1, metavar="J|auto")
    p.add_argument("--suite", nargs="+", action="extend", default=[], metavar="NAME")
    p.add_argument("--changed", nargs="?", const="HEAD", metavar="REF")
    p.add_argument("--timeout", type=float)
    p.add_argument("--by-class", action="store_true")
    p.add_argument("--list", action="store_true")
    a = p.parse_args(argv)
    if a.workers < 1 or a.jobs != "auto" and not 1 <= a.jobs <= a.workers:
        p.error("one worker at least, and not more jobs than workers")
    tier, chosen, untouched = "fast" if a.fast else "full", suites(a.suite), []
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
    if a.list:
        for name, _, _, note in chosen:
            print(f"{name:34} {note or 'whole'}")
        return 0
    left_out = [s for s, _, args, _ in chosen if args is None and not a.suite]
    chosen = [(s, f, args or (), note if args is not None else "asked for by name") for s, f, args, note in chosen if s not in left_out]
    if not chosen:
        if a.changed:
            print(f"Nothing of them is in this tier: {', '.join(left_out)}")
            return 0
        raise SystemExit("no suites")
    a.jobs = side_by_side(a.jobs, a.workers, len(chosen))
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
            rows = compare(list(pool.map(one, slowest_first(chosen, before))), tier)
    wall = time.monotonic() - start
    print("\n" + leaderboard(rows, tier, wall))
    if left_out:
        print(f"Not in the fast tier, so not run: {', '.join(left_out)}")
    if untouched:
        print(f"Cannot see the change, so not run: {', '.join(untouched)}")
    (logs / "results.json").write_text(json.dumps({"tier": tier, "workers": a.workers, "jobs": a.jobs, "fresh": a.fresh, "left_out": left_out, "changed": a.changed, "untouched": untouched, "wall": round(wall, 1), "suites": rows}, indent=1) + "\n")
    for r in rows:
        if r["status"] != "ok":
            tail = Path(r["log"]).read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
            print(f"\n-- {r['suite']}: {r['status']}, see {r['log']}\n" + "\n".join(x[:300] for x in tail))
    return int(any(r["status"] != "ok" for r in rows))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
