"""Cold planning of a few Dev-84 programs, with and without the Rust paths, and where the seconds go that no solver takes.

    python3 -B tools/evis_accel/plan_bench.py prepare --plugin libevis.so [--only a,b]   what a planner sees of these programs, kept in target/wc/<split>
    python3 -B tools/evis_accel/plan_bench.py run --symex 0 --split train --out DIR      one cold plan. Several of these can run side by side
        --sample          look at the stack of every process every 5 ms of its own CPU time (SIGPROF, so nothing slows down as under cProfile)
        --workers N       as for plan.py
    python3 -B tools/evis_accel/plan_bench.py show DIR ...                               the seconds of such runs by what they are spent on
    python3 -B tools/evis_accel/plan_bench.py same A/plan.json B/plan.json               do two plans say the same? Proof ids, hashes over them and times do not count

Cold means: another copy of tools/ and llvm-plugin/ for each run, so that nothing lies below its target/, and a new EVIS_PROOF_CACHE. A copy has no
tools/pare_bench, which no planner loads.
"""
import argparse
import atexit
import collections
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
WORK = ROOT / "target/wc"
STRAGGLERS = "base32,hex,cgmath_scene,adler2,csv_core,crc_frames"
STEP = 0.005

CHILD = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("plan_bench", {here!r})
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
bench.sample({folder!r})
sys.path.insert(0, "tools")
from evis_opt import plan
sys.exit(plan.main(sys.argv[1:]))
"""

WORKER = """
import sys
if any("forkserver" in x for x in sys.orig_argv):
    import importlib.util
    spec = importlib.util.spec_from_file_location("plan_bench", {here!r})
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    bench.sample({folder!r})
"""


# -- looking at the stack -----------------------------------------------------------------------------------------------------

def sample(folder):
    """From now on, in this process and in all that it forks. Each writes lines `seconds<TAB>frame;frame;...` with the innermost frame last."""
    if not folder:
        return
    counts, state = collections.Counter(), {"pid": os.getpid(), "n": 0, "last": 0.0}
    names = {}

    def flush():
        nonlocal counts
        rows, counts = counts, collections.Counter()  # `look` can come in between
        if rows:
            with open(f"{folder}/{state['pid']}.stacks", "a") as f:
                f.write("".join(f"{n:.4f}\t{s}\n" for s, n in rows.items()))

    def look(_, frame):
        stack = []
        while frame is not None:
            c = frame.f_code
            if (name := names.get(c)) is None:
                name = names[c] = f"{Path(c.co_filename).stem if '/site-packages/' not in c.co_filename else 'site:' + Path(c.co_filename).stem}:{c.co_name}"
            stack.append(name)
            frame = frame.f_back
        # A call into a library that takes a second gets one look at its end, not 200. So each counts for the time since the last one.
        now = time.process_time()
        counts[";".join(reversed(stack))] += now - state["last"]
        state["last"] = now
        state["n"] += 1
        if state["n"] % 40 == 0:
            flush()

    def start():
        nonlocal counts
        counts = collections.Counter()
        state.update(pid=os.getpid(), n=0, last=time.process_time())
        signal.signal(signal.SIGPROF, look)
        signal.setitimer(signal.ITIMER_PROF, STEP, STEP)

    def stop():
        signal.setitimer(signal.ITIMER_PROF, 0)  # Python takes its handlers away before it ends, and the signal would kill it
        flush()
    start()
    os.register_at_fork(after_in_child=start)
    atexit.register(stop)


# (group, modules, functions): the first one counts that has a frame of the stack, in the order of this table. Before it, `group` looks for solvers and JSON.
KINDS = (
    ("a  rules against this processor (check_instructions)", (), ("model_check:check_instructions", "smt_emit:check_instructions")),
    ("b  terms -> text, symbols, numbers, GF(2) identities", ("fast_reject", "cuts"), ("solver:query", "solver:lines", "solver:as_text", "solver:__call__", "solver:run", "solver:subterms", "solver:_compile", "smt_emit:query", "smt_emit:lines",
                                                              "smt_emit:__call__", "smt_emit:run", "inductive:affine_zero", "inductive:require_affine", "inductive:affine_queries", "smt_emit:affine_zero")),
    ("a  symbolic execution of x86, with the terms it makes", ("x86sem", "machine"), ("inductive:paths", "inductive:step", "inductive:run")),
    ("b  other terms of Z3 (specifications, simplify)", ("site:z3", "site:z3core", "site:z3types", "solver", "smt_emit", "inductive"), ()),
    ("c  Layer 1: contracts, laws, guesses, without solving", ("verify", "terms", "region", "laws", "hacks", "acyclic_hacks", "recognize", "fingerprint", "schema", "solvers", "canon_smt2", "smt_cache", "proof_cache", "blackboard", "summaries",
                                                               "noundef_gate", "float_laws", "planner", "prefix_xor"), ()),
)


def group(stack):
    """What a stack is counted for. A call into a library is seen when it comes back, so it counts for the function in Python around it, and `Check` of z3-py for its caller."""
    own = stack[-2] if stack[-1] == "site:z3core:Check" and len(stack) > 1 else stack[-1]
    before = stack[-2] if len(stack) > 1 else ""
    if own.startswith("site:z3core:Z3_solver") or own in ("solvers:enough", "solvers:_measured") or own == "enum:__call__" and before.startswith(("solvers:", "proofs:ask", "prefix_xor:ask")):
        return "   solving in this process (Bitwuzla and Z3 as libraries)"
    if own.startswith(("decoder:", "encoder:")):
        return "d  JSON"
    frames, modules = set(stack), {x.rpartition(":")[0] for x in stack}
    return next((name for name, mods, funcs in KINDS if modules.intersection(mods) or frames.intersection(funcs)), "d  other: files, digests, start of processes")


# -- runs ---------------------------------------------------------------------------------------------------------------------

def prepare(a):
    sys.path.insert(0, str(ROOT / "tools"))
    from evis_bench import dev84, dev84_cache as dc
    args = dev84.arguments(["--plugin", str(a.plugin), "--only", a.only, "--steps", "survey", "--wall-only", "--workers", str(a.workers)])
    chosen = dev84.choose(args.splits.split(","), args.only.split(","))
    with dc.Cache() as cache:
        run = dev84.Run(cache, args, chosen)
        run.preflight()
        run.survey()
        for (split, flavour), (contracts, lowered) in run.surveys.items():
            out = a.to / split
            if out.exists():
                raise SystemExit(f"{out} exists")
            dc.part_of_survey(contracts, lowered[run.plugins[0]], cache.modules(split, flavour), run.arm(split).only, out)
            print(out)


def cpu(pid):
    """{pid: (what it is, CPU seconds)} of a process and all below it that live now"""
    rows, below = {}, collections.defaultdict(list)
    tick = os.sysconf("SC_CLK_TCK")
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                x = (p / "stat").read_text()
                name, rest = x[x.index("(") + 1:x.rindex(")")], x[x.rindex(")") + 2:].split()
                below[int(rest[1])].append(int(p.name))
                rows[int(p.name)] = name, (int(rest[11]) + int(rest[12])) / tick
            except (OSError, ValueError):
                pass
    out, todo = {}, [pid]
    while todo:
        p = todo.pop()
        if p in rows:
            out[p] = rows[p]
            todo += below[p]
    return out


def what(pid, name, known={}):
    """Solver children are `python -c` with a script of solver.py, so the name does not say it."""
    if pid not in known:
        try:
            line = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            line = b""
        kind = name
        if name.startswith("python"):
            kind = "planner" if b"plan_bench" in line else "bitwuzla" if b"bitwuzla" in line and b"def solve_bz" in line else "z3/yices host" if b"_YicesProc" in line else "proof workers" if b"forkserver" in line else name
        known[pid] = kind
    return known[pid]


def run(a):
    out = a.out.resolve()
    if out.exists():
        raise SystemExit(f"{out} exists")
    tree = out / "tree"
    (out / "stacks").mkdir(parents=True)
    tree.mkdir()
    skip = shutil.ignore_patterns("pare_bench", "__pycache__", "*_src", "test_*")
    for d in ("tools", "llvm-plugin"):
        shutil.copytree(a.tree / d, tree / d, ignore=skip)
    if a.library:
        (tree / "target/evis_accel").mkdir(parents=True)
        shutil.copy2(a.library, tree / "target/evis_accel/libevis_accel.so")
    env = {**os.environ, "EVIS_PROOF_CACHE": str(out / "cache"), "EVIS_FRESH": "1", "EVIS_PLUGIN": str(a.plugin.resolve()), "EVIS_RUST_SYMEX": a.symex,
           **dict.fromkeys(("EVIS_WORKERS", "PARE_WORKERS", "PARE_JOBS"), str(a.workers))}
    child = CHILD.format(here=str(HERE), folder=str(out / "stacks") if a.sample else "")
    if a.sample:  # the workers that prove blocks come from a forkserver, which is a new Python and no copy of the planner
        (out / "site").mkdir()
        (out / "site/sitecustomize.py").write_text(WORKER.format(here=str(HERE), folder=str(out / "stacks")))
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(out / "site"), env.get("PYTHONPATH"))))
    data = a.data / a.split
    if a.answers:
        (out / "cache").mkdir(mode=0o700)
        subprocess.run([sys.executable, "-c", "import sqlite3, sys; sqlite3.connect(sys.argv[1]).backup(sqlite3.connect(sys.argv[2]))", a.answers / "smt_v1.sqlite3", out / "cache/smt_v1.sqlite3"], check=True)
        shutil.copytree(a.answers / "blobs", out / "cache/blobs", copy_function=os.link)  # the texts, which nobody writes to. Without them no row counts
    began, seen = time.monotonic(), {}
    with open(out / "log", "w") as log:
        p = subprocess.Popen([sys.executable, "-B", "-c", child, data / "contracts", data / "survey", out / "plan.json", "--workers", str(a.workers)], cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while p.poll() is None:
            for pid, (name, seconds) in cpu(p.pid).items():
                seen[pid] = what(pid, name), seconds
            if a.limit and time.monotonic() - began > a.limit:
                os.killpg(p.pid, signal.SIGKILL)
                print(f"stopped after {a.limit} s", file=sys.stderr)
            time.sleep(0.1)
    wall, total = time.monotonic() - began, collections.Counter()
    for kind, seconds in seen.values():
        total[kind] += seconds
    row = {"split": a.split, "symex": a.symex, "workers": a.workers, "wall": round(wall, 2), "code": p.returncode, "cpu": {k: round(v, 2) for k, v in total.most_common() if v >= 0.05}, **solving(out / "cache")}
    (out / "run.json").write_text(json.dumps(row, indent=1) + "\n")
    print(json.dumps(row))
    return p.returncode


def solving(cache):
    """Milliseconds of both solvers as the cache of this run has them. Of a question both are asked at once, so the longer time is what it took."""
    import sqlite3
    f = cache / "smt_v1.sqlite3"
    if not f.exists():
        return {}
    with sqlite3.connect(f) as db:
        tables = [t for t, in db.execute("select name from sqlite_master where type='table'")]
        for t in tables:
            names = [r[1] for r in db.execute(f"pragma table_info({t})")]
            ms = [n for n in names if n.endswith("ms")]
            if len(ms) == 2:
                n, longest = db.execute(f"select count(*), sum(max({ms[0]}, {ms[1]})) from {t}").fetchone()
                return {"queries": n, "solver_seconds": round((longest or 0) / 1000, 2)}
    return {}


def show(a):
    total, z3py, ours, own, inside, groups, by = 0, 0, collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
    for d in a.runs:
        for f in (d / "stacks").glob("*.stacks"):
            for line in open(f):
                n, stack = line.rstrip("\n").split("\t")
                n, stack = float(n), stack.split(";")
                total += n
                own[stack[-1]] += n
                z3py += n * stack[-1].startswith("site:z3")
                ours[next((x for x in reversed(stack) if not x.startswith("site:")), "?")] += n
                for x in set(stack):
                    inside[x] += n
                if a.under:
                    if a.under in stack:
                        at = len(stack) - 1 - stack[::-1].index(a.under)
                        for x in set(stack[at + 1:]):
                            by[a.under][x] += n
                groups[group(stack)] += n
    s = lambda n: f"{n:8.1f} s {n / max(1, total):6.1%}"  # noqa: E731
    print(f"{total:.1f} s of CPU time in the planner and the workers that prove blocks")
    print(f"{s(z3py)}  in the Python binding of Z3 and what it calls")
    for title, rows in (("by kind", groups), ("own time", own), ("own time, and that of libraries for whoever of us called them", ours), ("with all it calls", inside), *((f"under {k}", v) for k, v in by.items())):
        print(f"\n{title}")
        for name, n in rows.most_common(a.top):
            print(f"  {s(n)}  {name}")


def plain(plan):
    """A plan without what differs from run to run: ids of proofs, hashes over those, and times"""
    if isinstance(plan, dict):
        return {k: plain(v) for k, v in plan.items() if k not in ("proof", "sha256", "seconds", "elapsed_ms", "hmac", "signature", "created", "plan_sha256")}
    return [plain(x) for x in plan] if isinstance(plan, list) else plan


def same(a):
    x, y = (json.loads(p.read_text()) for p in a.plans)
    good = plain(x) == plain(y)
    print(f"{'the same' if good else 'DIFFERENT'}: {a.plans[0]} {a.plans[1]}")
    return 0 if good else 1


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--plugin", type=Path, default=ROOT / "target/evis/libevis.so"), q.add_argument("--only", default=STRAGGLERS)
    q.add_argument("--to", type=Path, default=WORK), q.add_argument("--workers", type=int, default=2)
    q = sub.add_parser("run")
    q.add_argument("--split", required=True), q.add_argument("--symex", choices=("0", "1", "verify"), required=True), q.add_argument("--out", type=Path, required=True)
    q.add_argument("--plugin", type=Path, default=ROOT / "target/evis/libevis.so"), q.add_argument("--workers", type=int, default=2)
    q.add_argument("--data", type=Path, default=WORK), q.add_argument("--tree", type=Path, default=ROOT), q.add_argument("--sample", action="store_true")
    q.add_argument("--answers", type=Path, help="the cache folder of an earlier run: the solvers are not asked again what is in there, and what is left is the time of everything else")
    q.add_argument("--limit", type=float, default=0, help="stop after so many seconds")
    q.add_argument("--library", type=Path, help="this libevis_accel.so, instead of one that the run builds")
    q = sub.add_parser("show")
    q.add_argument("runs", type=Path, nargs="+"), q.add_argument("--top", type=int, default=45), q.add_argument("--under", help="also what this function calls")
    q = sub.add_parser("same")
    q.add_argument("plans", type=Path, nargs=2)
    a = p.parse_args(argv)
    return {"prepare": prepare, "run": run, "show": show, "same": same}[a.what](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
