"""Layer-1 discovery on a small slice of hot Train regions, with and without the native accelerator.

    python3 -B tools/evis_accel/bench.py pick PROFILE.json          choose the slice from a Train profile.json of runtime_bench.py
    python3 -B tools/evis_accel/bench.py run --out A.json           discovery on the slice, pure Python
    python3 -B tools/evis_accel/bench.py run --accel --out B.json   the same with evis_accel.install()
    python3 -B tools/evis_accel/bench.py run --remember             pure Python with a memory for laws.Reader.size (remember.py)
    python3 -B tools/evis_accel/bench.py run --profile P.prof       under cProfile
    python3 -B tools/evis_accel/bench.py run --sample --out A.json  with a look at the stack every 4 ms
    python3 -B tools/evis_accel/bench.py sampled A.json ...         where those looks found it, added up
    python3 -B tools/evis_accel/bench.py show P.prof ...            the top functions of such profiles, added up
    python3 -B tools/evis_accel/bench.py turns --rounds N           Python, cache and Rust take turns on the slice, region by region (--modes)
        --part i/n     only this part of the slice, so that n of them can run side by side
        --most S       only regions that took at most S CPU seconds in costs.json
        --least S      only regions that took more
    python3 -B tools/evis_accel/bench.py micro                      the replaced functions alone, on the same calls
    python3 -B tools/evis_accel/bench.py parity                     does the accelerator take exactly the same steps? (tape.py)
    python3 -B tools/evis_accel/bench.py same A.json B.json         do two runs say the same about every region?

Every region runs as in runtime_bench.py --fresh: census.discover_region, 20 s per plug-in, an empty proof cache, what
pare-scan saw if it is built. Solver time is taken around the calls that hand a question to Bitwuzla or Z3, and around the
building of solver terms; everything else is CPython.
"""
import argparse
import cProfile
import collections
import ctypes
import gc
import json
import multiprocessing
import os
import pstats
import random
import signal
import sys
import tempfile
import time
from pathlib import Path

ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
WORK = ROOT / "target/d13"
SLICE = WORK / "slice.json"
PER_WORKLOAD = 3
BUDGET = 20

from pare_contract import census, hacks, proof_cache, region as regions_, scan, solvers  # noqa: E402

census.BUDGET = BUDGET


def pick(path):
    """The three hottest regions with a contract of each Train workload."""
    p, chosen = json.loads(Path(path).read_text()), {}
    for name, w in p["workloads"].items():
        total, mine = max(1, sum(c[-1] for c in w["cells"])), collections.Counter()
        for *_, keys, inside, _, n in w["cells"]:
            for k in (*keys, *inside):
                mine[k] += 100 * n / total
        able = [(k, v) for k, v in mine.most_common() if p["regions"][k]["state"] != "declined"]
        for k, v in able[:PER_WORKLOAD]:
            chosen.setdefault(k, [0, name])
            chosen[k][0] = max(chosen[k][0], v)
    seen, out = set(), []
    for k, (share, name) in sorted(chosen.items(), key=lambda x: -x[1][0]):
        e = p["regions"][k]
        d = regions_.RegionContract(e["contract"]).digest
        if d not in seen:
            seen.add(d)
            out.append({"key": k, "workload": name, "share": round(share, 2), "digest": d, "contract": e["contract"], "near": e["near"]})
    out.sort(key=lambda e: len(e["near"]))  # as runtime_bench.py does
    WORK.mkdir(parents=True, exist_ok=True)
    SLICE.write_text(json.dumps(out))
    print(f"{len(out)} regions from {len({e['workload'] for e in out})} workloads")


def part(work, which):
    """Part i of n ("i/n"), each about as much work, from the CPU seconds of an earlier run in costs.json."""
    i, n = map(int, which.split("/"))
    costs = json.loads((WORK / "costs.json").read_text()) if (WORK / "costs.json").exists() else {}
    loads, mine = [0.0] * n, set()
    for e in sorted(work, key=lambda e: -costs.get(e["key"], 1)):
        j = loads.index(min(loads))
        loads[j] += costs.get(e["key"], 1)
        if j == i:
            mine.add(e["key"])
    return [e for e in work if e["key"] in mine]


def load(which="0/1", most=None, least=None):
    out = json.loads(SLICE.read_text())
    if most or least:
        costs = json.loads((WORK / "costs.json").read_text())
        out = [e for e in out if (least or 0) < costs[e["key"]] <= (most or float("inf"))]
    out = part(out, which)
    seen = {}
    if scan.available():
        tag = which.replace("/", "of")
        given = WORK / f"scan_input_{tag}.jsonl"
        given.write_text("".join(json.dumps(e["contract"]) + "\n" for e in out))
        seen = scan.scan([given], WORK / f"scan_results_{tag}.jsonl", 1)
    for e in out:
        e["seen"] = seen.get(e["digest"])
    return out


class Clock:
    """CPU seconds inside the solvers, and inside the calls that build solver terms."""

    def __init__(self):
        self.solve = self.build = 0.0
        self.calls = 0

    def around(self, cls, name, what):
        inner = getattr(cls, name)

        def timed(*a, **k):
            start = time.process_time()
            try:
                return inner(*a, **k)
            finally:
                setattr(self, what, getattr(self, what) + time.process_time() - start)
                self.calls += what == "solve"
        setattr(cls, name, timed)

    def install(self):
        for cls in (solvers.InBitwuzla, solvers.InZ3):
            self.around(cls, "check", "solve")
        self.around(solvers.InBitwuzla, "core", "solve")
        self.around(solvers.Session, "_terms", "build")
        return self


CLOCK = Clock()
GROUPS = (  # the first of these that is anywhere on the stack gets the sample
    ("solver: Bitwuzla and Z3 deciding", {"check:solvers", "core:solvers"}),
    ("solver: building their terms", {"_terms:solvers"}),
    ("size: counting operations (laws.Reader.size)", {"size:laws"}),
    ("samples: falsified, truth, column", {"falsified:__init__", "truth:__init__", "where:__init__", "column:__init__", "supply:__init__", "push:__init__", "falsified:verify", "truth:terms", "where:terms", "column:terms", "breed:terms"}),
    ("rebuild: replace and rewrite terms", {"rebuild:terms"}),
    ("literals: split hypotheses", {"_literals:verify"}),
    ("truth tables", {"by_truth_table:verify"}),
    ("symbols, large, more_than, closure", {"symbols:terms", "large:terms", "more_than:terms", "closure:terms"}),
    ("fingerprint (float laws)", {f"{f}:fingerprint" for f in ("_repair", "_choose")}),
    ("json", {"encode:encoder", "decode:decoder", "iterencode:encoder"}),
    ("schema.validate", {"validate:schema"}),
    ("building terms, elsewhere", {"apply:terms", "_raw:terms", "eq:terms", "inv:terms", "ite:terms", "no_poison:terms", "and_:terms", "or_:terms", "add:terms", "sub:terms", "ext:terms"}),
)


class Sampler:
    """Where the CPU time goes, looked up every few ms. Unlike cProfile it does not make small functions look expensive."""

    def __init__(self, every=0.004):
        self.every, self.own, self.below, self.groups, self.n = every, collections.Counter(), collections.Counter(), collections.Counter(), 0

    def look(self, _, frame):
        names, first = set(), None
        while frame is not None:
            c = frame.f_code
            name = f"{c.co_name}:{Path(c.co_filename).stem}"
            first = first or name
            names.add(name)
            frame = frame.f_back
        self.n += 1
        self.own[first] += 1
        self.below.update(names)
        self.groups[next((g for g, of in GROUPS if names & of), "everything else")] += 1

    def __enter__(self):
        signal.signal(signal.SIGPROF, self.look)
        signal.setitimer(signal.ITIMER_PROF, self.every, self.every)
        return self

    def __exit__(self, *_):
        signal.setitimer(signal.ITIMER_PROF, 0)

    def words(self):
        return {"samples": self.n, "groups": self.groups, "own": self.own, "below": self.below}


def sampled(files):
    """The samples of several parts added up."""
    total = {k: collections.Counter() for k in ("groups", "own", "below")}
    for f in files:
        x = json.loads(Path(f).read_text())["samples"]
        for k, c in total.items():
            c.update(x[k])
    n = sum(total["groups"].values())
    python = sum(v for k, v in total["groups"].items() if not k.startswith("solver"))
    print(f"{python} samples in CPython. Looks during one solver call count as one, so for the solvers only the clocks are right.")
    for k, v in total["groups"].most_common():
        if not k.startswith("solver"):
            print(f"  {100 * v / python:5.1f}% of CPython  {k}")
    for k in ("own", "below"):
        print({"own": "in the function itself", "below": "in it and what it calls"}[k])
        for name, v in total[k].most_common(26):
            print(f"  {100 * v / n:5.1f}%  {name}")


def one(e):
    """(what is said about the region, CPU s, s in solvers, s building solver terms)"""
    start, solve, build = time.process_time(), CLOCK.solve, CLOCK.build
    row = census.discover_region(e["contract"], e["near"], e["seen"])
    return row, time.process_time() - start, CLOCK.solve - solve, CLOCK.build - build


def steady():
    """The state of a worker of census.in_processes."""
    hacks.everything()
    proof_cache.checker()
    gc.freeze()
    gc.set_threshold(100000, 20, 100)


def words(row):
    """Everything a row says except how long it took."""
    return {k: v for k, v in row.items() if k != "seconds"}


def level(row):
    return census.verdict(row)[0] if row["sound"] else "not proved"


def summary(rows):
    explained = [r for r in rows if level(r) in census.EXPLAINED]
    return {"regions": len(rows), "sound": sum(r["sound"] for r in rows), "explained": len(explained), "firm": sum(not census.leans_on_one_case(r) for r in explained),
            "proofs": sum(len(r["proofs"]) for r in rows), "over": sum(bool(r["over"]) for r in rows), "errors": sum(len(r["errors"]) for r in rows)}


def run(a):
    work = load(a.part, a.most, a.least)
    if a.accel:
        import evis_accel
        evis_accel.install()
    if a.remember:
        from evis_accel import remember
        remember.install()
    CLOCK.install()
    steady()
    prof = cProfile.Profile() if a.profile else None
    rows, cpu = [], []
    with tempfile.TemporaryDirectory(prefix="proofs-", dir=WORK) as empty:
        os.environ["PARE_CONTRACT_CACHE"] = empty
        wall, start = time.monotonic(), time.process_time()
        sampler = Sampler().__enter__() if a.sample else None
        for e in work:
            if prof:
                prof.enable()
            row, *t = one(e)
            if prof:
                prof.disable()
            rows.append(words(row))
            cpu.append([round(x, 4) for x in t])
        if sampler:
            sampler.__exit__()
        wall, total = time.monotonic() - wall, time.process_time() - start
    out = {**summary(rows), "wall": round(wall, 2), "cpu": round(total, 2), "solve": round(CLOCK.solve, 2), "build": round(CLOCK.build, 2),
           "python": round(total - CLOCK.solve - CLOCK.build, 2), "questions": CLOCK.calls}
    print(json.dumps(out))
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": out, "samples": sampler and sampler.words(), "rows": {e["key"]: r for e, r in zip(work, rows)}, "cpu": {e["key"]: t for e, t in zip(work, cpu)}}))
    if prof:
        prof.dump_stats(a.profile)


def show(files):
    """Raw profiles of all parts added up: the most expensive functions, by time of their own and by time below them."""
    s = pstats.Stats(*files)
    s.strip_dirs().sort_stats("tottime").print_stats(45)
    s.sort_stats("cumtime").print_stats(60)


def apart(fn):
    """fn() in a process of its own: what modules remember does not reach the next one."""
    here, there = multiprocessing.Pipe(False)
    p = multiprocessing.get_context("fork").Process(target=lambda: there.send(fn()))
    p.start()
    there.close()
    try:
        return here.recv()
    except EOFError:
        return "the process died"
    finally:
        p.join()


MODES = {"python": lambda _: None, "cache": lambda accel: accel.install(samples=False), "rust": lambda accel: accel.install(size=False), "both": lambda accel: accel.install()}


def turns(a):
    """The modes one after the other on every region, each in a process of its own, so that all of them see the same machine."""
    import evis_accel
    work = load(a.part, a.most, a.least)
    CLOCK.install()
    evis_accel.library()
    steady()
    modes = a.modes.split(",")
    total, other = {m: [[] for _ in range(a.rounds)] for m in modes}, {m: set() for m in modes}

    def go(e, mode, d):
        os.environ["PARE_CONTRACT_CACHE"] = f"{d}/{mode}"
        MODES[mode](evis_accel)
        wall = time.monotonic()
        row, *t = one(e)
        return words(row), (time.monotonic() - wall, *t)
    for turn in range(a.rounds):
        with tempfile.TemporaryDirectory(prefix="proofs-", dir=WORK) as d:
            for i, e in enumerate(work):
                rows = {}
                for k in range(len(modes)):
                    m = modes[(i + turn + k) % len(modes)]
                    rows[m], t = apart(lambda: go(e, m, d))
                    total[m][turn].append(t)
                for m, row in rows.items():
                    if row != rows[modes[0]]:
                        other[m].add(f"{e['key'][-70:]} {level(rows[modes[0]])} {level(row)}")
    out = {m: [[round(sum(x), 3) for x in zip(*r)] for r in rounds] for m, rounds in total.items()}
    for m, rounds in out.items():
        wall, cpu, solve, build = (sum(x) / len(rounds) for x in zip(*rounds))
        print(f"{m:7} {len(work)} regions, mean of {len(rounds)}: wall {wall:.2f} cpu {cpu:.2f} solvers {solve:.2f} build {build:.2f} cpython {cpu - solve - build:.2f}   rows that differ from {modes[0]}: {len(other[m])}", *sorted(other[m]), sep="\n    ", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps({"keys": [e["key"] for e in work], "total": total}))


def micro(a):
    """The replaced functions alone. First on the calls that discovery really makes: each region is recorded once, then replayed in Python and
    with the accelerator, so both answer the same calls. Then on made-up terms, where nothing but arithmetic is left."""
    import evis_accel
    from evis_accel import tape
    from pare_contract import laws, terms, verify
    census.BUDGET = 900
    work = load(a.part, a.most, a.least)
    evis_accel.library()
    steady()

    def go(e, how, known, d):
        os.environ["PARE_CONTRACT_CACHE"] = f"{d}/{how}"
        t, spent, calls, inside = tape.Tape(), collections.Counter(), collections.Counter(), []
        t.steps = known
        if how == "both":
            evis_accel.install()

        def timed(fn, group):
            def call(*x, **k):
                if inside:  # part of a call that is timed already
                    return fn(*x, **k)
                inside.append(1)
                calls[group] += 1
                start = time.perf_counter()
                try:
                    return fn(*x, **k)
                finally:
                    spent[group] += time.perf_counter() - start
                    inside.pop()
            return call
        if how != "record":
            old = verify.falsified
            evis_accel._everywhere("falsified", old, timed(old, "samples"))
            for name in ("where", "truth", "column"):
                setattr(terms.Inputs, name, timed(getattr(terms.Inputs, name), "samples"))
            laws.Reader.size = timed(laws.Reader.size, "size")
        with t.running(how != "record"):
            census.discover_region(e["contract"], e["near"], e["seen"])
        return dict(spent), dict(calls), t.steps
    total = {h: [collections.Counter(), collections.Counter()] for h in ("python", "both")}
    with tempfile.TemporaryDirectory(prefix="proofs-", dir=WORK) as d:
        for i, e in enumerate(work):
            steps = apart(lambda: go(e, "record", [], d))[2]
            for how in (("python", "both"), ("both", "python"))[i % 2]:
                spent, calls, _ = apart(lambda: go(e, how, steps, d))
                total[how][0].update(spent)
                total[how][1].update(calls)
    assert total["python"][1] == total["both"][1]
    for g, n in total["python"][1].items():
        x, y = (total[h][0][g] for h in ("python", "both"))
        print(f"{g:8} {n:9} calls: {x:.3f} -> {y:.3f} s ({x / y:.2f}x), {1e6 * x / n:.2f} -> {1e6 * y / n:.2f} us each")
    evis_accel.uninstall()
    rng = random.Random(1)
    b = terms.Builder()
    pool = [b.sym(f"x{i}", 64) for i in range(8)]
    for _ in range(4000):
        op, x, y = rng.choice(("xor", "and", "or", "mul", "lin")), *rng.choices(pool[-60:], k=2)
        pool.append(b._raw(op, 64, [x, y], rng.getrandbits(64) if op == "xor" else (rng.getrandbits(64), (3, rng.getrandbits(64))) if op == "lin" else None))
    for n in (12, 100, 1000):
        rows, took = [{"*": j, **{f"x{i}": rng.getrandbits(64) for i in range(8)}} for j in range(n)], {}
        for how in ("python", "terms not sent yet", "terms known"):
            s = terms.Inputs(rows)
            if how != "python":
                evis_accel.install(size=False)
                if how != "terms known":
                    b.__dict__.pop("arena", None)
                b.samples = s
                evis_accel._of(b)
            start = time.perf_counter()
            out = [s.truth(t) for t in pool]
            took[how] = time.perf_counter() - start, out
            evis_accel.uninstall()
        assert len({tuple(o) for _, o in took.values()}) == 1
        old = took.pop("python")[0]
        print(f"4000 operators on 64 bits, {n:4} rows: {1000 * old:.1f} ms -> " + ", ".join(f"{1000 * t:.1f} ms with {how} ({old / t:.1f}x)" for how, (t, _) in took.items()))


def parity(a):
    """Every region once in Python, recorded, and once with the accelerator (--control: in Python again), answered from the tape. Both have
    to take the same steps, make the same terms with the same numbers and say the same."""
    import evis_accel
    from evis_accel import tape
    census.BUDGET = 900  # an alarm would fall at another place each time
    work, bad, steps, terms, rows = load(a.part, a.most, a.least), 0, 0, 0, []
    evis_accel.library()
    steady()

    def go(e, native, known, d):
        os.environ["PARE_CONTRACT_CACHE"] = f"{d}/{int(native)}"
        t = tape.Tape()
        t.steps = known
        if native and not a.control:
            evis_accel.install()
        try:
            with t.running(native):
                row = census.discover_region(e["contract"], e["near"], e["seen"])
            return words(row), t.ended(), t.steps
        except tape.Differs as why:
            return str(why), None, None
    with tempfile.TemporaryDirectory(prefix="proofs-", dir=WORK) as d:
        for e in work:
            begun = time.monotonic()
            one = apart(lambda: go(e, False, [], d))
            two = apart(lambda: go(e, True, one[2], d))
            rows.append(one[0])
            steps += len(one[2])
            terms += sum(n for n, *_ in one[1])
            if one[:2] != two[:2]:
                bad += 1
            if time.monotonic() - begun > 30:
                print(f"  {time.monotonic() - begun:.0f} s for {e['key'][-90:]}", flush=True)
            if one[:2] != two[:2]:
                print("DIFFERS", e["key"], two if isinstance(two[0], str) else [x == y for x, y in zip(one, two)], flush=True)
    print(json.dumps({**summary(rows), "solver_steps": steps, "terms": terms, "differ": bad}))
    return bool(bad)


def same(a, b):
    a, b = (json.loads(Path(x).read_text())["rows"] for x in (a, b))
    bad = [k for k in a if a[k] != b.get(k)]
    print(f"{len(a)} regions, {len(bad)} differ")
    for k in bad:
        what = [f for f in a[k] if a[k][f] != b[k][f]]
        print("  ", k[-90:], what, level(a[k]), level(b[k]), len(a[k]["proofs"]), len(b[k]["proofs"]), a[k]["over"], b[k]["over"])
    return bool(bad)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("pick").add_argument("profile")
    r = sub.add_parser("run")
    r.add_argument("--accel", action="store_true")
    r.add_argument("--remember", action="store_true")
    r.add_argument("--out")
    r.add_argument("--profile")
    t = sub.add_parser("turns")
    t.add_argument("--rounds", type=int, default=1)
    t.add_argument("--modes", default="python,both", help="of python, cache (size only), rust (samples only), both")
    t.add_argument("--out")
    q = sub.add_parser("parity")
    q.add_argument("--control", action="store_true")
    m = sub.add_parser("micro")
    for x in (r, t, q, m):
        x.add_argument("--part", default="0/1")
        x.add_argument("--most", type=float)
        x.add_argument("--least", type=float)
    r.add_argument("--sample", action="store_true")
    sub.add_parser("sampled").add_argument("files", nargs="+")
    sub.add_parser("show").add_argument("files", nargs="+")
    s = sub.add_parser("same")
    s.add_argument("files", nargs=2)
    args = ap.parse_args()
    if args.what == "pick":
        pick(args.profile)
    elif args.what == "run":
        run(args)
    elif args.what == "turns":
        turns(args)
    elif args.what == "micro":
        micro(args)
    elif args.what == "parity":
        sys.exit(parity(args))
    elif args.what == "sampled":
        sampled(args.files)
    elif args.what == "show":
        show(args.files)
    else:
        sys.exit(same(*args.files))
