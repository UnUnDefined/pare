#!/usr/bin/env python3
"""pare-scan (Rust) against fingerprint.py, isa.py and census.py (Python), bit for bit.

    python3 -B tools/test_pare_scan_fast.py [directory of contracts] [--regions N] [--jobs N] [--found discovered.json]
    python3 -B tools/test_pare_scan_fast.py --benchmark

1. Generated contracts with every operator, flag and table access at widths from 1 to 256 bits, and N real
   regions: the value of every node and the verdict on the contract's own conditions, on 64 inputs that
   pare-scan made up and on 64 that Python made up.
2. The whole directory: the same distinct regions, digests, copies, children and final code as census.py.
3. Every instruction pare-scan reports, evaluated with isa.SPECS.
4. Nothing that was ever proved (census.py discover) is missing from what pare-scan lets through. Dead guards and pieces have to
   be there without exception, since discovery drops the others unasked (scan.py). Its laws are hints that nobody uses to drop
   anything. Those of a kind it does not look for are counted: bit buffers, and values that it does not take together.

The default directory is what `census.py coverage` leaves in target/pare-census/lib. It is only read.
"""
import argparse
import collections
import dataclasses
import functools
import hashlib
import json
import multiprocessing
import os
import random
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pare_contract import acyclic_hacks, algebra, fingerprint, isa, isa_cover, laws, region as regions, verify  # noqa: E402
from pare_contract import census as census_  # noqa: E402
from pare_contract.fingerprint import Program, Turn, interesting  # noqa: E402
from pare_contract.verify import mask  # noqa: E402

SCAN = ROOT / "target" / "release" / "pare-scan"
CENSUS = ROOT / "target" / "pare-census"
KINDS = census_.KINDS
WIDTHS = (1, 2, 5, 7, 8, 9, 16, 24, 31, 32, 33, 48, 63, 64, 65, 96, 100, 127, 128, 129, 192, 200, 255, 256)
UNARY = ("abs", "ctpop", "ctlz", "cttz", "bitreverse", "freeze", "not")
BINARY = ("add", "sub", "mul", "udiv", "sdiv", "urem", "srem", "shl", "lshr", "ashr", "and", "or", "xor", "umin", "umax", "smin", "smax",
          "uadd_sat", "usub_sat", "sadd_sat", "ssub_sat", "ushl_sat", "sshl_sat", "gep")
COMPARE = ("eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge", "uadd_ov", "usub_ov", "umul_ov", "sadd_ov", "ssub_ov", "smul_ov")
FLAGS = [(op, f) for op in ("add", "sub", "mul", "shl", "trunc") for f in ("nuw", "nsw")] + [("gep", "nuw"), ("gep", "inbounds"), ("or", "disjoint"), ("zext", "nneg")]


def deep(f):
    """Generated code nests as deep as the longest chain of conditions."""
    @functools.wraps(f)
    def g(*a):
        with laws.deep():
            return f(*a)
    return g


# -- generated contracts -------------------------------------------------------------------------

def contract(nodes, args, **more):
    body = {"nodes": nodes, "no_poison_facts": more.pop("facts", []), "assumes": more.pop("assumes", []), "entry_conditions": more.pop("entry", []), "opaque": []}
    c = {"schema": "pare.region_contract.v2", "kind": "acyclic_function", "contract_complete": True, "region_mode": "full", "args": args, "live_ins": [], "globals": [],
         "effects": [], "footprint": {"ranges": []}, "exits": [{"cond": 0, "target_kind": "return", "values": [len(nodes) - 1]}], "unaccounted": [], "body": body, **more}
    return dict(c, metadata={"module": "generated", "region_id": "r", "function": "f"})


def every_operator(w):
    """Every operator on words of w bits, with operands of all sizes."""
    nodes = [{"op": "const", "w": 1, "v": "1"}] + [{"op": "arg", "w": k, "x": i} for i, k in enumerate((w, w, w, 1))]

    def add(op, w, *a, **more):
        nodes.append({"op": op, "w": w, **({"a": list(a)} if a else {}), **more})
        return len(nodes) - 1
    x, y, z, bit = 1, 2, 3, 4
    amount = add("urem", w, y, add("const", w, v=str(min(w, mask(w)))))
    most = add("const", w, v=str(mask(w)))
    for op in UNARY + (("bswap",) if w % 16 == 0 else ()):
        add(op, w, x)
    for op in BINARY:
        for a, b in ((x, y), (x, amount), (x, x), (most, y), (amount, z)):
            add(op, w, a, b)
    for op in COMPARE:
        for a, b in ((x, y), (x, amount), (x, x), (y, most)):
            add(op, 1, a, b)
    for op in ("fshl", "fshr"):
        for a in ((x, y, z), (x, y, amount), (x, x, amount)):
            add(op, w, *a)
    add("ite", w, bit, x, y)
    add("or", w, x, y, f=["disjoint"])  # as good as a sum
    for other in WIDTHS:
        if other < w:
            add("trunc", other, x)
        if other > w:
            add("zext", other, x)
            add("sext", other, x)
    if w in (8, 16, 32, 64):
        add("crc32c", 32, add("trunc", 32, y) if w > 32 else y if w == 32 else add("zext", 32, y), x)
    return contract(nodes, [{}] * 4)


def one_flag(op, flag, w):
    """The flag on one node has to hold when a bit is set."""
    n = w if op not in ("trunc", "zext") else max(1, w - 7) if op == "trunc" else w + 13
    if n > 256 or op == "trunc" and n == w:
        return None
    nodes = [{"op": "const", "w": 1, "v": "1"}, {"op": "arg", "w": w, "x": 0}, {"op": "arg", "w": w, "x": 1}, {"op": "arg", "w": 1, "x": 2},
             {"op": op, "w": n, "a": [1] if op in ("trunc", "zext") else [1, 2], "f": [flag]}]
    return contract(nodes, [{}] * 3, facts=[[4, 3]])


def one_table(size, length):
    """A load from a constant table, also from beyond its end, and what is assumed about arguments."""
    nodes = [{"op": "const", "w": 1, "v": "1"}, {"op": "arg", "w": 64, "x": 0}, {"op": "arg", "w": 8, "x": 1}, {"op": "zext", "w": 64, "a": [2]},
             {"op": "load", "w": 8 * size, "x": 0}, {"op": "load", "w": 8 * size, "x": 1}, {"op": "global", "w": 64, "x": 0}, {"op": "xor", "w": 8 * size, "a": [4, 5]}]
    bytes_ = bytes(random.Random(length).randrange(256) for _ in range(length)).hex()
    effect = {"kind": "load", "guard": 0, "addr": 6, "bytes": size, "global": 0}
    return contract(nodes, [{"range": ["3", str(length + 9)], "nonnull": True}, {"range": ["200", "100"]}], globals=[{"bytes": bytes_}],
                    effects=[dict(effect, object_offset=1, value=4), dict(effect, object_offset=3, value=5)], footprint={"ranges": [{"kind": "lut"}] * 2})


def memory_promises():
    """What a comparison, a search and a copy of separate blocks promise, one at a time: the others never happen."""
    nodes = [{"op": "const", "w": 1, "v": "1"}] + [{"op": "arg", "w": 64, "x": i} for i in range(3)]
    nodes += [{"op": "arg", "w": 1, "x": 3}, {"op": "mem_result", "w": 1, "x": 0}, {"op": "mem_result", "w": 64, "x": 1}, {"op": "const", "w": 8, "v": "7"}, {"op": "const", "w": 1, "v": "0"}]
    effects = [{"kind": "mem_compare", "value": 5, "lhs": 1, "rhs": 2, "len": 3}, {"kind": "mem_find", "value": 6, "ptr": 1, "len": 3, "val": 7},
               {"kind": "bulk_copy_disjoint", "dst": 1, "src": 2, "len": 3}]
    return [contract(nodes, [{}] * 4, effects=[dict(e, guard=4 if i == k else 8) for i, e in enumerate(effects)], footprint={"ranges": [{"kind": "bounded"}] * 3}) for k in range(3)]


def undefined_and_float(kind):
    """Undefined values, each of its own, and results of floating-point operations: both can be any number."""
    nodes = [{"op": "const", "w": 1, "v": "1"}, {"op": "arg", "w": 32, "x": 0}, {"op": "arg", "w": 32, "x": 1}]
    nodes += [{"op": "undef", "w": w, "x": x} for x, w in enumerate((32, 32, 8, 64, 1))]
    nodes += [{"op": "sub", "w": 32, "a": [3, 4]}, {"op": "eq", "w": 1, "a": [3, 4]}, {"op": "zext", "w": 32, "a": [5]}, {"op": "ite", "w": 32, "a": [7, 1, 10]}]
    nodes += [{"op": "add", "w": 32, "a": [1, 2]}, {"op": "fadd", "w": 32, "a": [12, 2], "fmf": ["nnan"]}, {"op": "fadd", "w": 32, "a": [12, 2], "fmf": []},
              {"op": "fcmp", "w": 1, "a": [13, 14], "pred": "olt", "fmf": []}, {"op": "xor", "w": 32, "a": [13, 14]}, {"op": "ite", "w": 32, "a": [15, 16, 8], "fmf": ["nsz"]}]
    return contract(nodes, [{}] * 2, kind=kind)


def generated():
    out = [every_operator(w) for w in WIDTHS] + [one_flag(op, f, w) for op, f in FLAGS for w in WIDTHS]
    out += [one_table(size, length) for size in (1, 2, 3, 4, 8, 16, 32) for length in (0, 1, 5, 16, 256)] + memory_promises()
    out += [undefined_and_float(kind) for kind in ("acyclic_function", "straight_block")]
    return [c for c in out if c]


# -- values --------------------------------------------------------------------------------------

def digest(c):
    return hashlib.sha256(json.dumps({k: v for k, v in c.items() if k != "metadata"}, sort_keys=True).encode()).hexdigest()


def trace(contracts, rows=None):
    """What pare-scan computes on these contracts, by digest."""
    with tempfile.TemporaryDirectory(prefix="pare-scan-") as d:
        d = Path(d)
        (d / "c.jsonl").write_text("".join(json.dumps(c) + "\n" for c in contracts))
        more = []
        if rows:
            (d / "rows").write_text("".join(f"{k}\t{json.dumps(v)}\n" for k, v in rows.items()))
            more = ["--rows", str(d / "rows")]
        p = subprocess.run([str(SCAN), str(d / "c.jsonl"), "--jobs", "1", "--trace", str(d / "out"), *more], capture_output=True, text=True, timeout=300)
        if p.returncode:
            raise RuntimeError(p.stderr[-2000:])
        return {x["digest"]: x for x in map(json.loads, open(d / "out"))}


@deep
def compare(c, turn, t, bad, ops):
    """Python's values on the inputs of one trace. Counts what was compared and lists what differs."""
    nodes, p = c["body"]["nodes"], turn.program
    place = {("K" if k == "iter" else k, x): i for i, (k, x, _) in enumerate(t["atoms"])}
    column = [place[k, x] for k, x, _ in p.atoms]
    rows = [tuple(int(row[i], 16) for i in column) for row in t["rows"]]
    ok, values = int(t["ok"], 16), 0
    for lane, (got, want) in enumerate(zip(t["values"], p.run(rows), strict=True)):
        if [int(v, 16) for v in got] != [int(v) for v in want[:-1]]:
            n = next(i for i, (a, b) in enumerate(zip(got, want)) if int(a, 16) != b)
            bad.append(f"{t['digest'][:12]} node {n} {nodes[n]}: {got[n]} in Rust, {want[n]:x} in Python, run {lane}")
        if bool(want[-1]) != bool(ok >> lane & 1):
            bad.append(f"{t['digest'][:12]} run {lane}: conditions {'met' if want[-1] else 'not met'} in Python only")
        values += len(got)
    ops.update((n["op"], n["w"]) for n in nodes)
    return values, sum(ok >> i & 1 for i in range(len(rows)))


def values_job(job):
    """(regions, values, runs, runs that meet all conditions, operators, differences, skipped)"""
    where, mine = job
    contracts = mine if where is None else [json.loads(read_line(f, at)) for f, at in mine]
    bad, ops, n = [], collections.Counter(), collections.Counter()
    turns, rows = {}, {}
    for c in contracts:
        d = digest(c)
        with laws.deep():
            turn = Turn(c, range(len(c["body"]["nodes"])), 64)
        turns[d] = c, turn
        if turn.rows:
            rows[d] = {"atoms": [["iter" if k == "K" else k, x] for k, x, _ in turn.program.atoms], "rows": [[str(v) for v in r] for r in turn.rows]}
    for source, traced in (("Rust", trace(contracts)), ("Python", trace([turns[d][0] for d in rows], rows) if rows else {})):
        missing = (set(turns) if source == "Rust" else set(rows)) - set(traced)
        bad += [f"{d[:12]}: no trace" for d in missing]
        for d, t in traced.items():
            values, good = compare(*turns[d], t, bad, ops)
            n.update({f"runs from {source}": t["count"], f"legal runs from {source}": good, "values": values})
            if source == "Python":
                same = [[int(v, 16) for v in r] for r in t["rows"]]
                place = {("K" if k == "iter" else k, x): i for i, (k, x, _) in enumerate(t["atoms"])}
                order = [place[k, x] for k, x, _ in turns[d][1].program.atoms]
                widths = [t["atoms"][i][2] for i in order]
                if [[r[i] for i in order] for r in same] != [[v & mask(w) for v, w in zip(r, widths)] for r in turns[d][1].rows]:
                    bad.append(f"{d[:12]}: the inputs did not arrive")
    n["regions"] = len(turns)
    return n, ops, bad[:20], len(bad)


def read_line(file, at):
    with open(file, "rb") as f:
        f.seek(at)
        return f.readline()


# -- the whole directory -------------------------------------------------------------------------

def census_job(file):
    """What census.distinct sees in one file."""
    lines, places, final, at = [], {}, {}, 0
    for line in open(file, "rb"):
        here, at = at, at + len(line)
        c = json.loads(line)
        m = c.get("metadata")
        if "is_vectorized" in c:
            final[c["module"], c["function"]] = "vectorized" if c["is_vectorized"] else "scalar"
        if c.get("kind") not in KINDS:
            continue
        guarded = c.get("region_mode") == "guarded_fast_path"
        key = digest(c) if c["contract_complete"] or guarded else None
        places[m["module"], m["region_id"]] = key
        if key:
            nodes = c["body"]["nodes"]
            children = [e["child" if e["kind"] == "loop_call" else "callee"] for e in c["effects"] if e["kind"] in ("loop_call", "fn_call")]
            lines.append((key, here, m["module"], m["region_id"], m["function"], c["kind"], guarded, children, len(nodes), {(n["op"], n["w"]) for n in nodes}))
    return str(file), lines, places, final


def census(done):
    """Records as pare-scan has to write them, and per digest what the region is made of."""
    want, about = {}, {}
    for file, lines, places, final in done:
        for key, at, module, region, function, kind, guarded, children, size, made_of in lines:
            if key in want:
                want[key]["copies"] += 1
                continue
            about[key] = file, at, size, made_of
            inner = [{"region_id": r, "found": (module, r) in places, **({"digest": places[module, r]} if (module, r) in places else {})} for r in children]
            want[key] = {"schema": "pare.scan_result.v1", "digest": key, "file": file, "offset": at, "module": module, "region_id": region, "function": function, "kind": kind,
                         "guarded": guarded, "llvm": final.get((module, function)), "copies": 1, "children": inner}
    return want, about


def choose(about, n):
    """Regions that have every operator and width there is, then random ones. The largest graphs take too long in Python."""
    rng, left = random.Random(5), sorted(k for k, a in about.items() if a[2] <= 4000)
    rng.shuffle(left)
    out, met = [], collections.Counter()
    for k in left:
        if any(met[x] < 2 for x in about[k][3]):
            met.update(about[k][3])
            out.append(k)
    chosen = set(out)
    return (out + [k for k in left if k not in chosen])[:max(n, len(out))]


# -- instructions --------------------------------------------------------------------------------

@deep
def cover_job(jobs):
    """Every reported instruction on 40 inputs of its own, computed by isa.SPECS."""
    bad, n = [], 0
    for file, at, covers in jobs:
        c = json.loads(read_line(file, at))
        nodes, programs = c["body"]["nodes"], {}
        for x in covers:
            root, leaves, b, rng = x["root"], x["leaves"], verify.Builder(), random.Random(9)
            widths, w = [nodes[i]["w"] for i in leaves], nodes[root]["w"]
            key = root, tuple(leaves)
            if key not in programs:
                programs[key] = Program(c, [root], given=leaves)
            p = programs[key]
            rows = [tuple(interesting(rng, k, rng.randrange(24)) for k in widths) for _ in range(20)]
            rows += [tuple(v + rng.choice((0, 0, 1, -1)) & mask(k) for k in widths) for v in (rng.getrandbits(64) >> rng.choice((0, 32, 56)) for _ in range(20))]
            order = [leaves.index(i) for _, i, _ in p.atoms]
            try:
                for row, (got,) in zip(rows, p.run([tuple(r[k] for k in order) for r in rows])):
                    want = isa.SPECS[x["op"]](b, w, [b.const(k, v) for k, v in zip(widths, row)], **x["params"])
                    if want.op != "const" or want.w != w or want.val != int(got):
                        bad.append(f"{x} on {row}: {int(got):x}, but the instruction gives {want}")
                        break
            except (isa.Misfit, TypeError, ValueError, IndexError) as e:
                bad.append(f"{x}: {e!r}")
            n += 1
    return n, bad


# -- nothing proved is lost ----------------------------------------------------------------------

def looked_for(claim, r):
    """Is this a law that pare-scan could have proposed?"""
    parts = {tuple(x["states"]) for x in r["laws"]}
    return all(s["law"] != "bit_buffer" and (len(s["states"]) == 1 or not r["law_runs"] or tuple(sorted(s["states"])) in parts) for s in claim["states"])


def survives(claim, says, r):
    """Would this proved claim still be tried after pare-scan? None: not a question pare-scan answers."""
    if says == "DeadGuard":
        g = r["guards"][claim["what"]]
        return not r["tested"] or claim["index"] in g["never_false" if claim["value"] else "never_true"]
    if says == "Cover":
        at = [x for x in r["covers"] if x["root"] == claim["root"]]
        return any(x["op"] == claim["op"] and sorted(x["leaves"]) == sorted(claim["leaves"]) for x in at)
    if says == "Law":
        by = {tuple(x["states"]): x["can"] for x in r["laws"]}
        return all(can is None or any(fits(s, x) for x in can) for s in claim["states"] for can in [by.get(tuple(sorted(s["states"])), None if not r["law_runs"] else ())])
    return None


def fits(state, can):
    if state["law"] != can["law"]:
        return False
    if state["law"] == "reduce":
        return state["op"] in can["ops"]
    if state["law"] == "gf2":
        return [int(x, 16) for x in can["columns"]] == state["columns"]
    if state["law"] == "affine" and "matrix" in state:
        return can.get("matrix") == state["matrix"]
    if state["law"] == "fsm":
        return {tuple(s) for s in can["set"]} <= {tuple(s) for s in state["set"]}
    return True


# -- speed ---------------------------------------------------------------------------------------

@deep
def python_job(job):
    """What Python runs on one region before it calls a solver: the signature, the samples behind dead guards and laws,
    and the pieces that are compared with instructions. The solver is replaced by what it said last time."""
    file, at, digest_, proved = job
    c = json.loads(read_line(file, at))
    asked, seconds = [], collections.Counter()

    def check(contract, claim, sure=True):
        asked.append(claim)
        return laws.Proof(claim_key(claim) in proved, "")
    laws.check, real = check, laws.check
    try:
        start = time.process_time()
        r = regions.RegionContract(c)

        def finder():
            f = algebra.Finder(c)
            return [list(f.single(i, i in f.s.needs(i))) for i in f.s.carried]
        steps = {"signature": lambda: fingerprint.signature(r), "dead guards": lambda: list(acyclic_hacks.DeadGuardElim().propose_all(r)),
                 "laws": lambda: r.is_loop and len(c["body"]["nodes"]) <= 6000 and finder(),
                 "instructions": lambda: isa_cover.ISACover().accepts(r) and isa_cover.ISACover().propose_all(r)}
        for name, step in steps.items():
            try:
                step()
            except (ValueError, KeyError, RecursionError, laws.Refused):
                seconds[f"{name}: gave up"] += 1
            now = time.process_time()
            seconds[name] += now - start
            start = now
    finally:
        laws.check = real
    return digest_, seconds, [(type(x).__name__, claim_key(x)) for x in asked]


def claim_key(x):
    """A DeadGuard or Cover, from laws.py or from JSON, as text."""
    x = x if type(x) is dict else dataclasses.asdict(x)
    if "what" in x:
        return json.dumps([x["what"], x["index"], x["value"]])
    return json.dumps([x["root"], sorted(x["leaves"]), x["op"]])


def benchmark(o, runs=5):
    """The same directory, scanned by Python and by pare-scan, one after the other."""
    crates = sorted(p.parent.name for p in o.contracts.glob("*/contracts"))
    before, start = time.process_time(), time.monotonic()
    jobs, copies, seen = regions_of(o.contracts, crates)
    read = time.monotonic() - start, time.process_time() - before
    print(f"{len(crates)} crates, {seen} regions, {sum(copies.values())} complete or guarded, {len(jobs)} distinct; load {os.getloadavg()[0]:.1f}")
    found = collections.defaultdict(set)
    for row in json.loads(o.found.read_text()) if o.found.exists() else ():
        found[row["digest"]] = {claim_key(p["claim"]) for p in row["proofs"] if p["says"] in ("DeadGuard", "Cover")}
    work = [(file, at, key, found[key]) for _, file, at, _, key in jobs]
    start, seconds, asked = time.monotonic(), collections.Counter(), {}
    with multiprocessing.get_context("fork").Pool(o.jobs) as pool:
        for key, some, claims in pool.imap_unordered(python_job, work, 4):
            seconds += some
            asked[key] = claims
    wall = time.monotonic() - start
    cpu = sum(v for k, v in seconds.items() if "gave up" not in k)
    print(f"Python, {o.jobs} processes: {read[0] + wall:.2f} s ({read[0]:.2f} reading in one process, {wall:.2f} running), {read[1] + cpu:.2f} s of processor time")
    print("   " + ", ".join(f"{k} {v:.1f}" for k, v in seconds.most_common()))
    best = []
    with tempfile.TemporaryDirectory(prefix="pare-scan-") as d:
        for jobs_ in (o.jobs, 1):
            took = []
            for _ in range(runs if jobs_ > 1 else 2):
                a, start = resource.getrusage(resource.RUSAGE_CHILDREN), time.monotonic()
                subprocess.run([str(SCAN), str(o.contracts), "--jobs", str(jobs_), "--out", f"{d}/out"], check=True)
                b = resource.getrusage(resource.RUSAGE_CHILDREN)
                took.append((time.monotonic() - start, b.ru_utime + b.ru_stime - a.ru_utime - a.ru_stime))
            took.sort()
            best.append(took[len(took) // 2])
            print(f"pare-scan, {jobs_} threads: {best[-1][0]:.2f} s, {best[-1][1]:.2f} s of processor time (median of {len(took)}, {took[0][0]:.2f} to {took[-1][0]:.2f} s)")
        result = {r["digest"]: r for r in map(json.loads, open(f"{d}/out"))}
    print(f"ratio: {(read[0] + wall) / best[0][0]:.0f} times by the clock, {(read[1] + cpu) / best[0][1]:.0f} times in processor time")

    # What a solver would still be asked.
    n = collections.Counter()
    for key, claims in asked.items():
        r = result[key]
        guards = {json.dumps([what, i, value]) for what, g in r["guards"].items() for value, name in ((0, "never_true"), (1, "never_false")) for i in g[name]}
        covers = {json.dumps([x["root"], sorted(x["leaves"]), x["op"]]) for x in r["covers"]}
        for says, k in claims:
            n[says, "asked"] += 1
            n[says, "proved"] += k in found[key]
            n[says, "left"] += k in (guards if says == "DeadGuard" else covers) or says == "DeadGuard" and not r["tested"]
            n[says, "lost"] += k in found[key] and k not in (guards if says == "DeadGuard" else covers)
        for what, g in r["guards"].items():
            n["guards"] += g["tried"]
            n["guards left"] += g["tried"] if not r["tested"] else len(g["never_true"]) + (len(g["never_false"]) if what == "node" else 0)
        n["pieces"] += r["pieces"]
        n["covers"] += len(r["covers"])
        n["pieces left"] += len({(x["root"], tuple(x["leaves"])) for x in r["covers"]})
    share = lambda a, b: f"{100 * (1 - a / max(b, 1)):.1f}%"  # noqa: E731
    print(f"guards: {n['guards']}, {n['guards left']} left for a solver ({share(n['guards left'], n['guards'])} pruned)")
    print(f"pieces: {n['pieces']}, {n['pieces left']} left for a solver ({share(n['pieces left'], n['pieces'])} pruned), {n['covers']} instructions to try on them")
    for says in ("DeadGuard", "Cover"):
        a, b = n[says, "asked"], n[says, "left"]
        print(f"{says}: Python's own samples let {a} claims through to the solver, {n[says, 'proved']} of them true. pare-scan keeps {b} ({share(b, a)} pruned), {n[says, 'lost']} true ones lost")


def regions_of(directory, crates):
    census_.OUT = directory.parent
    found = census_.distinct(crates, KINDS)
    return [e[:5] for e in found.jobs], found.copies, found.regions


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("contracts", nargs="?", type=Path, default=CENSUS / "lib")
    a.add_argument("--regions", type=int, default=1000)
    a.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    a.add_argument("--found", type=Path, default=CENSUS / "discovered.json")
    a.add_argument("--benchmark", action="store_true")
    o = a.parse_args()
    if not SCAN.exists():
        sys.exit("build it first: cargo build --release --offline --bin pare-scan")
    if not list(o.contracts.glob("**/*.jsonl")):
        sys.exit(f"no contracts in {o.contracts}. `python3 -B tools/pare_contract/census.py coverage` makes some.")
    if o.benchmark:
        return benchmark(o)
    failed, start = [], time.monotonic()

    def report(what, bad, count=None):
        count = len(bad) if count is None else count
        print(f"{'ok  ' if not count else 'FAIL'} {what}" + (f": {count} differences" if count else "") + f"  [{time.monotonic() - start:.0f} s]", flush=True)
        for b in bad[:10]:
            print("     ", b[:600])
        failed.extend([what] * bool(count))

    with tempfile.TemporaryDirectory(prefix="pare-scan-") as d, multiprocessing.get_context("fork").Pool(o.jobs) as pool:
        p = subprocess.run([str(SCAN), str(o.contracts), "--jobs", str(o.jobs), "--out", f"{d}/out"], capture_output=True, text=True, timeout=600)
        report(f"pare-scan reads {o.contracts}", p.stderr.splitlines() if p.returncode else [])
        result = {r["digest"]: r for r in map(json.loads, open(f"{d}/out"))}

        made = generated()
        some = pool.map_async(values_job, [(None, made[i::o.jobs]) for i in range(o.jobs)], 1)
        files = sorted(o.contracts.glob("**/*.jsonl"))
        want, about = census(pool.map(census_job, files, 1))
        keep = next(iter(want.values())).keys()
        got = {k: {f: r[f] for f in keep} for k, r in result.items()}
        report(f"{len(want)} distinct regions, {sum(r['copies'] for r in want.values())} with copies, as in census.py", [f"{k[:12]}: {got.get(k)} != {want.get(k)}" for k in want.keys() | got.keys() if got.get(k) != want.get(k)])

        chosen = [about[k][:2] for k in choose(about, o.regions)]
        real = pool.map_async(values_job, [("file", chosen[i::4 * o.jobs]) for i in range(4 * o.jobs)], 1)
        covers = [(*about[k][:2], r["covers"]) for k, r in result.items() if r["covers"]]
        checked = pool.map_async(cover_job, [covers[i::4 * o.jobs] for i in range(4 * o.jobs)], 1)
        everything = set()
        for what, jobs in (("generated", some), ("real", real)):
            n, ops, bad, count = collections.Counter(), collections.Counter(), [], 0
            for m, x, b, k in jobs.get():
                n, ops, bad, count = n + m, ops + x, bad + b, count + k
            everything |= {op for op, _ in ops}
            runs = ", ".join(f"{n[f'runs from {s}']} runs made by {s} ({n[f'legal runs from {s}']} legal)" for s in ("Rust", "Python"))
            report(f"{n['regions']} {what} regions, {len(ops)} kinds of operator and width: {n['values']} values on {runs}", bad, count)
        every = set(UNARY + BINARY + COMPARE) | {"bswap", "fshl", "fshr", "ite", "zext", "sext", "trunc", "crc32c", "const", "arg", "load", "undef", "fadd", "fcmp"}
        report("every operator was compared", sorted(every - everything))

        n, bad = 0, []
        for m, b in checked.get():
            n, bad = n + m, bad + b
        report(f"{n} reported instructions agree with isa.SPECS", bad)

    if o.found.exists():
        kept, lost, unknown, others = collections.Counter(), collections.defaultdict(list), 0, collections.Counter()
        for row in json.loads(o.found.read_text()):
            r = result.get(row["digest"])
            unknown += r is None
            for proof in row["proofs"] if r else ():
                fine = survives(proof["claim"], proof["says"], r)
                if fine is None or proof["says"] == "Law" and not proof["claim"]["states"]:
                    continue
                if proof["says"] == "Law" and not looked_for(proof["claim"], r):
                    others["bit buffers" if any(s["law"] == "bit_buffer" for s in proof["claim"]["states"]) else "values not taken together"] += 1
                    continue
                kept[proof["says"]] += fine
                if not fine:
                    lost[proof["says"]].append(f"{row['digest'][:12]} {json.dumps(proof['claim'])}")
        for says in ("DeadGuard", "Law", "Cover"):
            report(f"{kept[says]} of {kept[says] + len(lost[says])} proved claims of kind {says} get through", lost[says])
        few = max(10, kept["Law"] // 100)
        report(f"laws that pare-scan does not look for: {dict(others)}", [f"more than {few} are about values that it does not take together"] * (others["values not taken together"] > few))
        report(f"every region of {o.found.name} is known", [f"{unknown} missing"] * bool(unknown))
    else:
        print(f"note: no {o.found}, so nothing was compared with earlier proofs")
    print(f"{'FAILED: ' + '; '.join(failed) if failed else 'all equal'}, {time.monotonic() - start:.0f} s, "
          f"{sum(resource.getrusage(w).ru_utime for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)):.0f} s of processor time")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
