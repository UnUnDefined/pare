#!/usr/bin/env python3
"""How much of what real programs execute do we describe, and how much of that do we understand?

    python3 -B tools/pare_bench/runtime_bench.py --split both                   build, profile, prove, report
    python3 -B tools/pare_bench/runtime_bench.py --split both --discover-only   prove and report again, with the build and the profile of the last run

    --workers N      at most N provers, profilers and compiler jobs (4)
    --budget S       seconds per region and plug-in (20)
    --min-share P    regions below P percent of every workload are not handed to the provers (0.1)
    --fresh          do not reuse any proof of an earlier run
    --use-scan, --no-scan   let target/release/pare-scan look at the regions first, or not (default: if it is built)
    --against FILE   show the change since an earlier results.json, for example tools/pare_bench/baseline.json
    --lock           resolve the dependencies anew. Writes train.lock, val.lock and the expected results in manifest.json. Needs the network.

Every workload of `train.rs` and `val.rs` calls the public interface of one crate. The crates are exported at their
pinned commits into target/pare-bench-runtime/, built there with the plugin, and run under Callgrind, which counts the
instructions executed inside `work_<name>`. An executed instruction belongs to the innermost loop of its function
that contains its source position, or to its function if that has no loops. What that region is worth, the
plug-ins of tools/pare_contract decide, through `census.discover_region` and `census.verdict` as they are at that moment.

Percentages are of the instructions outside other shared objects (libc). Six shares add up to 100:

  whole     the region has a complete contract
  pieces    it has none, but the instruction lies in a complete contract of the straight code before, between or after loops
  fast      the region has a contract for its fast path only
  around    code around the loops of a function that is described as a whole
  declined  the region has none, and no piece has one
  none      there is no region: code around loops, Rust's precompiled library

Parts of `whole`, by what is proved about the region (census.verdict): `known` (one law or name for all it does), `cases` (up to
12 cases with a law each), `composed` (a law for the code around regions that are explained themselves), `mixers` (lanes stirred by
a short program), `varlen` (up to 12 cases in bigger words, for data of varying length), `one case` (the same words, and no cases
needed), `float law` (short formulas over exact IEEE-754 operations), `shape` (long formulas), `other` (only a part, such as a dead
check or a machine instruction) and `float` (it computes with floating point, and no short formula was proved).

`explained` is the sum of the seven before `shape`. The last four of them are weaker words than the first three, so `old kinds` is
kept as well: what is explained without any such claim, not even inside a composed one. That is what `explained` meant before
there were mixers, varlen and float laws, and `known` alone is what it meant before there were cases and composed laws. `firm` is
what is explained without any `one case`, inside a composed claim or not, because those are the weakest words of all. What is
explained in pieces and on fast paths is `pieces+` and `fast+`, and never added to `explained`. `kinds` in results.json has all of
this for each of the three.
"""
import argparse
import bisect
import collections
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "tools")]
import corpus  # noqa: E402
from pare_contract import census, proof_cache, region as regions_, scan, schema  # noqa: E402

OUT = ROOT / "target/pare-bench-runtime"
TRIPLE = "x86_64-unknown-linux-gnu"
FLAGS = "-C opt-level=3 -C target-cpu=x86-64-v3 -C debuginfo=2 --cap-lints allow"  # the last one is what Cargo does for crates that are not local
SIMD = re.compile(r"v?(?:p(?!ush|op|ause|refetch|ext|dep)|movdq|movup|movap|perm|extract|insert|broadcast|(?:add|sub|mul|div)p)")
MODES = {"CALLS": "1", "UNDEF": "1", "FLOAT": "1", "BLOCKS": "1", "ACYCLIC": "400", "FUNCTION": "1", "LOCS": "1"}  # FUNCTION asks for every function, so ACYCLIC limits nothing
REGION, AROUND, BETWEEN, STD, MISSING = "region", "around", "between loops", "precompiled std", "not extracted"


def workloads(split):
    return [n for n, w in corpus.WORKLOADS.items() if w["split"] == split]


def binary(split):
    return OUT / split / "target" / TRIPLE / "release/workloads"


# -- build and profile -----------------------------------------------------------------------------

def export(crate, dest):
    e = corpus.CRATES[crate]
    dest.mkdir(parents=True)
    tar = subprocess.run(["git", "-C", corpus.ROOT / e["dir"], "archive", e["commit"]], capture_output=True, check=True).stdout
    subprocess.run(["tar", "xf", "-", "-C", dest], input=tar, check=True)


def cargo_toml(split):
    """One program per split, so that a crate never gets features that the other split asked for."""
    lines = ['[package]\nname = "workloads"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\nserde = { version = "1", features = ["derive"] }']
    for crate in dict.fromkeys(corpus.WORKLOADS[w]["crate"] for w in workloads(split)):
        for p in corpus.CRATES[crate]["packages"]:
            options = "".join(f", {k} = {json.dumps(v)}" for k, v in p.get("options", {}).items())
            lines.append(f'{p["name"]} = {{ path = "../src/{crate}/{p["path"]}"{options} }}')
    return "\n".join(lines) + "\n[profile.release]\ndebug = 2\ncodegen-units = 1\nlto = false\n[workspace]\n"


def build(split, jobs, lock=False):
    work = OUT / split
    if work.exists():
        shutil.rmtree(work)
    for crate in dict.fromkeys(corpus.WORKLOADS[w]["crate"] for w in workloads(split)):
        export(crate, work / "src" / crate)
    (work / "bin/src").mkdir(parents=True)
    shutil.copy(HERE / f"{split}.rs", work / "bin/src/main.rs")
    (work / "bin/Cargo.toml").write_text(cargo_toml(split))
    if lock:
        subprocess.run(["cargo", "generate-lockfile"], cwd=work / "bin", check=True)
        shutil.copy(work / "bin/Cargo.lock", HERE / f"{split}.lock")
    shutil.copy(HERE / f"{split}.lock", work / "bin/Cargo.lock")
    (work / "contracts").mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_") and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")}
    env.update(CARGO_TARGET_DIR=str(work / "target"), CARGO_INCREMENTAL="0", RUSTFLAGS=f"-Zllvm-plugins={plugin()} {FLAGS}", PARE_CONTRACT_OUT=str(work / "contracts"),
               **{f"PARE_CONTRACT_{k}": v for k, v in MODES.items()})
    r = subprocess.run(["cargo", "build", "--release", "--locked", f"-j{jobs}", "--target", TRIPLE], cwd=work / "bin", env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise SystemExit(f"{split}: build failed\n{r.stderr[-6000:]}")


def plugin():
    return subprocess.run(["bash", ROOT / "llvm-plugin/build.sh"], capture_output=True, text=True, check=True).stdout.strip()


def inputs(split):
    """What a profile depends on. If it changes, --discover-only is about something else."""
    h = hashlib.sha256()
    for f in (*census.plugin_sources(), HERE / f"{split}.rs", HERE / f"{split}.lock"):
        h.update(f.name.encode() + f.read_bytes())
    h.update(repr(MODES).encode() + cargo_toml(split).encode() + "".join(e["commit"] or "" for e in corpus.CRATES.values() if e["split"] == split).encode())
    return h.hexdigest()


def run(split, name):
    """(what the workload computed, nanoseconds it took), without Valgrind."""
    r = subprocess.run([binary(split), name, OUT / split / "src"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{name}: {r.stderr[-600:]}")
    return r.stdout.split()[1], int(r.stderr.split()[-1])


def callgrind(split, name):
    out = OUT / split / f"{name}.callgrind"
    r = subprocess.run(["valgrind", "--tool=callgrind", f"--callgrind-out-file={out}", f"--toggle-collect=*work_{name}*", "--dump-instr=yes", "--dump-line=no",
                        "--compress-pos=no", "--compress-strings=no", binary(split), name, OUT / split / "src"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{name}: {r.stderr[-600:]}")
    with open(out, encoding="utf-8", errors="replace") as f:
        cost = costs(f)
    out.unlink()  # large, and everything of interest is in profile.json
    return r.stdout.split()[1], cost


def costs(lines):
    """Instructions executed per (object file, address)."""
    cost, where, callee = collections.Counter(), None, False
    for line in lines:
        if line.startswith("ob="):
            where = line[3:].strip()
        elif line.startswith("calls="):
            callee = True  # the next line is what the callee cost, and that is counted there
        elif line.startswith("0x"):
            at, n = line.split()[:2]
            if not callee:
                cost[where, int(at, 16)] += int(n)
            callee = False
    return cost


# -- which region does an instruction belong to? ------------------------------------------------------

def symbols(path):
    """Sorted (address, end, names) of the functions."""
    names = collections.defaultdict(set)
    for line in subprocess.run(["nm", "-S", "--defined-only", path], capture_output=True, text=True, check=True).stdout.splitlines():
        f = line.split()
        if len(f) == 4 and f[2] in "tTwW":
            names[int(f[0], 16), int(f[0], 16) + int(f[1], 16)].add(f[3])
    return sorted((a, b, n) for (a, b), n in names.items())


def simd(path):
    """Addresses of the instructions that work on whole vectors."""
    p = subprocess.Popen(["objdump", "-d", "--no-show-raw-insn", path], stdout=subprocess.PIPE, text=True)
    out = {int(at, 16) for at, tab, what in (line.partition(":\t") for line in p.stdout) if tab and SIMD.match(what)}
    if p.wait():
        raise SystemExit("objdump failed")
    return out


def source_chains(path, addresses):
    """address -> `file:line<file:line`, innermost inlined frame first."""
    r = subprocess.run(["addr2line", "-a", "-i", "-e", path], input="".join(f"{a:#x}\n" for a in addresses), capture_output=True, text=True, check=True)
    chains, at = {}, None
    for line in r.stdout.splitlines():
        if line.startswith("0x"):
            at = int(line, 16)
            chains[at] = []
        else:
            chains[at].append(re.sub(r" \(discriminator \d+\)$", "", line).rsplit("/", 1)[-1])
    return {a: "<".join(c) for a, c in chains.items()}


def load_contracts(directory, functions):
    """{key: entry} for the regions of these functions, and LLVM's last word on every function compiled. A contract that does
    not even fit the schema, or refers to one that does not, says nothing: it is declined as `invalid_contract`."""
    lines, wanted, final = {}, [], {}
    for f in sorted(directory.glob("*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                c = json.loads(line)
                if c["schema"] == "pare.llvm_post_opt.v1":
                    final[c["function"]] = c
                elif "metadata" in c:
                    m = c["metadata"]
                    lines[m["module"], m["region_id"]] = c
                    if m["function"] in functions and not m.get("on_demand"):
                        wanted.append((m["module"], m["region_id"]))

    def runs(module, c):
        return [e["child" if e["kind"] == "loop_call" else "callee"] for e in c.get("effects", ()) if e["kind"] in schema.CALLS] if c["contract_complete"] else []

    def valid(c):
        try:
            return bool(schema.validate(c))
        except (schema.SchemaError, KeyError, TypeError, IndexError, ValueError):
            return False

    regions = {}
    for module, name in wanted:
        c, near = lines[module, name], {}
        if c["contract_complete"]:
            stack = [c]
            while stack:  # the regions it runs, and those that they run
                for n in runs(module, stack.pop()):
                    if n not in near and (module, n) in lines:
                        near[n] = lines[module, n]
                        stack.append(near[n])
            if not all(map(valid, (c, *near.values()))):
                c, near = {**c, "contract_complete": False, "unaccounted": [{"reason": "invalid_contract", "detail": "refused by schema.validate"}]}, {}
        state = "declined" if not c["contract_complete"] else "fast" if schema.guarded(c) else "whole"
        locs = {re.sub(r":\d+(?=<|$)", "", x) for x in c["metadata"].get("locs", ())}
        slim = lambda c: {**c, "metadata": {k: v for k, v in c["metadata"].items() if k != "locs"}}  # noqa: E731
        regions[f"{module}|{name}"] = {"state": state, "contract": slim(c), "near": {n: slim(x) for n, x in near.items()}, "locs": locs}
    return regions, final


def attribute(split, counted):
    """Write profile.json: for each workload how often which kind of place was executed, and the contracts of the regions among them."""
    path = str(binary(split))
    names = symbols(path)
    starts = [a for a, _, _ in names]
    executed = sorted({at for _, cost in counted.values() for where, at in cost if where == path})

    def symbol(at):
        i = bisect.bisect_right(starts, at) - 1
        return names[i] if i >= 0 and at < names[i][1] else None

    owner = {at: symbol(at) for at in executed}
    vector, chains = simd(path), source_chains(path, executed)
    regions, final = load_contracts(OUT / split / "contracts", {n for s in owner.values() if s for n in s[2]})
    of, pieces = collections.defaultdict(list), collections.defaultdict(list)
    for key, r in regions.items():
        (pieces if r["contract"]["kind"] == "straight_block" else of)[r["contract"]["metadata"]["function"]].append((key, r["contract"]))
    place, last = {}, (None, "")
    for at in executed:
        s, chain = owner[at], chains[at]
        if s is None:
            place[at] = STD, None, "?", (), ()
            continue
        if chain.split("<")[0].endswith((":0", ":?")) and last[0] == s[0]:
            chain = last[1]  # no position of its own: the one before it
        last = s[0], chain
        name = next((n for n in sorted(s[2]) if n in of), None) or next((n for n in sorted(s[2]) if n in final), min(s[2]))
        llvm = final[name]["is_vectorized"] if name in final else None
        loops = [(k, c) for k, c in of.get(name, ()) if c["kind"] == "loop"]
        inside = tuple(k for k, c in pieces.get(name, ()) if chain in regions[k]["locs"])  # pieces of the function that contain this position
        if not of.get(name):
            place[at] = MISSING if name in final else STD, llvm, name, (), inside
        elif not loops:
            place[at] = REGION, llvm, name, tuple(k for k, _ in of[name]), inside
        else:
            found = [(k, c["metadata"]["depth"]) for k, c in loops if chain in regions[k]["locs"]]
            depth = max((d for _, d in found), default=0)
            found = tuple(k for k, d in found if d == depth)
            around = tuple(k for k, c in of[name] if c["kind"] == "function")
            place[at] = (REGION, llvm, name, found, inside) if found else (AROUND if around else BETWEEN, llvm, name, around, inside)
    out, used, demangled = {}, set(), {}
    for w, (result, cost) in counted.items():
        cells, libc = collections.Counter(), 0
        for (where, at), n in cost.items():
            if where != path:
                libc += n
                continue
            cells[*place[at], at in vector] += n
            used.update(place[at][3] + place[at][4])
        out[w] = {"result": result, "ms": statistics.median(run(split, w)[1] for _ in range(5)) / 1e6, "libc": libc, "cells": [[*c, n] for c, n in sorted(cells.items(), key=lambda x: -x[1])]}
    for n in {c[2] for w in out.values() for c in w["cells"]}:
        demangled[n] = final[n]["demangled"] if n in final else n
    kept = {k: {x: regions[k][x] for x in ("state", "contract", "near")} for k in used}
    for r in kept.values():
        if r["state"] == "declined":
            r["contract"] = {k: r["contract"][k] for k in ("schema", "kind", "contract_complete", "metadata", "unaccounted")}
    said = [u for r in kept.values() if r["state"] == "declined" for u in r["contract"]["unaccounted"]]
    plain = subprocess.run(["c++filt", "-s", "rust"], input="".join(" ".join(u["detail"].split()) + "\n" for u in said), capture_output=True, text=True, check=True).stdout.splitlines()
    for u, detail in zip(said, plain, strict=True):
        u["detail"] = re.sub(r"\[[0-9a-f]{16}\]", "", detail)
    (OUT / split / "profile.json").write_text(json.dumps({"inputs": inputs(split), "workloads": out, "regions": kept, "demangled": demangled, "mixed": mixed(split, out, demangled)}))


def mixed(split, out, demangled):
    """Crates of the other split that are linked, and the largest share of a workload that is executed in functions of theirs: {package: [crate, workload, %]}."""
    r = subprocess.run(["cargo", "tree", "--locked", "--offline", "-e", "normal", "--target", TRIPLE, "--prefix", "none"], cwd=OUT / split / "bin", capture_output=True, text=True, check=True)
    others, found = corpus.others(split), {}
    for package in sorted({line.split()[0] for line in r.stdout.splitlines() if line.strip()} & others.keys()):
        name, most = re.compile(rf"\b{package.replace('-', '_')}::"), (0, None)
        for w, p in out.items():
            total = sum(c[-1] for c in p["cells"]) or 1
            most = max(most, (100 * sum(c[-1] for c in p["cells"] if name.search(demangled[c[2]])) / total, w), key=lambda x: x[0])
        found[package] = [others[package], most[1], round(most[0], 2)]
    return found


# -- what is known about the regions ---------------------------------------------------------------------

def checker():
    """Identifies the code that proves. The same contract is not proved twice by the same code."""
    h = hashlib.sha256()
    for f in sorted((ROOT / "tools/pare_contract").glob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    h.update(proof_cache.outside().encode())
    return h.hexdigest()


def look(jobs, workers, use):
    """What pare-scan saw of these regions, by digest of the contract, and how long it took."""
    if not scan.wanted(use) or not jobs:
        return {}, 0.0
    start, given = time.monotonic(), OUT / "scan_input.jsonl"
    given.write_text("".join(json.dumps(c) + "\n" for _, c, _ in jobs))
    return scan.scan([given], OUT / "scan_results.jsonl", workers, sure=bool(use)), time.monotonic() - start


def prove_one(job):
    """Runs in a process of its own."""
    start = time.process_time()
    row = census.discover_region(*job[1:])
    return job[0], {**row, "cpu": round(time.process_time() - start, 2)}


def digest(entry, more):
    text = json.dumps([entry["contract"] | {"metadata": None}, {k: v | {"metadata": None} for k, v in entry["near"].items()}, more], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def prove(profiles, workers, budget, min_share, fresh, use=None):
    """{region key: what the plug-ins found}. Largest share first. Every answer is kept on disk, so an interrupted run goes on where it stopped."""
    weight, entries, code = collections.Counter(), {}, checker()
    for p in profiles.values():
        entries.update(p["regions"])
        for w in p["workloads"].values():
            total, mine = max(1, sum(c[-1] for c in w["cells"])), collections.Counter()
            for *_, keys, inside, _, n in w["cells"]:
                for k in (*keys, *inside):
                    mine[k] += 100 * n / total
            for k, v in mine.items():
                weight[k] = max(weight[k], v)
    keys = [k for k, v in weight.most_common() if v >= min_share and entries[k]["state"] != "declined"]
    same = {k: digest(entries[k], [code, budget, scan.version() if scan.wanted(use) else None]) for k in keys}
    store, rows = OUT / "proofs", {}
    store.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for k in keys:
        if fresh or not (store / same[k]).exists():
            jobs.setdefault(same[k], (same[k], entries[k]["contract"], entries[k]["near"]))
    census.BUDGET, start = budget, time.monotonic()
    seen, looked = look(list(jobs.values()), workers, use)
    ordered = sorted(jobs.values(), key=lambda j: len(j[2]))  # a region that others run comes before them, so that they find it explained
    with tempfile.TemporaryDirectory(prefix="proofs-", dir=OUT) as empty:
        if fresh:
            os.environ.update(PARE_CONTRACT_CACHE=empty, EVIS_NO_PROOF_CACHE="1")  # and no answer of the solvers either
        else:  # the one that all worktrees share, unless somebody chose another. With EVIS_NO_PROOF_CACHE=1 there is none
            os.environ.setdefault("PARE_CONTRACT_CACHE", proof_cache.SHARED)
        work = [(*j, seen.get(regions_.RegionContract(j[1]).digest)) for j in ordered]
        for i, (d, row) in enumerate(census.in_processes(prove_one, work, workers), 1):
            (store / f"{d}.tmp").write_text(json.dumps(row))
            (store / f"{d}.tmp").rename(store / d)
            if i % 100 == 0:
                print(f"  {i} of {len(jobs)} regions, {time.monotonic() - start:.0f} s", flush=True)
    wall = time.monotonic() - start
    for k in keys:
        rows[k] = json.loads((store / same[k]).read_text())
    asked = {same[k]: rows[k] for k in keys}
    stats = {"regions": len(asked), "proved_now": len(jobs), "wall": round(wall, 1), "cpu": round(sum(asked[d]["cpu"] for d in jobs), 1),
             "cpu_all": round(sum(r["cpu"] for r in asked.values()), 1), "over_budget": sum(bool(r["over"]) for r in asked.values()), "scanned": len(seen), "scan_wall": round(looked, 1), "workers": workers, "budget": budget,
             "min_share": min_share, "checker": code}
    return rows, stats


def known(row):
    """What the plug-ins say about a region, in one word. `census.verdict` decides."""
    if row is None:
        return "not asked"
    if not row["sound"]:
        return "not proved"
    much, _ = census.verdict(row)
    return {"identified": "known", "none": "float" if row.get("float") else "other" if row["proofs"] else "nothing"}.get(much, much)


ORDER = ("not asked", "not proved", "nothing", "float", "other", "shape", "one case", "varlen", "mixers", "float law", "composed", "cases", "known")
EXPLAINED = ORDER[6:]
WITHOUT = {"old kinds": census.leans_on_newer, "firm": census.leans_on_one_case}  # parts of `explained`: what is left without such claims
PLACES = ("whole", "pieces", "fast", "around", "declined", "none")  # these add up to 100
SHARES = (*PLACES, *EXPLAINED[::-1], "explained", *WITHOUT, "shape", "other", "float", "pieces+", "fast+", "scalar", "scalar whole", "scalar known", "scalar explained", "simd")


def score(profile, rows):
    """The shares of each workload, and what is left to do in it: [(share, function, region key or None, why)]."""
    out, left = {}, {}
    for w, p in profile["workloads"].items():
        n, todo = collections.Counter(), collections.Counter()
        for kind, llvm, name, keys, inside, vector, k in p["cells"]:
            entries = [profile["regions"][x] for x in keys]
            states = {e["state"] for e in entries}
            if kind == REGION:
                state = "declined" if "declined" in states else "fast" if "fast" in states else "whole"
            else:
                state = "around" if kind == AROUND and states == {"whole"} else "none"
            if state in ("declined", "none") and inside and all(profile["regions"][x]["state"] == "whole" for x in inside):
                state, keys = "pieces", inside
            much = min((known(rows.get(x)) for x in keys), key=ORDER.index) if state in ("whole", "pieces", "fast") else None
            if much in EXPLAINED:
                n["kinds", state, much] += k
                for name, leans in WITHOUT.items():
                    n["kinds", state, name] += k * (not any(leans(rows[x]) for x in keys))
            n["rust"] += k
            n["simd"] += k * vector
            n[state] += k
            scalar = llvm is False
            n["scalar"] += k * scalar
            if state == "whole":
                n[much] += k
                n["scalar whole"] += k * scalar
                n["scalar known"] += k * (scalar and much == "known")
                n["explained"] += k * (much in EXPLAINED)
                n["scalar explained"] += k * (scalar and much in EXPLAINED)
            elif state in ("pieces", "fast"):
                n[state + "+"] += k * (much in EXPLAINED)
            if state == "declined":
                bad = next(x for x in keys if profile["regions"][x]["state"] == "declined")
                n["why", "+".join(sorted({u["reason"] for u in profile["regions"][bad]["contract"]["unaccounted"]}))] += k
                todo[name, bad, "declined"] += k
            elif state == "none":
                n["why", BETWEEN if kind == AROUND else kind] += k
                todo[name, None, BETWEEN if kind == AROUND else kind] += k
            elif state != "around" and much not in EXPLAINED:
                todo[name, keys[0], {"fast": "fast path only, ", "pieces": "piece, "}.get(state, "") + much] += k
        total = n["rust"] or 1
        n.update({name: n["kinds", "whole", name] for name in WITHOUT})
        out[w] = {"ms": round(p["ms"], 3), "instructions": n["rust"] + p["libc"], "outside_libc": n["rust"], **{s: 100 * n[s] / total for s in SHARES},
                  "kinds": {state: {kind: 100 * n["kinds", state, kind] / total for kind in (*EXPLAINED[::-1], *WITHOUT)} for state in ("whole", "fast", "pieces")},
                  "why": {k[1]: 100 * v / total for k, v in sorted(((k, v) for k, v in n.items() if isinstance(k, tuple) and k[0] == "why"), key=lambda x: -x[1])}}
        left[w] = [(100 * v / total, *what) for what, v in todo.most_common()]
    return out, left


# -- report ---------------------------------------------------------------------------------------------------

def report(split, profile, rows, scores, left, top=12):
    head = PLACES, (*EXPLAINED[::-1], "explained", *WITHOUT), ("shape", "other", "float", "pieces+", "fast+"), ("scalar", "scalar whole", "scalar known", "scalar explained", "simd")
    short = {"known": "one law", "float": "fp no law", "scalar whole": "whole", "scalar known": "one law", "scalar explained": "explained"}
    print(f"\n{split.upper()}, {len(scores)} workloads. % of the instructions outside libc. The first six add up to 100. Second group: `explained` is the sum of the seven before it, `old kinds` what is left of it without mixers, varlen and float laws, `firm` without `one case`. "
          "Last group: share in functions that LLVM left scalar, how much of it is whole, one law and explained, share of vector instructions. ms: native, median of 5, noisy")
    print(f"{'workload':20}{'Minstr':>8}{'ms':>8} |" + " |".join("".join(f"{short.get(c, c):>10}" for c in g) for g in head) + " |  largest part without a contract")
    line = lambda r: " |".join("".join(f"{r[c]:10.1f}" for c in g) for g in head)  # noqa: E731
    for w, r in scores.items():
        print(f"{w:20}{r['outside_libc'] / 1e6:8.1f}{r['ms']:8.2f} |{line(r)} |  " + ", ".join(f"{k} {v:.0f}" for k, v in list(r["why"].items())[:2] if v >= 1))
    mean = {s: statistics.mean(r[s] for r in scores.values()) for s in SHARES}
    print(f"{'mean, equal weight':36} |{line(mean)} |")
    print("explained, by the kind of claim, mean % of the workloads:")
    print(f"  {'':12}" + "".join(f"{short.get(k, k):>10}" for k in (*EXPLAINED[::-1], "all", *WITHOUT)))
    for state in ("whole", "fast", "pieces"):
        of = {k: statistics.mean(r["kinds"][state][k] for r in scores.values()) for k in (*EXPLAINED[::-1], *WITHOUT)}
        print(f"  {state:12}" + "".join(f"{v:10.2f}" for v in (*(of[k] for k in EXPLAINED[::-1]), sum(of[k] for k in EXPLAINED), *(of[k] for k in WITHOUT))))
    print("linked crates of the other split, and the most any workload executes in them:", "; ".join(f"{p} {x[2]}%" + (f" of {x[1]}" if x[2] else "") for p, x in profile["mixed"].items()) or "none")
    bad = [r["contract"]["metadata"]["demangled"] for r in profile["regions"].values() for u in r["contract"]["unaccounted"] if u["reason"] == "invalid_contract"]
    if bad:
        print("executed regions whose contract does not fit the schema:", ", ".join(bad))
    everything = [(share, w, *rest) for w, l in left.items() for share, *rest in l]
    for title, test in (("no contract", lambda key, why: why == "declined" or key is None), ("a contract, but no law", lambda key, why: why != "declined" and key is not None)):
        print(f"largest parts with {title}, % of the workload:")
        for share, w, name, key, why in sorted((x for x in everything if test(x[3], x[4])), key=lambda x: -x[0])[:top]:
            print(f"  {share:5.1f}  {w:20}{hotspot(profile, name, key, why)}")
    return mean


def hotspot(profile, name, key, why):
    text = profile["demangled"][name][:90]
    if key is None:
        return f"{text}: {why}"
    c = profile["regions"][key]["contract"]
    m = c["metadata"]
    reasons = "; ".join(sorted({f"{u['reason']} {u['detail'][:70]}" for u in c["unaccounted"]}))[:240] if why == "declined" else why
    return f"{text} {c['kind'].split('_')[0]} {m['region_id'].rsplit('#')[-1]} at {m.get('source', '?').rsplit('/', 1)[-1]}, {m['instructions']} instructions: {reasons}"


def compare(old, new):
    for split, r in new["splits"].items():
        was = old["splits"].get(split)
        if was is None:
            continue
        print(f"\n{split}: change since the earlier run, in points")
        both, some = [w for w in r["workloads"] if w in was["workloads"]], ("whole", "pieces", "fast", *EXPLAINED[::-1], "explained", *WITHOUT, "pieces+", "fast+", "scalar explained")

        def before(x, s):
            """Earlier runs had only `known`, and later ones neither `old kinds` nor `firm`: it was all there was."""
            explained = lambda s: x.get(s, x[s.replace("explained", "known")])  # noqa: E731
            return x.get(s, explained("explained")) if s in WITHOUT else explained(s) if "explained" in s else x.get(s, 0)
        moved = {w: {s: r["workloads"][w][s] - before(was["workloads"][w], s) for s in some} for w in both}
        for w, d in {**moved, f"mean of {len(both)}": {s: statistics.mean(d[s] for d in moved.values()) for s in some} if both else {}}.items():
            if any(abs(v) >= 0.05 for v in d.values()) or w.startswith("mean"):
                print(f"  {w:20}" + "".join(f"   {s} {v:+.1f}" for s, v in d.items() if abs(v) >= 0.05))
        for s in ("whole", "explained", *WITHOUT, "fast+", "pieces+", "scalar explained") if both else ():
            a, b = (statistics.mean(x) for x in ([before(was["workloads"][w], s) for w in both], [r["workloads"][w][s] for w in both]))
            print(f"  mean {s:17}{a:7.2f} -> {b:6.2f} %" + (f" ({b / a:.3f}x)" if a else ""))
        ratio = statistics.geometric_mean(r["workloads"][w]["ms"] / was["workloads"][w]["ms"] for w in both) if both else 1
        print(f"  native time {ratio:.3f}x (geometric mean)")
    a, b = old["proofs"], new["proofs"]
    print(f"proof time of all regions: {a['cpu_all']:.0f} -> {b['cpu_all']:.0f} CPU s ({a['regions']} -> {b['regions']} regions)")


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=("train", "val", "both"), default="both")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--budget", type=int, default=20)
    p.add_argument("--min-share", type=float, default=0.1)
    p.add_argument("--against", type=Path)
    for flag in ("--discover-only", "--fresh", "--lock", "--use-scan", "--no-scan"):
        p.add_argument(flag, action="store_true")
    a = p.parse_args(argv)
    splits = corpus.SPLITS if a.split == "both" else (a.split,)
    steps, start = {}, time.monotonic()

    def done(what):
        nonlocal start
        steps[what], start = round(time.monotonic() - start, 1), time.monotonic()
        print(f"{what}: {steps[what]} s", flush=True)

    if not a.discover_only:
        plugin()
        with ThreadPoolExecutor(len(splits)) as pool:
            list(pool.map(lambda s: build(s, max(1, a.workers // len(splits)), a.lock), splits))
        done("build")
        todo = [(s, w) for s in splits for w in workloads(s)]
        with ThreadPoolExecutor(a.workers) as pool:
            counted = dict(zip(todo, pool.map(lambda x: callgrind(*x), todo)))
        for (_, w), (result, _) in counted.items():
            if a.lock:
                corpus.WORKLOADS[w]["result"] = result
            elif corpus.WORKLOADS[w]["result"] != result:
                raise SystemExit(f"{w}: computed {result}, the manifest expects {corpus.WORKLOADS[w]['result']}")
        if a.lock:
            (HERE / "manifest.json").write_text(json.dumps(corpus.MANIFEST, indent=1) + "\n")
        done("callgrind")
        with ProcessPoolExecutor(len(splits)) as pool:
            for f in [pool.submit(attribute, s, {w: counted[s, w] for w in workloads(s)}) for s in splits]:
                f.result()
        done("attribute")
    profiles = {s: json.loads((OUT / s / "profile.json").read_text()) for s in splits}
    for s in splits:
        if profiles[s]["inputs"] != inputs(s):
            print(f"WARNING: the plugin, the crates or the workloads of {s} changed since they were profiled. Run without --discover-only.")
    rows, stats = prove(profiles, a.workers, a.budget, a.min_share, a.fresh, True if a.use_scan else False if a.no_scan else None)
    done("prove")
    results = {"commit": corpus.git(ROOT, "rev-parse", "HEAD"), "proofs": stats, "seconds": steps, "splits": {}}
    for s in splits:
        scores, left = score(profiles[s], rows)
        results["splits"][s] = {"mean": report(s, profiles[s], rows, scores, left), "workloads": scores,
                                "left": {w: [[round(x[0], 2), hotspot(profiles[s], *x[1:])] for x in l if x[0] >= 1] for w, l in left.items()}}
    print(f"\n{stats['regions']} different regions, {stats['proved_now']} proved now in {stats['wall']} s ({stats['cpu']} CPU s, {a.workers} workers; pare-scan {stats['scan_wall']} s of it for {stats['scanned']} regions), "
          f"{stats['over_budget']} over the budget of {a.budget} s in some plug-in")
    (OUT / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    if a.against:
        compare(json.loads(a.against.read_text()), results)
    changed = [c for s in splits for c in {corpus.WORKLOADS[w]["crate"] for w in workloads(s)} if corpus.dirty(c)]
    print("checkouts with changes:", changed or "none")


if __name__ == "__main__":
    main(sys.argv[1:])
