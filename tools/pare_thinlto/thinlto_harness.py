#!/usr/bin/env python3
"""Does ThinLTO open the calls into other crates that stop Pare today, and what does that cost?

    python3 -B tools/pare_thinlto/thinlto_harness.py build MODE ARM     ARM: native, survey, pare or placebo
    python3 -B tools/pare_thinlto/thinlto_harness.py cover MODE         profile the survey build, prove, score it
    python3 -B tools/pare_thinlto/thinlto_harness.py plan MODE          prove hints and x86 kernels for the functions that run
    python3 -B tools/pare_thinlto/thinlto_harness.py count MODE         instructions of every workload, in every arm that was built
    python3 -B tools/pare_thinlto/thinlto_harness.py tests MODE CRATE.. a crate's own tests, native and with everything Pare can prove in them
    python3 -B tools/pare_thinlto/thinlto_harness.py compile MODES N    round N of the compile times: every arm of every mode once, from nothing

report.py makes the tables.

MODE is off, thin100 or thin300 (builds.py). The program is the Training split of tools/pare_bench with all its workloads.

  native    rustc without any plugin
  survey    all three plugins look on: contracts, fingerprints. Nothing is changed, so its code is the code of `native`, and that is checked
  pare      proved hints and the `safe` x86 kernels in one build, no profile. The kernels go first; a function that has one gets no hints
  placebo   the functions with hints are simplified once more and nothing else. What this arm gains is not due to a proof

ThinLTO changes native code as well. So Pare is compared with native of the same mode only, and modes with each other in a column of their own.

One process does one step, serially. Start it through pare_slot.py. Every step leaves its result in target/pare-thinlto/modes/MODE.
"""
import argparse
import collections
import fcntl
import filecmp
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools", ROOT / "tools/pare_bench"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import corpus  # noqa: E402
import runtime_bench as rb  # noqa: E402
from pare_thinlto import builds  # noqa: E402

os.environ.setdefault("EVIS_USE_LIBEVIS", "0")  # the plugins of `builds.load` are the old ones, so the proofs have to be about those

BASE = builds.OUT / "modes"
SPLIT = "train"  # Val-1 has been used up, Val-2 and later are blind. Nothing here may be chosen by them
ARMS = ("native", "survey", "pare", "placebo")
# One set of options for everything, so that the program that is counted is the one that is timed. v3 is what coverage was always measured
# with, ADX is for the limb kernel. What v3 already has is named once more, since the kernel plugin reads the attribute `target-features` only, and
# rustc does not write there what follows from `target-cpu`. Without relro Callgrind can always read the symbols.
FLAGS = ("-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ctarget-feature=+avx2,+bmi,+bmi2,+adx,+64bit", "-Cdebuginfo=2", "-Crelro-level=off")
CONTRACT = {f"PARE_CONTRACT_{k}": v for k, v in rb.MODES.items()}


FOLDER = {"off": "lto-off"}  # as long as the others: some workloads execute a little more with a longer path


def home(mode):
    return BASE / FOLDER.get(mode, mode)


def where(mode):
    return home(mode) / SPLIT


# One run of these workloads takes 0.05 to 20 ms. The clock of the shortest ones shows page faults and cold caches more than code. So the copy
# of the program that is built here can do its work REPS times. It prints the time of the first run and the median of the others.
ONCE = """            let start = std::time::Instant::now();
            let result = $work;
            eprintln!("{}", start.elapsed().as_nanos());
"""
OFTEN = """            let reps = std::env::var("REPS").map_or(1, |x| x.parse::<usize>().unwrap());
            let mut each: Vec<u128> = Vec::with_capacity(reps);
            let result = loop {
                let start = std::time::Instant::now();
                let result = $work;
                each.push(start.elapsed().as_nanos());
                if each.len() >= reps {
                    break result;
                }
            };
            let first = each[0];
            let rest = if reps > 1 { &mut each[1..] } else { &mut each[..] };
            rest.sort();
            eprintln!("{} {}", first, rest[rest.len() / 2]);
"""


def main_rs(split):
    text = (rb.HERE / f"{split}.rs").read_text()
    if text.count(ONCE) != 1:
        raise SystemExit(f"{split}.rs has another clock than expected")
    return text.replace(ONCE, OFTEN)


def source(split=SPLIT):
    """The program and its crates, exported from the pinned commits. All modes share it."""
    w, lock = BASE / ("source" if split == SPLIT else f"source-{split}"), rb.HERE / f"{split}.lock"
    manifest, pinned, main = w / "bin/Cargo.toml", w / "bin/Cargo.lock", w / "bin/src/main.rs"
    toml, program = rb.cargo_toml(split), main_rs(split)
    if not (pinned.is_file() and manifest.is_file() and pinned.read_bytes() == lock.read_bytes() and manifest.read_text() == toml):
        shutil.rmtree(w, ignore_errors=True)
        for crate in dict.fromkeys(corpus.WORKLOADS[x]["crate"] for x in rb.workloads(split)):
            rb.export(crate, w / "src" / crate)
        (w / "bin/src").mkdir(parents=True)
        builds.write(manifest, toml)
        shutil.copy(lock, pinned)
    if not main.is_file() or main.read_text() != program:
        builds.write(main, program)
    return w


def current(folder, made_from=None):
    """Was this build made from the program and with the options as they are now?"""
    record = builds.reread(Path(folder) / "build.json")
    return isinstance(record, dict) and record.get("main") == (made_from or stamp())


def digest(split, *options):
    """What a build of this split is made from: the program, its crates, the options, the compiler."""
    return hashlib.sha256("\n".join([main_rs(split), rb.cargo_toml(split), (rb.HERE / f"{split}.lock").read_text(), builds.compiler(), *options]).encode()).hexdigest()[:16]


def stamp():
    return digest(SPLIT, *FLAGS, repr(builds.MODES))


def target(mode, arm):
    return where(mode) / ("target" if arm == "survey" else f"target-{arm}")  # runtime_bench.py expects this name


def program(mode, arm):
    return builds.program(target(mode, arm), "workloads")


def update(path, key, value):
    """Set one entry of a JSON file. Several processes may do this to the same file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        known = json.loads(path.read_text()) if path.exists() else {}
        known[key] = value
        builds.write(path, json.dumps(known, indent=1))


def done(path, key):
    """Is this entry there, and from the programs as they are now? Then a step that was interrupted does not repeat it."""
    return path.exists() and json.loads(path.read_text()).get(key, {}).get("main") == stamp()


def save(mode, key, value):
    update(home(mode) / "results.json", key, value)


def results(mode):
    path = home(mode) / "results.json"
    return json.loads(path.read_text()) if path.exists() else {}


def same_code(a, b):
    """Is .text of two programs the same, byte for byte?"""
    out = []
    for i, x in enumerate((a, b)):
        out.append(Path(f"{b}.text{i}"))
        subprocess.run(["objcopy", "-O", "binary", "--only-section=.text", x, out[-1]], check=True)
    same = filecmp.cmp(*out, shallow=False)
    for x in out:
        x.unlink()
    return same


def build(mode, arm):
    if arm not in ARMS:
        raise SystemExit(f"no such arm: {arm}. There are {' '.join(ARMS)}")  # what is none of the others would be built as the placebo
    w = where(mode)
    w.mkdir(parents=True, exist_ok=True)
    src = source()
    for link in ("src", "bin"):
        if not (w / link).exists():
            (w / link).symlink_to(src / link)
    options, env = [*FLAGS, "--cap-lints=allow"], {}
    if arm == "survey":
        for x in ("contracts", "survey", "record"):
            shutil.rmtree(w / x, ignore_errors=True)
            (w / x).mkdir(parents=True)
        options += builds.load("contract", "x86_lower", "hints")
        env = {"PARE_CONTRACT_OUT": w / "contracts", "PARE_X86_SURVEY": w / "survey", "PARE_HINTS_RECORD": w / "record", **CONTRACT}
    elif arm != "native":
        if not current(target(mode, "native")):
            build(mode, "native")  # what is timed against each other is made from the same text
        if results(mode).get("plan", {}).get("main") != stamp():
            plan(mode)  # a proof is about one version of a function, and the plugins refuse it for any other
        for x in (f"{arm}.stats.jsonl", *(("x86.log.jsonl",) if arm == "pare" else ())):
            (w / x).unlink(missing_ok=True)
        options += builds.load("x86_lower", "hints")  # in this order: hooks run in the order in which plugins are loaded
        env = {"PARE_HINTS_FILE": w / "hints.json", "PARE_HINTS_STATS": w / f"{arm}.stats.jsonl"}
        env |= {"PARE_X86_PLAN": w / "x86_plan.json", "PARE_X86_LOG": w / "x86.log.jsonl"} if arm == "pare" else {"PARE_HINTS_PLACEBO": 1}
    row = builds.build(w / "bin", mode, target(mode, arm), options, main=stamp(), **env)
    row["text"] = text_size(program(mode, arm))
    row["load"] = round(os.getloadavg()[0], 1)
    save(mode, f"build {arm}", row)
    if arm == "pare" and results(mode)["plan"]["safe"] and '"lowered"' not in (w / "x86.log.jsonl").read_text():
        raise SystemExit(f"{mode}: none of the planned kernels was used, {w / 'x86.log.jsonl'} says why")
    if arm in ("native", "survey") and all(current(target(mode, a)) for a in ("native", "survey")):
        save(mode, "survey is native", same_code(program(mode, "native"), program(mode, "survey")))
    print(mode, arm, json.dumps(row), "survey is native:", results(mode).get("survey is native"), flush=True)


def text_size(path):
    for line in subprocess.run(["size", "-A", path], capture_output=True, text=True, check=True).stdout.splitlines():
        if line.startswith(".text "):
            return int(line.split()[1])


# -- coverage -------------------------------------------------------------------------------------------------------------

def cover(mode, budget=20):
    """Where the instructions go and what is known about these places. The means are those of runtime_bench.py."""
    rb.OUT = home(mode)
    counted = {w: rb.callgrind(SPLIT, w) for w in rb.workloads(SPLIT)}
    wrong = [w for w, (result, _) in counted.items() if result != corpus.WORKLOADS[w]["result"]]
    if wrong:
        raise SystemExit(f"{mode}: wrong results: {wrong}")
    rb.attribute(SPLIT, counted)
    print(f"{mode}: profiled", flush=True)
    prove(mode, budget)


def prove(mode, budget=20):
    profile = json.loads((where(mode) / "profile.json").read_text())
    rb.OUT = BASE  # one store of proofs for all modes
    rows, stats = rb.prove({SPLIT: profile}, 1, budget, 0.1, False)
    scores, left = rb.score(profile, rows)
    stop = blockers(mode, profile)
    save(mode, "cover", {"stats": stats, "workloads": {w: {**scores[w], "stopped": stop[w]} for w in scores},
                         "left": {w: [[round(x[0], 2), rb.hotspot(profile, *x[1:])] for x in l if x[0] >= 1] for w, l in left.items()}})
    print(f"{mode}: {stats['regions']} regions, {stats['proved_now']} proved now in {stats['cpu']} CPU s", flush=True)


ALLOCATOR = re.compile(r"___?rust_(?:alloc|dealloc|realloc|no_alloc_shim)|__rustc::__rust_|\b(?:malloc|calloc|realloc|free|posix_memalign|aligned_alloc)$")
STD = {"std", "core", "alloc", "hashbrown", "memchr", "std_detect", "compiler_builtins", "panic_unwind", "rustc_demangle", "gimli", "addr2line", "object", "miniz_oxide"}
CALLS = ("external_call", "unsupported_call")


def crate_of(name):
    """The crate that a demangled function is from. An implementation of a trait is in the crate of the type or in that of the trait, and if one of them is
    std it is the other: `<semver::Identifier as core::ops::Drop>::drop` is from semver, `<alloc::vec::Vec<u8> as bytes::Buf>::get` from bytes."""
    first = lambda text: next(iter(re.findall(r"(?<![\w:])([a-z_][a-z0-9_]*)(?:\[[0-9a-f]+\])?::", text)), None)  # noqa: E731
    if not name.startswith("<"):
        return first(name) or "c"
    depth, parts, start = 0, [], 1
    for i, x in enumerate(name):
        if x == ">" and name[i - 1] == "-":  # the arrow of a function type
            continue
        depth += (x == "<") - (x == ">")
        if depth == 1 and name.startswith(" as ", i):
            parts.append(name[start:i])
            start = i + 4
        if depth == 0:
            parts.append(name[start:i])
            break
    crates = [c for c in map(first, parts) if c]
    return next((c for c in crates if c not in STD), crates[0] if crates else "core")


def kind_of(reason, detail, plain):
    """What sort of obstacle is this?"""
    if reason in CALLS:
        if ALLOCATOR.search(detail):
            return "allocator"
        if reason == "unsupported_call":  # the way of calling is the obstacle, wherever the function is
            return "structure"
        crate = crate_of(plain.get(detail, detail))
        return "std" if crate in STD else "libc" if crate == "c" else "other crate"
    return {"inline_asm": "black_box", "indirect_call": "indirect call", "atomic_mem": "atomics", "visited_too_early": "visited too early"}.get(reason, "structure")


def blockers(mode, profile):
    """{workload: {touched: {kind: %}, alone: {kind: %}, crates: {function of another crate: %}, callee: {state: %}}}, in % of the instructions outside libc.

    A place counts if it has no complete contract: declined, code between loops, or described on its fast path only. `alone` is what a
    single kind of obstacle stops, after following calls of functions of the same crate to the end of the chain. `touched` counts a place once for
    every kind that it meets. `callee` divides what only other crates stop by what their functions look like in their own crate: `whole` if all that
    are called there have a complete contract, so that a summary would open the place without any inlining. `visited too early` is an obstacle that is none: the
    called function has a complete contract, but the plugin got to its caller first. It happens under fat LTO only."""
    regions, wanted, itself = collections.defaultdict(list), re.compile(r'"function"'), collections.defaultdict(set)
    for f in (where(mode) / "contracts").glob("*.jsonl"):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if wanted.search(line):
                    c = json.loads(line)
                    if "metadata" in c and c["kind"] != "straight_block":
                        why = c["unaccounted"] if not c["contract_complete"] else c.get("fallback", {}).get("instead_of", ())
                        if c["kind"] in ("function", "acyclic_function"):
                            itself[c["metadata"]["function"]].add("declined" if not c["contract_complete"] else "fast path" if why else "whole")
                        regions[c["metadata"]["module"], c["metadata"]["function"]].append((c["metadata"]["region_id"], {(u["reason"], u["detail"]) for u in why}))
    modules = collections.defaultdict(set)
    for module, function in regions:
        modules[function].add(module)

    def leaves(module, function, region=None, seen=()):
        """What finally stops this function, or this region of it."""
        out = set()
        for name, why in regions.get((module, function), ()):
            if region is not None and name != region:
                continue
            for reason, detail in why:
                if reason == "incomplete_callee":
                    callee = detail.split(": ")[0]
                    if callee not in seen:
                        out |= leaves(module, callee, None, (*seen, function)) or {("visited_too_early" if "whole" in itself.get(callee, ()) else "structure", callee)}
                elif reason not in ("incomplete_child_loop", "recursive_call"):
                    out.add((reason, detail))
                elif reason == "incomplete_child_loop" and region is not None:
                    out |= leaves(module, function, detail, (*seen, function)) if detail != region else set()
        return out

    stopped, names = {}, set()
    for w, p in profile["workloads"].items():
        rows = []
        for place, _, name, keys, inside, _, n in p["cells"]:
            states = {profile["regions"][k]["state"] for k in keys}
            if place in (rb.STD, rb.MISSING) or states == {"whole"}:
                continue
            found = set()
            for k in keys:
                module, region = k.split("|", 1)
                if profile["regions"][k]["state"] != "whole":
                    found |= leaves(module, name, region)
            if not found:  # code between loops, whose function as a whole has no contract
                for module in modules.get(name, ()):
                    found |= leaves(module, name)
            rows.append((found, n))
            names |= {d for r, d in found if r in CALLS}
        stopped[w] = rows
    plain = dict(zip(sorted(names), subprocess.run(["c++filt", "-s", "rust"], input="".join(f"{x}\n" for x in sorted(names)), capture_output=True, text=True, check=True).stdout.splitlines()))
    out = {}
    for w, rows in stopped.items():
        total = sum(c[-1] for c in profile["workloads"][w]["cells"]) or 1
        touched, alone, crates, callee = (collections.Counter() for _ in range(4))
        for found, n in rows:
            kinds = {kind_of(r, d, plain) for r, d in found} or {"structure"}
            for k in kinds:
                touched[k] += 100 * n / total
            if len(kinds) == 1:
                alone[next(iter(kinds))] += 100 * n / total
                if kinds == {"other crate"}:
                    states = set().union(*(itself.get(d) or {"not compiled here"} for r, d in found if kind_of(r, d, plain) == "other crate"))
                    callee[next(x for x in ("not compiled here", "declined", "fast path", "whole") if x in states)] += 100 * n / total
            for f in {plain.get(d, d) for r, d in found if kind_of(r, d, plain) == "other crate"}:
                crates[re.sub(r"\[[0-9a-f]+\]", "", f)] += 100 * n / total
        out[w] = {k: {a: round(b, 2) for a, b in v.most_common(12)} for k, v in (("touched", touched), ("alone", alone), ("crates", crates), ("callee", callee))}
    return out


def reach(mode):
    """`cover` without the proofs: only which places have a complete contract."""
    rb.OUT = home(mode)
    counted = {w: rb.callgrind(SPLIT, w) for w in rb.workloads(SPLIT)}
    wrong = [w for w, (result, _) in counted.items() if result != corpus.WORKLOADS[w]["result"]]
    if wrong:
        raise SystemExit(f"{mode}: wrong results: {wrong}")
    rb.attribute(SPLIT, counted)
    profile = json.loads((where(mode) / "profile.json").read_text())
    scores, stop = rb.score(profile, {})[0], blockers(mode, profile)
    save(mode, "reach", {w: {**{k: scores[w][k] for k in rb.PLACES}, "instructions": scores[w]["instructions"], "stopped": stop[w]} for w in scores})


def stopped(mode):
    """Look at the obstacles again, without proving anything."""
    profile, known = json.loads((where(mode) / "profile.json").read_text()), results(mode)
    step = "cover" if "cover" in known else "reach"
    for w, row in blockers(mode, profile).items():
        (known[step]["workloads"] if step == "cover" else known[step])[w]["stopped"] = row
    save(mode, step, known[step])


# -- hints and kernels ------------------------------------------------------------------------------------------------------

def running(profile, share=0.05):
    """Functions that make up at least `share` percent of some workload. Under ThinLTO the whole of std is compiled as well, and to prove hints
    for functions that never run would change no result here."""
    most = collections.Counter()
    for p in profile["workloads"].values():
        total, mine = sum(c[-1] for c in p["cells"]) or 1, collections.Counter()
        for c in p["cells"]:
            mine[c[2]] += 100 * c[-1] / total
        for f, v in mine.items():
            most[f] = max(most[f], v)
    return {f for f, v in most.items() if v >= share}


def narrow(contracts, out, hot):
    """Copy the contracts of the functions `hot`, and of all that they run."""
    from pare_contract import schema
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    kept = 0
    for f in sorted(contracts.glob("*.jsonl")):
        lines, here, last = [], {}, None
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                c = json.loads(line)
                if "metadata" in c:
                    here[c["metadata"]["module"], c["metadata"]["region_id"]] = len(lines)
                    lines.append((c, line))
                elif c["schema"] == schema.SUMMARY:
                    last = line
        stack, keep = [i for i, (c, _) in enumerate(lines) if c["metadata"]["function"] in hot], set()
        while stack:
            i = stack.pop()
            if i in keep:
                continue
            keep.add(i)
            c = lines[i][0]
            for e in c.get("effects", ()) if c["contract_complete"] else ():
                k = e.get("child" if e["kind"] == "loop_call" else "callee") if e["kind"] in schema.CALLS else None
                j = here.get((c["metadata"]["module"], k))
                if j is not None:
                    stack.append(j)
        if keep and not last:
            raise SystemExit(f"{f}: no summary at its end, so the compiler was stopped in the middle of it")
        if keep:
            (out / f.name).write_text("".join(lines[i][1] for i in sorted(keep)) + last)
            kept += len(keep)
    return kept


def plan(mode, budget=12):
    from pare_opt_hints import planner as hints
    from pare_opt_x86 import kernels, planner as x86
    if not current(target(mode, "survey")):
        build(mode, "survey")
        cover(mode)
    w, start = where(mode), time.process_time()
    hot = running(json.loads((w / "profile.json").read_text()))
    n = narrow(w / "contracts", w / "contracts-hot", hot)
    print(f"{mode}: {len(hot)} functions run, {n} regions", flush=True)
    entries, _, refused = x86.make(w / "contracts-hot", w / "survey", 1)
    safe = [e for e in entries if e["kind"] != "scan"]  # how long a scan will be is not known without a profile, and short ones lose
    kernels.write_plan(w / "x86_plan.json", safe)
    print(f"{mode}: kernels {dict(collections.Counter(e['kind'] for e in entries))}", flush=True)
    os.environ["PARE_CONTRACT_CACHE"] = str(BASE / "hint-cache")
    m = hints.plan(w / "contracts-hot", w / "record", 1, budget, log=lambda *x: print(*x, flush=True))
    (w / "hints.json").write_text(hints.seal(m))
    save(mode, "plan", {"main": stamp(), "functions": len(hot), "regions": n, "kernels": dict(collections.Counter(e["kind"] for e in entries)), "safe": len(safe), "hints": m["summary"], "own_cpu": round(time.process_time() - start, 1)})
    print(f"{mode}: {json.dumps(m['summary'])}", flush=True)


# -- what it does to the program -------------------------------------------------------------------------------------------------

def count(mode):
    """Instructions inside each workload. The path of the program has the same length in every arm."""
    arms, w = [a for a in ("native", "pare", "placebo") if program(mode, a).exists()], where(mode)
    (w / "run").mkdir(exist_ok=True)
    rows = {}
    for a in arms:
        link = w / "run" / f"{a:_<8}"
        link.unlink(missing_ok=True)
        link.symlink_to(program(mode, a))
        for name in rb.workloads(SPLIT):
            out = w / f"{name}.count"
            r = subprocess.run(["valgrind", "--tool=callgrind", f"--callgrind-out-file={out}", f"--toggle-collect=*work_{name}*", link, name, BASE / "source/src"], capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f"{mode} {a} {name}: {r.stderr[-600:]}")
            n = int(re.search(r"^(?:summary|totals): (\d+)", out.read_text(), re.M).group(1))
            out.unlink()
            rows.setdefault(name, {})[a] = n
            if not n:
                raise SystemExit(f"{mode} {a} {name}: Callgrind counted nothing")
            rows[name].setdefault("wrong", []).extend([a] * (r.stdout.split()[1] != corpus.WORKLOADS[name]["result"]))
    log = [json.loads(x) for x in (w / "x86.log.jsonl").read_text().splitlines()] if (w / "x86.log.jsonl").exists() else []
    done = collections.Counter(f"{x['kind']} {x['action']}{': ' + x['why'] if x['why'] else ''}" for x in log)
    from pare_opt_hints import bench_hints
    said = {}
    for a in ("pare", "placebo"):
        d = w / f"stats-{a}"
        if (w / f"{a}.stats.jsonl").exists():
            d.mkdir(exist_ok=True)
            shutil.copy(w / f"{a}.stats.jsonl", d / "stats.jsonl")
            said[a] = {k: v for k, v in bench_hints.stats(d).items() if k in ("applied", "functions", "rejected_functions", "skipped")}
    save(mode, "count", {"workloads": rows, "kernels": dict(done), "hints": said})
    print(mode, json.dumps({"kernels": dict(done), "hints": said}), "wrong:", [n for n, r in rows.items() if r["wrong"]], flush=True)


# -- what it costs to compile ---------------------------------------------------------------------------------------------------

def compile_times(modes, n):
    """One round: native, survey and pare of every mode, each built from nothing in a folder of its own. Odd rounds go backwards, so that a machine
    that slowly gets busier or hotter does not favour one arm. What the plans cost to prove is not in here, `plan` and `cover` say that."""
    order = [(m, a) for m in modes for a in ("native", "survey", "pare")]
    for m, a in order[::-1] if n % 2 else order:
        if done(BASE / "compile.json", f"{n} {m} {a}"):
            continue
        w, tmp = where(m), BASE / f"compile-{n}"
        shutil.rmtree(tmp, ignore_errors=True)
        env, options = {}, [*FLAGS, "--cap-lints=allow"]
        if a == "survey":
            for x in ("contracts", "survey", "record"):
                (tmp / x).mkdir(parents=True)
            options += builds.load("contract", "x86_lower", "hints")
            env = {"PARE_CONTRACT_OUT": tmp / "contracts", "PARE_X86_SURVEY": tmp / "survey", "PARE_HINTS_RECORD": tmp / "record", **CONTRACT}
        elif a == "pare":
            options += builds.load("x86_lower", "hints")
            env = {"PARE_HINTS_FILE": w / "hints.json", "PARE_X86_PLAN": w / "x86_plan.json"}
        before = builds.calm()
        row = builds.build(source() / "bin", m, tmp / "target", options, **env)
        after = round(builds.pace(), 2)
        if a != "survey" and not same_code(builds.program(tmp / "target", "workloads"), program(m, a)):
            raise SystemExit(f"{m} {a}: another build gave other code")
        update(BASE / "compile.json", f"{n} {m} {a}", {"cpu": row["cpu"], "wall": row["wall"], "pace": [before, after], "main": stamp()})
        print(n, m, a, row["cpu"], row["wall"], before, after, flush=True)
        shutil.rmtree(tmp)


# -- a crate's own tests ------------------------------------------------------------------------------------------------------

# Crates whose calls into other crates cost the most and that crate_tests.py does not have. Offline some of these cannot be built, which is then recorded.
MORE = {"claxon": ("claxon", ".", []), "lz4_flex": ("lz4_flex", ".", ["--lib", "--tests"]), "csv-core": ("rust-csv", "csv-core", []), "uuid": ("uuid", ".", ["--lib"]), "xml-rs": ("xml-rs", ".", [])}


def tests(mode, crate, budget=4):
    """The suite of a crate, native and with every hint and every kernel that can be proved in the crate and what it depends on, both linked in this mode.
    Functions of std, the test functions and packages that only the tests use are left as they are: to prove hints for them takes longer than everything
    else together."""
    from pare_opt_hints import planner as hints
    from pare_opt_x86 import crate_tests, kernels, planner as x86
    from pare_contract import schema
    repo, folder, more = {**MORE, **crate_tests.CRATES}[crate]
    w = BASE / "tests" / mode / crate
    shutil.rmtree(w, ignore_errors=True)
    for x in ("contracts", "survey", "record"):
        (w / x).mkdir(parents=True)
    rb.export(repo, w / "src")
    for file, pattern, text in crate_tests.EDITS.get(crate, []):
        f = w / "src" / file
        new, n = re.subn(pattern, text, f.read_text())
        assert n == 1, (file, pattern, n)
        f.write_text(new)
    f = w / "src" / folder / "Cargo.toml"  # what only benchmarks need, and one test of hex that compares the version with the README
    f.write_text(re.sub(r"(?m)^(?:criterion|version-sync) = .*\n", "", f.read_text()))
    if crate == "hex":
        shutil.rmtree(w / "src/benches")
        (w / "src/tests/version-number.rs").unlink()

    def cargo(arm, run, options, **env):
        r, wall, cpu = builds.cargo(w / "src" / folder, mode, w / f"target-{arm}", (*FLAGS, "--cap-lints=allow", *options), ("test", "--release"),
                                    (*more, *(() if run else ("--no-run",)), "--no-fail-fast", "--", *(("--test-threads=1",) if run else ())), **env)
        return r, cpu

    plain, cpu = cargo("native", True, ())
    before, suites = crate_tests.outcome(plain)
    row = {"crate": crate, "suites": suites, "cpu": round(cpu, 1)}
    if not suites:
        return {**row, "error": plain.stderr[-1500:]}
    said = subprocess.run(["cargo", "tree", "--offline", "-e", "normal", "--prefix", "none", "--format", "{p}"], cwd=w / "src" / folder, env=builds.clean(), capture_output=True, text=True, check=True).stdout
    packages = {x.split()[0] for x in said.splitlines() if x.strip()}
    row["packages"], only = sorted(packages), " ".join(packages)
    r, _ = cargo("survey", False, builds.load("contract", "x86_lower", "hints"), PARE_THINLTO_ONLY=only, PARE_CONTRACT_OUT=w / "contracts", PARE_X86_SURVEY=w / "survey", PARE_HINTS_RECORD=w / "record", **CONTRACT)
    if r.returncode:
        return {**row, "error": r.stderr[-1500:]}
    hot, crates = set(), {x.replace("-", "_") for x in packages | {crate_name(w / "src" / folder)}}
    for c in schema.load(w / "contracts", check=False).contracts:
        name = c["metadata"].get("demangled") or c["metadata"]["function"]
        if library_code(name, c["metadata"]["module"], crates):
            hot.add(c["metadata"]["function"])
    row["functions"] = len(hot)
    row["regions"] = narrow(w / "contracts", w / "contracts-hot", hot)
    entries, _, _ = x86.make(w / "contracts-hot", w / "survey", 1)
    kernels.write_plan(w / "x86_plan.json", entries)
    os.environ["PARE_CONTRACT_CACHE"] = str(BASE / "hint-cache")
    m = hints.plan(w / "contracts-hot", w / "record", 1, budget)
    (w / "hints.json").write_text(hints.seal(m))
    r, _ = cargo("pare", True, builds.load("x86_lower", "hints"), PARE_THINLTO_ONLY=only, PARE_HINTS_FILE=w / "hints.json", PARE_HINTS_STATS=w / "stats.jsonl", PARE_X86_PLAN=w / "x86_plan.json", PARE_X86_LOG=w / "x86.log.jsonl")
    after, again = crate_tests.outcome(r)
    log = [json.loads(x) for x in (w / "x86.log.jsonl").read_text().splitlines()] if (w / "x86.log.jsonl").exists() else []
    from pare_opt_hints import bench_hints
    said = bench_hints.stats(w)
    row.update(passed=sum(n for (_, x), n in before.items() if x == "ok"), failed_native=sorted(t for t, x in before if x == "FAILED"), same=before == after and suites == again,
               different=sorted(map(str, (after - before) + (before - after)))[:20], lowered=dict(collections.Counter(x["kind"] for x in log if x["action"] == "lowered")),
               hints=said.get("applied", 0), hints_skipped=said["skipped"])
    if not again:
        row["error"] = r.stderr[-1500:]
    for x in ("target-native", "target-survey", "target-pare", "contracts", "contracts-hot", "record"):  # large, and all of it can be made again
        shutil.rmtree(w / x, ignore_errors=True)
    return row


def crate_name(folder):
    """What rustc calls the library of a package, which need not be the name of the package: xml-rs is `xml`."""
    import tomllib
    said = tomllib.loads((folder / "Cargo.toml").read_text())
    return said.get("lib", {}).get("name", said["package"]["name"])


def library_code(name, module, crates):
    """Is this function from one of these crates, and not from std or from a test?"""
    return re.split(r"[.-]", module)[0] not in STD and crate_of(name) in set(crates) - STD and not re.search(r"::(?:tests?|test_\w+|\w+_tests?)(?:::|$)", name)


def all_tests(mode, crates):
    """Several processes may be given the same list. Each takes what no other has."""
    for crate in crates:
        folder = BASE / "tests" / mode
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / f"{crate}.lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if results(mode).get(f"tests {crate}", {}).get("main") == stamp():
                continue
            start = time.monotonic()
            row = {**tests(mode, crate), "main": stamp(), "seconds": 0}
            row["seconds"] = round(time.monotonic() - start)
            save(mode, f"tests {crate}", row)
            print(mode, json.dumps(row)[:900], flush=True)


# -- time ------------------------------------------------------------------------------------------------------------------------

def clock(modes, names, goal=0.008, most=32):
    """Pare against native of the same mode, and native of each mode against native of the first one, over random orders of functions. All programs
    take turns in the same rounds."""
    from pare_thinlto import adaptive_layout as al
    tags = {(m, a): f"{chr(97 + i)}{a[0]}" for i, m in enumerate(modes) for a in ("native", "pare")}
    folder = BASE / "orders"
    linkers = {" ".join(k): al.Orders(target(*k), tag, folder) for k, tag in tags.items()}
    against = {f"{m} pare": f"{m} native" for m in modes} | {f"{m} native": f"{modes[0]} native" for m in modes[1:]}
    for name in names:
        if done(BASE / "clock.json", name):
            continue
        pace = builds.calm()
        run = al.Clock(name, BASE / "source/src", corpus.WORKLOADS[name]["result"], cpu=al.quietest()).settle(linkers[f"{modes[0]} native"](1))
        row = slim(al.compare(linkers, run, goal, most=most, against=against, rounds=5 if run.reps == 2 else 15))
        row["clock"] = {"cpu": run.cpu, "runs": run.runs, "reps": run.reps, "repeated": run.repeated, "kept_disturbed": run.kept_disturbed, "pace": [pace, round(builds.pace(), 2)]}
        row["main"] = stamp()
        update(BASE / "clock.json", name, row)
        print(f"{name:18}" + ", ".join(f"{a} {r['mean']:.4f} +-{r['half_width']:.4f}" for a, r in row["ratio"].items()), f"({row['orders']}{'' if row['converged'] else ', NOT CONVERGED'})", row["clock"], flush=True)


def slim(r):
    return r | {"ratios": {a: [round(x, 5) for x in v] for a, v in r["ratios"].items()}, "times": {a: list(map(round, v)) for a, v in r["times"].items()}}


def check(p, a):
    """Every name before anything is built"""
    modes = a.mode.split(",") if a.step in ("clock", "compile") else [a.mode]
    if unknown := [m for m in modes if m not in builds.MODES]:
        p.error(f"no such modes: {' '.join(unknown)}. There are {' '.join(builds.MODES)}")
    known = ARMS if a.step == "build" else rb.workloads(SPLIT) if a.step == "clock" else None
    if a.step == "tests":
        from pare_opt_x86 import crate_tests
        known = (*MORE, *crate_tests.CRATES)
    if known and (not a.rest or (unknown := [x for x in a.rest if x not in known])):
        p.error(f"{a.step}: {'no such name: ' + ' '.join(unknown) if a.rest else 'nothing to do'}. There are {' '.join(known)}")
    if a.step == "compile" and not (len(a.rest) == 1 and a.rest[0].isdigit()):
        p.error("compile MODE,MODE N, with the number of the round")


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("build", "cover", "prove", "reach", "stopped", "plan", "count", "tests", "clock", "compile"))
    p.add_argument("mode", help="off, thin100 or thin300; for clock and compile several with a comma between them")
    p.add_argument("rest", nargs="*", help="arms, crates, workloads or the number of the round")
    a = p.parse_args(argv)
    check(p, a)
    if a.step == "build":
        for arm in a.rest:
            build(a.mode, arm)
    elif a.step == "tests":
        all_tests(a.mode, a.rest)
    elif a.step == "clock":
        clock(a.mode.split(","), a.rest)
    elif a.step == "compile":
        compile_times(a.mode.split(","), int(a.rest[0]))
    else:
        {"cover": cover, "prove": prove, "reach": reach, "stopped": stopped, "plan": plan, "count": count}[a.step](a.mode)
    dirty = [c for c in sorted({corpus.WORKLOADS[w]["crate"] for w in rb.workloads(SPLIT)}) if corpus.dirty(c)]
    if dirty:
        raise SystemExit(f"checkouts with changes: {dirty}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
