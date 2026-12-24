#!/usr/bin/env python3
"""Everyday work on megabytes of data, done by ordinary crates, built with and without Pare. One command makes the tables:

    python3 -B tools/pare_showcase/run_showcase.py --all --markdown-out showcase.md --json-out showcase.json

  --mode M        baseline, pare-safe, pare-combined, or placebo. Can be given several times. The baseline is always there
      baseline        cargo build --release, for this processor (-C target-cpu=native)
      pare-safe       the same command line plus Pare's plugins: proved x86-64 kernels in front of loops. No profile, no change of source
      pare-combined   the same, and before that proved facts about panics and bounds are handed to LLVM
      placebo         a control. LLVM simplifies the functions that have such facts once more, and gets no fact and no kernel.
                      What pare-combined gains here as well is not due to a proof
  --steps A,B     sources   the crates at their pinned commits, and the inputs made from them
                  build     every mode, with all proofs
                  verify    every workload once in every mode. Is every byte of the output right?
                  count     instructions under Callgrind, in builds of their own
                  compile   clean builds, again and again: what does Pare cost whoever waits for them?
                  time      the clock, with every program linked in many random orders
                  report    the tables
  --only W        only these workloads
  --layouts N     random link orders per mode (24)
  --rounds N      passes over all link orders (3). In each, every program does the work --repeats times (3), and once before that
  --compile-rounds N   clean builds per mode, of which the best counts (5)
  --pin-cpu N     where to take the times (0)
  --no-verify-hashes   do not compare the output of the timed runs with golden.json. Otherwise a wrong byte ends the run
  --markdown-out FILE  the tables, between the lines BEGIN and END (see below). A file that has text and no such lines is refused
  --json-out FILE      everything that was measured, each sample too
  --results DIR        where the measurements are kept between the steps (target/pare-showcase/results)
  --fresh         build again, even if nothing changed. Proofs are not reused either
  --bless         write golden.json from the baseline. test_pare_showcase.py compares it with Python's own zlib, binascii and integers

WHY LINK ORDERS. Moving a function to another address can make a program 10% faster or slower with the same instructions, the same way in
every run. So each program is linked N times with its functions in random order (lld, --shuffle-sections). The time for an order is the
best of its runs, the number in the table is the median over the orders, and the interval says how far that would move with other orders.

Nothing is written into a checkout: the sources are exported from git into target/pare-showcase/src. Everything runs one after the
other, one job at a time.
"""
import argparse
import collections
import ctypes
import hashlib
import json
import os
import random
import re
import resource
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT, APP, GOLDEN = ROOT / "target/pare-showcase", HERE / "showcase_app", HERE / "golden.json"
RESULTS = OUT / "results"  # --results
TRIPLE = "x86_64-unknown-linux-gnu"
MANIFEST = json.loads((ROOT / "tools/pare_bench/manifest.json").read_text())
CRATES = ("adler2", "hex", "http", "jpeg-decoder", "num-bigint", "pulldown-cmark", "serde_json", "toml", "yazi")
MODES = ("baseline", "pare-safe", "pare-combined", "placebo")
STEPS = ("sources", "build", "verify", "count", "compile", "time", "report")
SWITCHED_OFF = {"jpeg-decoder", "pulldown-cmark", "pulldown-cmark-escape"}  # they have SIMD by hand, and showcase_app/Cargo.toml leaves it out
BEGIN, END = "<!-- pare-showcase: begin -->", "<!-- pare-showcase: end -->"
# Valgrind 3.22 cannot decode GFNI, AVX-VNNI and 256-bit carry-less products, so instructions are counted in builds without them, on both
# sides. And it reads no symbols if the relro segment ends on a page border, so there is none (this is -Wl,-z,norelro).
FLAVOURS = {"wall": "-C target-cpu=native", "count": "-C target-cpu=native -C target-feature=-gfni,-avxvnni,-vpclmulqdq -C relro-level=off"}

Workload = collections.namedtuple("Workload", "title crate size")  # size: bytes, or the input file that has them, or None
WORKLOADS = {
    "hex_codec": Workload("Hex, 16 MiB encoded and decoded again", "hex", 16 << 20),
    "adler32": Workload("Adler-32 (zlib) of 32 MiB", "adler2", 32 << 20),
    "crc32": Workload("CRC-32 (zip, PNG) of 16 MiB", None, 16 << 20),
    "crc32c": Workload("CRC-32C (iSCSI, ext4) of 16 MiB", None, 16 << 20),
    "crc64": Workload("CRC-64 (xz) of 16 MiB", None, 16 << 20),
    "json_write": Workload("Write an 8 MiB page of API logs as JSON", "serde_json", "logs"),
    "json_parse": Workload("Parse the same page", "serde_json", "logs"),
    "markdown": Workload("Markdown to HTML, 8 MiB of READMEs and doc comments", "pulldown-cmark", "docs"),
    "toml": Workload("Parse 8 MiB of Cargo.toml and Cargo.lock files", "toml", "manifests"),
    "http": Workload("Parse 8 MiB of HTTP request heads", "http", "requests"),
    "inflate": Workload("Unpack a zlib archive, 8 MiB of source code", "yazi", 8 << 20),
    "bigint": Workload("100,000!, Fibonacci(2,000,000), a matrix to the 60,000", "num-bigint", None),
    "fermat": Workload("Are 2^4219-1, 2^4253-1 and 2^4423-1 prime? Fermat's test", "num-bigint", None),
    "jpeg": Workload("Decode two photos, 4.1 megapixels", "jpeg-decoder", 3 * (2268 * 1512 + 960 * 720)),
}


# -- small things -------------------------------------------------------------------------------------------------------

def say(*what):
    print(*what, flush=True)


def isolate():
    """A crash is a result here, not something to write to disk."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


class Stopwatch:
    """Seconds on the clock and seconds of processor time, of this process and all it waited for."""

    def now(self):
        used = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        return time.clock_gettime(time.CLOCK_MONOTONIC_RAW), sum(u.ru_utime + u.ru_stime for u in used)

    def __enter__(self):
        self.start = self.now()
        return self

    def __exit__(self, *_):
        self.seconds, self.cpu = (round(b - a, 2) for a, b in zip(self.start, self.now()))


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()] if Path(path).exists() else []


def save(name, value):
    path = RESULTS / f"{name}.json"
    path.with_suffix(".tmp").write_text(json.dumps(value, indent=1) + "\n")
    path.with_suffix(".tmp").replace(path)


def load(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def golden():
    return json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {"inputs": {}, "outputs": {}}


def plain(symbol):
    """A symbol without the hashes of its crates, which depend on the compiler flags."""
    return re.sub(r"Cs[0-9a-zA-Z]+?_", "Cs_", symbol)


# -- sources and inputs -------------------------------------------------------------------------------------------------

def git(repo, *args, **more):
    return subprocess.run(["git", "--no-optional-locks", "-C", repo, *args], capture_output=True, check=True, **more).stdout


def repository(crate):
    """A clone that has the pinned commit: the checkout of the benchmark corpus if it is there, else one from the network."""
    e = MANIFEST["crates"][crate]
    for place in (Path(MANIFEST["root"]) / e["dir"], OUT / "git" / crate):
        if place.exists() and not subprocess.run(["git", "-C", place, "cat-file", "-e", e["commit"] + "^{commit}"], capture_output=True).returncode:
            return place
    say(f"  cloning {e['repo']}")
    subprocess.run(["git", "clone", "--quiet", "--no-checkout", e["repo"], place], check=True)
    return place


def sources():
    """The crates as they are in git at the pinned commits. `git archive` reads objects by their hash, so they are what the commit says."""
    for crate in CRATES:
        dest, commit = OUT / "src" / crate, MANIFEST["crates"][crate]["commit"]
        stamp = OUT / "src-stamps" / crate
        if stamp.exists() and stamp.read_text() == commit and dest.exists():
            continue
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        subprocess.run(["tar", "xf", "-", "-C", dest], input=git(repository(crate), "archive", commit), check=True)
        stamp.parent.mkdir(exist_ok=True)
        stamp.write_text(commit)
    subprocess.run(["cargo", "fetch", "--locked", "--target", TRIPLE], cwd=APP, check=True, capture_output=True, env=clean())


def dirty():
    """Checkouts of the corpus with changes. There must be none."""
    here = [(c, Path(MANIFEST["root"]) / MANIFEST["crates"][c]["dir"]) for c in CRATES]
    return [c for c, p in here if p.exists() and git(p, "status", "--porcelain").strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs(program, bless=False):
    """Made once, by the baseline program, and compared with golden.json."""
    place, want = OUT / "inputs", golden()["inputs"]
    if bless or {f.name: digest(f) for f in sorted(place.glob("*"))} != want:
        shutil.rmtree(place, ignore_errors=True)
        place.mkdir(parents=True)
        subprocess.run([program, "gen", OUT / "src", place], check=True)
    have = {f.name: digest(f) for f in sorted(place.glob("*"))}
    if have != want and not bless:
        raise SystemExit("these inputs are not the ones of golden.json: " + ", ".join(k for k in {**have, **want} if have.get(k) != want.get(k)))
    return have


def size(workload):
    s = WORKLOADS[workload].size
    return (OUT / "inputs" / s).stat().st_size if isinstance(s, str) else s


def hand_written():
    """Packages of the program that contain x86 intrinsics or assembly by hand. They are the same in every build."""
    sys.path.insert(0, str(ROOT / "tools/pare_bench"))
    import corpus
    tree = subprocess.run(["cargo", "tree", "--locked", "--offline", "-e", "normal,no-proc-macro", "--target", TRIPLE, "--prefix", "none", "-f", "{p}"], cwd=APP, env=clean(), capture_output=True, text=True, check=True).stdout
    used = {x.split()[0] for x in tree.splitlines() if x.strip()}
    meta = json.loads(subprocess.run(["cargo", "metadata", "--locked", "--offline", "--format-version", "1", "--filter-platform", TRIPLE], cwd=APP, env=clean(), capture_output=True, text=True, check=True).stdout)
    found = {p["name"]: corpus.hand_x86(Path(p["manifest_path"]).parent / "src") for p in meta["packages"] if p["name"] in used}
    return {name: files for name, files in sorted(found.items()) if files}


# -- building -----------------------------------------------------------------------------------------------------------

def clean():
    """The environment without anything that would steer rustc or the plugins."""
    return {k: v for k, v in os.environ.items() if not k.startswith("PARE_") and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER")}


def tools():
    """Pare, imported only when it is needed: the baseline can do without its solvers."""
    for p in (ROOT / "tools/pare_bench", ROOT / "tools"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from pare_opt_hints import build, planner as hints
    from pare_opt_x86 import bench_x86, kernels, planner as x86, proofs
    proofs.JOBS = 1
    return argparse.Namespace(build=build, hints=hints, bench=bench_x86, kernels=kernels, x86=x86, proofs=proofs)


def prepare():
    """What belongs to Pare and not to the program: the plugins, the filter that saves hopeless proofs, and the proofs of the kernels.
    Needed once per version of Pare, so it is not part of any time in the tables."""
    t = tools()
    t.build.plugins(), t.kernels.plugin(), t.proofs.ensure()
    subprocess.run(["cargo", "build", "--release", "--locked", "-j1", "--bin", "pare-scan"], cwd=ROOT, env=clean(), check=True, capture_output=True)


def flags(flavour, plugged):
    """The order matters. What the hints leave is what the contracts describe and the kernels meet."""
    if not plugged:
        return FLAVOURS[flavour]
    t = tools()
    contract, hints = t.build.plugins()
    return " ".join(f"-Zllvm-plugins={p}" for p in (hints, contract, t.kernels.plugin())) + " " + FLAVOURS[flavour]


def program(flavour, mode):
    return OUT / flavour / mode / "target" / TRIPLE / "release/showcase"


def cargo(target, flavour, plugged, **asked):
    """A clean build with one job."""
    shutil.rmtree(target, ignore_errors=True)
    linker = f"CARGO_TARGET_{TRIPLE.upper().replace('-', '_')}_LINKER"
    env = {**clean(), "CARGO_TARGET_DIR": str(target), "CARGO_INCREMENTAL": "0", "RUSTFLAGS": flags(flavour, plugged), linker: str(HERE / "keep_link.sh"), **{k: str(v) for k, v in asked.items()}}
    with Stopwatch() as t:
        r = subprocess.run(["cargo", "build", "--release", "--locked", "--offline", "-j1", "--target", TRIPLE], cwd=APP, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise SystemExit(f"{target}: build failed\n{r.stderr[-5000:]}")
    return {"seconds": t.seconds, "cpu": t.cpu, "said": [x for x in r.stderr.splitlines() if x.startswith("pare_")]}


def watch(work):
    """Contracts and fingerprints of whatever the plugins before have left."""
    for d in ("contracts", "survey"):
        (work / d).mkdir()
    return {"PARE_CONTRACT_OUT": work / "contracts", "PARE_X86_SURVEY": work / "survey", **{f"PARE_CONTRACT_{k}": v for k, v in tools().build.CONTRACT.items()}}


def orders(mode, flavour, work):
    """What the plugins are told in the last build of a mode. `work` receives what they say."""
    base, env = OUT / flavour, {}
    if mode.startswith("pare-"):
        env.update(PARE_X86_PLAN=base / mode / "x86_plan.json", PARE_X86_LOG=work / "x86.jsonl")
    if mode in ("pare-combined", "placebo"):
        env.update(PARE_HINTS_FILE=base / "hinted/hints.json", PARE_HINTS_STATS=work / "hints.jsonl")
    if mode == "placebo":
        env.update(PARE_HINTS_PLACEBO="1")
    return env


def look(work, flavour):
    (work / "record").mkdir()
    return {"build": cargo(work / "target", flavour, True, PARE_HINTS_RECORD=work / "record", **watch(work))}


def hinted(work, flavour):
    """Hints from what `look` saw, and a build with them that looks again: the kernels have to be proved about the changed code."""
    t, seen = tools(), OUT / flavour / "look"
    with Stopwatch() as proving:
        m = t.hints.plan(seen / "contracts", seen / "record", 1, log=lambda *x: say(*x))
    (work / "hints.json").write_text(t.hints.seal(m))
    env = {k: v for k, v in orders("pare-combined", flavour, work).items() if "HINTS" in k}
    return {"proving": {"seconds": proving.seconds, "cpu": proving.cpu}, "summary": m["summary"], "build": cargo(work / "target", flavour, True, **env, **watch(work))}


def lowered(mode):
    """The last build of pare-safe or pare-combined, after the proofs for its loops."""
    def make(work, flavour):
        t, seen = tools(), OUT / flavour / ("look" if mode == "pare-safe" else "hinted")
        with Stopwatch() as proving:
            entries, evidence, refused = t.x86.make(seen / "contracts", seen / "survey", 1)
        # Kinds that only pay with a profile, if this version of Pare has any. Nobody has a profile here.
        left_out = set(getattr(t.bench, "NEEDS_A_PROFILE", ()))
        chosen = [e for e in entries if e["kind"] not in left_out]
        t.kernels.write_plan(work / "x86_plan.json", chosen)
        (work / "x86_proofs.json").write_text(json.dumps({e["proof"]: evidence[e["proof"]] for e in chosen}, indent=1))
        built = cargo(work / "target", flavour, True, **orders(mode, flavour, work))
        return {"proving": {"seconds": proving.seconds, "cpu": proving.cpu}, "proved": dict(collections.Counter(e["kind"] for e in entries)), "left_out": sorted(left_out & {e["kind"] for e in entries}),
                "refused": dict(refused.most_common()), "build": built}
    return make


STAGES = {"baseline": lambda work, flavour: {"build": cargo(work / "target", flavour, False)}, "look": look, "pare-safe": lowered("pare-safe"), "hinted": hinted,
          "placebo": lambda work, flavour: {"build": cargo(work / "target", flavour, True, **orders("placebo", flavour, work))}, "pare-combined": lowered("pare-combined")}
NEEDS = {"baseline": (), "pare-safe": ("look",), "pare-combined": ("look", "hinted"), "placebo": ("look", "hinted")}


def key(flavour):
    """Everything that a build depends on."""
    h, t = hashlib.sha256(FLAVOURS[flavour].encode()), ROOT / "tools"
    files = [APP / "Cargo.toml", APP / "Cargo.lock", HERE / "keep_link.sh", *sorted((APP / "src").glob("*.rs"))]
    files += [f for d in ("pare_contract", "pare_opt_hints", "pare_opt_x86", "pare_x86_core") for f in sorted((t / d).glob("*.py"))]
    files += [f for g in ("*.cpp", "src/*") for f in sorted((ROOT / "llvm-plugin").glob(g))]
    for f in files:
        h.update(f.name.encode() + f.read_bytes())
    h.update("".join(MANIFEST["crates"][c]["commit"] for c in CRATES).encode())
    h.update(subprocess.run(["rustc", "-vV"], capture_output=True, check=True).stdout)
    return h.hexdigest()


def build(modes, flavour, fresh=False):
    """All stages that these modes need. What is already there and fits is kept."""
    now, out = key(flavour), {}
    if set(modes) - {"baseline"}:
        prepare()
    for stage in dict.fromkeys(s for m in modes for s in (*NEEDS[m], m)):
        work = OUT / flavour / stage
        done = work / "stage.json"
        r = json.loads(done.read_text()) if done.exists() else {}
        if r.get("key") != now or fresh:
            say(f"building {stage} ({flavour})")
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True)
            r = {"key": now, **STAGES[stage](work, flavour)}
            done.write_text(json.dumps(r, indent=1) + "\n")
            say(f"  {r['build']['seconds']:.0f} s" + (f" after {r['proving']['seconds']:.0f} s of proofs" if "proving" in r else ""), *r["build"]["said"][:3])
        out[stage] = r
    return out


def link(flavour, mode, seed, out):
    """The same program with its functions in the order that belongs to `seed`."""
    keep, = program(flavour, mode).parent.rglob("showcase*.relink")  # where it is depends on the version of Cargo
    args = (keep / "args").read_text().splitlines()
    args[args.index("-o") + 1] = str(out)
    r = subprocess.run(["cc", *args, f"-Wl,--shuffle-sections=.text*={seed}"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{mode}: cannot link again\n{r.stderr[-3000:]}")
    return out


# -- what was proved ----------------------------------------------------------------------------------------------------

# Vector instructions and special ones, without those that only move data about.
WORTH_NAMING = re.compile(r"(?!v?p?(?:mov|broadcast|insert|extract|test)|vextract|vinsert|vbroadcast|vzero|push|pop)(?:v|p|mulx|ad[co]x|crc32|bzhi|rorx)")


def mnemonics(path):
    """function -> the instructions in it"""
    out, here = collections.defaultdict(set), None
    with subprocess.Popen(["objdump", "-d", "--no-show-raw-insn", path], stdout=subprocess.PIPE, text=True) as p:
        for line in p.stdout:
            if m := re.match(r"[0-9a-f]+ <(.+)>:$", line):
                here = plain(m[1])
            elif ":\t" in line and here:
                word = line.split(":\t")[1].split()
                out[here].add(word[0] if word else "")
    if p.returncode:
        raise SystemExit("objdump failed")
    return out


def untested(hint):
    """A fact may only go into the program if it always holds, or, for a copy of a loop, if the program tests it before it takes the copy."""
    return hint["requires"] != (["guard"] if hint["kind"] == "version" and hint.get("guard") else [])


def certificate(mode, flavour="wall"):
    """What Pare claims about this build, checked once more where that is cheap: the numbers of the proofs, the seals, and that the
    compiler did nothing that is not in the plan. Raises if something does not fit."""
    work, t, out = OUT / flavour / mode, tools(), {"mode": mode}
    kernels = t.proofs.ensure()
    out["kernels"] = {"proved": sum(p["proved"] for p in kernels["proofs"]), "of": len(kernels["proofs"]), "solver_queries": sum(p["queries"] for p in kernels["proofs"])}
    plan, evidence = json.loads((work / "x86_plan.json").read_text()), json.loads((work / "x86_proofs.json").read_text())
    for e in plan["entries"]:
        if e["digest"] != t.kernels.seal({k: v for k, v in e.items() if k != "digest"}) or hashlib.sha256(json.dumps(evidence[e["proof"]], sort_keys=True).encode()).hexdigest() != e["proof"]:
            raise SystemExit(f"{mode}: an entry of the plan does not belong to its proof")
    said, planned = lines(work / "x86.jsonl"), {(e["function"], e["region"]): e for e in plan["entries"]}
    done = [x for x in said if x["action"] == "lowered"]
    if stray := [x for x in done if (x["function"], x["region"]) not in planned]:
        raise SystemExit(f"{mode}: the compiler changed loops that are not in the plan: {stray[:3]}")
    before, after = mnemonics(program(flavour, "baseline")), mnemonics(program(flavour, mode))
    new = collections.defaultdict(set)
    for x in done:
        f = plain(x["function"])
        new[x["kind"]] |= after.get(f, set()) - before.get(f, set())
        if x["kind"] == "limbs":
            new["limbs"] |= after.get("pare_x86_mul_acc", set())
    known = {k: {"loops": n, "new_instructions": sorted(w for w in new[k] if WORTH_NAMING.match(w))} for k, n in collections.Counter(x["kind"] for x in done).items()}
    out.update(loops=known, functions=sorted({plain(x["function"]) for x in done}), planned=len(planned), skipped=dict(collections.Counter(x["why"] for x in said if x["action"] != "lowered")),
               loop_queries=sum(evidence[e["proof"]].get("solver_queries", 0) for e in plan["entries"]))
    if mode == "pare-combined":
        m = t.hints.opened((OUT / flavour / "hinted/hints.json").read_text())
        hints = [h for f in m["functions"] for h in f["hints"]]
        if bad := [h["id"] for h in hints if untested(h)]:
            raise SystemExit(f"hints with a condition that nobody tests: {bad[:3]}")
        out["hints"] = {"proved": len(hints), "applied": sum(x["applied"] for x in lines(work / "hints.jsonl")), "solver_queries": sum(h["solver_goals"] for h in hints),
                        "loop_copies": sum(h["kind"] == "version" for h in hints), "functions": sorted({plain(f["function"]) for f in m["functions"]})}
    return out


# -- running ------------------------------------------------------------------------------------------------------------

def execute(path, name, repeats, cpu=None, want=None):
    """[(nanoseconds, nanoseconds of processor time)] of the repetitions, and the hash of all that was computed. It is taken here, by
    Python, and not in the program whose compiler is on trial."""
    pin = ["taskset", "-c", str(cpu)] if cpu is not None else []
    r = subprocess.run([*pin, path, "run", name, OUT / "inputs", str(repeats)], capture_output=True)
    if r.returncode:
        raise SystemExit(f"{path} {name}: exit code {r.returncode} {r.stderr[-600:].decode(errors='replace')}")
    got = hashlib.sha256(r.stdout).hexdigest()
    if want and got != want:
        raise SystemExit(f"{path} {name}: WRONG OUTPUT, {got} instead of {want}")
    return [tuple(map(int, x.split())) for x in r.stderr.splitlines()], got


def verify(modes, names, flavour="wall"):
    """{workload: {mode: hash}}. Goes through all of them, and only then complains."""
    want, out, bad = golden()["outputs"], {}, []
    for n in names:
        out[n] = {m: execute(program(flavour, m), n, 1)[1] for m in modes}
        bad += [f"{n} {m}" for m, h in out[n].items() if h != want[n]]
    say(f"verify: {len(names) * len(modes)} outputs, {len(bad)} wrong", *bad)
    if bad:
        raise SystemExit(1)
    return out


def callgrind(path, name, repeats):
    """(instructions of the process, function -> its own)"""
    out = path.parent / f"{name}.{repeats}.callgrind"
    r = subprocess.run(["valgrind", "--tool=callgrind", "--demangle=no", "--compress-strings=no", "--compress-pos=no", f"--callgrind-out-file={out}", path, "run", name, OUT / "inputs", str(repeats)], capture_output=True)
    if r.returncode:
        raise SystemExit(f"callgrind {path} {name}: {r.stderr[-900:].decode(errors='replace')}")
    cost, fn, callee = collections.Counter(), "?", False
    with open(out, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("fn="):
                fn = plain(line[3:].strip())
            elif line.startswith("calls="):
                callee = True  # the next line is what the callee cost, and that is counted there
            elif line[0].isdigit():
                if not callee:
                    cost[fn] += int(line.split()[1])
                callee = False
    out.unlink()
    return sum(cost.values()), cost


def count(modes, names, rows):
    """Instructions of the work alone: a run that does it twice minus a run that does it once. So reading the input and writing the result,
    which the times leave out as well, are gone. What stays is that the first result is freed. jpeg-decoder has threads of its own, so it
    would not do to count between two functions."""
    changed = {m: set() for m in modes}
    for m in modes:
        if m.startswith("pare-"):
            c = certificate(m, "count")
            changed[m] = {"kernels": set(c["functions"]), "hints": set(c.get("hints", {}).get("functions", ()))}
    for n in names:
        rows[n] = {}
        for m in modes:
            (total, cost), (rest, idle) = (callgrind(program("count", m), n, k) for k in (2, 1))
            if total <= rest:
                raise SystemExit(f"{n} {m}: nothing was counted")
            cost.subtract(idle)
            rows[n][m] = {"instructions": total - rest}
            for what, functions in (changed[m] or {}).items():
                here = {f: k for f, k in cost.items() if k > 0 and f in functions}
                rows[n][m][what] = {"functions": sorted(here, key=here.get, reverse=True), "share": round(sum(here.values()) / (total - rest), 4)}
        base = rows[n]["baseline"]["instructions"]
        say(f"count {n:11} {base:>13,} -> " + ", ".join(f"{m} {rows[n][m]['instructions']:,} ({base / rows[n][m]['instructions']:.3f}x)" for m in modes[1:]))
        save("count", rows)
    return rows


def compile_times(modes, rounds):
    """Clean builds of the whole program, dependencies included, the modes in turn. Plans and proofs are there already. Not pinned: on a
    busy machine Linux finds a free processor, and a build that must stay on one took twice as long."""
    out, target = {m: [] for m in modes}, OUT / "compile"
    for i in range(rounds):
        for m in modes[::1 if i % 2 else -1]:
            shutil.rmtree(target, ignore_errors=True)
            target.mkdir(parents=True)
            r = cargo(target / "target", "wall", m != "baseline", **orders(m, "wall", target))
            out[m].append({"seconds": r["seconds"], "cpu": r["cpu"]})
            say(f"compile {m}: {r['seconds']:.1f} s, {r['cpu']:.1f} s of processor time")
        save("compile", out)
    shutil.rmtree(target, ignore_errors=True)
    return out


def clock(modes, names, a):
    """{workload: {mode: [[nanoseconds, ...] for each link order]}}. All link orders come once, then all of them once more, and so on.
    Something that slows the machine down for some minutes hits one of these passes, all modes in it, and not the best run of an order."""
    want, place = golden()["outputs"], OUT / "layouts"
    place.mkdir(exist_ok=True)
    out = {"settings": {"layouts": a.layouts, "rounds": a.rounds, "repeats": a.repeats, "cpu": a.pin_cpu, "hashes": a.verify_hashes}, "load": [], "waited": {},
           "samples": {n: {m: [[] for _ in range(a.layouts)] for m in modes} for n in names}}
    lost, total = collections.Counter(), collections.Counter()
    for i in range(a.rounds):
        for seed in range(1, a.layouts + 1):
            linked = {m: link("wall", m, seed, place / m) for m in modes}
            for n in names:
                for m in modes[::1 if (i + seed) % 2 else -1]:
                    runs = execute(linked[m], n, a.repeats + 1, a.pin_cpu, want[n] if a.verify_hashes else None)[0][1:]
                    out["samples"][n][m][seed - 1] += [t for t, _ in runs]
                    lost[n] += sum(max(0, t - c) for t, c in runs)
                    total[n] += sum(t for t, _ in runs)
            out["load"].append(round(os.getloadavg()[0], 1))
            out["waited"] = {n: round(lost[n] / total[n], 4) for n in names}  # time in which something else had the processor
            if i or seed == a.layouts:  # the first pass is only of use as a whole
                save("time", out)
            say(f"time: pass {i + 1} of {a.rounds}, link order {seed} of {a.layouts}, load {out['load'][-1]}")
    shutil.rmtree(place)
    return out


# -- numbers ------------------------------------------------------------------------------------------------------------

def compare(before, after, draws=2000):
    """How many times faster? Each argument is a list of link orders with the times of each. The best run stands for an order, the median
    over the orders for the program, and the interval comes from drawing the orders again."""
    x, y, rng = [min(t) for t in before], [min(t) for t in after], random.Random(1)
    again = sorted(statistics.median(rng.choices(x, k=len(x))) / statistics.median(rng.choices(y, k=len(y))) for _ in range(draws))
    return {"before_ns": statistics.median(x), "after_ns": statistics.median(y), "speedup": statistics.median(x) / statistics.median(y), "low": again[draws // 40], "high": again[-draws // 40 - 1]}


def verdict(row, before=None, after=None):
    """A change counts if the interval says so and the program executes other instructions. If it does not, only addresses differ."""
    if before and after and abs(after / before - 1) < 0.0005:
        return "same"
    return "faster" if row["low"] > 1 else "slower" if row["high"] < 1 else "same"


def summary(results):
    rows = {}
    for n, by_mode in results.get("time", {}).get("samples", {}).items():
        counts = results.get("count", {}).get(n, {})
        rows[n] = {}
        for m in by_mode:
            if m != "baseline":
                r = compare(by_mode["baseline"], by_mode[m])
                r["verdict"] = verdict(r, *(counts.get(k, {}).get("instructions") for k in ("baseline", m)))
                if results["sizes"].get(n):
                    r.update({f"{k}_mb_s": results["sizes"][n] / r[f"{k}_ns"] * 1000 for k in ("before", "after")})
                rows[n][m] = r
    return rows


# -- the tables ---------------------------------------------------------------------------------------------------------

def duration(ns):
    return f"{ns / 1e6:.1f} ms" if ns >= 1e7 else f"{ns / 1e6:.2f} ms" if ns >= 1e6 else f"{ns / 1e3:.1f} µs"


def speed(mb):
    return f"{mb / 1000:.2f} GB/s" if mb >= 1000 else f"{mb:.0f} MB/s"


def cell(r):
    text = f"{duration(r['before_ns'])} → {duration(r['after_ns'])} ({r['speedup']:.2f}×)"
    return f"**{text}**" if r["verdict"] == "faster" else f"{text}, slower" if r["verdict"] == "slower" else text


def table(head, rows, right=()):
    return ["| " + " | ".join(head) + " |", "|" + "|".join("---:" if i in right else "---" for i in range(len(head))) + "|", *("| " + " | ".join(r) + " |" for r in rows), ""]


def crate(n):
    return f"`{WORKLOADS[n].crate}`" + "²" * (n == "http") if WORKLOADS[n].crate else "textbook loop¹"


NAMES = {"pare-safe": "Pare", "pare-combined": "Pare with compiler hints", "placebo": "Placebo"}
KINDS = {"scan": "byte search", "limbs": "multiply and add of 64-bit limbs", "hex_decode": "hex decoding", "hex_encode": "hex encoding", "adler4": "Adler-32, four lanes",
         "crc32c": "CRC-32C", "crc_fold": "CRC by carry-less multiplication"}


# What is known to be missing in the proofs. Take a line out when it is fixed, not before.
OPEN = ("Known to be open: the gate can be fooled in three ways by values that LLVM calls poison or undef (a `range` without `noundef`, two `freeze` of one value, an undef that is read twice). "
        "Nobody has yet counted how often that happens in real programs.")


def markdown(results):
    rows, counts, modes = summary(results), results.get("count", {}), [m for m in results["modes"] if m != "baseline"]
    out, order = [], [n for n in WORKLOADS if n in rows]
    if rows:
        body = []
        for n in order:
            r = rows[n]
            first = r[modes[0]]
            body.append([WORKLOADS[n].title, crate(n), *(cell(r[m]) for m in modes), f"{speed(first['before_mb_s'])} → {speed(first['after_mb_s'])}" if "before_mb_s" in first else "n/a"])
        for what, some in (("the rows with a crate", [n for n in order if WORKLOADS[n].crate]), ("all rows", order)):
            if some:
                body.append([f"**Geometric mean of {what}**", "", *(f"**{statistics.geometric_mean(rows[n][m]['speedup'] for n in some):.2f}×**" for m in modes), ""])
        s = results["time"]["settings"]
        out += ["### Time", "", *table(["Workload", "Crate", *(f"`cargo build --release` → {NAMES[m]}" for m in modes), f"Throughput, {NAMES[modes[0]]}"], body, range(2, len(modes) + 3))]
        out += [f"More than 1× is faster. Bold: faster in {s['layouts']} random link orders with 95% confidence, and not just moved to other addresses. "
                "Both sides are compiled for this processor (`-C target-cpu=native`, one codegen unit). Same sources, no profile, no annotations."
                + (" Every output is identical, byte for byte." if s["hashes"] else " The outputs were not compared in this run."), "",
                "¹ Written for this table, one table lookup per byte. Programs that care use `crc32fast` or the like, with SIMD by hand.", "",
                "² The crate checks and stores the parts of a request. It has no parser, so the showcase finds the lines and the colons itself, with `position` from the standard library.", "",
                "**These crates were picked, not drawn.** Pare was developed on them, and its kernels were made for loops like those of `hex` and `adler2`. "
                "On crates that nobody had looked at before, the same kernels have so far changed almost nothing: see `docs/wave_b_unified_scorecard.md`.", ""]
        out += ["<details><summary>95% intervals</summary>", "", *table(["Workload", *(NAMES[m] for m in modes)], [[WORKLOADS[n].title, *(f"{rows[n][m]['low']:.3f}× to {rows[n][m]['high']:.3f}×" for m in modes)] for n in order], range(1, len(modes) + 1)), "</details>", ""]
    if counts:
        body, shown = [], [*modes, *(["placebo"] if "placebo" not in modes and all("placebo" in c for c in counts.values()) else [])]
        for n in (n for n in WORKLOADS if n in counts):
            base = counts[n]["baseline"]["instructions"]
            body.append([WORKLOADS[n].title, *(f"{base / 1e6:,.1f} M → {counts[n][m]['instructions'] / 1e6:,.1f} M ({base / counts[n][m]['instructions']:.2f}×)" for m in shown)])
        out += ["### Instructions executed", "", *table(["Workload", *(f"`cargo build --release` → {NAMES[m]}" for m in shown)], body, range(1, len(shown) + 1)), "Counted by Callgrind, without reading the input and writing the result. More than 1× is fewer."
                + (" In the placebo LLVM simplifies the functions that got facts once more, without the facts. What the hints gain there as well is not due to a proof." if "placebo" in shown else ""), ""]
    if costs := results.get("compile"):
        mid = {m: [min(x[k] for x in costs[m]) for k in ("seconds", "cpu")] for m in costs}  # a build is only ever slowed down from outside
        base, stages, body = mid["baseline"], results["build"], []
        for m in modes:
            extra = [stages[s] for s in (*NEEDS[m], m)]
            once = sum(s.get("proving", {}).get("seconds", 0) for s in extra) + sum(s["build"]["seconds"] for s in extra[:-1])
            body.append([NAMES[m], *(f"{base[i]:.1f} s → {mid[m][i]:.1f} s ({mid[m][i] / base[i]:.2f}×)" for i in (0, 1)), f"{once / 60:.1f} min"])
        out += ["### Build time", "", *table(["", "Clean build of everything", "Processor time", "Once more when the code changes: look and prove"], body, (1, 2, 3)),
                f"Best of {len(costs['baseline'])} clean builds with one job. The slowest took up to {max(max(x['seconds'] for x in c) / min(x['seconds'] for x in c) for c in costs.values()):.1f} times as long. Here more than 1× is slower. The proofs in the last column ran on one core.", ""]
    if proved := results.get("certificates"):
        body = []
        for m, c in proved.items():
            hints = f"{c['hints']['applied']} facts, {c['hints']['loop_copies']} of them second copies of loops" if "hints" in c else "none"
            for i, (k, x) in enumerate(sorted(c["loops"].items(), key=lambda kv: -kv[1]["loops"])):
                body.append([NAMES[m] if i == 0 else "", KINDS.get(k, k), str(x["loops"]), " ".join(f"`{w}`" for w in x["new_instructions"]) or "none", hints if i == 0 else ""])
        first = next(iter(proved.values()))
        out += ["### What was proved", "", *table(["Build", "Kernel", "Loops", "Instructions that rustc did not use there", "Facts for LLVM"], body, (2,)),
                f"Each loop, each fact and each kernel was proved for all inputs by Bitwuzla and by Z3 ({first['kernels']['proved']} of {first['kernels']['of']} kernel proofs). "
                "In front of a loop goes a test, and the original loop stays for everything else. No fast-math, no hint by hand. "
                "What the proof of a kernel is about: for byte searches and limbs the very machine code in the program, for the others the machine code that LLVM makes of the kernel alone. "
                "In a program LLVM compiles those once more, together with the code around them, and that step is trusted and tested.", "", OPEN, ""]
    if by_hand := sorted(set(results.get("hand_written", ())) - SWITCHED_OFF):
        out += ["x86 code by hand that is in both builds: " + ", ".join(f"`{x}`" for x in by_hand) + ".", ""]
    m = results["machine"]
    out.append(f"{m['cpu']}, {m['system']}, pinned to one processor. {m['rustc']}. Pare at `{m['commit']}`. Again: `python3 -B tools/pare_showcase/run_showcase.py --all`")
    return "\n".join(out) + "\n"


def place(path, text):
    """Put the tables between the two marks. A new file gets the marks as well. A file that has other text and no marks is not touched:
    it may be somebody's README."""
    path = Path(path)
    old = path.read_text() if path.exists() else ""
    head, begin, rest = (old if old.strip() else f"{BEGIN}\n{END}\n").partition(BEGIN)
    _, end, tail = rest.partition(END)
    if not (begin and end):
        raise SystemExit(f"{path} has text and not the two lines between which the tables belong. Add them, nothing was written:\n{BEGIN}\n{END}")
    if text is not None:
        path.write_text(head + BEGIN + "\n" + text + END + tail)


def machine():
    out = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()  # noqa: E731
    name = re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text())
    commit = out("git", "-C", str(ROOT), "rev-parse", "--short", "HEAD")
    changed = out("git", "--no-optional-locks", "-C", str(ROOT), "status", "--porcelain", "--", "tools", "llvm-plugin")
    return {"cpu": name[1] if name else "?", "system": out("uname", "-sr"), "rustc": out("rustc", "-V"), "commit": commit + ("+" if changed else "")}


def gather(modes):
    r = {"modes": modes, "machine": machine(), "sizes": {n: size(n) for n in WORKLOADS}, **{k: load(k) for k in ("build", "verify", "count", "compile", "time", "certificates", "hand_written")}}
    return {**r, "summary": summary(r)}


# -- the command line ---------------------------------------------------------------------------------------------------

def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all", action="store_true", help="baseline, pare-safe and pare-combined, all steps, and the placebo for the instruction counts")
    p.add_argument("--mode", action="append", choices=MODES)
    p.add_argument("--steps", default=",".join(STEPS))
    p.add_argument("--only", action="append", choices=WORKLOADS)
    p.add_argument("--layouts", type=int, default=24)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--compile-rounds", type=int, default=5)
    p.add_argument("--pin-cpu", type=int, default=0)
    p.add_argument("--verify-hashes", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--json-out", type=Path)
    p.add_argument("--markdown-out", type=Path)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--bless", action="store_true")
    a = p.parse_args(argv)
    if not argv:
        p.error("say --all, or which --mode")
    a.modes = [m for m in MODES if m == "baseline" or m in (a.mode or MODES[:3])]
    a.steps = a.steps.split(",")
    if unknown := set(a.steps) - set(STEPS):
        p.error(f"no such step: {', '.join(sorted(unknown))}")
    if min(a.layouts, a.rounds, a.repeats, a.compile_rounds) < 1:
        p.error("less than one is no measurement")
    a.names = [n for n in WORKLOADS if not a.only or n in a.only]
    return a


def main(argv):
    a = arguments(argv)
    global RESULTS
    RESULTS = a.results
    isolate()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if a.fresh:
        os.environ.pop("PARE_CONTRACT_CACHE", None)
    else:
        os.environ["PARE_CONTRACT_CACHE"] = str(OUT / "proof-cache")
    if a.markdown_out:
        place(a.markdown_out, None)  # is there a place for the tables? Better asked now than in an hour
    pare = [m for m in a.modes if m.startswith("pare-")]
    if "sources" in a.steps:
        sources()
        save("hand_written", hand_written())
    if {"build", "verify", "time", "compile"} & set(a.steps):
        save("build", {**load("build"), **build(a.modes, "wall", a.fresh and "build" in a.steps)})
        have = inputs(program("wall", "baseline"), a.bless)
        if a.bless:
            GOLDEN.write_text(json.dumps({"inputs": have, "outputs": {n: execute(program("wall", "baseline"), n, 1)[1] for n in WORKLOADS}}, indent=1) + "\n")
        save("certificates", {m: certificate(m) for m in pare})
    if "verify" in a.steps:
        save("verify", {**load("verify"), **verify(a.modes, a.names)})
    if "count" in a.steps:
        counted = [*a.modes, *(["placebo"] if a.all and "placebo" not in a.modes else [])]
        build(counted, "count", a.fresh)
        inputs(program("count", "baseline"))
        verify(counted, a.names, "count")
        count(counted, a.names, load("count"))
    if "compile" in a.steps:
        compile_times(a.modes, a.compile_rounds)
    if "time" in a.steps:
        clock(a.modes, a.names, a)
    if "report" in a.steps:
        r = gather(a.modes)
        text = markdown(r)
        if a.markdown_out:
            place(a.markdown_out, text)
        if a.json_out:
            a.json_out.write_text(json.dumps(r, indent=1) + "\n")
        say(text)
    changed = dirty()
    say("checkouts with changes:", ", ".join(changed) or "none")
    return bool(changed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
