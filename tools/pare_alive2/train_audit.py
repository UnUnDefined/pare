"""What the holes meant for real code, and whether closing them cost anything. Train only.

    python3 -B tools/pare_alive2/train_audit.py build --old FILE     the Train workloads of tools/pare_bench through the old plugin and this one
    python3 -B tools/pare_alive2/train_audit.py count                how many regions had what the holes are made of
    python3 -B tools/pare_alive2/train_audit.py prove [--part I/N]   every region whose contract changed, with both contracts
    python3 -B tools/pare_alive2/train_audit.py report               what was proved before and is not now, and the other way round
    python3 -B tools/pare_alive2/train_audit.py refine [--part I/N] crate ...   functions that the hint pass changes, through parts.py and Alive2

FILE is a libpare_contract.so built from the commit before. Everything is written to target/wd-audit/, and `prove` and `refine` go
on where they stopped. A region counts as hot if it has 0.1% or more of the instructions of some workload. One process at a time and
one core: whoever starts this puts pare_slot.py in front.
"""
import argparse
import collections
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
OUT = ROOT / "target/wd-audit"
HOT = 0.1  # percent
SIDES = ("old", "new")
SAID = ("noundef", "can_be_freed")  # what the new plugin says in addition, and what changes nothing for whoever does not read it


def read(name):
    return json.loads((OUT / name).read_text())


# -- the corpus through both plugins ------------------------------------------------------------------

def build(old):
    from pare_alive2 import pipeline
    new = pipeline.plugin()
    if not new.is_file():
        raise SystemExit(f"the build did not produce a plugin at {new}")
    sys.path.insert(0, str(ROOT / "tools/pare_bench"))
    import runtime_bench as rb
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    rb.OUT, so = OUT / "run", OUT / "libpare_contract.so"  # one path for both, since the flags are part of the names of symbols
    rb.plugin = lambda: str(so)
    binaries = []
    for side, plugin in zip(SIDES, (Path(old), new)):
        start = time.monotonic()
        shutil.copy(plugin, so)
        rb.build("train", 1)
        (rb.OUT / "train/contracts").rename(OUT / f"contracts-{side}")
        binaries.append(hashlib.sha256(rb.binary("train").read_bytes()).hexdigest())
        print(f"{side}: built in {time.monotonic() - start:.0f} s", flush=True)
    assert binaries[0] == binaries[1], "the plugin only looks, so both builds have to give the same program"
    counted = {w: rb.callgrind("train", w) for w in rb.workloads("train")}
    for w, (result, _) in counted.items():
        assert rb.corpus.WORKLOADS[w]["result"] == result, w
    for side in SIDES:
        (OUT / f"contracts-{side}").rename(rb.OUT / "train/contracts")
        rb.attribute("train", counted)
        (rb.OUT / "train/contracts").rename(OUT / f"contracts-{side}")
        (rb.OUT / "train/profile.json").rename(OUT / f"profile-{side}.json")
    print("checkouts with changes:", [c for c in {rb.corpus.WORKLOADS[w]["crate"] for w in rb.workloads("train")} if rb.corpus.dirty(c)] or "none")


def shares(profile):
    """{region: its largest share of the instructions of a workload, in percent}"""
    weight = {}
    for w in profile["workloads"].values():
        total, mine = max(1, sum(c[-1] for c in w["cells"])), collections.Counter()
        for *_, keys, inside, _, n in w["cells"]:
            for k in (*keys, *inside):
                mine[k] += 100 * n / total
        for k, v in mine.items():
            weight[k] = max(weight.get(k, 0), v)
    return weight


def everything(side):
    """All complete contracts of the build, hot or not."""
    for f in sorted((OUT / f"contracts-{side}").glob("*.jsonl")):
        with open(f, encoding="utf-8") as lines:
            for c in map(json.loads, lines):
                if c.get("contract_complete") and "metadata" in c and not c["metadata"].get("on_demand"):
                    yield f"{c['metadata']['module']}|{c['metadata']['region_id']}", c


# -- counting -------------------------------------------------------------------------------------------

def outside(c):
    """(kind, number, entry) of everything that comes from outside and can carry a promise."""
    for kind, xs in (("argument", c.get("args") or (c.get("function") or {}).get("args") or ()), ("live-in", c.get("live_ins", ())), ("effect", c["effects"])):
        for i, x in enumerate(xs):
            yield kind, i, x


def exposure(old, new):
    """What the old contract of a region has that the holes are made of. The new one knows what is noundef."""
    from pare_alive2 import noundef_gate as g
    out, nodes = collections.Counter(), old["body"]["nodes"]
    say = {(k, i): x for k, i, x in outside(new)} if new else {}
    for kind, i, x in outside(old):
        there = say.get((kind, i))
        if new and there is not None and not there.get("noundef") and (kind != "effect" or x["kind"] == "load"):
            out["range or nonnull without noundef"] += bool(x.get("range") or x.get("nonnull"))
            out["align without noundef"] += there.get("align", 1) < x.get("align", 1) and kind != "effect"
    freezes = [n for n in nodes if n["op"] == "freeze"]
    out["freeze"] = bool(freezes)
    out["two freezes or more"] = len(freezes) > 1
    out["two freezes of the same value"] = len({n["a"][0] for n in freezes}) < len(freezes)
    out["or disjoint"] = any(n["op"] == "or" and "disjoint" in n.get("f", ()) for n in nodes)
    out["variable index into a vector"] = bool(g.indexes(old))
    if new:
        marked = [n for n in new["body"]["nodes"] if n["op"] == "freeze" and "maybe_undef" in new["body"]["nodes"][n["a"][0]].get("f", ())]
        out["freeze of what may be undef"] = bool(marked)
        out["refused by noundef_gate"] = not g.judge(new).ok
        out["looks twice at what may be undef"] = bool(g.judge(new).requires)
    return {k for k, v in out.items() if v}


def bare(entry):
    """A contract, and those it refers to, without what is new and says nothing about old claims."""
    def strip(x):
        return {k: strip(v) for k, v in x.items() if k not in SAID and k != "metadata"} if isinstance(x, dict) else [strip(y) for y in x] if isinstance(x, list) else x
    return json.dumps(strip([entry["contract"], entry["near"]]), sort_keys=True)


def count():
    old, new = (read(f"profile-{s}.json") for s in SIDES)
    weight = shares(old)
    assert weight.keys() == shares(new).keys(), "the same instructions belong to the same regions"
    whole = {k: r for k, r in old["regions"].items() if r["state"] != "declined"}
    hot = {k for k in whole if weight[k] >= HOT}
    lost = [k for k in hot if new["regions"][k]["state"] == "declined"]
    changed = sorted(k for k in hot if k not in lost and bare(whole[k]) != bare(new["regions"][k]))
    gained = [k for k, r in new["regions"].items() if r["state"] != "declined" and k not in whole and weight[k] >= HOT]
    table, names = collections.Counter(), collections.defaultdict(list)
    for k in hot:
        for what in exposure(whole[k]["contract"], new["regions"][k]["contract"] if k not in lost else None):
            table["hot", what] += 1
            names[what].append((round(weight[k], 2), k))
    total, theirs = 0, dict(everything("new"))
    for k, c in everything("old"):
        total += 1
        for what in exposure(c, theirs.get(k)):
            table["all", what] += 1
    share = lambda ks: f"{sum(weight[k] for k in ks) / len(old['workloads']):.2f}"  # noqa: E731
    print(f"{len(hot)} hot regions with a contract, {total} regions in all\n{'':42}{'hot':>6}{'all':>8}")
    for what in sorted({w for _, w in table}):
        print(f"{what:42}{table['hot', what]:6}{table['all', what]:8}")
    print(f"hot contracts that changed: {len(changed)} (sum of their largest shares / workloads: {share(changed)}), lost: {len(lost)}, new: {len(gained)}")
    for k in lost:
        print("lost", k, new["regions"][k]["contract"]["unaccounted"][:3])
    (OUT / "count.json").write_text(json.dumps({"hot": len(hot), "all": total, "table": [[*k, v] for k, v in sorted(table.items())], "changed": changed, "lost": lost, "gained": gained,
                                                "names": {k: sorted(v, reverse=True) for k, v in names.items()}, "weight": {k: weight[k] for k in hot}}, indent=1))


# -- proving ---------------------------------------------------------------------------------------------

def prove(part, budget):
    """Every hot region whose contract changed with both contracts, and those with an `or disjoint` or an index, for what they lean on."""
    from pare_alive2 import noundef_gate
    from pare_contract import census, hacks, verify
    what, profiles, store = read("count.json"), {s: read(f"profile-{s}.json")["regions"] for s in SIDES}, OUT / "proofs"
    store.mkdir(exist_ok=True)
    leaning = {k for w in ("or disjoint", "variable index into a vector", "looks twice at what may be undef", "refused by noundef_gate") for _, k in what["names"].get(w, ())}
    todo = [(s, k) for k in what["changed"] for s in SIDES] + [("new", k) for k in sorted(leaning - set(what["changed"]) - set(what["lost"]))]
    census.BUDGET = budget
    for n, (side, k) in enumerate(todo):
        e = profiles[side][k]
        file = store / hashlib.sha256(f"{side} {budget} {json.dumps([e['contract'], e['near']], sort_keys=True)}".encode()).hexdigest()
        if n % part[1] != part[0] or file.exists():
            continue
        start, row = time.process_time(), census.discover_region(e["contract"], e["near"])
        ruled = []
        if side == "new" and row["sound"]:
            region = census.family(e["contract"], e["near"])
            for p in row["proofs"]:
                candidate = hacks.Candidate(p["by"], hacks.from_words({"claim": p["says"], **p["claim"]}))
                ruling = noundef_gate.judge(e["contract"], candidate.claim)
                with verify.one_builder():
                    leans, late = census.limited(lambda: noundef_gate.leans_on(region, candidate, hacks.gate)) if row["as_extracted"] else ((), False)
                ruled.append({"says": p["says"], "refused": ruling.refused, "requires": [x.text for x in (*ruling.requires, *(leans or ()))], "late": late})
        temporary = file.with_suffix(".tmp")
        temporary.write_text(json.dumps({"side": side, "region": k, "verdict": census.verdict(row), "row": row, "ruled": ruled, "cpu": round(time.process_time() - start, 1)}))
        temporary.rename(file)
        print(f"{n + 1}/{len(todo)} {side} {k.split('|')[-1][:70]} {census.verdict(row)} {time.process_time() - start:.1f} s", flush=True)


def report():
    from pare_contract import census
    what, rows = read("count.json"), collections.defaultdict(dict)
    for f in (OUT / "proofs").iterdir():
        r = json.loads(f.read_text())
        rows[r["region"]][r["side"]] = r
    says = lambda r: collections.Counter(p["says"] for p in r["row"]["proofs"])  # noqa: E731
    better, worse, same, open_ = [], [], 0, [k for k in what["changed"] if len(rows[k]) < 2]
    for k in what["changed"]:
        if k in open_:
            continue
        a, b = rows[k]["old"], rows[k]["new"]
        level = [census.LEVELS.index(x["verdict"][0]) for x in (a, b)]
        less, more = says(a) - says(b), says(b) - says(a)
        same += not less and not more and level[0] == level[1]
        if less or level[1] < level[0]:
            worse.append((what["weight"][k], k, a["verdict"], b["verdict"], dict(less), dict(more)))
        elif more or level[1] > level[0]:
            better.append((what["weight"][k], k, a["verdict"], b["verdict"], dict(less), dict(more)))
    print(f"{len(what['changed'])} hot contracts changed: {same} with the same proofs, {len(worse)} with fewer, {len(better)} with more, {len(open_)} not tried")
    for title, xs in (("fewer", worse), ("more", better)):
        for w, k, *x in sorted(xs, reverse=True):
            print(f"  {title} {w:6.2f}% {k} {x}")
    ruled = [(k, x) for k, r in rows.items() if "new" in r for x in r["new"]["ruled"]]
    print(f"{len(ruled)} claims through noundef_gate: {sum(bool(x['refused']) for _, x in ruled)} refused, {sum(bool(x['requires']) and not x['refused'] for _, x in ruled)} with a condition, {sum(x['late'] for _, x in ruled)} not settled in time")
    for (kind, says_), n in collections.Counter((t.split(":")[0].split(" (")[0] if "disjoint" not in t else "or disjoint", x["says"]) for _, x in ruled for t in x["requires"]).most_common(12):
        print(f"  {n:4} {says_}: {kind}")


# -- what the hint pass does to real functions --------------------------------------------------------------

def bitcode(crate):
    """The crate and its dependencies as rustc hands them to LLVM, simplified up to where the hint pass runs."""
    from pare_alive2 import pipeline
    from pare_contract import census
    from pare_opt_hints import build as hints
    done = OUT / "ir" / crate
    if done.exists():
        return sorted(done.glob("*.bc"))
    src = census.export(crate, OUT / "src")
    env = {**hints.clean(), "CARGO_TARGET_DIR": str(OUT / "cargo" / crate), "CARGO_INCREMENTAL": "0", "RUSTFLAGS": "--emit=llvm-bc -Cno-prepopulate-passes -Ctarget-cpu=x86-64-v3 -Ccodegen-units=1"}
    r = subprocess.run(["cargo", "build", "--release", "--offline", "-j1", "--target", census.TRIPLE], cwd=src, env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{crate}: {r.stderr[-2000:]}")
    temporary = OUT / "ir" / f"{crate}.tmp"
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    for bc in sorted((OUT / "cargo" / crate / census.TRIPLE).rglob("*.bc")):
        pipeline.tool("opt", "-passes=thinlto-pre-link<O3>", bc, "-o", temporary / bc.name)
    temporary.rename(done)
    return sorted(done.glob("*.bc"))


def rewritten(bc, work):
    """{arm: (IR before, IR after)} of one module. `bare` is what the pass itself does, `hints` includes LLVM cleaning up after it."""
    from pare_alive2 import pipeline
    from pare_opt_hints import build as hints, planner

    def opt(arm, *args, manifest=None):
        env = {**hints.environment(arm, work, manifest), "LD_LIBRARY_PATH": str(pipeline.DEV / "lib")}
        r = subprocess.run([pipeline.DEV / "bin/opt", *(f"-load-pass-plugin={p}" for p in hints.plugins()), *map(str, args)], env=env, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-1500:])
        return r.stdout
    work.mkdir(parents=True, exist_ok=True)
    opt("idle", "-passes=instnamer", bc, "-o", work / "named.bc")  # else every number after the first change is another one
    bc = work / "named.bc"
    opt("record", "-passes=pare-hints,function(pare-contract)", "-disable-output", bc)
    m = planner.plan(work / "contracts", work / "record", 0, budget=6, with_tables=True)
    path = work / "hints.json"
    path.write_text(planner.seal(m))
    before = opt("idle", "-S", bc)
    return m["summary"], {arm: (before, opt(arm, "-S", "-passes=pare-hints", bc, manifest=path)) for arm in ("bare", "hints")} if m["functions"] else {}


def alive(files, name, turns, seconds):
    """What Alive2 says to the same rewrite: one word, and why."""
    tool = Path.home() / ".cache/pare-alive2/bin/alive-tv"
    if not tool.exists():
        return "not built", ""
    with tempfile.TemporaryDirectory(prefix="pare-wd-") as d:
        for f in files:  # it does not read these attributes and notes about aliases, and both sides lose the same ones
            Path(d, f.name).write_text(re.sub(r"\n[^\n]*call void @llvm\.experimental\.noalias\.scope\.decl\([^\n]*|, !(?:noalias|alias\.scope) !\d+| (?:noalias|nofree)(?= )| captures\([^()]*(?:\([^()]*\))?[^()]*\)| sret\([^()]*(?:\([^()]*\))?[^()]*\)", "", f.read_text()))
        try:
            r = subprocess.run([tool, f"--func={name[1:]}", f"--src-unroll={turns}", f"--tgt-unroll={2 * turns}", f"--smt-to={seconds * 500}", "--smt-max-mem=4000", *(Path(d, f.name) for f in files)], capture_output=True, text=True, timeout=2 * seconds)
        except subprocess.TimeoutExpired:
            return "out of time", ""
    text = r.stdout + r.stderr
    why = " ".join(x for x in text.splitlines() if x.startswith("ERROR"))[:300]
    for word, sign in (("wrong", "Transformation doesn't verify"), ("refines", "Transformation seems to be correct"), ("out of time", "Timeout"), ("out of memory", "Out of memory"), ("unsupported", "Unsupported"), ("unsupported", "Could not translate"), ("undecided", "Couldn't prove")):
        if sign in text:
            return word, why
    return "no answer", " ".join(text.split())[-300:]


OPPOSITE = {"eq": "ne", "ne": "eq", "ult": "uge", "uge": "ult", "ugt": "ule", "ule": "ugt", "slt": "sge", "sge": "slt", "sgt": "sle", "sle": "sgt"}


def broken(before, after, name, most=4):
    """The rewritten function with one comparison turned round. First those that the rewrite put in, then some of the others."""
    start = next(m.start() for m in re.finditer(r"^define .*", after, re.M) if f"{name}(" in m[0])
    end, old, new, rest = after.index("\n}", start), set(re.findall(r"= (icmp .*)", before)), [], []
    for m in re.finditer(r"= (icmp (?:samesign )?)(\w+)( .*)", after[start:end]):
        (rest if m[1] + m[2] + m[3] in old else new).append((m[0][2:], after[:start + m.start(2)] + OPPOSITE[m[2]] + after[start + m.end(2):]))
    return (new[:most - 1] + rest[::max(1, len(rest) // most)])[:most]


def refine(crates, part, turns, seconds, into):
    from pare_alive2 import ir_refine, ll_text, parts
    store = OUT / into
    store.mkdir(parents=True, exist_ok=True)
    jobs = [(crate, bc) for crate in crates for bc in bitcode(crate)]
    for n, (crate, bc) in enumerate(jobs):
        file, work = store / f"{crate}--{bc.stem}.json", OUT / "work" / crate / bc.stem
        if n % part[1] != part[0] or file.exists():
            continue
        paths = lambda arm: [store / f"{file.stem}.{arm}.{side}.ll" for side in ("before", "after")]  # noqa: E731
        if all(f.exists() for arm in ("bare", "hints") for f in paths(arm)):
            summary, arms = json.loads((work / "hints.json").read_text())["summary"], {arm: [f.read_text() for f in paths(arm)] for arm in ("bare", "hints")}
        else:
            summary, arms = rewritten(bc, work)
            for arm, texts in arms.items():
                for f, text in zip(paths(arm), texts):
                    f.write_text(text)
        rows, seen = [], set()
        for arm, texts in arms.items():
            before, after = map(ll_text.Module, texts)
            for name in ir_refine.changed(before, after):
                same = before.functions[name].text, after.functions[name].text
                if str(same) in seen:
                    continue
                seen.add(str(same))
                start = time.process_time()
                a = parts.check(before, after, name, turns, seconds)
                row = {"arm": arm, "function": name, "verdict": a.verdict, "turns": a.turns, "why": str(a), "cpu": round(time.process_time() - start, 1), "broken": []}
                row["alive"], row["alive_why"] = alive(paths(arm), name, turns, seconds)
                if a.verdict == "refines" and arm == "bare":
                    for what, text in broken(*texts, name):
                        row["broken"].append([what, *parts.check(before, text, name, turns, seconds)[:2]])
                rows.append(row)
                print(f"{crate} {arm} {a.verdict} (alive2: {row['alive']} {row['alive_why'][:120]}) {name[-70:]} {row['cpu']} s, broken: {[x[1] for x in row['broken']]}. {a.why[:150]}", flush=True)
        file.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
        print(f"{crate} {bc.stem}: {summary.get('hints', 0)} hints in {summary.get('functions', 0)} functions", flush=True)
    files = [json.loads(f.read_text()) for f in store.glob("*.json")]
    rows = [r for f in files for r in f["rows"]]
    print("modules", len(files), "hints", sum(f["summary"].get("hints", 0) for f in files))
    print("verdicts", collections.Counter((r["arm"], r["verdict"], "all ways" if "all of them" in r["why"] else f"{r['turns']} turns" if r["verdict"] == "refines" else "") for r in rows))
    print("alive2", collections.Counter((r["verdict"], r["alive"]) for r in rows))
    print("broken on purpose", collections.Counter(x[1] for r in rows for x in r["broken"]))


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("build", "count", "prove", "report", "refine"))
    p.add_argument("crates", nargs="*")
    p.add_argument("--old", type=Path)
    p.add_argument("--part", default="1/1")
    p.add_argument("--budget", type=int, default=20)
    p.add_argument("--turns", type=int, default=2)
    p.add_argument("--seconds", type=int, default=30, help="for one part of a function")
    p.add_argument("--into", default="refine", help="folder for the answers")
    a = p.parse_args(argv)
    part = re.fullmatch(r"(\d+)/(\d+)", a.part)
    if not part or not 1 <= int(part[1]) <= int(part[2]):
        p.error(f"--part {a.part}: I/N with 1 <= I <= N")
    part = int(part[1]) - 1, int(part[2])
    if a.what == "build":
        if not a.old or not a.old.is_file():
            p.error(f"build needs --old FILE, and {a.old} is no file" if a.old else "build needs --old FILE")
        a.old = a.old.resolve()
        if a.old.is_relative_to(OUT.resolve()):
            p.error(f"--old must be outside {OUT}, which build replaces")
    if a.what == "refine" and not a.crates:
        p.error("refine needs the name of a crate")
    os.environ["PARE_WORKERS"] = "1"
    {"build": lambda: build(a.old), "count": count, "prove": lambda: prove(part, a.budget), "report": report, "refine": lambda: refine(a.crates, part, a.turns, a.seconds, a.into)}[a.what]()


if __name__ == "__main__":
    from pare_alive2 import pipeline as _pipeline
    _pipeline.quiet()
    main(sys.argv[1:])
