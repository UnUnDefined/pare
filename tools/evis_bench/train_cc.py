#!/usr/bin/env python3
"""train_cc: twelve open C and C++ libraries, to find out what evis-cc and evis-c++ do with real code, and to make them better at it.

    python3 -B tools/evis_bench/train_cc.py admit                    plain builds: same results as in the manifest? Counts, shares and times again
    python3 -B tools/evis_bench/train_cc.py run --mode dev           plain against evis, with a quick clock
    python3 -B tools/evis_bench/train_cc.py run --mode final         the same with 24 random orders of the functions

    --only a,b      these workloads. A part of a name is enough if it fits only one
    --out FILE      the results for programs, as JSON
    --plugin SO     run: libevis.so, else target/evis/libevis.so of this checkout
    --workers N     compilers and Callgrinds at once (EVIS_WORKERS, else 1). The clock always runs alone
    --cpu N         the processor for the clock. Else 0 with --mode final, and the quietest one in all other cases
    --freeze        admit: write what was measured into the manifest. Needed after a change in train_cc_src

THIS SPLIT IS OPEN. It is for training: read the contracts, look at single rows, ask why a loop was refused, change the compiler because of it. That is the
difference to Val-Fresh, which nobody may look at in this way. The two have no library in common, and none is in Dev-84 (tools/test_evis_train_cc.py).

Programs are built, counted and timed by the code of val_fresh.py, so the numbers of both mean the same: clang 23 -O3 -march=native, linked by lld in random
orders of the functions, against the same command line through bin/evis-cc and bin/evis-c++. What `wall`, `wall64`, `count` and `admit` are stands there.
That code runs here as a second copy of the module with another cache, so nothing that happens here is in the cache or the ledger of Val-Fresh.

Everything that is downloaded or built is in ~/.cache/evis-train-cc (EVIS_TRAIN_CC_CACHE names another place). Contracts, surveys and plans stay in keep/
under that cache. EVIS_KEEP=DIR selects another directory, and EVIS_KEEP=0 or an empty value disables saving. Missing surveys for cached builds are regenerated once.
In run JSON, plain_functions and evis_functions give up to twelve functions per arm, with self Ir and its fraction of the arm's full count.

The return code of `run` is 1 if a result differs in one bit, 3 if evis could not do its work (no plugin, a refused plan, not a single change), else 0.
"""
import argparse
import collections
import datetime
import functools
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from pare_thinlto import adaptive_layout as al  # noqa: E402
from pare_thinlto import builds  # noqa: E402

HERE = Path(__file__).resolve().parent
MANIFEST, SOURCES = HERE / "train_cc_manifest.json", HERE / "train_cc_src"
OWN_MIN, ALLOC_MAX, MS = 50.0, 20.0, (0.2, 15.0)  # what a workload needs to get in
FLAVOURS = {"dev": ("count", "wall64"), "final": ("count", "wall")}
FLAT = 0.001  # instructions: a change of less than 0.1% is none. The clock has an interval instead


def cache():
    return Path(os.environ.get("EVIS_TRAIN_CC_CACHE") or Path.home() / ".cache/evis-train-cc")


def keep_dir():
    keep = os.environ.get("EVIS_KEEP", str(cache() / "keep"))
    return Path(keep).resolve() if keep not in ("", "0") else None


def machinery():
    """val_fresh.py once more, as a module of our own: it looks up `cache` and `archive` when it needs them, and here gets those of this file."""
    spec = importlib.util.spec_from_file_location("evis_bench._train_cc_machinery", HERE / "val_fresh.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    environment = m.evis_environment

    def evis_environment(plugin, workers):
        env = {**environment(plugin, workers), "EVIS_DISCOVERY_MODE": "compile"}
        if keep := keep_dir():
            keep.mkdir(parents=True, exist_ok=True)
            env["EVIS_KEEP"] = str(keep)
        return env

    m.cache, m.archive = cache, archive
    m.evis_environment = evis_environment
    return m


# -- downloads ----------------------------------------------------------------------------------------------------------------

def fetch(url, sha256, file):
    """`file` has the content that belongs to the hash, or `Failed`"""
    if file.exists() and vf.sha256(file) == sha256:
        return file
    file.parent.mkdir(parents=True, exist_ok=True)
    with vf.alone(f"fetch-{file.name}"):
        if not file.exists() or vf.sha256(file) != sha256:
            part = file.with_name(f"{file.name}.{os.getpid()}")
            with urllib.request.urlopen(url, timeout=300) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f)
            if (got := vf.sha256(part)) != sha256:
                part.unlink()
                raise vf.Failed(f"{url} has the hash {got}, the manifest says {sha256}")
            os.replace(part, file)
    return file


def vendor(row):
    key = vf.digest(row["sha256"], row.get("folder", ""), row.get("copies"))[:12]
    return f"vendor/{row['name']}-{key}"


def archive(row):
    """The folder with the content of an archive. `folder` is the only part of it that is unpacked: CSparse is 1% of SuiteSparse. `copies` are files that
    upstream has under another name or lets its configure script write."""
    file, only = cache() / "downloads" / f"{row['name']}.tar.gz", row.get("folder", "")
    if not (cache() / vendor(row) / ".ready").exists():
        fetch(row["url"], row["sha256"], file)

    def make(out):
        with tarfile.open(file) as t:
            for m in t:
                m.name = m.name.partition("/")[2]  # without the folder that everything is in
                if only:
                    m.name = m.name.removeprefix(only + "/") if m.name.startswith(only + "/") else ""
                if m.name and (m.isfile() or m.isdir()):
                    t.extract(m, out, filter="data")
        for old, new in row.get("copies", {}).items():
            shutil.copyfile(out / old, out / new)
    return vf.entry(vendor(row), make)


def data(manifest):
    """The folder with the inputs that are not generated: single files, each with its own hash"""
    folder = cache() / "data"
    folder.mkdir(parents=True, exist_ok=True)
    for row in manifest["data"]:
        fetch(row["url"], row["sha256"], folder / row["name"])
    return folder


vf = machinery()
Failed = vf.Failed


# -- programs -----------------------------------------------------------------------------------------------------------------

def replay_surveys(name, row, flavour, plugin, workers):
    """Regenerate missing diagnostics in a scratch build using the same per-source jobs and worker budget."""
    with tempfile.TemporaryDirectory(dir=cache()) as d:
        jobs = vf.cc_tasks(name, row, flavour, plugin, SOURCES, Path(d))
        tasks = [task for _, task in sorted(jobs, key=lambda j: j[0])]
        if workers <= 1:  # programs() already has one worker per build
            for task in tasks:
                task(1)
        else:
            with vf.cc_pool(workers) as pool:
                pool.run(tasks)


def program(name, row, flavour, plugin=None, workers=1):
    def build():
        return vf.cc_program(name, row, flavour, plugin, workers, SOURCES)

    if not plugin or not (keep := keep_dir()):
        return build()

    # Preserve the original cache key and binary. A rebuild in a different checkout can change Ir.
    entry = vf.cc_entry(name, row, flavour, plugin, SOURCES)
    saved = keep / ".builds" / name / Path(entry).name
    if saved.is_file():
        return build()
    with vf.alone(f"surveys-{name}-{saved.name}"):
        cached = (cache() / entry / ".ready").is_file()
        p = build()
        if cached and not saved.is_file():
            replay_surveys(name, row, flavour, plugin, workers)
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.touch()
        return p


def workload_bytes(row):
    """Local sources and headers, without fetching an archive before the build pool starts."""
    home = cache() / vendor(row) if row.get("name") else SOURCES
    includes = [home / f for f in row.get("include", ())]
    files = [SOURCES / f for f in (*row.get("harness", ()), *row.get("headers", ()), *row.get("generated", {}).values())]
    files.extend(home / f for f in row["sources"])
    if not row["sources"] and home != SOURCES:
        # With no vendor translation units the library lives in its public headers. Count
        # the published set as a conservative estimate, including macro-selected headers.
        for folder in includes:
            files.extend(p for p in folder.glob("*") if p.suffix in (".h", ".hh", ".hpp", ".hxx") and p.is_file())
    return vf.cc_bytes(files, [SOURCES, *includes])


def programs(rows, flavours, plugin=None, workers=1):
    """{(workload, flavour): Program}. Give the longest counts first access to the proof cache."""
    def build(name, flavour, each):
        return (name, flavour), program(name, rows[name], flavour, plugin, each)

    jobs = []
    for name, row in rows.items():
        size = None
        for flavour in flavours:
            seconds = vf.cc_seconds(name, flavour, plugin)
            if seconds is None and size is None:
                size = workload_bytes(row)
            key = (flavour != "count", -vf.cc_weight(seconds, size), name)
            jobs.append((key, functools.partial(build, name, flavour)))
    each = workers if len(jobs) < workers else 1
    with ThreadPoolExecutor(max(1, workers)) as pool:
        made = [pool.submit(task, each) for task in vf.cc_ordered(jobs, plugin)]
        return dict(future.result() for future in made)


def capabilities(program):
    """What evis put into the files of one program: {kind of entry: how many}"""
    out = collections.Counter()
    for f in sorted((program.folder / "keep").glob("*.evis-lock.json")):
        out.update(x.get("kind", "guard") for x in json.loads(f.read_text())["applied"])
    return dict(out.most_common())


# -- admit --------------------------------------------------------------------------------------------------------------------

stubs_named = vf.stubs_named


def verdict(row):
    """Why a workload with these numbers does not get in: a list, empty if it does."""
    out = []
    if row["own_library_ir_pct"] < OWN_MIN:
        out.append(f"the library is {row['own_library_ir_pct']}% of the instructions, {OWN_MIN:g}% are needed")
    if row["alloc_ir_pct"] > ALLOC_MAX:
        out.append(f"the allocator is {row['alloc_ir_pct']}% of the instructions, {ALLOC_MAX:g}% are allowed")
    if not MS[0] <= row["plain_ms"] <= MS[1]:
        out.append(f"a run takes {row['plain_ms']} ms, and not {MS[0]:g} to {MS[1]:g}")
    return out


def profile(program, name, row, inputs):
    """Self costs by function, excluding the inclusive costs on call edges."""
    text, said = vf.callgrind(program, name, inputs, "--dump-instr=yes", "--compress-pos=no")
    # Use the same full count as vf.counted, including all functions beyond the top twelve.
    total = re.search(r"^(?:summary|totals): (\d+)", text, re.M)
    if not total or not int(total[1]):
        raise Failed(f"{name}: no positive Ir total in Callgrind output")
    share = vf.shares(stubs_named(text), vf.owner(row, SOURCES), functools.partial(vf.stacks, program.folder / "workloads"))
    return share, said, int(total[1])


def admit(a, manifest, rows):
    built, inputs = programs(rows, ("wall", "admit"), workers=a.workers), data(manifest)

    def count(name):
        share, said, _ = profile(built[name, "admit"], name, rows[name], inputs)
        return name, share, said
    with ThreadPoolExecutor(max(1, a.workers)) as pool:
        counts = {n: (s, said) for n, s, said in pool.map(count, rows)}
    out, wrong = {}, []
    cpu = a.cpu if a.cpu is not None else al.quietest(0.5)
    for name, row in rows.items():
        p, (share, said) = built[name, "wall"].folder / "workloads", counts[name]
        results = [vf.result(p, name, inputs), vf.result(p, name, inputs), vf.result(p, name, inputs, reps=3)]
        clock = al.Clock(name, inputs, expected=results[0], cpu=cpu, tries=8)
        clock.settle(p, vf.DEV_SECONDS)
        ms = al.low([clock(p, (0, i)) for i in range(7)]) / 1e6
        new = {"plain_ir": share["ir"], "own_library_ir_pct": round(100 * share["own"], 2), "alloc_ir_pct": round(100 * share["alloc"], 2), "plain_ms": round(ms, 3), "expected_checksum": results[0]}
        why = verdict(new)
        if len({*results, said}) != 1:
            why.append(f"results differ: {', '.join(results)}, and {said} under Callgrind")
        elif not a.freeze and results[0] != row.get("expected_checksum"):
            why.append(f"computes {results[0]}, the manifest says {row.get('expected_checksum')}")
        out[name] = {**new, "ir_by": share["by"], "functions": share["functions"], "refused": why}
        wrong += [f"{name}: {x}" for x in why]
        print(f"{name:18} {row['lang']:3} {new['plain_ir'] / 1e6:7.2f} M  library {new['own_library_ir_pct']:6.2f}%  malloc {new['alloc_ir_pct']:5.2f}%  {ms:7.3f} ms  {results[0]}  " + ("NO: " + "; ".join(why) if why else "yes"), flush=True)
    if a.freeze:
        if wrong:
            raise SystemExit("nothing was frozen:\n" + "\n".join(wrong))
        for name, new in out.items():
            manifest["workloads"][name].update({k: v for k, v in new.items() if k not in ("functions", "refused")})
        manifest["frozen"] = {"date": datetime.date.today().isoformat(), "harness_sha256": vf.harness_files(SOURCES)}
        manifest["toolchain"] = {k: v for k, v in vf.versions().items() if k not in ("rustc", "cc")}
        MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(rows) - len({x.split(':')[0] for x in wrong})} of {len(rows)} workloads get in")
    return {"schema": "evis.train_cc.admit.v1", "workloads": out, "wrong": wrong, "versions": vf.versions()}


# -- run ----------------------------------------------------------------------------------------------------------------------

def profiled_count(program, name, row, inputs):
    """Like vf.counted, with a separate cache because old counts have no function data."""
    key = vf.digest(program.about()["sha256"], str(inputs), vf.versions()["valgrind"])[:32]

    def make(out):
        share, said, total = profile(program, name, row, inputs)
        functions = [{"name": fn, "ir": ir, "share": ir / total} for fn, ir in share["functions"] if ir]
        (out / "count.json").write_text(json.dumps({"ir": total, "result": said, "functions": functions}))

    folder = vf.entry(f"profiles/{key}-{name}", make)
    return json.loads((folder / "count.json").read_text())


def compare(a, name, row, old, new, inputs, cpu, place):
    """The clock for one workload"""
    def linker(side, program):
        def link(seed):  # names of the same length: the name of a program is on its stack
            to = place / f"{side}-{name}-{seed:05}"
            if not to.exists():
                os.link(program.ordered(seed), to)
            return to
        return link
    linkers = {"old": linker("old", old), "new": linker("new", new)}
    clock = al.Clock(name, inputs, expected=row["expected_checksum"], cpu=cpu, tries=8)
    clock.settle(linkers["old"](1), vf.FINAL["seconds"] if a.mode == "final" else vf.DEV_SECONDS)
    return vf.compare(a.mode, linkers, clock) | {"reps": clock.reps}


def run(a, manifest, rows, build=programs):
    """`build` makes the programs. The test of this file has another one."""
    from evis_cli import driver
    plugin, start = vf.plugin_path(a), time.monotonic()
    if not plugin.is_file():
        raise SystemExit(f"{plugin} is not built. Build it with: bash {ROOT / 'llvm-plugin/build_evis.sh'}")
    try:
        driver.verify_plugin_digests(plugin)
    except driver.Failed as e:
        raise SystemExit(f"nothing was compiled: {e}") from e
    git = lambda *x: subprocess.run(["git", "-C", str(ROOT), *x], capture_output=True, text=True).stdout.strip()  # noqa: E731
    about = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "commit": git("rev-parse", "HEAD"), "changed_files": len(git("status", "--porcelain").splitlines()), "plugin": vf.sha256(plugin),
             "mode": a.mode, "only": a.only, "manifest": vf.digest(manifest)[:16]}
    flavours, inputs = FLAVOURS[a.mode], data(manifest)
    old = build(rows, flavours, workers=a.workers)
    print(f"plain programs: {time.monotonic() - start:.0f} s", flush=True)
    new = build(rows, flavours, plugin=plugin, workers=a.workers)
    print(f"evis programs: {time.monotonic() - start:.0f} s", flush=True)
    out, wrong, errors = {}, [], []
    with ThreadPoolExecutor(max(1, a.workers)) as pool:
        jobs = {(n, arm): pool.submit(profiled_count, built[n, "count"], n, w, inputs) for n, w in rows.items() for arm, built in (("plain", old), ("evis", new))}
    for n, w in rows.items():
        r = out[n] = {k: w[k] for k in ("lang", "domain", "library")} | {"changes": capabilities(new[n, flavours[1]])}
        try:
            x, y = jobs[n, "plain"].result(), jobs[n, "evis"].result()
        except (Failed, subprocess.TimeoutExpired) as e:
            wrong.append(f"{n}: {str(e)[-500:]} (count)")
            continue
        r.update(plain_ir=x["ir"], evis_ir=y["ir"], result=x["result"], plain_functions=x["functions"], evis_functions=y["functions"])
        if not x["result"] == y["result"] == w["expected_checksum"]:
            wrong.append(f"{n}: plain computes {x['result']}, evis {y['result']}, the manifest says {w['expected_checksum']} (count)")
    print(f"counted: {time.monotonic() - start:.0f} s", flush=True)
    cpu = a.cpu if a.cpu is not None else 0 if a.mode == "final" else al.quietest(0.5)
    machine = {"cpu": cpu, "pace": round(builds.calm(patience=600 if a.mode == "final" else 0), 2), "load": round(os.getloadavg()[0], 1)}
    place = Path(tempfile.mkdtemp(prefix="run-", dir=cache()))
    try:
        for n, w in rows.items():
            try:
                out[n]["time"] = compare(a, n, w, old[n, flavours[1]], new[n, flavours[1]], inputs, cpu, place)
            except (SystemExit, Failed) as e:  # a program that ends with an error, or computes something else
                wrong.append(f"{n}: {str(e)[-500:]} (time)")
    finally:
        shutil.rmtree(place, ignore_errors=True)
    machine["pace_after"] = round(builds.pace(), 2)
    made = [p.about() for p in {p.folder: p for p in new.values()}.values()]
    said = sorted({x for p in made for x in p["said"]})
    if not any(p["changed"] for p in made):
        errors.append("evis changed nothing in any program, so these numbers are those of plain code")
    errors += [x for x in said if "refused" in x]
    return {"schema": "evis.train_cc.run.v1", "about": about, "versions": vf.versions(), "machine": machine, "summary": summary(out, wrong), "workloads": out, "said": said, "wrong": wrong, "errors": errors,
            "seconds": round(time.monotonic() - start)}


def direction(gain, flat=0.0):
    """1 faster, 0 flat, -1 slower. The clock is only believed if its whole interval lies on one side."""
    x, half = gain
    return 1 if x - half > 1 + flat else -1 if x + half < 1 - flat else 0


def summary(rows, wrong=()):
    """The numbers of the table: for all, for C and for C++, by instructions and by time"""
    out = {"workloads": len(rows), "same_result": len(rows) - len({x.split(":")[0] for x in wrong})}
    for what, gain, flat in (("instructions", vf.ir_gain, FLAT), ("time", vf.time_gain, 0.0)):
        found = {n: g for n, r in rows.items() if (g := gain(r))}
        if not found:
            continue
        ways, worst, best = [direction(g, flat) for g in found.values()], min(found, key=lambda n: found[n][0]), max(found, key=lambda n: found[n][0])
        out[what] = {"overall": vf.geomean(rows.values(), gain), "c": vf.geomean([r for r in rows.values() if r["lang"] == "c"], gain), "cpp": vf.geomean([r for r in rows.values() if r["lang"] == "cpp"], gain),
                     "faster": ways.count(1), "flat": ways.count(0), "slower": ways.count(-1), "worst": [worst, *found[worst]], "best": [best, *found[best]]}
    changes = collections.Counter()
    for r in rows.values():
        changes.update(r.get("changes", {}))
    return {**out, "changes": dict(changes.most_common())}


def markdown(r):
    """The same for people"""
    s, both = r["summary"], ("instructions", "time")
    number = lambda x, half: f"x{x:.4f}" + (f" +-{half:.4f}" if half else "")  # noqa: E731
    mean = lambda what, k: number(m["x"], m["half_width"]) if what in s and (m := s[what][k]) else "-"  # noqa: E731
    one = lambda what, k: f"{s[what][k][0]} {number(*s[what][k][1:])}" if what in s else "-"  # noqa: E731
    ways = lambda what: " / ".join(str(s[what][k]) for k in ("faster", "flat", "slower")) if what in s else "-"  # noqa: E731
    c = sum(w["lang"] == "c" for w in r["workloads"].values())
    lines = [("**Overall Geomean**", mean, "overall"), (f"C Geomean ({c})", mean, "c"), (f"C++ Geomean ({len(r['workloads']) - c})", mean, "cpp")]
    out = [f"# train_cc: {s['workloads']} C and C++ programs, plain -O3 against evis, mode {r['about']['mode']}", "",
           "Every number is plain / evis: above 1 evis is better, below 1 it is worse. Instructions are exact, the time comes with its 95% interval.", ""]
    out += [f"> **ERROR:** {x}" for x in r["errors"]] + ([""] if r["errors"] else [])
    out += ["| Layer-2 Summary | instructions | time |", "|---|---:|---:|"] + [f"| {t} | {f(both[0], k)} | {f(both[1], k)} |" for t, f, k in lines]
    out += [f"| **Faster / Flat / Slower** | {ways(both[0])} | {ways(both[1])} |", f"| **Worst Workload** | {one(both[0], 'worst')} | {one(both[1], 'worst')} |", f"| Best Workload | {one(both[0], 'best')} | {one(both[1], 'best')} |"]
    out += ["", f"Results: {s['same_result']} of {s['workloads']} programs compute the same as plain -O3, bit for bit.",
            "What evis changed: " + (", ".join(f"{n} {k}" for k, n in s["changes"].items()) or "nothing") + ".", "",
            "| workload | language | instructions plain -> evis | ms plain -> evis | changes by evis | result |", "|---|---|---:|---:|---|---|"]
    for n, w in sorted(r["workloads"].items(), key=lambda kv: -(vf.time_gain(kv[1]) or vf.ir_gain(kv[1]) or (0, 0))[0]):
        ir = f"{w['plain_ir']:,} -> {w['evis_ir']:,} (x{w['plain_ir'] / w['evis_ir']:.4f})" if "evis_ir" in w else "-"
        t, g = w.get("time"), vf.time_gain(w)
        clock = f"{t['prev_ns'] / 1e6:.3f} -> {t['new_ns'] / 1e6:.3f} (x{g[0]:.3f} +-{g[1]:.3f} {('flat', 'faster', 'slower')[direction(g)]})" if t else "-"
        out.append(f"| {n} | {'C' if w['lang'] == 'c' else 'C++'} | {ir} | {clock} | {', '.join(f'{k} {v}' for k, v in w['changes'].items()) or 'none'} | {'WRONG' if any(x.startswith(n + ': ') for x in r['wrong']) else 'same'} |")
    if r["wrong"]:
        out += ["", "**Wrong results:**", ""] + [f"- {x}" for x in r["wrong"]]
    out += ["", f"{len(r['said'])} different messages of evis (`said` in the JSON file). Machine: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in r["machine"].items()) + f" (a pace of 1 is an idle machine). {r['seconds']} s."]
    return "\n".join(out) + "\n"


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = p.add_subparsers(dest="command", required=True)
    for name in ("admit", "run"):
        q = parts.add_parser(name, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        q.add_argument("--only", default="")
        q.add_argument("--out", type=Path)
        q.add_argument("--workers", type=int, default=int(os.environ.get("EVIS_WORKERS") or 1))
        q.add_argument("--cpu", type=int)
        if name == "admit":
            q.add_argument("--freeze", action="store_true")
        else:
            q.add_argument("--mode", choices=tuple(FLAVOURS), default="dev")
            q.add_argument("--plugin", type=Path)
    a = p.parse_args(argv)
    if a.command == "admit" and a.freeze and a.only:
        p.error("--freeze goes with all workloads")
    return a


def main(argv):
    a = arguments(argv)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rows = vf.workloads(manifest, "all", [x for x in a.only.split(",") if x])
    changing = a.command == "admit" and a.freeze
    if not changing and manifest.get("frozen", {}).get("harness_sha256") != vf.harness_files(SOURCES):
        raise SystemExit("train_cc_src is not what the manifest was frozen with: `admit --freeze` comes first")
    r = admit(a, manifest, rows) if a.command == "admit" else run(a, manifest, rows)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
    if a.command == "run":
        print("\n" + markdown(r))
    if r["wrong"]:
        print("WRONG:\n" + "\n".join(r["wrong"]), file=sys.stderr)
    return 1 if r["wrong"] else 3 if r.get("errors") else 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Failed as e:
        sys.exit(f"train_cc: {e}")
