#!/usr/bin/env python3
"""Coverage and compile-time cost of the plugin on real crates built by Cargo.

    python3 -B tools/pare_contract/census.py coverage [crate ...]
    python3 -B tools/pare_contract/census.py recognize [crate ...]      (after coverage)
    python3 -B tools/pare_contract/census.py time [--rounds N] [crate ...]

Sources are exported with `git archive` into target/, so the checkouts are never written to. Cargo
runs offline with its target directory outside the source tree. Results go to target/pare-census/.
"""
import collections
import hashlib
import json
import multiprocessing
import os
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "target/pare-census"
TRAIN = [Path("/home/micah/work/pare-ood/train50_extra"), Path("/home/micah/work/pare-ood/train_targets")]
CACHE = Path.home() / ".cargo/registry/src/index.crates.io-1949cf8c6b5b557f"
CACHED = {"image-png": "png-0.18.1", "rust-bio": "bio-4.2.2"}  # Train by the manifest, no checkout there
TRIPLE = "x86_64-unknown-linux-gnu"
CRATES = """http num-bigint crc32fast claxon rust-snappy roxmltree pulldown-cmark yazi fdeflate calamine fxread
adler2 hound httparse qoi rust-base64 semver lzma-rs image-gif image-webp BLAKE3 matrixmultiply image-png rust-bio""".split()
REASONS = ("unsupported_call", "volatile_mem", "atomic_mem", "float_op", "non_affine_ptr", "unmodeled_store", "nested_loop")


def checkout(crate):
    if crate in CACHED:
        return CACHE / CACHED[crate]
    return next((d / crate for d in TRAIN if (d / crate).is_dir()), None)


def dirty(repo):
    if not (repo / ".git").exists():
        return ""
    return subprocess.run(["git", "-C", repo, "status", "--porcelain"], capture_output=True, text=True, check=True).stdout


def export(crate, where=OUT / "src"):
    """A clean copy of HEAD. Cargo.lock is copied too when the checkout ignores it."""
    repo, dest = checkout(crate), where / crate
    if repo is None:
        raise SystemExit(f"{crate}: not in the Train checkouts")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    if crate in CACHED:
        shutil.copytree(repo, dest, dirs_exist_ok=True)
        (dest / "Cargo.lock").unlink(missing_ok=True)  # resolved again from the local cache
        return dest
    tar = subprocess.run(["git", "-C", repo, "archive", "HEAD"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "xf", "-", "-C", dest], input=tar, check=True)
    if (repo / "Cargo.lock").exists() and not (dest / "Cargo.lock").exists():
        shutil.copy(repo / "Cargo.lock", dest / "Cargo.lock")
    return dest


def plugin():
    return subprocess.run(["bash", ROOT / "llvm-plugin/build.sh"], capture_output=True, text=True, check=True).stdout.strip()


def cargo(src, target, mode, contracts=None, everything=False, jobs=8, host=False):
    """mode: native, idle (plugin loaded, not asked to extract) or extract. With `host`, RUSTFLAGS
    also reach build scripts and proc macros, so the plugin runs there too."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_") and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")}
    env.update(CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL="0", RUSTFLAGS="" if mode == "native" else f"-Zllvm-plugins={plugin()}")
    if host:  # build scripts are not optimized by default, and the hook needs optimization
        env["CARGO_PROFILE_RELEASE_BUILD_OVERRIDE_OPT_LEVEL"] = "2"
    if mode == "extract":
        contracts.mkdir(parents=True)
        env["PARE_CONTRACT_OUT"] = str(contracts)
    verb = ["test", "--no-run"] if everything else ["build"]
    before, start = resource.getrusage(resource.RUSAGE_CHILDREN), time.time()
    r = subprocess.run(["cargo", *verb, "--release", "--offline", f"-j{jobs}", *([] if host else ["--target", TRIPLE])], cwd=src, env=env,
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    wall, after = time.time() - start, resource.getrusage(resource.RUSAGE_CHILDREN)
    return r, wall, after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime


def own_modules(src):
    """Names of the crates that the exported repository itself defines (everything else is a dependency)."""
    r = subprocess.run(["cargo", "metadata", "--offline", "--no-deps", "--format-version=1"], cwd=src, capture_output=True, text=True, check=True)
    return {t["name"].replace("-", "_") for p in json.loads(r.stdout)["packages"] for t in p["targets"]}


def tally(directory, own):
    """Counts for the repository's own modules and for everything compiled. JSON fields only."""
    out = {k: collections.Counter() for k in ("own", "all")}
    reasons = {k: collections.Counter() for k in ("own", "all")}
    first = {k: collections.Counter() for k in ("own", "all")}
    calls, size, processes = collections.Counter(), 0, 0
    for f in sorted(Path(directory).glob("*.jsonl")):
        size += f.stat().st_size
        with open(f, encoding="utf-8") as fh:
            lines = [json.loads(x) for x in fh]
        if not lines or lines[-1]["schema"] != "pare.process_summary.v1":
            raise RuntimeError(f"{f}: truncated, a compiler process died while writing")
        processes += 1
        for scope in ("all", "own") if lines[-1]["module"].split(".")[0] in own else ("all",):
            for key in ("functions", "functions_with_loops"):
                out[scope][key] += lines[-1][key]
        for c in lines[:-1]:
            m = c["metadata"]
            for scope in ("all", "own") if m["module"].split(".")[0] in own else ("all",):
                n = out[scope]
                n["loops"] += 1
                n["innermost"] += m["innermost"]
                n["complete"] += c["contract_complete"]
                n["innermost_complete"] += m["innermost"] and c["contract_complete"]
                codes = {u["reason"] for u in c["unaccounted"]}
                if codes:
                    reasons[scope].update(codes)
                    if m["innermost"]:
                        reasons[scope].update(f"innermost:{r}" for r in codes)
                    if len(codes) == 1:
                        first[scope].update(codes)
            if m["module"].split(".")[0] in own:
                calls.update({u["detail"].split("(")[0][:60] for u in c["unaccounted"] if u["reason"] == "unsupported_call"})
    return {"counts": {k: dict(v) for k, v in out.items()}, "reasons": {k: dict(v.most_common()) for k, v in reasons.items()},
            "only_reason": {k: dict(v.most_common()) for k, v in first.items()}, "calls": dict(calls.most_common(400)),
            "json_bytes": size, "processes": processes}


def coverage(crates, everything):
    tag = "tests" if everything else "lib"

    def one(crate):
        repo = checkout(crate)
        before = dirty(repo)
        src, work = export(crate), OUT / tag / crate
        if work.exists():
            shutil.rmtree(work)
        r, wall, _ = cargo(src, work / "target", "extract", work / "contracts", everything, jobs=4)
        crashed = [x for x in r.stderr.splitlines() if any(w in x for w in ("signal:", "SIGSEGV", "SIGABRT", "LLVM ERROR", "panicked at"))]
        result = {"crate": crate, "ok": r.returncode == 0, "crashes": crashed, "wall": round(wall, 1), "dirty": dirty(repo) != before or bool(before)}
        if r.returncode:
            result["error"] = r.stderr[-600:]
        else:
            result.update(tally(work / "contracts", own_modules(src)))
        shutil.rmtree(work / "target", ignore_errors=True)
        (OUT / tag / f"{crate}.json").write_text(json.dumps(result, indent=1))
        return result

    total, reasons, only = collections.Counter(), collections.Counter(), collections.Counter()
    print(f"{'crate':16}{'functions':>10}{'loops':>7}{'inner':>7}{'compl':>7}{'%':>6}{'inner%':>8}   crate+deps: loops, complete")
    with ThreadPoolExecutor(5) as pool:
        for r in pool.map(one, crates):
            if not r["ok"]:
                print(f"{r['crate']:16} BUILD FAILED {r['crashes']} {r['error'][-300:]!r}")
                continue
            n, a = collections.Counter(r["counts"]["own"]), collections.Counter(r["counts"]["all"])
            total.update(n)
            reasons.update(r["reasons"]["own"])
            only.update(r["only_reason"]["own"])
            print(f"{r['crate']:16}{n['functions']:10}{n['loops']:7}{n['innermost']:7}{n['complete']:7}{100 * n['complete'] / max(1, n['loops']):6.1f}"
                  f"{100 * n['innermost_complete'] / max(1, n['innermost']):8.1f}   {a['loops']:6} {a['complete']:6}"
                  + (" DIRTY" if r["dirty"] else "") + (f" {r['crashes']}" if r["crashes"] else ""))
    print("total", dict(total))
    print(f"{'reason':24}{'loops':>7}{'innermost':>11}{'only reason':>13}")
    for k, v in reasons.most_common():
        if not k.startswith("innermost:"):
            print(f"{k:24}{v:7}{reasons['innermost:' + k]:11}{only[k]:13}")


BUDGET = 90  # seconds per loop


def name_one(job):
    """Runs in a worker. Contracts whose proof does not finish in the budget count as not recognized."""
    sys.path.insert(0, str(ROOT / "tools"))
    from pare_contract import recognize, schema, verify
    crate, c, digest = job
    verify.TIMEOUT_MS = 4000

    def stop(*_):
        raise TimeoutError

    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, BUDGET, 1)  # repeats: an exception raised inside a destructor is lost
    try:
        m, note = recognize.recognize(schema.validate(c)), None
    except TimeoutError:
        m, note = None, "budget"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    meta = c["metadata"]
    found = m and {"family": m.family, "detail": m.detail, "requires": m.requires, "queries": m.queries, "rewritten": m.rewritten}
    return {"crate": crate, "digest": digest, "function": meta["demangled"], "at": meta.get("source", meta["header"]), "note": note, "match": found}


def recognize_all(crates):
    """Every distinct complete loop contract of the coverage run, own code and dependencies."""
    jobs, copies, loops = [], collections.Counter(), 0
    for crate in crates:
        for f in sorted((OUT / "lib" / crate / "contracts").glob("*.jsonl")):
            for line in open(f, encoding="utf-8"):
                c = json.loads(line)
                loops += c.get("kind") == "loop"
                if c.get("kind") != "loop" or not c["contract_complete"]:
                    continue
                key = hashlib.sha256(json.dumps({k: v for k, v in c.items() if k != "metadata"}, sort_keys=True).encode()).hexdigest()
                copies[key] += 1
                if copies[key] == 1:
                    jobs.append((crate, c, key))
    with multiprocessing.Pool(12) as pool:
        rows = list(pool.imap_unordered(name_one, jobs, chunksize=1))
    rows.sort(key=lambda r: (r["match"] is None, r["match"] and r["match"]["family"], crates.index(r["crate"]), r["function"]))
    (OUT / "recognized.json").write_text(json.dumps(rows, indent=1))
    hits = [r for r in rows if r["match"]]
    for r in hits:
        d = {k: v for k, v in r["match"]["detail"].items() if k not in ("table_sha256", "rule")}
        print(f"{r['match']['family']:6} {r['crate']:15} {r['function'][:78]:78} {d} {' '.join(r['match']['requires'])}")
    print(f"{len(jobs)} distinct complete loops, {len(hits)} recognized", dict(collections.Counter(r["match"]["family"] for r in hits)),
          f"{sum(r['note'] == 'budget' for r in rows)} over the {BUDGET} s budget;",
          f"goals: {sum(r['match']['queries'] for r in hits)} by both solvers, {sum(r['match']['rewritten'] for r in hits)} by rewriting")
    print(f"with repeats: {loops} loops, {sum(copies.values())} complete, {sum(copies[r['digest']] for r in hits)} recognized")


def timing(crates, rounds):
    """Fresh target directory each time, modes interleaved, nothing else running."""
    rows = []
    for crate in crates:
        src = export(crate)
        got = collections.defaultdict(list)
        for n in range(rounds + 1):
            for mode in ("native", "idle", "extract") if n % 2 else ("extract", "idle", "native"):
                work = OUT / "time" / crate
                if work.exists():
                    shutil.rmtree(work)
                for attempt in range(3):
                    r, wall, cpu = cargo(src, work / "target", mode, work / "contracts")
                    if not r.returncode:
                        break
                    print(f"{crate} {mode}: build failed, attempt {attempt + 1}: {r.stderr[-300:]!r}", flush=True)
                    shutil.rmtree(work)
                else:
                    raise SystemExit("three failures in a row")
                if n:  # round 0 warms the file cache
                    got[mode].append((wall, cpu))
                shutil.rmtree(work)
        row = {"crate": crate}
        for i, what in enumerate(("wall", "cpu")):
            for mode, v in got.items():
                row[f"{what}_{mode}"] = statistics.median(x[i] for x in v)
            row[f"{what}_noise"] = (max(x[i] for x in got["native"]) / min(x[i] for x in got["native"]) - 1) * 100
        rows.append(row)
        print("{crate:16} wall {wall_native:6.2f} -> {wall_extract:6.2f} s ({0:.3f}x, idle {1:.3f}x, native spread {wall_noise:.1f}%)   cpu {cpu_native:6.2f} -> {cpu_extract:6.2f} s ({2:.3f}x, idle {3:.3f}x, spread {cpu_noise:.1f}%)"
              .format(row["wall_extract"] / row["wall_native"], row["wall_idle"] / row["wall_native"], row["cpu_extract"] / row["cpu_native"], row["cpu_idle"] / row["cpu_native"], **row), flush=True)
    (OUT / "time.json").write_text(json.dumps(rows, indent=1))
    for what in ("wall", "cpu"):
        a, b = sum(r[f"{what}_native"] for r in rows), sum(r[f"{what}_extract"] for r in rows)
        print(f"sum {what}: {a:.2f} -> {b:.2f} s ({b / a:.4f}x)")


def main(argv):
    rounds, everything, names = 3, "--tests" in argv, []
    it = iter(a for a in argv[1:] if a != "--tests")
    for a in it:
        if a == "--rounds":
            rounds = int(next(it))
        else:
            names.append(a)
    if not argv or argv[0] not in ("coverage", "recognize", "time"):
        raise SystemExit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    plugin()
    if argv[0] == "coverage":
        coverage(names or CRATES, everything)
    elif argv[0] == "recognize":
        recognize_all(names or CRATES)
    else:
        timing(names or CRATES, rounds)


if __name__ == "__main__":
    main(sys.argv[1:])
