#!/usr/bin/env python3
"""Coverage and compile-time cost of the plugin on real crates built by Cargo.

    python3 -B tools/pare_contract/census.py coverage [--acyclic N] [crate ...]
    python3 -B tools/pare_contract/census.py check [--every N] [--budget S] [crate ...]   (after coverage)
    python3 -B tools/pare_contract/census.py recognize [crate ...]      (after coverage)
    python3 -B tools/pare_contract/census.py time [--rounds N] [crate ...]
    python3 -B tools/pare_contract/census.py runtime [--budget S]       (needs valgrind)

Sources are exported with `git archive` into target/, so the checkouts are never written to. Cargo
runs offline with its target directory outside the source tree. Results go to target/pare-census/.
"""
import bisect
import collections
import hashlib
import json
import multiprocessing
import multiprocessing.connection
import os
import re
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


def cargo(src, target, mode, contracts=None, everything=False, jobs=8, host=False, options=None, flags=""):
    """mode: native, idle (plugin loaded, not asked to extract) or extract. With `host`, RUSTFLAGS
    also reach build scripts and proc macros, so the plugin runs there too."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_") and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")}
    env.update(CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL="0", RUSTFLAGS=(flags if mode == "native" else f"-Zllvm-plugins={plugin()} {flags}").strip())
    if host:  # build scripts are not optimized by default, and the hook needs optimization
        env["CARGO_PROFILE_RELEASE_BUILD_OVERRIDE_OPT_LEVEL"] = "2"
    if mode == "extract":
        contracts.mkdir(parents=True)
        env["PARE_CONTRACT_OUT"] = str(contracts)
        env.update({f"PARE_CONTRACT_{k}": str(v) for k, v in (options or {}).items()})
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
    acyclic = {k: collections.Counter() for k in ("own", "all")}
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
            if c["schema"] == "pare.llvm_post_opt.v1":
                for scope in ("all", "own") if c["module"].split(".")[0] in own else ("all",):
                    n = out[scope]
                    n["final_functions"] += 1
                    n["final_functions_vectorized"] += c["is_vectorized"]
                    n["final_scalar_loops"] += c["scalar_loops"]
                    n["final_vector_loops"] += c["vectorized_loops"] - c["remainder_loops"]
                    n["final_remainder_loops"] += c["remainder_loops"]
                continue
            m = c["metadata"]
            if c["kind"] == "acyclic_function":
                for scope in ("all", "own") if m["module"].split(".")[0] in own else ("all",):
                    out[scope]["acyclic"] += 1
                    out[scope]["acyclic_complete"] += c["contract_complete"]
                    acyclic[scope].update({u["reason"] for u in c["unaccounted"]})
                continue
            for scope in ("all", "own") if m["module"].split(".")[0] in own else ("all",):
                n = out[scope]
                n["loops"] += 1
                n["innermost"] += m["innermost"]
                n["complete"] += c["contract_complete"]
                n["innermost_complete"] += m["innermost"] and c["contract_complete"]
                if c["contract_complete"]:
                    n["transition_only"] += c["trip"]["trip_kind"] == "transition_only"
                    n["with_loop_call"] += any(e["kind"] == "loop_call" for e in c["effects"])
                    n["whole_extent"] += all(r["extent_proved"] for r in c["footprint"]["ranges"])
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
            "acyclic_reasons": {k: dict(v.most_common()) for k, v in acyclic.items()},
            "only_reason": {k: dict(v.most_common()) for k, v in first.items()}, "calls": dict(calls.most_common(400)),
            "json_bytes": size, "processes": processes}


def coverage(crates, everything, acyclic):
    tag = "tests" if everything else "lib"

    def one(crate):
        repo = checkout(crate)
        before = dirty(repo)
        src, work = export(crate), OUT / tag / crate
        if work.exists():
            shutil.rmtree(work)
        r, wall, _ = cargo(src, work / "target", "extract", work / "contracts", everything, jobs=4, options={"ACYCLIC": acyclic})
        crashed = [x for x in r.stderr.splitlines() if any(w in x for w in ("signal:", "SIGSEGV", "SIGABRT", "LLVM ERROR", "panicked at"))]
        result = {"crate": crate, "ok": r.returncode == 0, "crashes": crashed, "wall": round(wall, 1), "dirty": dirty(repo) != before or bool(before)}
        if r.returncode:
            result["error"] = r.stderr[-600:]
        else:
            result.update(tally(work / "contracts", own_modules(src)))
        shutil.rmtree(work / "target", ignore_errors=True)
        (OUT / tag / f"{crate}.json").write_text(json.dumps(result, indent=1))
        return result

    total, reasons, only, straight = (collections.Counter() for _ in range(4))
    print(f"{'crate':16}{'functions':>10}{'loops':>7}{'inner':>7}{'compl':>7}{'%':>6}{'inner%':>8}{'acyclic':>9}{'compl':>7}   crate+deps: loops, complete")
    with ThreadPoolExecutor(5) as pool:
        for r in pool.map(one, crates):
            if not r["ok"]:
                print(f"{r['crate']:16} BUILD FAILED {r['crashes']} {r['error'][-300:]!r}")
                continue
            n, a = collections.Counter(r["counts"]["own"]), collections.Counter(r["counts"]["all"])
            total.update(n)
            reasons.update(r["reasons"]["own"])
            only.update(r["only_reason"]["own"])
            straight.update(r["acyclic_reasons"]["own"])
            print(f"{r['crate']:16}{n['functions']:10}{n['loops']:7}{n['innermost']:7}{n['complete']:7}{100 * n['complete'] / max(1, n['loops']):6.1f}"
                  f"{100 * n['innermost_complete'] / max(1, n['innermost']):8.1f}{n['acyclic']:9}{n['acyclic_complete']:7}   {a['loops']:6} {a['complete']:6}"
                  + (" DIRTY" if r["dirty"] else "") + (f" {r['crashes']}" if r["crashes"] else ""))
    print("total", dict(total))
    print(f"loops {total['complete']}/{total['loops']} = {100 * total['complete'] / max(1, total['loops']):.1f}%, innermost {total['innermost_complete']}/{total['innermost']}"
          f" = {100 * total['innermost_complete'] / max(1, total['innermost']):.1f}%, functions without loops (up to {acyclic} instructions) "
          f"{total['acyclic_complete']}/{total['acyclic']} = {100 * total['acyclic_complete'] / max(1, total['acyclic']):.1f}%")
    print(f"{'reason':24}{'loops':>7}{'innermost':>11}{'only reason':>13}")
    for k, v in reasons.most_common():
        if not k.startswith("innermost:"):
            print(f"{k:24}{v:7}{reasons['innermost:' + k]:11}{only[k]:13}")
    print("functions without loops, declined for:", dict(straight.most_common()))


BUDGET = 90  # seconds per region
WORKERS = max(2, (os.cpu_count() or 4) * 3 // 4)


def limited(fn):
    """fn(), or None and True if it does not finish within the budget."""
    def stop(*_):
        raise TimeoutError

    try:
        signal.signal(signal.SIGALRM, stop)
        signal.setitimer(signal.ITIMER_REAL, BUDGET, 1)  # repeats: an exception raised inside a destructor is lost
        try:
            return fn(), False
        finally:
            signal.signal(signal.SIGALRM, signal.SIG_IGN)
            signal.setitimer(signal.ITIMER_REAL, 0)
    except TimeoutError:
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        return None, True


def in_processes(fn, jobs, n):
    """Yield fn(job) for every job, each in a process of its own, `n` at a time. A solver that crashes takes
    down one process: the job is tried once more, and the run stops if it crashes again."""
    sys.path.insert(0, str(ROOT / "tools"))
    from pare_contract import recognize  # noqa: F401  (loaded once, inherited by the workers)

    def work(job, to):
        to.send(fn(job))

    waiting, live = [(j, 0) for j in reversed(jobs)], {}
    while waiting or live:
        while waiting and len(live) < n:
            job, tries = waiting.pop()
            mine, theirs = multiprocessing.Pipe(False)
            p = multiprocessing.get_context("fork").Process(target=work, args=(job, theirs))
            p.start()
            theirs.close()
            live[mine] = p, job, tries
        for pipe in multiprocessing.connection.wait(list(live)):
            p, job, tries = live.pop(pipe)
            try:
                result = pipe.recv()
            except EOFError:  # it died without an answer
                p.join()
                print(f"worker died with exit code {p.exitcode} on {str(job)[:160]}", flush=True)
                if tries:
                    raise SystemExit("the same job crashed twice")
                waiting.append((job, 1))
                continue
            p.join()
            pipe.close()
            yield result


def distinct(crates, kinds):
    """Every distinct complete contract of the coverage run, own code and dependencies, as
    (crate, file, offset of the line, digest), the number of copies of each, and the number of regions."""
    jobs, copies, regions = [], collections.Counter(), 0
    for crate in crates:
        for f in sorted((OUT / "lib" / crate / "contracts").glob("*.jsonl")):
            at = 0
            for line in open(f, "rb"):
                here, at = at, at + len(line)
                c = json.loads(line)
                regions += c.get("kind") in kinds
                if c.get("kind") not in kinds or not c["contract_complete"]:
                    continue
                key = hashlib.sha256(json.dumps({k: v for k, v in c.items() if k != "metadata"}, sort_keys=True).encode()).hexdigest()
                copies[key] += 1
                if copies[key] == 1:
                    jobs.append((crate, str(f), here, len(line), key))
    jobs.sort(key=lambda j: -j[3])  # long ones first, so that the last worker is not the slowest
    return jobs, copies, regions


def read_one(job):
    sys.path.insert(0, str(ROOT / "tools"))
    from pare_contract import schema, verify
    verify.TIMEOUT_MS = 4000
    with open(job[1], "rb") as f:
        f.seek(job[2])
        return schema.validate(json.loads(f.readline()))


def check_one(job):
    """Runs in a worker: does the contract survive its own check?"""
    c = read_one(job)
    from pare_contract import verify
    start = time.process_time()
    r, late = limited(lambda: verify.check_self(c))
    settled = r is not None and r.ok or not late and bool(limited(lambda: verify.settle(c)[1].ok)[0])
    m = c["metadata"]
    return {"crate": job[0], "digest": job[4], "kind": c["kind"], "region": m["region_id"], "at": m.get("source", m["header"]), "late": late,
            "trip": c.get("trip", {}).get("trip_kind"), "ok": bool(r and r.ok), "settled": settled, "problems": r.problems if r else [],
            "queries": r.stats.queries if r else 0, "rewritten": r.stats.rewritten if r else 0, "seconds": round(time.process_time() - start, 2)}


def check_all(crates, every):
    """check_self on every distinct complete contract (or each `every`-th one). One that fails is a
    false or unprovable claim."""
    jobs, copies, regions = distinct(crates, ("loop", "acyclic_function"))
    jobs = jobs[::every]
    start = time.time()
    rows = list(in_processes(check_one, jobs, WORKERS))
    (OUT / "checked.json").write_text(json.dumps(rows, indent=1))
    for kind, trip in (("loop", "counted"), ("loop", "transition_only"), ("acyclic_function", None)):
        mine = [r for r in rows if (r["kind"], r["trip"]) == (kind, trip)]
        print(f"{kind:17}{trip or '':16}{len(mine):6} distinct complete, {sum(r['ok'] for r in mine):6} proved, "
              f"{sum(not r['ok'] and not r['late'] for r in mine):4} refused "
              f"({sum(r['settled'] and not r['ok'] for r in mine)} proved without the false claims), {sum(r['late'] for r in mine):4} over {BUDGET} s")
    why = collections.Counter(p.split(": ", 1)[-1] for r in rows for p in r["problems"])
    print("refused for:", dict(why.most_common()))
    print(f"goals: {sum(r['queries'] for r in rows)} by both solvers, {sum(r['rewritten'] for r in rows)} by rewriting; "
          f"{time.time() - start:.0f} s, {sum(r['seconds'] for r in rows):.0f} CPU s in the workers")


def name_one(job):
    """Runs in a worker. Contracts whose proof does not finish in the budget count as not recognized."""
    c = read_one(job)
    from pare_contract import recognize
    start = time.process_time()
    m, late = limited(lambda: recognize.recognize(c))
    meta = c["metadata"]
    found = m and {"family": m.family, "detail": m.detail, "requires": m.requires, "queries": m.queries, "rewritten": m.rewritten}
    return {"crate": job[0], "digest": job[4], "function": meta["demangled"], "at": meta.get("source", meta["header"]), "trip": c["trip"]["trip_kind"],
            "note": "budget" if late else None, "match": found, "seconds": round(time.process_time() - start, 2)}


def recognize_all(crates):
    """Every distinct complete loop contract of the coverage run, own code and dependencies."""
    before, start = resource.getrusage(resource.RUSAGE_CHILDREN), time.time()
    jobs, copies, loops = distinct(crates, ("loop",))
    rows = list(in_processes(name_one, jobs, 12))
    wall, after = time.time() - start, resource.getrusage(resource.RUSAGE_CHILDREN)
    rows.sort(key=lambda r: (r["match"] is None, r["match"] and r["match"]["family"], crates.index(r["crate"]), r["function"]))
    (OUT / "recognized.json").write_text(json.dumps(rows, indent=1))
    hits = [r for r in rows if r["match"]]
    for r in hits:
        d = {k: v for k, v in r["match"]["detail"].items() if k not in ("table_sha256", "rule")}
        print(f"{r['match']['family']:6} {r['crate']:15} {r['function'][:78]:78} {d} {' '.join(r['match']['requires'])}")
    print(f"{len(jobs)} distinct complete loops, {len(hits)} recognized", dict(collections.Counter(r["match"]["family"] for r in hits)),
          f"({sum(r['trip'] == 'transition_only' for r in hits)} without a trip count), {sum(r['note'] == 'budget' for r in rows)} over the {BUDGET} s budget;",
          f"goals: {sum(r['match']['queries'] for r in hits)} by both solvers, {sum(r['match']['rewritten'] for r in hits)} by rewriting")
    print(f"with repeats: {loops} loops, {sum(copies.values())} complete, {sum(copies[r['digest']] for r in hits)} recognized")
    print(f"wall {wall:.1f} s, CPU {after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime:.0f} s with 12 workers")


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


RUNTIME = {"adler2": "adler2", "siphasher": "siphasher", "uuid": "uuid", "http": "http", "semver": "semver", "roxmltree": "roxmltree",
           "pulldown-cmark": "pulldown-cmark/pulldown-cmark", "qoi": "qoi", "yazi": "yazi", "gif": "image-gif"}
WORKLOADS = "adler2 siphasher uuid http semver roxmltree pulldown_cmark qoi_decode qoi_encode yazi_compress yazi_decompress image_gif".split()
SIMD = re.compile(r"v?(?:p(?!ush|op|ause|refetch|ext|dep)|movdq|movup|movap|perm|extract|insert|broadcast|(?:add|sub|mul)p)")


def profile(binary, name, data, out):
    """Instructions executed per (object file, address) inside the workload's own function, from callgrind."""
    r = subprocess.run(["valgrind", "--tool=callgrind", f"--callgrind-out-file={out}", f"--toggle-collect=*work_{name}*", "--dump-instr=yes",
                        "--dump-line=no", "--compress-pos=no", "--compress-strings=no", binary, name, data], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{name}: {r.stderr[-600:]}")
    cost, where, inclusive = collections.Counter(), None, False
    for line in open(out, encoding="utf-8", errors="replace"):
        if line.startswith("ob="):
            where = line[3:].strip()
        elif line.startswith("calls="):
            inclusive = True  # the next line is the cost of the callee, counted there
        elif line.startswith("0x"):
            at, n = line.split()[:2]
            if not inclusive:
                cost[where, int(at, 16)] += int(n)
            inclusive = False
    return cost


def binary_symbols(binary):
    """Sorted (address, end, names) of the functions, and how many SIMD instructions each has."""
    names = collections.defaultdict(set)
    for line in subprocess.run(["nm", "-S", "--defined-only", binary], capture_output=True, text=True, check=True).stdout.splitlines():
        f = line.split()
        if len(f) == 4 and f[2] in "tTwW":
            names[int(f[0], 16), int(f[0], 16) + int(f[1], 16)].add(f[3])
    simd, at = collections.Counter(), None
    for line in subprocess.run(["objdump", "-d", "--no-show-raw-insn", binary], capture_output=True, text=True, check=True).stdout.splitlines():
        if line.endswith(">:"):
            at = int(line.split()[0], 16)
        elif "\t" in line:
            simd[at] += bool(SIMD.match(line.split("\t")[1]))
    return sorted((a, b, n) for (a, b), n in names.items()), simd


def source_chains(binary, addresses):
    """address -> `file:line<file:line`, innermost inlined frame first. No columns: addr2line has none."""
    text = "".join(f"{a:#x}\n" for a in addresses)
    r = subprocess.run(["addr2line", "-a", "-i", "-e", binary], input=text, capture_output=True, text=True, check=True)
    chains, at = {}, None
    for line in r.stdout.splitlines():
        if line.startswith("0x"):
            at = int(line, 16)
            chains[at] = []
        else:
            chains[at].append(re.sub(r" \(discriminator \d+\)$", "", line).rsplit("/", 1)[-1])
    return {a: "<".join(c) for a, c in chains.items()}


def runtime():
    """How much of what twelve real workloads execute lies in a region with a complete contract?

    An executed instruction belongs to the innermost loop of its function that contains its source
    position (with the inlining chain). Where that is ambiguous, every candidate must be complete. A
    function without loops is one region. Code outside the loops of a function with loops, and Rust's
    precompiled standard library, have no region at all and count as not covered."""
    sys.path.insert(0, str(ROOT / "tools"))
    from pare_contract import region
    work = OUT / "runtime"
    if work.exists():
        shutil.rmtree(work)
    crates = [p.split("/")[0] for p in RUNTIME.values()]
    before = {c: dirty(checkout(c)) for c in crates}
    for c in crates:
        export(c, work / "src")
    (work / "bin/src").mkdir(parents=True)
    shutil.copy(Path(__file__).with_name("workloads.rs"), work / "bin/src/main.rs")
    (work / "bin/Cargo.toml").write_text('[package]\nname = "workloads"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\n'
                                         + "".join(f'{k} = {{ path = "../src/{v}" }}\n' for k, v in RUNTIME.items())
                                         + "[profile.release]\ndebug = 2\ncodegen-units = 1\nlto = false\n[workspace]\n")
    r, _, _ = cargo(work / "bin", work / "target", "extract", work / "contracts", options={"FUNCTION": 1, "LOCS": 1},
                    flags="-C target-cpu=x86-64-v3")
    if r.returncode:
        raise SystemExit(r.stderr[-3000:])
    binary = str(work / "target" / TRIPLE / "release/workloads")
    with ThreadPoolExecutor(6) as pool:
        costs = dict(zip(WORKLOADS, pool.map(lambda w: profile(binary, w, work / "src", work / f"{w}.callgrind"), WORKLOADS)))
    of = collections.defaultdict(list)  # function -> regions
    for r in region.load(work / "contracts"):
        of[r.function].append(r)
    symbols, simd = binary_symbols(binary)
    starts = [a for a, _, _ in symbols]

    def symbol(at):
        i = bisect.bisect_right(starts, at) - 1
        return symbols[i] if i >= 0 and at < symbols[i][1] else None

    executed = sorted({at for c in costs.values() for where, at in c if where == binary})
    chains = source_chains(binary, executed)
    lines = {id(r): {re.sub(r":\d+(?=<|$)", "", x) for x in r.metadata.get("locs", ())} for rs in of.values() for r in rs}
    place, last = {}, (None, "")  # address -> (status, scalar, function, regions)
    for at in executed:
        s = symbol(at)
        if s is None:
            place[at] = ("no symbol", True, "?", ())
            continue
        name = next((n for n in sorted(s[2]) if n in of), min(s[2]))
        chain = chains[at]
        if chain.split("<")[0].endswith((":0", ":?")) and last[0] == s[0]:
            chain = last[1]  # no position of its own: the one before it
        last = (s[0], chain)
        mine = of.get(name, [])
        loops = [r for r in mine if r.is_loop]
        if not mine:
            status, found = "no contract (precompiled std)", ()
        elif not loops:
            status, found = "", tuple(mine)
        else:
            found = [r for r in loops if chain in lines[id(r)]]
            depth = max((r.metadata["depth"] for r in found), default=0)
            found = tuple(r for r in found if r.metadata["depth"] == depth)
            status = "" if found else "outside the loops"
        place[at] = (status, simd[s[0]] < 3, name, found)
    hot = {r.id: r for c in costs.values() for (where, at) in c if where == binary for r in place[at][3] if r.complete}
    jobs = sorted(((k, json.dumps(r.contract)) for k, r in hot.items()), key=lambda j: -len(j[1]))
    proved = dict(in_processes(prove_one, jobs, WORKERS))
    print(f"{len(hot)} complete contracts executed: {sum(p[0] for p in proved.values())} pass check_self, {sum(p[1] for p in proved.values())} once unproved claims are dropped, "
          f"{sum(p[2] is not None for p in proved.values())} recognized by name")
    print(f"{'workload':17}{'Minstr':>8}{'libc':>7} |{'scalar':>8}{'complete':>10}{'proved':>8}{'loops':>7}{'acyclic':>9}{'named':>7} |{'of scalar':>11}   of the instructions outside libc, %")
    rows, declines, blockers = [], collections.Counter(), collections.Counter()
    for w in WORKLOADS:
        n = collections.Counter()
        for (where, at), k in costs[w].items():
            if where != binary:
                n["libc"] += k
                continue
            status, scalar, name, found = place[at]
            n["rust"] += k
            n["scalar"] += k * scalar
            if not status and all(r.complete for r in found):
                n["complete"] += k
                n["scalar complete"] += k * scalar
                n["loops" if found[0].is_loop else "acyclic"] += k
                n["proved"] += k * all(proved[r.id][1] for r in found)
                n["named"] += k * all(proved[r.id][2] is not None for r in found)
            else:
                n["why", status or "declined: " + "+".join(sorted({x for r in found for x in r.declined}))] += k
                if found:
                    blockers[w, min(r.id for r in found if not r.complete)] += k / sum(costs[w].values())
        share = lambda key, of="rust": 100 * n[key] / max(1, n[of])
        rows.append({"workload": w, "instructions": sum(costs[w].values()), "libc": n["libc"], "rust": n["rust"],
                     **{k: share(k) for k in ("scalar", "complete", "proved", "loops", "acyclic", "named")},
                     "of_scalar": share("scalar complete", "scalar"), "scalar_complete": share("scalar complete"),
                     "why": {k[1]: share(k) for k in sorted((k for k in n if isinstance(k, tuple)), key=lambda k: -n[k])}})
        r = rows[-1]
        for k, v in r["why"].items():
            declines[k] += v / len(WORKLOADS)
        print(f"{w:17}{r['instructions'] / 1e6:8.1f}{100 * n['libc'] / r['instructions']:6.1f}% |{r['scalar']:8.1f}{r['complete']:10.1f}{r['proved']:8.1f}{r['loops']:7.1f}{r['acyclic']:9.1f}{r['named']:7.1f} |{r['of_scalar']:11.1f}   "
              + ", ".join(f"{k} {v:.0f}" for k, v in list(r["why"].items())[:3] if v >= 1))
    mean = {k: statistics.mean(r[k] for r in rows) for k in ("scalar", "complete", "proved", "loops", "acyclic", "named", "scalar_complete")}
    print(f"{'mean, equal weight':32} |{mean['scalar']:8.1f}{mean['complete']:10.1f}{mean['proved']:8.1f}{mean['loops']:7.1f}{mean['acyclic']:9.1f}{mean['named']:7.1f} |{100 * mean['scalar_complete'] / mean['scalar']:11.1f}")
    print("not covered, mean:", ", ".join(f"{k} {v:.1f}" for k, v in declines.most_common(12)))
    print("hottest declined regions, % of the workload:")
    for (w, key), v in blockers.most_common(12):
        r = next(r for rs in of.values() for r in rs if r.id == key)
        print(f"{w:17}{100 * v:5.1f}  {r.name[-60:]} {key.rsplit('#')[-1]}: " + "; ".join(sorted({f"{u['reason']} {u['detail'][:70]}" for u in r.contract["unaccounted"]}))[:300])
    (OUT / "runtime.json").write_text(json.dumps(rows, indent=1))
    changed = [c for c in crates if dirty(checkout(c)) != before[c]]
    print("checkouts changed:", changed or "none", "| dirty before:", [c for c in crates if before[c]] or "none")


def prove_one(job):
    """Runs in a worker: (key, (passes check_self, passes once unproved claims are dropped, family))."""
    sys.path.insert(0, str(ROOT / "tools"))
    from pare_contract import recognize, verify
    verify.TIMEOUT_MS = 4000
    c = json.loads(job[1])
    r = limited(lambda: verify.check_self(c))[0]
    ok = bool(r and r.ok)
    m = limited(lambda: recognize.recognize(c))[0] if c["kind"] == "loop" else None
    return job[0], (ok, ok or bool(limited(lambda: verify.settle(c)[1].ok)[0]), m and m.family)


def main(argv):
    global BUDGET
    rounds, acyclic, every, everything, names = 3, 400, 1, "--tests" in argv, []
    it = iter(a for a in argv[1:] if a != "--tests")
    for a in it:
        if a == "--rounds":
            rounds = int(next(it))
        elif a == "--acyclic":
            acyclic = int(next(it))
        elif a == "--budget":  # seconds per region
            BUDGET = int(next(it))
        elif a == "--every":  # check one region in so many
            every = int(next(it))
        else:
            names.append(a)
    if not argv or argv[0] not in ("coverage", "check", "recognize", "time", "runtime"):
        raise SystemExit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    plugin()
    if argv[0] == "coverage":
        coverage(names or CRATES, everything, acyclic)
    elif argv[0] == "check":
        check_all(names or CRATES, every)
    elif argv[0] == "recognize":
        recognize_all(names or CRATES)
    elif argv[0] == "runtime":
        runtime()
    else:
        timing(names or CRATES, rounds)


if __name__ == "__main__":
    main(sys.argv[1:])
