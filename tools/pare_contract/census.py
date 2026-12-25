#!/usr/bin/env python3
"""Coverage and compile-time cost of the plugin on real crates built by Cargo.

    python3 -B tools/pare_contract/census.py coverage [--acyclic N] [--no-calls] [--plain] [crate ...]
    python3 -B tools/pare_contract/census.py check [--every N] [--budget S] [crate ...]   (after coverage)
    python3 -B tools/pare_contract/census.py recognize [crate ...]      (after coverage)
    python3 -B tools/pare_contract/census.py discover [--every N] [--budget S] [--cache DIR] [--scalar-only] [--use-scan | --no-scan] [crate ...]   (after coverage)
    python3 -B tools/pare_contract/census.py time [--rounds N] [--no-calls] [crate ...]
    python3 -B tools/pare_contract/census.py audit [--every N] [crate ...]   (after discover)
    python3 -B tools/pare_contract/census.py audit --strict-smt [--every N] [crate ...]   (after discover)
    python3 -B tools/pare_contract/census.py names [crate ...]   (after discover)
    python3 -B tools/pare_contract/census.py runtime [--budget S] [--cache DIR] [--again] [--no-calls]   (needs valgrind; --again keeps the last build and profile)

Sources are exported with `git archive` into target/, so the checkouts are never written to. Cargo
runs offline with its target directory outside the source tree. Results go to target/pare-census/.

Proofs are kept in --cache DIR (or $PARE_CONTRACT_CACHE) and used again by the next run, as long as no byte of the contract
or of the checker has changed (proof_cache.py). Without it a run starts from nothing, and only shares what it proved itself between
its own workers.

Calls to functions of the same module are described (PARE_CONTRACT_CALLS=1) unless --no-calls is given, and undefined
values, floating point and the code between loops (UNDEF, FLOAT, BLOCKS) unless --plain is. With --plain every command works in
target/pare-census-plain/ and the numbers compare with those from before these three existed.
Every table keeps four things apart, and no number is a sum of them:

  complete   everything the region does, whatever happens
  guarded    only the fast path, up to a call that has no contract
  whole      functions with loops, described as a whole. Without --no-calls only, and never mixed with the loops
  pieces     straight code before, between and after the loops of a function (straight_block). Not a whole function either

`discover` first runs target/release/pare-scan over all contracts, if it is built (or --use-scan), and does not ask a solver about
what a concrete run refuted (scan.py). --no-scan leaves it out. What gets proved is the same.

Budgets and limits are counted in steps and not in seconds (solvers.CLOCK), so a busy machine finds the same proofs. `overdue` in a row of
`discover` says how often the real clock had to end something all the same. A worker that dies is replaced and its region is tried again,
up to CRASHES_MOST times, and $PARE_WORKERS is the most workers that any command starts. One that hangs in a solver, where no alarm reaches it, is
killed and its region has no answer (`hard_limit`, $EVIS_WORKER_HARD_TIMEOUT_S). One that is beyond $EVIS_WORKER_MAX_RSS_MB (2048) and has
grown by half of that is replaced after its job.

A contract that the plugin wrote only because another one refers to it is in none of the coverage numbers.
"""
import bisect
import collections
import contextlib
import ctypes
import dataclasses
import gc
import hashlib
import itertools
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
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
OUT = ROOT / "target/pare-census"
TRAIN = [Path("/home/micah/work/pare-ood/train50_extra"), Path("/home/micah/work/pare-ood/train_targets")]
CACHE = Path.home() / ".cargo/registry/src/index.crates.io-1949cf8c6b5b557f"
CACHED = {"image-png": "png-0.18.1", "rust-bio": "bio-4.2.2"}  # Train by the manifest, no checkout there
TRIPLE = "x86_64-unknown-linux-gnu"
CRATES = """http num-bigint crc32fast claxon rust-snappy roxmltree pulldown-cmark yazi fdeflate calamine fxread
adler2 hound httparse qoi rust-base64 semver lzma-rs image-gif image-webp BLAKE3 matrixmultiply image-png rust-bio""".split()
KINDS = ("loop", "acyclic_function", "function", "straight_block")
WORKERS = int(os.environ.get("PARE_WORKERS", 6))  # more brings the workstation down, see docs/wave_b_unified_scorecard.md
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


def plugin_sources():
    """Every file that the contract plugin is compiled from. What was extracted or measured with it is out of date when one of them changes."""
    here = ROOT / "llvm-plugin"
    inputs = [f for folder in ("src", "evis", "include") for f in (here / folder).iterdir() if f.suffix in (".cpp", ".h", ".inc")]
    return [here / "build_evis.sh", *sorted(inputs)]


def plugin():
    return subprocess.run(["bash", ROOT / "llvm-plugin/build_evis.sh"], capture_output=True, text=True, check=True).stdout.strip()


def cargo(src, target, mode, contracts=None, everything=False, jobs=WORKERS, host=False, options=None, flags=""):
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
    before, start = resource.getrusage(resource.RUSAGE_CHILDREN), time.monotonic()
    r = subprocess.run(["cargo", *verb, "--release", "--offline", f"-j{jobs}", *([] if host else ["--target", TRIPLE])], cwd=src, env=env,
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    wall, after = time.monotonic() - start, resource.getrusage(resource.RUSAGE_CHILDREN)
    return r, wall, after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime


def own_modules(src):
    """Names of the crates that the exported repository itself defines (everything else is a dependency)."""
    r = subprocess.run(["cargo", "metadata", "--offline", "--no-deps", "--format-version=1"], cwd=src, capture_output=True, text=True, check=True)
    return {t["name"].replace("-", "_") for p in json.loads(r.stdout)["packages"] for t in p["targets"]}


CALLS = {"CALLS": 1}
EXTRACT = {**CALLS, "UNDEF": 1, "FLOAT": 1, "BLOCKS": 1}  # what `coverage` asks the plugin for. --plain: CALLS alone
SCAN = None  # use pare-scan? None: if it is built


def guarded(c):
    """As in schema.py, which this module does not need for anything else."""
    return c.get("region_mode") == "guarded_fast_path"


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
            fast, whole = guarded(c), c["contract_complete"] and not guarded(c)
            if m.get("on_demand"):
                out["all"]["on_demand"] += 1
                out["own"]["on_demand"] += m["module"].split(".")[0] in own
                continue
            if c["kind"] != "loop":
                kind = {"acyclic_function": "acyclic", "function": "whole", "straight_block": "piece"}[c["kind"]]
                for scope in ("all", "own") if m["module"].split(".")[0] in own else ("all",):
                    n = out[scope]
                    n[kind] += 1
                    n[kind + "_complete"] += whole
                    n[kind + "_guarded"] += fast
                    n[kind + "_with_fn_call"] += whole and any(e["kind"] == "fn_call" for e in c["effects"])
                    n[kind + "_with_inlined"] += whole and bool(m.get("inlined_calls"))
                    if kind == "acyclic":
                        acyclic[scope].update({u["reason"] for u in c["unaccounted"]})
                continue
            for scope in ("all", "own") if m["module"].split(".")[0] in own else ("all",):
                n = out[scope]
                n["loops"] += 1
                n["innermost"] += m["innermost"]
                n["complete"] += whole
                n["innermost_complete"] += m["innermost"] and whole
                n["guarded"] += fast
                n["innermost_guarded"] += m["innermost"] and fast
                if whole:
                    n["with_fn_call"] += any(e["kind"] == "fn_call" for e in c["effects"])
                    n["with_inlined"] += bool(m.get("inlined_calls"))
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


def coverage(crates, everything, acyclic, calls=True):
    tag = "tests" if everything else "lib"

    def one(crate):
        repo = checkout(crate)
        before = dirty(repo)
        src, work = export(crate), OUT / tag / crate
        if work.exists():
            shutil.rmtree(work)
        r, wall, _ = cargo(src, work / "target", "extract", work / "contracts", everything, jobs=max(1, WORKERS // 2), options={"ACYCLIC": acyclic, **{k: v for k, v in EXTRACT.items() if calls or k != "CALLS"}})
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
    print(f"{'crate':16}{'functions':>10}{'loops':>7}{'inner':>7}{'compl':>7}{'%':>6}{'inner%':>8}{'acyclic':>9}{'compl':>7}   crate+deps: loops, complete   | only the fast path: loops, acyclic | whole functions with loops: all, complete, fast path")
    with ThreadPoolExecutor(2) as pool:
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
                  f"{100 * n['innermost_complete'] / max(1, n['innermost']):8.1f}{n['acyclic']:9}{n['acyclic_complete']:7}   {a['loops']:6} {a['complete']:6}   |{n['guarded']:6}{n['acyclic_guarded']:6} |{n['whole']:6}{n['whole_complete']:6}{n['whole_guarded']:6}"
                  + (" DIRTY" if r["dirty"] else "") + (f" {r['crashes']}" if r["crashes"] else ""))
    print("total", dict(total))
    print(f"loops {total['complete']}/{total['loops']} = {100 * total['complete'] / max(1, total['loops']):.1f}%, innermost {total['innermost_complete']}/{total['innermost']}"
          f" = {100 * total['innermost_complete'] / max(1, total['innermost']):.1f}%, functions without loops (up to {acyclic} instructions) "
          f"{total['acyclic_complete']}/{total['acyclic']} = {100 * total['acyclic_complete'] / max(1, total['acyclic']):.1f}%")
    if calls:
        rate = lambda what, of: f"{total[what]}/{total[of]} = {100 * total[what] / max(1, total[of]):.1f}%"  # noqa: E731
        print(f"guarded fast path only, NOT in the numbers above: loops {rate('guarded', 'loops')}, innermost {rate('innermost_guarded', 'innermost')}, functions without loops {rate('acyclic_guarded', 'acyclic')}")
        print(f"whole functions with loops (up to {acyclic} instructions), a separate count: complete {rate('whole_complete', 'whole')}, guarded fast path only {rate('whole_guarded', 'whole')}")
        print(f"of the complete ones, an inlined helper / a call as one step: loops {total['with_inlined']} / {total['with_fn_call']}, functions without loops {total['acyclic_with_inlined']} / {total['acyclic_with_fn_call']}, "
              f"with loops {total['whole_with_inlined']} / {total['whole_with_fn_call']}")
    if total["piece"]:
        print(f"pieces of functions, before, between and after their loops, a separate count: complete {total['piece_complete']}/{total['piece']} = {100 * total['piece_complete'] / total['piece']:.1f}%")
    print(f"{'reason':24}{'loops':>7}{'innermost':>11}{'only reason':>13}")
    for k, v in reasons.most_common():
        if not k.startswith("innermost:"):
            print(f"{k:24}{v:7}{reasons['innermost:' + k]:11}{only[k]:13}")
    print("functions without loops, declined for:", dict(straight.most_common()))


BUDGET = 90  # seconds per region, and in `discover` for each plug-in, counted in steps
BEAT = 10.0  # seconds between two signs of life, see `limited`
_until = None  # in a worker of `in_processes`: a number that the parent can see, the time at which this process is taken for one that hangs. 0: not now


def hard_limit(seconds):
    """How long to wait for something that ends itself after so many seconds. Python only notices an alarm between two of its own steps, so a solver that does
    not come back is never interrupted, and nobody but another process can end that. Long enough for one last question to a solver on a busy machine."""
    return float(os.environ.get("EVIS_WORKER_HARD_TIMEOUT_S") or max(30.0, seconds * 2.5 + 15.0))


def limited(fn, seconds=None):
    """fn(), or None and True if it does not finish within the budget, which is in seconds of the real clock.

    In a worker the parent watches as well, and kills it if that did not help: after `hard_limit(seconds)`. Discovery allows itself SAFETY times the budget, for a machine
    that is very busy, and that would be an hour. So with more than one budget there is an alarm every BEAT seconds, which says that Python
    still runs, and the worker is also taken for one that hangs if it has not said so for `hard_limit(BUDGET)`."""
    from pare_contract.solvers import Hung
    seconds = seconds or BUDGET
    watched = _until is not None  # and not its truth: a number that is 0 is false
    outer, start = _until.value if watched else 0, time.monotonic()
    beats = watched and seconds > BUDGET

    def alive():
        _until.value = min(start + hard_limit(seconds), time.monotonic() + hard_limit(min(seconds, BUDGET)))

    def stop(*_):
        if beats and time.monotonic() < start + seconds:
            return alive()
        signal.setitimer(signal.ITIMER_REAL, 1, 1)  # repeats: an exception raised inside a destructor is lost
        raise Hung

    try:
        if watched:
            alive()
        signal.signal(signal.SIGALRM, stop)
        signal.setitimer(signal.ITIMER_REAL, min(seconds, BEAT) if beats else seconds, BEAT if beats else 1)
        try:
            return fn(), False
        finally:
            signal.signal(signal.SIGALRM, signal.SIG_IGN)
            signal.setitimer(signal.ITIMER_REAL, 0)
    except TimeoutError:
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        signal.setitimer(signal.ITIMER_REAL, 0)  # if it came while the `finally` above began
        return None, True
    finally:
        if watched:
            _until.value = outer


def isolate():
    """For a worker process: a crash is not dumped, which can stall WSL, and it does not outlive its parent."""
    libc = ctypes.CDLL(None)
    libc.prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE
    libc.prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG


ROUNDS = 200  # jobs for one worker before a new one takes over: what a library leaks or gets wrong does not last
CRASHES_MOST = 3  # tries for one job. This machine has a bad core, and a job that is fine crashes now and then
CRASHES = []  # every worker that died since the program started, as {"job", "how", "try"}
HANGS = []  # every worker that had to be killed, as {"job", "seconds"}
LOOK = 2.0  # seconds between two looks at workers that say nothing
GRACE = 10.0  # seconds for a worker to end after it has closed its pipe
HARD = "hard_timeout"  # in every answer that stands for a job whose worker was killed


def job_name(job):
    """Which region a job is about, for the log."""
    if isinstance(job, dict):
        return job.get("metadata", {}).get("region_id")
    if isinstance(job, (tuple, list)):
        return next((name for x in job if isinstance(x, (dict, tuple, list)) for name in [job_name(x)] if name), None)
    return None


def how_it_ended(code):
    """An exit code in words. A negative one is the number of a signal."""
    if code is None or code >= 0:
        return f"exit code {code}"
    try:
        return f"signal {-code} ({signal.Signals(-code).name})"
    except ValueError:
        return f"signal {-code}"


def resident(pid):
    """Bytes of memory that a process has now, 0 if it is gone."""
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, IndexError, ValueError):
        return 0


def _work(fn, pipe, until):
    """What a worker does until it is told to stop"""
    global _until
    _until = until
    isolate()
    gc.freeze()
    gc.set_threshold(100000, 20, 100)  # a region leaves no cycles behind, and has many terms to look through
    for _ in range(ROUNDS):
        job = pipe.recv()
        if job is None:
            return
        pipe.send((fn(job), None))


class Worker:
    """A process that does one job after the other, as its parent sees it."""

    def __init__(self, fn, whole):
        """`whole`: the seconds after which a job as a whole should have ended by itself, as a function of the job, or None"""
        self.pipe, theirs = multiprocessing.Pipe()
        self.until, self.whole = multiprocessing.RawValue("d", 0.0), whole
        self.process = multiprocessing.get_context("fork").Process(target=_work, args=(fn, theirs, self.until))
        self.process.start()
        theirs.close()
        self.born, self.done = resident(self.process.pid), 0

    def give(self, job, tries):
        self.job, self.tries, self.started, self.until.value = job, tries, time.monotonic(), 0
        soft = self.whole(job) if self.whole else None
        self.end = float("inf") if soft is None and not os.environ.get("EVIS_WORKER_HARD_TIMEOUT_S") else self.started + hard_limit(soft or 0)
        try:
            self.pipe.send(job)
        except BrokenPipeError:  # it is dead, which shows when the answer is read
            pass

    def hangs_at(self):
        """When to take it for one that hangs: by what it is just doing under `limited`, and by the job as a whole"""
        return min(self.end, self.until.value or float("inf"))

    def tired(self):
        """Has it done enough? What a library keeps goes away with the process. A worker begins with all the memory of its parent, and a new one would have that
        as well. So it is replaced if it is beyond the limit and has grown by half of the limit: with less room, each worker of a large parent does a
        few jobs and leaves, and the next one starts with cold solvers."""
        now, most = resident(self.process.pid), float(os.environ.get("EVIS_WORKER_MAX_RSS_MB") or 2048) * 2**20
        return self.done >= ROUNDS or now > most and now - self.born > most / 2

    def leave(self):
        """There is nothing more to do for it."""
        if self.done < ROUNDS:  # else it stops by itself
            with contextlib.suppress(BrokenPipeError):
                self.pipe.send(None)
        self.gone(10.0)
        self.kill()

    def gone(self, seconds):
        """Waits for its end, but no longer than this. `Process.join(seconds)` does not promise that: it waits for a pipe that the process holds, and once that is closed
        it takes the process for dead and waits for as long as it takes."""
        until = time.monotonic() + seconds
        multiprocessing.connection.wait([self.process.sentinel], seconds)
        while self.process.exitcode is None and time.monotonic() < until:
            time.sleep(0.01)
        if self.process.exitcode is not None:
            self.process.join()  # now it does not wait, and multiprocessing forgets the process

    def kill(self):
        self.process.kill()  # nothing happens if it is gone already
        self.gone(2.0)
        self.pipe.close()


def in_processes(fn, jobs, n, timeout_s=None, lost=None):
    """Yield fn(job) for every job, from `n` worker processes. A solver that crashes takes down one of them. It is logged, and another
    one tries the job again. The run stops if a job crashes CRASHES_MOST times: that is no accident any more.

    A worker that hangs is killed, another one takes over its place, and all other jobs get their answers. When that is, `hard_limit` says: for whatever the worker is
    doing under `limited`, and for the whole job if `timeout_s` says after how many seconds it should have ended by itself (a number, or a function of the job).
    With $EVIS_WORKER_HARD_TIMEOUT_S every job has that many seconds, whatever it does. `lost(job, seconds)` is the answer in place of the one that is
    missing. It has to say that nothing is known, and nobody may keep it. If there is none here and none in `LOST`, nobody can know what the caller would make of
    it, and the run stops, but only after all others have their answers."""
    from pare_contract import corpus, hacks, proof_cache  # loaded once, inherited by the workers
    hacks.everything()
    proof_cache.checker()
    n = min(n, int(os.environ.get("PARE_WORKERS", n)))
    known = LOST.get((*Path(fn.__code__.co_filename).with_suffix("").parts[-2:], fn.__name__)) if hasattr(fn, "__code__") else None
    if known:
        timeout_s, lost = timeout_s or known[0] and (lambda job: known[0](fn, job)), lost or known[1]
    whole = timeout_s if callable(timeout_s) or timeout_s is None else lambda job: timeout_s
    waiting, live, unanswered = [(j, 0) for j in reversed(jobs)], {}, []  # `live`: pipe -> Worker
    try:
        while waiting or live:
            while waiting and len(live) < n:
                w = Worker(fn, whole)
                live[w.pipe] = w
                w.give(*waiting.pop())
            pause = min(w.hangs_at() for w in live.values()) - time.monotonic()
            for pipe in multiprocessing.connection.wait(list(live), max(0.0, min(LOOK, pause))):
                w = live[pipe]
                try:
                    result, _ = pipe.recv()
                except (EOFError, ConnectionResetError):  # it died without an answer
                    del live[pipe]
                    w.gone(GRACE)
                    w.kill()  # its end of the pipe is gone. If the rest of it is still there, nobody waits for that
                    name = job_name(w.job) or str(w.job)[:160]
                    CRASHES.append({"job": name, "how": how_it_ended(w.process.exitcode), "try": w.tries + 1})
                    print(f"worker {w.process.pid} died with {how_it_ended(w.process.exitcode)} on {name}, try {w.tries + 1} of {CRASHES_MOST}", flush=True)
                    if w.tries + 1 == CRASHES_MOST:
                        raise SystemExit(f"{name} crashed {w.tries + 1} times")
                    waiting.append((w.job, w.tries + 1))
                    continue
                w.done += 1
                if waiting and not w.tired():
                    w.give(*waiting.pop())
                else:
                    del live[pipe]
                    w.leave()
                yield result
            for pipe, w in list(live.items()):
                if time.monotonic() < w.hangs_at() or pipe.poll():  # with an answer that nobody has read yet it does not hang: whoever asks us may have taken his time
                    continue
                del live[pipe]
                w.kill()
                name, seconds = job_name(w.job) or str(w.job)[:160], round(time.monotonic() - w.started, 1)
                HANGS.append({"job": name, "seconds": seconds})
                print(f"worker {w.process.pid} hung on {name} and was killed after {seconds} s with this job", flush=True)
                if lost:
                    yield lost(w.job, seconds)
                else:
                    unanswered.append(name)
    finally:  # also if whoever asked wants no more answers. Then these are at work, and nothing of them may stay behind
        for w in live.values():
            w.process.kill()
        for w in live.values():
            w.kill()
    if unanswered:
        raise SystemExit(f"{HARD}: no answer for {len(unanswered)} of {len(jobs)} jobs, their workers hung: {', '.join(unanswered[:9])}")


def _late(job, seconds):
    return None, f"not decided in {seconds:.0f} s ({HARD})"


# How `in_processes` treats functions of other files: {(folder, file, function): (seconds after which a job ends itself if not by `limited`, as a function of the function and the
# job, the answer if it had to be killed)}. Each answer is what the function itself says when it runs out of time. What is not in here keeps its answers on disk
# (runtime_bench.py, std_summaries.py) or is a test: there an answer that says nothing would do harm. The names are in
# three pieces since evis_opt/_context.py takes a text like "a/b.py" for something that is loaded here, and then every plan would depend on it.
LOST = {
    ("pare_opt_hints", "planner", "one_region"): (None, lambda job, seconds: (job[0]["metadata"]["module"], job[0]["metadata"]["function"], [], {"out of time": True}, seconds)),
    ("pare_opt_x86", "planner", "plan_region"): (lambda fn, job: sum(fn.__globals__["SECONDS"].get(kind, 30) for kind in job[3]), lambda job, seconds: (None, dict.fromkeys(job[3], _late(job, seconds)[1]))),
    ("pare_opt_parsers", "prefix_xor", "plan_loop"): (lambda fn, job: fn.__globals__["SECONDS"], _late),
    ("pare_opt_parsers", "state_skip", "plan_loop"): (lambda fn, job: fn.__globals__["SECONDS"], _late),
    ("pare_opt_parsers", "subset_scan", "_numbered"): (lambda fn, job: fn.__globals__["SECONDS"], lambda job, seconds: (job[0], _late(job, seconds))),
    ("pare_contract", "std_summaries", "_enriched_one"): (None, lambda job, seconds: (job[0], (None, "not checked in time"))),
    ("pare_clang", "driver", "_one"): (None, lambda job, seconds: (job[0], *(lambda row: (row, verdict(row)))(nothing_known(job[1], seconds)))),
}


def distinct(crates, kinds, fast=True):
    """Every distinct complete or guarded contract of the coverage run, own code and dependencies."""
    from pare_contract import corpus
    files = [(crate, str(f)) for crate in crates for f in sorted((OUT / "lib" / crate / "contracts").glob("*.jsonl"))]
    order = {x: i for i, x in enumerate(files)}
    looked = in_processes(corpus.look, sorted(files, key=lambda x: -os.path.getsize(x[1])), WORKERS)
    return corpus.Corpus(sorted(looked, key=lambda x: order[x[0], x[1]]), kinds, fast)


def read_one(job):
    from pare_contract import schema, verify
    verify.TIMEOUT_MS = 4000
    with open(job[1], "rb") as f:
        f.seek(job[2])
        return schema.validate(json.loads(f.readline()))


def read_nested(file, inner):
    out = {}
    with open(file, "rb") as f:
        for name, there in inner.items():
            f.seek(there)
            out[name] = json.loads(f.readline())
    return out


def check_one(job):
    """Runs in a worker: does the contract survive its own check, and does what it says about the regions it
    refers to agree with theirs?"""
    job, inner = job
    c = read_one(job)
    start = time.process_time()
    x = family(c, read_nested(job[1], inner))
    r, late = limited(x.check)
    settled = r is not None and r.ok or not late and bool(limited(lambda: x.settled().check().ok)[0])
    m = c["metadata"]
    return {"crate": job[0], "digest": job[4], "kind": c["kind"], "guarded": guarded(c), "calls": sum(e["kind"] == "fn_call" for e in c["effects"]), "inlined": len(m.get("inlined_calls", ())), "region": m["region_id"], "at": m.get("source", m["header"]), "late": late,
            "trip": c.get("trip", {}).get("trip_kind"), "ok": bool(r and r.ok), "settled": settled, "problems": r.problems if r else [],
            "queries": r.stats.queries if r else 0, "rewritten": r.stats.rewritten if r else 0, "seconds": round(time.process_time() - start, 2)}


def check_lost(job, seconds):
    c = read_one(job[0])
    m = c["metadata"]
    return {"crate": job[0][0], "digest": job[0][4], "kind": c["kind"], "guarded": guarded(c), "calls": 0, "inlined": 0, "region": m["region_id"], "at": m.get("source", m["header"]), "late": True,
            "trip": c.get("trip", {}).get("trip_kind"), "ok": False, "settled": False, "problems": [HARD], "queries": 0, "rewritten": 0, "seconds": seconds}


def check_all(crates, every):
    """check_self on every distinct complete contract (or each `every`-th one). One that fails is a
    false or unprovable claim."""
    all_ = distinct(crates, KINDS)
    start = time.monotonic()
    rows = list(in_processes(check_one, [(j, all_.nested(j)) for j in all_.jobs[::every]], WORKERS, lost=check_lost))
    (OUT / "checked.json").write_text(json.dumps(rows, indent=1))
    for fast in (False, True):
        for kind, trip in (("loop", "counted"), ("loop", "transition_only"), ("acyclic_function", None), ("function", None), ("straight_block", None)):
            mine = [r for r in rows if (r["kind"], r["trip"], r["guarded"]) == (kind, trip, fast)]
            print(f"{kind:17}{trip or '':16}{len(mine):6} distinct {'fast path' if fast else 'complete '}, {sum(r['ok'] for r in mine):6} proved, "
                  f"{sum(not r['ok'] and not r['late'] for r in mine):4} refused "
                  f"({sum(r['settled'] and not r['ok'] for r in mine)} proved without the false claims), {sum(r['late'] for r in mine):4} over {BUDGET} s"
                  f"   (with an inlined call {sum(r['inlined'] > 0 for r in mine)}, with a call as one step {sum(r['calls'] > 0 for r in mine)})")
    why = collections.Counter(p.split(": ", 1)[-1] for r in rows for p in r["problems"])
    print("refused for:", dict(why.most_common()))
    print(f"goals: {sum(r['queries'] for r in rows)} by both solvers, {sum(r['rewritten'] for r in rows)} by rewriting; "
          f"{time.monotonic() - start:.0f} s, {sum(r['seconds'] for r in rows):.0f} CPU s in the workers")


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


def name_lost(job, seconds):
    c = read_one(job)
    meta = c["metadata"]
    return {"crate": job[0], "digest": job[4], "function": meta["demangled"], "at": meta.get("source", meta["header"]), "trip": c["trip"]["trip_kind"], "note": "budget", "match": None, "seconds": seconds}


def recognize_all(crates):
    """Every distinct complete loop contract of the coverage run, own code and dependencies."""
    before, start = resource.getrusage(resource.RUSAGE_CHILDREN), time.monotonic()
    all_ = distinct(crates, ("loop",), fast=False)
    jobs, copies, loops = all_.jobs, all_.copies, all_.regions
    rows = list(in_processes(name_one, jobs, 12, lost=name_lost))
    wall, after = time.monotonic() - start, resource.getrusage(resource.RUSAGE_CHILDREN)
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


def family(c, children, child_summaries=None):
    """A region and all regions below it, as one object. `child_summaries`: region id -> evis_contract RegionSummary, for any of those below."""
    from pare_contract import region
    known, child_summaries = {}, child_summaries or {}
    for name, x in children.items():
        known[name] = region.RegionContract(x, None, known, child_summaries)
    return region.RegionContract(c, None, known, child_summaries)


def discover_region(c, children, seen=None, child_summaries=None, mode=None):
    """`seen`: what pare-scan saw of this region (scan.Seen). `child_summaries`: what is known about the regions below it, see `family`. `mode`: as in
    hacks.mode_of. The limits of the search end with it: whoever proves something in this process afterwards has his own."""
    from pare_contract import hacks, verify
    limits = verify.TIMEOUT_MS, hacks.BUDGET
    try:
        verify.TIMEOUT_MS, hacks.BUDGET = 2000, BUDGET
        with verify.one_builder():
            return _discover_region(c, children, seen, child_summaries, hacks.mode_of(mode))
    finally:
        verify.TIMEOUT_MS, hacks.BUDGET = limits


def described(c):
    """What a row of `discover_region` says about the region itself"""
    from pare_contract import schema
    m = c["metadata"]
    return {"kind": c["kind"], "guarded": guarded(c), "float": schema.has_float(c), "inlined": len(m.get("inlined_calls", ())), "calls": sum(e["kind"] == "fn_call" for e in c["effects"]), "function": m["demangled"], "region": m["region_id"], "at": m.get("source", m["header"]), "trip": c.get("trip", {}).get("trip_kind"),
            "instructions": m["instructions"]}


def nothing_known(c, seconds):
    """The row of a region whose worker was killed: nothing is proved, not even that the contract holds. `errors` and `overdue` both keep it out of every cache."""
    return {**described(c), "sound": False, "as_extracted": True, "over": [HARD], "errors": [f"{HARD}: a solver did not come back, killed after {seconds} s"], "refused": 0, "seconds": {HARD: seconds}, "overdue": 1, "proofs": []}


SAFETY = 15  # times the budget: when the real clock ends what the counted one does not


def _discover_region(c, children, seen, child_summaries, mode):
    """Runs in a worker: everything the plug-ins of hacks.py get through the gate for one region, each plug-in with a budget of its own.
    That is counted in steps (solvers.CLOCK), so it comes out the same on a busy machine. `seconds` are real, and `overdue` says how
    often the real clock had to end something, after which nothing is remembered for others."""
    from pare_contract import branches, hacks, solvers
    r, before = family(c, children, child_summaries), solvers.CLOCK.overdue
    r.scan = seen

    class Timed(hacks.Search):
        times = {}

        def turn(self, name, fn, purse=None):
            start = time.process_time()
            out, hung = limited(lambda: super(Timed, self).turn(name, fn, purse), SAFETY * BUDGET)
            self.times[name] = round(time.process_time() - start, 3)
            solvers.CLOCK.overdue += hung
            return (None, True) if hung else out
    s = Timed(r, mode)
    s.times = times = {}
    with hacks.here(r):
        with branches.searching(r):
            sound = s.begin()
            if sound:
                s.ask(hacks.about_all())
        if solvers.CLOCK.overdue == before:
            branches.remember(r, s.proofs)
        if sound:
            s.ask(hacks.about_parts())
    settled, proofs, refused, over, errors = s.region, s.proofs, s.refused, s.over, s.errors
    return {**described(c), "sound": sound, "as_extracted": settled is r, "over": over, "errors": errors, "refused": len(refused), "seconds": times, "overdue": solvers.CLOCK.overdue - before,
            "proofs": [{"by": p.candidate.hack, "says": type(p.candidate.claim).__name__, "claim": {k: v for k, v in hacks.in_words(p.candidate.claim).items() if k != "claim"}, "queries": p.queries, "rewritten": p.rewritten, "requires": list(p.requires),
                        "what": p.summary or (dict(p.candidate.claim.detail, property=p.candidate.claim.family) if hasattr(p.candidate.claim, "family") else p.candidate.note)} for p in proofs]}


def discover_one(job):
    e, children, question, seen, *more = job
    from pare_contract import proof_cache
    return e, proof_cache.answer(lambda: discover_region(read_one(e), read_nested(e.file, children), seen, *more), *question, keep=lambda r: not r["errors"] and not r["overdue"])


def discover_class(jobs):
    """Runs in a worker: `discover_one` for regions that are the same apart from names (monomorph_dedup.py). The first is searched. What was found is
    proved again for each of the others, with the summaries of what that one runs. If one of the claims does not get through, that region is searched too."""
    from pare_contract import monomorph_dedup, proof_cache
    same, out = monomorph_dedup.Class(), []
    for e, children, question, seen, *more in jobs:
        same.search = lambda c, below, seen=None: discover_region(c, below, seen, *more)  # noqa: B023
        find = lambda: same.discover(read_one(e), read_nested(e.file, children), seen)[0]  # noqa: B023, E731
        out.append((e, proof_cache.answer(find, *question, keep=lambda r: not r["errors"] and not r["overdue"])))
    return out


def class_lost(jobs, seconds):
    return [(e, nothing_known(read_one(e), seconds)) for e, *_ in jobs]


def best_claim(row):
    """(kind, words) of the claim in a row of `discover_region` that is worth most to whoever runs the region, or None. Only one that takes
    nothing for granted and is about the contract as it was extracted."""
    from evis_contract import summaries
    good = [p for p in row["proofs"] if row["as_extracted"] and p["says"] in summaries.CLAIMS and not p["requires"]]
    p = min(good, key=lambda p: summaries.rank(p["says"], p["what"]), default=None)
    return p and (p["says"], {"claim": p["says"], **p["claim"]})


class Waves:
    """The regions of a corpus in the order in which they have to be looked at: whatever a region runs is in an earlier wave. After each wave
    there is a summary of its regions for the next ones, except of those that can come back to themselves."""

    def __init__(self, all_, some):
        from evis_contract import summaries
        self.all_, self.some, self.done = all_, some, {}  # `done`: digest of a region with all it runs -> RegionSummary
        # A region is known by its digest with all that it runs: the same name can mean different functions in two modules.
        light = [{"metadata": {"module": "", "region_id": all_.deep(e)}, "effects": [{"kind": "fn_call", "callee": all_.deep(x)} for _, x in all_.children(e) if x is not None]} for e in some]
        g = summaries.region_graph(light)
        self.waves, self.circular = summaries.waves_of(g), g.recursive
        self.wanted = {k for ks in g.below for k in ks} - g.recursive

    def __iter__(self):
        return iter(self.waves)

    def below(self, e):
        """region id -> RegionSummary, of all regions below this one that have one."""
        out, seen, stack = {}, set(), [e]
        while stack:
            for name, x in self.all_.children(stack.pop()):
                if x is not None and name not in seen:
                    seen.add(name)
                    stack.append(x)
                    s = self.done.get(self.all_.deep(x))
                    if s is not None:
                        out[name] = dataclasses.replace(s, region_id=name)
        return out

    def learn(self, i, row):
        """The region with number i has been looked at. Somebody runs it, or nothing is worked out."""
        from evis_contract import blackboard, summaries
        if i in self.wanted:
            e, c = self.some[i], read_one(self.some[i])
            self.done[self.all_.deep(e)] = summaries.build_region_summary(c, blackboard.build_blackboard(c, self.below(e)), proved_claim=best_claim(row) or (None, None))


LEVELS = ("none", "shape", "one case", "varlen", "mixers", "float law", "composed", "cases", "identified")  # from nothing to one law for all of it
EXPLAINED = LEVELS[2:]
NEWER = {"MixerLaw", "VarlenLaw", "FloatLaw", "FloatNest"}  # weaker words than those there were before, see `verdict`


def verdict(row):
    """What is known about a region: (how much, property).

      identified  one law, or one name, for all it does
      cases       a PiecewiseLaw: up to 12 cases, and all it does in each of them is short
      composed    one of these two about the code around other regions, and a proved claim about each of those
      float law   a FloatLaw: short formulas over exact IEEE-754 operations, or a FloatNest, which is that around other regions
      mixers      a MixerLaw: a program of up to 40 steps per lane, which a Law would not be allowed
      varlen      a VarlenLaw with several cases: as a PiecewiseLaw, but each of its bigger words counts as one operation
      one case    a VarlenLaw that needs no cases: one short formula for everything, in those bigger words
      shape       how values move from turn to turn, but something in it is too long to be called known
      none        everything else

    Everything from `one case` up is called explained. `leans_on_newer` says if that would be so without the four claims that
    came last, whose words are weaker, and `leans_on_one_case` if it would be so without the weakest of them."""
    says = {}
    for p in row["proofs"]:
        says.setdefault(p["says"], p)
    law, named = says.get("Law"), says.get("Named")
    if law and law["what"]["tier"] == "identified":
        return "identified", law["what"]["property"]
    if named:
        return "identified", named["what"]["property"]
    if any(p["by"] == "small_table" for p in row["proofs"]):
        return "identified", "table"
    if "PiecewiseLaw" in says:
        return "cases", "cases"
    if "CompositionalLaw" in says:
        return "composed", "cases" if says["CompositionalLaw"]["what"]["outer"] == "piecewise" else says["CompositionalLaw"]["what"]["property"]
    floats = says.get("FloatNest") or says.get("FloatLaw")
    if floats and floats["what"]["tier"] != "shape":
        return "float law", floats["what"]["property"]
    if "MixerLaw" in says:
        return "mixers", says["MixerLaw"]["what"]["property"]
    if "VarlenLaw" in says:
        return "varlen" if says["VarlenLaw"]["what"]["branch_count"] > 1 else "one case", says["VarlenLaw"]["what"]["property"]
    if law or floats:
        return "shape", (law or floats)["what"]["property"]
    return "none", ""


def _kinds(x):
    """The kinds of all claims inside a claim in JSON. `one case` stands next to VarlenLaw if there is only one."""
    if isinstance(x, (list, tuple)):
        return set().union(*map(_kinds, x))
    if not isinstance(x, dict):
        return set()
    own = {x["claim"]} if "claim" in x else set()
    return (own | {"one case"} if own == {"VarlenLaw"} and len(x.get("cases", ())) == 1 else own).union(*map(_kinds, x.values()))


def leans_on_newer(row):
    """Is a region explained only by a claim of the newer kinds, or by one that has such a claim inside?"""
    much, _ = verdict(row)
    return much in LEVELS[2:6] or much == "composed" and all(_kinds(p.get("claim")) & NEWER for p in row["proofs"] if p["says"] == "CompositionalLaw")


def leans_on_one_case(row):
    """Is a region explained only by `one case`, or by a claim that has one inside? These are the weakest words there are: names for a few
    values, and everything else is short in terms of those. Loops written so that nobody would explain them can pass."""
    much, _ = verdict(row)
    kind = {"composed": "CompositionalLaw", "float law": "FloatNest", "varlen": "VarlenLaw"}.get(much)
    mine = [p for p in row["proofs"] if p["says"] == kind]
    return much == "one case" or bool(mine) and all("one case" in _kinds(p.get("claim")) for p in mine)


TRIVIAL = {"counting only", "trivial", "free-running", "geometric", "constant"}  # true, but nobody needed to be told


def discover_all(crates, every, scalar_only=False):
    """Everything all plug-ins can prove about every distinct complete region of the coverage run, in waves: a region that others run comes
    before them, and they are given a summary of it. Regions of one wave that are copies of each other are searched once, see `discover_class`."""
    from evis_contract import summaries
    from pare_contract import hacks, monomorph_dedup, proof_cache, scan
    mode = hacks.mode_of()  # part of every question: in compile mode most regions are not looked at, and that is no answer for a census
    before, start = resource.getrusage(resource.RUSAGE_CHILDREN), time.monotonic()
    use = scan.wanted(SCAN)
    all_ = distinct(crates, KINDS)
    some = [e for e in all_.jobs[::every] if not scalar_only or all_.llvm(e) != "vectorized"]
    if scalar_only:
        print(f"--scalar-only: {len(all_.jobs[::every]) - len(some)} of {len(all_.jobs[::every])} regions are left out, in functions that LLVM vectorized in the end. The numbers below are not about all regions")
    waves, known, asked, copies, looked, seen = Waves(all_, some), {}, 0, 0, 0, {}
    for wave in waves:
        work = []
        for i in wave:
            e = some[i]
            below = waves.below(e)
            question = "everything", e.line, all_.deep(e), BUDGET, mode, *([scan.version()] if use else []), *([summaries.fingerprint(below)] if below else [])
            found = proof_cache.current().get(*question)
            if found is None:
                work.append((e, all_.nested(e), question, below))
            else:  # an answer from an earlier run needs no worker
                known[e.key] = found["is"]
        if use and work and not asked:
            looked = time.monotonic()
            seen = scan.scan([OUT / "lib" / c for c in crates], OUT / "scan_results.jsonl", WORKERS, sure=bool(SCAN))
            looked = time.monotonic() - looked
        asked += len(work)
        jobs = monomorph_dedup.grouped(all_, [(e, nested, question, seen.get(e.key), below, mode) for e, nested, question, below in work])
        copies += len(work) - len(jobs)
        known.update((e.key, r) for found in in_processes(discover_class, jobs, WORKERS, lost=class_lost) for e, r in found)
        for i in wave:
            waves.learn(i, known[some[i].key])
    rows = [{"crate": e.crate, "digest": e.key, "llvm": all_.llvm(e), **known[e.key]} for e in some]
    wall, after = time.monotonic() - start, resource.getrusage(resource.RUSAGE_CHILDREN)
    rows.sort(key=lambda r: (r["kind"], crates.index(r["crate"]), r["digest"]))
    (OUT / "discovered.json").write_text(json.dumps(rows, indent=1))
    summarize(rows)
    print(f"{len(some) - asked} of {len(some)} regions were answered from the proof cache, {copies} of the others are copies of one that was searched")
    print(f"{len(waves.waves)} waves, {len(waves.done)} summaries for those that run others, {sum(s.proved_claim_kind is not None for s in waves.done.values())} of them with a claim; "
          f"{len(waves.circular)} regions can come back to themselves and have none")
    print(f"pare-scan: {f'{len(seen)} regions in {looked:.1f} s, which is part of the time below' if seen else 'not needed' if use else 'not used'}")
    print(f"wall {wall:.1f} s, CPU {after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime:.0f} s with {WORKERS} workers; by step{', when it was worked out' if asked < len(some) else ''}:",
          {k: round(v) for k, v in sum((collections.Counter(r["seconds"]) for r in rows), collections.Counter()).most_common()})


def summarize(rows):
    for fast, kind in [(fast, kind) for fast in (False, True) for kind in KINDS]:
        mine = [r for r in rows if r["kind"] == kind and r.get("guarded", False) == fast]
        if not mine:
            continue
        known = [(verdict(r), r) for r in mine]
        count = lambda test: sum(1 for (much, what), r in known if test(much, what, r))  # noqa: E731
        say = lambda n: f"{n} ({100 * n / len(mine):.1f}%)"  # noqa: E731
        floats = count(lambda m, w, r: r.get("float"))
        print(f"\n{kind}: {len(mine)} distinct {'GUARDED FAST PATH ONLY' if fast else 'complete'}, {say(count(lambda m, w, r: r['sound']))} proved sound, {count(lambda m, w, r: not r['as_extracted'] and r['sound'])} of them after dropping claims"
              + (f"; {say(floats)} compute with floating point" if floats else ""))
        print(f"  one of the old names            {say(count(lambda m, w, r: any(p['says'] == 'Named' or p['by'] == 'small_table' for p in r['proofs'])))}")
        print(f"  identified                      {say(count(lambda m, w, r: m == 'identified'))}")
        print(f"    without the trivial ones      {say(count(lambda m, w, r: m == 'identified' and w not in TRIVIAL))}")
        print(f"  by cases (PiecewiseLaw)         {say(count(lambda m, w, r: m == 'cases'))}")
        print(f"  composed (CompositionalLaw)     {say(count(lambda m, w, r: m == 'composed'))}")
        print(f"  short floating point (FloatLaw) {say(count(lambda m, w, r: m == 'float law'))}")
        print(f"  stirred in lanes (MixerLaw)     {say(count(lambda m, w, r: m == 'mixers'))}")
        print(f"  by cases, bigger words (Varlen) {say(count(lambda m, w, r: m == 'varlen'))}")
        print(f"  one case, bigger words (Varlen) {say(count(lambda m, w, r: m == 'one case'))}")
        print(f"  explained, all of these         {say(count(lambda m, w, r: m in EXPLAINED))}")
        print(f"    without the four newer claims {say(count(lambda m, w, r: m in EXPLAINED and not leans_on_newer(r)))}")
        print(f"    without any `one case`        {say(count(lambda m, w, r: m in EXPLAINED and not leans_on_one_case(r)))}")
        print(f"  only the shape                  {say(count(lambda m, w, r: m == 'shape'))}")
        print(f"  nothing                         {say(count(lambda m, w, r: m == 'none'))}")
        table = collections.defaultdict(collections.Counter)
        for (much, what), r in known:
            table[what or "-"][much, r["llvm"]] += 1
        print(f"  {'property':28}{'identified: scalar':>20}{'vectorized':>12}{'inlined':>9}   {'shape: scalar':>14}{'vectorized':>12}{'inlined':>9}")
        for what, n in sorted(table.items(), key=lambda x: -sum(v for (m, _), v in x[1].items() if m == "identified")):
            if what != "-":
                print(f"  {what:28}{n['identified', 'scalar']:20}{n['identified', 'vectorized']:12}{n['identified', None]:9}   {n['shape', 'scalar']:14}{n['shape', 'vectorized']:12}{n['shape', None]:9}")
        helped = [(m, w, r) for (m, w), r in known if r.get("inlined")]
        if helped:
            print(f"  with an inlined helper: {len(helped)}, {sum(m == 'identified' for m, w, r in helped)} identified, {sum(any(p['by'] in ('isa_cover', 'branchless_codec') for p in r['proofs']) for m, w, r in helped)} with a shorter form or an instruction")
    # A whole function with loops repeats what was found in the code around them, and a fast path is not the region.
    groups = {"complete loops and functions without loops": lambda r: not r.get("guarded") and r["kind"] not in ("function", "straight_block"),
              "complete pieces of functions, between the loops": lambda r: not r.get("guarded") and r["kind"] == "straight_block",
              "complete whole functions with loops": lambda r: not r.get("guarded") and r["kind"] == "function", "GUARDED FAST PATH ONLY": lambda r: r.get("guarded")}
    for by, (group, belongs) in itertools.product(("isa_cover", "dead_guard", "branchless_codec"), groups.items()):
        found, regions = collections.Counter(), collections.defaultdict(set)
        for r in filter(belongs, rows):
            for p in r["proofs"]:
                if p["by"] == by:
                    w = p["what"]
                    key = (f"{w['kind']}: {w['instruction']}" + (" (source is vector code)" if w["vector_code_already"] else "") if by == "isa_cover" else
                           ("panic" if w.get("panic") else w["condition"]) + f" always {w['always']}" if by == "dead_guard" else "shorter equivalent")
                    found[key] += 1
                    regions[key].add(r["digest"])
        if found:
            print(f"\n{by}, {group}: {sum(found.values())} proofs in {len({d for x in regions.values() for d in x})} regions")
        for k, v in sorted(found.items(), key=lambda x: (x[0].split(":")[0], -x[1])):
            print(f"  {k:55}{v:6} in {len(regions[k])} regions")
    for group, belongs in groups.items():
        apart = [p["what"] for r in filter(belongs, rows) for p in r["proofs"] if p["what"].get("tier") == "piecewise" or p["what"].get("outer") == "piecewise"]
        whole = [p["what"] for r in filter(belongs, rows) for p in r["proofs"] if p["what"].get("tier") == "composed"]
        buffers = {r["digest"] for r in filter(belongs, rows) for p in r["proofs"] for x in (p["what"], *p["what"].get("branches", ())) for q in x.get("laws") or () if q["law"] == "bit_buffer"}
        if apart:
            many = lambda key: dict(sorted(collections.Counter(w[key] for w in apart).items()))  # noqa: E731
            print(f"\ncases, {group}: {len(apart)} claims\n  number of cases                 {many('branch_count')}\n  kinds of operations, worst case {many('max_branch_ops')}\n  kinds in all names together     {many('named_ops')}")
            print("  what cases do                  ", dict(collections.Counter(k for w in apart for k in w["kinds"]).most_common(24)))
        if whole:
            print(f"composed, {group}: {len(whole)} claims, of {dict(collections.Counter(x['tier'] for w in whole for x in w['composed_of']).most_common())} parts,",
                  dict(collections.Counter(str(x['property']) for w in whole for x in w['composed_of']).most_common(12)))
        if buffers:
            print(f"bit buffers, {group}: in {len(buffers)} regions")
    print(f"\ngoals of the proofs: {sum(p['queries'] for r in rows for p in r['proofs'])} by both solvers, {sum(p['rewritten'] for r in rows for p in r['proofs'])} by rewriting; "
          f"{sum(r['refused'] for r in rows)} candidates refused by the gate; {sum(bool(r['over']) for r in rows)} regions over budget in some plug-in, {sum(bool(r['errors']) for r in rows)} with an error in one")
    for r in rows:
        for e in r["errors"]:
            print(f"  error: {r['crate']} {r['region']}: {e[:200]}")


def timing(crates, rounds, calls=True):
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
                    r, wall, cpu = cargo(src, work / "target", mode, work / "contracts", options=EXTRACT if calls else None)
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


def audit_one(job):
    """Runs in a worker: some of the claims proved for one region, on concrete inputs and with damage done to them, or
    some of the corrupted versions of its contract."""
    row, place, inner, what, i, n = job
    import random
    from pare_contract import audit, verify
    verify.TIMEOUT_MS = 2000
    contract, out = read_one(place), []
    if what == "contract":
        others = read_nested(place[1], inner)
        for change, bad in audit.tampered(contract, random.Random(row["digest"]))[i::n]:
            accepted, late = limited(lambda bad=bad: audit.accepts(bad, others))
            same = None
            if accepted:  # then it had better say the same as before. Rare, so it gets the time it needs
                was, verify.TIMEOUT_MS = verify.TIMEOUT_MS, 60000
                same, shown, _ = limited(lambda bad=bad: audit.harmless(contract, bad), 600)[0] or (None, None, 0)
                same, verify.TIMEOUT_MS = "not known" if same is None else "no harm" if same and not shown else "ACCEPTED", was
            out.append(("contract", late, (change, same)))
        return row, out
    for p in row["proofs"][i::n]:
        if p["says"] != "Named" and p["says"] not in NEWER and not p["says"].startswith("Float"):  # those have auditors of their own, in their tests
            r, late = limited(lambda p=p: audit.audit(contract, audit.claim_of(p["says"], p["claim"]), others=read_nested(place[1], inner)))
            out.append((p["by"], late, r))
    return row, out


def audit_lost(job, seconds):
    return job[0], [("contract", True, (HARD, None)) if job[3] == "contract" else (HARD, True, None)]


def audit_all(crates, every):
    """Every N-th region of the last `discover` run, by means that share nothing with the proofs. Contracts with calls,
    fast paths or a panic in a nested loop are corrupted too, whether or not anything was proved about them. A change can
    do no harm: an exit that is never taken can be left out. What was accepted counts as wrong unless that is proved."""
    rows = [r for r in json.loads((OUT / "discovered.json").read_text()) if r["as_extracted"] and r["sound"] and r["crate"] in crates and (r["proofs"] or r["guarded"] or r["calls"] or r["inlined"])]
    all_ = distinct(crates, KINDS)
    places = {e.key: e for e in all_.jobs}
    tamper = collections.defaultdict(collections.Counter)
    start, tally, damage, bad = time.monotonic(), collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter), []
    jobs = []
    for r in rows[::every]:  # a region that takes long is shared out, and goes first
        slow, at = r["seconds"].get("check", 0), (r, places[r["digest"]], all_.nested(places[r["digest"]]))
        for what, n in (("claims", len(r["proofs"]) + 7 >> 3), ("contract", min(40, 1 + int(4 * slow)))):
            jobs += [(slow, *at, what, i, n) for i in range(n)]
    jobs.sort(key=lambda j: -j[0])
    for row, out in in_processes(audit_one, [j[1:] for j in jobs], WORKERS, lost=audit_lost):
        for by, late, r in out:
            if by == "contract":
                tamper[r[0]]["out of time" if late else r[1] or "refused"] += 1
                if r[1] in ("ACCEPTED", "not known"):
                    bad.append(("corrupted contract accepted", row["crate"], row["region"], r[0], r[1]))
                continue
            if late:
                tally[by]["out of time"] += 1
                continue
            tally[by]["claims"] += 1
            tally[by]["samples"] += r["compared"]
            tally[by]["not proved again in time"] += not r["again"]
            tally[by]["never compared"] += not r["compared"]
            if r["wrong"]:
                bad.append(("proved, but a sample disagrees", row["crate"], row["region"], by, r["wrong"]))
            for what, accepted, shown in r["damaged"]:
                damage[what]["accepted, a sample disagrees" if accepted and shown else "accepted, samples agree" if accepted else "refused, a sample disagrees" if shown else "refused"] += 1
                if accepted and shown:
                    bad.append(("wrong claim accepted", row["crate"], row["region"], by, what, shown))
    print(f"{len(rows[::every])} regions, wall {time.monotonic() - start:.0f} s")
    for by, n in tally.items():
        print(f"  {by:20}{dict(n)}")
    kinds = ("refused, a sample disagrees", "refused", "accepted, samples agree", "accepted, a sample disagrees")
    print("damaged claims" + " " * 24 + "".join(f"{k:>31}" for k in kinds))
    for what, n in sorted(damage.items()):
        print(f"  {what:36}" + "".join(f"{n[k]:31}" for k in kinds))
    print(f"  {'all':36}" + "".join(f"{sum(n[k] for n in damage.values()):31}" for k in kinds))
    kinds = ("refused", "no harm", "ACCEPTED", "not known", "out of time")
    print("corrupted contracts" + " " * 21 + "".join(f"{k:>14}" for k in kinds))
    for what, n in sorted(tamper.items()):
        print(f"  {what:38}" + "".join(f"{n[k]:14}" for k in kinds))
    print(f"false positives: {len(bad)}")
    for b in bad[:40]:
        print("  ", *(str(x)[:200] for x in b))


def strict_one(job):
    """Runs in a worker: one region and everything proved about it once more, with nothing left to the rewriter."""
    row, place, inner = job
    from pare_contract import audit, hacks, strict, verify
    verify.TIMEOUT_MS, verify.STRICT_SMT = 2000, True
    os.environ.pop("PARE_CONTRACT_CACHE", None)
    verify.STRICT_LOG.clear()
    said = collections.Counter()

    def again():
        with verify.one_builder():
            r = family(read_one(place), read_nested(place[1], inner)).settled()
            said["regions"] += r.check().ok
            for p in row["proofs"]:
                said["claims"] += 1
                said["claims proved again"] += hacks.gate(r, hacks.Candidate(p["by"], audit.claim_of(p["says"], p["claim"]))).proved
    try:
        late = limited(again, 90)[1]
    except strict.Disagreement as e:
        return row, dict(said), dict(verify.STRICT_LOG), str(e)
    return row, dict(said) | {"out of time": int(late)}, dict(verify.STRICT_LOG), None


def strict_all(crates, every):
    """Regions of the last `discover` run with `verify.STRICT_SMT`: every step of the rewriter and every goal as it was stated, by
    both solvers. `open`: neither a proof nor a counterexample in the time given."""
    rows = [r for r in json.loads((OUT / "discovered.json").read_text()) if r["sound"] and r["crate"] in crates and r["proofs"]]
    all_ = distinct(crates, KINDS)
    places, start = {e.key: e for e in all_.jobs}, time.monotonic()
    said, log, bad = collections.Counter(), collections.Counter(), []
    for row, n, m, wrong in in_processes(strict_one, [(r, places[r["digest"]], all_.nested(places[r["digest"]])) for r in rows[::every]], WORKERS, lost=lambda job, seconds: (job[0], {"out of time": 1}, {}, None)):
        said.update(n)
        log.update(m)
        if wrong:
            bad.append((row["crate"], row["region"], wrong))
    print(f"--strict-smt: {len(rows[::every])} of {len(rows)} regions with a proof, wall {time.monotonic() - start:.0f} s")
    print(f"  {dict(said)}")
    print(f"  steps of the rewriter: {log['steps']}, of {log['forms']} forms (each proved by both solvers, once per worker); {log['open']} steps not settled in time")
    print(f"  goals as they were stated: {log['goals']}, {log['goals'] - log['goals open']} proved by both solvers directly; {log['goals open']} not settled that way in time")
    print(f"disagreements: {len(bad)}")
    for b in bad[:20]:
        print("  ", *(str(x)[:300] for x in b))


def renamed(contract):
    """The contract with every name in it replaced, the same name always by the same one. {old: new} says how."""
    names, c = {}, json.loads(json.dumps(contract))

    def new(holder, *keys):
        for k in keys:
            if holder.get(k):
                names[holder[k]] = holder[k] = "x" + hashlib.sha256(holder[k].encode()).hexdigest()[:20]
    m = c["metadata"]
    new(m, "module", "function", "demangled", "region_id", "source")
    for x in m.get("inlined_calls", ()):
        new(x, "callee")
    for e in c["effects"]:
        new(e, "child", "callee")
    for x in c["exits"]:
        new(x, "noreturn_callee")
    for x in c.get("fallback", {}).get("instead_of", ()):
        new(x, "detail")
    for g in c["globals"]:
        new(g, "name")
    return c, names


TURNS = 4


def names_one(job):
    """Runs in a worker: does discovery say the same about a region when nothing in it has its name any more?"""
    place, inner = job
    os.environ.pop("PARE_CONTRACT_CACHE", None)
    c, below = read_one(place), read_nested(place.file, inner)
    others = [renamed(x) for x in (c, *below.values())]
    names = {k: v for _, n in others for k, v in n.items()}
    shown = lambda n: "&" + n if len(n) < 23 else f"{('&' + n)[:10]}~{n[-9:]}"  # as laws.Reader shows a global  # noqa: E731

    def answer(contract, children):
        """What discovery says, with the new names, and the kinds of claims."""
        r = discover_region(contract, children)
        text = json.dumps([r["sound"], [[p["by"], p["says"], p["claim"], p["what"], p["requires"]] for p in r["proofs"]]])
        text = re.sub(r'"digest": "[0-9a-f]{64}"', '"digest": ""', text)  # of a contract, names included
        for old, new in names.items():
            text = text.replace(shown(old), shown(new))
        for old, new in sorted(names.items(), key=lambda x: -len(x[0])):
            text = text.replace(json.dumps(old), json.dumps(new)).replace(json.dumps(old)[1:-1] + ":", new + ":")
        return text, [p["says"] for p in r["proofs"]]
    was, now = set(), set()
    for turn in range(TURNS):  # the search has limits in milliseconds, so now and then it words the same region in two ways
        text, says = answer(c, below)
        was.add(text)
        now.add(answer(others[0][0], {names[k]: x for k, (x, _) in zip(below, others[1:])})[0])
        if was & now:
            break
    return place.key, says, turn if was & now else None


def names_all(crates):
    """Regions of the last `discover` run, of each kind of claim some, with all their names replaced."""
    rows = [r for r in json.loads((OUT / "discovered.json").read_text()) if r["sound"] and r["proofs"] and r["crate"] in crates and not r["over"] and sum(r["seconds"].values()) < 8]
    want = {"PiecewiseLaw": 26, "CompositionalLaw": 26, "bit_buffer": 14, "Named": 12, "SameAs": 8, "Cover": 10, "DeadGuard": 10, "Law": 14}
    some, tally = {}, collections.Counter()
    for r in sorted(rows, key=lambda r: r["digest"]):
        kinds = {p["says"] for p in r["proofs"]} | ({"bit_buffer"} if '"bit_buffer"' in json.dumps(r["proofs"]) else set())
        kind = next((k for k in want if k in kinds and want[k]), None)
        if kind:
            want[kind] -= 1
            some[r["digest"]] = r
    all_ = distinct(crates, KINDS)
    places, bad, again = {e.key: e for e in all_.jobs}, [], 0
    for key, says, turn in in_processes(names_one, [(places[k], all_.nested(places[k])) for k in some], WORKERS, lost=lambda job, seconds: (job[0].key, [], None)):
        tally.update(says)
        again += bool(turn)
        if turn is None:
            bad.append((some[key]["crate"], some[key]["region"]))
    print(f"every name replaced: {len(some)} regions of {len({r['crate'] for r in some.values()})} crates, {sum(tally.values())} claims {dict(tally)}")
    print(f"answers compared more than once, because the search words a region in two ways now and then, whatever its names: {again}")
    print(f"regions with another answer: {len(bad)}", *bad[:20], sep="\n  ")


RATES = ("guarded", "guarded known", "whole", "whole known", "scalar", "complete", "proved", "loops", "acyclic", "named", *LEVELS[1:], *(f"scalar {k}" for k in ("named", *LEVELS[1:])))
RUNTIME = {"adler2": "adler2", "siphasher": "siphasher", "uuid": "uuid", "http": "http", "semver": "semver", "roxmltree": "roxmltree",
           "pulldown-cmark": "pulldown-cmark/pulldown-cmark", "qoi": "qoi", "yazi": "yazi", "gif": "image-gif"}
WORKLOADS = "adler2 siphasher uuid http semver roxmltree pulldown_cmark qoi_decode qoi_encode yazi_compress yazi_decompress image_gif".split()
SIMD = re.compile(r"v?(?:p(?!ush|op|ause|refetch|ext|dep)|movdq|movup|movap|perm|extract|insert|broadcast|(?:add|sub|mul)p)")


def profile(binary, name, data, out, again):
    """Instructions executed per (object file, address) inside the workload's own function, from callgrind."""
    r = None if again else subprocess.run(["valgrind", "--tool=callgrind", f"--callgrind-out-file={out}", f"--toggle-collect=*work_{name}*", "--dump-instr=yes",
                        "--dump-line=no", "--compress-pos=no", "--compress-strings=no", binary, name, data], capture_output=True, text=True)
    if r is not None and r.returncode:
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


def build_workloads(work, crates, calls=True):
    for c in crates:
        export(c, work / "src")
    (work / "bin/src").mkdir(parents=True)
    shutil.copy(Path(__file__).with_name("workloads.rs"), work / "bin/src/main.rs")
    (work / "bin/Cargo.toml").write_text('[package]\nname = "workloads"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\n'
                                         + "".join(f'{k} = {{ path = "../src/{v}" }}\n' for k, v in RUNTIME.items())
                                         + "[profile.release]\ndebug = 2\ncodegen-units = 1\nlto = false\n[workspace]\n")
    r, _, _ = cargo(work / "bin", work / "target", "extract", work / "contracts", options={"FUNCTION": 1, "LOCS": 1, **({"ACYCLIC": 2000, **EXTRACT} if calls else {})},
                    flags="-C target-cpu=x86-64-v3")
    if r.returncode:
        raise SystemExit(r.stderr[-3000:])


def runtime(again, calls=True):
    """How much of what twelve real workloads execute lies in a region with a complete contract?

    An executed instruction belongs to the innermost loop of its function that contains its source
    position (with the inlining chain). Where that is ambiguous, every candidate must be complete. A
    function without loops is one region. Code outside the loops of a function with loops, and Rust's
    precompiled standard library, have no region at all and count as not covered.

    `complete` is that, for regions described whatever happens. Two more columns are not part of it: `guarded`,
    where the region is only the fast path, and `whole`, code outside the loops of a function that is
    described as a whole. An instruction is in one of the three at most."""
    from pare_contract import region
    work = OUT / "runtime"
    if work.exists() and not again:
        shutil.rmtree(work)
    crates = [p.split("/")[0] for p in RUNTIME.values()]
    before = {c: dirty(checkout(c)) for c in crates}
    if not again:
        build_workloads(work, crates, calls)
    binary = str(work / "target" / TRIPLE / "release/workloads")
    with ThreadPoolExecutor(6) as pool:
        costs = dict(zip(WORKLOADS, pool.map(lambda w: profile(binary, w, work / "src", work / f"{w}.callgrind", again), WORKLOADS)))
    of = collections.defaultdict(list)  # function -> regions
    for r in region.load(work / "contracts"):
        if not r.is_piece:  # code between loops counts as not covered here, runtime_bench.py says how much of it is in pieces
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
        around = tuple(r for r in mine if r.kind == "function")
        if not mine:
            status, found = "no contract (precompiled std)", ()
        elif not loops:
            status, found = "", tuple(mine)
        else:
            found = [r for r in loops if chain in lines[id(r)]]
            depth = max((r.metadata["depth"] for r in found), default=0)
            found = tuple(r for r in found if r.metadata["depth"] == depth)
            status = "" if found else "outside the loops"
            found = found or around
        place[at] = (status, simd[s[0]] < 3, name, found)
    hot = {r.id: r for c in costs.values() for (where, at) in c if where == binary for r in place[at][3] if r.usable}
    jobs = sorted(((k, json.dumps(r.contract), json.dumps({x.id: x.contract for x in r.below()})) for k, r in hot.items()), key=lambda j: -len(j[1]))
    found_out = dict(in_processes(prove_one, jobs, WORKERS, lost=lambda job, seconds: (job[0], nothing_known(json.loads(job[1]), seconds))))
    proved = {k: (r["sound"] and r["as_extracted"], r["sound"], any(p["says"] == "Named" for p in r["proofs"]), *verdict(r)) for k, r in found_out.items()}
    for fast in (False, True):
        some = [p for k, p in proved.items() if hot[k].guarded == fast]
        print(f"{len(some)} {'guarded fast paths' if fast else 'complete contracts'} executed: {sum(p[0] for p in some)} pass check_self, {sum(p[1] for p in some)} once unproved claims are dropped, "
              f"{sum(p[2] for p in some)} have one of the old names, " + ", ".join(f"{sum(p[3] == k for p in some)} {k}" for k in LEVELS[:0:-1]))
    print(f"{'workload':17}{'Minstr':>8}{'libc':>7} |{'scalar':>8}{'complete':>10}{'proved':>8}{'loops':>7}{'acyclic':>9} |{'named':>7}{'identified':>12}{'cases':>7}{'composed':>10}{'newer':>7}{'shape':>7} |{'complete':>10}{'identified':>12}{'cases':>7}{'composed':>10}{'newer':>7}{'shape':>7} |{'GUARDED':>9}{'known':>7} |{'WHOLE':>7}{'known':>7}   "
          "of the instructions outside libc, %; middle: of the scalar ones; GUARDED (fast path only) and WHOLE (around the loops of a function) are not in `complete`; newer: MixerLaw, VarlenLaw or FloatLaw; known: any of these but the shape")
    rows, declines, blockers, hottest = [], collections.Counter(), collections.Counter(), collections.Counter()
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
                much = ("named" if all(proved[r.id][2] for r in found) else "", min((proved[r.id][3] for r in found), key=LEVELS.index))
                for key in much:
                    n[key] += k
                    n["scalar " + key] += k * scalar
                for r in found:
                    hottest[w, r.id] += k / len(found)
            elif not status and found and all(r.usable for r in found):
                n["guarded"] += k
                n["guarded known"] += k * all(proved[r.id][3] in EXPLAINED for r in found)
                n["why", "fast path only"] += k
                for r in found:
                    hottest[w, r.id] += k / len(found)
            elif status == "outside the loops" and found and all(r.complete for r in found):
                n["whole"] += k
                n["whole known"] += k * all(proved[r.id][3] in EXPLAINED for r in found)
                n["why", "in a function that is described as a whole"] += k
            else:
                n["why", status or "declined: " + "+".join(sorted({x for r in found for x in r.declined}))] += k
                if found and not status:
                    blockers[w, min(r.id for r in found if not r.usable)] += k / sum(costs[w].values())
        share = lambda key, of="rust": 100 * n[key] / max(1, n[of])
        rows.append({"workload": w, "instructions": sum(costs[w].values()), "libc": n["libc"], "rust": n["rust"],
                     **{k: share(k) for k in RATES},
                     "of_scalar": share("scalar complete", "scalar"), "scalar_complete": share("scalar complete"),
                     "why": {k[1]: share(k) for k in sorted((k for k in n if isinstance(k, tuple)), key=lambda k: -n[k])}})
        r = rows[-1]
        for k, v in r["why"].items():
            declines[k] += v / len(WORKLOADS)
        line = lambda r, scalar: (f" |{r['scalar']:8.1f}{r['complete']:10.1f}{r['proved']:8.1f}{r['loops']:7.1f}{r['acyclic']:9.1f} |{r['named']:7.1f}{r['identified']:12.1f}{r['cases']:7.1f}{r['composed']:10.1f}{sum(r[k] for k in LEVELS[2:6]):7.1f}{r['shape']:7.1f} |"  # noqa: E731
                                  f"{100 * r['scalar_complete'] / scalar:10.1f}{100 * r['scalar identified'] / scalar:12.1f}{100 * r['scalar cases'] / scalar:7.1f}{100 * r['scalar composed'] / scalar:10.1f}{100 * sum(r['scalar ' + k] for k in LEVELS[2:6]) / scalar:7.1f}{100 * r['scalar shape'] / scalar:7.1f} |{r['guarded']:9.1f}{r['guarded known']:7.1f} |{r['whole']:7.1f}{r['whole known']:7.1f}   ")
        print(f"{w:17}{r['instructions'] / 1e6:8.1f}{100 * n['libc'] / r['instructions']:6.1f}%" + line(r, max(r["scalar"], 1e-9)) + ", ".join(f"{k} {v:.0f}" for k, v in list(r["why"].items())[:3] if v >= 1))
    mean = {k: statistics.mean(r[k] for r in rows) for k in (*RATES, "scalar_complete")}
    print(f"{'mean, equal weight':32}" + line(mean, mean["scalar"]))
    print("regions with at least 1% of a workload:")
    for (w, key), v in sorted(hottest.items(), key=lambda x: (WORKLOADS.index(x[0][0]), -x[1])):
        part = 100 * v / max(1, next(r["rust"] for r in rows if r["workload"] == w))
        if part >= 1:
            r, p = found_out[key], proved[key]
            print(f"{w:17}{part:5.1f}  {'FAST PATH ONLY ' if r['guarded'] else ''}{p[3] + (' (old name)' if p[2] else ''):22}{p[4]:24}{r['function'][:70]} {r['kind'][:4]} {key.rsplit('#')[-1]}, {r['instructions']} instructions"
                  + (f", {r['inlined']} inlined calls" if r["inlined"] else "") + (f", {r['calls']} calls as one step" if r["calls"] else ""))
    print("not covered, mean:", ", ".join(f"{k} {v:.1f}" for k, v in declines.most_common(12)))
    print("hottest declined regions, % of the workload:")
    for (w, key), v in blockers.most_common(12):
        r = next(r for rs in of.values() for r in rs if r.id == key)
        print(f"{w:17}{100 * v:5.1f}  {r.name[-60:]} {key.rsplit('#')[-1]}: " + "; ".join(sorted({f"{u['reason']} {u['detail'][:70]}" for u in r.contract["unaccounted"]}))[:300])
    (OUT / "runtime.json").write_text(json.dumps(rows, indent=1))
    (OUT / "runtime_discovered.json").write_text(json.dumps(found_out, indent=1))
    changed = [c for c in crates if dirty(checkout(c)) != before[c]]
    print("checkouts changed:", changed or "none", "| dirty before:", [c for c in crates if before[c]] or "none")


def prove_one(job):
    """Runs in a worker: (key, what `discover_region` finds out about it)."""
    from pare_contract import hacks, proof_cache
    mode = hacks.mode_of()
    return job[0], proof_cache.answer(lambda: discover_region(json.loads(job[1]), json.loads(job[2]), mode=mode), "everything about", *job[1:], BUDGET, mode)


def main(argv):
    global BUDGET, EXTRACT, OUT, SCAN
    rounds, acyclic, every, everything, calls, names, cache = 3, 400, 1, "--tests" in argv, "--no-calls" not in argv, [], os.environ.get("PARE_CONTRACT_CACHE")
    BUDGET = 20 if argv and argv[0] in ("discover", "runtime") else BUDGET  # there it is per region and plug-in
    if "--plain" in argv:
        EXTRACT, OUT = CALLS, ROOT / "target/pare-census-plain"
    SCAN = True if "--use-scan" in argv else False if "--no-scan" in argv else None
    it = iter(a for a in argv[1:] if a not in ("--tests", "--again", "--no-calls", "--scalar-only", "--strict-smt", "--plain", "--use-scan", "--no-scan"))
    for a in it:
        if a == "--rounds":
            rounds = int(next(it))
        elif a == "--acyclic":
            acyclic = int(next(it))
        elif a == "--budget":  # seconds per region
            BUDGET = int(next(it))
        elif a == "--every":  # check one region in so many
            every = int(next(it))
        elif a == "--cache":  # keep proofs in this directory, and use those that are there
            cache = next(it)
        else:
            names.append(a)
    if not argv or argv[0] not in ("coverage", "check", "recognize", "discover", "audit", "names", "time", "runtime"):
        raise SystemExit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="proofs-", dir=OUT) as fresh:  # without --cache: for this run alone, empty at the start
        os.environ["PARE_CONTRACT_CACHE"] = cache or fresh
        run(argv, names, rounds, acyclic, every, everything, calls)


def run(argv, names, rounds, acyclic, every, everything, calls):
    plugin()
    if argv[0] == "coverage":
        coverage(names or CRATES, everything, acyclic, calls)
    elif argv[0] == "check":
        check_all(names or CRATES, every)
    elif argv[0] == "recognize":
        recognize_all(names or CRATES)
    elif argv[0] == "discover":
        discover_all(names or CRATES, every, "--scalar-only" in argv)
    elif argv[0] == "audit":
        (strict_all if "--strict-smt" in argv else audit_all)(names or CRATES, every)
    elif argv[0] == "names":
        names_all(names or CRATES)
    elif argv[0] == "runtime":
        runtime("--again" in argv, calls)
    else:
        timing(names or CRATES, rounds, calls)


if __name__ == "__main__":
    main(sys.argv[1:])
