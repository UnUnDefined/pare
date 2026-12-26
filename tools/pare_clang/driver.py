#!/usr/bin/env python3
"""One C or C++ file through all of Pare: file.c -> file.o.

    python3 -B tools/pare_clang/driver.py file.c [-o file.o] [--flags "-mavx2 -mbmi -mbmi2"] [--scans] [--laws] [--work folder]

  clang -O3, stopped in front of its first pass      the IR as the front end writes it. No -march=native, nothing is added
  opt -O3 + libevis.so (guard drafts and contracts)  what the loops do, and drafts of guards against overlapping buffers
  apart_guard.py                                     Bitwuzla and Z3 prove the drafts -> guard plan
  opt -O3 + guard plan + contracts + x86 survey      what the loops do now, with a proved guard in front of some
  pare_opt_x86/planner.py                            both solvers prove which loops a kernel may replace -> x86 plan
  opt -O3 + guard plan + x86 plan, then llc -O3      the object file

clang from llvm.org is linked statically and cannot load the plugin, so the second half of clang -O3 runs in the `opt` and `llc` of the
same LLVM. `plain()` does that without a plugin: the control that shows that this detour by itself changes nothing.
"""
import argparse
import collections
import ctypes
import functools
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
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from pare_clang import apart_guard  # noqa: E402
from pare_contract import census, schema  # noqa: E402
from pare_opt_x86 import kernels, planner, proofs  # noqa: E402

OUT = ROOT / "target/pare-clang"
MODES = {"CALLS": "1", "UNDEF": "1", "FLOAT": "1", "BLOCKS": "1", "ACYCLIC": "400", "FUNCTION": "1", "LOCS": "1"}  # as tools/pare_bench asks for them
FLAGS = ("-mavx2", "-mbmi", "-mbmi2", "-madx", "-mcrc32")  # what the kernels need. Everything that is compared with Pare gets the same
SHORT_RUNS = {"scan"}  # kernels that lose when they stop after a few bytes. Off unless asked for, as in bench_x86.blind


class Failed(RuntimeError):
    pass


def run(*command, **env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_CONTRACT_", "PARE_GUARD_", "PARE_X86_", "PARE_HINTS_"))}
    r = subprocess.run([str(x) for x in command], capture_output=True, text=True, env={**clean, **{k: str(v) for k, v in env.items()}}, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise Failed(f"{' '.join(map(str, command))[:400]}\nended with {r.returncode}\n{r.stderr[-3000:]}")
    return r


def script(*command):
    said = run("bash", *command).stdout.strip().splitlines()
    if not said:
        raise Failed(f"{' '.join(map(str, command))} did not say where its result is")
    return said[-1]


@functools.lru_cache(None)
def clang():
    return Path(script(ROOT / "tools/pare_clang/fetch_clang.sh"))


@functools.lru_cache(None)
def llvm():
    """The folder of opt and llc. fetch_headers.sh compares all of libLLVM with the one of the active rustc each time, and a plugin for rustc needs that. These two programs do not: they
    use the libLLVM beside them, which was checked when it was unpacked."""
    here = Path(os.environ.get("PARE_LLVM_CACHE") or Path.home() / ".cache/pare-llvm-23.1-headers") / "rust-dev/bin"
    if os.environ.get("EVIS_SINGLE_FRONTEND") != "0" and all((here / x).exists() for x in ("opt", "llc", "llvm-dis")):
        return here
    return Path(script(ROOT / "llvm-plugin/fetch_headers.sh")) / "bin"


@functools.lru_cache(None)
def plugin():
    return script(ROOT / "llvm-plugin/build_evis.sh")


def compiler(source):
    return clang() / "bin" / ("clang" if Path(source).suffix == ".c" else "clang++")


def relocation_model(flags=()):
    """Clang's relocation model on Linux x86-64: PIE/PIC by default, static only when explicitly disabled last."""
    model = "pic"
    for f in flags:
        if f in ("-fPIC", "-fpic", "-fPIE", "-fpie"):
            model = "pic"
        elif f in ("-fno-PIC", "-fno-pic", "-fno-PIE", "-fno-pie"):
            model = "static"
    return model


def opt_flags(flags=(), *, preserve_ll=True):
    """opt flags matching Clang's middle-end settings plus use-list order preservation for byte-identical untouched codegen.
    Set preserve_ll=False when writing bitcode (use -preserve-bc-uselistorder) or text IR whose moduleDigest must match
    plain `opt` without -preserve-ll-uselistorder (LLVM's AsmWriter includes uselistorder in Module::print when enabled)."""
    out = [f"-relocation-model={relocation_model(flags)}"]
    if preserve_ll:
        out.append("-preserve-ll-uselistorder")
    vec, slp, unroll = True, True, True
    for f in flags:
        if f == "-fvectorize":
            vec = True
        elif f == "-fno-vectorize":
            vec = False
        elif f == "-fslp-vectorize":
            slp = True
        elif f == "-fno-slp-vectorize":
            slp = False
        elif f == "-funroll-loops":
            unroll = True
        elif f == "-fno-unroll-loops":
            unroll = False
    if not vec:
        out.append("-vectorize-loops=false")
    if not slp:
        out.append("-vectorize-slp=false")
    if not unroll:
        out.append("-disable-loop-unrolling")
    return out


def llc_flags(flags=None, level="3", default_function_sections=True):
    """llc flags matching Clang's backend settings (keeping legacy -function-sections by default for pare_clang callers)."""
    reloc = relocation_model(flags or ())
    fn_sec, data_sec = default_function_sections, False
    for f in (flags or ()):
        if f == "-ffunction-sections":
            fn_sec = True
        elif f == "-fno-function-sections":
            fn_sec = False
        elif f == "-fdata-sections":
            data_sec = True
        elif f == "-fno-data-sections":
            data_sec = False
    out = [f"-O{level}", f"-relocation-model={reloc}"]
    if fn_sec:
        out.append("-function-sections")
    if data_sec:
        out.append("-data-sections")
    return out


def raw(source, out, flags=FLAGS, level="3"):
    """The IR of the front end for -O<level>, before any optimization. rustc writes "+64bit" into the features of every x86-64 function and
    the kernels ask for it. clang takes it for granted, so it is said here. Preserve use-list order and value names so round-tripping
    through text IR matches Clang's in-process pipeline (and keeps blockaddress labels named for LLParser)."""
    run(compiler(source), f"-O{level}", *flags, "-Xclang", "-target-feature", "-Xclang", "+64bit", "-Xclang", "-disable-llvm-passes",
        "-Xclang", "-emit-llvm-uselists", "-fno-discard-value-names", "-emit-llvm", "-S", source, "-o", out)
    return out


def opt(ir, out, *, load=False, passes="default<O3>", flags=(), **env):
    """Run the pipeline once. libevis.so orders the guard before contracts and lowering."""
    extra = [f"-load-pass-plugin={plugin()}"] if load else []
    bitcode = str(out).endswith(".bc")
    fmt = ["-preserve-bc-uselistorder"] if bitcode else ["-S"]
    return run(llvm() / "opt", *extra, f"-passes={passes}", *opt_flags(flags, preserve_ll=not bitcode), *fmt, ir, "-o", out, **env)


def llc(ir, out, flags=None, level="3", default_function_sections=True):
    run(llvm() / "llc", *llc_flags(flags, level, default_function_sections=default_function_sections),
        "-filetype=" + ("asm" if str(out).endswith(".s") else "obj"), ir, "-o", out)
    return out


def plain(source, work, flags=FLAGS, level="3"):
    """The control: the same detour without any plugin."""
    ir = raw(source, work / "raw.ll", flags, level=level)
    opt(ir, work / "plain.ll", passes=f"default<O{level}>", flags=flags)
    return llc(work / "plain.ll", work / "plain.o", flags=flags, level=level)


def folder(path):
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def contract_env(where):
    return {"PARE_CONTRACT_OUT": where, **{f"PARE_CONTRACT_{k}": v for k, v in MODES.items()}}


def compile_file(source, work, flags=FLAGS, scans=False, guard=True, every=False):
    """Everything above. Returns a report. `scans`: also the kernels that lose on short runs. `every`: guards for loops that LLVM guards itself."""
    work.mkdir(parents=True, exist_ok=True)
    began, times = time.monotonic(), {}

    def clock(name):
        nonlocal began
        now = time.monotonic()
        times[name], began = round(now - began, 2), now
    ir = raw(source, work / "raw.ll", flags)
    clock("clang")
    # A: drafts of guards, and the contracts of the loops as C has them
    first, drafts = folder(work / "contracts-a"), folder(work / "drafts")
    more = {"PARE_GUARD_ALL": "1"} if every else {}
    log = work / "guard.jsonl"
    log.unlink(missing_ok=True)
    opt(ir, work / "draft.ll", load=True, flags=flags, PARE_GUARD_DRAFT=drafts, PARE_GUARD_LOG=log, **more, **contract_env(first))
    said = {x["loop"]: x for x in lines(log) if "loop" in x}
    clock("opt with drafts")
    found = sorted(drafts.glob("*.json"))
    plan, proved, refused = work / "guard_plan.json", {}, {}
    use = {}
    if guard and found:
        if len(found) != 1:
            raise Failed(f"{len(found)} drafts for one file")
        proved, refused = apart_guard.make(found[0], first, plan)
        use = {"PARE_GUARD_PLAN": plan, **more}
    clock("guard proofs")
    # B: the same with the proved guards
    second, survey = folder(work / "contracts-b"), folder(work / "survey")
    log.unlink(missing_ok=True)
    opt(ir, work / "survey.ll", load=True, flags=flags, PARE_GUARD_LOG=log, PARE_X86_SURVEY=survey, **use, **contract_env(second))
    finished = [x["loop"] for x in lines(log) if x["action"] == "guarded"]
    if sorted(finished) != sorted(proved):
        raise Failed(f"proved {sorted(proved)}, but the plugin guarded {sorted(finished)}: {lines(log)[:3]}")
    clock("opt with guards")
    proofs.JOBS = 1
    entries, evidence, no = planner.make(second, survey, workers=1)
    kept = [e for e in entries if scans or e["kind"] not in SHORT_RUNS]
    kernels.write_plan(work / "x86_plan.json", kept)
    (work / "x86_plan.proofs.json").write_text(json.dumps(evidence, indent=1))
    clock("kernel proofs")
    # C: both plans, no contracts
    done = work / "x86.jsonl"
    done.unlink(missing_ok=True)
    opt(ir, work / "pare.ll", load=True, flags=flags, PARE_X86_PLAN=work / "x86_plan.json", PARE_X86_LOG=done, **use)
    llc(work / "pare.ll", work / "pare.o", flags=flags)
    clock("opt and llc")
    report = {"source": str(source), "flags": list(flags), "object": str(work / "pare.o"), "guards": proved, "guards_refused": refused,
              "guards_not_drafted": {k: x["why"] for k, x in said.items() if x["action"] == "skipped"},
              "kernels": [{k: e.get(k) for k in ("function", "kind", "class")} for e in entries], "kernels_left_out": [e["function"] for e in entries if e not in kept],
              "kernels_refused": dict(no), "lowered": [{k: x.get(k) for k in ("function", "kind", "action", "why")} for x in lines(done)],
              "vectorized": {"before": vectorized(first), "after": vectorized(second)}, "seconds": times}
    (work / "report.json").write_text(json.dumps(report, indent=1))
    return report


def vectorized(contracts):
    """function -> did LLVM leave vector instructions in it, from the records that the contract plugin writes after the last pass"""
    out = {}
    for f in Path(contracts).glob("*.jsonl"):
        for x in lines(f):
            if x["schema"] == schema.POST_OPT:
                out[x["function"]] = bool(x["is_vectorized"])
    return out


# -- layer 1 --------------------------------------------------------------------------------------------------------------

def _one(job):
    row = census.discover_region(*job[1:])
    return job[0], row, census.verdict(row)


def laws(contracts, budget=20, kinds=("loop",)):
    """What layer 1 says about every region: [{function, kind, complete, how much is known, the law}]. Each law is proved, by the same code as for Rust."""
    regions = [c for c in schema.load(contracts, check=False).contracts if c["kind"] in kinds]
    all_ = {(c["metadata"]["module"], c["metadata"]["region_id"]): c for c in schema.load(contracts, check=False).contracts}
    out, jobs = [], []
    for c in regions:
        module, near, todo = c["metadata"]["module"], {}, [c]
        while todo:
            for e in todo.pop().get("effects", ()):
                name = e.get("child" if e["kind"] == "loop_call" else "callee") if e["kind"] in schema.CALLS else None
                if name and name not in near and (module, name) in all_:
                    near[name] = all_[module, name]
                    todo.append(near[name])
        m = c["metadata"]
        row = {"function": m.get("demangled") or m["function"], "symbol": m["function"], "header": m.get("header_block"), "kind": c["kind"], "complete": schema.full(c),
               "missing": sorted({u["reason"] for u in c["unaccounted"]}), "trip": c.get("trip", {}).get("trip_kind"), "transition_only": bool(c.get("transition_only")),
               "sound": False, "known": "none", "law": ""}
        out.append(row)
        if row["complete"] or schema.guarded(c):
            jobs.append((len(out) - 1, c, near))
    census.BUDGET = budget
    for i, row, (much, law) in census.in_processes(_one, jobs, 1):
        out[i].update(sound=row["sound"], known=much if row["sound"] else "not proved", law=law, over=row["over"], errors=row["errors"])
    return out


EXPLAINED = set(census.EXPLAINED)


def place(source):
    """The name of the work folder of a file. `a-b.c` and `a_b.c`, or two long paths with the same end, are not the same file."""
    path = str(source.resolve())
    return f"{re.sub(r'[^A-Za-z0-9_]', '_', path)[-70:]}_{hashlib.sha256(path.encode()).hexdigest()[:8]}"


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("source", type=Path), a.add_argument("-o", dest="out", type=Path), a.add_argument("--work", type=Path)
    a.add_argument("--flags", default=" ".join(FLAGS)), a.add_argument("--scans", action="store_true"), a.add_argument("--laws", action="store_true")
    a.add_argument("--no-guard", action="store_true"), a.add_argument("--guard-all", action="store_true")
    a = a.parse_args(argv)
    if not a.source.is_file():
        raise SystemExit(f"no such file: {a.source}")
    work = a.work or OUT / "files" / place(a.source)
    r = compile_file(a.source, work, a.flags.split(), a.scans, not a.no_guard, a.guard_all)
    for k, x in r["guards"].items():
        fast = "vectorized" if r["vectorized"]["after"].get(k.replace("#", ".pare.fast.")) else "scalar"
        print(f"guard    {k}: proved, fast copy {fast}, noalias {x['noalias']}, {x['cells']} values read once, both solvers proved {x['goals']} goals and {x['steps']} rewriting steps, {x['cpu_seconds']} s")
    for name, where in (("refused", "guards_refused"), ("skipped", "guards_not_drafted")):
        for k, why in r[where].items():
            print(f"{name}  {k}: {why}")
    for x in r["lowered"]:
        print(f"kernel   {x['function']}: {x['kind']} {x['action']}{' ' + x['why'] if x['why'] else ''}")
    before, after = r["vectorized"]["before"], r["vectorized"]["after"]
    print("vectorized by LLVM:", ", ".join(f"{f} {'yes' if before.get(f) else 'no'} -> {'yes' if v else 'no'}" for f, v in after.items() if ".pare." not in f and v != before.get(f)) or "as before")
    if a.laws:
        for x in laws(work / "contracts-a"):
            if ".pare." not in x["symbol"]:
                print(f"law      {x['function']}: {'complete' if x['complete'] else 'incomplete ' + ' '.join(x['missing'])}, {x['known']} {x['law']}")
    print("seconds:", r["seconds"])
    if a.out:
        shutil.copy(r["object"], a.out)
    print(a.out or r["object"])


if __name__ == "__main__":
    main(sys.argv[1:])
