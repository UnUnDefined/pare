#!/usr/bin/env python3
"""Tests of reductions in Engine A: `evis_vec_reduce.cpp`, `reduce_isa.py`, `reduce_proofs.py`, `reduce_planner.py`.

    /home/micah/work/pare-ood/pare_slot.py --slots 1 -- python3 -B tools/test_evis_vec_reduce.py [Class ...]
"""
import ctypes
import functools
import json
import math
import mmap
import os
import random
import re
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

BASE = ROOT / "target/wf-t1-test"
PLUGIN = ROOT / "llvm-plugin"
os.environ["EVIS_PLUGIN"] = str(BASE / "libevis.so")  # `kernels.survey` asks it which sources a survey is from

import z3 as z  # noqa: E402
from evis_opt import arbiter, plan_schema  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86_ext import kernels, machine, planner, reduce_isa, reduce_planner, reduce_proofs, turns  # noqa: E402
from pare_x86_core import elf, solver  # noqa: E402

SYSROOT = subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True).stdout.strip()
once = functools.lru_cache(None)

# What evis_vec.cpp and evis_plugin.cpp will do once this is wired in. Here it goes into a copy of evis_vec.cpp that git ignores.
WIRING = r"""
} // namespace evis::vec
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
namespace evis::vec {
namespace detail {
struct PreparedReduce;
void surveyReduce(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir);
std::shared_ptr<PreparedReduce> prepareReduce(LoopSite &S, const LoweringEntry &E);
bool lowerReduce(LoopSite &S, const LoweringEntry &E, const PreparedReduce *Known);
} // namespace detail

static bool reductions(Module &M, ModuleAnalysisManager &MAM) {
  auto &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
  const FunctionFingerprint FP(M);
  const EvisConfig &C = EvisConfig::get();
  if (!C.Survey.empty())
    detail::surveyReduce(M, FAM, FP, HookOptimizerEarly, C.Survey);
  const EvisPlan &P = PlanLoader::get();
  struct Job {
    const LoweringEntry *E;
    BasicBlock *Header;
    std::shared_ptr<detail::PreparedReduce> Known;
  };
  for (Function &F : M) {
    std::vector<Job> Jobs;
    auto Loops = [&](BasicBlock *H, function_ref<void(LoopSite &)> Do) {
      auto &LI = FAM.getResult<LoopAnalysis>(F);
      Loop *L = LI.getLoopFor(H);
      if (!L || L->getHeader() != H)
        return;
      LoopSite S(F, *L, FAM.getResult<DominatorTreeAnalysis>(F), LI, TargetFeatures::of(F), &FAM.getResult<AAManager>(F));
      Do(S);
    };
    for (const LoweringEntry *E : P.lowering(F.getName(), HookOptimizerEarly)) {
      if (!E->has("reductions"))
        continue;
      if (!E->Rejected.empty() || E->IrSha256 != FP.own(F)) {
        JsonLog::entry(M, Engine_Vec, *E, "skipped", E->Rejected.empty() ? "the function is another one" : E->Rejected);
        continue;
      }
      if (E->Header < 0 || E->Header >= int64_t(F.size()))
        continue;
      BasicBlock *H = &*std::next(F.begin(), E->Header);
      Loops(H, [&](LoopSite &S) {
        if (auto K = detail::prepareReduce(S, *E))
          Jobs.push_back({E, H, K});
        else
          JsonLog::entry(M, Engine_Vec, *E, "skipped", S.Why);
      });
    }
    for (Job &J : Jobs)
      Loops(J.Header, [&](LoopSite &S) {
        const bool Ok = detail::lowerReduce(S, *J.E, J.Known.get());
        JsonLog::entry(M, Engine_Vec, *J.E, Ok ? "lowered" : "skipped", S.Why);
        if (Ok)
          FAM.invalidate(F, PreservedAnalyses::none());
      });
  }
  return !C.Survey.empty() || !C.Plan.empty();
}
"""


def run(cmd, env=None, ok=True, **kw):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_")) and k != "RUSTFLAGS"}
    r = subprocess.run([str(x) for x in cmd], env={**clean, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600, **kw)
    if ok and r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:400]}\n{r.stderr[-3000:]}")
    return r


def llvm(name, *args, env=None, ok=True):
    return run([kernels.LLVM / name, *args], {"LD_LIBRARY_PATH": f"{SYSROOT}/lib", **(env or {})}, ok)


@once
def evis():
    """libevis.so with every file of this checkout, and `WIRING` in its copy of evis_vec.cpp"""
    here = BASE / "tree/llvm-plugin"
    files = {str(f.relative_to(PLUGIN)): f.read_bytes() for d in ("evis", "src", "include") for f in (PLUGIN / d).iterdir() if f.is_file()}
    files |= {f: (PLUGIN / f).read_bytes() for f in ("build_evis.sh", "fetch_headers.sh")}
    text, at = files["evis/evis_vec.cpp"].decode(), "PreservedAnalyses EvisVecKernelsPass::run(Module &M, ModuleAnalysisManager &"
    head, tail = text.split(at)
    tail = tail[tail.index("{") + 1:]
    files["evis/evis_vec.cpp"] = f"{head}{WIRING}\n{at}MAM) {{\n  if (reductions(M, MAM))\n    return PreservedAnalyses::none();{tail}".encode()
    for f, b in files.items():
        if not (here / f).exists() or (here / f).read_bytes() != b:
            (here / f).parent.mkdir(parents=True, exist_ok=True)
            (here / f).write_bytes(b)
            (here / f).chmod(0o755 if f.endswith(".sh") else 0o644)
    for d in ("evis", "src"):
        for f in (here / d).iterdir():
            if f"{d}/{f.name}" not in files:
                f.unlink()
    r = run(["bash", here / "build_evis.sh", BASE], {"EVIS_BUILD_JOBS": os.environ.get("EVIS_WORKERS", "1"), "RUSTUP_TOOLCHAIN": os.environ.get("RUSTUP_TOOLCHAIN", "")}, ok=False)
    if r.returncode:
        raise AssertionError(r.stderr[-4000:])
    if "warning" in r.stderr:
        raise AssertionError(r.stderr[-4000:])
    return Path(r.stdout.split()[-1])


# -- loops --------------------------------------------------------------------------------------------------------------------

HEAD = 'target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"\ntarget triple = "x86_64-unknown-linux-gnu"\n'
FEATURES = 'attributes #0 = { nounwind "target-cpu"="x86-64-v3" }\n'
OPS, WIDTHS = ("add", "xor", "or", "and", "umin", "umax", "smin", "smax"), (8, 16, 32, 64)


def apply(op, w, x, y):
    """`op x, y` in LLVM's words"""
    return f"call i{w} @llvm.{op}.i{w}(i{w} {x}, i{w} {y})" if op[1:] in ("min", "max") else f"{op} i{w} {x}, {y}"


def loop(name, w, body, more="", result="%now", arguments="", attributes="noundef"):
    """A loop over n numbers of w bits at %p. `body` makes %now of %acc and %x, in turn %i."""
    return f"""define i{w} @{name}(ptr {attributes} %p, i64 noundef %n, i{w} noundef %init{arguments}) #0 {{
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %end
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi i{w} [ %init, %entry ], [ %now, %loop ]{more}
  %at = getelementptr inbounds i{w}, ptr %p, i64 %i
  %x = load i{w}, ptr %at, align 1
{body}
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %end
end:
  %r = phi i{w} [ %init, %entry ], [ {result}, %loop ]
  ret i{w} %r
}}
"""


def plain(op, w):
    pair = ("%acc", "%x") if w in (8, 32) else ("%x", "%acc")
    return loop(f"plain_{op}_{w}", w, f"  %now = {apply(op, w, *pair)}")


def chosen(op, w):
    """Only numbers that are not divisible by four count. The way that leaves the carried value alone is the second one, or the first."""
    test = f"  %low = and i{w} %x, 3\n  %odd = icmp {'ne' if w in (8, 32) else 'eq'} i{w} %low, 0\n  %new = {apply(op, w, '%acc', '%x')}\n"
    pair = ("%new", "%acc") if w in (8, 32) else ("%acc", "%new")
    return loop(f"chosen_{op}_{w}", w, f"{test}  %now = select i1 %odd, i{w} {pair[0]}, i{w} {pair[1]}")


def mixed(op, w):
    """Writes to another array in the same turn"""
    body = f"  %y = xor i{w} %x, 90\n  %to = getelementptr inbounds i{w}, ptr %q, i64 %i\n  store i{w} %y, ptr %to, align 1\n  %now = {apply(op, w, '%acc', '%x')}"
    return loop(f"mixed_{op}_{w}", w, body, arguments=", ptr noundef %q")


def module(*functions):
    text = "\n".join(functions)
    called = sorted(set(re.findall(r"@llvm\.([us](?:min|max))\.i(\d+)", text)))
    return HEAD + text + "".join(f"declare i{w} @llvm.{op}.i{w}(i{w}, i{w})\n" for op, w in called) + FEATURES


# Other shapes, all of them f(p, n, init, q, m): p and q are arrays, m is one more number. What they find they return, or write to q in the end.

def shape(name, w, phis, body, after, latch="  %more = icmp ult i64 %next, %n\n  br i1 %more, label %loop, label %end", blocks="", back="loop"):
    """`phis`: (name, type, begin, next); the blocks between the header and `back` belong to `body`"""
    lines = "".join(f"  %{n} = phi {t} [ {a}, %entry ], [ {b}, %{back} ]\n" for n, t, a, b in phis)
    return f"""define i{w} @{name}(ptr noalias noundef %p, i64 noundef %n, i{w} noundef %init, ptr noalias noundef %q, i64 noundef %m) #0 {{
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %none
none:
  ret i{w} %init
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %{back} ]
{lines}{body}
  %next = add nuw i64 %i, 1
{latch}
{blocks}end:
{after}
}}
"""


def element(w, name="x", array="%p", at="%i"):
    return f"  %a{name} = getelementptr inbounds i{w}, ptr {array}, i64 {at}\n  %{name} = load i{w}, ptr %a{name}, align 1\n"


def shapes():
    acc = lambda w, now="%now": [("acc", f"i{w}", "%init", now)]  # noqa: E731
    four = [("add", "add"), ("xor", "xor"), ("max", "umax"), ("min", "smin")]
    return {
        "four": shape("four", 32, [(k, "i32", "%init", f"%new{k}") for k, _ in four], element(32) + "\n".join(f"  %new{k} = {apply(op, 32, '%' + k, '%x')}" for k, op in four),
                      "\n".join(f"  %t{j} = getelementptr i32, ptr %q, i64 {j}\n  store i32 %new{k}, ptr %t{j}, align 1" for j, (k, _) in enumerate(four)) + "\n  ret i32 %newadd"),
        "dot": shape("dot", 32, acc(32), element(16) + element(16, "y", "%q") + "  %u = sext i16 %x to i32\n  %v = sext i16 %y to i32\n  %uv = mul nsw i32 %u, %v\n  %now = add nsw i32 %uv, %acc", "  ret i32 %now"),
        "wide32": shape("wide32", 32, acc(32), element(8) + "  %u = zext i8 %x to i32\n  %now = add i32 %acc, %u", "  ret i32 %now"),
        "wide64": shape("wide64", 64, acc(64), element(8) + "  %u = zext i8 %x to i64\n  %now = add nuw nsw i64 %acc, %u", "  ret i64 %now"),
        "checked": shape("checked", 32, acc(32), "  %in = icmp ult i64 %i, %m\n  br i1 %in, label %fine, label %bad\nfine:\n" + element(32) + "  %now = xor i32 %acc, %x", "  ret i32 %now",
                         blocks="bad:\n  ret i32 -77\n", back="fine"),
        "reverse": shape("reverse", 32, acc(32), "  %j = xor i64 %i, -1\n  %k = add i64 %n, %j\n" + element(32, at="%k") + "  %now = call i32 @llvm.umax.i32(i32 %acc, i32 %x)", "  ret i32 %now"),
        "count32": shape("count32", 16, [("acc", "i16", "%init", "%now"), ("c", "i32", "0", "%d")], "  %j = zext i32 %c to i64\n" + element(16, at="%j") + "  %d = add nuw i32 %c, 1\n  %now = and i16 %acc, %x", "  ret i16 %now",
                         latch="  %n32 = trunc i64 %n to i32\n  %more = icmp ult i32 %d, %n32\n  br i1 %more, label %loop, label %end"),
        "branch": shape("branch", 32, acc(32), element(32) + "  %neg = icmp slt i32 %x, 0\n  br i1 %neg, label %back, label %use\nuse:\n  %sum = add i32 %acc, %x\n  br label %back\nback:\n  %now = phi i32 [ %acc, %loop ], [ %sum, %use ]", "  ret i32 %now", back="back"),
        "two": shape("two", 32, acc(32), element(32) + "  %neg = icmp slt i32 %x, 0\n  %less = sub i32 0, %x\n  %y = select i1 %neg, i32 %less, i32 %x\n  %now = add i32 %acc, %y", "  ret i32 %now"),
        "minus": shape("minus", 64, acc(64), element(64) + "  %now = sub i64 %acc, %x", "  ret i64 %now"),
        "before": shape("before", 32, acc(32), element(32) + "  %now = xor i32 %acc, %x", "  ret i32 %acc"),
        "both": shape("both", 8, [("lo", "i8", "%init", "%newlo"), ("hi", "i8", "%init", "%newhi")],
                      element(8) + "  %newlo = call i8 @llvm.umin.i8(i8 %lo, i8 %x)\n  %newhi = call i8 @llvm.umax.i8(i8 %hi, i8 %x)\n  %y = add i8 %x, 32\n  %to = getelementptr inbounds i8, ptr %q, i64 %i\n  store i8 %y, ptr %to, align 1",
                      "  %r = sub i8 %newhi, %newlo\n  ret i8 %r"),
        "mixedwidth": shape("mixedwidth", 32, [("acc", "i32", "%init", "%now"), ("any", "i8", "0", "%newany")],
                            element(8) + "  %u = zext i8 %x to i32\n  %now = add i32 %acc, %u\n  %newany = or i8 %any, %x", "  store i8 %newany, ptr %q, align 1\n  ret i32 %now"),
        "rows": """define i32 @rows(ptr noalias noundef %p, i64 noundef %n, i32 noundef %init, ptr noalias noundef %q, i64 noundef %m) #0 {
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %row, label %none
none:
  ret i32 %init
row:
  %r = phi i64 [ 0, %entry ], [ %nextr, %done ]
  %all = phi i32 [ %init, %entry ], [ %mix, %done ]
  br label %loop
loop:
  %i = phi i64 [ 0, %row ], [ %next, %loop ]
  %acc = phi i32 [ 7, %row ], [ %now, %loop ]
""" + element(32) + """  %y = mul i32 %x, 5
  %now = add i32 %acc, %y
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  %turned = mul i32 %all, 31
  %mix = xor i32 %turned, %now
  %nextr = add nuw i64 %r, 1
  %again = icmp ult i64 %nextr, 3
  br i1 %again, label %row, label %end
end:
  ret i32 %mix
}
""",
        "whileloop": """define i64 @whileloop(ptr noalias noundef %p, i64 noundef %n, i64 noundef %init, ptr noalias noundef %q, i64 noundef %m) #0 {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %acc = phi i64 [ %init, %entry ], [ %now, %body ]
  %more = icmp ult i64 %i, %n
  br i1 %more, label %body, label %end
body:
""" + element(64) + """  %now = xor i64 %acc, %x
  %next = add nuw i64 %i, 1
  br label %loop
end:
  ret i64 %acc
}
"""}


def refused():
    """{name: (loop, what the survey has to say)}"""
    acc = lambda w, now="%now": [("acc", f"i{w}", "%init", now)]  # noqa: E731
    five = [(f"r{j}", "i32", "%init", f"%new{j}") for j in range(5)]
    fadd = shape("sumf", 32, [("acc", "float", "0.0", "%now")], "  %af = getelementptr inbounds float, ptr %p, i64 %i\n  %f = load float, ptr %af, align 1\n  %now = fadd FLAGS float %acc, %f", "  %r = bitcast float %now to i32\n  ret i32 %r")
    return {
        "from": (shape("from", 32, acc(32), element(32) + "  %now = sub i32 %x, %acc", "  ret i32 %now"), "neither a counter nor a reduction"),
        "udiv": (shape("udiv", 32, acc(32), element(32) + "  %d = or i32 %x, 1\n  %now = udiv i32 %acc, %d", "  ret i32 %now"), ""),
        "times": (shape("times", 32, acc(32), element(32) + "  %now = mul i32 %acc, %x", "  ret i32 %now"), "neither a counter nor a reduction"),
        "sumf": (fadd.replace("FLAGS ", ""), "FAddReassoc is refused"),
        "sumfast": (fadd.replace("FLAGS", "reassoc nsz").replace("@sumf(", "@sumfast("), "FAddReassoc is refused"),
        "stop": (shape("stop", 32, acc(32), element(32) + "  %zero = icmp eq i32 %x, 0\n  br i1 %zero, label %end, label %go\ngo:\n  %now = add i32 %acc, %x", "  %r = phi i32 [ %acc, %loop ], [ %now, %go ]\n  ret i32 %r", back="go"),
                 "data can end the loop"),
        "limit": (shape("limit", 32, acc(32), element(32) + "  %now = add i32 %acc, %x\n  %big = icmp ugt i32 %now, 1000\n  br i1 %big, label %end, label %go\ngo:", "  ret i32 %now", back="go"), ""),
        "leak": (shape("leak", 32, acc(32), element(32) + "  %to = getelementptr inbounds i32, ptr %q, i64 %i\n  store i32 %acc, ptr %to, align 1\n  %now = add i32 %acc, %x", "  ret i32 %now"), "a store sees a reduction"),
        "prefix": (shape("prefix", 32, acc(32), element(32) + "  %now = add i32 %acc, %x\n  %to = getelementptr inbounds i32, ptr %q, i64 %i\n  store i32 %now, ptr %to, align 1", "  ret i32 %now"), "a store sees a reduction"),
        "address": (shape("address", 64, acc(64), element(64, at="%acc") + "  %now = add i64 %acc, %x", "  ret i64 %now"), ""),
        "feeds": (shape("feeds", 32, [("acc", "i32", "%init", "%now"), ("sum", "i32", "0", "%newsum")], element(32) + "  %now = add i32 %acc, %x\n  %newsum = add i32 %sum, %now", "  ret i32 %newsum"), "another carried value"),
        "twice": (shape("twice", 32, acc(32), element(32) + "  %y = xor i32 %x, %acc\n  %now = add i32 %acc, %y", "  ret i32 %now"), ""),
        "chosenby": (shape("chosenby", 32, acc(32), element(32) + "  %c = icmp ult i32 %acc, 100\n  %y = add i32 %acc, %x\n  %now = select i1 %c, i32 %y, i32 %acc", "  ret i32 %now"), ""),
        "five": (shape("five", 32, five, element(32) + "\n".join(f"  %y{j} = xor i32 %x, {j + 1}\n  %new{j} = add i32 %r{j}, %y{j}" for j in range(5)), "  %a = xor i32 %new0, %new1\n  %b = xor i32 %new2, %new3\n  %c = xor i32 %a, %b\n  %d = xor i32 %c, %new4\n  ret i32 %d"),
                 "more reductions than"),
        "odd": (shape("odd", 64, [("acc", "i24", "0", "%now")], element(8) + "  %u = zext i8 %x to i24\n  %now = add i24 %acc, %u", "  %r = zext i24 %now to i64\n  ret i64 %r"), ""),
    }


# -- what `opt` does -----------------------------------------------------------------------------------------------------------

WORK = BASE / f"work-{os.getpid()}"


def fresh(name):
    d = WORK / name
    d.mkdir(parents=True)
    return d


def look(name, text):
    """(folder of the contracts, folder of the survey) of a module"""
    d = fresh(name)
    (d / "in.ll").write_text(text)
    for passes, env in (("evis-contract", {"EVIS_CONTRACT_OUT": d / "contracts", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks"}),
                        ("evis-vec-kernels", {"EVIS_SURVEY": d / "survey"})):
        next(iter(env.values())).mkdir()
        llvm("opt", f"-load-pass-plugin={evis()}", f"-passes={passes}", "-disable-output", d / "in.ll", env=env)
    return d / "contracts", d / "survey/reduce"


def planned(name, text, force="any", workers=None, only=None):
    """(candidates, rows, folder) of a module: contracts, survey, all proofs"""
    contracts, survey = look(name, text)
    found, _, rows = reduce_planner.make(contracts, survey.parent, workers, only, force)
    return found, rows, contracts.parent


def lowered(folder, candidates, change=None):
    """(the module after Engine A has done what the plan says, what it said about each entry)"""
    entries = json.loads(json.dumps(reduce_planner.entries(candidates)))  # copies: `change` may spoil them
    for e in entries:
        if change:
            change(e)
    n = len(list(folder.glob("plan*.json")))
    plan, log, out = (folder / f"{x}{n}" for x in ("plan", "log", "out"))
    plan, out = plan.with_suffix(".json"), out.with_suffix(".ll")
    plan_schema.write_plan(plan, plan_schema.build_plan({"stage2_lowering": entries}, kernels.evis_digest(), "0" * 64))
    llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-vec-kernels,verify", "-S", folder / "in.ll", "-o", out, env={"EVIS_PLAN": plan, "EVIS_LOG": log})
    return out.read_text(), [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def library(folder, name, text, passes):
    """The functions of a module as code that this processor runs"""
    (folder / f"{name}.ll").write_text(text)
    llvm("opt", f"-passes={passes}", folder / f"{name}.ll", "-o", folder / f"{name}.bc")
    llvm("llc", "-O3", "-relocation-model=pic", "-filetype=obj", folder / f"{name}.bc", "-o", folder / f"{name}.o")
    run(["cc", "-shared", "-nostdlib", folder / f"{name}.o", "-o", folder / f"{name}.so"])
    return ctypes.CDLL(str(folder / f"{name}.so"))


def both(folder, text, now):
    """(the loops as they were, one number after the other; the loops with what Engine A made of them, compiled as a program is)"""
    return library(folder, "scalar", text, "verify"), library(folder, "fast", now, "default<O3>")


def counted(text):
    """The same module, but every fast loop adds one to @blocks for each of its blocks"""
    out, inside, n = [], False, 0
    for line in text.splitlines():
        if inside and " = phi " not in line:
            out += [f"  %blocks{n} = load i64, ptr @blocks", f"  %more.blocks{n} = add i64 %blocks{n}, 1", f"  store i64 %more.blocks{n}, ptr @blocks"]
            inside, n = False, n + 1
        out.append(line)
        inside |= line.startswith("evis.fast")
    return "\n".join(out) + "\n@blocks = global i64 0\n"


# -- running loops ---------------------------------------------------------------------------------------------------------------

LENGTHS = (0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 257)
PAGE = mmap.PAGESIZE


class Arena:
    """Memory with a page behind it that nobody may touch: an access past the end stops the test"""

    def __init__(self, pages=3):
        self.map = mmap.mmap(-1, (pages + 1) * PAGE)
        self.at, self.size = ctypes.addressof(ctypes.c_char.from_buffer(self.map)), pages * PAGE
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        if libc.mprotect(self.at + self.size, PAGE, 0):
            raise OSError(ctypes.get_errno(), "mprotect")

    def put(self, data):
        """The address of this data, which ends where the memory ends. Everything in front is 0xA5."""
        ctypes.memset(self.at, 0xA5, self.size)
        ctypes.memmove(self.at + self.size - len(data), data, len(data))
        return self.at + self.size - len(data)

    def all(self):
        return ctypes.string_at(self.at, self.size)


def extremes(w):
    return [0, 1 << w - 1, (1 << w - 1) - 1, (1 << w) - 1]


def arrays(w, n, rng):
    """All of one extreme value, a mixture of them, a single other number in the last place, anything"""
    some = extremes(w)
    yield from ([x] * n for x in some)
    yield [rng.choice(some) for _ in range(n)]
    yield [rng.getrandbits(w) for _ in range(n)]
    x, y = rng.sample(some, 2)
    yield [x] * (n - 1) + [y] * (n > 0)


def in_python(op, w, init, xs):
    top, sign = (1 << w) - 1, lambda x: x - (x >> w - 1 << w)
    step = {"add": lambda a, x: a + x & top, "xor": lambda a, x: a ^ x, "or": lambda a, x: a | x, "and": lambda a, x: a & x, "umin": min, "umax": max,
            "smin": lambda a, x: min(a, x, key=sign), "smax": lambda a, x: max(a, x, key=sign)}[op]
    return functools.reduce(step, xs, init)


def packed(xs, w):
    return b"".join(x.to_bytes(w // 8, "little") for x in xs)


def function(lib, name, w, arguments):
    f = getattr(lib, name)
    f.restype, f.argtypes = getattr(ctypes, f"c_uint{w}"), arguments
    return f


def answers(queries):
    """What Bitwuzla and Z3 say to the question that a proof fails with"""
    r = solver.conclude("spoiled", lambda: list(queries), {}, budget_ms=30000)
    return r.bitwuzla_status, r.z3_status


PROVED, SPOILED = ("unsat", "unsat"), ("sat", "sat")


class Rules(unittest.TestCase):
    """reduce_isa.py"""

    def test_every_rule_says_the_same_as_the_one_in_use(self):
        self.assertEqual({k for k, ok in reduce_isa.agree().items() if not ok}, set())
        self.assertLessEqual(ASKED, {machine.X.MNEMONIC[m] for m in reduce_isa.RULES})

    def test_a_wrong_rule_is_refused(self):
        bad, table = reduce_isa.wrong()
        self.assertEqual(len(bad), 6)
        self.assertEqual({k for k, ok in reduce_isa.agree(table, bad).items() if ok}, set())

    def test_the_processor_agrees(self):
        r = reduce_isa.against_cpu()
        self.assertEqual(r["mismatches"], [])
        self.assertGreater(r["instructions"], 400)

    def test_x86_model_agrees(self):
        said, wrong_claim_refused = reduce_isa.against_model()
        self.assertEqual({k: v for k, v in said.items() if v}, {})
        self.assertTrue(all(wrong_claim_refused.values()))
        self.assertLessEqual({x.lower() for x in ASKED}, {w for k in said for w in k.replace(";", " ").split()})

    def test_an_instruction_outside_of_the_table_ends_the_proof(self):
        code, _ = elf.assemble("f", "vmovdqu xmm0, xmmword ptr [rdi]\nvpmaddwd xmm0, xmm0, xmm0\nvmovd dword ptr [rdx], xmm0\nret")
        self.assertEqual(reduce_isa.unknown(code, reduce_isa.FOLDS), ["VPMADDWD"])
        r = reduce_proofs.fold([["add", 32]], 4, "f", code)
        self.assertFalse(r["proved"])
        self.assertIn("nothing was verified", r["why"])


ASKED = set("VEXTRACTI128 VPSRLDQ VPSHUFD VPEXTRB VPEXTRW VPEXTRD VPEXTRQ VMOVD VMOVQ VPMINUB VPMINUW VPMINUD VPMINSB VPMINSW VPMINSD VPMAXUB VPMAXUW VPMAXUD VPMAXSB VPMAXSW VPMAXSD "
            "VPCMPGTQ VPBLENDVB VPADDB VPADDW VPADDD VPADDQ VPHMINPOSUW".split())


class Laws(unittest.TestCase):
    """R1 and the induction over blocks"""

    def test_all_operations_at_all_widths(self):
        for op in OPS:
            for w in WIDTHS:
                run, one = reduce_proofs.known(op, w), reduce_proofs.identity(op, w)
                with self.subTest(op=op, w=w):
                    self.assertEqual(answers(reduce_proofs.law_queries(run, w, one)), PROVED)
                    self.assertEqual(answers(reduce_proofs.induction_queries(run, w, one)), PROVED)

    def test_other_operations_break_them(self):
        for name, run in {"sub": lambda x, y: x - y, "udiv": z.UDiv}.items():
            for w in WIDTHS[:3] if name == "udiv" else WIDTHS:
                with self.subTest(op=name, w=w):
                    laws = dict(reduce_proofs.law_queries(run, w, 0 if name == "sub" else 1))
                    self.assertEqual(answers([("a", laws["associative"])]), SPOILED)
                    self.assertEqual(answers([("c", laws["commutative"])]), SPOILED)
                    self.assertEqual(answers(reduce_proofs.induction_queries(run, w, 0 if name == "sub" else 1)), SPOILED)

    def test_floating_point_is_no_reduction(self):
        for op in ("fadd_reassoc", "fadd", "sub", "udiv", "mul", "none"):
            with self.subTest(op=op), self.assertRaises(solver.Reject):
                reduce_proofs.laws(op, 32)
        three = [z.FP(x, z.Float32()) for x in "abc"]
        add = lambda x, y: z.fpAdd(z.RNE(), x, y)  # noqa: E731
        a, b, c = three
        self.assertEqual(z.Solver().check(z.Not(z.Or(*map(z.fpIsNaN, three), *map(z.fpIsInf, three))), z.Not(z.fpEQ(add(add(a, b), c), add(a, add(b, c)))),
                                          a == z.FPVal(1e8, z.Float32()), b == z.FPVal(-1e8, z.Float32()), c == z.FPVal(1.0, z.Float32())), z.sat)

    def test_wrong_identities(self):
        for op in ("and", "smin", "smax", "umin"):
            for w in WIDTHS:
                with self.subTest(op=op, w=w):
                    self.assertEqual(answers([("i", dict(reduce_proofs.law_queries(reduce_proofs.known(op, w), w, 0))["identity"])]), SPOILED)
                    self.assertEqual(answers(reduce_proofs.induction_queries(reduce_proofs.known(op, w), w, 0)), SPOILED)


class Everything(unittest.TestCase):
    """8 operations x 4 widths x 3 loops: found, proved from the contract to the machine code, lowered, run. One half of the operations here, the other in `EverythingElse`."""
    ops = OPS[::2]

    def test_proved_and_run(self):
        text = module(*[f(op, w) for f in (plain, chosen, mixed) for op in self.ops for w in WIDTHS])
        found, rows, folder = planned(f"every-{self.ops[0]}", text)
        self.assertEqual([(r["function"], r["why"]) for r in rows if r["why"]], [])
        self.assertEqual(len(found), 3 * 4 * len(self.ops))
        for r in rows:
            kinds = [p["name"].split()[0] for p in r["proofs"]]
            self.assertEqual(kinds, ["laws", "induction", "block", "fold", "entrance"] + ["order"] * r["function"].startswith("mixed"))
            self.assertTrue(all(p["proved"] for p in r["proofs"]) and r["turn_proof"]["goals"] > 3)
        now, log = lowered(folder, found)
        self.assertEqual([x for x in log if x["action"] != "lowered"], [])
        self.assertEqual(len(log), len(found))
        self.assertEqual(now.count("evis.fast:"), len(found))
        self.assertNotRegex(now, r"add (nuw |nsw )+<")
        self.compare(both(folder, text, now))
        self.fast_loop_runs(library(folder, "counted", counted(now), "default<O3>"), found)
        self.overlapping(both(folder, text, now))

    def fast_loop_runs(self, lib, found):
        """As many blocks as fit into the turns without the last one, which is left to the loop as it was, and none for short runs"""
        blocks, p, q = ctypes.c_uint64.in_dll(lib, "blocks"), Arena(), Arena()
        for c in found:
            (r,), lanes, least = c.params["reductions"], c.params["lanes"], c.params["min"]
            two, w = c.function.startswith("mixed"), r["width"]
            f = function(lib, c.function, w, [ctypes.c_void_p, ctypes.c_uint64, getattr(ctypes, f"c_uint{w}")] + [ctypes.c_void_p] * two)
            for n in {*LENGTHS, least, least + 1, least + lanes, least + lanes + 1}:
                blocks.value = 0
                f(p.put(bytes(n * w // 8)), n, 0, *([q.put(bytes(n * w // 8))] * two))
                self.assertEqual(blocks.value, (n - 1) // lanes if n - 1 >= least else 0, (c.function, n, lanes, least))

    def overlapping(self, libs):
        """What is read and what is written lie in each other: the answer is that of one turn after the other"""
        rng, p, n = random.Random(6), Arena(), 150
        for op in self.ops:
            for w in WIDTHS:
                scalar, fast = (function(lib, f"mixed_{op}_{w}", w, [ctypes.c_void_p, ctypes.c_uint64, getattr(ctypes, f"c_uint{w}"), ctypes.c_void_p]) for lib in libs)
                for far in (0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, n * w // 8 - 1, n * w // 8):
                    for d in {far, -far}:
                        data, out = rng.randbytes(2 * n * w // 8 + 8), []
                        for f in (scalar, fast):
                            a = p.put(data) + max(0, -d)
                            out.append((f(a, n, 1, a + d), p.all()))
                        self.assertEqual(*out, (op, w, d))

    def compare(self, libs):
        rng, p, q, runs = random.Random(5), Arena(), Arena(), 0
        for name, op, w in [(f, op, w) for f in ("plain", "chosen", "mixed") for op in self.ops for w in WIDTHS]:
            size = getattr(ctypes, f"c_uint{w}")
            scalar, fast = (function(lib, f"{name}_{op}_{w}", w, [ctypes.c_void_p, ctypes.c_uint64, size] + [ctypes.c_void_p] * (name == "mixed")) for lib in libs)
            for n in LENGTHS:
                for xs in arrays(w, n, rng):
                    init, at = rng.choice([*extremes(w), rng.getrandbits(w)]), p.put(packed(xs, w))
                    want = in_python(op, w, init, [x for x in xs if name != "chosen" or x & 3])
                    for f in (scalar, fast):
                        to = [q.put(bytes(n * w // 8))] if name == "mixed" else []
                        self.assertEqual(f(at, n, init, *to), want, (name, op, w, n, xs[:4], init))
                        if to:
                            self.assertEqual(q.all(), b"\xa5" * (q.size - n * w // 8) + packed([x ^ 90 for x in xs], w), (name, op, w, n))
                        runs += 1
        self.assertGreater(runs, 8000)


class EverythingElse(Everything):
    ops = OPS[1::2]


class Widths(unittest.TestCase):
    """Every number of lanes that fits, for every operation at every width"""

    def test_blocks_and_folds_of_all_sizes(self):
        text = module(*[plain(op, w) for op in OPS for w in WIDTHS])
        contracts, survey = look("widths", text)
        done = set()
        for lanes in reduce_proofs.LANES:
            some, _, rows = reduce_planner.make(contracts, survey.parent, None, lambda x, n=lanes: x["reductions"][0]["width"] * n <= 256, lanes)
            self.assertEqual([(r["function"], r["why"]) for r in rows if r["why"]], [])
            done |= {(c.params["lanes"], c.params["reductions"][0]["op"], c.params["reductions"][0]["width"]) for c in some}
            now, log = lowered(contracts.parent, some)
            self.assertEqual({x["action"] for x in log}, {"lowered"})
            libs, rng, p = [library(contracts.parent, f"fast{lanes}", now, "default<O3>")], random.Random(lanes), Arena()
            for c in some:
                (r,) = c.params["reductions"]
                op, w = r["op"], r["width"]
                f = function(libs[0], c.function, w, [ctypes.c_void_p, ctypes.c_uint64, getattr(ctypes, f"c_uint{w}")])
                for n in LENGTHS:
                    for xs in arrays(w, n, rng):
                        init = rng.getrandbits(w)
                        self.assertEqual(f(p.put(packed(xs, w)), n, init), in_python(op, w, init, xs), (lanes, op, w, n))
        self.assertEqual(done, {(n, op, w) for n in reduce_proofs.LANES for op in OPS for w in WIDTHS if n * w <= 256})


class Shapes(unittest.TestCase):
    """Loops of other forms, against the same loops as they were"""

    def test_proved_and_run(self):
        some = shapes()
        text = module(*some.values())
        found, rows, folder = planned("shapes", text)
        self.assertEqual({r["function"]: r["why"] for r in rows if r["why"]}, {})
        self.assertEqual({c.function for c in found}, set(some))
        now, log = lowered(folder, found)
        self.assertEqual({(x["function"], x["action"]) for x in log}, {(name, "lowered") for name in some})
        libs, rng, p, q, sizes = both(folder, text, now), random.Random(9), Arena(), Arena(), {"dot": 16, "wide32": 8, "wide64": 8, "mixedwidth": 8}
        for name, body in some.items():
            w = int(re.match(r"define i(\d+)", body)[1])
            scalar, fast = (function(lib, name, w, [ctypes.c_void_p, ctypes.c_uint64, getattr(ctypes, f"c_uint{w}"), ctypes.c_void_p, ctypes.c_uint64]) for lib in libs)
            size = sizes.get(name, w)
            for n in LENGTHS:
                for xs in arrays(size, n, rng):
                    if name == "dot":  # the program says that this sum stays in range
                        xs = [x if (x - (x >> 15 << 16)) ** 2 < 1 << 20 else x & 1023 for x in xs]
                    init, m, out = 5 if name == "dot" else rng.choice([*extremes(w), rng.getrandbits(w)]), rng.choice([n, n, n + 1, max(0, n - 1), n // 2]), []
                    if name == "wide64":
                        init &= 0xFFFFFFFF
                    data = packed([rng.randrange(512) for _ in range(n)], 16) if name == "dot" else bytes(max(16, n * w // 8))
                    for f in (scalar, fast):
                        a, b = p.put(packed(xs, size)), q.put(data)
                        out.append((f(a, n, init, b, m), p.all(), q.all()))
                    self.assertEqual(out[0], out[1], (name, n, m, xs[:4]))


class Refused(unittest.TestCase):
    def test_no_loop_that_is_none(self):
        some = refused()
        _, survey = look("refused", module(*[f for f, _ in some.values()]))
        (m,) = kernels.survey(survey)
        said = {x["function"]: x.get("why") for x in m["loops"]}
        self.assertEqual(set(said), set(some))
        for name, (_, want) in some.items():
            with self.subTest(loop=name):
                self.assertTrue(said[name], "this was taken for a reduction")
                self.assertIn(want, said[name])
        self.assertEqual(m["turns"], {})

    def test_a_plan_that_says_otherwise(self):
        text = module(plain("add", 32), refused()["sumf"][0])
        found, _, folder = planned("otherwise", text)
        self.assertEqual([c.function for c in found], ["plain_add_32"])
        self.assertEqual([x["action"] for x in lowered(folder, found)[1]], ["lowered"])

        def reductions(**new):
            return lambda e: e["params"].update(reductions=[{**e["params"]["reductions"][0], **new}])
        for change, why in ((reductions(op="fadd_reassoc"), "may not be regrouped"), (reductions(op="sub"), "may not be regrouped"), (reductions(op="xor"), "other reductions"), (reductions(width=64), "other reductions"),
                            (lambda e: e["params"].update(turn_sha256="0" * 64), "not the one that was proved"), (lambda e: e["params"].update(lanes=16, width=16), "number of lanes"),
                            (lambda e: e["params"].update(lanes=5, width=5), "number of lanes"), (lambda e: e["params"].update(reductions=e["params"]["reductions"] * 2), "other reductions"),
                            (lambda e: e.update(ir_sha256="0" * 64), "")):
            now, log = lowered(folder, found, change)
            with self.subTest(why=why):
                self.assertEqual([x["action"] for x in log], ["skipped"])
                self.assertIn(why, log[0]["why"])
                self.assertNotIn("evis.fast", now)


class Spoiled(unittest.TestCase):
    """Proofs that have to fail, with a counterexample from both solvers"""

    @classmethod
    def setUpClass(cls):
        contracts, survey = look("spoiled", module(plain("add", 32), plain("umax", 8), mixed("add", 32), shape("leak", 32, [("acc", "i32", "%init", "%now")], element(32)
                                 + "  %y = xor i32 %acc, 90\n  %to = getelementptr inbounds i32, ptr %q, i64 %i\n  store i32 %y, ptr %to, align 1\n  %now = add i32 %acc, %x", "  ret i32 %now"),
                                 shape("clean", 32, [("acc", "i32", "%init", "%now")], element(32)
                                 + "  %y = xor i32 %x, 90\n  %to = getelementptr inbounds i32, ptr %q, i64 %i\n  store i32 %y, ptr %to, align 1\n  %now = add i32 %acc, %x", "  ret i32 %now"),
                                 *[shape(f"t_{k}", 32, [("acc", "i32", "%init", "%now")], element(32) + f"  %now = {line}", "  ret i32 %now")
                                   for k, line in {"add": "add i32 %acc, %x", "from": "sub i32 %x, %acc", "minus": "sub i32 %acc, %x", "udiv": "udiv i32 %acc, %x", "xor": "xor i32 %acc, %x"}.items()]))
        cls.contracts = {planner.key(c)[0]: c for c in schema.load(contracts, check=False).contracts if c["kind"] == "loop"}
        (m,) = kernels.survey(survey)
        cls.loops = {x["function"]: (x, m["turns"].get(x.get("turn"))) for x in m["loops"]}
        cls.codes, cls.blocks = reduce_proofs.compiled(m["blocks"]), m["blocks"]

    def turn(self, contract, claim):
        x, t = self.loops[claim]
        return reduce_proofs.check(self.contracts[contract], x["about"], t["text"])

    def test_the_turn(self):
        self.assertIsNone(self.turn("clean", "clean")[1])
        self.assertIsNone(self.turn("t_add", "t_add")[1])
        for contract, claim, why in (("leak", "clean", "a store sees a reduction"), ("t_from", "t_add", "a reduction"), ("t_minus", "t_add", "a reduction"), ("t_udiv", "t_add", "a reduction"),
                                     ("t_xor", "t_add", "a reduction"), ("t_add", "t_xor", "a reduction")):
            facts, said, solvers = self.turn(contract, claim)
            with self.subTest(contract=contract, claim=claim):
                self.assertIsNone(facts)
                self.assertIn(why, said)
                self.assertEqual(solvers, SPOILED)

    def test_a_claim_with_something_wrong_in_it(self):
        x, t = self.loops["plain_add_32"]
        c = self.contracts["plain_add_32"]

        def spoiled(change):
            about, text = json.loads(json.dumps(x["about"])), json.loads(t["text"])
            for d in (about, text):
                change(d)
            return reduce_proofs.check(c, about, json.dumps(text))
        self.assertIsNone(spoiled(lambda d: None)[1])
        for change, why in ((lambda d: d["reductions"][0].update(identity=1), "identity"), (lambda d: d["reductions"][0].update(op="fadd_reassoc"), "operation"), (lambda d: d["reductions"][0].update(op="and"), "identity"),
                            (lambda d: d["stop"].append(d["count"][-1]), "data can end the loop"), (lambda d: d["reductions"][0].update(lane_node=d["reductions"][0]["acc_node"]), "a formula with a reduction in it"),
                            (lambda d: d.update(reductions=[]), "no reductions"), (lambda d: d.update(reductions=d["reductions"] * 2), "does not have"),
                            (lambda d: d["reductions"][0].update(lane_node=d["reductions"][0]["init_node"]), "")):
            facts, said, _ = spoiled(change)
            with self.subTest(why=why):
                self.assertIsNone(facts)
                self.assertIn(why, said)

    def spec(self, name, lanes):
        x, t = self.loops[name]
        return t["text"], next(b for b in t["blocks"] if isinstance(b, dict) and b["lanes"] == lanes)

    def test_the_block(self):
        text, spec = self.spec("t_add", 8)
        right, other = self.codes[spec["name"]], self.codes[self.spec("t_xor", 8)[1]["name"]]
        self.assertEqual(answers(reduce_proofs.block_queries(turns.Turn(text), spec, right)), PROVED)
        self.assertEqual(answers(reduce_proofs.block_queries(turns.Turn(text), spec, other)), SPOILED)
        with self.assertRaises(solver.Reject):  # half of the lanes
            reduce_proofs.block_queries(turns.Turn(text), spec, self.codes[self.spec("t_add", 4)[1]["name"]])
        with self.assertRaises(solver.Reject):  # more than there are
            reduce_proofs.block_queries(turns.Turn(text), self.spec("t_add", 4)[1], right)

    def test_a_fold_without_its_last_lane(self):
        text = self.blocks.read_text()
        for name, op, w, lanes in (("plain_add_32", "add", 32, 8), ("plain_umax_8", "umax", 8, 32), ("plain_umax_8", "umax", 8, 16)):
            _, spec = self.spec(name, lanes)
            self.assertEqual(answers(reduce_proofs.fold_queries([(op, w)], lanes, spec["fold"], self.codes[spec["fold"]])), PROVED)
            body = re.search(rf"define void @{spec['fold']}\(.*?^}}", text, re.M | re.S)[0]
            body = re.sub(r"%(\d+)", r"%v\1", body)  # numbers would have to be in order
            vector = f"<{lanes} x i{w}>"
            whole, at = re.search(rf"  (%\w+) = load volatile {vector}.*", body), f"i{w} {reduce_proofs.identity(op, w)}, i32 {lanes - 1}"
            broken = body.replace(whole[0], f"{whole[0]}\n  %less = insertelement {vector} {whole[1]}, {at}").replace(f"({vector} {whole[1]})", f"({vector} %less)")
            path = fresh(f"broken-{op}-{lanes}") / "fold.ll"
            path.write_text(HEAD + broken + f"\ndeclare i{w} @llvm.vector.reduce.{op}.v{lanes}i{w}({vector})\n" + (f"declare i{w} @llvm.{op}.i{w}(i{w}, i{w})\n" if op != "add" else "") + FEATURES)
            code = reduce_proofs.compiled(path)[spec["fold"]]
            with self.subTest(op=op, w=w, lanes=lanes):
                self.assertNotEqual(code, self.codes[spec["fold"]])
                (wrong,) = [q for q in reduce_proofs.fold_queries([(op, w)], lanes, spec["fold"], code) if "reduction" in q[0]]
                self.assertEqual(answers([wrong]), SPOILED)

    def test_a_fold_of_another_operation(self):
        fold = lambda name: self.codes[self.spec(name, 8)[1]["fold"]]  # noqa: E731
        self.assertEqual(answers(reduce_proofs.fold_queries([("add", 32)], 8, "f", fold("t_xor"))), SPOILED)
        self.assertEqual(answers(reduce_proofs.fold_queries([("smax", 32)], 8, "f", fold("t_add"))), SPOILED)


class Plans(unittest.TestCase):
    def test_cost(self):
        found, rows, _ = planned("cost", module(plain("add", 8), mixed("umin", 32), shapes()["four"]))
        self.assertEqual([r["why"] for r in rows], [""] * 3)
        for c in found:
            slots, lanes, asks = len(c.params["reductions"]), c.params["lanes"], c.function.startswith("mixed")
            self.assertEqual(c.cost.entry_overhead_uops, reduce_planner.LANES_ENTRY + reduce_planner.APART * asks + 2 * slots + 4 * int(math.log2(lanes)) * slots)
            self.assertGreaterEqual(c.params["min"], max(16, 2 * lanes, 2 * c.cost.breakeven))
            self.assertEqual((c.engine, c.kind, c.plan_kind, c.cost.outlined), ("evis_vec", "lanes", "vec_lanes", False))
            self.assertLess(c.cost.kernel_uops_per_turn, c.cost.scalar_uops_per_turn)

    def test_what_llvm_does_by_itself_is_left_to_it(self):
        text = module(plain("add", 32), chosen("umin", 16), chosen("xor", 8))
        contracts, survey = look("alone", text)
        found, _, rows = reduce_planner.make(contracts, survey.parent)
        self.assertEqual({r["function"]: r["why"] for r in rows}, {"plain_add_32": "LLVM vectorizes this loop itself", "chosen_umin_16": "", "chosen_xor_8": "LLVM vectorizes this loop itself"})
        result = arbiter.arbitrate(found)
        self.assertEqual([d.candidate.function for d in result.accepted], ["chosen_umin_16"], [d.reason for d in result.decisions])
        plan, _ = arbiter.make_plan(result, kernels.evis_digest(), "0" * 64)
        self.assertEqual(plan_schema.verify_plan(plan), (True, []))

    def test_command_line(self):
        contracts, survey = look("main", module(chosen("umin", 32)))
        plan = contracts.parent / "made.json"
        reduce_planner.main([str(contracts), str(survey.parent), str(plan)])
        self.assertEqual(plan_schema.verify_plan(json.loads(plan.read_text())), (True, []))
        self.assertEqual(len(json.loads(plan.read_text())["stage2_lowering"]), 1)


if __name__ == "__main__":
    unittest.main()
