#!/usr/bin/env python3
"""Tests of loops with a cursor and of copies in Engine A: `evis_vec_dynout.cpp`, `dynout_isa.py`, `dynout_proofs.py`, `dynout_planner.py`.

    /home/micah/work/pare-ood/pare_slot.py --slots 1 -- python3 -B tools/test_evis_vec_dynout.py [Class ...]
"""
import ctypes
import functools
import json
import mmap
import os
import random
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

BASE = ROOT / "target/wg-t3-test"
PLUGIN = ROOT / "llvm-plugin"
os.environ["EVIS_PLUGIN"] = str(BASE / "libevis.so")  # `kernels.survey` asks it which sources a survey is from

from evis_opt import arbiter, plan_schema  # noqa: E402
from pare_contract import schema, verify  # noqa: E402
from pare_opt_x86_ext import dynout_isa, dynout_planner, dynout_proofs, kernels, planner, proofs  # noqa: E402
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
struct PreparedDynOut;
void surveyDynOut(Module &M, FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, StringRef Hook, StringRef OutDir);
std::shared_ptr<PreparedDynOut> prepareDynOut(LoopSite &S, const LoweringEntry &E);
bool lowerDynOut(LoopSite &S, const LoweringEntry &E, const PreparedDynOut *Known);
} // namespace detail

static bool cursors(Module &M, ModuleAnalysisManager &MAM) {
  auto &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
  const FunctionFingerprint FP(M);
  const EvisConfig &C = EvisConfig::get();
  if (!C.Survey.empty())
    detail::surveyDynOut(M, FAM, FP, HookOptimizerEarly, C.Survey);
  const EvisPlan &P = PlanLoader::get();
  struct Job {
    const LoweringEntry *E;
    BasicBlock *Header;
    std::shared_ptr<detail::PreparedDynOut> Known;
  };
  SmallVector<Function *> All;
  for (Function &F : M)
    All.push_back(&F);
  for (Function *Of : All) {
    Function &F = *Of;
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
      if (!E->has("dynout"))
        continue;
      if (!E->Rejected.empty() || E->IrSha256 != FP.own(F)) {
        JsonLog::entry(M, Engine_Vec, *E, "skipped", E->Rejected.empty() ? "the function is another one" : E->Rejected);
        continue;
      }
      if (E->Header < 0 || E->Header >= int64_t(F.size()))
        continue;
      BasicBlock *H = &*std::next(F.begin(), E->Header);
      Loops(H, [&](LoopSite &S) {
        if (auto K = detail::prepareDynOut(S, *E))
          Jobs.push_back({E, H, K});
        else
          JsonLog::entry(M, Engine_Vec, *E, "skipped", S.Why);
      });
    }
    for (Job &J : Jobs)
      Loops(J.Header, [&](LoopSite &S) {
        const bool Ok = detail::lowerDynOut(S, *J.E, J.Known.get());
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
def evis(sanitize=False):
    """libevis.so with every file of this checkout, and `WIRING` in its copy of evis_vec.cpp"""
    here = BASE / "tree/llvm-plugin"
    files = {str(f.relative_to(PLUGIN)): f.read_bytes() for d in ("evis", "src", "include") for f in (PLUGIN / d).iterdir() if f.is_file()}
    files |= {f: (PLUGIN / f).read_bytes() for f in ("build_evis.sh", "fetch_headers.sh")}
    text, at = files["evis/evis_vec.cpp"].decode(), "PreservedAnalyses EvisVecKernelsPass::run(Module &M, ModuleAnalysisManager &"
    head, tail = text.split(at)
    tail = tail[tail.index("{") + 1:]
    files["evis/evis_vec.cpp"] = f"{head}{WIRING}\n{at}MAM) {{\n  if (cursors(M, MAM))\n    return PreservedAnalyses::none();{tail}".encode()
    for f, b in files.items():
        if not (here / f).exists() or (here / f).read_bytes() != b:
            (here / f).parent.mkdir(parents=True, exist_ok=True)
            (here / f).write_bytes(b)
            (here / f).chmod(0o755 if f.endswith(".sh") else 0o644)
    for d in ("evis", "src"):
        for f in (here / d).iterdir():
            if f"{d}/{f.name}" not in files:
                f.unlink()
    more = {"SANITIZE": "1"} if sanitize else {}
    r = run(["bash", here / "build_evis.sh", BASE], {"EVIS_BUILD_JOBS": os.environ.get("EVIS_WORKERS", "1"), "RUSTUP_TOOLCHAIN": os.environ.get("RUSTUP_TOOLCHAIN", ""), **more}, ok=False)
    if r.returncode or "warning" in r.stderr:
        raise AssertionError(r.stderr[-4000:])
    return Path(r.stdout.split()[-1])


# -- loops --------------------------------------------------------------------------------------------------------------------
# All of them are f(p, n, q, t, cap): they read at p, write at q, and t is a number that the data is compared with.

HEAD = 'target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"\ntarget triple = "x86_64-unknown-linux-gnu"\n'
FEATURES = 'attributes #0 = { nounwind "target-cpu"="x86-64-v3" }\n'


def shape(name, phis, body, after="  ret i64 %cn", back="back", alias="noalias ", blocks="", begin="", latch="  %more = icmp ult i64 %next, %n\n  br i1 %more, label %loop, label %end"):
    """`phis`: (name, type, begin, next); the blocks between the header and `back` belong to `body`, whose last one is `back`"""
    lines = "".join(f"  %{n} = phi {t} [ {a}, %entry ], [ {b}, %{back} ]\n" for n, t, a, b in phis)
    return f"""define i64 @{name}(ptr {alias}noundef %p, i64 noundef %n, ptr {alias}noundef %q, i64 noundef %t, i64 noundef %cap) #0 {{
entry:
{begin}  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %none
none:
  ret i64 0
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


def put(w, value, at="%c", array="%q", k=""):
    return f"  %o{k} = getelementptr inbounds i{w}, ptr {array}, i64 {at}\n  store i{w} {value}, ptr %o{k}, align 1\n"


CURSOR = [("c", "i64", "0", "%cn")]


def keep(w, name=None, test=None, value="%x", **more):
    """if x < t { q[c] = x; c += 1 }"""
    test = test or f"  %tt = trunc i64 %t to i{w}\n  %k = icmp ult i{w} %x, %tt\n" if w < 64 else ""
    return shape(name or f"keep{w}", CURSOR, element(w) + test + f"  br i1 %k, label %yes, label %back\nyes:\n{put(w, value)}  %c1 = add nuw i64 %c, 1\n  br label %back\nback:\n  %cn = phi i64 [ %c, %loop ], [ %c1, %yes ]", **more)


def compactions():
    room = "  %in = icmp ult i64 %c, %cap\n  br i1 %in, label %fine, label %bad\nfine:\n"
    bad = "bad:\n  ret i64 -1\n"
    small = "  %tt = trunc i64 %t to i8\n  %k = icmp ult i8 %x, %tt\n"
    return {
        "keep8": keep(8), "keep16": keep(16), "keep32": keep(32),
        # what is kept stays in the area that it comes from
        **{f"retain{w}": keep(w, f"retain{w}").replace("ptr %q", "ptr %p").replace("noundef %p)", "noundef %q)") for w in (8, 16, 32)},
        "ask8": keep(8, "ask8", alias=""), "ask32": keep(32, "ask32", alias=""),
        # the output has room for `cap` elements, which is asked before each one
        "room8": shape("room8", CURSOR, element(8) + small + f"  br i1 %k, label %yes, label %back\nyes:\n{room}{put(8, '%x')}  %c1 = add nuw i64 %c, 1\n  br label %back\nback:\n  %cn = phi i64 [ %c, %loop ], [ %c1, %fine ]", blocks=bad),
        # the room that is left is counted down, and the end is a pointer
        "left16": shape("left16", [("out", "ptr", "%q", "%outn"), ("left", "i64", "%cap", "%leftn"), ("c", "i64", "0", "%cn")],
                        element(16) + "  %tt = trunc i64 %t to i16\n  %k = icmp ugt i16 %x, %tt\n  br i1 %k, label %yes, label %back\nyes:\n  %none.left = icmp eq i64 %left, 0\n  br i1 %none.left, label %bad, label %fine\nfine:\n"
                        "  store i16 %x, ptr %out, align 1\n  %out1 = getelementptr inbounds i8, ptr %out, i64 2\n  %left1 = add i64 %left, -1\n  %c1 = add nuw i64 %c, 1\n  br label %back\nback:\n"
                        "  %outn = phi ptr [ %out, %loop ], [ %out1, %fine ]\n  %leftn = phi i64 [ %left, %loop ], [ %left1, %fine ]\n  %cn = phi i64 [ %c, %loop ], [ %c1, %fine ]", blocks=bad),
        # always writes, and moves on if it was right to do so
        "scribble8": shape("scribble8", CURSOR, element(8) + small + f"{put(8, '%x')}  %kk = zext i1 %k to i64\n  %cn = add nuw i64 %c, %kk", back="loop"),
        "scribble32": shape("scribble32", CURSOR, element(32) + f"  %tt = trunc i64 %t to i32\n  %k = icmp slt i32 %x, %tt\n{put(32, '%x')}  %c1 = add nuw i64 %c, 1\n  %cn = select i1 %k, i64 %c1, i64 %c", back="loop"),
        # what is kept is decided by another column
        "column32": shape("column32", CURSOR, "  %pd = getelementptr inbounds i8, ptr %p, i64 %n\n" + element(8) + element(32, "y", "%pd") + small + f"  br i1 %k, label %yes, label %back\nyes:\n{put(32, '%y')}  %c1 = add nuw i64 %c, 1\n  br label %back\nback:\n  %cn = phi i64 [ %c, %loop ], [ %c1, %yes ]"),
        # two reasons to keep something, and what is written is computed
        "letters8": shape("letters8", CURSOR, element(8) + "  %low = add i8 %x, -97\n  %is.low = icmp ult i8 %low, 26\n  br i1 %is.low, label %yes, label %else\nelse:\n  %up = add i8 %x, -65\n  %is.up = icmp ult i8 %up, 26\n  br i1 %is.up, label %yes, label %back\nyes:\n"
                          f"  %v = or i8 %x, 32\n{put(8, '%v')}  %c1 = add nuw i64 %c, 1\n  br label %back\nback:\n  %cn = phi i64 [ %c, %else ], [ %c1, %yes ]"),
        "switch8": shape("switch8", CURSOR, element(8) + f"  switch i8 %x, label %yes [\n    i8 32, label %back\n    i8 9, label %back\n    i8 10, label %back\n    i8 13, label %back\n  ]\nyes:\n{put(8, '%x')}  %c1 = add nuw i64 %c, 1\n  br label %back\nback:\n"
                         "  %cn = phi i64 [ %c, %loop ], [ %c, %loop ], [ %c, %loop ], [ %c, %loop ], [ %c1, %yes ]"),
        # the numbers of the elements that are kept, as 32 bits
        "index32": shape("index32", CURSOR, element(8) + small + f"  br i1 %k, label %yes, label %back\nyes:\n  %i32 = trunc i64 %i to i32\n{put(32, '%i32')}  %c1 = add nuw i64 %c, 1\n  br label %back\nback:\n  %cn = phi i64 [ %c, %loop ], [ %c1, %yes ]"),
    }


def expansions():
    grow = lambda way, k: f"  %c{way} = add nuw i64 %c, {k}\n  br label %back\n"  # noqa: E731
    far = lambda j: f"  %at{j} = add nuw i64 %c, {j}\n"  # noqa: E731
    escape = ("fast:\n" + put(8, "%x", k="0") + grow(1, 1) + "slow:\n" + put(8, "37", k="1") + far(1) + put(8, "50", "%at1", k="2") + far(2) + put(8, "53", "%at2", k="3") + grow(3, 3) + "back:\n  %cn = phi i64 [ %c1, %fast ], [ %c3, %slow ]")
    is_slow = "  %tt = trunc i64 %t to i8\n  %k = icmp eq i8 %x, %tt\n  br i1 %k, label %slow, label %fast\n"
    utf16 = (element(16) + "  %is.one = icmp ult i16 %x, 128\n  br i1 %is.one, label %one, label %more1\none:\n  %b0 = trunc i16 %x to i8\n" + put(8, "%b0", k="0") + grow(1, 1) +
             "more1:\n  %is.two = icmp ult i16 %x, 2048\n  %low = trunc i16 %x to i8\n  %low6 = and i8 %low, 63\n  %last = or disjoint i8 %low6, -128\n  br i1 %is.two, label %two, label %three\n"
             "two:\n  %h2 = lshr i16 %x, 6\n  %h28 = trunc i16 %h2 to i8\n  %f2 = or disjoint i8 %h28, -64\n" + put(8, "%f2", k="1") + far(1) + put(8, "%last", "%at1", k="2") + grow(2, 2) +
             "three:\n  %h3 = lshr i16 %x, 12\n  %h38 = trunc i16 %h3 to i8\n  %f3 = or disjoint i8 %h38, -32\n  %m3 = lshr i16 %x, 6\n  %m38 = trunc i16 %m3 to i8\n  %m36 = and i8 %m38, 63\n  %g3 = or disjoint i8 %m36, -128\n" +
             put(8, "%f3", k="3") + "  %bt1 = add nuw i64 %c, 1\n" + put(8, "%g3", "%bt1", k="4") + "  %bt2 = add nuw i64 %c, 2\n" + put(8, "%last", "%bt2", k="5") + grow(3, 3) +
             "back:\n  %cn = phi i64 [ %c1, %one ], [ %c2, %two ], [ %c3, %three ]")
    rgb = "".join(f"  %s{j} = getelementptr inbounds i8, ptr %from, i64 {j}\n  %r{j} = load i8, ptr %s{j}, align 1\n  %d{j} = getelementptr inbounds i8, ptr %to, i64 {j}\n  store i8 %r{j}, ptr %d{j}, align 1\n" for j in range(3))
    return {
        "escape": shape("escape", CURSOR, element(8) + is_slow + escape),
        "escape.ask": shape("escape.ask", CURSOR, element(8) + is_slow + escape, alias=""),
        # three bytes of room are asked for, whatever is written
        "escape.room": shape("escape.room", CURSOR, "  %end3 = add i64 %c, 3\n  %in = icmp ult i64 %end3, %cap\n  br i1 %in, label %fine, label %bad\nfine:\n" + element(8) + is_slow + escape, blocks="bad:\n  ret i64 -1\n"),
        "utf16": shape("utf16", CURSOR, utf16),
        "latin1": shape("latin1", CURSOR, element(8) + "  %neg = icmp slt i8 %x, 0\n  br i1 %neg, label %slow, label %fast\nfast:\n" + put(8, "%x", k="0") + grow(1, 1) + "slow:\n  %h = lshr i8 %x, 6\n  %f = or disjoint i8 %h, -64\n  %l = and i8 %x, 63\n  %g = or disjoint i8 %l, -128\n" +
                        put(8, "%f", k="1") + far(1) + put(8, "%g", "%at1", k="2") + grow(2, 2) + "back:\n  %cn = phi i64 [ %c1, %fast ], [ %c2, %slow ]"),
        # the usual case writes two bytes, and four others
        "wide2": shape("wide2", CURSOR, element(16) + "  %neg = icmp slt i16 %x, 0\n  br i1 %neg, label %slow, label %fast\nfast:\n  %o0 = getelementptr inbounds i8, ptr %q, i64 %c\n  store i16 %x, ptr %o0, align 1\n" + grow(1, 2) +
                       "slow:\n  %o1 = getelementptr inbounds i8, ptr %q, i64 %c\n  %w = zext i16 %x to i32\n  %v = mul i32 %w, 65537\n  store i32 %v, ptr %o1, align 1\n" + grow(3, 4) + "back:\n  %cn = phi i64 [ %c1, %fast ], [ %c3, %slow ]"),
        "rgba": shape("rgba", [], "  %i3 = mul nuw nsw i64 %i, 3\n  %from = getelementptr inbounds i8, ptr %p, i64 %i3\n  %i4 = shl nuw nsw i64 %i, 2\n  %to = getelementptr inbounds i8, ptr %q, i64 %i4\n" + rgb +
                      "  %d3 = getelementptr inbounds i8, ptr %to, i64 3\n  %tt = trunc i64 %t to i8\n  store i8 %tt, ptr %d3, align 1", "  ret i64 %n", back="loop"),
        "twice": shape("twice", [], element(8) + "  %i2 = shl nuw nsw i64 %i, 1\n" + put(8, "%x", "%i2", k="0") + "  %i21 = or disjoint i64 %i2, 1\n  %y = xor i8 %x, 85\n" + put(8, "%y", "%i21", k="1"), "  ret i64 %n", back="loop"),
    }


def copies():
    records = lambda name, call: f"""define i64 @{name}(ptr noundef %p, i64 noundef %n, ptr noundef %q, i64 noundef %t, i64 noundef %cap) #0 {{
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %none
none:
  ret i64 0
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %to = phi ptr [ %q, %entry ], [ %ton, %loop ]
  %row = getelementptr inbounds [2 x i64], ptr %p, i64 %i
  %off = load i64, ptr %row, align 8
  %lenp = getelementptr inbounds i8, ptr %row, i64 8
  %len = load i64, ptr %lenp, align 8
  %base = inttoptr i64 %t to ptr
  %from = getelementptr i8, ptr %base, i64 %off
  call void @llvm.{call}.p0.p0.i64(ptr align 1 %to, ptr align 1 %from, i64 %len, i1 false)
  %ton = getelementptr inbounds i8, ptr %to, i64 %len
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %end
end:
  ret i64 %n
}}
declare void @llvm.{call}.p0.p0.i64(ptr, ptr, i64, i1)
"""  # noqa: E731
    return {
        # q[i] = q[i - t]
        "match": shape("match", [], "  %back.by = sub i64 %i, %t\n" + element(8, "x", "%q", "%back.by") + put(8, "%x", "%i"), "  ret i64 %n", back="loop", alias=""),
        # two pointers that nobody knows anything about
        "strangers": shape("strangers", [], element(8) + put(8, "%x", "%i"), "  ret i64 %n", back="loop", alias=""),
        "records": records("records", "memcpy"), "moves": records("moves", "memmove"),
    }


def module(*functions):
    return HEAD + "\n".join(functions) + FEATURES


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
    return d / "contracts", d / "survey/dynout"


def applied(folder, entries):
    """(the module after Engine A has done what these lines of a plan say, what it said about each)"""
    n = len(list(folder.glob("plan*.json")))
    plan, log, out = (folder / f"{x}{n}" for x in ("plan", "log", "out"))
    plan, out = plan.with_suffix(".json"), out.with_suffix(".ll")
    plan_schema.write_plan(plan, plan_schema.build_plan({"stage2_lowering": entries}, kernels.evis_digest(), "0" * 64))
    llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-vec-kernels,verify", "-S", folder / "in.ll", "-o", out, env={"EVIS_PLAN": plan, "EVIS_LOG": log})
    return out.read_text(), [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def library(folder, name, text, passes="default<O3>", link=()):
    """The functions of a module as code that this processor runs"""
    (folder / f"{name}.ll").write_text(text)
    llvm("opt", f"-passes={passes}", folder / f"{name}.ll", "-o", folder / f"{name}.bc")
    llvm("llc", "-O3", "-relocation-model=pic", "-filetype=obj", folder / f"{name}.bc", "-o", folder / f"{name}.o")
    run(["cc", "-shared", folder / f"{name}.o", *link, "-o", folder / f"{name}.so"])
    return ctypes.CDLL(str(folder / f"{name}.so"))


COUNTED = ("evis.fast", "evis.near", "evis.far")


def counted(text):
    """The same module, but it counts in @blocks how often one of the new blocks of code runs"""
    out, inside, n = [], False, 0
    for line in text.splitlines():
        if inside and " = phi " not in line:
            out += [f"  %blocks{n} = load i64, ptr @blocks", f"  %more.blocks{n} = add i64 %blocks{n}, 1", f"  store i64 %more.blocks{n}, ptr @blocks"]
            inside, n = False, n + 1
        out.append(line)
        inside |= line.startswith(COUNTED)
    return "\n".join(out) + "\n@blocks = global i64 0\n"


# -- running loops ---------------------------------------------------------------------------------------------------------------

LENGTHS = (*range(66), 257, 4096)
PAGE = mmap.PAGESIZE
CANARY = bytes(0xA5 ^ i * 37 & 0xFF for i in range(256)) * (PAGE // 16)


class Arena:
    """Memory with a page behind it that nobody may touch: an access past the end stops the test"""

    def __init__(self, pages=8):
        self.map = mmap.mmap(-1, (pages + 1) * PAGE)
        self.at, self.size = ctypes.addressof(ctypes.c_char.from_buffer(self.map)), pages * PAGE
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        if libc.mprotect(self.at + self.size, PAGE, 0):
            raise OSError(ctypes.get_errno(), "mprotect")

    def put(self, data, behind=0):
        """The address of this data, which ends `behind` bytes in front of the end. Everything else is the canary."""
        ctypes.memmove(self.at, CANARY, self.size)
        to = self.at + self.size - behind - len(data)
        ctypes.memmove(to, data, len(data))
        return to

    def all(self):
        return ctypes.string_at(self.at, self.size)


def function(lib, name):
    f = getattr(lib, name)
    f.restype, f.argtypes = ctypes.c_int64, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    return f


def packed(xs, w):
    return b"".join(x.to_bytes(w // 8, "little") for x in xs)


# -- what is asked of all loops ----------------------------------------------------------------------------------------------------

def fresh_room(w, dirty=False):
    """A filter into memory of its own with room for `cap` elements. What it has found is copied to q."""
    begin = f"  %size = mul i64 %cap, {w // 8}\n  %buf = call noalias ptr @arena_alloc(i64 noundef %size)\n" + ("  store i8 1, ptr %buf, align 1\n" if dirty else "")
    body = element(w) + (f"  %tt = trunc i64 %t to i{w}\n" if w < 64 else "") + f"  %k = icmp ult i{w} %x, %tt\n  br i1 %k, label %yes, label %back\nyes:\n{put(w, '%x', array='%buf')}  %c1 = add nuw i64 %c, 1\n  br label %back\nback:\n  %cn = phi i64 [ %c, %loop ], [ %c1, %yes ]"
    return shape(f"{'dirty' if dirty else 'fresh'}{w}", CURSOR, body, f"  %bytes = mul i64 %cn, {w // 8}\n  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %q, ptr align 1 %buf, i64 %bytes, i1 false)\n  ret i64 %cn", begin=begin)


ALLOC = 'declare noalias ptr @arena_alloc(i64) allockind("alloc,uninitialized") allocsize(0)\n'
MEMCPY = "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)\n"


def more_loops():
    """Loops that differ from the others in what lies around them"""
    small = "  %tt = trunc i64 %t to i8\n  %k = icmp ult i8 %x, %tt\n"
    kept = "  br i1 %k, label %yes, label %back\nyes:\n" + put(8, "%x") + "  %c1 = add nuw i64 %c, 1\n  br label %back\nback:\n  %cn = phi i64 [ %c, %loop ], [ %c1, %yes ]"
    return {
        # the last element and the last number are used behind the loop
        "last8": shape("last8", CURSOR, element(8) + small + kept, "  %z = zext i8 %x to i64\n  %z1 = shl i64 %z, 32\n  %z2 = or i64 %z1, %cn\n  %z3 = shl i64 %i, 40\n  %z4 = xor i64 %z2, %z3\n  ret i64 %z4"),
        # three kinds of turns, and one of the unusual ones moves the cursor as the usual one does: no cursor tells afterwards what they were. It also writes
        # a second byte that the next turn writes over
        "same.step": shape("same.step", CURSOR, element(8) + "  %tt = trunc i64 %t to i8\n  %t2 = add i8 %tt, 1\n  %k = icmp eq i8 %x, %tt\n  br i1 %k, label %two, label %on\non:\n  %k2 = icmp eq i8 %x, %t2\n  br i1 %k2, label %odd, label %fast\nfast:\n" +
                           put(8, "%x", k="0") + "  %c0 = add nuw i64 %c, 1\n  br label %back\ntwo:\n" + put(8, "1", k="1") + "  %at1 = add nuw i64 %c, 1\n" + put(8, "%x", "%at1", k="2") + "  %c2 = add nuw i64 %c, 2\n  br label %back\nodd:\n" +
                           put(8, "3", k="3") + "  %at4 = add nuw i64 %c, 1\n" + put(8, "4", "%at4", k="4") + "  %c3 = add nuw i64 %c, 1\n  br label %back\nback:\n  %cn = phi i64 [ %c0, %fast ], [ %c2, %two ], [ %c3, %odd ]"),
        # three rows, and the cursor goes on from one to the next
        "rows8": f"""define i64 @rows8(ptr noalias noundef %p, i64 noundef %n, ptr noalias noundef %q, i64 noundef %t, i64 noundef %cap) #0 {{
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %outer, label %none
none:
  ret i64 0
outer:
  %j = phi i64 [ 0, %entry ], [ %jn, %after ]
  %from = phi i64 [ 0, %entry ], [ %cn, %after ]
  %skip = mul i64 %j, %n
  %row = getelementptr inbounds i8, ptr %p, i64 %skip
  br label %loop
loop:
  %i = phi i64 [ 0, %outer ], [ %next, %back ]
  %c = phi i64 [ %from, %outer ], [ %cn, %back ]
{element(8, array='%row')}{small}{kept}
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %after
after:
  %jn = add nuw i64 %j, 1
  %again = icmp ult i64 %jn, 3
  br i1 %again, label %outer, label %end
end:
  ret i64 %cn
}}
""",
    }


def every_cursor():
    return {**compactions(), **expansions(), **more_loops()}


USUAL = {"escape": 37, "escape.ask": 37, "escape.room": 37, "same.step": 37}
SIZE = {"column32": 8, "index32": 8, "scribble8": 8, "scribble32": 32, "left16": 16, "utf16": 16, "wide2": 16}  # bits of an element that is read, where the name does not say it
OUT = {"rgba": 4, "twice": 2, "index32": 4, "column32": 4, "utf16": 1, "wide2": 1, "escape": 1, "escape.ask": 1, "escape.room": 1, "same.step": 1, "latin1": 1, "last8": 1, "rows8": 1, "letters8": 1, "switch8": 1}


def width_of(name):
    return SIZE.get(name) or int(re.search(r"\d*$", name)[0] or 8) if name not in ("latin1", "rgba", "twice", "last8", "rows8", "letters8", "switch8") else 8


def threshold(name):
    return USUAL.get(name, 100)


def data(name, n, share, rng):
    """n elements, of which `share` percent are kept, or of the unusual kind"""
    w = width_of(name)
    top, hit = 1 << w, lambda: rng.randrange(100) < share
    if name in USUAL:
        xs = [rng.choice([37, 38 if name == "same.step" else 37]) if hit() else rng.randrange(256) for _ in range(n)]
    elif name == "utf16":
        xs = [rng.choice([rng.randrange(128, 2048), rng.randrange(2048, top)]) if hit() else rng.randrange(128) for _ in range(n)]
    elif name in ("latin1", "wide2"):
        xs = [rng.randrange(top // 2, top) if hit() else rng.randrange(top // 2) for _ in range(n)]
    elif name == "letters8":
        xs = [rng.choice(b"azAZmQ") if hit() else rng.randrange(256) for _ in range(n)]
    elif name == "switch8":
        xs = [rng.randrange(256) if hit() else rng.choice(b" \t\n\r") for _ in range(n)]
    else:
        xs = [rng.choice([rng.randrange(100), 99, 0]) if hit() else rng.choice([rng.randrange(100, top), 100, top - 1]) for _ in range(n * (3 if name in ("rgba", "rows8") else 1))]
    return packed(xs, w) + (rng.randbytes(4 * n) if name == "column32" else b"")


@functools.lru_cache(None)
def shared():
    """The memory that `fresh_room` gets, for the loops of all libraries that are loaded afterwards"""
    folder = fresh("alloc")
    (folder / "alloc.c").write_text("#include <stddef.h>\nchar *arena_end;\nvoid *arena_alloc(size_t n) { return arena_end - n; }\n")
    run(["cc", "-O1", "-shared", "-fPIC", folder / "alloc.c", "-o", folder / "alloc.so"])
    return ctypes.CDLL(str(folder / "alloc.so"), mode=ctypes.RTLD_GLOBAL)


def planned(name, text, force="any", only=None, **more):
    """(candidates, rows, folder) of a module: contracts, survey, all proofs"""
    contracts, survey = look(name, text)
    found, _, rows = dynout_planner.make(contracts, survey.parent, None, only, force, **{"copies": force is not None, **more})
    return found, rows, contracts.parent


def lowered(folder, candidates, change=None):
    """(the module after Engine A has done what the plan says, what it said about each entry)"""
    entries = json.loads(json.dumps(dynout_planner.entries(candidates)))  # copies: `change` may spoil them
    for e in entries:
        if change:
            change(e)
    return applied(folder, entries)


def answers(queries):
    """What Bitwuzla and Z3 say to the question that a proof fails with"""
    r = solver.conclude("spoiled", lambda: list(queries), {}, budget_ms=30000)
    return r.bitwuzla_status, r.z3_status


PROVED, SPOILED = ("unsat", "unsat"), ("sat", "sat")


class Rules(unittest.TestCase):
    """VC-0: dynout_isa.py"""

    @classmethod
    def setUpClass(cls):
        _, survey = look("rules", module(*every_cursor().values(), *copies().values()))
        (m,) = kernels.survey(survey)
        cls.codes = list(dynout_proofs.compiled(m["blocks"]).values())

    def test_nothing_is_missing(self):
        self.assertEqual(dynout_isa.ADDED, set())
        used = {x.split()[0] for x in dynout_isa.instructions(self.codes)}
        self.assertLessEqual({"popcnt", "vpermps", "vpshufb", "vpmovmskb"}, used)  # LLVM writes VPERMD on what comes from memory as VPERMPS

    def test_the_processor_agrees(self):
        r = dynout_isa.against_cpu(self.codes)
        self.assertEqual(r["mismatches"], [])
        self.assertGreater(r["instructions"], 50)

    def test_x86_model_agrees(self):
        said, refused = dynout_isa.against_model({x.split()[0] for x in dynout_isa.instructions(self.codes)})
        self.assertEqual({k: v for k, v in said.items() if v}, {})
        self.assertTrue(all(refused.values()))
        self.assertLessEqual(set(dynout_isa.NEEDED) | {"movzx"}, {w for k in said for w in k.replace(";", " ").split()})

    def test_x86_model_agrees_about_stores(self):
        said, refused = dynout_isa.stores_against_model()
        self.assertEqual({k: v for k, v in said.items() if v}, {})
        self.assertTrue(all(refused.values()))
        self.assertEqual(set(said), set(dynout_isa.STORES))


class Everything(unittest.TestCase):
    """All loops with a cursor: found, proved from the contract to the machine code, lowered, run. Here with the number of turns at once that the planner takes."""
    force, least = "any", 500  # fast blocks that have to run for each loop

    @classmethod
    def setUpClass(cls):
        cls.loops = every_cursor()
        text = module(*cls.loops.values())
        cls.found, cls.rows, folder = planned(f"every-{cls.force}", text, cls.force, lambda x: cls.wanted(x["mode"], x["forks"]))
        cls.now, cls.log = lowered(folder, cls.found)
        cls.libs = library(folder, "scalar", text, "verify"), library(folder, "fast", counted(cls.now))
        cls.names = [c.function for c in cls.found]

    @classmethod
    def wanted(cls, mode, forks):
        return True

    def test_proved(self):
        self.assertEqual({r["function"]: r["why"] for r in self.rows if r["why"]}, {})
        self.assertEqual(set(self.names), set(self.loops))
        for r in self.rows:
            kinds = [p["name"].split()[0] for p in r["proofs"]]
            self.assertEqual(kinds, ["entrance", "expand"] if r["mode"] == "expand" else ["entrance", "front"] + ["unit"] * (r["lanes"] // 8), r["function"])
            self.assertTrue(all(p["proved"] for p in r["proofs"]) and r["turn_proof"]["goals"] > 3)
            self.assertFalse(r["slack"])

    def test_lowered(self):
        self.assertEqual([x for x in self.log if x["action"] != "lowered"], [])
        self.assertEqual(len(self.log), len(self.found))
        self.assertEqual(len(re.findall(r"^evis\.fast\d*:", self.now, re.M)), len(self.found))

    def test_run(self):
        """The same result, the same memory everywhere, whatever share of the data is kept or unusual, also if the output ends where the memory ends"""
        blocks, rng = ctypes.c_int64.in_dll(self.libs[1], "blocks"), random.Random(11)
        p, q = Arena(), Arena()
        for name in self.names:
            scalar, fast = (function(lib, name) for lib in self.libs)
            size, spare, ran, t = OUT.get(name, width_of(name) // 8), (OUT.get(name, width_of(name) // 8) if "scribble" in name or name == "same.step" else 0), 0, threshold(name)
            for n in LENGTHS:
                for share in (0, 3, 50, 97, 100):
                    source = data(name, n, share, rng)
                    for place in (q.at + 4096, None):
                        if place is None:  # the last byte that is written is the last one in front of the guard page
                            place = q.at + q.size - (r & 0xFFFFFFFF) * size - spare
                        out = []
                        for f in (scalar, fast):
                            q.put(b"")
                            at, blocks.value = p.put(source), 0
                            r = f(at, n, place, t, 5 * n + 8)
                            out.append((r, q.all(), p.all() if "retain" in name else b""))
                        ran += blocks.value
                        self.assertEqual(out[0], out[1], (name, n, share))
            self.assertGreater(ran, self.least, name)

    def test_no_room(self):
        """Loops that stop when the output is full stop at the same place"""
        rng, p, q = random.Random(12), Arena(), Arena()
        for name in ("room8", "left16", "escape.room"):
            if name in self.names:
                scalar, fast = (function(lib, name) for lib in self.libs)
                for n in (1, 40, 64, 65, 257):
                    for room in (0, 1, 3, 7, 8, 15, 16, 31, 32, 33, 63, 200, 1000):
                        at, out = p.put(data(name, n, 60 if name != "escape.room" else 5, rng)), []
                        for f in (scalar, fast):
                            q.put(b"")
                            out.append((f(at, n, q.at + q.size - room * width_of(name) // 8, threshold(name), room), q.all()))
                        self.assertEqual(*out, (name, n, room))

    def test_areas_that_overlap(self):
        """Where nobody knows whether input and output are apart, the result is that of one turn after the other, however they lie"""
        rng, p, blocks = random.Random(13), Arena(), ctypes.c_int64.in_dll(self.libs[1], "blocks")
        for name in ("ask8", "ask32", "escape.ask"):
            if name in self.names:
                scalar, fast = (function(lib, name) for lib in self.libs)
                for n in (33, 100, 257):
                    for far in (0, 1, 4, 8, 17, 31, 32, 33, 64, 128, n - 1, n, 4 * n, 4 * n + 1):
                        for d in (far, -far):
                            source, out = data(name, n, 50 if name != "escape.ask" else 2, rng), []
                            for f in (scalar, fast):
                                p.put(b"")
                                a, blocks.value = p.at + 8192, 0
                                ctypes.memmove(a, source, len(source))
                                out.append((f(a, n, a + d, threshold(name), 0), p.all()))
                            self.assertEqual(*out, (name, n, d))
                            if name != "escape.ask":  # a filter may write to what it has read, but not to what it will read
                                self.assertEqual(blocks.value > 0, d <= 0 or d >= (n - 1) * width_of(name) // 8, (name, n, d))


class SixteenAtOnce(Everything):
    """Expansions only: a compaction has one number of turns at once"""
    force = 16

    @classmethod
    def wanted(cls, mode, forks):
        return mode == "expand"

    def test_proved(self):
        self.assertEqual({r["function"]: r["why"] for r in self.rows if r["why"]}, {})
        self.assertEqual(set(self.names), {*expansions(), "same.step"})
        self.assertEqual({r["lanes"] for r in self.rows}, {16})


class ThirtyTwoAtOnce(SixteenAtOnce):
    force, least = 32, 250

    @classmethod
    def setUpClass(cls):
        super().setUpClass()

    def test_proved(self):
        self.assertEqual({r["function"]: r["why"] for r in self.rows if r["why"]}, {"rgba": "not cheaper"})
        self.assertEqual({r["lanes"] for r in self.rows if not r["why"]}, {32})


class Masks(unittest.TestCase):
    """Each of the 256 masks for elements of 1, 2 and 4 bytes, run"""

    @classmethod
    def setUpClass(cls):
        cls.text = module(keep(8), keep(16), keep(32))
        cls.contracts, survey = look("masks", cls.text)
        (cls.m,) = kernels.survey(survey)

    def test_the_pieces(self):
        """The very code that is proved. The output ends at the guard page, so that a byte behind it would end this test, and then once more with 64 bytes behind."""
        lib = library(self.contracts.parent, "pieces", self.m["blocks"].read_text())
        rng, p, q = random.Random(3), Arena(1), Arena(1)
        for size, half in ((1, 0), (1, 1), (2, 0), (4, 0)):
            for kind in ("compact", "slack"):
                (name,) = re.findall(rf"@(pare_dynout_{kind}_{size}_{half}_\w+)\(", self.m["blocks"].read_text())
                f = getattr(lib, name)
                f.restype, f.argtypes = ctypes.c_int64, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
                for m in range(256):
                    vals = rng.randbytes(16 if size < 4 else 32)
                    kept = [i for i in range(8) if m >> i & 1]
                    want, a = b"".join(vals[size * (8 * half + i):][:size] for i in kept), p.put(vals)
                    for behind in (0, 64):
                        q.put(b"")
                        long = len(want) if kind == "compact" else 8 * size
                        to, before = q.at + q.size - behind - long, q.all()
                        self.assertEqual(f(a, to, m << 8 | rng.getrandbits(8) if half else m | rng.getrandbits(8) << 8 if size == 1 else m), len(kept))
                        now, at = q.all(), to - q.at
                        self.assertEqual(now[at:at + len(want)], want, (name, m))
                        self.assertEqual((now[:at], now[at + long:]), (before[:at], before[at + long:]), (name, m))

    def test_in_loops(self):
        """Every mask in every place of a block, and the output ends at the guard page"""
        found, rows, folder = planned("masks-loops", self.text)
        self.assertEqual({r["function"]: r["why"] for r in rows}, {f"keep{w}": "" for w in (8, 16, 32)})
        lib, rng, p, q = library(folder, "fast", counted(lowered(folder, found)[0])), random.Random(4), Arena(), Arena()
        blocks = ctypes.c_int64.in_dll(lib, "blocks")
        for w in (8, 16, 32):
            f = function(lib, f"keep{w}")
            for m in range(256):
                xs = [rng.randrange(100) if (m >> i % 8 if i // 8 % 3 else rng.getrandbits(8)) & 1 else rng.randrange(100, 1 << w) for i in range(8 * 6 + 1 + m % 8)]
                want = packed([x for x in xs if x < 100], w)
                for behind in (0, 100):
                    q.put(b"")
                    to, blocks.value = q.at + q.size - behind - len(want), 0
                    before = q.all()
                    self.assertEqual(f(p.put(packed(xs, w)), len(xs), to, 100, 0), len(want) * 8 // w)
                    at = to - q.at
                    self.assertEqual(q.all(), before[:at] + want + before[at + len(want):], (w, m))
                    self.assertEqual(blocks.value, (len(xs) - 1) // (16 if w == 8 else 8))


class Slack(unittest.TestCase):
    """Whole vectors, but only into memory that this function has just been given"""

    def test_memory_of_its_own(self):
        text = module(*[fresh_room(w) for w in (8, 16, 32)], *[fresh_room(w, True) for w in (8, 16, 32)], ALLOC, MEMCPY)
        found, rows, folder = planned("slack", text)
        self.assertEqual({r["function"]: (r["why"], r["slack"]) for r in rows}, {f"{k}{w}": ("", k == "fresh") for k in ("fresh", "dirty") for w in (8, 16, 32)})
        for r in rows:
            self.assertEqual({p["name"].split("_")[2] for p in r["proofs"] if p["name"].startswith("unit")}, {"slack" if r["slack"] else "compact"})
            self.assertTrue(any(p["name"].endswith("_slack") for p in r["proofs"]) == r["slack"])
        now, log = lowered(folder, found)
        self.assertEqual({x["action"] for x in log}, {"lowered"})
        ours = shared()
        libs, end = (library(folder, "scalar", text, "verify"), library(folder, "fast", counted(now))), ctypes.c_void_p.in_dll(ours, "arena_end")
        blocks, rng, p, q, room = ctypes.c_int64.in_dll(libs[1], "blocks"), random.Random(5), Arena(), Arena(), Arena()
        end.value = room.at + room.size
        for name in [c.function for c in found]:
            scalar, fast = (function(lib, name) for lib in libs)
            size, ran, more = int(name[5:]) // 8, 0, 0
            for n in (*range(0, 66), 257, 1000):
                for cap in {n, n + 1, n + 7, n + 100} - ({0} if name.startswith("dirty") else set()):  # those write one byte in any case
                    xs = [rng.randrange(100) if rng.randrange(2) else rng.randrange(100, 256) for _ in range(n)]
                    count, out = sum(x < 100 for x in xs), []
                    a = p.put(packed(xs, 8 * size))
                    for f in (scalar, fast):
                        q.put(b""), room.put(b"")
                        blocks.value = 0
                        r = f(a, n, q.at + q.size - count * size, 100, cap)
                        out.append((r, q.all(), room.all()))
                    ran += blocks.value
                    self.assertEqual(out[0][:2], out[1][:2], (name, n, cap))
                    at = room.size - cap * size  # where the memory of the loop begins
                    self.assertEqual(out[0][2][:at + count * size], out[1][2][:at + count * size], (name, n, cap))
                    more += out[0][2] != out[1][2]
            self.assertGreater(ran, 600)
            self.assertEqual(more > 0, name.startswith("fresh"), name)  # bytes behind the output are written with slack, and only then

    def test_too_little_memory(self):
        """The loop has no use for more than it finds, but whole vectors would not fit: it goes on without them"""
        text = module(fresh_room(32), ALLOC, MEMCPY)
        found, _, folder = planned("tight", text)
        ours = shared()
        lib = library(folder, "fast", counted(lowered(folder, found)[0]))
        room, p, q, blocks = Arena(), Arena(), Arena(), ctypes.c_int64.in_dll(lib, "blocks")
        ctypes.c_void_p.in_dll(ours, "arena_end").value = room.at + room.size
        for n, cap, runs in ((100, 10, 0), (100, 98, 0), (100, 99, 12), (100, 100, 12)):
            xs = [1] * 5 + [200] * (n - 5)
            room.put(b""), q.put(b"")
            blocks.value = 0
            self.assertEqual(function(lib, "fresh32")(p.put(packed(xs, 32)), n, q.at, 100, cap), 5)
            self.assertEqual(blocks.value, runs, (n, cap))

    def test_a_plan_cannot_ask_for_it(self):
        found, _, folder = planned("no-slack", module(keep(32), fresh_room(16, True), ALLOC, MEMCPY))
        now, log = lowered(folder, found, lambda e: e["params"]["dynout"].update(slack=True))
        self.assertEqual({(x["action"], x["why"]) for x in log}, {("skipped", "the bytes behind the output may matter to somebody")})
        self.assertNotIn("evis.fast", now)


class Copies(unittest.TestCase):
    """dst[i] = dst[i - distance], memcpy and memmove"""
    longest = 0

    @classmethod
    def setUpClass(cls):
        cls.text = module(*copies().values())
        cls.found, cls.rows, cls.folder = planned(f"copies-{cls.longest}", cls.text, longest=cls.longest)
        cls.now, cls.log = lowered(cls.folder, cls.found)
        cls.libs = library(cls.folder, "scalar", cls.text, "verify"), library(cls.folder, "fast", counted(cls.now))
        cls.blocks = ctypes.c_int64.in_dll(cls.libs[1], "blocks")

    def test_proved(self):
        self.assertEqual({r["function"]: r["why"] for r in self.rows}, dict.fromkeys(copies(), ""))
        kinds = {r["function"]: [p["name"].split()[0] for p in r["proofs"]] for r in self.rows}
        blocks = ["pair"] + ["wide"] * bool(self.longest)
        self.assertEqual(kinds, {"match": ["entrance", "pair", "copy"], "strangers": ["entrance", "pair", "copy"], "records": blocks, "moves": blocks})
        self.assertEqual({x["action"] for x in self.log}, {"lowered"})
        self.assertEqual("@evis_dynout_copy_" in self.now, bool(self.longest))
        self.assertIn("preserve_mostcc", self.now)

    def same(self, name, begin, p, n, q, t, memory):
        out = []
        for lib in self.libs:
            begin()
            self.blocks.value = 0
            out.append((function(lib, name)(p, n, q, t, 0), memory.all()))
        self.assertEqual(*out, (name, n, t))
        return self.blocks.value

    def test_every_distance_and_length(self):
        a, seed, ran = Arena(2), random.Random(6).randbytes(6000), 0
        for distance in (*range(65), 100, 300, *range(-65, 0), -100):
            for n in (*range(130), 200, 257, 1000):
                q = a.at + a.size - n - max(0, -distance)  # both areas end in front of the guard page

                def begin():
                    a.put(b"")
                    ctypes.memmove(q - 300, seed, a.at + a.size - q + 300)
                blocks = self.same("match", begin, 0, n, q, distance % 2**64, a)
                m = n - 1  # the last turn is left to the loop
                self.assertEqual(blocks, int(16 <= m < 32 and (m <= distance or distance <= -32) or m >= 32 and (distance >= 0 or -distance > m) and (distance % 2**64 | m) >= 64), (distance, n))
                ran += blocks
        self.assertGreater(ran, 6000)

    def test_two_pointers(self):
        a, seed, ran = Arena(2), random.Random(7).randbytes(4000), 0
        for d in (*range(-80, 81), 300, -300):
            for n in (0, 1, 15, 16, 17, 24, 32, 33, 48, 64, 65, 100, 257):
                p = a.at + a.size - n - max(0, d)

                def begin():
                    a.put(b"")
                    ctypes.memmove(p - 400, seed, a.at + a.size - p + 400)
                ran += self.same("strangers", begin, p, n, p + d, 0, a)
        self.assertGreater(ran, 500)

    def test_blocks(self):
        """Many blocks one behind the other: source and target end at a guard page"""
        rng, a, b, rows, ran = random.Random(8), Arena(), Arena(), Arena(1), 0
        source = b.put(rng.randbytes(8192))
        for name in ("records", "moves"):
            for k in range(300):
                lengths = [rng.choice([rng.randrange(16), rng.randrange(16, 32), rng.randrange(32, 257), rng.randrange(600)]) for _ in range(rng.randrange(12))]
                begins = [8192 - x if k % 3 == 0 else rng.randrange(8193 - x) for x in lengths]
                p = rows.put(b"".join(x.to_bytes(8, "little") for pair in zip(begins, lengths) for x in pair))
                blocks = self.same(name, lambda: a.put(b""), p, len(lengths), a.at + a.size - sum(lengths), source, a)
                ran += blocks
                self.assertGreaterEqual(blocks, sum(16 <= x < 32 for x in lengths))
        self.assertGreater(ran, 800)

    def test_moves_that_overlap(self):
        rng, a, rows, seed = random.Random(9), Arena(), Arena(1), random.Random(10).randbytes(3000)
        for far in range(-70, 71):
            for n in (1, 15, *range(16, 34), 48, 64, 65, 100, 256, 257):
                q = a.at + 8192

                def begin():
                    a.put(b"")
                    ctypes.memmove(q - 1000, seed, 3000)
                self.same("moves", begin, rows.put((far % 2**64).to_bytes(8, "little") + n.to_bytes(8, "little")), 1, q, q, a)


class WideCopies(Copies):
    """The same with the kernel for blocks of 32 to 256 bytes"""
    longest = 256


RUST = """#![crate_type = "lib"]
use std::slice::{from_raw_parts as of, from_raw_parts_mut as to};
#[no_mangle] pub unsafe extern "C" fn filter(p: *const u32, n: usize, q: *mut u32, t: u64, cap: usize) -> usize {
    let (out, t, mut k) = (to(q, cap), t as u32, 0);
    for &x in of(p, n) { if x < t { out[k] = x; k += 1; } }
    k
}
#[no_mangle] pub unsafe extern "C" fn bytes(p: *const u8, n: usize, q: *mut u8, t: u64, _: usize) -> usize {
    let mut k = 0;
    for &x in of(p, n) { if x < t as u8 { *q.add(k) = x; k += 1; } }
    k
}
#[no_mangle] pub unsafe extern "C" fn branchless(p: *const u32, n: usize, q: *mut u32, t: u64, _: usize) -> usize {
    let mut k = 0;
    for &x in of(p, n) { *q.add(k) = x; k += (x < t as u32) as usize; }
    k
}
#[no_mangle] pub unsafe extern "C" fn retain(p: *const u16, n: usize, q: *mut u16, t: u64, _: usize) -> usize {
    let mut v = of(p, n).to_vec();
    v.retain(|&x| x < t as u16);
    std::ptr::copy_nonoverlapping(v.as_ptr(), q, v.len());
    v.len()
}
#[no_mangle] pub unsafe extern "C" fn escape(p: *const u8, n: usize, q: *mut u8, t: u64, cap: usize) -> usize {
    let (out, mut k) = (to(q, cap), 0);
    for &x in of(p, n) { if x == t as u8 { out[k] = 92; out[k + 1] = x; k += 2; } else { out[k] = x; k += 1; } }
    k
}
#[no_mangle] pub unsafe extern "C" fn latin1(p: *const u8, n: usize, q: *mut u8, _: u64, cap: usize) -> usize {
    let (out, mut k) = (to(q, cap), 0);
    for &x in of(p, n) { if x < 0x80 { out[k] = x; k += 1; } else { out[k] = 0xC0 | x >> 6; out[k + 1] = 0x80 | x & 63; k += 2; } }
    k
}
#[no_mangle] pub unsafe extern "C" fn rgba(p: *const u8, n: usize, q: *mut u8, _: u64, _: usize) -> usize {
    for (a, b) in of(p, 3 * n).chunks_exact(3).zip(to(q, 4 * n).chunks_exact_mut(4)) { b[0] = a[0]; b[1] = a[1]; b[2] = a[2]; b[3] = 255; }
    n
}
#[no_mangle] pub unsafe extern "C" fn again(q: *mut u8, n: usize, _: *mut u8, distance: u64, _: usize) -> usize {
    let (out, d) = (to(q, 4096 + n), distance as usize);
    for i in 4096..4096 + n { out[i] = out[i - d]; }
    n
}
#[no_mangle] pub unsafe extern "C" fn push(p: *const u32, n: usize, q: *mut u32, t: u64, _: usize) -> usize {
    let mut v = Vec::with_capacity(n);
    for &x in of(p, n) { if x < t as u32 { v.push(x); } }
    std::ptr::copy_nonoverlapping(v.as_ptr(), q, v.len());
    v.len()
}
#[no_mangle] pub unsafe extern "C" fn collect(p: *const u32, n: usize, q: *mut u32, t: u64, _: usize) -> usize {
    let v: Vec<u32> = of(p, n).iter().copied().filter(|&x| x < t as u32).collect();
    std::ptr::copy_nonoverlapping(v.as_ptr(), q, v.len());
    v.len()
}
"""


class FromRust(unittest.TestCase):
    """Loops as rustc writes them: with bounds checks, unwinding, and the standard library"""
    like = {"filter": ("keep32", 4), "bytes": ("keep8", 1), "branchless": ("scribble32", 4), "retain": ("keep16", 2), "escape": ("escape", 1), "latin1": ("latin1", 1), "rgba": ("rgba", 4)}

    def test_from_source_to_machine_code(self):
        d = fresh("rust-source")
        (d / "loops.rs").write_text(RUST)
        run(["rustc", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ccodegen-units=1", "-Cno-vectorize-loops", "-Cno-vectorize-slp", "-Cllvm-args=-unroll-threshold=0 -unroll-runtime=false -unroll-allow-partial=false", "--emit=llvm-ir",
             d / "loops.rs", "-o", d / "loops.ll"])  # what the plugin gets to see: LLVM vectorizes and unrolls later
        text = (d / "loops.ll").read_text()
        found, rows, folder = planned("rust", text)
        self.assertEqual({r["function"]: (r["mode"], r["why"]) for r in rows},
                         {**dict.fromkeys(("filter", "bytes", "branchless", "retain"), ("compact", "")), **dict.fromkeys(("escape", "latin1", "rgba"), ("expand", "")), "again": ("copy", "")})
        (m,) = kernels.survey(folder / "survey/dynout")
        whys = {(x["function"], x["why"]) for x in m["loops"] if x.get("why")}
        self.assertLessEqual({("push", "a turn that ends in an unusual way"), ("collect", "data can end the loop, and what the turns behind it read may not be there")}, whys)  # not yet
        now, log = lowered(folder, found)
        self.assertEqual([x["action"] for x in log], ["lowered"] * len(rows))
        (std,) = Path(SYSROOT, "lib/rustlib/x86_64-unknown-linux-gnu/lib").glob("libstd-*.so")
        libs = [library(folder, name, x, link=(std, f"-Wl,-rpath,{std.parent}")) for name, x in (("o3", text), ("fast", counted(now)))]
        rng, p, q, blocks = random.Random(21), Arena(), Arena(), ctypes.c_int64.in_dll(libs[1], "blocks")
        for name, (kind, size) in self.like.items():
            ran = 0
            for n in (*range(41), 100, 1000):
                for share in (0, 5, 50, 100):
                    a, place = p.put(data(kind, n, share, rng)), q.at + 64
                    for _ in range(2):
                        out = []
                        for lib in libs:
                            q.put(b"")
                            blocks.value = 0
                            r = function(lib, name)(a, n, place, threshold(kind), 2 * n + 8)
                            out.append((r, q.all()))
                        self.assertEqual(*out, (name, n, share))
                        if name == "branchless":  # writes one element behind the last one
                            break
                        place = q.at + q.size - r * size if name not in ("filter", "escape", "latin1") else place  # those get a slice that is longer than what they write
                    ran += blocks.value
            self.assertGreater(ran, 200, name)
        seed, ran = rng.randbytes(4096), 0
        for n in (*range(0, 70), 257, 1000):
            for distance in (1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 1000, 4096):
                out = []
                for lib in libs:
                    q.put(b"")
                    ctypes.memmove(q.at + 100, seed, 4096)
                    blocks.value = 0
                    out.append((function(lib, "again")(q.at + 100, n, 0, distance, 0), q.all()))
                self.assertEqual(*out, (n, distance))
                ran += blocks.value
        self.assertGreater(ran, 200)


class Refused(unittest.TestCase):
    def test_loops_that_are_none_of_these(self):
        kept = "  br i1 %k, label %yes, label %back\nyes:\n"
        back = "  %c1 = add nuw i64 %c, 1\n  br label %back\nback:\n  %cn = phi i64 [ %c, %loop ], [ %c1, %yes ]"
        small = "  %tt = trunc i64 %t to i8\n  %k = icmp ult i8 %x, %tt\n"
        some = {
            # where the cursor is decides what is written, what is read, or who is kept
            "value": (shape("value", CURSOR, element(8) + small + kept + "  %y = trunc i64 %c to i8\n" + put(8, "%y") + back), "depends on where it writes"),
            "table": (shape("table", CURSOR, element(8) + "  %z = zext i8 %x to i64\n" + element(8, "y", "%p", "%z") + "  %tt = trunc i64 %t to i8\n  %k = icmp ult i8 %y, %tt\n" + kept + put(8, "%x") + back), "data decides about an address"),
            # the data can end the loop
            "until": (shape("until", CURSOR, element(8) + "  %zero = icmp eq i8 %x, 0\n  br i1 %zero, label %end0, label %on\non:\n" + small + kept + put(8, "%x") + back.replace("[ %c, %loop ]", "[ %c, %on ]"), blocks="end0:\n  ret i64 %c\n"), "data can end the loop"),
            "eight": (shape("eight", CURSOR, element(64) + "  %k = icmp ult i64 %x, %t\n" + kept + put(64, "%x") + back), "some turns write nothing"),
            "backward": (shape("backward", CURSOR, "  %r = xor i64 %i, -1\n  %rn = add i64 %n, %r\n" + element(8, at="%rn") + small + kept + put(8, "%x") + back), "forward"),
            "volatile": (keep(8, "volatile").replace("store i8", "store volatile i8"), ""),
            "atomic": (keep(8, "atomic").replace("store i8 %x, ptr %o, align 1", "store atomic i8 %x, ptr %o monotonic, align 1"), ""),
            "calls": (shape("calls", CURSOR, element(8) + small + kept + "  call void @other()\n" + put(8, "%x") + back), ""),
            "float": (shape("float", [*CURSOR, ("f", "double", "0.0", "%fn")], element(8) + "  %fn = fadd double %f, 1.0\n" + small + kept + put(8, "%x") + back), "floating-point"),
            "plain": (shape("plain", [], element(8) + put(8, "%x", "%i"), "  ret i64 %n", back="loop"), "keeps step"),
        }
        text = module(*[f for f, _ in some.values()], "declare void @other()\n")
        _, survey = look("refused", text)
        (m,) = kernels.survey(survey)
        said = {x["function"]: x.get("why") for x in m["loops"]}
        for name, (_, want) in some.items():
            with self.subTest(loop=name):
                self.assertTrue(said.get(name, "not even looked at"), "this was taken for a loop with a cursor")
                self.assertIn(want, said.get(name, want))
        self.assertEqual(m["turns"], {})

    def test_functions_that_forbid_it(self):
        text = module(keep(8, "no.avx2"), copies()["match"]).replace('"target-cpu"="x86-64-v3"', '"target-cpu"="x86-64"')
        self.assertEqual(list(kernels.survey(look("old", text)[1])), [])

    def test_a_plan_that_says_otherwise(self):
        found, _, folder = planned("otherwise", module(keep(8), expansions()["escape"], copies()["match"], copies()["records"]))
        self.assertEqual({x["action"] for x in lowered(folder, found)[1]}, {"lowered"})
        param = lambda **new: lambda e: e["params"].update(new)  # noqa: E731
        for change, why in ((param(turn_sha256="0" * 64), "not the one that was proved"), (lambda e: e["params"]["dynout"].update(mode="other"), "another kind"), (lambda e: e.update(ir_sha256="0" * 64), "another one")):
            now, log = lowered(folder, found, change)
            with self.subTest(why=why):
                self.assertEqual({x["action"] for x in log}, {"skipped"})
                self.assertTrue(all(why in x["why"] for x in log), log)
                self.assertNotRegex(now, r"(?m)^evis\.")
        cursors = [c for c in found if c.function in ("keep8", "escape")]
        for lanes in (0, 1, 4, 5, 64, -8):
            now, log = lowered(folder, cursors, param(lanes=lanes, width=lanes))
            self.assertEqual({(x["action"], x["why"]) for x in log}, {("skipped", "no such number of lanes")}, lanes)


class Spoiled(unittest.TestCase):
    """Proofs that have to fail"""

    @classmethod
    def setUpClass(cls):
        loops = every_cursor()
        contracts, survey = look("spoiled", module(*loops.values(), *copies().values(), fresh_room(32), ALLOC))
        cls.contracts = {planner.key(c)[0]: c for c in schema.load(contracts, check=False).contracts if c["kind"] == "loop"}
        (m,) = kernels.survey(survey)
        cls.loops = {x["function"]: (x, m["turns"].get(x.get("turn"))) for x in m["loops"]}
        cls.codes, cls.text, cls.path = dynout_proofs.compiled(m["blocks"]), m["blocks"].read_text(), m["blocks"]

    def spoiled(self, name, change, contract=None):
        x, t = self.loops[name]
        about, text = json.loads(json.dumps(x["about"])), json.loads(t["text"])
        for d in (about, text):
            change(d)
        return dynout_proofs.check(self.contracts[contract or name], about, json.dumps(text))

    def test_a_turn_with_something_wrong_in_it(self):
        self.assertIsNone(self.spoiled("keep8", lambda d: None)[1])

        def when(d):  # every turn is said to be a usual one
            n = len(d["nodes"])
            d["nodes"].append({"op": "const", "w": 1, "a": [], "c": ["1"]})
            d["when"] = n
        first = lambda k, **new: lambda d: d[k][0].update(new)  # noqa: E731
        for name, change in (("keep8", when), ("escape", when), ("keep8", lambda d: d.update(scribbles=True)), ("scribble8", lambda d: d.update(scribbles=False)), ("keep8", first("cursors", unit=2)), ("keep8", first("cursors", unit=-1)),
                             ("escape", first("cursors", most=2)), ("escape", first("cursors", step=2)), ("utf16", first("cursors", most=2)), ("room8", lambda d: d.update(room=[])), ("escape.room", lambda d: d.update(room=[])),
                             ("escape.room", first("room", most=1)), ("keep8", lambda d: d.update(count=[])), ("keep16", first("streams", lo=1)), ("keep16", first("streams", stride=1)), ("keep8", lambda d: d["out"].update(stride=2)),
                             ("wide2", lambda d: d["elements"][0].__setitem__(0, 1)), ("rgba", lambda d: d["elements"].pop()), ("rgba", lambda d: d["elements"].reverse()), ("keep8", lambda d: d.update(cursors=[])),
                             ("escape", lambda d: d.update(mode="compact")), ("match", lambda d: d.update(distance=d["out"]["root"]))):
            facts, why = self.spoiled(name, change)
            with self.subTest(loop=name, change=change.__code__.co_consts):
                self.assertIsNone(facts)
                self.assertTrue(why)

    def test_the_turn_of_another_loop(self):
        nothing = lambda d: None  # noqa: E731
        for claim, contract in (("keep8", "ask8"), ("keep8", "scribble8"), ("scribble8", "keep8"), ("keep8", "room8"), ("keep8", "switch8"), ("letters8", "keep8"), ("escape", "latin1"), ("latin1", "escape"), ("keep16", "left16"), ("rgba", "twice")):
            facts, why = self.spoiled(claim, nothing, contract)
            with self.subTest(claim=claim, contract=contract):
                self.assertEqual(facts is None, (claim, contract) != ("keep8", "ask8"), why)  # these two differ in what `ask` says alone, and that is for the entrance

    def entrance(self, name, old, new, slack=False, lanes=None):
        """(queries of the conditions in front as they are, and with something else in their IR)"""
        x, t = self.loops[name]
        b = next(b for b in t["blocks"] if isinstance(b, dict))
        spec = b["entrance_slack" if slack else "entrance"]
        body = re.search(rf"^define i64 @{spec['name']}\(.*?^}}", self.text, re.M | re.S)[0]
        self.assertEqual(len(re.findall(old, body)), 1, (old, body))
        path = fresh(f"entrance-{name}-{abs(hash((old, new, slack)))}") / "e.ll"
        path.write_text(self.text.replace(body, re.sub(old, new, body)))
        turn = dynout_proofs.turn_of(t["text"])
        return [list(dynout_proofs.entrance_queries(turn, spec, proofs.functions(p)[spec["name"]], slack)) for p in (self.path, path)]

    def test_conditions_that_are_not_enough(self):
        for name, slack, old, new, what in (
                ("keep8", False, r"icmp uge i64 (%\d+), 16", r"icmp uge i64 \1, 15", "at least one block"),        # one turn too few for a block
                ("escape.room", False, r"sub i64 (%\d+), 22", r"sub i64 \1, 21", "room"),                          # the last turn of a block finds no room
                ("ask8", False, r"icmp uge i64 (%\d+), (%\d+)(?=\n  %\d+ = and i1 %\d+, %\d+\n  %\d+ = sub )", r"icmp ne i64 \1, \2", "apart"),  # input and output may overlap
                ("ask8", False, r"icmp ule i64 (%\d+), 4611686018427387904", r"icmp ule i64 \1, -1", "apart"),        # the output may lie on what has not been read yet
                ("fresh32", True, r"mul i64 (%\d+), 4(?=[^\0]*icmp ule)", r"mul i64 \1, 4\n  %none = add i64 0, 0", None),  # nothing wrong
        ):
            good, bad = self.entrance(name, old, new, slack)
            with self.subTest(loop=name, what=what):
                self.assertEqual(answers(good), PROVED)
                if what:
                    self.assertEqual(answers([q for q in bad if q[0].startswith(what)]), SPOILED)
                    self.assertEqual(answers([q for q in bad if not q[0].startswith(what)]), PROVED)
                else:
                    self.assertEqual(answers(bad), PROVED)

    def test_slack_that_is_not_there(self):
        body = next(b for b in self.loops["fresh32"][1]["blocks"] if isinstance(b, dict))["entrance_slack"]
        text = re.search(rf"^define i64 @{body['name']}\(.*?^}}", self.text, re.M | re.S)[0]
        compares = re.findall(r"  (%\d+) = icmp ule i64 .*\n", text)
        self.assertEqual(len(compares), 2)  # the cursor lies in the memory, and what is written fits behind it
        for x in compares:
            _, bad = self.entrance("fresh32", rf"  {x} = icmp ule i64 .*", f"  {x} = icmp eq i64 0, 0", True)
            self.assertEqual(answers([q for q in bad if q[0] == "slack"]), SPOILED)

    def spec(self, name, lanes=None):
        x, t = self.loops[name]
        b = next(b for b in t["blocks"] if isinstance(b, dict) and lanes in (None, b["lanes"]))
        return dynout_proofs.turn_of(t["text"]), b, self.codes[b["name"]]

    def test_the_block_of_another_loop(self):
        for one, other, ask in (("keep16", "left16", dynout_proofs.front_queries), ("keep32", "scribble32", dynout_proofs.front_queries), ("escape", "latin1", dynout_proofs.expand_queries)):
            turn, spec, code = self.spec(one)
            self.assertEqual(answers(ask(turn, spec, code)), PROVED)
            with self.subTest(one=one, other=other):
                try:
                    said = answers(ask(turn, spec, self.spec(other)[2]))
                except solver.Reject:
                    said = "refused"
                self.assertIn(said, (SPOILED, "refused"))

    def test_the_wide_copy(self):
        kernel, before, after = dynout_proofs.wide_copy()
        code = lambda k, a=before, b=after: elf.assemble("copy", a + k + b)[0]  # noqa: E731
        self.assertEqual(answers(dynout_proofs.wide_queries(code(kernel))), PROVED)
        for old, new in (("lea rcx, [rdx - 32]", "lea rcx, [rdx - 30]"), ("[rsi + rdx - 16]", "[rsi + rdx - 15]"), ("jb 3f", "jb 4f"), ("mov dword ptr [rdi], eax", "mov dword ptr [rdi], ecx")):
            self.assertEqual(kernel.count(old), 1)
            with self.subTest(old=old):
                try:
                    said = answers(dynout_proofs.wide_queries(code(kernel.replace(old, new))))
                except solver.Reject:
                    said = "refused"
                self.assertNotEqual(said, PROVED)
        for a, b in ((before.replace("push rcx", "nop"), after), (before, after.replace("pop rcx\n    pop rax", "pop rax\n    pop rcx")), (before, after.replace("vzeroupper", "nop"))):
            with self.assertRaises(solver.Reject):
                dynout_proofs.wide_queries(code(kernel, a, b))


def witnesses():
    """Loops for which this engine once did something else than they do, or had a proof for something else. See `Witnesses`."""
    small = "  %tt = trunc i64 %t to i8\n  %k = icmp ult i8 %x, %tt\n"
    kept = "  br i1 %k, label %yes, label %back\nyes:\n"
    back = "  %c1 = add nuw i64 %c, 1\n  br label %back\nback:\n  %cn = phi i64 [ %c, %loop ], [ %c1, %yes ]"
    either = "  br i1 %k, label %yes, label %no\nno:\n  %i2 = mul i64 %i, 2\n  %i3 = add i64 %i2, 4096\n" + put(8, "%x", "%i3", k="r") + "  br label %back\nyes:\n" + put(8, "%x") + back.replace("[ %c, %loop ]", "[ %c, %no ]")
    grow = ("fast:\n{}  %c1 = add nuw i64 %c, {}\n  br label %back\nslow:\n{}  %c3 = add nuw i64 %c, {}\n  br label %back\nback:\n  %cn = phi i64 [ %c1, %fast ], [ %c3, %slow ]")
    words = lambda way, n: "".join(f"  %{way}{j} = add nuw i64 %c, {4 * j}\n  %o{way}{j} = getelementptr inbounds i8, ptr %q, i64 %{way}{j}\n  store i32 %x, ptr %o{way}{j}, align 1\n" for j in range(n))  # noqa: E731
    passes = lambda name, first: f"""define i64 @{name}(ptr noalias noundef %p, i64 noundef %n, ptr noalias noundef %q, i64 noundef %t, i64 noundef %cap) #0 {{
entry:
  %buf = alloca [64 x i32], align 4
  %some = icmp ne i64 %n, 0
  br i1 %some, label %outer, label %{first}
outer:
  %pass = phi i64 [ 0, %entry ], [ 1, %again ]
  %is.first = icmp eq i64 %pass, 0
  %lim = select i1 %is.first, i64 %n, i64 %cap
  br label %loop
loop:
  %i = phi i64 [ 0, %outer ], [ %next, %back ]
  %c = phi i64 [ 0, %outer ], [ %cn, %back ]
{element(32)}  %tt = trunc i64 %t to i32
  %k = icmp ult i32 %x, %tt
{kept}{put(32, "%x", array="%buf")}{back}
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %lim
  br i1 %more, label %loop, label %after
after:
  br i1 %is.first, label %again, label %end
again:
  br label %outer
none:
  ret i64 0
end:
  %at12 = getelementptr inbounds i32, ptr %buf, i64 12
  %r = load i32, ptr %at12, align 4
  %rr = zext i32 %r to i64
  ret i64 %rr
}}
"""  # noqa: E731
    return {
        # P0-1: q[c] is written before p[i] is read, and they may be the same byte
        "late.scribble": shape("late.scribble", CURSOR, put(8, "99") + element(8) + "  %k = icmp ne i8 %x, 99\n  %kk = zext i1 %k to i64\n  %cn = add nuw i64 %c, %kk", back="loop", alias=""),
        "late.keep": shape("late.keep", CURSOR, element(8) + small + kept + put(8, "77") + "  %y = load i8, ptr %ax, align 1\n  store i8 %y, ptr %o, align 1\n" + back, alias=""),
        # P0-2: the second pass finds in %buf what the first one has left there. In `circle` LLVM sees no loop around the filter
        "passes": passes("passes", "none"), "circle": passes("circle", "again").replace("[ 1, %again ]", "[ %which, %again ]").replace("again:\n", "again:\n  %which = phi i64 [ 0, %entry ], [ 1, %after ]\n").replace("%is.first, i64 %n,", "%is.first, i64 40,"),
        # P0-4: the output is made of %q, and its address is that of %p
        "number": shape("number", CURSOR, element(8, array="%q") + small + kept + "  %pi = ptrtoint ptr %p to i64\n  %qi = ptrtoint ptr %q to i64\n  %far = sub i64 %pi, %qi\n  %at = add i64 %far, %c\n" + put(8, "%x", "%at") + back),
        "pointer": shape("pointer", CURSOR, element(8) + small + kept + "  %qi = ptrtoint ptr %q to i64\n  %at = add i64 %qi, %c\n  %o = inttoptr i64 %at to ptr\n  store i8 %x, ptr %o, align 1\n" + back),
        # P0-5: a promise that only makes poison, and a freeze of what may have no value
        "promise": keep(8, "promise").replace("i64 noundef %t", "i64 %t"),
        "frozen": keep(8, "frozen").replace("  %tt = ", "  %f = freeze i8 %x\n  %tt = ").replace("icmp ult i8 %x", "icmp ult i8 %f"),
        "no.value": shape("no.value", CURSOR, element(8) + small + "  %tx = trunc i64 %t to i8\n  %s = shl i8 %x, %tx\n  %f = freeze i8 %s\n" + kept + put(8, "%f") + back),
        # P0-6: what is not kept goes somewhere else
        "rejected": shape("rejected", CURSOR, element(8) + small + either),
        # P0-7: the cursor and the number of the turn are not the same
        "in.place": shape("in.place", CURSOR, element(8) + small + kept + put(8, "%x", "%i") + back),
        "two.places": shape("two.places", CURSOR, element(8) + small + kept + put(8, "-86", k="1") + put(8, "%x", "%i") + back),
        # P0-8: a cursor that moves by 16, or by 20
        "words": shape("words", CURSOR, element(32) + "  %tt = trunc i64 %t to i32\n  %k = icmp eq i32 %x, %tt\n  br i1 %k, label %slow, label %fast\n" + grow.format(words("f", 4), 16, words("s", 5), 20)),
        # P1: a switch with two edges to the loop
        "switch.in": keep(8, "switch.in").replace("  %some = icmp ne i64 %n, 0\n  br i1 %some, label %loop, label %none\n", "  switch i64 %n, label %loop [\n    i64 0, label %none\n    i64 77, label %loop\n  ]\n").replace("%entry ]", "%entry ], [ BEGIN, %entry ]"),
    }


def begun_twice(text):
    """The phis of a loop that is entered over two edges name the block in front twice, with the same value"""
    return re.sub(r"\[ (\S+), %entry \], \[ BEGIN, %entry \]", r"[ \1, %entry ], [ \1, %entry ]", text)


class Witnesses(unittest.TestCase):
    """The findings of the review of 2026-12-24, each with a loop that shows it"""

    @classmethod
    def setUpClass(cls):
        loops = {k: begun_twice(v) for k, v in witnesses().items()}
        cls.text, _ = module(keep(8), fresh_room(32), *loops.values(), ALLOC, MEMCPY), shared()
        cls.found, rows, cls.folder = planned("witnesses", cls.text)
        cls.rows = {r["function"]: r for r in rows}
        cls.contracts = {planner.key(c)[0]: c for c in schema.load(cls.folder / "contracts", check=False).contracts if c["kind"] == "loop"}
        (m,) = kernels.survey(cls.folder / "survey/dynout")
        cls.path, cls.loops = m["blocks"], {x["function"]: (x, m["turns"].get(x.get("turn"))) for x in m["loops"]}
        cls.now, cls.log = lowered(cls.folder, cls.found)
        cls.libs = library(cls.folder, "scalar", cls.text, "verify"), library(cls.folder, "fast", counted(cls.now))
        cls.blocks = ctypes.c_int64.in_dll(cls.libs[1], "blocks")

    def claimed(self, name, contract=None, change=lambda c, d: None):
        """What `check` says to the turn of one loop and the contract of another"""
        x, t = self.loops[name]
        about, text, c = json.loads(json.dumps(x["about"])), json.loads(t["text"]), json.loads(json.dumps(self.contracts[contract or name]))
        for d in (about, text):
            change(c, d)
        return dynout_proofs.check(c, about, json.dumps(text))

    def same(self, name, begin, memory, *args):
        """How many fast blocks ran, if both libraries do the same"""
        out = []
        for lib in self.libs:
            begin()
            self.blocks.value = 0
            out.append((function(lib, name)(*args), memory.all()))
        self.assertEqual(*out, (name, args[1:]))
        return self.blocks.value

    def test_all_that_is_planned_is_lowered(self):
        self.assertEqual([x for x in self.log if x["action"] != "lowered"], [])

    def test_p01_reads_after_it_writes(self):
        a = Arena(2)
        for name in ("late.scribble", "late.keep"):
            self.assertEqual(self.rows[name]["why"], "")
            ran = 0
            for far in (0, 1, -1, -8, 64, -64, 300, -300):
                for data_ in (bytes([1] + [99] * 40), bytes(range(1, 101)), bytes([99, 5] * 60)):
                    ran += (blocks := self.same(name, lambda: a.put(data_, 1000), a, p := a.at + a.size - 1000 - len(data_), len(data_), p + far, 100, 0))  # noqa: B023
                    self.assertEqual(blocks > 0, abs(far) >= len(data_), (name, far))
            self.assertGreater(ran, 10)
            facts, why = self.claimed(name, change=lambda c, d: d.update(rereads=False))
            self.assertIsNone(facts)
            self.assertIn("after writing", why)
        self.assertIsNone(self.claimed("keep8", change=lambda c, d: d.update(rereads=True))[1])  # costs a wider question in front, and is not wrong

    def test_p02_a_loop_that_is_reached_again(self):
        p = Arena(1)
        for name in ("passes", "circle"):
            self.assertEqual((self.rows[name]["why"], self.rows[name]["slack"]), ("", False), name)
            xs = [i if i % 2 else 1000 for i in range(64)]
            at = p.put(packed(xs, 32))
            self.assertGreater(self.same(name, lambda: None, p, at, 40, 0, 100, 25), 0)
            self.assertEqual(function(self.libs[1], name)(at, 40, 0, 100, 25), 25)  # element 12, which only the first pass writes

    def test_p03_no_memory(self):
        end, p, q = ctypes.c_void_p.in_dll(shared(), "arena_end"), Arena(1), Arena(1)
        self.assertTrue(self.rows["fresh32"]["slack"])
        at = p.put(packed([200] * 32, 32))
        end.value = 4 * 32  # so 32 elements are at address 0
        self.assertEqual(self.same("fresh32", lambda: q.put(b""), q, at, 32, q.at, 100, 32), 0)
        x, t = self.loops["fresh32"]
        spec = next(b for b in t["blocks"] if isinstance(b, dict))["entrance_slack"]
        body, turn = proofs.functions(self.path)[spec["name"]], dynout_proofs.turn_of(t["text"])
        bad, n = re.subn(r"icmp ne i64 (%\d+), 0", r"icmp ne i64 \1, 1", body)
        self.assertEqual(n, 1)
        self.assertEqual([answers([q for q in dynout_proofs.entrance_queries(turn, spec, b, True) if q[0] == "memory"]) for b in (body, bad)], [PROVED, SPOILED])

    def test_p04_numbers_and_pointers(self):
        self.assertIn("inttoptr", self.loops["pointer"][0].get("why", ""))
        x, _ = self.loops["number"]
        self.assertEqual([s["ask"] for s in x["about"]["streams"]], [True])
        self.assertEqual(self.rows["number"]["why"], "")
        fast, a = self.now[self.now.index("@number("):].split("\n}\n")[0], Arena(1)
        self.assertNotRegex(fast, r"getelementptr i8, ptr %p\b")  # %p has nothing to do with these addresses
        for far in (1, 5, -1, 200):
            blocks = self.same("number", lambda: a.put(bytes(range(100)), 1000), a, a.at + a.size - 1100 + far, 100, a.at + a.size - 1100, 90, 0)  # noqa: B023
            self.assertEqual(blocks > 0, far in (-1, 200))

    def test_p05_undef_and_poison(self):
        def promised(c, d):
            (x,) = [x for x in c["live_ins"] if x["kind"] == "argument" and x["arg"] == 3]
            self.assertFalse(x["noundef"])
            x["range"] = ["0", "100"]
        self.assertEqual(self.rows["promise"]["why"], "")  # the plugin leaves out a range that only makes poison. Nobody has to rely on that
        facts, why = self.claimed("promise", change=promised)
        self.assertIsNone(facts)
        self.assertRegex(why, r"undef or poison: live-in \d+ has range without noundef")
        self.assertIn("a freeze of", self.loops["no.value"][0].get("why", ""))

        def unmarked(c, d):
            for n in c["body"]["nodes"]:
                if "maybe_undef" in n.get("f", ()):
                    n["f"] = [f for f in n["f"] if f != "maybe_undef"]
        facts, why = self.claimed("frozen", change=unmarked)
        self.assertIsNone(facts)
        self.assertIn("is not marked", why)
        for block in re.findall(r"^evis\.fast\d*:.*?(?=^\S)", self.now, re.M | re.S):  # each load of the fast loops is frozen, and nobody uses it before
            loads = [x for x, at in re.findall(r"(%\S+) = load <\d+ x i\d+>, ptr (%\S+),", block) if not re.search(rf"{re.escape(at)} = .*@evis\.", block)]  # but those of our own tables
            self.assertTrue(loads, block)
            for x in loads:
                self.assertEqual(len(re.findall(rf"{re.escape(x)}\b", block)), 2, block)
                self.assertRegex(block, rf"= freeze <\d+ x i\d+> {re.escape(x)}\n")

    def test_p06_what_is_not_kept(self):
        facts, why = self.claimed("keep8", "rejected")
        self.assertIsNone(facts)
        self.assertIn("does not mention", why)

    def test_p07_cursor_and_turn(self):
        def counts(c, d):  # says that the output begins where the counter stands
            root = d["nodes"][d["out"]["root"]]
            root["a"] = [d["slots"][0]["first"] if a == d["cursors"][0]["first"] else a for a in root["a"]]
        for contract, change, want in (("in.place", counts, "does not follow a cursor"), ("in.place", lambda c, d: None, "does not mention"), ("two.places", counts, "does not follow a cursor"), ("two.places", lambda c, d: None, "does not mention")):
            facts, why = self.claimed("keep8", contract, change)
            with self.subTest(contract=contract, want=want):
                self.assertIsNone(facts)
                self.assertIn(want, why)

    def test_p08_a_long_step(self):
        self.assertIsNone(self.claimed("words")[1])
        x, t = self.loops["words"]
        self.assertEqual([(c["step"], c["most"]) for c in x["about"]["cursors"]], [(16, 20)])
        with verify.one_builder():
            check = dynout_proofs.Check(self.contracts["words"], x["about"], t["text"])
            below = lambda n: check.sure(check.b.ult(check.j, check.b.const(64, n)))  # noqa: E731
            self.assertEqual([below(n) for n in (8 * dynout_proofs.MOST, dynout_proofs.farthest(16, 20))], [False, True])
        spec = next(b for b in t["blocks"] if isinstance(b, dict))["entrance"]
        every = lambda: list(dynout_proofs.entrance_queries(dynout_proofs.turn_of(t["text"]), spec, proofs.functions(self.path)[spec["name"]]))  # noqa: E731
        ask = lambda: [q for q in every() if q[0] == "cursors"]  # noqa: E731
        self.assertEqual((len(ask()), answers(every())), (1, PROVED))
        with mock.patch.object(dynout_proofs, "farthest", lambda step, most: 8 * dynout_proofs.MOST):  # what was taken for granted before
            self.assertEqual(answers(ask()), SPOILED)
        self.assertIsNone(self.claimed("words", change=lambda c, d: d["cursors"][0].update(most=65))[0])

    def test_two_edges_to_the_loop(self):
        p, q = Arena(1), Arena(1)
        self.assertEqual(self.rows["switch.in"]["why"], "")
        for n in (77, 100):
            self.assertGreater(self.same("switch.in", lambda: q.put(b""), q, p.put(bytes(range(n))), n, q.at, 50, 0), 0)  # noqa: B023


class Mutants(unittest.TestCase):
    """VC-5: four mistakes. Both solvers have to find an example that shows each of them."""

    @classmethod
    def setUpClass(cls):
        _, survey = look("mutants", module(keep(8), keep(16), keep(32), expansions()["escape"], copies()["match"]))
        (cls.m,) = kernels.survey(survey)
        cls.text, cls.codes = cls.m["blocks"].read_text(), dynout_proofs.compiled(cls.m["blocks"])

    def changed(self, name, old, new):
        """The machine code of a sample with another line in its IR"""
        body = re.search(rf"^define \w+ @{name}\(.*?^}}", self.text, re.M | re.S)[0]
        self.assertEqual(len(re.findall(old, body, re.M)), 1, (old, body))
        return dynout_proofs.assembled(self.text.replace(body, re.sub(old, new, body, flags=re.M)).encode(), [name])[name]

    def units(self):
        return [(n, int(k[1]), int(k[2]), code) for n, code in self.codes.items() if (k := re.match(r"pare_dynout_compact_([124])_([01])_", n))]

    def test_1_two_numbers_of_the_table_change_places(self):
        for name, size, half, code in self.units():
            at = code.index(dynout_proofs.table(size)) + 0x5A * 8 * size
            row = code[at:at + 8 * size]
            bad = code[:at] + row[size:2 * size] + row[:size] + row[2 * size:] + code[at + 8 * size:]
            with self.subTest(name=name):
                self.assertEqual(answers(dynout_proofs.unit_queries(size, half, code, False, [0x5A])), PROVED)
                wrong = [q for q in dynout_proofs.unit_queries(size, half, bad, False, [0x5A]) if "element 0" in q[0] or "element 1" in q[0]]
                self.assertEqual([answers([q]) for q in wrong], [SPOILED] * 2)
                self.assertEqual(answers(dynout_proofs.unit_queries(size, half, bad, False, [0x59, 0x5B])), PROVED)
                with self.assertRaises(solver.Reject):
                    dynout_proofs.unit(name, bad)

    def test_2_a_byte_behind_the_last_element(self):
        for name, size, half, code in self.units():
            bad = self.changed(name, r"^  ret i64 (%\d+)$", rf"  %far = mul i64 \1, {size}\n  %spoil = getelementptr i8, ptr %1, i64 %far\n  store i8 0, ptr %spoil, align 1\n  ret i64 \1")
            for m in (0, 1, 0x5A, 0xFE, 0xFF):
                with self.subTest(name=name, mask=m):
                    (wrong,) = [q for q in dynout_proofs.unit_queries(size, half, bad, False, [m]) if "nothing else" in q[0]]
                    self.assertEqual(answers([wrong]), SPOILED)
                    self.assertEqual(answers([q for q in dynout_proofs.unit_queries(size, half, bad, False, [m]) if "nothing else" not in q[0]]), PROVED)

    def test_3_the_first_byte_is_written_before_the_question(self):
        (x,) = [x for x in self.m["loops"] if x["function"] == "escape"]
        t = self.m["turns"][x["turn"]]
        turn, spec = dynout_proofs.turn_of(t["text"]), next(b for b in t["blocks"] if b["lanes"] == 8)
        self.assertEqual(answers(dynout_proofs.expand_queries(turn, spec, self.codes[spec["name"]])), PROVED)
        bad = self.changed(spec["name"], r"^  (%\d+) = load <8 x i8>, ptr %2, align 1$", r"  \1 = load <8 x i8>, ptr %2, align 1\n  %early = extractelement <8 x i8> \1, i64 0\n  store i8 %early, ptr %1, align 1")
        wrong = [q for q in dynout_proofs.expand_queries(turn, spec, bad) if "nothing written" in q[0]]
        self.assertEqual([answers([q]) for q in wrong], [SPOILED])

    def test_4_two_moves_for_a_distance_of_8(self):
        (name,) = [n for n in self.codes if n.startswith("pare_dynout_pair_loop_")]
        one = lambda code, far: dynout_proofs.pair_queries("loop", code, [24], [far], rest=False)  # noqa: E731
        self.assertEqual(answers(one(self.codes[name], 8)), PROVED)
        bad = self.changed(name, r"^  (%\d+) = icmp ule i64 (%\d+), (%\d+)\n(  %\d+ = and i1 %\d+, \1\n  br i1 %\d+, label %evis.near)", r"  \1 = icmp ule i64 \2, -1\n\4")
        wrong = [q for q in one(bad, 8) if "copied" in q[0]]
        self.assertEqual([answers([q]) for q in wrong], [SPOILED])
        self.assertEqual(answers(one(bad, 24)), PROVED)


class Sources(unittest.TestCase):
    def test_the_wide_copy_is_the_one_of_the_parsers(self):
        text = (PLUGIN / "evis/evis_seq_kernels.inc").read_text()
        (theirs,) = re.findall(r'kParserCopy\[\] = R"pare\((.*?)\)pare"', text, re.S)
        self.assertEqual(dynout_proofs.wide_copy()[0].split(), theirs.split())

    def test_the_tables(self):
        text = module(keep(8), keep(16), keep(32))
        _, survey = look("tables", text)
        (m,) = kernels.survey(survey)
        ir = m["blocks"].read_text()
        self.assertIn("@evis.compact.1 = private unnamed_addr constant [2048 x i8]", ir)
        self.assertIn("@evis.compact.2 = private unnamed_addr constant [4096 x i8]", ir)
        self.assertIn("@evis.compact.4 = private unnamed_addr constant [2048 x i32]", ir)
        for name, code in dynout_proofs.compiled(m["blocks"]).items():
            if k := dynout_proofs.UNIT.fullmatch(name):
                self.assertIn(dynout_proofs.table(int(k[2])), code)


class Sanitized(unittest.TestCase):
    """The plugin with ASan and UBSan looks at all loops and lowers them, and does the same as without"""

    def test_nothing_to_complain_about(self):
        loops = {**every_cursor(), **copies()}
        text = module(*loops.values(), fresh_room(32), ALLOC)
        found, _, folder = planned("sane", text, longest=256)
        plain, _ = lowered(folder, found)
        (plan,), so = folder.glob("plan*.json"), evis(sanitize=True)
        env = {"LD_PRELOAD": " ".join(run(["gcc", f"-print-file-name={x}"]).stdout.strip() for x in ("libasan.so", "libubsan.so")), "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0", "UBSAN_OPTIONS": "print_stacktrace=1"}
        (folder / "sane").mkdir()
        for passes, out, more in (("evis-vec-kernels", folder / "nothing.ll", {"EVIS_SURVEY": folder / "sane"}), ("evis-vec-kernels,verify", folder / "sane.ll", {"EVIS_PLAN": plan, "EVIS_LOG": folder / "sane.log"})):
            r = llvm("opt", f"-load-pass-plugin={so}", f"-passes={passes}", "-S", folder / "in.ll", "-o", out, env={**env, **more})
            self.assertNotIn("runtime error", r.stderr)
            self.assertNotIn("AddressSanitizer", r.stderr)
        self.assertEqual((folder / "sane.ll").read_text(), plain)
        self.assertEqual([json.loads(x)["action"] for x in (folder / "sane.log").read_text().splitlines()], ["lowered"] * len(found))
        same = [[f.read_bytes() for f in sorted((folder / d / "dynout").iterdir())] for d in ("survey", "sane")]
        self.assertEqual(same[0], same[1])


class Plans(unittest.TestCase):
    def test_what_is_planned_and_what_is_not(self):
        text = module(*every_cursor().values(), *copies().values())
        found, rows, _ = planned("plans", text, None)
        why = {r["function"]: r["why"] for r in rows if r["why"]}
        self.assertEqual(why, {"rgba": "LLVM vectorizes this loop itself", "twice": "LLVM vectorizes this loop itself", **dict.fromkeys(("match", "strangers"), "areas that may overlap: only with --copies")})
        for c in found:
            mode, least = c.params["dynout"]["mode"], c.params["min"]
            self.assertEqual((c.engine, c.kind, c.plan_kind), ("evis_vec", "lanes", "vec_lanes"))
            if mode != "blocks":
                self.assertLess(c.cost.kernel_uops_per_turn, c.cost.scalar_uops_per_turn)
                self.assertEqual(least, c.params["lanes"] * (4 if mode == "expand" else 1))
        result = arbiter.arbitrate(found)
        self.assertGreater(len(result.accepted), 0)
        plan, _ = arbiter.make_plan(result, kernels.evis_digest(), "0" * 64)
        self.assertEqual(plan_schema.verify_plan(plan), (True, []))

    def test_command_line(self):
        contracts, survey = look("main", module(keep(32), copies()["match"]))
        plan = contracts.parent / "made.json"
        for more, n in (([], 1), (["--copies"], 2), (["--only", "match"], 0)):
            dynout_planner.main([str(contracts), str(survey.parent), str(plan), *more])
            self.assertEqual(plan_schema.verify_plan(json.loads(plan.read_text())), (True, []))
            self.assertEqual(len(json.loads(plan.read_text())["stage2_lowering"]), n)


TIMER = """#include <stdint.h>
#include <stddef.h>
#include <time.h>
typedef int64_t (*loop)(void *, size_t, void *, uint64_t, uint64_t);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
double calls(loop f, uint64_t (*r)[5], size_t m, int64_t *sum) {
  const double begin = now();
  int64_t s = 0;
  for (size_t i = 0; i < m; ++i)
    s += f((void *)r[i][0], r[i][1], (void *)r[i][2], r[i][3], r[i][4]);
  *sum = s;
  return now() - begin;
}
"""


class Times(unittest.TestCase):
    """LLVM -O3 alone against -O3 behind Engine A. The bounds are far from what is measured (docs/wave_g_t3_dynout_report.md): this finds a kernel that has become
    useless, not one that has become a little slower."""

    @classmethod
    def setUpClass(cls):
        cls.text = module(keep(8), keep(32), expansions()["escape"], *copies().values(), fresh_room(32), ALLOC)
        found, _, d = planned("times", cls.text)
        ours = shared()
        cls.libs = library(d, "o3", cls.text), library(d, "fast", lowered(d, found)[0])
        (d / "timer.c").write_text(TIMER)
        run(["cc", "-O2", "-shared", "-fPIC", d / "timer.c", "-o", d / "timer.so"])
        cls.calls = ctypes.CDLL(str(d / "timer.so")).calls
        cls.calls.restype, cls.calls.argtypes = ctypes.c_double, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64)]
        cls.p, cls.q, cls.room = Arena(256), Arena(256), Arena(64)
        ctypes.c_void_p.in_dll(ours, "arena_end").value = cls.room.at + cls.room.size

    def compare(self, name, rows, what):
        table, fs = (ctypes.c_uint64 * (5 * len(rows)))(*[x % 2**64 for r in rows for x in r]), [ctypes.cast(getattr(lib, name), ctypes.c_void_p) for lib in self.libs]
        best, sums = [1e18, 1e18], [0, 0]
        for _ in range(40):  # in turns, and the least of each counts: other work on this machine only makes it slower
            for k, f in enumerate(fs):
                s = ctypes.c_int64()
                best[k], sums[k] = min(best[k], self.calls(f, table, len(rows), s)), s.value
        self.assertEqual(*sums)
        print(f"  {name:8} {what:34} {best[0] / len(rows):9.1f} ns -> {best[1] / len(rows):9.1f} ns  {best[0] / best[1]:5.2f}x", flush=True)
        return best[0] / best[1]

    def rows(self, name, n, share):
        rng, at, out = random.Random(n + share), self.p.at, []
        for _ in range(max(1, 65536 // n)):
            d = data(name, n, share, rng)
            ctypes.memmove(at, d, len(d))
            out.append((at, n, self.q.at, threshold(name), n))
            at += len(d)
        return out

    def test_filters(self):
        for name in ("keep8", "keep32", "fresh32"):
            for n, share, least in ((16, 50, 0.6), (4096, 5, 0.5), (4096, 50, 3), (4096, 95, 0.7)):
                self.assertGreater(self.compare(name, self.rows(name, n, share), f"{n} elements, {share}% kept"), least)

    def test_expansions(self):
        for n, share, least in ((16, 0, 0.6), (64, 0, 1.2), (4096, 0, 3), (4096, 10, 0.6), (4096, 50, 0.7)):
            self.assertGreater(self.compare("escape", self.rows("escape", n, share), f"{n} elements, {share}% unusual"), least)

    def test_short_matches(self):
        rng = random.Random(1)
        for low, high, near, far, least in ((1, 8, 32, 4096, 0.6), (4, 16, 1, 32, 0.6), (16, 32, 32, 4096, 1.1), (4, 64, 32, 4096, 0.9), (32, 64, 1, 32, 0.5), (1000, 1001, 1, 16, 2)):
            to, rows = self.q.at + 8192, []
            for _ in range(500):
                n = rng.randrange(low, high)
                rows.append((0, n, to, rng.randrange(near, far), 0))
                to += n
            self.assertGreater(self.compare("match", rows, f"{low}..{high - 1} bytes from {near}..{far - 1} away"), least)

    def test_short_blocks(self):
        rng, rows = random.Random(2), Arena()
        for low, high, least in ((1, 16, 0.6), (16, 32, 1.2), (1, 64, 0.8), (64, 256, 0.7)):
            some, at = [], rows.at
            for _ in range(16):
                d = b"".join(x.to_bytes(8, "little") for _ in range(32) for x in (rng.randrange(60000), rng.randrange(low, high)))
                ctypes.memmove(at, d, len(d))
                some.append((at, 32, self.q.at, self.p.at, 0))
                at += len(d)
            self.assertGreater(self.compare("records", some, f"32 blocks of {low}..{high - 1} bytes"), least)


if __name__ == "__main__":
    unittest.main()
