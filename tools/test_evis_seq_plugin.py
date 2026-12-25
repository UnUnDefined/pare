#!/usr/bin/env python3
"""Engine B of libevis.so (llvm-plugin/evis/evis_seq*.cpp) without the rest of the plugin.

    python3 -B tools/test_evis_seq_plugin.py [Class ...]

    Sources   the four files compile alone without a warning, include what they may, and need nothing but LLVM and the core
    Kernels   what EvisSeqKernelsPass emits: accepted by LLVM, in COMDATs, and right on random input beside pages without access
    Loops     every kind of seq_* in a loop of its own: same results as LLVM's own code, and what must be left alone is
    Together  crc32c, scan, two states of a parser and a growing buffer in one function, by default<O3> and by lto<O3>
    Crc       sliced tables, tables with padding beside them, reads of 4 and 8 bytes, both bit orders
    Apart     searches and folds in functions with several loops: they stand in functions of their own
    Gate      the 8 copies in front of a gate, no counter, "gate": "preheader", kernels out of line
    Surveys   files, digests of old plans, and that a survey changes nothing

The engine is linked with a small plugin (GLUE below) that does what evis_plugin.cpp will do: find all loops and loads first, then lower. The core
comes from llvm-plugin/evis/evis_common.cpp and its neighbours. While they do not exist, from $EVIS_SEQ_TEST_CORE, or from core_stub.cpp in
target/e1-seq-test, which is in no commit. Without any of them only `Sources` runs.

With EVIS_SEQ_TEST_ASAN=1 the engine is built with ASan and UBSan and LLVM runs with them.

Run it behind the gate: pare_slot.py --slots 1 -- python3 -B tools/test_evis_seq_plugin.py
"""
import concurrent.futures
import ctypes
import functools
import hashlib
import json
import mmap
import os
import random
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "llvm-plugin"
EVIS = PLUGIN / "evis"
HOME = ROOT / "target/e1-seq-test"
WORK = ROOT / os.environ.get("EVIS_SEQ_TEST_WORK", HOME)  # two runs at the same time need two of them
DEV = Path(os.environ.get("EVIS_LLVM_DEV", Path.home() / ".cache/pare-llvm-23.1-headers/rust-dev"))
UNITS = [f"evis/{n}.cpp" for n in ("evis_seq", "evis_seq_byterun", "evis_seq_lower", "evis_seq_parsers", "evis_seq_vec_prefix", "evis_seq_subset_scan", "evis_seq_varint", "evis_seq_bitbuf", "evis_seq_limbs_unrolled")]
JOBS = max(1, min(4, int(os.environ.get("EVIS_WORKERS") or os.environ.get("PARE_WORKERS") or 1)))
FULL = "raptorlake"  # has everything that a kernel can ask for
ASAN = os.environ.get("EVIS_SEQ_TEST_ASAN") == "1"
PAGE = 4096
U64, PTR = ctypes.c_uint64, ctypes.c_void_p


def run(cmd, env=None, ok=True, timeout=300, cwd=None):
    clear = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_", "E1_"))}
    r = subprocess.run([str(x) for x in cmd], env={**clear, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout, cwd=cwd)
    if ok and r.returncode:
        raise RuntimeError(f"{' '.join(str(x) for x in cmd)[:400]}\nexited with {r.returncode}\n{r.stderr[-4000:]}")
    return r


def folder(name):
    d = WORK / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    return d


@functools.lru_cache(None)
def sysroot():
    return Path(run(["rustc", "--print", "sysroot"]).stdout.strip())


# -- the plugin of this test ---------------------------------------------------------------------------------------------

GLUE = r"""
#include "evis_seq.h"
#include "evis_digests.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Vectorize/LoopVectorize.h"
#include <cstdlib>
using namespace llvm;
using namespace evis;
__attribute__((weak)) const char *evis::evisSeqKernelDigest() { return "0000000000000000000000000000000000000000000000000000000000000000"; }
namespace {
std::string env(const char *N) { const char *V = std::getenv(N); return V ? V : ""; }
FunctionPassManager polish(PassBuilder &PB, OptimizationLevel L) {
  FunctionPassManager P = PB.buildFunctionSimplificationPipeline(L, ThinOrFullLTOPhase::None);
  P.addPass(LoopVectorizePass());
  return P;
}
const json::Array &plan() {
  static const json::Array A = [] {
    std::string Path = env("E1_PLAN");
    if (Path.empty()) return json::Array();
    auto Text = MemoryBuffer::getFile(Path);
    auto V = json::parse((*Text)->getBuffer());
    if (!V) report_fatal_error("no JSON in E1_PLAN");
    return *V->getAsArray();
  }();
  return A;
}
struct Task { LoweringEntry E; BasicBlock *Header = nullptr; SmallVector<LoadInst *, 4> Loads; };

bool holds(const Loop &L, int64_t C, StringRef Table) {
  if (C < 0 && Table.empty()) return true;
  for (BasicBlock *B : L.blocks())
    for (Instruction &I : *B)
      for (Value *V : I.operands()) {
        if (auto *K = dyn_cast<ConstantInt>(V); K && C >= 0 && K->getBitWidth() <= 64 && int64_t(K->getZExtValue()) == C) return true;
        if (!Table.empty() && isa<GlobalVariable>(V) && V->getName().contains(Table)) return true;
      }
  return false;
}

// "header": number of a block, or else the first innermost loop, or the first with the number "holds" or the table "holds_table". "loads": ["block:n"], or [n] for the n-th
// load of the loop.
bool find(Function &F, Task &T) {
  DominatorTree DT(F);
  LoopInfo LI(DT);
  std::vector<BasicBlock *> All;
  for (BasicBlock &B : F) All.push_back(&B);
  const int64_t Header = T.E.paramInt("header", -1);
  for (size_t I = 0; I < All.size() && !T.Header; ++I)
    if (Header >= 0 ? int64_t(I) == Header : LI.isLoopHeader(All[I]) && LI.getLoopFor(All[I])->isInnermost() && holds(*LI.getLoopFor(All[I]), T.E.paramInt("holds", -1), T.E.paramStr("holds_table"))) T.Header = All[I];
  Loop *L = T.Header ? LI.getLoopFor(T.Header) : nullptr;
  if (!L || L->getHeader() != T.Header) return false;
  std::vector<LoadInst *> Mine;
  for (BasicBlock *B : All)
    if (L->contains(B))
      for (Instruction &I : *B) if (auto *X = dyn_cast<LoadInst>(&I)) Mine.push_back(X);
  if (const json::Value *V = T.E.Params.get("loads"))
    for (const json::Value &X : *V->getAsArray()) {
      if (auto N = X.getAsInteger()) { T.Loads.push_back(size_t(*N) < Mine.size() ? Mine[*N] : nullptr); continue; }
      auto [B, K] = X.getAsString()->split(':');
      int Block = std::stoi(B.str()), Left = std::stoi(K.str());
      LoadInst *R = nullptr;
      for (Instruction &I : *All[Block]) if (auto *Y = dyn_cast<LoadInst>(&I); Y && !Left--) R = Y;
      T.Loads.push_back(R);
    }
  return true;
}
void said(const Function &F, const LoweringEntry &E, StringRef Why) {
  JsonLog::write(env("E1_LOG"), json::Object{{"function", F.getName()}, {"id", E.Id}, {"kind", E.Kind}, {"action", Why.empty() ? "lowered" : "skipped"}, {"why", Why}});
}
bool lower(Function &F, FunctionAnalysisManager &FAM, FunctionPassManager &Polish) {
  if (F.isDeclaration()) return false;
  std::vector<std::unique_ptr<Task>> Todo;
  for (const json::Value &V : plan()) {
    const json::Object &O = *V.getAsObject();
    if (O.getString("function").value_or("") != F.getName()) continue;
    auto T = std::make_unique<Task>();
    T->E.Kind = O.getString("kind")->str(), T->E.Function = F.getName().str(), T->E.Id = O.getString("id").value_or("").str(), T->E.Params = json::Object(O);
    if (find(F, *T)) Todo.push_back(std::move(T)); else said(F, T->E, "no such loop");
  }
  SmallPtrSet<const BasicBlock *, 4> Claimed;
  for (auto &T : Todo) Claimed.insert(T->Header);
  bool Changed = false;
  for (size_t I = 0; I < Todo.size(); ++I) {
    Task &T = *Todo[I];
    if (!T.Header) continue; // was in a group
    const TargetFeatures &Has = TargetFeatures::of(F);
    bool Did = false;
    {
      DominatorTree DT(F);
      LoopInfo LI(DT);
      Loop &L = *LI.getLoopFor(T.Header);
      AAResults &AA = FAM.getResult<AAManager>(F);
      if (T.E.Kind == "seq_parser_run") {
        std::vector<const LoweringEntry *> Group;
        BasicBlock *H = T.Header;
        for (size_t J = I; J < Todo.size(); ++J)
          if (Todo[J]->Header == H && Todo[J]->E.Kind == T.E.Kind && Todo[J]->Loads == T.Loads) Group.push_back(&Todo[J]->E), Todo[J]->Header = nullptr;
        std::vector<std::string> Why(Group.size());
        Did = seq::lowerParserRunGroup(F, L, DT, LI, Has, AA, T.Loads.empty() ? nullptr : T.Loads[0], Group, Why);
        for (size_t J = 0; J < Group.size(); ++J) said(F, *Group[J], Why[J]);
      } else {
        LoopSite S(F, L, DT, LI, Has, &AA, nullptr, &T.E, T.Loads);
        Did = seq::lowerSingle(S, T.E, FAM, &Polish);
        said(F, T.E, Did ? std::string() : S.Why.empty() ? std::string("no reason given") : S.Why);
      }
    }
    if (Did) { FAM.invalidate(F, PreservedAnalyses::none()); Changed = true; }
  }
  if (seq::tryOptInVecPrefix(F, FAM, Polish, Claimed)) { FAM.invalidate(F, PreservedAnalyses::none()); Changed = true; }
  if (verifyFunction(F, &errs())) report_fatal_error("broken IR");
  return Changed;
}
void surveys(Module &M, FunctionAnalysisManager &FAM, FunctionPassManager &Polish, StringRef Hook) {
  const std::string Lower = env("E1_SURVEY_LOWER"), Parsers = env("E1_SURVEY_PARSERS"), Vec = env("E1_SURVEY_VEC");
  FunctionFingerprint FP(M);
  if (!Lower.empty()) seq::surveyLowerModule(M, FP, Hook, Lower);
  if (!Parsers.empty()) seq::surveyParsersModule(M, FAM, FP, Hook, Parsers);
  std::vector<Function *> All;
  for (Function &F : M) All.push_back(&F);
  if (!Vec.empty()) for (Function *F : All) seq::surveyVecPrefixFunction(*F, FAM, Polish, Vec);
}
void dump(Module &M) {
  if (std::string P = env("E1_DUMP"); !P.empty()) {
    std::error_code EC;
    raw_fd_ostream OS(P, EC);
    M.print(OS, nullptr);
  }
}
struct Whole : PassInfoMixin<Whole> {
  FunctionPassManager Polish;
  explicit Whole(FunctionPassManager P) : Polish(std::move(P)) {}
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    auto &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    dump(M);
    surveys(M, FAM, Polish, HookOptimizerEarly);
    std::vector<Function *> All;
    for (Function &F : M) All.push_back(&F);
    bool Changed = false;
    for (Function *F : All) Changed |= lower(*F, FAM, Polish);
    if (verifyModule(M, &errs())) report_fatal_error("broken module");
    if (!Changed) return PreservedAnalyses::all();
    PreservedAnalyses PA;
    PA.preserveSet<AllAnalysesOn<Function>>();
    PA.preserve<FunctionAnalysisManagerModuleProxy>();
    return PA;
  }
};
// Fat LTO: one function at a time, the survey is written at the end.
struct Link { bool On = false; seq::SeqSurvey S; std::unique_ptr<FunctionFingerprint> FP; };
struct Tables : PassInfoMixin<Tables> {
  std::shared_ptr<Link> K;
  explicit Tables(std::shared_ptr<Link> K) : K(std::move(K)) {}
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) { K->FP = std::make_unique<FunctionFingerprint>(M); K->S.tables(M); return PreservedAnalyses::all(); }
};
struct One : PassInfoMixin<One> {
  std::shared_ptr<Link> K;
  std::shared_ptr<FunctionPassManager> Polish;
  One(std::shared_ptr<Link> K, FunctionPassManager P) : K(std::move(K)), Polish(std::make_shared<FunctionPassManager>(std::move(P))) {}
  static bool isRequired() { return true; }
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &FAM) {
    if (!env("E1_SURVEY_LOWER").empty()) K->S.lower(F, *K->FP);
    if (!env("E1_SURVEY_PARSERS").empty()) K->S.parsers(F, FAM, *K->FP);
    return lower(F, FAM, *Polish) ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};
struct Flush : PassInfoMixin<Flush> {
  std::shared_ptr<Link> K;
  explicit Flush(std::shared_ptr<Link> K) : K(std::move(K)) {}
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    K->S.write(M, HookVectorizerStart, env("E1_SURVEY_LOWER"), env("E1_SURVEY_PARSERS"));
    K->FP.reset();
    if (verifyModule(M, &errs())) report_fatal_error("broken module");
    return PreservedAnalyses::all();
  }
};
} // namespace
extern "C" LLVM_ATTRIBUTE_VISIBILITY_DEFAULT PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "evis_seq_test", LLVM_VERSION_STRING, [](PassBuilder &PB) {
    auto K = std::make_shared<Link>();
    PB.registerPipelineParsingCallback([&PB](StringRef Name, ModulePassManager &MPM, ArrayRef<PassBuilder::PipelineElement>) {
      if (Name == "evis-seq-kernels") MPM.addPass(seq::EvisSeqKernelsPass());
      else if (Name == "e1-lower") MPM.addPass(Whole(polish(PB, OptimizationLevel::O3)));
      else return false;
      return true;
    });
    PB.registerOptimizerEarlyEPCallback([&PB](ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
      if (L != OptimizationLevel::O0 && Phase == ThinOrFullLTOPhase::None) MPM.addPass(Whole(polish(PB, L)));
    });
    PB.registerFullLinkTimeOptimizationEarlyEPCallback([K](ModulePassManager &MPM, OptimizationLevel) { K->On = true; MPM.addPass(Tables(K)); });
    PB.registerVectorizerStartEPCallback([K, &PB](FunctionPassManager &FPM, OptimizationLevel L) {
      if (std::exchange(K->On, false)) FPM.addPass(One(K, polish(PB, L)));
    });
    PB.registerFullLinkTimeOptimizationLastEPCallback([K](ModulePassManager &MPM, OptimizationLevel) { MPM.addPass(Flush(K)); });
  }};
}
"""


def core():
    """The .cpp files of the shared core, or nothing."""
    if own := os.environ.get("EVIS_SEQ_TEST_CORE"):
        p = Path(own).resolve()
        return sorted(p.glob("*.cpp")) if p.is_dir() else [p]
    real = [EVIS / f"{n}.cpp" for n in ("evis_common", "evis_loop_utils", "evis_plan", "evis_digests")]
    if all(x.exists() for x in real[:2]):
        return [x for x in real if x.exists()]
    stub = HOME / "core_stub.cpp"
    return [stub] if stub.exists() else []


@functools.lru_cache(None)
def flags():
    """Those of build_evis.sh, read from it, so that there is one list."""
    text = (PLUGIN / "build_evis.sh").read_text()
    listed = re.search(r"^FLAGS=\((.*?)\)$", text, re.M | re.S).group(1).split()
    if ASAN:
        listed += re.search(r"^  SAN=\((.*?)\)$", text, re.M).group(1).split()
    pch = Path(run(["bash", PLUGIN / "build_evis.sh", "--pch-only"], {"SANITIZE": int(ASAN)}).stdout.split()[-1])
    pch = pch.with_suffix("") if pch.suffix == ".gch" else pch
    return [*listed, "-include", str(pch), "-Winvalid-pch", "-Wno-error=invalid-pch", "-isystem", str(DEV / "include"), f"-I{EVIS}", f"-I{PLUGIN}"]


def stamp(*what):
    h = hashlib.sha256(json.dumps([str(x) for x in flags()]).encode())
    for p in [*sorted(EVIS.glob("*.h")), *EVIS.glob("*.inc"), PLUGIN / "include/evis_pch.h", *what]:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:20]


def compiled(source):
    """The object of one file, from target/e1-seq-test/obj if nothing has changed."""
    source = Path(source)
    out = HOME / "obj" / f"{source.stem}-{stamp(source)}.o"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        new = out.with_suffix(f".{os.getpid()}")
        ghosts = ["-Wno-maybe-uninitialized"] if ASAN and not source.name.startswith("evis_seq") else []  # g++ 13 sees some in IRBuilder.h
        r = run(["g++", *flags(), *ghosts, "-c", source, "-o", new])
        if r.stderr.strip():
            raise RuntimeError(f"{source.name}: {r.stderr[:2000]}")
        new.rename(out)
    return out


@functools.lru_cache(None)
def objects():
    """(those of the engine, those of the core, the glue)"""
    glue = HOME / "glue.cpp"
    WORK.mkdir(parents=True, exist_ok=True)
    HOME.mkdir(parents=True, exist_ok=True)
    if not glue.exists() or glue.read_text() != GLUE:
        glue.write_text(GLUE)
    shared = core()
    with concurrent.futures.ThreadPoolExecutor(JOBS) as pool:
        done = list(pool.map(compiled, [*(PLUGIN / u for u in UNITS), *shared, glue]))
    return done[:len(UNITS)], done[len(UNITS):-1], done[-1]


def shared_library(name, objs):
    so = HOME / f"{name}-{hashlib.sha256(' '.join(map(str, objs)).encode()).hexdigest()[:16]}.so"
    if not so.exists():
        lib = sysroot() / "lib"
        run(["g++", "-shared", *(["-fsanitize=address,undefined"] if ASAN else []), *objs, "-o", f"{so}.{os.getpid()}", f"-Wl,-rpath,{lib}", next(iter(sorted(lib.glob("libLLVM.so*"))))])
        Path(f"{so}.{os.getpid()}").rename(so)
    return so


@functools.lru_cache(None)
def plugin():
    if not core():
        raise unittest.SkipTest("no core yet: neither llvm-plugin/evis/evis_common.cpp nor target/e1-seq-test/core_stub.cpp")
    mine, shared, glue = objects()
    return shared_library("harness", [*mine, *shared, glue])


# -- running LLVM --------------------------------------------------------------------------------------------------------

def tool(name, *args, env=None, ok=True):
    env = {"LD_LIBRARY_PATH": sysroot() / "lib", **(env or {})}
    if ASAN and name == "opt":  # rustc's libLLVM has an `operator new` of its own, so what one side allocates and the other frees looks wrong
        env |= {"LD_PRELOAD": " ".join(run(["gcc", f"-print-file-name={x}"]).stdout.strip() for x in ("libasan.so", "libubsan.so")), "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0", "UBSAN_OPTIONS": "print_stacktrace=1"}
    r = run([DEV / "bin" / name, *args], env, ok)
    if "runtime error:" in r.stderr:
        raise RuntimeError(r.stderr[:3000])
    return r


def opt(source, out, passes, cpu=FULL, env=None, ok=True):
    return tool("opt", f"-load-pass-plugin={plugin()}", f"-passes={passes}", f"-mcpu={cpu}", source, "-o", out, *(["-S"] if str(out).endswith(".ll") else []), env=env, ok=ok)


def raw(d, name, source):
    """Rust as LLVM IR in front of all passes. The processor is taken out of it, so that -mcpu decides."""
    (d / f"{name}.rs").write_text(source)
    run(["rustc", "--edition=2021", "--crate-type=lib", f"--crate-name={name}", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "-Cno-prepopulate-passes", "--cap-lints=allow",
         "--emit=llvm-ir", d / f"{name}.rs", "-o", d / f"{name}.raw.ll"])
    text = re.sub(r' "target-cpu"="[^"]*"', "", (d / f"{name}.raw.ll").read_text())
    (d / f"{name}.ll").write_text(text)
    return d / f"{name}.ll"


SHIM = """
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
struct Buf { uint64_t cap; void *at; uint64_t len; };
int grown;
void grow4(struct Buf *v) { uint64_t c = v->cap ? 2 * v->cap : 4; v->at = realloc(v->at, 4 * c); v->cap = c; ++grown; }
"""


def linked(d, name, modules, cpu=FULL, extra=""):
    """A library of these modules."""
    objs = []
    for i, m in enumerate(modules):
        objs.append(d / f"{name}{i}.o")
        tool("llc", "-O3", f"-mcpu={cpu}", "-relocation-model=pic", "-filetype=obj", m, "-o", objs[-1])
    (d / f"{name}.c").write_text(SHIM + extra)
    run(["gcc", "-O1", "-w", "-mavx2", "-shared", "-fPIC", d / f"{name}.c", *objs, "-o", d / f"{name}.so"])
    return d / f"{name}.so"


def built(d, source, name, entries=(), cpu=FULL, env=None, lto=False, extra=""):
    """(library, id or function -> (action, why), IR behind all passes). lto: "whole", both steps as a link does them. "link", only the second one,
    on the module as it is before a vectorizer or unroller has seen it."""
    env = dict(env or {})
    if entries:
        (d / f"{name}.plan").write_text(json.dumps([{**e, "id": e.get("id", f"{e['function']}#{i}")} for i, e in enumerate(entries)]))
        env["E1_PLAN"] = d / f"{name}.plan"
    log = env["E1_LOG"] = d / f"{name}.log"
    log.unlink(missing_ok=True)
    out = d / f"{name}.ll2.ll"
    if lto:
        if lto == "link":
            opt(source, d / f"{name}.pre.bc", "default<O3>", cpu, {"E1_DUMP": d / f"{name}.early.ll"})
            opt(d / f"{name}.early.ll", d / f"{name}.pre.bc", "verify", cpu)
        else:
            opt(source, d / f"{name}.pre.bc", "lto-pre-link<O3>", cpu)
        opt(d / f"{name}.pre.bc", out, "lto<O3>", cpu, env)
    else:
        opt(source, out, "default<O3>", cpu, env)
    tool("opt", "-passes=verify", "-disable-output", out)
    said = {x["id"]: (x["action"], x["why"]) for x in map(json.loads, log.read_text().splitlines())} if log.exists() else {}
    return linked(d, name, [out], cpu, extra), said, out.read_text()


def body(ir, name):
    """The text of one function."""
    m = re.search(rf"^define [^\n]*@{re.escape(name)}\(.*?^}}", ir, re.M | re.S)
    if not m:
        raise AssertionError(f"no function {name}")
    return m.group(0)


# -- memory between pages without access ----------------------------------------------------------------------------------

LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.mmap.restype, LIBC.mmap.argtypes = PTR, [PTR, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
LIBC.mprotect.argtypes = [PTR, ctypes.c_size_t, ctypes.c_int]


class Arena:
    def __init__(self, pages=4):
        self.size = pages * PAGE
        at = LIBC.mmap(None, self.size + 2 * PAGE, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
        self.lo, self.hi = at + PAGE, at + PAGE + self.size
        if LIBC.mprotect(self.lo, self.size, mmap.PROT_READ | mmap.PROT_WRITE):
            raise OSError("mprotect")


class Buf(ctypes.Structure):
    _fields_ = [("cap", U64), ("at", PTR), ("len", U64)]


def spots(a, n, k):
    """Up to the page behind, from the page in front, somewhere, over a border of pages."""
    return [a.hi - n, a.lo, min(a.lo + k % 64, a.hi - n), min(max(a.lo + PAGE - n // 2, a.lo), a.hi - n)][k % 4]


def texts(rng, n, usual=b"abcdefgh 0123", special=b'"\\,;\n<'):
    for q in (0, 0.02, 0.3):
        yield bytes(rng.choice(special) if rng.random() < q else rng.choice(usual) for _ in range(n))
    if n:
        x = bytearray(rng.choice(usual) for _ in range(n))
        x[rng.randrange(n)] = rng.choice(special)
        yield bytes(x)
    yield rng.randbytes(n)


LENGTHS = [*range(0, 72), 95, 96, 97, 127, 128, 129, 200, 255, 256, 257, 511, 513, 1000, 4000]


class Same:
    """Two libraries, called with the same memory."""

    def __init__(self, plain, other):
        self.libs, self.src, self.dst, self.count = (ctypes.CDLL(str(plain)), ctypes.CDLL(str(other))), Arena(), Arena(), 0

    def call(self, name, args, *before, result=U64, buf=None):
        """before: (address, bytes) put there in front of each call. Compared: the result, both arenas, and a growing buffer."""
        got = []
        for lib in self.libs:
            ctypes.memset(self.dst.lo, 0xA5, self.dst.size)
            for at, data in before:
                ctypes.memmove(at, data, len(data))
            f, more = getattr(lib, name), []
            v = None
            if buf is not None:  # (capacity, length)
                v = Buf(0, None, 0)
                while v.cap < buf[0]:
                    lib.grow4(ctypes.byref(v))
                if v.cap:
                    ctypes.memset(v.at, 0x5A, 4 * v.cap)
                v.len = min(buf[1], v.cap)
                more = [ctypes.byref(v)]
            f.restype, f.argtypes = result, None
            r = f(*(U64(a) for a in args), *more)
            got.append((r, ctypes.string_at(self.dst.lo, self.dst.size), ctypes.string_at(self.src.lo, self.src.size), v and (v.len, v.cap, ctypes.string_at(v.at, 4 * v.len) if v.len else b"")))
        self.count += 1
        if got[0] != got[1]:
            raise AssertionError(f"{name}{args}: {got[0][0]} by LLVM, {got[1][0]} lowered, other memory: {[a != b for a, b in zip(*got)]}")
        return got[0][0]


# -- what a set of bytes is called ------------------------------------------------------------------------------------------

def tables(idle, nib=True):
    """(class, rows as hex) of a kernel that skips exactly these bytes, as the planners choose it. seq_scan has no class nib."""
    idle, same = frozenset(idle), lambda x: bytes([x]) * 16
    stops = sorted(set(range(256)) - idle)
    out = None
    if nib and 1 < len(stops) and stops[-1] < 128 and len({x & 15 for x in stops}) == len(stops):
        row = [(n + 1) & 15 for n in range(16)]
        for x in stops:
            row[x & 15] = x
        out = "nib", [bytes(row)]
    elif len(stops) <= 3:
        out = f"eq{len(stops)}", [same(x) for x in stops]
    elif stops == list(range(128, 256)):
        out = "sign", []
    else:
        first = [x for x in idle if (x - 1) % 256 not in idle]
        if len(first) == 1:
            out = "range", [same(first[0]), same(len(idle) - 1)]
        else:
            upper = {x in idle for x in range(128, 256)}
            want = idle if upper == {False} else set(stops)
            row = lambda half: bytes(sum(1 << h for h in range(8) if 16 * (h + 8 * half) + lo in want) for lo in range(16))  # noqa: E731
            rows = [row(0), bytes(1 << (h & 7) for h in range(16)), same(15), same(0)]
            out = ("low", rows) if upper == {True} else ("high", rows) if upper == {False} else ("full", rows + [row(1), same(128)])
    return out[0], [r.hex() for r in out[1]]


def skips(name, rows, b):
    """The same the other way round, from what the kernel computes."""
    if name == "nib":
        return (rows[0][b & 15] if b < 128 else 0) != b
    if name in ("low", "high", "full"):
        r = rows[0][b & 15] if b < 128 else rows[4][b & 15] if name == "full" else 0
        return bool(r & rows[1][b >> 4]) == (name == "high")
    if name == "range":
        return (b - rows[0][0]) % 256 <= rows[1][0]
    return b < 128 if name == "sign" else all(r[0] != b for r in rows)


def scans(function, idle, **more):
    name, rows = tables(idle, nib=False)
    return {"function": function, "kind": "seq_scan", "loads": [0], "class": name, "tables": rows, "min": 16, **more}


def but(stops):
    return set(range(256)) - set(stops)


# -- Sources -----------------------------------------------------------------------------------------------------------------

class Sources(unittest.TestCase):
    def test_1_all_files_compile_alone(self):
        """As the brief says it: build_evis.sh with -Wall -Wextra -Werror against the frozen headers and nothing else."""
        r = run(["bash", PLUGIN / "build_evis.sh", "--compile-only", *UNITS], {"EVIS_BUILD_JOBS": JOBS}, ok=False, cwd=PLUGIN)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        said = r.stdout + r.stderr
        self.assertNotIn("warning", said)
        for u in UNITS:
            self.assertRegex(said, rf"(?m)^ok .*{re.escape(u)}")

    def test_2_only_their_own_headers(self):
        for u in UNITS:
            text = (PLUGIN / u).read_text()
            mine = [x for x in re.findall(r'^\s*#include\s+"([^"]+)"', text, re.M) if not x.startswith("llvm/")]
            with self.subTest(u):
                self.assertLessEqual(set(mine), {"evis_seq.h", "evis_seq_byterun.h", "evis_seq_kernels.inc"})
                self.assertNotRegex(text, r'#include\s+[<"][^">]*\.cpp')
                self.assertNotIn("llvm/Support/CommandLine.h", text)
                self.assertNotRegex(text, r"\bgetenv\b|cl::opt")

    def test_3_the_frozen_files_are_as_they_were(self):
        """All that a compiler sees of them. A comment may say what a default is now, and Wave G has added lines to two of them: what was there still is, in the same order."""
        frozen = ["llvm-plugin/include/evis_pch.h", *(f"llvm-plugin/evis/{n}" for n in ("evis_common.h", "evis_digests.h", "evis_seq.h", "evis_seq_kernels.inc", "evis_vec.h", "evis_hints.h", "evis_contract.h"))]
        code = lambda text: [x for x in (re.sub(r"\s*//.*", "", line) for line in text.splitlines()) if x]  # noqa: E731
        for name in frozen:
            r = run(["git", "-C", ROOT, "show", f"wave-e0-headers-frozen:{name}"], ok=False)
            if r.returncode:
                self.skipTest("the tag wave-e0-headers-frozen is not here")
            now, before = code((ROOT / name).read_text()), code(r.stdout)
            if name.endswith(("/evis_seq.h", "/evis_vec.h")):
                rest = iter(now)
                self.assertEqual([x for x in before if x not in rest], [], name)  # `in` goes on from where it has found the last one
            else:
                self.assertEqual(now, before, name)

    def test_4_nothing_is_missing_but_the_core_and_llvm(self):
        """nm on the objects."""
        mine, shared, _ = objects()
        nm = lambda f, *how: {x.split()[-1]: x.split()[-2] for x in run(["nm", *how, f]).stdout.splitlines() if x.strip()}  # noqa: E731
        plain = lambda names: dict(zip(names, run(["c++filt", *names]).stdout.splitlines())) if names else {}  # noqa: E731
        defined, wanted = {}, set()
        for o in mine:
            for s, kind in nm(o, "--defined-only", "--extern-only").items():
                if kind not in "WVu":  # those are templates, of which the linker keeps one
                    self.assertNotIn(s, defined, "defined twice")
                    defined[s] = o.name
            wanted |= set(nm(o, "--undefined-only"))
        for s, name in plain(sorted(defined)).items():
            self.assertRegex(name, r"^(evis::seq::|evis::legacySeq(Lower|Parsers)Digest)", f"{defined[s]} has a name of its own outside")
        # evis_seq.h and evis_digests.h promise these
        have = " ".join(plain(sorted(defined)).values())
        for x in ("seq::lowerSingle(", "seq::lowerParserRunGroup(", "seq::tryOptInVecPrefix(", "seq::surveyLowerModule(", "seq::surveyParsersModule(", "seq::surveyVecPrefixFunction(", "seq::SeqSurvey::tables(",
                  "seq::SeqSurvey::lower(", "seq::SeqSurvey::parsers(", "seq::SeqSurvey::write(", "seq::EvisSeqKernelsPass::run(", "legacySeqLowerDigest", "legacySeqParsersDigest"):
            self.assertIn("evis::" + x, have)
        lib = next(iter(sorted((sysroot() / "lib").glob("libLLVM.so*"))))
        llvm = {x.split("@")[0] for x in nm(lib, "-D", "--defined-only")}
        system = set()
        for name in ("libstdc++.so.6", "libm.so.6", "libgcc_s.so.1", "libc.so.6"):
            at = run(["gcc", f"-print-file-name={name}"]).stdout.strip()
            system |= {x.split("@")[0] for x in nm(at, "-D", "--defined-only")}
        left = plain(sorted(wanted - set(defined) - llvm - system - {"_GLOBAL_OFFSET_TABLE_", "__dso_handle"}))
        outside = {s: n for s, n in left.items() if not re.match(r"(non-virtual thunk to |vtable for )?evis::(?!seq::)", n)}
        self.assertEqual(outside, {}, "neither LLVM, nor the core, nor the C++ library")
        self.assertGreater(len(left), 10)
        # Each of them has a declaration in the frozen headers, and if there is a core, a definition.
        declared = (EVIS / "evis_common.h").read_text() + (EVIS / "evis_digests.h").read_text()
        for n in left.values():
            word = n.split("(")[0].replace("[abi:cxx11]", "").split("::")[-1]
            self.assertIn(word, declared, n)
        if shared:
            got = set().union(*(nm(o, "--defined-only", "--extern-only") for o in shared))
            missing = {n for s, n in left.items() if s not in got and "evisSeqKernelDigest" not in n}
            self.assertEqual(missing, set(), "the core does not define these")


# -- Kernels -----------------------------------------------------------------------------------------------------------------

FOLDS = {"64:msb": (64, False, 0x42F0E1EBA9EA3693), "32:lsb": (32, True, 0xEDB88320), "64:lsb": (64, True, 0xC96C5795D7870F42), "16:msb": (16, False, 0x1021)}


def crc_step(width, lsb, poly, c, byte):
    """One byte, bit by bit. The polynomial of an lsb CRC is reflected."""
    if lsb:
        c ^= byte
        for _ in range(8):
            c = c >> 1 ^ (poly if c & 1 else 0)
        return c
    c ^= byte << (width - 8)
    for _ in range(8):
        c = (c << 1 ^ (poly if c >> (width - 1) & 1 else 0)) & (1 << width) - 1
    return c


def crc(spec, c, data):
    for x in data:
        c = crc_step(*spec, c, x)
    return c


@functools.lru_cache(None)
def kernels():
    d = folder("kernels")
    (d / "empty.ll").write_text('target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"\ntarget triple = "x86_64-unknown-linux-gnu"\n')
    asked = ",".join(f"{k}:{p:x}" for k, (_, _, p) in FOLDS.items())
    opt(d / "empty.ll", d / "kernels.ll", "evis-seq-kernels", env={"EVIS_KERNELS_EMIT": asked})
    tool("opt", "-passes=verify", "-disable-output", d / "kernels.ll")
    ir = (d / "kernels.ll").read_text()
    names = sorted(set(re.findall(r"^declare [^\n]*@(evis_seq_\w+)\(", ir, re.M)))
    # Hidden names are not for dlsym, so C hands out their addresses. `kept` calls one the way preserve_most promises it can be called.
    extra = "".join(f'extern char {n}[] __attribute__((visibility("hidden")));\n' for n in names)
    extra += "void *address(const char *n) {\n" + "".join(f'  if (!strcmp(n, "{n}")) return {n};\n' for n in names) + "  return 0;\n}\n"
    extra += """
#include <immintrin.h>
uint64_t with_rows(void *f, void *p, uint64_t n, const char *rows) {
  return ((uint64_t (*)(void *, uint64_t, __m256i, __m256i))f)(p, n, _mm256_loadu_si256((void *)rows), _mm256_loadu_si256((void *)(rows + 32)));
}
/* in: rax, rcx, rdx, rsi, rdi, r8, r9, r10, rbx, r12 to r15. out: the same behind the call */
void kept(void *f, uint64_t *r) {
  register void *g __asm__("r11") = f;
  __asm__ volatile("push rbp\\n push rbx\\n push r12\\n push r13\\n push r14\\n push r15\\n mov rbp, %0\\n"
    "mov rax,[rbp]\\n mov rcx,[rbp+8]\\n mov rdx,[rbp+16]\\n mov rsi,[rbp+24]\\n mov rdi,[rbp+32]\\n mov r8,[rbp+40]\\n mov r9,[rbp+48]\\n mov r10,[rbp+56]\\n mov rbx,[rbp+64]\\n mov r12,[rbp+72]\\n mov r13,[rbp+80]\\n mov r14,[rbp+88]\\n mov r15,[rbp+96]\\n"
    "call r11\\n"
    "mov [rbp],rax\\n mov [rbp+8],rcx\\n mov [rbp+16],rdx\\n mov [rbp+24],rsi\\n mov [rbp+32],rdi\\n mov [rbp+40],r8\\n mov [rbp+48],r9\\n mov [rbp+56],r10\\n mov [rbp+64],rbx\\n mov [rbp+72],r12\\n mov [rbp+80],r13\\n mov [rbp+88],r14\\n mov [rbp+96],r15\\n"
    "pop r15\\n pop r14\\n pop r13\\n pop r12\\n pop rbx\\n pop rbp\\n"
    : "+r"(r), "+r"(g) : : "rax","rcx","rdx","rsi","rdi","r8","r9","r10","memory","cc","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8");
}
"""
    # `kept` is in Intel syntax and must not lie on the red zone
    (d / "k.c").write_text(SHIM + extra)
    tool("llc", "-O3", f"-mcpu={FULL}", "-relocation-model=pic", "-filetype=obj", d / "kernels.ll", "-o", d / "k.o")
    run(["gcc", "-O1", "-w", "-mavx2", "-masm=intel", "-mno-red-zone", "-fomit-frame-pointer", "-shared", "-fPIC", d / "k.c", d / "k.o", "-o", d / "k.so"])
    lib = ctypes.CDLL(str(d / "k.so"))
    lib.address.restype, lib.address.argtypes = PTR, [ctypes.c_char_p]
    return {"dir": d, "ir": ir, "names": names, "lib": lib}


def kernel(prefix, result=U64, args=(PTR, U64)):
    """(function, address) of the only kernel with this name and a hash behind it"""
    k = kernels()
    name, = [n for n in k["names"] if re.fullmatch(prefix + "_[0-9a-f]{16}", n)]
    at = k["lib"].address(name.encode())
    return ctypes.CFUNCTYPE(result, *args)(at), at


def functions(ir, prefix):
    """name -> its text, without the number of its attributes"""
    return {m.group(1): re.sub(r" #\d+", "", m.group(0)) for m in re.finditer(rf"^define [^\n]*@({prefix}\w*)\(.*?^}}", ir, re.M | re.S)}


MIXED = lambda seed: bytes((53 * i + seed) & 255 for i in range(16))  # noqa: E731
BIT = bytes(1 << (i & 7) for i in range(16))
SAMPLES = {  # the tables that EvisSeqKernelsPass gives the kernels out of line, and that this test gives the others
    "eq1": [b'"' * 16], "eq2": [b'"' * 16, b"\\" * 16], "eq3": [b'"' * 16, b"\\" * 16, b"," * 16], "range": [b"a" * 16, bytes([25]) * 16], "sign": [],
    "nib": [bytes(34 if i == 2 else 92 if i == 12 else (i + 1) & 15 for i in range(16))],
    "low": [MIXED(7), BIT, b"\x0f" * 16, bytes(16)], "high": [MIXED(7), BIT, b"\x0f" * 16, bytes(16)], "full": [MIXED(7), BIT, b"\x0f" * 16, bytes(16), MIXED(100), b"\x80" * 16]}


class Kernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k, cls.a, cls.b = kernels(), Arena(), Arena()

    def test_all_are_there_in_comdats(self):
        ir, names = self.k["ir"], self.k["names"]
        kinds = sorted(re.sub("_[0-9a-f]{16}$", "", n) for n in names)
        old = ("low", "high", "full", "eq1", "eq2", "eq3", "range", "sign")
        self.assertEqual(kinds, sorted([*(f"evis_seq_scan_{c}" for c in old), *(f"evis_seq_run_{c}" for c in (*old, "nib", "rows")), "evis_seq_copy", "evis_seq_mul_acc",
                                        *(f"evis_seq_varint_{x}" for x in ("decode_u32", "decode_u64", "sum_add", "sum_xor"))]))
        asm = "\n".join(re.findall(r'^    "(.*)"$', ir[ir.index("module asm"):], re.M)).replace("\\22", '"')
        for n in names:
            self.assertRegex(asm, rf'\.section \.text\.{n},\s*"axG",@progbits,{n},comdat')
            self.assertRegex(asm, rf"\.weak {n}\b")
            self.assertRegex(asm, rf"\.hidden {n}\b")
        for n in ("pare_hex_decode", "pare_hex_encode", "pare_adler4", "pare_crc32c", "pare_crc32c_byte", "pare_rows", *(f"pare_bits_{x}" for x in ("toggle", "latch", "parity", "two", "three")),
                  *(f"pare_crc_{part}_{bits}_{k.replace(':', '')}_{p:x}" for k, (_, _, p) in FOLDS.items() for part in ("start", "block", "end") for bits in (128, 256))):
            self.assertIn(f"@{n}(", ir)
        seen = run(["readelf", "-gW", self.k["dir"] / "k.o"]).stdout
        for n in names:
            self.assertRegex(seen, rf"COMDAT group section \[\s*\d+\] `\.group' \[{n}\]")

    def test_those_in_llvm_ir_are_the_ones_that_were_proved(self):
        """tools/pare_opt_x86/proofs.py and tools/pare_opt_parsers/proofs.py compile what the old plugins emit and prove that. The same functions
        here, line for line, so the proofs are about these too."""
        old = [PLUGIN / f"pare_x86_{n}.cpp" for n in ("lower", "parsers")]
        if not all(x.exists() for x in old):
            self.skipTest("the old plugins are gone")
        with concurrent.futures.ThreadPoolExecutor(JOBS) as pool:
            objs = list(pool.map(compiled, old))
        d, before = self.k["dir"], {}
        for name, o, passes in zip(("lower", "parsers"), objs, ("pare-x86-kernels", "pare-parsers-kernels")):
            tool("opt", f"-load-pass-plugin={shared_library('old_' + name, [o])}", f"-passes={passes}", "-S", d / "empty.ll", "-o", d / f"old_{name}.ll",
                 env={"PARE_X86_KERNELS": ",".join(f"{k}:{p:x}" for k, (_, _, p) in FOLDS.items())})
            before.update(functions((d / f"old_{name}.ll").read_text(), "pare_"))
        now = functions(self.k["ir"], "pare_")
        self.assertGreaterEqual(len(now), 11 + 6 * len(FOLDS))
        self.assertEqual(sorted(now), sorted(before))
        self.assertEqual([n for n in now if now[n] != before[n]], [])

    def test_the_searches(self):
        rng, calls = random.Random(1), 0
        for name, rows in SAMPLES.items():
            idle = [b for b in range(256) if skips(name, rows, b)]
            stop = [b for b in range(256) if not skips(name, rows, b)]
            forms = [(kernel(f"evis_seq_run_{name}")[0], ())]
            if name != "nib":
                forms.append((kernel(f"evis_seq_scan_{name}", args=(PTR, U64, ctypes.c_char_p))[0], (b"".join(r * 2 for r in rows) or b"\0" * 32,)))
            for f, more in forms:
                for n in LENGTHS[1:]:
                    for k in range(4):
                        at = spots(self.a, n, k)
                        text = bytearray(rng.choice(idle) for _ in range(n))
                        want = n
                        if k:
                            want = rng.randrange(n)
                            text[want] = rng.choice(stop)
                        ctypes.memmove(at, bytes(text), n)
                        got = f(at, n, *more)
                        calls += 1
                        if got != want:
                            self.fail(f"{name}{' scan' if more else ''}: {got} instead of {want} of {n}")
        self.assertGreater(calls, 5000)

    def test_the_search_with_rows_made_at_run_time(self):
        """`pare_rows` makes them from a table, and evis_seq_run_rows takes them in ymm0 and ymm1."""
        rng, lib = random.Random(2), self.k["lib"]
        _, at = kernel("evis_seq_run_rows")
        lib.with_rows.restype, lib.with_rows.argtypes = U64, [PTR, PTR, U64, ctypes.c_char_p]
        lib.pare_rows.argtypes = [ctypes.c_char_p, ctypes.c_uint8, PTR]
        for _ in range(60):
            table = bytes(rng.choice((0, 0, 0, 1, 7)) for _ in range(256))
            out = ctypes.create_string_buffer(64)
            lib.pare_rows(table, 0, out)
            for n in (1, 31, 32, 33, 100, 700):
                p = spots(self.a, n, rng.randrange(4))
                text = bytes(rng.choice([b for b in range(256) if not table[b]]) if rng.random() < 0.99 else rng.randrange(256) for _ in range(n))
                ctypes.memmove(p, text, n)
                self.assertEqual(lib.with_rows(at, p, n, out.raw), next((i for i, x in enumerate(text) if table[x]), n))

    def test_the_copy(self):
        f, _ = kernel("evis_seq_copy", None, (PTR, PTR, U64))
        rng = random.Random(3)
        for n in range(4, 700):  # the gate never asks for less
            data = rng.randbytes(n)
            src, dst = spots(self.a, n, n), spots(self.b, n, n // 4)
            ctypes.memmove(src, data, n)
            ctypes.memset(self.b.lo, 0x77, self.b.size)
            f(dst, src, n)
            want = bytearray(b"\x77" * self.b.size)
            want[dst - self.b.lo:dst - self.b.lo + n] = data
            self.assertEqual(ctypes.string_at(self.b.lo, self.b.size), bytes(want), n)

    def test_kernels_out_of_line_give_all_registers_back(self):
        """What preserve_most promises: all general registers but r11 and the result."""
        self.k["lib"].kept.argtypes = [PTR, PTR]
        rng = random.Random(4)
        for name in (*(f"run_{c}" for c in SAMPLES), "run_rows", "copy"):
            _, at = kernel(f"evis_seq_{name}")
            for n in (4, 5, 33, 300):
                src, dst = self.a.hi - n, self.b.hi - n
                ctypes.memmove(src, bytes(n), n)
                r = (U64 * 13)(*(rng.getrandbits(64) for _ in range(13)))
                if name == "copy":
                    r[2], r[3], r[4] = n, src, dst
                else:
                    r[3], r[4] = n, src
                before = list(r)
                self.k["lib"].kept(at, r)
                first = 0 if name == "copy" else 1
                self.assertEqual(list(r)[first:], before[first:], name)

    def test_limbs(self):
        f, _ = kernel("evis_seq_mul_acc", args=(PTR, PTR, U64, U64, U64))
        rng, top = random.Random(5), 1 << 64
        for n in range(4, 60):
            for _ in range(4):
                pick = lambda: rng.choice((0, 1, top - 1, rng.getrandbits(64)))  # noqa: E731
                y, x, m, c = [pick() for _ in range(n)], [pick() for _ in range(n)], pick(), pick()
                Y, X = (U64 * n)(*y), (U64 * n)(*x)
                total = sum(v << 64 * i for i, v in enumerate(y)) + m * sum(v << 64 * i for i, v in enumerate(x)) + c
                carry = f(ctypes.addressof(Y), ctypes.addressof(X), m, n, c)
                self.assertEqual(sum(v << 64 * i for i, v in enumerate(Y)) + (carry << 64 * n), total)

    def test_the_folds(self):
        """start, block and end of each fold on 64 to 512 bytes, against a CRC that is computed bit by bit."""
        lib, rng = self.k["lib"], random.Random(6)
        for key, spec in FOLDS.items():
            width, size = spec[0], spec[0] // 8
            for bits in (128, 256):
                f = {}
                for part in ("start", "block", "end"):
                    f[part] = getattr(lib, f"pare_crc_{part}_{bits}_{key.replace(':', '')}_{spec[2]:x}")
                    f[part].argtypes, f[part].restype = [PTR, PTR], None
                for blocks in range(1, 9):
                    data, c = rng.randbytes(64 * blocks), rng.getrandbits(width)
                    lanes = ctypes.create_string_buffer(64)
                    f["start"](ctypes.create_string_buffer(data[:64] + c.to_bytes(size, "little"), 64 + size), lanes)
                    for i in range(1, blocks):
                        new = ctypes.create_string_buffer(64)
                        f["block"](ctypes.create_string_buffer(lanes.raw + data[64 * i:64 * i + 64], 128), new)
                        lanes = new
                    out = ctypes.create_string_buffer(size)
                    f["end"](lanes, out)
                    self.assertEqual(int.from_bytes(out.raw, "little"), crc(spec, c, data), (key, bits, blocks))


# -- Loops -------------------------------------------------------------------------------------------------------------------

LOOPS_RS = r"""
type P = *const u8; type M = *mut u8;
macro_rules! find { ($($name:ident $b:ident $stop:expr;)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name(p: P, n: usize) -> usize {
    let mut i = 0; while i < n { let $b = *p.add(i); if $stop { break } i += 1; } i })* } }
find! {
    find_eq1 b b == b'"'; find_eq2 b b == b'"' || b == b'\\'; find_eq3 b b == b'&' || b == b'<' || b == b'>';
    find_range b !(0x20..=0x7e).contains(&b); find_sign b b >= 0x80; find_low b matches!(b, 0..=0x1f | b'"' | b'\\' | 0x7f);
    find_high b !(b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    find_full b !(b.is_ascii_alphanumeric() || matches!(b, 0xc0..=0xd6 | 0xd8..=0xf6 | 0xf8..=0xff));
}
#[no_mangle] pub unsafe extern "C" fn count_lines(p: P, n: usize) -> usize { let mut c = 0; let mut i = 0; while i < n { if *p.add(i) == b'\n' { c = (c * 3) ^ i; } i += 1; } c }
#[no_mangle] pub unsafe extern "C" fn escape(p: P, n: usize, out: M) -> usize {
    let mut o = 0; for i in 0..n { let b = *p.add(i); if b == b'"' || b == b'\\' || b < 32 { *out.add(o) = b; *out.add(o + 1) = i as u8; o += 2; } } o }
const HEX: [u8; 256] = { let mut t = [255u8; 256]; let mut i = 0; while i < 10 { t[48 + i] = i as u8; i += 1; } i = 0; while i < 6 { t[65 + i] = 10 + i as u8; t[97 + i] = 10 + i as u8; i += 1; } t };
macro_rules! decode { ($($name:ident $h:ident $l:ident $v:expr;)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name(p: P, n: usize, out: M) -> usize {
    let mut i = 0; while i < n { let $h = HEX[*p.add(2 * i) as usize]; if $h == 255 { break } let $l = HEX[*p.add(2 * i + 1) as usize]; if $l == 255 { break } *out.add(i) = $v; i += 1; } i })* } }
decode! { hex_decode h l h << 4 | l; bad_hex_decode h l l << 4 | h; }
#[no_mangle] pub unsafe extern "C" fn hex_encode(p: P, n: usize, out: M, t: &[u8; 16]) { for i in 0..n { let b = *p.add(i); *out.add(2 * i) = t[(b >> 4) as usize]; *out.add(2 * i + 1) = t[(b & 15) as usize]; } }
macro_rules! limbs { ($($name:ident $t:ident $carry:expr;)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name(y: *mut u64, x: *const u64, n: usize, m: u64) -> u64 {
    let mut c = 0u64; for i in 0..n { let $t = *y.add(i) as u128 + *x.add(i) as u128 * m as u128 + c as u128; *y.add(i) = $t as u64; c = $carry; } c })* } }
limbs! { mul_acc t (t >> 64) as u64; bad_mul_acc t (t >> 64) as u64 & !1; }
#[no_mangle] pub unsafe extern "C" fn adler4(p: P, n: usize, out: *mut u32) {
    let (mut a, mut b) = ([1u32, 0, 0, 0], [0u32; 4]); let mut i = 0;
    while i < n { let s = [*p.add(4 * i) as u32, *p.add(4 * i + 1) as u32, *p.add(4 * i + 2) as u32, *p.add(4 * i + 3) as u32]; let mut j = 0;
        while j < 4 { a[j] = a[j].wrapping_add(s[j]); b[j] = b[j].wrapping_add(a[j]); j += 1; } i += 1; }
    for j in 0..4 { *out.add(j) = a[j]; *out.add(4 + j) = b[j]; } }
macro_rules! crc { ($($name:ident $poly:expr;)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name(p: P, n: usize, mut c: u32) -> u32 {
    for i in 0..n { c ^= *p.add(i) as u32; let mut k = 0; while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ $poly } else { c >> 1 }; k += 1; } } c })* } }
crc! { crc32c 0x82f63b78; crc32c_step 0x82f63b78; bad_crc32c 0xedb88320; }
#[no_mangle] pub unsafe extern "C" fn bad_find_sum(p: P, n: usize, out: *mut u64) -> usize { let (mut i, mut s) = (0, 0u64); while i < n { let b = *p.add(i); if b == b'"' { break } s = s.rotate_left(5) ^ b as u64; i += 1; } *out = s; i }
#[no_mangle] pub unsafe extern "C" fn bad_find_back(p: P, n: usize) -> usize { let mut i = n; while i > 0 { if *p.add(i - 1) == b'"' { break } i -= 1; } i }
#[no_mangle] pub unsafe extern "C" fn bad_find_two(p: P, n: usize) -> usize { let mut i = 0; while i < n { if *p.add(2 * i) == b'"' { break } i += 1; } i }
#[no_mangle] pub unsafe extern "C" fn commas_outside(p: P, n: usize, s: *mut u8) -> u64 {
    let (mut q, mut c) = (*s & 1 != 0, 0u64); for i in 0..n { let b = *p.add(i); if b == b'"' { q = !q; } else if b == b',' && !q { c += 1; } } *s = q as u8; c }
#[repr(C)] pub struct Buf { cap: usize, at: *mut u32, len: usize }
extern "C" { fn grow4(v: &mut Buf); }
macro_rules! widen { ($($name:ident)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name(p: P, n: usize, k: u64, v: &mut Buf) { for i in 0..n { let x = (*p.add(i) as u32).wrapping_mul(k as u32) ^ 0x55; let l = v.len; if l == v.cap { grow4(v) } *v.at.add(l) = x; v.len = l + 1; } })* } }
widen! { widen widen_opt_in }
"""
HEXDIGITS = b"0123456789abcdefABCDEF"
FINDS = {"find_eq1": but(b'"'), "find_eq2": but(b'"\\'), "find_eq3": but(b"&<>"), "find_range": set(range(0x20, 0x7F)), "find_sign": set(range(128)), "find_low": but([*range(32), 34, 92, 127]),
         "find_high": set(b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_-"),
         "find_full": set(b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") | set(range(0xC0, 0x100)) - {0xD7, 0xF7}}
GOOD = [*(scans(f, idle) for f, idle in FINDS.items()), scans("count_lines", but(b"\n"), peel=8, every_turn=True), scans("escape", but([*range(32), 34, 92]), peel=4, every_turn=True),
        {"function": "hex_decode", "kind": "seq_hex_decode", "loads": [0, 2], "min": 16}, {"function": "hex_encode", "kind": "seq_hex_encode", "loads": [0], "min": 16},
        {"function": "adler4", "kind": "seq_adler4", "loads": [0, 1, 2, 3], "min": 16}, {"function": "mul_acc", "kind": "seq_limbs", "min": 4},
        {"function": "crc32c", "kind": "seq_crc32c", "loads": [0], "min": 8}, {"function": "crc32c_step", "kind": "seq_crc32c_step", "loads": [0]},
        {"function": "widen", "kind": "seq_vec_prefix", "min": 16},
        {"function": "commas_outside", "kind": "seq_parser_bits", "loads": [0], "layers": 1, "states": "0;1", "codes": "0,1"}]
BAD = [scans(f, but(b'"')) for f in ("bad_find_sum", "bad_find_back", "bad_find_two")] + [
    {"function": "bad_hex_decode", "kind": "seq_hex_decode", "loads": [0, 2], "min": 16}, {"function": "bad_mul_acc", "kind": "seq_limbs", "min": 4}, {"function": "bad_crc32c", "kind": "seq_crc32c", "loads": [0], "min": 8}]


def compare(same, name, rng, lengths=LENGTHS):
    """Calls of one loop of LOOPS_RS."""
    s, src, dst = same, same.src, same.dst
    for k, n in enumerate(lengths):
        if name.startswith(("find_", "bad_find", "count_lines", "escape")):
            idle = sorted(FINDS.get(name, but(b'"\\\n')))
            m = min(n, 2 * PAGE - 1)
            for text in (*texts(rng, m), bytes(rng.choice(idle) for _ in range(m)), bytes(rng.choice(idle) if rng.random() < 0.98 else rng.randrange(256) for _ in range(m))):
                at = spots(src, 2 * m if name == "bad_find_two" else m, rng.randrange(4))
                s.call(name, (at, m, *((dst.lo,) if name in ("escape", "bad_find_sum") else ())), (src.lo, bytes(src.size)), (at, text))
        elif name.endswith("hex_decode"):
            text = bytes(rng.choice(HEXDIGITS) for _ in range(2 * n))
            for t in (text, text[:n] + b"g" + text[n + 1:] if n else b""):
                at = spots(src, 2 * n, k)
                s.call(name, (at, n, dst.hi - n), (at, t))
        elif name == "hex_encode":
            at = spots(src, n, k)
            s.call(name, (at, n, dst.hi - 2 * n, dst.lo), (at, rng.randbytes(n)), (dst.lo, b"0123456789abcdef"), result=None)
        elif name == "adler4":
            at = spots(src, 4 * n, k) if 4 * n <= src.size else None
            if at:
                s.call(name, (at, n, dst.lo), (at, rng.randbytes(4 * n)), result=None)
        elif name.endswith("mul_acc"):
            if n <= 1000:
                m = rng.choice((0, 1, (1 << 64) - 1, rng.getrandbits(64)))
                y, x = dst.hi - 8 * n, spots(src, 8 * n, k)
                s.call(name, (y, x, n, m), (y, rng.randbytes(8 * n)), (x, rng.randbytes(8 * n)))
                s.call(name, (src.lo, src.lo + 8 * (k % 5), min(n, 1000), m), (src.lo, rng.randbytes(src.size)))  # on top of each other
        elif "crc32c" in name:
            at = spots(src, n, k)
            s.call(name, (at, n, rng.getrandbits(32)), (at, rng.randbytes(n)), result=ctypes.c_uint32)
        elif name == "commas_outside":
            for text in texts(rng, n):
                at = spots(src, n, rng.randrange(4))
                s.call(name, (at, n, dst.lo), (at, text), (dst.lo, bytes([rng.randrange(2)])))
        elif name.startswith("widen"):
            at = spots(src, n, k)
            for cap, have in ((0, 0), (8, 3), (64, 64), (8192, 5)):
                s.call(name, (at, n, rng.getrandbits(32)), (at, rng.randbytes(n)), result=None, buf=(cap, have))
        else:
            raise KeyError(name)


@functools.lru_cache(None)
def loops():
    d = folder("loops")
    source = raw(d, "loops", LOOPS_RS)
    plain, _, ir = built(d, source, "plain")
    # Which phi holds the state of commas_outside: the i1 or i8 one.
    opt(source, d / "x.bc", "default<O3>", env={"E1_DUMP": d / "early.ll"})
    early = (d / "early.ll").read_text()
    phis = re.findall(r"= phi (?:i\d+|ptr) ", next(b for b in re.split(r"\n\n", body(early, "commas_outside")) if b.count("= phi") >= 3))
    small = [i for i, t in enumerate(phis) if re.search(r"phi i[18] ", t)]
    good = [{**e, "phis": str(small[0])} if e["kind"] == "seq_parser_bits" else e for e in GOOD]
    lowered, said, text = built(d, source, "lowered", good + BAD, env={"EVIS_VEC_PREFIX": 1, "EVIS_LOG": d / "vec.log"})
    return {"dir": d, "source": source, "plain": plain, "ir": ir, "early": early, "lowered": lowered, "said": said, "text": text, "good": good}


class Loops(unittest.TestCase):
    def test_1_every_kind_is_lowered(self):
        b = loops()
        said = {k.split("#")[0]: v for k, v in b["said"].items()}
        self.assertEqual({e["function"]: said[e["function"]] for e in b["good"]}, {e["function"]: ("lowered", "") for e in b["good"]})

    def test_2_what_computes_something_else_is_left_alone(self):
        b = loops()
        said = {k.split("#")[0]: v for k, v in b["said"].items()}
        for e in BAD:
            with self.subTest(e["function"], why=said[e["function"]][1]):
                self.assertEqual(said[e["function"]][0], "skipped")
                self.assertGreater(len(said[e["function"]][1]), 5)

    def test_3_same_results(self):
        b, rng = loops(), random.Random(7)
        same = Same(b["plain"], b["lowered"])
        for name in [*(e["function"] for e in b["good"] + BAD), "widen_opt_in"]:
            with self.subTest(name):
                compare(same, name, rng)
        print(f"{same.count} calls", end=" ", flush=True)

    def test_4_the_kernels_are_in_the_code(self):
        t = loops()["text"]
        self.assertIn("evis_seq_mul_acc_", body(t, "mul_acc"))
        for f in FINDS:
            self.assertRegex(body(t, f), r"asm (sideeffect )?(alignstack )?inteldialect")
        self.assertIn("llvm.x86.sse42.crc32.64.64", body(t, "crc32c"))
        self.assertIn("llvm.x86.sse42.crc32.32.8", body(t, "crc32c_step"))
        self.assertIn("llvm.x86.pclmulqdq", body(t, "commas_outside"))
        self.assertIn("llvm.x86.avx2.pmadd.ub.sw", body(t, "adler4"))

    def test_5_the_loop_is_marked_and_aligned(self):
        t = loops()["text"]
        for f in ("find_eq1", "crc32c", "mul_acc"):
            loop = re.findall(r"!llvm\.loop (![0-9]+)", body(t, f))
            words = [re.sub(r"!(\d+)", lambda m: (re.search(rf"^!{m.group(1)} = .*$", t, re.M) or [""])[0], re.search(rf"^{x} = distinct (.*)$", t, re.M).group(1)) for x in loop]
            with self.subTest(f):
                self.assertTrue(any('"evis.lowered"' in w and '"llvm.loop.align", i32 64' in w and '"llvm.loop.unroll.disable"' in w and '"llvm.loop.vectorize.enable", i1 false' in w for w in words), words)

    def test_6_the_growing_buffer(self):
        """The new function: with vectors, marked, called once, preserve_most on both sides. By the plan, and by EVIS_VEC_PREFIX."""
        b = loops()
        for f in ("widen", "widen_opt_in"):
            with self.subTest(f):
                head = re.search(rf"^define [^\n]*@{f}\.evis\.fast[\w.]*\([^\n]*$", b["text"], re.M).group(0)
                self.assertIn("internal", head)
                self.assertIn("preserve_mostcc", head)
                attributes = re.search(rf"^attributes #{re.search(r'#(\d+)', head).group(1)} = .*$", b["text"], re.M).group(0)
                self.assertIn('"evis-outlined"', attributes)
                self.assertIn("noinline", attributes)
                calls = [x for x in body(b["text"], f).splitlines() if re.search(rf"call .*@{f}\.evis\.fast", x)]
                self.assertEqual(len(calls), 1)
                self.assertIn("preserve_mostcc", calls[0])
                self.assertRegex(body(b["text"], re.search(r"@([\w.]+)\(", head).group(1)), r"store <\d+ x i32>")
        seen = {x["function"]: x["applied"] for x in map(json.loads, (b["dir"] / "vec.log").read_text().splitlines())}
        self.assertEqual({f: seen.get(f) for f in ("widen", "widen_opt_in")}, {"widen": True, "widen_opt_in": True})

    def test_7_a_trial_that_fails_leaves_nothing_behind(self):
        """EVIS_FAULT_INJECT breaks the copy. The function stays, the copy and its new function go, and nothing else is changed."""
        b = loops()
        d = folder("fault")
        so, said, text = built(d, b["source"], "fault", [e for e in GOOD if e["kind"] == "seq_vec_prefix"], env={"EVIS_FAULT_INJECT": 1, "EVIS_VEC_PREFIX": 1})
        self.assertEqual(said["widen#0"], ("skipped", "refused by the verifier"))
        self.assertNotIn("evis.fast", text)
        self.assertEqual(body(text, "widen").split("{", 1)[1], body(b["ir"], "widen").split("{", 1)[1])

    def test_8_processors_without_the_instructions(self):
        b, d = loops(), folder("cpus")
        has = {"x86-64-v2": {"seq_crc32c", "seq_crc32c_step", "seq_vec_prefix"}, "x86-64-v3": {"seq_scan", "seq_hex_decode", "seq_hex_encode", "seq_adler4", "seq_crc32c", "seq_crc32c_step", "seq_vec_prefix"}}
        for cpu, kinds in has.items():
            _, said, text = built(d, b["source"], cpu, b["good"], cpu=cpu)
            done = {e["kind"] for i, e in enumerate(b["good"]) if said[f"{e['function']}#{i}"][0] == "lowered"}
            with self.subTest(cpu):
                self.assertEqual(done, kinds)
        self.assertNotIn("pclmul", text)

    def test_9_kernels_from_two_units_link(self):
        """The old plugin had `pare_x86_mul_acc` outside of a COMDAT, so two codegen units with limbs in them did not link."""
        d, limb = folder("units"), LOOPS_RS[LOOPS_RS.index("macro_rules! limbs"):LOOPS_RS.index("limbs! {")]
        out = []
        for i in range(2):
            source = raw(d, f"unit{i}", limb + f"limbs! {{ mul{i} t (t >> 64) as u64; }}\n")
            (d / f"{i}.plan").write_text(json.dumps([{"function": f"mul{i}", "kind": "seq_limbs", "min": 4}]))
            opt(source, d / f"{i}.ll2.ll", "default<O3>", env={"E1_PLAN": d / f"{i}.plan"})
            self.assertIn("evis_seq_mul_acc_", (d / f"{i}.ll2.ll").read_text())
            out.append(d / f"{i}.ll2.ll")
        so = linked(d, "both", out)
        names = [x for x in run(["nm", so]).stdout.splitlines() if "evis_seq_mul_acc" in x]
        self.assertEqual(len(names), 1, names)


# -- the parsers, and all of it in one function -----------------------------------------------------------------------------------

PARSER_RS = r"""
type P = *const u8;
#[no_mangle] pub unsafe extern "C" fn quoted(p: P, n: usize, s: *mut u32, tags: *mut u64) -> usize {
    let (mut i, mut st, mut t) = (0, *s & 1, 0u64);
    while i < n { let b = *p.add(i); if st == 0 { if b == b'"' { st = 1; t += 1; } else if b == b';' { break } } else if b == b'"' { st = 0; } else if b == b'\n' { t += 100; } i += 1; }
    *s = st; *tags = t; i }
#[no_mangle] pub unsafe extern "C" fn copy_until(p: P, n: usize, out: *mut u8) -> usize { let mut i = 0; while i < n { let b = *p.add(i); if b == b'"' || b == b'\\' { break } *out.add(i) = b; i += 1; } i }
"""
TOGETHER_RS = r"""
type P = *const u8;
#[repr(C)] pub struct Buf { cap: usize, at: *mut u32, len: usize }
extern "C" { fn grow4(v: &mut Buf); }
#[no_mangle] pub unsafe extern "C" fn together(p: P, n: usize, s: *mut u32, out: *mut u64, v: &mut Buf) -> usize {
    let mut c = !0u32;
    for i in 0..n { c ^= *p.add(i) as u32; let mut k = 0; while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ 0x82f63b78 } else { c >> 1 }; k += 1; } }
    let mut j = 0; while j < n { if *p.add(j) == b';' { break } j += 1; }
    let (mut i, mut st, mut t) = (0, *s & 1, 0u64);
    while i < n { let b = *p.add(i); if st == 0 { if b == b'"' { st = 1; t += 1; } else if b == b'<' { break } } else if b == b'"' { st = 0; } else if b == b'\n' { t += 100; } i += 1; }
    for q in 0..n { let x = (*p.add(q) as u32).wrapping_mul(c) ^ 0x55; let l = v.len; if l == v.cap { grow4(v) } *v.at.add(l) = x; v.len = l + 1; }
    *s = st; *out = t; *out.add(1) = c as u64; *out.add(2) = j as u64; i }
"""


def surveyed(d, source, name, cpu=FULL, lto=False):
    """function -> what the survey of the parsers says about it, at the place where the plan is used"""
    s = folder(f"{d.name}/{name}-survey")
    built(d, source, f"{name}-s", cpu=cpu, env={"E1_SURVEY_PARSERS": s}, lto=lto)
    file, = s.glob("*.json")
    return json.loads(file.read_text())


def runs(function, found, most=2, **more):
    """Entries for the states with the most idle bytes, one for each state. What tools/pare_opt_parsers/state_skip.py does, without a proof."""
    out, seen = [], []
    for c in sorted(found, key=lambda c: -c["bytes"]):
        idle = {b for b in range(256) if bytes.fromhex(c["set"])[b // 8] >> b % 8 & 1}
        asks = json.dumps(c["asks"])
        if len(idle) < 200 or not c["fold"] or asks in seen or len(out) == most:
            continue
        seen.append(asks)
        name, rows = tables(idle)
        out.append({"function": function, "kind": "seq_parser_run", "header": c["header"], "loads": [c["loads"]], "ways": c["ways"], "fold": c["fold"], "class": name, "tables": rows, "min": 16, **more})
    return out


def compare_parser(same, name, rng, lengths=LENGTHS):
    src, dst = same.src, same.dst
    for n in lengths:
        for text in (*texts(rng, n), *texts(rng, n, b"abc,;\n", b'"')):
            at = spots(src, n, rng.randrange(4))
            if name == "quoted":
                same.call(name, (at, n, dst.lo, dst.lo + 8), (at, text), (dst.lo, bytes([rng.randrange(2), 0, 0, 0])))
            elif name == "copy_until":
                same.call(name, (at, n, dst.hi - n), (at, text))
                gap = rng.choice((1, 7, 31, 32, 33, 64, 200))
                if n + gap < PAGE:
                    same.call(name, (src.lo + gap, n, src.lo), (src.lo, text), (src.lo + gap, text))
                    same.call(name, (src.lo, n, src.lo + gap), (src.lo + gap, text), (src.lo, text))
            else:
                for buf in ((0, 0), (64, 60), (8192, 3)):
                    same.call(name, (at, n, dst.lo, dst.lo + 8), (at, text), (dst.lo, bytes([rng.randrange(2), 0, 0, 0])), buf=buf)


KINDS = {"seq_crc32c", "seq_scan", "seq_parser_run", "seq_vec_prefix"}


class Together(unittest.TestCase):
    """The four files at work in one function."""

    def lowered(self, name, cpu, lto=False, checksum=None, but_=()):
        d = folder(name)
        source = raw(d, "together", TOGETHER_RS)
        plain, _, _ = built(d, source, "plain", cpu=cpu, lto=lto)
        found = surveyed(d, source, "s", cpu, lto)["functions"]["together"]["loops"]
        header = {c["header"] for c in found if c["asks"]}  # only the loop of the parser asks for a state
        self.assertEqual(len(header), 1, found)
        mine = runs("together", [c for c in found if c["header"] in header])
        self.assertEqual(len(mine), 2)
        entries = [{"function": "together", "holds_table": "crctable", **(checksum or {"kind": "seq_crc32c", "loads": [0], "min": 8})}, {**scans("together", but(b";")), "holds": ord(";")}, *mine,
                   {"function": "together", "kind": "seq_vec_prefix", "holds": 0x55, "min": 16}]
        so, said, text = built(d, source, "all", entries, cpu=cpu, lto=lto)
        self.assertEqual(len(said), 5)
        self.assertEqual({int(k.split("#")[1]) for k, v in said.items() if v != ("lowered", "")}, set(but_), said)
        same = Same(plain, so)
        compare_parser(same, "together", random.Random(8), LENGTHS[::3] if lto else LENGTHS)
        print(f"{same.count} calls", end=" ", flush=True)
        f = body(text, "together")
        self.assertEqual("llvm.x86.sse42.crc32.64.64" in f, not checksum and 0 not in but_)
        self.assertNotIn("inteldialect", f)  # out of line, there are other loops
        self.assertRegex(f, r"call preserve_mostcc .*@evis_seq_scan_eq1_[0-9a-f]{16}\(")
        self.assertRegex(f, r"call preserve_mostcc .*@together\.evis\.parser_run\(")  # the gate, both ways and their kernels
        if 0 not in but_ and checksum:
            self.assertRegex(f, r"call (preserve_mostcc )?i32 @together\.evis\.crc")
            self.assertNotIn("pclmulqdq", f)
        self.assertRegex(text, r"(?m)^define internal .*@together\.evis\.fast")
        return d, source, entries, said

    def test_default_O3_for_x86_64_v3(self):
        d, source, entries, _ = self.lowered("together-v3", "x86-64-v3")
        # The order in the plan does not matter for whether they get along.
        for turn, order in enumerate((entries[::-1], entries[2:] + entries[:2])):
            _, said, _ = built(d, source, f"order{turn}", order, cpu="x86-64-v3")
            self.assertEqual({v[0] for v in said.values()}, {"lowered"}, said)

    def test_fat_lto_O3(self):
        self.lowered("together-lto", "x86-64-v3", "link")

    def test_fat_lto_O3_behind_its_first_step(self):
        """lto-pre-link<O3> unrolls the loop of the checksum to four bytes per turn before the plugin sees it. seq_crc32c wants one, as in the old
        plugin, and leaves it alone. The other three do not mind."""
        *_, said = self.lowered("together-whole", "x86-64-v3", "whole", but_=[0])
        self.assertEqual(said["together#0"][0], "skipped")

    def test_fat_lto_O3_with_a_fold(self):
        """seq_crc_fold takes such a turn, on a processor with PCLMULQDQ. There LLVM unrolls it to eight bytes."""
        self.lowered("together-fold", FULL, "whole", {"kind": "seq_crc_fold", "loads": [*range(0, 16, 2)], "width": 32, "order": "lsb", "poly": "82f63b78", "min": 8})

    def test_two_entries_for_one_loop(self):
        """The second one is told so. The arbiter keeps this from happening."""
        d = folder("twice")
        source = raw(d, "loops", LOOPS_RS)
        _, said, _ = built(d, source, "twice", [scans("find_eq1", but(b'"'))] * 2)
        self.assertEqual(list(said.values()), [("lowered", ""), ("skipped", "another entry was there first")])


# -- Crc ---------------------------------------------------------------------------------------------------------------------

CRC_RS = r"""
type P = *const u8;
const fn one(w: u32, lsb: bool, poly: u64, i: u64) -> u64 { let m = if w == 64 { !0 } else { (1u64 << w) - 1 }; let mut c = if lsb { i } else { i << (w - 8) }; let mut k = 0;
    while k < 8 { c = if lsb { if c & 1 != 0 { (c >> 1) ^ poly } else { c >> 1 } } else if c >> (w - 1) & 1 != 0 { ((c << 1) ^ poly) & m } else { (c << 1) & m }; k += 1; } c }
macro_rules! tables { ($($tab:ident $t:ident $n:literal $lsb:literal $poly:literal;)*) => { $(
    static $tab: [[$t; 256]; $n] = { let w = <$t>::BITS; let mut t = [[0 as $t; 256]; $n]; let mut i = 0; while i < 256 { let mut c = one(w, $lsb, $poly, i as u64); let mut j = 0;
        while j < $n { t[j][i] = c as $t; c = if $lsb { (c >> 8) ^ one(w, true, $poly, c & 255) } else { (if w == 64 { c << 8 } else { (c << 8) & 0xffffffff }) ^ one(w, false, $poly, c >> (w - 8)) }; j += 1; } i += 1; } t };)* } }
tables! { L32 u32 16 true 0xedb88320; M32 u32 8 false 0x04c11db7; L64 u64 8 true 0xc96c5795d7870f42; M64 u64 16 false 0x42f0e1eba9ea3693; }
#[no_mangle] pub unsafe extern "C" fn table_l32(p: P, n: usize, c: u64) -> u64 { let mut c = c as u32; for i in 0..n { c = (c >> 8) ^ L32[0][(c as u8 ^ *p.add(i)) as usize]; } c as u64 }
#[no_mangle] pub unsafe extern "C" fn table_m64(p: P, n: usize, mut c: u64) -> u64 { for i in 0..n { c = (c << 8) ^ M64[0][((c >> 56) as u8 ^ *p.add(i)) as usize]; } c }
// Byte by byte: the index is (zext((c as u8) ^ b)), and widened once more by the checksum of 32 bits
#[no_mangle] pub unsafe extern "C" fn bytes8_l32(p: P, n: usize, c: u64) -> u64 { let mut c = c as u32; for i in 0..n { let q = p.add(8 * i); let mut r = 0; let mut j = 0;
    while j < 8 { let k = *q.add(j) as u32 ^ if j < 4 { (c >> (8 * j)) & 255 } else { 0 }; r ^= L32[7 - j][k as usize]; j += 1; } c = r; } c as u64 }
#[no_mangle] pub unsafe extern "C" fn bytes16_m64(p: P, n: usize, mut c: u64) -> u64 { for i in 0..n { let q = p.add(16 * i); let mut r = 0; let mut j = 0;
    while j < 16 { let k = *q.add(j) ^ if j < 8 { (c >> (56 - 8 * j)) as u8 } else { 0 }; r ^= M64[15 - j][k as usize]; j += 1; } c = r; } c }
// Words of 4 and 8 bytes
#[no_mangle] pub unsafe extern "C" fn words8_l32(p: P, n: usize, c: u64) -> u64 { let mut c = c as u32; for i in 0..n { let q = p.add(8 * i) as *const u32; let (a, b) = (c ^ q.read_unaligned(), q.add(1).read_unaligned());
    c = L32[7][(a & 255) as usize] ^ L32[6][(a >> 8 & 255) as usize] ^ L32[5][(a >> 16 & 255) as usize] ^ L32[4][(a >> 24) as usize] ^ L32[3][(b & 255) as usize] ^ L32[2][(b >> 8 & 255) as usize] ^ L32[1][(b >> 16 & 255) as usize] ^ L32[0][(b >> 24) as usize]; } c as u64 }
#[no_mangle] pub unsafe extern "C" fn words8_l64(p: P, n: usize, mut c: u64) -> u64 { for i in 0..n { let a = c ^ (p.add(8 * i) as *const u64).read_unaligned(); let mut r = 0; let mut j = 0;
    while j < 8 { r ^= L64[7 - j][(a >> (8 * j)) as u8 as usize]; j += 1; } c = r; } c }
#[no_mangle] pub unsafe extern "C" fn words4_m32(p: P, n: usize, c: u64) -> u64 { let mut c = c as u32; for i in 0..n { let a = c ^ u32::from_be((p.add(4 * i) as *const u32).read_unaligned());
    c = M32[3][(a >> 24) as usize] ^ M32[2][(a >> 16 & 255) as usize] ^ M32[1][(a >> 8 & 255) as usize] ^ M32[0][(a & 255) as usize]; } c as u64 }
// Tables in a struct, with bytes beside them that have no value
#[repr(C)] pub struct Crc { width: u8, table: [[u32; 256]; 4], out: u16 }
static PADDED: Crc = Crc { width: 32, table: [L32[0], L32[1], L32[2], L32[3]], out: 7 };
#[no_mangle] pub unsafe extern "C" fn padded4_l32(p: P, n: usize, c: u64) -> u64 { let mut c = c as u32; for i in 0..n { let a = c ^ (p.add(4 * i) as *const u32).read_unaligned(); let t = &PADDED.table;
    c = t[3][(a & 255) as usize] ^ t[2][(a >> 8 & 255) as usize] ^ t[1][(a >> 16 & 255) as usize] ^ t[0][(a >> 24) as usize]; } c as u64 }
#[no_mangle] pub unsafe extern "C" fn bad_swapped(p: P, n: usize, c: u64) -> u64 { let mut c = c as u32; for i in 0..n { let a = c ^ (p.add(4 * i) as *const u32).read_unaligned(); let t = &PADDED.table;
    c = t[3][(a & 255) as usize] ^ t[1][(a >> 8 & 255) as usize] ^ t[2][(a >> 16 & 255) as usize] ^ t[0][(a >> 24) as usize]; } c as u64 }
"""
L32, M32, L64, M64 = (32, True, 0xEDB88320), (32, False, 0x04C11DB7), (64, True, 0xC96C5795D7870F42), (64, False, 0x42F0E1EBA9EA3693)
CRCS = {"table_l32": (L32, 1), "table_m64": (M64, 1), "bytes8_l32": (L32, 8), "bytes16_m64": (M64, 16), "words8_l32": (L32, 8), "words8_l64": (L64, 8), "words4_m32": (M32, 4), "padded4_l32": (L32, 4)}


class Crc(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = d = folder("crc")
        cls.source = raw(d, "crc", CRC_RS)
        cls.plain, _, _ = built(d, cls.source, "plain", env={"E1_DUMP": d / "early.ll"})
        cls.early = (d / "early.ll").read_text()
        cls.entries = []
        for f, ((w, lsb, poly), bytes_) in {**CRCS, "bad_swapped": (L32, 4)}.items():
            cls.entries.append({"function": f, "kind": "seq_crc_fold", "loads": cls.message(f), "width": w, "order": "lsb" if lsb else "msb", "poly": f"{poly:x}", "min": 64 // bytes_})

    @classmethod
    def message(cls, f):
        """The loads of the message in its order, as numbers among all loads of the function (which has one loop): those whose address is not in a table."""
        text = body(cls.early, f)
        of = {m.group(1): m.group(2) for m in re.finditer(r"^\s*(%[\w.]+) = getelementptr [^\n]*?ptr ([%@][\w.]+), ([^\n]*)$", text, re.M)}
        far = {m.group(1): int(m.group(2)) for m in re.finditer(r"^\s*(%[\w.]+) = getelementptr [^\n]*?ptr %[\w.]+, i64 (\d+)$", text, re.M)}
        out = []
        for i, m in enumerate(re.finditer(r"^\s*%[\w.]+ = load \w+, ptr ([%@][\w.]+)", text, re.M)):
            at, off = m.group(1), 0
            while at in of:
                off, at = off + far.get(at, 0), of[at]
            if not at.startswith("@"):
                out.append((off, i))
        return [i for _, i in sorted(out)]

    def test_1_all_are_lowered_and_right(self):
        """Judged by a CRC that is computed bit by bit here, and by LLVM's own code."""
        rng = random.Random(9)
        for cpu, bits in ((FULL, 256), ("haswell", 128)):  # haswell has no VPCLMULQDQ
            so, said, text = built(self.d, self.source, cpu, self.entries, cpu=cpu)
            got = {k.split("#")[0]: v for k, v in said.items()}
            self.assertEqual({f: got[f] for f in CRCS}, {f: ("lowered", "") for f in CRCS})
            self.assertEqual(got["bad_swapped"][0], "skipped")
            self.assertIn("this CRC", got["bad_swapped"][1])
            same = Same(self.plain, so)
            for f, (spec, unit) in CRCS.items():
                self.assertEqual("llvm.x86.pclmulqdq.256" in body(text, f), bits == 256, f)
                for n in [*range(0, 70), 128, 200, 255, 256, 257]:
                    size = n * unit
                    if size > 8192:
                        continue
                    at, data, c = spots(same.src, size, n), rng.randbytes(size), rng.getrandbits(spec[0])
                    r = same.call(f, (at, n, c), (at, data))
                    if size < 600:
                        self.assertEqual(r, crc(spec, c, data), (f, n))
            check = lambda f, c, x: (ctypes.memmove(same.src.lo, x, len(x)), same.call(f, (same.src.lo, len(x) // CRCS[f][1], c)))[1]  # noqa: E731
            self.assertEqual(check("table_l32", 0xFFFFFFFF, b"123456789") ^ 0xFFFFFFFF, 0xCBF43926)  # CRC-32, the published check value
            self.assertEqual(check("table_m64", 0, b"123456789"), 0x6C40DF5F0B497347)  # CRC-64/ECMA-182

    def test_2_the_shapes_are_the_ones_that_were_meant(self):
        """Else the test above would not show what it says."""
        e = self.early
        self.assertRegex(body(e, "words8_l64"), r"load i64, ptr %")
        self.assertRegex(body(e, "words8_l32"), r"load i32, ptr %")
        self.assertEqual({len(self.message("bytes8_l32")), len(self.message("bytes16_m64"))}, {8, 16})
        self.assertRegex(e, r"@\w*PADDED\w* = [^\n]*<?\{[^\n]*(undef|poison)")
        self.assertGreaterEqual(body(e, "bytes8_l32").count("= zext"), 8)

    def test_3_loop_and_blocks(self):
        """The blocks may be unrolled, the loop that is left may not."""
        d = self.d
        (d / "one.plan").write_text(json.dumps([e for e in self.entries if e["function"] == "words8_l32"]))
        opt(d / "early.ll", d / "one.ll2.ll", "e1-lower", env={"E1_PLAN": d / "one.plan"})
        f = body((d / "one.ll2.ll").read_text(), "words8_l32")
        for block in ("evis.crc", "evis.head", "evis.block", "evis.end", "evis.rest"):
            self.assertRegex(f, rf"(?m)^{re.escape(block)}\d*:")
        self.assertEqual(f.count("!llvm.loop"), 2)


# -- Apart -------------------------------------------------------------------------------------------------------------------

# Every find_* of LOOPS_RS with a second loop behind it. `fields` has a search in a loop, with five numbers in vector registers and some in others that
# live across it.
APART_RS = LOOPS_RS[:LOOPS_RS.index("#[no_mangle] pub unsafe extern \"C\" fn count_lines")].replace("n: usize) -> usize {", "n: usize, out: *mut u64) -> usize {").replace(
    "i += 1; } i })*", "i += 1; } let mut s = n as u64; for k in 0..i { s = s.rotate_left(5) ^ *p.add(k) as u64; } *out = s; i })*") + r"""
#[no_mangle] pub unsafe extern "C" fn lines(p: P, n: usize, out: *mut u64) -> usize {
    let mut c = 0; let mut i = 0; while i < n { if *p.add(i) == b'\n' { c = (c * 3) ^ i; } i += 1; } let mut s = 1u64; for k in 0..n { s = s.rotate_left(7) ^ *p.add(k) as u64; } *out = s; c }
#[no_mangle] pub unsafe extern "C" fn fields(p: P, n: usize, out: *mut f64, k: f64) -> usize {
    let (mut a, mut b, mut at, mut count, mut mix) = ([1.0f64, 2.0, 3.0, 4.0], k, 0usize, 0usize, 0x9e3779b97f4a7c15u64);
    while at < n { let mut i = at; while i < n { if *p.add(i) == b',' { break } i += 1; }
        let x = (i - at) as f64; a[0] = a[0] * 0.5 + x; a[1] = a[1] * 0.25 + x; a[2] = a[2] * 0.75 - x; a[3] = a[3] * 0.125 + k; b = b * k + x; mix = mix.rotate_left(9) ^ i as u64; count += 1; at = i + 1; }
    for j in 0..4 { *out.add(j) = a[j]; } *out.add(4) = b; count ^ mix as usize }
"""
APART = [*(scans(f, idle) for f, idle in FINDS.items()), scans("lines", but(b"\n"), peel=8, every_turn=True), scans("fields", but(b","), peel=4)]
FOLDS_RS = CRC_RS + r"""
#[no_mangle] pub unsafe extern "C" fn table_l32_then(p: P, n: usize, c: u64, out: *mut u64) -> u64 { let r = table_l32_in(p, n, c); let mut s = r; for i in 0..n { s = s.rotate_left(5) ^ *p.add(i) as u64; } *out = s; r }
#[inline(always)] unsafe fn table_l32_in(p: P, n: usize, c: u64) -> u64 { let mut c = c as u32; for i in 0..n { c = (c >> 8) ^ L32[0][(c as u8 ^ *p.add(i)) as usize]; } c as u64 }
// A checksum for each record, with floating point beside it
#[no_mangle] pub unsafe extern "C" fn records_m64(p: P, n: usize, mut c: u64, out: *mut f64) -> u64 { let (mut at, mut x, mut r) = (0, 1.5f64, 0u64);
    while at < n { let end = if at + 300 < n { at + 300 } else { n }; let mut i = at; while i < end { c = (c << 8) ^ M64[0][((c >> 56) as u8 ^ *p.add(i)) as usize]; i += 1; } x = x * 0.5 + (c >> 40) as f64; r = r.rotate_left(3) ^ c; at = end; } *out = x; r }
"""


class Apart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = d = folder("apart")
        cls.source = raw(d, "apart", APART_RS)
        cls.plain, _, _ = built(d, cls.source, "plain")

    def compared(self, plain, so, rng, lengths=LENGTHS):
        same = Same(plain, so)
        src, dst = same.src, same.dst
        for name in (e["function"] for e in APART):
            idle = sorted(FINDS.get(name, but(b",\n")))
            with self.subTest(name):
                for n in lengths:
                    for text in (*texts(rng, n), bytes(rng.choice(idle) for _ in range(n)), bytes(rng.choice(idle) if rng.random() < 0.98 else rng.randrange(256) for _ in range(n))):
                        at = spots(src, n, rng.randrange(4))
                        same.call(name, (at, n, dst.lo), (src.lo, bytes(src.size)), (at, text))
        print(f"{same.count} calls", end=" ", flush=True)

    def test_1_searches(self):
        so, said, text = built(self.d, self.source, "all", APART)
        self.assertEqual({v for v in said.values()}, {("lowered", "")}, said)
        names = set()
        for e in APART:
            f, c = body(text, e["function"]), e["class"]
            with self.subTest(e["function"]):
                self.assertNotIn("inteldialect", f)
                calls = re.findall(rf"= (?:tail )?call preserve_mostcc [^\n]*i64 @(evis_seq_scan_{c}_[0-9a-f]{{16}})\(ptr [^,\n]*, i64 [^,\n]*\)", f)
                self.assertGreaterEqual(len(calls), 1, f)
                names |= set(calls)
        self.assertEqual(len(names), len({(e["class"], *e["tables"]) for e in APART}))  # one text for each class and its tables
        for n in names:
            self.assertRegex(text, rf"declare hidden preserve_mostcc [^\n]*@{n}\(")
            self.assertRegex(text, rf"\.section \.text\.{n},\\22axG\\22,@progbits,{n},comdat")
            self.assertRegex(text, rf"(?s)\.section \.text\.{n},.{{0,300}}\.p2align 6")
        self.compared(self.plain, so, random.Random(21))

    def test_2_searches_in_fat_lto(self):
        plain, _, _ = built(self.d, self.source, "lto-plain", cpu="x86-64-v3", lto="link")
        so, said, text = built(self.d, self.source, "lto", APART, cpu="x86-64-v3", lto="link")
        self.assertEqual({v for v in said.values()}, {("lowered", "")}, said)
        self.assertNotIn("asm inteldialect", text)
        self.compared(plain, so, random.Random(22), LENGTHS[::4])

    def test_3_units_share_a_search(self):
        """Two units with the same class and tables: one copy is left, and it lies on a cache line."""
        out = []
        for i in range(2):
            source = raw(self.d, f"share{i}", APART_RS.replace("fn find_", f"fn find{i}_").replace("find_eq1 b", f"find{i}_eq1 b").split("#[no_mangle] pub unsafe extern \"C\" fn lines")[0])
            (self.d / f"share{i}.plan").write_text(json.dumps([{**APART[0], "function": f"find{i}_eq1"}]))
            opt(source, self.d / f"share{i}.ll2.ll", "default<O3>", env={"E1_PLAN": self.d / f"share{i}.plan"})
            text = (self.d / f"share{i}.ll2.ll").read_text()
            out.append(self.d / f"share{i}.ll2.ll")
            self.assertIn("@evis_seq_scan_eq1_", body(text, f"find{i}_eq1"))
            if i:  # the names of the other functions are the same in both
                keep = re.sub(r"(?m)^define dso_local|^define(?= )", "define internal", re.sub(rf"(?m)^define (?=[^\n]*@find{i}_eq1\()", "define ", text))
                out[-1].write_text(re.sub(rf"(?m)^define internal (?=[^\n]*@find{i}_eq1\()", "define ", keep))
        so = linked(self.d, "share", out)
        at = [x.split() for x in run(["nm", so]).stdout.splitlines() if "evis_seq_scan_eq1" in x]
        self.assertEqual(len(at), 1, at)
        self.assertEqual(int(at[0][0], 16) % 64, 0)

    def test_4_folds(self):
        """The region is a function that takes the checksum and gives it back. What a function with one loop has in line is as it was."""
        d, rng = folder("folds"), random.Random(23)
        source = raw(d, "folds", FOLDS_RS)
        entries = [{"function": "table_l32", "kind": "seq_crc_fold", "loads": [0], "width": 32, "order": "lsb", "poly": "edb88320", "min": 64},
                   {"function": "table_l32_then", "kind": "seq_crc_fold", "loads": [0], "width": 32, "order": "lsb", "poly": "edb88320", "min": 64},
                   {"function": "records_m64", "kind": "seq_crc_fold", "loads": [0], "width": 64, "order": "msb", "poly": "42f0e1eba9ea3693", "min": 64}]
        for lto, cpu in ((False, FULL), (False, "haswell"), ("link", FULL)):
            name = f"{cpu}-{lto}"
            plain, _, _ = built(d, source, f"{name}-plain", cpu=cpu, lto=lto)
            so, said, text = built(d, source, name, entries, cpu=cpu, lto=lto)
            self.assertEqual({v for v in said.values()}, {("lowered", "")}, said)
            with self.subTest(name):
                self.assertIn("pclmulqdq", body(text, "table_l32"))
                self.assertNotIn("@table_l32.evis", text)
                for f, w in (("table_l32_then", 32), ("records_m64", 64)):
                    self.assertNotIn("pclmulqdq", body(text, f))
                    head, = re.findall(rf"^define [^\n]*@{f}\.evis\.crc[^\n]*$", text, re.M)
                    self.assertRegex(head, rf"^define internal (fastcc |preserve_mostcc )?(noundef )?i{w} @{f}\.evis\.crc(\.\d+)?\(")
                    self.assertIn("align 64", head)
                    self.assertEqual(len(re.findall(r"\bptr\b", head)), 1, head)  # the message. The checksum does not go through memory
                    attributes = re.search(rf"^attributes #{re.search(r'#(\d+)', head).group(1)} = .*$", text, re.M).group(0)
                    for word in ("noinline", '"evis-outlined"', f'"target-cpu"="{cpu}"'):
                        self.assertIn(word, attributes)
                    self.assertEqual(len(re.findall(rf"call [^\n]*@{f}\.evis\.crc", text)), 1)
                    self.assertIn("pclmulqdq", body(text, re.search(r"@([\w.]+)\(", head).group(1)))
                same = Same(plain, so)
                for n in [*range(0, 70), 127, 128, 129, 200, 255, 256, 257, 300, 301, 599, 600, 1000, 4000]:
                    for f, (w, lsb, poly) in (("table_l32", L32), ("table_l32_then", L32), ("records_m64", M64)):
                        at, data, c = spots(same.src, n, n), rng.randbytes(n), rng.getrandbits(w)
                        r = same.call(f, (at, n, c, same.dst.lo), (at, data))
                        if f != "records_m64" and n < 600:
                            self.assertEqual(r, crc((w, lsb, poly), c, data), (f, n))

    def test_5_the_functions_get_smaller(self):
        """What a kernel adds to the function around it, in bytes of machine code: less than half of what it adds to a function with one loop, where it is in line."""
        d = self.d
        fold = {"kind": "seq_crc_fold", "loads": [0], "width": 32, "order": "lsb", "poly": "edb88320", "min": 64}
        of = lambda lib: {x.split()[3]: int(x.split()[1], 16) for x in run(["nm", "-S", lib]).stdout.splitlines() if len(x.split()) == 4}  # noqa: E731

        def added(name, source, plan):
            old, new = (of(built(d, source, f"size-{name}{len(p)}", p)[0]) for p in ((), plan))
            return {e["function"]: new[e["function"]] - old[e["function"]] for e in plan}
        finds = [e for e in APART if e["function"] in FINDS]
        folds = raw(d, "size_folds", FOLDS_RS)
        far, line = added("far", self.source, finds), added("line", raw(d, "size_line", LOOPS_RS), finds)
        both = added("folds", folds, [{**fold, "function": f} for f in ("table_l32", "table_l32_then")])
        far["fold"], line["fold"] = both["table_l32_then"], both["table_l32"]
        print({f: (line[f], far[f]) for f in far}, end=" ", flush=True)
        for f in far:
            with self.subTest(f):
                self.assertLess(2 * far[f], line[f])
                self.assertLess(far[f], 160)


# -- Gate --------------------------------------------------------------------------------------------------------------------

def blocks(function):
    """name -> its instructions, in order"""
    out, name = {}, "entry"
    for line in function.splitlines()[1:-1]:
        m = re.match(r'^"?([\w.$-]+)"?:', line)
        if m:
            name = m.group(1)
        elif line.strip():
            out.setdefault(name, []).append(line.strip())
    return out


class Gate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = d = folder("gate")
        cls.source = raw(d, "parser", PARSER_RS)
        cls.plain, _, _ = built(d, cls.source, "plain", env={"E1_DUMP": d / "early.ll"})
        cls.found = surveyed(d, cls.source, "s")["functions"]
        cls.early = (d / "early.ll").read_text()

    def entries(self, **more):
        return runs("quoted", self.found["quoted"]["loops"], **more) + runs("copy_until", self.found["copy_until"]["loops"], most=1, **more)

    def lowered_only(self, name, entries):
        """The IR right behind the rewrite, with no other pass after it."""
        (self.d / f"{name}.plan").write_text(json.dumps(entries))
        opt(self.d / "early.ll", self.d / f"{name}.ir.ll", "e1-lower", env={"E1_PLAN": self.d / f"{name}.plan", "E1_LOG": self.d / f"{name}.ir.log"})
        return (self.d / f"{name}.ir.ll").read_text()

    def test_1_two_states_share_one_gate(self):
        mine = self.entries()
        self.assertEqual([e["function"] for e in mine], ["quoted", "quoted", "copy_until"])
        self.assertNotEqual(mine[0]["ways"], mine[1]["ways"])
        header = re.search(r"\n([\w.]+):[^\n]*\n(?=\s+%[\w.]+ = phi)", body(self.early, "quoted")).group(1)
        before, after = blocks(body(self.early, "quoted")), blocks(body(self.lowered_only("turn", mine), "quoted"))
        clones = [b for b in after if re.fullmatch(re.escape(header) + r"\.peel\d*", b)]
        self.assertEqual(len(clones), 16)  # 8 in front of the gate, 8 on the way back to it
        self.assertEqual(len([b for b in after if re.fullmatch(r"evis\.gate\d*", b)]), 4)  # two behind copies, one test for each state
        self.assertEqual(len([b for b in after if re.fullmatch(r"evis\.scan\d*", b)]), 2)
        # The loop is what it was: no counter and no question in a turn, neither in the loop nor in a copy.
        loop = [b for b in before if any(header in x for y in [before[b]] for x in y[-1:]) or b == header]
        shape = lambda lines: [re.sub(r"%[\w.]+|![\w.]+|, !llvm\.loop.*", "_", x) for x in lines if " = phi " not in x]  # noqa: E731
        for b in loop:
            if b in after and b != "start":
                self.assertEqual([re.sub(r"label _.*", "", x) for x in shape(before[b])], [re.sub(r"label _.*", "", x) for x in shape(after[b])], b)
        phis = lambda lines: sum(" = phi " in x for x in lines)  # noqa: E731
        self.assertEqual(phis(before[header]), phis(after[header]))
        self.assertEqual({phis(after[b]) for b in clones[1:] if b != clones[8]}, {phis(before[header])})

    def test_2_short_input_meets_no_gate(self):
        """An input that ends in the 8 copies runs through branches that were there before: no copy asks for the length or the gate."""
        after = blocks(body(self.lowered_only("short", self.entries()), "quoted"))
        first = [x for b, x in after.items() if ".peel" in b]
        self.assertTrue(first)
        for lines in first:
            for x in lines:
                self.assertNotRegex(x, r"inteldialect|preserve_most|@evis_seq|evis\.scan")

    def test_3_in_front_of_the_loop(self):
        """"gate": "preheader": no copies, and at least 48 turns must be left."""
        text = self.lowered_only("front", self.entries(gate="preheader"))
        self.assertNotIn(".peel", text)
        self.assertRegex(body(text, "quoted"), r"icmp uge i64 [^\n]*, 48")
        words = self.lowered_only("wrong", self.entries(gate="somewhere"))
        self.assertNotIn("evis.scan", words)
        self.assertIn("no such place for a gate", (self.d / "wrong.ir.log").read_text())

    def test_4_same_results(self):
        rng = random.Random(10)
        for name, more in {"turn": {}, "front": {"gate": "preheader"}, "one": {"peel": 1, "again": 3, "min": 1, "long": 1}, "many": {"peel": 32, "again": 0}}.items():
            so, said, text = built(self.d, self.source, name, self.entries(**more))
            self.assertEqual({v[0] for v in said.values()}, {"lowered"}, said)
            same = Same(self.plain, so)
            for f in ("quoted", "copy_until"):
                with self.subTest(name, f=f):
                    compare_parser(same, f, rng, LENGTHS if name == "turn" else LENGTHS[::4])
            # One loop in the function: the kernel stands in line.
            self.assertNotIn("@evis_seq_run", body(text, "quoted"))
            self.assertIn("inteldialect", body(text, "quoted"))

    def test_5_out_of_line_with_several_loops(self):
        """No text of a kernel between the loops of one function, only calls."""
        d = self.d
        twice = re.sub(r"extern \"C\" fn quoted\((.*?)\) -> usize \{(.*?)\n#\[no_mangle\]", lambda m: f'extern "C" fn quoted({m.group(1)}) -> usize {{ let mut w = 0; while w < n {{ if *p.add(w) == 0 {{ break }} w += 1; }}{m.group(2)}\n#[no_mangle]', PARSER_RS, flags=re.S)
        twice = twice.replace("*tags = t; i }", "*tags = t ^ (w as u64) << 32; i }", 1)
        self.assertNotEqual(twice, PARSER_RS)
        source = raw(d, "several", twice)
        plain, _, _ = built(d, source, "several-plain")
        found = surveyed(d, source, "several")["functions"]
        header = {c["header"] for c in found["quoted"]["loops"] if c["asks"]}
        mine = runs("quoted", [c for c in found["quoted"]["loops"] if c["header"] in header]) + runs("copy_until", found["copy_until"]["loops"], most=1)
        so, said, text = built(d, source, "several-all", mine)
        self.assertEqual({v[0] for v in said.values()}, {"lowered"}, said)
        f = body(text, "quoted")
        self.assertNotIn("inteldialect", f)
        self.assertRegex(f, r"call preserve_mostcc .*@quoted\.evis\.parser_run\(")
        copy = body(text, "copy_until")  # one loop, but a search: it gets to its kernel once at most
        self.assertNotIn("inteldialect", copy)
        self.assertRegex(copy, r"call preserve_mostcc .*@copy_until\.evis\.parser_run\(")
        same = Same(plain, so)
        compare_parser(same, "quoted", random.Random(11))

    def test_6_fat_lto(self):
        found = surveyed(self.d, self.source, "lto", lto="whole")
        self.assertEqual(found["hook"], "vectorizer_start")
        mine = runs("quoted", found["functions"]["quoted"]["loops"]) + runs("copy_until", found["functions"]["copy_until"]["loops"], most=1)
        plain, _, _ = built(self.d, self.source, "lto-plain", lto="whole")
        so, said, _ = built(self.d, self.source, "lto-all", mine, lto="whole")
        self.assertEqual([v[0] for v in said.values()], ["lowered"] * 3, said)
        same, rng = Same(plain, so), random.Random(12)
        for f in ("quoted", "copy_until"):
            compare_parser(same, f, rng, LENGTHS[::3])

    def test_7_other_bytes_than_the_loop_skips(self):
        """A plan that calls a quote idle is refused, whatever it says."""
        mine = self.entries()[0]
        name, rows = tables(but(b"\0"))
        text = self.lowered_only("lies", [{**mine, "class": name, "tables": rows}])
        self.assertIn("does something else", (self.d / "lies.ir.log").read_text() + "")
        self.assertNotIn("evis.scan", text)


# -- Surveys -------------------------------------------------------------------------------------------------------------------

class Surveys(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = d = folder("surveys")
        cls.source = raw(d, "crc", CRC_RS)
        cls.other = raw(d, "together", TOGETHER_RS)

    def ask(self, name, source, lto=False, **env):
        d = folder(f"surveys/{name}")
        for x in ("lower", "parsers"):
            (d / x).mkdir()
        _, _, ir = built(d, source, "out", lto=lto, env={"E1_SURVEY_LOWER": d / "lower", "E1_SURVEY_PARSERS": d / "parsers", "E1_SURVEY_VEC": d / "vec.jsonl", **env})
        _, _, bare = built(d, source, "bare", lto=lto)
        same = lambda x: re.sub(r"^; ModuleID.*", "", x, flags=re.M)  # noqa: E731
        self.assertTrue(same(ir) == same(bare), "a survey has changed the program")
        read = lambda x: json.loads(next(iter((d / x).glob("*.json"))).read_text())  # noqa: E731
        return read("lower"), read("parsers"), d

    def test_files(self):
        for lto in (False, "whole"):
            lower, parsers, d = self.ask(f"crc{lto}", self.source, lto)
            hook = "vectorizer_start" if lto else "optimizer_early"
            for kind, x in (("lower", lower), ("parsers", parsers)):
                file, = (d / kind).glob("*.json")
                self.assertEqual(file.stem, hashlib.sha256(f"{hook}:{x['module']}".encode()).hexdigest()[:24])
                self.assertEqual(x["hook"], hook)
                self.assertRegex(x["kernels"], "^[0-9a-f]{64}$")
            self.assertLessEqual({*CRCS, "bad_swapped"}, set(lower["functions"]))
            for x in lower["functions"].values():
                self.assertRegex(x, "^[0-9a-f]{64}$")
            hole, = [v for k, v in lower["holes"].items() if "PADDED" in k] if not lto else [next(iter(lower["holes"].values()))]
            raw_ = bytes.fromhex(hole["bytes"])
            self.assertEqual(hole["without"][0], [1, 4])
            row = [int.from_bytes(raw_[4 + 4 * i:8 + 4 * i], "little") for i in range(256)]
            self.assertEqual(row, [crc_step(*L32, 0, i) for i in range(256)])
            self.assertLessEqual({"loops", "refused", "ir"}, set(next(iter(parsers["functions"].values()))))

    def test_a_growing_buffer(self):
        _, parsers, d = self.ask("together", self.other)
        line, = [x for x in map(json.loads, (d / "vec.jsonl").read_text().splitlines()) if x["function"] == "together"]
        self.assertEqual((line["applied"], line["vector"]), (False, True))
        self.assertGreater(len(parsers["functions"]["together"]["loops"]), 2)

    def test_the_digests_of_old_plans(self):
        """The variables of the old plugins still ask, and then the numbers are those of the old planners."""
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            from pare_opt_parsers import kernels as parsers
            from pare_opt_x86 import kernels as lower
        except ImportError as e:
            self.skipTest(f"the old planners are gone: {e}")
        d = self.d / "old"
        a, b, _ = self.ask("old", self.other, PARE_X86_SURVEY=d / "lower", PARE_PARSERS_SURVEY=d / "parsers")
        self.assertEqual((a["kernels"], b["kernels"]), (lower.digest(), parsers.digest()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
